"""``humax pr-check {publish,sync}``: publish and sync decision-backed GitHub PR Check Runs.

``publish`` reads an evaluation JSON report and publishes one owned GitHub Check Run
(``Humax OS: <check-key>``): ``in_progress`` (exit 0) while awaiting a human decision,
``completed/failure`` immediately on must-pass failure (exit 1) or run error (exit 3), or
``completed/success`` if an Adopt decision is already current (exit 0).

``sync`` reads decision state from Humax OS (needs only ``experiments:read``) and updates
pending owned Check Runs on a commit, a single PR, or all open non-fork PRs. Completed
must-pass failures are never flipped green. ``GITHUB_TOKEN`` is read strictly from env.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import html
import json
import math
import os
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import quote

import httpx

from . import config, publisher, report
from .client import COMMIT_SHA, UUID, Client
from .errors import HumaxError

MAX_REPORT_BYTES, CHECK_PREFIX = 5 * 1024 * 1024, "Humax OS: "
CONFIRMED = frozenset({"created", "updated", "unchanged", "reconciled"})
FAIL_EXIT_1 = frozenset({"must_pass_failure", "must_pass_unresolved", "keep_current", "rejected"})


class _UsageError(ValueError):
    pass


def _add_shared_args(p: argparse.ArgumentParser) -> None:
    for flag, kw in (
        ("--repo", {"help": "GitHub repository (owner/repo). Default: GITHUB_REPOSITORY."}),
        ("--sha", {"help": "Full 40 or 64 character commit SHA."}),
        ("--check-key", {"help": "Stable check key (Humax OS: <check-key>)."}),
        ("--task-id", {"help": "Task UUID."}),
        ("--experiment-id", {"help": "Experiment UUID."}),
        ("--check-app-id", {"type": int, "default": publisher.DEFAULT_CHECK_APP_ID, "help": "Trusted GitHub App ID owning check runs."}),
        ("--pr", {"type": int, "help": "Pull request number (same-repo non-fork verified)."}),
        ("--reconcile-only", {"action": "store_true", "help": "Confirm an earlier write with reads only."}),
        ("--endpoint", {"help": "Humax OS address. Default: HUMAX_ENDPOINT."}),
        ("--api-key", {"help": "Humax OS API key (experiments:read). Default: HUMAX_API_KEY."}),
        ("--timeout", {"type": float, "default": 30.0, "help": "HTTP timeout in seconds for Humax OS lookup."}),
        ("--json", {"action": "store_true", "help": "Print one JSON object instead of text."}),
    ):
        p.add_argument(flag, **kw)

def add_parser(sub: Any) -> None:
    pc = sub.add_parser("pr-check", help="Publish and sync Humax OS GitHub PR Check Runs.").add_subparsers(dest="command", required=True)
    pub = pc.add_parser("publish", help="Publish a GitHub Check Run from an evaluation JSON report.",
                        description="Reads GITHUB_TOKEN strictly from env. Never passes it to Humax OS.")
    pub.add_argument("--result-file", "--report-file", dest="result_file", required=True, help="JSON evaluation report path, or '-' for stdin.")
    _add_shared_args(pub)
    pub.add_argument("--comment", action="store_true", help="Also publish the aggregate PR comment (requires --pr and --publisher-id).")
    pub.add_argument("--publisher-id", type=int, help="Trusted GitHub user/bot ID for --comment.")
    pub.add_argument("--details-url", help="Optional http(s) URL for the check run details_url.")
    pub.add_argument("--no-decision-lookup", action="store_true", help="Skip Humax OS pr-decision lookup.")
    syn = pc.add_parser("sync", help="Sync pending Humax OS Check Runs with recorded Humax OS decisions.",
                        description="Reads GITHUB_TOKEN from env and queries Humax OS with experiments:read.")
    _add_shared_args(syn)
    syn.add_argument("--all-open-prs", action="store_true", help="Sync pending checks across all open non-fork PRs.")

def _scrub(text: str, *secrets: str | None) -> str:
    cleaned = text
    for secret in (s for s in secrets if s):
        for variant in (secret, json.dumps(secret)[1:-1], report._markdown(secret), html.escape(secret), quote(secret, safe="")):
            if variant:
                cleaned = cleaned.replace(variant, "[redacted]")
    return publisher._scrub_check_text(cleaned)

def _scrub_obj(value: Any, *secrets: str | None) -> Any:
    if isinstance(value, str):
        return _scrub(value, *secrets)
    if isinstance(value, dict):
        return {_scrub(k, *secrets) if isinstance(k, str) else k: _scrub_obj(v, *secrets) for k, v in value.items()}
    return [_scrub_obj(v, *secrets) for v in value] if isinstance(value, list) else value

def _emit(payload: dict[str, Any], text_lines: list[str], *, as_json: bool, out: TextIO, secrets: tuple[str | None, ...]) -> None:
    if as_json:
        print(json.dumps(_scrub_obj(payload, *secrets), indent=2), file=out)
    else:
        for line in text_lines:
            print(_scrub(line, *secrets), file=out)

def _contains_secret(value: Any, *secrets: str | None) -> bool:
    toks = tuple(s for s in secrets if s)
    if not toks:
        return False
    if isinstance(value, str):
        return any(publisher._contains_token(value, s) for s in toks)
    if isinstance(value, Mapping):
        return any((isinstance(k, str) and any(publisher._contains_token(k, s) for s in toks)) or _contains_secret(v, *toks)
                   for k, v in value.items())
    return any(_contains_secret(v, *toks) for v in value) if isinstance(value, list) else False

def _safe_outgoing_result(data: Mapping[str, Any], *, details_url: str | None, check_name: str,
                          gh_token: str, api_key: str | None) -> dict[str, Any]:
    safe = publisher._sanitize_tree(publisher._allowlist_result(data), gh_token)
    raw_url = details_url if details_url is not None else safe.get("link")
    if (_contains_secret(check_name, gh_token, api_key) or _contains_secret(raw_url, gh_token, api_key)
            or (api_key and _contains_secret(safe, api_key))):
        raise publisher._Failure("The outgoing payload contains a credential.")
    safe_url = report._safe_http_url(raw_url)
    safe["link"] = safe_url if safe_url is not None and publisher._scrub_check_text(safe_url) == safe_url else None
    return safe

def _read_report(source: str, inp: TextIO) -> dict[str, Any]:
    if source == "-":
        raw = inp.read(MAX_REPORT_BYTES + 1)
        if len(raw.encode("utf-8")) > MAX_REPORT_BYTES:
            raise _UsageError("The evaluation report exceeds the 5 MiB limit.")
    else:
        try:
            path = Path(source)
            if path.stat().st_size > MAX_REPORT_BYTES:
                raise _UsageError("The evaluation report exceeds the 5 MiB limit.")
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise _UsageError(f"The evaluation report could not be read: {exc}.") from None
    try:
        data = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except ValueError:
        raise _UsageError("The evaluation report is not valid JSON.") from None
    if not isinstance(data, dict) or type(data.get("exit_code")) is not int or data["exit_code"] not in (0, 1, 2, 3):
        raise _UsageError("The evaluation report must be a JSON object with exit_code 0, 1, 2, or 3.")
    return data

def _validate_common(args: argparse.Namespace, env_map: Mapping[str, str]) -> tuple[str, str]:
    token = env_map.get("GITHUB_TOKEN") or ""
    if not publisher._valid_github_token(token):
        raise _UsageError("A valid GitHub token is required in the GITHUB_TOKEN environment variable.")
    repository = (args.repo or env_map.get("GITHUB_REPOSITORY") or "").strip()
    if (not publisher._valid_repo(repository) or not publisher._positive_int(args.check_app_id)
            or not isinstance(args.timeout, (int, float)) or not math.isfinite(args.timeout) or not 0 < args.timeout <= 3600
            or (args.pr is not None and not publisher._positive_int(args.pr))):
        raise _UsageError("Valid --repo, positive --check-app-id, finite --timeout (0..3600], and optional positive --pr are required.")
    return token, repository

def _validate_check_key(key: str) -> str:
    try:
        return publisher.check_run_name(key)
    except ValueError as exc:
        raise _UsageError(str(exc)) from None

def _build_humax_client(endpoint: str | None, api_key: str | None, *, env_map: Mapping[str, str],
                        github_token: str, timeout: float, transport: Any, required: bool) -> tuple[Client | None, str | None]:
    ep = (endpoint or env_map.get(config.ENV_ENDPOINT) or env_map.get(config.LEGACY_ENV[config.ENV_ENDPOINT]) or "").strip()
    key_raw = api_key if api_key is not None else (env_map.get(config.ENV_KEY) or env_map.get(config.LEGACY_ENV[config.ENV_KEY]))
    key = (key_raw or "").strip()
    if not required and not key and not endpoint:
        return None, None
    if not ep or not key:
        raise _UsageError("Both HUMAX_ENDPOINT (--endpoint) and HUMAX_API_KEY (--api-key) are required for decision lookup.")
    if key == github_token.strip():
        raise _UsageError("A GitHub token cannot be sent to Humax OS. Pass HUMAX_API_KEY, never GITHUB_TOKEN.")
    try:
        cfg = config.build(None, key_raw, ep)
    except HumaxError as exc:
        raise _UsageError(str(exc)) from None
    return Client(cfg, timeout_s=max(1.0, float(timeout)), transport=transport), cfg.api_key

def _lookup_pr_decision(client: Client, task_id: str, *, commit_sha: str, experiment_id: str | None) -> dict[str, Any]:
    """Query commit-level Final check decision first, then fall back to experiment_id (Practice Reject/Defer)."""
    by_commit = client.pr_decision(task_id, commit_sha=commit_sha)
    if isinstance(by_commit, Mapping) and by_commit.get("decision") is not None:
        return dict(by_commit)
    if experiment_id:
        by_exp = client.pr_decision(task_id, commit_sha=commit_sha, experiment_id=experiment_id)
        if isinstance(by_exp, Mapping) and by_exp.get("decision") is not None:
            return dict(by_exp)
        if isinstance(by_commit, Mapping) and by_commit.get("experiment_id") is not None:
            return dict(by_commit)
        return dict(by_exp) if isinstance(by_exp, Mapping) else {}
    return dict(by_commit) if isinstance(by_commit, Mapping) else {}

def _is_must_pass_failure(row: Mapping[str, Any]) -> bool:
    return (row.get("status") == "completed" and row.get("conclusion") == "failure"
            and str((row.get("output") or {}).get("title") or "").startswith("Must-pass "))

def _same_repo_pr(pr: Any, repository: str) -> tuple[int, str] | None:
    if not isinstance(pr, dict) or not publisher._positive_int(pr.get("number")):
        return None
    base, head = (pr.get(k) if isinstance(pr.get(k), dict) else None for k in ("base", "head"))
    base_r = base.get("repo") if base and isinstance(base.get("repo"), dict) else None
    head_r = head.get("repo") if head and isinstance(head.get("repo"), dict) else None
    sha = head.get("sha") if head else None
    if (not isinstance(base_r, dict) or str(base_r.get("full_name", "")).lower() != repository.lower()
            or not isinstance(head_r, dict) or str(head_r.get("full_name", "")).lower() != repository.lower()
            or head_r.get("fork") is not False or not isinstance(sha, str) or not COMMIT_SHA.fullmatch(sha)):
        return None
    return pr["number"], sha.lower()

def _paginate_github(gh: httpx.Client, path: str, *, list_key: str | None, id_key: str, label: str, **params: Any) -> list[dict[str, Any]]:
    items, seen = [], set()
    for page in range(1, publisher.MAX_PAGES + 1):
        resp = publisher._read(gh, path, per_page=publisher.PER_PAGE, page=page, **params)
        data = publisher._json(resp)
        rows = (data.get(list_key) if isinstance(data, dict) else None) if list_key else data
        if not isinstance(rows, list) or len(rows) > publisher.PER_PAGE:
            raise publisher._Failure(f"GitHub returned an invalid {label} page.")
        for row in rows:
            item_id = row.get(id_key) if isinstance(row, dict) else None
            if not publisher._positive_int(item_id) or item_id in seen:
                raise publisher._Failure(f"GitHub {label} pages are incomplete or conflicting.")
            seen.add(item_id)
            items.append(row)
        if "next" not in resp.links and len(rows) < publisher.PER_PAGE:
            return items
    raise publisher._Failure(f"The {label} pagination limit was reached.")

def _read_single_pr(gh: httpx.Client, repository: str, pull_request: int, *, expected_sha: str | None = None) -> tuple[int, str]:
    parsed = _same_repo_pr(publisher._json(publisher._read(gh, f"/repos/{repository}/pulls/{pull_request}")), repository)
    if parsed is None or parsed[0] != pull_request or (expected_sha is not None and parsed[1] != expected_sha.lower()):
        raise _UsageError("GitHub did not confirm a same-repository non-fork pull request at this commit.")
    return parsed

def _list_open_prs(gh: httpx.Client, repository: str) -> tuple[list[tuple[int, str]], int]:
    prs, skipped = [], 0
    for row in _paginate_github(gh, f"/repos/{repository}/pulls", list_key=None, id_key="number", label="pull request", state="open"):
        if same := _same_repo_pr(row, repository):
            prs.append(same)
        else:
            skipped += 1
    return prs, skipped

def _list_pending_checks(gh: httpx.Client, repository: str, commit_sha: str, *, check_app_id: int, check_key: str | None = None) -> list[dict[str, Any]]:
    wanted = publisher.check_run_name(check_key) if check_key else None
    rows = _paginate_github(gh, f"/repos/{repository}/commits/{commit_sha}/check-runs", list_key="check_runs",
                            id_key="id", label="check-run", filter="all", **({"check_name": wanted} if wanted else {}))
    sha_lower = commit_sha.lower()
    owned = [r for r in rows if isinstance(r.get("name"), str) and r["name"].startswith(CHECK_PREFIX)
             and (wanted is None or r["name"] == wanted) and isinstance(r.get("app"), dict)
             and r["app"].get("id") == check_app_id and str(r.get("head_sha") or "").lower() == sha_lower]
    must_pass_by_name = {r["name"]: r for r in owned if _is_must_pass_failure(r)}
    found = []
    for row in owned:
        if row.get("status") != "in_progress":
            continue
        key, parsed = row["name"][len(CHECK_PREFIX):], publisher.parse_check_external_id(row.get("external_id"))
        if parsed is None:
            continue
        try:
            publisher.check_run_name(key)
        except ValueError:
            continue
        found.append({"check_key": key, "task_id": parsed[0], "experiment_id": parsed[1],
                      "check_run_id": row["id"], "details_url": row.get("details_url"),
                      "prior_must_pass_row": must_pass_by_name.get(row["name"])})
    return found

def _inspect_direct_check(gh: httpx.Client, repository: str, commit_sha: str, *, check_key: str,
                          task_id: str, experiment_id: str, check_app_id: int) -> dict[str, Any]:
    name, ext_id = publisher.check_run_name(check_key), publisher.check_external_id(task_id, experiment_id)
    rows = _paginate_github(gh, f"/repos/{repository}/commits/{commit_sha}/check-runs", list_key="check_runs",
                            id_key="id", label="check-run", filter="all", check_name=name)
    matches, mp_row = [], None
    for row in rows:
        if row.get("name") != name:
            continue
        app = row.get("app")
        if not isinstance(app, dict) or not publisher._positive_int(app.get("id")):
            raise publisher._Failure("The matching check run's GitHub App ownership could not be verified.")
        if app["id"] != check_app_id:
            raise publisher._Failure("A check run with this name belongs to a different GitHub App. Refusing to overwrite.")
        if str(row.get("head_sha") or "").lower() != commit_sha.lower():
            raise publisher._Failure("The owned check run refers to another commit.")
        if _is_must_pass_failure(row) and mp_row is None:
            mp_row = row
        if row.get("external_id") == ext_id:
            matches.append(row)
    if len(matches) > 1:
        raise publisher._Failure("More than one owned check run has this identity; no write was attempted.")
    return {"prior_must_pass_row": mp_row, "existing_row": matches[0] if matches else None}

def _run_publish(args: argparse.Namespace, inp: TextIO, out: TextIO, err: TextIO, *,
                 client: Client | None, transport: Any, github_transport: Any, env_map: Mapping[str, str]) -> int:
    gh_token, repository = _validate_common(args, env_map)
    commit_sha = (args.sha or env_map.get("GITHUB_SHA") or "").strip()
    if not COMMIT_SHA.fullmatch(commit_sha):
        raise _UsageError("A valid 40 or 64 character hex --sha (or GITHUB_SHA) is required.")
    if args.comment and (args.pr is None or not publisher._positive_int(args.publisher_id)):
        raise _UsageError("--comment requires both --pr and a positive --publisher-id.")
    data = _read_report(args.result_file, inp)
    rep_task = data["task"].get("id") if isinstance(data.get("task"), Mapping) else None
    rep_exp = data["experiment"].get("id") if isinstance(data.get("experiment"), Mapping) else None
    task_id, exp_id = args.task_id or rep_task, args.experiment_id or rep_exp
    if not isinstance(task_id, str) or not UUID.fullmatch(task_id) or (rep_task and str(rep_task).lower() != task_id.lower()):
        raise _UsageError("A valid matching task UUID is required via --task-id or report task.id.")
    if not isinstance(exp_id, str) or not UUID.fullmatch(exp_id) or (rep_exp and str(rep_exp).lower() != exp_id.lower()):
        raise _UsageError("A valid matching experiment UUID is required via --experiment-id or report experiment.id.")
    check_key = args.check_key or f"task-{task_id.lower()}"
    check_name = _validate_check_key(check_key)

    env_key_raw = args.api_key if args.api_key is not None else (env_map.get(config.ENV_KEY) or env_map.get(config.LEGACY_ENV[config.ENV_KEY]))
    api_key_secret = (env_key_raw or "").strip() or None
    humax_client, own = (None, False)
    if not args.no_decision_lookup:
        humax_client, own = client, client is None
        if own:
            humax_client, api_key_secret = _build_humax_client(
                args.endpoint, args.api_key, env_map=env_map, github_token=gh_token,
                timeout=args.timeout, transport=transport, required=False,
            )

    try:
        try:
            safe_data = _safe_outgoing_result(data, details_url=args.details_url, check_name=check_name,
                                              gh_token=gh_token, api_key=api_key_secret)
        except publisher._Failure as exc:
            comment_out = {"status": "skipped", "comment_id": None, "error": "Check run publication was not confirmed."} if args.comment else None
            payload = {"command": "publish", "repository": repository, "commit_sha": commit_sha.lower(), "check_key": check_key,
                       "check_name": check_name, "task_id": task_id.lower(), "experiment_id": exp_id.lower(), "status": "failed",
                       "check_run_id": None, "check_status": None, "conclusion": None, "category": None,
                       "evaluation_exit_code": data.get("exit_code"), "exit_code": report.UNJUDGED, "error": str(exc),
                       **({"comment": comment_out} if comment_out is not None else {})}
            _emit(payload, [f"Error: {exc}"], as_json=args.json, out=out if args.json else err, secrets=(gh_token, api_key_secret))
            return report.UNJUDGED

        if args.pr is not None:
            try:
                with publisher._github_client(gh_token, github_transport) as gh:
                    _read_single_pr(gh, repository, args.pr, expected_sha=commit_sha)
            except publisher._Failure as exc:
                msg = _scrub(str(exc), gh_token, api_key_secret)
                _emit({"command": "publish", "status": "failed", "exit_code": report.UNJUDGED, "error": msg},
                      [f"Error: {msg}"], as_json=args.json, out=out if args.json else err, secrets=(gh_token, api_key_secret))
                return report.UNJUDGED

        decision = None
        if humax_client is not None:
            try:
                decision = _lookup_pr_decision(humax_client, task_id, commit_sha=commit_sha, experiment_id=exp_id)
            except HumaxError as exc:
                msg = _scrub(f"Humax OS decision lookup failed: {exc}", gh_token, api_key_secret)
                _emit({"command": "publish", "status": "failed", "exit_code": report.UNJUDGED, "error": msg},
                      [f"Error: {msg}"], as_json=args.json, out=out if args.json else err, secrets=(gh_token, api_key_secret))
                return report.UNJUDGED
    finally:
        if own and humax_client is not None:
            humax_client.close()

    res = publisher.publish_check_run(
        data, repository=repository, commit_sha=commit_sha, check_key=check_key, task_id=task_id,
        experiment_id=exp_id, github_token=gh_token, decision=decision, check_app_id=args.check_app_id,
        pull_request=args.pr, details_url=args.details_url, reconcile_only=args.reconcile_only, transport=github_transport,
    )
    comment_out, comment_ok = None, True
    if args.comment:
        if res.status not in CONFIRMED:
            comment_ok, comment_out = False, {"status": "skipped", "comment_id": None, "error": "Check run publication was not confirmed."}
        else:
            try:
                if api_key_secret and publisher._contains_token(report.pr_summary(safe_data), api_key_secret):
                    raise publisher._Failure("The comment payload contains a credential.")
                pub_c = publisher.publish_pr_comment(
                    safe_data, repository=repository, pull_request=args.pr, check_key=check_key,
                    github_token=gh_token, publisher_id=args.publisher_id, reconcile_only=args.reconcile_only, transport=github_transport,
                )
                comment_ok, comment_out = pub_c.status in CONFIRMED, {"status": pub_c.status, "comment_id": pub_c.comment_id, "error": pub_c.error}
            except (publisher._Failure, TypeError, ValueError, KeyError, AttributeError) as exc:
                comment_ok, comment_out = False, {"status": "failed", "comment_id": None, "error": str(exc)}

    category = None
    if res.status in CONFIRMED:
        try:
            category = publisher.resolve_pr_check_state(safe_data, decision=decision).category
        except (TypeError, ValueError):
            category = None
    exit_code = (report.UNJUDGED if (res.status not in CONFIRMED or not comment_ok)
                 else report.OK if (res.check_status == "in_progress" or res.conclusion == "success")
                 else report.REGRESSION if category in FAIL_EXIT_1 else report.UNJUDGED)
    payload = {
        "command": "publish", "repository": repository, "commit_sha": commit_sha.lower(), "check_key": check_key,
        "check_name": check_name, "task_id": task_id.lower(), "experiment_id": exp_id.lower(), "status": res.status,
        "check_run_id": res.check_run_id, "check_status": res.check_status, "conclusion": res.conclusion,
        "category": category, "evaluation_exit_code": res.evaluation_exit_code, "exit_code": exit_code,
        "error": res.error, **({"comment": comment_out} if comment_out is not None else {}),
    }
    lines = [f"Check run {check_name}: {res.status} (status={res.check_status}, conclusion={res.conclusion}, id={res.check_run_id})",
             *([f"Error: {res.error}"] if res.error else [])]
    _emit(payload, lines, as_json=args.json, out=out, secrets=(gh_token, api_key_secret))
    return exit_code

def _run_sync(args: argparse.Namespace, out: TextIO, err: TextIO, *,
              client: Client | None, transport: Any, github_transport: Any, env_map: Mapping[str, str]) -> int:
    gh_token, repository = _validate_common(args, env_map)
    direct = bool(args.task_id or args.experiment_id)
    if sum(bool(x) for x in (direct, args.all_open_prs, args.pr is not None and not direct, bool(args.sha) and not direct)) != 1:
        raise _UsageError("Choose one sync mode: --all-open-prs, --pr <N>, --sha <SHA>, or direct (--sha + --task-id + --experiment-id).")
    if direct:
        if not (args.sha and COMMIT_SHA.fullmatch(args.sha) and args.task_id and UUID.fullmatch(args.task_id)
                and args.experiment_id and UUID.fullmatch(args.experiment_id)):
            raise _UsageError("Direct sync requires valid --sha, --task-id, and --experiment-id.")
        check_key = args.check_key or f"task-{args.task_id.lower()}"
        _validate_check_key(check_key)
    elif args.sha and not COMMIT_SHA.fullmatch(args.sha):
        raise _UsageError("--sha must be a 40 or 64 character hexadecimal SHA.")
    elif args.check_key:
        _validate_check_key(args.check_key)

    api_key_secret, humax_client, own = None, client, client is None
    if own:
        humax_client, api_key_secret = _build_humax_client(
            args.endpoint, args.api_key, env_map=env_map, github_token=gh_token,
            timeout=args.timeout, transport=transport, required=True,
        )
    assert humax_client is not None
    targets, skipped_forks, synced, errors = [], 0, [], 0
    try:
        try:
            with publisher._github_client(gh_token, github_transport) as gh:
                if direct:
                    if args.pr is not None:
                        _read_single_pr(gh, repository, args.pr, expected_sha=args.sha)
                    info = _inspect_direct_check(gh, repository, args.sha.lower(), check_key=check_key,
                                                 task_id=args.task_id.lower(), experiment_id=args.experiment_id.lower(),
                                                 check_app_id=args.check_app_id)
                    existing = info["existing_row"]
                    targets.append({"pull_request": args.pr, "commit_sha": args.sha.lower(), "check_key": check_key,
                                    "task_id": args.task_id.lower(), "experiment_id": args.experiment_id.lower(),
                                    "check_run_id": existing["id"] if existing else None,
                                    "details_url": existing.get("details_url") if existing else None,
                                    "existing_row": existing, "prior_must_pass_row": info["prior_must_pass_row"]})
                else:
                    pr_list, skipped_forks = (_list_open_prs(gh, repository) if args.all_open_prs
                                              else ([_read_single_pr(gh, repository, args.pr)], 0) if args.pr is not None
                                              else ([(None, args.sha.lower())], 0))
                    for pr_num, sha_lower in pr_list:
                        for item in _list_pending_checks(gh, repository, sha_lower, check_app_id=args.check_app_id, check_key=args.check_key):
                            targets.append({"pull_request": pr_num, "commit_sha": sha_lower, **item})
        except publisher._Failure as exc:
            msg = _scrub(str(exc), gh_token, api_key_secret)
            _emit({"command": "sync", "repository": repository, "synced": [], "skipped_forks": skipped_forks,
                   "errors": 1, "exit_code": report.UNJUDGED, "error": msg},
                  [f"Error: {msg}"], as_json=args.json, out=out if args.json else err, secrets=(gh_token, api_key_secret))
            return report.UNJUDGED

        for item in targets:
            base_row = {k: item[k] for k in ("pull_request", "commit_sha", "check_key", "task_id", "experiment_id")}
            if (mp := item.get("prior_must_pass_row")) is not None:
                synced.append({**base_row, "decision": None, "binding_status": None, "adopted_below_bar": False,
                               "status": "reconciled" if args.reconcile_only else "unchanged",
                               "check_run_id": mp["id"], "check_status": "completed", "conclusion": "failure", "error": None})
                continue
            if direct and item.get("existing_row") is None:
                synced.append({**base_row, "decision": None, "binding_status": None, "adopted_below_bar": False,
                               "status": "skipped", "check_run_id": None, "check_status": None, "conclusion": None,
                               "error": "No existing owned check run found for this task and experiment on this commit."})
                continue
            try:
                dec = _lookup_pr_decision(humax_client, item["task_id"], commit_sha=item["commit_sha"], experiment_id=item["experiment_id"])
            except HumaxError as exc:
                errors += 1
                synced.append({**base_row, "decision": None, "binding_status": None, "adopted_below_bar": False,
                               "status": "failed", "check_run_id": item.get("check_run_id"), "check_status": None,
                               "conclusion": None, "error": _scrub(str(exc), gh_token, api_key_secret)})
                continue
            res = publisher.publish_check_run(
                None, repository=repository, commit_sha=item["commit_sha"], check_key=item["check_key"],
                task_id=item["task_id"], experiment_id=item["experiment_id"], github_token=gh_token,
                decision=dec, check_app_id=args.check_app_id, pull_request=item["pull_request"],
                details_url=item.get("details_url"), reconcile_only=args.reconcile_only, transport=github_transport,
            )
            errors += int(res.status not in CONFIRMED)
            synced.append({**base_row, "decision": dec.get("decision"), "binding_status": dec.get("binding_status"),
                           "adopted_below_bar": bool(dec.get("adopted_below_bar")), "status": res.status,
                           "check_run_id": res.check_run_id, "check_status": res.check_status,
                           "conclusion": res.conclusion, "error": res.error})
    finally:
        if own:
            humax_client.close()

    exit_code = report.UNJUDGED if errors else report.OK
    payload = {"command": "sync", "repository": repository, "synced": synced,
               "skipped_forks": skipped_forks, "errors": errors, "exit_code": exit_code}
    lines = [f"Synced {len(synced)} check(s) on {repository} (skipped_forks={skipped_forks}, errors={errors}).",
             *[f"  {s['check_key']} ({s['commit_sha'][:8]}): {s['status']} -> {s['check_status']}/{s['conclusion']}"
               + (f" ({s['error']})" if s.get("error") else "") for s in synced]]
    _emit(payload, lines, as_json=args.json, out=out, secrets=(gh_token, api_key_secret))
    return exit_code

def run(args: argparse.Namespace, *, inp: TextIO, out: TextIO, err: TextIO,
        client: Client | None = None, transport: Any = None, github_transport: Any = None,
        env: Mapping[str, str] | None = None) -> int:
    env_map = env if env is not None else os.environ
    try:
        if args.command == "publish":
            return _run_publish(args, inp, out, err, client=client, transport=transport, github_transport=github_transport, env_map=env_map)
        return _run_sync(args, out, err, client=client, transport=transport, github_transport=github_transport, env_map=env_map)
    except _UsageError as exc:
        print(f"Error: {_scrub(str(exc), env_map.get('GITHUB_TOKEN'))}", file=err)
        return report.USAGE
