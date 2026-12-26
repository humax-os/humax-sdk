"""Publish aggregate evaluation comments and GitHub Check Runs using separate GitHub credentials."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import html
import math
import re
from typing import Any, Literal
from urllib.parse import quote

import httpx

from . import __version__, report
from .client import COMMIT_SHA, UUID
from .report import _markdown, _safe_http_url, _scrub_public_secrets, comment_marker, existing_comment_id, pr_summary

API, MAX_PAGES, PER_PAGE, DEFAULT_CHECK_APP_ID, MAX_CHECK_SUMMARY_BYTES = "https://api.github.com", 100, 100, 15368, 60_000
_REPO_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?/[A-Za-z0-9_.-]{1,100}")
_EXTERNAL_ID_RE = re.compile(r"^humax:v1:([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}):([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$")
_EMAIL_RE, _GRANT_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), re.compile(r"\bfcg_\S+", re.IGNORECASE)
_VALID_DECISIONS, _VALID_BINDINGS = frozenset({None, "adopt", "keep_current", "reject", "defer"}), frozenset({None, "current", "stale", "legacy_unbound"})
_DECISION_KEYS = ("task_id", "commit_sha", "experiment_id", "final_check", "decision", "binding_status", "adopted_below_bar", "bar_version", "decided_at")
_PENDING_TITLES = {
    "defer": ("Pending human decision (deferred)", "Decision deferred; awaiting a recorded decision in Humax OS."),
    "adopt": ("Pending fresh decision (prior Adopt is not current)", "Prior Adopt is not current; awaiting a fresh decision in Humax OS."),
    "keep_current": ("Pending fresh decision (prior Keep current is not current)", "Prior Keep current is not current; awaiting a fresh decision in Humax OS."),
}


@dataclass(frozen=True)
class PublicationResult:
    evaluation_exit_code: int | None
    status: Literal["created", "updated", "unchanged", "reconciled", "failed", "uncertain"]
    comment_id: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class PrCheckState:
    status: Literal["in_progress", "completed"]
    conclusion: Literal["success", "failure"] | None
    title: str
    reason: str
    category: Literal["must_pass_failure", "must_pass_unresolved", "run_error", "adopted", "adopted_below_bar", "keep_current", "rejected", "pending"]
    must_pass_failed: bool = False
    adopted_below_bar: bool = False


@dataclass(frozen=True)
class CheckRunResult:
    evaluation_exit_code: int | None
    status: Literal["created", "updated", "unchanged", "reconciled", "failed", "uncertain"]
    check_run_id: int | None = None
    check_status: Literal["in_progress", "completed"] | None = None
    conclusion: Literal["success", "failure"] | None = None
    error: str | None = None


class _Failure(Exception):
    pass


def _positive_int(value: Any) -> bool:
    return type(value) is int and 0 < value <= 2**63 - 1

def _valid_repo(repository: Any) -> bool:
    return isinstance(repository, str) and bool(_REPO_RE.fullmatch(repository)) and repository.split("/")[1] not in (".", "..")

def _valid_github_token(token: Any) -> bool:
    return isinstance(token, str) and bool(token) and not token.lower().startswith(("aq_", "humax_", "fcg_")) and not any(c.isspace() or ord(c) < 33 or ord(c) > 126 for c in token)

def _github_client(github_token: str, transport: httpx.BaseTransport | None) -> httpx.Client:
    return httpx.Client(
        base_url=API, transport=transport, timeout=15, follow_redirects=False, trust_env=False,
        headers={"Authorization": f"Bearer {github_token}", "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2026-03-10", "User-Agent": f"humax-sdk/{__version__}"},
    )

def _contains_token(text: str, token: str) -> bool:
    return any(v and v in text for v in (token, _markdown(token), html.escape(token), quote(token, safe="")))

def _scrub_check_text(text: str) -> str:
    return _EMAIL_RE.sub("[redacted]", _GRANT_RE.sub("[redacted]", _scrub_public_secrets(text)))

def check_run_name(check_key: str) -> str:
    comment_marker(check_key)
    return f"Humax OS: {check_key}"

def check_external_id(task_id: str, experiment_id: str) -> str:
    if not isinstance(task_id, str) or not UUID.fullmatch(task_id) or not isinstance(experiment_id, str) or not UUID.fullmatch(experiment_id):
        raise ValueError("task_id and experiment_id must be valid UUIDs.")
    return f"humax:v1:{task_id.lower()}:{experiment_id.lower()}"

def parse_check_external_id(external_id: Any) -> tuple[str, str] | None:
    match = _EXTERNAL_ID_RE.fullmatch(external_id) if isinstance(external_id, str) else None
    return (match.group(1).lower(), match.group(2).lower()) if match else None


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        raise _Failure("GitHub returned an invalid response.") from None


def _read(client: httpx.Client, path: str, **params: Any) -> httpx.Response:
    try:
        response = client.get(path, params=params)
    except httpx.TransportError:
        raise _Failure("GitHub could not be read. No publication was confirmed.") from None
    if response.status_code != 200:
        raise _Failure(f"GitHub read failed (HTTP {response.status_code}). No publication was confirmed.")
    return response


def _comment(value: Any, issue_url: str) -> dict[str, Any]:
    if (not isinstance(value, dict) or not _positive_int(value.get("id"))
            or not isinstance(value.get("body"), str) or not isinstance(value.get("user"), dict)
            or not _positive_int(value["user"].get("id"))
            or str(value.get("issue_url", "")).lower() != issue_url.lower()):
        raise _Failure("GitHub returned a comment outside the expected contract.")
    return value


def _comments(client: httpx.Client, path: str, issue_url: str) -> list[dict[str, Any]]:
    comments, seen = [], set()
    for page in range(1, MAX_PAGES + 1):
        response = _read(client, path, per_page=PER_PAGE, page=page)
        values = _json(response)
        if not isinstance(values, list) or len(values) > PER_PAGE:
            raise _Failure("GitHub returned an invalid comment page.")
        for value in values:
            item = _comment(value, issue_url)
            if item["id"] in seen:
                raise _Failure("GitHub comment pages changed during reading. No complete list was confirmed.")
            seen.add(item["id"])
            comments.append(item)
        # Construct each page locally. Never send credentials to a URL from a Link header.
        if "next" not in response.links and len(values) < PER_PAGE:
            return comments
    raise _Failure("The comment pagination limit was reached. No complete list was confirmed.")


def publish_pr_comment(result: dict[str, Any], *, repository: str, pull_request: int, check_key: str,
                       github_token: str, publisher_id: int, reconcile_only: bool = False,
                       transport: httpx.BaseTransport | None = None) -> PublicationResult:
    """Publish once, or reconcile an uncertain earlier write without writing again.

    Supply repository, PR and publisher ID from trusted integration context, never a
    pull-request artifact. Serialize publishers for each repository/PR/check key.
    The evaluation's exit code is retained separately from publication success.
    """
    code = result.get("exit_code") if isinstance(result, dict) else None
    if type(code) is not int or code not in (0, 1, 2, 3):
        return PublicationResult(None, "failed", error="A report with an explicit evaluation exit code is required.")
    try:
        if (not _valid_repo(repository) or not _positive_int(pull_request)
                or not _positive_int(publisher_id) or type(reconcile_only) is not bool):
            raise _Failure("A valid repository, pull request, trusted publisher ID and reconciliation mode are required.")
        if not _valid_github_token(github_token):
            raise _Failure("A separate GitHub repository token is required.")
        is_replay = result.get("kind") == "pr_replay" and isinstance(result.get("pr_replay"), dict)
        subject = result.get("pr_replay") if is_replay else result.get("experiment")
        if code in (0, 1) and (not isinstance(subject, dict) or subject.get("status") != "completed"):
            raise _Failure("A completed experiment report is required for a judged outcome.")
        try:
            body = comment_marker(check_key) + "\n" + pr_summary(result)
        except (TypeError, ValueError, KeyError, AttributeError):
            raise _Failure("The check key or aggregate evaluation report is invalid.") from None
        if github_token in body or _markdown(github_token) in body:
            raise _Failure("The aggregate comment contains the repository credential.")
        repo_path = f"/repos/{repository}"
        issue_url = f"{API}{repo_path}/issues/{pull_request}"
        path = f"{repo_path}/issues/{pull_request}/comments"
        with _github_client(github_token, transport) as client:
            pr = _json(_read(client, f"{repo_path}/pulls/{pull_request}"))
            base = pr.get("base") if isinstance(pr, dict) else None
            base_repo = base.get("repo") if isinstance(base, dict) else None
            if (not isinstance(pr, dict) or type(pr.get("number")) is not int or pr["number"] != pull_request
                    or not isinstance(base_repo, dict) or not isinstance(base_repo.get("full_name"), str)
                    or base_repo["full_name"].lower() != repository.lower()):
                raise _Failure("GitHub did not confirm the intended pull request and repository.")
            comments = _comments(client, path, issue_url)
            chosen = existing_comment_id(comments, key=check_key, author_id=publisher_id)
            if reconcile_only:
                if any(c["id"] == chosen and c["body"] == body for c in comments):
                    return PublicationResult(code, "reconciled", chosen)
                return PublicationResult(code, "uncertain", error="The earlier publication is still unconfirmed. No write was attempted.")
            if chosen is not None:
                current = _comment(_json(_read(client, f"{repo_path}/issues/comments/{chosen}")), issue_url)
                if existing_comment_id([current], key=check_key, author_id=publisher_id) != chosen:
                    raise _Failure("The selected comment's ownership or marker changed. No update was attempted.")
                if current["body"] == body:
                    return PublicationResult(code, "unchanged", chosen)
            method, write_path = ("POST", path) if chosen is None else ("PATCH", f"{repo_path}/issues/comments/{chosen}")
            response = None
            try:
                response = client.request(method, write_path, json={"body": body})
            except httpx.TransportError:
                pass  # A write may have arrived. Reconcile with reads, never repeat it.
            if response is not None and response.status_code in (200, 201):
                try:
                    posted = _comment(_json(response), issue_url)
                    if (existing_comment_id([posted], key=check_key, author_id=publisher_id) == posted["id"]
                            and (chosen is None or chosen == posted["id"]) and posted["body"] == body):
                        return PublicationResult(code, "created" if chosen is None else "updated", posted["id"])
                except _Failure:
                    pass
            elif response is not None and 400 <= response.status_code < 500 and response.status_code != 408:
                raise _Failure(f"GitHub refused publication (HTTP {response.status_code}).")
            try:
                comments = _comments(client, path, issue_url)
                found = existing_comment_id(comments, key=check_key, author_id=publisher_id)
                if any(c["id"] == found and c["body"] == body for c in comments):
                    return PublicationResult(code, "reconciled", found)
            except _Failure:
                pass
            return PublicationResult(code, "uncertain", chosen,
                "Publication may have occurred. Retry with reconcile_only=True. Do not recreate the comment blindly.")
    except _Failure as exc:
        return PublicationResult(code, "uncertain" if reconcile_only is True else "failed", error=str(exc))


# ── PR Check Run State Helper, Allowlist/Scrub, and Publisher ────────────────

def _coerce_result(result: Any) -> dict[str, Any] | None:
    if result is None or isinstance(result, Mapping):
        return None if result is None else dict(result)
    if all(hasattr(result, a) for a in ("exit_code", "experiment", "compare")):
        return {k: getattr(result, k, None) for k in ("exit_code", "experiment", "compare", "compare_error", "reason", "link", "verdict")}
    raise TypeError("result must be a mapping, EvalResult, or None.")

def _must_pass_state(res: Mapping[str, Any]) -> PrCheckState | None:
    if res.get("development_must_pass") is True or res.get("development_check") is not None:
        exp, dev = res.get("experiment"), res.get("development_check")
        code, reason = report.development_outcome(dict(exp) if isinstance(exp, Mapping) else {}, dict(dev) if isinstance(dev, Mapping) else None)
        if code == report.REGRESSION and isinstance(dev, Mapping):
            title = f"Must-pass failure ({dev['failures']} of {dev['cases']} cases failed)"
            return PrCheckState("completed", "failure", title, reason or f"{title}.", "must_pass_failure", must_pass_failed=True)
        if code != report.OK:
            known = isinstance(dev, Mapping) and reason != report.DEVELOPMENT_UNKNOWN and type(dev.get("unresolved")) is int and type(dev.get("cases")) is int
            title = f"Must-pass unresolved ({dev['unresolved']} of {dev['cases']} cases unknown)" if known else "Must-pass check unresolved"
            return PrCheckState("completed", "failure", title, reason or report.DEVELOPMENT_UNKNOWN, "must_pass_unresolved", must_pass_failed=True)
    verdict = res.get("task_verdict")
    if not isinstance(verdict, Mapping):
        return None
    hold = verdict.get("acceptance_reason") == "held_out_required"
    for thresholds in ([t for t in (verdict.get("thresholds") or []) if isinstance(t, Mapping) and t.get("metric") == "must_pass"],
                       [t for s in (verdict.get("slices") or []) if isinstance(s, Mapping) for t in (s.get("thresholds") or []) if isinstance(t, Mapping) and t.get("metric") == "must_pass"]):
        if not thresholds:
            continue
        failed = [t for t in thresholds if (type(t.get("failures")) is int and t["failures"] > 0) or t.get("must_pass_status") == "below"]
        if failed:
            f_tot, n_tot = sum(t["failures"] for t in failed if type(t.get("failures")) is int and t["failures"] > 0), sum(t["cases"] for t in failed if type(t.get("cases")) is int and t["cases"] > 0)
            title = f"Must-pass failure ({f_tot} of {n_tot} cases failed)" if f_tot > 0 and n_tot > 0 else "Must-pass failure"
            return PrCheckState("completed", "failure", title, f"{title}.", "must_pass_failure", must_pass_failed=True)
        if any(t.get("paired_quality_status") == "below" or t.get("status") == "below" for t in thresholds):
            return PrCheckState("completed", "failure", "Must-pass failure (paired answerable cases below bar)", "Must-pass paired answerable cases fell below the signed bar.", "must_pass_failure", must_pass_failed=True)
        unresolved = [t for t in thresholds if (
            any(type(t.get(k)) is int and t[k] > 0 for k in ("unresolved", "uncategorized_cases", "undeclared_category_cases"))
            or type(t.get("cases")) is not int or t["cases"] <= 0 or t.get("must_pass_status") != "meets" or (not hold and t.get("paired_quality_status") != "meets"))]
        if unresolved:
            u_tot, n_tot = sum(t["unresolved"] for t in unresolved if type(t.get("unresolved")) is int and t["unresolved"] > 0), sum(t["cases"] for t in unresolved if type(t.get("cases")) is int and t["cases"] > 0)
            title = f"Must-pass unresolved ({u_tot} of {n_tot} cases unknown)" if u_tot > 0 and n_tot > 0 else "Must-pass check unresolved"
            return PrCheckState("completed", "failure", title, f"{title}.", "must_pass_unresolved", must_pass_failed=True)
    return None

def _structural_error_state(res: Mapping[str, Any]) -> PrCheckState | None:
    code, exp, verdict = res.get("exit_code"), res.get("experiment"), res.get("task_verdict")
    if type(code) is not int or code not in (0, 1, 2, 3) or code == report.USAGE:
        return PrCheckState("completed", "failure", "Evaluation could not be judged", "Evaluation did not produce a valid outcome.", "run_error")
    if not isinstance(exp, Mapping) or exp.get("status") != "completed":
        return PrCheckState("completed", "failure", "Evaluation failed", f"Experiment did not complete (status: {exp.get('status') if isinstance(exp, Mapping) else 'missing'}).", "run_error")
    if (exp.get("purpose") == "judge_labels" or exp.get("pass_rate_hidden") is True
            or res.get("purpose") == "judge_labels" or res.get("pass_rate_hidden") is True):
        return PrCheckState("completed", "failure", "Evaluation could not be judged", "Judge-labelling runs cannot be judged against a bar.", "run_error")
    if res.get("task") is not None and verdict is None:
        return PrCheckState("completed", "failure", "Evaluation could not be judged", "Task verdict could not be verified.", "run_error")
    if verdict is not None and (not isinstance(verdict, Mapping) or verdict.get("experiment_id") != exp.get("id")
                                or type(verdict.get("bar_version")) is not int or verdict["bar_version"] < 1
                                or verdict.get("status") not in ("meets", "below", "unknown")):
        return PrCheckState("completed", "failure", "Evaluation could not be judged", "Task verdict is non-evaluable or invalid.", "run_error")
    return None

def _post_must_pass_error_state(res: Mapping[str, Any]) -> PrCheckState | None:
    code, exp, cmp, verdict = res.get("exit_code"), res.get("experiment"), res.get("compare"), res.get("task_verdict")
    s = exp.get("summary") if isinstance(exp, Mapping) and isinstance(exp.get("summary"), Mapping) else {}
    def bad_scorers(obj: Mapping[str, Any]) -> bool:
        return any(isinstance(sc, Mapping) and ((sc.get("pending") or 0) > 0 or (sc.get("errors") or 0) > 0) for sc in (obj.get("scorers") or []))
    if (bad_scorers(s) or (s.get("not_run") or 0) > 0 or (s.get("rows_not_run") or 0) > 0
            or not _positive_int(s.get("rows")) or not _positive_int(s.get("ok"))
            or (code == report.UNJUDGED and ((s.get("target_errors") or 0) + (s.get("timeouts") or 0) > 0))):
        return PrCheckState("completed", "failure", "Evaluation failed", "Experiment had incomplete scoring, scorer errors, or task errors.", "run_error")
    bad_cmp = bool(res.get("compare_error"))
    if isinstance(cmp, Mapping):
        base = cmp.get("base")
        base_s = base.get("summary") if isinstance(base, Mapping) and isinstance(base.get("summary"), Mapping) else {}
        sc_cmp = cmp.get("slice_compare")
        bad_cmp = (bad_cmp or cmp.get("matched_rows") == 0
                   or (base is not None and (not isinstance(base, Mapping) or base.get("status") != "completed" or bad_scorers(base_s)))
                   or (isinstance(cmp.get("scorers"), list) and not any(isinstance(sc, Mapping) and sc.get("status") == "compared" for sc in cmp["scorers"]))
                   or (isinstance(sc_cmp, Mapping) and (sc_cmp.get("slice_metadata_status", "valid") != "valid" or bool(sc_cmp.get("missing_dimensions")))))
    bad_slice = isinstance(verdict, Mapping) and verdict.get("slice_metadata_status", "valid") != "valid"
    non_task_unjudged = code == report.UNJUDGED and (verdict is None or report.task_outcome(dict(exp), dict(verdict))[0] != report.UNJUDGED)
    if bad_cmp or bad_slice or non_task_unjudged:
        return PrCheckState("completed", "failure", "Evaluation could not be judged", "Comparison or task verdict is non-evaluable or invalid.", "run_error")
    return None

def _decision_state(decision: Mapping[str, Any] | None, res: Mapping[str, Any] | None) -> PrCheckState:
    if decision is None:
        kind, binding, below = None, None, False
    elif not isinstance(decision, Mapping):
        raise TypeError("decision must be a mapping or None.")
    else:
        kind, binding, below = decision.get("decision"), decision.get("binding_status"), decision.get("adopted_below_bar", False)
        if kind not in _VALID_DECISIONS or binding not in _VALID_BINDINGS or type(below) is not bool:
            raise ValueError("Invalid decision, binding_status, or adopted_below_bar value.")
    if kind == "adopt" and binding == "current":
        return (PrCheckState("completed", "success", "Adopted below the bar", "Decision recorded: Adopted below the bar.", "adopted_below_bar", adopted_below_bar=True)
                if below else PrCheckState("completed", "success", "Adopted", "Decision recorded: Adopted.", "adopted"))
    if kind == "keep_current" and binding == "current":
        return PrCheckState("completed", "failure", "Kept current version", "Decision recorded: Keep current.", "keep_current")
    if kind == "reject":
        return PrCheckState("completed", "failure", "Rejected", "Decision recorded: Reject.", "rejected")
    if kind in _PENDING_TITLES:
        return PrCheckState("in_progress", None, *_PENDING_TITLES[kind], "pending")
    if res and (res.get("task_verdict") or {}).get("status") == "below":
        return PrCheckState("in_progress", None, "Pending human decision (below bar)", "Candidate is below the signed bar; awaiting a recorded decision in Humax OS.", "pending")
    if res and (res.get("compare") or {}).get("verdict") == "regression":
        return PrCheckState("in_progress", None, "Pending human decision (regression)", "Paired comparison found a regression; awaiting a recorded decision in Humax OS.", "pending")
    return PrCheckState("in_progress", None, "Pending human decision", "Awaiting a recorded decision in Humax OS.", "pending")

def resolve_pr_check_state(result: Mapping[str, Any] | Any | None = None, *,
                           decision: Mapping[str, Any] | None = None,
                           prior_must_pass_failed: bool = False) -> PrCheckState:
    """Resolve the canonical GitHub Check Run state from an evaluation report and/or recorded decision."""
    if type(prior_must_pass_failed) is not bool:
        raise ValueError("prior_must_pass_failed must be a bool.")
    dec_state, res = _decision_state(decision, None), _coerce_result(result)
    if res is not None:
        if (err := _structural_error_state(res)) is not None:
            return err
        if (mp := _must_pass_state(res)) is not None:
            return mp
    if prior_must_pass_failed:
        return PrCheckState("completed", "failure", "Must-pass failure (new commit required)",
                            "Must-pass failure: a new commit fixing the must-pass cases is required.", "must_pass_failure", must_pass_failed=True)
    return (_post_must_pass_error_state(res) or _decision_state(decision, res)) if res is not None else dec_state

def _plain(v: Any) -> Any:
    if isinstance(v, list):
        return [_plain(x) for x in v if not isinstance(x, (dict, list))]
    return v if v is None or type(v) in (str, int, bool) or (type(v) is float and math.isfinite(v)) else None

def _project(obj: Any, keys: tuple[str, ...], nested: Mapping[str, Any] = ()) -> dict[str, Any]:
    return {**{k: _plain(obj[k]) for k in keys if k in obj}, **{k: fn(obj[k]) for k, fn in (nested.items() if isinstance(nested, Mapping) else ()) if k in obj}} if isinstance(obj, Mapping) else {}

def _allowlist_result(res: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only allowlisted aggregate fields before rendering a public GitHub Check Run."""
    def exp_f(e: Any) -> dict[str, Any] | None:
        if not isinstance(e, Mapping):
            return None
        hidden = e.get("purpose") == "judge_labels" or e.get("pass_rate_hidden") is True
        s = _project(e.get("summary"), ("rows", "attempts", "ok", "target_errors", "timeouts", "not_run", "rows_not_run", "rows_with_errors"),
                     {"scorers": lambda xs: [{**_project(x, ("scorer_id", "name", "mean", "pass_rate", "errors", "pending", "scored", "rows_scored", "not_applicable")),
                                              **({"mean": None, "pass_rate": None} if hidden else {})} for x in (xs or []) if isinstance(x, Mapping)]})
        return {**_project(e, ("id", "agent_id", "dataset_id", "dataset_version", "dataset_version_id", "repeats", "name", "status", "stop_reason", "purpose", "pass_rate_hidden")),
                "target": _project(e.get("target"), ("kind", "agent_id", "commit_sha", "budget_scope", "request_limit")),
                "scorers": [_project(x, ("id", "name")) for x in e.get("scorers") or [] if isinstance(x, Mapping)], "summary": s,
                "progress": _project(e.get("progress"), ("total", "finished", "row_scope", "include_rejected"), {
                    "planning": lambda x: _project(x, ("text",)),
                    "http_check": lambda hc: {"requests": [None] * len(hc["requests"])} if isinstance(hc, Mapping) and isinstance(hc.get("requests"), list) else {},
                })}
    def sc_f(sc: Any) -> dict[str, Any]:
        return _project(sc, ("scorer_id", "name", "status", "note", "base_mean", "candidate_mean", "difference", "improved", "regressed", "unchanged", "excluded", "verdict", "alpha_regression"),
                        {"interval": lambda iv: _project(iv, ("lower", "upper", "alpha", "method"))})
    def tv_f(v: Any) -> dict[str, Any]:
        return _project(v, ("status", "bar_version", "experiment_id", "acceptance_reason", "aggregate_status", "slice_metadata_status", "dimension", "value", "cases", "reason", "adoptable", "too_few_questions"), {
            "thresholds": lambda ts: [_project(t, ("metric", "value", "scorer_id", "scorer", "category", "status", "observed", "bound", "basis", "cases", "failures", "unresolved", "must_pass_status", "paired_quality_status", "reason", "uncategorized_cases", "undeclared_category_cases", "cost_is_lower_bound", "cost_status", "too_few_questions"),
                                               {"resource_bound": lambda rb: _project(rb, ("eligible", "cost_ceiling_usd", "cost_runs_before_ceiling", "cost_requests_before_ceiling", "cost_scopes"))}) for t in (ts or []) if isinstance(t, Mapping)],
            "requirements": lambda rs: [_project(r, ("code", "status", "issue")) for r in (rs or []) if isinstance(r, Mapping)],
            "adopt_waits_for": lambda ws: [_project(w, ("scorer_id", "name", "scorer_name", "reason", "status")) for w in (ws or []) if isinstance(w, Mapping)],
            "worst_slice": lambda w: _project(w, ("dimension", "value", "status")) if isinstance(w, Mapping) else None,
            "slices": lambda ss: [tv_f(s) for s in (ss or []) if isinstance(s, Mapping) and s.get("status") != "meets"],
        })
    out = {**_project(res, ("exit_code", "reason", "verdict", "link", "purpose", "pass_rate_hidden")), "experiment": exp_f(res.get("experiment"))}
    if (out.get("purpose") == "judge_labels" or out.get("pass_rate_hidden") is True) and isinstance(out.get("experiment"), dict):
        out["experiment"]["pass_rate_hidden"] = True
        for sc in out["experiment"].get("summary", {}).get("scorers") or []:
            sc["mean"] = sc["pass_rate"] = None
    if isinstance(res.get("task"), Mapping):
        out["task"] = _project(res["task"], ("id", "name", "agent_id", "dataset_id"))
    if isinstance(res.get("task_verdict"), Mapping):
        out["task_verdict"] = tv_f(res["task_verdict"])
    if isinstance(res.get("compare"), Mapping):
        cmp = res["compare"]
        out["compare"] = {**_project(cmp, ("matched_rows", "verdict", "decision", "note", "driven_by"), {
            "base": exp_f, "candidate": exp_f, "scorers": lambda ss: [sc_f(s) for s in (ss or []) if isinstance(s, Mapping)],
            "slice_compare": lambda sc: _project(sc, ("dimensions", "missing_dimensions", "tested", "comparisons", "alpha_improvement", "alpha_regression", "min_difference", "discordance", "discordance_source", "slice_metadata_status", "verdict"),
                                                 {"slices": lambda ss: [_project(e, ("dimension", "value", "rows", "units", "clusters", "min_difference", "result", "driven_by"), {"scorers": lambda xs: [sc_f(x) for x in (xs or []) if isinstance(x, Mapping)]}) for e in (ss or []) if isinstance(e, Mapping)]}),
        }), **report.repeat_metadata(dict(cmp))}
    if isinstance(res.get("slice_rule"), Mapping):
        out["slice_rule"] = _project(res["slice_rule"], ("dimensions", "min_difference"))
    if res.get("development_must_pass") is True or res.get("development_check") is not None:
        out["development_must_pass"], obs = True, res.get("development_check")
        dc, dr = report.development_outcome(out["experiment"] or {}, dict(obs) if isinstance(obs, Mapping) else None)
        out["development_check"] = (_project(obs, ("kind", "release_acceptance", "experiment_id", "dataset_id", "dataset_version", "dataset_version_id", "dataset_rows", "repeats", "row_scope", "status", "cases", "failures", "unresolved", "bound", "failed_rows", "unknown_rows", "reason"),
                                             {"scorers": lambda ss: [_project(sc, ("scorer_id", "cases", "failures", "unresolved", "bound")) for sc in (ss or []) if isinstance(sc, Mapping)]})
                                    if isinstance(obs, Mapping) and (dc != report.UNJUDGED or dr != report.DEVELOPMENT_UNKNOWN) else None)
        out["reason"] = None
        for side in (out["experiment"], (out.get("compare") or {}).get("base"), (out.get("compare") or {}).get("candidate")):
            if isinstance(side, dict):
                side["name"], side["stop_reason"] = "Development experiment", None
    return out

def _sanitize_tree(value: Any, token: str) -> Any:
    if isinstance(value, str):
        if _contains_token(value, token):
            raise _Failure("The check run payload contains the repository credential.")
        return _scrub_check_text(value)
    if isinstance(value, dict):
        if any(isinstance(k, str) and _contains_token(k, token) for k in value) or (isinstance(value.get("link"), str) and _contains_token(value["link"], token)):
            raise _Failure("The check run payload contains the repository credential.")
        return {k: (v if k == "link" else _sanitize_tree(v, token)) for k, v in value.items()}
    return [_sanitize_tree(v, token) for v in value] if isinstance(value, list) else value

def _preserved_eval_body(existing_summary: Any) -> str | None:
    if not isinstance(existing_summary, str) or not existing_summary.strip():
        return None
    if "## Humax OS " in existing_summary:
        return existing_summary[existing_summary.index("## Humax OS "):].strip()
    if "<!-- humax-eval-body -->" in existing_summary:
        tail = existing_summary.split("<!-- humax-eval-body -->", 1)[1].strip()
        return ("<!-- humax-eval-body -->\n" + tail) if tail else None
    if not existing_summary.startswith("**"):
        return "<!-- humax-eval-body -->\n" + existing_summary.strip()
    return existing_summary[existing_summary.index("[Open evaluation]("):].strip() if "[Open evaluation](" in existing_summary else None

def _bounded_summary(header: str, body: str | None) -> str:
    if not body:
        return _scrub_check_text(header) + "\n"
    full = _scrub_check_text(header + "\n\n" + body) + "\n"
    if len(full.encode("utf-8")) <= MAX_CHECK_SUMMARY_BYTES:
        return full
    suffix = "\n\n...(truncated)\n"
    prefix = _scrub_check_text(header) + "\n\n"
    budget = max(0, MAX_CHECK_SUMMARY_BYTES - len((prefix + suffix).encode("utf-8")))
    cut = _scrub_check_text(body).encode("utf-8")[:budget].decode("utf-8", errors="ignore").rstrip()
    return prefix + cut + suffix

def _render_check_summary(state: PrCheckState, safe_result: dict[str, Any] | None,
                          safe_decision: dict[str, Any] | None, safe_url: str | None) -> str:
    parts = [f"**{state.title}**", state.reason]
    if safe_decision and safe_decision.get("decision") is not None:
        meta = [m for m in (f"bar v{safe_decision['bar_version']}" if type(safe_decision.get("bar_version")) is int else "",
                            f"binding: {safe_decision['binding_status']}" if safe_decision.get("binding_status") else "",
                            f"decided at {safe_decision['decided_at']}" if isinstance(safe_decision.get("decided_at"), str) else "") if m]
        if meta:
            parts.append(" · ".join(meta))
    rendered = ""
    if safe_result is not None:
        raw_cmp = safe_result.get("compare")
        if state.category != "run_error" and isinstance(raw_cmp, Mapping) and raw_cmp and not isinstance(raw_cmp.get("base"), Mapping):
            raise _Failure("The aggregate evaluation report is invalid.")
        try:
            rendered = pr_summary(safe_result).strip()
        except (TypeError, ValueError, KeyError, AttributeError):
            if state.category != "run_error":
                raise _Failure("The aggregate evaluation report is invalid.") from None
        if rendered:
            parts.append(rendered)
    if safe_url and (safe_result is None or safe_result.get("development_must_pass") is True or not rendered):
        parts.append(f"[Open evaluation]({safe_url})")
    return _scrub_check_text("\n\n".join(parts)) + "\n"

def _check_matches(row: Any, wanted: Mapping[str, Any]) -> bool:
    out = row.get("output") if isinstance(row, Mapping) and isinstance(row.get("output"), Mapping) else {}
    return (isinstance(row, Mapping) and row.get("status") == wanted["status"] and row.get("conclusion") == wanted.get("conclusion")
            and row.get("external_id") == wanted["external_id"] and out.get("title") == wanted["output"]["title"]
            and out.get("summary") == wanted["output"]["summary"] and ("details_url" not in wanted or row.get("details_url") == wanted["details_url"]))

def _read_owned_check_run(client: httpx.Client, repository: str, commit_sha: str, *,
                          name: str, external_id: str, check_app_id: int) -> dict[str, Any] | None:
    matches, seen = [], set()
    for page in range(1, MAX_PAGES + 1):
        response = _read(client, f"/repos/{repository}/commits/{commit_sha}/check-runs", check_name=name, filter="all", per_page=PER_PAGE, page=page)
        rows = data.get("check_runs") if isinstance(data := _json(response), dict) else None
        if not isinstance(rows, list) or len(rows) > PER_PAGE:
            raise _Failure("GitHub returned an invalid check-runs page.")
        for row in rows:
            if not isinstance(row, dict) or not _positive_int(row.get("id")) or row["id"] in seen:
                raise _Failure("GitHub check-run pages are incomplete or conflicting.")
            seen.add(row["id"])
            if row.get("name") != name:
                continue
            app = row.get("app")
            if not isinstance(app, dict) or not _positive_int(app.get("id")):
                raise _Failure("The matching check run's GitHub App ownership could not be verified.")
            if app["id"] != check_app_id:
                raise _Failure("A check run with this name belongs to a different GitHub App. Refusing to overwrite.")
            if str(row.get("head_sha") or "").lower() != commit_sha.lower():
                raise _Failure("The owned check run refers to another commit.")
            if row.get("external_id") == external_id:
                matches.append(row)
        if "next" not in response.links and len(rows) < PER_PAGE:
            if len(matches) > 1:
                raise _Failure("More than one owned check run has this identity; no write was attempted.")
            return matches[0] if matches else None
    raise _Failure("The check-run pagination limit was reached. No complete list was confirmed.")

def _submit_check_run(client: httpx.Client, repository: str, sha_lower: str, current: dict[str, Any] | None, *,
                      name: str, external_id: str, check_app_id: int, wanted: Mapping[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    method, write_path = ("POST", f"/repos/{repository}/check-runs") if current is None else ("PATCH", f"/repos/{repository}/check-runs/{current['id']}")
    response = None
    try:
        response = client.request(method, write_path, json={"name": name, "head_sha": sha_lower, **wanted} if current is None else wanted)
    except httpx.TransportError:
        pass  # A write may have arrived. Reconcile with reads, never repeat it.
    if response is not None and response.status_code in (200, 201):
        try:
            posted = _json(response)
        except _Failure:
            posted = None
        app = posted.get("app") if isinstance(posted, dict) else None
        if isinstance(app, dict) and _positive_int(app.get("id")) and app["id"] != check_app_id:
            raise _Failure("GitHub wrote the check run under a different GitHub App than check_app_id.")
        if (isinstance(posted, dict) and _positive_int(posted.get("id")) and posted.get("name") == name
                and str(posted.get("head_sha") or "").lower() == sha_lower and isinstance(app, dict)
                and app.get("id") == check_app_id and (current is None or posted["id"] == current["id"]) and _check_matches(posted, wanted)):
            return posted, False
    elif response is not None and 400 <= response.status_code < 500 and response.status_code != 408:
        raise _Failure(f"GitHub refused check run publication (HTTP {response.status_code}).")
    try:
        found = _read_owned_check_run(client, repository, sha_lower, name=name, external_id=external_id, check_app_id=check_app_id)
        if _check_matches(found, wanted) and (current is None or found["id"] == current["id"]):
            return found, True
    except _Failure:
        pass
    return None, True

def publish_check_run(
    result: Mapping[str, Any] | Any | None, *, repository: str, commit_sha: str, check_key: str,
    task_id: str, experiment_id: str | None = None, github_token: str,
    decision: Mapping[str, Any] | None = None, check_app_id: int = DEFAULT_CHECK_APP_ID,
    pull_request: int | None = None, details_url: str | None = None, reconcile_only: bool = False,
    prior_must_pass_failed: bool = False, transport: httpx.BaseTransport | None = None,
) -> CheckRunResult:
    """Create or update one owned GitHub Check Run with single-write + read-only reconciliation."""
    try:
        raw_result = _coerce_result(result)
    except TypeError as exc:
        return CheckRunResult(None, "failed", error=str(exc))
    code = raw_result.get("exit_code") if raw_result is not None else None
    if raw_result is not None and (type(code) is not int or code not in (0, 1, 2, 3)):
        return CheckRunResult(None, "failed", error="A report with an explicit evaluation exit code is required.")
    try:
        if (not _valid_repo(repository) or not isinstance(commit_sha, str) or not COMMIT_SHA.fullmatch(commit_sha)
                or not _positive_int(check_app_id) or type(reconcile_only) is not bool or type(prior_must_pass_failed) is not bool
                or (pull_request is not None and not _positive_int(pull_request)) or not _valid_github_token(github_token)):
            raise _Failure("Valid repository, commit_sha, check_app_id, reconciliation mode and separate GitHub token are required.")
        raw_exp = raw_result.get("experiment") if raw_result and isinstance(raw_result.get("experiment"), Mapping) else None
        exp_res = raw_exp.get("id") if raw_exp else None
        task_res = raw_result["task"].get("id") if raw_result and isinstance(raw_result.get("task"), Mapping) else None
        if (experiment_id and exp_res and str(experiment_id).lower() != str(exp_res).lower()) or (task_res and str(task_res).lower() != str(task_id).lower()):
            raise _Failure("task_id or experiment_id does not match the report.")
        exp_sha = raw_exp["target"].get("commit_sha") if raw_exp and isinstance(raw_exp.get("target"), Mapping) else None
        if exp_sha is not None and (not isinstance(exp_sha, str) or exp_sha.lower() != commit_sha.lower()):
            raise _Failure("experiment commit_sha does not match commit_sha.")
        resolved_exp = experiment_id if experiment_id is not None else exp_res
        try:
            name, external_id = check_run_name(check_key), check_external_id(task_id, resolved_exp or "")
        except ValueError as exc:
            raise _Failure(str(exc)) from None
        if decision is not None and not isinstance(decision, Mapping):
            raise _Failure("decision must be a mapping or None.")
        safe_decision = {k: decision[k] for k in _DECISION_KEYS if k in decision} if decision is not None else None
        if safe_decision is not None and (
            (safe_decision.get("task_id") is not None and str(safe_decision["task_id"]).lower() != task_id.lower())
            or (safe_decision.get("commit_sha") is not None and str(safe_decision["commit_sha"]).lower() != commit_sha.lower())
            or (safe_decision.get("commit_sha") is None and safe_decision.get("experiment_id") is not None and str(safe_decision["experiment_id"]).lower() != resolved_exp.lower())):
            raise _Failure("decision identity does not match task_id, commit_sha, or experiment_id.")
        safe_result = _sanitize_tree(_allowlist_result(raw_result), github_token) if raw_result is not None else None
        raw_url = details_url if details_url is not None else (safe_result.get("link") if safe_result else None)
        if isinstance(raw_url, str) and _contains_token(raw_url, github_token):
            raise _Failure("The check run details_url contains the repository credential.")
        safe_url = _safe_http_url(raw_url)
        safe_url = safe_url if safe_url is not None and _scrub_check_text(safe_url) == safe_url else None
        if safe_result is not None:
            safe_result["link"] = safe_url
        try:
            state = resolve_pr_check_state(safe_result, decision=safe_decision, prior_must_pass_failed=prior_must_pass_failed)
        except (TypeError, ValueError) as exc:
            raise _Failure(str(exc)) from None
        title, summary = _scrub_check_text(state.title), _render_check_summary(state, safe_result, safe_decision, safe_url)
        if len(summary.encode("utf-8")) > MAX_CHECK_SUMMARY_BYTES or any(_contains_token(t, github_token) for t in (name, title, summary, safe_url or "")):
            raise _Failure("The check run payload is oversized or contains the repository credential.")
        sha_lower, repo_path = commit_sha.lower(), f"/repos/{repository}"
        with _github_client(github_token, transport) as client:
            if pull_request is not None:
                pr = _json(_read(client, f"{repo_path}/pulls/{pull_request}"))
                base_r = (pr.get("base") or {}).get("repo") if isinstance(pr, dict) and isinstance(pr.get("base"), dict) else None
                head = pr.get("head") if isinstance(pr, dict) and isinstance(pr.get("head"), dict) else None
                head_r = head.get("repo") if isinstance(head, dict) and isinstance(head.get("repo"), dict) else None
                if (not isinstance(pr, dict) or type(pr.get("number")) is not int or pr["number"] != pull_request
                        or not isinstance(base_r, dict) or str(base_r.get("full_name", "")).lower() != repository.lower()
                        or not isinstance(head_r, dict) or str(head_r.get("full_name", "")).lower() != repository.lower()
                        or head_r.get("fork") is not False or str(head.get("sha", "")).lower() != sha_lower):
                    raise _Failure("GitHub did not confirm a same-repository pull request at this commit.")
            current = _read_owned_check_run(client, repository, sha_lower, name=name, external_id=external_id, check_app_id=check_app_id)
            if (raw_result is None and current is not None and current.get("status") == "completed"
                    and current.get("conclusion") == "failure" and str((current.get("output") or {}).get("title") or "").startswith("Must-pass ")):
                return CheckRunResult(code, "reconciled" if reconcile_only else "unchanged", current["id"], "completed", "failure")
            if raw_result is None and current is not None and current.get("status") == "in_progress" and state.status == "in_progress":
                if safe_decision is None or safe_decision.get("decision") is None:
                    return CheckRunResult(code, "reconciled" if reconcile_only else "unchanged", current["id"], "in_progress", None)
                if prev := _preserved_eval_body((current.get("output") or {}).get("summary")):
                    if _contains_token(prev, github_token):
                        raise _Failure("The check run payload contains the repository credential.")
                    header = _render_check_summary(state, None, safe_decision, None).strip()
                    summary = _bounded_summary(header, prev + (f"\n\n[Open evaluation]({safe_url})" if safe_url and safe_url not in prev else ""))
                    if _contains_token(summary, github_token):
                        raise _Failure("The check run payload contains the repository credential.")
            wanted: dict[str, Any] = {"status": state.status, "external_id": external_id, "output": {"title": title, "summary": summary},
                                      **({"conclusion": state.conclusion} if state.status == "completed" else {}), **({"details_url": safe_url} if safe_url is not None else {})}
            if reconcile_only or _check_matches(current, wanted):
                return (CheckRunResult(code, "reconciled" if reconcile_only else "unchanged", current["id"], state.status, state.conclusion) if _check_matches(current, wanted)
                        else CheckRunResult(code, "uncertain", current["id"] if current else None, error="The earlier check run publication is still unconfirmed. No write was attempted."))
            originally_existing, target_row, uncertain = current is not None, current, False
            if current is None and state.status == "completed" and state.conclusion == "success":
                probe = {"status": "in_progress", "external_id": external_id,
                         "output": {"title": "Verifying check publisher", "summary": "Publisher ownership is being verified before completing this check."},
                         **({"details_url": safe_url} if safe_url is not None else {})}
                target_row, uncertain = _submit_check_run(client, repository, sha_lower, None, name=name, external_id=external_id, check_app_id=check_app_id, wanted=probe)
                if target_row is None:
                    return CheckRunResult(code, "uncertain", None, error="Check run publication may have occurred. Retry with reconcile_only=True. Do not recreate the check run blindly.")
            final, final_uncertain = _submit_check_run(client, repository, sha_lower, target_row, name=name, external_id=external_id, check_app_id=check_app_id, wanted=wanted)
            if final is None:
                return CheckRunResult(code, "uncertain", target_row["id"] if target_row else None, error="Check run publication may have occurred. Retry with reconcile_only=True. Do not recreate the check run blindly.")
            return CheckRunResult(code, "reconciled" if (uncertain or final_uncertain) else ("updated" if originally_existing else "created"), final["id"], state.status, state.conclusion)
    except _Failure as exc:
        return CheckRunResult(code, "uncertain" if reconcile_only is True else "failed", error=str(exc))
