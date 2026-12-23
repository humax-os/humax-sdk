"""The ``humax`` command (``aq`` is an older name for it). ``humax eval run`` starts an experiment in Humax OS the way the app does, waits and judges it.

    humax eval run --dataset questions --target my-agent --compare-to current --fail-on regression

``humax evidence verify`` checks a signed evidence pack offline (``evidence.py``).

The target is a connected agent. Humax OS runs it in your AWS account, with the
prompt or model you override, and scores it with the scorers saved in Humax OS. See
``report.py`` for the exit codes.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import threading
from typing import Any, TextIO

from . import __version__, doctor, eval_exports, evidence, mcp, pr_check, promptfoo, report
from .client import UUID, Client
from .config import build
from .errors import HumaxError
from .evals import resolve_plan
from .fingerprints import MAX_PROMPT_CHARS, check_prompt

AGENT_TARGET_KINDS = {
    "agentcore_runtime": "agentcore",
    "bedrock_agent": "bedrock_agent",
    "azure_foundry_agent": "azure_foundry_agent",
    "gcp_agent_engine": "gcp_agent_engine",
    "http": "http",
}
JUDGE_BUDGET_KINDS = frozenset({"azure_foundry_agent", "gcp_agent_engine"})
_MAX_PROMPT_FILE_BYTES = MAX_PROMPT_CHARS * 4 + 1024
_OUTPUT_ERROR_REASON = "One or more report outputs could not be written."


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="humax", description="Run Humax OS evaluations from your terminal or CI.")
    p.add_argument("--version", action="version", version=f"humax-sdk {__version__}")
    sub = p.add_subparsers(dest="group", required=True)
    ev = sub.add_parser("eval", help="Run evaluations.").add_subparsers(dest="command", required=True)
    run = ev.add_parser("run", help="Run a dataset against a connected agent and judge the result.",
                        description="Needs HUMAX_API_KEY and HUMAX_ENDPOINT. The key needs the scopes datasets:read, "
                                    "scorers:read, agents:read, experiments:read and experiments:write.")
    run.add_argument("--dataset", required=True, help="Dataset name or ID.")
    run.add_argument("--target", required=True, help="Name of a connected agent.")
    run.add_argument("--compare-to", help="Experiment ID, exact experiment name, or current.")
    run.add_argument("--task", help="Task name or ID on the selected agent and dataset. "
                     "Gate on its signed bar: below exits 1; unresolved exits 3.")
    run.add_argument("--development-must-pass", action="store_true", help="Fail on any frozen development must-pass failure. "
                     "Unresolved cases exit 3. This is not release acceptance and cannot be combined with --task.")
    run.add_argument("--fail-on", choices=["regression"], help="Exit 1 when the comparison finds a regression.")
    run.add_argument("--fail-on-slice", action="append", default=[], metavar="DIMENSION",
                     help="With --fail-on regression: also exit 1 when the comparison finds a regression in any slice "
                     "of this slice dimension, such as language. Repeat for more. Slices too small to tell are "
                     "listed, never a pass or a fail.")
    run.add_argument("--slice-min-difference", type=float, metavar="D",
                     help="With --fail-on-slice: the smallest slice difference worth catching, above 0 and at most 1. "
                     "A slice that cannot show it is too small to tell. Default: any clear difference.")
    run.add_argument("--scorer", action="append", default=[], help="Scorer name or ID. Repeat for more. "
                     "Default: the scorers of the --compare-to experiment.")
    run.add_argument("--dataset-version", type=int, help="Default: the version of the --compare-to experiment, else the latest.")
    run.add_argument("--row-scope", choices=["all", "development", "held_out"], default=None,
                     help="Which dataset rows to run. Default: all, or development for HTTP checks.")
    run.add_argument("--repeats", type=int, help="Default: the repeats of the --compare-to experiment, else 1.")
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument("--budget", required=True, help="Combined budget for supported targets, or judge-only allowance "
                     "with --http-pr-check or Azure Foundry / GCP Agent Engine targets. Server ceiling: 5 USD by default. "
                     "Admission uses estimates, not a billing guarantee.")
    run.add_argument("--http-pr-check", action="store_true", help="Opt-in HTTP check mode. Budget covers judges only. "
                     "The HTTP agent's own cost is not included. Requires owner-enabled connected agent.")
    run.add_argument("--request-limit", "--max-requests", dest="request_limit", type=int, default=10,
                     help="Request limit for HTTP, Azure Foundry, and GCP Agent Engine runs (1 to 100). "
                          "Default: 10. Does not bound the agent's internal calls or cost.")
    run.add_argument("--name", help="Name of the new experiment.")
    run.add_argument("--system-prompt", help="Override the agent's system prompt for this run.")
    run.add_argument("--system-prompt-file", help="Read the system prompt override from a file.")
    run.add_argument("--model-id", help="Override the agent's model for this run.")
    run.add_argument("--agent-endpoint", help="AgentCore endpoint name on the connected runtime, or an HTTP agent URL, for this run.")
    run.add_argument("--commit", help="Full commit SHA declared by the caller; does not attest the deployed code.")
    run.add_argument("--report-file", help="Write a Markdown evaluation summary for a pull request. Does not post it.")
    run.add_argument("--junit", help="Write a JUnit XML report with per-threshold testcases.")
    run.add_argument("--allow-errors", type=int, default=0, help="With --fail-on: rows with task errors that are still fine.")
    run.add_argument("--timeout", type=float, default=3600.0, help="Seconds to wait for the run.")
    run.add_argument("--poll", type=float, default=3.0, help="Seconds between status checks.")
    run.add_argument("--endpoint", help="Humax OS address. Default: HUMAX_ENDPOINT.")
    run.add_argument("--ui-url", help="Where people open the app, for the printed link. Default: HUMAX_UI_URL, then the address.")
    run.add_argument("--json", action="store_true", help="Print one JSON result instead of text.")

    gate = sub.add_parser("gate", help="Check a candidate against a task's signed Task Bar.",
                          description="Starts a Practice run (can block below-bar changes with exit 1, cannot pass "
                                      "with exit 0 because API keys cannot run Final check rows) or inspects an "
                                      "existing member Final check experiment (--experiment, exits 0 when the signed "
                                      "bar is met with no unresolved holds).")
    gate.add_argument("--agent", "--target", dest="agent", help="Connected agent name or ID.")
    gate.add_argument("--task", help="Task name or ID. Auto-resolved when the agent has a single matching task.")
    gate.add_argument("--dataset", help="Dataset name or ID. Defaults to the task's dataset.")
    gate.add_argument("--experiment", help="Existing experiment ID to evaluate against the task's signed bar.")
    gate.add_argument("--budget", help="Budget in USD (required when starting a new experiment).")
    gate.add_argument("--max-requests", "--request-limit", dest="request_limit", type=int, default=10,
                      help="Request limit for HTTP, Azure Foundry, and GCP Agent Engine targets (1 to 100). Default: 10.")
    gate.add_argument("--http-pr-check", action="store_true",
                      help="Explicitly use http_judges mode for an owner-opted-in HTTP agent.")
    gate.add_argument("--scorer", action="append", default=[], help="Scorer name or ID. Default: the task bar's scorers.")
    gate.add_argument("--dataset-version", type=int, help="Dataset version to run. Default: latest.")
    gate.add_argument("--row-scope", choices=["all", "development", "held_out"], default=None,
                      help="Which dataset rows to run. Default: development (API keys can only run Practice rows).")
    gate.add_argument("--repeats", type=int, default=1, help="Attempts per row. Default: 1.")
    gate.add_argument("--concurrency", type=int, default=4, help="Concurrency for metered targets. Default: 4.")
    gate.add_argument("--name", help="Name of the new experiment.")
    gate.add_argument("--system-prompt", help="Override the agent's system prompt for this run.")
    gate.add_argument("--system-prompt-file", help="Read the system prompt override from a file.")
    gate.add_argument("--model-id", help="Override the agent's model for this run.")
    gate.add_argument("--agent-endpoint", help="AgentCore endpoint name or same-origin HTTP URL.")
    gate.add_argument("--commit", help="Full 40 or 64 character hex commit SHA. With --experiment, verifies the experiment's stored commit SHA and exits 3 on mismatch or if absent.")
    gate.add_argument("--report-file", help="Write a Markdown summary for a pull request.")
    gate.add_argument("--junit", help="Write a JUnit XML report with per-threshold testcases.")
    gate.add_argument("--timeout", type=float, default=3600.0, help="Seconds to wait for the run.")
    gate.add_argument("--poll", type=float, default=3.0, help="Seconds between status checks.")
    gate.add_argument("--endpoint", help="Humax OS address. Default: HUMAX_ENDPOINT.")
    gate.add_argument("--ui-url", help="Where people open the app, for the printed link. Default: HUMAX_UI_URL, then the address.")
    gate.add_argument("--json", action="store_true", help="Print one JSON result instead of text.")

    rep = sub.add_parser("replay", help="Replay candidate changes against recent production traces in a sandbox.",
                         description="Needs HUMAX_API_KEY and HUMAX_ENDPOINT with experiments:write and experiments:read.")
    rep.add_argument("--agent", "--target", dest="agent", required=True, help="Connected agent name or UUID.")
    rep.add_argument("--commit", help="Commit SHA declared by the caller.")
    rep.add_argument("--pr-number", type=int, help="Pull request number.")
    rep.add_argument("--system-prompt", help="Override the candidate system prompt.")
    rep.add_argument("--system-prompt-file", help="Read the candidate system prompt override from a file.")
    rep.add_argument("--model-id", help="Override the candidate model ID.")
    rep.add_argument("--max-tokens", type=int, help="Override max output tokens (1 to 64000).")
    rep.add_argument("--mock-tools-file", help="JSON file mapping read-only tool names to declarative JSON responses.")
    rep.add_argument("--reuse-tools", help="Tool names separated by commas. Their recorded answers may come from other requests "
                                           "of the agent. Name only tools that change nothing and whose answer depends on their arguments alone.")
    rep.add_argument("--write-tools", help="Tool names separated by commas that change something, such as issue_refund. A call that differs "
                                           "from the recorded request is reported as a different write. No tool is ever called.")
    rep.add_argument("--sample-size", type=int, default=20, help="Stratified live trace sample size (1 to 100). Default: 20.")
    rep.add_argument("--budget", help="Maximum replay budget in USD (clamped to the workspace SDK cap).")
    rep.add_argument("--window-days", type=int, help="Lookback window in days (1 to 365) for eligible live traces.")
    rep.add_argument("--window-hours", type=int, help="Lookback window in hours (rounded up to whole days; mutually exclusive with --window-days).")
    rep.add_argument("--report-file", help="Write a Markdown PR replay summary. Does not post it.")
    rep.add_argument("--junit", help="Write a JUnit XML report for CI integration.")
    rep.add_argument("--fail-on", choices=list(report.PR_REPLAY_FAIL_ON), default="regression",
                     help="Exit non-zero on regression (default, exit 1), inconclusive (also exit 2 on >20%% diverged or on a different write), or never.")
    rep.add_argument("--timeout", type=float, default=300.0, help="HTTP request timeout in seconds. Default: 300.")
    rep.add_argument("--endpoint", help="Humax OS address. Default: HUMAX_ENDPOINT.")
    rep.add_argument("--ui-url", help="Where people open the app, for the report link. Default: HUMAX_UI_URL, then the address.")
    rep.add_argument("--json", action="store_true", help="Print one JSON result instead of text.")

    doctor.add_parser(sub)
    evidence.add_parser(sub)
    mcp.add_parser(sub)
    pr_check.add_parser(sub)
    conv = promptfoo.add_parser(sub)
    eval_exports.add_convert_subparsers(conv)
    return p


def _safe_text(value: object) -> str:
    try:
        return str(value)
    except Exception:
        try:
            return repr(value)
        except Exception:
            return "[unstringifiable]"


def _safe_error(exc: HumaxError) -> str:
    try:
        return str(exc)
    except Exception:
        pass
    try:
        msg = _safe_text(exc.message)
    except Exception:
        msg = "[unstringifiable]"
    try:
        fix = exc.fix
        has_fix = bool(fix)
    except Exception:
        return msg
    return f"{msg} {_safe_text(fix)}" if has_fix else msg


def _safe_os_error(exc: OSError) -> str:
    try:
        detail = exc.strerror
        if detail:
            return _safe_text(detail)
    except Exception:
        pass
    return _safe_text(exc)


def _check_int(flag: str, value: Any, *, minimum: int, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if type(value) is not int or value < minimum:
        raise HumaxError(
            f"{flag} must be an integer of {minimum} or more.",
            f"Pass a whole number of at least {minimum}, such as {flag} {minimum}.",
        )


def _read_prompt_file(path_str: str) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path_str, flags)
    except (OSError, ValueError) as exc:
        detail = _safe_os_error(exc) if isinstance(exc, OSError) else _safe_text(exc)
        raise HumaxError(f"The prompt file could not be read: {detail}.", "Check the path.") from None
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise HumaxError(f"The prompt file could not be read: {_safe_os_error(exc)}.", "Check the path.") from None
        if not stat.S_ISREG(st.st_mode):
            raise HumaxError("The prompt file must be a regular file.", "Check the path.")
        if st.st_size > _MAX_PROMPT_FILE_BYTES:
            raise HumaxError(
                f"The prompt file is too large ({st.st_size:,} bytes; limit {_MAX_PROMPT_FILE_BYTES:,} bytes).",
                f"Use a system prompt of at most {MAX_PROMPT_CHARS:,} characters.",
            )
        chunks: list[bytes] = []
        total = 0
        limit = _MAX_PROMPT_FILE_BYTES + 1
        while total < limit:
            try:
                chunk = os.read(fd, min(65_536, limit - total))
            except OSError as exc:
                raise HumaxError(f"The prompt file could not be read: {_safe_os_error(exc)}.", "Check the path.") from None
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > _MAX_PROMPT_FILE_BYTES:
            raise HumaxError(
                f"The prompt file is too large (more than {_MAX_PROMPT_FILE_BYTES:,} bytes).",
                f"Use a system prompt of at most {MAX_PROMPT_CHARS:,} characters.",
            )
        data = b"".join(chunks)
    finally:
        os.close(fd)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise HumaxError("The prompt file is not valid UTF-8.", "Save the system prompt file as UTF-8 text.") from None
    check_prompt(text)
    return text


def _emit_output(err: TextIO, what: str, fn: Callable[[], None]) -> bool:
    try:
        fn()
        return True
    except HumaxError as exc:
        print(f"Error: {_safe_error(exc)}", file=err)
        return False
    except Exception as exc:
        print(f"Error: The {what} could not be rendered: {_safe_text(exc)}.", file=err)
        return False


def _emit_lines(err: TextIO, say: Callable[[str], None], what: str, fn: Callable[[], Any]) -> bool:
    def _write() -> None:
        for line in fn():
            say(line)

    return _emit_output(err, what, _write)


def _write_output_file(path_str: str, content: str, what: str, hint: str) -> None:
    try:
        Path(path_str).write_text(content, encoding="utf-8")
    except OSError as exc:
        raise HumaxError(f"The {what} could not be written: {_safe_os_error(exc)}.", hint) from None
    except Exception as exc:
        raise HumaxError(f"The {what} could not be written: {_safe_text(exc)}.", hint) from None


def _emit_report_files(err: TextIO, items: Sequence[tuple[str | None, Callable[[], str], str, str]]) -> bool:
    ok = True
    for path_str, render, what, hint in items:
        if path_str and not _emit_output(
            err, what, lambda p=path_str, r=render, w=what, h=hint: _write_output_file(p, r(), w, h)
        ):
            ok = False
    return ok


def _overrides(args: argparse.Namespace) -> dict[str, str]:
    if args.system_prompt is not None and args.system_prompt_file is not None:
        raise HumaxError("Use --system-prompt or --system-prompt-file, not both.",
                         "Remove one of the two prompt override options.")
    text = args.system_prompt
    if args.system_prompt_file is not None:
        text = _read_prompt_file(args.system_prompt_file)
    out = {}
    if text is not None:
        out["system_prompt"] = text
    if args.model_id:
        out["model_id"] = args.model_id
    return out


class _Stop(KeyboardInterrupt):
    """Raised by SIGTERM, so a stopped CI job cancels its experiment like Ctrl-C does."""


def _on_term(signum: int, frame: Any) -> None:
    raise _Stop()


def _metadata_confirmed(args: argparse.Namespace, response: dict[str, Any], *,
                        expected_budget_scope: str | None = None) -> bool:
    target = response.get("target") or {}
    scope_ok = True
    if expected_budget_scope is not None:
        scope_ok = (target.get("budget_scope") == expected_budget_scope
                    and target.get("request_limit") == args.request_limit)
    elif getattr(args, "http_pr_check", False):
        scope_ok = (target.get("budget_scope") == "http_judges"
                    and target.get("request_limit") == args.request_limit)
    return ((args.agent_endpoint is None or (target.get("agent_endpoint") == args.agent_endpoint.strip()
                                            and target.get("endpoint_overridden") is True))
            and (args.commit is None or target.get("commit_sha") == args.commit)
            and scope_ok)


def run_eval(args: argparse.Namespace, out: TextIO, err: TextIO, client: Client | None = None,
             state: dict[str, bool] | None = None) -> int:
    state = state if state is not None else {}

    def say(text: str) -> None:
        print(text, file=err if args.json else out, flush=True)

    if args.fail_on and not args.compare_to:
        raise HumaxError("--fail-on needs --compare-to.", "Name the experiment to compare with, or use --compare-to current.")
    if args.task is not None and not args.task.strip():
        raise HumaxError("--task needs a task name or ID.")
    if args.development_must_pass and (args.task is not None or args.row_scope not in (None, "development")):
        raise HumaxError("--development-must-pass requires development rows and cannot be combined with --task.")
    slices = list(dict.fromkeys(d.strip() for d in getattr(args, "fail_on_slice", None) or []))
    difference = getattr(args, "slice_min_difference", None)
    if slices and (not args.fail_on or not all(slices)):
        raise HumaxError("--fail-on-slice needs --fail-on regression and a slice dimension name.",
                         "Add --fail-on regression and name a dimension from the workspace's slice settings.")
    if difference is not None and not slices:
        raise HumaxError("--slice-min-difference needs --fail-on-slice.")
    if difference is not None and not 0 < difference <= 1:
        raise HumaxError("--slice-min-difference must be above 0 and at most 1.")
    _check_int("--dataset-version", args.dataset_version, minimum=1, allow_none=True)
    _check_int("--repeats", args.repeats, minimum=1, allow_none=True)
    _check_int("--allow-errors", args.allow_errors, minimum=0)
    overrides = _overrides(args)
    if args.commit is not None and not re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", args.commit):
        raise HumaxError("--commit needs a full 40 or 64 character hexadecimal commit SHA.")
    client = client or Client(build(None, None, args.endpoint, args.ui_url))
    agent = client.agent(args.target)
    kind = AGENT_TARGET_KINDS.get(agent["kind"])
    if kind is None:
        raise HumaxError(f"The agent {agent['name']} only sends traces, so Humax OS cannot run it.",
                      "Pick a connected agent that Humax OS can run, such as an AgentCore runtime.")
    if kind == "http" and not args.http_pr_check:
        raise HumaxError("HTTP checks require explicit --http-pr-check opt-in. The HTTP agent's own cost is not included.",
                      "Use the owner-enabled HTTP mode with a request limit and judge budget.")
    if args.http_pr_check:
        if kind != "http" or agent.get("http_pr_checks_enabled") is not True:
            raise HumaxError("HTTP PR checks are off for this connected agent.", "Ask its owner or admin to opt in.")
        if not 1 <= args.request_limit <= 100:
            raise HumaxError("--request-limit must be from 1 to 100.")
        if args.row_scope not in (None, "development"):
            raise HumaxError("HTTP PR checks run development rows only.")
    judge_scope: str | None = "http_judges" if args.http_pr_check else ("judges" if kind in JUDGE_BUDGET_KINDS else None)
    if judge_scope == "judges" and not 1 <= args.request_limit <= 100:
        raise HumaxError("--request-limit must be from 1 to 100.")
    if args.agent_endpoint is not None and kind not in ("agentcore", "http"):
        raise HumaxError("--agent-endpoint needs a connected AgentCore or HTTP agent.")
    plan = resolve_plan(client, args.dataset, agent=agent["id"], compare_to=args.compare_to,
                        version=args.dataset_version, repeats=args.repeats, scorers=args.scorer)
    ds, base = plan["dataset"], plan["base"]
    task = client.task(args.task, agent_id=agent["id"], dataset_id=ds["id"]) if args.task else None
    if base is not None and (base.get("progress") or {}).get("row_ids") is not None:
        raise HumaxError("The comparison baseline uses pinned row IDs, which this CLI cannot preserve.",
                      "Use a run interface that supports the exact selected row IDs. No run was started.")
    body: dict[str, Any] = {
        "name": args.name or f"CLI run on {ds['name']} ({agent['name']})", "agent_id": agent["id"],
        "dataset_id": ds["id"], "dataset_version": plan["version"],
        "row_scope": args.row_scope or ("development" if args.http_pr_check or args.development_must_pass else "all"),
        "target": {"kind": kind, "agent_id": agent["id"], "overrides": overrides},
        "scorer_ids": [s["id"] for s in plan["scorers"]], "repeats": plan["repeats"], "concurrency": args.concurrency}
    body["budget_usd"] = args.budget
    body["source"] = "sdk"
    if judge_scope is not None:
        body["target"].update(budget_scope=judge_scope, request_limit=args.request_limit)
        body["concurrency"] = 1
        if judge_scope == "http_judges":
            say("The HTTP agent's own cost is not included. --budget meters judge model calls only.")
        else:
            say("The remote agent's own cost is not included. --budget meters judge model calls only.")
    if args.agent_endpoint is not None:
        body["target"]["agent_endpoint"] = args.agent_endpoint
    if args.commit is not None:
        body["target"]["commit_sha"] = args.commit
    if args.agent_endpoint is not None or args.commit is not None or judge_scope is not None:
        estimate = client.estimate(body)
        if not _metadata_confirmed(args, estimate, expected_budget_scope=judge_scope):
            raise HumaxError("The API estimate did not confirm the requested endpoint and commit. No run was started.",
                          "Use an API version that supports per-run endpoints and commit metadata.")
    say(f"Starting {agent['name']} on {ds['name']} version {plan['version']} "
        f"({ds['row_count']} rows in dataset, scope {body['row_scope']}, "
        f"{plan['repeats']} attempt{'s' if plan['repeats'] != 1 else ''} each"
        f"{', ' + ' and '.join(k.replace('_', ' ') for k in overrides) + ' overridden' if overrides else ', no overrides'}).")
    started = client.start(body)
    state["started"] = True
    if not _metadata_confirmed(args, started, expected_budget_scope=judge_scope):
        client._cancel_quietly(started["id"])
        raise HumaxError("The started experiment did not confirm the requested endpoint and commit. "
                      "Cancellation was requested. Calls may already have occurred.",
                      "Inspect the retained experiment before starting another run.")
    say(f"Experiment {started['id']} is running in Humax OS.")
    code, reason, exp, cmp, cmp_error = report.UNJUDGED, None, started, None, None
    task_verdict, task_error = None, None
    development_check = None
    previous = signal.signal(signal.SIGTERM, _on_term) if threading.current_thread() is threading.main_thread() else None
    try:
        exp = client.wait(started["id"], poll_s=args.poll, timeout_s=args.timeout, on_progress=lambda e: say(
            f"  {e['progress'].get('finished', 0)} of {e['progress'].get('total', '?')} calls done"))
    except KeyboardInterrupt:
        say("Stopped. The experiment was cancelled in Humax OS.")
        return report.UNJUDGED
    except HumaxError as exc:
        if exc.code != "wait_timeout":
            raise
        reason = _safe_error(exc)
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    if exp["status"] in ("completed", "stopped_budget", "failed", "cancelled", "interrupted"):
        if args.development_must_pass:
            try:
                development_check = client.development_check(exp["id"])
            except HumaxError:
                pass  # A missing/masked response remains unknown, never a pass or an error-body disclosure.
        if task is not None:
            try:
                task_verdict = client.task_verdict(exp["id"], task["id"])
            except HumaxError as exc:
                task_error = _safe_error(exc)
        if base is not None and exp["status"] == "completed":
            try:
                cmp = client.compare(base["id"], exp["id"], slices=slices, slice_min_difference=difference)
            except HumaxError as exc:
                cmp_error = _safe_error(exc)
        code, reason = report.outcome(exp, cmp, cmp_error, compare_wanted=base is not None, fail_on=args.fail_on,
                                      allow_errors=args.allow_errors, task_wanted=task is not None,
                                      task_verdict=task_verdict, task_error=task_error,
                                      development_wanted=args.development_must_pass, development_check=development_check,
                                      slice_dimensions=slices or None, slice_min_difference=difference)
    url = report.link(client.config, exp, base["id"] if base else None)
    result = {"exit_code": code, "reason": reason, "verdict": cmp["verdict"] if cmp else None,
              "experiment": exp, "compare": cmp, "link": url}
    if args.development_must_pass:
        result.update(development_must_pass=True, development_check=development_check)
    if task is not None:
        result["task"] = {key: task[key] for key in ("id", "name", "agent_id", "dataset_id")}
        result["task_verdict"] = task_verdict
    if slices:
        result["slice_rule"] = {"dimensions": slices, "min_difference": difference}
    if kind == "http":
        result["cost_note"] = "The HTTP agent's own cost is not included. The budget covers judge model calls only."
    elif kind in JUDGE_BUDGET_KINDS:
        result["cost_note"] = "The remote agent's own cost is not included. The budget covers judge model calls only."
    output_ok = _emit_report_files(err, (
        (args.report_file, lambda: report.pr_summary(result), "report", "Check the report path."),
        (getattr(args, "junit", None), lambda: report.junit_xml(result), "JUnit report", "Check the --junit path."),
    ))
    if args.json:
        payload = ({**result, "exit_code": report.UNJUDGED, "reason": _OUTPUT_ERROR_REASON}
                   if not output_ok and code == report.OK else result)
        if not _emit_output(err, "JSON output", lambda: print(json.dumps(payload, indent=2), file=out)):
            output_ok = False
    else:
        if not _emit_lines(err, say, "summary report", lambda: report.summary_lines(exp)):
            output_ok = False
        if cmp is not None:
            if not _emit_lines(err, say, "comparison report", lambda: report.compare_lines(cmp)):
                output_ok = False
        elif cmp_error:
            say(f"The comparison could not be made. {cmp_error}")
        if task is not None and not _emit_lines(err, say, "task report", lambda: report.task_lines(result["task"], task_verdict)):
            output_ok = False
        if slices and not _emit_lines(err, say, "slice report", lambda: report.slice_lines(cmp, slices)):
            output_ok = False
        if args.development_must_pass and not _emit_lines(err, say, "development report", lambda: report.development_lines(result)):
            output_ok = False
        if url:
            say(f"Open the {'comparison' if base else 'experiment'}: {url}")
        if reason and code != report.OK:
            say(f"Result: {'fail' if code == report.REGRESSION else 'not judged'}. {reason}")
        elif not output_ok and code == report.OK:
            say(f"Result: not judged. {_OUTPUT_ERROR_REASON}")
        elif task is not None:
            say("Result: pass. The candidate meets the task's signed bar." + (" No regression." if args.fail_on else ""))
        elif args.fail_on:
            say("Result: pass. No regression" + (", and no regression in a tested slice." if slices else "."))
    return report.UNJUDGED if not output_ok and code == report.OK else code


def _task_bar_scorer_ids(task: dict[str, Any]) -> list[str]:
    bar = task.get("bar") if isinstance(task.get("bar"), dict) else {}
    ids: list[str] = []
    for t in bar.get("thresholds") or []:
        sid = t.get("scorer_id") if isinstance(t, dict) else None
        if isinstance(sid, str) and sid and sid not in ids:
            ids.append(sid)
    return ids


def run_gate(args: argparse.Namespace, out: TextIO, err: TextIO, client: Client | None = None,
             state: dict[str, bool] | None = None) -> int:
    """Unified CI/CD release gate bound to a task's signed Task Bar."""
    state = state if state is not None else {}

    def say(text: str) -> None:
        print(text, file=err if args.json else out, flush=True)

    if args.task is not None and not args.task.strip():
        raise HumaxError("--task needs a task name or ID.")
    if args.commit is not None and not re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", args.commit):
        raise HumaxError("--commit needs a full 40 or 64 character hexadecimal commit SHA.")
    _check_int("--dataset-version", args.dataset_version, minimum=1, allow_none=True)
    _check_int("--repeats", args.repeats, minimum=1, allow_none=True)
    client = client or Client(build(None, None, args.endpoint, args.ui_url))

    kind: str | None = None
    commit_block_reason: str | None = None
    if args.experiment:
        exp = client.experiment(args.experiment)
        agent: dict[str, Any] | None = None
        agent_id = exp.get("agent_id")
        if args.agent:
            agent = client.agent(args.agent)
            if agent_id and agent["id"] != agent_id:
                raise HumaxError("The experiment belongs to a different agent than --agent.")
            agent_id = agent["id"]
        if not agent_id:
            raise HumaxError("The experiment has no connected agent, so no task bar can gate it.")
        target = exp.get("target")
        kind = target.get("kind") if isinstance(target, dict) else None
        if args.http_pr_check:
            if kind is None and agent is None:
                agent = client.agent(agent_id)
            agent_kind = AGENT_TARGET_KINDS.get(agent.get("kind")) if agent is not None else None
            if kind not in (None, "http") or (agent is not None and agent_kind != "http"):
                raise HumaxError("HTTP PR checks are off for this connected agent.", "Ask its owner or admin to opt in.")
        dataset_id = exp.get("dataset_id")
        if args.dataset:
            ds = client.dataset(args.dataset)
            if dataset_id and ds["id"] != dataset_id:
                raise HumaxError("The experiment ran on a different dataset than --dataset.")
            dataset_id = ds["id"]
        state["started"] = True
        task = client.resolve_task(args.task, agent_id=agent_id, dataset_id=dataset_id)
        reason = None
        if args.commit is not None:
            raw_sha = target.get("commit_sha") if isinstance(target, dict) else None
            stored_sha = raw_sha.strip() if isinstance(raw_sha, str) and raw_sha.strip() else None
            if stored_sha is None:
                commit_block_reason = (
                    f"Experiment {exp['id']} has no recorded commit SHA, so it cannot be verified against --commit {args.commit}."
                )
            elif stored_sha.lower() != args.commit.lower():
                commit_block_reason = (
                    f"Experiment {exp['id']} ran on commit {stored_sha}, which does not match --commit {args.commit}."
                )
        if commit_block_reason is None:
            previous = signal.signal(signal.SIGTERM, _on_term) if threading.current_thread() is threading.main_thread() else None
            try:
                exp = client.wait(exp["id"], poll_s=args.poll, timeout_s=args.timeout, cancel_on_interrupt=False,
                                  on_progress=lambda e: say(
                    f"  {e['progress'].get('finished', 0)} of {e['progress'].get('total', '?')} calls done"))
            except KeyboardInterrupt:
                say("Stopped waiting for the experiment.")
                return report.UNJUDGED
            except HumaxError as exc:
                if exc.code != "wait_timeout":
                    raise
                reason = _safe_error(exc)
            finally:
                if previous is not None:
                    signal.signal(signal.SIGTERM, previous)
            if args.commit is not None:
                settled_target = exp.get("target")
                raw_sha = settled_target.get("commit_sha") if isinstance(settled_target, dict) else None
                stored_sha = raw_sha.strip() if isinstance(raw_sha, str) and raw_sha.strip() else None
                if stored_sha is None:
                    commit_block_reason = (
                        f"Experiment {exp['id']} has no recorded commit SHA, so it cannot be verified against --commit {args.commit}."
                    )
                elif stored_sha.lower() != args.commit.lower():
                    commit_block_reason = (
                        f"Experiment {exp['id']} ran on commit {stored_sha}, which does not match --commit {args.commit}."
                    )
        if commit_block_reason is not None:
            reason = commit_block_reason
    else:
        if not args.agent:
            raise HumaxError("humax gate needs --agent (or --experiment to inspect an existing run).")
        if not args.budget:
            raise HumaxError("humax gate needs --budget when starting a new experiment.")
        overrides = _overrides(args)
        agent = client.agent(args.agent)
        kind = AGENT_TARGET_KINDS.get(agent["kind"])
        if kind is None:
            raise HumaxError(f"The agent {agent['name']} only sends traces, so Humax OS cannot run it.",
                             "Pick a connected agent that Humax OS can run, or pass --experiment for an uploaded run.")
        if (args.http_pr_check and kind != "http") or (kind == "http" and agent.get("http_pr_checks_enabled") is not True):
            raise HumaxError("HTTP PR checks are off for this connected agent.", "Ask its owner or admin to opt in.")
        judge_scope: str | None = None
        if kind == "http":
            judge_scope = "http_judges" if args.http_pr_check else "judges"
            if args.row_scope not in (None, "development"):
                raise HumaxError("HTTP PR checks run development rows only.")
        elif kind in JUDGE_BUDGET_KINDS:
            judge_scope = "judges"
        if judge_scope is not None and not 1 <= args.request_limit <= 100:
            raise HumaxError("--max-requests must be from 1 to 100.")
        if args.agent_endpoint is not None and kind not in ("agentcore", "http"):
            raise HumaxError("--agent-endpoint needs a connected AgentCore or HTTP agent.")

        ds_filter = client.dataset(args.dataset) if args.dataset else None
        task = client.resolve_task(args.task, agent_id=agent["id"],
                                   dataset_id=ds_filter["id"] if ds_filter else None)
        ds = ds_filter or client.dataset(task["dataset_id"])
        scorer_refs = list(args.scorer) if args.scorer else _task_bar_scorer_ids(task)
        plan = resolve_plan(client, ds["id"], agent=agent["id"], compare_to=None, version=args.dataset_version,
                            repeats=args.repeats, scorers=scorer_refs)
        row_scope = args.row_scope or "development"
        body: dict[str, Any] = {
            "name": args.name or f"Release gate on {ds['name']} ({agent['name']})",
            "agent_id": agent["id"], "dataset_id": ds["id"], "dataset_version": plan["version"],
            "row_scope": row_scope,
            "target": {"kind": kind, "agent_id": agent["id"], "overrides": overrides},
            "scorer_ids": [s["id"] for s in plan["scorers"]], "repeats": plan["repeats"],
            "concurrency": 1 if judge_scope is not None else args.concurrency,
            "budget_usd": args.budget, "source": "sdk",
        }
        if judge_scope is not None:
            body["target"].update(budget_scope=judge_scope, request_limit=args.request_limit)
            say(f"The {'HTTP' if kind == 'http' else 'remote'} agent's own cost is not included. "
                "--budget meters judge model calls only.")
        if args.agent_endpoint is not None:
            body["target"]["agent_endpoint"] = args.agent_endpoint
        if args.commit is not None:
            body["target"]["commit_sha"] = args.commit
        if args.agent_endpoint is not None or args.commit is not None or judge_scope is not None:
            estimate = client.estimate(body)
            if not _metadata_confirmed(args, estimate, expected_budget_scope=judge_scope):
                raise HumaxError("The API estimate did not confirm the requested target settings. No run was started.",
                                 "Use an API version that supports judge-only budgets and target metadata.")
        say(f"Starting release gate for {agent['name']} on task \"{task['name']}\" ({ds['name']} v{plan['version']}, "
            f"scope {row_scope}).")
        started = client.start(body)
        state["started"] = True
        if not _metadata_confirmed(args, started, expected_budget_scope=judge_scope):
            client._cancel_quietly(started["id"])
            raise HumaxError("The started experiment did not confirm the requested target settings. "
                             "Cancellation was requested. Calls may already have occurred.",
                             "Inspect the retained experiment before starting another run.")
        say(f"Experiment {started['id']} is running in Humax OS.")
        say("Note: runs started with an API key execute Practice rows and can block below-bar changes, "
            "but cannot pass a task bar. Pass gate --experiment with a member Final check run to pass the gate.")
        exp, reason = started, None
        previous = signal.signal(signal.SIGTERM, _on_term) if threading.current_thread() is threading.main_thread() else None
        try:
            exp = client.wait(started["id"], poll_s=args.poll, timeout_s=args.timeout, on_progress=lambda e: say(
                f"  {e['progress'].get('finished', 0)} of {e['progress'].get('total', '?')} calls done"))
        except KeyboardInterrupt:
            say("Stopped. The experiment was cancelled in Humax OS.")
            return report.UNJUDGED
        except HumaxError as exc:
            if exc.code != "wait_timeout":
                raise
            reason = _safe_error(exc)
        finally:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)

    code, task_verdict, task_error = report.UNJUDGED, None, None
    if commit_block_reason is None and exp["status"] in ("completed", "stopped_budget", "failed", "cancelled", "interrupted"):
        try:
            if args.experiment and args.commit is not None:
                task_verdict = client.task_verdict(exp["id"], task["id"], commit_sha=args.commit)
            else:
                task_verdict = client.task_verdict(exp["id"], task["id"])
        except HumaxError as exc:
            task_error = _safe_error(exc)
        code, reason = report.outcome(exp, None, None, compare_wanted=False, fail_on=None,
                                      task_wanted=True, task_verdict=task_verdict, task_error=task_error)

    url = report.link(client.config, exp, None)
    result: dict[str, Any] = {
        "exit_code": code, "reason": reason, "verdict": None,
        "experiment": exp, "compare": None, "link": url,
        "task": {key: task[key] for key in ("id", "name", "agent_id", "dataset_id")},
        "task_verdict": task_verdict,
    }
    if kind == "http":
        result["cost_note"] = "The HTTP agent's own cost is not included. The budget covers judge model calls only."
    elif kind in JUDGE_BUDGET_KINDS:
        result["cost_note"] = "The remote agent's own cost is not included. The budget covers judge model calls only."
    output_ok = _emit_report_files(err, (
        (args.report_file, lambda: report.pr_summary(result), "report", "Check the report path."),
        (args.junit, lambda: report.junit_xml(result), "JUnit report", "Check the --junit path."),
    ))
    if args.json:
        payload = ({**result, "exit_code": report.UNJUDGED, "reason": _OUTPUT_ERROR_REASON}
                   if not output_ok and code == report.OK else result)
        if not _emit_output(err, "JSON output", lambda: print(json.dumps(payload, indent=2), file=out)):
            output_ok = False
    else:
        if not _emit_lines(err, say, "summary report", lambda: report.summary_lines(exp)):
            output_ok = False
        if not _emit_lines(err, say, "task report", lambda: report.task_lines(result["task"], task_verdict)):
            output_ok = False
        if url:
            say(f"Open the experiment: {url}")
        if reason and code != report.OK:
            say(f"Result: {'fail' if code == report.REGRESSION else 'not judged'}. {reason}")
        elif not output_ok and code == report.OK:
            say(f"Result: not judged. {_OUTPUT_ERROR_REASON}")
        else:
            say("Result: pass. The candidate meets the task's signed bar.")
    return report.UNJUDGED if not output_ok and code == report.OK else code


def _load_mock_tools(path_str: str | None) -> dict[str, dict[str, Any]] | None:
    if not path_str:
        return None
    try:
        data = json.loads(Path(path_str).read_text(encoding="utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except OSError as exc:
        raise HumaxError(f"The mock tools file could not be read: {_safe_os_error(exc)}.", "Check the path.") from None
    except ValueError:
        raise HumaxError("The mock tools file is not valid JSON.", "Provide a JSON object mapping tool names to JSON objects.") from None
    if not isinstance(data, dict) or any(not isinstance(k, str) or not k.strip() or not isinstance(v, dict) for k, v in data.items()):
        raise HumaxError("The mock tools file must be a JSON object mapping tool names to JSON objects.", "Example: {\"get_policy\": {\"refund_days\": 30}}.")
    return {k.strip(): v for k, v in data.items()}


def run_replay(args: argparse.Namespace, out: TextIO, err: TextIO, client: Client | None = None,
               state: dict[str, bool] | None = None) -> int:
    """Run an execution-grounded PR shadow/sandbox replay and apply verdict exit codes."""
    def say(text: str) -> None:
        print(text, file=err if args.json else out, flush=True)
    overrides, mock_tools = _overrides(args), _load_mock_tools(args.mock_tools_file)
    if args.commit is not None and not re.fullmatch(r"[0-9a-fA-F]{7,64}", args.commit):
        raise HumaxError("--commit needs a 7 to 64 character hexadecimal commit SHA.")
    own = client is None
    if own:
        client = Client(build(None, None, args.endpoint, args.ui_url), timeout_s=max(1.0, float(args.timeout)))
    try:
        agent_ref = args.agent.strip()
        agent_id = agent_ref if UUID.fullmatch(agent_ref) else client.agent(agent_ref)["id"]
        say(f"Starting PR shadow replay for agent {agent_id} (sample_size={args.sample_size}).")
        run = client.start_pr_replay(
            agent_id, commit_sha=args.commit, pr_number=args.pr_number, system_prompt=overrides.get("system_prompt"),
            model_id=overrides.get("model_id"), max_tokens=args.max_tokens, mock_tools=mock_tools,
            sample_size=args.sample_size, max_budget_usd=args.budget,
            window_days=getattr(args, "window_days", None), window_hours=args.window_hours,
            reuse_tools=[n.strip() for n in (args.reuse_tools or "").split(",") if n.strip()] or None,
            write_tools=[n.strip() for n in (args.write_tools or "").split(",") if n.strip()] or None,
        )
    finally:
        if own:
            client.close()
    code, reason = report.pr_replay_outcome(run, fail_on=args.fail_on)
    url = report.pr_replay_link(client.config, run)
    result = {"kind": "pr_replay", "exit_code": code, "reason": reason, "verdict": run.get("verdict"),
              "fail_on": args.fail_on, "pr_replay": run, "link": url, "ui_url": client.config.ui_url}
    output_ok = _emit_report_files(err, (
        (args.report_file, lambda: report.pr_replay_summary(run, base_url=client.config.ui_url), "report", "Check the path."),
        (args.junit, lambda: report.pr_replay_junit_xml(run, fail_on=args.fail_on), "JUnit report", "Check the path."),
    ))
    if args.json:
        payload = ({**result, "exit_code": report.UNJUDGED, "reason": _OUTPUT_ERROR_REASON}
                   if not output_ok and code == report.OK else result)
        if not _emit_output(err, "JSON output", lambda: print(json.dumps(payload, indent=2), file=out)):
            output_ok = False
    else:
        if not _emit_lines(err, say, "replay report", lambda: report.pr_replay_lines(run, base_url=url)):
            output_ok = False
        if reason and code != report.OK:
            say(f"Result: {'fail' if code == report.REGRESSION else 'error'}. {reason}")
        elif not output_ok and code == report.OK:
            say(f"Result: error. {_OUTPUT_ERROR_REASON}")
        else:
            say(f"Result: pass ({run.get('verdict')}).")
    return report.UNJUDGED if not output_ok and code == report.OK else code


def main(argv: list[str] | None = None, *, inp: TextIO | None = None, out: TextIO | None = None, err: TextIO | None = None,
         client: Client | None = None, transport: Any = None, github_transport: Any = None) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    args = parser().parse_args(argv)
    if args.group == "doctor":
        return doctor.run(args, out, err, transport=transport)
    if args.group == "evidence":
        return evidence.run(args, out, err)
    if args.group == "mcp":
        return mcp.run(args, inp=inp or sys.stdin, out=out, err=err, client=client, transport=transport)
    if args.group == "pr-check":
        return pr_check.run(args, inp=inp or sys.stdin, out=out, err=err, client=client,
                            transport=transport, github_transport=github_transport)
    if args.group == "convert":
        if args.command == "promptfoo":
            return promptfoo.run(args, out, err)
        return eval_exports.run(args, out, err)
    state: dict[str, bool] = {}
    # A below-bar task or regression exits 1. Problems before/after starting exit 2/3.
    try:
        if args.group == "gate":
            return run_gate(args, out, err, client, state)
        if args.group == "replay":
            return run_replay(args, out, err, client, state)
        return run_eval(args, out, err, client, state)
    except HumaxError as exc:
        print(f"Error: {_safe_error(exc)}", file=err)
        return report.UNJUDGED if state.get("started") else report.USAGE
    except KeyboardInterrupt:
        print("Stopped.", file=err)
        return report.UNJUDGED if state.get("started") else report.USAGE
    except Exception as exc:
        try:
            name = _safe_text(type(exc).__name__)
        except Exception:
            name = "Exception"
        print(f"Error: humax stopped on an unexpected {name}: {_safe_text(exc)[:200]}. Run it again. "
              "If it keeps happening, report it to the Humax OS team.", file=err)
        return report.UNJUDGED if state.get("started") else report.USAGE


def aq_main(argv: list[str] | None = None, *, inp: TextIO | None = None, out: TextIO | None = None,
            err: TextIO | None = None, client: Client | None = None, transport: Any = None,
            github_transport: Any = None) -> int:
    """Deprecated ``aq`` CLI entry point. Emits a deprecation notice to stderr and delegates to ``main``."""
    target_err = err or sys.stderr
    print("Warning: 'aq' is deprecated; use 'humax' instead.", file=target_err)
    return main(argv, inp=inp, out=out, err=target_err, client=client, transport=transport, github_transport=github_transport)


if __name__ == "__main__":
    sys.exit(main())
