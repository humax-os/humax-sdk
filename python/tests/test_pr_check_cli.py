"""Unit tests for ``humax pr-check publish`` and ``humax pr-check sync`` CLI commands."""
from __future__ import annotations

import io
import json
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from humax_sdk import cli, publisher

REPO = "acme/agent-repo"
SHA = "a" * 40
SHA_B = "b" * 40
TASK_ID = "11111111-1111-1111-1111-111111111111"
TASK_ID_2 = "11111111-1111-1111-1111-111111111112"
EXP_ID = "22222222-2222-2222-2222-222222222222"
EXP_ID_2 = "22222222-2222-2222-2222-222222222223"
FINAL_EXP_ID = "33333333-3333-3333-3333-333333333333"
SC1 = "44444444-4444-4444-4444-444444444444"
GH_TOKEN = "ghs_test_pr_check_cli_secret_token_999"
HUMAX_KEY = "humax_live_test_pr_check_key_888"
HUMAX_URL = "https://humax.example.test"


def _practice_report(*, exit_code: int = 3, must_pass_failures: int = 0,
                     exp_status: str = "completed", sha: str = SHA,
                     development_must_pass: bool = False) -> dict[str, Any]:
    exp = {
        "id": EXP_ID,
        "name": "PR practice run",
        "status": exp_status,
        "repeats": 1,
        "dataset_version": 1,
        "target": {"kind": "sdk", "commit_sha": sha, "system_prompt": "SECRET_PROMPT_NEVER_LEAVE"},
        "progress": {"row_scope": "development", "total": 10, "finished": 10},
        "summary": {
            "rows": 10, "attempts": 10, "ok": 10, "target_errors": 0, "timeouts": 0,
            "not_run": 0, "rows_not_run": 0, "rows_with_errors": 0,
            "scorers": [{"scorer_id": SC1, "name": "Quality", "mean": 0.9, "pass_rate": 0.9,
                         "scored": 10, "pending": 0, "errors": 0}],
        },
        "scorers": [{"id": SC1, "name": "Quality"}],
    }
    if development_must_pass:
        return {
            "exit_code": 1 if must_pass_failures else 0,
            "experiment": exp,
            "development_must_pass": True,
            "development_check": {
                "status": "failed" if must_pass_failures else "passed",
                "cases": 10,
                "failures": must_pass_failures,
                "unresolved": 0,
                "failed_cases": [{"ordinal": 2, "scorer_ordinal": 1}] if must_pass_failures else [],
            },
            "link": f"{HUMAX_URL}/#/experiments/{EXP_ID}",
            "rows": [{"input": "PRIVATE_USER_PROMPT", "output": "PRIVATE_MODEL_OUTPUT"}],
        }
    thresholds = [{
        "metric": "must_pass", "value": 0, "scorer_id": SC1, "scorer_name": "Safety",
        "status": "below" if must_pass_failures else "meets",
        "must_pass_status": "below" if must_pass_failures else "meets",
        "paired_quality_status": "meets",
        "failures": must_pass_failures, "cases": 10, "bound": 0.25 if must_pass_failures else 0.05,
        "unresolved": 0,
    }]
    return {
        "exit_code": 1 if must_pass_failures else exit_code,
        "experiment": exp,
        "task": {"id": TASK_ID, "name": "Support bot", "contact": "owner@example.com"},
        "task_verdict": {
            "status": "below" if must_pass_failures else "unknown",
            "acceptance_reason": None if must_pass_failures else "held_out_required",
            "bar_version": 2,
            "experiment_id": EXP_ID,
            "thresholds": thresholds,
            "requirements": [],
        },
        "link": f"{HUMAX_URL}/#/experiments/{EXP_ID}",
        "rows": [{"input": "PRIVATE_USER_PROMPT", "output": "PRIVATE_MODEL_OUTPUT"}],
    }


class FakeGitHub:
    """In-memory mock GitHub REST API for Check Runs, PRs, and issue comments."""

    def __init__(self, *, app_id: int = publisher.DEFAULT_CHECK_APP_ID, publisher_id: int = 777) -> None:
        self.app_id = app_id
        self.publisher_id = publisher_id
        self.next_id = 100
        self.prs: dict[int, dict[str, Any]] = {}
        self.check_runs: list[dict[str, Any]] = []
        self.comments: list[dict[str, Any]] = []
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self.fail_path: str | None = None
        self.per_page_override: int | None = None

    def add_pr(self, number: int, *, sha: str = SHA, repo: str = REPO, fork: bool = False,
               head_repo: str | None = None, state: str = "open") -> None:
        self.prs[number] = {
            "number": number,
            "state": state,
            "base": {"sha": "0" * 40, "repo": {"full_name": repo, "fork": False}},
            "head": {"sha": sha, "repo": {"full_name": head_repo or repo, "fork": fork}},
        }

    def add_check(self, *, name: str, sha: str, external_id: str, status: str = "in_progress",
                  conclusion: str | None = None, title: str = "Pending human decision",
                  summary: str = "## Humax OS evaluation\n\nSummary body",
                  app_id: int | None = None, details_url: str | None = None) -> dict[str, Any]:
        self.next_id += 1
        row = {
            "id": self.next_id,
            "name": name,
            "head_sha": sha.lower(),
            "status": status,
            "conclusion": conclusion,
            "external_id": external_id,
            "details_url": details_url,
            "app": {"id": self.app_id if app_id is None else app_id},
            "output": {"title": title, "summary": summary},
        }
        self.check_runs.append(row)
        return row

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, req: httpx.Request) -> httpx.Response:
        parsed = urlsplit(str(req.url))
        qs = parse_qs(parsed.query)
        body = json.loads(req.content.decode("utf-8")) if req.content else None
        self.requests.append((req.method, parsed.path, body))
        if self.fail_path and parsed.path.startswith(self.fail_path):
            return httpx.Response(500, json={"message": "simulated github outage"})

        prefix = f"/repos/{REPO}"
        if req.method == "GET" and parsed.path == f"{prefix}/pulls":
            open_prs = [p for _, p in sorted(self.prs.items()) if p.get("state") == "open"]
            page = int(qs.get("page", ["1"])[0])
            size = self.per_page_override or int(qs.get("per_page", ["100"])[0])
            start = (page - 1) * size
            chunk = open_prs[start:start + size]
            headers = {}
            if start + size < len(open_prs):
                headers["Link"] = f'<https://evil.example/next?page={page + 1}>; rel="next"'
            return httpx.Response(200, json=chunk, headers=headers)

        if req.method == "GET" and parsed.path.startswith(f"{prefix}/pulls/"):
            num = int(parsed.path.rsplit("/", 1)[1])
            pr = self.prs.get(num)
            return httpx.Response(200, json=pr) if pr else httpx.Response(404, json={"message": "Not Found"})

        if req.method == "GET" and parsed.path.startswith(f"{prefix}/commits/") and parsed.path.endswith("/check-runs"):
            sha = parsed.path.split("/commits/", 1)[1].split("/check-runs", 1)[0].lower()
            wanted_name = qs.get("check_name", [None])[0]
            rows = [r for r in self.check_runs if r["head_sha"].lower() == sha
                    and (wanted_name is None or r["name"] == wanted_name)]
            return httpx.Response(200, json={"total_count": len(rows), "check_runs": rows})

        if req.method == "POST" and parsed.path == f"{prefix}/check-runs":
            self.next_id += 1
            row = {
                "id": self.next_id,
                "name": body["name"],
                "head_sha": body["head_sha"].lower(),
                "status": body["status"],
                "conclusion": body.get("conclusion"),
                "external_id": body["external_id"],
                "details_url": body.get("details_url"),
                "app": {"id": self.app_id},
                "output": body["output"],
            }
            self.check_runs.append(row)
            return httpx.Response(201, json=row)

        if req.method == "PATCH" and parsed.path.startswith(f"{prefix}/check-runs/"):
            cid = int(parsed.path.rsplit("/", 1)[1])
            for row in self.check_runs:
                if row["id"] == cid:
                    for k in ("status", "conclusion", "external_id", "details_url", "output"):
                        if k in body:
                            row[k] = body[k]
                    if body.get("status") != "completed":
                        row["conclusion"] = None
                    return httpx.Response(200, json=row)
            return httpx.Response(404, json={"message": "Not Found"})

        if req.method == "GET" and parsed.path.startswith(f"{prefix}/issues/") and parsed.path.endswith("/comments"):
            return httpx.Response(200, json=list(self.comments))

        if req.method == "POST" and parsed.path.startswith(f"{prefix}/issues/") and parsed.path.endswith("/comments"):
            num = int(parsed.path.split("/issues/", 1)[1].split("/comments", 1)[0])
            self.next_id += 1
            c = {
                "id": self.next_id,
                "body": body["body"],
                "user": {"id": self.publisher_id},
                "issue_url": f"https://api.github.com{prefix}/issues/{num}",
            }
            self.comments.append(c)
            return httpx.Response(201, json=c)

        return httpx.Response(404, json={"message": f"Unhandled {req.method} {parsed.path}"})


def _humax_transport(decisions: dict[tuple[str, str | None, str | None], dict[str, Any]],
                     seen: list[tuple[str, str, dict[str, list[str]]]] | None = None,
                     fail: bool = False) -> httpx.MockTransport:
    def handle(req: httpx.Request) -> httpx.Response:
        parsed = urlsplit(str(req.url))
        qs = parse_qs(parsed.query)
        if seen is not None:
            seen.append((req.method, parsed.path, qs))
        if fail:
            return httpx.Response(500, json={"detail": "internal error"})
        if parsed.path.startswith("/v1/agent-tasks/") and parsed.path.endswith("/pr-decision"):
            tid = parsed.path.split("/v1/agent-tasks/", 1)[1].split("/pr-decision", 1)[0]
            sha = qs.get("commit_sha", [None])[0]
            eid = qs.get("experiment_id", [None])[0]
            key = (tid, sha, eid)
            payload = decisions.get(key, {
                "task_id": tid, "commit_sha": None, "experiment_id": None,
                "final_check": False, "decision": None, "binding_status": None,
                "adopted_below_bar": False, "bar_version": None, "decided_at": None,
            })
            return httpx.Response(200, json=payload)
        return httpx.Response(404, json={"detail": "not found"})

    return httpx.MockTransport(handle)


def _run(argv: list[str], *, env: dict[str, str] | None = None, stdin: str = "",
         humax_transport: httpx.BaseTransport | None = None,
         gh_transport: httpx.BaseTransport | None = None,
         monkeypatch: pytest.MonkeyPatch) -> tuple[int, str, str]:
    for k in ("GITHUB_TOKEN", "GITHUB_REPOSITORY", "GITHUB_SHA",
              "HUMAX_ENDPOINT", "HUMAX_API_KEY", "AQ_ENDPOINT", "AQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(
        ["pr-check", *argv],
        inp=io.StringIO(stdin),
        out=out,
        err=err,
        transport=humax_transport,
        github_transport=gh_transport,
    )
    return code, out.getvalue(), err.getvalue()


# ── humax pr-check publish ───────────────────────────────────────────────


def test_publish_passing_practice_run_creates_pending_in_progress_exit_0(tmp_path, monkeypatch):
    gh = FakeGitHub()
    report_path = tmp_path / "result.json"
    report_path.write_text(json.dumps(_practice_report(exit_code=3)), encoding="utf-8")

    code, out, err = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA, "--check-key", "support.qa", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN},
        gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code == 0, err
    data = json.loads(out)
    assert data["status"] == "created"
    assert data["check_status"] == "in_progress"
    assert data["conclusion"] is None
    assert data["category"] == "pending"
    assert data["check_name"] == "Humax OS: support.qa"
    assert len(gh.check_runs) == 1
    row = gh.check_runs[0]
    assert row["status"] == "in_progress" and row["conclusion"] is None
    assert row["external_id"] == f"humax:v1:{TASK_ID}:{EXP_ID}"
    assert row["details_url"] == f"{HUMAX_URL}/#/experiments/{EXP_ID}"
    serialized = json.dumps(gh.check_runs) + out + err
    for forbidden in (GH_TOKEN, "SECRET_PROMPT_NEVER_LEAVE", "PRIVATE_USER_PROMPT",
                      "PRIVATE_MODEL_OUTPUT", "owner@example.com"):
        assert forbidden not in serialized


def test_publish_reads_stdin_and_env_defaults(monkeypatch):
    gh = FakeGitHub()
    raw = json.dumps(_practice_report(exit_code=3))
    code, out, err = _run(
        ["publish", "--report-file", "-", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN, "GITHUB_REPOSITORY": REPO, "GITHUB_SHA": SHA},
        stdin=raw,
        gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code == 0, err
    data = json.loads(out)
    assert data["check_key"] == f"task-{TASK_ID}"
    assert data["check_name"] == f"Humax OS: task-{TASK_ID}"
    assert data["status"] == "created" and data["check_status"] == "in_progress"


def test_publish_must_pass_failure_completes_failure_and_exits_1(tmp_path, monkeypatch):
    gh = FakeGitHub()
    report_path = tmp_path / "fail.json"
    report_path.write_text(json.dumps(_practice_report(must_pass_failures=2)), encoding="utf-8")

    code, out, err = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA, "--check-key", "support.qa", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN},
        gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code == 1, err
    data = json.loads(out)
    assert data["status"] == "created"
    assert data["check_status"] == "completed"
    assert data["conclusion"] == "failure"
    assert data["category"] == "must_pass_failure"
    assert "Must-pass failure (2 of 10 cases failed)" in gh.check_runs[0]["output"]["title"]


def test_publish_development_must_pass_failure_exits_1(tmp_path, monkeypatch):
    gh = FakeGitHub()
    report_path = tmp_path / "dev_fail.json"
    report_path.write_text(json.dumps(_practice_report(must_pass_failures=1, development_must_pass=True)), encoding="utf-8")

    code, out, err = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--task-id", TASK_ID, "--check-key", "dev.qa"],
        env={"GITHUB_TOKEN": GH_TOKEN},
        gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code == 1, err
    assert gh.check_runs[0]["status"] == "completed" and gh.check_runs[0]["conclusion"] == "failure"
    assert "Development only. Not release acceptance." in gh.check_runs[0]["output"]["summary"]


def test_publish_run_error_completes_failure_and_exits_3(tmp_path, monkeypatch):
    gh = FakeGitHub()
    report_path = tmp_path / "err.json"
    report_path.write_text(json.dumps(_practice_report(exit_code=3, exp_status="failed")), encoding="utf-8")

    code, out, err = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA, "--check-key", "support.qa", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN},
        gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code == 3, err
    data = json.loads(out)
    assert data["status"] == "created"
    assert data["check_status"] == "completed" and data["conclusion"] == "failure"
    assert data["category"] == "run_error"


def test_publish_with_humax_decision_lookup_and_no_decision_lookup_flag(tmp_path, monkeypatch):
    gh = FakeGitHub()
    report_path = tmp_path / "result.json"
    report_path.write_text(json.dumps(_practice_report(exit_code=3)), encoding="utf-8")
    seen_humax: list[tuple[str, str, dict[str, list[str]]]] = []
    decisions = {
        (TASK_ID, SHA, None): {
            "task_id": TASK_ID, "commit_sha": SHA, "experiment_id": FINAL_EXP_ID,
            "final_check": True, "decision": "adopt", "binding_status": "current",
            "adopted_below_bar": False, "bar_version": 2, "decided_at": "2026-12-15T00:00:00Z",
        },
    }
    env = {"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY}

    # With --no-decision-lookup, Humax OS is not queried and check stays in_progress.
    code0, out0, err0 = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--check-key", "support.qa", "--no-decision-lookup", "--json"],
        env=env, humax_transport=_humax_transport(decisions, seen_humax), gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code0 == 0, err0
    assert seen_humax == []
    assert json.loads(out0)["check_status"] == "in_progress"

    # Without --no-decision-lookup, Humax OS pr_decision is queried and transitions to completed/success!
    code1, out1, err1 = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--check-key", "support.qa", "--json"],
        env=env, humax_transport=_humax_transport(decisions, seen_humax), gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code1 == 0, err1
    assert len(seen_humax) == 1
    d1 = json.loads(out1)
    assert d1["status"] == "updated" and d1["check_status"] == "completed" and d1["conclusion"] == "success"


def test_publish_with_pr_and_comment_and_fork_refusal(tmp_path, monkeypatch):
    gh = FakeGitHub()
    gh.add_pr(42, sha=SHA, repo=REPO, fork=False)
    gh.add_pr(43, sha=SHA, repo=REPO, fork=True, head_repo="forker/agent-repo")
    report_path = tmp_path / "result.json"
    report_path.write_text(json.dumps(_practice_report(exit_code=3)), encoding="utf-8")

    # Same-repo PR + --comment posts both check run and comment.
    code, out, err = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--check-key", "support.qa", "--pr", "42", "--comment", "--publisher-id", "777", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code == 0, err
    data = json.loads(out)
    assert data["status"] == "created"
    assert data["comment"]["status"] == "created" and data["comment"]["comment_id"] is not None
    assert len(gh.comments) == 1

    # Forked PR fails closed before writes with exit 2!
    before_checks, before_comments = len(gh.check_runs), len(gh.comments)
    code_fork, _, err_fork = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--check-key", "support.fork", "--pr", "43", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code_fork == 2 and "pull request" in err_fork.lower()
    assert len(gh.check_runs) == before_checks and len(gh.comments) == before_comments


def test_publish_reconcile_only_never_writes(tmp_path, monkeypatch):
    gh = FakeGitHub()
    report_path = tmp_path / "result.json"
    report_path.write_text(json.dumps(_practice_report(exit_code=3)), encoding="utf-8")
    code, out, _ = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--check-key", "support.qa", "--reconcile-only", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code == 3
    assert json.loads(out)["status"] == "uncertain"
    assert all(m == "GET" for m, _, _ in gh.requests)


def test_publish_refuses_github_token_cli_flag_and_token_to_humax(tmp_path, monkeypatch):
    report_path = tmp_path / "result.json"
    report_path.write_text(json.dumps(_practice_report(exit_code=3)), encoding="utf-8")
    # Passing --github-token on CLI argv is refused by argparse (exit 2).
    with pytest.raises(SystemExit) as exc:
        _run(["publish", "--result-file", str(report_path), "--github-token", GH_TOKEN], monkeypatch=monkeypatch)
    assert exc.value.code == 2

    # Missing GITHUB_TOKEN env fails with exit 2 before network.
    gh = FakeGitHub()
    code_missing, _, err_missing = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA],
        env={}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code_missing == 2 and gh.requests == [] and "GITHUB_TOKEN" in err_missing

    # Sending GITHUB_TOKEN as HUMAX_API_KEY fails with exit 2 before any network call!
    seen_humax: list[Any] = []
    code_leak, _, err_leak = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA],
        env={"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": GH_TOKEN},
        humax_transport=_humax_transport({}, seen_humax),
        gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code_leak == 2 and seen_humax == [] and gh.requests == [] and GH_TOKEN not in err_leak


def test_publish_comment_requires_pr_and_publisher_id(tmp_path, monkeypatch):
    gh = FakeGitHub()
    report_path = tmp_path / "result.json"
    report_path.write_text(json.dumps(_practice_report(exit_code=3)), encoding="utf-8")
    code, _, _ = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA, "--comment"],
        env={"GITHUB_TOKEN": GH_TOKEN}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code == 2 and gh.requests == []


# ── humax pr-check sync ──────────────────────────────────────────────────


@pytest.mark.parametrize("decision_val,binding,below_bar,want_status,want_conclusion,want_title_part", [
    ("adopt", "current", False, "completed", "success", "Adopted"),
    ("adopt", "current", True, "completed", "success", "Adopted below the bar"),
    ("keep_current", "current", False, "completed", "failure", "Kept current version"),
    ("reject", None, False, "completed", "failure", "Rejected"),
    ("defer", None, False, "in_progress", None, "deferred"),
    ("adopt", "stale", False, "in_progress", None, "not current"),
    (None, None, False, "in_progress", None, "Pending human decision"),
])
def test_sync_direct_mode_decision_transitions(
    monkeypatch, decision_val, binding, below_bar, want_status, want_conclusion, want_title_part
):
    gh = FakeGitHub()
    orig_body = "## Humax OS evaluation\n\nFixed: 3 · Broken: 0\n\n[Open evaluation](https://humax.example.test/#/e)"
    row = gh.add_check(
        name="Humax OS: support.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID}:{EXP_ID}",
        status="in_progress", conclusion=None, title="Pending human decision", summary=orig_body,
        details_url=f"{HUMAX_URL}/#/experiments/{EXP_ID}",
    )
    if decision_val == "reject":
        # Practice rejection lives on experiment_id, while commit_sha Final check lookup returns None!
        decisions = {
            (TASK_ID, SHA, EXP_ID): {
                "task_id": TASK_ID, "commit_sha": SHA, "experiment_id": EXP_ID,
                "final_check": False, "decision": "reject", "binding_status": None,
                "adopted_below_bar": False, "bar_version": 2, "decided_at": "2026-12-15T00:00:00Z",
            },
        }
    else:
        decisions = {
            (TASK_ID, SHA, None): {
                "task_id": TASK_ID, "commit_sha": SHA, "experiment_id": FINAL_EXP_ID if decision_val else None,
                "final_check": bool(decision_val), "decision": decision_val, "binding_status": binding,
                "adopted_below_bar": below_bar, "bar_version": 2 if decision_val else None,
                "decided_at": "2026-12-15T00:00:00Z" if decision_val else None,
            },
        }
    code, out, err = _run(
        ["sync", "--repo", REPO, "--sha", SHA, "--task-id", TASK_ID, "--experiment-id", EXP_ID,
         "--check-key", "support.qa", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY},
        humax_transport=_humax_transport(decisions),
        gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code == 0, err
    data = json.loads(out)
    assert data["errors"] == 0 and len(data["synced"]) == 1
    item = data["synced"][0]
    assert item["check_run_id"] == row["id"]
    assert item["check_status"] == want_status and item["conclusion"] == want_conclusion
    assert want_title_part in row["output"]["title"]
    if want_status == "in_progress":
        assert "Fixed: 3 · Broken: 0" in row["output"]["summary"]
    if decision_val is None:
        # No write attempted when still pending with no decision!
        assert not any(m in ("POST", "PATCH") for m, _, _ in gh.requests)


def test_sync_never_flips_completed_must_pass_failure_green(monkeypatch):
    gh = FakeGitHub()
    row = gh.add_check(
        name="Humax OS: support.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID}:{EXP_ID}",
        status="completed", conclusion="failure",
        title="Must-pass failure (1 of 10 cases failed)",
        summary="**Must-pass failure (1 of 10 cases failed)**\n\nOriginal failure details.",
    )
    decisions = {
        (TASK_ID, SHA, None): {
            "task_id": TASK_ID, "commit_sha": SHA, "experiment_id": FINAL_EXP_ID,
            "final_check": True, "decision": "adopt", "binding_status": "current",
            "adopted_below_bar": False, "bar_version": 2, "decided_at": "2026-12-15T00:00:00Z",
        },
    }
    code, out, err = _run(
        ["sync", "--repo", REPO, "--sha", SHA, "--task-id", TASK_ID, "--experiment-id", EXP_ID,
         "--check-key", "support.qa", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY},
        humax_transport=_humax_transport(decisions),
        gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code == 0, err
    item = json.loads(out)["synced"][0]
    assert item["status"] == "unchanged"
    assert item["check_status"] == "completed" and item["conclusion"] == "failure"
    assert row["status"] == "completed" and row["conclusion"] == "failure"
    assert "Original failure details." in row["output"]["summary"]
    assert not any(m in ("POST", "PATCH") for m, _, _ in gh.requests)


def test_sync_pr_discovery_skips_foreign_unrelated_and_completed_checks_and_refuses_forks(monkeypatch):
    gh = FakeGitHub()
    gh.add_pr(10, sha=SHA, repo=REPO, fork=False)
    gh.add_pr(11, sha=SHA_B, repo=REPO, fork=True, head_repo="stranger/agent-repo")
    pending = gh.add_check(
        name="Humax OS: support.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID}:{EXP_ID}",
        status="in_progress", details_url=f"{HUMAX_URL}/#/experiments/{EXP_ID}",
    )
    foreign = gh.add_check(
        name="Humax OS: foreign.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID_2}:{EXP_ID_2}",
        status="in_progress", app_id=99999,
    )
    must_pass = gh.add_check(
        name="Humax OS: safety.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID_2}:{EXP_ID_2}",
        status="completed", conclusion="failure", title="Must-pass failure (1 of 10 cases failed)",
    )
    gh.add_check(name="CI / pytest", sha=SHA, external_id="other", status="in_progress")

    decisions = {
        (TASK_ID, SHA, None): {
            "task_id": TASK_ID, "commit_sha": SHA, "experiment_id": FINAL_EXP_ID,
            "final_check": True, "decision": "adopt", "binding_status": "current",
            "adopted_below_bar": False, "bar_version": 2, "decided_at": "2026-12-15T00:00:00Z",
        },
    }
    env = {"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY}
    code, out, err = _run(
        ["sync", "--repo", REPO, "--pr", "10", "--json"],
        env=env, humax_transport=_humax_transport(decisions), gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code == 0, err
    data = json.loads(out)
    assert len(data["synced"]) == 1 and data["synced"][0]["check_run_id"] == pending["id"]
    assert pending["status"] == "completed" and pending["conclusion"] == "success"
    assert pending["details_url"] == f"{HUMAX_URL}/#/experiments/{EXP_ID}"
    # Foreign and completed must-pass checks untouched!
    assert foreign["status"] == "in_progress"
    assert must_pass["status"] == "completed" and must_pass["conclusion"] == "failure"

    # Explicit forked PR fails closed with exit 2 and zero writes!
    gh.requests.clear()
    code_fork, _, err_fork = _run(
        ["sync", "--repo", REPO, "--pr", "11"],
        env=env, humax_transport=_humax_transport(decisions), gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code_fork == 2 and "pull request" in err_fork.lower()
    assert not any(m in ("POST", "PATCH") for m, _, _ in gh.requests)


def test_sync_all_open_prs_paginates_skips_forks_and_syncs_multiple_prs(monkeypatch):
    gh = FakeGitHub()
    gh.per_page_override = 2  # Force pagination across 3 PRs without following Link header URL.
    gh.add_pr(1, sha=SHA, repo=REPO, fork=False)
    gh.add_pr(2, sha="c" * 40, repo=REPO, fork=True, head_repo="forker/agent-repo")
    gh.add_pr(3, sha=SHA_B, repo=REPO, fork=False)

    c1 = gh.add_check(name="Humax OS: task-a", sha=SHA, external_id=f"humax:v1:{TASK_ID}:{EXP_ID}", status="in_progress")
    c3 = gh.add_check(name="Humax OS: task-b", sha=SHA_B, external_id=f"humax:v1:{TASK_ID_2}:{EXP_ID_2}", status="in_progress")
    decisions = {
        (TASK_ID, SHA, None): {
            "task_id": TASK_ID, "commit_sha": SHA, "experiment_id": FINAL_EXP_ID,
            "final_check": True, "decision": "adopt", "binding_status": "current",
            "adopted_below_bar": False, "bar_version": 2, "decided_at": "2026-12-15T00:00:00Z",
        },
        (TASK_ID_2, SHA_B, None): {
            "task_id": TASK_ID_2, "commit_sha": SHA_B, "experiment_id": FINAL_EXP_ID,
            "final_check": True, "decision": "keep_current", "binding_status": "current",
            "adopted_below_bar": False, "bar_version": 2, "decided_at": "2026-12-15T00:00:00Z",
        },
    }
    code, out, err = _run(
        ["sync", "--repo", REPO, "--all-open-prs", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY},
        humax_transport=_humax_transport(decisions),
        gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code == 0, err
    data = json.loads(out)
    assert data["skipped_forks"] == 1
    assert data["errors"] == 0
    assert len(data["synced"]) == 2
    assert c1["status"] == "completed" and c1["conclusion"] == "success"
    assert c3["status"] == "completed" and c3["conclusion"] == "failure"


def test_sync_validation_and_upstream_error_handling(monkeypatch):
    gh = FakeGitHub()
    gh.add_pr(10, sha=SHA, repo=REPO, fork=False)
    gh.add_check(name="Humax OS: support.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID}:{EXP_ID}", status="in_progress")
    env = {"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY}

    # Missing target mode (--sha / --pr / --all-open-prs) -> exit 2
    code, _, _ = _run(["sync", "--repo", REPO], env=env, gh_transport=gh.transport(), monkeypatch=monkeypatch)
    assert code == 2

    # Missing Humax credentials -> exit 2 before network
    code2, _, _ = _run(
        ["sync", "--repo", REPO, "--pr", "10"],
        env={"GITHUB_TOKEN": GH_TOKEN}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code2 == 2 and gh.requests == []

    # Humax API failure -> exit 3
    code3, out3, _ = _run(
        ["sync", "--repo", REPO, "--pr", "10", "--json"],
        env=env, humax_transport=_humax_transport({}, fail=True), gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code3 == 3 and json.loads(out3)["errors"] == 1
    assert GH_TOKEN not in out3 and HUMAX_KEY not in out3

    # GitHub outage -> exit 3
    gh.fail_path = f"/repos/{REPO}/pulls"
    code4, _, err4 = _run(
        ["sync", "--repo", REPO, "--all-open-prs"],
        env=env, humax_transport=_humax_transport({}), gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code4 == 3 and GH_TOKEN not in err4

    # Ambiguous --pr + --sha without --task-id/--experiment-id -> exit 2
    code5, _, _ = _run(
        ["sync", "--repo", REPO, "--pr", "10", "--sha", SHA],
        env=env, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code5 == 2

    # Non-finite timeout or control character in HUMAX_API_KEY -> exit 2 before network
    gh.fail_path = None
    gh.requests.clear()
    code6, _, _ = _run(
        ["sync", "--repo", REPO, "--pr", "10", "--timeout", "nan"],
        env=env, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    code7, _, _ = _run(
        ["sync", "--repo", REPO, "--pr", "10"],
        env={**env, "HUMAX_API_KEY": f"{HUMAX_KEY}\n"}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code6 == 2 and code7 == 2 and gh.requests == []


def test_publish_comment_skipped_when_check_fails_on_token_leak(tmp_path, monkeypatch):
    gh = FakeGitHub()
    gh.add_pr(42, sha=SHA, repo=REPO, fork=False)
    rep = _practice_report(exit_code=3)
    rep["experiment"]["name"] = f"leaked {GH_TOKEN}"
    report_path = tmp_path / "leak.json"
    report_path.write_text(json.dumps(rep), encoding="utf-8")
    code, out, _ = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--pr", "42", "--comment", "--publisher-id", "777", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code == 3
    data = json.loads(out)
    assert data["status"] == "failed" and data["comment"]["status"] == "skipped"
    assert gh.requests == [] and GH_TOKEN not in out


def test_sync_sha_discovery_mode_filters_by_check_key(monkeypatch):
    gh = FakeGitHub()
    c1 = gh.add_check(name="Humax OS: keep.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID}:{EXP_ID}", status="in_progress")
    c2 = gh.add_check(name="Humax OS: other.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID_2}:{EXP_ID_2}", status="in_progress")
    decisions = {
        (TASK_ID, SHA, None): {
            "task_id": TASK_ID, "commit_sha": SHA, "experiment_id": FINAL_EXP_ID,
            "final_check": True, "decision": "adopt", "binding_status": "current",
            "adopted_below_bar": False, "bar_version": 2, "decided_at": "2026-12-15T00:00:00Z",
        },
    }
    code, out, err = _run(
        ["sync", "--repo", REPO, "--sha", SHA, "--check-key", "keep.qa", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY},
        humax_transport=_humax_transport(decisions), gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code == 0, err
    assert len(json.loads(out)["synced"]) == 1
    assert c1["status"] == "completed" and c1["conclusion"] == "success"
    assert c2["status"] == "in_progress"


# ── Regression tests for PR review findings (H1, H2, M1, M2) ────────────


def test_h1_publish_comment_scrubs_link_secrets_and_never_bypasses_allowlist_for_pr_replay(tmp_path, monkeypatch):
    gh = FakeGitHub()
    gh.add_pr(42, sha=SHA, repo=REPO, fork=False)

    # (a) URL fragment containing humax_live_* and email in data["link"] must be stripped from comment & check run.
    rep_link = _practice_report(exit_code=3)
    rep_link["link"] = f"{HUMAX_URL}/#/experiments/{EXP_ID}#humax_live_leaked_frag_999&user=alice@example.com"
    p_link = tmp_path / "link_secret.json"
    p_link.write_text(json.dumps(rep_link), encoding="utf-8")
    code_a, _, err_a = _run(
        ["publish", "--result-file", str(p_link), "--repo", REPO, "--sha", SHA,
         "--check-key", "link.qa", "--pr", "42", "--comment", "--publisher-id", "777", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code_a == 0, err_a
    blob_a = json.dumps(gh.check_runs) + json.dumps(gh.comments)
    assert "humax_live_leaked_frag_999" not in blob_a and "alice@example.com" not in blob_a

    # (b) Hybrid kind == "pr_replay" payload with secrets/emails in cluster title & ui_url must NOT bypass allowlist/scrub!
    rep_replay = _practice_report(exit_code=3)
    rep_replay["kind"] = "pr_replay"
    rep_replay["ui_url"] = "https://humax.example.test/#fcg_secret_replay_token"
    rep_replay["pr_replay"] = {
        "id": EXP_ID, "status": "completed", "verdict": "no_clear_difference", "sample_size": 10,
        "summary": {
            "total_traces": 10, "diverged_count": 0, "diverged_share": 0.0,
            "clusters": [{"title": "Leak bob@example.com humax_live_replay_999 fcg_grant_777", "count": 1}],
        },
    }
    p_replay = tmp_path / "replay_leak.json"
    p_replay.write_text(json.dumps(rep_replay), encoding="utf-8")
    code_b, _, err_b = _run(
        ["publish", "--result-file", str(p_replay), "--repo", REPO, "--sha", SHA,
         "--check-key", "replay.qa", "--pr", "42", "--comment", "--publisher-id", "777", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code_b == 0, err_b
    blob_b = json.dumps(gh.check_runs) + json.dumps(gh.comments)
    for secret in ("bob@example.com", "humax_live_replay_999", "fcg_grant_777", "fcg_secret_replay_token"):
        assert secret not in blob_b

    # (c) Configured HUMAX_API_KEY echoed in link or experiment name fails closed with zero GitHub writes!
    gh.requests.clear()
    rep_key = _practice_report(exit_code=3)
    rep_key["link"] = f"{HUMAX_URL}/#/experiments/{EXP_ID}?k={HUMAX_KEY}"
    p_key = tmp_path / "api_key_leak.json"
    p_key.write_text(json.dumps(rep_key), encoding="utf-8")
    code_c, out_c, _ = _run(
        ["publish", "--result-file", str(p_key), "--repo", REPO, "--sha", SHA,
         "--check-key", "apikey.qa", "--pr", "42", "--comment", "--publisher-id", "777",
         "--no-decision-lookup", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN, "HUMAX_API_KEY": HUMAX_KEY},
        gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code_c == 3
    assert json.loads(out_c)["status"] == "failed"
    assert gh.requests == [] and HUMAX_KEY not in out_c


def test_h2_sync_blocks_must_pass_bypass_in_discovery_and_direct_modes(monkeypatch):
    gh = FakeGitHub()
    gh.add_pr(42, sha=SHA, repo=REPO, fork=False)
    mp_row = gh.add_check(
        name="Humax OS: support.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID}:{EXP_ID}",
        status="completed", conclusion="failure",
        title="Must-pass failure (1 of 10 cases failed)",
        summary="**Must-pass failure (1 of 10 cases failed)**\n\nOriginal failure.",
    )
    rerun_row = gh.add_check(
        name="Humax OS: support.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID}:{EXP_ID_2}",
        status="in_progress", conclusion=None, title="Pending human decision",
        summary="## Humax OS evaluation\n\nRe-run summary.",
    )
    decisions = {
        (TASK_ID, SHA, None): {
            "task_id": TASK_ID, "commit_sha": SHA, "experiment_id": FINAL_EXP_ID,
            "final_check": True, "decision": "adopt", "binding_status": "current",
            "adopted_below_bar": False, "bar_version": 2, "decided_at": "2026-12-15T00:00:00Z",
        },
    }
    env = {"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY}

    # (a) Discovery mode (--pr and --all-open-prs) must NOT flip rerun_row green when mp_row has Must-pass failure!
    for mode_args in (["--pr", "42"], ["--all-open-prs"]):
        gh.requests.clear()
        code, out, err = _run(
            ["sync", "--repo", REPO, *mode_args, "--json"],
            env=env, humax_transport=_humax_transport(decisions), gh_transport=gh.transport(), monkeypatch=monkeypatch,
        )
        assert code == 0, err
        data = json.loads(out)
        assert data["errors"] == 0 and len(data["synced"]) == 1
        assert data["synced"][0]["status"] == "unchanged"
        assert data["synced"][0]["check_run_id"] == mp_row["id"]
        assert data["synced"][0]["check_status"] == "completed" and data["synced"][0]["conclusion"] == "failure"
        assert rerun_row["status"] == "in_progress" and rerun_row["conclusion"] is None
        assert mp_row["status"] == "completed" and mp_row["conclusion"] == "failure"
        assert not any(m in ("POST", "PATCH") for m, _, _ in gh.requests)

    # (b) Direct mode with a DIFFERENT experiment_id (FINAL_EXP_ID) on same commit & check_key must NOT POST or bypass!
    gh.requests.clear()
    code_d, out_d, err_d = _run(
        ["sync", "--repo", REPO, "--sha", SHA, "--task-id", TASK_ID, "--experiment-id", FINAL_EXP_ID,
         "--check-key", "support.qa", "--json"],
        env=env, humax_transport=_humax_transport(decisions), gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code_d == 0, err_d
    d_item = json.loads(out_d)["synced"][0]
    assert d_item["status"] == "unchanged" and d_item["check_run_id"] == mp_row["id"]
    assert d_item["check_status"] == "completed" and d_item["conclusion"] == "failure"
    assert not any(m in ("POST", "PATCH") for m, _, _ in gh.requests)

    # (c) Direct mode with NO existing owned check run on SHA_B refuses to POST a brand-new check run!
    gh.requests.clear()
    code_new, out_new, err_new = _run(
        ["sync", "--repo", REPO, "--sha", SHA_B, "--task-id", TASK_ID, "--experiment-id", FINAL_EXP_ID,
         "--check-key", "support.qa", "--json"],
        env=env, humax_transport=_humax_transport({(TASK_ID, SHA_B, None): decisions[(TASK_ID, SHA, None)]}),
        gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code_new == 0, err_new
    new_item = json.loads(out_new)["synced"][0]
    assert new_item["status"] == "skipped" and new_item["check_run_id"] is None
    assert not any(m in ("POST", "PATCH") for m, _, _ in gh.requests)


def test_m1_json_emit_remains_valid_and_redacts_quoted_and_escaped_secrets(tmp_path, monkeypatch):
    gh = FakeGitHub()
    report_path = tmp_path / "result.json"
    report_path.write_text(json.dumps(_practice_report(exit_code=3)), encoding="utf-8")

    # (a) --check-key fcg_eval --json must produce valid JSON (not eat closing quote via fcg_\S+)!
    code1, out1, err1 = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--check-key", "fcg_eval", "--json"],
        env={"GITHUB_TOKEN": GH_TOKEN}, gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code1 == 0, err1
    parsed1 = json.loads(out1)
    assert parsed1["check_key"] == "[redacted]" and "fcg_eval" not in out1

    # (b) Error strings ending in secret patterns must remain valid JSON!
    for secret_tail in ("humax_live_tail_secret_999", "fcg_tail_grant_123", "Bearer tok_tail_xyz", "secret=tailval1234"):
        def _err_transport(req: httpx.Request, tail: str = secret_tail) -> httpx.Response:
            return httpx.Response(500, json={"detail": f"boom {tail}"})

        code_e, out_e, _ = _run(
            ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
             "--check-key", "support.qa", "--json"],
            env={"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY},
            humax_transport=httpx.MockTransport(_err_transport), gh_transport=gh.transport(), monkeypatch=monkeypatch,
        )
        assert code_e == 3
        parsed_e = json.loads(out_e)
        assert secret_tail not in out_e and parsed_e["status"] == "failed"

    # (c) Token containing quotes/backslashes (e.g. ghs_ab"cd\ef_123456) must be redacted cleanly inside JSON!
    quoted_gh = 'ghs_ab"cd\\ef_123456'
    quoted_key = 'humax_live_q"u\\ote_999'

    def _echo_secret(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": f"echo {quoted_gh} and {quoted_key}"})

    code_q, out_q, _ = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--check-key", "support.qa", "--json"],
        env={"GITHUB_TOKEN": quoted_gh, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": quoted_key},
        humax_transport=httpx.MockTransport(_echo_secret), gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code_q == 3
    parsed_q = json.loads(out_q)
    assert parsed_q["status"] == "failed"
    for leaked in (quoted_gh, json.dumps(quoted_gh)[1:-1], quoted_key, json.dumps(quoted_key)[1:-1]):
        assert leaked not in out_q


def test_m2_direct_sync_preserves_details_url_and_forked_pr_blocks_before_humax(tmp_path, monkeypatch):
    gh = FakeGitHub()
    gh.add_pr(42, sha=SHA, repo=REPO, fork=False)
    gh.add_pr(43, sha=SHA, repo=REPO, fork=True, head_repo="forker/agent-repo")
    compare_url = f"{HUMAX_URL}/#/agents/a1/compare?base=b1&candidate={EXP_ID}"
    row = gh.add_check(
        name="Humax OS: support.qa", sha=SHA, external_id=f"humax:v1:{TASK_ID}:{EXP_ID}",
        status="in_progress", details_url=compare_url,
    )
    decisions = {
        (TASK_ID, SHA, None): {
            "task_id": TASK_ID, "commit_sha": SHA, "experiment_id": FINAL_EXP_ID,
            "final_check": True, "decision": "adopt", "binding_status": "current",
            "adopted_below_bar": False, "bar_version": 2, "decided_at": "2026-12-15T00:00:00Z",
        },
    }
    env = {"GITHUB_TOKEN": GH_TOKEN, "HUMAX_ENDPOINT": HUMAX_URL, "HUMAX_API_KEY": HUMAX_KEY}

    # (a) Direct sync Adopt preserves details_url and [Open evaluation](...) link in summary!
    code_ok, _, err_ok = _run(
        ["sync", "--repo", REPO, "--sha", SHA, "--task-id", TASK_ID, "--experiment-id", EXP_ID,
         "--check-key", "support.qa", "--pr", "42", "--json"],
        env=env, humax_transport=_humax_transport(decisions), gh_transport=gh.transport(), monkeypatch=monkeypatch,
    )
    assert code_ok == 0, err_ok
    assert row["status"] == "completed" and row["conclusion"] == "success"
    assert row["details_url"] == compare_url
    assert f"[Open evaluation]({compare_url})" in row["output"]["summary"]

    # (b) Forked --pr in BOTH publish --pr AND direct sync --pr fails closed (exit 2) with ZERO Humax OS calls!
    report_path = tmp_path / "result.json"
    report_path.write_text(json.dumps(_practice_report(exit_code=3)), encoding="utf-8")
    seen_humax: list[Any] = []
    code_fp, _, err_fp = _run(
        ["publish", "--result-file", str(report_path), "--repo", REPO, "--sha", SHA,
         "--check-key", "support.qa", "--pr", "43"],
        env=env, humax_transport=_humax_transport(decisions, seen_humax), gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code_fp == 2 and seen_humax == [] and "pull request" in err_fp.lower()

    code_fs, _, err_fs = _run(
        ["sync", "--repo", REPO, "--sha", SHA, "--task-id", TASK_ID, "--experiment-id", EXP_ID,
         "--check-key", "support.qa", "--pr", "43"],
        env=env, humax_transport=_humax_transport(decisions, seen_humax), gh_transport=gh.transport(),
        monkeypatch=monkeypatch,
    )
    assert code_fs == 2 and seen_humax == [] and "pull request" in err_fs.lower()
