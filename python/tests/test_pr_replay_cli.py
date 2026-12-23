"""Tests for Client PR replay methods, humax replay CLI, pr_replay_summary, pr_replay_junit_xml, and publisher."""
from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from typing import Any

import httpx
import pytest

from humax_sdk import Client, HumaxError, cli, publish_pr_comment, publisher, report
from humax_sdk.config import Config

AGENT_ID = "a0000000-0000-0000-0000-000000000001"
REPLAY_ID = "f0000000-0000-0000-0000-000000000099"
SHA_HEX = "a" * 64
COMMIT_SHA = "deadbeef" * 5


def _replay_run(
    verdict: str = "improvement",
    *,
    status: str = "completed",
    reason: str = "paired_ci_above_zero",
    paired_n: int = 20,
    total_traces: int = 20,
    baseline_pass_rate: float | None = 0.40,
    candidate_pass_rate: float | None = 0.95,
    baseline_wilson: list[float] | None = None,
    candidate_wilson: list[float] | None = None,
    diff_estimate: float | None = 0.55,
    diff_ci_low: float | None = 0.25,
    diff_ci_high: float | None = 0.80,
    mcnemar_mid_p: float | None = 0.0002,
    diverged_count: int = 0,
    diverged_tools: list[str] | None = None,
    gray_zone_verified_count: int = 3,
    cost_delta_usd: float | None = 0.0125,
    latency_p50_delta_ms: float | None = -25.0,
    latency_p95_delta_ms: float | None = 18.5,
    new_clusters: list[dict[str, Any]] | None = None,
    resolved_clusters: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": REPLAY_ID,
        "workspace_id": "w0000000-0000-0000-0000-000000000001",
        "project_id": "p0000000-0000-0000-0000-000000000001",
        "agent_id": AGENT_ID,
        "commit_sha": COMMIT_SHA,
        "pr_number": 42,
        "candidate_config": {
            "system_prompt_set": True,
            "system_prompt_sha256": "b" * 64,
            "model_id": "eu.amazon.nova-pro-v1:0",
            "max_tokens": 1024,
            "mock_tool_names": ["get_policy"],
            "effective_max_budget_usd": "2.00",
        },
        "slice_seed_sha256": "c" * 64,
        "sample_size": total_traces,
        "baseline_pass_rate": baseline_pass_rate,
        "candidate_pass_rate": candidate_pass_rate,
        "verdict": verdict,
        "summary": {
            "verdict": verdict,
            "reason": reason,
            "paired_n": paired_n,
            "baseline_pass_rate": baseline_pass_rate,
            "candidate_pass_rate": candidate_pass_rate,
            "baseline_wilson": baseline_wilson if baseline_wilson is not None else [0.219, 0.613],
            "candidate_wilson": candidate_wilson if candidate_wilson is not None else [0.764, 0.991],
            "diff_estimate": diff_estimate,
            "diff_ci_low": diff_ci_low,
            "diff_ci_high": diff_ci_high,
            "mcnemar_mid_p": mcnemar_mid_p,
            "diverged_count": diverged_count,
            "total_traces": total_traces,
            "diverged_share": (diverged_count / total_traces) if total_traces else 0.0,
            "both_pass": 8,
            "baseline_only": 0,
            "candidate_only": 11,
            "both_fail": 1,
            "diverged_tools": diverged_tools or [],
            "not_replayable_count": 0,
            "gray_zone_verified_count": gray_zone_verified_count,
            "cost_delta_usd": cost_delta_usd,
            "latency_p50_delta_ms": latency_p50_delta_ms,
            "latency_p95_delta_ms": latency_p95_delta_ms,
            "baseline_latency_p50_ms": 200.0,
            "candidate_latency_p50_ms": 175.0,
            "baseline_latency_p95_ms": 400.0,
            "candidate_latency_p95_ms": 418.5,
            "new_failure_clusters": new_clusters or [],
            "resolved_failure_clusters": resolved_clusters or [],
            "stratum_counts": {"discovery_cluster": 6, "passed": 14},
            "effective_max_budget_usd": "2.00",
        },
        "cost_usd": "0.145000",
        "status": status,
        "created_at": "2026-12-08T12:00:00+00:00",
        "completed_at": "2026-12-08T12:00:08+00:00",
    }


class _ReplayAPI:
    def __init__(self, run_payload: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, str, dict[str, Any] | None, dict[str, str]]] = []
        self.run_payload = run_payload or _replay_run()
        self.agents = [{"id": AGENT_ID, "name": "support-bot", "service_name": "support-bot", "kind": "otlp"}]
        self.error: tuple[int, dict[str, Any]] | None = None

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        self.calls.append((req.method, req.url.path, body, dict(req.url.params)))
        if self.error is not None:
            status, detail = self.error
            return httpx.Response(status, json={"detail": detail})
        if (req.method, req.url.path) == ("GET", "/v1/connected-agents"):
            return httpx.Response(200, json=self.agents)
        if (req.method, req.url.path) == ("POST", "/v1/experiments/pr-replay"):
            return httpx.Response(201, json=self.run_payload)
        if (req.method, req.url.path) == ("GET", f"/v1/experiments/pr-replay/{REPLAY_ID}"):
            return httpx.Response(200, json=self.run_payload)
        if (req.method, req.url.path) == ("GET", "/v1/experiments/pr-replay"):
            return httpx.Response(200, json=[self.run_payload])
        return httpx.Response(404, json={"detail": {"code": "not_found", "message": "not found"}})


def _make_client(api: _ReplayAPI) -> Client:
    cfg = Config(project="support-bot", api_key="humax_live_test_key", endpoint="https://api.test", ui_url="https://app.test")
    return Client(cfg, transport=httpx.MockTransport(api), sleep=lambda _: None)


# ── 1. Client methods ──────────────────────────────────────────────────────


def test_client_pr_replay_methods_send_exact_routes_and_payloads() -> None:
    api = _ReplayAPI()
    c = _make_client(api)
    try:
        started = c.start_pr_replay(
            AGENT_ID,
            commit_sha=COMMIT_SHA,
            pr_number=42,
            system_prompt="Be helpful and concise.",
            model_id="eu.amazon.nova-pro-v1:0",
            max_tokens=512,
            mock_tools={"get_policy": {"refund_days": 30}},
            sample_size=25,
            max_budget_usd=2.5,
            window_hours=48,
        )
        assert started["id"] == REPLAY_ID
        method, path, body, _ = api.calls[-1]
        assert (method, path) == ("POST", "/v1/experiments/pr-replay")
        assert body == {
            "agent_id": AGENT_ID,
            "commit_sha": COMMIT_SHA,
            "pr_number": 42,
            "system_prompt": "Be helpful and concise.",
            "model_id": "eu.amazon.nova-pro-v1:0",
            "max_tokens": 512,
            "mock_tools": {"get_policy": {"refund_days": 30}},
            "sample_size": 25,
            "max_budget_usd": "2.5",
            "window_days": 2,
            "write_tools": [],  # tells the server that this client can show a different write
        }

        c.start_pr_replay(AGENT_ID, window_days=14)
        assert api.calls[-1][2]["window_days"] == 14

        fetched = c.pr_replay(REPLAY_ID)
        assert fetched["id"] == REPLAY_ID
        assert api.calls[-1][:2] == ("GET", f"/v1/experiments/pr-replay/{REPLAY_ID}")

        listed = c.list_pr_replays(AGENT_ID, limit=15)
        assert len(listed) == 1
        assert api.calls[-1][:2] == ("GET", "/v1/experiments/pr-replay")
        assert api.calls[-1][3] == {"agent_id": AGENT_ID, "limit": "15"}
    finally:
        c.close()


@pytest.mark.parametrize("hours,expected_days", [(1, 1), (24, 1), (25, 2), (72, 3)])
def test_client_window_hours_converts_up_to_whole_days(hours: int, expected_days: int) -> None:
    api = _ReplayAPI()
    c = _make_client(api)
    try:
        c.start_pr_replay(AGENT_ID, window_hours=hours)
        assert api.calls[-1][2]["window_days"] == expected_days
    finally:
        c.close()


def test_client_pr_replay_validates_inputs_before_network() -> None:
    api = _ReplayAPI()
    c = _make_client(api)
    try:
        with pytest.raises(HumaxError, match="agent_id"):
            c.start_pr_replay("   ")
        with pytest.raises(HumaxError, match="sample_size"):
            c.start_pr_replay(AGENT_ID, sample_size=101)
        with pytest.raises(HumaxError, match="window_hours or window_days"):
            c.start_pr_replay(AGENT_ID, window_hours=24, window_days=7)
        with pytest.raises(HumaxError, match="max_budget_usd"):
            c.start_pr_replay(AGENT_ID, max_budget_usd="-1")
        with pytest.raises(HumaxError, match="max_budget_usd"):
            c.start_pr_replay(AGENT_ID, max_budget_usd=True)
        with pytest.raises(HumaxError, match="mock_tools"):
            c.start_pr_replay(AGENT_ID, mock_tools={"bad": "not-a-dict"})  # type: ignore[dict-item]
        for bad in ("search_kb", [""], [1]):
            for field in ("reuse_tools", "write_tools"):
                with pytest.raises(HumaxError, match=field):
                    c.start_pr_replay(AGENT_ID, **{field: bad})  # type: ignore[arg-type]
        with pytest.raises(HumaxError, match="mock_tools"):
            c.start_pr_replay(AGENT_ID, mock_tools={"bad": {"x": float("nan")}})
        for bad_id in (
            "../escape",
            f"{REPLAY_ID}?foo=1",
            f"{REPLAY_ID}#frag",
            f" {REPLAY_ID} ",
            f"{REPLAY_ID}\n",
            f"{REPLAY_ID}%2fextra",
            "not-a-uuid",
        ):
            with pytest.raises(HumaxError, match="replay_id"):
                c.pr_replay(bad_id)
        with pytest.raises(HumaxError, match="limit"):
            c.list_pr_replays(AGENT_ID, limit=0)
        assert api.calls == []
    finally:
        c.close()


# ── 2. All 5 Case Table Verdicts & CLI Exit Codes ──────────────────────────


@pytest.mark.parametrize(
    ("verdict", "status", "fail_on", "expected_code"),
    [
        ("improvement", "completed", "regression", 0),
        ("improvement", "completed", "inconclusive", 0),
        ("improvement", "completed", "never", 0),
        ("no_clear_difference", "completed", "regression", 0),
        ("no_clear_difference", "completed", "inconclusive", 0),
        ("no_clear_difference", "completed", "never", 0),
        ("regression", "completed", "regression", 1),
        ("regression", "completed", "inconclusive", 1),
        ("regression", "completed", "never", 0),
        ("inconclusive_diverged", "completed", "regression", 0),
        ("inconclusive_diverged", "completed", "never", 0),
        ("inconclusive_diverged", "completed", "inconclusive", 2),
        ("error", "failed", "regression", 2),
        ("error", "failed", "inconclusive", 2),
        ("error", "failed", "never", 2),
        ("improvement", "queued", "regression", 2),
        ("improvement", "running", "never", 2),
        ("no_clear_difference", "running", "regression", 2),
    ],
)
def test_cli_replay_enforces_all_verdict_exit_codes(
    tmp_path, verdict: str, status: str, fail_on: str, expected_code: int,
) -> None:
    run_obj = _replay_run(
        verdict,
        status=status,
        reason="sandbox_verifier_unavailable" if verdict == "error" else "ok",
        diverged_count=6 if verdict == "inconclusive_diverged" else 0,
        diverged_tools=["charge_card"] if verdict == "inconclusive_diverged" else [],
    )
    api = _ReplayAPI(run_obj)
    c = _make_client(api)
    out, err = io.StringIO(), io.StringIO()
    md_path = tmp_path / "replay.md"
    junit_path = tmp_path / "replay.xml"
    try:
        code = cli.main(
            [
                "replay", "--agent", AGENT_ID, "--commit", COMMIT_SHA, "--pr-number", "42",
                "--fail-on", fail_on, "--report-file", str(md_path), "--junit", str(junit_path), "--json",
            ],
            out=out, err=err, client=c,
        )
    finally:
        c.close()

    assert code == expected_code
    # Agent UUID bypasses GET /v1/connected-agents so minimal agent-scoped keys work.
    assert [m_p[:2] for m_p in api.calls] == [("POST", "/v1/experiments/pr-replay")]
    payload = json.loads(out.getvalue())
    assert payload["kind"] == "pr_replay"
    assert payload["exit_code"] == expected_code
    assert payload["verdict"] == verdict
    assert md_path.is_file() and "## Humax PR Replay:" in md_path.read_text(encoding="utf-8")
    root = ET.fromstring(junit_path.read_text(encoding="utf-8"))
    assert root.tag == "testsuites"


def test_cli_replay_reads_files_resolves_agent_name_and_prints_text(tmp_path) -> None:
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("You are a careful refund specialist.", encoding="utf-8")
    mock_file = tmp_path / "mocks.json"
    mock_file.write_text(json.dumps({"get_policy": {"window_days": 30}}), encoding="utf-8")

    api = _ReplayAPI(_replay_run("improvement"))
    c = _make_client(api)
    out, err = io.StringIO(), io.StringIO()
    try:
        code = cli.main(
            [
                "replay", "--agent", "support-bot", "--commit", COMMIT_SHA, "--pr-number", "42",
                "--system-prompt-file", str(prompt_file), "--model-id", "eu.amazon.nova-pro-v1:0",
                "--max-tokens", "768", "--mock-tools-file", str(mock_file), "--reuse-tools", " search_kb, get_policy ,", "--write-tools", "issue_refund,",
                "--sample-size", "30", "--budget", "1.50", "--window-hours", "72",
            ],
            out=out, err=err, client=c,
        )
    finally:
        c.close()

    assert code == 0 and err.getvalue() == ""
    assert [m_p[:2] for m_p in api.calls] == [
        ("GET", "/v1/connected-agents"),
        ("POST", "/v1/experiments/pr-replay"),
    ]
    sent = api.calls[1][2]
    assert sent["agent_id"] == AGENT_ID
    assert sent["system_prompt"] == "You are a careful refund specialist."
    assert sent["mock_tools"] == {"get_policy": {"window_days": 30}}
    assert sent["reuse_tools"] == ["search_kb", "get_policy"] and sent["write_tools"] == ["issue_refund"]
    assert sent["max_tokens"] == 768
    assert sent["sample_size"] == 30
    assert sent["max_budget_usd"] == "1.50"
    assert sent["window_days"] == 3
    text = out.getvalue()
    assert "PR Replay verdict: Improvement" in text
    assert "95% CI" in text
    assert "Monitor: https://app.test/#/agents/" in text


def test_cli_replay_rejects_bad_files_and_flags_with_exit_2_and_zero_calls(tmp_path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    bad_shape = tmp_path / "list.json"
    bad_shape.write_text('["not-an-object"]', encoding="utf-8")
    bad_nan = tmp_path / "nan.json"
    bad_nan.write_text('{"tool": {"v": NaN}}', encoding="utf-8")

    for extra in (
        ["--mock-tools-file", str(bad_json)],
        ["--mock-tools-file", str(bad_shape)],
        ["--mock-tools-file", str(bad_nan)],
        ["--system-prompt-file", str(tmp_path / "missing.txt")],
        ["--commit", "not-a-hex-sha!"],
    ):
        api = _ReplayAPI()
        c = _make_client(api)
        out, err = io.StringIO(), io.StringIO()
        try:
            code = cli.main(["replay", "--agent", AGENT_ID, *extra], out=out, err=err, client=c)
        finally:
            c.close()
        assert code == 2
        assert "Error:" in err.getvalue()
        assert api.calls == []


# ── 3. pr_replay_summary() Markdown Rendering & Injection Escaping ─────────


def test_pr_replay_summary_renders_all_statistics_clusters_and_deltas() -> None:
    run_obj = _replay_run(
        "regression",
        diff_estimate=-0.55,
        diff_ci_low=-0.78,
        diff_ci_high=-0.25,
        mcnemar_mid_p=0.00005,
        diverged_count=2,
        diverged_tools=["lookup_invoice"],
        gray_zone_verified_count=4,
        cost_delta_usd=0.025,
        latency_p50_delta_ms=45.0,
        latency_p95_delta_ms=110.5,
        new_clusters=[{
            "signature_hash": "d" * 64,
            "failure_class": "tool_error",
            "title": "Billing API HTTP 500",
            "summary": "HTTP 500 for [REDACTED]",
            "count": 11,
            "trace_ids": ["tr-1"],
            "citations": [{"trace_id": "tr-1", "span_id": "sp-9", "quote": "HTTP 500 for [REDACTED]", "source_sha256": SHA_HEX}],
        }],
        resolved_clusters=[{
            "signature_hash": "e" * 64,
            "failure_class": "timeout",
            "title": "Legacy DB lookup timeout",
            "summary": "Timed out",
            "count": 2,
            "trace_ids": ["tr-2"],
            "citations": [{"trace_id": "tr-2", "span_id": "sp-2", "quote": "Timed out after 5s", "source_sha256": "1" * 64}],
        }],
    )
    md = report.pr_replay_summary(run_obj, base_url="https://app.test")
    lines = md.splitlines()
    # The count is new (#4089): a run of an older server has no row for it.
    assert "Tool answers from other requests" not in md
    counted = {**run_obj, "summary": {**run_obj["summary"], "tool_answers": 14, "other_request_answers": 3, "other_request_traces": 2}}
    assert "| Tool answers from other requests | 3 / 14 (in 2 traces) |" in report.pr_replay_summary(counted).splitlines()
    counted["summary"].update(other_request_answers=0, other_request_traces=0)
    assert "| Tool answers from other requests | 0 / 14 |" in report.pr_replay_summary(counted).splitlines()
    counted["summary"]["not_replayable_count"] = 1
    assert "lookup\\_invoice; 1 more could not be replayed |" in report.pr_replay_summary(counted)
    assert lines[0] == f"<!-- humax-pr-replay:{AGENT_ID} -->"
    assert "## Humax PR Replay: Regression" in md
    assert "40.0% (95% CI 21.9%–61.3%)" in md
    assert "95.0% (95% CI 76.4%–99.1%)" in md
    assert "-55.0 pp (95% CI -78.0 to -25.0 pp)" in md
    assert "| McNemar mid-p | < 0.0001 |" in md
    assert "| Diverged traces | 2 / 20 (10.0%) — missing read-only mocks: lookup\\_invoice |" in md
    assert "| Gray-zone execution-verified traces | 4 |" in md
    assert "+0.025000 USD" in md and "0.145000 USD" in md
    assert "200.0 ms -> 175.0 ms (+45.0 ms)" in md
    assert "400.0 ms -> 418.5 ms (+110.5 ms)" in md
    assert "### New failure clusters" in md
    assert "Billing API HTTP 500" in md and f"sha256 {SHA_HEX[:12]}" in md
    assert "### Resolved failure clusters" in md
    assert "Legacy DB lookup timeout" in md and "sha256 111111111111" in md
    # Raw trace/span quotes MUST be omitted by default from public PR summaries
    assert "Quote:" not in md
    assert "HTTP 500 for [REDACTED]" not in md
    assert "Timed out after 5s" not in md
    assert "Evidence: trace tr-1, span sp-9" in md
    assert f"[View in Humax OS](https://app.test/#/agents/{AGENT_ID}/monitor)" in md

    # Explicit opt-in include_quotes=True renders bounded quotes when requested
    md_with_quotes = report.pr_replay_summary(run_obj, base_url="https://app.test", include_quotes=True)
    assert "Quote:" in md_with_quotes and "Timed out after 5s" in md_with_quotes


def test_pr_replay_outcome_rejects_non_completed_statuses() -> None:
    for st in ("queued", "running", "cancelled", "", None):
        run = _replay_run("improvement", status="completed")
        run["status"] = st
        code, msg = report.pr_replay_outcome(run, fail_on="never")
        assert code == report.USAGE
        assert msg and "did not complete" in msg


def test_pr_replay_summary_no_clear_difference_and_inconclusive_and_error() -> None:
    ncd = report.pr_replay_summary(_replay_run(
        "no_clear_difference", diff_estimate=0.10, diff_ci_low=-0.12, diff_ci_high=0.31, mcnemar_mid_p=0.25,
    ))
    assert "## Humax PR Replay: No clear difference" in ncd
    assert "crosses zero" in ncd and "underpowered" in ncd

    div = report.pr_replay_summary(_replay_run(
        "inconclusive_diverged", diverged_count=6, total_traces=20, diverged_tools=["charge_card", "send_sms"],
    ))
    assert "## Humax PR Replay: Inconclusive (tool replay diverged on 6/20 traces)" in div
    assert "charge\\_card" in div and "send\\_sms" in div

    err = report.pr_replay_summary(_replay_run("error", status="failed", reason="sandbox_verifier_unavailable"))
    assert "## Humax PR Replay: Replay failed closed (sandbox\\_verifier\\_unavailable)" in err


def test_a_different_write_leads_the_report_unless_the_verdict_is_worse() -> None:
    writes = [{"trace_id": "t1", "tool": "issue_refund", "change": "changed", "arguments": ["amount"]},
              {"trace_id": "t2", "tool": "issue_refund", "change": "changed", "arguments": ["amount"]},
              {"trace_id": "t3", "tool": "send|sms", "change": "missing", "arguments": []},
              {"trace_id": "t4", "tool": "odd", "change": "from a newer server", "arguments": []}]

    def with_writes(verdict: str, **kw: Any) -> dict[str, Any]:
        run = _replay_run(verdict, **kw)
        run["summary"].update(different_write_count=4, different_writes=writes)
        return run

    for verdict in ("no_clear_difference", "improvement"):
        run = with_writes(verdict)
        md = report.pr_replay_summary(run)
        assert "## Humax PR Replay: Different writes on 4/20 traces" in md
        assert "Nothing was executed. Check these writes before you merge." in md
        assert "| Different writes | 4 / 20: issue\\_refund (other arguments: amount) x2, send\\|sms (not made) |" in md.splitlines()
        assert any("Different writes: 4: issue_refund (other arguments: amount) x2" in line for line in report.pr_replay_lines(run))
        assert report.pr_replay_outcome(run) == (report.OK, None)
        code, why = report.pr_replay_outcome(run, fail_on="inconclusive")
        assert code == report.USAGE and "4/20" in str(why)
        assert report.pr_replay_outcome(run, fail_on="never") == (report.OK, None)
    odd = with_writes("improvement")
    odd["summary"]["different_writes"] = [{"tool": "a\n::warning::b", "change": "changed", "arguments": ["x\ny", "AKIAIOSFODNN7EXAMPLE"]}]
    shown = "\n".join(report.pr_replay_lines(odd))
    assert "a ::warning::b (other arguments: x y, [redacted])" in shown and "\n::warning" not in shown and "AKIA" not in shown
    worse = with_writes("regression")
    assert "## Humax PR Replay: Regression" in report.pr_replay_summary(worse) and "| Different writes | 4 / 20" in report.pr_replay_summary(worse)
    assert report.pr_replay_outcome(worse)[0] == report.REGRESSION
    assert "Different writes" not in report.pr_replay_summary(_replay_run("no_clear_difference"))


def test_pr_replay_summary_escapes_markdown_and_html_injection_and_bounds_quotes() -> None:
    evil_quote = "A" * 260 + "\n# Heading\n| col | [xss](javascript:alert(1)) <script>bad()</script> @everyone `code` AKIAIOSFODNN7EXAMPLE"
    aws_key = "AKIAIOSFODNN7EXAMPLE"
    bearer_tok = "Bearer secret_token_9876543210"
    jwt_tok = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcDEF123456"
    run_obj = _replay_run(
        "error",
        status="failed",
        reason=f"fail --> <img src=x onerror=1> {bearer_tok}",
        diverged_count=3,
        diverged_tools=["bad|tool`name"],
        new_clusters=[{
            "signature_hash": "f" * 64,
            "failure_class": "evil|class",
            "title": f"Inject\n[link](https://evil.test) @admin {aws_key} {jwt_tok}",
            "count": 1,
            "citations": [{"trace_id": "tr|1", "span_id": "sp`2", "quote": evil_quote, "source_sha256": "not-a-sha"}],
        }],
    )
    run_obj["agent_id"] = "agent-->evil"
    md = report.pr_replay_summary(run_obj, base_url="javascript:alert(1)")
    assert md.splitlines()[0] == "<!-- humax-pr-replay:agent-evil -->"
    assert "<script>" not in md and "<img" not in md
    assert "@everyone" not in md and "@admin" not in md
    assert "javascript:alert(1)" not in md
    assert "[link](https://evil.test)" not in md
    assert "sha256" not in md  # Invalid non-64-hex digest omitted
    # Raw quote omitted by default AND secrets scrubbed from title/reason
    assert "Quote:" not in md and "AAAA" not in md
    for leaked in (aws_key, "secret_token_9876543210", jwt_tok):
        assert leaked not in md
    assert "bad\\|tool\\`name" in md

    # Even with explicit include_quotes=True, quote is bounded, escaped, and secret-scrubbed
    md_q = report.pr_replay_summary(run_obj, base_url="javascript:alert(1)", include_quotes=True)
    assert "A" * 220 not in md_q
    assert "<script>" not in md_q and "@everyone" not in md_q and aws_key not in md_q


# ── 4. pr_replay_junit_xml() ───────────────────────────────────────────────


def test_pr_replay_junit_xml_for_all_verdicts_and_control_chars() -> None:
    imp_xml = report.pr_replay_junit_xml(_replay_run("improvement"))
    imp_root = ET.fromstring(imp_xml)
    assert (imp_root.attrib["tests"], imp_root.attrib["failures"], imp_root.attrib["errors"]) == ("1", "0", "0")

    reg_run = _replay_run("regression", new_clusters=[{
        "title": "Bad\x00Tool\x07", "failure_class": "tool_error", "count": 5,
        "citations": [{"trace_id": "tr-9", "quote": "SENSITIVE_QUOTE_BODY\x00bad", "source_sha256": SHA_HEX}],
    }])
    reg_xml = report.pr_replay_junit_xml(reg_run)
    assert "SENSITIVE_QUOTE_BODY" not in reg_xml
    assert "trace=tr-9" in reg_xml
    reg_root = ET.fromstring(reg_xml)
    assert (reg_root.attrib["tests"], reg_root.attrib["failures"], reg_root.attrib["errors"]) == ("2", "2", "0")

    div_run = _replay_run("inconclusive_diverged", diverged_count=7, diverged_tools=["charge_card"])
    assert ET.fromstring(report.pr_replay_junit_xml(div_run, fail_on="regression")).attrib["errors"] == "0"
    div_fail = ET.fromstring(report.pr_replay_junit_xml(div_run, fail_on="inconclusive"))
    assert div_fail.attrib["errors"] == "1"
    assert "charge_card" in (div_fail.find(".//error").text or "")

    err_root = ET.fromstring(report.pr_replay_junit_xml(_replay_run("error", status="failed", reason="budget_exceeded")))
    assert err_root.attrib["errors"] == "1"


# ── 5. Publisher integration for kind="pr_replay" ──────────────────────────


def test_publish_pr_comment_supports_pr_replay_reports_idempotently() -> None:
    repo, pr_num, pub_id, key, token = "owner/repo", 42, 77, "agent.pr-replay", "github_token_value"
    issue_url = f"{publisher.API}/repos/{repo}/issues/{pr_num}"
    comments: list[dict[str, Any]] = []

    def gh(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == f"/repos/{repo}/pulls/{pr_num}":
            return httpx.Response(200, json={"number": pr_num, "base": {"repo": {"full_name": repo}}})
        if req.method == "GET" and req.url.path == f"/repos/{repo}/issues/{pr_num}/comments":
            return httpx.Response(200, json=comments)
        if req.method == "GET" and req.url.path.startswith(f"/repos/{repo}/issues/comments/"):
            return httpx.Response(200, json=comments[0])
        body = json.loads(req.content)["body"]
        if req.method == "POST":
            comments.append({"id": 101, "body": body, "user": {"id": pub_id}, "issue_url": issue_url})
            return httpx.Response(201, json=comments[0])
        comments[0]["body"] = body
        return httpx.Response(200, json=comments[0])

    result = {
        "kind": "pr_replay", "exit_code": 0, "reason": None, "verdict": "improvement",
        "fail_on": "regression", "pr_replay": _replay_run("improvement"), "ui_url": "https://app.test",
    }
    first = publish_pr_comment(result, repository=repo, pull_request=pr_num, check_key=key,
                               github_token=token, publisher_id=pub_id, transport=httpx.MockTransport(gh))
    assert first.status == "created" and first.comment_id == 101
    assert comments[0]["body"].splitlines()[0] == report.comment_marker(key)
    assert "## Humax PR Replay: Improvement" in comments[0]["body"]

    second = publish_pr_comment(result, repository=repo, pull_request=pr_num, check_key=key,
                                github_token=token, publisher_id=pub_id, transport=httpx.MockTransport(gh))
    assert second.status == "unchanged" and second.comment_id == 101
