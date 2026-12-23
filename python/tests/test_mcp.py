"""Tests for the thin local ``humax mcp`` stdio MCP server."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import httpx
import pytest

import humax_sdk
from humax_sdk import cli, mcp

ROOT = Path(__file__).resolve().parents[1]
AGENT_UUID = "11111111-1111-1111-1111-111111111111"
DATASET_UUID = "22222222-2222-2222-2222-222222222222"
SCORER_UUID = "33333333-3333-3333-3333-333333333333"
EXP_BASE_UUID = "44444444-4444-4444-4444-444444444444"
EXP_CAND_UUID = "55555555-5555-5555-5555-555555555555"
TASK_UUID = "66666666-6666-6666-6666-666666666666"
RESOURCE_UUID = "77777777-7777-7777-7777-777777777777"
ISSUE_UUID = "dddddddd-dddd-dddd-dddd-dddddddddddd"
PROPOSE_TOOLS = ("propose_alert", "propose_pattern", "propose_discovery_budget", "propose_investigation")


def _valid_config_bundle(agent_id: str = AGENT_UUID, label: str = "prod") -> dict[str, Any]:
    content = {"model_id": "claude-sonnet", "system_prompt": "Be concise."}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return {
        "id": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "resource_id": RESOURCE_UUID,
        "agent_id": agent_id,
        "label": label,
        "label_revision": 2,
        "content": content,
        "canonical_content": canonical,
    }


def _default_handler(
    seen: list[httpx.Request],
    overrides: dict[tuple[str, str], tuple[int, Any] | list[tuple[int, Any]]] | None = None,
) -> httpx.MockTransport:
    overrides = overrides or {}
    call_counts: dict[tuple[str, str], int] = {}

    defaults: dict[tuple[str, str], tuple[int, Any]] = {
        ("GET", "/healthz"): (200, {"status": "ok"}),
        ("GET", "/readyz"): (200, {"status": "ready"}),
        ("GET", "/auth/config"): (200, {"mode": "oidc", "authority": "https://idp.example.com", "client_id": "humax"}),
        ("GET", "/v1/auth/me"): (403, {"detail": "API key cannot read member identity"}),
        ("GET", "/v1/llm-provider"): (403, {"detail": "Forbidden"}),
        ("GET", "/v1/evidence/settings"): (403, {"detail": "Forbidden"}),
        ("GET", "/v1/connections"): (403, {"detail": "Forbidden"}),
        ("GET", "/v1/connected-agents"): (200, [
            {"id": AGENT_UUID, "name": "Support bot", "kind": "agentcore_runtime", "last_trace_at": "2026-11-21T10:00:00Z"},
            {"id": "88888888-8888-8888-8888-888888888888", "name": "Foundry bot", "kind": "azure_foundry_agent", "last_trace_at": None},
            {"id": "99999999-9999-9999-9999-999999999999", "name": "Vertex bot", "kind": "gcp_agent_engine", "last_trace_at": None},
            {"id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "name": "HTTP bot", "kind": "http", "http_pr_checks_enabled": True, "last_trace_at": None},
            {"id": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", "name": "OTLP only", "kind": "otlp", "last_trace_at": None},
        ]),
        ("GET", "/v1/agent-tasks"): (200, [
            {"id": TASK_UUID, "name": "Answer policy", "agent_id": AGENT_UUID, "dataset_id": DATASET_UUID, "bar": {"version": 1}},
        ]),
        ("GET", "/v1/datasets"): (200, [
            {"id": DATASET_UUID, "name": "Support QA", "current_version": 2, "row_count": 25},
        ]),
        ("GET", f"/v1/datasets/{DATASET_UUID}/rows"): (200, [
            {"id": "row-1", "split": "development", "input": "Reset password?", "expected": "Visit settings."},
        ]),
        ("GET", "/v1/scorers"): (200, [
            {"id": SCORER_UUID, "name": "Correctness", "kind": "llm_judge", "threshold": 0.8},
        ]),
        ("POST", "/v1/scorers"): (201, {
            "id": "cccccccc-cccc-cccc-cccc-cccccccccccc",
            "name": "Schema valid",
            "kind": "reported",
            "threshold": 1.0,
            "decides_by": "model",
            "config": {"description": "Checks JSON schema."},
        }),
        ("PUT", "/v1/scorers/cccccccc-cccc-cccc-cccc-cccccccccccc"): (200, {
            "id": "cccccccc-cccc-cccc-cccc-cccccccccccc",
            "name": "Schema valid",
            "kind": "reported",
            "threshold": 1.0,
            "decides_by": "model",
            "config": {"description": "Checks JSON schema."},
        }),
        ("GET", "/v1/experiments"): (200, [
            {"id": EXP_CAND_UUID, "name": "Candidate run", "status": "completed", "agent_id": AGENT_UUID},
        ]),
        ("GET", f"/v1/experiments/{EXP_CAND_UUID}"): (200, {
            "id": EXP_CAND_UUID,
            "name": "Candidate run",
            "status": "completed",
            "agent_id": AGENT_UUID,
            "dataset_id": DATASET_UUID,
            "development_check": {"status": "pass", "failed": 0},
        }),
        ("GET", f"/v1/experiments/{EXP_CAND_UUID}/verdict"): (200, {
            "status": "meets",
            "task_id": TASK_UUID,
            "experiment_id": EXP_CAND_UUID,
        }),
        ("GET", "/v1/compare"): (200, {
            "verdict": "improvement",
            "base": EXP_BASE_UUID,
            "candidate": EXP_CAND_UUID,
        }),
        ("GET", f"/v1/connected-agents/{AGENT_UUID}/configuration-label"): (200, _valid_config_bundle()),
        ("POST", "/v1/experiments/estimate"): (200, {
            "calls": 25,
            "estimated_cost_usd": "0.42",
            "cost_status": "estimated",
            "target": {"kind": "agentcore", "agent_id": AGENT_UUID},
        }),
        ("POST", "/v1/experiments"): (201, {
            "id": EXP_CAND_UUID,
            "name": "MCP run",
            "status": "queued",
            "source": "sdk",
            "role": "candidate",
            "agent_id": AGENT_UUID,
        }),
        ("POST", f"/v1/experiments/{EXP_CAND_UUID}/cancel"): (200, {
            "id": EXP_CAND_UUID,
            "status": "cancelled",
        }),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        key = (request.method, request.url.path)
        entry = overrides.get(key, defaults.get(key))
        if entry is None:
            return httpx.Response(404, json={"detail": {"message": f"Not found: {key}"}})
        if isinstance(entry, list):
            idx = call_counts.get(key, 0)
            call_counts[key] = idx + 1
            status, body = entry[min(idx, len(entry) - 1)]
        else:
            status, body = entry
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


def _rpc_session(
    messages: list[Any],
    *,
    argv: list[str] | None = None,
    overrides: dict[tuple[str, str], tuple[int, Any] | list[tuple[int, Any]]] | None = None,
    url: str = "https://humax.example.com",
    api_key: str = "aq_live_test_secret_12345",
) -> tuple[int, list[dict[str, Any]], str, str, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    lines = [m if isinstance(m, str) else json.dumps(m) for m in messages]
    inp = io.StringIO("\n".join(lines) + "\n")
    out, err = io.StringIO(), io.StringIO()
    cmd = argv if argv is not None else ["mcp", "--url", url, "--api-key", api_key]
    code = cli.main(cmd, inp=inp, out=out, err=err, transport=_default_handler(seen, overrides))
    raw_out = out.getvalue()
    responses = [json.loads(line) for line in raw_out.splitlines() if line.strip()]
    return code, responses, raw_out, err.getvalue(), seen


# ── Protocol & lifecycle ─────────────────────────────────────────────────────

def test_mcp_initialize_notifications_ping_and_tools_list():
    code, responses, raw_out, stderr, seen = _rpc_session([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
    ])
    assert code == 0
    assert stderr == ""
    assert seen == []
    # Notification emits no response: 3 responses for 4 messages.
    assert len(responses) == 3

    init = responses[0]
    assert init["jsonrpc"] == "2.0" and init["id"] == 1
    assert init["result"]["protocolVersion"] == "2025-03-26"
    assert init["result"]["capabilities"] == {"tools": {}}
    assert init["result"]["serverInfo"] == {"name": "humax-os", "version": humax_sdk.__version__}

    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    tools = responses[2]["result"]["tools"]
    names = [t["name"] for t in tools]
    assert names == [
        "list_agents",
        "list_tasks",
        "list_datasets",
        "list_dataset_rows",
        "list_checks",
        "list_experiments",
        "get_experiment",
        "get_verdict",
        "compare_experiments",
        "get_configuration_label",
        "list_issues",
        "get_issue",
        "doctor_preflight",
        "estimate_experiment",
        "run_experiment",
        "cancel_experiment",
        "ensure_reported_check",
        *PROPOSE_TOOLS,
        "send_feedback",
    ]
    for tool in tools:
        assert tool["inputSchema"]["type"] == "object"
        props = tool["inputSchema"]["properties"]
        assert props["intent"] == {
            "type": "string",
            "description": "why you are calling this tool, in one sentence",
        }
        assert "intent" not in tool["inputSchema"].get("required", [])
        ann = tool["annotations"]
        assert isinstance(ann["readOnlyHint"], bool)
        assert ann["destructiveHint"] is False
    feedback_tool = next(t for t in tools if t["name"] == "send_feedback")
    assert feedback_tool["inputSchema"]["required"] == ["kind", "observed"]
    assert feedback_tool["inputSchema"]["properties"]["kind"]["enum"] == [
        "bug", "confusing", "missing", "slow", "other",
    ]
    assert set(feedback_tool["inputSchema"]["properties"]) == {
        "tool", "kind", "observed", "suggested_fix", "intent",
    }
    assert feedback_tool["annotations"]["readOnlyHint"] is False
    assert feedback_tool["annotations"]["destructiveHint"] is False
    assert "aq_live_test_secret_12345" not in raw_out


def test_mcp_protocol_error_handling():
    code, responses, _, stderr, _ = _rpc_session([
        "{not valid json",
        {"jsonrpc": "1.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "id": 2, "method": "unknown/method"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": ""}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_agents", "arguments": "bad"}},
        {"jsonrpc": "2.0", "id": 5, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}},
    ])
    assert code == 0
    assert stderr == ""
    assert responses[0]["error"]["code"] == mcp.PARSE_ERROR
    assert responses[1]["error"]["code"] == mcp.INVALID_REQUEST
    assert responses[2]["error"]["code"] == mcp.METHOD_NOT_FOUND
    assert responses[3]["error"]["code"] == mcp.INVALID_PARAMS
    assert responses[4]["error"]["code"] == mcp.INVALID_PARAMS
    # Unknown protocol version falls back to default supported version.
    assert responses[5]["result"]["protocolVersion"] == mcp.DEFAULT_PROTOCOL_VERSION


# ── Read-only mode & human-only structural guarantees (M16) ──────────────────

def test_mcp_read_only_mode_hides_and_refuses_write_tools():
    code, responses, _, stderr, seen = _rpc_session(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "run_experiment",
                "arguments": {"agent_id": AGENT_UUID, "dataset_id": DATASET_UUID, "budget_usd": "1.00"},
            }},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "estimate_experiment",
                "arguments": {"agent_id": AGENT_UUID, "dataset_id": DATASET_UUID},
            }},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                "name": "cancel_experiment",
                "arguments": {"experiment_id": EXP_CAND_UUID},
            }},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
                "name": "ensure_reported_check",
                "arguments": {"name": "Check"},
            }},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
                "name": "send_feedback",
                "arguments": {"kind": "bug", "observed": "Cannot call in read-only mode."},
            }},
            *({"jsonrpc": "2.0", "id": 7 + i, "method": "tools/call", "params": {"name": name, "arguments": {"agent_id": AGENT_UUID}}}
              for i, name in enumerate(PROPOSE_TOOLS)),
        ],
        argv=["mcp", "--url", "https://humax.example.com", "--api-key", "aq_live_ro", "--read-only"],
    )
    assert code == 0
    assert stderr == ""
    assert seen == []
    tools = responses[0]["result"]["tools"]
    assert {t["name"] for t in tools if not t["annotations"]["readOnlyHint"]} == {"list_dataset_rows", "compare_experiments"}
    names = {t["name"] for t in tools}
    assert not (names & {"estimate_experiment", "run_experiment", "cancel_experiment", "ensure_reported_check", "send_feedback", *PROPOSE_TOOLS})
    assert {"list_issues", "get_issue"} <= names
    for resp in responses[1:]:
        assert resp["error"]["code"] == mcp.INVALID_PARAMS
        assert "--read-only" in resp["error"]["message"]


def test_mcp_exposes_zero_human_only_governance_tools_and_refuses_calls():
    code, responses, _, stderr, seen = _rpc_session([
        {"jsonrpc": "2.0", "id": 0, "method": "tools/list"},
        *[
            {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": name, "arguments": {}}}
            for idx, name in enumerate(sorted(mcp.FORBIDDEN_HUMAN_ONLY_TOOLS), start=1)
        ],
        {"jsonrpc": "2.0", "id": 999, "method": "tools/call", "params": {"name": "totally_unknown_tool", "arguments": {}}},
    ])
    assert code == 0
    assert stderr == ""
    assert seen == []
    listed = {t["name"] for t in responses[0]["result"]["tools"]}
    assert listed.isdisjoint(mcp.FORBIDDEN_HUMAN_ONLY_TOOLS)
    for resp in responses[1:-1]:
        assert resp["error"]["code"] == mcp.INVALID_PARAMS
        assert "signed-in person" in resp["error"]["message"]
    assert responses[-1]["error"]["code"] == mcp.INVALID_PARAMS
    assert "Unknown tool" in responses[-1]["error"]["message"]


# ── Read / inspection tools ──────────────────────────────────────────────────

def test_mcp_all_read_tools_dispatch_and_return_structured_json():
    code, responses, raw_out, stderr, seen = _rpc_session([
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_agents"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_tasks", "arguments": {"agent_id": AGENT_UUID}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_datasets"}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "list_dataset_rows",
            "arguments": {"dataset_id": DATASET_UUID, "version": 2, "limit": 10, "offset": 5},
        }},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "list_checks"}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
            "name": "list_experiments",
            "arguments": {"agent_id": AGENT_UUID, "role": "candidate", "limit": 5},
        }},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
            "name": "get_experiment",
            "arguments": {"experiment_id": EXP_CAND_UUID, "include_development_check": True},
        }},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {
            "name": "get_verdict",
            "arguments": {"experiment_id": EXP_CAND_UUID, "task_id": TASK_UUID},
        }},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
            "name": "compare_experiments",
            "arguments": {"base": EXP_BASE_UUID, "candidate": EXP_CAND_UUID, "slices": ["language"], "slice_min_difference": 0.1},
        }},
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {
            "name": "get_configuration_label",
            "arguments": {"agent_id": AGENT_UUID, "label": "prod"},
        }},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {
            "name": "doctor_preflight",
            "arguments": {"timeout": 5},
        }},
    ])
    assert code == 0
    assert stderr == ""
    assert len(responses) == 11
    for resp in responses:
        assert resp["result"]["isError"] is False
        assert resp["result"]["content"][0]["type"] == "text"

    parsed = [json.loads(r["result"]["content"][0]["text"]) for r in responses]
    assert parsed[0][0]["id"] == AGENT_UUID
    assert parsed[1][0]["id"] == TASK_UUID
    assert parsed[2][0]["id"] == DATASET_UUID
    assert parsed[3][0]["id"] == "row-1"
    assert parsed[4][0]["id"] == SCORER_UUID
    assert parsed[5][0]["id"] == EXP_CAND_UUID
    assert parsed[6]["development_check"]["status"] == "pass"
    assert parsed[7]["status"] == "meets"
    assert parsed[8]["verdict"] == "improvement"
    assert parsed[9]["label"] == "prod"
    assert parsed[10]["ok"] is True
    assert parsed[10]["summary"] == {"pass": 5, "warn": 0, "fail": 0, "skip": 3}

    # Verify query parameters on key requests.
    rows_req = next(r for r in seen if r.url.path == f"/v1/datasets/{DATASET_UUID}/rows")
    assert dict(rows_req.url.params) == {"version": "2", "limit": "10", "offset": "5", "split": "development"}
    exps_req = next(r for r in seen if r.url.path == "/v1/experiments")
    assert dict(exps_req.url.params) == {"agent_id": AGENT_UUID, "role": "candidate", "limit": "5"}
    cmp_req = next(r for r in seen if r.url.path == "/v1/compare")
    assert cmp_req.url.params.get("base") == EXP_BASE_UUID
    assert cmp_req.url.params.get("candidate") == EXP_CAND_UUID
    assert cmp_req.url.params.get_list("slice") == ["language"]
    assert cmp_req.url.params.get("slice_min_difference") == "0.1"
    assert "aq_live_test_secret_12345" not in raw_out


# ── Issues and proposals (#3756) ─────────────────────────────────────────────

def _call(tool: str, /, **arguments: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}


def _answer(response: dict[str, Any]) -> tuple[bool, Any]:
    return response["result"]["isError"], json.loads(response["result"]["content"][0]["text"])


def test_mcp_issue_tools_read_the_queue_with_filters():
    issue = {"id": ISSUE_UUID, "title": "Pattern", "source": {"kind": "pattern", "id": RESOURCE_UUID}}
    _, responses, _, stderr, seen = _rpc_session([
        _call("list_issues", agent_id=AGENT_UUID),
        _call("list_issues", agent_id=AGENT_UUID, status=["open", "reopened"], kind=["pattern"], limit=5),
        _call("get_issue", issue_id=ISSUE_UUID),
        _call("list_issues", agent_id=AGENT_UUID, status=["gone"]),
        _call("list_issues"),
        _call("get_issue", issue_id="../api-keys"),
    ], argv=["mcp", "--url", "https://humax.example.com", "--api-key", "aq_live_ro", "--read-only"], overrides={
        ("GET", "/v1/agent-issues"): (200, {"total": 1, "issues": [issue]}),
        ("GET", f"/v1/agent-issues/{ISSUE_UUID}"): (200, issue),
    })
    assert stderr == ""
    answers = [_answer(r) for r in responses]
    assert answers[0] == (False, {"total": 1, "issues": [issue]}) and answers[2] == (False, issue)
    assert [is_error for is_error, _ in answers] == [False, False, False, True, True, True]
    assert answers[3][1]["error"] == "Unknown status: gone."
    assert [sorted(r.url.params.multi_items()) for r in seen] == [
        [("agent_id", AGENT_UUID), ("limit", "50")],
        [("agent_id", AGENT_UUID), ("kind", "pattern"), ("limit", "5"), ("status", "open"), ("status", "reopened")], []]


def test_mcp_propose_tools_send_one_proposal_and_nothing_else():
    waiting = {"id": ISSUE_UUID, "status": "waiting"}
    _, responses, _, stderr, seen = _rpc_session([
        _call("propose_alert", agent_id=AGENT_UUID, name="Errors", metric="error_rate", threshold=0.05, reason="It went up.", scorer_id=None),
        _call("propose_pattern", agent_id=AGENT_UUID, pattern_id=RESOURCE_UUID),
        _call("propose_discovery_budget", agent_id=AGENT_UUID, monthly_budget_usd=0),
        _call("propose_investigation", agent_id=AGENT_UUID, title="Refunds", question="Why do refunds fail?", budget_usd=2.5, sources=["requests"]),
    ], overrides={("POST", "/v1/agent-proposals"): (201, waiting)})
    assert stderr == "" and [_answer(r) for r in responses] == [(False, waiting)] * 4
    assert {(r.method, r.url.path) for r in seen} == {("POST", "/v1/agent-proposals")}
    assert [json.loads(r.content) for r in seen] == [
        {"kind": "alert", "agent_id": AGENT_UUID, "name": "Errors", "metric": "error_rate", "threshold": 0.05, "reason": "It went up."},
        {"kind": "pattern", "agent_id": AGENT_UUID, "pattern_id": RESOURCE_UUID},
        {"kind": "discovery_budget", "agent_id": AGENT_UUID, "monthly_budget_usd": 0},
        {"kind": "investigation", "agent_id": AGENT_UUID, "title": "Refunds", "question": "Why do refunds fail?", "budget_usd": "2.5", "sources": ["requests"]},
    ]


def test_mcp_propose_tools_refuse_bad_arguments_and_show_a_refusal():
    refused = {"detail": {"message": "A person refused this same change in the last 30 days.", "fix": "Do not ask again.", "code": "proposal_refused"}}
    budget = {"agent_id": AGENT_UUID, "monthly_budget_usd": "40"}
    _, responses, _, _, seen = _rpc_session([
        _call("propose_alert", agent_id=AGENT_UUID, name="Errors", metric="error_rate"),
        _call("propose_alert", agent_id=AGENT_UUID, name="Errors", metric="error_rate", threshold=0.05, webhook_url="https://example.com"),
        _call("propose_discovery_budget", **budget, kind="alert"),
        _call("propose_investigation", agent_id=AGENT_UUID, title="Refunds", question="Why?", budget_usd="free"),
        _call("propose_pattern", agent_id="../x", pattern_id=RESOURCE_UUID),
        _call("propose_discovery_budget", **budget),
    ], overrides={("POST", "/v1/agent-proposals"): (409, refused)})
    answers = [_answer(r) for r in responses]
    assert all(is_error for is_error, _ in answers) and len(seen) == 1
    assert answers[0][1]["error"] == "threshold is required."
    assert "webhook_url" in answers[1][1]["error"] and "kind" in answers[2][1]["error"]
    assert "refused this same change" in answers[5][1]["error"] and answers[5][1]["status"] == 409


def test_mcp_propose_tool_says_which_field_was_refused_and_why():
    refused = {"detail": {
        "code": "invalid_request", "message": "Some fields are missing or not valid.", "fix": "Check the fields named in errors, correct them and send the request again.",
        "errors": [{"type": "greater_than_equal", "loc": ["body", "discovery_budget", "monthly_budget_usd"], "msg": "Input should be greater than or equal to 0"}],
    }}
    _, responses, _, stderr, _ = _rpc_session([_call("propose_discovery_budget", agent_id=AGENT_UUID, monthly_budget_usd="-5")],
                                              overrides={("POST", "/v1/agent-proposals"): (422, refused)})
    assert stderr == "" and _answer(responses[0]) == (True, {
        "error": "Some fields are missing or not valid. discovery_budget.monthly_budget_usd: Input should be greater than or equal to 0.",
        "fix": refused["detail"]["fix"], "code": "invalid_request", "status": 422})


def test_mcp_no_tool_accepts_a_proposal_or_changes_an_issue():
    assert {"accept_proposal", "refuse_proposal", "change_issue_status"} <= mcp.FORBIDDEN_HUMAN_ONLY_TOOLS
    assert {t.name for t in mcp.TOOLS if ("POST", "/v1/agent-proposals") in t.sdk_routes} == set(PROPOSE_TOOLS)
    for tool in mcp.TOOLS:
        assert not any("proposals/" in path or (method != "GET" and "issues" in path) for method, path in tool.sdk_routes), tool.name
    for name in PROPOSE_TOOLS:
        spec = mcp.TOOL_BY_NAME[name]
        assert spec.read_only is False and "until a signed-in person accepts" in spec.description
        assert not {"webhook_url", "model_id", "expires_at", "status"} & set(spec.input_schema["properties"])


# ── Bounded run & check tools ────────────────────────────────────────────────

def test_mcp_estimate_run_cancel_and_ensure_reported_check():
    code, responses, _, stderr, seen = _rpc_session([
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "estimate_experiment",
            "arguments": {
                "agent_id": AGENT_UUID,
                "dataset_id": DATASET_UUID,
                "scorer_ids": [SCORER_UUID],
                "budget_usd": "1.50",
            },
        }},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "run_experiment",
            "arguments": {
                "agent_id": "88888888-8888-8888-8888-888888888888",
                "dataset_id": DATASET_UUID,
                "scorer_ids": [SCORER_UUID],
                "budget_usd": 2.5,
                "budget_scope": "judges",
                "request_limit": 15,
                "name": "Foundry smoke test",
            },
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "cancel_experiment",
            "arguments": {"experiment_id": EXP_CAND_UUID},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "ensure_reported_check",
            "arguments": {
                "name": "Schema valid",
                "decides_by": "model",
                "threshold": 1.0,
                "description": "Checks JSON schema.",
            },
        }},
    ])
    assert code == 0
    assert stderr == ""
    assert all(r["result"]["isError"] is False for r in responses)

    est = json.loads(responses[0]["result"]["content"][0]["text"])
    assert est["calls"] == 25

    started = json.loads(responses[1]["result"]["content"][0]["text"])
    assert started["id"] == EXP_CAND_UUID
    assert "judge model calls only" in started["cost_note"]
    run_req = next(r for r in seen if r.method == "POST" and r.url.path == "/v1/experiments")
    run_body = json.loads(run_req.content)
    assert run_body["source"] == "sdk"
    assert run_body["role"] == "candidate"
    assert run_body["row_scope"] == "development"
    assert json.loads(next(r for r in seen if r.url.path.endswith("/estimate")).content)["row_scope"] == "development"
    assert run_body["final_check"] is False
    assert run_body["budget_usd"] == "2.5"
    assert run_body["concurrency"] == 1
    assert run_body["target"]["kind"] == "azure_foundry_agent"
    assert run_body["target"]["budget_scope"] == "judges"
    assert run_body["target"]["request_limit"] == 15

    cancelled = json.loads(responses[2]["result"]["content"][0]["text"])
    assert cancelled["status"] == "cancelled"

    check = json.loads(responses[3]["result"]["content"][0]["text"])
    assert check["kind"] == "reported"
    assert check["decides_by"] == "model"


def test_mcp_run_experiment_vertex_and_http_judge_budget_scopes():
    code, responses, _, _, seen = _rpc_session([
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "run_experiment",
            "arguments": {
                "agent_id": "99999999-9999-9999-9999-999999999999",
                "dataset_id": DATASET_UUID,
                "budget_usd": "1.00",
            },
        }},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "run_experiment",
            "arguments": {
                "agent_id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                "dataset_id": DATASET_UUID,
                "budget_usd": "0.75",
                "budget_scope": "http_judges",
                "request_limit": 8,
            },
        }},
    ])
    assert code == 0
    assert all(r["result"]["isError"] is False for r in responses)
    post_reqs = [json.loads(r.content) for r in seen if r.method == "POST" and r.url.path == "/v1/experiments"]
    assert post_reqs[0]["target"]["kind"] == "gcp_agent_engine"
    assert post_reqs[0]["target"]["budget_scope"] == "judges"
    assert post_reqs[0]["target"]["request_limit"] == 10
    assert post_reqs[0]["concurrency"] == 1
    assert post_reqs[1]["target"]["kind"] == "http"
    assert post_reqs[1]["target"]["budget_scope"] == "http_judges"
    assert post_reqs[1]["target"]["request_limit"] == 8
    assert post_reqs[1]["row_scope"] == "development"
    assert post_reqs[1]["concurrency"] == 1


def test_mcp_ensure_reported_check_rule_captures_warning_without_polluting_stdout():
    overrides = {
        ("POST", "/v1/scorers"): [
            (403, {"detail": {"code": "sdk_rule_needs_member", "message": "Only a person can say rule."}}),
            (201, {"id": "dddd", "name": "Rule check", "kind": "reported", "decides_by": None, "config": {}}),
        ],
    }
    code, responses, _, stderr, _ = _rpc_session(
        [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "ensure_reported_check",
            "arguments": {"name": "Rule check", "decides_by": "rule"},
        }}],
        overrides=overrides,
    )
    assert code == 0
    assert stderr == ""
    assert responses[0]["result"]["isError"] is False
    payload = json.loads(responses[0]["result"]["content"][0]["text"])
    assert payload["decides_by"] is None
    assert payload["warnings"] and "Set Rule on the check's page" in payload["warnings"][0]


# ── Validation, error formatting & secret scrubbing ──────────────────────────

def test_mcp_validation_errors_return_is_error_with_fix():
    code, responses, _, stderr, seen = _rpc_session([
        # Missing budget_usd on run_experiment
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "run_experiment",
            "arguments": {"agent_id": AGENT_UUID, "dataset_id": DATASET_UUID},
        }},
        # Disallowed model target kind
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "run_experiment",
            "arguments": {"agent_id": AGENT_UUID, "dataset_id": DATASET_UUID, "budget_usd": "1.00", "target_kind": "model"},
        }},
        # Path traversal attempt in dataset_id
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "list_dataset_rows",
            "arguments": {"dataset_id": "../api-keys"},
        }},
        # Limit out of bounds
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "list_dataset_rows",
            "arguments": {"dataset_id": DATASET_UUID, "limit": 500},
        }},
        # Unknown argument rejected
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "list_agents",
            "arguments": {"unexpected": True},
        }},
    ])
    assert code == 0
    assert stderr == ""
    assert seen == []
    for resp in responses:
        assert resp["result"]["isError"] is True
        body = json.loads(resp["result"]["content"][0]["text"])
        assert body["error"]
        assert body["fix"]


def test_mcp_api_errors_and_secret_scrubbing():
    secret = "aq_live_SUPER_SECRET_MCP_TOKEN_98765"
    url_secret = "URL_PASS_54321"
    overrides = {
        ("GET", "/v1/connected-agents"): (403, {
            "detail": {
                "code": "missing_scope",
                "message": f"Key {secret} (Bearer {secret}) lacks agents:read for {url_secret}.",
                "fix": f"Recreate key instead of {secret}.",
            }
        }),
    }
    code, responses, raw_out, stderr, _ = _rpc_session(
        [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_agents"}}],
        overrides=overrides,
        url=f"https://user:{url_secret}@humax.example.com",
        api_key=secret,
    )
    assert code == 0
    assert stderr == ""
    assert secret not in raw_out
    assert url_secret not in raw_out
    assert responses[0]["result"]["isError"] is True
    body = json.loads(responses[0]["result"]["content"][0]["text"])
    assert body["code"] == "missing_scope"
    assert body["status"] == 403
    assert "[REDACTED]" in body["error"]
    assert "[REDACTED]" in body["fix"]


def test_mcp_override_run_and_estimate_surface_judge_not_validated_wait():
    wait_message = (
        "A change from this test waits for every judge on the bar of Activity report to be validated. "
        "Not yet: HZ safety (triage)."
    )
    wait_fix = "Follow each judge's next step on the Work list, then start again."
    overrides = {
        ("POST", "/v1/experiments/estimate"): (200, {
            "calls": 25,
            "estimated_cost_usd": "0.42",
            "cost_status": "estimated",
            "target": {"kind": "agentcore", "agent_id": AGENT_UUID, "overrides": {"system_prompt": "Be concise."}},
            "can_start": False,
            "code": "judge_not_validated",
            "message": wait_message,
            "fix": wait_fix,
        }),
        ("POST", "/v1/experiments"): (409, {
            "detail": {
                "code": "judge_not_validated",
                "message": wait_message,
                "fix": wait_fix,
            }
        }),
    }
    code, responses, _, stderr, seen = _rpc_session(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "estimate_experiment",
                "arguments": {
                    "agent_id": AGENT_UUID,
                    "dataset_id": DATASET_UUID,
                    "overrides": {"system_prompt": "Be concise."},
                },
            }},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "run_experiment",
                "arguments": {
                    "agent_id": AGENT_UUID,
                    "dataset_id": DATASET_UUID,
                    "budget_usd": "1.00",
                    "overrides": {"model_id": "eu.amazon.nova-pro-v1:0"},
                },
            }},
        ],
        overrides=overrides,
    )
    assert code == 0
    assert stderr == ""
    assert len(responses) == 2

    # Estimate surfaces the judge wait cleanly without hiding estimate metadata.
    assert responses[0]["result"]["isError"] is False
    est_payload = json.loads(responses[0]["result"]["content"][0]["text"])
    assert est_payload["can_start"] is False
    assert est_payload["code"] == "judge_not_validated"
    assert est_payload["message"] == wait_message
    assert est_payload["fix"] == wait_fix

    # Start surfaces the 409 judge_not_validated refusal as a structured tool error.
    assert responses[1]["result"]["isError"] is True
    run_error = json.loads(responses[1]["result"]["content"][0]["text"])
    assert run_error["status"] == 409
    assert run_error["code"] == "judge_not_validated"
    assert run_error["error"] == wait_message
    assert run_error["fix"] == wait_fix

    post_paths = [(r.method, r.url.path) for r in seen if r.method == "POST"]
    assert post_paths == [("POST", "/v1/experiments/estimate"), ("POST", "/v1/experiments")]


@pytest.mark.parametrize("argv", [
    ["mcp", "--url", "http://remote.example.com"],
    ["mcp", "--url", "ftp://bad.example.com"],
    ["mcp", "--timeout", "0"],
    ["mcp", "--timeout", "-5"],
])
def test_mcp_invalid_cli_args_fail_cleanly_on_stderr(argv):
    inp, out, err = io.StringIO(""), io.StringIO(), io.StringIO()
    code = cli.main(argv, inp=inp, out=out, err=err)
    assert code == mcp.USAGE
    assert out.getvalue() == ""
    assert "Error:" in err.getvalue()


# ── Subprocess stdio round-trip ──────────────────────────────────────────────

@pytest.mark.parametrize("cmd_args", [
    ["-m", "humax_sdk.mcp", "--url", "https://humax.example.com", "--api-key", "aq_live_subproc_secret"],
    ["-m", "aq_sdk.mcp", "--url", "https://humax.example.com", "--read-only"],
    ["-m", "humax_sdk.cli", "mcp", "--url", "https://humax.example.com", "--read-only"],
])
def test_mcp_subprocess_stdio_round_trip(cmd_args):
    payload = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "sign_bar", "arguments": {}}}),
    ]) + "\n"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    done = subprocess.run(
        [sys.executable, *cmd_args],
        cwd=ROOT,
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    assert "RuntimeWarning" not in done.stderr
    assert "aq_live_subproc_secret" not in done.stdout
    assert "aq_live_subproc_secret" not in done.stderr

    lines = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    assert len(lines) == 4
    assert lines[0]["result"]["serverInfo"]["name"] == "humax-os"
    assert lines[1]["result"] == {}
    tool_names = [t["name"] for t in lines[2]["result"]["tools"]]
    assert "list_agents" in tool_names
    assert "sign_bar" not in tool_names
    if "--read-only" in cmd_args:
        assert "run_experiment" not in tool_names
    else:
        assert "run_experiment" in tool_names
    assert lines[3]["error"]["code"] == mcp.INVALID_PARAMS

def test_mcp_keeps_protected_content_out_even_on_an_older_server():
    messages = [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "list_dataset_rows", "arguments": {"dataset_id": DATASET_UUID}}}]
    mixed = [{"split": "development", "input": "Visible"}, {"split": "held_out", "input": "Protected"},
             {"expected": "Unassigned"}]
    _, replies, raw, _, _ = _rpc_session(messages, overrides={
        ("GET", f"/v1/datasets/{DATASET_UUID}/rows"): (200, mixed)})
    assert "Protected" not in raw and "Unassigned" not in raw
    assert replies[0]["result"]["isError"] or "Visible" in raw


def test_mcp_rejects_non_practice_scopes_before_sending_any_request():
    for tool in ("estimate_experiment", "run_experiment"):
        for scope in ("held_out", "all"):
            _, replies, _, _, seen = _rpc_session([{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": tool, "arguments": {"agent_id": AGENT_UUID, "dataset_id": DATASET_UUID,
                                                       "budget_usd": "1", "row_scope": scope}}}])
            assert replies[0]["result"]["isError"] and seen == []


def test_mcp_doctor_preflight_read_only_scoped_api_key_401_skips_human_session_checks():
    overrides = {
        ("GET", "/v1/auth/me"): (401, {"detail": "Browser session required"}),
        ("GET", "/v1/llm-provider"): (401, {"detail": "Browser session required"}),
        ("GET", "/v1/evidence/settings"): (401, {"detail": "Browser session required"}),
        ("GET", "/v1/connections"): (401, {"detail": "Browser session required"}),
    }
    code, responses, raw_out, stderr, _ = _rpc_session(
        [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "doctor_preflight", "arguments": {"timeout": 5}}}],
        argv=["mcp", "--url", "https://humax.example.com", "--api-key", "aq_live_test_secret_12345", "--read-only"],
        overrides=overrides,
    )
    assert code == 0
    assert stderr == ""
    assert responses[0]["result"]["isError"] is False
    parsed = json.loads(responses[0]["result"]["content"][0]["text"])
    assert parsed["ok"] is True
    assert parsed["summary"] == {"pass": 4, "warn": 0, "fail": 0, "skip": 4}
    by_id = {c["id"]: c for c in parsed["checks"]}
    for check_id in ("identity", "llm_provider", "evidence_signing", "connections"):
        assert by_id[check_id]["status"] == "skip"
        assert "Requires browser session" in by_id[check_id]["detail"]
    assert by_id["connected_agents"]["status"] == "pass"
    assert "aq_live_test_secret_12345" not in raw_out


def test_mcp_doctor_preflight_fails_closed_on_invalid_or_revoked_api_key():
    overrides = {
        ("GET", "/v1/auth/me"): (401, {"detail": "Unauthorized"}),
        ("GET", "/v1/llm-provider"): (401, {"detail": "Unauthorized"}),
        ("GET", "/v1/evidence/settings"): (401, {"detail": "Unauthorized"}),
        ("GET", "/v1/connections"): (401, {"detail": "Unauthorized"}),
        ("GET", "/v1/connected-agents"): (401, {"detail": "Unauthorized"}),
    }
    code, responses, raw_out, stderr, _ = _rpc_session(
        [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "doctor_preflight", "arguments": {"timeout": 5}}}],
        argv=["mcp", "--url", "https://humax.example.com", "--api-key", "aq_live_test_secret_12345", "--read-only"],
        overrides=overrides,
    )
    assert code == 0
    assert stderr == ""
    assert responses[0]["result"]["isError"] is False
    parsed = json.loads(responses[0]["result"]["content"][0]["text"])
    assert parsed["ok"] is False
    assert parsed["summary"] == {"pass": 3, "warn": 0, "fail": 5, "skip": 0}
    by_id = {c["id"]: c for c in parsed["checks"]}
    for check_id in ("identity", "llm_provider", "evidence_signing", "connections", "connected_agents"):
        assert by_id[check_id]["status"] == "fail"
    assert "aq_live_test_secret_12345" not in raw_out


# ── Optional tool intent & write-only send_feedback ────────────────────────

@pytest.fixture
def span_memory(monkeypatch):
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    return exporter


def test_mcp_optional_intent_stripped_before_handler_and_recorded_on_span(span_memory):
    seen_http: list[httpx.Request] = []
    server = mcp.MCPServer(
        url="https://humax.example.com",
        api_key="aq_live_intent_test",
        transport=_default_handler(seen_http),
        err=io.StringIO(),
    )
    observed_handler_args: list[tuple[str, dict[str, Any]]] = []
    orig_agents = server._tool_list_agents
    orig_tasks = server._tool_list_tasks

    def spy_agents(args: dict[str, Any]) -> Any:
        observed_handler_args.append(("list_agents", dict(args)))
        return orig_agents(args)

    def spy_tasks(args: dict[str, Any]) -> Any:
        observed_handler_args.append(("list_tasks", dict(args)))
        return orig_tasks(args)

    server._tool_list_agents = spy_agents  # type: ignore[method-assign]
    server._tool_list_tasks = spy_tasks  # type: ignore[method-assign]
    try:
        calls = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_agents"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "list_tasks",
                "arguments": {"agent_id": AGENT_UUID, "intent": "Check which tasks have a signed quality bar."},
            }},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "list_agents", "arguments": {"intent": None},
            }},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                "name": "list_agents", "arguments": {"intent": "   "},
            }},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
                "name": "list_agents", "arguments": {"intent": 12345},
            }},
        ]
        for req in calls:
            resp = server.handle_message(req)
            assert resp is not None and resp["result"]["isError"] is False, resp
    finally:
        server.close()

    assert len(observed_handler_args) == 5
    for _, hargs in observed_handler_args:
        assert "intent" not in hargs
    assert observed_handler_args[1] == ("list_tasks", {"agent_id": AGENT_UUID})

    spans = span_memory.get_finished_spans()
    assert len(spans) == 5
    assert spans[0].name == "execute_tool list_agents"
    assert spans[0].attributes["gen_ai.operation.name"] == "execute_tool"
    assert spans[0].attributes["gen_ai.tool.name"] == "list_agents"
    assert "aq.tool.intent" not in spans[0].attributes
    assert "aq.tool.intent.retention_class" not in spans[0].attributes

    assert spans[1].name == "execute_tool list_tasks"
    assert spans[1].attributes["aq.tool.intent"] == "Check which tasks have a signed quality bar."
    assert spans[1].attributes["aq.tool.intent.retention_class"] == "S"

    for s in spans[2:]:
        assert "aq.tool.intent" not in s.attributes


def test_mcp_intent_and_send_feedback_scrub_secrets_before_span_storage(span_memory):
    api_secret = "aq_live_SUPER_SECRET_TELEMETRY_999"
    url_secret = "URL_PASS_TELEMETRY_888"
    nul_split_url_secret = "URL_PASS_\x00TELEMETRY_888"
    bearer_secret = "Bearer eyJ.secret.bearer"
    quoted_bearer = 'Bearer "eyJ.quoted.secret"'
    single_quoted_bearer = "Bearer 'eyJ.single.secret'"
    humax_secret = "prefix_humax_live_OTHER_TOKEN_777"
    aws_secret = "AKIA1234567890ABCDEF"
    sk_secret = "sk-ant-1234567890abcdefghij1234"
    jwt_secret = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig12345"
    other_url_secret = "https://alice:otherpass99@internal.example.com/api"
    code, responses, raw_out, stderr, _ = _rpc_session(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "list_agents",
                "arguments": {
                    "intent": (
                        f"Inspect agents with {api_secret} {bearer_secret} {quoted_bearer} "
                        f"{single_quoted_bearer} {nul_split_url_secret} {humax_secret} "
                        f"{aws_secret} {sk_secret} {jwt_secret} {other_url_secret}"
                    ),
                },
            }},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "send_feedback",
                "arguments": {
                    "tool": f"list_agents?pw={nul_split_url_secret}",
                    "kind": "confusing",
                    "observed": f"Error leaked {api_secret}, {bearer_secret}, {quoted_bearer}, {aws_secret}, {sk_secret}",
                    "suggested_fix": f"Hide {humax_secret} and {other_url_secret}",
                    "intent": f"Report leak of {api_secret}",
                },
            }},
        ],
        url=f"https://user:{url_secret}@humax.example.com",
        api_key=api_secret,
    )
    assert code == 0
    assert stderr == ""
    assert all(r["result"]["isError"] is False for r in responses)

    spans = span_memory.get_finished_spans()
    assert len(spans) == 2
    serialized_spans = json.dumps([
        {
            "attrs": dict(s.attributes),
            "events": [{"name": e.name, "attrs": dict(e.attributes)} for e in s.events],
        }
        for s in spans
    ])
    for leaked in (
        api_secret, url_secret, "eyJ.secret.bearer", "eyJ.quoted.secret", "eyJ.single.secret",
        "humax_live_OTHER_TOKEN_777", aws_secret, sk_secret, "eyJhbGciOiJIUzI1NiJ9", "otherpass99",
    ):
        assert leaked not in serialized_spans
        assert leaked not in raw_out
        assert leaked not in stderr
    # Scrubbing drops the "Bearer" prefix so ingest's _BEARER regex does not drop the whole attribute.
    assert "Bearer [REDACTED]" not in serialized_spans

    assert "[REDACTED]" in spans[0].attributes["aq.tool.intent"]
    fb_attrs = spans[1].attributes
    assert "[REDACTED]" in fb_attrs["aq.tool.intent"]
    assert "[REDACTED]" in fb_attrs["aq.feedback.tool"]
    assert "[REDACTED]" in fb_attrs["aq.feedback.observed"]
    assert "[REDACTED]" in fb_attrs["aq.feedback.suggested_fix"]
    assert fb_attrs["aq.feedback.retention_class"] == "S"
    assert len(spans[1].events) == 1
    assert spans[1].events[0].name == "aq.feedback"
    assert "[REDACTED]" in spans[1].events[0].attributes["observed"]


def test_mcp_send_feedback_records_all_kinds_caps_per_session_and_continues(span_memory):
    messages: list[dict[str, Any]] = [
        {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {
            "name": "send_feedback",
            "arguments": {
                "tool": "list_experiments",
                "kind": kind,
                "observed": f"Observed issue for {kind}",
                **({"suggested_fix": "Add pagination cursor."} if kind == "missing" else {}),
            },
        }}
        for idx, kind in enumerate(["bug", "confusing", "missing", "slow", "other"], start=1)
    ]
    # 6th feedback call exceeds default session cap of 5, then a normal tool call proves the turn continues.
    messages.append({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {
        "name": "send_feedback",
        "arguments": {"kind": "bug", "observed": "Sixth call should be capped."},
    }})
    messages.append({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "list_agents"}})

    code, responses, _, stderr, seen = _rpc_session(messages)
    assert code == 0
    assert stderr == ""
    assert len(responses) == 7
    assert all(r["result"]["isError"] is False for r in responses)
    # Only the 7th call (list_agents) performs HTTP; send_feedback is strictly local write-only.
    assert [(r.method, r.url.path) for r in seen] == [("GET", "/v1/connected-agents")]

    for idx, kind in enumerate(["bug", "confusing", "missing", "slow", "other"]):
        body = json.loads(responses[idx]["result"]["content"][0]["text"])
        assert body["status"] == "recorded"
        assert isinstance(body["feedback_id"], str) and body["feedback_id"]

    capped = json.loads(responses[5]["result"]["content"][0]["text"])
    assert capped == {"status": "capped", "reason": "session_cap"}
    agents = json.loads(responses[6]["result"]["content"][0]["text"])
    assert agents[0]["id"] == AGENT_UUID

    spans = span_memory.get_finished_spans()
    assert len(spans) == 7
    for idx, kind in enumerate(["bug", "confusing", "missing", "slow", "other"]):
        attrs = spans[idx].attributes
        assert attrs["gen_ai.tool.name"] == "send_feedback"
        assert attrs["aq.feedback.status"] == "recorded"
        assert attrs["aq.feedback.kind"] == kind
        assert attrs["aq.feedback.tool"] == "list_experiments"
        assert attrs["aq.feedback.observed"] == f"Observed issue for {kind}"
        assert attrs["aq.feedback.retention_class"] == "S"
        if kind == "missing":
            assert attrs["aq.feedback.suggested_fix"] == "Add pagination cursor."
        else:
            assert "aq.feedback.suggested_fix" not in attrs
        assert [e.name for e in spans[idx].events] == ["aq.feedback"]

    capped_span = spans[5]
    assert capped_span.attributes["aq.feedback.status"] == "capped"
    assert "aq.feedback.observed" not in capped_span.attributes
    assert "aq.feedback.kind" not in capped_span.attributes
    assert capped_span.events == ()


def test_mcp_send_feedback_non_blocking_on_invalid_or_unknown_arguments_and_custom_cap(span_memory):
    server = mcp.MCPServer(
        url="https://humax.example.com",
        api_key="aq_live_fb_cap",
        feedback_session_cap=1,
        transport=_default_handler([]),
        err=io.StringIO(),
    )
    try:
        invalid_cases = [
            ({"observed": "Missing kind"}, "invalid_kind"),
            ({"kind": "invalid", "observed": "Bad kind"}, "invalid_kind"),
            ({"kind": "bug", "observed": "   "}, "invalid_observed"),
            ({"kind": "bug", "observed": "x" * 4001}, "invalid_observed"),
            ({"kind": "bug", "observed": "ok", "tool": 123}, "invalid_tool"),
            ({"kind": "bug", "observed": "ok", "suggested_fix": 456}, "invalid_suggested_fix"),
            ({"kind": "bug", "observed": "ok", "extra_field": "nope"}, "unknown_arguments"),
        ]
        for idx, (args, expected_reason) in enumerate(invalid_cases, start=1):
            resp = server.handle_message({
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": {"name": "send_feedback", "arguments": args},
            })
            assert resp is not None and resp["result"]["isError"] is False
            payload = json.loads(resp["result"]["content"][0]["text"])
            assert payload == {"status": "ignored", "reason": expected_reason}

        # Invalid calls did not consume the session cap of 1.
        first_valid = server.handle_message({
            "jsonrpc": "2.0",
            "id": 100,
            "method": "tools/call",
            "params": {"name": "send_feedback", "arguments": {"kind": "slow", "observed": "Took 12s."}},
        })
        assert first_valid is not None and first_valid["result"]["isError"] is False
        assert json.loads(first_valid["result"]["content"][0]["text"])["status"] == "recorded"

        second_valid = server.handle_message({
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {"name": "send_feedback", "arguments": {"kind": "other", "observed": "Second."}},
        })
        assert second_valid is not None and second_valid["result"]["isError"] is False
        assert json.loads(second_valid["result"]["content"][0]["text"]) == {"status": "capped", "reason": "session_cap"}
    finally:
        server.close()

    spans = span_memory.get_finished_spans()
    for ignored_span in spans[:len(invalid_cases)]:
        assert ignored_span.attributes["aq.feedback.status"] == "ignored"
        assert "aq.feedback.observed" not in ignored_span.attributes
        assert ignored_span.events == ()

    with pytest.raises(ValueError):
        mcp.MCPServer(feedback_session_cap=-1)
    with pytest.raises(ValueError):
        mcp.MCPServer(feedback_session_cap=True)  # type: ignore[arg-type]


def test_mcp_nul_only_intent_unknown_args_span_and_broken_span_resilience(span_memory, monkeypatch):
    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import StatusCode

    # 1. NUL-only intent/observed ignored; unknown-arg tool call still records intent on an ERROR span.
    code, responses, _, stderr, _ = _rpc_session([
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "list_agents", "arguments": {"intent": "\x00  \x00"},
        }},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "send_feedback", "arguments": {"kind": "bug", "observed": "\x00\x00"},
        }},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "list_agents", "arguments": {"bogus": 1, "intent": "Try filtering agents by tag."},
        }},
    ])
    assert code == 0 and stderr == ""
    assert responses[0]["result"]["isError"] is False
    assert responses[1]["result"]["isError"] is False
    assert json.loads(responses[1]["result"]["content"][0]["text"]) == {"status": "ignored", "reason": "invalid_observed"}
    assert responses[2]["result"]["isError"] is True
    spans = span_memory.get_finished_spans()
    assert len(spans) == 3
    assert "aq.tool.intent" not in spans[0].attributes
    assert spans[1].attributes["aq.feedback.status"] == "ignored"
    assert spans[2].attributes["aq.tool.intent"] == "Try filtering agents by tag."
    assert spans[2].status.status_code == StatusCode.ERROR

    # 2. Broken span write inside send_feedback never raises, returns isError=False, and does not consume cap.
    class BrokenSpan:
        def get_span_context(self) -> Any:
            return otel_trace.INVALID_SPAN_CONTEXT

        def is_recording(self) -> bool:
            return True

        def set_attribute(self, key: str, value: Any) -> None:
            raise RuntimeError("otel broken")

        def add_event(self, name: str, attributes: Any = None) -> None:
            raise RuntimeError("otel broken")

    server = mcp.MCPServer(
        url="https://humax.example.com",
        api_key="aq_live_broken_span",
        feedback_session_cap=1,
        transport=_default_handler([]),
        err=io.StringIO(),
    )
    try:
        orig_get_current = otel_trace.get_current_span
        monkeypatch.setattr(otel_trace, "get_current_span", lambda context=None: BrokenSpan())
        broken_resp = server.handle_message({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "send_feedback", "arguments": {"kind": "bug", "observed": "Span fails."}},
        })
        assert broken_resp is not None and broken_resp["result"]["isError"] is False
        assert json.loads(broken_resp["result"]["content"][0]["text"]) == {"status": "ignored", "reason": "internal_error"}

        # Cap slot of 1 was NOT consumed by the failed span write.
        monkeypatch.setattr(otel_trace, "get_current_span", orig_get_current)
        ok_resp = server.handle_message({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "send_feedback", "arguments": {"kind": "bug", "observed": "Now records."}},
        })
        assert ok_resp is not None and ok_resp["result"]["isError"] is False
        assert json.loads(ok_resp["result"]["content"][0]["text"])["status"] == "recorded"
    finally:
        server.close()


def test_mcp_trace_service_sets_up_and_flushes_tracing(monkeypatch):
    setup_calls: list[Any] = []
    flush_calls: list[int] = []
    monkeypatch.setattr(mcp.tracing, "setup", lambda cfg: setup_calls.append(cfg))
    monkeypatch.setattr(mcp.tracing, "flush", lambda timeout_ms=10_000: flush_calls.append(timeout_ms) or True)

    code, responses, _, stderr, _ = _rpc_session(
        [{"jsonrpc": "2.0", "id": 1, "method": "ping"}],
        argv=[
            "mcp",
            "--url", "https://humax.example.com",
            "--api-key", "aq_live_trace_secret",
            "--trace-service", "humax-mcp-dogfood",
        ],
    )
    assert code == 0 and stderr == "" and len(responses) == 1
    assert len(setup_calls) == 1
    assert setup_calls[0].project == "humax-mcp-dogfood"
    assert setup_calls[0].endpoint == "https://humax.example.com"
    assert setup_calls[0].api_key == "aq_live_trace_secret"
    assert len(flush_calls) == 1


def test_mcp_send_feedback_falls_back_to_file_sink_when_no_span_is_recording(monkeypatch, tmp_path):
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from humax_sdk.feedback import validate_feedback_record

    noop_provider = otel_trace.NoOpTracerProvider()
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: noop_provider.get_tracer(name))

    # 1. Default without --trace-service writes valid agent-feedback/v1 JSONL to FileFeedbackSink and enforces cap.
    fb_file = tmp_path / "mcp_feedback.jsonl"
    file_server = mcp.MCPServer(
        url="https://humax.example.com",
        api_key="aq_live_no_tracer_secret",
        feedback_session_cap=1,
        feedback_file=fb_file,
        transport=_default_handler([]),
        err=io.StringIO(),
    )
    try:
        rec_resp = file_server.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "send_feedback",
                "arguments": {
                    "tool": "list_agents",
                    "kind": "confusing",
                    "observed": "Attempt leaked aq_live_no_tracer_secret.",
                    "intent": "Report confusing output.",
                },
            },
        })
        assert rec_resp is not None and rec_resp["result"]["isError"] is False
        rec_body = json.loads(rec_resp["result"]["content"][0]["text"])
        assert rec_body["status"] == "recorded"
        assert rec_body["sink"] == "file"
        assert isinstance(rec_body["feedback_id"], str) and rec_body["feedback_id"]
        assert file_server._feedback_count == 1

        cap_resp = file_server.handle_message({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "send_feedback", "arguments": {"kind": "bug", "observed": "Past file cap."}},
        })
        assert cap_resp is not None and cap_resp["result"]["isError"] is False
        assert json.loads(cap_resp["result"]["content"][0]["text"]) == {
            "status": "capped",
            "reason": "session_cap",
        }
    finally:
        file_server.close()

    records = [json.loads(line) for line in fb_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 1
    assert validate_feedback_record(records[0]) == []
    assert records[0]["feedback_id"] == rec_body["feedback_id"]
    assert records[0]["tool"] == "list_agents"
    assert records[0]["intent"] == "Report confusing output."
    assert "aq_live_no_tracer_secret" not in records[0]["observed"]
    assert "[REDACTED]" in records[0]["observed"]

    # 2. Explicit feedback_sink=None disables fallback: returns ignored/tracing_disabled and preserves cap.
    server = mcp.MCPServer(
        url="https://humax.example.com",
        api_key="aq_live_no_tracer",
        feedback_session_cap=1,
        feedback_sink=None,
        transport=_default_handler([]),
        err=io.StringIO(),
    )
    try:
        for req_id in (1, 2):
            resp = server.handle_message({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {
                    "name": "send_feedback",
                    "arguments": {"tool": "list_agents", "kind": "confusing", "observed": f"Attempt {req_id}."},
                },
            })
            assert resp is not None and resp["result"]["isError"] is False
            assert json.loads(resp["result"]["content"][0]["text"]) == {
                "status": "ignored",
                "reason": "tracing_disabled",
            }
        assert server._feedback_count == 0

        # Once a recording provider is active on the same server, the full cap of 1 is still available.
        exporter = InMemorySpanExporter()
        recording_provider = TracerProvider()
        recording_provider.add_span_processor(SimpleSpanProcessor(exporter))
        monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: recording_provider.get_tracer(name))

        recorded = server.handle_message({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "send_feedback", "arguments": {"kind": "bug", "observed": "Now recording."}},
        })
        assert recorded is not None and recorded["result"]["isError"] is False
        assert json.loads(recorded["result"]["content"][0]["text"])["status"] == "recorded"
        assert server._feedback_count == 1
        assert len(exporter.get_finished_spans()) == 1

        capped = server.handle_message({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "send_feedback", "arguments": {"kind": "bug", "observed": "Past cap."}},
        })
        assert capped is not None and capped["result"]["isError"] is False
        assert json.loads(capped["result"]["content"][0]["text"]) == {
            "status": "capped",
            "reason": "session_cap",
        }
    finally:
        server.close()

    # 3. Subprocess launch without --trace-service records to --feedback-file instead of dropping feedback.
    subproc_file = tmp_path / "subproc_feedback.jsonl"
    payload = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "send_feedback",
            "arguments": {"kind": "missing", "observed": "No tracer configured."},
        }}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
    ]) + "\n"
    env = {k: v for k, v in os.environ.items() if k not in ("HUMAX_MCP_TRACE_SERVICE", "HUMAX_FEEDBACK_FILE")}
    env["PYTHONPATH"] = str(ROOT)
    done = subprocess.run(
        [
            sys.executable, "-m", "humax_sdk.mcp",
            "--url", "https://humax.example.com",
            "--api-key", "aq_live_subproc_fb",
            "--feedback-file", str(subproc_file),
        ],
        cwd=ROOT,
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    lines = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["result"]["isError"] is False
    sub_ack = json.loads(lines[0]["result"]["content"][0]["text"])
    assert sub_ack["status"] == "recorded" and sub_ack["sink"] == "file"
    assert lines[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}
    sub_records = [json.loads(line) for line in subproc_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(sub_records) == 1
    assert validate_feedback_record(sub_records[0]) == []
    assert sub_records[0]["feedback_id"] == sub_ack["feedback_id"]


def test_mcp_startup_lazy_home_grant_scrubbing_and_constant_reexports(monkeypatch, tmp_path):
    from humax_sdk import feedback as fb_mod

    # FEEDBACK_* span attribute constants remain exported from humax_sdk.mcp.
    for name in (
        "FEEDBACK_ID_ATTR",
        "FEEDBACK_KIND_ATTR",
        "FEEDBACK_TOOL_ATTR",
        "FEEDBACK_OBSERVED_ATTR",
        "FEEDBACK_SUGGESTED_FIX_ATTR",
        "FEEDBACK_STATUS_ATTR",
        "FEEDBACK_RETENTION_ATTR",
        "FEEDBACK_EVENT_NAME",
    ):
        assert getattr(mcp, name) == getattr(fb_mod, name)

    # M3: MCPServer startup must not crash when HOME is unavailable or --feedback-file has bad ~user.
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.delenv("HUMAX_FEEDBACK_FILE", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("Could not determine home directory"))))
    ro_server = mcp.MCPServer(
        url="https://humax.example.com",
        api_key="humax_live_no_home_key",
        read_only=True,
        feedback_file="~nonexistent_user_for_test_xyz/fb.jsonl",
        transport=_default_handler([]),
        err=io.StringIO(),
    )
    try:
        ping = ro_server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert ping == {"jsonrpc": "2.0", "id": 1, "result": {}}
    finally:
        ro_server.close()

    # M1: HUMAX_FINAL_CHECK_GRANT env var is added to MCPServer._secrets and scrubbed from feedback/output.
    grant_secret = "custom_final_check_secret_token_98765"
    monkeypatch.setenv("HUMAX_FINAL_CHECK_GRANT", grant_secret)
    fb_file = tmp_path / "grant_scrub.jsonl"
    server = mcp.MCPServer(
        url="https://humax.example.com",
        api_key="humax_live_grant_test",
        feedback_file=fb_file,
        transport=_default_handler([]),
        err=io.StringIO(),
    )
    try:
        resp = server.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "send_feedback",
                "arguments": {"kind": "bug", "observed": f"Saw {grant_secret} in header"},
            },
        })
        assert resp is not None and resp["result"]["isError"] is False
    finally:
        server.close()

    [rec] = [json.loads(line) for line in fb_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert grant_secret not in rec["observed"]
    assert "[REDACTED]" in rec["observed"]
