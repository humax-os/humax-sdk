"""Tests for the neutral knowledge-flag/v1 SDK helpers, MCP tool, and local JSONL sink."""
from __future__ import annotations

import importlib
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import humax_sdk
from humax_sdk.knowledge_flag import (
    SCHEMA_VERSION,
    TOOL_DESCRIPTOR,
    TOOL_NAME,
    VALID_ACL_VISIBILITIES,
    VALID_KINDS,
    FlagCaps,
    FlagSink,
    JsonlFileFlagSink,
    KnowledgeFlagTool,
    TurnContext,
    build_flag_record,
    handle_mcp_request,
    serve_mcp_stdio,
    validate_flag_record,
)


def _find_spec_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "specs/knowledge-flag/v1"
        if (candidate / "schema.json").is_file():
            return candidate
    raise AssertionError("Could not locate specs/knowledge-flag/v1/schema.json")


SPEC_DIR = _find_spec_dir()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ── 1. Neutral Schema Helpers & Spec Fixtures ────────────────────────────────


def test_public_exports_and_legacy_aq_sdk_alias() -> None:
    expected = {
        "FlagCaps",
        "FlagSink",
        "JsonlFileFlagSink",
        "KnowledgeFlagTool",
        "TurnContext",
        "build_flag_record",
        "validate_flag_record",
    }
    assert expected <= set(humax_sdk.__all__)

    with pytest.warns(DeprecationWarning):
        for name in [n for n in sys.modules if n == "aq_sdk" or n.startswith("aq_sdk.")]:
            del sys.modules[name]
        aq_mod = importlib.import_module("aq_sdk.knowledge_flag")
    assert aq_mod is importlib.import_module("humax_sdk.knowledge_flag")


def test_validate_flag_record_accepts_all_valid_spec_fixtures() -> None:
    valid_dir = SPEC_DIR / "fixtures/valid"
    for kind in VALID_KINDS:
        fixture_path = valid_dir / f"{kind}.json"
        assert fixture_path.is_file(), f"Missing valid fixture for kind={kind}"
        doc = json.loads(fixture_path.read_text(encoding="utf-8"))
        assert validate_flag_record(doc) == []
        assert doc["schema_version"] == SCHEMA_VERSION
        assert doc["kind"] == kind


def test_validate_flag_record_rejects_all_invalid_spec_fixtures() -> None:
    invalid_dir = SPEC_DIR / "fixtures/invalid"
    manifest = json.loads((invalid_dir / "manifest.json").read_text(encoding="utf-8"))
    listed = {item["file"] for item in manifest["fixtures"]}
    actual = {p.name for p in invalid_dir.glob("*.json") if p.name != "manifest.json"}
    assert listed == actual

    for item in manifest["fixtures"]:
        doc = json.loads((invalid_dir / item["file"]).read_text(encoding="utf-8"))
        errors = validate_flag_record(doc)
        assert errors, f"{item['file']} unexpectedly validated"
        assert item["expected_error_path"] in errors, (item["file"], item["expected_error_path"], errors)

    # Reject invalid calendar timestamps (e.g. Feb 30) and non-mapping payloads.
    sample = json.loads((SPEC_DIR / "fixtures/valid/missing.json").read_text(encoding="utf-8"))
    assert "recorded_at" in validate_flag_record({**sample, "recorded_at": "2026-02-30T12:00:00Z"})
    assert validate_flag_record(["not-an-object"]) == ["<root>"]  # type: ignore[arg-type]


def test_build_flag_record_enforces_trusted_context_and_rejects_spoofing() -> None:
    ctx = TurnContext(
        agent_id="agent-ops",
        session_id="sess-42",
        trace_id="trace-42",
        tainted=False,
        taint_sources=("tool:sql",),
        acl_visibility="restricted",
        principal_id="svc-ops",
        on_behalf_of="alice@example.com",
        acl_scopes=("dept:fin",),
    )
    record = build_flag_record(
        {
            "kind": "conflicting",
            "item_ref": "concepts/revenue.md",
            "observed": "Definition differs across two pages.",
            "suggested_fix": "Use finance glossary definition.",
        },
        context=ctx,
        flag_id="flag-fixed-1",
        recorded_at=datetime(2026, 11, 28, 12, 0, 0, tzinfo=UTC),
    )
    assert validate_flag_record(record) == []
    assert record["taint"] == {"tainted": True, "sources": ["tool:sql"]}
    assert record["acl_scope"] == {
        "visibility": "restricted",
        "principal_id": "svc-ops",
        "on_behalf_of": "alice@example.com",
        "scopes": ["dept:fin"],
    }

    with pytest.raises(ValueError, match="unknown_arguments"):
        build_flag_record(
            {"kind": "missing", "observed": "gap", "acl_scope": {"visibility": "shared"}},
            context=ctx,
        )


# ── 2. KnowledgeFlagTool, Caps, Resilience, and Local JSONL Sink ─────────────


def test_records_all_kinds_and_enforces_caps_and_utc_rollover(tmp_path: Path) -> None:
    sink_path = tmp_path / "flags" / "knowledge_flags.jsonl"
    sink = JsonlFileFlagSink(sink_path)
    assert isinstance(sink, FlagSink)

    now_box = [datetime(2026, 11, 28, 23, 55, 0, tzinfo=UTC)]
    tool = KnowledgeFlagTool(
        sink,
        caps=FlagCaps(per_session=2, per_agent_per_day=3),
        clock=lambda: now_box[0],
    )
    ctx_s1 = TurnContext(agent_id="agent-1", session_id="s1")
    ctx_s2 = TurnContext(agent_id="agent-1", session_id="s2")
    ctx_s3 = TurnContext(agent_id="agent-1", session_id="s3")

    for kind in VALID_KINDS[:2]:
        ack = tool.call({"kind": kind, "observed": f"Gap {kind}"}, context=ctx_s1)
        assert ack["status"] == "recorded"

    assert tool.call({"kind": "stale", "observed": "Over session"}, context=ctx_s1) == {
        "status": "capped",
        "reason": "session_cap",
    }
    assert tool.call({"kind": "conflicting", "observed": "Third daily"}, context=ctx_s2)["status"] == "recorded"
    assert tool.call({"kind": "missing", "observed": "Over daily"}, context=ctx_s3) == {
        "status": "capped",
        "reason": "daily_cap",
    }

    # UTC midnight rollover resets daily budget.
    now_box[0] = now_box[0] + timedelta(minutes=10)
    assert tool.call({"kind": "missing", "observed": "Next day"}, context=ctx_s3)["status"] == "recorded"

    records = _read_jsonl(sink_path)
    assert len(records) == 4
    for rec in records:
        assert validate_flag_record(rec) == []


def test_non_blocking_resilience_and_context_guards(tmp_path: Path) -> None:
    sink_path = tmp_path / "resilience.jsonl"
    tool = KnowledgeFlagTool(JsonlFileFlagSink(sink_path), caps=FlagCaps(per_session=1, per_agent_per_day=5))
    ctx = TurnContext(agent_id="agent-r", session_id="sess-r")

    assert tool.call(None, context=ctx) == {"status": "ignored", "reason": "invalid_arguments"}
    assert tool.call({"kind": "bad", "observed": "x"}, context=ctx) == {"status": "ignored", "reason": "invalid_kind"}
    assert tool.call({"kind": "missing", "observed": "   "}, context=ctx) == {
        "status": "ignored",
        "reason": "invalid_observed",
    }
    assert tool.call(
        {"kind": "missing", "observed": "ok", "taint": {"tainted": False, "sources": []}},
        context=ctx,
    ) == {"status": "ignored", "reason": "unknown_arguments"}

    class BrokenSink:
        def write(self, record: dict[str, Any]) -> None:
            raise OSError("disk full")

    broken = KnowledgeFlagTool(BrokenSink(), caps=FlagCaps(per_session=1, per_agent_per_day=1))
    assert broken.call({"kind": "missing", "observed": "fails"}, context=ctx) == {
        "status": "ignored",
        "reason": "sink_error",
    }
    # Failed sink write must not consume budget.
    assert broken.call({"kind": "missing", "observed": "fails again"}, context=ctx) == {
        "status": "ignored",
        "reason": "sink_error",
    }

    disabled = KnowledgeFlagTool(JsonlFileFlagSink(sink_path), enabled=False)
    assert disabled.call({"kind": "missing", "observed": "off"}, context=ctx) == {
        "status": "ignored",
        "reason": "disabled",
    }
    assert not sink_path.exists()

    with pytest.raises(ValueError):
        FlagCaps(per_session=-1)
    with pytest.raises(ValueError):
        TurnContext(agent_id="", session_id="s1")
    with pytest.raises(ValueError):
        TurnContext(agent_id="a1", session_id="s1", acl_visibility="public")
    assert set(VALID_ACL_VISIBILITIES) == {"shared", "team", "user", "restricted"}


# ── 3. Method Rules (M16, M20, D-023, O2) & MCP Write-Only Boundary ──────────


def test_write_only_mcp_boundary_grants_no_read_or_curation_authority(tmp_path: Path) -> None:
    """Assert M16, M20, and D-023: external tool only appends proposals and grants no read/gate authority."""
    sink_path = tmp_path / "mcp_flags.jsonl"
    sink = JsonlFileFlagSink(sink_path)
    for forbidden in ("read", "read_all", "list", "get", "query", "iter_records"):
        assert not hasattr(sink, forbidden)

    tool = KnowledgeFlagTool(sink, caps=FlagCaps(per_session=3, per_agent_per_day=10))
    ctx = TurnContext(agent_id="agent-mcp", session_id="sess-mcp", acl_visibility="user", principal_id="u-1")

    list_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, tool=tool, context=ctx)
    tools = list_resp["result"]["tools"]
    assert tools == [TOOL_DESCRIPTOR]
    assert tools[0]["name"] == TOOL_NAME
    assert set(tools[0]["inputSchema"]["properties"]) == {"kind", "item_ref", "observed", "suggested_fix"}

    for forbidden_tool in (
        "list_knowledge_flags",
        "get_knowledge_page",
        "search_knowledge",
        "approve_knowledge_change",
        "sign_bar",
        "adopt",
    ):
        err_resp = handle_mcp_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": forbidden_tool, "arguments": {}}},
            tool=tool,
            context=ctx,
        )
        assert err_resp["error"]["code"] == -32602

    stdin = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": TOOL_NAME, "arguments": {"kind": "missing", "observed": "Missing runbook."}},
                    }
                ),
                "{bad-json",
            ]
        )
        + "\n"
    )
    stdout = io.StringIO()
    serve_mcp_stdio(tool, lambda: ctx, stdin=stdin, stdout=stdout)
    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(responses) == 3
    assert responses[1]["result"]["isError"] is False
    assert responses[1]["result"]["structuredContent"]["status"] == "recorded"
    assert responses[2]["error"]["code"] == -32700

    # Concurrency preserves strict per_session=3 cap (1 recorded -> 2 more allowed).
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda i: tool.call({"kind": "wrong", "observed": f"c#{i}"}, context=ctx), range(8)))
    assert len([r for r in results if r["status"] == "recorded"]) == 2
    assert len([r for r in results if r["status"] == "capped"]) == 6

    records = _read_jsonl(sink_path)
    assert len(records) == 3
    for rec in records:
        assert validate_flag_record(rec) == []


def test_knowledge_flag_module_runs_cleanly_without_monorepo_pythonpath(tmp_path: Path) -> None:
    """Assert R3 / D-R01 clean-room independence: SDK flag tool requires zero Humax OS server modules."""
    sdk_root = Path(__file__).resolve().parents[1]
    sink_file = tmp_path / "clean_room.jsonl"
    code = (
        "from humax_sdk.knowledge_flag import JsonlFileFlagSink, KnowledgeFlagTool, TurnContext, validate_flag_record; "
        f"sink = JsonlFileFlagSink({str(sink_file)!r}); "
        "tool = KnowledgeFlagTool(sink); "
        "ack = tool.call({'kind': 'missing', 'observed': 'Standalone check'}, context=TurnContext('a1', 's1')); "
        "assert ack['status'] == 'recorded', ack"
    )
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=sdk_root,
        env={**clean_env, "PYTHONPATH": str(sdk_root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    [rec] = _read_jsonl(sink_file)
    assert validate_flag_record(rec) == []
