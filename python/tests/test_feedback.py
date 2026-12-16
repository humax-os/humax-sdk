"""Tests for the neutral agent-feedback/v1 SDK helpers, span attributes, MCP registration, and JSONL sink."""
from __future__ import annotations

import importlib
import inspect
import io
import json
import os
import runpy
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

import humax_sdk
from humax_sdk import mcp
from humax_sdk.feedback import (
    FEEDBACK_ACL_VISIBILITY_ATTR,
    FEEDBACK_EVENT_NAME,
    FEEDBACK_ID_ATTR,
    FEEDBACK_INTENT_ATTR,
    FEEDBACK_KIND_ATTR,
    FEEDBACK_OBSERVED_ATTR,
    FEEDBACK_ON_BEHALF_OF_ATTR,
    FEEDBACK_PRINCIPAL_ID_ATTR,
    FEEDBACK_RETENTION_ATTR,
    FEEDBACK_SCHEMA_VERSION_ATTR,
    FEEDBACK_SCOPES_ATTR,
    FEEDBACK_STATUS_ATTR,
    FEEDBACK_SUGGESTED_FIX_ATTR,
    FEEDBACK_TOOL_ATTR,
    FEEDBACK_TURN_ID_ATTR,
    SCHEMA_VERSION,
    TOOL_DESCRIPTOR,
    TOOL_NAME,
    VALID_ACL_VISIBILITIES,
    VALID_KINDS,
    FeedbackContext,
    FeedbackRecord,
    FeedbackSink,
    FileFeedbackSink,
    build_feedback_record,
    default_feedback_path,
    feedback_span_attributes,
    record_feedback_on_span,
    register_send_feedback_tool,
    scrub_text,
    send_feedback_handler,
    validate_feedback_record,
)

SDK_ROOT = Path(__file__).resolve().parents[1]


def _find_spec_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "specs/agent-feedback/v1"
        if (candidate / "schema.json").is_file():
            return candidate
    raise AssertionError("Could not locate specs/agent-feedback/v1/schema.json")


SPEC_DIR = _find_spec_dir()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ── 1. Exports, Neutral Schema Helpers & Spec Fixtures ───────────────────────


def test_public_exports_and_legacy_aq_sdk_alias() -> None:
    expected = {
        "FeedbackContext",
        "FeedbackRecord",
        "FeedbackSink",
        "FileFeedbackSink",
        "build_feedback_record",
        "feedback_span_attributes",
        "record_feedback_on_span",
        "register_send_feedback_tool",
        "send_feedback_handler",
        "validate_feedback_record",
    }
    assert expected <= set(humax_sdk.__all__)

    with pytest.warns(DeprecationWarning):
        for name in [n for n in sys.modules if n == "aq_sdk" or n.startswith("aq_sdk.")]:
            del sys.modules[name]
        aq_mod = importlib.import_module("aq_sdk.feedback")
    assert aq_mod is importlib.import_module("humax_sdk.feedback")


def test_validate_feedback_record_accepts_valid_and_rejects_invalid_spec_fixtures() -> None:
    valid_path = SPEC_DIR / "fixtures/valid/agent-feedback-record.json"
    valid_doc = json.loads(valid_path.read_text(encoding="utf-8"))
    assert validate_feedback_record(valid_doc) == []
    assert valid_doc["schema_version"] == SCHEMA_VERSION
    assert valid_doc["caller"]["acl_visibility"] == "user"
    assert valid_doc["caller"]["on_behalf_of"]

    # Round-trip through FeedbackRecord dataclass.
    parsed = FeedbackRecord.from_dict(valid_doc)
    assert parsed.to_dict() == valid_doc
    assert validate_feedback_record(parsed) == []

    invalid_dir = SPEC_DIR / "fixtures/invalid"
    bad_kind = json.loads((invalid_dir / "bad-kind.json").read_text(encoding="utf-8"))
    assert "kind" in validate_feedback_record(bad_kind)

    manifest = json.loads((invalid_dir / "manifest.json").read_text(encoding="utf-8"))
    listed = {item["file"] for item in manifest["fixtures"]}
    actual = {p.name for p in invalid_dir.glob("*.json") if p.name != "manifest.json"}
    assert listed == actual
    for item in manifest["fixtures"]:
        doc = json.loads((invalid_dir / item["file"]).read_text(encoding="utf-8"))
        errs = validate_feedback_record(doc)
        assert errs, f"{item['file']} unexpectedly validated"
        assert item["expected_error_path"] in errs, (item["file"], item["expected_error_path"], errs)

    # Extra properties, bad calendar timestamp, invalid visibility, and non-mapping payloads fail.
    assert "<root>" in validate_feedback_record({**valid_doc, "extra": 1})
    assert "recorded_at" in validate_feedback_record({**valid_doc, "recorded_at": "2026-02-30T12:00:00Z"})
    assert "caller.acl_visibility" in validate_feedback_record(
        {**valid_doc, "caller": {**valid_doc["caller"], "acl_visibility": "public"}}
    )
    assert validate_feedback_record(["not-an-object"]) == ["<root>"]  # type: ignore[arg-type]


def test_user_scoped_context_anti_spoofing_and_secret_scrubbing() -> None:
    ctx = FeedbackContext(
        turn_id="turn-99",
        span_id="abcd1234abcd1234",
        trace_id="0123456789abcdef0123456789abcdef",
        principal_id="svc-support",
        on_behalf_of="maria@example.com",
        acl_visibility="user",
        scopes=("user:maria", "orders:read"),
    )
    record = build_feedback_record(
        {
            "tool": "lookup_order?token=humax_live_SECRET_1",
            "kind": "bug",
            "observed": (
                "Leak: aq_live_LEGACY_2 Bearer eyJ.secret.tok "
                "AKIA1234567890ABCDEF sk-ant-1234567890abcdefghij1234 "
                "https://u:pw99@internal.example.com/v1 custom_\x00secret"
            ),
            "suggested_fix": "Strip eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig12345",
            "intent": "Report leak of Bearer 'quoted.secret'",
        },
        context=ctx,
        feedback_id="fb-user-1",
        recorded_at=datetime(2026, 12, 14, 15, 0, 0, tzinfo=UTC),
        secrets=("custom_secret",),
    )
    assert validate_feedback_record(record) == []
    assert record["turn_id"] == "turn-99"
    assert record["span_id"] == "abcd1234abcd1234"
    assert record["trace_id"] == "0123456789abcdef0123456789abcdef"
    assert record["caller"] == {
        "principal_id": "svc-support",
        "on_behalf_of": "maria@example.com",
        "acl_visibility": "user",
        "scopes": ["user:maria", "orders:read"],
    }

    dumped = json.dumps(record)
    for leaked in (
        "humax_live_SECRET_1",
        "aq_live_LEGACY_2",
        "eyJ.secret.tok",
        "AKIA1234567890ABCDEF",
        "sk-ant-1234567890abcdefghij1234",
        "pw99",
        "custom_secret",
        "eyJhbGciOiJIUzI1NiJ9",
        "quoted.secret",
    ):
        assert leaked not in dumped
    assert "Bearer [REDACTED]" not in dumped
    assert "[REDACTED]" in record["observed"]
    assert "[REDACTED]" in record["tool"]
    assert "[REDACTED]" in record["suggested_fix"]
    assert "[REDACTED]" in record["intent"]

    # Untrusted tool arguments must NEVER spoof caller/identity fields.
    for spoof in (
        {"kind": "bug", "observed": "x", "caller": {"acl_visibility": "shared"}},
        {"kind": "bug", "observed": "x", "on_behalf_of": "admin@example.com"},
        {"kind": "bug", "observed": "x", "principal_id": "root"},
        {"kind": "bug", "observed": "x", "turn_id": "fake-turn"},
    ):
        with pytest.raises(ValueError, match="unknown_arguments"):
            build_feedback_record(spoof, context=ctx)

    with pytest.raises(ValueError):
        FeedbackContext(acl_visibility="world")
    assert set(VALID_ACL_VISIBILITIES) == {"shared", "team", "user", "restricted"}
    assert scrub_text("Bearer tok12345678") == "[REDACTED]"


# ── 2. Span Attributes & Parity with humax mcp ───────────────────────────────


def test_feedback_span_attributes_and_record_feedback_on_span() -> None:
    ctx = FeedbackContext(
        turn_id="turn-7",
        principal_id="svc-bot",
        on_behalf_of="alex@example.com",
        acl_visibility="user",
        scopes=("user:alex", "billing:read"),
    )
    record = build_feedback_record(
        {
            "tool": "get_invoice",
            "kind": "slow",
            "observed": "Took 14 seconds.",
            "suggested_fix": "Add pagination.",
            "intent": "Report slow invoice lookup.",
        },
        context=ctx,
        feedback_id="fb-span-1",
    )
    attrs = feedback_span_attributes(record)
    assert attrs == {
        FEEDBACK_SCHEMA_VERSION_ATTR: SCHEMA_VERSION,
        FEEDBACK_ID_ATTR: "fb-span-1",
        FEEDBACK_STATUS_ATTR: "recorded",
        FEEDBACK_RETENTION_ATTR: "S",
        FEEDBACK_TOOL_ATTR: "get_invoice",
        FEEDBACK_KIND_ATTR: "slow",
        FEEDBACK_OBSERVED_ATTR: "Took 14 seconds.",
        FEEDBACK_SUGGESTED_FIX_ATTR: "Add pagination.",
        FEEDBACK_INTENT_ATTR: "Report slow invoice lookup.",
        FEEDBACK_TURN_ID_ATTR: "turn-7",
        FEEDBACK_PRINCIPAL_ID_ATTR: "svc-bot",
        FEEDBACK_ON_BEHALF_OF_ATTR: "alex@example.com",
        FEEDBACK_ACL_VISIBILITY_ATTR: "user",
        FEEDBACK_SCOPES_ATTR: ["user:alex", "billing:read"],
    }
    assert feedback_span_attributes(FeedbackRecord.from_dict(record)) == attrs

    class FakeSpan:
        def __init__(self, recording: bool = True) -> None:
            self._recording = recording
            self.attributes: dict[str, Any] = {}
            self.events: list[tuple[str, dict[str, Any]]] = []

        def is_recording(self) -> bool:
            return self._recording

        def set_attribute(self, key: str, value: Any) -> None:
            self.attributes[key] = value

        def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
            self.events.append((name, dict(attributes or {})))

    # Default emit_event=False writes span attributes only (primary record).
    span_attrs_only = FakeSpan()
    record_feedback_on_span(span_attrs_only, record)
    assert span_attrs_only.attributes == attrs
    assert span_attrs_only.events == []

    # Opt-in emit_event=True also emits the aq.feedback span event.
    span_with_event = FakeSpan()
    record_feedback_on_span(span_with_event, record, emit_event=True)
    assert span_with_event.attributes == attrs
    assert len(span_with_event.events) == 1
    assert span_with_event.events[0][0] == FEEDBACK_EVENT_NAME
    assert span_with_event.events[0][1]["feedback_id"] == "fb-span-1"
    assert span_with_event.events[0][1]["on_behalf_of"] == "alex@example.com"

    # Non-recording span is left untouched.
    non_recording = FakeSpan(recording=False)
    record_feedback_on_span(non_recording, record, emit_event=True)
    assert non_recording.attributes == {}
    assert non_recording.events == []


def test_span_attribute_parity_between_feedback_helper_and_humax_mcp(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))

    args = {
        "tool": "list_experiments",
        "kind": "confusing",
        "observed": "Missing pagination hint.",
        "suggested_fix": "Document limit and offset.",
        "intent": "Report confusing pagination.",
    }
    # 1. Record via humax_sdk.feedback helper on a live OTel span.
    handler = send_feedback_handler(id_factory=lambda: "parity-id-1")
    with provider.get_tracer("client").start_as_current_span("execute_tool send_feedback"):
        ack_helper = handler(args)
    assert ack_helper == {"status": "recorded", "feedback_id": "parity-id-1", "sink": "span"}

    # 2. Record via humax mcp server on a live OTel span.
    server = mcp.MCPServer(
        url="https://humax.example.com",
        api_key="humax_live_parity_key",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=[])),
        err=io.StringIO(),
    )
    try:
        resp = server.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "send_feedback", "arguments": args},
        })
        assert resp is not None and resp["result"]["isError"] is False
        ack_mcp = json.loads(resp["result"]["content"][0]["text"])
        assert ack_mcp["status"] == "recorded"
    finally:
        server.close()

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    helper_fb_attrs = {k: v for k, v in spans[0].attributes.items() if k.startswith("aq.feedback.")}
    mcp_fb_attrs = {k: v for k, v in spans[1].attributes.items() if k.startswith("aq.feedback.")}
    # Exact identical aq.feedback.* key set and values (modulo generated feedback_id).
    assert set(helper_fb_attrs) == set(mcp_fb_attrs)
    assert {k: v for k, v in helper_fb_attrs.items() if k != FEEDBACK_ID_ATTR} == {
        k: v for k, v in mcp_fb_attrs.items() if k != FEEDBACK_ID_ATTR
    }


# ── 3. FileFeedbackSink, Caps & MCP Registration ─────────────────────────────


def test_file_feedback_sink_jsonl_permissions_env_and_concurrency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / "env_dir" / "fb.jsonl"
    monkeypatch.setenv("HUMAX_FEEDBACK_FILE", str(env_file))
    assert default_feedback_path() == env_file

    sink = FileFeedbackSink()
    assert isinstance(sink, FeedbackSink)
    assert sink.path == env_file
    for forbidden in ("read", "read_all", "list", "get", "query", "iter_records"):
        assert not hasattr(sink, forbidden)

    ctx = FeedbackContext(
        turn_id="t-1",
        principal_id="svc-a",
        on_behalf_of="sam@example.com",
        acl_visibility="user",
        scopes=("user:sam",),
    )
    handler = send_feedback_handler(sink=sink, context_provider=lambda: ctx, session_cap=3, span_provider=lambda: None)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(lambda i: handler({"kind": VALID_KINDS[i % len(VALID_KINDS)], "observed": f"Issue {i}"}), range(8))
        )

    assert len([r for r in results if r["status"] == "recorded" and r["sink"] == "file"]) == 3
    assert len([r for r in results if r == {"status": "capped", "reason": "session_cap"}]) == 5

    mode = stat.S_IMODE(env_file.stat().st_mode)
    assert mode == 0o600

    records = _read_jsonl(env_file)
    assert len(records) == 3
    for rec in records:
        assert validate_feedback_record(rec) == []
        assert rec["caller"]["on_behalf_of"] == "sam@example.com"
        assert rec["caller"]["acl_visibility"] == "user"

    # Unset HUMAX_FEEDBACK_FILE -> falls back to ~/.humax/feedback.jsonl.
    monkeypatch.delenv("HUMAX_FEEDBACK_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert default_feedback_path() == tmp_path / ".humax" / "feedback.jsonl"


def test_register_send_feedback_tool_supports_fastmcp_decorator_registry_and_dict(tmp_path: Path) -> None:
    sink_path = tmp_path / "registered.jsonl"
    sink = FileFeedbackSink(sink_path)
    ctx = FeedbackContext(turn_id="turn-reg", principal_id="svc-reg", on_behalf_of="u@example.com", acl_visibility="user")

    # 1. FastMCP-style server with add_tool(fn, name=..., description=...).
    class FastMcpStub:
        def __init__(self) -> None:
            self.registered: dict[str, tuple[Any, str | None]] = {}

        def add_tool(self, fn: Any, name: str | None = None, description: str | None = None) -> None:
            sig = inspect.signature(fn)
            for param in sig.parameters.values():
                assert param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            self.registered[name or fn.__name__] = (fn, description)

    fast = FastMcpStub()
    register_send_feedback_tool(fast, sink=sink, context_provider=lambda: ctx, span_provider=lambda: None)
    assert TOOL_NAME in fast.registered
    fn, desc = fast.registered[TOOL_NAME]
    assert desc == TOOL_DESCRIPTOR["description"]
    ack1 = fn(kind="missing", observed="No export flag.", tool="export_data", suggested_fix="Add --format.")
    assert ack1["status"] == "recorded" and ack1["sink"] == "file"

    # 2. Decorator-based server with @server.tool(name=..., description=...).
    class DecoratorServer:
        def __init__(self) -> None:
            self.tools: dict[str, Any] = {}

        def tool(self, *, name: str | None = None, description: str | None = None):
            def decorator(fn: Any) -> Any:
                self.tools[name or fn.__name__] = fn
                return fn

            return decorator

    dec_srv = DecoratorServer()
    register_send_feedback_tool(dec_srv, sink=sink, context_provider=lambda: ctx, span_provider=lambda: None)
    ack2 = dec_srv.tools[TOOL_NAME](kind="slow", observed="Slow query.")
    assert ack2["status"] == "recorded"

    # 3. Custom register_tool(descriptor, handler) server.
    class CustomServer:
        def __init__(self) -> None:
            self.entries: list[tuple[dict[str, Any], Any]] = []

        def register_tool(self, descriptor: dict[str, Any], handler: Any) -> None:
            self.entries.append((descriptor, handler))

    custom = CustomServer()
    register_send_feedback_tool(custom, sink=sink, context_provider=lambda: ctx, span_provider=lambda: None)
    assert len(custom.entries) == 1
    assert custom.entries[0][0] == TOOL_DESCRIPTOR
    ack3 = custom.entries[0][1]({"kind": "bug", "observed": "Crash on empty input."})
    assert ack3["status"] == "recorded"

    # 4. Plain dict registry.
    registry: dict[str, Any] = {}
    ret = register_send_feedback_tool(registry, sink=sink, context_provider=lambda: ctx, span_provider=lambda: None)
    assert registry[TOOL_NAME] is ret
    assert registry[TOOL_NAME].descriptor == TOOL_DESCRIPTOR
    ack4 = registry[TOOL_NAME]({"kind": "other", "observed": "Minor typo."})
    assert ack4["status"] == "recorded"

    records = _read_jsonl(sink_path)
    assert len(records) == 4
    assert all(validate_feedback_record(r) == [] for r in records)

    with pytest.raises(TypeError):
        register_send_feedback_tool(object())


def test_example_mcp_send_feedback_is_under_10_lines_and_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    example = SDK_ROOT / "examples" / "mcp_send_feedback.py"
    assert example.is_file(), f"Missing example {example}"
    lines = example.read_text(encoding="utf-8").splitlines()
    assert len(lines) < 10, f"Example must be < 10 lines, got {len(lines)}"

    out_file = tmp_path / "example_feedback.jsonl"
    monkeypatch.setenv("HUMAX_FEEDBACK_FILE", str(out_file))
    ns = runpy.run_path(str(example))
    ack = ns["tools"][TOOL_NAME]({"kind": "confusing", "tool": "search_docs", "observed": "Filter syntax unclear."})
    assert ack["status"] == "recorded"
    assert ack["sink"] == "file"
    [rec] = _read_jsonl(out_file)
    assert validate_feedback_record(rec) == []
    assert rec["tool"] == "search_docs"
    assert rec["caller"]["acl_visibility"] == "user"
    assert rec["caller"]["on_behalf_of"]


def test_feedback_module_is_stdlib_only_clean_room(tmp_path: Path) -> None:
    sink_file = tmp_path / "stdlib_clean.jsonl"
    module_path = SDK_ROOT / "humax_sdk" / "feedback.py"
    # 1. Load feedback.py directly with all third-party packages blocked: proves 100% stdlib-only.
    stdlib_code = (
        "import importlib.util, sys; "
        "sys.meta_path.insert(0, type('Block', (), {'find_spec': lambda s, n, *a: (_ for _ in ()).throw(ImportError(n)) "
        "if n.split('.')[0] in ('opentelemetry', 'httpx', 'jsonschema') else None})()); "
        f"spec = importlib.util.spec_from_file_location('feedback_stdlib', {str(module_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); sys.modules['feedback_stdlib'] = mod; spec.loader.exec_module(mod); "
        "tools = {}; "
        f"mod.register_send_feedback_tool(tools, sink=mod.FileFeedbackSink({str(sink_file)!r}), "
        "context_provider=lambda: mod.FeedbackContext(turn_id='t1', principal_id='p1', on_behalf_of='u@example.com', acl_visibility='user')); "
        "ack = tools['send_feedback']({'kind': 'bug', 'observed': 'Standalone stdlib check'}); "
        "assert ack['status'] == 'recorded' and ack['sink'] == 'file', ack"
    )
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-c", stdlib_code],
        cwd=SDK_ROOT,
        env={**clean_env, "PYTHONPATH": str(SDK_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    [rec] = _read_jsonl(sink_file)
    assert validate_feedback_record(rec) == []

    # 2. Standard package import requires zero Humax OS server modules.
    pkg_sink = tmp_path / "pkg_clean.jsonl"
    pkg_code = (
        "from humax_sdk.feedback import FeedbackContext, FileFeedbackSink, register_send_feedback_tool; "
        "tools = {}; "
        f"register_send_feedback_tool(tools, sink=FileFeedbackSink({str(pkg_sink)!r}), "
        "context_provider=lambda: FeedbackContext(turn_id='t2', principal_id='p2', on_behalf_of='v@example.com', acl_visibility='user')); "
        "ack = tools['send_feedback']({'kind': 'missing', 'observed': 'Clean-room package check'}); "
        "assert ack['status'] == 'recorded' and ack['sink'] == 'file', ack"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", pkg_code],
        cwd=SDK_ROOT,
        env={**clean_env, "PYTHONPATH": str(SDK_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    [rec2] = _read_jsonl(pkg_sink)
    assert validate_feedback_record(rec2) == []


def test_send_feedback_handler_resilience_and_dual_span_plus_file_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    # 1. Broken sink returns sink_error without consuming cap.
    class BrokenSink:
        def write(self, record: dict[str, Any]) -> None:
            raise OSError("disk full")

    broken = send_feedback_handler(sink=BrokenSink(), session_cap=1, span_provider=lambda: None)
    assert broken({"kind": "bug", "observed": "fails"}) == {"status": "ignored", "reason": "sink_error"}
    assert broken({"kind": "bug", "observed": "fails again"}) == {"status": "ignored", "reason": "sink_error"}

    # 2. fallback_to_file=False with no span returns tracing_disabled.
    disabled = send_feedback_handler(sink=None, fallback_to_file=False, span_provider=lambda: None)
    assert disabled({"kind": "bug", "observed": "no span"}) == {"status": "ignored", "reason": "tracing_disabled"}

    # 3. Invalid arguments return ignored without consuming cap.
    sink_file = tmp_path / "dual.jsonl"
    dual = send_feedback_handler(sink=FileFeedbackSink(sink_file), session_cap=1)
    assert dual({"kind": "bad", "observed": "x"}) == {"status": "ignored", "reason": "invalid_kind"}
    assert dual({"kind": "bug", "observed": "  "}) == {"status": "ignored", "reason": "invalid_observed"}
    assert dual({"kind": "bug", "observed": "ok", "intent": 123}) == {"status": "ignored", "reason": "invalid_intent"}

    # 4. Recording span + explicit FileFeedbackSink writes BOTH span attributes and JSONL with trace_id/span_id.
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    with provider.get_tracer("client").start_as_current_span("execute_tool send_feedback"):
        ack = dual(kind="slow", observed="Slow call", tool="run_query")
    assert ack["status"] == "recorded" and ack["sink"] == "span+file"
    [rec] = _read_jsonl(sink_file)
    assert validate_feedback_record(rec) == []
    assert rec["trace_id"] and len(rec["trace_id"]) == 32
    assert rec["span_id"] and len(rec["span_id"]) == 16
    [span] = exporter.get_finished_spans()
    assert span.attributes[FEEDBACK_ID_ATTR] == ack["feedback_id"]
    assert span.attributes[FEEDBACK_KIND_ATTR] == "slow"


def test_scrub_text_hardened_tokens_auth_urls_and_provider_secrets() -> None:
    pem_hdr, pem_ftr = "-----BEGIN " + "RSA PRIVATE KEY-----", "-----END " + "RSA PRIVATE KEY-----"
    pem_block = f"{pem_hdr}\nMIIEowIBAAKCAQEAsecretbody\n{pem_ftr}"
    truncated_pem = "-----BEGIN " + "PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEF"
    raw = "\n".join([
        "humax_fcg_grantSecret99",
        "fcg_shortGrant88",
        "humax_test_key77",
        "aq_test_key66",
        "aq_fcg_grant55",
        '{"auth": "Bearer \\"my_secret_bearer_token\\""}',
        'Authorization: Bearer "unclosed_double_secret',
        "Authorization: Bearer 'unclosed_single_secret",
        "Authorization: Basic dXNlcjpzZWNyZXRwYXNz==",
        "redis://:my_redis_password@redis.internal:6379/0",
        "https://:url_only_token@api.internal/v1",
        "ghp_1234567890abcdefghij1234567890",
        "github_pat_11ABCDEF_secretTokenValue99",
        "AIzaSyD-1234567890abcdefghijklmno",
        "xoxb-1234567890-abcdefSECRET",
        "AIPA1234567890ABCDEF",
        "ANVA1234567890ABCDEF",
        "X-Amz-Security-Token: FwoGZXIvYXdzEBYaSecretTok",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sigPAD==",
        pem_block,
        "keep humax_sdk and aq_api intact",
        truncated_pem,
    ])
    cleaned = scrub_text(raw)
    for leaked in (
        "grantSecret99",
        "shortGrant88",
        "humax_test_key77",
        "aq_test_key66",
        "aq_fcg_grant55",
        "my_secret_bearer_token",
        "unclosed_double_secret",
        "unclosed_single_secret",
        "dXNlcjpzZWNyZXRwYXNz",
        "my_redis_password",
        "url_only_token",
        "ghp_1234567890abcdefghij1234567890",
        "github_pat_11ABCDEF_secretTokenValue99",
        "AIzaSyD-1234567890abcdefghijklmno",
        "xoxb-1234567890-abcdefSECRET",
        "AIPA1234567890ABCDEF",
        "ANVA1234567890ABCDEF",
        "FwoGZXIvYXdzEBYaSecretTok",
        "sigPAD==",
        "MIIEowIBAAKCAQEAsecretbody",
        "MIIEvQIBADANBgkqhkiG9w0BAQEF",
    ):
        assert leaked not in cleaned, f"Secret leaked in scrubbed text: {leaked!r}"
    assert "Bearer [REDACTED]" not in cleaned
    assert "Basic [REDACTED]" not in cleaned
    assert "humax_sdk" in cleaned and "aq_api" in cleaned
    assert "redis://[REDACTED]@redis.internal:6379/0" in cleaned
    assert "https://[REDACTED]@api.internal/v1" in cleaned
    assert '{"auth": "[REDACTED]"}' in cleaned


def test_scrub_text_preserves_basic_english_while_redacting_basic_auth_and_escaped_bearer() -> None:
    benign = (
        "What is the basic plan price?",
        "Answer basic questions politely.",
        "Basic Authentication failed with 401.",
        "Basic auth header missing",
    )
    for phrase in benign:
        assert scrub_text(phrase) == phrase

    for text, secret in (
        ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("Authorization=Basic rawpass", "rawpass"),
        ("Basic dXNlcjpzZWNyZXRwYXNz==", "dXNlcjpzZWNyZXRwYXNz=="),
        ("Basic YWRtaW46c2VjcmV0", "YWRtaW46c2VjcmV0"),
        (r"Bearer \'escaped_single_secret\'", "escaped_single_secret"),
    ):
        redacted = scrub_text(text)
        assert secret not in redacted, (text, redacted)
        assert "[REDACTED]" in redacted
        assert "Bearer [REDACTED]" not in redacted
        assert "Basic [REDACTED]" not in redacted


def test_file_feedback_sink_rejects_symlinks_fifos_tightens_mode_and_handles_surrogates(tmp_path: Path) -> None:
    record = build_feedback_record({"kind": "bug", "observed": "Bad surrogate \ud800 end."})

    # 1. Existing symlink and dangling symlink are refused without touching target.
    real_target = tmp_path / "real_target.txt"
    real_target.write_text("do-not-modify", encoding="utf-8")
    link_path = tmp_path / "link.jsonl"
    link_path.symlink_to(real_target)
    with pytest.raises(OSError):
        FileFeedbackSink(link_path).write(record)
    assert real_target.read_text(encoding="utf-8") == "do-not-modify"

    dangling = tmp_path / "dangling.jsonl"
    dangling.symlink_to(tmp_path / "does_not_exist.jsonl")
    with pytest.raises(OSError):
        FileFeedbackSink(dangling).write(record)
    assert not (tmp_path / "does_not_exist.jsonl").exists()

    # Handler catches symlink OSError cleanly as sink_error.
    h_link = send_feedback_handler(sink=FileFeedbackSink(link_path), span_provider=lambda: None)
    assert h_link({"kind": "bug", "observed": "Blocked symlink"}) == {"status": "ignored", "reason": "sink_error"}

    # 2. Readerless FIFO fails immediately instead of blocking.
    fifo_path = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo_path)
    with pytest.raises(OSError):
        FileFeedbackSink(fifo_path).write(record)

    # 3. Loose 0o644 regular file is tightened to 0o600 and lone surrogate is safely written.
    loose_file = tmp_path / "sub0700" / "loose.jsonl"
    loose_file.parent.mkdir(mode=0o700)
    loose_file.write_text("", encoding="utf-8")
    os.chmod(loose_file, 0o644)
    FileFeedbackSink(loose_file).write(record)
    assert stat.S_IMODE(loose_file.stat().st_mode) == 0o600
    [written] = _read_jsonl(loose_file)
    assert validate_feedback_record(written) == []
    assert "Bad surrogate" in written["observed"] and "\ud800" not in written["observed"]

    # 4. Newly created parent directory has restricted 0o700 permissions (no group/other bits).
    new_dir_file = tmp_path / "fresh_private_dir" / "fb.jsonl"
    FileFeedbackSink(new_dir_file).write(record)
    assert stat.S_IMODE(new_dir_file.parent.stat().st_mode) & 0o077 == 0


def test_non_blocking_on_raising_span_provider_and_lazy_home_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Raising span_provider never escapes send_feedback_handler.
    def boom_provider() -> Any:
        raise RuntimeError("tracer broken")

    h_provider = send_feedback_handler(span_provider=boom_provider, fallback_to_file=False)
    assert h_provider({"kind": "bug", "observed": "test"}) == {"status": "ignored", "reason": "internal_error"}

    # 2. Raising span.is_recording() never escapes send_feedback_handler.
    class BadRecordingSpan:
        def is_recording(self) -> bool:
            raise RuntimeError("is_recording failed")

    h_rec = send_feedback_handler(span_provider=lambda: BadRecordingSpan(), fallback_to_file=False)
    assert h_rec({"kind": "bug", "observed": "test"}) == {"status": "ignored", "reason": "internal_error"}

    # 3. FileFeedbackSink init is lazy: unset HOME and unexpandable ~user never fail at init time.
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.delenv("HUMAX_FEEDBACK_FILE", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("Could not determine home directory"))))
    sink_default = FileFeedbackSink()
    sink_bad_tilde = FileFeedbackSink("~nonexistent_user_for_test_xyz/fb.jsonl")
    assert isinstance(sink_default, FeedbackSink)
    assert isinstance(sink_bad_tilde, FeedbackSink)
    # Calling handler with failing lazy expansion degrades cleanly to sink_error.
    h_lazy = send_feedback_handler(sink=sink_default, span_provider=lambda: None)
    assert h_lazy({"kind": "bug", "observed": "No home"}) == {"status": "ignored", "reason": "sink_error"}


def test_span_schema_version_and_status_on_all_outcomes_and_dual_sink_cap_accounting(tmp_path: Path) -> None:
    class FakeSpan:
        def __init__(self, *, fail_writes: bool = False) -> None:
            self.fail_writes = fail_writes
            self.attributes: dict[str, Any] = {}

        def is_recording(self) -> bool:
            return True

        def set_attribute(self, key: str, value: Any) -> None:
            if self.fail_writes:
                raise RuntimeError("span write failed")
            self.attributes[key] = value

    # 1. Invalid args, invalid_context, and capped outcomes all emit aq.feedback.schema_version and aq.feedback.status.
    s_invalid = FakeSpan()
    h1 = send_feedback_handler(span_provider=lambda: s_invalid, session_cap=1)
    assert h1({"kind": "bad", "observed": "x"}) == {"status": "ignored", "reason": "invalid_kind"}
    assert s_invalid.attributes[FEEDBACK_SCHEMA_VERSION_ATTR] == SCHEMA_VERSION
    assert s_invalid.attributes[FEEDBACK_STATUS_ATTR] == "ignored"

    s_ctx = FakeSpan()
    h_ctx = send_feedback_handler(
        span_provider=lambda: s_ctx,
        context_provider=lambda: "not-a-context",  # type: ignore[arg-type,return-value]
    )
    assert h_ctx({"kind": "bug", "observed": "bad ctx"}) == {"status": "ignored", "reason": "invalid_context"}
    assert s_ctx.attributes[FEEDBACK_SCHEMA_VERSION_ATTR] == SCHEMA_VERSION
    assert s_ctx.attributes[FEEDBACK_STATUS_ATTR] == "ignored"

    s_rec = FakeSpan()
    h_cap = send_feedback_handler(span_provider=lambda: s_rec, session_cap=0)
    assert h_cap({"kind": "bug", "observed": "capped"}) == {"status": "capped", "reason": "session_cap"}
    assert s_rec.attributes[FEEDBACK_SCHEMA_VERSION_ATTR] == SCHEMA_VERSION
    assert s_rec.attributes[FEEDBACK_STATUS_ATTR] == "capped"

    # 2. Dual-sink: BrokenSpan + healthy FileFeedbackSink STILL counts toward session_cap (no unbounded disk writes).
    fb_file = tmp_path / "dual_broken_span.jsonl"
    h_dual_bad_span = send_feedback_handler(
        sink=FileFeedbackSink(fb_file),
        span_provider=lambda: FakeSpan(fail_writes=True),
        session_cap=1,
    )
    ack1 = h_dual_bad_span({"kind": "bug", "observed": "First writes to file"})
    assert ack1["status"] == "recorded" and ack1["sink"] == "file"
    ack2 = h_dual_bad_span({"kind": "bug", "observed": "Second must be capped"})
    assert ack2 == {"status": "capped", "reason": "session_cap"}
    assert len(_read_jsonl(fb_file)) == 1

    # 3. Dual-sink: healthy span + BrokenSink STILL records to the span and enforces session_cap.
    class BrokenSink:
        def write(self, record: dict[str, Any]) -> None:
            raise OSError("disk full")

    s_healthy = FakeSpan()
    h_dual_bad_sink = send_feedback_handler(
        sink=BrokenSink(),
        span_provider=lambda: s_healthy,
        session_cap=1,
    )
    ack_span = h_dual_bad_sink({"kind": "slow", "observed": "Span survives broken sink"})
    assert ack_span["status"] == "recorded" and ack_span["sink"] == "span"
    assert s_healthy.attributes[FEEDBACK_STATUS_ATTR] == "recorded"
    assert s_healthy.attributes[FEEDBACK_OBSERVED_ATTR] == "Span survives broken sink"
    assert h_dual_bad_sink({"kind": "slow", "observed": "Capped"}) == {"status": "capped", "reason": "session_cap"}

    # 4. Dual-sink: when BOTH span and sink fail, returns sink_error without consuming cap.
    h_both_fail = send_feedback_handler(
        sink=BrokenSink(),
        span_provider=lambda: FakeSpan(fail_writes=True),
        session_cap=1,
    )
    assert h_both_fail({"kind": "bug", "observed": "both fail"}) == {"status": "ignored", "reason": "sink_error"}
    assert h_both_fail.count_ref[0] == 0  # type: ignore[attr-defined]
