"""Tests for the HUMAX_TRACING_DISABLED / AQ_TRACING_DISABLED tracing kill switch."""
from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import humax_sdk
from humax_sdk import HumaxError, config as config_mod, integrations, mcp, tracing
from humax_sdk.feedback import (
    build_feedback_record,
    record_feedback_on_span,
    send_feedback_handler,
)


@pytest.fixture
def memory(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    return exporter


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HUMAX_TRACING_DISABLED", raising=False)
    monkeypatch.delenv("AQ_TRACING_DISABLED", raising=False)
    monkeypatch.setattr(integrations, "_active", {})
    tracing.reset_tracing()
    yield
    tracing.reset_tracing()
    humax_sdk.set_config(None)


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "True", "yes", "YES", "on", " ON ", "\ttrue\n"])
def test_truthy_values_disable_tracing(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", raw)
    assert humax_sdk.ENV_TRACING_DISABLED == "HUMAX_TRACING_DISABLED"
    assert config_mod.LEGACY_ENV["HUMAX_TRACING_DISABLED"] == "AQ_TRACING_DISABLED"
    assert humax_sdk.tracing_disabled() is True


@pytest.mark.parametrize("raw", ["", "   ", "0", "false", "FALSE", "no", "off", "enabled", "2"])
def test_falsy_values_keep_tracing_enabled(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", raw)
    assert humax_sdk.tracing_disabled() is False


def test_legacy_aq_alias_and_humax_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    assert humax_sdk.tracing_disabled() is False
    monkeypatch.setenv("AQ_TRACING_DISABLED", "true")
    assert humax_sdk.tracing_disabled() is True
    # Blank HUMAX_TRACING_DISABLED still falls back to AQ_TRACING_DISABLED.
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "   ")
    assert humax_sdk.tracing_disabled() is True
    # Explicit falsy HUMAX_TRACING_DISABLED overrides AQ_TRACING_DISABLED.
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "0")
    assert humax_sdk.tracing_disabled() is False
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "false")
    assert humax_sdk.tracing_disabled() is False
    # Explicit mapping override works without mutating process env.
    assert humax_sdk.tracing_disabled({"HUMAX_TRACING_DISABLED": "yes"}) is True
    assert humax_sdk.tracing_disabled({"AQ_TRACING_DISABLED": "on"}) is True
    assert humax_sdk.tracing_disabled({"HUMAX_TRACING_DISABLED": "off", "AQ_TRACING_DISABLED": "1"}) is False


def test_init_and_setup_skip_exporter_provider_and_atexit_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "1")
    monkeypatch.setattr(tracing, "OTLPSpanExporter", lambda **kw: pytest.fail("exporter must not be created"))
    monkeypatch.setattr(tracing, "BatchSpanProcessor", lambda *a, **kw: pytest.fail("processor must not be created"))
    monkeypatch.setattr(tracing.atexit, "register", lambda fn: pytest.fail("atexit must not be registered"))

    cfg = humax_sdk.init("my-agent", "humax_live_k", "https://humax.example.com")
    assert cfg.project == "my-agent"
    assert humax_sdk.get_config() == cfg
    assert tracing._provider is None
    assert tracing.setup(cfg) is None
    assert humax_sdk.flush() is True


def test_dynamic_toggle_after_init_skips_export_and_reinit_detaches_exporter(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[dict[str, Any]] = []
    shutdowns: list[dict[str, Any]] = []
    exported: list[list[str]] = []

    class FakeExporter:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            made.append(kwargs)

        def export(self, spans: Any) -> Any:
            from opentelemetry.sdk.trace.export import SpanExportResult
            exported.append([s.name for s in spans])
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            shutdowns.append(self.kwargs)

        def force_flush(self, timeout_millis: int = 0) -> bool:
            return True

    provider = TracerProvider()
    monkeypatch.setattr(tracing, "OTLPSpanExporter", FakeExporter)
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    monkeypatch.setattr(tracing.atexit, "register", lambda fn: None)

    cfg = humax_sdk.init("my-agent", "humax_live_k", "https://humax.example.com")
    assert len(made) == 1

    # Flip kill switch dynamically at runtime without restarting.
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "true")
    with humax_sdk.span("dropped-span", key="v") as s:
        assert s.is_recording() is False
        s.set_attribute("extra", 1)
    # Even a span started directly on the provider is dropped by the SDK processor when disabled.
    with provider.get_tracer("external").start_as_current_span("external-span"):
        pass
    assert humax_sdk.flush() is True
    assert exported == []

    # Calling setup/init while disabled detaches and shuts down the old exporter.
    assert tracing.setup(cfg) is None
    assert len(shutdowns) == 1
    assert len(made) == 1


def test_span_and_trace_decorator_skip_span_creation_and_preserve_behavior(
    monkeypatch: pytest.MonkeyPatch, memory: InMemorySpanExporter
) -> None:
    @humax_sdk.trace
    def add(x: int, y: int) -> int:
        return x + y

    @humax_sdk.trace(name="async-double", tag="v1")
    async def double(x: int) -> int:
        return x * 2

    @humax_sdk.trace(name="explode")
    def explode() -> None:
        raise RuntimeError("boom")

    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "yes")

    with humax_sdk.span("manual", tier="gold") as s:
        assert s.is_recording() is False
        s.set_attribute("rows", 5)

    assert add(2, 3) == 5
    assert asyncio.run(double(4)) == 8
    with pytest.raises(RuntimeError, match="boom"):
        explode()
    assert list(memory.get_finished_spans()) == []

    # Turning the kill switch back off restores span creation immediately for the same decorated function.
    monkeypatch.delenv("HUMAX_TRACING_DISABLED")
    assert add(2, 3) == 5
    assert len(memory.get_finished_spans()) == 1


def test_instrument_is_noop_when_disabled_without_init_or_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "on")
    monkeypatch.setattr(integrations, "_load", lambda name: pytest.fail("must not import instrumentor"))

    assert humax_sdk.instrument("langgraph") is None
    assert humax_sdk.instrument("openai-agents") is None
    assert humax_sdk.instrumented() == []

    with pytest.raises(HumaxError, match="cannot instrument"):
        humax_sdk.instrument("crewai")


def test_model_call_and_tool_call_noop_without_overrides_when_disabled(
    monkeypatch: pytest.MonkeyPatch, memory: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "1")
    monkeypatch.setitem(sys.modules, "humax_overrides.anthropic", None)

    payload = {"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}]}
    with humax_sdk.model_call(payload, agent_name="a") as call:
        assert call.payload is payload
        call.response({"id": "m1", "content": [{"type": "text", "text": "hello"}]})
        call.event({"type": "message_start"})
        call.sse_line("data: {}")
        call.sse_chunk(b"data: {}\n")
        call.feed_sse(["data: {}"])

    with humax_sdk.tool_call("lookup", {"id": "1"}, call_id="c1") as tool:
        tool.result("ok")

    async def run_async() -> None:
        async def async_lines():
            yield "data: {}"

        async with humax_sdk.model_call(payload) as call:
            assert call.payload is payload
            await call.feed_sse(async_lines())
        async with humax_sdk.tool_call("lookup", {"id": "2"}) as tool:
            tool.result({"paid": True})

    asyncio.run(run_async())
    assert list(memory.get_finished_spans()) == []


def test_feedback_skips_span_recording_when_disabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, memory: InMemorySpanExporter
) -> None:
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "true")

    class RecordingSpan:
        def __init__(self) -> None:
            self.attributes: dict[str, Any] = {}
            self.events: list[Any] = []

        def is_recording(self) -> bool:
            return True

        def set_attribute(self, key: str, value: Any) -> None:
            self.attributes[key] = value

        def add_event(self, name: str, attributes: Any = None) -> None:
            self.events.append((name, attributes))

    fake_span = RecordingSpan()
    rec = build_feedback_record({"kind": "bug", "observed": "broken"}, feedback_id="fb-1")
    record_feedback_on_span(fake_span, rec, emit_event=True)
    assert fake_span.attributes == {}
    assert fake_span.events == []

    # Handler with fallback_to_file=False returns tracing_disabled and never touches span_provider.
    handler_no_file = send_feedback_handler(
        span_provider=lambda: pytest.fail("span_provider must not be called"),
        fallback_to_file=False,
    )
    assert handler_no_file({"kind": "bug", "observed": "broken"}) == {
        "status": "ignored",
        "reason": "tracing_disabled",
    }

    # Handler with fallback_to_file=True writes to local JSONL sink without touching spans.
    fb_path = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("HUMAX_FEEDBACK_FILE", str(fb_path))
    handler_file = send_feedback_handler(span_provider=lambda: fake_span, fallback_to_file=True)
    ack = handler_file({"kind": "slow", "observed": "took long"})
    assert ack["status"] == "recorded" and ack["sink"] == "file"
    assert fake_span.attributes == {}
    lines = [json.loads(line) for line in fb_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1 and lines[0]["observed"] == "took long"


def test_mcp_server_skips_tracing_setup_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "1")
    monkeypatch.setattr(tracing, "OTLPSpanExporter", lambda **kw: pytest.fail("exporter must not be created"))

    server = mcp.MCPServer(
        url="https://humax.example.com",
        api_key="humax_live_key",
        trace_service="mcp-agent",
        feedback_sink=None,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=[])),
        err=io.StringIO(),
    )
    try:
        assert server._tracing_enabled is False
        resp = server.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "list_agents", "arguments": {}},
        })
        assert resp is not None and resp["result"]["isError"] is False
    finally:
        server.close()


def test_dynamic_toggle_blocks_buffered_otlp_export_and_reinit_shuts_down(monkeypatch: pytest.MonkeyPatch) -> None:
    exported: list[Any] = []
    shutdowns: list[int] = []

    class FakeExporter:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

        def export(self, spans: Any) -> Any:
            from opentelemetry.sdk.trace.export import SpanExportResult
            exported.extend(spans)
            return SpanExportResult.SUCCESS

        def force_flush(self, timeout_millis: int = 30_000) -> bool:
            return True

        def shutdown(self) -> None:
            shutdowns.append(1)

    monkeypatch.setattr(tracing, "OTLPSpanExporter", FakeExporter)
    humax_sdk.init(project="svc", api_key="humax_live_k", endpoint="https://humax.example.com")

    # Buffer a span while tracing is enabled, then flip kill switch BEFORE flush / shutdown / re-init.
    with humax_sdk.span("buffered-before-kill"):
        pass
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "true")

    # Re-calling init() with traces=True shuts down the previous exporter without exporting buffered spans.
    humax_sdk.init(project="svc", api_key="humax_live_k", endpoint="https://humax.example.com")
    assert len(shutdowns) == 1
    assert exported == []


def test_model_call_env_option_afeed_sse_and_overrides_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    import types

    # 1. Explicit env option disables tracing even when process env is enabled, and supports afeed_sse on fallback.
    real_import = builtins.__import__

    def no_overrides(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("humax_overrides"):
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_overrides)
    payload = {"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}]}

    async def run_async() -> None:
        async def async_lines():
            yield "data: {}"

        async with humax_sdk.model_call(payload, env={"HUMAX_TRACING_DISABLED": "true"}) as call:
            assert call.payload is payload
            await call.afeed_sse(async_lines())
        async with humax_sdk.tool_call("lookup", {"id": "1"}, env={"HUMAX_TRACING_DISABLED": "true"}) as tool:
            tool.result("ok")

    asyncio.run(run_async())

    # 2. When humax_overrides.anthropic IS installed, model_call delegates so overrides/receipts stay intact.
    delegated: list[tuple[Any, dict[str, Any]]] = []
    fake_mod = types.SimpleNamespace(
        model_call=lambda p, **opts: (delegated.append((p, opts)), "override-handle")[1]
    )
    monkeypatch.setattr(humax_sdk.calls.importlib, "import_module", lambda name: fake_mod)
    res = humax_sdk.model_call(payload, env={"HUMAX_TRACING_DISABLED": "true"}, allowed_models=["m1"])
    assert res == "override-handle"
    assert delegated == [(payload, {"env": {"HUMAX_TRACING_DISABLED": "true"}, "allowed_models": ["m1"]})]
