"""Regression tests for stream finalization locks, OTel context capture, and early completion."""
from __future__ import annotations

import asyncio
import gc
import json
import os
import subprocess
import sys
import threading
import types
import urllib.request
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import humax_overrides.langgraph as lg
import humax_overrides.openai_agents as oa
import humax_overrides.strands as st
from humax_overrides import ENV_FLAG, CallReceipts, Routing, resolve

PKG_ROOT = str(Path(__file__).resolve().parents[1])
ON = {ENV_FLAG: "true"}


def _run_subprocess(code: str, *, timeout: float = 5.0) -> str:
    env = {
        k: v for k, v in os.environ.items()
        if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
    }
    env.update({"PYTHONPATH": PKG_ROOT, "PYTHONDONTWRITEBYTECODE": "1", "NO_PROXY": "127.0.0.1,localhost"})
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    return proc.stdout


def _make_tracer_provider(monkeypatch: pytest.MonkeyPatch):
    from opentelemetry import trace

    otel_sdk = pytest.importorskip("opentelemetry.sdk.trace")
    export = pytest.importorskip("opentelemetry.sdk.trace.export")
    mem = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    exporter = mem.InMemorySpanExporter()
    tp = otel_sdk.TracerProvider()
    tp.add_span_processor(export.SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: tp)
    monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: tp.get_tracer(*a, **kw))
    return tp, exporter


@contextmanager
def _fake_responses_server(*, include_trailing: bool = False):
    seen_models: list[str] = []
    lock = threading.Lock()
    counter = [0]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads((self.rfile.read(length) if length else b"{}").decode("utf-8"))
            model = body.get("model", "gpt-5")
            with lock:
                seen_models.append(model)
                counter[0] += 1
                idx = counter[0]
            resp_obj = {
                "id": f"resp_{idx}",
                "object": "response",
                "created_at": 1700000000,
                "status": "completed",
                "model": model,
                "output": [{
                    "id": f"msg_{idx}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": f"reply-{idx}", "annotations": []}],
                }],
                "parallel_tool_calls": True,
                "temperature": 1.0,
                "tool_choice": "auto",
                "tools": [],
                "top_p": 1.0,
                "error": None,
                "incomplete_details": None,
                "instructions": None,
                "metadata": {},
                "usage": {
                    "input_tokens": 30,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 10,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 40,
                },
            }
            if body.get("stream") is True:
                lines = [
                    f"event: response.created\ndata: {json.dumps({'type': 'response.created', 'sequence_number': 0, 'response': {**resp_obj, 'status': 'in_progress', 'output': []}})}\n\n",
                    f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta', 'sequence_number': 1, 'item_id': f'msg_{idx}', 'output_index': 0, 'content_index': 0, 'delta': 'hi', 'logprobs': []})}\n\n",
                    f"event: response.completed\ndata: {json.dumps({'type': 'response.completed', 'sequence_number': 2, 'response': resp_obj})}\n\n",
                ]
                if include_trailing:
                    lines.append("event: keepalive\ndata: {}\n\n")
                data = "".join(lines).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            data = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/v1", seen_models
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# ── O1, L1, Strands: __del__ deadlock checks in subprocesses ─────────────


def test_openai_agents_del_does_not_deadlock_subprocess() -> None:
    out_a = _run_subprocess("""
import asyncio, gc
from types import SimpleNamespace
from humax_overrides import ENV_FLAG, CallReceipts, resolve
import humax_overrides.openai_agents as oa

resolved = resolve(
    {"aq_overrides": {"routing": {
        "mode": "strong_first_stepdown", "cheap_model_id": "gpt-4.1-nano", "strong_model_id": "gpt-5",
        "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
    }}},
    system_prompt="p", model_id="gpt-4.1-mini", allowed_models=["gpt-4.1-nano", "gpt-5"],
    env={ENV_FLAG: "true"}, routing_modes=["strong_first_stepdown"],
)
receipts = CallReceipts()
receipts.record("seed", "gpt-5", tokens_in=1, tokens_out=1)

class M:
    def stream_response(self, *a, **kw):
        async def gen():
            yield SimpleNamespace(type="response.output_text.delta", delta="hi")
            yield SimpleNamespace(type="response.trailing")
        return gen()

proxy = oa.stepdown_model(resolved, receipts, model_factory=lambda _: M())

async def leak_cycle():
    s = proxy.stream_response("p", ["q"])
    await s.__anext__()
    s._cycle = s

gc.disable()
asyncio.run(leak_cycle())
saw_locked = []
orig_defer = receipts._defer
def spy_defer(cb):
    saw_locked.append(receipts._lock.locked())
    orig_defer(cb)
receipts._defer = spy_defer
with receipts._lock:
    gc.collect()
gc.enable()
assert saw_locked == [True], saw_locked
first = receipts.receipts()
print("OK_A", len(first))
""")
    assert "OK_A 2" in out_a

    out_b = _run_subprocess("""
import asyncio
from types import SimpleNamespace
from humax_overrides import ENV_FLAG, CallReceipts, resolve
import humax_overrides.openai_agents as oa

resolved = resolve(
    {"aq_overrides": {"routing": {
        "mode": "strong_first_stepdown", "cheap_model_id": "gpt-4.1-nano", "strong_model_id": "gpt-5",
        "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
    }}},
    system_prompt="p", model_id="gpt-4.1-mini", allowed_models=["gpt-4.1-nano", "gpt-5"],
    env={ENV_FLAG: "true"}, routing_modes=["strong_first_stepdown"],
)
receipts = CallReceipts()

class M:
    def stream_response(self, *a, **kw):
        async def gen():
            yield SimpleNamespace(type="response.output_text.delta", delta="hi")
            yield SimpleNamespace(type="response.trailing")
        return gen()

proxy = oa.stepdown_model(resolved, receipts, model_factory=lambda _: M())

async def setup():
    s = proxy.stream_response("p", ["q"])
    await s.__anext__()
    return s

saw_marker_unlocked = []
orig_defer = receipts._defer
def spy_defer(cb):
    saw_marker_unlocked.append(not oa._RECORDED_MARKERS_LOCK.locked())
    orig_defer(cb)
receipts._defer = spy_defer
holder = SimpleNamespace(ref=asyncio.run(setup()))
oa._mark_proxy_recorded(receipts, "response", holder)
del holder
for _ in range(64):
    oa._mark_proxy_recorded(receipts, "response", object())
assert saw_marker_unlocked == [True], saw_marker_unlocked
print("OK_B", len(receipts.receipts()))
""")
    assert "OK_B 1" in out_b


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_langgraph_del_does_not_deadlock_subprocess(mode: str) -> None:
    out = _run_subprocess(f"""
import asyncio, gc
from humax_overrides import CallReceipts, Routing, resolve
from humax_overrides.langgraph import strong_first_stepdown

class StreamModel:
    def stream(self, _):
        yield type("M", (), {{"content": "c1"}})()
        yield type("M", (), {{"content": "c2"}})()
    async def astream(self, _):
        yield type("M", (), {{"content": "c1"}})()
        yield type("M", (), {{"content": "c2"}})()

routing = Routing("openai:gpt-4.1-nano", "openai:gpt-4.1", mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
resolved = resolve({{}}, system_prompt="p", model_id="openai:gpt-4.1", allowed_models=[], provider="auto",
                   routing=routing, routing_modes=["strong_first_stepdown"])
receipts = CallReceipts()
receipts.record("seed", "openai:gpt-4.1", tokens_in=1, tokens_out=1)

def run(model):
    gc.disable()
    if {mode == "async"!r}:
        async def start():
            s = model.astream("hi")
            await s.__anext__()
            cyc = {{"s": s}}
            cyc["self"] = cyc
        asyncio.run(start())
    else:
        s = model.stream("hi")
        next(s)
        cyc = {{"s": s}}
        cyc["self"] = cyc
        del s, cyc
    saw_locked = []
    orig_defer = receipts._defer
    def spy_defer(cb):
        saw_locked.append(receipts._lock.locked())
        orig_defer(cb)
    receipts._defer = spy_defer
    with receipts._lock:
        gc.collect()
    gc.enable()
    assert saw_locked == [True], saw_locked
    first = receipts.receipts()
    assert len(first) == 2, first
    return "ok"

strong_first_stepdown(resolved, receipts, lambda m: lambda _: run(m), "q", model_factory=lambda s, **kw: StreamModel())
print("OK", len(receipts.receipts()))
""")
    assert "OK 2" in out


def test_strands_del_does_not_deadlock_subprocess() -> None:
    out = _run_subprocess("""
import asyncio, gc, sys, types
strands_mod = types.ModuleType("strands")
models_mod = types.ModuleType("strands.models")
class Model:
    pass
models_mod.Model = Model
sys.modules.setdefault("strands", strands_mod)
sys.modules.setdefault("strands.models", models_mod)

from humax_overrides import CallReceipts, resolve
import humax_overrides.strands as st

resolved = resolve({}, system_prompt="p", model_id="m1", allowed_models=[])
receipts = CallReceipts()
receipts.record("seed", "m1", tokens_in=1, tokens_out=1)

class Inner:
    def stream(self, *a, **kw):
        async def gen():
            yield {"contentBlockDelta": {"delta": {"text": "hi"}}}
            yield {"contentBlockDelta": {"delta": {"text": "more"}}}
        return gen()

proxy = st.receipt_model(Inner(), receipts, "agent", resolved)

async def leak():
    s = proxy.stream()
    await s.__anext__()
    s._cycle = s

gc.disable()
asyncio.run(leak())
saw_locked = []
orig_defer = receipts._defer
def spy_defer(cb):
    saw_locked.append(receipts._lock.locked())
    orig_defer(cb)
receipts._defer = spy_defer
with receipts._lock:
    gc.collect()
gc.enable()
assert saw_locked == [True], saw_locked
first = receipts.receipts()
print("OK_STRANDS", len(first))
""")
    assert "OK_STRANDS 2" in out


# ── O2, L1, Strands: OTel trace context capture ──────────────────────────


def test_openai_agents_stream_captures_otel_context(monkeypatch: pytest.MonkeyPatch) -> None:
    tp, exporter = _make_tracer_provider(monkeypatch)
    tracer = tp.get_tracer("app")
    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": "gpt-4.1-nano", "strong_model_id": "gpt-5",
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        system_prompt="p", model_id="gpt-4.1-mini", allowed_models=["gpt-4.1-nano", "gpt-5"],
        env=ON, routing_modes=["strong_first_stepdown"],
    )

    class M:
        def stream_response(self, *a: Any, **kw: Any):
            async def gen():
                yield SimpleNamespace(type="response.output_text.delta", delta="hi")
                yield SimpleNamespace(type="response.trailing")
            return gen()

    async def drive():
        # Started in request-A, closed in request-B
        r_a = CallReceipts()
        proxy_a = oa.stepdown_model(resolved, r_a, model_factory=lambda _: M())
        with tracer.start_as_current_span("request-A") as span_a:
            s_a = proxy_a.stream_response("p", ["q"])
            await s_a.__anext__()
            ctx_a = span_a.get_span_context()
        with tracer.start_as_current_span("request-B"):
            await s_a.aclose()

        # Started outside any span, closed in request-B
        r_root = CallReceipts()
        proxy_r = oa.stepdown_model(resolved, r_root, model_factory=lambda _: M())
        s_r = proxy_r.stream_response("p", ["q"])
        await s_r.__anext__()
        with tracer.start_as_current_span("request-B2"):
            await s_r.aclose()
        return ctx_a

    ctx_a = asyncio.run(drive())
    call_spans = [s for s in exporter.get_finished_spans() if s.name == "aq.model_call"]
    assert len(call_spans) == 2
    assert call_spans[0].context.trace_id == ctx_a.trace_id
    assert call_spans[0].parent is not None and call_spans[0].parent.span_id == ctx_a.span_id
    assert call_spans[1].parent is None


def test_langgraph_stream_captures_otel_context(monkeypatch: pytest.MonkeyPatch) -> None:
    tp, exporter = _make_tracer_provider(monkeypatch)
    tracer = tp.get_tracer("app")
    routing = Routing("openai:gpt-4.1-nano", "openai:gpt-4.1", mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
    resolved = resolve({}, system_prompt="p", model_id="openai:gpt-4.1", allowed_models=[], provider="auto",
                       routing=routing, routing_modes=["strong_first_stepdown"])

    class StreamModel:
        def stream(self, _):
            yield SimpleNamespace(content="c1")
            yield SimpleNamespace(content="c2")
        async def astream(self, _):
            yield SimpleNamespace(content="c1")
            yield SimpleNamespace(content="c2")

    # Sync GC leak check
    receipts = CallReceipts()
    gc.disable()
    try:
        with tracer.start_as_current_span("request-A") as span_a:
            ctx_a = span_a.get_span_context()
            def build_a(model):
                def run(_):
                    s = model.stream("hi")
                    next(s)
                    cyc = {"s": s}
                    cyc["self"] = cyc
                    return "ok"
                return run
            lg.strong_first_stepdown(resolved, receipts, build_a, "q", model_factory=lambda s, **kw: StreamModel())
        with tracer.start_as_current_span("request-B"):
            gc.collect()
            assert len(receipts.receipts()) == 1
    finally:
        gc.enable()
    sp = [s for s in exporter.get_finished_spans() if s.name == "aq.model_call"][0]
    assert sp.context.trace_id == ctx_a.trace_id
    assert sp.parent is not None and sp.parent.span_id == ctx_a.span_id

    # Async deferred aclose check (started outside any span, closed inside request-B2)
    exporter.clear()
    async def drive_async():
        r2 = CallReceipts()
        proxy = lg._receipt_model(StreamModel(), r2, "agent", resolved)
        s = proxy.astream("hi")
        await s.__anext__()
        with tracer.start_as_current_span("request-B2"):
            await s.aclose()
    asyncio.run(drive_async())
    sp2 = [s for s in exporter.get_finished_spans() if s.name == "aq.model_call"][0]
    assert sp2.parent is None


def test_strands_stream_without_span_captures_root_otel_context(monkeypatch: pytest.MonkeyPatch) -> None:
    tp, exporter = _make_tracer_provider(monkeypatch)
    tracer = tp.get_tracer("app")
    strands_mod = types.ModuleType("strands")
    models_mod = types.ModuleType("strands.models")
    class Model:
        pass
    models_mod.Model = Model
    monkeypatch.setitem(sys.modules, "strands", strands_mod)
    monkeypatch.setitem(sys.modules, "strands.models", models_mod)

    resolved = resolve({}, system_prompt="p", model_id="m1", allowed_models=[])
    receipts = CallReceipts()
    class Inner:
        def stream(self, *a, **kw):
            async def gen():
                yield {"contentBlockDelta": {"delta": {"text": "hi"}}}
                yield {"contentBlockDelta": {"delta": {"text": "more"}}}
            return gen()
    proxy = st.receipt_model(Inner(), receipts, "agent", resolved)

    async def drive():
        s = proxy.stream()
        await s.__anext__()
        with tracer.start_as_current_span("request-B"):
            await s.aclose()

    asyncio.run(drive())
    sp = [s for s in exporter.get_finished_spans() if s.name == "aq.model_call"][0]
    assert sp.parent is None


# ── O3: record immediately on response.completed ─────────────────────────


def test_openai_agents_records_on_response_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    agents_mod = types.ModuleType("agents")
    agents_mod.RunHooks = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agents", agents_mod)

    item = SimpleNamespace(type="message", id="msg_1")
    seen: list[str] = []

    class M:
        def __init__(self, mid: str) -> None:
            self.mid = mid
        def stream_response(self, *a: Any, **kw: Any):
            seen.append(self.mid)
            async def gen():
                yield SimpleNamespace(type="response.completed", response=SimpleNamespace(id="r1", output=[item], usage=SimpleNamespace(input_tokens=30, output_tokens=10)))
                yield SimpleNamespace(type="response.trailing")
            return gen()
        async def get_response(self, *a: Any, **kw: Any):
            seen.append(self.mid)
            return SimpleNamespace(id="r2", output=[SimpleNamespace(id="msg_2")], usage=SimpleNamespace(input_tokens=40, output_tokens=12))

    # F3a: break while holding local reference records immediately and steps down on turn 2
    res1 = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": "gpt-4.1-nano", "strong_model_id": "gpt-5", "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        system_prompt="p", model_id="gpt-4.1-mini", allowed_models=["gpt-4.1-nano", "gpt-5"],
        env=ON, routing_modes=["strong_first_stepdown"],
    )
    r1 = CallReceipts()
    p1 = oa.stepdown_model(res1, r1, model_factory=M)
    async def run_a():
        s = p1.stream_response("p", ["q"])
        async for ev in s:
            if ev.type == "response.completed":
                break
        assert len(r1.receipts()) == 1
        assert r1.receipts()[0]["model_id"] == "gpt-5"
        await p1.get_response("p", ["turn2"])
    asyncio.run(run_a())
    assert [(c["index"], c["model_id"], c["routing_step"]) for c in r1.receipts()] == [
        (0, "gpt-5", "strong_prefix"),
        (1, "gpt-4.1-nano", "cheap_stepdown"),
    ]

    # F3c: receipt_hooks inside async for on response.completed does not double-count
    seen.clear()
    res2 = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": "gpt-4.1-nano", "strong_model_id": "gpt-5", "stepdown": {"min_turn": 2, "max_prefix_tokens": 500}}}},
        system_prompt="p", model_id="gpt-4.1-mini", allowed_models=["gpt-4.1-nano", "gpt-5"],
        env=ON, routing_modes=["strong_first_stepdown"],
    )
    r2 = CallReceipts()
    hooks = oa.receipt_hooks(r2)
    agent = SimpleNamespace(name="Support", model="gpt-4.1-mini")
    p2 = oa.stepdown_model(res2, r2, model_factory=M)
    async def run_c():
        async for ev in p2.stream_response("p", ["q"]):
            if ev.type == "response.completed":
                mr = SimpleNamespace(output=ev.response.output, response_id=ev.response.id, usage=SimpleNamespace(requests=1, input_tokens=30, output_tokens=10))
                await hooks.on_llm_end(None, agent, mr)
        await p2.get_response("p", ["turn2"])
    asyncio.run(run_c())
    assert seen == ["gpt-5", "gpt-5"]
    assert len(r2.receipts()) == 2


def test_call_receipts_deferred_drain_is_iterative() -> None:
    receipts = CallReceipts()
    count = 2000
    for i in range(count):
        receipts._defer(lambda i=i: receipts.record("n", f"m{i}", tokens_in=1, tokens_out=1))
    assert len(receipts) == count
    assert len(receipts.receipts()) == count

    # receipts() retries when a callback is deferred mid-snapshot (no stale view).
    r2 = CallReceipts()
    r2.record("n", "m0", tokens_in=1, tokens_out=1)
    orig_snap = r2._snapshot
    fired = [False]
    def mid_snap():
        snap, pending = orig_snap()
        if not fired[0]:
            fired[0] = True
            r2._defer(lambda: r2.record("n", "m1", tokens_in=2, tokens_out=2))
            return snap, True
        return snap, pending
    r2._snapshot = mid_snap  # type: ignore[method-assign]
    first = r2.receipts()
    assert len(first) == 2


def test_shared_receipts_abba_reversion_and_nested_sync_stream() -> None:
    # 1. Two StepdownModels sharing one CallReceipts with cross-deferred cheap_stepdown callbacks never AB-BA deadlock.
    out_abba = _run_subprocess("""
import threading
from humax_overrides import ENV_FLAG, CallReceipts, resolve
import humax_overrides.openai_agents as oa

resolved = resolve(
    {"aq_overrides": {"routing": {
        "mode": "strong_first_stepdown", "cheap_model_id": "gpt-4.1-nano", "strong_model_id": "gpt-5",
        "stepdown": {"min_turn": 0, "max_prefix_tokens": 500},
    }}},
    system_prompt="p", model_id="gpt-4.1-mini", allowed_models=["gpt-4.1-nano", "gpt-5"],
    env={ENV_FLAG: "true"}, routing_modes=["strong_first_stepdown"],
)
receipts = CallReceipts()
p_a = oa.stepdown_model(resolved, receipts, model_factory=lambda _: object())
p_b = oa.stepdown_model(resolved, receipts, model_factory=lambda _: object())
cheap = resolved.routed_settings("gpt-4.1-nano")
extra = {"routing_mode": "strong_first_stepdown", "routing_step": "cheap_stepdown"}
barrier = threading.Barrier(2)

receipts._defer(lambda: p_b._record_call(cheap, tokens_in=1, tokens_out=1, extra=extra))
receipts._defer(lambda: p_a._record_call(cheap, tokens_in=2, tokens_out=2, extra=extra))

def t_fn(proxy, tok):
    barrier.wait()
    proxy._record_call(cheap, tokens_in=tok, tokens_out=tok, extra=extra)

t1 = threading.Thread(target=t_fn, args=(p_a, 10))
t2 = threading.Thread(target=t_fn, args=(p_b, 20))
t1.start()
t2.start()
t1.join(timeout=3.0)
t2.join(timeout=3.0)
assert not t1.is_alive() and not t2.is_alive()
print("OK_ABBA", len(receipts.receipts()), p_a.stepdown_turn, p_b.stepdown_turn)
""")
    assert "OK_ABBA 4" in out_abba

    # 2. StepdownModel._target never reverts from latched cheap_stepdown when a deferred callback arrives mid-call.
    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": "gpt-4.1-nano", "strong_model_id": "gpt-5",
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        system_prompt="p", model_id="gpt-4.1-mini", allowed_models=["gpt-4.1-nano", "gpt-5"],
        env=ON, routing_modes=["strong_first_stepdown"],
    )
    receipts = CallReceipts()
    receipts.record("agent", "gpt-5", tokens_in=10, tokens_out=5)
    proxy = oa.stepdown_model(resolved, receipts, model_factory=lambda mid: mid)
    cheap = resolved.routed_settings("gpt-4.1-nano")
    extra = {"routing_mode": "strong_first_stepdown", "routing_step": "cheap_stepdown"}
    injected = [False]
    orig_snapshot = receipts._snapshot

    def injecting_snapshot():
        if not injected[0]:
            injected[0] = True
            receipts._defer(lambda: proxy._record_call(cheap, tokens_in=None, tokens_out=None, extra=extra))
        return orig_snapshot()

    receipts._snapshot = injecting_snapshot  # type: ignore[method-assign]
    chosen, _, call_extra = proxy._target()
    assert proxy.stepdown_turn == 1
    assert chosen == "gpt-4.1-nano"
    assert call_extra["routing_step"] == "cheap_stepdown"

    # 3. Nested langgraph._SyncStream sharing CallReceipts does not deadlock on __del__ under _lock.
    out_nested = _run_subprocess("""
import gc
from types import SimpleNamespace
from humax_overrides import CallReceipts, resolve
import humax_overrides.langgraph as lg

class Raw:
    def stream(self, _, config=None):
        yield SimpleNamespace(content="a")
        yield SimpleNamespace(content="b")

resolved = resolve({}, system_prompt="p", model_id="openai:gpt-4.1", allowed_models=[], provider="auto")
receipts = CallReceipts()
inner = lg._receipt_model(Raw(), receipts, "inner", resolved)
outer = lg._receipt_model(inner, receipts, "outer", resolved)
gc.disable()
s = outer.stream("hi")
next(s)
cyc = {"s": s}
cyc["self"] = cyc
del s, cyc
with receipts._lock:
    gc.collect()
gc.enable()
first = receipts.receipts()
print("OK_NESTED", len(first))
""")
    assert "OK_NESTED 2" in out_nested

    # 4. Re-iterating exhausted or closed langgraph sync/async streams raises StopIteration / StopAsyncIteration.
    class TwoChunk:
        def stream(self, _, config=None):
            yield SimpleNamespace(content="a")
        async def astream(self, _, config=None):
            yield SimpleNamespace(content="a")
    r_it = CallReceipts()
    res_it = resolve({}, system_prompt="p", model_id="openai:gpt-4.1", allowed_models=[], provider="auto")
    p_it = lg._receipt_model(TwoChunk(), r_it, "agent", res_it)
    s_ex = p_it.stream("hi")
    assert len(list(s_ex)) == 1
    assert next(s_ex, None) is None
    s_cl = p_it.stream("hi")
    next(s_cl)
    s_cl.close()
    assert next(s_cl, None) is None

    async def check_async_re():
        a_ex = p_it.astream("hi")
        assert [c.content async for c in a_ex] == ["a"]
        assert await anext(a_ex, None) is None
        a_cl = p_it.astream("hi")
        await a_cl.__anext__()
        await a_cl.aclose()
        assert await anext(a_cl, None) is None
    asyncio.run(check_async_re())


# ── Real SDK integration tests (local fake HTTP servers) ─────────────────


def test_real_openai_agents_stream_completed_and_otel_context(monkeypatch: pytest.MonkeyPatch) -> None:
    agents = pytest.importorskip("agents")
    openai = pytest.importorskip("openai")
    tp, exporter = _make_tracer_provider(monkeypatch)
    tracer = tp.get_tracer("app")

    with _fake_responses_server(include_trailing=True) as (base_url, seen_models):
        res = resolve(
            {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": "gpt-4.1-nano", "strong_model_id": "gpt-5", "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
            system_prompt="p", model_id="gpt-4.1-mini", allowed_models=["gpt-4.1-nano", "gpt-5"],
            env=ON, routing_modes=["strong_first_stepdown"],
        )
        client = openai.AsyncOpenAI(api_key="test-key", base_url=base_url)
        receipts = CallReceipts()
        proxy = oa.stepdown_model(res, receipts, model_factory=lambda mid: agents.OpenAIResponsesModel(mid, client))

        async def drive():
            try:
                from agents.model_settings import ModelSettings
                from agents.models.interface import ModelTracing
                ms = ModelSettings()
                # O3: break on response.completed while keeping stream reference
                with tracer.start_as_current_span("req-A") as span_a:
                    ctx_a = span_a.get_span_context()
                    s = proxy.stream_response(
                        system_instructions="p", input="hi", model_settings=ms,
                        tools=[], output_schema=None, handoffs=[], tracing=ModelTracing.DISABLED,
                        previous_response_id=None, prompt=None,
                    )
                    async for ev in s:
                        if getattr(ev, "type", None) == "response.completed":
                            break
                    assert len(receipts.receipts()) == 1
                    assert receipts.receipts()[0]["tokens_in"] == 30
                await s.aclose()

                # Turn 2 steps down via real Runner.run_streamed
                agent = agents.Agent(name="Support", instructions="p", model=proxy)
                streamed = agents.Runner.run_streamed(agent, "turn2", run_config=agents.RunConfig(tracing_disabled=True))
                async for _ in streamed.stream_events():
                    pass

                # O2: open stream in req-C, break on delta, close in req-D
                r_ctx = CallReceipts()
                proxy_ctx = oa.stepdown_model(res, r_ctx, model_factory=lambda mid: agents.OpenAIResponsesModel(mid, client))
                with tracer.start_as_current_span("req-C") as span_c:
                    ctx_c = span_c.get_span_context()
                    s_c = proxy_ctx.stream_response(
                        system_instructions="p", input="hi", model_settings=ms,
                        tools=[], output_schema=None, handoffs=[], tracing=ModelTracing.DISABLED,
                        previous_response_id=None, prompt=None,
                    )
                    await s_c.__anext__()
                with tracer.start_as_current_span("req-D"):
                    await s_c.aclose()
                return ctx_a, ctx_c
            finally:
                await client.close()

        ctx_a, ctx_c = asyncio.run(drive())
        assert seen_models[:2] == ["gpt-5", "gpt-4.1-nano"]
        assert len(receipts.receipts()) == 2
        call_spans = [s for s in exporter.get_finished_spans() if s.name == "aq.model_call"]
        assert len(call_spans) == 3
        assert call_spans[0].context.trace_id == ctx_a.trace_id
        assert call_spans[0].parent is not None and call_spans[0].parent.span_id == ctx_a.span_id
        assert call_spans[-1].context.trace_id == ctx_c.trace_id
        assert call_spans[-1].parent is not None and call_spans[-1].parent.span_id == ctx_c.span_id


def test_real_langchain_core_stream_otel_and_subprocess_deadlock(monkeypatch: pytest.MonkeyPatch) -> None:
    lc_models = pytest.importorskip("langchain_core.language_models.chat_models")
    lc_msgs = pytest.importorskip("langchain_core.messages")
    lc_out = pytest.importorskip("langchain_core.outputs")
    tp, exporter = _make_tracer_provider(monkeypatch)
    tracer = tp.get_tracer("app")

    with _fake_responses_server() as (base_url, _):
        class LocalHTTPChatModel(lc_models.BaseChatModel):
            model_name: str
            endpoint: str

            @property
            def _llm_type(self) -> str:
                return "local-fake"

            def _generate(self, messages: list[Any], stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any) -> Any:
                req = urllib.request.Request(f"{self.endpoint}/responses", data=json.dumps({"model": self.model_name}).encode(), headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=2) as r:
                    data = json.loads(r.read().decode())
                text = data["output"][0]["content"][0]["text"]
                return lc_out.ChatResult(generations=[lc_out.ChatGeneration(message=lc_msgs.AIMessage(content=text, usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}))])

            def _stream(self, messages: list[Any], stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any) -> Iterator[Any]:
                req = urllib.request.Request(f"{self.endpoint}/responses", data=json.dumps({"model": self.model_name}).encode(), headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=2) as r:
                    data = json.loads(r.read().decode())
                text = data["output"][0]["content"][0]["text"]
                yield lc_out.ChatGenerationChunk(message=lc_msgs.AIMessageChunk(content=text[:2]))
                yield lc_out.ChatGenerationChunk(message=lc_msgs.AIMessageChunk(content=text[2:]))

            async def _astream(self, messages: list[Any], stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any) -> AsyncIterator[Any]:
                for chunk in self._stream(messages, stop=stop, **kwargs):
                    yield chunk

        routing = Routing("openai:gpt-4.1-nano", "openai:gpt-4.1", mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
        resolved = resolve({}, system_prompt="p", model_id="openai:gpt-4.1", allowed_models=[], provider="auto",
                           routing=routing, routing_modes=["strong_first_stepdown"])
        receipts = CallReceipts()
        proxy = lg._receipt_model(LocalHTTPChatModel(model_name="gpt-4.1", endpoint=base_url), receipts, "agent", resolved)
        with tracer.start_as_current_span("lc-req-A") as span_a:
            ctx_a = span_a.get_span_context()
            s = proxy.stream("hi")
            next(s)
        with tracer.start_as_current_span("lc-req-B"):
            s.close()
        sp = [x for x in exporter.get_finished_spans() if x.name == "aq.model_call"][-1]
        assert sp.context.trace_id == ctx_a.trace_id
        assert sp.parent is not None and sp.parent.span_id == ctx_a.span_id

        # Subprocess deadlock check using real BaseChatModel hitting local fake server
        out = _run_subprocess(f"""
import gc, json, urllib.request
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from humax_overrides import CallReceipts, Routing, resolve
from humax_overrides.langgraph import strong_first_stepdown

class LocalChat(BaseChatModel):
    model_name: str
    @property
    def _llm_type(self): return "local-fake"
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])
    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        req = urllib.request.Request({f"{base_url}/responses"!r}, data=b'{{"model":"gpt-4.1"}}', headers={{"Content-Type": "application/json"}}, method="POST")
        with urllib.request.urlopen(req, timeout=2) as r:
            r.read()
        yield ChatGenerationChunk(message=AIMessageChunk(content="a"))
        yield ChatGenerationChunk(message=AIMessageChunk(content="b"))

routing = Routing("openai:gpt-4.1-nano", "openai:gpt-4.1", mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
resolved = resolve({{}}, system_prompt="p", model_id="openai:gpt-4.1", allowed_models=[], provider="auto",
                   routing=routing, routing_modes=["strong_first_stepdown"])
receipts = CallReceipts()
receipts.record("seed", "openai:gpt-4.1", tokens_in=1, tokens_out=1)
def run(m):
    gc.disable()
    s = m.stream("hi")
    next(s)
    cyc = {{"s": s}}
    cyc["self"] = cyc
    del s, cyc
    saw_locked = []
    orig_defer = receipts._defer
    def spy_defer(cb):
        saw_locked.append(receipts._lock.locked())
        orig_defer(cb)
    receipts._defer = spy_defer
    with receipts._lock:
        gc.collect()
    gc.enable()
    assert saw_locked == [True], saw_locked
    first = receipts.receipts()
    assert len(first) == 2, first
    return "ok"
strong_first_stepdown(resolved, receipts, lambda m: lambda _: run(m), "q", model_factory=lambda s, **kw: LocalChat(model_name=s.model_id))
print("OK_LC", len(receipts.receipts()))
""", timeout=12.0)
        assert "OK_LC 2" in out
