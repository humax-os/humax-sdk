"""Regression tests for Anthropic adapter core calls, streams, and wrapper paths."""
from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
from types import SimpleNamespace
from typing import Any

import pytest

import humax_overrides.anthropic as ant
from humax_overrides import ENV_FLAG, CallReceipts, Routing, resolve

ON = {ENV_FLAG: "true"}
OFF: dict[str, str] = {}
HAIKU = "claude-haiku-4-5"
SONNET = "claude-sonnet-4-6"
PARAMS: dict[str, Any] = {
    "model": SONNET,
    "max_tokens": 32,
    "messages": [{"role": "user", "content": "hi"}],
}
TOOL: dict[str, Any] = {
    "name": "lookup_item",
    "description": "Reads one item.",
    "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}},
}


def _make_tracer_provider() -> tuple[Any, Any]:
    otel_sdk = pytest.importorskip("opentelemetry.sdk.trace")
    export = pytest.importorskip("opentelemetry.sdk.trace.export")
    mem = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    exporter = mem.InMemorySpanExporter()
    tp = otel_sdk.TracerProvider()
    tp.add_span_processor(export.SimpleSpanProcessor(exporter))
    return tp, exporter


def _message_dict(model: str = SONNET, text: str = "hello", msg_id: str = "msg_a") -> dict[str, Any]:
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 11, "output_tokens": 5},
    }


def _sse_bytes(model: str = SONNET, text: str = "hello") -> bytes:
    events = [
        ("message_start", {
            "type": "message_start",
            "message": {
                "id": "msg_s",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 9, "output_tokens": 0},
            },
        }),
        ("content_block_start", {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        }),
        ("content_block_delta", {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        }),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 4},
        }),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(ev)}\n\n" for name, ev in events).encode("utf-8")


def _batch_dict(count: int = 1, batch_id: str = "msgbatch_a") -> dict[str, Any]:
    return {
        "id": batch_id,
        "type": "message_batch",
        "processing_status": "ended",
        "request_counts": {
            "processing": 0,
            "succeeded": count,
            "errored": 0,
            "canceled": 0,
            "expired": 0,
        },
        "ended_at": None,
        "created_at": "2026-01-01T00:00:00Z",
        "expires_at": "2026-01-02T00:00:00Z",
        "archived_at": None,
        "cancel_initiated_at": None,
        "results_url": f"/v1/messages/batches/{batch_id}/results",
    }


def _make_sdk_client(handler: Any, *, is_async: bool) -> Any:
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx2")
    if is_async:
        return anthropic.AsyncAnthropic(
            api_key="test-key",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
    return anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _chat_spans(exporter: Any) -> list[Any]:
    return [s for s in exporter.get_finished_spans() if s.attributes.get("gen_ai.operation.name") == "chat"]


# ── A6: _Call.finish() guards usage/receipt recording and always ends span ─


def test_a6_call_finish_empty_model_inside_run_ends_span() -> None:
    tp, exporter = _make_tracer_provider()
    expected = _message_dict()
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: expected))
    wrapped = ant.wrap(client, tracer_provider=tp)

    with ant.run({"q": "hi"}, tracer_provider=tp) as req:
        out = wrapped.messages.create(model="", max_tokens=10, messages=[{"role": "user", "content": "hi"}])

    assert out is expected
    assert req.aq()["calls"] == []
    spans = _chat_spans(exporter)
    assert len(spans) == 1
    assert spans[0].attributes["gen_ai.response.id"] == "msg_a"


def test_a6_call_finish_failing_usage_set_attribute_and_record_fn_ends_span() -> None:
    tp, exporter = _make_tracer_provider()
    cfg = ant._config(tracer_provider=tp)

    class BrokenUsageMessage:
        id = "msg_u"
        model = SONNET

        @property
        def usage(self) -> Any:
            raise RuntimeError("usage getter failed")

    # Broken usage property on message.
    call = ant._Call(cfg, dict(PARAMS))
    with ant.run({}, tracer_provider=tp):
        call._run = ant._RUN.get()
        call.finish(BrokenUsageMessage())
    assert len(_chat_spans(exporter)) == 1

    # Failing span.set_attribute during record_settings.
    exporter.clear()
    with ant.run({}, tracer_provider=tp):
        call2 = ant._Call(cfg, dict(PARAMS))
        orig_span = call2.span
        assert orig_span is not None
        orig_set_attr = orig_span.set_attribute

        def bad_set_attr(key: str, value: Any) -> None:
            if key.startswith("aq.call."):
                raise RuntimeError("set_attribute failed")
            orig_set_attr(key, value)

        orig_span.set_attribute = bad_set_attr  # type: ignore[method-assign]
        call2.finish(_message_dict())
    assert len(_chat_spans(exporter)) == 1

    # Failing record_fn on routed call.
    exporter.clear()

    def bad_record(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("record_fn failed")

    call3 = ant._Call(cfg, dict(PARAMS), record_fn=bad_record)
    call3.finish(_message_dict())
    assert len(_chat_spans(exporter)) == 1


# ── A7: _Accumulator.add type guards and stream/tap exception isolation ────


@pytest.mark.parametrize("bad_usage", [[1, 2], "bad", 42, True])
def test_a7_accumulator_ignores_non_mapping_usage(bad_usage: Any) -> None:
    acc = ant._Accumulator()
    acc.add({"type": "message_start", "message": {"id": "m1", "model": SONNET, "usage": bad_usage}})
    result = acc.result()
    assert result["id"] == "m1"
    assert result["usage"] == {}


def test_a7_accumulator_handles_non_str_json_in_block() -> None:
    acc = ant._Accumulator()
    acc.add({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "_json": 123}})
    acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"k":1}'}})
    res = acc.result()
    assert res["content"][0]["input"] == {"k": 1}

    acc2 = ant._Accumulator()
    acc2.add({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "_json": 123}})
    res2 = acc2.result()
    assert "_json" not in res2["content"][0]


def test_a7_streams_and_response_tap_catch_accumulator_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    tp, exporter = _make_tracer_provider()
    cfg = ant._config(tracer_provider=tp)

    def boom(self: Any, event: Any) -> None:
        raise RuntimeError("acc boom")

    monkeypatch.setattr(ant._Accumulator, "add", boom)
    events = [
        {"type": "message_start", "message": {"id": "m1", "model": SONNET, "usage": {}}},
        {"type": "message_stop"},
    ]

    # _Stream via __iter__
    s_iter = ant._Stream(iter(events), ant._Call(cfg, {**PARAMS, "stream": True}))
    assert list(s_iter) == events
    assert len(_chat_spans(exporter)) == 1

    # _Stream via __next__
    exporter.clear()
    s_next = ant._Stream(iter(events), ant._Call(cfg, {**PARAMS, "stream": True}))
    assert next(s_next) == events[0]
    assert next(s_next) == events[1]
    with pytest.raises(StopIteration):
        next(s_next)
    assert len(_chat_spans(exporter)) == 1

    # _AsyncStream via __aiter__ and __anext__
    async def run_async_streams() -> None:
        async def agen() -> Any:
            for ev in events:
                yield ev

        as_iter = ant._AsyncStream(agen(), ant._Call(cfg, {**PARAMS, "stream": True}))
        assert [ev async for ev in as_iter] == events

        as_next = ant._AsyncStream(agen(), ant._Call(cfg, {**PARAMS, "stream": True}))
        assert await anext(as_next) == events[0]
        assert await anext(as_next) == events[1]
        with pytest.raises(StopAsyncIteration):
            await anext(as_next)

    exporter.clear()
    asyncio.run(run_async_streams())
    assert len(_chat_spans(exporter)) == 2

    # _ResponseTap via iter_bytes and aiter_bytes
    payload = _sse_bytes()
    http_sync = SimpleNamespace(iter_bytes=lambda: iter([payload]))
    resp_sync = SimpleNamespace(headers={"content-type": "text/event-stream"}, http_response=http_sync)
    tap_sync = ant._ResponseTap(resp_sync, {"stream": True})
    assert b"".join(http_sync.iter_bytes()) == payload
    assert tap_sync.exc is None

    async def achunks() -> Any:
        yield payload

    http_async = SimpleNamespace(aiter_bytes=lambda: achunks())
    resp_async = SimpleNamespace(headers={"content-type": "text/event-stream"}, http_response=http_async)
    tap_async = ant._ResponseTap(resp_async, {"stream": True})

    async def read_async() -> bytes:
        return b"".join([c async for c in http_async.aiter_bytes()])

    assert asyncio.run(read_async()) == payload
    assert tap_async.exc is None


# ── A8: _StreamManager & _StreamingResponseManager lifecycle hardening ─────


@pytest.mark.parametrize("is_async", [False, True])
def test_a8_stream_manager_inner_exit_error_sets_error_status(is_async: bool) -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    cfg = ant._config(tracer_provider=tp)
    call = ant._Call(cfg, dict(PARAMS))

    class FailingExit:
        def __enter__(self) -> Any:
            return SimpleNamespace(_current_snapshot_or_none=lambda: _message_dict())

        def __exit__(self, *args: Any) -> None:
            raise RuntimeError("exit broke")

        async def __aenter__(self) -> Any:
            return SimpleNamespace(_current_snapshot_or_none=lambda: _message_dict())

        async def __aexit__(self, *args: Any) -> None:
            raise RuntimeError("exit broke")

    mgr = ant._StreamManager(FailingExit(), call)

    async def arun() -> None:
        async with mgr:
            pass

    with pytest.raises(RuntimeError, match="exit broke"):
        if is_async:
            asyncio.run(arun())
        else:
            with mgr:
                pass

    [span] = _chat_spans(exporter)
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "RuntimeError"


@pytest.mark.parametrize("is_async", [False, True])
def test_a8_snapshot_or_none_failure_preserves_caller_exc_and_ends_span(is_async: bool) -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    cfg = ant._config(tracer_provider=tp)
    call = ant._Call(cfg, dict(PARAMS))

    def bad_snap() -> Any:
        raise RuntimeError("snapshot broke")

    class Inner:
        def __enter__(self) -> Any:
            return SimpleNamespace(_current_snapshot_or_none=bad_snap)

        def __exit__(self, *args: Any) -> None:
            return None

        async def __aenter__(self) -> Any:
            return SimpleNamespace(_current_snapshot_or_none=bad_snap)

        async def __aexit__(self, *args: Any) -> None:
            return None

    mgr = ant._StreamManager(Inner(), call)

    async def arun() -> None:
        async with mgr:
            raise ValueError("caller boom")

    with pytest.raises(ValueError, match="caller boom"):
        if is_async:
            asyncio.run(arun())
        else:
            with mgr:
                raise ValueError("caller boom")

    [span] = _chat_spans(exporter)
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "ValueError"


@pytest.mark.parametrize("is_async", [False, True])
def test_a8_streaming_response_tap_finish_and_init_failures(
    is_async: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    cfg = ant._config(tracer_provider=tp)

    class Inner:
        def __init__(self) -> None:
            self.exited = False
            self.exit_args: tuple[Any, ...] = ()

        def __enter__(self) -> Any:
            return SimpleNamespace(headers={})

        def __exit__(self, *args: Any) -> None:
            self.exited = True
            self.exit_args = args

        async def __aenter__(self) -> Any:
            return SimpleNamespace(headers={})

        async def __aexit__(self, *args: Any) -> None:
            self.exited = True
            self.exit_args = args

    # tap.finish() raising in finally must not replace caller exception or leave span unended.
    monkeypatch.setattr(ant._ResponseTap, "finish", lambda self: (_ for _ in ()).throw(RuntimeError("tap finish broke")))
    inner1 = Inner()
    mgr1 = ant._StreamingResponseManager(inner1, ant._Call(cfg, dict(PARAMS)))

    async def arun1() -> None:
        async with mgr1:
            raise ValueError("caller error")

    with pytest.raises(ValueError, match="caller error"):
        if is_async:
            asyncio.run(arun1())
        else:
            with mgr1:
                raise ValueError("caller error")

    [span1] = _chat_spans(exporter)
    assert span1.status.status_code is StatusCode.ERROR
    assert span1.status.description == "ValueError"

    # _ResponseTap(...) raising in __enter__/__aenter__ must still exit inner and fail span.
    exporter.clear()

    def bad_tap(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("tap init broke")

    monkeypatch.setattr(ant, "_ResponseTap", bad_tap)
    inner2 = Inner()
    mgr2 = ant._StreamingResponseManager(inner2, ant._Call(cfg, dict(PARAMS)))

    async def arun2() -> None:
        async with mgr2:
            pass

    with pytest.raises(RuntimeError, match="tap init broke"):
        if is_async:
            asyncio.run(arun2())
        else:
            with mgr2:
                pass

    assert inner2.exited is True
    assert isinstance(inner2.exit_args[1], RuntimeError)
    [span2] = _chat_spans(exporter)
    assert span2.status.status_code is StatusCode.ERROR
    assert span2.status.description == "RuntimeError"


# ── A9: _AsyncStream.aclose() ──────────────────────────────────────────────


def test_a9_async_stream_aclose_and_aclosing_end_span_and_record_receipt() -> None:
    tp, exporter = _make_tracer_provider()
    cfg = ant._config(tracer_provider=tp)

    async def scenario() -> None:
        # 1. Explicit await stream.aclose() on async generator (has aclose, no close).
        closed_gen = False

        async def agen() -> Any:
            nonlocal closed_gen
            try:
                yield {"type": "message_start", "message": {"id": "m1", "model": SONNET, "usage": {"input_tokens": 7}}}
                yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}
            finally:
                closed_gen = True

        with ant.run({}, tracer_provider=tp) as req1:
            stream1 = ant._AsyncStream(agen(), ant._Call(cfg, {**PARAMS, "stream": True}))
            await anext(stream1)
            await stream1.aclose()
        assert closed_gen is True
        assert len(req1.aq()["calls"]) == 1
        assert req1.aq()["calls"][0]["tokens_in"] == 7

        # 2. contextlib.aclosing(stream) with inner defining both close() and aclose().
        calls: list[str] = []

        class DualClose:
            def __aiter__(self) -> Any:
                return self

            async def __anext__(self) -> Any:
                return {"type": "message_start", "message": {"id": "m2", "model": SONNET, "usage": {"input_tokens": 4}}}

            async def close(self) -> None:
                calls.append("close")

            async def aclose(self) -> None:
                calls.append("aclose")

        with ant.run({}, tracer_provider=tp) as req2:
            stream2 = ant._AsyncStream(DualClose(), ant._Call(cfg, {**PARAMS, "stream": True}))
            async with contextlib.aclosing(stream2):
                async for _ in stream2:
                    break
        assert calls == ["aclose"]
        assert len(req2.aq()["calls"]) == 1
        assert req2.aq()["calls"][0]["tokens_in"] == 4

        # 3. await stream.aclose() when inner only defines async close() (SDK AsyncStream shape).
        close_only: list[str] = []

        class CloseOnly:
            async def close(self) -> None:
                close_only.append("close")

        with ant.run({}, tracer_provider=tp) as req3:
            stream3 = ant._AsyncStream(CloseOnly(), ant._Call(cfg, {**PARAMS, "stream": True}))
            await stream3.aclose()
        assert close_only == ["close"]
        assert len(req3.aq()["calls"]) == 1

    asyncio.run(scenario())
    assert len(_chat_spans(exporter)) == 3


# ── A10: Unwrapped call paths ──────────────────────────────────────────────


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("via", [
    "batches.with_streaming_response",
    "messages.with_streaming_response.batches",
    "with_streaming_response.messages.batches",
    "beta.messages.batches.with_streaming_response",
])
@pytest.mark.parametrize("reader", ["parse", "read"])
def test_a10_batches_with_streaming_response(is_async: bool, via: str, reader: str) -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx2")
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    seen_bodies: list[dict[str, Any]] = []
    fail_next = [False]

    def handler(request: Any) -> Any:
        if request.method == "POST" and request.url.path.endswith("/messages/batches"):
            if fail_next[0]:
                return httpx.Response(500, json={"type": "error", "error": {"type": "api_error", "message": "down"}})
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            return httpx.Response(200, json=_batch_dict(len(body["requests"])))
        if request.url.path.endswith("/messages/batches/msgbatch_a"):
            return httpx.Response(200, json=_batch_dict(1))
        if request.url.path.endswith("/messages/batches/msgbatch_a/results"):
            line = json.dumps({
                "custom_id": "item_a",
                "result": {"type": "succeeded", "message": _message_dict(HAIKU, "done")},
            }) + "\n"
            return httpx.Response(200, content=line.encode("utf-8"), headers={"content-type": "application/binary"})
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    def pick(c: Any) -> Any:
        if via == "batches.with_streaming_response":
            return c.messages.batches.with_streaming_response
        if via == "messages.with_streaming_response.batches":
            return c.messages.with_streaming_response.batches
        if via == "with_streaming_response.messages.batches":
            return c.with_streaming_response.messages.batches
        return c.beta.messages.batches.with_streaming_response

    reqs = [{"custom_id": "item_a", "params": dict(PARAMS)}]
    expected_cls = anthropic.AsyncAPIResponse if is_async else anthropic.APIResponse
    client = ant.wrap(_make_sdk_client(handler, is_async=is_async), allowed_models=[HAIKU], env=ON, tracer_provider=tp)

    async def run_async() -> None:
        with ant.run({"aq_overrides": {"model_id": HAIKU}}, tracer_provider=tp):
            async with pick(client).create(requests=reqs) as resp:
                assert type(resp) is expected_cls
                if reader == "parse":
                    batch = await resp.parse()
                    assert batch.id == "msgbatch_a"
                else:
                    raw = await resp.read()
                    assert json.loads(raw)["id"] == "msgbatch_a"
        async with pick(client).results("msgbatch_a") as res_resp:
            assert type(res_resp) is expected_cls
            items = [item async for item in await res_resp.parse()]
            assert len(items) == 1
        fail_next[0] = True
        with pytest.raises(anthropic.InternalServerError):
            async with pick(client).create(requests=reqs):
                pass

    def run_sync() -> None:
        with ant.run({"aq_overrides": {"model_id": HAIKU}}, tracer_provider=tp):
            with pick(client).create(requests=reqs) as resp:
                assert type(resp) is expected_cls
                if reader == "parse":
                    batch = resp.parse()
                    assert batch.id == "msgbatch_a"
                else:
                    raw = resp.read()
                    assert json.loads(raw)["id"] == "msgbatch_a"
        with pick(client).results("msgbatch_a") as res_resp:
            assert type(res_resp) is expected_cls
            items = list(res_resp.parse())
            assert len(items) == 1
        fail_next[0] = True
        with pytest.raises(anthropic.InternalServerError):
            with pick(client).create(requests=reqs):
                pass

    if is_async:
        asyncio.run(run_async())
    else:
        run_sync()

    assert seen_bodies[0]["requests"][0]["params"]["model"] == HAIKU
    spans = exporter.get_finished_spans()
    req_spans = [s for s in spans if s.name == "batch_request item_a"]
    res_spans = [s for s in spans if s.attributes.get("aq.batch.result") == "succeeded"]
    err_spans = [s for s in spans if s.name == "anthropic.batch.create"]
    assert len(req_spans) == 1
    assert len(res_spans) == 1
    assert res_spans[0].context.trace_id == req_spans[0].context.trace_id
    assert res_spans[0].parent is not None
    assert res_spans[0].parent.span_id == req_spans[0].context.span_id
    assert len(err_spans) == 1
    assert err_spans[0].status.status_code is StatusCode.ERROR


@pytest.mark.parametrize("mode", ["cheap_first", "stepdown"])
def test_a10_routed_proxy_messages_batches_preserves_wrap_config(mode: str) -> None:
    httpx = pytest.importorskip("httpx2")
    tp_priv, exp_priv = _make_tracer_provider()

    def handler(request: Any) -> Any:
        if request.method == "POST" and request.url.path.endswith("/messages/batches"):
            return httpx.Response(200, json=_batch_dict(1))
        if request.url.path.endswith("/messages/batches/msgbatch_a"):
            return httpx.Response(200, json=_batch_dict(1))
        line = json.dumps({
            "custom_id": "item_a",
            "result": {"type": "succeeded", "message": _message_dict(SONNET, "SECRET_OUT")},
        }) + "\n"
        return httpx.Response(200, content=line.encode("utf-8"), headers={"content-type": "application/binary"})

    def redact(text: str) -> str:
        return text.replace("SECRET_IN", "[MASKED_IN]").replace("SECRET_OUT", "[MASKED_OUT]")

    wrapped = ant.wrap(
        _make_sdk_client(handler, is_async=False),
        agent_name="priv-agent",
        redact=redact,
        tracer_provider=tp_priv,
    )
    reqs = [{"custom_id": "item_a", "params": {
        "model": SONNET, "max_tokens": 10, "messages": [{"role": "user", "content": "SECRET_IN"}],
    }}]

    def exercise(proxy: Any) -> str:
        proxy.messages.batches.create(requests=reqs)
        proxy.messages.with_raw_response.batches.create(requests=reqs)
        with proxy.messages.with_streaming_response.batches.create(requests=reqs) as resp:
            resp.parse()
        list(proxy.messages.batches.results("msgbatch_a"))
        return "ok"

    receipts = CallReceipts()
    if mode == "cheap_first":
        routing = Routing(HAIKU, SONNET, accept_kind="ok", threshold=0.5)
        res = resolve({}, system_prompt="p", model_id=SONNET, allowed_models=[HAIKU, SONNET],
                      env=OFF, routing=routing, accept_checks=["ok"])
        ant.cheap_first(res, receipts, lambda c, _: exercise(c), "q", {"ok": lambda _: 1.0}, client=wrapped)
    else:
        routing = Routing(HAIKU, SONNET, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
        res = resolve({}, system_prompt="p", model_id=SONNET, allowed_models=[HAIKU, SONNET],
                      env=OFF, routing=routing, routing_modes=["strong_first_stepdown"])
        exercise(ant.stepdown_client(res, receipts, client=wrapped))

    spans = exp_priv.get_finished_spans()
    req_spans = [s for s in spans if s.name == "batch_request item_a"]
    res_spans = [s for s in spans if s.attributes.get("aq.batch.result") == "succeeded"]
    assert len(req_spans) == 3
    assert len(res_spans) == 1
    for sp in req_spans:
        assert sp.attributes["gen_ai.agent.name"] == "priv-agent"
        assert "SECRET_IN" not in sp.attributes["gen_ai.input.messages"]
        assert "[MASKED_IN]" in sp.attributes["gen_ai.input.messages"]
    assert "SECRET_OUT" not in res_spans[0].attributes["gen_ai.output.messages"]
    assert "[MASKED_OUT]" in res_spans[0].attributes["gen_ai.output.messages"]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("mode", ["cheap_first", "stepdown"])
def test_a10_routed_proxy_client_level_raw_and_streaming_response(is_async: bool, mode: str) -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx2")
    tp, exporter = _make_tracer_provider()
    seen_models: list[str] = []

    def handler(request: Any) -> Any:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        if body.get("stream"):
            return httpx.Response(200, content=_sse_bytes(body["model"]), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=_message_dict(body["model"]))

    raw_sdk = ant.wrap(_make_sdk_client(handler, is_async=is_async), tracer_provider=tp)
    expected_cls = anthropic.AsyncAPIResponse if is_async else anthropic.APIResponse
    receipts = CallReceipts()

    async def acall_all(proxy: Any) -> str:
        r1 = await proxy.with_raw_response.messages.create(**PARAMS)
        assert type(r1) is expected_cls
        await r1.parse()
        r2 = await proxy.with_raw_response.beta.messages.create(**PARAMS)
        assert type(r2) is expected_cls
        await r2.parse()
        r3 = await proxy.beta.with_raw_response.messages.create(**PARAMS)
        assert type(r3) is expected_cls
        await r3.parse()
        async with proxy.with_streaming_response.messages.create(**PARAMS) as r4:
            assert type(r4) is expected_cls
            await r4.parse()
        return "ok"

    def scall_all(proxy: Any) -> str:
        r1 = proxy.with_raw_response.messages.create(**PARAMS)
        assert type(r1) is expected_cls
        r1.parse()
        r2 = proxy.with_raw_response.beta.messages.create(**PARAMS)
        assert type(r2) is expected_cls
        r2.parse()
        r3 = proxy.beta.with_raw_response.messages.create(**PARAMS)
        assert type(r3) is expected_cls
        r3.parse()
        with proxy.with_streaming_response.messages.create(**PARAMS) as r4:
            assert type(r4) is expected_cls
            r4.parse()
        return "ok"

    if mode == "cheap_first":
        routing = Routing(HAIKU, SONNET, accept_kind="ok", threshold=0.5)
        res = resolve({}, system_prompt="p", model_id=SONNET, allowed_models=[HAIKU, SONNET],
                      env=OFF, routing=routing, accept_checks=["ok"])
        if is_async:
            asyncio.run(ant.cheap_first(res, receipts, lambda c, _: acall_all(c), "q", {"ok": lambda _: 1.0}, client=raw_sdk))
        else:
            ant.cheap_first(res, receipts, lambda c, _: scall_all(c), "q", {"ok": lambda _: 1.0}, client=raw_sdk)
        assert seen_models == [HAIKU, HAIKU, HAIKU, HAIKU]
    else:
        routing = Routing(HAIKU, SONNET, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
        res = resolve({}, system_prompt="p", model_id=SONNET, allowed_models=[HAIKU, SONNET],
                      env=OFF, routing=routing, routing_modes=["strong_first_stepdown"])
        proxy = ant.stepdown_client(res, receipts, client=raw_sdk)
        if is_async:
            asyncio.run(acall_all(proxy))
        else:
            scall_all(proxy)
        assert seen_models == [SONNET, HAIKU, HAIKU, HAIKU]

    assert len(receipts.receipts()) == 4
    assert len(_chat_spans(exporter)) == 4


def test_a10_readonly_client_beta_and_raw_response_messages_traced() -> None:
    httpx = pytest.importorskip("httpx2")
    tp, exporter = _make_tracer_provider()
    seen_models: list[str] = []

    def handler(request: Any) -> Any:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return httpx.Response(200, json=_message_dict(body["model"]))

    sdk = _make_sdk_client(handler, is_async=False)

    class ReadOnlyBeta:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        @property
        def messages(self) -> Any:
            return self._inner.messages

        @property
        def with_raw_response(self) -> Any:
            return self._inner.with_raw_response

    class ReadOnlyClient:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self._beta = ReadOnlyBeta(inner.beta)

        @property
        def messages(self) -> Any:
            return self._inner.messages

        @property
        def beta(self) -> Any:
            return self._beta

        @property
        def with_raw_response(self) -> Any:
            return self._inner.with_raw_response

        @property
        def with_streaming_response(self) -> Any:
            return self._inner.with_streaming_response

    wrapped = ant.wrap(ReadOnlyClient(sdk), allowed_models=[HAIKU], env=ON, tracer_provider=tp)
    assert isinstance(wrapped, ant._Client)

    with ant.run({"aq_overrides": {"model_id": HAIKU}}, tracer_provider=tp) as req:
        wrapped.beta.messages.create(**PARAMS)
        wrapped.with_raw_response.messages.create(**PARAMS).parse()
        wrapped.beta.with_raw_response.messages.create(**PARAMS).parse()
        wrapped.with_raw_response.beta.messages.create(**PARAMS).parse()
        with wrapped.with_streaming_response.messages.create(**PARAMS) as resp:
            resp.parse()

    assert seen_models == [HAIKU] * 5
    assert len(req.aq()["calls"]) == 5
    assert len(_chat_spans(exporter)) == 5


# ── A15: Redaction return types and failing str(error) ─────────────────────


def test_a15_tool_call_non_sized_redact_and_failing_str_error_end_span() -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()

    # Non-sized redact return on error and result.
    with ant.tool_call("run_tool", {"x": "1"}, redact=lambda _: 123, tracer_provider=tp) as tool:  # type: ignore[arg-type,return-value]
        tool.result("ok", error="bad")
    [sp1] = exporter.get_finished_spans()
    assert sp1.status.status_code is StatusCode.ERROR
    assert not sp1.status.description
    assert sp1.attributes["aq.redaction.failed"] is True
    assert "gen_ai.tool.call.result" not in sp1.attributes

    # bytes redact return must not emit bytes attribute.
    exporter.clear()
    with ant.tool_call("run_tool", {"x": "1"}, redact=lambda s: s.encode("utf-8"), tracer_provider=tp) as tool:  # type: ignore[arg-type,return-value]
        tool.result("ok", error="bad")
    [sp2] = exporter.get_finished_spans()
    assert sp2.status.status_code is StatusCode.ERROR
    assert sp2.attributes["aq.redaction.failed"] is True
    assert all(not isinstance(v, (bytes, bytearray)) for v in (sp2.attributes or {}).values())

    # Failing str(error) must still end the span with ERROR status.
    class BrokenError:
        def __str__(self) -> str:
            raise RuntimeError("str failed")

    exporter.clear()
    with ant.tool_call("run_tool", {"x": "1"}, tracer_provider=tp) as tool:
        tool.result("ok", error=BrokenError())  # type: ignore[arg-type]
    [sp3] = exporter.get_finished_spans()
    assert sp3.status.status_code is StatusCode.ERROR
    assert not sp3.status.description


def test_a15_tool_definitions_bytes_redact_does_not_emit_bytes() -> None:
    tp, exporter = _make_tracer_provider()
    assert ant._tool_definitions([TOOL], lambda s: s.encode("utf-8")) is None  # type: ignore[arg-type,return-value]

    def redact_tools_as_bytes(text: str) -> Any:
        return text.encode("utf-8") if "lookup_item" in text else text

    client = ant.wrap(
        SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: _message_dict())),
        redact=redact_tools_as_bytes,
        tracer_provider=tp,
    )
    client.messages.create(**PARAMS, tools=[TOOL])
    [span] = _chat_spans(exporter)
    assert "gen_ai.tool.definitions" not in span.attributes
    assert json.loads(span.attributes["aq.content.not_recorded"]) == {"tools": 1}


@pytest.mark.parametrize("bad_return", [123, b"secret-bytes", ["list"]])
def test_a15_record_exception_rejects_non_str_redact_return(bad_return: Any) -> None:
    tp, exporter = _make_tracer_provider()

    with pytest.raises(RuntimeError, match="boom"):
        with ant.run({}, tracer_provider=tp, redact=lambda _: bad_return):
            raise RuntimeError("boom")

    [span] = exporter.get_finished_spans()
    assert span.attributes["aq.redaction.failed"] is True
    ev_attrs = dict(span.events[0].attributes or {})
    assert "exception.message" not in ev_attrs
    assert "exception.stacktrace" not in ev_attrs

    # Partial invalid: message is str, stacktrace is non-str -> neither emitted, flagged.
    exporter.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with ant.run({}, tracer_provider=tp, redact=lambda s: bad_return if "Traceback" in s else "safe"):
            raise RuntimeError("boom")

    [span2] = exporter.get_finished_spans()
    assert span2.attributes["aq.redaction.failed"] is True
    ev_attrs2 = dict(span2.events[0].attributes or {})
    assert "exception.message" not in ev_attrs2
    assert "exception.stacktrace" not in ev_attrs2


# ── A17a: _ResponseTap intercepts iter_raw and aiter_raw ───────────────────


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_a17a_response_tap_intercepts_iter_raw_and_aiter_raw(is_async: bool, stream: bool) -> None:
    httpx = pytest.importorskip("httpx2")
    tp, exporter = _make_tracer_provider()
    payload = _sse_bytes(SONNET, "raw-ok") if stream else json.dumps(_message_dict(SONNET, "raw-ok")).encode("utf-8")
    ct = "text/event-stream" if stream else "application/json"

    def handler(request: Any) -> Any:
        if is_async:
            class AsyncBytes(httpx.AsyncByteStream):
                async def __aiter__(self) -> Any:
                    yield payload[:13]
                    yield payload[13:]
            return httpx.Response(200, stream=AsyncBytes(), headers={"content-type": ct})

        class SyncBytes(httpx.SyncByteStream):
            def __iter__(self) -> Any:
                yield payload[:13]
                yield payload[13:]
        return httpx.Response(200, stream=SyncBytes(), headers={"content-type": ct})

    client = ant.wrap(_make_sdk_client(handler, is_async=is_async), tracer_provider=tp)
    params = {**PARAMS, "stream": True} if stream else dict(PARAMS)

    async def arun() -> bytes:
        async with client.messages.with_streaming_response.create(**params) as resp:
            return b"".join([c async for c in resp.http_response.aiter_raw()])

    def srun() -> bytes:
        with client.messages.with_streaming_response.create(**params) as resp:
            return b"".join(resp.http_response.iter_raw())

    got = asyncio.run(arun()) if is_async else srun()
    assert got == payload
    [span] = _chat_spans(exporter)
    assert span.attributes["gen_ai.response.model"] == SONNET
    assert span.attributes["gen_ai.usage.input_tokens"] == (9 if stream else 11)
    assert span.attributes["gen_ai.usage.output_tokens"] == (4 if stream else 5)
    assert "raw-ok" in span.attributes["gen_ai.output.messages"]


@pytest.mark.parametrize("is_async", [False, True])
def test_a17a_response_tap_iter_raw_gzip_and_error(is_async: bool) -> None:
    httpx = pytest.importorskip("httpx2")
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    plain = json.dumps(_message_dict(SONNET, "zipped")).encode("utf-8")
    compressed = gzip.compress(plain)

    def make_gz_handler() -> Any:
        def handler(request: Any) -> Any:
            if is_async:
                class AsyncBytes(httpx.AsyncByteStream):
                    async def __aiter__(self) -> Any:
                        yield compressed
                return httpx.Response(
                    200, stream=AsyncBytes(),
                    headers={"content-type": "application/json", "content-encoding": "gzip"},
                )

            class SyncBytes(httpx.SyncByteStream):
                def __iter__(self) -> Any:
                    yield compressed
            return httpx.Response(
                200, stream=SyncBytes(),
                headers={"content-type": "application/json", "content-encoding": "gzip"},
            )
        return handler

    # iter_bytes on unbuffered gzip must still decode properly without iter_raw polluting _bytes_seen.
    client = ant.wrap(_make_sdk_client(make_gz_handler(), is_async=is_async), tracer_provider=tp)
    if is_async:
        async def read_decoded() -> bytes:
            async with client.messages.with_streaming_response.create(**PARAMS) as resp:
                return b"".join([c async for c in resp.iter_bytes()])
        assert asyncio.run(read_decoded()) == plain
    else:
        with client.messages.with_streaming_response.create(**PARAMS) as resp:
            assert b"".join(resp.iter_bytes()) == plain
    [span] = _chat_spans(exporter)
    assert "zipped" in span.attributes["gen_ai.output.messages"]

    # Direct iter_raw on gzip returns compressed bytes unchanged without failing or polluting output.
    exporter.clear()
    client_raw = ant.wrap(_make_sdk_client(make_gz_handler(), is_async=is_async), tracer_provider=tp)
    if is_async:
        async def read_raw() -> bytes:
            async with client_raw.messages.with_streaming_response.create(**PARAMS) as resp:
                return b"".join([c async for c in resp.http_response.aiter_raw()])
        assert asyncio.run(read_raw()) == compressed
    else:
        with client_raw.messages.with_streaming_response.create(**PARAMS) as resp:
            assert b"".join(resp.http_response.iter_raw()) == compressed
    [span_gz] = _chat_spans(exporter)
    assert "gen_ai.output.messages" not in span_gz.attributes

    # Error inside direct iter_raw marks span ERROR.
    exporter.clear()

    def err_handler(request: Any) -> Any:
        if is_async:
            class FailingAsync(httpx.AsyncByteStream):
                async def __aiter__(self) -> Any:
                    yield b"{"
                    raise ConnectionError("raw cut")
            return httpx.Response(200, stream=FailingAsync(), headers={"content-type": "application/json"})

        class FailingSync(httpx.SyncByteStream):
            def __iter__(self) -> Any:
                yield b"{"
                raise ConnectionError("raw cut")
        return httpx.Response(200, stream=FailingSync(), headers={"content-type": "application/json"})

    client_err = ant.wrap(_make_sdk_client(err_handler, is_async=is_async), tracer_provider=tp)
    anthropic = pytest.importorskip("anthropic")
    if is_async:
        async def read_err() -> None:
            async with client_err.messages.with_streaming_response.create(**PARAMS) as resp:
                with pytest.raises((ConnectionError, anthropic.APIConnectionError)):
                    async for _ in resp.http_response.aiter_raw():
                        pass
        asyncio.run(read_err())
    else:
        with client_err.messages.with_streaming_response.create(**PARAMS) as resp:
            with pytest.raises((ConnectionError, anthropic.APIConnectionError)):
                for _ in resp.http_response.iter_raw():
                    pass
    [span_err] = _chat_spans(exporter)
    assert span_err.status.status_code is StatusCode.ERROR


# ── A17b: _Accumulator.add resets on second message_start ──────────────────


def test_a17b_accumulator_resets_state_on_second_message_start() -> None:
    acc = ant._Accumulator()
    acc.add({"type": "message_start", "message": {"id": "m1", "model": SONNET, "usage": {"input_tokens": 5}}})
    acc.add({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "first"}})
    acc.add({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": "stale"}})
    acc.add({"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 8}})

    acc.add({"type": "message_start", "message": {"id": "m2", "model": HAIKU, "usage": {"input_tokens": 2}}})
    acc.add({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "second"}})

    result = acc.result()
    assert result["id"] == "m2"
    assert result["model"] == HAIKU
    assert result["usage"] == {"input_tokens": 2}
    assert result["content"] == [{"type": "text", "text": "second"}]
    assert "stop_reason" not in result


# ── A17d: _Messages._send guards AttributeError after starting span ────────


def test_a17d_messages_send_missing_raw_or_method_ends_span_with_error() -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()

    # Missing with_raw_response on inner messages.
    wrapped = ant.wrap(SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: _message_dict())), tracer_provider=tp)
    with pytest.raises(AttributeError):
        wrapped.messages.with_raw_response.create(**PARAMS)
    [span1] = _chat_spans(exporter)
    assert span1.status.status_code is StatusCode.ERROR
    assert span1.status.description == "AttributeError"

    # Missing parse on inner messages.
    exporter.clear()
    with pytest.raises(AttributeError):
        wrapped.messages.parse(**PARAMS)
    [span2] = _chat_spans(exporter)
    assert span2.status.status_code is StatusCode.ERROR
    assert span2.status.description == "AttributeError"
