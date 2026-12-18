"""Regression tests for Anthropic SSE bounds, feeder state machine, and batch helpers."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

import humax_overrides.anthropic as ant
from humax_overrides import ENV_FLAG

ON = {ENV_FLAG: "true"}
HAIKU = "claude-haiku-4-5"
SONNET = "claude-sonnet-4-6"
PARAMS: dict[str, Any] = {
    "model": SONNET,
    "max_tokens": 32,
    "messages": [{"role": "user", "content": "hi"}],
}
BATCH_REQ: list[dict[str, Any]] = [
    {"custom_id": "req-1", "params": {"model": SONNET, "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]}},
]
MSG_START = {
    "type": "message_start",
    "message": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": SONNET,
        "content": [],
        "usage": {"input_tokens": 10, "output_tokens": 0},
    },
}
MSG_DELTA = {
    "type": "message_delta",
    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
    "usage": {"output_tokens": 5},
}


def _make_tracer_provider(sampler: Any = None) -> tuple[Any, Any]:
    otel_sdk = pytest.importorskip("opentelemetry.sdk.trace")
    export = pytest.importorskip("opentelemetry.sdk.trace.export")
    mem = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    exporter = mem.InMemorySpanExporter()
    kwargs = {"sampler": sampler} if sampler is not None else {}
    tp = otel_sdk.TracerProvider(**kwargs)
    tp.add_span_processor(export.SimpleSpanProcessor(exporter))
    return tp, exporter


def _batch_client(create_fn: Any, *, streaming_create_fn: Any = None, raw_create_fn: Any = None) -> Any:
    batches = SimpleNamespace(create=create_fn)
    if raw_create_fn is not None:
        batches.with_raw_response = SimpleNamespace(create=raw_create_fn)
    if streaming_create_fn is not None:
        batches.with_streaming_response = SimpleNamespace(create=streaming_create_fn)
    messages = SimpleNamespace(create=lambda **kw: {}, batches=batches)
    return SimpleNamespace(messages=messages)


# ── A11: _ChosenIds cleared in finally around tracer.start_span ──────────


def test_a11_chosen_ids_cleared_when_sampler_raises() -> None:
    sampling = pytest.importorskip("opentelemetry.sdk.trace.sampling")

    class FlakySampler(sampling.Sampler):
        def __init__(self) -> None:
            self.fail_next = True

        def should_sample(self, *args: Any, **kwargs: Any) -> Any:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("sampler boom")
            return sampling.ALWAYS_ON.should_sample(*args, **kwargs)

        def get_description(self) -> str:
            return "FlakySampler"

    tp, exporter = _make_tracer_provider(sampler=FlakySampler())
    _, expected_span_id = ant._batch_ids("msgbatch_1", "req-1")

    client = ant.wrap(_batch_client(lambda **kw: {"id": "msgbatch_1"}), tracer_provider=tp)
    client.messages.batches.create(requests=BATCH_REQ)

    # Next span on the same thread must not reuse the deterministic batch span_id.
    with ant.model_call(PARAMS, tracer_provider=tp) as call:
        call.response({"id": "m2", "model": SONNET, "content": [], "usage": {}})

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].context.span_id != expected_span_id


def test_a11_chosen_ids_cleared_when_start_span_skips_generate_span_id() -> None:
    class FakeInnerGen:
        def __init__(self) -> None:
            self.n = 100

        def generate_trace_id(self) -> int:
            self.n += 1
            return self.n

        def generate_span_id(self) -> int:
            self.n += 1
            return self.n

    class FakeTracer:
        def __init__(self) -> None:
            self.id_generator = FakeInnerGen()

        def start_span(self, name: str, **kwargs: Any) -> Any:
            # Consume only trace_id, then raise before generate_span_id.
            self.id_generator.generate_trace_id()
            raise RuntimeError("mid-span boom")

    class FakeProvider:
        def get_tracer(self, name: str) -> Any:
            return FakeTracer()

    provider = FakeProvider()
    tracer = ant._tracer(provider)
    client = ant.wrap(_batch_client(lambda **kw: {"id": "msgbatch_1"}), tracer_provider=provider)
    client.messages.batches.create(requests=BATCH_REQ)

    assert getattr(tracer.id_generator.local, "trace_id", None) is None
    assert getattr(tracer.id_generator.local, "span_id", None) is None
    assert tracer.id_generator.generate_span_id() == 101


# ── A12: ModelCall.sse_line event: error and non-object JSON ─────────────


@pytest.mark.parametrize(
    "lines",
    [
        ["event: error", ""],
        ["event: error", "data:", ""],
        ["event: error", "data:   ", ""],
        ["event: error", "data: {not json", ""],
        ["event: error", "data: {not json"],
        ["event: error"],
        ["event: error", "data: [DONE]"],
        ["event: error", "data: 123", ""],
    ],
)
def test_a12_event_error_empty_or_malformed_or_scalar_sets_error_status(lines: list[str]) -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        for line in lines:
            call.sse_line(line)

    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "error"


def test_a12_non_object_json_clears_event_name_so_later_retry_stays_unset() -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.sse_line("event: error")
        call.sse_line("data: 123")
        assert call._sse_event_name is None
        call.sse_line(f"data: {json.dumps(MSG_START)}")
        call.sse_line(f"data: {json.dumps(MSG_DELTA)}")

    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET


def test_a12_non_object_json_after_event_error_does_not_label_next_non_start_event() -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.sse_line("event: error")
        call.sse_line("data: 123")
        call.sse_line('data: {"type": "ping"}')

    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "error"


def test_a12_malformed_error_before_retry_without_blank_line_clears_error_label() -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.sse_line("event: error")
        call.sse_line("data: {broken")
        call.sse_line(f"data: {json.dumps(MSG_START)}")
        call.sse_line(f"data: {json.dumps(MSG_DELTA)}")

    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET


# ── A13: SSE buffer caps, _Accumulator caps, and linear-time parsing ─────


def test_a13_model_call_sse_chunk_and_data_lines_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry.trace import StatusCode

    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 256)
    tp, exporter = _make_tracer_provider()

    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        # Exceed byte line cap (256 * 4 = 1024) without a newline.
        for _ in range(10):
            call.sse_chunk(b"data: " + b"a" * 200)
            assert len(call._sse_buf) <= 256 * 4
        assert call._sse_buf_drop is True
        # Newline resets drop flag; next line is processed normally.
        call.sse_chunk(b"tail\n")
        assert call._sse_buf_drop is False

        # Exceed multi-line data buffer cap (256 chars), then reset on blank line.
        for _ in range(10):
            call.sse_line("data: {part_" + "b" * 50)
            assert sum(len(x) for x in call._sse_data_lines) <= 256
        assert call._sse_data_drop is True
        call.sse_line("")
        assert call._sse_data_drop is False

        for ev in (MSG_START, MSG_DELTA):
            call.sse_line(f"data: {json.dumps(ev)}")
        call.sse_line("")

    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    assert span.attributes["gen_ai.response.id"] == "msg_1"
    assert span.attributes["gen_ai.usage.output_tokens"] == 5


def test_a13_model_call_oversized_error_event_still_marks_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry.trace import StatusCode

    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 64)
    tp, exporter = _make_tracer_provider()
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.sse_line("event: error")
        call.sse_line("data: " + "x" * 200)
        call.sse_line("")

    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "error"


def test_a13_model_call_malformed_data_lines_do_not_parse_quadratically(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 750_000)
    calls: list[int] = []
    orig_loads = json.loads

    def counting_loads(s: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(len(s))
        return orig_loads(s, *args, **kwargs)

    monkeypatch.setattr(ant.json, "loads", counting_loads)
    tp, _ = _make_tracer_provider()
    n = 400
    chunk = "x" * 100
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        for _ in range(n):
            call.sse_line(f"data: {{{chunk}")
        call.sse_line("")

    # Linear: each line parsed once (~101 chars) plus one final join parse (~40,800 chars).
    # Quadratic would parse ~8,000,000 chars total.
    assert sum(calls) < 200_000


def test_a13_response_tap_streaming_buffers_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 256)

    class FakeHttp:
        def iter_bytes(self) -> Any:
            # Oversized single line across chunks
            for _ in range(8):
                yield b"data: " + b"z" * 200
            yield b"\n\n"
            # Oversized multi-line data frame
            for _ in range(10):
                yield b"data: {bad_" + b"y" * 50 + b"\n"
            yield b"\n"
            # Valid frame afterwards
            yield f"data: {json.dumps(MSG_START)}\n\n".encode()
            yield f"data: {json.dumps(MSG_DELTA)}\n\n".encode()

    resp = SimpleNamespace(_is_sse_stream=True, headers={"content-type": "text/event-stream"}, http_response=FakeHttp())
    tap = ant._ResponseTap(resp, {"stream": True})
    for _ in resp.http_response.iter_bytes():
        assert len(tap._buf) <= 256 * 4
        assert sum(len(x) for x in tap._data_lines) <= 256

    result = tap.finish()
    assert result["id"] == "msg_1"
    assert result["usage"]["output_tokens"] == 5


def test_a13_accumulator_caps_text_json_thinking_signature_and_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 100)
    monkeypatch.setattr(ant, "_MAX_CONTENT_BLOCKS", 5)

    acc = ant._Accumulator()
    acc.add({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "t" * 40}})
    for _ in range(20):
        acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "a" * 10}})
        acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "s" * 10}})
    for i in range(1, 10):
        acc.add({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": "x" * 20}})

    res = acc.result()
    assert len(res["content"]) == 5
    recorded = sum(len(b.get(k, "")) for b in res["content"] for k in ("text", "_json") if isinstance(b.get(k), str))
    ignored = sum(len(b.get(k, "")) for b in res["content"] for k in ("thinking", "signature") if isinstance(b.get(k), str))
    assert ignored <= 100
    assert recorded == 80  # 4 kept text blocks * 20 chars, not starved by thinking/signature

    # message_start resets the char budget and block count.
    acc.add(MSG_START)
    acc.add({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "fresh"}})
    assert acc.result()["content"] == [{"type": "text", "text": "fresh"}]


def test_a13_accumulator_caps_input_json_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 30)
    acc = ant._Accumulator()
    acc.add({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t1", "name": "f", "input": {}}})
    for _ in range(10):
        acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "0123456789"}})
    res = acc.result()
    assert len(str(res["content"][0]["input"])) <= 30


# ── A14: _Batches._failed guards _tracer and start_span ──────────────────


@pytest.mark.parametrize("fail_at", ["tracer", "start_span", "end"])
def test_a14_batches_failed_preserves_caller_exception(monkeypatch: pytest.MonkeyPatch, fail_at: str) -> None:
    class BrokenSpan:
        def record_exception(self, exc: BaseException) -> None:
            pass

        def add_event(self, name: str, attributes: Any = None) -> None:
            pass

        def set_status(self, status: Any) -> None:
            pass

        def end(self) -> None:
            if fail_at == "end":
                raise RuntimeError("span end boom")

    class BrokenTracer:
        def start_span(self, *args: Any, **kwargs: Any) -> Any:
            if fail_at == "start_span":
                raise RuntimeError("start_span boom")
            return BrokenSpan()

    if fail_at == "tracer":
        monkeypatch.setattr(ant, "_tracer", lambda provider=None: (_ for _ in ()).throw(RuntimeError("tracer boom")))
    else:
        monkeypatch.setattr(ant, "_tracer", lambda provider=None: BrokenTracer())

    def api_fail(**kw: Any) -> Any:
        raise ValueError("original batch api error")

    client = ant.wrap(_batch_client(api_fail))
    with pytest.raises(ValueError, match="original batch api error"):
        client.messages.batches.create(requests=BATCH_REQ)


def test_a14_async_batches_failed_preserves_caller_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ant, "_tracer", lambda provider=None: (_ for _ in ()).throw(RuntimeError("tracer boom")))

    async def api_fail(**kw: Any) -> Any:
        raise ValueError("async batch api error")

    client = ant.wrap(_batch_client(api_fail))

    async def run_test() -> None:
        with pytest.raises(ValueError, match="async batch api error"):
            await client.messages.batches.create(requests=BATCH_REQ)

    asyncio.run(run_test())


# ── A16: _SseFeeder pre-newline chunks starting with SSE field names ─────


@pytest.mark.parametrize("prefix", ["event: ", "data: ", "id: ", "retry: ", ": "])
def test_a16_split_text_delta_starting_with_sse_field_before_newline(prefix: str) -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    first = json.dumps({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": f"hello {prefix}world"},
    })
    cut = first.index(prefix)
    # Chunk 0 and Chunk 1 have no newline; Chunk 1 begins with an SSE field keyword.
    chunks = [
        f"data: {first[:cut]}".encode(),
        first[cut:cut + len(prefix) + 1].encode(),
        (first[cut + len(prefix) + 1:] + "\n\n").encode(),
    ]
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.event(MSG_START)
        call.event({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        call.feed_sse(chunks)
        call.event(MSG_DELTA)

    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    assert json.loads(span.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == f"hello {prefix}world"


def test_a16_split_text_delta_at_eof_without_newline_mixed_bytes_str() -> None:
    tp, exporter = _make_tracer_provider()
    ev = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "café event: ok"}}
    raw = json.dumps(ev, ensure_ascii=False)
    cut = raw.index("event: ")
    chunks: list[str | bytes] = [f"data: {raw[:cut]}".encode("utf-8"), raw[cut:]]
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.event(MSG_START)
        call.event({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        call.feed_sse(chunks)
        call.event(MSG_DELTA)

    [span] = exporter.get_finished_spans()
    assert json.loads(span.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == "café event: ok"


def test_a16_stripped_line_by_line_multiline_data_and_malformed_data_still_work() -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    # Starts directly with a multi-line data: event (split on "\n", no newlines on items),
    # followed by blank line and a valid event.
    raw = (
        'data: {"type":"message_start",\n'
        'data: "message":{"id":"msg_ml","model":"claude-sonnet-4-6","usage":{"input_tokens":7}}}\n'
        "\n"
        f"data: {json.dumps(MSG_DELTA)}\n"
    )
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.feed_sse(raw.split("\n"))

    # Malformed data: line followed by "" and a valid event (no newlines on items).
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.feed_sse([
            "data: {malformed",
            "",
            f"data: {json.dumps(MSG_START)}",
            f"data: {json.dumps(MSG_DELTA)}",
        ])

    s_ml, s_bad = exporter.get_finished_spans()
    assert s_ml.status.status_code is StatusCode.UNSET
    assert s_ml.attributes["gen_ai.response.id"] == "msg_ml"
    assert s_ml.attributes["gen_ai.usage.output_tokens"] == 5
    assert s_bad.status.status_code is StatusCode.UNSET
    assert s_bad.attributes["gen_ai.response.id"] == "msg_1"
    assert s_bad.attributes["gen_ai.usage.output_tokens"] == 5


def test_a16_deferred_checks_size_cap_before_parsing_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 128)
    parsed_sizes: list[int] = []
    orig_loads = json.loads

    def tracking_loads(s: Any, *args: Any, **kwargs: Any) -> Any:
        parsed_sizes.append(len(s))
        return orig_loads(s, *args, **kwargs)

    monkeypatch.setattr(ant.json, "loads", tracking_loads)
    tp, _ = _make_tracer_provider()
    big = "data: " + '{"k":"' + "a" * 500 + '"}'
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.feed_sse(["data: {incomplete", big])

    assert all(sz <= 128 for sz in parsed_sizes)


def test_a16_deferred_counts_empty_items_toward_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 25)
    tp, _ = _make_tracer_provider()
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        feeder = ant._SseFeeder(call)
        feeder.feed("data: {a")
        feeder.feed("data: b")
        assert feeder._deferred is not None
        for _ in range(15):
            feeder.feed("")
        assert feeder._deferred is None
        assert feeder._in_lines is True


def test_a16_in_lines_confirmed_on_two_consecutive_sse_field_lines() -> None:
    tp, exporter = _make_tracer_provider()
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        feeder = ant._SseFeeder(call)
        feeder.feed("event: message_start")
        feeder.feed(f"data: {json.dumps(MSG_START)}")
        assert feeder._in_lines is True
        feeder.feed("data: {incomplete")
        feeder.feed("event: message_delta")
        assert feeder._deferred is None
        feeder.feed(f"data: {json.dumps(MSG_DELTA)}")
        feeder.flush()
    assert exporter.get_finished_spans()[-1].attributes["gen_ai.response.id"] == "msg_1"


def test_a16_afeed_sse_split_text_delta() -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    first = json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "x event: y"}})
    cut = first.index("event: ")
    chunks = [f"data: {first[:cut]}".encode(), first[cut:cut + 8].encode(), (first[cut + 8:] + "\n\n").encode()]

    async def aiter() -> Any:
        for c in chunks:
            yield c

    async def main() -> None:
        async with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
            call.event(MSG_START)
            call.event({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
            await call.afeed_sse(aiter())
            call.event(MSG_DELTA)

    asyncio.run(main())
    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.UNSET
    assert json.loads(span.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == "x event: y"


def test_a16_empty_item_resets_sse_data_drop_and_pre_dropped_buf_enters_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 256)
    tp, exporter = _make_tracer_provider()

    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.sse_line("data: " + "x" * 300)
        assert call._sse_data_drop is True
        # Empty item must flush "" to clear _sse_data_drop before the next multi-line event.
        call.feed_sse([
            "",
            'data: {"type":"message_start",',
            'data: "message":{"id":"msg_after_drop","model":"claude-sonnet-4-6","usage":{"input_tokens":3}}}',
            "",
        ])
    assert exporter.get_finished_spans()[-1].attributes["gen_ai.response.id"] == "msg_after_drop"

    exporter.clear()
    with ant.model_call({**PARAMS, "stream": True}, tracer_provider=tp) as call:
        call.sse_chunk(b"data: " + b"x" * (256 * 4 + 10))
        assert call._sse_buf_drop is True
        feeder = ant._SseFeeder(call)
        assert feeder._in_chunks is True


# ── A17c: _Batches updates Run.last when overrides apply ─────────────────


def test_a17c_batches_create_and_acreate_update_run_last() -> None:
    tp, _ = _make_tracer_provider()
    sync_client = ant.wrap(
        _batch_client(lambda **kw: {"id": "msgbatch_s"}),
        allowed_models=[HAIKU],
        env=ON,
        tracer_provider=tp,
    )
    with ant.run({"aq_overrides": {"model_id": HAIKU}}, run_id="r-sync", tracer_provider=tp) as req_s:
        sync_client.messages.batches.create(requests=BATCH_REQ)
    aq_s = req_s.aq()
    assert aq_s["overrides_applied"] is True
    assert aq_s["model_id"] == HAIKU

    async def acreate(**kw: Any) -> dict[str, Any]:
        return {"id": "msgbatch_a"}

    async_client = ant.wrap(
        _batch_client(acreate),
        allowed_models=[HAIKU],
        env=ON,
        tracer_provider=tp,
    )

    async def run_async() -> dict[str, Any]:
        with ant.run({"aq_overrides": {"model_id": HAIKU}}, run_id="r-async", tracer_provider=tp) as req_a:
            await async_client.messages.batches.create(requests=BATCH_REQ)
        return req_a.aq()

    aq_a = asyncio.run(run_async())
    assert aq_a["overrides_applied"] is True
    assert aq_a["model_id"] == HAIKU


def test_a17c_batches_create_failed_does_not_mark_overrides_applied() -> None:
    tp, _ = _make_tracer_provider()
    client = ant.wrap(
        _batch_client(lambda **kw: (_ for _ in ()).throw(RuntimeError("boom"))),
        allowed_models=[HAIKU],
        env=ON,
        tracer_provider=tp,
    )
    with ant.run({"aq_overrides": {"model_id": HAIKU}}, tracer_provider=tp) as req:
        with pytest.raises(RuntimeError, match="boom"):
            client.messages.batches.create(requests=BATCH_REQ)
    assert req.aq()["overrides_applied"] is False


def test_a17c_batches_raw_and_streaming_header_update_run_last() -> None:
    tp, exporter = _make_tracer_provider()
    raw_resp = SimpleNamespace(parse=lambda: {"id": "msgbatch_raw"})
    client = ant.wrap(
        _batch_client(lambda **kw: {}, raw_create_fn=lambda **kw: raw_resp),
        allowed_models=[HAIKU],
        env=ON,
        tracer_provider=tp,
    )
    with ant.run({"aq_overrides": {"model_id": HAIKU}}, run_id="r-raw", tracer_provider=tp) as req_raw:
        client.messages.batches.with_raw_response.create(requests=BATCH_REQ)
    assert req_raw.aq()["overrides_applied"] is True
    assert any(s.name == "batch_request req-1" and s.attributes.get("aq.run_id") == "r-raw"
               for s in exporter.get_finished_spans())


# ── Follow-up 1: _materialize_params nested iterators ────────────────────


def test_materialize_params_nested_generators_without_mutating_caller() -> None:
    inner_blocks = [{"type": "text", "text": "tool out"}]
    inner_gen = (b for b in inner_blocks)
    tool_result = {"type": "tool_result", "tool_use_id": "t1", "content": inner_gen}
    content_gen = (b for b in [{"type": "text", "text": "hello"}, tool_result])
    msg = {"role": "user", "content": content_gen}
    orig_messages = [msg]
    orig_params: dict[str, Any] = {"model": SONNET, "max_tokens": 16, "messages": orig_messages}

    seen: list[dict[str, Any]] = []
    tp, exporter = _make_tracer_provider()

    def create(**kw: Any) -> dict[str, Any]:
        seen.append(kw)
        return {"id": "m1", "model": SONNET, "content": [], "usage": {}}

    client = ant.wrap(SimpleNamespace(messages=SimpleNamespace(create=create)), tracer_provider=tp)
    client.messages.create(**orig_params)

    assert len(seen) == 1
    assert seen[0]["messages"] == [{
        "role": "user",
        "content": [
            {"type": "text", "text": "hello"},
            {"type": "tool_result", "tool_use_id": "t1", "content": inner_blocks},
        ],
    }]
    # Caller-owned containers are not mutated.
    assert orig_params["messages"] is orig_messages
    assert orig_messages[0] is msg
    assert msg["content"] is content_gen
    assert tool_result["content"] is inner_gen

    # Span also recorded the text and tool result.
    [span] = exporter.get_finished_spans()
    assert "hello" in span.attributes["gen_ai.input.messages"]
    assert "tool out" in span.attributes["gen_ai.input.messages"]


def test_materialize_params_nested_tool_result_inside_plain_list_and_batches() -> None:
    inner_gen = iter([{"type": "text", "text": "from-batch"}])
    tr = {"type": "tool_result", "tool_use_id": "t1", "content": inner_gen}
    content_list = [tr]
    msg = {"role": "user", "content": content_list}
    msgs_list = [msg]
    req = {"custom_id": "c1", "params": {"model": SONNET, "max_tokens": 16, "messages": msgs_list}}

    sent: list[Any] = []
    tp, _ = _make_tracer_provider()

    def bcreate(*, requests: Any, **kw: Any) -> dict[str, Any]:
        sent.extend(requests)
        return {"id": "msgbatch_1"}

    client = ant.wrap(_batch_client(bcreate), tracer_provider=tp)
    client.messages.batches.create(requests=[req])

    assert sent[0]["params"]["messages"] == [
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "from-batch"}]}]},
    ]
    assert req["params"]["messages"] is msgs_list
    assert msg["content"] is content_list
    assert tr["content"] is inner_gen


def test_materialize_params_preserves_non_iterators_and_omit() -> None:
    class Omit:
        def __bool__(self) -> bool:
            return False

    class ReusableUserObj:
        def __iter__(self) -> Any:
            yield ("a", 1)

    omit = Omit()
    user_obj = ReusableUserObj()
    raw_bytes = b"abc"
    params: dict[str, Any] = {
        "model": SONNET,
        "system": omit,
        "messages": [
            {"role": "user", "content": "plain"},
            {"role": "user", "content": user_obj},
            {"role": "user", "content": raw_bytes},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": omit}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": user_obj}]},
        ],
    }
    out, changed = ant._materialize_params(params)
    assert changed is False
    assert out is params
    assert out["system"] is omit
    assert out["messages"][1]["content"] is user_obj
    assert out["messages"][2]["content"] is raw_bytes
    assert out["messages"][3]["content"][0]["content"] is omit
    assert out["messages"][4]["content"][0]["content"] is user_obj


# ── Follow-up 2: _Batches._acreate captures starting Run / run_id ────────


def test_batches_acreate_uses_starting_run_across_await_success_and_failure() -> None:
    tp, exporter = _make_tracer_provider()
    gate: asyncio.Event | None = None
    fail_flag = False

    async def acreate(**kw: Any) -> dict[str, Any]:
        assert gate is not None
        await gate.wait()
        if fail_flag:
            raise RuntimeError("delayed fail")
        return {"id": "msgbatch_ctx"}

    client = ant.wrap(_batch_client(acreate), allowed_models=[HAIKU], env=ON, tracer_provider=tp)

    async def main() -> None:
        nonlocal gate, fail_flag
        # 1. Started in run-A, awaited in run-B -> records to run-A.
        gate = asyncio.Event()
        with ant.run({"aq_overrides": {"model_id": HAIKU}}, run_id="run-A", tracer_provider=tp) as req_a:
            coro = client.messages.batches.create(requests=BATCH_REQ)
        gate.set()
        with ant.run({}, run_id="run-B", tracer_provider=tp) as req_b:
            await coro
        assert req_a.aq()["overrides_applied"] is True
        assert req_a.aq()["model_id"] == HAIKU
        assert req_b.aq()["overrides_applied"] is False
        req_span = next(s for s in exporter.get_finished_spans() if s.name == "batch_request req-1")
        assert req_span.attributes.get("aq.run_id") == "run-A"

        # 2. Started in run-C, fails while awaited in run-D -> failure span gets run-C.
        exporter.clear()
        fail_flag = True
        gate = asyncio.Event()
        with ant.run({"aq_overrides": {"model_id": HAIKU}}, run_id="run-C", tracer_provider=tp) as req_c:
            coro_fail = client.messages.batches.create(requests=BATCH_REQ)
        gate.set()
        with ant.run({}, run_id="run-D", tracer_provider=tp) as req_d:
            with pytest.raises(RuntimeError, match="delayed fail"):
                await coro_fail
        assert req_c.aq()["overrides_applied"] is False
        assert req_d.aq()["overrides_applied"] is False
        fail_span = next(s for s in exporter.get_finished_spans() if s.name == "anthropic.batch.create")
        assert fail_span.attributes.get("aq.run_id") == "run-C"

        # 3. Started outside any run, awaited in run-E -> does not leak run-E.
        exporter.clear()
        fail_flag = False
        gate = asyncio.Event()
        coro_none = client.messages.batches.create(requests=BATCH_REQ)
        gate.set()
        with ant.run({}, run_id="run-E", tracer_provider=tp) as req_e:
            await coro_none
        assert req_e.aq()["overrides_applied"] is False
        none_span = next(s for s in exporter.get_finished_spans() if s.name == "batch_request req-1")
        assert "aq.run_id" not in none_span.attributes

    asyncio.run(main())


def test_batches_streaming_create_uses_starting_run_across_exit() -> None:
    tp, exporter = _make_tracer_provider()
    body = json.dumps({"id": "msgbatch_str"}).encode()

    class FakeHttp:
        async def aread(self) -> bytes:
            return body

    class FakeResp:
        headers = {"content-type": "application/json"}
        http_response = FakeHttp()

    class FakeAsyncMgr:
        async def __aenter__(self) -> FakeResp:
            return FakeResp()

        async def __aexit__(self, *args: Any) -> bool:
            return False

    client = ant.wrap(
        _batch_client(lambda **kw: {}, streaming_create_fn=lambda **kw: FakeAsyncMgr()),
        allowed_models=[HAIKU],
        env=ON,
        tracer_provider=tp,
    )

    async def main() -> None:
        with ant.run({"aq_overrides": {"model_id": HAIKU}}, run_id="run-S1", tracer_provider=tp) as req_s1:
            mgr = client.messages.batches.with_streaming_response.create(requests=BATCH_REQ)
        with ant.run({}, run_id="run-S2", tracer_provider=tp) as req_s2:
            async with mgr as resp:
                await resp.http_response.aread()
        assert req_s1.aq()["overrides_applied"] is True
        assert req_s2.aq()["overrides_applied"] is False
        req_span = next(s for s in exporter.get_finished_spans() if s.name == "batch_request req-1")
        assert req_span.attributes.get("aq.run_id") == "run-S1"

    asyncio.run(main())


def test_a12_a13_oversized_sse_lines_notify_drop_and_prevent_splice_or_stale_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opentelemetry.trace import StatusCode

    monkeypatch.setattr(ant, "MAX_CONTENT_CHARS", 256)
    tp, exporter = _make_tracer_provider()

    # 1. Oversized data: (> 4 * MAX) after event: error must not leak error onto retry message_start.
    for split in (False, True):
        exporter.clear()
        payload = b"event: error\ndata: " + b"x" * 1200 + b"\ndata: " + json.dumps(MSG_START).encode() + b"\n"
        with ant.model_call({"model": HAIKU, "messages": []}, tracer_provider=tp) as call:
            if split:
                for i in range(0, len(payload), 17):
                    call.sse_chunk(payload[i:i + 17])
            else:
                call.sse_chunk(payload)
        span = exporter.get_finished_spans()[-1]
        assert span.status.status_code == StatusCode.UNSET

    # 2. Oversized middle line in multi-line data: must not splice outer lines (ModelCall & _ResponseTap).
    exporter.clear()
    spliced = b'data: {\ndata: ' + b"x" * 1200 + b'\ndata: "type":"message_start","message":{"id":"spliced","model":"m","usage":{}}}\n\n'
    with ant.model_call({"model": HAIKU, "messages": []}, tracer_provider=tp) as call:
        call.sse_chunk(spliced)
    span = exporter.get_finished_spans()[-1]
    assert span.attributes.get("gen_ai.response.id") is None

    fake_resp = SimpleNamespace(headers={"content-type": "text/event-stream"}, is_closed=False, is_stream_consumed=False)
    tap = ant._ResponseTap(fake_resp, {})
    tap._feed(spliced)
    assert tap.finish() is None

    # 3. Oversized event: line clears stale event: error (both sse_line and sse_chunk).
    for use_chunk in (False, True):
        exporter.clear()
        with ant.model_call({"model": HAIKU, "messages": []}, tracer_provider=tp) as call:
            if use_chunk:
                call.sse_chunk(b"event: error\nevent: " + b"e" * 1200 + b"\n" + b"data: " + json.dumps(MSG_START).encode() + b"\n\n")
            else:
                call.sse_line("event: error")
                call.sse_line("event: " + "e" * 1200)
                call.sse_line("data: " + json.dumps(MSG_START))
                call.sse_line("")
        assert exporter.get_finished_spans()[-1].status.status_code == StatusCode.UNSET


def test_a16_scalar_and_empty_container_data_chunks_do_not_break_split_text_delta() -> None:
    tp, exporter = _make_tracer_provider()
    for mid in ("data: 123", "data: true", "data: false", "data: null", "data: []", "data: {}"):
        exporter.clear()
        with ant.model_call({"model": HAIKU, "messages": []}, tracer_provider=tp) as call:
            call.event(MSG_START)
            call.event({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
            call.feed_sse([
                b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"see ',
                mid.encode(),
                b' here"}}\n\n',
            ])
        span = exporter.get_finished_spans()[-1]
        assert json.loads(span.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == f"see {mid} here"


def test_a12_a13_done_flushes_buffered_multiline_data() -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    with ant.model_call({"model": HAIKU, "messages": []}, tracer_provider=tp) as call:
        call.sse_line("data: " + json.dumps(MSG_START))
        call.sse_line('data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},')
        call.sse_line('data: "usage":{"output_tokens":99}}')
        call.sse_line("data: [DONE]")
    span = exporter.get_finished_spans()[-1]
    assert span.attributes.get("gen_ai.usage.output_tokens") == 99

    exporter.clear()
    with ant.model_call({"model": HAIKU, "messages": []}, tracer_provider=tp) as call:
        call.sse_line("event: error")
        call.sse_line('data: {"type":"error",')
        call.sse_line('data: "error":{"type":"rate_limit_error"}}')
        call.sse_line("data: [DONE]")
    span = exporter.get_finished_spans()[-1]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "rate_limit_error"
