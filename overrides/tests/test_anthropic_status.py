"""The status a Claude call leaves on its span (#4257).

Humax OS reads a request as delivered only when its span ends with status OK. So a call ends with OK when Claude
finished its answer: the stop reason is ``end_turn`` or ``stop_sequence``, and a stream arrived whole. Every other call
without an error keeps the status UNSET. The stand-ins need no Anthropic SDK. No network, no model calls.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

sdk = pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

from humax_overrides import anthropic as adapter  # noqa: E402
from humax_overrides.anthropic import model_call, run, wrap  # noqa: E402

MODEL = "claude-sonnet-4-6"
PAYLOAD = {"model": MODEL, "max_tokens": 64, "messages": [{"role": "user", "content": "Is invoice 42 paid?"}]}
TEXT = [{"type": "text", "text": "Invoice 42 is paid."}]
TOOL = [{"type": "tool_use", "id": "toolu_1", "name": "lookup_invoice", "input": {"id": "42"}}]
EVENTS = [
    {"type": "message_start", "message": {"id": "msg_1", "model": MODEL, "content": [], "stop_reason": None,
                                          "usage": {"input_tokens": 5}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Invoice 42 is paid."}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 6}},
    {"type": "message_stop"},
]
TOOL_EVENTS = [*EVENTS[:4], {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}, EVENTS[5]]
ERROR_EVENT = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
BOTH = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def message(stop="end_turn", content=TEXT):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": MODEL, "stop_reason": stop,
            "content": content, "usage": {"input_tokens": 5, "output_tokens": 6}}


def sse(events):
    return [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events]


def play(items):
    """The items in order. One that is an exception is raised, as when the connection breaks there."""
    for item in items:
        if isinstance(item, Exception):
            raise item
        yield item


async def aplay(items):
    for item in play(items):
        yield item


class Helper:
    """The SDK's ``MessageStream``, as far as the wrapper reads it: the message built so far."""

    def __init__(self, events):
        self._events, self.current_message_snapshot = events, None

    def _keep(self, event):
        if event["type"] == "message_start":
            self.current_message_snapshot = dict(event["message"])
        elif event["type"] == "message_delta":
            self.current_message_snapshot["stop_reason"] = event["delta"]["stop_reason"]
        return event

    def __iter__(self):
        return (self._keep(e) for e in play(self._events))

    async def __aiter__(self):
        for event in play(self._events):
            yield self._keep(event)


class Manager:
    """The context manager of ``messages.stream`` and ``messages.with_streaming_response``."""

    def __init__(self, value):
        self._value = value

    def __enter__(self):
        return self._value

    def __exit__(self, *exc):
        return None

    async def __aenter__(self):
        return self._value

    async def __aexit__(self, *exc):
        return None


def client(answer, *, is_async=False):
    """A Claude client that answers with ``answer``: a message, an exception, or the events of a stream."""
    def create(**params):
        if isinstance(answer, Exception):
            raise answer
        if params.get("stream"):
            return aplay(answer) if is_async else play(answer)
        return answer

    async def acreate(**params):
        return create(**params)

    def response(**params):
        body = sse(answer) if isinstance(answer, list) else [json.dumps(answer).encode()]
        http = SimpleNamespace(iter_bytes=lambda: play(body), aiter_bytes=lambda: aplay(body))
        kind = "text/event-stream" if params.get("stream") else "application/json"
        return Manager(SimpleNamespace(headers={"content-type": kind}, http_response=http))

    return SimpleNamespace(messages=SimpleNamespace(
        create=acreate if is_async else create, stream=lambda **params: Manager(Helper(answer)),
        with_streaming_response=SimpleNamespace(create=response)))


@pytest.fixture
def tracing():
    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def status(exporter):
    [span] = exporter.get_finished_spans()
    exporter.clear()
    return span.status.status_code.name


def send(tp, answer, is_async=False, **params):
    messages = wrap(client(answer, is_async=is_async), tracer_provider=tp).messages
    if is_async:
        async def main():
            return await messages.create(**PAYLOAD, **params)
        return asyncio.run(main())
    return messages.create(**PAYLOAD, **params)


# ── Calls without a stream ────────────────────────────────────────────────


@BOTH
@pytest.mark.parametrize("stop", ["end_turn", "stop_sequence"])
def test_a_finished_answer_ends_ok(tracing, stop, is_async):
    tp, exporter = tracing
    answer = message(stop)
    assert send(tp, answer, is_async) is answer
    assert status(exporter) == "OK"


@BOTH
@pytest.mark.parametrize("stop,content", [
    ("tool_use", TOOL), ("tool_use", [*TEXT, *TOOL]), ("pause_turn", TEXT), ("refusal", TEXT), ("max_tokens", TEXT),
    ("model_context_window_exceeded", TEXT), ("a_new_reason", TEXT), (None, TEXT)])
def test_an_answer_with_any_other_stop_reason_is_not_ok(tracing, stop, content, is_async):
    tp, exporter = tracing
    send(tp, message(stop, content), is_async)
    assert status(exporter) == "UNSET"


@BOTH
def test_a_call_that_raises_ends_with_an_error(tracing, is_async):
    tp, exporter = tracing
    with pytest.raises(ConnectionError):
        send(tp, ConnectionError("cut"), is_async)
    assert status(exporter) == "ERROR"


@pytest.mark.parametrize("answer", [None, "Invoice 42 is paid.", {"content": TEXT}],
                         ids=["none", "text", "no stop reason"])
def test_an_answer_the_wrapper_cannot_read_is_not_ok(tracing, answer):
    tp, exporter = tracing
    assert send(tp, answer) is answer
    assert status(exporter) == "UNSET"


def test_a_response_that_breaks_while_it_is_read_is_not_ok_and_reaches_the_caller(tracing, monkeypatch):
    tp, exporter = tracing

    def broken(cfg, message):
        raise RuntimeError("cannot read it")

    monkeypatch.setattr(adapter, "_response_attributes", broken)
    answer = message()
    assert send(tp, answer) is answer
    assert status(exporter) == "UNSET"


def test_a_status_that_is_already_set_stays(tracing):
    tp, exporter = tracing
    with model_call(PAYLOAD, tracer_provider=tp) as call:
        trace.get_current_span().set_status(trace.StatusCode.ERROR, "the guard refused the answer")
        call.response(message())
    [span] = exporter.get_finished_spans()
    assert (span.status.status_code.name, span.status.description) == ("ERROR", "the guard refused the answer")


def test_the_span_around_a_call_keeps_its_own_status(tracing):
    tp, exporter = tracing
    with tp.get_tracer("agent").start_as_current_span("parent"):
        send(tp, message())
    with run({}, tracer_provider=tp):
        send(tp, message())
    assert [(s.name.split()[0], s.status.status_code.name) for s in exporter.get_finished_spans()] == [
        ("chat", "OK"), ("parent", "UNSET"), ("chat", "OK"), ("invoke_agent", "UNSET")]


# ── Streams ───────────────────────────────────────────────────────────────


def read(form, tp, events, stop_at=None):
    """Read a stream in one of the forms the wrapper traces, up to the event type ``stop_at``."""
    messages = wrap(client(events), tracer_provider=tp).messages

    def loop(stream):
        for event in stream:
            if event["type"] == stop_at:
                break

    if form == "for":
        loop(messages.create(**PAYLOAD, stream=True))
    elif form == "next":
        stream = messages.create(**PAYLOAD, stream=True)
        while (event := next(stream, None)) is not None and event["type"] != stop_at:
            pass
        stream.close()
    elif form == "with":
        with messages.create(**PAYLOAD, stream=True) as stream:
            loop(stream)
    elif form == "helper":
        with messages.stream(**PAYLOAD) as stream:
            loop(stream)
    elif form == "response":
        with messages.with_streaming_response.create(**PAYLOAD, stream=True) as response:
            for chunk in response.http_response.iter_bytes():
                if stop_at and stop_at.encode() in chunk:
                    break
    else:
        with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
            for event in play(events):
                call.event(event)
                if event["type"] == stop_at:
                    break


async def aread(form, tp, events, stop_at=None):
    messages = wrap(client(events, is_async=True), tracer_provider=tp).messages

    async def loop(stream):
        events = stream.__aiter__()
        async for event in events:
            if event["type"] == stop_at:
                await events.aclose()
                break

    if form == "for":
        await loop(await messages.create(**PAYLOAD, stream=True))
    elif form == "next":
        stream = await messages.create(**PAYLOAD, stream=True)
        while (event := await anext(stream, None)) is not None and event["type"] != stop_at:
            pass
        await stream.close()
    elif form == "with":
        async with await messages.create(**PAYLOAD, stream=True) as stream:
            await loop(stream)
    elif form == "helper":
        async with messages.stream(**PAYLOAD) as stream:
            await loop(stream)
    elif form == "response":
        async with messages.with_streaming_response.create(**PAYLOAD, stream=True) as response:
            async for chunk in response.http_response.aiter_bytes():
                if stop_at and stop_at.encode() in chunk:
                    break
    else:
        async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
            async for event in aplay(events):
                call.event(event)
                if event["type"] == stop_at:
                    break


def read_stream(is_async, form, tp, events, stop_at=None):
    asyncio.run(aread(form, tp, events, stop_at)) if is_async else read(form, tp, events, stop_at)


FORMS = pytest.mark.parametrize("form", ["for", "next", "with", "helper", "response", "model_call"])


@BOTH
@FORMS
def test_a_stream_read_to_its_end_ends_ok(tracing, form, is_async):
    tp, exporter = tracing
    read_stream(is_async, form, tp, EVENTS)
    assert status(exporter) == "OK"


@BOTH
@FORMS
def test_a_whole_stream_that_asks_for_a_tool_is_not_ok(tracing, form, is_async):
    tp, exporter = tracing
    read_stream(is_async, form, tp, TOOL_EVENTS)
    assert status(exporter) == "UNSET"


@BOTH
@FORMS
def test_a_stream_closed_early_is_not_ok(tracing, form, is_async):
    tp, exporter = tracing
    read_stream(is_async, form, tp, EVENTS, stop_at="content_block_delta")
    assert status(exporter) == "UNSET"


@BOTH
@FORMS
def test_a_stream_that_ends_without_its_last_events_is_not_ok(tracing, form, is_async):
    tp, exporter = tracing
    read_stream(is_async, form, tp, EVENTS[:4])
    assert status(exporter) == "UNSET"
    if form != "helper":  # The SDK's helper shows the message only, so its stop reason is the last thing to see.
        read_stream(is_async, form, tp, EVENTS[:5])
        assert status(exporter) == "UNSET"


@BOTH
@pytest.mark.parametrize("form", ["for", "next", "with", "helper", "model_call"])
def test_a_stream_that_breaks_ends_with_an_error(tracing, form, is_async):
    tp, exporter = tracing
    with pytest.raises(ConnectionError):
        read_stream(is_async, form, tp, [*EVENTS[:3], ConnectionError("cut")])
    assert status(exporter) == "ERROR"


@BOTH
@pytest.mark.parametrize("form", ["for", "next", "with", "response", "model_call"])  # The SDK's helper raises it.
def test_a_stream_with_an_error_event_ends_with_an_error(tracing, form, is_async):
    tp, exporter = tracing
    read_stream(is_async, form, tp, [*EVENTS[:3], ERROR_EVENT, *EVENTS[3:]])
    assert status(exporter) == "ERROR"


# ── Batches ───────────────────────────────────────────────────────────────


def test_a_batch_result_with_a_finished_answer_ends_ok_and_its_request_stays_open(tracing):
    tp, exporter = tracing
    results = [{"custom_id": "good", "result": {"type": "succeeded", "message": message()}},
               {"custom_id": "cut", "result": {"type": "succeeded", "message": message("max_tokens")}},
               {"custom_id": "bad", "result": {"type": "expired"}}]
    batches = SimpleNamespace(create=lambda **params: {"id": "msgbatch_1"}, results=lambda batch_id: iter(results))
    wrapped = wrap(SimpleNamespace(messages=SimpleNamespace(create=None, batches=batches)), tracer_provider=tp)
    wrapped.messages.batches.create(requests=[{"custom_id": "good", "params": PAYLOAD}])
    list(wrapped.messages.batches.results("msgbatch_1"))
    # The request span ends when the batch is sent. Nobody knows then how the request will end.
    ended = [(s.attributes["aq.batch.custom_id"], s.status.status_code.name) for s in exporter.get_finished_spans()]
    assert ended == [("good", "UNSET"), ("good", "OK"), ("cut", "UNSET"), ("bad", "ERROR")]
