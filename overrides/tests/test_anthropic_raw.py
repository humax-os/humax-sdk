"""Claude calls an agent sends itself over plain HTTP, and its tool runs: ``model_call`` and ``tool_call``.

The model span must be the one ``wrap`` writes for the same request and answer, so the parity tests send both
through ``wrap`` on a stand-in client and through ``model_call``. ``wrap`` reads what a client returns as dicts or as
SDK objects, so the stand-in needs no Anthropic SDK. No network, no model calls.
"""
import asyncio
import json
import pathlib
import subprocess
import sys

import pytest

sdk = pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.trace import SpanKind, StatusCode  # noqa: E402

from humax_overrides import anthropic as adapter  # noqa: E402
from humax_overrides.anthropic import model_call, run, tool_call, wrap  # noqa: E402

ON = {"AQ_NON_PRODUCTION": "true"}
MODEL = "claude-sonnet-4-6"
TOOL = {"name": "lookup_invoice", "description": "Reads one invoice, such as 42.",
        "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}
PAYLOAD = {"model": MODEL, "max_tokens": 1024,
           "system": [{"type": "text", "text": "You answer questions about invoices.",
                       "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
           "tools": [TOOL], "messages": [{"role": "user", "content": "Is invoice 42 paid?"}]}
# A first call that writes the system prompt to the one-hour cache and asks for a tool.
MESSAGE = {"id": "msg_1", "type": "message", "role": "assistant", "model": MODEL, "stop_reason": "tool_use",
           "stop_sequence": None,
           "content": [{"type": "text", "text": "Let me look."},
                       {"type": "tool_use", "id": "toolu_1", "name": "lookup_invoice", "input": {"id": "42"}}],
           "usage": {"input_tokens": 120, "output_tokens": 40, "cache_read_input_tokens": 0,
                     "cache_creation_input_tokens": 2000,
                     "cache_creation": {"ephemeral_1h_input_tokens": 2000, "ephemeral_5m_input_tokens": 0}}}
CONTENT = ("gen_ai.system_instructions", "gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.tool.definitions",
           "gen_ai.tool.call.arguments", "gen_ai.tool.call.result")


def events(text="Invoice 42 is paid.", msg_id="msg_2"):
    """The parsed ``data:`` objects of a streamed answer that reads the cache, as the API sends them."""
    return [
        {"type": "message_start", "message": {
            "id": msg_id, "type": "message", "role": "assistant", "model": MODEL, "content": [], "stop_reason": None,
            "usage": {"input_tokens": 150, "output_tokens": 1, "cache_read_input_tokens": 2000,
                      "cache_creation_input_tokens": 0,
                      "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 0}}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "ping"},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[:8]}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[8:]}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1,
         "content_block": {"type": "tool_use", "id": "toolu_2", "name": "lookup_invoice", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"id": '}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '"43"}'}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
         "usage": {"output_tokens": 60}},
        {"type": "message_stop"},
    ]


@pytest.fixture
def tracing():
    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def client(answer):
    """Stands in for an Anthropic SDK client. A call with ``stream=True`` returns the events."""
    class Messages:
        @staticmethod
        def create(**params):
            return iter(answer) if params.get("stream") else answer

    class Client:
        messages = Messages()

    return Client()


def seen(span):
    return span.name, span.kind, dict(span.attributes), span.status.status_code


def test_a_buffered_call_gets_the_span_wrap_writes(tracing):
    tp, exporter = tracing
    wrap(client(MESSAGE), provider="anthropic", agent_name="invoice-assistant", env={},
         tracer_provider=tp).messages.create(**PAYLOAD)
    with model_call(PAYLOAD, agent_name="invoice-assistant", env={}, tracer_provider=tp) as call:
        call.response(MESSAGE)
    by_wrap, by_helper = exporter.get_finished_spans()
    assert seen(by_helper) == seen(by_wrap)
    a = by_helper.attributes
    assert (by_helper.name, by_helper.kind) == ("chat claude-sonnet-4-6", SpanKind.CLIENT)
    assert a["gen_ai.provider.name"] == "anthropic"  # the default, which the price needs
    # Input tokens hold the cache writes, and the price needs the one-hour split of the writes.
    assert (a["gen_ai.usage.input_tokens"], a["gen_ai.usage.cache_creation.input_tokens"],
            a["aq.usage.cache_creation.ephemeral_1h_input_tokens"], a["gen_ai.usage.output_tokens"]) == (
        2120, 2000, 2000, 40)
    assert a["aq.content.tools_recorded"] == 1 and a["gen_ai.agent.name"] == "invoice-assistant"


def test_a_streamed_call_gets_the_span_wrap_writes(tracing):
    tp, exporter = tracing
    payload = {**PAYLOAD, "stream": True}
    for _ in wrap(client(events()), provider="anthropic", env={}, tracer_provider=tp).messages.create(**payload):
        pass
    with model_call(payload, env={}, tracer_provider=tp) as call:
        for data in events():
            call.event(data)
    by_wrap, by_helper = exporter.get_finished_spans()
    assert seen(by_helper) == seen(by_wrap)
    a = by_helper.attributes
    # The input and cache tokens come from message_start, the output tokens from message_delta.
    assert (a["gen_ai.usage.input_tokens"], a["gen_ai.usage.cache_read.input_tokens"],
            a["aq.usage.cache_creation.ephemeral_1h_input_tokens"], a["gen_ai.usage.output_tokens"]) == (
        2150, 2000, 0, 60)
    [message] = json.loads(a["gen_ai.output.messages"])
    assert message == {"role": "assistant", "finish_reason": "tool_use", "parts": [
        {"type": "text", "content": "Invoice 42 is paid."},
        {"type": "tool_call", "id": "toolu_2", "name": "lookup_invoice", "arguments": '{"id": "43"}'}]}


def test_a_stream_sent_again_records_only_the_last_attempt(tracing):
    tp, exporter = tracing
    with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        for data in events("Invoice 41 was", msg_id="msg_lost")[:5]:  # the connection broke here
            call.event(data)
        for data in events():
            call.event(data)
    [span] = exporter.get_finished_spans()
    a = span.attributes
    assert a["gen_ai.response.id"] == "msg_2" and "41" not in a["gen_ai.output.messages"]
    assert (a["gen_ai.usage.input_tokens"], a["gen_ai.usage.output_tokens"]) == (2150, 60)


def test_an_error_in_the_block_ends_the_span_with_it_keeps_what_arrived_and_is_raised(tracing):
    tp, exporter = tracing
    with pytest.raises(ConnectionError), model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        for data in events()[:4]:
            call.event(data)
        raise ConnectionError("stream cut")
    [span] = exporter.get_finished_spans()
    assert (span.status.status_code, span.status.description) == (StatusCode.ERROR, "ConnectionError")
    assert [e.name for e in span.events] == ["exception"]
    [message] = json.loads(span.attributes["gen_ai.output.messages"])
    assert message["parts"] == [{"type": "text", "content": "Invoice "}]
    assert span.attributes["gen_ai.usage.input_tokens"] == 2150

    exporter.clear()
    with pytest.raises(RuntimeError), model_call(PAYLOAD, tracer_provider=tp):
        raise RuntimeError("HTTP 529 overloaded")
    [span] = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR and "gen_ai.usage.input_tokens" not in span.attributes


def test_an_error_answer_the_agent_does_not_raise_still_fails_the_span(tracing):
    tp, exporter = tracing
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        for data in [*events()[:4], error]:
            call.event(data)
    with model_call(PAYLOAD, tracer_provider=tp) as call:
        call.response(error)
    with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        for data in [error, *events()]:  # sent again, and the second attempt answered
            call.event(data)
    streamed, buffered, again = exporter.get_finished_spans()
    for span in (streamed, buffered):
        assert (span.status.status_code, span.status.description) == (StatusCode.ERROR, "overloaded_error")
    assert streamed.attributes["gen_ai.usage.input_tokens"] == 2150  # what arrived is kept
    assert again.status.status_code is StatusCode.UNSET and again.attributes["gen_ai.usage.output_tokens"] == 60


def test_a_tracing_error_never_reaches_the_call(tracing, monkeypatch):
    tp, _ = tracing

    def broken(self, *args):
        raise RuntimeError("tracing broke")

    monkeypatch.setattr(adapter._Call, "finish", broken)
    monkeypatch.setattr(adapter._Call, "fail", broken)
    with model_call(PAYLOAD, tracer_provider=tp) as call:
        call.response(MESSAGE)
    with pytest.raises(ConnectionError), model_call(PAYLOAD, tracer_provider=tp):
        raise ConnectionError("the agent's own error")


def test_redaction_runs_on_every_text_and_one_that_fails_leaves_no_content(tracing):
    tp, exporter = tracing

    def redact(text):
        return text.replace("42", "[id]")

    with model_call(PAYLOAD, redact=redact, tracer_provider=tp) as call:
        call.response(MESSAGE)
    with tool_call("lookup_invoice", {"id": "42"}, redact=redact, tracer_provider=tp) as tool:
        tool.result({"invoice": "42", "status": "paid"}, error="invoice 42 is locked")
    model, run_ = exporter.get_finished_spans()
    for key in ("gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.tool.definitions"):
        assert "[id]" in model.attributes[key] and "42" not in model.attributes[key], key
    assert run_.attributes["gen_ai.tool.call.arguments"] == '{"id": "[id]"}'
    assert run_.attributes["gen_ai.tool.call.result"] == '{"invoice": "[id]", "status": "paid"}'
    assert run_.status.description == "invoice [id] is locked"

    def broken(text):
        raise RuntimeError("redaction service down")

    exporter.clear()
    with model_call(PAYLOAD, redact=broken, tracer_provider=tp) as call:
        call.response(MESSAGE)
    with tool_call("lookup_invoice", {"id": "42"}, redact=broken, tracer_provider=tp) as tool:
        tool.result("paid", error="invoice 42 is locked")
    model, run_ = exporter.get_finished_spans()
    for span in (model, run_):
        assert span.attributes["aq.redaction.failed"] is True
        assert not any(key in span.attributes for key in CONTENT)
    assert model.attributes["gen_ai.usage.output_tokens"] == 40
    assert run_.status.status_code is StatusCode.ERROR and not run_.status.description


def _span_has_text(span, needle):
    if needle in json.dumps(dict(span.attributes), default=str):
        return True
    return any(needle in json.dumps(dict(event.attributes), default=str) for event in span.events)


def test_exception_message_and_stacktrace_are_redacted_across_helpers_and_wrap(tracing):
    tp, exporter = tracing
    secret = "jane@example.com"

    def mask(text):
        return text.replace(secret, "[email]")

    with pytest.raises(LookupError), tool_call("lookup_customer", {"email": secret}, redact=mask, tracer_provider=tp):
        raise LookupError(f"no customer with email {secret}")

    with pytest.raises(RuntimeError), model_call(
        {**PAYLOAD, "messages": [{"role": "user", "content": f"Look up {secret}"}]},
        redact=mask, tracer_provider=tp,
    ):
        raise RuntimeError(f"HTTP 502 upstream error for {secret}")

    class FailingClient:
        class messages:
            @staticmethod
            def create(**params):
                if params.get("stream"):
                    def stream_events():
                        yield {"type": "message_start", "message": {"id": "msg_s", "model": MODEL, "usage": {"input_tokens": 10}}}
                        yield {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
                        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"hi {secret}"}}
                        raise ConnectionError(f"stream cut for {secret}")
                    return stream_events()
                raise RuntimeError(f"gateway rejected {secret}")

    wrapped = wrap(FailingClient(), provider="anthropic", redact=mask, tracer_provider=tp)
    with pytest.raises(RuntimeError):
        wrapped.messages.create(**{**PAYLOAD, "messages": [{"role": "user", "content": f"Look up {secret}"}]})
    with pytest.raises(ConnectionError):
        list(wrapped.messages.create(**{**PAYLOAD, "stream": True,
                                        "messages": [{"role": "user", "content": f"Look up {secret}"}]}))
    with pytest.raises(ConnectionError), model_call(
        {**PAYLOAD, "stream": True, "messages": [{"role": "user", "content": f"Look up {secret}"}]},
        redact=mask, tracer_provider=tp,
    ) as stream_call:
        stream_call.event({"type": "message_start", "message": {"id": "msg_m", "model": MODEL, "usage": {"input_tokens": 10}}})
        stream_call.event({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        stream_call.event({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"hi {secret}"}})
        raise ConnectionError(f"http stream cut for {secret}")

    spans = exporter.get_finished_spans()
    assert len(spans) == 5
    for span in spans:
        assert not _span_has_text(span, secret)
        assert "aq.redaction.failed" not in span.attributes
        [event] = span.events
        assert event.name == "exception"
        assert "[email]" in event.attributes["exception.message"]
        assert "[email]" in event.attributes["exception.stacktrace"]
    assert spans[0].attributes["gen_ai.tool.call.arguments"] == '{"email": "[email]"}'
    assert "[email]" in spans[3].attributes["gen_ai.output.messages"]
    assert "[email]" in spans[4].attributes["gen_ai.output.messages"]


def test_exception_message_and_stacktrace_can_be_omitted_or_marked_failed(tracing):
    tp, exporter = tracing
    secret = "jane@example.com"

    def omit(text):
        return None if secret in text else text

    with pytest.raises(LookupError), tool_call("lookup_customer", {"id": "42"}, redact=omit, tracer_provider=tp):
        raise LookupError(f"no customer with email {secret}")
    with pytest.raises(RuntimeError), model_call(PAYLOAD, redact=omit, tracer_provider=tp):
        raise RuntimeError(f"HTTP 500 for {secret}")

    for span in exporter.get_finished_spans():
        assert not _span_has_text(span, secret)
        assert "aq.redaction.failed" not in span.attributes
        [event] = span.events
        assert event.name == "exception"
        assert "exception.message" not in event.attributes
        assert "exception.stacktrace" not in event.attributes

    def fail_on_secret(text):
        if secret in text:
            raise RuntimeError("redaction service down")
        return text

    def fail_on_traceback(text):
        if "Traceback" in text:
            raise RuntimeError("redaction service down")
        return text

    exporter.clear()
    with pytest.raises(LookupError), tool_call("lookup_customer", {"id": "42"}, redact=fail_on_secret,
                                               tracer_provider=tp):
        raise LookupError(f"no customer with email {secret}")
    with pytest.raises(LookupError), tool_call("lookup_customer", {"id": "42"}, redact=fail_on_traceback,
                                               tracer_provider=tp):
        raise LookupError("ordinary error")
    with pytest.raises(RuntimeError), model_call(PAYLOAD, redact=fail_on_secret, tracer_provider=tp):
        raise RuntimeError(f"HTTP 500 for {secret}")
    with tool_call("lookup_customer", {"id": "42"}, redact=fail_on_secret, tracer_provider=tp) as tool:
        tool.result("ok", error=f"missing {secret}")

    spans = exporter.get_finished_spans()
    assert len(spans) == 4
    for span in spans[:3]:
        assert not _span_has_text(span, secret)
        assert span.attributes["aq.redaction.failed"] is True
        [event] = span.events
        assert event.name == "exception"
        assert "exception.message" not in event.attributes
        assert "exception.stacktrace" not in event.attributes
    error_tool_span = spans[3]
    assert not _span_has_text(error_tool_span, secret)
    assert error_tool_span.attributes["aq.redaction.failed"] is True
    assert error_tool_span.status.status_code is StatusCode.ERROR and not error_tool_span.status.description


def test_a_tool_run_gets_an_execute_tool_span(tracing, monkeypatch):
    tp, exporter = tracing
    with tool_call("lookup_invoice", {"id": "42"}, call_id="toolu_1", agent_name="invoice-assistant", env={},
                   tracer_provider=tp) as tool:
        tool.result({"status": "paid"})
    [span] = exporter.get_finished_spans()
    assert (span.name, span.kind, span.status.status_code) == (
        "execute_tool lookup_invoice", SpanKind.INTERNAL, StatusCode.UNSET)
    assert dict(span.attributes) == {
        "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup_invoice", "gen_ai.tool.call.id": "toolu_1",
        "gen_ai.tool.call.arguments": '{"id": "42"}', "gen_ai.tool.call.result": '{"status": "paid"}',
        "gen_ai.agent.name": "invoice-assistant"}

    # A tool that returns its error.
    exporter.clear()
    with tool_call("lookup_invoice", {"id": "x"}, tracer_provider=tp) as tool:
        tool.result({"error": "KeyError: x"}, error="KeyError: x")
    [span] = exporter.get_finished_spans()
    assert (span.status.status_code, span.status.description) == (StatusCode.ERROR, "KeyError: x")
    assert span.attributes["gen_ai.tool.call.result"] == '{"error": "KeyError: x"}' and not span.events

    # A tool that raises.
    exporter.clear()
    with pytest.raises(TimeoutError), tool_call("lookup_invoice", {"id": "42"}, tracer_provider=tp):
        raise TimeoutError("invoice service")
    [span] = exporter.get_finished_spans()
    assert (span.status.status_code, span.status.description) == (StatusCode.ERROR, "TimeoutError")
    assert [e.name for e in span.events] == ["exception"] and "gen_ai.tool.call.result" not in span.attributes

    # Text stays text, and a result over the limit is cut.
    exporter.clear()
    monkeypatch.setattr(adapter, "MAX_CONTENT_CHARS", 20)
    with tool_call("read_page", "https://example.com", tracer_provider=tp) as tool:
        tool.result("é" * 30)
    [span] = exporter.get_finished_spans()
    assert span.attributes["gen_ai.tool.call.arguments"] == "https://example.com"
    assert span.attributes["gen_ai.tool.call.result"] == "é" * 20 and span.attributes["aq.content.truncated"] is True


def test_model_and_tool_spans_are_siblings_under_the_agent_span(tracing):
    tp, exporter = tracing

    async def run_tool(args):
        with tool_call("lookup_invoice", args, tracer_provider=tp) as tool:
            await asyncio.sleep(0)
            tool.result("paid")

    async def answer():
        with tp.get_tracer("agent").start_as_current_span("invoke_agent invoice-assistant"):
            with model_call(PAYLOAD, tracer_provider=tp) as call:
                call.response(MESSAGE)
            await asyncio.gather(run_tool({"id": "42"}), run_tool({"id": "43"}))
            with model_call(PAYLOAD, tracer_provider=tp) as call:
                for data in events():
                    call.event(data)

    asyncio.run(answer())
    spans = exporter.get_finished_spans()
    [agent] = [s for s in spans if s.name == "invoke_agent invoice-assistant"]
    steps = sorted((s for s in spans if s is not agent), key=lambda s: s.start_time)
    assert [s.name for s in steps] == ["chat claude-sonnet-4-6", "execute_tool lookup_invoice",
                                       "execute_tool lookup_invoice", "chat claude-sonnet-4-6"]
    assert all(s.parent.span_id == agent.context.span_id for s in steps)
    first, second = steps[1:3]
    assert first.start_time < second.end_time and second.start_time < first.end_time  # they ran side by side


def test_overrides_apply_only_with_the_non_production_flag(tracing):
    tp, exporter = tracing
    payload = dict(PAYLOAD)
    with pytest.raises(RuntimeError, match="inside the with block"):
        model_call(payload).payload  # noqa: B018
    with run({"aq_overrides": {"model_id": "claude-opus-4-6", "max_tokens": 2048}}, tracer_provider=tp):
        with model_call(payload, allowed_models=["claude-opus-4-6"], env={}, tracer_provider=tp) as call:
            assert call.payload is payload
            call.response(MESSAGE)
        with model_call(payload, allowed_models=["claude-opus-4-6"], env=ON, tracer_provider=tp) as call:
            assert (call.payload["model"], call.payload["max_tokens"]) == ("claude-opus-4-6", 2048)
            call.response({**MESSAGE, "model": "claude-opus-4-6"})
    assert payload == PAYLOAD  # the caller's payload is never changed
    ignored, applied = (s for s in exporter.get_finished_spans() if s.attributes["gen_ai.operation.name"] == "chat")
    assert (ignored.attributes["humax.override.ignored"], ignored.attributes["humax.override.applied"]) == (True, False)
    assert applied.attributes["humax.override.applied"] is True and applied.name == "chat claude-opus-4-6"


@pytest.mark.parametrize("blocked", ["opentelemetry", None])
def test_without_opentelemetry_or_a_tracer_provider_both_helpers_run_unchanged(blocked):
    code = "import sys\n" + (f"sys.modules[{blocked!r}] = None\n" if blocked else "") + (
        "from humax_overrides.anthropic import model_call, tool_call\n"
        "payload = {'model': 'm', 'max_tokens': 1, 'messages': [{'role': 'user', 'content': 'hi'}]}\n"
        "with model_call(payload) as call:\n"
        "    assert call.payload is payload\n"
        "    call.event({'type': 'message_start', 'message': {'usage': {'input_tokens': 1}}})\n"
        "with tool_call('lookup', {'id': 1}) as tool:\n"
        "    if sys.modules.get('opentelemetry') is not None:  # installed, but no tracer provider is set\n"
        "        from opentelemetry import trace\n"
        "        assert not trace.get_current_span().is_recording()\n"
        "    tool.result('ok')\n"
        "print('ran')\n")
    package = pathlib.Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=package)
    assert out.stdout.strip() == "ran"


def test_standin_with_streaming_response_and_batches_with_raw_response(tracing):
    tp, exporter = tracing

    class FakeHttp:
        def __init__(self, chunks):
            self._chunks = chunks

        def iter_bytes(self, chunk_size=None):
            yield from self._chunks

        def read(self):
            return b"".join(self._chunks)

    class FakeRawResponse:
        def __init__(self, parsed, chunks=(), sse=False):
            self._parsed = parsed
            self._is_sse_stream = sse
            self.http_response = FakeHttp(chunks)
            self.headers = {"content-type": "text/event-stream" if sse else "application/json"}

        def parse(self):
            if not self._is_sse_stream:
                return self._parsed
            raw = b"".join(self.http_response.iter_bytes())
            return iter([json.loads(line[5:].lstrip())
                         for line in raw.decode().splitlines() if line.startswith("data:")])

    class FakeManager:
        def __init__(self, resp):
            self._resp = resp

        def __enter__(self):
            return self._resp

        def __exit__(self, *exc):
            return False

    class FakeBatchesRaw:
        @staticmethod
        def create(*, requests, **kw):
            return FakeRawResponse({"id": "msgbatch_fake", "requests_count": len(requests)})

        @staticmethod
        def results(batch_id):
            return FakeRawResponse([{"custom_id": "c1", "result": {"type": "succeeded", "message": MESSAGE}}])

    class FakeBatches:
        with_raw_response = FakeBatchesRaw()

        @staticmethod
        def create(*, requests, **kw):
            return {"id": "msgbatch_fake"}

        @staticmethod
        def results(batch_id):
            return [{"custom_id": "c1", "result": {"type": "succeeded", "message": MESSAGE}}]

    class FakeStreamingMessages:
        @staticmethod
        def create(**params):
            if params.get("stream"):
                sse_bytes = [f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode() for ev in events()]
                return FakeManager(FakeRawResponse(events(), sse_bytes, sse=True))
            return FakeManager(FakeRawResponse(MESSAGE, [json.dumps(MESSAGE).encode()]))

    class FakeMessages:
        batches = FakeBatches()
        with_streaming_response = FakeStreamingMessages()

        @staticmethod
        def create(**params):
            return MESSAGE

    class FakeClient:
        messages = FakeMessages()

    wrapped = wrap(FakeClient(), provider="anthropic", env={}, tracer_provider=tp)
    with wrapped.messages.with_streaming_response.create(**PAYLOAD) as r:
        assert r.parse()["id"] == "msg_1"
    with wrapped.messages.with_streaming_response.create(**{**PAYLOAD, "stream": True}) as r:
        assert [ev["type"] for ev in r.parse()][-1] == "message_stop"

    raw_batch = wrapped.messages.batches.with_raw_response.create(requests=[{"custom_id": "c1", "params": PAYLOAD}])
    assert raw_batch.parse()["id"] == "msgbatch_fake"
    raw_res = wrapped.messages.batches.with_raw_response.results("msgbatch_fake")
    assert list(raw_res.parse())[0]["custom_id"] == "c1"

    spans = exporter.get_finished_spans()
    chat = [s for s in spans if s.attributes.get("gen_ai.operation.name") == "chat"]
    req = [s for s in spans if s.attributes.get("gen_ai.operation.name") == "invoke_agent"]
    assert len(chat) == 3  # 2 streaming_response calls + 1 harvested batch result
    assert len(req) == 1
    assert chat[0].attributes["gen_ai.usage.output_tokens"] == 40
    assert chat[1].attributes["gen_ai.usage.output_tokens"] == 60
    assert chat[2].parent.span_id == req[0].context.span_id


def test_async_context_managers_trace_buffered_streamed_and_tool_calls(tracing):
    tp, exporter = tracing
    stream_payload = {**PAYLOAD, "stream": True}

    async def invoke_tool(args):
        async with tool_call("lookup_invoice", args, call_id="toolu_a", agent_name="invoice-assistant", env={},
                             tracer_provider=tp) as tool:
            await asyncio.sleep(0)
            tool.result({"status": "paid"})

    async def main():
        with tp.get_tracer("agent").start_as_current_span("invoke_agent invoice-assistant"):
            async with model_call(PAYLOAD, agent_name="invoice-assistant", env={}, tracer_provider=tp) as call:
                await asyncio.sleep(0)
                call.response(MESSAGE)
            await asyncio.gather(invoke_tool({"id": "42"}), invoke_tool({"id": "43"}))
            async with model_call(stream_payload, agent_name="invoice-assistant", env={},
                                  tracer_provider=tp) as call:
                call.feed_sse(
                    f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events()
                )

    asyncio.run(main())
    spans = exporter.get_finished_spans()
    [agent] = [s for s in spans if s.name == "invoke_agent invoice-assistant"]
    steps = sorted((s for s in spans if s is not agent), key=lambda s: s.start_time)
    assert [s.name for s in steps] == [
        "chat claude-sonnet-4-6", "execute_tool lookup_invoice", "execute_tool lookup_invoice",
        "chat claude-sonnet-4-6",
    ]
    assert all(s.parent.span_id == agent.context.span_id for s in steps)
    first, tool_a, tool_b, second = steps
    assert tool_a.start_time < tool_b.end_time and tool_b.start_time < tool_a.end_time
    assert (first.attributes["gen_ai.usage.input_tokens"], first.attributes["gen_ai.usage.output_tokens"]) == (2120, 40)
    assert (second.attributes["gen_ai.usage.input_tokens"], second.attributes["gen_ai.usage.output_tokens"]) == (
        2150, 60)
    assert json.loads(second.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == "Invoice 42 is paid."


def test_async_context_managers_propagate_errors_and_stay_fail_open(tracing, monkeypatch):
    tp, exporter = tracing
    secret = "jane@example.com"

    def mask(text):
        return text.replace(secret, "[email]")

    async def fail_both():
        with pytest.raises(ConnectionError):
            async with model_call({**PAYLOAD, "stream": True}, redact=mask, tracer_provider=tp) as call:
                call.sse_line(f'data: {json.dumps(events()[0])}')
                raise ConnectionError(f"stream cut for {secret}")
        with pytest.raises(TimeoutError):
            async with tool_call("lookup_invoice", {"email": secret}, redact=mask, tracer_provider=tp):
                raise TimeoutError(f"tool failed for {secret}")

    asyncio.run(fail_both())
    model_span, tool_span = exporter.get_finished_spans()
    for span in (model_span, tool_span):
        assert span.status.status_code is StatusCode.ERROR
        assert not _span_has_text(span, secret)
        assert "[email]" in span.events[0].attributes["exception.message"]
    assert model_span.attributes["gen_ai.usage.input_tokens"] == 2150

    def broken(self, *args):
        raise RuntimeError("tracing broke")

    async def fail_open():
        with monkeypatch.context() as patch:
            patch.setattr(adapter._Call, "finish", broken)
            patch.setattr(adapter._Call, "fail", broken)
            async with model_call(PAYLOAD, tracer_provider=tp) as call:
                call.response(MESSAGE)
            with pytest.raises(ConnectionError):
                async with model_call(PAYLOAD, tracer_provider=tp):
                    raise ConnectionError("caller error")

    asyncio.run(fail_open())


def test_sse_line_and_feed_sse_handle_crlf_chunks_comments_done_bad_json_and_retries(tracing):
    tp, exporter = tracing
    evs = events(text="Café invoice paid.")

    # Line-by-line str and bytes with CR/CRLF/LF, no space after data:, comments, [DONE], non-dict & bad JSON.
    with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        call.sse_line(b": keep-alive\r\n")
        call.sse_line("")
        call.sse_line("data: {broken json")
        call.sse_line(b"data: 123\r")
        call.sse_line(f"data:{json.dumps(evs[0])}\r\n")
        for ev in evs[1:-1]:
            call.sse_line(f"event: {ev['type']}\n")
            call.sse_line(f"data: {json.dumps(ev)}\r")
        call.sse_line(f"data: {json.dumps(evs[-1])}")
        call.sse_line("data: [DONE]\n")
        call.sse_line(b"data: \xff\xfe")  # invalid UTF-8 + invalid JSON stays fail-open
        call.sse_line(None)  # type: ignore[arg-type]

    # Chunked bytes splitting CRLF (\r | \n), multi-byte UTF-8 ("é"), and multi-line data: events, plus retry.
    raw_retry = "".join([
        'data: {"type": "message_start", "message": {"id": "msg_old", "model": "claude-sonnet-4-6", '
        '"usage": {"input_tokens": 999}}}\r\n\r\n',
        f"event: {evs[0]['type']}\r\ndata: {json.dumps(evs[0])}\r\n\r\n",
        f"data: {json.dumps(evs[1])}\r\n\r\n",
        # Multi-line data: JSON split across two data: lines
        'data: {"type": "content_block_delta", "index": 0,\r\n'
        'data: "delta": {"type": "text_delta", "text": "Café invoice paid."}}\r\n\r\n',
        f"data: {json.dumps(evs[5])}\r\n",
        f"data: {json.dumps(evs[10])}\r\n",
        "data: [DONE]\r\n",
    ]).encode("utf-8")
    # Split right inside "é" (\xc3 | \xa9) and right between \r and \n.
    accent_at = raw_retry.index("é".encode("utf-8")) + 1
    cr_at = raw_retry.index(b"\r\n") + 1
    cuts = sorted({cr_at, accent_at, accent_at + 15})
    chunks = [raw_retry[a:b] for a, b in zip([0, *cuts], [*cuts, None], strict=True)]

    with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        call.feed_sse(chunks)

    # feed_sse on iter_lines-style items with non-SSE junk lines + trailing without newline.
    with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        call.feed_sse([
            "not-an-sse-line",
            f"data: {json.dumps(evs[0])}",
            "data: {invalid",
            f"data: {json.dumps(evs[1])}",
            f"data: {json.dumps(evs[3])}",
            f"data: {json.dumps(evs[4])}",
            f"data: {json.dumps(evs[10])}",
        ])

    # SSE error event marks span ERROR, and stream generator exception propagates while keeping arrived events.
    with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        call.feed_sse([
            f"data: {json.dumps(evs[0])}\n\n",
            'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "Busy"}}\n\n',
        ])

    def failing_lines():
        yield f"data: {json.dumps(evs[0])}"
        raise ConnectionError("socket reset")

    with pytest.raises(ConnectionError, match="socket reset"):
        with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
            call.feed_sse(failing_lines())

    # Empty chunks mid-JSON before the first newline must not flush the incomplete line prematurely.
    with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        call.feed_sse([
            b'data: {"type":"message_start","message":{"id":"m_empty",',
            b"",
            b'"model":"claude-sonnet-4-6","usage":{"input_tokens":12}}}\n\n',
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}\n\n',
        ])

    s_lines, s_chunks, s_iter, s_sse_err, s_conn_err, s_empty = exporter.get_finished_spans()
    for s in (s_lines, s_chunks, s_iter):
        assert s.status.status_code is StatusCode.UNSET
        assert (s.attributes["gen_ai.usage.input_tokens"], s.attributes["gen_ai.usage.output_tokens"]) == (2150, 60)
        assert s.attributes["gen_ai.response.id"] == "msg_2"
        assert json.loads(s.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == "Café invoice paid."
    assert (s_sse_err.status.status_code, s_sse_err.status.description) == (StatusCode.ERROR, "overloaded_error")
    assert (s_conn_err.status.status_code, s_conn_err.status.description) == (StatusCode.ERROR, "ConnectionError")
    assert s_conn_err.attributes["gen_ai.usage.input_tokens"] == 2150
    assert (s_empty.attributes["gen_ai.response.id"], s_empty.attributes["gen_ai.usage.input_tokens"],
            s_empty.attributes["gen_ai.usage.output_tokens"]) == ("m_empty", 12, 5)


def test_response_tap_flushes_eof_without_trailing_blank_line_and_handles_event_error(tracing):
    tp, exporter = tracing
    evs = events()

    class FakeHttp:
        def __init__(self, chunks):
            self._chunks = chunks

        def iter_bytes(self, chunk_size=None):
            yield from self._chunks

        def read(self):
            return b"".join(self._chunks)

    class FakeRawResponse:
        def __init__(self, chunks):
            self._is_sse_stream = True
            self.http_response = FakeHttp(chunks)
            self.headers = {"content-type": "text/event-stream"}

    class FakeManager:
        def __init__(self, chunks):
            self._chunks = chunks

        def __enter__(self):
            return FakeRawResponse(self._chunks)

        def __exit__(self, *exc):
            return False

    def make_client(chunks_seq):
        it = iter(chunks_seq)

        class FakeStreamingMessages:
            @staticmethod
            def create(**params):
                return FakeManager(next(it))

        class FakeMessages:
            with_streaming_response = FakeStreamingMessages()

            @staticmethod
            def create(**params):
                return MESSAGE

        class FakeClient:
            messages = FakeMessages()

        return wrap(FakeClient(), provider="anthropic", env={}, tracer_provider=tp)

    # 1. Final message_delta at EOF with NO trailing newline and NO trailing blank line.
    prefix = "".join(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in evs[:10]).encode()
    tail_no_nl = f"event: message_delta\ndata: {json.dumps(evs[10])}".encode()
    # 2. Final message_delta at EOF with a single trailing newline (no blank line).
    tail_one_nl = tail_no_nl + b"\n"
    # 3. `event: error` frame whose JSON payload omits `"type": "error"` (e.g. `{"type": "rate_limit_error"}`), at EOF.
    err_nonstandard = (
        f"event: message_start\ndata: {json.dumps(evs[0])}\n\n"
        'event: error\ndata: {"type": "rate_limit_error", "message": "Slow down"}'
    ).encode()
    # 4. `event: error` frame with standard Anthropic error payload.
    err_standard = (
        'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "Busy"}}\n\n'
    ).encode()
    # 5. `event: error` frame with plain non-JSON / message-only payload.
    err_plain = b'event: error\ndata: {"message": "gateway error"}\n\n'

    wrapped = make_client([
        [prefix, tail_no_nl],
        [prefix, tail_one_nl],
        [err_nonstandard],
        [err_standard],
        [err_plain],
    ])
    for _ in range(5):
        with wrapped.messages.with_streaming_response.create(**{**PAYLOAD, "stream": True}) as resp:
            b"".join(resp.http_response.iter_bytes())

    s_no_nl, s_one_nl, s_err_nonstd, s_err_std, s_err_plain = exporter.get_finished_spans()
    for span in (s_no_nl, s_one_nl):
        assert span.status.status_code is StatusCode.UNSET
        assert span.attributes["gen_ai.usage.input_tokens"] == 2150
        assert span.attributes["gen_ai.usage.output_tokens"] == 60
        assert span.attributes["gen_ai.response.finish_reasons"] == ("tool_use",)
    assert (s_err_nonstd.status.status_code, s_err_nonstd.status.description) == (StatusCode.ERROR, "rate_limit_error")
    assert s_err_nonstd.attributes["gen_ai.usage.input_tokens"] == 2150
    assert (s_err_std.status.status_code, s_err_std.status.description) == (StatusCode.ERROR, "overloaded_error")
    assert (s_err_plain.status.status_code, s_err_plain.status.description) == (StatusCode.ERROR, "error")


def test_wrapped_stream_and_async_stream_record_otel_error_spans(tracing):
    tp, exporter = tracing
    err_ev = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    stream_events = [*events()[:4], err_ev]

    class FakeSyncClient:
        class messages:
            @staticmethod
            def create(**params):
                return iter(stream_events)

    class FakeAsyncClient:
        class messages:
            @staticmethod
            async def create(**params):
                async def gen():
                    for ev in stream_events:
                        yield ev
                return gen()

    sync_client = wrap(FakeSyncClient(), provider="anthropic", env={}, tracer_provider=tp)
    list(sync_client.messages.create(**{**PAYLOAD, "stream": True}))

    with pytest.raises(ValueError, match="caller failed"):
        with sync_client.messages.create(**{**PAYLOAD, "stream": True}) as s:
            for ev in s:
                if ev["type"] == "content_block_delta":
                    raise ValueError("caller failed")

    async_client = wrap(FakeAsyncClient(), provider="anthropic", env={}, tracer_provider=tp)

    async def run_async():
        s1 = await async_client.messages.create(**{**PAYLOAD, "stream": True})
        _ = [ev async for ev in s1]
        with pytest.raises(ValueError, match="async caller failed"):
            async with await async_client.messages.create(**{**PAYLOAD, "stream": True}) as s2:
                async for ev in s2:
                    if ev["type"] == "content_block_delta":
                        raise ValueError("async caller failed")

    asyncio.run(run_async())

    s_sync_err, s_sync_exc, s_async_err, s_async_exc = exporter.get_finished_spans()
    for span in (s_sync_err, s_async_err):
        assert (span.status.status_code, span.status.description) == (StatusCode.ERROR, "overloaded_error")
        assert span.attributes["gen_ai.usage.input_tokens"] == 2150
    for span in (s_sync_exc, s_async_exc):
        assert (span.status.status_code, span.status.description) == (StatusCode.ERROR, "ValueError")
        assert [e.name for e in span.events] == ["exception"]
        assert span.attributes["gen_ai.usage.input_tokens"] == 2150


def test_afeed_sse_handles_async_lines_chunks_bytes_eof_errors_and_retries(tracing):
    tp, exporter = tracing
    evs = events(text="Café invoice paid.")

    async def aiter(items):
        for item in items:
            await asyncio.sleep(0)
            yield item

    async def failing_aiter():
        yield f"data: {json.dumps(evs[0])}"
        await asyncio.sleep(0)
        raise ConnectionError("async socket reset")

    async def main():
        # 1. Async line-by-line str (like httpx.Response.aiter_lines) ending at EOF without blank line.
        lines = []
        for ev in evs[:-1]:
            lines.append(f"event: {ev['type']}")
            lines.append(f"data: {json.dumps(ev)}")
        async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
            await call.afeed_sse(aiter(lines))

        # 2. Async chunked bytes splitting CRLF, multi-byte UTF-8, multi-line data:, retry, and EOF without newline.
        raw_retry = "".join([
            'data: {"type": "message_start", "message": {"id": "msg_old", "model": "claude-sonnet-4-6", '
            '"usage": {"input_tokens": 999}}}\r\n\r\n',
            f"event: {evs[0]['type']}\r\ndata: {json.dumps(evs[0])}\r\n\r\n",
            f"data: {json.dumps(evs[1])}\r\n\r\n",
            'data: {"type": "content_block_delta", "index": 0,\r\n'
            'data: "delta": {"type": "text_delta", "text": "Café invoice paid."}}\r\n\r\n',
            f"data: {json.dumps(evs[5])}\r\n\r\n",
            f"data: {json.dumps(evs[10])}",  # no trailing newline at EOF
        ]).encode("utf-8")
        accent_at = raw_retry.index("é".encode("utf-8")) + 1
        cr_at = raw_retry.index(b"\r\n") + 1
        cuts = sorted({cr_at, accent_at, accent_at + 17})
        byte_chunks = [raw_retry[a:b] for a, b in zip([0, *cuts], [*cuts, None], strict=True)]
        async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
            await call.afeed_sse(aiter(byte_chunks))

        # 3. Single raw bytes payload, sync iterable fallback, and None (fail-open).
        single_payload = "\n\n".join(f"data: {json.dumps(ev)}" for ev in evs[:11]).encode("utf-8")
        async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
            await call.afeed_sse(None)  # type: ignore[arg-type]
            await call.afeed_sse(single_payload)

        async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
            await call.afeed_sse([f"data: {json.dumps(ev)}" for ev in evs[:11]])

        # 4. Async SSE error event marks span ERROR.
        async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
            await call.afeed_sse(aiter([
                f"data: {json.dumps(evs[0])}\n\n",
                'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "Busy"}}',
            ]))

        # 5. Exception from async iterator propagates while preserving already-arrived events.
        with pytest.raises(ConnectionError, match="async socket reset"):
            async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
                await call.afeed_sse(failing_aiter())

    asyncio.run(main())
    s_lines, s_chunks, s_single, s_sync_fallback, s_err, s_conn = exporter.get_finished_spans()
    for span in (s_lines, s_chunks, s_single, s_sync_fallback):
        assert span.status.status_code is StatusCode.UNSET
        assert (span.attributes["gen_ai.usage.input_tokens"], span.attributes["gen_ai.usage.output_tokens"]) == (
            2150, 60)
        assert span.attributes["gen_ai.response.id"] == "msg_2"
        assert span.attributes["gen_ai.response.finish_reasons"] == ("tool_use",)
        assert json.loads(span.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == "Café invoice paid."
    assert (s_err.status.status_code, s_err.status.description) == (StatusCode.ERROR, "overloaded_error")
    assert s_err.attributes["gen_ai.usage.input_tokens"] == 2150
    assert (s_conn.status.status_code, s_conn.status.description) == (StatusCode.ERROR, "ConnectionError")
    assert s_conn.attributes["gen_ai.usage.input_tokens"] == 2150


def test_feed_sse_and_afeed_sse_preserve_first_event_across_small_and_colon_chunk_boundaries(tracing):
    tp, exporter = tracing
    evs = events(text="Café invoice paid.")

    async def aiter(items):
        for item in items:
            yield item

    # 1. Explicit chunk boundary right before JSON `:` (no newline in chunks 0 or 1), both sync and async.
    first_json = json.dumps(evs[0])
    colon_idx = first_json.index(":")
    colon_chunks = [
        f"data: {first_json[:colon_idx]}".encode(),
        first_json[colon_idx:colon_idx + 12].encode(),
        (first_json[colon_idx + 12:] + "\n\n").encode(),
        f"data: {json.dumps(evs[10])}".encode(),
    ]
    with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
        call.feed_sse(colon_chunks)

    async def run_colon_async():
        async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
            await call.afeed_sse(aiter(colon_chunks))

    asyncio.run(run_colon_async())
    for span in exporter.get_finished_spans():
        assert span.status.status_code is StatusCode.UNSET
        assert span.attributes["gen_ai.response.id"] == "msg_2"
        assert (span.attributes["gen_ai.usage.input_tokens"], span.attributes["gen_ai.usage.output_tokens"]) == (
            2150, 60)
        assert span.attributes["gen_ai.response.finish_reasons"] == ("tool_use",)

    # 2. Small-chunk fuzzing (chunk_size 1..64) for data-first, event-first, and event: error streams.
    data_first = ("".join(f"data: {json.dumps(e)}\n\n" for e in evs[:6]) + f"data: {json.dumps(evs[10])}").encode()
    event_first = (
        "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in evs[:6])
        + f"event: message_delta\ndata: {json.dumps(evs[10])}"
    ).encode()
    err_nonstd = b'event: error\ndata: {"type": "rate_limit_error", "message": "Slow down"}\n\n'
    err_std = b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "Busy"}}'

    async def run_fuzz():
        for raw in (data_first, event_first):
            for size in range(1, 65):
                chunks = [raw[i:i + size] for i in range(0, len(raw), size)]
                exporter.clear()
                with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
                    call.feed_sse(chunks)
                async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
                    await call.afeed_sse(aiter(chunks))
                for span in exporter.get_finished_spans():
                    assert span.status.status_code is StatusCode.UNSET, size
                    assert span.attributes["gen_ai.usage.input_tokens"] == 2150, size
                    assert span.attributes["gen_ai.usage.output_tokens"] == 60, size
                    assert span.attributes["gen_ai.response.finish_reasons"] == ("tool_use",), size
                    assert json.loads(span.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == (
                        "Café invoice paid."
                    ), size

        for raw, expected_desc in ((err_nonstd, "rate_limit_error"), (err_std, "overloaded_error")):
            for size in range(1, 65):
                chunks = [raw[i:i + size] for i in range(0, len(raw), size)]
                exporter.clear()
                with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
                    call.feed_sse(chunks)
                async with model_call({**PAYLOAD, "stream": True}, tracer_provider=tp) as call:
                    await call.afeed_sse(aiter(chunks))
                for span in exporter.get_finished_spans():
                    assert (span.status.status_code, span.status.description) == (
                        StatusCode.ERROR, expected_desc
                    ), (size, expected_desc)

    asyncio.run(run_fuzz())
