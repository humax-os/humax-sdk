"""The Anthropic SDK adapter, on real SDK clients over a mock transport. No network, no model calls."""
import asyncio
import json
import pathlib
import subprocess
import sys

import pytest

from humax_overrides import OverrideError, anthropic_reasoning_params

anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx2")
sdk = pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

from humax_overrides.anthropic import run, wrap  # noqa: E402

ON = {"AQ_NON_PRODUCTION": "true"}
SYSTEM = "You classify invoices."
MODEL = "claude-sonnet-4-6"
OVERRIDES = {"system_prompt": "You classify invoices strictly.", "model_id": "claude-opus-4-6",
             "max_tokens": 2048, "reasoning_effort": "low"}
USAGE = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 30,
         "cache_creation_input_tokens": 10,
         "cache_creation": {"ephemeral_1h_input_tokens": 4, "ephemeral_5m_input_tokens": 6}}


def message(model=MODEL, text="Category: travel", usage=USAGE, msg_id="msg_1"):
    return {"id": msg_id, "type": "message", "role": "assistant", "model": model, "stop_reason": "end_turn",
            "stop_sequence": None, "content": [{"type": "text", "text": text}], "usage": usage}


def sse(model=MODEL):
    events = [
        ("message_start", {"type": "message_start", "message": {**message(model, usage={
            "input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0}), "content": [], "stop_reason": None}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "Category: "}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "travel"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": {"output_tokens": 12}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


BATCH = {"id": "msgbatch_1", "type": "message_batch", "processing_status": "ended",
         "request_counts": {"processing": 0, "succeeded": 1, "errored": 1, "canceled": 0, "expired": 0},
         "created_at": "2026-11-10T00:00:00Z", "expires_at": "2026-11-11T00:00:00Z", "ended_at": None,
         "archived_at": None, "cancel_initiated_at": None,
         "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results"}


class Server:
    """Answers the SDK like the API would and keeps every request it got."""

    def __init__(self):
        self.requests = []

    def handle(self, request):
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, str(request.url), body))
        path = request.url.path
        if path.endswith("/results"):
            lines = [
                {"custom_id": "doc-1", "result": {"type": "succeeded", "message": message(model="claude-opus-4-6")}},
                {"custom_id": "doc-2", "result": {"type": "errored", "error": {
                    "type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}}},
            ]
            return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode(),
                                  headers={"content-type": "application/binary"})
        if "/batches" in path:
            return httpx.Response(200, json=BATCH)
        # The Claude API sends the model in the body, Vertex AI and Bedrock in the path.
        model = (body or {}).get("model") or path.replace("/models/", "/model/").split("/model/")[-1].split(":")[0]
        model = model.split("/")[0]
        if (body or {}).get("stream") or path.endswith(":streamRawPredict"):
            return httpx.Response(200, content=sse(model).encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=message(model=model))

    @property
    def last_body(self):
        return self.requests[-1][2]


@pytest.fixture
def tracing():
    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def make(kind, server, *, is_async=False, **extra):
    transport = httpx.MockTransport(server.handle)
    http = httpx.AsyncClient(transport=transport) if is_async else httpx.Client(transport=transport)
    common = {"http_client": http, "max_retries": 0, "open_telemetry": False, **extra}
    prefix = "Async" if is_async else ""
    if kind == "anthropic":
        return getattr(anthropic, f"{prefix}Anthropic")(api_key="test-key", **common)
    if kind == "vertex":
        return getattr(anthropic, f"{prefix}AnthropicVertex")(region="europe-west1", project_id="demo-project",
                                                               access_token="test-token", **common)
    return getattr(anthropic, f"{prefix}AnthropicBedrock")(aws_region="eu-central-1", aws_access_key="test-key-id",
                                                            aws_secret_key="test-secret", **common)


def call(client, is_async, **params):
    params = {"model": MODEL, "max_tokens": 512, "system": SYSTEM,
              "messages": [{"role": "user", "content": "Invoice 42: train ticket"}], **params}
    if is_async:
        return asyncio.run(client.messages.create(**params))
    return client.messages.create(**params)


def chat_spans(exporter):
    return [s for s in exporter.get_finished_spans() if s.attributes.get("gen_ai.operation.name") == "chat"]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("kind,provider,region", [("anthropic", "anthropic", None),
                                                  ("vertex", "gcp.vertex_ai", "europe-west1"),
                                                  ("bedrock", "aws.bedrock", "eu-central-1")])
def test_each_client_kind_gets_one_model_span(tracing, kind, provider, region, is_async):
    tp, exporter = tracing
    server = Server()
    client = wrap(make(kind, server, is_async=is_async), agent_name="invoice-classifier", tracer_provider=tp,
                  env={"CLOUD_RUN_EXECUTION": "invoices-job-abc"})
    answer = call(client, is_async)
    assert answer.content[0].text == "Category: travel"
    [span] = chat_spans(exporter)
    a = span.attributes
    assert a["gen_ai.provider.name"] == provider
    assert a.get("cloud.region") == region
    assert a["gen_ai.request.model"] == MODEL and a["gen_ai.response.model"] == MODEL
    assert a["gen_ai.agent.name"] == "invoice-classifier" and a["aq.run_id"] == "invoices-job-abc"
    # Input tokens include cache reads and writes, as the GenAI convention and the SDK count them.
    assert a["gen_ai.usage.input_tokens"] == 140 and a["gen_ai.usage.output_tokens"] == 20
    assert a["gen_ai.usage.cache_read.input_tokens"] == 30
    assert a["gen_ai.usage.cache_creation.input_tokens"] == 10
    assert a["aq.usage.cache_creation.ephemeral_1h_input_tokens"] == 4
    assert a["humax.override.applied"] is False and a["humax.override.model_id"] == MODEL
    assert json.loads(a["gen_ai.system_instructions"]) == [{"type": "text", "content": SYSTEM}]
    assert json.loads(a["gen_ai.input.messages"]) == [
        {"role": "user", "parts": [{"type": "text", "content": "Invoice 42: train ticket"}]}]
    assert json.loads(a["gen_ai.output.messages"]) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "Category: travel"}], "finish_reason": "end_turn"}]
    assert "aq.batch" not in a


def test_the_sdk_span_nests_under_ours_so_tokens_count_once(tracing):
    tp, exporter = tracing
    server = Server()
    client = wrap(make("anthropic", server, open_telemetry={"tracer_provider": tp}), tracer_provider=tp)
    call(client, False)
    ours = chat_spans(exporter)
    sdk_spans = [s for s in exporter.get_finished_spans() if s.name == "anthropic.messages.create"]
    assert len(sdk_spans) == 1
    mine = next(s for s in ours if s.name.startswith("chat "))
    assert sdk_spans[0].parent.span_id == mine.context.span_id


def test_inference_geo_is_the_region_of_a_first_party_call(tracing):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server()), tracer_provider=tp)
    call(client, False, inference_geo="us")
    [span] = chat_spans(exporter)
    assert span.attributes["cloud.region"] == "us"


def test_stream_helper_span_ends_with_the_stream(tracing):
    tp, exporter = tracing
    server = Server()
    client = wrap(make("anthropic", server), tracer_provider=tp)
    with client.messages.stream(model=MODEL, max_tokens=512, messages=[{"role": "user", "content": "hi"}]) as s:
        text = s.get_final_text()
    assert text == "Category: travel"
    [span] = chat_spans(exporter)
    assert span.attributes["gen_ai.usage.output_tokens"] == 12 and span.attributes["gen_ai.usage.input_tokens"] == 100
    assert "Category: travel" in span.attributes["gen_ai.output.messages"]
    assert server.last_body["stream"] is True


def test_async_raw_stream_span_ends_when_read(tracing):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server(), is_async=True), tracer_provider=tp)

    async def main():
        stream = await client.messages.create(model=MODEL, max_tokens=512, stream=True,
                                              messages=[{"role": "user", "content": "hi"}])
        assert chat_spans(exporter) == []  # still open while the stream is read
        return [event.type async for event in stream]

    events = asyncio.run(main())
    assert events[0] == "message_start" and events[-1] == "message_stop"
    [span] = chat_spans(exporter)
    assert span.attributes["gen_ai.usage.output_tokens"] == 12
    assert json.loads(span.attributes["gen_ai.output.messages"])[0]["parts"][0]["content"] == "Category: travel"


def test_async_stream_helper(tracing):
    tp, exporter = tracing
    client = wrap(make("vertex", Server(), is_async=True), tracer_provider=tp)

    async def main():
        async with client.messages.stream(model=MODEL, max_tokens=512,
                                          messages=[{"role": "user", "content": "hi"}]) as s:
            return await s.get_final_text()

    assert asyncio.run(main()) == "Category: travel"
    [span] = chat_spans(exporter)
    assert span.attributes["gen_ai.provider.name"] == "gcp.vertex_ai"
    assert span.attributes["gen_ai.usage.output_tokens"] == 12


class UsageLogger:
    """A customer's own wrapper: logs usage of every call, and is used as `logger.messages.create`."""

    def __init__(self, client):
        self._client = client
        self.logged = []
        self.messages = self

    def create(self, **params):
        result = self._client.messages.create(**params)
        if hasattr(result, "__await__"):
            async def logged():
                answer = await result
                self.logged.append(answer.usage.output_tokens)
                return answer
            return logged()
        self.logged.append(result.usage.output_tokens)
        return result


def test_customer_wrapper_around_the_wrapped_client(tracing):
    tp, exporter = tracing
    logger = UsageLogger(wrap(make("vertex", Server(), is_async=True), tracer_provider=tp))
    asyncio.run(logger.messages.create(model=MODEL, max_tokens=512, messages=[{"role": "user", "content": "x"}]))
    assert logger.logged == [20]
    [span] = chat_spans(exporter)
    assert span.attributes["gen_ai.provider.name"] == "gcp.vertex_ai"


def test_wrapper_around_the_customer_wrapper(tracing):
    tp, exporter = tracing
    server = Server()
    logger = wrap(UsageLogger(make("bedrock", server)), tracer_provider=tp)
    assert isinstance(logger, UsageLogger)
    logger.messages.create(model=MODEL, max_tokens=512, messages=[{"role": "user", "content": "x"}])
    assert logger.logged == [20]
    [span] = chat_spans(exporter)
    # The provider and region come from the SDK client inside the customer's wrapper.
    assert span.attributes["gen_ai.provider.name"] == "aws.bedrock"
    assert span.attributes["cloud.region"] == "eu-central-1"


def test_wrapper_whose_messages_cannot_be_replaced(tracing):
    tp, exporter = tracing

    class Fixed:
        def __init__(self, client):
            self._client = client

        @property
        def messages(self):
            return self._client.messages

        def usage_report(self):
            return "ok"

    wrapped = wrap(Fixed(make("anthropic", Server())), tracer_provider=tp)
    call(wrapped, False)
    assert wrapped.usage_report() == "ok"
    assert len(chat_spans(exporter)) == 1


def test_wrapping_twice_and_with_options_keep_one_wrapper(tracing):
    tp, exporter = tracing
    client = make("anthropic", Server())
    assert wrap(wrap(client, tracer_provider=tp), tracer_provider=tp) is client
    assert isinstance(client, anthropic.Anthropic)
    call(client.with_options(timeout=5.0), False)
    assert len(chat_spans(exporter)) == 1


def test_overrides_apply_only_with_the_non_production_flag(tracing):
    tp, exporter = tracing
    server = Server()
    client = wrap(make("anthropic", server), allowed_models=["claude-opus-4-6"], env=ON, tracer_provider=tp)
    with run({"prompt": "x", "aq_overrides": OVERRIDES}, tracer_provider=tp) as request:
        call(client, False, output_config={"format": {"type": "json_schema", "schema": {"type": "object"}}})
        answer = request.respond("travel")
    sent = server.last_body
    assert sent["system"] == OVERRIDES["system_prompt"] and sent["model"] == "claude-opus-4-6"
    assert sent["max_tokens"] == 2048
    assert sent["thinking"] == {"type": "adaptive"}
    # The effort joins the call's own output_config, which keeps its format.
    assert sent["output_config"] == {"format": {"type": "json_schema", "schema": {"type": "object"}},
                                     "effort": "low"}
    [span] = chat_spans(exporter)
    assert span.attributes["humax.override.applied"] is True
    assert span.attributes["humax.override.model_id"] == "claude-opus-4-6"
    assert span.attributes["humax.override.reasoning_effort"] == "low"
    aq = answer["aq"]
    assert aq["overrides_applied"] is True and aq["model_id"] == "claude-opus-4-6"
    assert aq["max_tokens"] == 2048 and aq["reasoning_effort"] == "low"
    assert aq["calls"][0]["model_id"] == "claude-opus-4-6"
    assert aq["calls"][0]["tokens_in"] is None  # a cached call has no exact receipt price
    agent = next(s for s in exporter.get_finished_spans() if s.attributes.get("gen_ai.operation.name") == "invoke_agent")
    assert span.parent.span_id == agent.context.span_id
    assert aq["trace_id"] == format(agent.context.trace_id, "032x")


def test_a_production_call_is_never_changed(tracing, monkeypatch):
    tp, exporter = tracing
    plain, wrapped = Server(), Server()
    call(make("anthropic", plain), False)
    # Overrides in the payload, the environment and a file, without the flag.
    env = {"AQ_OVERRIDES": "not json", "AQ_OVERRIDES_FILE": "/nowhere/overrides.json"}
    client = wrap(make("anthropic", wrapped), allowed_models=["claude-opus-4-6"], env=env, tracer_provider=tp)
    with run({"aq_overrides": OVERRIDES}, tracer_provider=tp) as request:
        call(client, False)
        answer = request.respond("travel")
    call(client, False)
    assert wrapped.requests[0][2] == plain.last_body == wrapped.requests[1][2]
    spans = chat_spans(exporter)
    assert all(s.attributes["humax.override.ignored"] is True and s.attributes["humax.override.applied"] is False
               for s in spans)
    assert answer["aq"]["overrides_applied"] is False
    assert "AQ_NON_PRODUCTION" in answer["aq"]["overrides_ignored"]


def test_overrides_are_checked_like_every_other_adapter(tracing):
    tp, _ = tracing
    server = Server()
    client = wrap(make("anthropic", server), env=ON, tracer_provider=tp)
    with run({"aq_overrides": {"model_id": "claude-opus-4-6"}}):
        with pytest.raises(OverrideError, match="not allowed"):
            call(client, False)
    with run({"aq_overrides": {"system_promt": "typo"}}):
        with pytest.raises(OverrideError, match="Unknown aq_overrides key"):
            call(client, False)
    with run({"aq_overrides": {"reasoning_effort": "low"}}):
        with pytest.raises(OverrideError, match="temperature"):
            call(client, False, temperature=0.2)
    assert server.requests == []


def test_reasoning_effort_per_claude_model_name():
    adaptive = {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}
    for name in ("claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-5-5", "eu.anthropic.claude-sonnet-4-6",
                 "claude-opus-4-6@20260205", "claude-sonnet-5-6", "claude-opus-5-6", "claude-fable-5-2", "claude-mythos-5-2",
                 "claude-sonnet-5-6@20261228", "global.anthropic.claude-sonnet-5-6"):
        assert anthropic_reasoning_params(name, "high", max_tokens=1024) == adaptive
    budget = {"thinking": {"type": "enabled", "budget_tokens": 4096}}
    for name in ("claude-sonnet-4-5", "claude-sonnet-4-5-20250929", "claude-sonnet-4-5@20250929",
                 "global.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-0", "claude-3-7-sonnet-latest"):
        assert anthropic_reasoning_params(name, "medium", max_tokens=8000) == budget
    with pytest.raises(OverrideError, match="max_tokens above it"):
        anthropic_reasoning_params("claude-haiku-4-5", "medium", max_tokens=4096)
    with pytest.raises(OverrideError, match="does not support"):
        anthropic_reasoning_params("claude-3-5-haiku-20241022", "low", max_tokens=4096)
    with pytest.raises(OverrideError, match="The Claude API rejects top_p"):
        anthropic_reasoning_params("claude-opus-4-6", "low", max_tokens=4096, top_p=0.9)


def test_batch_create_then_harvest_in_another_process(tracing, tmp_path):
    tp, exporter = tracing
    overrides = tmp_path / "run-overrides.json"
    overrides.write_text(json.dumps({"system_prompt": "Batch prompt.", "model_id": "claude-opus-4-6"}))
    env = {**ON, "AQ_OVERRIDES_FILE": str(overrides), "CLOUD_RUN_JOB": "nightly-invoices"}
    server = Server()
    submitter = wrap(make("anthropic", server), allowed_models=["claude-opus-4-6"], env=env, tracer_provider=tp)
    requests = [{"custom_id": f"doc-{i}", "params": {"model": MODEL, "max_tokens": 256, "system": SYSTEM,
                                                      "messages": [{"role": "user", "content": f"Invoice {i}"}]}}
                for i in (1, 2)]
    batch = submitter.messages.batches.create(requests=requests)
    assert batch.id == "msgbatch_1"
    sent = server.requests[0][2]["requests"]
    assert [r["params"]["system"] for r in sent] == ["Batch prompt.", "Batch prompt."]
    assert [r["params"]["model"] for r in sent] == ["claude-opus-4-6"] * 2
    assert requests[0]["params"]["system"] == SYSTEM  # the caller's own list is not changed

    # Later, a separate harvest job with its own client and no shared state.
    harvester = wrap(make("anthropic", Server()), env={"CLOUD_RUN_JOB": "harvest"}, tracer_provider=tp)
    results = list(harvester.messages.batches.results("msgbatch_1"))
    assert [r.custom_id for r in results] == ["doc-1", "doc-2"]

    spans = exporter.get_finished_spans()
    requests_spans = {s.attributes["aq.batch.custom_id"]: s for s in spans
                      if s.attributes.get("gen_ai.operation.name") == "invoke_agent"}
    result_spans = {s.attributes["aq.batch.custom_id"]: s for s in spans
                    if s.attributes.get("gen_ai.operation.name") == "chat"}
    assert set(requests_spans) == set(result_spans) == {"doc-1", "doc-2"}
    for custom_id, request_span in requests_spans.items():
        result_span = result_spans[custom_id]
        assert request_span.parent is None  # each batch request is one answer, the root of its own trace
        assert result_span.context.trace_id == request_span.context.trace_id
        assert result_span.parent.span_id == request_span.context.span_id
        assert request_span.attributes["aq.batch"] is True and result_span.attributes["aq.batch"] is True
        assert request_span.attributes["aq.batch.id"] == "msgbatch_1"
        assert request_span.attributes["humax.override.applied"] is True
        assert request_span.attributes["gen_ai.agent.name"] == "nightly-invoices"
    ok = result_spans["doc-1"].attributes
    assert ok["gen_ai.response.model"] == "claude-opus-4-6" and ok["gen_ai.usage.input_tokens"] == 140
    assert ok["gen_ai.provider.name"] == "anthropic"
    assert result_spans["doc-2"].status.status_code.name == "ERROR"
    assert "gen_ai.usage.input_tokens" not in result_spans["doc-2"].attributes
    assert "Invoice 1" in requests_spans["doc-1"].attributes["gen_ai.input.messages"]


def test_async_batch_and_env_overrides_ignored_in_production(tracing):
    tp, exporter = tracing
    server = Server()
    env = {"AQ_OVERRIDES": json.dumps({"system_prompt": "changed"})}
    # The SDK's Vertex client has no batches, so a batch job on Google Cloud uses the Claude API client.
    client = wrap(make("anthropic", server, is_async=True), env=env, tracer_provider=tp)
    requests = [{"custom_id": "doc-1", "params": {"model": MODEL, "max_tokens": 256, "system": SYSTEM,
                                                  "inference_geo": "eu",
                                                  "messages": [{"role": "user", "content": "Invoice 1"}]}}]

    async def main():
        await client.messages.batches.create(requests=requests)
        return [r async for r in await client.messages.batches.results("msgbatch_1")]

    asyncio.run(main())
    assert server.requests[0][2]["requests"] == requests
    request_span = next(s for s in exporter.get_finished_spans() if s.attributes.get("aq.batch.custom_id") == "doc-1"
                        and s.attributes["gen_ai.operation.name"] == "invoke_agent")
    assert request_span.attributes["humax.override.ignored"] is True
    assert request_span.attributes["cloud.region"] == "eu"
    result_span = next(s for s in exporter.get_finished_spans() if s.attributes.get("aq.batch.custom_id") == "doc-1"
                       and s.attributes["gen_ai.operation.name"] == "chat")
    assert result_span.parent.span_id == request_span.context.span_id


def test_customer_redaction_runs_before_export(tracing):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server()), redact=lambda text: text.replace("42", "[id]"), tracer_provider=tp)
    call(client, False)
    [span] = chat_spans(exporter)
    assert "Invoice [id]" in span.attributes["gen_ai.input.messages"]
    assert "42" not in span.attributes["gen_ai.input.messages"]

    def broken(text):
        raise RuntimeError("redaction service down")

    exporter.clear()
    client = wrap(make("anthropic", Server()), redact=broken, tracer_provider=tp)
    call(client, False)
    [span] = chat_spans(exporter)
    assert span.attributes["aq.redaction.failed"] is True
    assert not any(k in span.attributes for k in
                   ("gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.system_instructions"))
    assert span.attributes["gen_ai.usage.output_tokens"] == 20


TOOL = {"name": "lookup_invoice", "description": "Reads one invoice.",
        "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}
IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8tc2VjcmV0"}}


def test_a_request_the_span_does_not_carry_in_full_says_so_with_kinds_and_counts_only(tracing):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server()), tracer_provider=tp)
    call(client, False, tools=anthropic.NOT_GIVEN, tool_choice=anthropic.NOT_GIVEN)
    [span] = chat_spans(exporter)
    assert "aq.content.not_recorded" not in span.attributes  # text only, so the span carries all of it

    exporter.clear()
    document = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "Private note"}}
    # One tool has a field the recorded form would lose, so no tool definition is recorded.
    call(client, False, tools=[TOOL, {**TOOL, "name": "second_tool", "strict": True}],
         tool_choice={"type": "tool", "name": "lookup_invoice"},
         messages=[{"role": "user", "content": [{"type": "text", "text": "Read this invoice"}, IMAGE, document]},
                   {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup_invoice",
                                                      "input": {"id": "42"}}]},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                                 "content": [{"type": "text", "text": "Total 12"}, IMAGE]}]}])
    [span] = chat_spans(exporter)
    assert json.loads(span.attributes["aq.content.not_recorded"]) == {
        "document": 1, "image": 2, "tool_choice": 1, "tools": 2}
    assert "Read this invoice" in span.attributes["gen_ai.input.messages"]  # what can be recorded still is
    assert "gen_ai.tool.definitions" not in span.attributes and "aq.content.tools_recorded" not in span.attributes
    exported = json.dumps(dict(span.attributes), default=str)
    assert not any(secret in exported for secret in ("aGVsbG8tc2VjcmV0", "Private note", "second_tool"))


def test_a_batch_request_says_what_its_span_does_not_carry(tracing):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server()), tracer_provider=tp)
    client.messages.batches.create(requests=[
        {"custom_id": "doc-1", "params": {"model": MODEL, "max_tokens": 256, "tools": [TOOL],
                                          "messages": [{"role": "user", "content": [IMAGE]}]}},
        {"custom_id": "doc-2", "params": {"model": MODEL, "max_tokens": 256,
                                          "messages": [{"role": "user", "content": "Invoice 2"}]}}])
    spans = {s.attributes["aq.batch.custom_id"]: s.attributes for s in exporter.get_finished_spans()
             if s.attributes.get("gen_ai.operation.name") == "invoke_agent"}
    assert json.loads(spans["doc-1"]["aq.content.not_recorded"]) == {"image": 1}
    assert spans["doc-1"]["aq.content.tools_recorded"] == 1  # the span carries the tool definition
    assert json.loads(spans["doc-1"]["gen_ai.tool.definitions"])[0]["name"] == "lookup_invoice"
    assert "gen_ai.input.messages" not in spans["doc-1"]  # an image only, so no message could be recorded
    assert "aq.content.not_recorded" not in spans["doc-2"] and "aq.content.tools_recorded" not in spans["doc-2"]


def test_a_failed_call_ends_its_span_with_the_error(tracing):
    tp, exporter = tracing
    transport = httpx.MockTransport(lambda request: httpx.Response(529, json={
        "type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}))
    client = wrap(anthropic.Anthropic(api_key="k", max_retries=0, open_telemetry=False,
                                      http_client=httpx.Client(transport=transport)), tracer_provider=tp)
    with pytest.raises(anthropic.APIStatusError):
        call(client, False)
    [span] = chat_spans(exporter)
    assert span.status.status_code.name == "ERROR"


def test_importing_aq_overrides_does_not_need_anthropic():
    code = ("import sys; sys.modules['anthropic'] = None; sys.modules['opentelemetry'] = None\n"
            "import humax_overrides, humax_overrides.anthropic as a\n"
            "class Fake:\n"
            "    class messages:\n"
            "        @staticmethod\n"
            "        def create(**k): return {'usage': {'input_tokens': 1, 'output_tokens': 1}}\n"
            "client = a.wrap(Fake())\n"
            "print(client.messages.create(model='m', max_tokens=1, messages=[])['usage']['output_tokens'])\n")
    package = pathlib.Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=package)
    assert out.stdout.strip() == "1"


# ── The other call forms: parse, client.beta.messages and with_raw_response ──

PARAMS = {"model": MODEL, "max_tokens": 512, "system": SYSTEM,
          "messages": [{"role": "user", "content": "Invoice 42: train ticket"}]}
# Each traced call form besides messages.create, and whether the caller gets the SDK's raw response from it.
FORMS = {
    "messages.parse": (lambda c: c.messages.parse, False),
    "beta.messages.create": (lambda c: c.beta.messages.create, False),
    "beta.messages.parse": (lambda c: c.beta.messages.parse, False),
    "messages.with_raw_response.create": (lambda c: c.messages.with_raw_response.create, True),
    "with_raw_response.messages.create": (lambda c: c.with_raw_response.messages.create, True),
    "beta.messages.with_raw_response.create": (lambda c: c.beta.messages.with_raw_response.create, True),
    "beta.messages.with_raw_response.parse": (lambda c: c.beta.messages.with_raw_response.parse, True),
    "beta.with_raw_response.messages.create": (lambda c: c.beta.with_raw_response.messages.create, True),
    "with_raw_response.beta.messages.create": (lambda c: c.with_raw_response.beta.messages.create, True),
}


def send(client, form, is_async, **params):
    """One call through a call form. Returns the message, read from the raw response when the form gives one."""
    method, raw = FORMS[form]
    params = {**PARAMS, **params}

    async def main():
        result = await method(client)(**params)
        return await result.parse() if raw else result

    if is_async:
        return asyncio.run(main())
    result = method(client)(**params)
    return result.parse() if raw else result


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("form", list(FORMS))
def test_each_call_form_gets_the_span_of_messages_create(tracing, form, is_async):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server(), is_async=is_async), agent_name="invoice-classifier", tracer_provider=tp)
    call(client, is_async)
    [expected] = chat_spans(exporter)
    exporter.clear()
    answer = send(client, form, is_async)
    assert answer.content[0].text == "Category: travel"  # the caller's own read of a raw response still works
    [span] = chat_spans(exporter)
    assert span.name == expected.name and dict(span.attributes) == dict(expected.attributes)
    assert span.attributes["gen_ai.usage.input_tokens"] == 140 and span.attributes["gen_ai.usage.output_tokens"] == 20
    assert "Category: travel" in span.attributes["gen_ai.output.messages"]


@pytest.mark.parametrize("kind,provider", [("vertex", "gcp.vertex_ai"), ("bedrock", "aws.bedrock")])
def test_a_beta_call_on_a_cloud_client_keeps_its_provider(tracing, kind, provider):
    tp, exporter = tracing
    client = wrap(make(kind, Server()), tracer_provider=tp)
    client.beta.messages.create(**PARAMS)
    [span] = chat_spans(exporter)
    assert span.attributes["gen_ai.provider.name"] == provider and span.attributes["gen_ai.usage.output_tokens"] == 20


@pytest.mark.parametrize("form", list(FORMS))
def test_overrides_apply_on_each_call_form_and_only_with_the_flag(tracing, form):
    tp, exporter = tracing
    plain, production, server = Server(), Server(), Server()
    send(make("anthropic", plain), form, False)
    client = wrap(make("anthropic", production), allowed_models=["claude-opus-4-6"], tracer_provider=tp)
    with run({"aq_overrides": OVERRIDES}, tracer_provider=tp):
        send(client, form, False)
    assert production.requests == plain.requests  # a production call is never changed
    [span] = chat_spans(exporter)
    assert span.attributes["humax.override.ignored"] is True and span.attributes["humax.override.applied"] is False

    exporter.clear()
    client = wrap(make("anthropic", server), allowed_models=["claude-opus-4-6"], env=ON, tracer_provider=tp)
    with run({"aq_overrides": OVERRIDES}, tracer_provider=tp):
        send(client, form, False)
    sent = server.last_body
    assert sent["system"] == OVERRIDES["system_prompt"] and sent["model"] == "claude-opus-4-6"
    assert sent["max_tokens"] == 2048 and sent["output_config"] == {"effort": "low"}
    [span] = chat_spans(exporter)
    assert span.attributes["humax.override.applied"] is True
    assert span.attributes["humax.override.model_id"] == "claude-opus-4-6"


@pytest.mark.parametrize("is_async", [False, True])
def test_beta_streams_are_traced_like_the_stable_ones(tracing, is_async):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server(), is_async=is_async), tracer_provider=tp)
    params = {"model": MODEL, "max_tokens": 512, "messages": [{"role": "user", "content": "hi"}]}

    def main():
        with client.beta.messages.stream(**params) as s:
            text = s.get_final_text()
        return text, [event.type for event in client.beta.messages.create(stream=True, **params)]

    async def amain():
        async with client.beta.messages.stream(**params) as s:
            text = await s.get_final_text()
        return text, [event.type async for event in await client.beta.messages.create(stream=True, **params)]

    text, events = asyncio.run(amain()) if is_async else main()
    assert text == "Category: travel" and events[0] == "message_start" and events[-1] == "message_stop"
    spans = chat_spans(exporter)
    assert len(spans) == 2  # the stream helper, then the raw stream
    for span in spans:
        assert span.attributes["gen_ai.usage.output_tokens"] == 12
        assert "Category: travel" in span.attributes["gen_ai.output.messages"]


def test_with_options_keeps_the_beta_wrapper(tracing):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server()), tracer_provider=tp)
    client.with_options(timeout=5.0).beta.messages.create(**PARAMS)
    assert len(chat_spans(exporter)) == 1


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("form", ["messages.with_raw_response.create", "with_raw_response.messages.create",
                                  "beta.messages.with_raw_response.create"])
def test_a_raw_response_that_streams_reaches_the_caller_as_the_sdk_made_it(tracing, form, is_async):
    tp, exporter = tracing
    server = Server()
    client = wrap(make("anthropic", server, is_async=is_async), allowed_models=["claude-opus-4-6"], env=ON,
                  tracer_provider=tp)
    create = FORMS[form][0](client)

    def main():
        response = create(stream=True, **PARAMS)
        return response, [event.type for event in response.parse()]

    async def amain():
        response = await create(stream=True, **PARAMS)
        return response, [event.type async for event in await response.parse()]

    with run({"aq_overrides": OVERRIDES}, tracer_provider=tp):
        response, events = asyncio.run(amain()) if is_async else main()
    assert type(response) is (anthropic.AsyncAPIResponse if is_async else anthropic.APIResponse)
    assert events[0] == "message_start" and events[-1] == "message_stop"
    assert server.last_body["stream"] is True and server.last_body["system"] == OVERRIDES["system_prompt"]
    # Only the caller reads the stream, so the span has the request and the override, not the tokens or the answer.
    [span] = chat_spans(exporter)
    assert span.attributes["humax.override.applied"] is True and "gen_ai.input.messages" in span.attributes
    assert "gen_ai.usage.output_tokens" not in span.attributes and "gen_ai.output.messages" not in span.attributes


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_a_streaming_response_reaches_the_caller_as_the_sdk_made_it(tracing, stream, is_async):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server(), is_async=is_async), tracer_provider=tp)
    params = {**PARAMS, "stream": True} if stream else PARAMS

    def main():
        with client.with_streaming_response.messages.create(**params) as response:
            return response, b"".join(response.iter_bytes())

    async def amain():
        async with client.with_streaming_response.messages.create(**params) as response:
            return response, b"".join([chunk async for chunk in response.iter_bytes()])

    response, body = asyncio.run(amain()) if is_async else main()
    assert type(response) is (anthropic.AsyncAPIResponse if is_async else anthropic.APIResponse)
    assert b"travel" in body
    [span] = chat_spans(exporter)
    assert "gen_ai.usage.output_tokens" not in span.attributes


class Overloaded(Server):
    def handle(self, request):
        return httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error",
                                                                     "message": "Overloaded"}})


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("form", list(FORMS))
def test_a_failed_call_on_each_call_form_ends_its_span_with_the_error(tracing, form, is_async):
    tp, exporter = tracing
    client = wrap(make("anthropic", Overloaded(), is_async=is_async), tracer_provider=tp)
    with pytest.raises(anthropic.APIStatusError):
        send(client, form, is_async)
    [span] = chat_spans(exporter)
    assert span.status.status_code.name == "ERROR"


class Unreadable(Server):
    def handle(self, request):
        return httpx.Response(200, content=b"not json", headers={"content-type": "application/json"})


@pytest.mark.parametrize("is_async", [False, True])
def test_a_raw_response_the_wrapper_cannot_read_still_reaches_the_caller(tracing, is_async):
    tp, exporter = tracing
    client = wrap(make("anthropic", Unreadable(), is_async=is_async), tracer_provider=tp)
    create = client.messages.with_raw_response.create
    response = asyncio.run(create(**PARAMS)) if is_async else create(**PARAMS)
    assert response.http_response.content == b"not json"
    [span] = chat_spans(exporter)  # the span ends without the answer. Tracing never stops a model call.
    assert "gen_ai.usage.output_tokens" not in span.attributes and "gen_ai.output.messages" not in span.attributes


def test_a_customer_wrapper_that_passes_beta_through_is_traced(tracing):
    tp, exporter = tracing

    class Fixed:
        def __init__(self, client):
            self._client = client

        @property
        def messages(self):
            return self._client.messages

        @property
        def beta(self):
            return self._client.beta

    wrapped = wrap(Fixed(make("anthropic", Server())), tracer_provider=tp)
    wrapped.beta.messages.create(**PARAMS)
    assert len(chat_spans(exporter)) == 1


def test_a_beta_that_cannot_be_wrapped_leaves_the_client_working(tracing):
    tp, exporter = tracing

    class Beta:
        messages = property(lambda self: object())  # cannot be replaced

    class Logger(UsageLogger):
        beta = Beta()

    logger = wrap(Logger(make("anthropic", Server())), tracer_provider=tp)
    logger.messages.create(model=MODEL, max_tokens=512, messages=[{"role": "user", "content": "x"}])
    assert logger.logged == [20] and len(chat_spans(exporter)) == 1


# ── Tool definitions on the span ──────────────────────────────────────────

DEFINITION = {"type": "function", "name": "lookup_invoice", "description": "Reads one invoice.",
              "parameters": TOOL["input_schema"]}


def test_plain_tool_definitions_are_recorded_with_a_mark(tracing):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server()), tracer_provider=tp)
    second = {"name": "second_tool", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}
    call(client, False, tools=[TOOL, second])
    [span] = chat_spans(exporter)
    assert json.loads(span.attributes["gen_ai.tool.definitions"]) == [
        DEFINITION, {"type": "function", "name": "second_tool", "parameters": {"type": "object"}}]
    assert span.attributes["aq.content.tools_recorded"] == 2
    assert "aq.content.not_recorded" not in span.attributes  # the span carries all of the request

    exporter.clear()
    call(client, False, tools=(TOOL,), tool_choice={"type": "any"})
    [span] = chat_spans(exporter)
    assert span.attributes["aq.content.tools_recorded"] == 1
    assert json.loads(span.attributes["aq.content.not_recorded"]) == {"tool_choice": 1}  # still not recorded


@pytest.mark.parametrize("tools", [
    [TOOL, {"type": "web_search_20250305", "name": "web_search"}],  # a server tool
    [TOOL, {**TOOL, "name": "second_tool", "input_examples": [{"id": "42"}]}],  # a field the recorded form loses
    [{**TOOL, "description": "x" * 750_000}],  # too large for one attribute
    [{"name": "lookup_invoice"}],  # no input schema
])
def test_tool_definitions_are_recorded_in_full_or_not_at_all(tracing, tools):
    tp, exporter = tracing
    server = Server()
    client = wrap(make("anthropic", server), tracer_provider=tp)
    call(client, False, tools=tools)
    [span] = chat_spans(exporter)
    assert "gen_ai.tool.definitions" not in span.attributes and "aq.content.tools_recorded" not in span.attributes
    assert json.loads(span.attributes["aq.content.not_recorded"]) == {"tools": len(tools)}
    assert server.last_body["tools"] == tools  # the call itself is not changed


def test_tools_that_can_be_read_only_once_are_left_for_the_call(tracing):
    tp, exporter = tracing
    server = Server()
    client = wrap(make("anthropic", server), tracer_provider=tp)
    call(client, False, tools=(tool for tool in [TOOL]))
    assert server.last_body["tools"] == [TOOL]
    [span] = chat_spans(exporter)
    assert "gen_ai.tool.definitions" not in span.attributes
    assert json.loads(span.attributes["aq.content.not_recorded"]) == {"tools": 1}


def test_customer_redaction_runs_on_tool_definitions(tracing):
    tp, exporter = tracing

    def one(redact):
        exporter.clear()
        call(wrap(make("anthropic", Server()), redact=redact, tracer_provider=tp), False, tools=[TOOL])
        [span] = chat_spans(exporter)
        return span.attributes

    a = one(lambda text: text.replace("Reads one invoice.", "[masked]"))
    assert json.loads(a["gen_ai.tool.definitions"]) == [{**DEFINITION, "description": "[masked]"}]
    assert a["aq.content.tools_recorded"] == 1 and "aq.content.not_recorded" not in a

    # A redaction that leaves the definitions out, renames a tool or breaks the JSON: nothing is recorded.
    for redact in (lambda text: None if "input_schema" in text or "parameters" in text else text,
                   lambda text: text.replace("lookup_invoice", "lookup"),
                   lambda text: text.replace('"parameters":{', '"parameters":')):
        a = one(redact)
        assert "gen_ai.tool.definitions" not in a and "aq.content.tools_recorded" not in a
        assert json.loads(a["aq.content.not_recorded"]) == {"tools": 1}
        assert "gen_ai.input.messages" in a

    def broken(text):
        if "parameters" in text:
            raise RuntimeError("redaction service down")
        return text

    a = one(broken)  # a redaction error on the definitions leaves no content at all on the span
    assert a["aq.redaction.failed"] is True and json.loads(a["aq.content.not_recorded"]) == {"tools": 1}
    assert not any(k in a for k in ("gen_ai.tool.definitions", "aq.content.tools_recorded", "gen_ai.input.messages",
                                    "gen_ai.system_instructions"))


def test_a_beta_request_with_mcp_servers_says_so_with_a_count_only(tracing):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server()), tracer_provider=tp)
    client.beta.messages.create(**PARAMS, mcp_servers=[{"type": "url", "url": "https://example.com/private-mcp",
                                                        "name": "docs"}])
    [span] = chat_spans(exporter)
    assert json.loads(span.attributes["aq.content.not_recorded"]) == {"mcp_servers": 1}
    assert "private-mcp" not in json.dumps(dict(span.attributes), default=str)


class JsonServer(Server):
    """Answers with JSON text, so the SDK's parse can read the structured output."""

    def handle(self, request):
        response = super().handle(request)
        body = json.loads(response.content)
        body["content"] = [{"type": "text", "text": '{"category": "travel"}'}]
        return httpx.Response(200, json=body)


@pytest.mark.parametrize("form", ["messages.parse", "beta.messages.parse", "beta.messages.with_raw_response.parse"])
def test_a_structured_output_format_says_so_so_the_replay_never_drops_the_schema(tracing, form):
    from pydantic import BaseModel

    class Invoice(BaseModel):
        category: str

    tp, exporter = tracing
    client = wrap(make("anthropic", JsonServer()), tracer_provider=tp)
    method, raw = FORMS[form]
    result = method(client)(**PARAMS, output_format=Invoice)
    parsed = result.parse() if raw else result
    assert parsed.parsed_output.category == "travel"
    [span] = chat_spans(exporter)
    assert json.loads(span.attributes["aq.content.not_recorded"]) == {"output_format": 1}


def test_an_output_config_format_says_so_and_an_effort_alone_does_not(tracing):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server()), tracer_provider=tp)
    call(client, False, output_config={"format": {"type": "json_schema", "schema": {"type": "object"}}})
    [span] = chat_spans(exporter)
    assert json.loads(span.attributes["aq.content.not_recorded"]) == {"output_format": 1}
    exporter.clear()
    call(client, False, output_config={"effort": "low"})
    [span] = chat_spans(exporter)
    assert "aq.content.not_recorded" not in span.attributes


def tool_sse():
    events = [
        ("message_start", {"type": "message_start", "message": {
            **message(usage={"input_tokens": 9, "output_tokens": 1}), "content": [], "stop_reason": None}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {
            "type": "tool_use", "id": "toolu_1", "name": "lookup_invoice", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "input_json_delta", "partial_json": '{"id": "42"}'}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                           "usage": {"output_tokens": 7}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


class ToolServer(Server):
    """Asks for one tool call, and answers with text once a request holds the tool result."""

    def handle(self, request):
        body = json.loads(request.content)
        self.requests.append((request.method, str(request.url), body))
        assert len(self.requests) <= 4, "the tool loop did not end"
        answered = any(isinstance(m["content"], list) and any(b.get("type") == "tool_result" for b in m["content"])
                       for m in body["messages"])
        if body.get("stream"):
            return httpx.Response(200, content=(sse() if answered else tool_sse()).encode(),
                                  headers={"content-type": "text/event-stream"})
        if answered:
            return httpx.Response(200, json=message())
        return httpx.Response(200, json={**message(), "stop_reason": "tool_use", "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "lookup_invoice", "input": {"id": "42"}}]})


@pytest.mark.parametrize("is_async,stream,extra", [(False, False, {}), (False, True, {}), (True, False, {}),
                                                   (True, True, {}), (False, False, {"thread": False})])
def test_the_sdk_tool_runner_is_traced_turn_by_turn(tracing, is_async, stream, extra):
    tp, exporter = tracing
    server = ToolServer()
    client = wrap(make("anthropic", server, is_async=is_async), tracer_provider=tp)
    params = {"model": MODEL, "max_tokens": 512, "messages": [{"role": "user", "content": "Invoice 42"}], **extra}
    if stream:
        params["stream"] = True

    def lookup_invoice(id: str) -> str:
        """Reads one invoice."""
        return "Total 12"

    async def lookup_invoice_async(id: str) -> str:
        """Reads one invoice."""
        return "Total 12"

    def main():
        runner = client.beta.messages.tool_runner(tools=[anthropic.beta_tool(lookup_invoice)], **params)
        return [turn.get_final_message() if stream else turn for turn in runner][-1]

    async def amain():
        tool = anthropic.beta_async_tool(lookup_invoice_async, name="lookup_invoice")
        runner = client.beta.messages.tool_runner(tools=[tool], **params)
        return [await turn.get_final_message() if stream else turn async for turn in runner][-1]

    final = asyncio.run(amain()) if is_async else main()
    assert final.content[0].text == "Category: travel"
    first, second = (s.attributes for s in chat_spans(exporter))
    assert len(server.requests) == 2
    [definition] = json.loads(first["gen_ai.tool.definitions"])
    assert definition == {"type": "function", "name": "lookup_invoice", "description": "Reads one invoice.",
                          "parameters": server.requests[0][2]["tools"][0]["input_schema"]}
    assert first["aq.content.tools_recorded"] == 1 and "aq.content.not_recorded" not in first
    assert json.loads(first["gen_ai.output.messages"])[0]["parts"][0]["name"] == "lookup_invoice"
    assert '"response": "Total 12"' in second["gen_ai.input.messages"]
    if extra:  # the classic loop sends the whole conversation and the tools again
        assert second["aq.content.tools_recorded"] == 1 and "aq.content.not_recorded" not in second
    else:  # the API holds the thread, so the span of the second request does not carry all the model was sent
        assert json.loads(second["aq.content.not_recorded"]) == {"thread": 1}
        assert "aq.content.tools_recorded" not in second


@pytest.mark.parametrize("is_async", [False, True])
def test_wrapped_sdk_and_http_errors_redact_exception_details(tracing, is_async):
    tp, exporter = tracing
    secret = "jane@example.com"

    def mask(text):
        return text.replace(secret, "[email]")

    class ErrorServer(Server):
        def __init__(self, kind):
            super().__init__()
            self.kind = kind

        def handle(self, request):
            if self.kind == "http_transport":
                raise httpx.ConnectError(f"proxy error for {secret}", request=request)
            return httpx.Response(400, json={
                "type": "error", "error": {"type": "invalid_request_error", "message": f"bad email {secret}"}})

    for err_kind, exc_type in (("sdk_status", anthropic.BadRequestError),
                               ("http_transport", anthropic.APIConnectionError)):
        exporter.clear()
        client = wrap(make("anthropic", ErrorServer(err_kind), is_async=is_async), redact=mask, tracer_provider=tp)
        with pytest.raises(exc_type):
            call(client, is_async, messages=[{"role": "user", "content": f"Check {secret}"}])
        [span] = chat_spans(exporter)
        assert secret not in json.dumps(dict(span.attributes), default=str)
        assert "aq.redaction.failed" not in span.attributes
        [event] = span.events
        assert event.name == "exception"
        assert secret not in json.dumps(dict(event.attributes), default=str)
        assert "[email]" in event.attributes["exception.stacktrace"]
        if err_kind == "sdk_status":
            assert "[email]" in event.attributes["exception.message"]

    def fail_on_error(text):
        if secret in text:
            raise RuntimeError("redaction service down")
        return text

    exporter.clear()
    client = wrap(make("anthropic", ErrorServer("sdk_status"), is_async=is_async), redact=fail_on_error,
                  tracer_provider=tp)
    with pytest.raises(anthropic.BadRequestError):
        call(client, is_async, messages=[{"role": "user", "content": "Check invoice 42"}])
    [span] = chat_spans(exporter)
    assert span.attributes["aq.redaction.failed"] is True
    [event] = span.events
    assert event.name == "exception"
    assert secret not in json.dumps(dict(event.attributes), default=str)
    assert "exception.message" not in event.attributes
    assert "exception.stacktrace" not in event.attributes


def test_wrapped_stream_and_batch_errors_redact_exception_details(tracing):
    tp, exporter = tracing
    secret = "jane@example.com"

    def mask(text):
        return text.replace(secret, "[email]")

    class FailingStreamServer(Server):
        def handle(self, request):
            if "/batches" in request.url.path:
                return httpx.Response(400, json={
                    "type": "error", "error": {"type": "invalid_request_error", "message": f"batch {secret}"}})
            raise httpx.ReadError(f"stream dropped for {secret}", request=request)

    client = wrap(make("anthropic", FailingStreamServer()), redact=mask, tracer_provider=tp)
    with pytest.raises(anthropic.APIConnectionError):
        with client.messages.stream(**PARAMS):
            pass
    [stream_span] = chat_spans(exporter)
    [stream_event] = stream_span.events
    assert secret not in json.dumps(dict(stream_event.attributes), default=str)
    assert "[email]" in stream_event.attributes["exception.stacktrace"]

    exporter.clear()
    with pytest.raises(anthropic.BadRequestError):
        client.messages.batches.create(requests=[{"custom_id": "c1", "params": PARAMS}])
    [batch_span] = exporter.get_finished_spans()
    [batch_event] = batch_span.events
    assert secret not in json.dumps(dict(batch_event.attributes), default=str)
    assert "[email]" in batch_event.attributes["exception.message"]

    def broken(text):
        raise RuntimeError("redaction service down")

    exporter.clear()
    broken_client = wrap(make("anthropic", FailingStreamServer()), redact=broken, tracer_provider=tp)
    with pytest.raises(anthropic.BadRequestError):
        broken_client.messages.batches.create(requests=[{"custom_id": "c1", "params": PARAMS}])
    [broken_batch] = exporter.get_finished_spans()
    assert broken_batch.attributes["aq.redaction.failed"] is True
    [broken_event] = broken_batch.events
    assert "exception.message" not in broken_event.attributes and "exception.stacktrace" not in broken_event.attributes


@pytest.mark.parametrize("is_async", [False, True])
def test_routing_with_real_sdk_client_keeps_system_max_tokens_and_with_options(tracing, is_async):
    from humax_overrides import CallReceipts, resolve, respond
    from humax_overrides.anthropic import route

    class NoCacheServer(Server):
        def handle(self, request):
            resp = super().handle(request)
            body = json.loads(resp.content)
            body["usage"] = {"input_tokens": 100, "output_tokens": 20,
                             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
            return httpx.Response(200, json=body)

    tp, exporter = tracing
    server = NoCacheServer()
    sdk_client = make("anthropic", server, is_async=is_async)
    wrapped_sdk = wrap(sdk_client, agent_name="router-bot", tracer_provider=tp)

    resolved = resolve(
        {"prompt": "hi", "aq_overrides": {"routing": {
            "mode": "strong_first_stepdown",
            "cheap_model_id": "claude-haiku-4-5",
            "strong_model_id": MODEL,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        system_prompt="STATIC PROMPT", model_id=MODEL,
        allowed_models=[MODEL, "claude-haiku-4-5"], max_tokens=1024,
        provider="anthropic", routing_modes=["strong_first_stepdown"], env=ON,
    )
    receipts = CallReceipts()

    def run_sync(client, prompt):
        derived = client.with_options(timeout=30.0)
        assert derived.timeout == 30.0
        derived.messages.create(model=MODEL, max_tokens=200, system="Call 0 system",
                                messages=[{"role": "user", "content": prompt}])
        derived.copy(max_retries=0).messages.create(model=MODEL, max_tokens=120,
                                                    messages=[{"role": "user", "content": "follow up"}])
        return "ok"

    async def run_async(client, prompt):
        derived = client.with_options(timeout=30.0)
        assert derived.timeout == 30.0
        await derived.messages.create(model=MODEL, max_tokens=200, system="Call 0 system",
                                      messages=[{"role": "user", "content": prompt}])
        await derived.copy(max_retries=0).messages.create(model=MODEL, max_tokens=120,
                                                          messages=[{"role": "user", "content": "follow up"}])
        return "ok"

    if is_async:
        result, routed = asyncio.run(route(resolved, receipts, run_async, "hi", client=wrapped_sdk))
    else:
        result, routed = route(resolved, receipts, run_sync, "hi", client=wrapped_sdk)

    out = respond(result, resolved, calls=receipts, routed=routed)
    assert out["aq"]["routing"]["stepdown_turn"] == 1
    assert out["aq"]["routing"]["answered_by"] == "claude-haiku-4-5"
    assert [(r[2]["model"], r[2].get("system"), r[2]["max_tokens"]) for r in server.requests] == [
        (MODEL, "Call 0 system", 200),
        ("claude-haiku-4-5", None, 120),
    ]
    assert [(c["model_id"], c["max_tokens"]) for c in out["aq"]["calls"]] == [
        (MODEL, 200),
        ("claude-haiku-4-5", 120),
    ]
    assert len(chat_spans(exporter)) == 2


# ── messages.with_streaming_response and batches.with_raw_response ─────────


class _StreamErrorServer(Server):
    def handle(self, request):
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, str(request.url), body))
        events = sse().split("\n\n")[:-1]
        events[-2] = 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"boom"}}'
        payload = "\n\n".join(events[:-1]) + "\n\n"
        return httpx.Response(200, content=payload.encode(), headers={"content-type": "text/event-stream"})


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("access", ["one-shot prefix", "cached prefix", "cached full read"])
def test_streaming_response_partial_iteration(tracing, is_async, stream, access):
    content_type = "text/event-stream" if stream else "application/json"
    payload = (sse() if stream else json.dumps(message())).encode()

    class ResponseServer(Server):
        def handle(self, request):
            if access == "one-shot prefix":
                return httpx.Response(200, stream=httpx.ByteStream(payload), headers={"content-type": content_type})
            return httpx.Response(200, content=payload, headers={"content-type": content_type})

    tp, exporter = tracing
    client = wrap(make("anthropic", ResponseServer(), is_async=is_async), tracer_provider=tp)
    manager = client.messages.with_streaming_response.create(**PARAMS, stream=stream)

    def read():
        with manager as response:
            chunks = response.iter_bytes(chunk_size=11)
            assert next(chunks) == payload[:11]
            if access == "cached full read":
                assert response.read() == payload
                assert b"".join(response.iter_bytes(chunk_size=7)) == payload
            chunks.close()
            if access == "one-shot prefix":
                with pytest.raises(anthropic.AnthropicError, match="already been streamed"):
                    response.read()

    async def aread():
        async with manager as response:
            chunks = response.iter_bytes(chunk_size=11)
            assert await anext(chunks) == payload[:11]
            if access == "cached full read":
                pending = [response.http_response.aread() for _ in range(2)]
                assert await asyncio.gather(*pending) == [payload, payload]
                assert b"".join([part async for part in response.iter_bytes(chunk_size=7)]) == payload
            await chunks.aclose()
            if access == "one-shot prefix":
                with pytest.raises(anthropic.AnthropicError, match="already been streamed"):
                    await response.read()

    asyncio.run(aread()) if is_async else read()
    [span] = chat_spans(exporter)
    attrs = span.attributes
    if access == "cached full read":
        assert attrs["gen_ai.response.model"] == MODEL
        assert attrs["gen_ai.usage.input_tokens"] == (100 if stream else 140)
        assert attrs["gen_ai.usage.output_tokens"] == (12 if stream else 20)
        parts = json.loads(attrs["gen_ai.output.messages"])[0]["parts"]
        assert parts == [{"type": "text", "content": "Category: travel"}]
    else:
        assert "gen_ai.response.model" not in attrs
        assert "gen_ai.usage.input_tokens" not in attrs
        assert "gen_ai.usage.output_tokens" not in attrs


def test_streaming_response_over_capture_limit_keeps_usage_unknown(tracing, monkeypatch):
    from humax_overrides import anthropic as adapter

    tp, exporter = tracing
    client = wrap(make("anthropic", Server()), tracer_provider=tp)
    monkeypatch.setattr(adapter, "MAX_CONTENT_CHARS", 60)
    with client.messages.with_streaming_response.create(**PARAMS) as response:
        raw = response.read()
        assert len(raw) > adapter.MAX_CONTENT_CHARS * 4
        assert json.loads(raw) == message()
    [span] = chat_spans(exporter)
    assert "gen_ai.usage.input_tokens" not in span.attributes
    assert "gen_ai.usage.output_tokens" not in span.attributes


@pytest.mark.parametrize("mode", ["complete", "eof_without_blank_line", "truncated"])
@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r"])
def test_streaming_response_joins_sse_data_lines_before_decoding(tracing, mode, newline):
    payload = sse().replace(', "message":', ',\ndata: "message":', 1).encode()
    if mode == "eof_without_blank_line":
        payload = payload.split(b"\n\n", 1)[0] + b"\n"
    elif mode == "truncated":
        payload = b"\n".join(payload.split(b"\n")[:2]) + b"\n"
    payload = payload.replace(b"\n", newline)

    class BytewiseStream(httpx.SyncByteStream):
        def __iter__(self):
            for byte in payload:
                yield bytes([byte])

    class MultilineServer(Server):
        def handle(self, request):
            return httpx.Response(200, stream=BytewiseStream(), headers={"content-type": "text/event-stream"})

    tp, exporter = tracing
    client = wrap(make("anthropic", MultilineServer()), tracer_provider=tp)
    with client.messages.with_streaming_response.create(**PARAMS, stream=True) as response:
        if mode == "complete":
            assert [event.type for event in response.parse()] == [
                "message_start", "content_block_start", "content_block_delta", "content_block_delta",
                "content_block_stop", "message_delta", "message_stop",
            ]
        else:
            assert b"".join(response.iter_bytes()) == payload
    [span] = chat_spans(exporter)
    if mode == "complete":
        assert span.attributes["gen_ai.response.model"] == MODEL
        assert span.attributes["gen_ai.usage.input_tokens"] == 100
        assert span.attributes["gen_ai.usage.output_tokens"] == 12
    elif mode == "eof_without_blank_line":
        assert span.attributes["gen_ai.response.model"] == MODEL
        assert span.attributes["gen_ai.usage.input_tokens"] == 100
        assert span.attributes["gen_ai.usage.output_tokens"] == 1
    else:
        assert "gen_ai.response.model" not in span.attributes
        assert "gen_ai.usage.input_tokens" not in span.attributes
        assert "gen_ai.usage.output_tokens" not in span.attributes


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_messages_with_streaming_response_traces_reads_and_respects_flag(tracing, stream, is_async):
    tp, exporter = tracing
    plain, prod, staging = Server(), Server(), Server()
    params = {**PARAMS, "stream": True} if stream else PARAMS

    def run_parse(c):
        with c.messages.with_streaming_response.create(**params) as response:
            assert type(response) is anthropic.APIResponse
            parsed = response.parse()
            if stream:
                events_seen = [ev.type for ev in parsed]
                return response, events_seen
            return response, parsed.content[0].text

    async def arun_parse(c):
        async with c.messages.with_streaming_response.create(**params) as response:
            assert type(response) is anthropic.AsyncAPIResponse
            parsed = await response.parse()
            if stream:
                events_seen = [ev.type async for ev in parsed]
                return response, events_seen
            return response, parsed.content[0].text

    plain_client = make("anthropic", plain, is_async=is_async)
    prod_client = wrap(make("anthropic", prod, is_async=is_async), allowed_models=["claude-opus-4-6"],
                       tracer_provider=tp)
    with run({"aq_overrides": OVERRIDES}, tracer_provider=tp):
        asyncio.run(arun_parse(plain_client)) if is_async else run_parse(plain_client)
        res, out = asyncio.run(arun_parse(prod_client)) if is_async else run_parse(prod_client)

    assert prod.requests == plain.requests  # R3: zero payload mutation without AQ_NON_PRODUCTION
    if stream:
        assert out[0] == "message_start" and out[-1] == "message_stop"
    else:
        assert out == "Category: travel"
    [span] = chat_spans(exporter)
    assert span.attributes["humax.override.ignored"] is True
    assert span.attributes["gen_ai.usage.output_tokens"] == (12 if stream else 20)
    assert "Category: travel" in span.attributes["gen_ai.output.messages"]

    # Raw byte iteration (iter_bytes) & beta.messages.with_streaming_response & overrides with AQ_NON_PRODUCTION.
    exporter.clear()
    staging_client = wrap(make("anthropic", staging, is_async=is_async), allowed_models=["claude-opus-4-6"],
                          env=ON, tracer_provider=tp)

    def run_bytes():
        with staging_client.beta.messages.with_streaming_response.create(**params) as response:
            assert type(response) is anthropic.APIResponse
            return b"".join(response.iter_bytes(chunk_size=7))

    async def arun_bytes():
        async with staging_client.beta.messages.with_streaming_response.create(**params) as response:
            assert type(response) is anthropic.AsyncAPIResponse
            return b"".join([chunk async for chunk in response.iter_bytes(chunk_size=7)])

    with run({"aq_overrides": OVERRIDES}, tracer_provider=tp):
        raw_bytes = asyncio.run(arun_bytes()) if is_async else run_bytes()

    assert b"travel" in raw_bytes
    assert staging.last_body["model"] == "claude-opus-4-6" and staging.last_body["system"] == OVERRIDES["system_prompt"]
    [beta_span] = chat_spans(exporter)
    assert beta_span.attributes["humax.override.applied"] is True
    assert beta_span.attributes["gen_ai.usage.output_tokens"] == (12 if stream else 20)
    assert "Category: travel" in beta_span.attributes["gen_ai.output.messages"]


@pytest.mark.parametrize("is_async", [False, True])
def test_messages_with_streaming_response_handles_early_break_unread_and_errors(tracing, is_async):
    tp, exporter = tracing
    client = wrap(make("anthropic", Server(), is_async=is_async), tracer_provider=tp)

    # 1. Early break while streaming ends cleanly (no ERROR status), capturing partial message.
    def break_early():
        with client.messages.with_streaming_response.create(stream=True, **PARAMS) as response:
            for ev in response.parse():
                if ev.type == "message_start":
                    break

    async def abreak_early():
        async with client.messages.with_streaming_response.create(stream=True, **PARAMS) as response:
            async for ev in await response.parse():
                if ev.type == "message_start":
                    break

    asyncio.run(abreak_early()) if is_async else break_early()
    [early] = chat_spans(exporter)
    assert early.status.status_code.name != "ERROR"
    assert early.attributes["gen_ai.usage.input_tokens"] == 100

    # 2. Entering context manager without reading does not drain stream or fail span.
    exporter.clear()

    def unread():
        with client.messages.with_streaming_response.create(stream=True, **PARAMS) as response:
            return response.status_code

    async def aunread():
        async with client.messages.with_streaming_response.create(stream=True, **PARAMS) as response:
            return response.status_code

    status = asyncio.run(aunread()) if is_async else unread()
    assert status == 200
    [unconsumed] = chat_spans(exporter)
    assert unconsumed.status.status_code.name != "ERROR"
    assert "gen_ai.usage.output_tokens" not in unconsumed.attributes

    # 3. HTTP status error & SSE mid-stream error both end the span with ERROR.
    exporter.clear()
    err_client = wrap(make("anthropic", Overloaded(), is_async=is_async), tracer_provider=tp)
    with pytest.raises(anthropic.APIStatusError):
        if is_async:
            async def afail():
                async with err_client.messages.with_streaming_response.create(**PARAMS):
                    pass
            asyncio.run(afail())
        else:
            with err_client.messages.with_streaming_response.create(**PARAMS):
                pass
    [http_err_span] = chat_spans(exporter)
    assert http_err_span.status.status_code.name == "ERROR"

    exporter.clear()
    sse_err_client = wrap(make("anthropic", _StreamErrorServer(), is_async=is_async), tracer_provider=tp)

    def read_sse_err():
        with sse_err_client.messages.with_streaming_response.create(stream=True, **PARAMS) as response:
            try:
                list(response.parse())
            except Exception:
                pass

    async def aread_sse_err():
        async with sse_err_client.messages.with_streaming_response.create(stream=True, **PARAMS) as response:
            try:
                [x async for x in await response.parse()]
            except Exception:
                pass

    asyncio.run(aread_sse_err()) if is_async else read_sse_err()
    [sse_err_span] = chat_spans(exporter)
    assert sse_err_span.status.status_code.name == "ERROR"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("via", [
    "batches.with_raw_response",
    "messages.with_raw_response.batches",
    "with_raw_response.messages.batches",
    "beta.messages.batches.with_raw_response",
])
def test_batches_with_raw_response_emits_request_spans_and_joins_results(tracing, is_async, via):
    tp, exporter = tracing
    plain, prod, server = Server(), Server(), Server()
    env = {"AQ_OVERRIDES": json.dumps({"system_prompt": "Batch prompt.", "model_id": "claude-opus-4-6"}), **ON}
    reqs = [{"custom_id": f"doc-{i}", "params": {"model": MODEL, "max_tokens": 256, "system": SYSTEM,
                                                 "tools": [TOOL] if i == 1 else [],
                                                 "messages": [{"role": "user", "content": f"Invoice {i}"}]}}
            for i in (1, 2)]

    def pick_batches(c):
        if via == "batches.with_raw_response":
            return c.messages.batches.with_raw_response
        if via == "messages.with_raw_response.batches":
            return c.messages.with_raw_response.batches
        if via == "with_raw_response.messages.batches":
            return c.with_raw_response.messages.batches
        return c.beta.messages.batches.with_raw_response

    # R3: production call with AQ_NON_PRODUCTION off mutates zero batch requests.
    prod_client = wrap(make("anthropic", prod, is_async=is_async), allowed_models=["claude-opus-4-6"],
                       env={"AQ_OVERRIDES": env["AQ_OVERRIDES"]}, tracer_provider=tp)
    plain_client = make("anthropic", plain, is_async=is_async)
    with run({"aq_overrides": {"model_id": "claude-opus-4-6"}}, tracer_provider=tp):
        if is_async:
            asyncio.run(pick_batches(plain_client).create(requests=reqs))
            asyncio.run(pick_batches(prod_client).create(requests=reqs))
        else:
            pick_batches(plain_client).create(requests=reqs)
            pick_batches(prod_client).create(requests=reqs)
    assert prod.requests[0][2]["requests"] == plain.requests[0][2]["requests"]

    # With AQ_NON_PRODUCTION=true: exact raw APIResponse returned, batch spans joined via _batch_ids.
    exporter.clear()
    submitter = wrap(make("anthropic", server, is_async=is_async), allowed_models=["claude-opus-4-6"], env=env,
                     agent_name="raw-batch", tracer_provider=tp)
    harvester = wrap(make("anthropic", Server(), is_async=is_async), env={"CLOUD_RUN_JOB": "harvest"},
                     tracer_provider=tp)

    async def arun_batch():
        raw_create = await pick_batches(submitter).create(requests=reqs)
        assert type(raw_create) is anthropic.AsyncAPIResponse
        batch = await raw_create.parse()
        assert batch.id == "msgbatch_1" and (await raw_create.json())["id"] == "msgbatch_1"
        raw_results = await pick_batches(harvester).results("msgbatch_1")
        assert type(raw_results) is anthropic.AsyncAPIResponse
        decoder = await raw_results.parse()
        return [r async for r in decoder]

    def run_batch():
        raw_create = pick_batches(submitter).create(requests=reqs)
        assert type(raw_create) is anthropic.APIResponse
        batch = raw_create.parse()
        assert batch.id == "msgbatch_1" and raw_create.json()["id"] == "msgbatch_1"
        raw_results = pick_batches(harvester).results("msgbatch_1")
        assert type(raw_results) is anthropic.APIResponse
        return list(raw_results.parse())

    items = asyncio.run(arun_batch()) if is_async else run_batch()
    assert [r.custom_id for r in items] == ["doc-1", "doc-2"]
    spans = exporter.get_finished_spans()
    req_spans = {s.attributes["aq.batch.custom_id"]: s for s in spans
                 if s.attributes.get("gen_ai.operation.name") == "invoke_agent"}
    res_spans = {s.attributes["aq.batch.custom_id"]: s for s in spans
                 if s.attributes.get("gen_ai.operation.name") == "chat"}
    assert set(req_spans) == set(res_spans) == {"doc-1", "doc-2"}
    for cid, req_span in req_spans.items():
        res_span = res_spans[cid]
        assert res_span.context.trace_id == req_span.context.trace_id
        assert res_span.parent.span_id == req_span.context.span_id
        assert req_span.attributes["aq.batch"] is True
        assert req_span.attributes["aq.batch.id"] == "msgbatch_1"
        assert req_span.attributes["humax.override.applied"] is True
    assert req_spans["doc-1"].attributes["aq.content.tools_recorded"] == 1
    assert json.loads(req_spans["doc-1"].attributes["gen_ai.tool.definitions"])[0]["name"] == "lookup_invoice"
    assert res_spans["doc-2"].status.status_code.name == "ERROR"
    assert res_spans["doc-2"].attributes["aq.batch.result"] == "errored"

    # Error when submitting via batches.with_raw_response emits an ERROR span and re-raises unchanged.
    exporter.clear()
    err_client = wrap(make("anthropic", Overloaded(), is_async=is_async), tracer_provider=tp)
    with pytest.raises(anthropic.APIStatusError):
        if is_async:
            asyncio.run(pick_batches(err_client).create(requests=reqs))
        else:
            pick_batches(err_client).create(requests=reqs)
    [err_span] = exporter.get_finished_spans()
    assert err_span.name == "anthropic.batch.create" and err_span.status.status_code.name == "ERROR"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("reader", ["read", "text", "json"])
def test_messages_with_streaming_response_unbuffered_stream_read_no_double_feed(tracing, is_async, reader):
    class UnbufferedServer(Server):
        def handle(self, request):
            payload = json.dumps(message()).encode()

            class SyncStream(httpx.SyncByteStream):
                def __iter__(self):
                    yield payload[:17]
                    yield payload[17:]

            class AsyncStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield payload[:17]
                    yield payload[17:]

            stream = AsyncStream() if is_async else SyncStream()
            return httpx.Response(200, stream=stream, headers={"content-type": "application/json"})

    tp, exporter = tracing
    client = wrap(make("anthropic", UnbufferedServer(), is_async=is_async), tracer_provider=tp)

    def run_sync():
        with client.messages.with_streaming_response.create(**PARAMS) as response:
            if reader == "read":
                data = json.loads(response.read())
            elif reader == "text":
                data = json.loads(response.text())
            else:
                data = response.json()
            assert b"".join(response.iter_bytes())
            return data

    async def run_async():
        async with client.messages.with_streaming_response.create(**PARAMS) as response:
            if reader == "read":
                data = json.loads(await response.read())
            elif reader == "text":
                data = json.loads(await response.text())
            else:
                data = await response.json()
            assert b"".join([c async for c in response.iter_bytes()])
            return data

    data = asyncio.run(run_async()) if is_async else run_sync()
    assert data["id"] == "msg_1"
    [span] = chat_spans(exporter)
    assert span.attributes["gen_ai.usage.input_tokens"] == 140
    assert span.attributes["gen_ai.usage.output_tokens"] == 20
    assert "Category: travel" in span.attributes["gen_ai.output.messages"]
