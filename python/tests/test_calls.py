"""``humax.model_call`` and ``humax.tool_call`` are the helpers of ``humax_overrides.anthropic``, loaded when used."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import humax_sdk as humax
import pytest
from humax_sdk import HumaxError
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

PACKAGES = Path(__file__).resolve().parents[2]
# The overrides package sits next to this one as a sibling directory.
OVERRIDES = PACKAGES / ("aq-overrides" if (PACKAGES / "aq-overrides").is_dir() else "overrides")


def test_the_helpers_trace_through_humax_overrides(monkeypatch):
    monkeypatch.syspath_prepend(str(OVERRIDES))
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    payload = {"model": "claude-sonnet-4-6", "max_tokens": 64, "messages": [{"role": "user", "content": "Hi"}]}
    with humax.model_call(payload, agent_name="invoice-assistant", tracer_provider=provider) as call:
        assert call.payload is payload
        call.response({"id": "msg_1", "model": "claude-sonnet-4-6", "stop_reason": "end_turn",
                       "content": [{"type": "text", "text": "Hello"}],
                       "usage": {"input_tokens": 9, "output_tokens": 2}})
    with humax.tool_call("lookup", {"id": "42"}, call_id="toolu_1", tracer_provider=provider) as tool:
        tool.result("found")
    model, tool_span = exporter.get_finished_spans()
    assert (model.name, model.attributes["gen_ai.usage.input_tokens"], model.attributes["gen_ai.agent.name"]) == (
        "chat claude-sonnet-4-6", 9, "invoice-assistant")
    assert (tool_span.name, tool_span.attributes["gen_ai.tool.call.id"],
            tool_span.attributes["gen_ai.tool.call.result"]) == ("execute_tool lookup", "toolu_1", "found")
    assert {"model_call", "tool_call"} <= set(humax.__all__)


def test_async_context_managers_and_sse_helpers_work_through_humax_sdk(monkeypatch):
    monkeypatch.syspath_prepend(str(OVERRIDES))
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    payload = {"model": "claude-sonnet-4-6", "max_tokens": 64, "stream": True,
               "messages": [{"role": "user", "content": "Hi"}]}
    sse_lines = [
        "event: message_start",
        'data: {"type": "message_start", "message": {"id": "msg_a", "model": "claude-sonnet-4-6", '
        '"usage": {"input_tokens": 11, "cache_read_input_tokens": 5}}}',
        "",
        'data: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}',
        'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi!"}}',
        'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}}',
        "data: [DONE]",
    ]

    async def run():
        async with humax.model_call(payload, agent_name="invoice-assistant", tracer_provider=provider) as call:
            call.feed_sse(sse_lines)
        async with humax.tool_call("lookup", {"id": "42"}, call_id="toolu_2", tracer_provider=provider) as tool:
            tool.result({"paid": True})

    asyncio.run(run())
    model, tool_span = exporter.get_finished_spans()
    assert model.attributes["gen_ai.usage.input_tokens"] == 16
    assert model.attributes["gen_ai.usage.output_tokens"] == 4
    assert json.loads(model.attributes["gen_ai.output.messages"])[0]["parts"] == [{"type": "text", "content": "Hi!"}]
    assert (tool_span.name, tool_span.attributes["gen_ai.tool.call.id"],
            tool_span.attributes["gen_ai.tool.call.result"]) == ("execute_tool lookup", "toolu_2", '{"paid": true}')


@pytest.mark.parametrize("helper", [lambda: humax.model_call({"model": "m"}), lambda: humax.tool_call("lookup", {})])
def test_without_humax_overrides_the_helpers_say_how_to_install_it(monkeypatch, helper):
    monkeypatch.setitem(sys.modules, "humax_overrides.anthropic", None)
    with pytest.raises(HumaxError, match="Copy the humax_overrides folder") as raised:
        helper()
    assert "pip install" not in str(raised.value)  # the guides copy the folder
