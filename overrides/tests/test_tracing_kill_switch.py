"""Tests for the HUMAX_TRACING_DISABLED / AQ_TRACING_DISABLED kill switch in humax-overrides."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import humax_overrides
from humax_overrides import CallReceipts, Skill, anthropic as ov_anthropic, fail_open, strands


@pytest.fixture
def memory() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HUMAX_TRACING_DISABLED", raising=False)
    monkeypatch.delenv("AQ_TRACING_DISABLED", raising=False)


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", " True "])
def test_truthy_values_and_alias_precedence(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", raw)
    assert humax_overrides.ENV_TRACING_DISABLED == "HUMAX_TRACING_DISABLED"
    assert humax_overrides.tracing_disabled() is True

    monkeypatch.delenv("HUMAX_TRACING_DISABLED")
    monkeypatch.setenv("AQ_TRACING_DISABLED", raw)
    assert humax_overrides.tracing_disabled() is True

    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "false")
    assert humax_overrides.tracing_disabled() is False


def test_anthropic_wrap_run_model_call_and_tool_call_skip_spans_when_disabled(
    monkeypatch: pytest.MonkeyPatch, memory: tuple[TracerProvider, InMemorySpanExporter]
) -> None:
    provider, exporter = memory
    calls_made: list[dict[str, Any]] = []

    class FakeMessages:
        def create(self, **kwargs: Any) -> Any:
            calls_made.append(kwargs)
            return SimpleNamespace(
                id="msg_1",
                model=kwargs["model"],
                stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text="hello")],
                usage=SimpleNamespace(input_tokens=10, output_tokens=4),
            )

    class FakeClient:
        def __init__(self) -> None:
            self.messages = FakeMessages()

    # Wrap BEFORE toggling kill switch to verify dynamic runtime enforcement too.
    client = ov_anthropic.wrap(FakeClient(), agent_name="demo", tracer_provider=provider)

    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "1")
    with ov_anthropic.run({"messages": []}, agent_name="demo", tracer_provider=provider) as req:
        resp = client.messages.create(model="claude-sonnet-4-6", max_tokens=64, messages=[{"role": "user", "content": "hi"}])
    assert resp.content[0].text == "hello"
    assert len(calls_made) == 1
    assert req.trace_id is None

    payload = {"model": "claude-sonnet-4-6", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
    with ov_anthropic.model_call(payload, tracer_provider=provider) as call:
        assert call.payload is payload
        call.response({"id": "msg_2", "model": "claude-sonnet-4-6", "content": [{"type": "text", "text": "ok"}],
                       "usage": {"input_tokens": 5, "output_tokens": 2}})
    with ov_anthropic.tool_call("lookup", {"id": "1"}, tracer_provider=provider) as tool:
        tool.result("found")

    assert list(exporter.get_finished_spans()) == []

    # Re-enabling produces spans again on the same wrapped client.
    monkeypatch.delenv("HUMAX_TRACING_DISABLED")
    client.messages.create(model="claude-sonnet-4-6", max_tokens=64, messages=[{"role": "user", "content": "hi again"}])
    assert len(exporter.get_finished_spans()) == 1


def test_call_receipts_record_span_attributes_skills_fail_open_and_strands_skip_spans_when_disabled(
    monkeypatch: pytest.MonkeyPatch, memory: tuple[TracerProvider, InMemorySpanExporter]
) -> None:
    provider, exporter = memory
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "true")

    receipts = CallReceipts()
    receipt = receipts.record("agent", "claude-sonnet-4-6", tokens_in=10, tokens_out=5)
    assert receipt["model_id"] == "claude-sonnet-4-6"
    assert len(receipts.receipts()) == 1

    resolved = humax_overrides.resolve({}, system_prompt="Be brief.", model_id="m1", allowed_models=["m1"])
    attrs = humax_overrides.record_span_attributes(resolved)
    assert attrs["humax.override.model_id"] == "m1"

    body = "Follow policy."
    skill = Skill(
        runtime_ref="policy-v1",
        name="policy",
        version="1",
        sha256=hashlib.sha256(body.encode()).hexdigest(),
        reader=lambda: body,
    )
    assert skill.load() == body

    with provider.get_tracer("test").start_as_current_span("parent") as parent_span:
        assert strands._current_span() is None
        assert fail_open._writable_span(parent_span) is None
        humax_overrides.record_span_attributes(resolved, span=parent_span)
        assert "humax.override.model_id" not in (parent_span.attributes or {})

    # Only the explicit test parent span was created, never an aq.model_call span.
    finished = exporter.get_finished_spans()
    assert [s.name for s in finished] == ["parent"]


def test_openai_agents_describe_agent_respects_explicit_env(
    monkeypatch: pytest.MonkeyPatch, memory: tuple[TracerProvider, InMemorySpanExporter]
) -> None:
    from humax_overrides import openai_agents

    provider, exporter = memory
    monkeypatch.delenv("HUMAX_TRACING_DISABLED", raising=False)
    monkeypatch.delenv("AQ_TRACING_DISABLED", raising=False)

    with provider.get_tracer("test").start_as_current_span("parent") as parent_span:
        res = openai_agents.describe_agent(
            {"aq_describe": True},
            object(),
            allowed_models=["gpt-4o-mini"],
            env={"HUMAX_TRACING_DISABLED": "true"},
        )
        assert res is not None and "aq" in res
        assert "aq.describe" not in (parent_span.attributes or {})

    assert [s.name for s in exporter.get_finished_spans()] == ["parent"]
