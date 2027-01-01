"""Fingerprint span attributes on ``aq_overrides.anthropic.wrap`` and ``run``."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sdk = pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

from humax_overrides.anthropic import run, wrap  # noqa: E402

PROMPT = "You are a health coach.\nWrite the report in German: Größe, Gewicht, Schlaf.\n"
PROMPT_SHA256 = "733046ebe0c3b019bc5bad7eec974a2ba370dd70e16c00637bf4285fda5a2cff"
SCHEMA_SHA256 = "2d4e7abc15622b87c72c339664b131ce2b5ec1642f7aa2c329903e38f1dcbcea"
MODEL_SHA256 = "549e805aef7929e4b269f9af348a3e26eb9eeb3ff65eff3932900545ac3164cf"

FP = {"version": 1, "prompt": PROMPT_SHA256, "output_schema": SCHEMA_SHA256, "model": MODEL_SHA256}
EXPECTED_ATTRS = {
    "aq.fingerprint.version": 1,
    "aq.fingerprint.prompt": PROMPT_SHA256,
    "aq.fingerprint.output_schema": SCHEMA_SHA256,
    "aq.fingerprint.model": MODEL_SHA256,
}

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-5",
    "stop_reason": "end_turn",
    "content": [{"type": "text", "text": "Category: travel"}],
    "usage": {"input_tokens": 50, "output_tokens": 10},
}


class _FakeRawResponse:
    def parse(self) -> dict[str, Any]:
        return MESSAGE


class _FakeStreamManager:
    def __enter__(self) -> Any:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def _current_snapshot_or_none(self) -> dict[str, Any]:
        return MESSAGE


class _FakeBatches:
    def create(self, *, requests: Any, **kwargs: Any) -> dict[str, Any]:
        return {"id": "msgbatch_1"}


class _FakeRawMessages:
    def create(self, **params: Any) -> _FakeRawResponse:
        return _FakeRawResponse()

    def parse(self, **params: Any) -> _FakeRawResponse:
        return _FakeRawResponse()


class _FakeMessages:
    def __init__(self) -> None:
        self.batches = _FakeBatches()
        self.with_raw_response = _FakeRawMessages()

    def create(self, **params: Any) -> dict[str, Any]:
        return MESSAGE

    def parse(self, **params: Any) -> dict[str, Any]:
        return MESSAGE

    def stream(self, **params: Any) -> _FakeStreamManager:
        return _FakeStreamManager()


class _FakeBeta:
    def __init__(self) -> None:
        self.messages = _FakeMessages()


class Anthropic:
    """Stands in for the Anthropic SDK client without importing the ``anthropic`` package."""

    def __init__(self) -> None:
        self.messages = _FakeMessages()
        self.beta = _FakeBeta()

    def copy(self, **kwargs: Any) -> Anthropic:
        return Anthropic()


@pytest.fixture
def tracing():
    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def _fp_attrs(span: Any) -> dict[str, Any]:
    return {k: v for k, v in span.attributes.items() if k.startswith("aq.fingerprint.")}


def test_wrap_sets_fingerprint_attributes_on_model_spans(tracing):
    tp, exporter = tracing
    client = wrap(Anthropic(), tracer_provider=tp, fingerprint=FP)
    call_params = {"model": "claude-sonnet-5-5", "max_tokens": 512, "system": PROMPT,
                   "messages": [{"role": "user", "content": "Hi"}]}

    client.messages.create(**call_params)
    client.messages.parse(**call_params)
    with client.messages.stream(**call_params):
        pass
    client.beta.messages.create(**call_params)
    client.messages.with_raw_response.create(**call_params)
    client.messages.batches.create(requests=[{"custom_id": "req-1", "params": call_params}])

    spans = exporter.get_finished_spans()
    assert len(spans) == 6
    for span in spans:
        attrs = _fp_attrs(span)
        assert attrs == EXPECTED_ATTRS, span.name
        assert type(attrs["aq.fingerprint.version"]) is int
        assert not any("health coach" in str(v) for v in attrs.values())


def test_wrap_with_options_and_copy_keep_fingerprint(tracing):
    tp, exporter = tracing
    client = wrap(Anthropic(), tracer_provider=tp, fingerprint=FP)
    copied = client.with_options(timeout=5)
    copied.messages.create(model="claude-sonnet-5-5", max_tokens=128,
                           messages=[{"role": "user", "content": "Hi"}])
    [span] = exporter.get_finished_spans()
    assert _fp_attrs(span) == EXPECTED_ATTRS


def test_wrap_partial_fingerprint_only_sets_present_parts(tracing):
    tp, exporter = tracing
    client = wrap(Anthropic(), tracer_provider=tp, fingerprint={"version": 1, "prompt": PROMPT_SHA256})
    client.messages.create(model="claude-sonnet-5-5", max_tokens=128,
                           messages=[{"role": "user", "content": "Hi"}])
    [span] = exporter.get_finished_spans()
    assert _fp_attrs(span) == {"aq.fingerprint.version": 1, "aq.fingerprint.prompt": PROMPT_SHA256}


def test_wrap_without_fingerprint_sets_no_fingerprint_attributes(tracing):
    tp, exporter = tracing
    client = wrap(Anthropic(), tracer_provider=tp)
    client.messages.create(model="claude-sonnet-5-5", max_tokens=128,
                           messages=[{"role": "user", "content": "Hi"}])
    [span] = exporter.get_finished_spans()
    assert _fp_attrs(span) == {}


def test_run_sets_fingerprint_attributes_on_agent_span(tracing):
    tp, exporter = tracing
    with run(agent_name="coach", tracer_provider=tp, fingerprint=FP):
        pass
    [span] = exporter.get_finished_spans()
    assert span.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert _fp_attrs(span) == EXPECTED_ATTRS
    assert type(span.attributes["aq.fingerprint.version"]) is int


@pytest.mark.parametrize("bad", [
    "733046eb",
    [("version", 1)],
    {"version": 1},
    {**FP, "checks": {"5c000000-0000-0000-0000-000000000003": PROMPT_SHA256}},
    {**FP, "prompts": PROMPT_SHA256},
    {**FP, PROMPT: PROMPT_SHA256},
    {**FP, "version": 2},
    {**FP, "version": "1"},
    {**FP, "version": 1.0},
    {**FP, "version": True},
    {"prompt": PROMPT_SHA256},
    {"version": 1, "prompt": PROMPT},
    {"version": 1, "prompt": PROMPT_SHA256.upper()},
    {"version": 1, "output_schema": SCHEMA_SHA256[:63]},
    {"version": 1, "model": 5},
])
def test_invalid_fingerprint_is_refused_immediately(tracing, bad):
    tp, _ = tracing
    with pytest.raises(ValueError) as exc:
        wrap(Anthropic(), tracer_provider=tp, fingerprint=bad)
    # Prompt text must never leak into error messages / logs.
    assert "health coach" not in str(exc.value)
    assert "Größe" not in str(exc.value)
    with pytest.raises(ValueError):
        with run(tracer_provider=tp, fingerprint=bad):
            pass


def test_matches_humax_sdk_fingerprint_attributes_byte_for_byte(tracing):
    sibling_root = Path(__file__).resolve().parents[2]
    for candidate in (sibling_root / "aq-sdk", sibling_root / "python"):
        if candidate.is_dir():
            sdk_dir = str(candidate)
            if sdk_dir not in sys.path:
                sys.path.insert(0, sdk_dir)
            break
    try:
        import humax_sdk as humax
    except ImportError as exc:
        pytest.skip(f"humax_sdk unavailable in this Python environment: {exc}")

    schema = {"type": "object", "required": ["sleep", "activity"],
              "properties": {"sleep": {"type": "string"}, "activity": {"type": "number", "minimum": 0.0}}}
    settings = {"temperature": 0.2, "top_p": 1.0, "max_output_tokens": 8192, "stop_sequences": ["END"]}
    fp = humax.fingerprint(prompt=PROMPT, output_schema=schema, model="vertex_ai/gemini-3.8-flash",
                           model_settings=settings)
    expected = humax.fingerprint_attributes(fp)

    tp, exporter = tracing
    client = wrap(Anthropic(), tracer_provider=tp, fingerprint=fp)
    client.messages.create(model="claude-sonnet-5-5", max_tokens=128,
                           messages=[{"role": "user", "content": "Hi"}])
    [span] = exporter.get_finished_spans()
    assert _fp_attrs(span) == expected
