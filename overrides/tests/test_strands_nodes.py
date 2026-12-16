"""The Strands receipt model, run inside a real Strands agent with a fake model. No model is called."""
import pytest

strands = pytest.importorskip("strands")

from strands import Agent  # noqa: E402
from strands.models import Model  # noqa: E402

from humax_overrides import ENV_FLAG, CallReceipts, Node, resolve, respond  # noqa: E402
from humax_overrides.strands import node_model  # noqa: E402

ON = {ENV_FLAG: "true"}
NODES = {"researcher": Node("eu.amazon.nova-pro-v1:0", max_tokens=1024),
         "writer": Node("eu.amazon.nova-lite-v1:0", max_tokens=512)}
ALLOWED = ["eu.amazon.nova-lite-v1:0", "eu.amazon.nova-pro-v1:0", "eu.amazon.nova-micro-v1:0"]
BUILT: list[dict] = []


class FakeBedrock(Model):
    """Stands in for BedrockModel: takes its keyword arguments and streams a fixed answer with usage."""

    def __init__(self, **kwargs):
        BUILT.append(kwargs)
        self.config = dict(kwargs)

    def update_config(self, **model_config):
        self.config.update(model_config)

    def get_config(self):
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        yield {"output": None}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        size = 10 * len(messages)
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": f"answer from {self.config['model_id']}"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": size, "outputTokens": 7, "totalTokens": size + 7},
                            "metrics": {"latencyMs": 1}}}


def run(payload):
    BUILT.clear()
    resolved = resolve(payload, env=ON, system_prompt="p", model_id="eu.amazon.nova-lite-v1:0",
                       allowed_models=ALLOWED, nodes=NODES)
    receipts = CallReceipts()
    researcher = Agent(model=node_model(resolved, "researcher", receipts, model_class=FakeBedrock,
                                        region_name="eu-central-1"), callback_handler=None)
    writer = Agent(model=node_model(resolved, "writer", receipts, model_class=FakeBedrock), callback_handler=None)
    notes = str(researcher("find it"))
    answer = str(writer(f"write it from {notes}"))
    return respond(answer, resolved, calls=receipts)


def test_each_strands_model_call_gets_a_receipt_with_its_node_settings():
    out = run({"prompt": "q", "aq_overrides": {"nodes": {"researcher": {"model_id": "eu.amazon.nova-micro-v1:0"}}}})
    assert BUILT == [{"model_id": "eu.amazon.nova-micro-v1:0", "max_tokens": 1024, "region_name": "eu-central-1"},
                     {"model_id": "eu.amazon.nova-lite-v1:0", "max_tokens": 512}]
    assert out["result"].startswith("answer from eu.amazon.nova-lite-v1:0")
    calls = out["aq"]["calls"]
    assert [(c["node"], c["model_id"], c["tokens_in"], c["tokens_out"], c["max_tokens"]) for c in calls] == [
        ("researcher", "eu.amazon.nova-micro-v1:0", 10, 7, 1024),
        ("writer", "eu.amazon.nova-lite-v1:0", 10, 7, 512)]
    assert out["aq"]["nodes"]["researcher"]["overrides_applied"] is True and out["aq"]["overrides_applied"] is True


def test_the_strands_span_of_each_model_call_carries_its_receipt():
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from strands.telemetry import tracer as strands_tracer

    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    original = trace.get_tracer_provider
    trace.get_tracer_provider = lambda: provider
    strands_tracer._tracer_instance = None
    try:
        run({"prompt": "q"})
    finally:
        trace.get_tracer_provider = original
        strands_tracer._tracer_instance = None
    tagged = [s for s in exporter.get_finished_spans() if "aq.call.node" in (s.attributes or {})]
    assert [(s.attributes["aq.call.node"], s.attributes["aq.call.model_id"]) for s in tagged] == [
        ("researcher", "eu.amazon.nova-pro-v1:0"), ("writer", "eu.amazon.nova-lite-v1:0")]
    # The receipt is on Strands' own model span, not a span of its own.
    assert all(s.name != "aq.model_call" for s in tagged)
