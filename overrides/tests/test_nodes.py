"""Per-node overrides and per-call receipts (contract version 6)."""
import importlib
import json

import pytest

from humax_overrides import (
    ENV_FLAG, CallReceipts, Node, NodeSettings, OverrideError, describe, record_span_attributes, resolve, respond,
)

ON = {ENV_FLAG: "true"}
ALLOWED = ["eu.amazon.nova-lite-v1:0", "eu.amazon.nova-pro-v1:0", "eu.amazon.nova-micro-v1:0",
           "eu.amazon.nova-2-lite-v1:0"]
NODES = {"researcher": Node("eu.amazon.nova-pro-v1:0", max_tokens=1024),
         "writer": Node("eu.amazon.nova-lite-v1:0", max_tokens=512, temperature=0.2)}
DEFAULTS = {"system_prompt": "p", "model_id": "eu.amazon.nova-lite-v1:0", "allowed_models": ALLOWED, "nodes": NODES}


class FakeSpan:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value


def test_nodes_keep_their_own_settings_without_overrides():
    r = resolve({"prompt": "x"}, env=ON, **DEFAULTS)
    assert r.node("researcher") == NodeSettings("researcher", "eu.amazon.nova-pro-v1:0", max_tokens=1024)
    assert r.node("writer").temperature == 0.2 and not r.overrides_applied
    assert r.aq()["nodes"] == {
        "researcher": {"model_id": "eu.amazon.nova-pro-v1:0", "max_tokens": 1024, "reasoning_effort": None,
                       "overrides_applied": False},
        "writer": {"model_id": "eu.amazon.nova-lite-v1:0", "max_tokens": 512, "reasoning_effort": None,
                   "overrides_applied": False}}
    with pytest.raises(KeyError):
        r.node("planner")


def test_an_agent_without_nodes_reports_no_nodes():
    r = resolve({"prompt": "x"}, env=ON, system_prompt="p", model_id="eu.amazon.nova-lite-v1:0", allowed_models=ALLOWED)
    assert r.nodes is None and "nodes" not in r.aq() and "humax.override.nodes" not in r.span_attributes()


def test_one_node_changes_and_the_other_stays():
    r = resolve({"prompt": "x", "aq_overrides": {"nodes": {"researcher": {"model_id": "eu.amazon.nova-micro-v1:0",
                                                                          "max_tokens": 300}}}},
                env=ON, **DEFAULTS)
    assert r.overrides_applied and r.model_id == "eu.amazon.nova-lite-v1:0"
    assert r.node("researcher").model_id == "eu.amazon.nova-micro-v1:0" and r.node("researcher").max_tokens == 300
    assert r.node("researcher").overrides_applied and not r.node("writer").overrides_applied
    assert r.node("writer").bedrock_model_kwargs() == {"model_id": "eu.amazon.nova-lite-v1:0", "max_tokens": 512,
                                                      "temperature": 0.2}
    attributes = record_span_attributes(r, FakeSpan())
    assert json.loads(attributes["humax.override.nodes"])["researcher"]["model_id"] == "eu.amazon.nova-micro-v1:0"


def test_node_reasoning_effort_builds_the_node_field():
    r = resolve({"aq_overrides": {"nodes": {"researcher": {"model_id": "eu.amazon.nova-2-lite-v1:0",
                                                           "reasoning_effort": "low"}}}}, env=ON, **DEFAULTS)
    kwargs = r.node("researcher").bedrock_model_kwargs()
    assert kwargs["additional_request_fields"]["reasoningConfig"]["maxReasoningEffort"] == "low"
    assert r.aq()["nodes"]["researcher"]["reasoning_effort"] == "low"


@pytest.mark.parametrize("nodes,message", [
    ({"planner": {"model_id": "eu.amazon.nova-micro-v1:0"}}, "Unknown node planner .*researcher, writer"),
    ({"researcher": {"model_id": "us.anthropic.claude-opus"}}, "not allowed"),
    ({"researcher": {"max_tokens": 0}}, "nodes.researcher.max_tokens"),
    ({"researcher": {"max_tokens": True}}, "nodes.researcher.max_tokens"),
    ({"researcher": {"temperature": 0.5}}, "Unknown key temperature"),
    ({"researcher": {}}, "must set model_id"),
    ({"researcher": "eu.amazon.nova-micro-v1:0"}, "must set model_id"),
    ({"writer": {"reasoning_effort": "low"}}, "does not support reasoning_effort"),
    ([], "must be an object"),
    ({}, "must be an object"),
])
def test_bad_node_overrides_are_refused(nodes, message):
    with pytest.raises(OverrideError, match=message):
        resolve({"aq_overrides": {"nodes": nodes}}, env=ON, **DEFAULTS)


def test_an_agent_without_nodes_refuses_node_overrides():
    with pytest.raises(OverrideError, match="has no nodes"):
        resolve({"aq_overrides": {"nodes": {"researcher": {"max_tokens": 10}}}}, env=ON, system_prompt="p",
                model_id="eu.amazon.nova-lite-v1:0", allowed_models=ALLOWED)


def test_production_ignores_node_overrides_and_says_so():
    r = resolve({"aq_overrides": {"nodes": {"researcher": {"model_id": "eu.amazon.nova-micro-v1:0"}}}}, env={},
                **DEFAULTS)
    assert r.overrides_ignored and not r.overrides_applied
    assert r.node("researcher").model_id == "eu.amazon.nova-pro-v1:0"
    assert r.aq()["overrides_ignored"] and r.aq()["nodes"]["researcher"]["overrides_applied"] is False


def test_bad_node_declarations_are_the_agents_error():
    with pytest.raises(ValueError, match="Node name"):
        resolve({}, env=ON, system_prompt="p", model_id="m", allowed_models=[], nodes={"bad name": Node("m")})
    with pytest.raises(ValueError, match="at least one"):
        resolve({}, env=ON, system_prompt="p", model_id="m", allowed_models=[], nodes={})


def test_describe_lists_nodes_only_when_declared():
    plain = describe({"aq_describe": True}, env=ON, system_prompt="p", model_id="m", allowed_models=[])
    assert "nodes" not in plain["aq"]["describe"] and "nodes" not in plain["aq"]["describe"]["supported_keys"]
    d = describe({"aq_describe": True}, env=ON, **DEFAULTS)["aq"]["describe"]
    assert "nodes" in d["supported_keys"] and d["contract_version"] == 8
    assert d["nodes"] == {"researcher": {"model_id": "eu.amazon.nova-pro-v1:0", "max_tokens": 1024},
                          "writer": {"model_id": "eu.amazon.nova-lite-v1:0", "max_tokens": 512}}


def test_receipts_go_in_the_answer_and_on_spans_in_call_order():
    r = resolve({"aq_overrides": {"nodes": {"researcher": {"model_id": "eu.amazon.nova-micro-v1:0"}}}},
                env=ON, **DEFAULTS)
    receipts = CallReceipts()
    first, second = FakeSpan(), FakeSpan()
    receipts.record_settings(r.node("researcher"), "researcher", tokens_in=100, tokens_out=20, span=first)
    receipts.record_settings(r.node("writer"), "writer", tokens_in=True, tokens_out=-1, span=second)
    out = respond("answer", r, calls=receipts)
    assert out["aq"]["calls"] == [
        {"node": "researcher", "model_id": "eu.amazon.nova-micro-v1:0", "tokens_in": 100, "tokens_out": 20,
         "max_tokens": 1024, "reasoning_effort": None, "index": 0},
        # A count that is not a whole number of tokens is unknown, never zero.
        {"node": "writer", "model_id": "eu.amazon.nova-lite-v1:0", "tokens_in": None, "tokens_out": None,
         "max_tokens": 512, "reasoning_effort": None, "index": 1}]
    assert first.attributes == {"aq.call.index": 0, "aq.call.node": "researcher",
                                "aq.call.model_id": "eu.amazon.nova-micro-v1:0", "aq.call.tokens_in": 100,
                                "aq.call.tokens_out": 20, "aq.call.max_tokens": 1024}
    assert second.attributes["aq.call.node"] == "writer" and "aq.call.tokens_in" not in second.attributes
    assert "calls" not in respond("answer", r)["aq"]
    with pytest.raises(ValueError):
        receipts.record("", "m", tokens_in=1, tokens_out=1)


def test_receipt_without_a_span_gets_its_own_span():
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    export = importlib.import_module("opentelemetry.sdk.trace.export")
    memory = importlib.import_module("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    exporter = memory.InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(export.SimpleSpanProcessor(exporter))
    receipts = CallReceipts()
    tracer = provider.get_tracer("test")
    with tracer.start_as_current_span("agent"):
        from opentelemetry import trace
        original = trace.get_tracer
        trace.get_tracer = lambda *a, **k: tracer  # route the helper's span to this provider
        try:
            receipts.record("writer", "m1", tokens_in=1, tokens_out=2)
            receipts.record("writer", "m2", tokens_in=3, tokens_out=4)
        finally:
            trace.get_tracer = original
    spans = [s for s in exporter.get_finished_spans() if s.name == "aq.model_call"]
    assert [s.attributes["aq.call.model_id"] for s in spans] == ["m1", "m2"]
    agent = next(s for s in exporter.get_finished_spans() if s.name == "agent")
    assert all(s.parent.span_id == agent.context.span_id for s in spans)
