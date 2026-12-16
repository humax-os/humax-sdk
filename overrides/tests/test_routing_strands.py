"""Cheap-first and strong-first step-down routing (contract versions 7 and 8) in real Strands with a fake model.

No model is called. The routing tests that need no Strands are in test_routing.py and test_routing_v8.py, so they run
without it.
"""
import asyncio
import json

import pytest

strands = pytest.importorskip("strands")

from pydantic import BaseModel  # noqa: E402
from strands import Agent, tool  # noqa: E402
from strands.models import Model  # noqa: E402
from strands.models.model import CacheConfig  # noqa: E402

from humax_overrides import ENV_FLAG, CallReceipts, Node, OverrideError, Routing, resolve, respond  # noqa: E402
from humax_overrides.strands import cheap_first, node_model, receipt_model, route, strong_first_stepdown  # noqa: E402

ON = {ENV_FLAG: "true"}
LITE, PRO, MICRO = "eu.amazon.nova-lite-v1:0", "eu.amazon.nova-pro-v1:0", "eu.amazon.nova-micro-v1:0"
ALLOWED = [LITE, PRO, MICRO]
BASE = {"system_prompt": "p", "model_id": LITE, "allowed_models": ALLOWED, "max_tokens": 512,
        "accept_checks": ["confidence", "cites_station"]}
BOTH = {**BASE, "routing_modes": ["cheap_first", "strong_first_stepdown"]}
SETTING = {"cheap_model_id": MICRO, "strong_model_id": PRO, "accept": {"kind": "confidence", "threshold": 0.7}}
ANSWERS = {MICRO: "Rain was 98.3 mm, I think.", PRO: "Rain was 98.3 mm at GM000010147."}


class FakeBedrock(Model):
    def __init__(self, **kwargs):
        self.config = dict(kwargs)

    def update_config(self, **model_config):
        self.config.update(model_config)

    def get_config(self):
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        yield {"output": None}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": ANSWERS[self.config["model_id"]]}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 50, "outputTokens": 9, "totalTokens": 59},
                            "metrics": {"latencyMs": 1}}}


def run(threshold, check, **mode):
    setting = {**SETTING, "accept": {"kind": "confidence", "threshold": threshold}, **mode}
    r = resolve({"aq_overrides": {"routing": setting}}, env=ON, **BASE)
    receipts = CallReceipts()
    result, routed = cheap_first(r, receipts, lambda model: Agent(model=model, callback_handler=None), "q",
                                 {"confidence": check}, model_class=FakeBedrock)
    return respond(str(result), r, calls=receipts, routed=routed)


def test_a_cheap_answer_that_passes_the_check_is_kept():
    out = run(0.7, lambda result: 0.9)
    assert out["result"].startswith("Rain was 98.3 mm, I think")
    assert [(c["model_id"], c["routing_step"], c["escalated"]) for c in out["aq"]["calls"]] == [
        (MICRO, "cheap", False)]
    assert out["aq"]["routing"]["escalated"] is False and out["aq"]["routing"]["answered_by"] == MICRO


@pytest.mark.parametrize("check", [lambda result: 0.3, lambda result: 1 / 0, lambda result: "high",
                                   lambda result: True, lambda result: 2.0])
def test_a_failed_or_broken_check_escalates_to_the_strong_model(check):
    out = run(0.7, check)
    assert out["result"].strip().endswith("GM000010147.")
    assert [(c["model_id"], c["routing_step"], c["escalated"]) for c in out["aq"]["calls"]] == [
        (MICRO, "cheap", False), (PRO, "strong", True)]
    assert out["aq"]["routing"]["escalated"] is True and out["aq"]["routing"]["answered_by"] == PRO


def test_cheap_first_needs_routing_and_the_named_check():
    plain = resolve({}, env=ON, **BASE)
    with pytest.raises(OverrideError, match="no routing"):
        cheap_first(plain, CallReceipts(), Agent, "q", {}, model_class=FakeBedrock)
    r = resolve({"aq_overrides": {"routing": {**SETTING, "accept": {"kind": "cites_station", "threshold": 0.5}}}},
                env=ON, **BASE)
    with pytest.raises(OverrideError, match="no accept check named cites_station"):
        cheap_first(r, CallReceipts(), Agent, "q", {"confidence": lambda result: 1}, model_class=FakeBedrock)


def test_v8_cheap_first_named_echoes_its_mode_and_no_stepdown_turn():
    """Contract version 8: a v7 request echoes as above, and one that names cheap_first adds its mode."""
    v7 = run(0.7, lambda result: 0.3)["aq"]
    assert not {"routing_mode", "pin_strong", "stepdown_turn"} & set(v7["routing"])
    out = run(0.7, lambda result: 0.3, mode="cheap_first")["aq"]
    assert [(c["routing_step"], c["escalated"]) for c in out["calls"]] == [("cheap", False), ("strong", True)]
    assert {k: out["routing"][k] for k in ("routing_mode", "pin_strong", "stepdown_turn", "answered_by")} == {
        "routing_mode": "cheap_first", "pin_strong": False, "stepdown_turn": None, "answered_by": PRO}


def test_cheap_first_refuses_a_step_down_routing():
    stepdown = {"mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
                "stepdown": {"min_turn": 1, "max_prefix_tokens": 1000}}
    r = resolve({"aq_overrides": {"routing": stepdown}}, env=ON, **BASE,
                routing_modes=["cheap_first", "strong_first_stepdown"])
    with pytest.raises(OverrideError, match="cheap_first runs only cheap_first"):
        cheap_first(r, CallReceipts(), Agent, "q", {"confidence": lambda result: 1}, model_class=FakeBedrock)


# ── Strong-first step-down (contract version 8) ──────────────────────────

BUILT: list[dict] = []
SCRIPT: list[dict] = []


class ScriptedBedrock(Model):
    def __init__(self, **kwargs):
        BUILT.append(kwargs)
        self.config = dict(kwargs)

    def update_config(self, **model_config):
        self.config.update(model_config)

    def get_config(self):
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        yield {"output": output_model(answer=f"structured from {self.config['model_id']}")}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        step = SCRIPT.pop(0)
        yield {"messageStart": {"role": "assistant"}}
        if "on_stream" in step:
            await step["on_stream"]()
        if "tool" in step:
            name, args = step["tool"]
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"call_{len(messages)}", "name": name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(args)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": f"answer from {self.config['model_id']}"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        if "usage" not in step:
            yield {"metadata": {"usage": {"inputTokens": 30, "outputTokens": 10, "totalTokens": 40},
                                "metrics": {"latencyMs": 1}}}
        elif step["usage"] is not None:
            yield {"metadata": {"usage": step["usage"], "metrics": {"latencyMs": 1}}}


@tool
def lookup(query: str) -> str:
    """Look up a fact."""
    return f"fact:{query}"


def run_stepdown(script, *, min_turn=2, max_prefix_tokens=500, pin_strong=False, tools=None, env=ON,
                 own_routing=None, extra_options=None, use_route=False, **extra):
    BUILT.clear()
    SCRIPT[:] = list(script)
    payload = {} if own_routing is not None else {
        "aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": MICRO,
                                     "strong_model_id": PRO,
                                     "stepdown": {"min_turn": min_turn, "max_prefix_tokens": max_prefix_tokens},
                                     "pin_strong": pin_strong}},
    }
    options = {**BOTH, **(extra_options or {})}
    if own_routing is not None:
        options["routing"] = own_routing
    resolved = resolve(payload, env=env, **options)
    receipts = CallReceipts()
    active_tools = [lookup] if tools is None else tools
    if use_route:
        result, routed = route(
            resolved, receipts, lambda model: Agent(model=model, tools=active_tools, callback_handler=None),
            "q", {"confidence": lambda r: 1.0}, model_class=ScriptedBedrock, **extra,
        )
    else:
        result, routed = strong_first_stepdown(
            resolved, receipts, lambda model: Agent(model=model, tools=active_tools, callback_handler=None),
            "q", model_class=ScriptedBedrock, **extra,
        )
    return respond(str(result), resolved, calls=receipts, routed=routed)


def test_stepdown_multi_turn_tool_loop_steps_down_at_min_turn_and_stays_cheap():
    out = run_stepdown([
        {"tool": ("lookup", {"query": "a"}), "usage": {"inputTokens": 40, "outputTokens": 10}},
        {"tool": ("lookup", {"query": "b"}), "usage": {"inputTokens": 50, "outputTokens": 10}},
        {"tool": ("lookup", {"query": "c"}), "usage": {"inputTokens": 400, "outputTokens": 300}},
        {"usage": {"inputTokens": 450, "outputTokens": 20}},
    ], min_turn=2, max_prefix_tokens=500, region_name="eu-central-1")
    assert BUILT == [
        {"model_id": PRO, "max_tokens": 512, "region_name": "eu-central-1"},
        {"model_id": MICRO, "max_tokens": 512, "region_name": "eu-central-1"},
    ]
    assert out["result"].startswith(f"answer from {MICRO}")
    calls = out["aq"]["calls"]
    assert [(c["index"], c["node"], c["model_id"], c["routing_mode"], c["routing_step"],
             c.get("stepdown_reason"), c.get("stepdown_turn"), c["max_tokens"]) for c in calls] == [
        (0, "agent", PRO, "strong_first_stepdown", "strong_prefix", "min_turn", None, 512),
        (1, "agent", PRO, "strong_first_stepdown", "strong_prefix", "min_turn", None, 512),
        (2, "agent", MICRO, "strong_first_stepdown", "cheap_stepdown", None, 2, 512),
        (3, "agent", MICRO, "strong_first_stepdown", "cheap_stepdown", None, 2, 512),
    ]
    assert "stepdown_turn" not in calls[0] and "stepdown_turn" not in calls[1]
    assert "stepdown_reason" not in calls[2] and "stepdown_reason" not in calls[3]
    assert out["aq"]["routing"] == {
        "cheap_model_id": MICRO,
        "strong_model_id": PRO,
        "routing_mode": "strong_first_stepdown",
        "pin_strong": False,
        "stepdown": {"min_turn": 2, "max_prefix_tokens": 500},
        "overrides_applied": True,
        "escalated": False,
        "accept_score": None,
        "answered_by": MICRO,
        "stepdown_turn": 2,
    }


def test_stepdown_single_turn_stays_strong():
    out = run_stepdown([{}], min_turn=2, max_prefix_tokens=500)
    assert [m["model_id"] for m in BUILT] == [PRO]
    assert out["result"].startswith(f"answer from {PRO}")
    calls = out["aq"]["calls"]
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason")) for c in calls] == [
        (0, PRO, "strong_prefix", "min_turn"),
    ]
    assert "stepdown_turn" not in calls[0]
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == PRO
    assert out["aq"]["routing"]["escalated"] is False


def test_stepdown_min_turn_zero_steps_down_on_call_zero():
    out = run_stepdown([{"tool": ("lookup", {"query": "a"})}, {}], min_turn=0, max_prefix_tokens=500)
    assert [m["model_id"] for m in BUILT] == [MICRO]
    assert out["result"].startswith(f"answer from {MICRO}")
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, MICRO, "cheap_stepdown", 0),
        (1, MICRO, "cheap_stepdown", 0),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 0
    assert out["aq"]["routing"]["answered_by"] == MICRO


def test_stepdown_pin_strong_never_steps_down():
    out = run_stepdown(
        [{"tool": ("lookup", {"query": "a"})}, {"tool": ("lookup", {"query": "b"})}, {}],
        min_turn=0, max_prefix_tokens=500, pin_strong=True,
    )
    assert [m["model_id"] for m in BUILT] == [PRO]
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason"),
             "stepdown_turn" in c) for c in out["aq"]["calls"]] == [
        (0, PRO, "strong_pinned", "pin_strong", False),
        (1, PRO, "strong_pinned", "pin_strong", False),
        (2, PRO, "strong_pinned", "pin_strong", False),
    ]
    assert out["aq"]["routing"]["pin_strong"] is True
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == PRO
    assert out["aq"]["routing"]["escalated"] is False


def test_stepdown_max_prefix_tokens_stays_strong_then_steps_down_at_boundary():
    # Stays strong for the whole request when every eligible call exceeds max_prefix_tokens.
    stayed = run_stepdown([
        {"tool": ("lookup", {"query": "a"}), "usage": {"inputTokens": 80, "outputTokens": 21}},
        {"usage": {"inputTokens": 90, "outputTokens": 30}},
    ], min_turn=1, max_prefix_tokens=100)
    assert [(c["model_id"], c["routing_step"], c.get("stepdown_reason")) for c in stayed["aq"]["calls"]] == [
        (PRO, "strong_prefix", "min_turn"),
        (PRO, "strong_prefix", "max_prefix_tokens"),
    ]
    assert stayed["aq"]["routing"]["stepdown_turn"] is None and stayed["aq"]["routing"]["answered_by"] == PRO

    # Exact boundary (tokens_in + tokens_out == max_prefix_tokens) allows step-down.
    stepped = run_stepdown([
        {"tool": ("lookup", {"query": "a"}), "usage": {"inputTokens": 80, "outputTokens": 21}},
        {"tool": ("lookup", {"query": "b"}), "usage": {"inputTokens": 70, "outputTokens": 30}},
        {},
    ], min_turn=1, max_prefix_tokens=100)
    assert [(c["model_id"], c["routing_step"], c.get("stepdown_reason"),
             c.get("stepdown_turn")) for c in stepped["aq"]["calls"]] == [
        (PRO, "strong_prefix", "min_turn", None),
        (PRO, "strong_prefix", "max_prefix_tokens", None),
        (MICRO, "cheap_stepdown", None, 2),
    ]
    assert stepped["aq"]["routing"]["stepdown_turn"] == 2 and stepped["aq"]["routing"]["answered_by"] == MICRO


@pytest.mark.parametrize("bad_usage,expected_tokens", [
    (None, (None, None)),
    ({"inputTokens": 30}, (30, None)),
    ({"outputTokens": 10}, (None, 10)),
    ({"inputTokens": True, "outputTokens": 10}, (None, 10)),
    ({"inputTokens": -1, "outputTokens": 10}, (None, 10)),
    ({"inputTokens": 40, "outputTokens": 10, "cacheReadInputTokens": 0, "cacheWriteInputTokens": 30000}, (None, 10)),
    ({"inputTokens": 40, "outputTokens": 10, "cacheReadInputTokens": 30000, "cacheWriteInputTokens": 0}, (None, 10)),
    ({"inputTokens": 40, "outputTokens": 10, "cacheReadInputTokens": 500, "cacheWriteInputTokens": 29500}, (None, 10)),
    ({"inputTokens": 30, "outputTokens": 10, "cacheReadInputTokens": 5}, (None, 10)),
    ({"inputTokens": 30, "outputTokens": 10, "cacheWriteInputTokens": 4}, (None, 10)),
    ({"inputTokens": 30, "outputTokens": 10, "cacheReadInputTokens": True}, (None, 10)),
    ({"inputTokens": 30, "outputTokens": 10, "cacheWriteInputTokens": -1}, (None, 10)),
])
def test_stepdown_unknown_tokens_keep_call_strong(bad_usage, expected_tokens):
    out = run_stepdown([
        {"tool": ("lookup", {"query": "a"}), "usage": bad_usage},
        {"tool": ("lookup", {"query": "b"}), "usage": {"inputTokens": 20, "outputTokens": 10}},
        {},
    ], min_turn=1, max_prefix_tokens=500)
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason"), c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, PRO, *expected_tokens, "strong_prefix", "min_turn", None),
        (1, PRO, 20, 10, "strong_prefix", "unknown_tokens", None),
        (2, MICRO, 30, 10, "cheap_stepdown", None, 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2 and out["aq"]["routing"]["answered_by"] == MICRO


def test_stepdown_zero_cache_tokens_still_allow_stepdown_and_repeated_cache_stays_strong():
    cache_cfg = CacheConfig(strategy="auto")
    # Explicit 0 cache counts on uncached Bedrock responses keep inputTokens and still step down within budget.
    uncached = run_stepdown([
        {"tool": ("lookup", {"query": "a"}),
         "usage": {"inputTokens": 40, "outputTokens": 10, "totalTokens": 50,
                   "cacheReadInputTokens": 0, "cacheWriteInputTokens": 0}},
        {},
    ], min_turn=1, max_prefix_tokens=8000, cache_config=cache_cfg)
    assert BUILT[0]["cache_config"] is cache_cfg
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason"), c.get("stepdown_turn")) for c in uncached["aq"]["calls"]] == [
        (0, PRO, 40, 10, "strong_prefix", "min_turn", None),
        (1, MICRO, 30, 10, "cheap_stepdown", None, 1),
    ]
    assert uncached["aq"]["routing"]["stepdown_turn"] == 1

    # Repeated cache write/read calls stay on the strong model for the whole request.
    cached = run_stepdown([
        {"tool": ("lookup", {"query": "a"}),
         "usage": {"inputTokens": 40, "outputTokens": 10, "totalTokens": 30050,
                   "cacheReadInputTokens": 0, "cacheWriteInputTokens": 30000}},
        {"tool": ("lookup", {"query": "b"}),
         "usage": {"inputTokens": 45, "outputTokens": 12, "totalTokens": 30057,
                   "cacheReadInputTokens": 30000, "cacheWriteInputTokens": 0}},
        {"usage": {"inputTokens": 50, "outputTokens": 15, "totalTokens": 30065,
                   "cacheReadInputTokens": 30000, "cacheWriteInputTokens": 0}},
    ], min_turn=1, max_prefix_tokens=8000, cache_config=cache_cfg)
    assert [m["model_id"] for m in BUILT] == [PRO]
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason")) for c in cached["aq"]["calls"]] == [
        (0, PRO, None, 10, "strong_prefix", "min_turn"),
        (1, PRO, None, 12, "strong_prefix", "unknown_tokens"),
        (2, PRO, None, 15, "strong_prefix", "unknown_tokens"),
    ]
    assert cached["aq"]["routing"]["stepdown_turn"] is None
    assert cached["aq"]["routing"]["answered_by"] == PRO


class NodeFakeBedrock(FakeBedrock):
    usage = {"inputTokens": 25, "outputTokens": 15}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": f"node from {self.config['model_id']}"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": dict(self.usage), "metrics": {"latencyMs": 1}}}


def test_stepdown_counts_node_calls_in_call_index_and_prefix_tokens():
    SCRIPT[:] = [
        {"tool": ("ask_researcher", {"query": "rain"}), "usage": {"inputTokens": 30, "outputTokens": 10}},
        {"usage": {"inputTokens": 15, "outputTokens": 5}},
    ]
    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": MICRO,
                                      "strong_model_id": PRO, "stepdown": {"min_turn": 2, "max_prefix_tokens": 50}}}},
        env=ON, **BOTH, nodes={"researcher": Node(LITE, max_tokens=256)},
    )
    receipts = CallReceipts()

    @tool
    def ask_researcher(query: str) -> str:
        """Ask the researcher node."""
        sub = Agent(model=node_model(resolved, "researcher", receipts, model_class=NodeFakeBedrock),
                    callback_handler=None)
        return str(sub(query))

    result, routed = strong_first_stepdown(
        resolved, receipts,
        lambda model: Agent(model=model, tools=[ask_researcher], callback_handler=None),
        "q", model_class=ScriptedBedrock,
    )
    out = respond(str(result), resolved, calls=receipts, routed=routed)
    calls = out["aq"]["calls"]
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_reason"),
             c.get("stepdown_turn")) for c in calls] == [
        (0, "agent", PRO, "strong_prefix", "min_turn", None),
        (1, "researcher", LITE, None, None, None),
        (2, "agent", MICRO, "cheap_stepdown", None, 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2 and out["aq"]["routing"]["answered_by"] == MICRO

    # A node call whose tokens exceed max_prefix_tokens keeps the next agent call strong.
    NodeFakeBedrock.usage = {"inputTokens": 40, "outputTokens": 20}
    try:
        SCRIPT[:] = [
            {"tool": ("ask_researcher", {"query": "rain"}), "usage": {"inputTokens": 30, "outputTokens": 10}},
            {"usage": {"inputTokens": 15, "outputTokens": 5}},
        ]
        receipts = CallReceipts()
        result, routed = strong_first_stepdown(
            resolved, receipts,
            lambda model: Agent(model=model, tools=[ask_researcher], callback_handler=None),
            "q", model_class=ScriptedBedrock,
        )
        blocked = respond(str(result), resolved, calls=receipts, routed=routed)
        assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_reason"))
                for c in blocked["aq"]["calls"]] == [
            (0, "agent", PRO, "strong_prefix", "min_turn"),
            (1, "researcher", LITE, None, None),
            (2, "agent", PRO, "strong_prefix", "max_prefix_tokens"),
        ]
        assert blocked["aq"]["routing"]["stepdown_turn"] is None and blocked["aq"]["routing"]["answered_by"] == PRO

        # A cached node call leaves tokens_in unknown, so the next agent call stays strong.
        NodeFakeBedrock.usage = {"inputTokens": 10, "outputTokens": 5, "cacheWriteInputTokens": 200}
        SCRIPT[:] = [
            {"tool": ("ask_researcher", {"query": "rain"}), "usage": {"inputTokens": 30, "outputTokens": 10}},
            {"usage": {"inputTokens": 15, "outputTokens": 5}},
        ]
        receipts = CallReceipts()
        result, routed = strong_first_stepdown(
            resolved, receipts,
            lambda model: Agent(model=model, tools=[ask_researcher], callback_handler=None),
            "q", model_class=ScriptedBedrock,
        )
        cached_node = respond(str(result), resolved, calls=receipts, routed=routed)
    finally:
        NodeFakeBedrock.usage = {"inputTokens": 25, "outputTokens": 15}
    assert [(c["index"], c["node"], c["model_id"], c["tokens_in"], c["tokens_out"], c.get("routing_step"),
             c.get("stepdown_reason")) for c in cached_node["aq"]["calls"]] == [
        (0, "agent", PRO, 30, 10, "strong_prefix", "min_turn"),
        (1, "researcher", LITE, None, 5, None, None),
        (2, "agent", PRO, 15, 5, "strong_prefix", "unknown_tokens"),
    ]
    assert cached_node["aq"]["routing"]["stepdown_turn"] is None
    assert cached_node["aq"]["routing"]["answered_by"] == PRO


def test_stepdown_otel_spans_mirror_receipt_fields():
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
        run_stepdown([
            {"tool": ("lookup", {"query": "a"})},
            {"tool": ("lookup", {"query": "b"})},
            {},
        ], min_turn=2, max_prefix_tokens=500)
        run_stepdown([{}], min_turn=0, max_prefix_tokens=500, pin_strong=True)
    finally:
        trace.get_tracer_provider = original
        strands_tracer._tracer_instance = None

    tagged = [s for s in exporter.get_finished_spans() if "aq.call.index" in (s.attributes or {})]
    assert all(s.name != "aq.model_call" for s in tagged)
    assert len(tagged) == 4
    s0, s1, s2, s_pinned = tagged
    assert {k: s0.attributes[k] for k in ("gen_ai.request.model", "aq.call.index", "aq.call.model_id",
                                          "aq.call.routing_mode", "aq.call.routing_step", "aq.call.stepdown_reason")} == {
        "gen_ai.request.model": PRO,
        "aq.call.index": 0,
        "aq.call.model_id": PRO,
        "aq.call.routing_mode": "strong_first_stepdown",
        "aq.call.routing_step": "strong_prefix",
        "aq.call.stepdown_reason": "min_turn",
    }
    assert "aq.call.stepdown_turn" not in s0.attributes
    assert s1.attributes["aq.call.index"] == 1 and s1.attributes["aq.call.stepdown_reason"] == "min_turn"
    assert {k: s2.attributes[k] for k in ("gen_ai.request.model", "aq.call.index", "aq.call.model_id",
                                          "aq.call.routing_mode", "aq.call.routing_step", "aq.call.stepdown_turn")} == {
        "gen_ai.request.model": MICRO,
        "aq.call.index": 2,
        "aq.call.model_id": MICRO,
        "aq.call.routing_mode": "strong_first_stepdown",
        "aq.call.routing_step": "cheap_stepdown",
        "aq.call.stepdown_turn": 2,
    }
    assert "aq.call.stepdown_reason" not in s2.attributes
    assert {k: s_pinned.attributes[k] for k in ("aq.call.routing_mode", "aq.call.routing_step",
                                                "aq.call.stepdown_reason")} == {
        "aq.call.routing_mode": "strong_first_stepdown",
        "aq.call.routing_step": "strong_pinned",
        "aq.call.stepdown_reason": "pin_strong",
    }
    assert "aq.call.stepdown_turn" not in s_pinned.attributes


def test_stepdown_zero_calls_edge_case():
    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": MICRO,
                                      "strong_model_id": PRO, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    result, routed = strong_first_stepdown(
        resolved, receipts, lambda model: (lambda prompt: f"cached:{prompt}"), "q", model_class=ScriptedBedrock,
    )
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert out["result"] == "cached:q" and out["aq"]["calls"] == []
    assert out["aq"]["routing"]["routing_mode"] == "strong_first_stepdown"
    assert out["aq"]["routing"]["pin_strong"] is False
    assert out["aq"]["routing"]["escalated"] is False
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == PRO


def test_stepdown_structured_output_records_unknown_tokens_and_keeps_strong():
    class StructuredAnswer(BaseModel):
        answer: str

    SCRIPT[:] = [{}]
    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": MICRO,
                                      "strong_model_id": PRO, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()

    def build_and_run(model):
        agent = Agent(model=model, callback_handler=None)

        def call(prompt):
            first = agent.structured_output(StructuredAnswer, prompt)
            second = agent(f"summarize {first.answer}")
            return second

        return call

    result, routed = strong_first_stepdown(resolved, receipts, build_and_run, "q", model_class=ScriptedBedrock)
    out = respond(str(result), resolved, calls=receipts, routed=routed)
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason")) for c in out["aq"]["calls"]] == [
        (0, PRO, None, None, "strong_prefix", "min_turn"),
        (1, PRO, 30, 10, "strong_prefix", "unknown_tokens"),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] is None and out["aq"]["routing"]["answered_by"] == PRO


def test_strong_first_stepdown_requires_stepdown_routing():
    plain = resolve({}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="no routing"):
        strong_first_stepdown(plain, CallReceipts(), Agent, "q", model_class=ScriptedBedrock)
    for setting in (SETTING, {**SETTING, "mode": "cheap_first"}):
        r = resolve({"aq_overrides": {"routing": setting}}, env=ON, **BOTH)
        with pytest.raises(OverrideError, match="strong_first_stepdown runs only strong_first_stepdown"):
            strong_first_stepdown(r, CallReceipts(), Agent, "q", model_class=ScriptedBedrock)


def test_route_dispatches_both_modes_and_works_for_own_routing_without_env_flag():
    plain = resolve({}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="no routing"):
        route(plain, CallReceipts(), Agent, "q", model_class=ScriptedBedrock)

    # Dispatches v8 strong_first_stepdown (including agent's own Routing in production env={}).
    own = Routing(MICRO, PRO, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
    prod = run_stepdown([{"tool": ("lookup", {"query": "a"})}, {}], env={}, own_routing=own, use_route=True)
    assert prod["aq"]["routing"]["overrides_applied"] is False
    assert prod["aq"]["routing"]["routing_mode"] == "strong_first_stepdown"
    assert prod["aq"]["routing"]["stepdown_turn"] == 1
    assert prod["aq"]["routing"]["answered_by"] == MICRO

    # Dispatches v7 and v8 cheap_first.
    for extra_mode in ({}, {"mode": "cheap_first"}):
        r = resolve({"aq_overrides": {"routing": {**SETTING, **extra_mode}}}, env=ON, **BOTH)
        with pytest.raises(OverrideError, match="no accept check named confidence"):
            route(r, CallReceipts(), Agent, "q", model_class=FakeBedrock)
        receipts = CallReceipts()
        result, routed = route(r, receipts, lambda model: Agent(model=model, callback_handler=None), "q",
                               {"confidence": lambda _: 0.9}, model_class=FakeBedrock)
        out = respond(str(result), r, calls=receipts, routed=routed)
        assert out["aq"]["routing"]["answered_by"] == MICRO and out["aq"]["routing"]["escalated"] is False


def test_stepdown_counts_node_call_before_stepdown_starts():
    SCRIPT[:] = [{}]
    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": MICRO,
                                      "strong_model_id": PRO, "stepdown": {"min_turn": 1, "max_prefix_tokens": 50}}}},
        env=ON, **BOTH, nodes={"researcher": Node(LITE, max_tokens=256)},
    )
    receipts = CallReceipts()
    pre = Agent(model=node_model(resolved, "researcher", receipts, model_class=NodeFakeBedrock),
                callback_handler=None)
    pre("warmup")
    result, routed = strong_first_stepdown(
        resolved, receipts, lambda model: Agent(model=model, callback_handler=None),
        "q", model_class=ScriptedBedrock,
    )
    out = respond(str(result), resolved, calls=receipts, routed=routed)
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn"))
            for c in out["aq"]["calls"]] == [
        (0, "researcher", LITE, None, None),
        (1, "agent", MICRO, "cheap_stepdown", 1),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 1 and out["aq"]["routing"]["answered_by"] == MICRO


def test_stepdown_midstream_node_call_updates_stepdown_turn_and_span():
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from strands.telemetry import tracer as strands_tracer

    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": MICRO,
                                      "strong_model_id": PRO, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH, nodes={"researcher": Node(LITE, max_tokens=256)},
    )
    receipts = CallReceipts()

    async def complete_node_midstream():
        sub = Agent(model=node_model(resolved, "researcher", receipts, model_class=NodeFakeBedrock),
                    callback_handler=None)
        await sub.invoke_async("concurrent-node")

    SCRIPT[:] = [
        {"tool": ("lookup", {"query": "a"}), "usage": {"inputTokens": 20, "outputTokens": 10}},
        {"tool": ("lookup", {"query": "b"}), "on_stream": complete_node_midstream},
        {},
    ]
    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    original = trace.get_tracer_provider
    trace.get_tracer_provider = lambda: provider
    strands_tracer._tracer_instance = None
    try:
        result, routed = strong_first_stepdown(
            resolved, receipts, lambda model: Agent(model=model, tools=[lookup], callback_handler=None),
            "q", model_class=ScriptedBedrock,
        )
    finally:
        trace.get_tracer_provider = original
        strands_tracer._tracer_instance = None

    out = respond(str(result), resolved, calls=receipts, routed=routed)
    calls = out["aq"]["calls"]
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn")) for c in calls] == [
        (0, "agent", PRO, "strong_prefix", None),
        (1, "researcher", LITE, None, None),
        (2, "agent", MICRO, "cheap_stepdown", 2),
        (3, "agent", MICRO, "cheap_stepdown", 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2
    assert out["aq"]["routing"]["answered_by"] == MICRO
    tagged = {s.attributes["aq.call.index"]: s for s in exporter.get_finished_spans()
              if "aq.call.index" in (s.attributes or {})}
    assert calls[2]["index"] == calls[2]["stepdown_turn"] == tagged[2].attributes["aq.call.stepdown_turn"] == 2
    assert tagged[3].attributes["aq.call.stepdown_turn"] == 2


def test_stepdown_concurrent_cheap_calls_share_first_completed_stepdown_turn():
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from strands.telemetry import tracer as strands_tracer

    first_started = asyncio.Event()
    second_finished = asyncio.Event()

    async def wait_for_second():
        first_started.set()
        await second_finished.wait()

    async def notify_finished():
        await first_started.wait()

    class ConcurrentBedrock(Model):
        def __init__(self, **kwargs):
            self.config = dict(kwargs)

        def update_config(self, **model_config):
            self.config.update(model_config)

        def get_config(self):
            return self.config

        async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
            yield {"output": None}

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            tag = messages[0]["content"][0]["text"]
            yield {"messageStart": {"role": "assistant"}}
            if tag == "first-cheap":
                await wait_for_second()
            elif tag == "second-cheap":
                await notify_finished()
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": f"{tag}:{self.config['model_id']}"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 20, "outputTokens": 10}, "metrics": {"latencyMs": 1}}}

    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": MICRO,
                                      "strong_model_id": PRO, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    original = trace.get_tracer_provider
    trace.get_tracer_provider = lambda: provider
    strands_tracer._tracer_instance = None

    def run_concurrent(model):
        async def drive():
            async def consume(text):
                with trace.get_tracer("test").start_as_current_span(f"call-{text}"):
                    async for _ in model.stream([{"role": "user", "content": [{"text": text}]}]):
                        pass
                if text == "second-cheap":
                    second_finished.set()

            await consume("strong-0")
            await asyncio.gather(consume("first-cheap"), consume("second-cheap"))
            return "ok"

        return lambda prompt: asyncio.run(drive())

    try:
        result, routed = strong_first_stepdown(resolved, receipts, run_concurrent, "q", model_class=ConcurrentBedrock)
    finally:
        trace.get_tracer_provider = original
        strands_tracer._tracer_instance = None

    out = respond(result, resolved, calls=receipts, routed=routed)
    calls = out["aq"]["calls"]
    assert [(c["index"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn")) for c in calls] == [
        (0, PRO, "strong_prefix", None),
        (1, MICRO, "cheap_stepdown", 1),
        (2, MICRO, "cheap_stepdown", 1),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 1
    assert out["aq"]["routing"]["answered_by"] == MICRO
    tagged = {s.attributes["aq.call.index"]: s for s in exporter.get_finished_spans()
              if "aq.call.index" in (s.attributes or {})}
    assert tagged[1].attributes["aq.call.stepdown_turn"] == 1
    assert tagged[2].attributes["aq.call.stepdown_turn"] == 1


def test_proxy_config_does_not_eagerly_call_get_config():
    class StrictConfigModel(Model):
        def __init__(self):
            self.config = {"model_id": PRO}
            self.get_config_calls = 0

        def update_config(self, **model_config):
            self.config.update(model_config)

        def get_config(self):
            self.get_config_calls += 1
            return self.config

        async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
            yield {"output": None}

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            yield {"messageStop": {"stopReason": "end_turn"}}

    inner = StrictConfigModel()
    resolved = resolve({}, env=ON, **BOTH)
    wrapped = receipt_model(inner, CallReceipts(), "agent", resolved)
    assert wrapped.config == {"model_id": PRO}
    assert inner.get_config_calls == 0
