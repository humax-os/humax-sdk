"""Cheap-first and strong-first step-down routing (contract versions 7 and 8) for OpenAI Agents SDK.

Uses lightweight fake Model/Agent stubs and OpenTelemetry InMemorySpanExporter so
every test runs with zero optional runtime dependencies installed.
"""
from __future__ import annotations

import asyncio
import importlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

from humax_overrides import ENV_FLAG, CallReceipts, Node, OverrideError, Routing, resolve, respond
from humax_overrides.openai_agents import (
    cheap_first, describe_agent, resolve_for_agent, route, stepdown_model, strong_first_stepdown,
)

ON = {ENV_FLAG: "true"}
MINI, GPT5, NANO = "gpt-4.1-mini", "gpt-5", "gpt-4.1-nano"
ALLOWED = [MINI, GPT5, NANO]
CHECKS = ["confidence", "cites_station"]
BASE = {"system_prompt": "p", "model_id": MINI, "allowed_models": ALLOWED, "max_tokens": 512,
        "accept_checks": CHECKS}
BOTH = {**BASE, "routing_modes": ["cheap_first", "strong_first_stepdown"]}
SETTING = {"cheap_model_id": NANO, "strong_model_id": GPT5, "accept": {"kind": "confidence", "threshold": 0.7}}
ANSWERS = {NANO: "Rain was 98.3 mm, I think.", GPT5: "Rain was 98.3 mm at GM000010147."}


def _stub_agent(name: str = "Support", instructions: str = "p", model: str = MINI, *, max_tokens: int | None = 512,
                temperature: float | None = None, top_p: float | None = None, effort: str | None = None):
    reasoning = SimpleNamespace(effort=effort) if effort is not None else None
    settings = SimpleNamespace(max_tokens=max_tokens, temperature=temperature, top_p=top_p, reasoning=reasoning)
    return SimpleNamespace(name=name, instructions=instructions, model=model, model_settings=settings)


_DEFAULT_USAGE = object()


def _response(text: str, *, usage: object = _DEFAULT_USAGE, tool_call: tuple[str, dict] | None = None):
    if usage is _DEFAULT_USAGE:
        usage = SimpleNamespace(requests=1, input_tokens=50, output_tokens=9)
    output = [] if tool_call is None else [SimpleNamespace(type="function_call", name=tool_call[0],
                                                           arguments=tool_call[1])]
    return SimpleNamespace(text=text, output=output, usage=usage)


class FakeModel:
    """Stub OpenAI Agents SDK Model supporting get_response and stream_response."""

    def __init__(self, model_id: str, **extra) -> None:
        self.model = model_id
        self.extra = dict(extra)

    async def get_response(self, system_instructions=None, input=None, **kwargs):
        return _response(ANSWERS[self.model])

    def stream_response(self, system_instructions=None, input=None, **kwargs):
        async def _events():
            yield SimpleNamespace(type="response.output_text.delta", delta=ANSWERS[self.model])
            yield SimpleNamespace(type="response.completed",
                                  response=SimpleNamespace(usage=SimpleNamespace(input_tokens=45, output_tokens=11)))

        return _events()


def _scripted_factory(script: list[dict], built: list[tuple[str, dict]]):
    """Build a model_factory returning scripted Model instances consuming from ``script``."""

    class ScriptedModel:
        def __init__(self, model_id: str, **extra) -> None:
            built.append((model_id, dict(extra)))
            self.model = model_id

        async def get_response(self, system_instructions=None, input=None, **kwargs):
            step = script.pop(0)
            if "on_call" in step:
                await step["on_call"]()
            usage = step["usage"] if "usage" in step else SimpleNamespace(requests=1, input_tokens=30, output_tokens=10)
            return _response(f"answer from {self.model}", usage=usage, tool_call=step.get("tool"))

        def stream_response(self, system_instructions=None, input=None, **kwargs):
            step = script.pop(0)

            async def _events():
                if "on_stream" in step:
                    await step["on_stream"]()
                if "tool" in step:
                    yield SimpleNamespace(type="response.function_call_arguments.done", name=step["tool"][0],
                                          arguments=step["tool"][1])
                else:
                    yield SimpleNamespace(type="response.output_text.delta", delta=f"answer from {self.model}")
                if "usage" not in step:
                    yield SimpleNamespace(
                        type="response.completed",
                        response=SimpleNamespace(usage=SimpleNamespace(input_tokens=30, output_tokens=10)),
                    )
                elif step["usage"] is not None:
                    yield SimpleNamespace(type="response.completed", response=SimpleNamespace(usage=step["usage"]))

            return _events()

    return lambda model_id, **extra: ScriptedModel(model_id, **extra)


async def _run_turns(model, prompt, *, streaming: bool = False):
    """Drive a multi-turn stub agent loop calling get_response or stream_response until no tool call remains."""
    messages = [prompt]
    last_text = ""
    while True:
        if streaming:
            tool = None
            chunks: list[str] = []
            async for event in model.stream_response("p", messages):
                if getattr(event, "type", None) == "response.function_call_arguments.done":
                    tool = (event.name, event.arguments)
                elif getattr(event, "type", None) == "response.output_text.delta":
                    chunks.append(event.delta)
            if tool is not None:
                name, args = tool
                tool_fn = args.get("_fn")
                out = await tool_fn(args["query"]) if asyncio.iscoroutinefunction(tool_fn) else f"{name}:{args}"
                messages.append(out)
                continue
            last_text = "".join(chunks)
            return last_text
        resp = await model.get_response("p", messages)
        if resp.output:
            call = resp.output[0]
            tool_fn = call.arguments.get("_fn")
            out = await tool_fn(call.arguments["query"]) if asyncio.iscoroutinefunction(tool_fn) else f"{call.name}:{call.arguments}"
            messages.append(out)
            continue
        return resp.text


async def _run_cheap_first(threshold: float, check, *, streaming: bool = False, **mode):
    setting = {**SETTING, "accept": {"kind": "confidence", "threshold": threshold}, **mode}
    resolved = resolve({"aq_overrides": {"routing": setting}}, env=ON, **BASE)
    receipts = CallReceipts()
    result, routed = await cheap_first(
        resolved, receipts, lambda model, prompt: _run_turns(model, prompt, streaming=streaming), "q",
        {"confidence": check}, model_factory=lambda model_id, **extra: FakeModel(model_id, **extra),
    )
    return respond(result, resolved, calls=receipts, routed=routed)


async def _run_stepdown(script: list[dict], *, min_turn: int = 2, max_prefix_tokens: int = 500,
                        pin_strong: bool = False, env=ON, own_routing: Routing | None = None,
                        extra_options: dict | None = None, use_route: bool = False, streaming: bool = False,
                        **extra):
    built: list[tuple[str, dict]] = []
    factory = _scripted_factory(list(script), built)
    payload = {} if own_routing is not None else {
        "aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": NANO,
                                     "strong_model_id": GPT5,
                                     "stepdown": {"min_turn": min_turn, "max_prefix_tokens": max_prefix_tokens},
                                     "pin_strong": pin_strong}},
    }
    options = {**BOTH, **(extra_options or {})}
    if own_routing is not None:
        options["routing"] = own_routing
    resolved = resolve(payload, env=env, **options)
    receipts = CallReceipts()

    async def driver(model, prompt):
        return await _run_turns(model, prompt, streaming=streaming)

    if use_route:
        result, routed = await route(resolved, receipts, driver, "q", {"confidence": lambda _: 1.0},
                                     model_factory=factory, **extra)
    else:
        result, routed = await strong_first_stepdown(resolved, receipts, driver, "q",
                                                     model_factory=factory, **extra)
    return respond(result, resolved, calls=receipts, routed=routed), built


# ── Zero runtime dependency & agent helpers ──────────────────────────────

def test_openai_agents_imports_without_agents_or_openai():
    code = (
        "import sys, humax_overrides.openai_agents as oa; "
        "assert 'agents' not in sys.modules and 'openai' not in sys.modules; "
        "assert {'cheap_first', 'route', 'stepdown_model', 'strong_first_stepdown'} <= set(oa.__all__)"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert proc.returncode == 0


def test_resolve_for_agent_and_describe_agent_forward_routing_options():
    agent = _stub_agent(model=MINI, max_tokens=512)
    described = describe_agent(
        {"aq_describe": True}, agent, allowed_models=[MINI], env=ON,
        accept_checks=["confidence"], routing_modes=["cheap_first", "strong_first_stepdown"],
        routing=Routing(NANO, GPT5, "confidence", 0.5),
    )["aq"]["describe"]
    assert described["routing"] == {
        "modes": ["cheap_first", "strong_first_stepdown"],
        "accept_checks": ["confidence"],
        "default": {"cheap_model_id": NANO, "strong_model_id": GPT5,
                    "accept": {"kind": "confidence", "threshold": 0.5}},
    }
    assert {MINI, NANO, GPT5} <= set(described["allowed_models"])

    step_only = describe_agent(
        {"aq_describe": True}, agent, allowed_models=ALLOWED, env=ON,
        routing_modes=["strong_first_stepdown"],
        routing=Routing(NANO, GPT5, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=100),
    )["aq"]["describe"]
    assert "routing" in step_only["supported_keys"]
    assert step_only["routing"] == {
        "modes": ["strong_first_stepdown"],
        "accept_checks": [],
        "default": Routing(NANO, GPT5, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=100).aq(),
    }

    resolved = resolve_for_agent(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": NANO,
                                      "strong_model_id": GPT5,
                                      "stepdown": {"min_turn": 2, "max_prefix_tokens": 1000}}}},
        agent, allowed_models=ALLOWED, env=ON,
        accept_checks=CHECKS, routing_modes=["cheap_first", "strong_first_stepdown"],
    )
    assert resolved.routing == Routing(NANO, GPT5, mode="strong_first_stepdown", min_turn=2, max_prefix_tokens=1000)
    assert resolved.max_tokens == 512 and resolved.provider == "openai"


# ── Cheap first (contract versions 7 and 8) ───────────────────────────────

def test_cheap_first_keeps_passing_cheap_answer():
    out = asyncio.run(_run_cheap_first(0.7, lambda result: 0.9))
    assert out["result"].startswith("Rain was 98.3 mm, I think")
    assert [(c["model_id"], c["routing_step"], c["escalated"], c["tokens_in"], c["tokens_out"])
            for c in out["aq"]["calls"]] == [(NANO, "cheap", False, 50, 9)]
    assert out["aq"]["routing"]["escalated"] is False and out["aq"]["routing"]["answered_by"] == NANO


def test_cheap_first_supports_stream_response_and_multi_turn():
    built: list[tuple[str, dict]] = []
    factory = _scripted_factory([
        {"tool": ("lookup", {"query": "a"}), "usage": SimpleNamespace(input_tokens=20, output_tokens=5)},
        {"usage": SimpleNamespace(input_tokens=40, output_tokens=8)},
    ], built)
    resolved = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
    receipts = CallReceipts()
    result, routed = asyncio.run(cheap_first(
        resolved, receipts, lambda model, prompt: _run_turns(model, prompt, streaming=True), "q",
        {"confidence": lambda _: 0.85}, model_factory=factory,
    ))
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert out["result"] == f"answer from {NANO}"
    assert [(c["index"], c["model_id"], c["routing_step"], c["escalated"], c["tokens_in"], c["tokens_out"])
            for c in out["aq"]["calls"]] == [
        (0, NANO, "cheap", False, 20, 5),
        (1, NANO, "cheap", False, 40, 8),
    ]
    assert out["aq"]["routing"]["escalated"] is False and out["aq"]["routing"]["answered_by"] == NANO


@pytest.mark.parametrize("check", [
    lambda result: 0.3,
    lambda result: 1 / 0,
    lambda result: "high",
    lambda result: True,
    lambda result: 2.0,
    lambda result: float("nan"),
])
def test_cheap_first_escalates_on_failed_or_broken_check(check):
    out = asyncio.run(_run_cheap_first(0.7, check))
    assert out["result"].endswith("GM000010147.")
    assert [(c["model_id"], c["routing_step"], c["escalated"]) for c in out["aq"]["calls"]] == [
        (NANO, "cheap", False), (GPT5, "strong", True)]
    assert out["aq"]["routing"]["escalated"] is True and out["aq"]["routing"]["answered_by"] == GPT5


def test_cheap_first_v8_named_mode_echoes_mode_and_forwards_extra():
    v7 = asyncio.run(_run_cheap_first(0.7, lambda result: 0.3))["aq"]
    assert not {"routing_mode", "pin_strong", "stepdown_turn"} & set(v7["routing"])

    out = asyncio.run(_run_cheap_first(0.7, lambda result: 0.3, mode="cheap_first"))["aq"]
    assert [(c["routing_step"], c["escalated"]) for c in out["calls"]] == [("cheap", False), ("strong", True)]
    assert {k: out["routing"][k] for k in ("routing_mode", "pin_strong", "stepdown_turn", "answered_by")} == {
        "routing_mode": "cheap_first", "pin_strong": False, "stepdown_turn": None, "answered_by": GPT5}

    seen_extra: list[dict] = []
    resolved = resolve({"aq_overrides": {"routing": {**SETTING, "mode": "cheap_first"}}}, env=ON, **BASE)
    receipts = CallReceipts()

    def factory(model_id: str, **extra):
        seen_extra.append(extra)
        return FakeModel(model_id, **extra)

    asyncio.run(cheap_first(resolved, receipts, lambda m, p: _run_turns(m, p), "q",
                            {"confidence": lambda _: 0.9}, model_factory=factory, timeout=15))
    assert seen_extra == [{"timeout": 15}]


def test_cheap_first_requires_routing_check_and_mode():
    plain = resolve({}, env=ON, **BASE)
    with pytest.raises(OverrideError, match="no routing"):
        asyncio.run(cheap_first(plain, CallReceipts(), lambda m, p: "ok", "q", {}, model_factory=FakeModel))
    r = resolve({"aq_overrides": {"routing": {**SETTING, "accept": {"kind": "cites_station", "threshold": 0.5}}}},
                env=ON, **BASE)
    with pytest.raises(OverrideError, match="no accept check named cites_station"):
        asyncio.run(cheap_first(r, CallReceipts(), lambda m, p: "ok", "q", {"confidence": lambda _: 1},
                                model_factory=FakeModel))
    stepdown = {"mode": "strong_first_stepdown", "cheap_model_id": NANO, "strong_model_id": GPT5,
                "stepdown": {"min_turn": 1, "max_prefix_tokens": 1000}}
    r_step = resolve({"aq_overrides": {"routing": stepdown}}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="cheap_first runs only cheap_first"):
        asyncio.run(cheap_first(r_step, CallReceipts(), lambda m, p: "ok", "q", {"confidence": lambda _: 1},
                                model_factory=FakeModel))


# ── Strong-first step-down (contract version 8) ──────────────────────────

@pytest.mark.parametrize("streaming", [False, True])
def test_stepdown_multi_turn_loop_steps_down_at_min_turn_and_stays_cheap(streaming):
    usage_cls = SimpleNamespace if streaming else (lambda input_tokens, output_tokens: SimpleNamespace(
        requests=1, input_tokens=input_tokens, output_tokens=output_tokens))
    out, built = asyncio.run(_run_stepdown([
        {"tool": ("lookup", {"query": "a"}), "usage": usage_cls(input_tokens=40, output_tokens=10)},
        {"tool": ("lookup", {"query": "b"}), "usage": usage_cls(input_tokens=50, output_tokens=10)},
        {"tool": ("lookup", {"query": "c"}), "usage": usage_cls(input_tokens=400, output_tokens=300)},
        {"usage": usage_cls(input_tokens=450, output_tokens=20)},
    ], min_turn=2, max_prefix_tokens=500, streaming=streaming, timeout=30))
    assert built == [(GPT5, {"timeout": 30}), (NANO, {"timeout": 30})]
    assert out["result"] == f"answer from {NANO}"
    calls = out["aq"]["calls"]
    assert [(c["index"], c["node"], c["model_id"], c["routing_mode"], c["routing_step"],
             c.get("stepdown_reason"), c.get("stepdown_turn"), c["max_tokens"]) for c in calls] == [
        (0, "agent", GPT5, "strong_first_stepdown", "strong_prefix", "min_turn", None, 512),
        (1, "agent", GPT5, "strong_first_stepdown", "strong_prefix", "min_turn", None, 512),
        (2, "agent", NANO, "strong_first_stepdown", "cheap_stepdown", None, 2, 512),
        (3, "agent", NANO, "strong_first_stepdown", "cheap_stepdown", None, 2, 512),
    ]
    assert "stepdown_turn" not in calls[0] and "stepdown_turn" not in calls[1]
    assert "stepdown_reason" not in calls[2] and "stepdown_reason" not in calls[3]
    assert out["aq"]["routing"] == {
        "cheap_model_id": NANO,
        "strong_model_id": GPT5,
        "routing_mode": "strong_first_stepdown",
        "pin_strong": False,
        "stepdown": {"min_turn": 2, "max_prefix_tokens": 500},
        "overrides_applied": True,
        "escalated": False,
        "accept_score": None,
        "answered_by": NANO,
        "stepdown_turn": 2,
    }


def test_stepdown_single_turn_stays_strong():
    out, built = asyncio.run(_run_stepdown([{}], min_turn=2, max_prefix_tokens=500))
    assert [m for m, _ in built] == [GPT5]
    assert out["result"] == f"answer from {GPT5}"
    calls = out["aq"]["calls"]
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason")) for c in calls] == [
        (0, GPT5, "strong_prefix", "min_turn"),
    ]
    assert "stepdown_turn" not in calls[0]
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == GPT5
    assert out["aq"]["routing"]["escalated"] is False


def test_stepdown_min_turn_zero_steps_down_on_call_zero():
    out, built = asyncio.run(_run_stepdown([{"tool": ("lookup", {"query": "a"})}, {}],
                                           min_turn=0, max_prefix_tokens=500))
    assert [m for m, _ in built] == [NANO]
    assert out["result"] == f"answer from {NANO}"
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, NANO, "cheap_stepdown", 0),
        (1, NANO, "cheap_stepdown", 0),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 0
    assert out["aq"]["routing"]["answered_by"] == NANO


def test_stepdown_pin_strong_never_steps_down():
    out, built = asyncio.run(_run_stepdown(
        [{"tool": ("lookup", {"query": "a"})}, {"tool": ("lookup", {"query": "b"})}, {}],
        min_turn=0, max_prefix_tokens=500, pin_strong=True,
    ))
    assert [m for m, _ in built] == [GPT5]
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason"),
             "stepdown_turn" in c) for c in out["aq"]["calls"]] == [
        (0, GPT5, "strong_pinned", "pin_strong", False),
        (1, GPT5, "strong_pinned", "pin_strong", False),
        (2, GPT5, "strong_pinned", "pin_strong", False),
    ]
    assert out["aq"]["routing"]["pin_strong"] is True
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == GPT5
    assert out["aq"]["routing"]["escalated"] is False


def test_stepdown_max_prefix_tokens_stays_strong_then_steps_down_at_boundary():
    stayed, _ = asyncio.run(_run_stepdown([
        {"tool": ("lookup", {"query": "a"}), "usage": SimpleNamespace(requests=1, input_tokens=80, output_tokens=21)},
        {"usage": SimpleNamespace(requests=1, input_tokens=90, output_tokens=30)},
    ], min_turn=1, max_prefix_tokens=100))
    assert [(c["model_id"], c["routing_step"], c.get("stepdown_reason")) for c in stayed["aq"]["calls"]] == [
        (GPT5, "strong_prefix", "min_turn"),
        (GPT5, "strong_prefix", "max_prefix_tokens"),
    ]
    assert stayed["aq"]["routing"]["stepdown_turn"] is None and stayed["aq"]["routing"]["answered_by"] == GPT5

    stepped, _ = asyncio.run(_run_stepdown([
        {"tool": ("lookup", {"query": "a"}), "usage": SimpleNamespace(requests=1, input_tokens=80, output_tokens=21)},
        {"tool": ("lookup", {"query": "b"}), "usage": SimpleNamespace(requests=1, input_tokens=70, output_tokens=30)},
        {},
    ], min_turn=1, max_prefix_tokens=100))
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason"),
             c.get("stepdown_turn")) for c in stepped["aq"]["calls"]] == [
        (0, GPT5, "strong_prefix", "min_turn", None),
        (1, GPT5, "strong_prefix", "max_prefix_tokens", None),
        (2, NANO, "cheap_stepdown", None, 2),
    ]
    assert stepped["aq"]["routing"]["stepdown_turn"] == 2 and stepped["aq"]["routing"]["answered_by"] == NANO


@pytest.mark.parametrize("streaming,bad_usage,expected_tokens", [
    (False, None, (None, None)),
    (False, SimpleNamespace(requests=0, input_tokens=0, output_tokens=0), (None, None)),
    (False, SimpleNamespace(requests=1, input_tokens=30), (30, None)),
    (False, SimpleNamespace(requests=1, output_tokens=10), (None, 10)),
    (False, SimpleNamespace(requests=1, input_tokens=True, output_tokens=10), (None, 10)),
    (True, None, (None, None)),
    (True, SimpleNamespace(input_tokens=30), (30, None)),
    (True, SimpleNamespace(input_tokens=True, output_tokens=10), (None, 10)),
])
def test_stepdown_unknown_tokens_keep_call_strong(streaming, bad_usage, expected_tokens):
    good = SimpleNamespace(input_tokens=20, output_tokens=10)
    if not streaming:
        good = SimpleNamespace(requests=1, input_tokens=20, output_tokens=10)
    out, _ = asyncio.run(_run_stepdown([
        {"tool": ("lookup", {"query": "a"}), "usage": bad_usage},
        {"tool": ("lookup", {"query": "b"}), "usage": good},
        {},
    ], min_turn=1, max_prefix_tokens=500, streaming=streaming))
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason"), c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, GPT5, *expected_tokens, "strong_prefix", "min_turn", None),
        (1, GPT5, 20, 10, "strong_prefix", "unknown_tokens", None),
        (2, NANO, 30, 10, "cheap_stepdown", None, 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2 and out["aq"]["routing"]["answered_by"] == NANO


def test_stepdown_otel_spans_mirror_receipt_fields():
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    original = trace.get_tracer_provider
    trace.get_tracer_provider = lambda: provider
    try:
        asyncio.run(_run_stepdown([
            {"tool": ("lookup", {"query": "a"})},
            {"tool": ("lookup", {"query": "b"})},
            {},
        ], min_turn=2, max_prefix_tokens=500))
        asyncio.run(_run_stepdown([{}], min_turn=0, max_prefix_tokens=500, pin_strong=True))
    finally:
        trace.get_tracer_provider = original

    tagged = [s for s in exporter.get_finished_spans() if "aq.call.index" in (s.attributes or {})]
    assert all(s.name == "aq.model_call" for s in tagged)
    assert len(tagged) == 4
    s0, s1, s2, s_pinned = tagged
    assert {k: s0.attributes[k] for k in ("aq.call.index", "aq.call.model_id", "aq.call.routing_mode",
                                          "aq.call.routing_step", "aq.call.stepdown_reason")} == {
        "aq.call.index": 0,
        "aq.call.model_id": GPT5,
        "aq.call.routing_mode": "strong_first_stepdown",
        "aq.call.routing_step": "strong_prefix",
        "aq.call.stepdown_reason": "min_turn",
    }
    assert "aq.call.stepdown_turn" not in s0.attributes
    assert s1.attributes["aq.call.index"] == 1 and s1.attributes["aq.call.stepdown_reason"] == "min_turn"
    assert {k: s2.attributes[k] for k in ("aq.call.index", "aq.call.model_id", "aq.call.routing_mode",
                                          "aq.call.routing_step", "aq.call.stepdown_turn")} == {
        "aq.call.index": 2,
        "aq.call.model_id": NANO,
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


def test_stepdown_warmup_and_midstream_node_call_updates_stepdown_turn_and_span():
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    # Warmup node call before strong_first_stepdown starts shifts index to 1.
    resolved_warm = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": NANO,
                                      "strong_model_id": GPT5, "stepdown": {"min_turn": 1, "max_prefix_tokens": 50}}}},
        env=ON, **BOTH, nodes={"researcher": Node(MINI, max_tokens=256)},
    )
    warm_receipts = CallReceipts()
    warm_receipts.record_settings(resolved_warm.node("researcher"), "researcher", tokens_in=25, tokens_out=15)
    warm_built: list[tuple[str, dict]] = []
    warm_res, warm_routed = asyncio.run(strong_first_stepdown(
        resolved_warm, warm_receipts, lambda m, p: _run_turns(m, p), "q",
        model_factory=_scripted_factory([{}], warm_built),
    ))
    warm_out = respond(warm_res, resolved_warm, calls=warm_receipts, routed=warm_routed)
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn"))
            for c in warm_out["aq"]["calls"]] == [
        (0, "researcher", MINI, None, None),
        (1, "agent", NANO, "cheap_stepdown", 1),
    ]
    assert warm_out["aq"]["routing"]["stepdown_turn"] == 1 and warm_out["aq"]["routing"]["answered_by"] == NANO

    # Mid-flight node call completing during cheap_stepdown shifts index to 2 atomically across receipt and span.
    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": NANO,
                                      "strong_model_id": GPT5, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH, nodes={"researcher": Node(MINI, max_tokens=256)},
    )
    receipts = CallReceipts()

    async def complete_node_midstream():
        # Simulate a concurrent sub-agent recording via receipt_hooks / CallReceipts mid-flight.
        receipts.record_settings(resolved.node("researcher"), "researcher", tokens_in=25, tokens_out=15)

    built: list[tuple[str, dict]] = []
    factory = _scripted_factory([
        {"tool": ("lookup", {"query": "a"}), "usage": SimpleNamespace(input_tokens=20, output_tokens=10)},
        {"tool": ("lookup", {"query": "b"}), "on_stream": complete_node_midstream},
        {},
    ], built)

    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    original = trace.get_tracer_provider
    trace.get_tracer_provider = lambda: provider
    try:
        result, routed = asyncio.run(strong_first_stepdown(
            resolved, receipts, lambda m, p: _run_turns(m, p, streaming=True), "q", model_factory=factory,
        ))
    finally:
        trace.get_tracer_provider = original

    out = respond(result, resolved, calls=receipts, routed=routed)
    calls = out["aq"]["calls"]
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn")) for c in calls] == [
        (0, "agent", GPT5, "strong_prefix", None),
        (1, "researcher", MINI, None, None),
        (2, "agent", NANO, "cheap_stepdown", 2),
        (3, "agent", NANO, "cheap_stepdown", 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2 and out["aq"]["routing"]["answered_by"] == NANO
    tagged = {s.attributes["aq.call.index"]: s for s in exporter.get_finished_spans()
              if "aq.call.index" in (s.attributes or {})}
    assert calls[2]["index"] == calls[2]["stepdown_turn"] == tagged[2].attributes["aq.call.stepdown_turn"] == 2
    assert tagged[3].attributes["aq.call.stepdown_turn"] == 2


def test_stepdown_concurrent_cheap_calls_share_first_completed_stepdown_turn():
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    first_started = asyncio.Event()
    second_finished = asyncio.Event()

    class ConcurrentModel:
        def __init__(self, model_id: str) -> None:
            self.model = model_id

        async def get_response(self, system_instructions=None, input=None, **kwargs):
            tag = input[0]
            if tag == "first-cheap":
                first_started.set()
                await second_finished.wait()
            elif tag == "second-cheap":
                await first_started.wait()
            return _response(f"{tag}:{self.model}", usage=SimpleNamespace(requests=1, input_tokens=20, output_tokens=10))

        def stream_response(self, system_instructions=None, input=None, **kwargs):
            async def _events():
                tag = input[0]
                if tag == "first-cheap":
                    first_started.set()
                    await second_finished.wait()
                elif tag == "second-cheap":
                    await first_started.wait()
                yield SimpleNamespace(type="response.output_text.delta", delta=f"{tag}:{self.model}")
                yield SimpleNamespace(type="response.completed",
                                      response=SimpleNamespace(usage=SimpleNamespace(input_tokens=20, output_tokens=10)))

            return _events()

    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": NANO,
                                      "strong_model_id": GPT5, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    original = trace.get_tracer_provider
    trace.get_tracer_provider = lambda: provider

    async def drive(model, prompt):
        async def consume(tag: str):
            with trace.get_tracer("test").start_as_current_span(f"call-{tag}"):
                async for _ in model.stream_response("p", [tag]):
                    pass
            if tag == "second-cheap":
                second_finished.set()

        await consume("strong-0")
        await asyncio.gather(consume("first-cheap"), consume("second-cheap"))
        return "ok"

    try:
        result, routed = asyncio.run(strong_first_stepdown(
            resolved, receipts, drive, "q", model_factory=lambda model_id: ConcurrentModel(model_id),
        ))
    finally:
        trace.get_tracer_provider = original

    out = respond(result, resolved, calls=receipts, routed=routed)
    calls = out["aq"]["calls"]
    assert [(c["index"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn")) for c in calls] == [
        (0, GPT5, "strong_prefix", None),
        (1, NANO, "cheap_stepdown", 1),
        (2, NANO, "cheap_stepdown", 1),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 1 and out["aq"]["routing"]["answered_by"] == NANO
    tagged = {s.attributes["aq.call.index"]: s for s in exporter.get_finished_spans()
              if "aq.call.index" in (s.attributes or {})}
    assert tagged[1].attributes["aq.call.stepdown_turn"] == 1
    assert tagged[2].attributes["aq.call.stepdown_turn"] == 1


def test_stepdown_zero_calls_falls_back_to_strong_model_id_and_lazy_model_property():
    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": NANO,
                                      "strong_model_id": GPT5, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    built: list[str] = []
    receipts = CallReceipts()
    proxy = stepdown_model(resolved, receipts, model_factory=lambda model_id: built.append(model_id) or FakeModel(model_id))
    assert proxy.model == GPT5 and proxy.stepdown_turn is None
    assert built == []

    result, routed = asyncio.run(strong_first_stepdown(
        resolved, receipts, lambda model, prompt: f"cached:{prompt}", "q",
        model_factory=lambda model_id: built.append(model_id) or FakeModel(model_id),
    ))
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert built == []
    assert out["result"] == "cached:q" and out["aq"]["calls"] == []
    assert out["aq"]["routing"]["routing_mode"] == "strong_first_stepdown"
    assert out["aq"]["routing"]["pin_strong"] is False
    assert out["aq"]["routing"]["escalated"] is False
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == GPT5


def test_stepdown_requires_stepdown_routing():
    plain = resolve({}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="no routing"):
        stepdown_model(plain, CallReceipts(), model_factory=FakeModel)
    with pytest.raises(OverrideError, match="no routing"):
        asyncio.run(strong_first_stepdown(plain, CallReceipts(), lambda m, p: "ok", "q", model_factory=FakeModel))
    for setting in (SETTING, {**SETTING, "mode": "cheap_first"}):
        r = resolve({"aq_overrides": {"routing": setting}}, env=ON, **BOTH)
        with pytest.raises(OverrideError, match="strong_first_stepdown runs only strong_first_stepdown"):
            stepdown_model(r, CallReceipts(), model_factory=FakeModel)
        with pytest.raises(OverrideError, match="strong_first_stepdown runs only strong_first_stepdown"):
            asyncio.run(strong_first_stepdown(r, CallReceipts(), lambda m, p: "ok", "q", model_factory=FakeModel))


def test_route_dispatches_both_modes_and_works_for_own_routing_in_production():
    plain = resolve({}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="no routing"):
        asyncio.run(route(plain, CallReceipts(), lambda m, p: "ok", "q", model_factory=FakeModel))

    own = Routing(NANO, GPT5, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
    prod, _ = asyncio.run(_run_stepdown(
        [{"tool": ("lookup", {"query": "a"})}, {}], env={}, own_routing=own, use_route=True,
    ))
    assert prod["aq"]["routing"]["overrides_applied"] is False
    assert prod["aq"]["routing"]["routing_mode"] == "strong_first_stepdown"
    assert prod["aq"]["routing"]["stepdown_turn"] == 1
    assert prod["aq"]["routing"]["answered_by"] == NANO

    for extra_mode in ({}, {"mode": "cheap_first"}):
        r = resolve({"aq_overrides": {"routing": {**SETTING, **extra_mode}}}, env=ON, **BOTH)
        with pytest.raises(OverrideError, match="no accept check named confidence"):
            asyncio.run(route(r, CallReceipts(), lambda m, p: "ok", "q", model_factory=FakeModel))
        receipts = CallReceipts()
        result, routed = asyncio.run(route(
            r, receipts, lambda model, prompt: _run_turns(model, prompt), "q",
            {"confidence": lambda _: 0.9}, model_factory=FakeModel,
        ))
        out = respond(result, r, calls=receipts, routed=routed)
        assert out["aq"]["routing"]["answered_by"] == NANO and out["aq"]["routing"]["escalated"] is False


def test_stepdown_model_updates_model_property_after_stepdown_and_forwards_custom_attrs():
    class RichModel(FakeModel):
        custom_tag = "custom-ok"

    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": NANO,
                                      "strong_model_id": GPT5, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    proxy = stepdown_model(resolved, receipts, model_factory=lambda model_id: RichModel(model_id))
    assert proxy.model == GPT5
    assert proxy.custom_tag == "custom-ok"
    asyncio.run(_run_turns(proxy, "first"))
    assert proxy.model == GPT5 and proxy.stepdown_turn is None
    asyncio.run(_run_turns(proxy, "second"))
    assert proxy.model == NANO and proxy.stepdown_turn == 1
    # Test importlib reload keeps lazy behavior clean.
    mod = importlib.import_module("humax_overrides.openai_agents")
    assert hasattr(mod, "stepdown_model")


def test_stepdown_with_fake_agents_sdk_module_covers_model_abc_provider_and_receipt_hooks(monkeypatch):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from humax_overrides.openai_agents import receipt_hooks

    class BaseModel:
        pass

    provider_calls: list[tuple[str, dict, str]] = []

    class FakeMultiProvider:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get_model(self, model_id: str):
            provider_calls.append(("multi", self.kwargs, model_id))
            return FakeModel(model_id)

    class FakeOpenAIProvider:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get_model(self, model_id: str):
            provider_calls.append(("openai", self.kwargs, model_id))
            return FakeModel(model_id)

    fake_agents = SimpleNamespace(RunHooks=object)
    fake_models = SimpleNamespace()
    fake_iface = SimpleNamespace(Model=BaseModel)
    fake_multi = SimpleNamespace(MultiProvider=FakeMultiProvider)
    fake_openai_prov = SimpleNamespace(OpenAIProvider=FakeOpenAIProvider)
    monkeypatch.setitem(sys.modules, "agents", fake_agents)
    monkeypatch.setitem(sys.modules, "agents.models", fake_models)
    monkeypatch.setitem(sys.modules, "agents.models.interface", fake_iface)
    monkeypatch.setitem(sys.modules, "agents.models.multi_provider", fake_multi)
    monkeypatch.setitem(sys.modules, "agents.models.openai_provider", fake_openai_prov)

    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": NANO,
                                      "strong_model_id": GPT5, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH, nodes={"researcher": Node(MINI, max_tokens=256)},
    )
    receipts = CallReceipts()
    hooks = receipt_hooks(receipts)
    node_agent = _stub_agent(name="researcher", model=MINI, max_tokens=256)

    exporter = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    orig_tp = trace.get_tracer_provider
    trace.get_tracer_provider = lambda: tp
    try:
        proxy = stepdown_model(resolved, receipts)
        assert isinstance(proxy, BaseModel)

        async def drive(model, prompt):
            await model.get_response("p", [prompt])
            # Mid-flight sub-agent call via receipt_hooks lands before cheap_stepdown completes.
            await hooks.on_llm_end(None, node_agent, _response("node", usage=SimpleNamespace(
                requests=1, input_tokens=15, output_tokens=5)))
            await model.get_response("p", ["next"])
            return "done"

        result, routed = asyncio.run(strong_first_stepdown(resolved, receipts, drive, "q", api_key="k"))
    finally:
        trace.get_tracer_provider = orig_tp

    out = respond(result, resolved, calls=receipts, routed=routed)
    assert provider_calls == [("openai", {"api_key": "k"}, GPT5), ("openai", {"api_key": "k"}, NANO)]
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn"))
            for c in out["aq"]["calls"]] == [
        (0, "agent", GPT5, "strong_prefix", None),
        (1, "researcher", MINI, None, None),
        (2, "agent", NANO, "cheap_stepdown", 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2
    spans = {s.attributes["aq.call.index"]: s.attributes for s in exporter.get_finished_spans()
             if "aq.call.index" in (s.attributes or {})}
    assert spans[2]["aq.call.stepdown_turn"] == 2

    # Empty extra uses MultiProvider fallback cleanly.
    asyncio.run(cheap_first(
        resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE),
        CallReceipts(), lambda m, p: _run_turns(m, p), "q", {"confidence": lambda _: 0.9},
    ))
    assert provider_calls[-1] == ("multi", {}, NANO)


def test_stream_response_handles_awaitable_stream_and_missing_completion_event():
    class CoroutineStreamModel:
        model = GPT5

        async def get_response(self, *args, **kwargs):
            return _response("ok")

        async def stream_response(self, *args, **kwargs):
            async def _gen():
                yield SimpleNamespace(type="response.output_text.delta", delta="partial")

            return _gen()

    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": NANO,
                                      "strong_model_id": GPT5, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    proxy = stepdown_model(resolved, receipts, model_factory=lambda _: CoroutineStreamModel())

    async def drive():
        chunks = [ev.delta async for ev in proxy.stream_response("p", ["q"])]
        await proxy.get_response("p", ["q2"])
        return "".join(chunks)

    text = asyncio.run(drive())
    assert text == "partial"
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c.get("stepdown_reason"))
            for c in receipts.receipts()] == [
        (0, GPT5, None, None, "min_turn"),
        (1, GPT5, 50, 9, "unknown_tokens"),
    ]


def _importable(*names: str) -> bool:
    try:
        for name in names:
            importlib.import_module(name)
    except Exception:
        return False
    return True


def test_routed_max_tokens_override_applied_to_model_settings_and_preserved():
    seen: list[tuple[str, int | None, float | None]] = []

    class CapturingModel(FakeModel):
        async def get_response(self, system_instructions=None, input=None, model_settings=None, **kwargs):
            seen.append((self.model, getattr(model_settings, "max_tokens", None),
                         getattr(model_settings, "temperature", None)))
            return await super().get_response(system_instructions, input, **kwargs)

        def stream_response(self, system_instructions=None, input=None, model_settings=None, **kwargs):
            seen.append((f"stream:{self.model}", getattr(model_settings, "max_tokens", None),
                         getattr(model_settings, "temperature", None)))
            return super().stream_response(system_instructions, input, **kwargs)

    agent = _stub_agent(model=MINI, max_tokens=512, temperature=0.2)
    payload_step = {"aq_overrides": {"max_tokens": 128, "routing": {
        "mode": "strong_first_stepdown", "cheap_model_id": NANO, "strong_model_id": GPT5,
        "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
    }}}
    resolved_step = resolve_for_agent(payload_step, agent, allowed_models=ALLOWED, env=ON,
                                      accept_checks=CHECKS,
                                      routing_modes=["cheap_first", "strong_first_stepdown"])
    assert resolved_step.max_tokens == 128
    caller_ms = SimpleNamespace(max_tokens=512, temperature=0.2)
    receipts = CallReceipts()

    async def drive_step(model, prompt):
        # Positional and keyword model_settings both receive overridden max_tokens without mutating caller_ms.
        await model.get_response("p", [prompt], model_settings=caller_ms)
        async for _ in model.stream_response("p", ["turn2"], caller_ms):
            pass
        return "ok"

    res, routed = asyncio.run(strong_first_stepdown(
        resolved_step, receipts, drive_step, "q", model_factory=lambda mid: CapturingModel(mid),
    ))
    out = respond(res, resolved_step, calls=receipts, routed=routed)
    assert caller_ms.max_tokens == 512
    assert seen == [(GPT5, 128, 0.2), (f"stream:{NANO}", 128, 0.2)]
    assert [c["max_tokens"] for c in out["aq"]["calls"]] == [128, 128]
    assert out["aq"]["max_tokens"] == 128

    # cheap_first also applies max_tokens override.
    seen.clear()
    resolved_cheap = resolve_for_agent(
        {"aq_overrides": {"max_tokens": 96, "routing": SETTING}}, agent, allowed_models=ALLOWED, env=ON,
        accept_checks=CHECKS,
    )
    receipts_cheap = CallReceipts()

    async def drive_cheap(model, prompt):
        await model.get_response("p", [prompt], SimpleNamespace(max_tokens=512, temperature=0.4))
        return "ok"

    asyncio.run(cheap_first(
        resolved_cheap, receipts_cheap, drive_cheap, "q", {"confidence": lambda _: 0.9},
        model_factory=lambda mid: CapturingModel(mid),
    ))
    assert seen == [(NANO, 96, 0.4)]


@pytest.mark.skipif(not _importable("agents"), reason="needs openai-agents")
def test_runner_with_receipt_hooks_avoids_double_receipts_and_early_min_turn():
    from agents import Agent, ModelSettings, RunConfig, Runner, Usage, function_tool
    from agents.items import ModelResponse
    from agents.models.interface import Model, ModelProvider
    from openai.types.responses import (
        Response, ResponseCompletedEvent, ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText,
    )

    from humax_overrides.openai_agents import apply_node, receipt_hooks

    class ScriptRunnerModel(Model):
        def __init__(self, model_id: str, script: list[dict], calls_seen: list[tuple[str, int | None]]):
            self.model = model_id
            self._script = script
            self._calls_seen = calls_seen

        async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                               handoffs, tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
            self._calls_seen.append((self.model, model_settings.max_tokens))
            seq = len(self._calls_seen)
            step = self._script.pop(0)
            if "tool" in step:
                name, args_json = step["tool"]
                out = [ResponseFunctionToolCall(id=f"fc_{seq}", call_id=f"call_{seq}", name=name,
                                              arguments=args_json, type="function_call")]
            else:
                out = [ResponseOutputMessage(
                    id=f"msg_{seq}", role="assistant", status="completed", type="message",
                    content=[ResponseOutputText(type="output_text", text=step["text"], annotations=[])],
                )]
            return ModelResponse(output=out, usage=Usage(requests=1, input_tokens=100, output_tokens=20,
                                                         total_tokens=120), response_id=f"resp_{seq}")

        def stream_response(self, system_instructions, input, model_settings, tools, output_schema,
                            handoffs, tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
            self._calls_seen.append((f"stream:{self.model}", model_settings.max_tokens))
            seq = len(self._calls_seen)
            step = self._script.pop(0)

            async def _ev():
                msg = ResponseOutputMessage(
                    id=f"msg_{seq}", role="assistant", status="completed", type="message",
                    content=[ResponseOutputText(type="output_text", text=step["text"], annotations=[])],
                )
                resp = Response(
                    id=f"resp_s{seq}", created_at=0, model=self.model, object="response", output=[msg],
                    parallel_tool_calls=True, tool_choice="auto", tools=[], status="completed",
                    usage={"input_tokens": 40, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                           "output_tokens": 10, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 50},
                )
                yield ResponseCompletedEvent(type="response.completed", response=resp, sequence_number=0)

            return _ev()

    @function_tool
    def lookup(query: str) -> str:
        return f"fact:{query}"

    # 1. Single-turn and multi-turn (min_turn=2) via both clone(model=...) and RunConfig(model_provider=...).
    for via_provider in (False, True):
        for min_turn, script_template, expected_models in (
            (2, [{"text": "one"}], [GPT5]),
            (2, [{"tool": ("lookup", '{"query":"a"}')}, {"tool": ("lookup", '{"query":"b"}')}, {"text": "done"}],
             [GPT5, GPT5, NANO]),
        ):
            script = list(script_template)
            seen: list[tuple[str, int | None]] = []
            agent = Agent(name="Support", instructions="p", model=MINI,
                          model_settings=ModelSettings(max_tokens=512), tools=[lookup])
            resolved = resolve_for_agent(
                {"aq_overrides": {"routing": {
                    "mode": "strong_first_stepdown", "cheap_model_id": NANO, "strong_model_id": GPT5,
                    "stepdown": {"min_turn": min_turn, "max_prefix_tokens": 500},
                }}},
                agent, allowed_models=ALLOWED, env=ON, routing_modes=["strong_first_stepdown"],
            )
            receipts = CallReceipts()

            async def run_agent(model, prompt):
                if via_provider:
                    class RoutedProvider(ModelProvider):
                        def get_model(self, model_name: str | None) -> Model:
                            return model

                    cfg = RunConfig(model_provider=RoutedProvider(), tracing_disabled=True)
                    res = await Runner.run(agent, prompt, hooks=receipt_hooks(receipts), run_config=cfg)
                else:
                    cfg = RunConfig(tracing_disabled=True)
                    res = await Runner.run(agent.clone(model=model), prompt, hooks=receipt_hooks(receipts),
                                           run_config=cfg)
                return res.final_output

            result, routed = asyncio.run(strong_first_stepdown(
                resolved, receipts, run_agent, "q",
                model_factory=lambda mid: ScriptRunnerModel(mid, script, seen),
            ))
            out = respond(result, resolved, calls=receipts, routed=routed)
            assert [m for m, _ in seen] == expected_models
            assert [c["model_id"] for c in out["aq"]["calls"]] == expected_models
            assert all(c["node"] == "agent" for c in out["aq"]["calls"])
            assert [(c["tokens_in"], c["tokens_out"]) for c in out["aq"]["calls"]] == [(100, 20)] * len(expected_models)

    # 2. Streaming Runner.run_streamed with receipt_hooks also records once across clone and model_provider.
    for via_provider in (False, True):
        script = [{"text": "streamed"}]
        seen = []
        agent = Agent(name="Support", instructions="p", model=MINI, model_settings=ModelSettings(max_tokens=512))
        resolved = resolve_for_agent(
            {"aq_overrides": {"routing": {
                "mode": "strong_first_stepdown", "cheap_model_id": NANO, "strong_model_id": GPT5,
                "stepdown": {"min_turn": 2, "max_prefix_tokens": 500},
            }}},
            agent, allowed_models=ALLOWED, env=ON, routing_modes=["strong_first_stepdown"],
        )
        receipts = CallReceipts()

        async def run_streamed(model, prompt):
            if via_provider:
                class RoutedProvider(ModelProvider):
                    def get_model(self, model_name: str | None) -> Model:
                        return model

                cfg = RunConfig(model_provider=RoutedProvider(), tracing_disabled=True)
                sr = Runner.run_streamed(agent, prompt, hooks=receipt_hooks(receipts), run_config=cfg)
            else:
                cfg = RunConfig(tracing_disabled=True)
                sr = Runner.run_streamed(agent.clone(model=model), prompt, hooks=receipt_hooks(receipts),
                                         run_config=cfg)
            async for _ in sr.stream_events():
                pass
            return sr.final_output

        asyncio.run(strong_first_stepdown(
            resolved, receipts, run_streamed, "q",
            model_factory=lambda mid: ScriptRunnerModel(mid, script, seen),
        ))
        assert [(c["index"], c["node"], c["model_id"], c["tokens_in"], c["tokens_out"])
                for c in receipts.receipts()] == [(0, "agent", GPT5, 40, 10)]

    # 3. Handoff to a node agent still records the node agent's receipt via receipt_hooks while main agent is deduped.
    node_script = [{"text": "from-researcher"}]
    main_script = [{"tool": ("transfer_to_researcher", "{}")}]
    seen_main: list[tuple[str, int | None]] = []
    seen_node: list[tuple[str, int | None]] = []
    researcher_model = ScriptRunnerModel(MINI, node_script, seen_node)
    researcher = Agent(name="researcher", instructions="r", model=researcher_model,
                       model_settings=ModelSettings(max_tokens=256))
    main_agent = Agent(name="Support", instructions="p", model=MINI,
                       model_settings=ModelSettings(max_tokens=512), handoffs=[researcher])
    resolved_nodes = resolve_for_agent(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": NANO, "strong_model_id": GPT5,
            "stepdown": {"min_turn": 2, "max_prefix_tokens": 500},
        }}},
        main_agent, allowed_models=ALLOWED, env=ON, nodes=[researcher],
        routing_modes=["strong_first_stepdown"],
    )
    receipts_nodes = CallReceipts()

    async def run_handoff(model, prompt):
        res = await Runner.run(
            main_agent.clone(model=model, handoffs=[apply_node(researcher, resolved_nodes,
                                                               model_factory=lambda _: researcher_model)]),
            prompt, hooks=receipt_hooks(receipts_nodes), run_config=RunConfig(tracing_disabled=True),
        )
        return res.final_output

    asyncio.run(strong_first_stepdown(
        resolved_nodes, receipts_nodes, run_handoff, "q",
        model_factory=lambda mid: ScriptRunnerModel(mid, main_script, seen_main),
    ))
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c["max_tokens"])
            for c in receipts_nodes.receipts()] == [
        (0, "agent", GPT5, "strong_prefix", 512),
        (1, "researcher", MINI, None, 256),
    ]


@pytest.mark.skipif(not _importable("agents"), reason="needs openai-agents")
def test_runner_applies_max_tokens_override_to_model_settings():
    from agents import Agent, ModelSettings, RunConfig, Runner, Usage
    from agents.items import ModelResponse
    from agents.models.interface import Model
    from openai.types.responses import Response, ResponseCompletedEvent, ResponseOutputMessage, ResponseOutputText

    seen_settings: list[tuple[str, int | None, float | None]] = []

    class InspectModel(Model):
        def __init__(self, model_id: str, streaming: bool = False):
            self.model = model_id
            self._streaming = streaming

        async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                               handoffs, tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
            seen_settings.append((self.model, model_settings.max_tokens, model_settings.temperature))
            out = [ResponseOutputMessage(
                id="msg_1", role="assistant", status="completed", type="message",
                content=[ResponseOutputText(type="output_text", text="ok", annotations=[])],
            )]
            return ModelResponse(output=out, usage=Usage(requests=1, input_tokens=20, output_tokens=5,
                                                         total_tokens=25), response_id="resp_1")

        def stream_response(self, system_instructions, input, model_settings, tools, output_schema,
                            handoffs, tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
            seen_settings.append((f"stream:{self.model}", model_settings.max_tokens, model_settings.temperature))

            async def _ev():
                msg = ResponseOutputMessage(
                    id="msg_1", role="assistant", status="completed", type="message",
                    content=[ResponseOutputText(type="output_text", text="ok", annotations=[])],
                )
                resp = Response(
                    id="resp_s1", created_at=0, model=self.model, object="response", output=[msg],
                    parallel_tool_calls=True, tool_choice="auto", tools=[], status="completed",
                    usage={"input_tokens": 20, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                           "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 25},
                )
                yield ResponseCompletedEvent(type="response.completed", response=resp, sequence_number=0)

            return _ev()

    agent = Agent(name="Support", instructions="p", model=MINI,
                  model_settings=ModelSettings(max_tokens=512, temperature=0.3))
    resolved = resolve_for_agent(
        {"aq_overrides": {"max_tokens": 128, "routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": NANO, "strong_model_id": GPT5,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        agent, allowed_models=ALLOWED, env=ON, accept_checks=CHECKS,
        routing_modes=["cheap_first", "strong_first_stepdown"],
    )
    receipts = CallReceipts()

    async def run_sync(model, prompt):
        res = await Runner.run(agent.clone(model=model), prompt, run_config=RunConfig(tracing_disabled=True))
        return res.final_output

    result, routed = asyncio.run(strong_first_stepdown(
        resolved, receipts, run_sync, "q", model_factory=lambda mid: InspectModel(mid),
    ))
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert seen_settings == [(GPT5, 128, 0.3)]
    assert out["aq"]["max_tokens"] == 128 and out["aq"]["calls"][0]["max_tokens"] == 128
    assert agent.model_settings.max_tokens == 512

    seen_settings.clear()
    receipts_stream = CallReceipts()

    async def run_stream(model, prompt):
        sr = Runner.run_streamed(agent.clone(model=model), prompt, run_config=RunConfig(tracing_disabled=True))
        async for _ in sr.stream_events():
            pass
        return sr.final_output

    asyncio.run(strong_first_stepdown(
        resolved, receipts_stream, run_stream, "q", model_factory=lambda mid: InspectModel(mid),
    ))
    assert seen_settings == [(f"stream:{GPT5}", 128, 0.3)]
    assert receipts_stream.receipts()[0]["max_tokens"] == 128


def test_stream_response_early_break_and_midstream_error_record_receipts_and_dedup_markers():
    from contextlib import aclosing

    from humax_overrides.openai_agents import _consume_proxy_recorded

    closed_streams: list[str] = []

    class TrackingStreamModel:
        def __init__(self, model_id: str, events_queue: list[tuple[str, list]]):
            self.model = model_id
            self._queue = events_queue

        def stream_response(self, system_instructions=None, input=None, **kwargs):
            tag, items = self._queue.pop(0)

            async def _gen():
                try:
                    for item in items:
                        if isinstance(item, BaseException):
                            raise item
                        yield item
                finally:
                    closed_streams.append(tag)

            return _gen()

        async def get_response(self, system_instructions=None, input=None, **kwargs):
            return _response(f"answer from {self.model}", usage=SimpleNamespace(requests=1, input_tokens=15,
                                                                                output_tokens=5))

    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": NANO, "strong_model_id": GPT5,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )

    # 1. Breaking right on response.completed records usage AND marks dedup markers (output_item and empty_response_id).
    out_item = SimpleNamespace(type="message", text="done")
    completed_with_output = SimpleNamespace(
        type="response.completed",
        response=SimpleNamespace(id="resp_1", output=[out_item],
                                 usage=SimpleNamespace(input_tokens=45, output_tokens=11)),
    )
    completed_empty = SimpleNamespace(
        type="response.completed",
        response=SimpleNamespace(id="resp_empty", output=[],
                                 usage=SimpleNamespace(input_tokens=20, output_tokens=0)),
    )
    queue1 = [
        ("break-on-completed-aclosing", [
            SimpleNamespace(type="response.output_text.delta", delta="hi"),
            completed_with_output,
            SimpleNamespace(type="response.trailing", delta="ignored"),
        ]),
        ("break-on-completed-bare", [
            completed_empty,
            SimpleNamespace(type="response.trailing", delta="ignored"),
        ]),
    ]
    receipts1 = CallReceipts()
    proxy1 = stepdown_model(resolved, receipts1, model_factory=lambda mid: TrackingStreamModel(mid, queue1))

    async def drive1():
        async with aclosing(proxy1.stream_response("p", ["q1"])) as s:
            async for ev in s:
                if ev.type == "response.completed":
                    break
        async for ev in proxy1.stream_response("p", ["q2"]):
            if ev.type == "response.completed":
                break

    asyncio.run(drive1())
    assert "break-on-completed-aclosing" in closed_streams
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"])
            for c in receipts1.receipts()] == [
        (0, GPT5, 45, 11, "strong_prefix"),
        (1, NANO, 20, 0, "cheap_stepdown"),
    ]
    assert _consume_proxy_recorded(receipts1, SimpleNamespace(output=[out_item], response_id="resp_1")) is True
    assert _consume_proxy_recorded(receipts1, SimpleNamespace(output=[], response_id="resp_empty")) is True

    # 2. Early break before response.completed + mid-stream error record unknown_tokens and close inner stream;
    #    pre-chunk error and unopened close record nothing.
    closed_streams.clear()
    queue2 = [
        ("early-break", [
            SimpleNamespace(type="response.output_text.delta", delta="partial"),
            SimpleNamespace(type="response.completed",
                            response=SimpleNamespace(usage=SimpleNamespace(input_tokens=20, output_tokens=5))),
        ]),
        ("mid-error", [
            SimpleNamespace(type="response.output_text.delta", delta="partial"),
            RuntimeError("stream cut"),
        ]),
        ("pre-error", [
            RuntimeError("connect failed"),
        ]),
    ]
    receipts2 = CallReceipts()
    proxy2 = stepdown_model(resolved, receipts2, model_factory=lambda mid: TrackingStreamModel(mid, queue2))

    async def drive2():
        async with aclosing(proxy2.stream_response("p", ["q1"])) as s:
            async for _ in s:
                break
        with pytest.raises(RuntimeError, match="stream cut"):
            async for _ in proxy2.stream_response("p", ["q2"]):
                pass
        with pytest.raises(RuntimeError, match="connect failed"):
            async for _ in proxy2.stream_response("p", ["q3"]):
                pass
        unused = proxy2.stream_response("p", ["q4"])
        await unused.aclose()
        await proxy2.get_response("p", ["q5"])

    asyncio.run(drive2())
    assert closed_streams == ["early-break", "mid-error", "pre-error"]
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason")) for c in receipts2.receipts()] == [
        (0, GPT5, None, None, "strong_prefix", "min_turn"),
        (1, GPT5, None, None, "strong_prefix", "unknown_tokens"),
        (2, GPT5, 15, 5, "strong_prefix", "unknown_tokens"),
    ]

    # 3. Bare async for break (without aclosing) records via __del__ before next call.
    queue3 = [
        ("bare-break", [
            SimpleNamespace(type="response.output_text.delta", delta="p1"),
            SimpleNamespace(type="response.completed",
                            response=SimpleNamespace(usage=SimpleNamespace(input_tokens=20, output_tokens=5))),
        ]),
    ]
    receipts3 = CallReceipts()
    proxy3 = stepdown_model(resolved, receipts3, model_factory=lambda mid: TrackingStreamModel(mid, queue3))

    async def drive3():
        async for _ in proxy3.stream_response("p", ["q1"]):
            break
        await proxy3.get_response("p", ["q2"])

    asyncio.run(drive3())
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c.get("stepdown_reason"))
            for c in receipts3.receipts()] == [
        (0, GPT5, None, None, "min_turn"),
        (1, GPT5, 15, 5, "unknown_tokens"),
    ]


def test_routed_calls_do_not_inherit_or_leak_agent_reasoning_settings():
    from dataclasses import dataclass

    @dataclass
    class StubModelSettings:
        max_tokens: int | None = None
        temperature: float | None = None
        reasoning: object | None = None

        def resolve(self, override: object) -> StubModelSettings:
            # Mirrors agents.ModelSettings.resolve: None fields in override do NOT clear base fields.
            mt = getattr(override, "max_tokens", None) if not isinstance(override, dict) else override.get("max_tokens")
            r = getattr(override, "reasoning", None) if not isinstance(override, dict) else override.get("reasoning")
            return StubModelSettings(
                max_tokens=mt if mt is not None else self.max_tokens,
                temperature=self.temperature,
                reasoning=r if r is not None else self.reasoning,
            )

    seen: list[tuple[str, object, object]] = []

    class InspectModel(FakeModel):
        async def get_response(self, system_instructions=None, input=None, model_settings=None, **kwargs):
            mt = model_settings.get("max_tokens") if isinstance(model_settings, dict) else getattr(
                model_settings, "max_tokens", None)
            rs = model_settings.get("reasoning") if isinstance(model_settings, dict) else getattr(
                model_settings, "reasoning", None)
            seen.append((self.model, mt, rs))
            return await super().get_response(system_instructions, input, **kwargs)

        def stream_response(self, system_instructions=None, input=None, model_settings=None, **kwargs):
            mt = model_settings.get("max_tokens") if isinstance(model_settings, dict) else getattr(
                model_settings, "max_tokens", None)
            rs = model_settings.get("reasoning") if isinstance(model_settings, dict) else getattr(
                model_settings, "reasoning", None)
            seen.append((f"stream:{self.model}", mt, rs))
            return super().stream_response(system_instructions, input, **kwargs)

    # 1. resolve_for_agent does NOT stamp inherited reasoning_effort when routing is active (override or own routing).
    agent_with_reasoning = _stub_agent(model=GPT5, max_tokens=None, effort="high")
    resolved_step = resolve_for_agent(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": NANO, "strong_model_id": GPT5,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        agent_with_reasoning, allowed_models=ALLOWED, env=ON,
        routing_modes=["strong_first_stepdown"],
    )
    assert resolved_step.reasoning_effort is None
    assert resolved_step.aq()["reasoning_effort"] is None
    assert "humax.override.reasoning_effort" not in resolved_step.span_attributes()

    own_routing = Routing(NANO, GPT5, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
    resolved_own = resolve_for_agent(
        {"prompt": "q"}, _stub_agent(model=GPT5, max_tokens=None, effort="xhigh"),
        allowed_models=ALLOWED, env=ON, routing=own_routing, routing_modes=["strong_first_stepdown"],
    )
    assert resolved_own.reasoning_effort is None

    # 2. Proxy clears inherited reasoning even when max_tokens is None, across dataclass/ModelSettings, dict, and
    #    SimpleNamespace (both keyword and positional), without mutating caller's model_settings.
    dc_ms = StubModelSettings(max_tokens=None, temperature=0.2, reasoning=SimpleNamespace(effort="high"))
    dict_ms = {"max_tokens": None, "temperature": 0.2, "reasoning": {"effort": "high"}}
    ns_ms = SimpleNamespace(max_tokens=None, temperature=0.2, reasoning=SimpleNamespace(effort="high"))

    receipts = CallReceipts()

    async def drive_no_max(model, prompt):
        await model.get_response("p", [prompt], model_settings=dc_ms)
        async for _ in model.stream_response("p", ["t2"], dict_ms):
            pass
        await model.get_response("p", ["t3"], ns_ms)
        return "ok"

    asyncio.run(strong_first_stepdown(
        resolved_step, receipts, drive_no_max, "q", model_factory=lambda mid: InspectModel(mid),
    ))
    assert seen == [(GPT5, None, None), (f"stream:{NANO}", None, None), (NANO, None, None)]
    assert dc_ms.reasoning == SimpleNamespace(effort="high")
    assert dict_ms["reasoning"] == {"effort": "high"}
    assert ns_ms.reasoning == SimpleNamespace(effort="high")

    # 3. With max_tokens set too, BOTH max_tokens override AND reasoning=None apply without mutating caller's settings.
    seen.clear()
    resolved_with_max = resolve_for_agent(
        {"aq_overrides": {"max_tokens": 128, "routing": SETTING}},
        _stub_agent(model=GPT5, max_tokens=512, effort="high"),
        allowed_models=ALLOWED, env=ON, accept_checks=CHECKS,
    )
    assert resolved_with_max.reasoning_effort is None
    dc_ms2 = StubModelSettings(max_tokens=512, temperature=0.3, reasoning=SimpleNamespace(effort="high"))
    receipts2 = CallReceipts()

    async def drive_with_max(model, prompt):
        await model.get_response("p", [prompt], model_settings=dc_ms2)
        return "ok"

    asyncio.run(cheap_first(
        resolved_with_max, receipts2, drive_with_max, "q", {"confidence": lambda _: 0.9},
        model_factory=lambda mid: InspectModel(mid),
    ))
    assert seen == [(NANO, 128, None)]
    assert dc_ms2.max_tokens == 512 and dc_ms2.reasoning == SimpleNamespace(effort="high")

