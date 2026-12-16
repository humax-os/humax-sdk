"""Cheap-first and strong-first step-down routing (contract versions 7 and 8) in LangGraph with fake models.

No network or LangChain installation is required so all tests run without optional extras.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, closing
import importlib
import sys
import types

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, ValidationError

from humax_overrides import ENV_FLAG, CallReceipts, Node, OverrideError, Routing, resolve, respond
import humax_overrides.langgraph as lg

ON = {ENV_FLAG: "true"}
LITE = "openai:gpt-4.1-mini"
PRO = "openai:gpt-4.1"
MICRO = "openai:gpt-4.1-nano"
ALLOWED = [LITE, PRO, MICRO]
BASE = {
    "system_prompt": "p",
    "model_id": LITE,
    "allowed_models": ALLOWED,
    "max_tokens": 512,
    "provider": "auto",
    "accept_checks": ["confidence", "cites_station"],
}
BOTH = {**BASE, "routing_modes": ["cheap_first", "strong_first_stepdown"]}
SETTING = {"cheap_model_id": MICRO, "strong_model_id": PRO, "accept": {"kind": "confidence", "threshold": 0.7}}
ANSWERS = {MICRO: "Rain was 98.3 mm, I think.", PRO: "Rain was 98.3 mm at GM000010147."}


class FakeMessage:
    def __init__(self, content="", *, tool_calls=None, usage_metadata=None, response_metadata=None):
        self.content = content
        self.tool_calls = list(tool_calls or [])
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata or {}


class FakeGraph:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, prompt):
        return self._fn(prompt)


class FakeChatModel:
    def __init__(self, settings, *, responses=None, bound_tools=(), structured_schema=None, **extra):
        self.settings = settings
        self.model_id = settings.model_id
        self.extra = dict(extra)
        self.bound_tools = tuple(bound_tools)
        self.structured_schema = structured_schema
        self.custom_tag = f"tag:{self.model_id}"
        self._responses = responses
        self._private_secret = "hidden"

    def _next_step(self, messages):
        if callable(self._responses):
            return self._responses(self, messages)
        if isinstance(self._responses, list):
            return self._responses.pop(0)
        return {"content": ANSWERS[self.model_id], "usage_metadata": {"input_tokens": 50, "output_tokens": 9}}

    def invoke(self, messages, config=None):
        step = self._next_step(messages)
        if "structured" in step:
            return step["structured"]
        return FakeMessage(
            step.get("content", f"answer from {self.model_id}"),
            tool_calls=step.get("tool_calls"),
            usage_metadata=step.get("usage_metadata"),
            response_metadata=step.get("response_metadata"),
        )

    async def ainvoke(self, messages, config=None):
        step = self._next_step(messages)
        if "on_call" in step:
            await step["on_call"]()
        if "structured" in step:
            return step["structured"]
        return FakeMessage(
            step.get("content", f"answer from {self.model_id}"),
            tool_calls=step.get("tool_calls"),
            usage_metadata=step.get("usage_metadata"),
            response_metadata=step.get("response_metadata"),
        )

    def stream(self, messages, config=None):
        step = self._next_step(messages)
        for chunk in step.get("chunks") or [
            FakeMessage(step.get("content", f"stream from {self.model_id}"), usage_metadata=step.get("usage_metadata"))
        ]:
            yield chunk

    async def astream(self, messages, config=None):
        step = self._next_step(messages)
        if "on_call" in step:
            await step["on_call"]()
        for chunk in step.get("chunks") or [
            FakeMessage(step.get("content", f"astream from {self.model_id}"), usage_metadata=step.get("usage_metadata"))
        ]:
            yield chunk

    def bind_tools(self, tools, **kwargs):
        return FakeChatModel(
            self.settings,
            responses=self._responses,
            bound_tools=(*self.bound_tools, *tools),
            structured_schema=self.structured_schema,
            **self.extra,
        )

    def with_structured_output(self, schema, **kwargs):
        return FakeChatModel(
            self.settings,
            responses=self._responses,
            bound_tools=self.bound_tools,
            structured_schema=schema,
            **self.extra,
        )


def _otel_exporter(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    return exporter


def test_langgraph_routing_imports_lazily_and_exports_public_api(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def block_langchain(name, *args, **kwargs):
        if name.startswith(("langchain_core", "langchain_openai", "langchain_aws", "langgraph")):
            raise AssertionError(f"Unexpected eager import of {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_langchain)
    reloaded = importlib.reload(lg)
    assert {"cheap_first", "strong_first_stepdown", "route"} <= set(reloaded.__all__)
    assert callable(reloaded.cheap_first)
    assert callable(reloaded.strong_first_stepdown)
    assert callable(reloaded.route)


def _run_cheap_first(threshold, check, *, as_callable=True, **mode):
    built = []
    setting = {**SETTING, "accept": {"kind": "confidence", "threshold": threshold}, **mode}
    resolved = resolve({"aq_overrides": {"routing": setting}}, env=ON, **BASE)
    receipts = CallReceipts()

    def factory(settings, **extra):
        built.append((settings.model_id, dict(extra)))
        return FakeChatModel(settings, **extra)

    def build_graph(model):
        def run(prompt):
            return model.invoke([{"role": "user", "content": prompt}]).content

        return run if as_callable else FakeGraph(run)

    result, routed = lg.cheap_first(
        resolved, receipts, build_graph, "q", {"confidence": check}, model_factory=factory, timeout=9
    )
    return respond(result, resolved, calls=receipts, routed=routed), built


def test_cheap_first_keeps_passing_cheap_answer_for_callable_and_invoke_graphs():
    for as_callable in (True, False):
        out, built = _run_cheap_first(0.7, lambda result: 0.9, as_callable=as_callable)
        assert built == [(MICRO, {"timeout": 9})]
        assert out["result"] == ANSWERS[MICRO]
        assert [(c["node"], c["model_id"], c["routing_step"], c["escalated"], c["tokens_in"], c["tokens_out"])
                for c in out["aq"]["calls"]] == [("agent", MICRO, "cheap", False, 50, 9)]
        assert out["aq"]["routing"]["escalated"] is False
        assert out["aq"]["routing"]["accept_score"] == 0.9
        assert out["aq"]["routing"]["answered_by"] == MICRO


@pytest.mark.parametrize("check", [
    lambda result: 0.3,
    lambda result: 1 / 0,
    lambda result: "high",
    lambda result: True,
    lambda result: 2.0,
    lambda result: -0.1,
    lambda result: float("nan"),
    lambda result: float("inf"),
])
def test_cheap_first_escalates_to_strong_on_failed_or_invalid_check(check):
    out, built = _run_cheap_first(0.7, check)
    assert built == [(MICRO, {"timeout": 9}), (PRO, {"timeout": 9})]
    assert out["result"] == ANSWERS[PRO]
    assert [(c["model_id"], c["routing_step"], c["escalated"]) for c in out["aq"]["calls"]] == [
        (MICRO, "cheap", False),
        (PRO, "strong", True),
    ]
    assert out["aq"]["routing"]["escalated"] is True
    assert out["aq"]["routing"]["answered_by"] == PRO


def test_cheap_first_v7_vs_v8_echo_and_otel_spans(monkeypatch):
    exporter = _otel_exporter(monkeypatch)
    v7, _ = _run_cheap_first(0.7, lambda result: 0.3)
    assert not {"routing_mode", "pin_strong", "stepdown_turn"} & set(v7["aq"]["routing"])

    v8, _ = _run_cheap_first(0.7, lambda result: 0.3, mode="cheap_first")
    assert {k: v8["aq"]["routing"][k] for k in ("routing_mode", "pin_strong", "stepdown_turn", "answered_by")} == {
        "routing_mode": "cheap_first",
        "pin_strong": False,
        "stepdown_turn": None,
        "answered_by": PRO,
    }
    spans = [s for s in exporter.get_finished_spans() if s.name == "aq.model_call"]
    assert len(spans) == 4
    assert (spans[0].attributes["aq.call.routing_step"], spans[0].attributes["aq.call.escalated"]) == ("cheap", False)
    assert (spans[1].attributes["aq.call.routing_step"], spans[1].attributes["aq.call.escalated"]) == ("strong", True)


def test_cheap_first_supports_bound_and_structured_wrapped_models():
    resolved = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
    receipts = CallReceipts()

    class Output(BaseModel):
        answer: str

    def factory(settings, **extra):
        return FakeChatModel(settings, responses=[
            {"structured": FakeMessage("bound", usage_metadata={"input_tokens": 11, "output_tokens": 4})},
        ])

    def build_graph(model):
        bound = model.bind_tools(["lookup"]).with_structured_output(Output)
        assert bound.structured_schema is Output and bound.bound_tools == ("lookup",)
        return FakeGraph(lambda prompt: bound.invoke(prompt).content)

    result, routed = lg.cheap_first(
        resolved, receipts, build_graph, "q", {"confidence": lambda r: 0.8}, model_factory=factory
    )
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert [(c["model_id"], c["routing_step"], c["escalated"], c["tokens_in"], c["tokens_out"])
            for c in out["aq"]["calls"]] == [(MICRO, "cheap", False, 11, 4)]


def test_cheap_first_refuses_missing_routing_missing_check_and_stepdown_mode():
    plain = resolve({}, env=ON, **BASE)
    with pytest.raises(OverrideError, match="no routing"):
        lg.cheap_first(plain, CallReceipts(), lambda m: (lambda p: p), "q", {}, model_factory=FakeChatModel)

    r_missing = resolve(
        {"aq_overrides": {"routing": {**SETTING, "accept": {"kind": "cites_station", "threshold": 0.5}}}},
        env=ON, **BASE,
    )
    with pytest.raises(OverrideError, match="no accept check named cites_station"):
        lg.cheap_first(r_missing, CallReceipts(), lambda m: (lambda p: p), "q",
                       {"confidence": lambda _: 1.0}, model_factory=FakeChatModel)

    stepdown_payload = {"mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
                        "stepdown": {"min_turn": 1, "max_prefix_tokens": 1000}}
    r_step = resolve({"aq_overrides": {"routing": stepdown_payload}}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="cheap_first runs only cheap_first"):
        lg.cheap_first(r_step, CallReceipts(), lambda m: (lambda p: p), "q",
                       {"confidence": lambda _: 1.0}, model_factory=FakeChatModel)


# ── Strong-first step-down (contract version 8) ──────────────────────────


def _run_stepdown(script, *, min_turn=2, max_prefix_tokens=500, pin_strong=False, env=ON, own_routing=None,
                  use_route=False, as_callable=True, mode="invoke", **extra):
    built = []
    shared_script = list(script)
    payload = {} if own_routing is not None else {
        "aq_overrides": {"routing": {
            "mode": "strong_first_stepdown",
            "cheap_model_id": MICRO,
            "strong_model_id": PRO,
            "stepdown": {"min_turn": min_turn, "max_prefix_tokens": max_prefix_tokens},
            "pin_strong": pin_strong,
        }},
    }
    options = dict(BOTH)
    if own_routing is not None:
        options["routing"] = own_routing
    resolved = resolve(payload, env=env, **options)
    receipts = CallReceipts()

    def factory(settings, **model_extra):
        built.append((settings.model_id, settings.max_tokens, dict(model_extra)))
        return FakeChatModel(settings, responses=shared_script, **model_extra)

    def build_graph(model):
        bound = model.bind_tools(["lookup"])

        def run_sync(prompt):
            messages = [{"role": "user", "content": prompt}]
            last_text = ""
            while True:
                if mode == "stream":
                    chunks = list(bound.stream(messages))
                    msg = chunks[-1]
                    last_text = "".join(c.content for c in chunks)
                    if not msg.tool_calls:
                        return last_text
                    messages.append(msg)
                else:
                    msg = bound.invoke(messages)
                    if not msg.tool_calls:
                        return msg.content
                    messages.append(msg)

        async def run_async(prompt):
            messages = [{"role": "user", "content": prompt}]
            while True:
                if mode == "astream":
                    chunks = [c async for c in bound.astream(messages)]
                    msg = chunks[-1]
                    if not msg.tool_calls:
                        return "".join(c.content for c in chunks)
                    messages.append(msg)
                else:
                    msg = await bound.ainvoke(messages)
                    if not msg.tool_calls:
                        return msg.content
                    messages.append(msg)

        fn = run_sync if mode in ("invoke", "stream") else (lambda p: asyncio.run(run_async(p)))
        return fn if as_callable else FakeGraph(fn)

    if use_route:
        result, routed = lg.route(
            resolved, receipts, build_graph, "q", {"confidence": lambda _: 1.0}, model_factory=factory, **extra
        )
    else:
        result, routed = lg.strong_first_stepdown(
            resolved, receipts, build_graph, "q", model_factory=factory, **extra
        )
    return respond(result, resolved, calls=receipts, routed=routed), built


def test_stepdown_multi_turn_tool_loop_steps_down_at_min_turn_and_stays_cheap():
    out, built = _run_stepdown([
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 40, "output_tokens": 10}},
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 50, "output_tokens": 10}},
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 400, "output_tokens": 300}},
        {"usage_metadata": {"input_tokens": 450, "output_tokens": 20}},
    ], min_turn=2, max_prefix_tokens=500, as_callable=False, timeout=7)

    assert built == [
        (PRO, 512, {"timeout": 7}),
        (MICRO, 512, {"timeout": 7}),
    ]
    assert out["result"] == f"answer from {MICRO}"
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


def test_stepdown_single_turn_stays_strong_and_never_builds_cheap():
    out, built = _run_stepdown([{"usage_metadata": {"input_tokens": 10, "output_tokens": 5}}],
                               min_turn=2, max_prefix_tokens=500)
    assert [m[0] for m in built] == [PRO]
    assert out["result"] == f"answer from {PRO}"
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason")) for c in out["aq"]["calls"]] == [
        (0, PRO, "strong_prefix", "min_turn"),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == PRO


def test_stepdown_min_turn_zero_steps_down_on_call_zero_without_building_strong():
    out, built = _run_stepdown([
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 10, "output_tokens": 5}},
        {"usage_metadata": {"input_tokens": 15, "output_tokens": 5}},
    ], min_turn=0, max_prefix_tokens=500)
    assert [m[0] for m in built] == [MICRO]
    assert out["result"] == f"answer from {MICRO}"
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, MICRO, "cheap_stepdown", 0),
        (1, MICRO, "cheap_stepdown", 0),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 0
    assert out["aq"]["routing"]["answered_by"] == MICRO


def test_stepdown_pin_strong_never_steps_down():
    out, built = _run_stepdown([
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 10, "output_tokens": 5}},
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 10, "output_tokens": 5}},
        {"usage_metadata": {"input_tokens": 10, "output_tokens": 5}},
    ], min_turn=0, max_prefix_tokens=500, pin_strong=True)
    assert [m[0] for m in built] == [PRO]
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason"), "stepdown_turn" in c)
            for c in out["aq"]["calls"]] == [
        (0, PRO, "strong_pinned", "pin_strong", False),
        (1, PRO, "strong_pinned", "pin_strong", False),
        (2, PRO, "strong_pinned", "pin_strong", False),
    ]
    assert out["aq"]["routing"]["pin_strong"] is True
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == PRO


def test_stepdown_max_prefix_tokens_boundary():
    stayed, _ = _run_stepdown([
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 80, "output_tokens": 21}},
        {"usage_metadata": {"input_tokens": 90, "output_tokens": 30}},
    ], min_turn=1, max_prefix_tokens=100)
    assert [(c["model_id"], c["routing_step"], c.get("stepdown_reason")) for c in stayed["aq"]["calls"]] == [
        (PRO, "strong_prefix", "min_turn"),
        (PRO, "strong_prefix", "max_prefix_tokens"),
    ]
    assert stayed["aq"]["routing"]["stepdown_turn"] is None

    stepped, _ = _run_stepdown([
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 80, "output_tokens": 21}},
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 70, "output_tokens": 30}},
        {"usage_metadata": {"input_tokens": 20, "output_tokens": 10}},
    ], min_turn=1, max_prefix_tokens=100)
    assert [(c["model_id"], c["routing_step"], c.get("stepdown_reason"), c.get("stepdown_turn"))
            for c in stepped["aq"]["calls"]] == [
        (PRO, "strong_prefix", "min_turn", None),
        (PRO, "strong_prefix", "max_prefix_tokens", None),
        (MICRO, "cheap_stepdown", None, 2),
    ]
    assert stepped["aq"]["routing"]["stepdown_turn"] == 2
    assert stepped["aq"]["routing"]["answered_by"] == MICRO


@pytest.mark.parametrize("bad_usage", [
    None,
    {"input_tokens": 30},
    {"output_tokens": 10},
    {"input_tokens": True, "output_tokens": 10},
    {"input_tokens": -1, "output_tokens": 10},
])
def test_stepdown_unknown_tokens_keep_call_strong(bad_usage):
    out, _ = _run_stepdown([
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": bad_usage},
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 20, "output_tokens": 10}},
        {"usage_metadata": {"input_tokens": 15, "output_tokens": 5}},
    ], min_turn=1, max_prefix_tokens=500)
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason"), c.get("stepdown_turn"))
            for c in out["aq"]["calls"]] == [
        (0, PRO, "strong_prefix", "min_turn", None),
        (1, PRO, "strong_prefix", "unknown_tokens", None),
        (2, MICRO, "cheap_stepdown", None, 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2
    assert out["aq"]["routing"]["answered_by"] == MICRO


def test_stepdown_supports_sync_stream_and_async_ainvoke_and_astream():
    for mode in ("stream", "ainvoke", "astream"):
        script = [
            {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 20, "output_tokens": 10}},
            {"usage_metadata": {"input_tokens": 15, "output_tokens": 5}},
        ]
        if mode in ("stream", "astream"):
            script = [
                {
                    "chunks": [
                        FakeMessage("part1 "),
                        FakeMessage("part2", tool_calls=[{"name": "lookup"}],
                                    usage_metadata={"input_tokens": 20, "output_tokens": 10}),
                    ],
                },
                {
                    "chunks": [
                        FakeMessage("cheap "),
                        FakeMessage("done", usage_metadata={"input_tokens": 15, "output_tokens": 5}),
                    ],
                },
            ]
        out, _ = _run_stepdown(script, min_turn=1, max_prefix_tokens=500, mode=mode)
        assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_turn"), c["tokens_in"], c["tokens_out"])
                for c in out["aq"]["calls"]] == [
            (0, PRO, "strong_prefix", None, 20, 10),
            (1, MICRO, "cheap_stepdown", 1, 15, 5),
        ]
        if mode in ("stream", "astream"):
            assert out["result"] == "cheap done"
        else:
            assert out["result"] == f"answer from {MICRO}"


def test_stepdown_with_structured_output_and_attribute_delegation():
    class StructuredAnswer(BaseModel):
        answer: str

    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    built = []
    script = [
        {"structured": StructuredAnswer(answer="no-usage-struct")},
        {"usage_metadata": {"input_tokens": 20, "output_tokens": 10}},
        {"usage_metadata": {"input_tokens": 10, "output_tokens": 5}},
    ]

    def factory(settings, **extra):
        built.append(settings.model_id)
        return FakeChatModel(settings, responses=script, **extra)

    def build_graph(model):
        assert model.stepdown_turn is None
        assert built == []
        structured = model.with_structured_output(StructuredAnswer)
        assert built == []
        assert structured.structured_schema is StructuredAnswer
        assert structured.custom_tag == f"tag:{PRO}"
        with pytest.raises(AttributeError):
            _ = structured._private_secret

        def run(prompt):
            first = structured.invoke(prompt)
            second = model.invoke(f"followup:{first.answer}")
            third = model.invoke("final")
            return f"{second.content}|{third.content}"

        return run

    result, routed = lg.strong_first_stepdown(resolved, receipts, build_graph, "q", model_factory=factory)
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason"), c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, PRO, None, None, "strong_prefix", "min_turn", None),
        (1, PRO, 20, 10, "strong_prefix", "unknown_tokens", None),
        (2, MICRO, 10, 5, "cheap_stepdown", None, 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2
    assert out["aq"]["routing"]["answered_by"] == MICRO


def test_stepdown_counts_warmup_node_receipt_and_midflight_concurrent_node_receipt(monkeypatch):
    exporter = _otel_exporter(monkeypatch)
    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH, nodes={"researcher": Node(LITE, max_tokens=256)},
    )

    # 1) Warmup node call before strong_first_stepdown starts.
    warmup_receipts = CallReceipts()
    warmup_receipts.record_settings(resolved.node("researcher"), "researcher", tokens_in=25, tokens_out=15)
    result, routed = lg.strong_first_stepdown(
        resolved,
        warmup_receipts,
        lambda model: (lambda prompt: model.invoke(prompt).content),
        "q",
        model_factory=lambda s, **kw: FakeChatModel(s, responses=[
            {"usage_metadata": {"input_tokens": 10, "output_tokens": 5}},
        ]),
    )
    warm_out = respond(result, resolved, calls=warmup_receipts, routed=routed)
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn"))
            for c in warm_out["aq"]["calls"]] == [
        (0, "researcher", LITE, None, None),
        (1, "agent", MICRO, "cheap_stepdown", 1),
    ]
    assert warm_out["aq"]["routing"]["stepdown_turn"] == 1

    # 2) Mid-flight concurrent node receipt arrives while call 1 (cheap_stepdown) is in-flight.
    exporter.clear()
    receipts = CallReceipts()

    async def complete_node_midflight():
        receipts.record_settings(resolved.node("researcher"), "researcher", tokens_in=25, tokens_out=15)

    script = [
        {"tool_calls": [{"name": "ask"}], "usage_metadata": {"input_tokens": 20, "output_tokens": 10}},
        {"tool_calls": [{"name": "ask"}], "on_call": complete_node_midflight,
         "usage_metadata": {"input_tokens": 30, "output_tokens": 10}},
        {"usage_metadata": {"input_tokens": 15, "output_tokens": 5}},
    ]

    def build_midflight(model):
        async def drive(prompt):
            await model.ainvoke(prompt)
            await model.ainvoke("call-1-midflight")
            final = await model.ainvoke("call-2-after")
            return final.content

        return lambda prompt: asyncio.run(drive(prompt))

    result, routed = lg.strong_first_stepdown(
        resolved, receipts, build_midflight, "q",
        model_factory=lambda s, **kw: FakeChatModel(s, responses=script),
    )
    out = respond(result, resolved, calls=receipts, routed=routed)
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
              if s.name == "aq.model_call"}
    assert tagged[0].attributes["aq.call.routing_step"] == "strong_prefix"
    assert tagged[0].attributes["aq.call.stepdown_reason"] == "min_turn"
    assert "aq.call.stepdown_turn" not in tagged[0].attributes
    assert tagged[1].attributes["aq.call.node"] == "researcher"
    assert tagged[2].attributes["aq.call.routing_step"] == "cheap_stepdown"
    assert tagged[2].attributes["aq.call.stepdown_turn"] == 2
    assert "aq.call.stepdown_reason" not in tagged[2].attributes
    assert tagged[3].attributes["aq.call.stepdown_turn"] == 2


def test_stepdown_concurrent_cheap_calls_share_first_completed_stepdown_turn(monkeypatch):
    exporter = _otel_exporter(monkeypatch)
    first_started = asyncio.Event()
    second_finished = asyncio.Event()

    async def responder(model, messages):
        tag = messages[0]["content"]
        if tag == "first-cheap":
            first_started.set()
            await second_finished.wait()
        elif tag == "second-cheap":
            await first_started.wait()
        return {"content": f"{tag}:{model.model_id}", "usage_metadata": {"input_tokens": 20, "output_tokens": 10}}

    class ConcurrentChatModel(FakeChatModel):
        async def ainvoke(self, messages, config=None):
            step = await responder(self, messages)
            return FakeMessage(step["content"], usage_metadata=step["usage_metadata"])

    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()

    def build_concurrent(model):
        async def drive():
            async def call_one(tag):
                res = await model.ainvoke([{"role": "user", "content": tag}])
                if tag == "second-cheap":
                    second_finished.set()
                return res

            await call_one("strong-0")
            await asyncio.gather(call_one("first-cheap"), call_one("second-cheap"))
            return "ok"

        return lambda prompt: asyncio.run(drive())

    result, routed = lg.strong_first_stepdown(
        resolved, receipts, build_concurrent, "q", model_factory=lambda s, **kw: ConcurrentChatModel(s)
    )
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
              if s.name == "aq.model_call"}
    assert tagged[1].attributes["aq.call.stepdown_turn"] == 1
    assert tagged[2].attributes["aq.call.stepdown_turn"] == 1


def test_stepdown_multithreaded_concurrent_calls_do_not_deadlock():
    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH, nodes={"researcher": Node(LITE, max_tokens=256)},
    )
    receipts = CallReceipts()

    def build_threaded(model):
        def run(prompt):
            model.invoke([{"role": "user", "content": "turn0"}])

            def call_agent(i):
                return model.invoke([{"role": "user", "content": f"agent-{i}"}])

            def call_node(i):
                return receipts.record_settings(resolved.node("researcher"), "researcher",
                                                tokens_in=10 + i, tokens_out=5)

            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(call_agent, i) for i in range(4)] + [pool.submit(call_node, i) for i in range(2)]
                for f in futures:
                    f.result(timeout=5)
            return "ok"

        return run

    result, routed = lg.strong_first_stepdown(
        resolved, receipts, build_threaded, "q", model_factory=lambda s, **kw: FakeChatModel(s)
    )
    out = respond(result, resolved, calls=receipts, routed=routed)
    agent_cheap = [c for c in out["aq"]["calls"] if c.get("routing_step") == "cheap_stepdown"]
    assert len(agent_cheap) == 4
    first_cheap_index = min(c["index"] for c in agent_cheap)
    assert out["aq"]["routing"]["stepdown_turn"] == first_cheap_index
    assert all(c["stepdown_turn"] == first_cheap_index for c in agent_cheap)


def test_stepdown_zero_calls_fallback_and_wrong_mode_refusal():
    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    built = []
    result, routed = lg.strong_first_stepdown(
        resolved, receipts, lambda m: (lambda p: f"cached:{p}"), "q",
        model_factory=lambda s, **kw: built.append(s.model_id) or FakeChatModel(s),
    )
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert built == []
    assert out["result"] == "cached:q" and out["aq"]["calls"] == []
    assert out["aq"]["routing"]["routing_mode"] == "strong_first_stepdown"
    assert out["aq"]["routing"]["pin_strong"] is False
    assert out["aq"]["routing"]["escalated"] is False
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == PRO

    plain = resolve({}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="no routing"):
        lg.strong_first_stepdown(plain, CallReceipts(), lambda m: (lambda p: p), "q", model_factory=FakeChatModel)

    for setting in (SETTING, {**SETTING, "mode": "cheap_first"}):
        bad = resolve({"aq_overrides": {"routing": setting}}, env=ON, **BOTH)
        with pytest.raises(OverrideError, match="strong_first_stepdown runs only strong_first_stepdown"):
            lg.strong_first_stepdown(bad, CallReceipts(), lambda m: (lambda p: p), "q", model_factory=FakeChatModel)


def test_route_dispatches_both_modes_and_works_without_env_flag():
    plain = resolve({}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="no routing"):
        lg.route(plain, CallReceipts(), lambda m: (lambda p: p), "q", model_factory=FakeChatModel)

    own = Routing(MICRO, PRO, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
    prod, _ = _run_stepdown([
        {"tool_calls": [{"name": "lookup"}], "usage_metadata": {"input_tokens": 10, "output_tokens": 5}},
        {"usage_metadata": {"input_tokens": 10, "output_tokens": 5}},
    ], env={}, own_routing=own, use_route=True)
    assert prod["aq"]["routing"]["overrides_applied"] is False
    assert prod["aq"]["routing"]["routing_mode"] == "strong_first_stepdown"
    assert prod["aq"]["routing"]["stepdown_turn"] == 1
    assert prod["aq"]["routing"]["answered_by"] == MICRO

    for extra_mode in ({}, {"mode": "cheap_first"}):
        r = resolve({"aq_overrides": {"routing": {**SETTING, **extra_mode}}}, env=ON, **BOTH)
        with pytest.raises(OverrideError, match="no accept check named confidence"):
            lg.route(r, CallReceipts(), lambda m: (lambda p: p), "q", model_factory=FakeChatModel)
        receipts = CallReceipts()
        result, routed = lg.route(
            r, receipts,
            lambda model: (lambda prompt: model.invoke(prompt).content),
            "q", {"confidence": lambda _: 0.9}, model_factory=lambda s, **kw: FakeChatModel(s),
        )
        out = respond(result, r, calls=receipts, routed=routed)
        assert out["aq"]["routing"]["answered_by"] == MICRO
        assert out["aq"]["routing"]["escalated"] is False


def test_default_build_and_langchain_runnable_callback_capture_parity(monkeypatch):
    """Simulate langchain_core Runnable/BaseCallbackHandler and langchain_openai.ChatOpenAI without external deps."""
    class BaseCallbackHandler:
        pass

    class Runnable:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeChatOpenAI(Runnable):
        def invoke(self, prompt, config=None, **kwargs):
            callbacks = (config or {}).get("callbacks") or []
            msg = FakeMessage(
                f"openai:{self.kwargs['model']}",
                usage_metadata={"input_tokens": 17, "output_tokens": 6},
            )
            llm_result = types.SimpleNamespace(generations=[[types.SimpleNamespace(message=msg)]], llm_output={})
            for cb in callbacks:
                if hasattr(cb, "on_llm_end"):
                    cb.on_llm_end(llm_result)
            return msg

        def with_structured_output(self, schema, **kwargs):
            inner = self

            class StructuredRunnable(Runnable):
                def invoke(self, prompt, config=None, **call_kwargs):
                    inner.invoke(prompt, config=config, **call_kwargs)
                    return schema(answer=f"parsed:{inner.kwargs['model']}")

            return StructuredRunnable()

    lc_core = types.ModuleType("langchain_core")
    lc_callbacks = types.ModuleType("langchain_core.callbacks")
    lc_callbacks.BaseCallbackHandler = BaseCallbackHandler
    lc_runnables = types.ModuleType("langchain_core.runnables")
    lc_runnables.Runnable = Runnable
    lc_openai = types.ModuleType("langchain_openai")
    lc_openai.ChatOpenAI = FakeChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_core", lc_core)
    monkeypatch.setitem(sys.modules, "langchain_core.callbacks", lc_callbacks)
    monkeypatch.setitem(sys.modules, "langchain_core.runnables", lc_runnables)
    monkeypatch.setitem(sys.modules, "langchain_openai", lc_openai)

    class Answer(BaseModel):
        answer: str

    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()

    def build_graph(model):
        assert isinstance(model, Runnable)
        structured = model.with_structured_output(Answer)

        def run(prompt):
            first = structured.invoke(prompt, config={"tags": ["keep"]})
            second = model.invoke(prompt)
            return f"{first.answer}|{second.content}"

        return run

    result, routed = lg.strong_first_stepdown(resolved, receipts, build_graph, "q")
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert out["result"] == "parsed:gpt-4.1|openai:gpt-4.1-nano"
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, PRO, 17, 6, "strong_prefix", None),
        (1, MICRO, 17, 6, "cheap_stepdown", 1),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 1

    # Positional config and callback-manager copy are preserved without mutating caller state.
    class FakeManager:
        def __init__(self, handlers=None):
            self.handlers = list(handlers or [])

        def copy(self):
            return FakeManager(self.handlers)

        def add_handler(self, handler, inherit=False):
            self.handlers.append(handler)

    seen_configs = []
    orig_invoke = FakeChatOpenAI.invoke

    def recording_invoke(self, prompt, config=None, **kwargs):
        seen_configs.append(config)
        if isinstance(getattr(config, "get", lambda *_: None)("callbacks"), FakeManager):
            msg = FakeMessage("ok", usage_metadata={"input_tokens": 5, "output_tokens": 2})
            llm_result = types.SimpleNamespace(generations=[[types.SimpleNamespace(message=msg)]], llm_output={})
            for cb in config["callbacks"].handlers:
                if hasattr(cb, "on_llm_end"):
                    cb.on_llm_end(llm_result)
            return msg
        return orig_invoke(self, prompt, config=config, **kwargs)

    monkeypatch.setattr(FakeChatOpenAI, "invoke", recording_invoke)
    caller_mgr = FakeManager()
    pos_receipts = CallReceipts()
    lg.cheap_first(
        resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE),
        pos_receipts,
        lambda m: (lambda p: m.invoke(p, {"callbacks": caller_mgr, "tags": ["pos"]}).content),
        "q",
        {"confidence": lambda _: 1.0},
    )
    assert caller_mgr.handlers == []
    assert seen_configs[0]["tags"] == ["pos"]
    assert [(c["tokens_in"], c["tokens_out"]) for c in pos_receipts.receipts()] == [(5, 2)]


def test_stepdown_mixed_wrappers_build_each_model_once_and_split_chunk_usage():
    built = []
    script = [
        {
            "chunks": [
                FakeMessage("a", usage_metadata={"input_tokens": 12}),
                FakeMessage("b", usage_metadata={"output_tokens": 4}),
            ],
        },
        {"response_metadata": {"token_usage": {"prompt_tokens": 9, "completion_tokens": 3}}},
        {"usage_metadata": {"input_tokens": 7, "output_tokens": 2}},
    ]
    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()

    def build_graph(model):
        bound = model.bind_tools(["lookup"])
        structured = bound.with_structured_output(dict)

        def run(prompt):
            s0 = "".join(c.content for c in model.stream(prompt))
            r1 = bound.invoke(prompt)
            r2 = structured.invoke(prompt)
            assert model.stepdown_turn == bound.stepdown_turn == structured.stepdown_turn == 1
            return f"{s0}|{r1.content}|{r2.content}"

        return run

    result, routed = lg.strong_first_stepdown(
        resolved, receipts, build_graph, "q",
        model_factory=lambda s, **kw: built.append(s.model_id) or FakeChatModel(s, responses=script),
    )
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert built == [PRO, MICRO]
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c.get("stepdown_turn"))
            for c in out["aq"]["calls"]] == [
        (0, PRO, 12, 4, None),
        (1, MICRO, 9, 3, 1),
        (2, MICRO, 7, 2, 1),
    ]


def test_default_build_unsupported_provider_and_invalid_graph_errors():
    bad_provider = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": "anthropic:a", "strong_model_id": "anthropic:b",
            "stepdown": {"min_turn": 0, "max_prefix_tokens": 100},
        }}},
        env=ON, system_prompt="p", model_id="anthropic:a",
        allowed_models=["anthropic:a", "anthropic:b"], provider="auto",
        routing_modes=["strong_first_stepdown"],
    )
    with pytest.raises(OverrideError, match="cannot build"):
        lg.strong_first_stepdown(bad_provider, CallReceipts(), lambda m: (lambda p: m.invoke(p)), "q")

    valid = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
    with pytest.raises(TypeError, match="callable or an object with an invoke method"):
        lg.cheap_first(valid, CallReceipts(), lambda m: "not-a-graph", "q",
                       {"confidence": lambda _: 1.0}, model_factory=FakeChatModel)


def _importable(*names):
    try:
        for name in names:
            importlib.import_module(name)
    except Exception:
        return False
    return True


def test_stream_and_astream_early_break_and_midstream_error_record_receipts():
    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )
    closed_inner = []

    class TrackingFakeModel(FakeChatModel):
        def stream(self, messages, config=None):
            step = self._next_step(messages)
            try:
                for chunk in step.get("chunks") or []:
                    if isinstance(chunk, Exception):
                        raise chunk
                    yield chunk
            finally:
                closed_inner.append("sync")

        async def astream(self, messages, config=None):
            step = self._next_step(messages)
            try:
                for chunk in step.get("chunks") or []:
                    if isinstance(chunk, Exception):
                        raise chunk
                    yield chunk
            finally:
                closed_inner.append("async")

    # 1. Sync stream early break records call 0 as unknown and keeps call 1 strong.
    sync_script = [
        {"chunks": [FakeMessage("part1 "), FakeMessage("part2", usage_metadata={"input_tokens": 20, "output_tokens": 5})]},
        {"usage_metadata": {"input_tokens": 15, "output_tokens": 5}},
    ]
    sync_receipts = CallReceipts()

    def build_sync(model):
        def run(prompt):
            for _chunk in model.stream(prompt):
                break
            return model.invoke("followup").content

        return run

    res, routed = lg.strong_first_stepdown(
        resolved, sync_receipts, build_sync, "q",
        model_factory=lambda s, **kw: TrackingFakeModel(s, responses=sync_script),
    )
    sync_out = respond(res, resolved, calls=sync_receipts, routed=routed)
    assert closed_inner == ["sync"]
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason")) for c in sync_out["aq"]["calls"]] == [
        (0, PRO, None, None, "strong_prefix", "min_turn"),
        (1, PRO, 15, 5, "strong_prefix", "unknown_tokens"),
    ]
    assert sync_out["aq"]["routing"]["stepdown_turn"] is None

    # 2. Async astream bare break (without aclosing) records call 0 immediately before next ainvoke.
    async_script = [
        {"chunks": [FakeMessage("a1 "), FakeMessage("a2", usage_metadata={"input_tokens": 20, "output_tokens": 5})]},
        {"usage_metadata": {"input_tokens": 15, "output_tokens": 5}},
    ]
    async_receipts = CallReceipts()

    def build_async(model):
        async def drive(prompt):
            async for _chunk in model.astream(prompt):
                break
            return (await model.ainvoke("followup")).content

        return lambda p: asyncio.run(drive(p))

    res, routed = lg.strong_first_stepdown(
        resolved, async_receipts, build_async, "q",
        model_factory=lambda s, **kw: TrackingFakeModel(s, responses=async_script),
    )
    async_out = respond(res, resolved, calls=async_receipts, routed=routed)
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason")) for c in async_out["aq"]["calls"]] == [
        (0, PRO, None, None, "strong_prefix", "min_turn"),
        (1, PRO, 15, 5, "strong_prefix", "unknown_tokens"),
    ]

    # 3. Explicit aclosing and mid-stream exception after chunks record receipts; pre-chunk error does not.
    mid_receipts = CallReceipts()
    mid_script = [
        {"chunks": [FakeMessage("x"), RuntimeError("stream cut")]},
        {"chunks": [FakeMessage("a"), FakeMessage("b")]},
        {"chunks": [RuntimeError("connect error")]},
    ]

    def build_mid(model):
        async def drive(prompt):
            with pytest.raises(RuntimeError, match="stream cut"):
                async for _ in model.astream(prompt):
                    pass
            async with aclosing(model.astream(prompt)) as stream:
                async for _ in stream:
                    break
            with pytest.raises(RuntimeError, match="connect error"):
                async for _ in model.astream(prompt):
                    pass
            return "ok"

        return lambda p: asyncio.run(drive(p))

    lg.strong_first_stepdown(
        resolved, mid_receipts, build_mid, "q",
        model_factory=lambda s, **kw: TrackingFakeModel(s, responses=mid_script),
    )
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"]) for c in mid_receipts.receipts()] == [
        (0, PRO, None, None),
        (1, PRO, None, None),
    ]

    # 4. Closing an unused stream before reading does not record a receipt.
    unused_receipts = CallReceipts()
    lg.cheap_first(
        resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE),
        unused_receipts,
        lambda model: (lambda p: (closing(model.stream(p)).__enter__().close() or "ok")),
        "q",
        {"confidence": lambda _: 1.0},
        model_factory=lambda s, **kw: TrackingFakeModel(s, responses=[]),
    )
    assert unused_receipts.receipts() == []


def test_structured_output_parse_failure_records_captured_tokens(monkeypatch):
    class BaseCallbackHandler:
        pass

    class Runnable:
        def __init__(self, model_id):
            self.model_id = model_id

    class FailingParserModel(Runnable):
        def __init__(self, settings, *, fail_parse=False):
            super().__init__(settings.model_id)
            self.fail_parse = fail_parse

        def with_structured_output(self, schema, **kwargs):
            return FailingParserModel(types.SimpleNamespace(model_id=self.model_id), fail_parse=True)

        def _fire(self, config, tokens_in, tokens_out):
            msg = FakeMessage("raw", usage_metadata={"input_tokens": tokens_in, "output_tokens": tokens_out})
            llm_result = types.SimpleNamespace(generations=[[types.SimpleNamespace(message=msg)]], llm_output={})
            for cb in (config or {}).get("callbacks") or []:
                if hasattr(cb, "on_llm_end"):
                    cb.on_llm_end(llm_result)

        def invoke(self, prompt, config=None):
            self._fire(config, 1200 if self.fail_parse else 100, 30 if self.fail_parse else 10)
            if self.fail_parse:
                raise ValueError("parse failed")
            return FakeMessage("retried", usage_metadata={"input_tokens": 100, "output_tokens": 10})

        async def ainvoke(self, prompt, config=None):
            self._fire(config, 1200 if self.fail_parse else 100, 30 if self.fail_parse else 10)
            if self.fail_parse:
                raise ValueError("parse failed")
            return FakeMessage("retried", usage_metadata={"input_tokens": 100, "output_tokens": 10})

        def stream(self, prompt, config=None):
            self._fire(config, 1200 if self.fail_parse else 100, 30 if self.fail_parse else 10)
            if self.fail_parse:
                raise ValueError("parse failed")
            yield FakeMessage("retried", usage_metadata={"input_tokens": 100, "output_tokens": 10})

    lc_core = types.ModuleType("langchain_core")
    lc_callbacks = types.ModuleType("langchain_core.callbacks")
    lc_callbacks.BaseCallbackHandler = BaseCallbackHandler
    lc_runnables = types.ModuleType("langchain_core.runnables")
    lc_runnables.Runnable = Runnable
    monkeypatch.setitem(sys.modules, "langchain_core", lc_core)
    monkeypatch.setitem(sys.modules, "langchain_core.callbacks", lc_callbacks)
    monkeypatch.setitem(sys.modules, "langchain_core.runnables", lc_runnables)

    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )

    for call_mode in ("invoke", "ainvoke", "stream"):
        receipts = CallReceipts()

        def build_graph(model):
            structured = model.with_structured_output(dict)

            def run(prompt):
                if call_mode == "ainvoke":
                    async def go():
                        with pytest.raises(ValueError, match="parse failed"):
                            await structured.ainvoke(prompt)
                        return (await model.ainvoke(prompt)).content

                    return asyncio.run(go())
                if call_mode == "stream":
                    with pytest.raises(ValueError, match="parse failed"):
                        list(structured.stream(prompt))
                    return "".join(c.content for c in model.stream(prompt))
                with pytest.raises(ValueError, match="parse failed"):
                    structured.invoke(prompt)
                return model.invoke(prompt).content

            return run

        result, routed = lg.strong_first_stepdown(
            resolved, receipts, build_graph, "q", model_factory=lambda s, **kw: FailingParserModel(s),
        )
        out = respond(result, resolved, calls=receipts, routed=routed)
        assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
                 c.get("stepdown_reason")) for c in out["aq"]["calls"]] == [
            (0, PRO, 1200, 30, "strong_prefix", "min_turn"),
            (1, PRO, 100, 10, "strong_prefix", "max_prefix_tokens"),
        ]
        assert out["aq"]["routing"]["stepdown_turn"] is None


@pytest.mark.skipif(not _importable("langgraph", "langchain_core"), reason="needs langgraph and langchain-core")
def test_langgraph_stategraph_preserves_inherited_callbacks_and_stream_messages():
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START, StateGraph
    from typing_extensions import TypedDict

    class State(TypedDict):
        messages: list

    class UserCallback(BaseCallbackHandler):
        def __init__(self):
            self.models = []

        def on_llm_end(self, response, **kwargs):
            self.models.append(response.generations[0][0].message.content)

    def make_fake(text="hello world from langgraph"):
        return GenericFakeChatModel(messages=iter([
            AIMessage(content=text, usage_metadata={"input_tokens": 22, "output_tokens": 6, "total_tokens": 28}),
        ]))

    # Baseline plain graph.
    plain_cb = UserCallback()
    plain_model = make_fake()
    plain_graph = StateGraph(State)
    plain_graph.add_node("agent", lambda s: {"messages": [plain_model.invoke(s["messages"])]})
    plain_graph.add_edge(START, "agent")
    plain_graph.add_edge("agent", END)
    plain_chunks = list(plain_graph.compile().stream(
        {"messages": [{"role": "user", "content": "hi"}]},
        config={"callbacks": [plain_cb]},
        stream_mode="messages",
    ))

    # Step-down proxy and cheap_first proxy inside real StateGraph (sync and async).
    for use_stepdown in (True, False):
        cb = UserCallback()
        if use_stepdown:
            resolved = resolve(
                {"aq_overrides": {"routing": {
                    "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
                    "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
                }}},
                env=ON, **BOTH,
            )
        else:
            resolved = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
        receipts = CallReceipts()

        def build_graph(model):
            sg = StateGraph(State)
            sg.add_node("agent", lambda s: {"messages": [model.invoke(s["messages"], config={"tags": ["node-tag"]})]})
            sg.add_edge(START, "agent")
            sg.add_edge("agent", END)
            compiled = sg.compile()
            return lambda prompt: list(compiled.stream(
                {"messages": [{"role": "user", "content": prompt}]},
                config={"callbacks": [cb]},
                stream_mode="messages",
            ))

        if use_stepdown:
            chunks, _ = lg.strong_first_stepdown(
                resolved, receipts, build_graph, "hi", model_factory=lambda s, **kw: make_fake(),
            )
        else:
            chunks, _ = lg.cheap_first(
                resolved, receipts, build_graph, "hi", {"confidence": lambda _: 1.0},
                model_factory=lambda s, **kw: make_fake(),
            )
        assert cb.models == plain_cb.models == ["hello world from langgraph"]
        assert len(chunks) == len(plain_chunks) > 1
        assert len(receipts.receipts()) == 1

        # Regular invoke() through StateGraph also preserves user callbacks and exact token counts.
        cb_invoke = UserCallback()
        receipts_invoke = CallReceipts()
        if use_stepdown:
            lg.strong_first_stepdown(
                resolved, receipts_invoke,
                lambda model: (lambda p: _compiled_invoke(StateGraph, State, START, END, model, p, cb_invoke)),
                "hi", model_factory=lambda s, **kw: make_fake(),
            )
        else:
            lg.cheap_first(
                resolved, receipts_invoke,
                lambda model: (lambda p: _compiled_invoke(StateGraph, State, START, END, model, p, cb_invoke)),
                "hi", {"confidence": lambda _: 1.0}, model_factory=lambda s, **kw: make_fake(),
            )
        assert cb_invoke.models == ["hello world from langgraph"]
        assert [(c["tokens_in"], c["tokens_out"]) for c in receipts_invoke.receipts()] == [(22, 6)]

    # Async StateGraph node calling ainvoke without config also preserves callbacks and stream_mode="messages".
    async_cb = UserCallback()
    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )
    async_receipts = CallReceipts()

    def build_async_graph(model):
        sg = StateGraph(State)

        async def call_node(s):
            return {"messages": [await model.ainvoke(s["messages"])]}

        sg.add_node("agent", call_node)
        sg.add_edge(START, "agent")
        sg.add_edge("agent", END)
        compiled = sg.compile()

        async def run(prompt):
            return [item async for item in compiled.astream(
                {"messages": [{"role": "user", "content": prompt}]},
                config={"callbacks": [async_cb]},
                stream_mode="messages",
            )]

        return lambda prompt: asyncio.run(run(prompt))

    achunks, _ = lg.strong_first_stepdown(
        resolved, async_receipts, build_async_graph, "hi", model_factory=lambda s, **kw: make_fake(),
    )
    assert async_cb.models == ["hello world from langgraph"]
    assert len(achunks) == len(plain_chunks) > 1
    assert len(async_receipts.receipts()) == 1


def _compiled_invoke(StateGraph, State, START, END, model, prompt, cb):
    sg = StateGraph(State)
    sg.add_node("agent", lambda s: {"messages": [model.invoke(s["messages"])]})
    sg.add_edge(START, "agent")
    sg.add_edge("agent", END)
    return sg.compile().invoke({"messages": [{"role": "user", "content": prompt}]}, config={"callbacks": [cb]})


@pytest.mark.skipif(not _importable("langgraph", "langchain_core"), reason="needs langgraph and langchain-core")
def test_langgraph_real_structured_parse_failure_and_stream_break():
    from langchain_core.exceptions import OutputParserException
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

    class ScriptedBaseChat(BaseChatModel):
        responses: list

        @property
        def _llm_type(self):
            return "scripted"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            msg = self.responses.pop(0)
            return ChatResult(generations=[ChatGeneration(message=msg)])

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            chunks = self.responses.pop(0)
            for ch in chunks:
                if run_manager:
                    run_manager.on_llm_new_token(ch.content, chunk=ChatGenerationChunk(message=ch))
                yield ChatGenerationChunk(message=ch)

    class Answer(BaseModel):
        value: int

    resolved = resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    script = [
        AIMessage(content="", tool_calls=[{"name": "Answer", "args": {"value": "not-an-int"}, "id": "tc0"}],
                  usage_metadata={"input_tokens": 1200, "output_tokens": 30, "total_tokens": 1230}),
        AIMessage(content="", tool_calls=[{"name": "Answer", "args": {"value": 42}, "id": "tc1"}],
                  usage_metadata={"input_tokens": 1250, "output_tokens": 20, "total_tokens": 1270}),
        [AIMessageChunk(content="part1 "),
         AIMessageChunk(content="part2", usage_metadata={"input_tokens": 30, "output_tokens": 5, "total_tokens": 35})],
        AIMessage(content="final", usage_metadata={"input_tokens": 40, "output_tokens": 8, "total_tokens": 48}),
    ]

    def build_graph(model):
        structured = model.with_structured_output(Answer)

        def run(prompt):
            with pytest.raises((OutputParserException, ValidationError)):
                structured.invoke([{"role": "user", "content": prompt}])
            parsed = structured.invoke([{"role": "user", "content": prompt}])
            for _chunk in model.stream([{"role": "user", "content": prompt}]):
                break
            final = model.invoke([{"role": "user", "content": prompt}])
            return f"{parsed.value}:{final.content}"

        return run

    result, routed = lg.strong_first_stepdown(
        resolved, receipts, build_graph, "q", model_factory=lambda s, **kw: ScriptedBaseChat(responses=script),
    )
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert out["result"] == "42:final"
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason")) for c in out["aq"]["calls"]] == [
        (0, PRO, 1200, 30, "strong_prefix", "min_turn"),
        (1, PRO, 1250, 20, "strong_prefix", "max_prefix_tokens"),
        (2, PRO, None, None, "strong_prefix", "max_prefix_tokens"),
        (3, PRO, 40, 8, "strong_prefix", "unknown_tokens"),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] is None


@pytest.mark.parametrize("usage_kwargs,expected", [
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10, "cacheReadInputTokens": 3000}}, (None, 10)),
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10, "cacheWriteInputTokens": 3000}}, (None, 10)),
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10, "cache_read_input_tokens": 3000}}, (None, 10)),
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10, "cache_creation_input_tokens": 3000}}, (None, 10)),
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10,
                         "input_token_details": {"cache_read": 3000}}}, (None, 10)),
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10,
                         "input_token_details": {"cache_creation": 3000}}}, (None, 10)),
    ({"response_metadata": {"token_usage": {"prompt_tokens": 40, "completion_tokens": 10,
                                            "prompt_tokens_details": {"cached_tokens": 3000}}}}, (None, 10)),
    ({"response_metadata": {"token_usage": {"prompt_tokens": 40, "completion_tokens": 10,
                                            "prompt_tokens_details": {"cache_write_tokens": 3000}}}}, (None, 10)),
    ({"response_metadata": {"usage": {"input_tokens": 40, "output_tokens": 10,
                                      "input_tokens_details": {"cached_tokens": 3000}}}}, (None, 10)),
    ({"response_metadata": {"usage": {"input_tokens": 40, "output_tokens": 10,
                                      "input_tokens_details": {"cache_write_tokens": 3000}}}}, (None, 10)),
    # Malformed cache counts fail closed to unknown input tokens.
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10, "cacheReadInputTokens": True}}, (None, 10)),
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10, "cache_read_input_tokens": -1}}, (None, 10)),
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10,
                         "input_token_details": {"cache_read": "100"}}}, (None, 10)),
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10, "input_token_details": "bad"}}, (None, 10)),
    # Cached input with missing output_tokens must not fall back to uncached response_metadata.
    ({"usage_metadata": {"input_tokens": 40, "input_token_details": {"cache_read": 3000}},
      "response_metadata": {"token_usage": {"prompt_tokens": 40, "completion_tokens": 10}}}, (None, None)),
    # Uncached usage_metadata with cached response_metadata must still mark input tokens unknown.
    ({"usage_metadata": {"input_tokens": 40, "output_tokens": 10},
      "response_metadata": {"usage": {"inputTokens": 40, "outputTokens": 10,
                                      "cacheReadInputTokens": 3000}}}, (None, 10)),
])
def test_stepdown_cached_input_tokens_keep_call_strong(usage_kwargs, expected):
    out, _ = _run_stepdown([
        {"tool_calls": [{"name": "lookup", "args": {"query": "a"}}], **usage_kwargs},
        {"tool_calls": [{"name": "lookup", "args": {"query": "b"}}],
         "usage_metadata": {"input_tokens": 20, "output_tokens": 10}},
        {"usage_metadata": {"input_tokens": 15, "output_tokens": 5}},
    ], min_turn=1, max_prefix_tokens=500)
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason"), c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, PRO, *expected, "strong_prefix", "min_turn", None),
        (1, PRO, 20, 10, "strong_prefix", "unknown_tokens", None),
        (2, MICRO, 15, 5, "cheap_stepdown", None, 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2


def test_stepdown_zero_cached_input_tokens_still_allow_stepdown():
    out, _ = _run_stepdown([
        {"tool_calls": [{"name": "lookup", "args": {"query": "a"}}],
         "usage_metadata": {
             "input_tokens": 40, "output_tokens": 10,
             "cacheReadInputTokens": 0, "cacheWriteInputTokens": 0,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
             "input_token_details": {"cache_read": 0, "cache_creation": 0},
             "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
             "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
         }},
        {"usage_metadata": {"input_tokens": 20, "output_tokens": 5}},
    ], min_turn=1, max_prefix_tokens=500)
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, PRO, 40, 10, "strong_prefix", None),
        (1, MICRO, 20, 5, "cheap_stepdown", 1),
    ]


@pytest.mark.parametrize("stream_mode", ["stream", "astream"])
def test_stream_cached_input_overrides_earlier_or_later_chunk_input_tokens(stream_mode):
    # Chunk 1 reports input_tokens=40 without cache info; chunk 2 reports cached input -> final input_tokens is None.
    # Also verify reverse order: chunk 1 reports cached input, chunk 2 reports input_tokens=45 -> final input_tokens None.
    out, _ = _run_stepdown([
        {"chunks": [
            FakeMessage("part1 ", usage_metadata={"input_tokens": 40}),
            FakeMessage("part2", tool_calls=[{"name": "lookup", "args": {"query": "a"}}],
                        usage_metadata={"output_tokens": 10, "input_token_details": {"cache_read": 30000}}),
        ]},
        {"chunks": [
            FakeMessage("part1 ", response_metadata={"usage": {"cacheReadInputTokens": 25000}}),
            FakeMessage("part2", tool_calls=[{"name": "lookup", "args": {"query": "b"}}],
                        usage_metadata={"input_tokens": 45, "output_tokens": 12}),
        ]},
        {"chunks": [
            FakeMessage("done", usage_metadata={"input_tokens": 30, "output_tokens": 8}),
        ]},
    ], min_turn=1, max_prefix_tokens=500, mode=stream_mode)
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason")) for c in out["aq"]["calls"]] == [
        (0, PRO, None, 10, "strong_prefix", "min_turn"),
        (1, PRO, None, 12, "strong_prefix", "unknown_tokens"),
        (2, PRO, 30, 8, "strong_prefix", "unknown_tokens"),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] is None
