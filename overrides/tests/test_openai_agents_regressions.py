"""Regression tests for openai_agents deduplication, streams, usage, nodes, async checks, and describe."""
from __future__ import annotations

import asyncio
import gc
import importlib
import json
import sys
import types
import warnings
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

import humax_overrides.openai_agents as oa
from humax_overrides import DESCRIBE_SPAN_ATTR, ENV_FLAG, CallReceipts, OverrideError, Routing, resolve, respond

ON = {ENV_FLAG: "true"}
MINI, GPT5, GPT51, NANO = "gpt-4.1-mini", "gpt-5", "gpt-5.1", "gpt-4.1-nano"
ALLOWED = [MINI, GPT5, GPT51, NANO]


def _importable(*names: str) -> bool:
    try:
        for name in names:
            importlib.import_module(name)
    except Exception:
        return False
    return True


def _stub_agent(
    name: str = "Support",
    instructions: Any = "p",
    model: Any = MINI,
    *,
    max_tokens: int | None = 512,
    temperature: float | None = None,
    top_p: float | None = None,
    effort: str | None = None,
) -> SimpleNamespace:
    reasoning = SimpleNamespace(effort=effort) if effort is not None else None
    settings = SimpleNamespace(max_tokens=max_tokens, temperature=temperature, top_p=top_p, reasoning=reasoning)
    return SimpleNamespace(name=name, instructions=instructions, model=model, model_settings=settings)


def _stepdown_resolved(*, min_turn: int = 1, max_prefix_tokens: int = 500):
    return resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown",
            "cheap_model_id": NANO,
            "strong_model_id": GPT5,
            "stepdown": {"min_turn": min_turn, "max_prefix_tokens": max_prefix_tokens},
        }}},
        system_prompt="p",
        model_id=MINI,
        allowed_models=ALLOWED,
        env=ON,
        routing_modes=["strong_first_stepdown"],
    )


def _install_fake_agents_module(monkeypatch: pytest.MonkeyPatch) -> None:
    agents_mod = types.ModuleType("agents")
    agents_mod.RunHooks = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agents", agents_mod)


# ── receipt_hooks deduplication when agent.model is a string ─────────────


@pytest.mark.skipif(not _importable("agents"), reason="needs openai-agents")
def test_receipt_hooks_dedup_empty_output_with_none_id_runner() -> None:
    from agents import Agent, RunConfig, Runner
    from agents.models.interface import Model, ModelProvider
    from openai.types.responses import Response, ResponseCompletedEvent, ResponseUsage

    class EmptyNoneIdModel(Model):
        def __init__(self, model_id: str) -> None:
            self.model = model_id

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            async def _gen():
                usage = ResponseUsage.model_validate({
                    "input_tokens": 15,
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 15,
                })
                resp = Response.model_construct(
                    id=None,
                    created_at=0,
                    model=self.model,
                    object="response",
                    output=[],
                    parallel_tool_calls=True,
                    tool_choice="auto",
                    tools=[],
                    status="completed",
                    usage=usage,
                )
                yield ResponseCompletedEvent.model_construct(
                    type="response.completed", response=resp, sequence_number=0,
                )

            return _gen()

    agent = Agent(name="Support", instructions="p", model=MINI)
    resolved = _stepdown_resolved(min_turn=2)
    receipts = CallReceipts()

    async def drive(model: Any, prompt: str) -> Any:
        class RoutedProvider(ModelProvider):
            def get_model(self, model_name: str | None) -> Model:
                return model

        cfg = RunConfig(model_provider=RoutedProvider(), tracing_disabled=True)
        sr = Runner.run_streamed(agent, prompt, hooks=oa.receipt_hooks(receipts), run_config=cfg)
        async for _ in sr.stream_events():
            pass
        return sr.final_output

    asyncio.run(oa.strong_first_stepdown(resolved, receipts, drive, "q", model_factory=EmptyNoneIdModel))
    assert [(c["node"], c["model_id"]) for c in receipts.receipts()] == [("agent", GPT5)]


def test_receipt_hooks_dedup_empty_output_with_none_id_direct(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_agents_module(monkeypatch)
    empty_output: list[Any] = []

    class M:
        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            async def _gen():
                yield SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(
                        id=None, output=empty_output, usage=SimpleNamespace(input_tokens=10, output_tokens=0),
                    ),
                )

            return _gen()

    receipts = CallReceipts()
    proxy = oa.stepdown_model(_stepdown_resolved(min_turn=2), receipts, model_factory=lambda _: M())
    hooks = oa.receipt_hooks(receipts)
    main_agent = _stub_agent(name="Support", model=MINI)

    async def drive() -> None:
        async for ev in proxy.stream_response("p", ["q"]):
            if ev.type == "response.completed":
                mr = SimpleNamespace(
                    output=ev.response.output,
                    response_id=None,
                    usage=SimpleNamespace(requests=1, input_tokens=10, output_tokens=0),
                )
                await hooks.on_llm_end(None, main_agent, mr)

    asyncio.run(drive())
    assert [(c["node"], c["model_id"]) for c in receipts.receipts()] == [("agent", GPT5)]


@pytest.mark.skipif(not _importable("agents"), reason="needs openai-agents")
def test_receipt_hooks_dedup_empty_output_with_fake_id_sentinel() -> None:
    from agents import Agent, RunConfig, Runner, Usage
    from agents.items import ModelResponse
    from agents.models.fake_id import FAKE_RESPONSES_ID
    from agents.models.interface import Model, ModelProvider
    from openai.types.responses import Response, ResponseCompletedEvent

    def _empty_fake_response(model_id: str) -> Response:
        return Response(
            id=FAKE_RESPONSES_ID,
            created_at=0,
            model=model_id,
            object="response",
            output=[],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
            status="completed",
            usage={
                "input_tokens": 18,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens": 0,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 18,
            },
        )

    # 1. Single routed agent with FAKE_RESPONSES_ID does not duplicate receipt.
    class FakeIdModel(Model):
        def __init__(self, model_id: str, on_completed: Any = None) -> None:
            self.model = model_id
            self._on_completed = on_completed

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            async def _gen():
                yield ResponseCompletedEvent(
                    type="response.completed", response=_empty_fake_response(self.model), sequence_number=0,
                )
                if self._on_completed is not None:
                    await self._on_completed()

            return _gen()

    receipts_single = CallReceipts()
    main_agent = Agent(name="Support", instructions="p", model=MINI)

    async def drive_single(model: Any, prompt: str) -> Any:
        class RoutedProvider(ModelProvider):
            def get_model(self, model_name: str | None) -> Model:
                return model

        cfg = RunConfig(model_provider=RoutedProvider(), tracing_disabled=True)
        sr = Runner.run_streamed(main_agent, prompt, hooks=oa.receipt_hooks(receipts_single), run_config=cfg)
        async for _ in sr.stream_events():
            pass
        return sr.final_output

    asyncio.run(oa.strong_first_stepdown(
        _stepdown_resolved(min_turn=2), receipts_single, drive_single, "q", model_factory=FakeIdModel,
    ))
    assert [(c["node"], c["model_id"]) for c in receipts_single.receipts()] == [("agent", GPT5)]

    # 2. Non-routed agent finishing with FAKE_RESPONSES_ID before main's on_llm_end cannot steal main's marker.
    receipts_interleaved = CallReceipts()
    hooks = oa.receipt_hooks(receipts_interleaved)
    other_agent = Agent(name="other", instructions="o", model=MINI)

    async def fire_other_before_main_end() -> None:
        other_resp = ModelResponse(
            output=[],
            usage=Usage(requests=1, input_tokens=7, output_tokens=0, total_tokens=7),
            response_id=FAKE_RESPONSES_ID,
        )
        await hooks.on_llm_end(None, other_agent, other_resp)

    async def drive_interleaved(model: Any, prompt: str) -> Any:
        class RoutedProvider(ModelProvider):
            def get_model(self, model_name: str | None) -> Model:
                return model

        cfg = RunConfig(model_provider=RoutedProvider(), tracing_disabled=True)
        sr = Runner.run_streamed(main_agent, prompt, hooks=hooks, run_config=cfg)
        async for _ in sr.stream_events():
            pass
        return sr.final_output

    asyncio.run(oa.strong_first_stepdown(
        _stepdown_resolved(min_turn=2),
        receipts_interleaved,
        drive_interleaved,
        "q",
        model_factory=lambda mid: FakeIdModel(mid, on_completed=fire_other_before_main_end),
    ))
    assert [(c["node"], c["model_id"], c["tokens_in"]) for c in receipts_interleaved.receipts()] == [
        ("agent", GPT5, 18),
        ("other", MINI, 7),
    ]

    # 3. Direct helper never matches an unrelated fresh empty output on the shared sentinel ID.
    receipts_direct = CallReceipts()
    proxy = oa.stepdown_model(_stepdown_resolved(min_turn=2), receipts_direct, model_factory=FakeIdModel)

    async def drive_direct() -> None:
        async for _ in proxy.stream_response("p", ["q"]):
            pass

    asyncio.run(drive_direct())
    assert oa._consume_proxy_recorded(
        receipts_direct, SimpleNamespace(output=[], response_id=FAKE_RESPONSES_ID),
    ) is False


def test_receipt_hooks_dedup_mapping_response_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_agents_module(monkeypatch)
    item = SimpleNamespace(type="message", id="msg_map_1")

    class MappingModel:
        def __init__(self, events: list[Any]) -> None:
            self._events = events

        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            events = list(self._events)

            async def _gen():
                for ev in events:
                    yield ev

            return _gen()

    receipts = CallReceipts()
    events = [
        {"type": "response.output_text.delta", "delta": "hi"},
        {
            "type": "response.completed",
            "response": {"id": "resp_m1", "output": [item], "usage": {"input_tokens": 12, "output_tokens": 4}},
        },
        {"type": "response.trailing"},
    ]
    proxy = oa.stepdown_model(_stepdown_resolved(min_turn=2), receipts, model_factory=lambda _: MappingModel(events))
    hooks = oa.receipt_hooks(receipts)
    agent = _stub_agent(name="Support", model=MINI)

    async def drive() -> None:
        async for ev in proxy.stream_response("p", ["q"]):
            if ev["type"] == "response.completed":
                assert [(c["tokens_in"], c["tokens_out"]) for c in receipts.receipts()] == [(12, 4)]
                mr = SimpleNamespace(
                    output=[item],
                    response_id="resp_m1",
                    usage=SimpleNamespace(requests=1, input_tokens=12, output_tokens=4),
                )
                await hooks.on_llm_end(None, agent, mr)
                break

    asyncio.run(drive())
    assert len(receipts.receipts()) == 1

    # Mapping response.completed with empty output and a real ID also deduplicates.
    receipts_empty = CallReceipts()
    events_empty = [
        {
            "type": "response.completed",
            "response": {"id": "resp_m_empty", "output": [], "usage": {"input_tokens": 8, "output_tokens": 0}},
        },
    ]
    proxy_empty = oa.stepdown_model(
        _stepdown_resolved(min_turn=2), receipts_empty, model_factory=lambda _: MappingModel(events_empty),
    )
    hooks_empty = oa.receipt_hooks(receipts_empty)

    async def drive_empty() -> None:
        async for _ in proxy_empty.stream_response("p", ["q"]):
            pass
        await hooks_empty.on_llm_end(
            None, agent, SimpleNamespace(output=[], response_id="resp_m_empty", usage=SimpleNamespace(requests=1)),
        )

    asyncio.run(drive_empty())
    assert len(receipts_empty.receipts()) == 1


# ── _AsyncStream exception masking and failing OTel SpanProcessor.on_end ─


@pytest.mark.parametrize("exc_factory", [
    lambda: ValueError("stream boom"),
    lambda: asyncio.CancelledError("cancelled boom"),
])
@pytest.mark.parametrize("fail_close,fail_record", [(True, False), (False, True), (True, True)])
def test_async_stream_anext_preserves_original_exception(exc_factory, fail_close: bool, fail_record: bool) -> None:
    orig = exc_factory()
    calls: list[str] = []

    class FailingInner:
        def __init__(self) -> None:
            self._step = 0

        def __aiter__(self):
            return self

        async def __anext__(self) -> Any:
            if self._step == 0:
                self._step = 1
                return SimpleNamespace(type="response.output_text.delta", delta="hi")
            raise orig

        async def aclose(self) -> None:
            calls.append("close")
            if fail_close:
                raise RuntimeError("close boom")

    def finish(_usage: Any, _resp: Any, *, defer: bool = False) -> None:
        calls.append("record")
        if fail_record:
            raise RuntimeError("record boom")

    stream = oa._AsyncStream(lambda: (FailingInner(), finish))

    async def drive() -> None:
        first = await stream.__anext__()
        assert first.delta == "hi"
        try:
            await stream.__anext__()
        except BaseException as caught:
            assert caught is orig
        else:
            pytest.fail("expected original exception to propagate")

    asyncio.run(drive())
    assert calls == ["close", "record"]


def test_get_response_returns_response_when_otel_span_on_end_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry import trace

    otel_sdk = pytest.importorskip("opentelemetry.sdk.trace")
    sampling = pytest.importorskip("opentelemetry.sdk.trace.sampling")

    class FailingProcessor(otel_sdk.SpanProcessor):
        def on_end(self, span: Any) -> None:
            raise RuntimeError("on_end boom")

    class FailingSampler(sampling.Sampler):
        def should_sample(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("sampler boom")

        def get_description(self) -> str:
            return "failing"

    expected = SimpleNamespace(output=[], usage=SimpleNamespace(requests=1, input_tokens=20, output_tokens=5))

    class OkModel:
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            return expected

        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            async def _gen():
                yield SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(
                        id="resp_s", output=[], usage=SimpleNamespace(input_tokens=20, output_tokens=5),
                    ),
                )

            return _gen()

    # 1. SpanProcessor.on_end raising directly through the provider's active span processor.
    tp = otel_sdk.TracerProvider()
    tp._active_span_processor = FailingProcessor()
    monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: tp.get_tracer(*a, **kw))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: tp)

    receipts = CallReceipts()
    proxy = oa.stepdown_model(_stepdown_resolved(min_turn=2), receipts, model_factory=lambda _: OkModel())
    got = asyncio.run(proxy.get_response("p", ["q"]))
    assert got is expected
    assert len(receipts.receipts()) == 1
    assert oa._consume_proxy_recorded(receipts, expected) is True

    # Streaming response.completed also survives a failing SpanProcessor.on_end.
    receipts_stream = CallReceipts()
    proxy_stream = oa.stepdown_model(_stepdown_resolved(min_turn=2), receipts_stream, model_factory=lambda _: OkModel())

    async def drive_stream() -> list[Any]:
        return [ev async for ev in proxy_stream.stream_response("p", ["q"])]

    events = asyncio.run(drive_stream())
    assert len(events) == 1 and events[0].type == "response.completed"
    assert len(receipts_stream.receipts()) == 1
    assert oa._consume_proxy_recorded(receipts_stream, SimpleNamespace(output=[], response_id="resp_s")) is True

    # 2. Custom Tracer whose span context manager raises on exit (on_end).
    class BrokenSpan:
        def set_attribute(self, key: str, value: Any) -> None:
            return None

    class BrokenTracer:
        @contextmanager
        def start_as_current_span(self, name: str, **kwargs: Any):
            yield BrokenSpan()
            raise RuntimeError("tracer exit boom")

    monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: BrokenTracer())
    receipts_tracer = CallReceipts()
    proxy_tracer = oa.stepdown_model(_stepdown_resolved(min_turn=2), receipts_tracer, model_factory=lambda _: OkModel())
    assert asyncio.run(proxy_tracer.get_response("p", ["q"])) is expected
    assert len(receipts_tracer.receipts()) == 1

    # 3. Failing Sampler on a real TracerProvider.
    tp_sampler = otel_sdk.TracerProvider(sampler=FailingSampler())
    monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: tp_sampler.get_tracer(*a, **kw))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: tp_sampler)
    receipts_sampler = CallReceipts()
    proxy_sampler = oa.stepdown_model(
        _stepdown_resolved(min_turn=2), receipts_sampler, model_factory=lambda _: OkModel(),
    )
    assert asyncio.run(proxy_sampler.get_response("p", ["q"])) is expected
    assert len(receipts_sampler.receipts()) == 1


# ── _AsyncStream _closed flag ────────────────────────────────────────────


def test_async_stream_close_before_start_skips_inner_call() -> None:
    started: list[str] = []

    class CountingModel:
        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            started.append("called")

            async def _gen():
                yield SimpleNamespace(type="response.output_text.delta", delta="hi")

            return _gen()

    receipts = CallReceipts()
    proxy = oa.stepdown_model(_stepdown_resolved(), receipts, model_factory=lambda _: CountingModel())

    async def drive() -> None:
        stream = proxy.stream_response("p", ["q"])
        await stream.aclose()
        assert await anext(stream, None) is None
        assert [ev async for ev in stream] == []

    asyncio.run(drive())
    assert started == []
    assert receipts.receipts() == []


@pytest.mark.parametrize("mode", ["sync_start", "await_start", "aiter"])
def test_async_stream_reiterate_after_failed_start_raises_stop_async_iteration(mode: str) -> None:
    attempts: list[int] = []

    class BadIterable:
        def __aiter__(self):
            raise RuntimeError("aiter boom")

    class FailingStartModel:
        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            attempts.append(1)
            if mode == "sync_start":
                raise RuntimeError("sync boom")
            if mode == "await_start":
                async def _coro():
                    raise RuntimeError("await boom")

                return _coro()
            return BadIterable()

    receipts = CallReceipts()
    proxy = oa.stepdown_model(_stepdown_resolved(), receipts, model_factory=lambda _: FailingStartModel())

    async def drive() -> None:
        stream = proxy.stream_response("p", ["q"])
        with pytest.raises(RuntimeError, match="boom"):
            await stream.__anext__()
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()

    asyncio.run(drive())
    assert attempts == [1]
    assert receipts.receipts() == []


# ── receipt_hooks.on_llm_end and _usage_counts ───────────────────────────


@pytest.mark.parametrize("usage,expected", [
    (SimpleNamespace(requests=None, input_tokens=0, output_tokens=0), (None, None)),
    (SimpleNamespace(requests=None, input_tokens=10, output_tokens=5), (None, None)),
    (SimpleNamespace(requests=1, input_tokens=30), (30, None)),
    (SimpleNamespace(requests=True, input_tokens=0, output_tokens=0), (None, None)),
    ({"requests": 1, "input_tokens": 40, "output_tokens": 9}, (40, 9)),
    ({"requests": 0, "input_tokens": 40, "output_tokens": 9}, (None, None)),
    ({"requests": True, "input_tokens": 0, "output_tokens": 0}, (None, None)),
    ({"requests": None, "input_tokens": 0, "output_tokens": 0}, (None, None)),
    ({"input_tokens": 40, "output_tokens": 9}, (40, 9)),
])
def test_receipt_hooks_on_llm_end_handles_malformed_and_mapping_usage(
    monkeypatch: pytest.MonkeyPatch, usage: Any, expected: tuple[int | None, int | None],
) -> None:
    _install_fake_agents_module(monkeypatch)
    receipts = CallReceipts()
    hooks = oa.receipt_hooks(receipts)
    agent = _stub_agent(name="researcher", model=MINI, max_tokens=256)

    asyncio.run(hooks.on_llm_end(None, agent, SimpleNamespace(usage=usage)))
    calls = receipts.receipts()
    assert len(calls) == 1
    assert (calls[0]["tokens_in"], calls[0]["tokens_out"]) == expected


def test_receipt_hooks_bool_requests_does_not_allow_early_stepdown(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_agents_module(monkeypatch)
    receipts = CallReceipts()
    hooks = oa.receipt_hooks(receipts)
    node_agent = _stub_agent(name="researcher", model=MINI)
    seen: list[str] = []

    class TrackingModel:
        def __init__(self, model_id: str) -> None:
            self.model = model_id

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            seen.append(self.model)
            return SimpleNamespace(output=[], usage=SimpleNamespace(requests=1, input_tokens=10, output_tokens=5))

    proxy = oa.stepdown_model(_stepdown_resolved(min_turn=1, max_prefix_tokens=500), receipts, model_factory=TrackingModel)

    async def drive() -> None:
        await hooks.on_llm_end(
            None, node_agent, SimpleNamespace(usage=SimpleNamespace(requests=True, input_tokens=0, output_tokens=0)),
        )
        await proxy.get_response("p", ["next"])

    asyncio.run(drive())
    assert seen == [GPT5]
    assert receipts.receipts()[1]["stepdown_reason"] == "unknown_tokens"


@pytest.mark.parametrize("usage,expected", [
    ({"input_tokens": None, "prompt_tokens": 12, "output_tokens": None, "completion_tokens": 5}, (12, 5)),
    ({"input_tokens": 0, "prompt_tokens": 12, "output_tokens": 0, "completion_tokens": 5}, (0, 0)),
    ({"input_tokens": None, "prompt_tokens": 3, "output_tokens": 7}, (3, 7)),
    ({"requests": 1, "input_tokens": None, "prompt_tokens": 11, "output_tokens": None, "completion_tokens": 4}, (11, 4)),
    ({"requests": None, "input_tokens": 11, "output_tokens": 4}, (None, None)),
])
def test_usage_counts_mapping_falls_back_on_explicit_none(usage: dict[str, Any], expected: tuple[Any, Any]) -> None:
    assert oa._usage_counts(usage) == expected


# ── resolve_for_agent inherited node reasoning effort ────────────────────


def test_resolve_for_agent_enforces_and_reports_inherited_node_reasoning_effort() -> None:
    main_agent = _stub_agent(name="triage", model=MINI)
    researcher = _stub_agent(name="researcher", model=GPT5, max_tokens=400, effort="high")
    native_node = _stub_agent(name="native", model=GPT51, max_tokens=400, effort="xhigh")
    sampled_node = _stub_agent(name="sampled", model=GPT5, temperature=0.2, effort="high")

    # 1. Default and non-model override keep and report inherited effort without marking unchanged overrides_applied.
    plain = oa.resolve_for_agent({}, main_agent, allowed_models=ALLOWED, env=ON, nodes=(n for n in [researcher]))
    assert plain.overrides_applied is False
    assert plain.node("researcher").overrides_applied is False
    assert plain.node("researcher").reasoning_effort == "high"
    assert plain.aq()["nodes"]["researcher"]["reasoning_effort"] == "high"
    assert json.loads(plain.span_attributes()["humax.override.nodes"])["researcher"]["reasoning_effort"] == "high"

    max_only = oa.resolve_for_agent(
        {"aq_overrides": {"nodes": {"researcher": {"max_tokens": 500}}}},
        main_agent, allowed_models=ALLOWED, env=ON, nodes=[researcher],
    )
    assert max_only.node("researcher").overrides_applied is True
    assert max_only.node("researcher").reasoning_effort == "high"

    # 2. Switching to another reasoning model preserves and reports inherited effort.
    switched = oa.resolve_for_agent(
        {"aq_overrides": {"nodes": {"researcher": {"model_id": GPT51}}}},
        main_agent, allowed_models=ALLOWED, env=ON, nodes=[researcher],
    )
    assert switched.node("researcher").model_id == GPT51
    assert switched.node("researcher").reasoning_effort == "high"

    # 3. Switching to a non-reasoning model without explicit reasoning_effort is refused.
    with pytest.raises(OverrideError, match="does not support reasoning_effort"):
        oa.resolve_for_agent(
            {"aq_overrides": {"nodes": {"researcher": {"model_id": MINI}}}},
            main_agent, allowed_models=ALLOWED, env=ON, nodes=[researcher],
        )

    # 4. Switching a node that sets temperature alongside inherited effort is refused.
    with pytest.raises(OverrideError, match="OpenAI rejects temperature"):
        oa.resolve_for_agent(
            {"aq_overrides": {"nodes": {"sampled": {"model_id": GPT51}}}},
            main_agent, allowed_models=ALLOWED, env=ON, nodes=[sampled_node],
        )

    # 5. Native effort stays when unchanged, is refused on model switch without explicit effort, and accepts override.
    kept_native = oa.resolve_for_agent({}, main_agent, allowed_models=ALLOWED, env=ON, nodes=[native_node])
    assert kept_native.node("native").reasoning_effort == "xhigh"
    with pytest.raises(OverrideError, match="cannot check inherited reasoning_effort"):
        oa.resolve_for_agent(
            {"aq_overrides": {"nodes": {"native": {"model_id": GPT5}}}},
            main_agent, allowed_models=ALLOWED, env=ON, nodes=[native_node],
        )
    explicit_native = oa.resolve_for_agent(
        {"aq_overrides": {"nodes": {"native": {"model_id": GPT5, "reasoning_effort": "low"}}}},
        main_agent, allowed_models=ALLOWED, env=ON, nodes=[native_node],
    )
    assert explicit_native.node("native").reasoning_effort == "low"

    # 6. Routing on the main agent clears main inherited effort, but still enforces/reports node inherited effort.
    routing_main = _stub_agent(name="triage", model=GPT5, effort="high")
    routed = oa.resolve_for_agent(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown",
            "cheap_model_id": NANO,
            "strong_model_id": GPT5,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        routing_main, allowed_models=ALLOWED, env=ON, nodes=[researcher], routing_modes=["strong_first_stepdown"],
    )
    assert routed.reasoning_effort is None
    assert routed.node("researcher").reasoning_effort == "high"
    with pytest.raises(OverrideError, match="does not support reasoning_effort"):
        oa.resolve_for_agent(
            {"aq_overrides": {"nodes": {"researcher": {"model_id": MINI}}}},
            routing_main, allowed_models=ALLOWED, env=ON, nodes=[researcher],
            routing=Routing(NANO, GPT5, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500),
            routing_modes=["strong_first_stepdown"],
        )


# ── cheap_first async accept checks ──────────────────────────────────────


def test_cheap_first_awaits_async_accept_check_without_warning() -> None:
    class FakeModel:
        def __init__(self, model_id: str) -> None:
            self.model = model_id

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(text=f"ans:{self.model}", output=[], usage=SimpleNamespace(
                requests=1, input_tokens=10, output_tokens=5,
            ))

    resolved = resolve(
        {"aq_overrides": {"routing": {
            "cheap_model_id": NANO,
            "strong_model_id": GPT5,
            "accept": {"kind": "confidence", "threshold": 0.7},
        }}},
        system_prompt="p", model_id=MINI, allowed_models=ALLOWED, env=ON, accept_checks=["confidence"],
    )

    async def run_with(check: Any) -> dict[str, Any]:
        receipts = CallReceipts()

        async def run_agent(model: Any, prompt: str) -> str:
            return (await model.get_response("p", [prompt])).text

        result, routed = await oa.cheap_first(
            resolved, receipts, run_agent, "q", {"confidence": check}, model_factory=FakeModel,
        )
        return respond(result, resolved, calls=receipts, routed=routed)

    async def pass_check(_result: Any) -> float:
        await asyncio.sleep(0)
        return 0.9

    async def fail_check(_result: Any) -> float:
        return 0.2

    async def raising_check(_result: Any) -> float:
        raise RuntimeError("check failed")

    async def bool_check(_result: Any) -> bool:
        return True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        passed = asyncio.run(run_with(pass_check))
        failed = asyncio.run(run_with(fail_check))
        errored = asyncio.run(run_with(raising_check))
        bool_out = asyncio.run(run_with(bool_check))
        gc.collect()

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == [], [str(w.message) for w in runtime_warnings]
    assert passed["aq"]["routing"]["escalated"] is False
    assert passed["aq"]["routing"]["accept_score"] == 0.9
    assert passed["aq"]["routing"]["answered_by"] == NANO
    assert len(passed["aq"]["calls"]) == 1
    assert failed["aq"]["routing"]["escalated"] is True
    assert failed["aq"]["routing"]["accept_score"] == 0.2
    assert failed["aq"]["routing"]["answered_by"] == GPT5
    assert errored["aq"]["routing"]["escalated"] is True and errored["aq"]["routing"]["accept_score"] is None
    assert bool_out["aq"]["routing"]["escalated"] is True and bool_out["aq"]["routing"]["accept_score"] is None


# ── describe_agent ordering ──────────────────────────────────────────────


def test_describe_agent_checks_flag_and_stamps_span_before_reading_agent_or_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opentelemetry import trace

    otel_sdk = pytest.importorskip("opentelemetry.sdk.trace")
    export = pytest.importorskip("opentelemetry.sdk.trace.export")
    mem = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    exporter = mem.InMemorySpanExporter()
    tp = otel_sdk.TracerProvider()
    tp.add_span_processor(export.SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: tp)
    monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: tp.get_tracer(*a, **kw))
    tracer = tp.get_tracer("test")

    bad_agent = _stub_agent(name="Support", instructions=lambda *_: "dynamic", model=MINI)
    good_agent = _stub_agent(name="Support", instructions="p", model=MINI)
    dup_nodes = [_stub_agent(name="dup"), _stub_agent(name="dup")]

    class ExplodingNodes:
        def __iter__(self):
            raise AssertionError("nodes must not be iterated when disabled")

    # 1. Disabled deployment returns describe_ignored and stamps aq.describe without calling _defaults or _nodes.
    with tracer.start_as_current_span("describe-disabled"):
        disabled = oa.describe_agent(
            {"aq_describe": True}, bad_agent, allowed_models=ALLOWED, env={}, nodes=ExplodingNodes(),
        )
    assert disabled == {"aq": {"describe": None, "describe_ignored": f"{ENV_FLAG} is not set on this deployment"}}

    # 2. Enabled deployment stamps aq.describe even when _defaults or _nodes raises.
    with tracer.start_as_current_span("describe-bad-agent"):
        with pytest.raises(OverrideError, match="instructions are a function"):
            oa.describe_agent({"aq_describe": True}, bad_agent, allowed_models=ALLOWED, env=ON)

    with tracer.start_as_current_span("describe-dup-nodes"):
        with pytest.raises(ValueError, match="Two node agents"):
            oa.describe_agent({"aq_describe": True}, good_agent, allowed_models=ALLOWED, env=ON, nodes=dup_nodes)

    # 3. Non-describe payload returns None and does not stamp aq.describe or touch agent/nodes.
    with tracer.start_as_current_span("describe-non-request"):
        assert oa.describe_agent(
            {"prompt": "hi"}, bad_agent, allowed_models=ALLOWED, env=ON, nodes=ExplodingNodes(),
        ) is None

    spans = {s.name: dict(s.attributes or {}) for s in exporter.get_finished_spans()}
    assert spans["describe-disabled"].get(DESCRIBE_SPAN_ATTR) is True
    assert spans["describe-bad-agent"].get(DESCRIBE_SPAN_ATTR) is True
    assert spans["describe-dup-nodes"].get(DESCRIBE_SPAN_ATTR) is True
    assert DESCRIBE_SPAN_ATTR not in spans["describe-non-request"]


def test_pending_calls_do_not_leak_receipts_on_cyclic_unmatched_start(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRunHooks:
        pass

    class FakeModel:
        pass

    monkeypatch.setitem(sys.modules, "agents", types.SimpleNamespace(RunHooks=FakeRunHooks, Model=FakeModel))
    resolved = resolve({}, env=ON, system_prompt="p", model_id=MINI, allowed_models=ALLOWED)

    def make_cycle(direct_dict: bool) -> weakref.ReferenceType[CallReceipts]:
        receipts = CallReceipts()
        hooks = oa.receipt_hooks(receipts)
        proxy = oa._receipt_model(SimpleNamespace(), receipts, "main", resolved)
        main = SimpleNamespace(name="main", model=proxy, model_settings=SimpleNamespace(max_tokens=None, reasoning=None))
        sub = SimpleNamespace(name="sub", model=MINI, handoffs=[main],
                              model_settings=SimpleNamespace(max_tokens=None, reasoning=None))
        ctx: Any = {"receipts": receipts} if direct_dict else SimpleNamespace(context={"receipts": receipts}, agent=main)
        asyncio.run(hooks.on_llm_start(ctx, sub, "", [{"role": "user", "content": "hi", "ref": receipts}]))
        return weakref.ref(receipts)

    for direct_dict in (False, True):
        ref = make_cycle(direct_dict)
        gc.collect()
        assert ref() is None

    # A collected weakref context must never match an explicit None context.
    receipts = CallReceipts()
    hooks = oa.receipt_hooks(receipts)
    agent = SimpleNamespace(name="agent", model=MINI, model_settings=SimpleNamespace(max_tokens=None, reasoning=None))
    ephemeral_ctx = SimpleNamespace(tag="temp")
    items: list[Any] = [{"role": "user", "content": "hi"}]
    asyncio.run(hooks.on_llm_start(ephemeral_ctx, agent, "", items))
    pending = oa._bind_pending_call(receipts, items)
    assert pending is not None
    pending.state = "empty_anon"
    del ephemeral_ctx, pending
    gc.collect()
    resp = SimpleNamespace(output=[], response_id=None, usage=SimpleNamespace(input_tokens=42, output_tokens=3))
    asyncio.run(hooks.on_llm_end(None, agent, resp))
    assert [r["tokens_in"] for r in receipts.receipts()] == [42]


def test_pending_calls_overlapping_and_non_list_inputs_do_not_drop_unrelated_receipts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRunHooks:
        pass

    class FakeModel:
        pass

    monkeypatch.setitem(sys.modules, "agents", types.SimpleNamespace(RunHooks=FakeRunHooks, Model=FakeModel))
    resolved = resolve({}, env=ON, system_prompt="p", model_id=MINI, allowed_models=ALLOWED)

    def make_empty_stream(tokens_in: int) -> Any:
        class Inner:
            async def _gen(self) -> Any:
                yield SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(output=[], id=None, usage=SimpleNamespace(input_tokens=tokens_in, output_tokens=1)),
                )

            def stream_response(self, *args: Any, **kwargs: Any) -> Any:
                return self._gen()

        return Inner()

    async def scenario() -> None:
        receipts = CallReceipts()
        hooks = oa.receipt_hooks(receipts)
        proxy = oa._receipt_model(make_empty_stream(10), receipts, "agent", resolved)
        agent = SimpleNamespace(name="agent", model=MINI, model_settings=SimpleNamespace(max_tokens=None, reasoning=None))
        ctx = SimpleNamespace(id="shared")

        items1: list[Any] = [{"id": 1}]
        items2: list[Any] = [{"id": 2}]
        await hooks.on_llm_start(ctx, agent, "", items1)
        await hooks.on_llm_start(ctx, agent, "", items2)
        async for _ in proxy.stream_response("", items2):
            pass

        msg = SimpleNamespace(type="message", content="ok")
        await hooks.on_llm_end(ctx, agent, SimpleNamespace(output=[msg], response_id="r1",
                                                           usage=SimpleNamespace(input_tokens=999, output_tokens=5)))
        await hooks.on_llm_end(ctx, agent, SimpleNamespace(output=[], response_id=None,
                                                           usage=SimpleNamespace(input_tokens=10, output_tokens=1)))
        assert [(r["node"], r["tokens_in"]) for r in receipts.receipts()] == [("agent", 10), ("agent", 999)]

        # Stale empty_anon followed by non-list input_items call must not drop the later call.
        r2 = CallReceipts()
        h2 = oa.receipt_hooks(r2)
        p2 = oa._receipt_model(make_empty_stream(11), r2, "agent", resolved)
        stale_items: list[Any] = [{"stale": True}]
        await h2.on_llm_start(ctx, agent, "", stale_items)
        async for _ in p2.stream_response("", stale_items):
            pass
        await h2.on_llm_start(ctx, agent, "", "plain string input")
        await h2.on_llm_end(ctx, agent, SimpleNamespace(output=[], response_id=None,
                                                        usage=SimpleNamespace(input_tokens=77, output_tokens=2)))
        assert [r["tokens_in"] for r in r2.receipts()] == [11, 77]

        # Two overlapping routed empty-anon streams: first ending while second is still streaming.
        r3 = CallReceipts()
        h3 = oa.receipt_hooks(r3)
        p3 = oa._receipt_model(make_empty_stream(20), r3, "agent", resolved)
        i_a: list[Any] = [{"a": 1}]
        i_b: list[Any] = [{"b": 2}]
        await h3.on_llm_start(ctx, agent, "", i_a)
        await h3.on_llm_start(ctx, agent, "", i_b)
        stream_a = p3.stream_response("", i_a)
        stream_b = p3.stream_response("", i_b)
        async for _ in stream_a:
            pass
        # Bind stream_b by stepping past start without finishing (ensure _bind_pending_call ran).
        assert oa._bind_pending_call(r3, i_b) is not None
        await h3.on_llm_end(ctx, agent, SimpleNamespace(output=[], response_id=None,
                                                        usage=SimpleNamespace(input_tokens=20, output_tokens=1)))
        async for _ in stream_b:
            pass
        await h3.on_llm_end(ctx, agent, SimpleNamespace(output=[], response_id=None,
                                                        usage=SimpleNamespace(input_tokens=20, output_tokens=1)))
        assert [r["tokens_in"] for r in r3.receipts()] == [20, 20]

    asyncio.run(scenario())


def test_empty_response_marker_consumes_all_aliases_atomically_and_handles_backfill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRunHooks:
        pass

    class FakeModel:
        pass

    monkeypatch.setitem(sys.modules, "agents", types.SimpleNamespace(RunHooks=FakeRunHooks, Model=FakeModel))
    resolved = resolve({}, env=ON, system_prompt="p", model_id=MINI, allowed_models=ALLOWED)

    async def scenario() -> None:
        receipts = CallReceipts()
        hooks = oa.receipt_hooks(receipts)
        agent = SimpleNamespace(name="agent", model=MINI, model_settings=SimpleNamespace(max_tokens=None, reasoning=None))
        shared_empty: list[Any] = []
        term = SimpleNamespace(output=shared_empty, id="static-id",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=1))

        class Inner:
            async def _gen(self) -> Any:
                yield SimpleNamespace(type="response.completed", response=term)

            def stream_response(self, *args: Any, **kwargs: Any) -> Any:
                return self._gen()

        proxy = oa._receipt_model(Inner(), receipts, "agent", resolved)
        async for _ in proxy.stream_response("", []):
            pass
        # Direct on_llm_end matching the same response/empty list must also clear the static-id alias.
        await hooks.on_llm_end(None, agent, SimpleNamespace(output=shared_empty, response_id="static-id",
                                                            usage=SimpleNamespace(input_tokens=10, output_tokens=1)))
        await hooks.on_llm_end(None, agent, SimpleNamespace(output=[], response_id="static-id",
                                                            usage=SimpleNamespace(input_tokens=50, output_tokens=2)))
        assert [r["tokens_in"] for r in receipts.receipts()] == [10, 50]

        # response.output_item.done backfill when response.completed has output=[].
        r_bf = CallReceipts()
        h_bf = oa.receipt_hooks(r_bf)
        done_item = SimpleNamespace(type="message", text="backfilled")

        class BackfillInner:
            async def _gen(self) -> Any:
                yield SimpleNamespace(type="response.output_item.done", item=done_item)
                yield SimpleNamespace(type="response.completed",
                                      response=SimpleNamespace(output=[], id=None,
                                                               usage=SimpleNamespace(input_tokens=15, output_tokens=3)))

            def stream_response(self, *args: Any, **kwargs: Any) -> Any:
                return self._gen()

        p_bf = oa._receipt_model(BackfillInner(), r_bf, "agent", resolved)
        async for _ in p_bf.stream_response("", []):
            pass
        await h_bf.on_llm_end(None, agent, SimpleNamespace(output=[done_item], response_id=None,
                                                           usage=SimpleNamespace(input_tokens=15, output_tokens=3)))
        assert [r["tokens_in"] for r in r_bf.receipts()] == [15]

        # Truthy non-sequence output must not raise inside commit().
        class WeirdInner:
            async def _gen(self) -> Any:
                yield SimpleNamespace(type="response.completed",
                                      response=SimpleNamespace(output={"k": 1}, id=None,
                                                               usage=SimpleNamespace(input_tokens=9, output_tokens=1)))

            def stream_response(self, *args: Any, **kwargs: Any) -> Any:
                return self._gen()

        r_w = CallReceipts()
        p_w = oa._receipt_model(WeirdInner(), r_w, "agent", resolved)
        async for _ in p_w.stream_response("", []):
            pass
        assert [r["tokens_in"] for r in r_w.receipts()] == [9]

        # Concurrent aclose() while __anext__ is awaiting yields StopAsyncIteration.
        started = asyncio.Event()
        release = asyncio.Event()

        class GatedIter:
            def __aiter__(self) -> Any:
                return self

            async def __anext__(self) -> Any:
                started.set()
                await release.wait()
                return SimpleNamespace(type="response.completed", response=SimpleNamespace(output=[], id=None))

        stream = oa._AsyncStream(lambda: (GatedIter(), lambda *a, **kw: None))
        task = asyncio.create_task(stream.__anext__())
        await started.wait()
        await stream.aclose()
        release.set()
        with pytest.raises(StopAsyncIteration):
            await task

    asyncio.run(scenario())
