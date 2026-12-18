"""Regression tests verifying cheap_first drains deferred receipts across all three adapters."""
from __future__ import annotations

import asyncio
import gc
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest

import humax_overrides.langgraph as lg
import humax_overrides.openai_agents as oa
import humax_overrides.strands as st
from humax_overrides import ENV_FLAG, CallReceipts, Routing, resolve

ON = {ENV_FLAG: "true"}


def _resolved(cheap: str, strong: str, *, provider: str | None = None) -> Any:
    kwargs: dict[str, Any] = {
        "env": ON,
        "system_prompt": "p",
        "model_id": strong,
        "allowed_models": [cheap, strong],
        "accept_checks": ["conf"],
        "routing": Routing(cheap, strong, accept_kind="conf", threshold=0.8),
        "routing_modes": ["cheap_first"],
    }
    if provider is not None:
        kwargs["provider"] = provider
    return resolve({}, **kwargs)


def test_openai_agents_cheap_first_drains_deferred_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeModel:
        pass

    monkeypatch.setitem(sys.modules, "agents", types.SimpleNamespace(Model=FakeModel))
    cheap, strong = "gpt-4.1-nano", "gpt-4.1"
    resolved = _resolved(cheap, strong)

    class StreamModel:
        def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            async def _gen() -> Any:
                yield SimpleNamespace(type="response.output_text.delta", delta="hi")
                yield SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(output=[], id=None, usage=SimpleNamespace(input_tokens=5, output_tokens=2)),
                )

            return _gen()

    # 1. Accepted cheap path drains deferred callback before returning (without calling receipts.receipts()).
    r_ok = CallReceipts()

    async def run_break(model: Any, _prompt: Any) -> str:
        async def _consume() -> None:
            async for _ in model.stream_response("", []):
                break

        await _consume()
        gc.collect()
        return "ok"

    asyncio.run(oa.cheap_first(resolved, r_ok, run_break, "q", {"conf": lambda _: 1.0},
                               model_factory=lambda s, **kw: StreamModel()))
    assert not r_ok._pending
    assert len(r_ok._calls) == 1
    assert r_ok._calls[0]["model_id"] == cheap

    # 2. Escalated path drains cheap before accept_check and strong before returning.
    r_esc = CallReceipts()
    events: list[str] = []

    async def run_defer(model: Any, _prompt: Any) -> str:
        tag = f"run:{len(events)}"
        events.append(tag)
        r_esc._defer(lambda t=tag: events.append(f"drained:{t}"))
        return "ans"

    def check(_ans: Any) -> float:
        events.append("check")
        return 0.1

    asyncio.run(oa.cheap_first(resolved, r_esc, run_defer, "q", {"conf": check},
                               model_factory=lambda s, **kw: StreamModel()))
    assert not r_esc._pending
    assert events == ["run:0", "drained:run:0", "check", "run:3", "drained:run:3"]

    # 3. Failing path still drains deferred callbacks before propagating.
    r_err = CallReceipts()
    flushed: list[bool] = []

    async def run_fail(_model: Any, _prompt: Any) -> str:
        r_err._defer(lambda: flushed.append(True))
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(oa.cheap_first(resolved, r_err, run_fail, "q", {"conf": lambda _: 1.0},
                                   model_factory=lambda s, **kw: StreamModel()))
    assert flushed == [True]
    assert not r_err._pending


def test_langgraph_cheap_first_drains_deferred_receipts() -> None:
    cheap, strong = "openai:gpt-4.1-nano", "openai:gpt-4.1"
    resolved = _resolved(cheap, strong, provider="auto")

    class StreamChat:
        def stream(self, *args: Any, **kwargs: Any) -> Any:
            yield SimpleNamespace(content="a", usage_metadata=None, response_metadata={})
            yield SimpleNamespace(content="b", usage_metadata=None, response_metadata={})

    # 1. Accepted cheap path drains deferred bare-break stream receipt before returning.
    r_ok = CallReceipts()

    def run_break(model: Any) -> Any:
        def _call(_prompt: Any) -> str:
            for _ in model.stream("hi"):
                break
            gc.collect()
            return "ok"

        return _call

    lg.cheap_first(resolved, r_ok, run_break, "q", {"conf": lambda _: 1.0},
                   model_factory=lambda s, **kw: StreamChat())
    assert not r_ok._pending
    assert len(r_ok._calls) == 1
    assert r_ok._calls[0]["model_id"] == cheap

    # 2. Escalated path drains cheap before check and strong before returning.
    r_esc = CallReceipts()
    events: list[str] = []

    def build_defer(_model: Any) -> Any:
        def _call(_prompt: Any) -> str:
            tag = f"run:{len(events)}"
            events.append(tag)
            r_esc._defer(lambda t=tag: events.append(f"drained:{t}"))
            return "ans"

        return _call

    def check(_ans: Any) -> float:
        events.append("check")
        return 0.1

    lg.cheap_first(resolved, r_esc, build_defer, "q", {"conf": check},
                   model_factory=lambda s, **kw: StreamChat())
    assert not r_esc._pending
    assert events == ["run:0", "drained:run:0", "check", "run:3", "drained:run:3"]

    # 3. Failing path still drains deferred callbacks before propagating.
    r_err = CallReceipts()
    flushed: list[bool] = []

    def build_fail(_model: Any) -> Any:
        def _call(_prompt: Any) -> str:
            r_err._defer(lambda: flushed.append(True))
            raise RuntimeError("boom")

        return _call

    with pytest.raises(RuntimeError, match="boom"):
        lg.cheap_first(resolved, r_err, build_fail, "q", {"conf": lambda _: 1.0},
                       model_factory=lambda s, **kw: StreamChat())
    assert flushed == [True]
    assert not r_err._pending


def test_strands_cheap_first_drains_deferred_receipts() -> None:
    pytest.importorskip("strands")
    cheap, strong = "anthropic.claude-haiku-4-5-v1:0", "anthropic.claude-sonnet-4-6-v1:0"
    resolved = _resolved(cheap, strong)

    class StreamStrands:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

        def stream(self, *args: Any, **kwargs: Any) -> Any:
            async def _gen() -> Any:
                yield {"contentBlockDelta": {"delta": {"text": "hi"}}}
                yield {"metadata": {"usage": {"inputTokens": 4, "outputTokens": 2}}}

            return _gen()

    # 1. Accepted cheap path drains deferred bare-break stream receipt before returning.
    r_ok = CallReceipts()

    def build_break(model: Any) -> Any:
        def _call(_prompt: Any) -> str:
            async def _consume() -> None:
                async for _ in model.stream("hi"):
                    break

            asyncio.run(_consume())
            gc.collect()
            return "ok"

        return _call

    st.cheap_first(resolved, r_ok, build_break, "q", {"conf": lambda _: 1.0},
                   model_class=StreamStrands)
    assert not r_ok._pending
    assert len(r_ok._calls) == 1
    assert r_ok._calls[0]["model_id"] == cheap

    # 2. Escalated path drains cheap before check and strong before returning.
    r_esc = CallReceipts()
    events: list[str] = []

    def build_defer(_model: Any) -> Any:
        def _call(_prompt: Any) -> str:
            tag = f"run:{len(events)}"
            events.append(tag)
            r_esc._defer(lambda t=tag: events.append(f"drained:{t}"))
            return "ans"

        return _call

    def check(_ans: Any) -> float:
        events.append("check")
        return 0.1

    st.cheap_first(resolved, r_esc, build_defer, "q", {"conf": check},
                   model_class=StreamStrands)
    assert not r_esc._pending
    assert events == ["run:0", "drained:run:0", "check", "run:3", "drained:run:3"]

    # 3. Failing path still drains deferred callbacks before propagating.
    r_err = CallReceipts()
    flushed: list[bool] = []

    def build_fail(_model: Any) -> Any:
        def _call(_prompt: Any) -> str:
            r_err._defer(lambda: flushed.append(True))
            raise RuntimeError("boom")

        return _call

    with pytest.raises(RuntimeError, match="boom"):
        st.cheap_first(resolved, r_err, build_fail, "q", {"conf": lambda _: 1.0},
                       model_class=StreamStrands)
    assert flushed == [True]
    assert not r_err._pending
