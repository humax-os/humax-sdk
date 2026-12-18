"""Regression tests for LangGraph adapter override safety, usage extraction, streams, and routing."""
from __future__ import annotations

import asyncio
import sys
import types
import warnings
from typing import Any

import pytest

import humax_overrides as ho
import humax_overrides.langgraph as lg
from humax_overrides import ENV_FLAG, CallReceipts, Node, resolve, respond

ON = {ENV_FLAG: "true"}
LITE = "openai:gpt-4.1-mini"
PRO = "openai:gpt-4.1"
MICRO = "openai:gpt-4.1-nano"
O4 = "openai:o4-mini"
AZURE = "azure_openai:my-deployment"
NOVA2 = "bedrock_converse:eu.amazon.nova-2-lite-v1:0"
ALLOWED = [LITE, PRO, MICRO, O4, AZURE, NOVA2]
BASE = {
    "system_prompt": "p",
    "model_id": LITE,
    "allowed_models": ALLOWED,
    "max_tokens": 512,
    "provider": "auto",
    "accept_checks": ["confidence"],
    "routing_modes": ["cheap_first", "strong_first_stepdown"],
}


class FakeMessage:
    def __init__(self, content: str = "", *, usage_metadata: Any = None, response_metadata: Any = None) -> None:
        self.content = content
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata or {}


def _stepdown_resolved(*, min_turn: int = 1, max_prefix_tokens: int = 500, nodes: dict[str, Node] | None = None):
    return resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown",
            "cheap_model_id": MICRO,
            "strong_model_id": PRO,
            "stepdown": {"min_turn": min_turn, "max_prefix_tokens": max_prefix_tokens},
        }}},
        env=ON,
        nodes=nodes,
        **BASE,
    )


def _cheap_first_resolved():
    return resolve(
        {"aq_overrides": {"routing": {
            "cheap_model_id": MICRO,
            "strong_model_id": PRO,
            "accept": {"kind": "confidence", "threshold": 0.7},
        }}},
        env=ON,
        **BASE,
    )


# ── L2: reject colliding extra kwargs in _build ──────────────────────────


def test_l2_build_rejects_colliding_extra_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[str, dict[str, Any]]] = []

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            created.append(("openai", kwargs))
            self.kwargs = kwargs

    class FakeAzure:
        def __init__(self, **kwargs: Any) -> None:
            created.append(("azure", kwargs))
            self.kwargs = kwargs

    class FakeBedrock:
        def __init__(self, **kwargs: Any) -> None:
            created.append(("bedrock", kwargs))
            self.kwargs = kwargs

    lc_openai = types.ModuleType("langchain_openai")
    lc_openai.ChatOpenAI = FakeOpenAI  # type: ignore[attr-defined]
    lc_openai.AzureChatOpenAI = FakeAzure  # type: ignore[attr-defined]
    lc_aws = types.ModuleType("langchain_aws")
    lc_aws.ChatBedrockConverse = FakeBedrock  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_openai", lc_openai)
    monkeypatch.setitem(sys.modules, "langchain_aws", lc_aws)

    plain = resolve({}, env={}, system_prompt="p", model_id=LITE, allowed_models=[LITE],
                    max_tokens=512, provider="auto")
    for bad in ({"model": "gpt-5-unauthorized"}, {"max_tokens": 9999}):
        with pytest.raises(TypeError, match="multiple values for keyword argument"):
            lg.chat_model(plain, **bad)

    reasoning = resolve({"aq_overrides": {"model_id": O4, "reasoning_effort": "high"}}, env=ON, **BASE)
    with pytest.raises(TypeError, match="multiple values for keyword argument"):
        lg.chat_model(reasoning, reasoning_effort="low")

    azure = resolve({"aq_overrides": {"model_id": AZURE}}, env=ON, **BASE)
    for bad in ({"model": "other-deploy"}, {"azure_deployment": "other-deploy"}):
        with pytest.raises(TypeError, match="multiple values for keyword argument"):
            lg.chat_model(azure, **bad)

    bedrock = resolve({"aq_overrides": {"model_id": NOVA2, "reasoning_effort": "low"}}, env=ON, **BASE)
    with pytest.raises(TypeError, match="multiple values for keyword argument"):
        lg.chat_model(bedrock, additional_model_request_fields={"reasoningConfig": {"type": "disabled"}})

    # Routing helper also rejects colliding kwargs when building via default _build.
    with pytest.raises(TypeError, match="multiple values for keyword argument"):
        lg.strong_first_stepdown(_stepdown_resolved(), CallReceipts(), lambda m: (lambda p: m.invoke(p)), "q",
                                 model="gpt-5-unauthorized")

    assert created == []

    # Non-colliding kwargs still pass through.
    ok = lg.chat_model(plain, timeout=7)
    assert ok.kwargs == {"model": "gpt-4.1-mini", "max_tokens": 512, "timeout": 7}


# ── L3: fallback usage and cached-input flags alongside on_llm_end ───────


def test_l3_record_after_call_uses_fallback_on_empty_capture_and_honors_cached_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BaseCallbackHandler:
        pass

    class Runnable:
        pass

    lc_core = types.ModuleType("langchain_core")
    lc_callbacks = types.ModuleType("langchain_core.callbacks")
    lc_callbacks.BaseCallbackHandler = BaseCallbackHandler  # type: ignore[attr-defined]
    lc_runnables = types.ModuleType("langchain_core.runnables")
    lc_runnables.Runnable = Runnable  # type: ignore[attr-defined]
    lc_config = types.ModuleType("langchain_core.runnables.config")
    lc_config.ensure_config = lambda cfg=None: dict(cfg or {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_core", lc_core)
    monkeypatch.setitem(sys.modules, "langchain_core.callbacks", lc_callbacks)
    monkeypatch.setitem(sys.modules, "langchain_core.runnables", lc_runnables)
    monkeypatch.setitem(sys.modules, "langchain_core.runnables.config", lc_config)

    class CallbackModel(Runnable):
        def __init__(self, cb_msg: FakeMessage, result: Any, *, chunks: list[FakeMessage] | None = None) -> None:
            self.cb_msg = cb_msg
            self.result = result
            self.chunks = chunks or []

        def _fire(self, config: Any) -> None:
            res = types.SimpleNamespace(generations=[[types.SimpleNamespace(message=self.cb_msg)]], llm_output={})
            for cb in (config or {}).get("callbacks") or []:
                if hasattr(cb, "on_llm_end"):
                    cb.on_llm_end(res)

        def invoke(self, prompt: Any, config: Any = None) -> Any:
            self._fire(config)
            return self.result

        async def ainvoke(self, prompt: Any, config: Any = None) -> Any:
            self._fire(config)
            return self.result

        def stream(self, prompt: Any, config: Any = None):
            self._fire(config)
            yield from self.chunks

        async def astream(self, prompt: Any, config: Any = None):
            self._fire(config)
            for ch in self.chunks:
                yield ch

    resolved = resolve({}, env=ON, **BASE)

    # 1. Empty on_llm_end [(None, None)] falls back to returned message usage.
    r1 = CallReceipts()
    m1 = lg._receipt_model(
        CallbackModel(FakeMessage("empty"), FakeMessage("ok", usage_metadata={"input_tokens": 42, "output_tokens": 7})),
        r1, "agent", resolved,
    )
    m1.invoke("hi")
    assert [(c["tokens_in"], c["tokens_out"]) for c in r1.receipts()] == [(42, 7)]

    # 2. Cached-input flag on returned message overrides uncached on_llm_end input_tokens.
    r2 = CallReceipts()
    m2 = lg._receipt_model(
        CallbackModel(
            FakeMessage("cb", usage_metadata={"input_tokens": 42, "output_tokens": 7}),
            FakeMessage("ok", response_metadata={"usage": {"cacheReadInputTokens": 3000}}),
        ),
        r2, "agent", resolved,
    )
    asyncio.run(m2.ainvoke("hi"))
    assert [(c["tokens_in"], c["tokens_out"]) for c in r2.receipts()] == [(None, 7)]

    # 3. Cached-input flag on on_llm_end with missing output_tokens does not leak uncached fallback input_tokens.
    r3 = CallReceipts()
    m3 = lg._receipt_model(
        CallbackModel(
            FakeMessage("cb", usage_metadata={"input_tokens": 42, "input_token_details": {"cache_read": 3000}}),
            FakeMessage("ok", usage_metadata={"input_tokens": 42, "output_tokens": 7}),
        ),
        r3, "agent", resolved,
    )
    m3.invoke("hi")
    assert [(c["tokens_in"], c["tokens_out"]) for c in r3.receipts()] == [(None, 7)]

    # 4. Sync/async streams: empty on_llm_end falls back to chunk usage; chunk cache flag masks on_llm_end input.
    for is_async in (False, True):
        rs = CallReceipts()
        ms = lg._receipt_model(
            CallbackModel(FakeMessage("empty"), None,
                          chunks=[FakeMessage("a", usage_metadata={"input_tokens": 31, "output_tokens": 9})]),
            rs, "agent", resolved,
        )
        if is_async:
            async def drain_s(model: Any) -> None:
                _ = [c async for c in model.astream("hi")]
            asyncio.run(drain_s(ms))
        else:
            list(ms.stream("hi"))
        assert [(c["tokens_in"], c["tokens_out"]) for c in rs.receipts()] == [(31, 9)]

        rc = CallReceipts()
        mc = lg._receipt_model(
            CallbackModel(
                FakeMessage("cb", usage_metadata={"input_tokens": 31, "output_tokens": 9}), None,
                chunks=[FakeMessage("a", usage_metadata={"input_token_details": {"cache_read": 1500}})],
            ),
            rc, "agent", resolved,
        )
        if is_async:
            async def drain_c(model: Any) -> None:
                _ = [c async for c in model.astream("hi")]
            asyncio.run(drain_c(mc))
        else:
            list(mc.stream("hi"))
        assert [(c["tokens_in"], c["tokens_out"]) for c in rc.receipts()] == [(None, 9)]


# ── L4: _merge_usage and aborted-stream partial usage ────────────────────


def test_l4_merge_usage_keeps_positive_and_aborted_streams_drop_partial_usage() -> None:
    assert lg._merge_usage((1200, 2), (0, 50)) == (1200, 50)
    assert lg._merge_usage((None, None), (0, 0)) == (0, 0)
    assert lg._merge_usage((1200, 20), (0, 0)) == (1200, 20)

    class DeltaStreamModel:
        def __init__(self, script: list[list[Any]]) -> None:
            self.script = list(script)

        def stream(self, prompt: Any):
            for item in self.script.pop(0):
                if isinstance(item, BaseException):
                    raise item
                yield item

        async def astream(self, prompt: Any):
            for item in self.script.pop(0):
                if isinstance(item, BaseException):
                    raise item
                yield item

        def invoke(self, prompt: Any) -> FakeMessage:
            return FakeMessage("done", usage_metadata={"input_tokens": 10, "output_tokens": 5})

    resolved = _stepdown_resolved(min_turn=1, max_prefix_tokens=500)

    # Completed delta stream preserves positive input_tokens when later delta reports 0.
    r_ok = CallReceipts()
    p_ok = lg._receipt_model(
        DeltaStreamModel([[
            FakeMessage("a", usage_metadata={"input_tokens": 1200, "output_tokens": 2}),
            FakeMessage("b", usage_metadata={"input_tokens": 0, "output_tokens": 50}),
        ]]),
        r_ok, "agent", resolved,
    )
    list(p_ok.stream("hi"))
    assert [(c["tokens_in"], c["tokens_out"]) for c in r_ok.receipts()] == [(1200, 50)]

    # Aborted sync stream (close and mid-stream error) records (None, None) and keeps next turn strong.
    r_sync = CallReceipts()
    def build_sync(model: Any):
        def run(prompt: str) -> str:
            s = model.stream(prompt)
            next(s)
            s.close()
            with pytest.raises(RuntimeError, match="cut"):
                list(model.stream(prompt))
            return model.invoke(prompt).content
        return run

    shared = DeltaStreamModel([
        [FakeMessage("a", usage_metadata={"input_tokens": 100, "output_tokens": 2}), FakeMessage("b")],
        [FakeMessage("a", usage_metadata={"input_tokens": 100, "output_tokens": 2}), RuntimeError("cut")],
    ])
    _, routed = lg.strong_first_stepdown(resolved, r_sync, build_sync, "q", model_factory=lambda s, **kw: shared)
    calls = r_sync.receipts()
    assert [(c["tokens_in"], c["tokens_out"], c["routing_step"], c.get("stepdown_reason")) for c in calls] == [
        (None, None, "strong_prefix", "min_turn"),
        (None, None, "strong_prefix", "unknown_tokens"),
        (10, 5, "strong_prefix", "unknown_tokens"),
    ]
    assert routed.stepdown_turn is None

    # Aborted async stream also drops partial delta usage.
    r_async = CallReceipts()
    p_async = lg._receipt_model(
        DeltaStreamModel([[
            FakeMessage("a", usage_metadata={"input_tokens": 100, "output_tokens": 2}),
            FakeMessage("b"),
        ]]),
        r_async, "agent", resolved,
    )
    async def abort_async() -> None:
        s = p_async.astream("hi")
        await s.__anext__()
        await s.aclose()
    asyncio.run(abort_async())
    assert [(c["tokens_in"], c["tokens_out"]) for c in r_async.receipts()] == [(None, None)]


# ── L5: generate, configurable_fields, bind_functions, Runnable fallbacks ─


def test_l5_proxy_wraps_basechatmodel_and_runnable_serializable_methods() -> None:
    lc_models = pytest.importorskip("langchain_core.language_models.chat_models")
    lc_msgs = pytest.importorskip("langchain_core.messages")
    lc_out = pytest.importorskip("langchain_core.outputs")
    lc_utils = pytest.importorskip("langchain_core.runnables.utils")

    built: list[str] = []

    class ScriptedChat(lc_models.BaseChatModel):
        tag: str
        temp: float = 0.0
        fn_names: tuple[str, ...] = ()

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return lc_out.ChatResult(generations=[lc_out.ChatGeneration(message=lc_msgs.AIMessage(
                content=f"{self.tag}:{self.temp}:{self.fn_names}",
                usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            ))])

        def bind_functions(self, functions, **kwargs):
            return self.model_copy(update={"fn_names": tuple(functions)})

    def factory(settings: Any, **extra: Any) -> ScriptedChat:
        built.append(settings.model_id)
        return ScriptedChat(tag=settings.model_id)

    resolved = _stepdown_resolved(min_turn=1, max_prefix_tokens=500)

    # configurable_fields stays lazy, records receipts, and steps down.
    r_cfg = CallReceipts()
    built.clear()
    def build_cfg(model: Any):
        cfg = model.configurable_fields(temp=lc_utils.ConfigurableField(id="t"))
        assert built == []
        return lambda p: (
            cfg.invoke(p, config={"configurable": {"t": 0.5}}).content,
            cfg.invoke(p, config={"configurable": {"t": 0.5}}).content,
        )
    res_cfg, routed_cfg = lg.strong_first_stepdown(resolved, r_cfg, build_cfg, "q", model_factory=factory)
    assert res_cfg == (f"{PRO}:0.5:()", f"{MICRO}:0.5:()")
    assert [(c["model_id"], c["tokens_in"], c["tokens_out"]) for c in r_cfg.receipts()] == [
        (PRO, 10, 5), (MICRO, 10, 5),
    ]
    assert routed_cfg.stepdown_turn == 1

    # bind_functions stays lazy, records receipts, and steps down.
    r_fn = CallReceipts()
    built.clear()
    def build_fn(model: Any):
        bf = model.bind_functions(["search"])
        assert built == []
        return lambda p: (bf.invoke(p).content, bf.invoke(p).content)
    res_fn, _ = lg.strong_first_stepdown(resolved, r_fn, build_fn, "q", model_factory=factory)
    assert res_fn == (f"{PRO}:0.0:('search',)", f"{MICRO}:0.0:('search',)")
    assert len(r_fn.receipts()) == 2

    # generate, agenerate, generate_prompt, and agenerate_prompt record receipts and step down.
    lc_pv = pytest.importorskip("langchain_core.prompt_values")
    r_gen = CallReceipts()
    def build_gen(model: Any):
        def run(p: str) -> tuple[str, str, str]:
            g0 = model.generate([[lc_msgs.HumanMessage(p)]])
            g1 = asyncio.run(model.agenerate([[lc_msgs.HumanMessage(p)]]))
            g2 = model.generate_prompt([lc_pv.ChatPromptValue(messages=[lc_msgs.HumanMessage(p)])])
            return (g0.generations[0][0].message.content,
                    g1.generations[0][0].message.content,
                    g2.generations[0][0].message.content)
        return run
    res_gen, routed_gen = lg.strong_first_stepdown(resolved, r_gen, build_gen, "q", model_factory=factory)
    assert res_gen == (f"{PRO}:0.0:()", f"{MICRO}:0.0:()", f"{MICRO}:0.0:()")
    assert [(c["model_id"], c["tokens_in"], c["tokens_out"]) for c in r_gen.receipts()] == [
        (PRO, 10, 5), (MICRO, 10, 5), (MICRO, 10, 5),
    ]
    assert routed_gen.stepdown_turn == 1


def test_l5_proxy_wraps_batch_bind_and_with_retry_when_runnable_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "langchain_core.runnables", None)

    class PlainModel:
        def __init__(self, settings: Any, *, bound: dict[str, Any] | None = None, retries: int = 0) -> None:
            self.settings = settings
            self.bound = dict(bound or {})
            self.retries = retries

        def invoke(self, prompt: Any, config: Any = None) -> FakeMessage:
            return FakeMessage(
                f"{self.settings.model_id}:{self.bound}:{self.retries}:{prompt}",
                usage_metadata={"input_tokens": 10, "output_tokens": 5},
            )

        async def ainvoke(self, prompt: Any, config: Any = None) -> FakeMessage:
            return self.invoke(prompt, config=config)

        def batch(self, inputs: list[Any], config: Any = None, **kwargs: Any) -> list[FakeMessage]:
            return [self.invoke(x) for x in inputs]

        async def abatch(self, inputs: list[Any], config: Any = None, **kwargs: Any) -> list[FakeMessage]:
            return [self.invoke(x) for x in inputs]

        def bind(self, **kwargs: Any) -> PlainModel:
            return PlainModel(self.settings, bound={**self.bound, **kwargs}, retries=self.retries)

        def with_retry(self, stop_after_attempt: int = 1) -> PlainModel:
            return PlainModel(self.settings, bound=self.bound, retries=stop_after_attempt)

        def generate(self, messages: list[Any]) -> Any:
            return types.SimpleNamespace(
                generations=[[types.SimpleNamespace(message=self.invoke("g"))]], llm_output={},
            )

    resolved = _stepdown_resolved(min_turn=1, max_prefix_tokens=500)

    r_batch = CallReceipts()
    res_b, routed_b = lg.strong_first_stepdown(
        resolved, r_batch,
        lambda m: (lambda p: [x.content for x in m.batch(["a", "b"])]),
        "q", model_factory=PlainModel,
    )
    assert res_b == [f"{PRO}:{{}}:0:a", f"{MICRO}:{{}}:0:b"]
    assert [(c["model_id"], c["tokens_in"], c["tokens_out"]) for c in r_batch.receipts()] == [
        (PRO, 10, 5), (MICRO, 10, 5),
    ]
    assert routed_b.stepdown_turn == 1

    r_abatch = CallReceipts()
    res_ab, _ = lg.strong_first_stepdown(
        resolved, r_abatch,
        lambda m: (lambda p: [x.content for x in asyncio.run(m.abatch(["a", "b"]))]),
        "q", model_factory=PlainModel,
    )
    assert res_ab == [f"{PRO}:{{}}:0:a", f"{MICRO}:{{}}:0:b"]
    assert len(r_abatch.receipts()) == 2

    r_derived = CallReceipts()
    res_d, _ = lg.strong_first_stepdown(
        resolved, r_derived,
        lambda m: (lambda p: (
            m.bind(stop=["x"]).with_retry(stop_after_attempt=2).invoke("a").content,
            m.bind(stop=["x"]).with_retry(stop_after_attempt=2).invoke("b").content,
        )),
        "q", model_factory=PlainModel,
    )
    assert res_d == (f"{PRO}:{{'stop': ['x']}}:2:a", f"{MICRO}:{{'stop': ['x']}}:2:b")
    assert len(r_derived.receipts()) == 2

    # Pinning check: a single derived object switches from PRO to MICRO across turns.
    r_pin = CallReceipts()
    def build_pin(model: Any):
        pinned = model.bind(stop=["y"]).with_retry(stop_after_attempt=3)
        return lambda p: (pinned.invoke("a").content, pinned.invoke("b").content)
    res_p, _ = lg.strong_first_stepdown(resolved, r_pin, build_pin, "q", model_factory=PlainModel)
    assert res_p == (f"{PRO}:{{'stop': ['y']}}:3:a", f"{MICRO}:{{'stop': ['y']}}:3:b")

    # Non-Runnable generate still records a receipt from LLMResult.
    r_gen = CallReceipts()
    lg.strong_first_stepdown(
        resolved, r_gen,
        lambda m: (lambda p: m.generate([["hi"]])),
        "q", model_factory=PlainModel,
    )
    assert [(c["model_id"], c["tokens_in"], c["tokens_out"]) for c in r_gen.receipts()] == [(PRO, 10, 5)]


# ── L6: chat_model accepts CallbackManager / AsyncCallbackManager ────────


def test_l6_chat_model_accepts_callback_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    lc_cb = pytest.importorskip("langchain_core.callbacks")
    seen: list[dict[str, Any]] = []

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            seen.append(kwargs)

    lc_openai = types.ModuleType("langchain_openai")
    lc_openai.ChatOpenAI = FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_openai", lc_openai)

    class UserHandler(lc_cb.BaseCallbackHandler):
        pass

    resolved = resolve({}, env=ON, **BASE)
    for cls in (lc_cb.CallbackManager, lc_cb.AsyncCallbackManager):
        seen.clear()
        mgr = cls(handlers=[UserHandler()])
        receipts = CallReceipts()
        lg.chat_model(resolved, receipts=receipts, callbacks=mgr)
        passed = seen[0]["callbacks"]
        assert isinstance(passed, cls)
        assert passed is not mgr
        assert len(mgr.handlers) == 1
        assert len(passed.handlers) == 2
        added = [h for h in passed.handlers if h not in mgr.handlers][0]
        assert added in passed.inheritable_handlers


# ── L7: failing stream close and OTel _set_call_attributes errors ────────


def test_l7_failing_stream_close_preserves_original_error_and_cancelled_error() -> None:
    class BadCloseSync:
        def __init__(self, exc: BaseException) -> None:
            self.exc = exc
            self.step = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self.step == 0:
                self.step += 1
                return FakeMessage("first")
            raise self.exc

        def close(self) -> None:
            raise RuntimeError("close boom")

    class BadCloseAsync:
        def __init__(self, exc: BaseException) -> None:
            self.exc = exc
            self.step = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.step == 0:
                self.step += 1
                return FakeMessage("first")
            raise self.exc

        async def aclose(self) -> None:
            raise RuntimeError("aclose boom")

    class Model:
        def __init__(self, exc: BaseException) -> None:
            self.exc = exc

        def stream(self, prompt: Any):
            return BadCloseSync(self.exc)

        def astream(self, prompt: Any):
            return BadCloseAsync(self.exc)

    resolved = resolve({}, env=ON, **BASE)

    r_sync = CallReceipts()
    p_sync = lg._receipt_model(Model(ValueError("upstream")), r_sync, "agent", resolved)
    with pytest.raises(ValueError, match="upstream"):
        list(p_sync.stream("hi"))
    assert len(r_sync.receipts()) == 1

    # Context manager exit while propagating an exception also preserves the original exception.
    r_ctx = CallReceipts()
    p_ctx = lg._receipt_model(Model(ValueError("unused")), r_ctx, "agent", resolved)
    with pytest.raises(ValueError, match="body error"):
        with p_ctx.stream("hi") as s:
            next(s)
            raise ValueError("body error")
    assert len(r_ctx.receipts()) == 1

    for exc in (ValueError("async upstream"), asyncio.CancelledError("cancelled")):
        r_async = CallReceipts()
        p_async = lg._receipt_model(Model(exc), r_async, "agent", resolved)

        async def consume(model: Any) -> None:
            _ = [c async for c in model.astream("hi")]

        with pytest.raises(type(exc)):
            asyncio.run(consume(p_async))
        assert len(r_async.receipts()) == 1


def test_l7_otel_set_call_attributes_error_preserves_invoke_and_ainvoke_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("otel down")

    monkeypatch.setattr(ho, "_set_call_attributes", boom)

    class SimpleModel:
        def __init__(self, settings: Any, **extra: Any) -> None:
            self.settings = settings

        def invoke(self, prompt: Any) -> FakeMessage:
            return FakeMessage(f"sync:{self.settings.model_id}", usage_metadata={"input_tokens": 5, "output_tokens": 2})

        async def ainvoke(self, prompt: Any) -> FakeMessage:
            return FakeMessage(f"async:{self.settings.model_id}", usage_metadata={"input_tokens": 5, "output_tokens": 2})

    # ReceiptModel (cheap_first)
    r_cf = CallReceipts()
    res_cf, _ = lg.cheap_first(
        _cheap_first_resolved(), r_cf,
        lambda m: (lambda p: (m.invoke(p).content, asyncio.run(m.ainvoke(p)).content)),
        "q", {"confidence": lambda _: 1.0}, model_factory=SimpleModel,
    )
    assert res_cf == (f"sync:{MICRO}", f"async:{MICRO}")
    assert len(r_cf.receipts()) == 2

    # StepdownModel (both strong_prefix and cheap_stepdown paths)
    r_sd = CallReceipts()
    res_sd, routed_sd = lg.strong_first_stepdown(
        _stepdown_resolved(min_turn=1, max_prefix_tokens=500), r_sd,
        lambda m: (lambda p: (m.invoke(p).content, asyncio.run(m.ainvoke(p)).content)),
        "q", model_factory=SimpleModel,
    )
    assert res_sd == (f"sync:{PRO}", f"async:{MICRO}")
    assert len(r_sd.receipts()) == 2
    assert routed_sd.stepdown_turn == 1


# ── L8: concurrent StepdownModel monotonicity & no reversion ─────────────


def test_l8_stepdown_does_not_revert_while_cheap_call_in_flight() -> None:
    resolved = _stepdown_resolved(min_turn=1, max_prefix_tokens=500, nodes={"researcher": Node(LITE, max_tokens=256)})
    receipts = CallReceipts()
    events: dict[str, asyncio.Event] = {}

    class Model:
        def __init__(self, settings: Any, **extra: Any) -> None:
            self.model_id = settings.model_id

        async def ainvoke(self, tag: str) -> FakeMessage:
            if tag == "cheap-1":
                events["cheap1_started"].set()
                await events["cheap2_done"].wait()
            return FakeMessage(f"{tag}:{self.model_id}", usage_metadata={"input_tokens": 20, "output_tokens": 10})

    def build_graph(model: Any):
        async def drive() -> tuple[str, str]:
            events["cheap1_started"] = asyncio.Event()
            events["cheap2_done"] = asyncio.Event()
            await model.ainvoke("turn-0")
            t1 = asyncio.create_task(model.ainvoke("cheap-1"))
            await events["cheap1_started"].wait()
            # High-token node receipt arrives while cheap-1 is already in flight.
            receipts.record_settings(resolved.node("researcher"), "researcher", tokens_in=1000, tokens_out=50)
            r2 = await model.ainvoke("cheap-2")
            events["cheap2_done"].set()
            r1 = await t1
            return r1.content, r2.content

        return lambda p: asyncio.run(drive())

    res, routed = lg.strong_first_stepdown(resolved, receipts, build_graph, "q", model_factory=Model)
    out = respond(res, resolved, calls=receipts, routed=routed)
    assert res == (f"cheap-1:{MICRO}", f"cheap-2:{MICRO}")
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn"))
            for c in out["aq"]["calls"]] == [
        (0, "agent", PRO, "strong_prefix", None),
        (1, "researcher", LITE, None, None),
        (2, "agent", MICRO, "cheap_stepdown", 2),
        (3, "agent", MICRO, "cheap_stepdown", 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2
    assert out["aq"]["routing"]["answered_by"] == MICRO


def test_l8_stepdown_preserves_monotonicity_on_out_of_order_strong_completion() -> None:
    resolved = _stepdown_resolved(min_turn=1, max_prefix_tokens=500)
    receipts = CallReceipts()
    events: dict[str, asyncio.Event] = {}

    class Model:
        def __init__(self, settings: Any, **extra: Any) -> None:
            self.model_id = settings.model_id

        async def ainvoke(self, tag: str) -> FakeMessage:
            if tag == "strong-slow":
                events["slow_started"].set()
                await events["release_slow"].wait()
            return FakeMessage(f"{tag}:{self.model_id}", usage_metadata={"input_tokens": 20, "output_tokens": 10})

    def build_graph(model: Any):
        async def drive() -> tuple[str, str]:
            events["slow_started"] = asyncio.Event()
            events["release_slow"] = asyncio.Event()
            t_slow = asyncio.create_task(model.ainvoke("strong-slow"))
            await events["slow_started"].wait()
            await model.ainvoke("strong-fast")
            # While strong-slow is still in flight, call-2 must stay strong so strong-slow cannot finish after stepdown.
            mid = await model.ainvoke("call-2")
            events["release_slow"].set()
            await t_slow
            assert model.stepdown_turn is None
            final = await model.ainvoke("call-3")
            return mid.content, final.content

        return lambda p: asyncio.run(drive())

    res, routed = lg.strong_first_stepdown(resolved, receipts, build_graph, "q", model_factory=Model)
    out = respond(res, resolved, calls=receipts, routed=routed)
    assert res == (f"call-2:{PRO}", f"call-3:{MICRO}")
    calls = out["aq"]["calls"]
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason"), c.get("stepdown_turn"))
            for c in calls] == [
        (0, PRO, "strong_prefix", "min_turn", None),
        (1, PRO, "strong_prefix", "unknown_tokens", None),
        (2, PRO, "strong_prefix", "min_turn", None),
        (3, MICRO, "cheap_stepdown", None, 3),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 3
    assert out["aq"]["routing"]["answered_by"] == MICRO


def test_l8_failed_in_flight_cheap_call_does_not_permanently_latch() -> None:
    resolved = _stepdown_resolved(min_turn=1, max_prefix_tokens=500, nodes={"researcher": Node(LITE, max_tokens=256)})
    receipts = CallReceipts()

    class Model:
        def __init__(self, settings: Any, **extra: Any) -> None:
            self.model_id = settings.model_id

        def invoke(self, tag: str) -> FakeMessage:
            if tag == "fail":
                raise ConnectionError("network down")
            return FakeMessage(self.model_id, usage_metadata={"input_tokens": 20, "output_tokens": 10})

    def build_graph(model: Any):
        def run(p: str) -> str:
            model.invoke("turn-0")
            with pytest.raises(ConnectionError):
                model.invoke("fail")
            receipts.record_settings(resolved.node("researcher"), "researcher", tokens_in=1000, tokens_out=50)
            return model.invoke("after").content
        return run

    res, routed = lg.strong_first_stepdown(resolved, receipts, build_graph, "q", model_factory=Model)
    assert res == PRO
    assert routed.stepdown_turn is None
    assert receipts.receipts()[-1]["stepdown_reason"] == "max_prefix_tokens"


# ── L9: cached flags in usage alongside token_usage & all generations ────


def test_l9_usage_checks_both_token_usage_and_usage_and_scans_all_generations() -> None:
    msg = FakeMessage(
        "ok",
        response_metadata={
            "token_usage": {"prompt_tokens": 40, "completion_tokens": 10},
            "usage": {"cacheReadInputTokens": 3000},
        },
    )
    assert lg._message_usage(msg) == (None, 10)

    llm_out_cached = types.SimpleNamespace(
        generations=[],
        llm_output={
            "token_usage": {"prompt_tokens": 40, "completion_tokens": 10},
            "usage": {"input_tokens_details": {"cached_tokens": 3000}},
        },
    )
    assert lg._llm_usage(llm_out_cached) == (None, 10)

    llm_gen_cached = types.SimpleNamespace(
        generations=[[
            types.SimpleNamespace(message=FakeMessage("a", usage_metadata={"input_tokens": 40, "output_tokens": 10})),
            types.SimpleNamespace(message=FakeMessage("b", usage_metadata={"input_token_details": {"cache_read": 3000}})),
        ]],
        llm_output={},
    )
    assert lg._llm_usage(llm_gen_cached) == (None, 10)

    llm_gen_split = types.SimpleNamespace(
        generations=[[
            types.SimpleNamespace(message=FakeMessage("a", usage_metadata={"input_tokens": 40})),
            types.SimpleNamespace(message=FakeMessage("b", usage_metadata={"output_tokens": 10})),
        ]],
        llm_output={},
    )
    assert lg._llm_usage(llm_gen_split) == (40, 10)


# ── L10: closing stream before iteration prevents later execution ────────


def test_l10_closing_stream_before_iteration_prevents_execution() -> None:
    started: list[str] = []

    class Model:
        def stream(self, prompt: Any):
            started.append("sync")
            yield FakeMessage("should not run")

        async def astream(self, prompt: Any):
            started.append("async")
            yield FakeMessage("should not run")

    resolved = resolve({}, env=ON, **BASE)
    receipts = CallReceipts()
    proxy = lg._receipt_model(Model(), receipts, "agent", resolved)

    s = proxy.stream("hi")
    s.close()
    assert list(s) == []

    async def check_async() -> None:
        a = proxy.astream("hi")
        await a.aclose()
        assert [c async for c in a] == []

    asyncio.run(check_async())
    assert started == []
    assert receipts.receipts() == []


# ── L11: _invoke_graph rejects async / awaitable graphs ──────────────────


def test_l11_invoke_graph_rejects_async_and_awaitable_without_escalation() -> None:
    class AsyncInvokeGraph:
        async def invoke(self, prompt: Any) -> str:
            return "async"

    class CustomAwaitable:
        def __await__(self):
            yield
            return "awaitable"

    async def async_fn(prompt: Any) -> str:
        return "async"

    cases = [
        lambda m: async_fn,
        lambda m: AsyncInvokeGraph(),
        lambda m: (lambda p: async_fn(p)),
        lambda m: (lambda p: CustomAwaitable()),
    ]
    resolved_cf = _cheap_first_resolved()
    resolved_sd = _stepdown_resolved()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for build_graph in cases:
            built: list[str] = []
            r_cf = CallReceipts()
            with pytest.raises(TypeError, match="synchronous"):
                lg.cheap_first(
                    resolved_cf, r_cf, build_graph, "q", {"confidence": lambda _: 1.0},
                    model_factory=lambda s, **kw: built.append(s.model_id) or object(),
                )
            assert built == [MICRO]
            assert r_cf.receipts() == []

            r_sd = CallReceipts()
            with pytest.raises(TypeError, match="synchronous"):
                lg.strong_first_stepdown(
                    resolved_sd, r_sd, build_graph, "q",
                    model_factory=lambda s, **kw: object(),
                )
            assert r_sd.receipts() == []

    unawaited = [w for w in caught if "never awaited" in str(w.message)]
    assert unawaited == []


# ── L12: _settings deep-copies additional_request_fields ─────────────────


def test_l12_settings_deep_copies_additional_request_fields() -> None:
    resolved = resolve({"aq_overrides": {"model_id": NOVA2, "reasoning_effort": "low"}}, env=ON, **BASE)
    kw1 = lg.chat_model_kwargs(resolved)
    kw1["additional_model_request_fields"]["reasoningConfig"]["maxReasoningEffort"] = "high"

    assert resolved.additional_request_fields["reasoningConfig"]["maxReasoningEffort"] == "low"
    assert lg.chat_model_kwargs(resolved)["additional_model_request_fields"]["reasoningConfig"]["maxReasoningEffort"] == "low"

    init_kw = lg.init_chat_model_kwargs(resolved)
    init_kw["additional_model_request_fields"]["reasoningConfig"]["type"] = "disabled"
    assert resolved.additional_request_fields["reasoningConfig"]["type"] == "enabled"


def test_l5_l9_multi_prompt_llm_usage_sums_outer_groups() -> None:
    def gen(tin: int | None, tout: int | None, *, cached: bool = False) -> Any:
        if tin is None and tout is None and not cached:
            return types.SimpleNamespace(message=types.SimpleNamespace(usage_metadata=None, response_metadata={}))
        meta: dict[str, Any] = {}
        if tin is not None:
            meta["input_tokens"] = tin
        if tout is not None:
            meta["output_tokens"] = tout
        if cached:
            meta["input_token_details"] = {"cache_read": 50}
        return types.SimpleNamespace(message=types.SimpleNamespace(usage_metadata=meta, response_metadata={}))

    # Multi-prompt LLMResult sums outer groups rather than overwriting with the last prompt.
    res_with_out = types.SimpleNamespace(
        generations=[[gen(1000, 50)], [gen(50, 5)]],
        llm_output={"token_usage": {"prompt_tokens": 1050, "completion_tokens": 55}},
    )
    assert lg._llm_usage_with_cache(res_with_out) == ((1050, 55), False)

    res_no_out = types.SimpleNamespace(generations=[[gen(1000, 50)], [gen(50, 5)]], llm_output=None)
    assert lg._llm_usage_with_cache(res_no_out) == ((1050, 55), False)

    # Single prompt with n=2 candidate choices merges without double-counting.
    res_n2 = types.SimpleNamespace(generations=[[gen(100, 20), gen(100, 20)]], llm_output=None)
    assert lg._llm_usage_with_cache(res_n2) == ((100, 20), False)

    # Missing group leaves summed side unknown, falling back to llm_output when provided.
    res_partial = types.SimpleNamespace(generations=[[gen(1000, 50)], [gen(None, None)]], llm_output=None)
    assert lg._llm_usage_with_cache(res_partial) == ((None, None), False)
    res_partial_fb = types.SimpleNamespace(
        generations=[[gen(1000, 50)], [gen(None, None)]],
        llm_output={"token_usage": {"prompt_tokens": 1200, "completion_tokens": 70}},
    )
    assert lg._llm_usage_with_cache(res_partial_fb) == ((1200, 70), False)

    # Cache-only token_usage falls back to usage for output_tokens while masking input_tokens.
    res_cache_only = types.SimpleNamespace(
        generations=[[gen(None, None, cached=True)]],
        llm_output={"token_usage": {"prompt_tokens_details": {"cached_tokens": 10}}, "usage": {"output_tokens": 12}},
    )
    assert lg._llm_usage_with_cache(res_cache_only) == ((None, 12), True)


def test_l3_l5_generate_and_retry_do_not_broadcast_cached_input() -> None:
    resolved = resolve({}, env=ON, **BASE)
    receipts = CallReceipts()
    proxy = lg._receipt_model(object(), receipts, "main", resolved)

    cached_gen = types.SimpleNamespace(
        message=types.SimpleNamespace(
            usage_metadata={"input_tokens": 100, "output_tokens": 5, "input_token_details": {"cache_read": 80}},
            response_metadata={},
        ),
    )
    plain_gen = types.SimpleNamespace(
        message=types.SimpleNamespace(
            usage_metadata={"input_tokens": 50, "output_tokens": 3},
            response_metadata={},
        ),
    )

    # 1. Multi-prompt generate: only prompt 1 is cached; prompt 2 keeps tokens_in=50.
    result = types.SimpleNamespace(
        generations=[[cached_gen], [plain_gen]],
        llm_output={"token_usage": {"prompt_tokens": 150, "prompt_tokens_details": {"cached_tokens": 80}}},
    )
    proxy._finish_call(
        resolved, {}, [(None, 5, True), (50, 3, False)], result,
        succeeded=True, is_generate=True, release=None,
    )
    assert [(r["tokens_in"], r["tokens_out"]) for r in receipts.receipts()] == [(None, 5), (50, 3)]

    # 2. Multi-prompt generate with cache flag only on combined llm_output still masks both safely.
    r2 = CallReceipts()
    p2 = lg._receipt_model(object(), r2, "main", resolved)
    res_out_only = types.SimpleNamespace(
        generations=[[plain_gen], [plain_gen]],
        llm_output={"token_usage": {"prompt_tokens_details": {"cached_tokens": 20}}},
    )
    p2._finish_call(
        resolved, {}, [(50, 3, False), (50, 3, False)], res_out_only,
        succeeded=True, is_generate=True, release=None,
    )
    assert [(r["tokens_in"], r["tokens_out"]) for r in r2.receipts()] == [(None, 3), (None, 3)]

    # 3. Multi-capture non-stream invoke (e.g. with_retry): cached final result masks only the last entry.
    r3 = CallReceipts()
    p3 = lg._receipt_model(object(), r3, "main", resolved)
    cached_msg = types.SimpleNamespace(
        usage_metadata={"input_tokens": 80, "output_tokens": 3, "input_token_details": {"cache_read": 40}},
        response_metadata={},
    )
    p3._finish_call(
        resolved, {}, [(100, 5, False), (80, 3, False)], cached_msg,
        succeeded=True, is_generate=False, release=None,
    )
    assert [(r["tokens_in"], r["tokens_out"]) for r in r3.receipts()] == [(100, 5), (None, 3)]
