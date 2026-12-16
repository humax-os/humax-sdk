"""Apply a resolved AQ override and routing helpers in a LangGraph or LangChain agent.

Resolve the override with ``provider="auto"`` so the model ID decides whose
reasoning rules apply, then build the chat model and the system message from
the result:

    from humax_overrides import resolve
    from humax_overrides.langgraph import chat_model, run_config, system_message

    resolved = resolve(payload, system_prompt=PROMPT, model_id="openai:gpt-4.1-mini",
                       allowed_models=ALLOWED, max_tokens=1024, provider="auto")
    model = chat_model(resolved).bind_tools(TOOLS)
    messages = [system_message(resolved), HumanMessage(payload["prompt"])]
    graph.invoke({"messages": messages}, config=run_config(resolved))

Model IDs follow LangChain's ``init_chat_model``: ``openai:gpt-4.1-mini``,
``azure_openai:<deployment>`` or ``bedrock_converse:eu.amazon.nova-lite-v1:0``.
A bare OpenAI name (``gpt-4.1-mini``) means OpenAI, and any other bare ID
means Bedrock.

``reasoning_effort`` goes to ``ChatOpenAI`` as ``reasoning_effort`` and to
``ChatBedrockConverse`` as ``additional_model_request_fields``. The
``max_tokens`` the call uses goes as ``max_tokens``. Temperature and top_p
are the agent's own and pass through unchanged.

For routing, :func:`cheap_first` (version 7), :func:`strong_first_stepdown`
(version 8) and :func:`route` wrap the agent's chat model and record per-call
receipts in ``receipts``.

LangChain is imported only when a function needs it, so ``aq_overrides``
keeps no required dependencies.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from typing import Any

from . import (
    MAIN_NODE,
    STRONG_FIRST_STEPDOWN,
    CallReceipts,
    NodeSettings,
    OverrideError,
    Resolved,
    RoutedAnswer,
    Routing,
    _count,
    _current_otel_context,
    provider_of,
    stepdown_allowed,
)

__all__ = [
    "MAIN_NODE",
    "chat_model",
    "chat_model_kwargs",
    "cheap_first",
    "init_chat_model_kwargs",
    "receipt_callback",
    "route",
    "run_config",
    "strong_first_stepdown",
    "system_message",
]

_PROVIDER_FOR_INIT = {"openai": "openai", "bedrock": "bedrock_converse"}


def _settings(resolved: Resolved) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("max_tokens", "temperature", "top_p"):
        if getattr(resolved, name) is not None:
            out[name] = getattr(resolved, name)
    if resolved.reasoning_effort is not None:
        if resolved.provider == "openai":
            out["reasoning_effort"] = resolved.reasoning_effort
        elif resolved.provider == "bedrock" and resolved.additional_request_fields:
            out["additional_model_request_fields"] = dict(resolved.additional_request_fields)
        else:
            raise OverrideError(f"AQ cannot apply reasoning_effort to {resolved.model_id} in LangChain. "
                                "Leave it out for this model.")
    return out


def chat_model_kwargs(resolved: Resolved) -> dict[str, Any]:
    """Keyword arguments for the provider's chat model class.

    For OpenAI and Azure OpenAI that is ``ChatOpenAI`` or ``AzureChatOpenAI``,
    for Bedrock ``ChatBedrockConverse``. ``model`` is the bare model name,
    without the ``openai:`` style prefix.
    """
    return {"model": provider_of(resolved.model_id)[1], **_settings(resolved)}


def init_chat_model_kwargs(resolved: Resolved) -> dict[str, Any]:
    """Keyword arguments for ``langchain.chat_models.init_chat_model``.

    ``model`` keeps the prefix when the ID has one. A bare ID gets
    ``model_provider`` so LangChain does not have to guess it.
    """
    out: dict[str, Any] = {"model": resolved.model_id, **_settings(resolved)}
    prefixed = provider_of(resolved.model_id)[1] != resolved.model_id
    if not prefixed and resolved.provider in _PROVIDER_FOR_INIT:
        out["model_provider"] = _PROVIDER_FOR_INIT[resolved.provider]
    return out


_CACHE_INPUT_KEYS = (
    "cacheReadInputTokens",
    "cacheWriteInputTokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
_CACHE_DETAIL_KEYS = (
    ("input_token_details", ("cache_read", "cache_creation")),
    ("prompt_tokens_details", ("cached_tokens", "cache_write_tokens")),
    ("input_tokens_details", ("cached_tokens", "cache_write_tokens")),
)


def _has_cached_input(usage: Mapping[str, Any]) -> bool:
    """Whether ``usage`` reports any cache read/write tokens or a malformed cache count."""
    for key in _CACHE_INPUT_KEYS:
        raw = usage.get(key)
        if raw is None:
            continue
        count = _count(raw)
        if count is None or count > 0:
            return True
    for container_key, detail_keys in _CACHE_DETAIL_KEYS:
        details = usage.get(container_key)
        if details is None:
            continue
        if not isinstance(details, Mapping):
            return True
        for key in detail_keys:
            raw = details.get(key)
            if raw is None:
                continue
            count = _count(raw)
            if count is None or count > 0:
                return True
    return False


def _usage_from_dict(usage: Any) -> tuple[Any, Any] | None:
    if not isinstance(usage, Mapping):
        return None
    cached = _has_cached_input(usage)
    tin = None if cached else usage.get("input_tokens", usage.get("prompt_tokens", usage.get("inputTokens")))
    tout = usage.get("output_tokens", usage.get("completion_tokens", usage.get("outputTokens")))
    if tin is None and tout is None and not cached:
        return None
    return tin, tout


def _message_has_cached_input(message: Any) -> bool:
    if isinstance(message, Mapping) and "raw" in message:
        return _message_has_cached_input(message["raw"])
    direct = getattr(message, "usage_metadata", None)
    if isinstance(direct, Mapping) and _has_cached_input(direct):
        return True
    meta = getattr(message, "response_metadata", None)
    if isinstance(meta, Mapping):
        for key in ("token_usage", "usage"):
            usage = meta.get(key)
            if isinstance(usage, Mapping) and _has_cached_input(usage):
                return True
    return False


def _message_usage(message: Any) -> tuple[Any, Any] | None:
    """Extract ``(tokens_in, tokens_out)`` from a LangChain message, chunk or raw-wrapped output."""
    if isinstance(message, Mapping) and "raw" in message:
        return _message_usage(message["raw"])
    direct = _usage_from_dict(getattr(message, "usage_metadata", None))
    if direct is not None:
        return (None, direct[1]) if _message_has_cached_input(message) else direct
    meta = getattr(message, "response_metadata", None)
    if isinstance(meta, Mapping):
        return _usage_from_dict(meta.get("token_usage") or meta.get("usage"))
    return None


def _llm_usage(response: Any) -> tuple[Any, Any]:
    """Input and output tokens of a LangChain ``LLMResult``, from the message usage or the provider's own."""
    output = getattr(response, "llm_output", None) or {}
    out_usage = (output.get("token_usage") or output.get("usage")) if isinstance(output, Mapping) else None
    out_cached = isinstance(out_usage, Mapping) and _has_cached_input(out_usage)
    for generations in getattr(response, "generations", None) or []:
        for generation in generations:
            found = _message_usage(getattr(generation, "message", None))
            if found is not None:
                return (None, found[1]) if out_cached else found
    return _usage_from_dict(out_usage) or (None, None)


def receipt_callback(receipts: CallReceipts, node: str, settings: Resolved | NodeSettings, **extra: Any) -> Any:
    """A LangChain callback that adds a receipt for ``node`` to ``receipts`` after each model call.

    ``settings`` are what the model was built with. ``extra`` goes into each
    receipt. Each receipt also gets its own ``aq.model_call`` span when
    OpenTelemetry is installed.
    """
    from langchain_core.callbacks import BaseCallbackHandler

    class ReceiptCallback(BaseCallbackHandler):
        def on_llm_end(self, response: Any, **kwargs: Any) -> None:
            tokens_in, tokens_out = _llm_usage(response)
            receipts.record_settings(settings, node, tokens_in=tokens_in, tokens_out=tokens_out, **extra)

    return ReceiptCallback()


def chat_model(resolved: Resolved, *, node: str | None = None, receipts: CallReceipts | None = None,
               **extra: Any) -> Any:
    """Build the chat model the call uses. ``extra`` goes to the model class, for example ``timeout``.

    ``node`` builds the model of that declared node instead of the agent's
    own (contract version 6). With ``receipts`` every call of the model adds
    a receipt, named after ``node`` or ``MAIN_NODE``.

    Needs ``langchain-openai`` for OpenAI and Azure OpenAI models and
    ``langchain-aws`` for Bedrock models.
    """
    settings: Resolved | NodeSettings = resolved.node(node) if node is not None else resolved
    if receipts is not None:
        callback = receipt_callback(receipts, node or MAIN_NODE, settings)
        extra = {**extra, "callbacks": [*(extra.get("callbacks") or []), callback]}
    return _build(settings, extra)


def _build(resolved: Resolved | NodeSettings, extra: dict[str, Any]) -> Any:
    prefix = resolved.model_id.split(":", 1)[0].split("/", 1)[0]
    kwargs = {**chat_model_kwargs(resolved), **extra}
    if prefix == "azure_openai":
        from langchain_openai import AzureChatOpenAI
        kwargs["azure_deployment"] = kwargs.pop("model")
        return AzureChatOpenAI(**kwargs)
    if resolved.provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(**kwargs)
    if resolved.provider == "bedrock":
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(**kwargs)
    raise OverrideError(f"aq_overrides.langgraph.chat_model cannot build {resolved.model_id}. "
                        "Build the model yourself from chat_model_kwargs(resolved).")


def system_message(resolved: Resolved) -> Any:
    """The ``SystemMessage`` with the prompt this call uses."""
    from langchain_core.messages import SystemMessage
    return SystemMessage(content=resolved.system_prompt)


def run_config(resolved: Resolved, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A LangGraph run config with the ``humax.override.*`` values in its metadata.

    The metadata shows on the LangGraph spans in AQ, next to the span
    attributes from ``record_span_attributes``. Pass your own ``config`` to
    keep its other keys, such as ``configurable`` or ``recursion_limit``.
    """
    out = dict(config or {})
    out["metadata"] = {**dict(out.get("metadata") or {}), **resolved.span_attributes()}
    return out


def _receipt_tokens(receipt: Mapping[str, Any]) -> int | None:
    """Total tokens of ``receipt``, or None when either count is missing or not a non-bool whole number."""
    tokens_in, tokens_out = receipt.get("tokens_in"), receipt.get("tokens_out")
    if (isinstance(tokens_in, int) and not isinstance(tokens_in, bool) and tokens_in >= 0
            and isinstance(tokens_out, int) and not isinstance(tokens_out, bool) and tokens_out >= 0):
        return tokens_in + tokens_out
    return None


def _merge_usage(current: tuple[Any, Any], update: tuple[Any, Any] | None) -> tuple[Any, Any]:
    if update is None:
        return current
    return (
        update[0] if update[0] is not None else current[0],
        update[1] if update[1] is not None else current[1],
    )


def _langchain_runnable_base() -> type[Any]:
    try:
        from langchain_core.runnables import Runnable
    except ImportError:
        return object
    return Runnable


def _append_callback(existing: Any, handler: Any) -> Any:
    if hasattr(existing, "copy") and hasattr(existing, "add_handler"):
        copied = existing.copy()
        copied.add_handler(handler, True)
        return copied
    return [*(existing or ()), handler]


def _with_capture_callback(
    inner: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any], list[tuple[Any, Any]] | None]:
    """Attach a per-call callback for LangChain ``Runnable`` targets so wrapped outputs preserve token counts."""
    try:
        from langchain_core.callbacks import BaseCallbackHandler
        from langchain_core.runnables import Runnable
    except ImportError:
        return args, kwargs, None
    if not isinstance(inner, Runnable):
        return args, kwargs, None

    captured: list[tuple[Any, Any]] = []

    class _UsageCapture(BaseCallbackHandler):
        def on_llm_end(self, response: Any, **cb_kwargs: Any) -> None:
            captured.append(_llm_usage(response))

    try:
        from langchain_core.runnables.config import ensure_config
    except ImportError:
        ensure_config = None  # type: ignore[assignment]

    handler = _UsageCapture()
    raw_cfg = kwargs["config"] if "config" in kwargs else (args[1] if len(args) >= 2 else None)
    if ensure_config is not None:
        config = dict(ensure_config(raw_cfg if isinstance(raw_cfg, Mapping) else None))
    else:
        config = dict(raw_cfg) if isinstance(raw_cfg, Mapping) else {}
    config["callbacks"] = _append_callback(config.get("callbacks"), handler)
    if "config" not in kwargs and len(args) >= 2:
        return (args[0], config, *args[2:]), kwargs, captured
    return args, {**kwargs, "config": config}, captured


class _StreamState:
    """Shared lifecycle and single-shot receipt recording for sync and async LangChain streams."""

    def __init__(self, start_fn: Callable[[_StreamState], Any]) -> None:
        self._start_fn = start_fn
        self._stream: Any = None
        self._finish_fn: Callable[..., None] | None = None
        self._usage: tuple[Any, Any] = (None, None)
        self._cached_input = False
        self._started = False
        self._yielded = False
        self._completed = False
        self._recorded = False

    def start(self, *, is_async: bool) -> Any:
        if not self._started:
            self._started = True
            raw = self._start_fn(self)
            self._stream = raw.__aiter__() if is_async else iter(raw)
        return self._stream

    def observe(self, chunk: Any) -> Any:
        self._yielded = True
        if _message_has_cached_input(chunk):
            self._cached_input = True
        self._usage = _merge_usage(self._usage, _message_usage(chunk))
        return chunk

    def complete(self) -> None:
        self._completed = True
        self._stream = None
        self.record_once()

    def close_sync(self) -> None:
        stream, self._stream = self._stream, None
        close = getattr(stream, "close", None)
        if callable(close):
            close()

    async def aclose(self) -> None:
        stream, self._stream = self._stream, None
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()

    def record_once(self, *, defer: bool = False, close_sync: bool = False) -> None:
        if self._recorded:
            return
        self._recorded = True
        finish_fn, self._finish_fn = self._finish_fn, None
        if finish_fn is not None:
            usage = (None, self._usage[1]) if self._cached_input else self._usage
            finish_fn(self._completed or self._yielded, usage, defer=defer, close_sync=close_sync)


class _SyncStream:
    """Sync stream proxy that records receipts on completion, exception after yield, or early close."""

    def __init__(self, state: _StreamState) -> None:
        self._state = state

    def __iter__(self) -> _SyncStream:
        return self

    def __next__(self) -> Any:
        try:
            stream = self._state.start(is_async=False)
            if stream is None:
                raise StopIteration
            chunk = next(stream)
        except StopIteration:
            self._state.complete()
            raise
        except BaseException:
            try:
                self._state.close_sync()
            finally:
                self._state.record_once()
            raise
        return self._state.observe(chunk)

    def close(self) -> None:
        try:
            self._state.close_sync()
        finally:
            self._state.record_once()

    def __enter__(self) -> _SyncStream:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._state.record_once(defer=True, close_sync=self._state._stream is not None)
        except Exception:
            pass


class _AsyncStream:
    """Async stream proxy that records receipts on completion, exception after yield, or early close."""

    def __init__(self, state: _StreamState) -> None:
        self._state = state

    def __aiter__(self) -> _AsyncStream:
        return self

    async def __anext__(self) -> Any:
        try:
            stream = self._state.start(is_async=True)
            if stream is None:
                raise StopAsyncIteration
            chunk = await stream.__anext__()
        except StopAsyncIteration:
            self._state.complete()
            raise
        except BaseException:
            try:
                await self._state.aclose()
            finally:
                self._state.record_once()
            raise
        return self._state.observe(chunk)

    async def aclose(self) -> None:
        try:
            await self._state.aclose()
        finally:
            self._state.record_once()

    async def __aenter__(self) -> _AsyncStream:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    def __del__(self) -> None:
        try:
            self._state.record_once(defer=True)
        except Exception:
            pass


def _apply_transforms(model: Any, transforms: tuple[tuple[str, tuple[Any, ...], dict[str, Any]], ...]) -> Any:
    for method, args, kwargs in transforms:
        model = getattr(model, method)(*args, **kwargs)
    return model


def _proxy_base() -> type[Any]:
    """Build the shared LangChain chat-model proxy base that records a receipt after each call."""
    runnable_base = _langchain_runnable_base()

    class _ReceiptProxy(runnable_base):  # type: ignore[valid-type,misc]
        def _target(self) -> tuple[Any, Resolved | NodeSettings, Mapping[str, Any]]:
            raise NotImplementedError

        def _active(self) -> Any:
            return self._target()[0]

        def _derive(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            raise NotImplementedError

        def _record_call(self, settings: Resolved | NodeSettings, *, tokens_in: int | None,
                         tokens_out: int | None, extra: Mapping[str, Any], context: Any = None) -> None:
            self._receipts._record_settings(settings, self._node, tokens_in=tokens_in,
                                            tokens_out=tokens_out, extra=extra, context=context)

        def _record_after_call(self, settings: Resolved | NodeSettings, extra: Mapping[str, Any],
                               captured: list[tuple[Any, Any]] | None,
                               fallback: tuple[Any, Any], *, context: Any = None) -> None:
            if captured:
                for tin, tout in captured:
                    self._record_call(settings, tokens_in=tin, tokens_out=tout, extra=extra, context=context)
                return
            self._record_call(settings, tokens_in=fallback[0], tokens_out=fallback[1], extra=extra, context=context)

        def bind_tools(self, *args: Any, **kwargs: Any) -> Any:
            return self._derive("bind_tools", args, kwargs)

        def with_structured_output(self, *args: Any, **kwargs: Any) -> Any:
            return self._derive("with_structured_output", args, kwargs)

        def __getattr__(self, name: str) -> Any:
            if name.startswith("_"):
                raise AttributeError(name)
            return getattr(self._active(), name)

        def _stream_state(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _StreamState:
            def start(state: _StreamState) -> Any:
                inner, settings, receipt_extra = self._target()
                otel_context = _current_otel_context()
                call_args, call_kwargs, captured = _with_capture_callback(inner, args, kwargs)

                def finish(ran: bool, usage: tuple[Any, Any], *, defer: bool = False, close_sync: bool = False) -> None:
                    def commit() -> None:
                        try:
                            if close_sync:
                                state.close_sync()
                        finally:
                            if ran or captured:
                                self._record_after_call(settings, receipt_extra, captured, usage, context=otel_context)

                    if defer:
                        if ran or captured or close_sync:
                            self._receipts._defer(commit)
                    else:
                        commit()

                state._finish_fn = finish
                return getattr(inner, method)(*call_args, **call_kwargs)

            return _StreamState(start)

        def invoke(self, *args: Any, **kwargs: Any) -> Any:
            inner, settings, receipt_extra = self._target()
            call_args, call_kwargs, captured = _with_capture_callback(inner, args, kwargs)
            result = None
            succeeded = False
            try:
                result = inner.invoke(*call_args, **call_kwargs)
                succeeded = True
                return result
            finally:
                if succeeded or captured:
                    fallback = (_message_usage(result) if succeeded else None) or (None, None)
                    self._record_after_call(settings, receipt_extra, captured, fallback)

        async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
            inner, settings, receipt_extra = self._target()
            call_args, call_kwargs, captured = _with_capture_callback(inner, args, kwargs)
            result = None
            succeeded = False
            try:
                result = await inner.ainvoke(*call_args, **call_kwargs)
                succeeded = True
                return result
            finally:
                if succeeded or captured:
                    fallback = (_message_usage(result) if succeeded else None) or (None, None)
                    self._record_after_call(settings, receipt_extra, captured, fallback)

        def stream(self, *args: Any, **kwargs: Any) -> Any:
            return _SyncStream(self._stream_state("stream", args, kwargs))

        def astream(self, *args: Any, **kwargs: Any) -> Any:
            return _AsyncStream(self._stream_state("astream", args, kwargs))

    return _ReceiptProxy


def _make_model(settings: Resolved | NodeSettings, model_factory: Callable[..., Any] | None,
                extra: dict[str, Any]) -> Any:
    if model_factory is not None:
        return model_factory(settings, **extra)
    return _build(settings, extra)


def _receipt_model(model: Any, receipts: CallReceipts, node: str, settings: Resolved | NodeSettings,
                   **extra: Any) -> Any:
    """Wrap a chat model so every sync/async call records a receipt in ``receipts``."""
    proxy_base = _proxy_base()

    class ReceiptModel(proxy_base):  # type: ignore[valid-type,misc]
        def __init__(self, inner_model: Any,
                     transforms: tuple[tuple[str, tuple[Any, ...], dict[str, Any]], ...] = ()) -> None:
            self._inner = inner_model
            self._receipts = receipts
            self._node = node
            self._transforms = transforms
            self._derived: Any = None
            self._lock = threading.Lock()

        def __repr__(self) -> str:
            return f"ReceiptModel(node={self._node!r}, model_id={settings.model_id!r})"

        def _derive(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            return ReceiptModel(self._inner, (*self._transforms, (method, args, kwargs)))

        def _target(self) -> tuple[Any, Resolved | NodeSettings, dict[str, Any]]:
            if not self._transforms:
                return self._inner, settings, extra
            with self._lock:
                if self._derived is None:
                    self._derived = _apply_transforms(self._inner, self._transforms)
                return self._derived, settings, extra

    return ReceiptModel(model)


class _StepdownState:
    """Shared mutable routing state across a ``StepdownModel`` and its derived wrappers."""

    def __init__(self, resolved: Resolved, receipts: CallReceipts, routing: Routing,
                 model_factory: Callable[..., Any] | None, extra: dict[str, Any]) -> None:
        self.receipts = receipts
        self.routing = routing
        self.strong_settings = resolved.routed_settings(routing.strong_model_id)
        self.cheap_settings = resolved.routed_settings(routing.cheap_model_id)
        self.model_factory = model_factory
        self.extra = extra
        self.lock = threading.RLock()
        self.models: dict[bool, Any] = {}
        self.stepdown_turn: int | None = None

    def model_for(self, strong: bool) -> Any:
        model = self.models.get(strong)
        if model is None:
            settings = self.strong_settings if strong else self.cheap_settings
            model = _make_model(settings, self.model_factory, self.extra)
            self.models[strong] = model
        return model

    def set_turn(self, receipt: dict[str, Any]) -> None:
        if self.stepdown_turn is None:
            self.stepdown_turn = receipt["index"]
        receipt["stepdown_turn"] = self.stepdown_turn


def _stepdown_model(resolved: Resolved, receipts: CallReceipts, routing: Routing,
                    model_factory: Callable[..., Any] | None, extra: dict[str, Any]) -> Any:
    """A LangChain chat-model proxy that starts strong and steps down per :func:`stepdown_allowed`."""
    proxy_base = _proxy_base()
    state = _StepdownState(resolved, receipts, routing, model_factory, extra)

    class StepdownModel(proxy_base):  # type: ignore[valid-type,misc]
        def __init__(self, transforms: tuple[tuple[str, tuple[Any, ...], dict[str, Any]], ...] = ()) -> None:
            self._state = state
            self._receipts = receipts
            self._node = MAIN_NODE
            # Always acquire StepdownModel._lock before CallReceipts._lock so concurrent receipts never deadlock.
            self._lock = state.lock
            self._transforms = transforms
            self._derived: dict[bool, Any] = {}

        def __repr__(self) -> str:
            return (f"StepdownModel(strong={routing.strong_model_id!r}, "
                    f"cheap={routing.cheap_model_id!r}, stepdown_turn={self.stepdown_turn!r})")

        @property
        def stepdown_turn(self) -> int | None:
            self._receipts._drain()
            with self._lock:
                return self._state.stepdown_turn

        def _set_turn(self, receipt: dict[str, Any]) -> None:
            self._state.set_turn(receipt)

        def _derive(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            return StepdownModel((*self._transforms, (method, args, kwargs)))

        def _model_for(self, strong: bool) -> Any:
            if not self._transforms:
                return self._state.model_for(strong)
            derived = self._derived.get(strong)
            if derived is None:
                derived = _apply_transforms(self._state.model_for(strong), self._transforms)
                self._derived[strong] = derived
            return derived

        def _record_call(self, settings: Resolved | NodeSettings, *, tokens_in: int | None,
                         tokens_out: int | None, extra: Mapping[str, Any], context: Any = None) -> None:
            if extra.get("routing_step") == "cheap_stepdown":
                self._receipts._drain()
                with self._lock:
                    self._receipts._record_settings(
                        settings, self._node, tokens_in=tokens_in, tokens_out=tokens_out,
                        on_index=self._set_turn, extra=extra, context=context, drain=False,
                    )
                return
            self._receipts._record_settings(
                settings, self._node, tokens_in=tokens_in, tokens_out=tokens_out, extra=extra, context=context,
            )

        def _target(self) -> tuple[Any, Resolved | NodeSettings, dict[str, Any]]:
            while True:
                self._receipts._drain()
                with self._lock:
                    if self._state.stepdown_turn is not None:
                        return (
                            self._model_for(False),
                            state.cheap_settings,
                            {"routing_mode": routing.mode, "routing_step": "cheap_stepdown"},
                        )
                    existing, has_pending = self._receipts._snapshot()
                    if has_pending and not self._receipts._is_draining():
                        continue
                    index = len(existing)
                    prev_tokens = 0 if index == 0 else _receipt_tokens(existing[-1])
                    decision = stepdown_allowed(index, prev_tokens, routing)
                    if decision.allowed:
                        return (
                            self._model_for(False),
                            state.cheap_settings,
                            {"routing_mode": routing.mode, "routing_step": decision.routing_step},
                        )
                    return (
                        self._model_for(True),
                        state.strong_settings,
                        {"routing_mode": routing.mode, "routing_step": decision.routing_step,
                         "stepdown_reason": decision.reason},
                    )

    return StepdownModel()


def _require_routing(resolved: Resolved) -> Routing:
    if resolved.routing is None:
        raise OverrideError("This call has no routing. Pass routing to resolve, or send aq_overrides.routing.")
    return resolved.routing


def _score(check: Callable[[Any], Any], result: Any) -> float | None:
    """The accept check's score of ``result``, or None when the check fails or gives no score from 0 to 1."""
    try:
        value = check(result)
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) if 0 <= value <= 1 else None


def _invoke_graph(graph: Any, prompt: Any) -> Any:
    """Run a compiled LangGraph graph (``.invoke``) or a plain callable with ``prompt``."""
    if callable(getattr(graph, "invoke", None)):
        return graph.invoke(prompt)
    if callable(graph):
        return graph(prompt)
    raise TypeError("build_graph must return a callable or an object with an invoke method.")


def cheap_first(resolved: Resolved, receipts: CallReceipts, build_graph: Callable[[Any], Any], prompt: Any,
                accept_checks: Mapping[str, Callable[[Any], Any]], *, model_factory: Callable[..., Any] | None = None,
                **extra: Any) -> tuple[Any, RoutedAnswer]:
    """Answer with the cheap model, and with the strong model when the accept check fails (contract version 7).

    ``build_graph`` receives a LangChain chat model proxy and returns either a
    compiled graph with ``.invoke(prompt)`` or a callable taking ``prompt``.
    ``model_factory``, when given, is called as ``model_factory(settings,
    **extra)`` instead of building ``ChatOpenAI``, ``AzureChatOpenAI`` or
    ``ChatBedrockConverse`` automatically.

    Every model call gets a receipt with ``routing_step`` ``cheap`` or
    ``strong``, and ``escalated`` true on the strong step. Pass the returned
    ``RoutedAnswer`` to ``respond(..., routed=...)``.
    """
    routing = _require_routing(resolved)
    if routing.mode == STRONG_FIRST_STEPDOWN:
        raise OverrideError("This call asks for strong_first_stepdown routing, and cheap_first runs only cheap_first.")
    check = accept_checks.get(routing.accept_kind)  # type: ignore[arg-type]
    if check is None:
        raise OverrideError(f"The agent has no accept check named {routing.accept_kind}.")
    cheap = resolved.routed_settings(routing.cheap_model_id)
    cheap_model = _receipt_model(_make_model(cheap, model_factory, extra), receipts, MAIN_NODE, cheap,
                                 routing_step="cheap", escalated=False)
    result = _invoke_graph(build_graph(cheap_model), prompt)
    score = _score(check, result)
    if score is not None and score >= routing.threshold:  # type: ignore[operator]
        return result, RoutedAnswer(False, score, routing.cheap_model_id, routing.mode)
    strong = resolved.routed_settings(routing.strong_model_id)
    strong_model = _receipt_model(_make_model(strong, model_factory, extra), receipts, MAIN_NODE, strong,
                                  routing_step="strong", escalated=True)
    result = _invoke_graph(build_graph(strong_model), prompt)
    return result, RoutedAnswer(True, score, routing.strong_model_id, routing.mode)


def strong_first_stepdown(resolved: Resolved, receipts: CallReceipts, build_graph: Callable[[Any], Any], prompt: Any,
                          *, model_factory: Callable[..., Any] | None = None,
                          **extra: Any) -> tuple[Any, RoutedAnswer]:
    """Start on the strong model and step down to the cheap model when :func:`stepdown_allowed` allows (v8).

    ``build_graph`` receives a ``StepdownModel`` proxy wrapping strong and
    cheap chat models across ``invoke``, ``ainvoke``, ``stream``, ``astream``,
    ``bind_tools`` and ``with_structured_output``. Before each model call it
    evaluates :func:`stepdown_allowed` from the 0-based ``aq.calls`` index and
    previous call tokens, keeping later calls of the request on the cheap model
    once stepped down. Pass the returned ``RoutedAnswer`` to
    ``respond(..., routed=...)``.
    """
    routing = _require_routing(resolved)
    if routing.mode != STRONG_FIRST_STEPDOWN:
        raise OverrideError(
            "This call asks for cheap_first routing, and strong_first_stepdown runs only strong_first_stepdown."
        )
    model = _stepdown_model(resolved, receipts, routing, model_factory, extra)
    result = _invoke_graph(build_graph(model), prompt)
    calls = receipts.receipts()
    answered_by = calls[-1]["model_id"] if calls else routing.strong_model_id
    return result, RoutedAnswer(False, None, answered_by, routing.mode, pin_strong=routing.pin_strong,
                                stepdown_turn=model.stepdown_turn)


def route(resolved: Resolved, receipts: CallReceipts, build_graph: Callable[[Any], Any], prompt: Any,
          accept_checks: Mapping[str, Callable[[Any], Any]] | None = None, *,
          model_factory: Callable[..., Any] | None = None, **extra: Any) -> tuple[Any, RoutedAnswer]:
    """Run either :func:`cheap_first` or :func:`strong_first_stepdown` according to ``resolved.routing``."""
    routing = _require_routing(resolved)
    if routing.mode == STRONG_FIRST_STEPDOWN:
        return strong_first_stepdown(resolved, receipts, build_graph, prompt, model_factory=model_factory, **extra)
    return cheap_first(resolved, receipts, build_graph, prompt, accept_checks or {},
                       model_factory=model_factory, **extra)
