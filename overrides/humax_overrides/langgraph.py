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

import copy
import inspect
import logging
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
_LOG = logging.getLogger("humax_overrides.langgraph")


def _settings(resolved: Resolved) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("max_tokens", "temperature", "top_p"):
        if getattr(resolved, name) is not None:
            out[name] = getattr(resolved, name)
    if resolved.reasoning_effort is not None:
        if resolved.provider == "openai":
            out["reasoning_effort"] = resolved.reasoning_effort
        elif resolved.provider == "bedrock" and resolved.additional_request_fields:
            out["additional_model_request_fields"] = copy.deepcopy(dict(resolved.additional_request_fields))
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


def _mapping_has_cached_input(meta: Any) -> bool:
    if not isinstance(meta, Mapping):
        return False
    return any(isinstance(meta.get(key), Mapping) and _has_cached_input(meta[key]) for key in ("token_usage", "usage"))


def _message_has_cached_input(message: Any) -> bool:
    if isinstance(message, Mapping) and "raw" in message:
        return _message_has_cached_input(message["raw"])
    direct = getattr(message, "usage_metadata", None)
    if isinstance(direct, Mapping) and _has_cached_input(direct):
        return True
    return _mapping_has_cached_input(getattr(message, "response_metadata", None))


def _mapping_usage(meta: Any) -> tuple[Any, Any] | None:
    if not isinstance(meta, Mapping):
        return None
    found = _usage_from_dict(meta.get("token_usage"))
    if found is None or found == (None, None):
        found = _usage_from_dict(meta.get("usage")) or found
    return (None, found[1]) if found is not None and _mapping_has_cached_input(meta) else found


def _message_usage(message: Any) -> tuple[Any, Any] | None:
    """Extract ``(tokens_in, tokens_out)`` from a LangChain message, chunk or raw-wrapped output."""
    if isinstance(message, Mapping) and "raw" in message:
        return _message_usage(message["raw"])
    direct = _usage_from_dict(getattr(message, "usage_metadata", None))
    if direct is not None:
        return (None, direct[1]) if _message_has_cached_input(message) else direct
    return _mapping_usage(getattr(message, "response_metadata", None))


def _llm_usage_with_cache(response: Any) -> tuple[tuple[Any, Any], bool]:
    """Extract ``((tokens_in, tokens_out), cached_input)`` across an ``LLMResult``."""
    output = getattr(response, "llm_output", None)
    cached = _mapping_has_cached_input(output)
    group_usages: list[tuple[Any, Any] | None] = []
    for generations in getattr(response, "generations", None) or []:
        if not generations:
            continue
        group_merged: tuple[Any, Any] | None = None
        for generation in generations:
            message = getattr(generation, "message", None)
            cached = cached or _message_has_cached_input(message)
            found = _message_usage(message)
            if found is not None:
                group_merged = found if group_merged is None else _merge_usage(group_merged, found)
        group_usages.append(group_merged)
    merged: tuple[Any, Any] | None = None
    if len(group_usages) == 1:
        merged = group_usages[0]
    elif len(group_usages) > 1 and any(g is not None for g in group_usages):
        ins = [_count(g[0]) if g is not None else None for g in group_usages]
        outs = [_count(g[1]) if g is not None else None for g in group_usages]
        merged = (
            sum(ins) if all(v is not None for v in ins) else None,  # type: ignore[arg-type]
            sum(outs) if all(v is not None for v in outs) else None,  # type: ignore[arg-type]
        )
    mapped = _mapping_usage(output)
    if mapped is not None:
        if merged is None:
            merged = mapped
        elif merged[0] is None or merged[1] is None:
            merged = (
                merged[0] if merged[0] is not None else mapped[0],
                merged[1] if merged[1] is not None else mapped[1],
            )
    if merged is None:
        return (None, None), cached
    return ((None, merged[1]) if cached else merged), cached


def _llm_usage(response: Any) -> tuple[Any, Any]:
    """Input and output tokens of a LangChain ``LLMResult``, from the message usage or the provider's own."""
    return _llm_usage_with_cache(response)[0]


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
        extra = {**extra, "callbacks": _append_callback(extra.get("callbacks"), callback)}
    return _build(settings, extra)


def _build(resolved: Resolved | NodeSettings, extra: dict[str, Any]) -> Any:
    prefix = resolved.model_id.split(":", 1)[0].split("/", 1)[0]
    base = chat_model_kwargs(resolved)
    reserved = base.keys() | ({"azure_deployment"} if prefix == "azure_openai" else frozenset())
    for key in sorted(reserved & extra.keys()):
        raise TypeError(f"chat_model() got multiple values for keyword argument {key!r}")
    kwargs = {**base, **extra}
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


def _merge_token(current: Any, update: Any) -> Any:
    if update is None:
        return current
    cur_count, new_count = _count(current), _count(update)
    if cur_count is not None and cur_count > 0 and new_count == 0:
        return current
    return update


def _merge_usage(current: tuple[Any, Any], update: tuple[Any, Any] | None) -> tuple[Any, Any]:
    if update is None:
        return current
    return _merge_token(current[0], update[0]), _merge_token(current[1], update[1])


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


def _record_settings_safe(receipts: CallReceipts, *args: Any, **kwargs: Any) -> None:
    try:
        receipts._record_settings(*args, **kwargs)
    except Exception:
        _LOG.warning("humax_overrides could not record call receipt", exc_info=True)


def _with_capture_callback(
    inner: Any, args: tuple[Any, ...], kwargs: dict[str, Any], *, as_callbacks: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any], list[tuple[Any, Any, bool]] | None]:
    """Attach a per-call callback for LangChain ``Runnable`` targets so wrapped outputs preserve token counts."""
    runnable_base = _langchain_runnable_base()
    if runnable_base is object or not isinstance(inner, runnable_base):
        return args, kwargs, None
    try:
        from langchain_core.callbacks import BaseCallbackHandler
    except ImportError:
        return args, kwargs, None

    captured: list[tuple[Any, Any, bool]] = []

    class _UsageCapture(BaseCallbackHandler):
        def on_llm_end(self, response: Any, **cb_kwargs: Any) -> None:
            (tin, tout), cached = _llm_usage_with_cache(response)
            captured.append((tin, tout, cached))

    handler = _UsageCapture()
    if as_callbacks:
        if "callbacks" in kwargs:
            return args, {**kwargs, "callbacks": _append_callback(kwargs["callbacks"], handler)}, captured
        if len(args) >= 3:
            return (*args[:2], _append_callback(args[2], handler), *args[3:]), kwargs, captured
        return args, {**kwargs, "callbacks": _append_callback(None, handler)}, captured

    try:
        from langchain_core.runnables.config import ensure_config
    except ImportError:
        ensure_config = None  # type: ignore[assignment]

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
        self._closed = False
        self._yielded = False
        self._completed = False
        self._recorded = False

    def start(self, *, is_async: bool) -> Any:
        if self._closed:
            return None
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
        if not self._closed:
            self._completed = True
        self._stream = None
        self.record_once()

    def close_sync(self) -> None:
        self._closed = True
        stream, self._stream = self._stream, None
        close = getattr(stream, "close", None)
        if callable(close):
            close()

    async def aclose(self) -> None:
        self._closed = True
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
            usage = ((None, self._usage[1]) if self._cached_input else self._usage) if self._completed else (None, None)
            try:
                finish_fn(self._completed or self._yielded, usage,
                          cached_input=self._cached_input, defer=defer, close_sync=close_sync)
            except Exception:
                _LOG.warning("humax_overrides could not record call receipt", exc_info=True)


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
            except Exception:
                _LOG.warning("humax_overrides could not close stream after error", exc_info=True)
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
        try:
            self.close()
        except Exception:
            if not exc[0]:
                raise
            _LOG.warning("humax_overrides could not close stream on exit", exc_info=True)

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
            except Exception:
                _LOG.warning("humax_overrides could not close stream after error", exc_info=True)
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
        try:
            await self.aclose()
        except Exception:
            if not exc[0]:
                raise
            _LOG.warning("humax_overrides could not close stream on exit", exc_info=True)

    def __del__(self) -> None:
        try:
            self._state.record_once(defer=True)
        except Exception:
            pass


def _apply_transforms(model: Any, transforms: tuple[tuple[str, tuple[Any, ...], dict[str, Any]], ...]) -> Any:
    for method, args, kwargs in transforms:
        model = getattr(model, method)(*args, **kwargs)
    return model


_DERIVE_FALLBACKS = frozenset({
    "bind_functions", "configurable_fields", "configurable_alternatives",
    "bind", "with_retry", "with_config", "with_fallbacks",
    "with_listeners", "with_alisteners", "with_types",
    "map", "pipe", "assign", "pick", "as_tool",
})
_SYNC_GENERATE = frozenset({"generate", "generate_prompt"})
_ASYNC_GENERATE = frozenset({"agenerate", "agenerate_prompt"})
_BATCH_FALLBACKS = frozenset({"batch", "abatch", "batch_as_completed", "abatch_as_completed"})


def _batch_pairs(inputs: Any, config: Any) -> list[tuple[Any, Any]]:
    items = list(inputs)
    if isinstance(config, list):
        if len(config) != len(items):
            raise ValueError("config list must match inputs length.")
        return list(zip(items, config))
    return [(item, config) for item in items]


def _proxy_base() -> type[Any]:
    """Build the shared LangChain chat-model proxy base that records a receipt after each call."""
    runnable_base = _langchain_runnable_base()

    class _ReceiptProxy(runnable_base):  # type: ignore[valid-type,misc]
        def _target(self) -> tuple[Any, Resolved | NodeSettings, Mapping[str, Any]]:
            raise NotImplementedError

        def _acquire_target(self) -> tuple[Any, Resolved | NodeSettings, Mapping[str, Any], Callable[[], None] | None]:
            return (*self._target(), None)

        def _active(self) -> Any:
            return self._target()[0]

        def _derive(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            raise NotImplementedError

        def _record_call(self, settings: Resolved | NodeSettings, *, tokens_in: int | None,
                         tokens_out: int | None, extra: Mapping[str, Any], context: Any = None) -> None:
            _record_settings_safe(self._receipts, settings, self._node, tokens_in=tokens_in,
                                  tokens_out=tokens_out, extra=extra, context=context)

        def _record_after_call(self, settings: Resolved | NodeSettings, extra: Mapping[str, Any],
                               captured: list[tuple[Any, Any, bool]] | None,
                               fallback: tuple[Any, Any], *, cached_input: bool = False,
                               cached_flags: list[bool] | None = None,
                               context: Any = None) -> None:
            if captured:
                if len(captured) == 1 and captured[0][0] is None and captured[0][1] is None:
                    entry_cached = cached_flags[0] if cached_flags is not None else cached_input
                    tin = None if (captured[0][2] or entry_cached) else fallback[0]
                    self._record_call(settings, tokens_in=tin, tokens_out=fallback[1], extra=extra, context=context)
                    return
                for idx, (tin, tout, cap_cached) in enumerate(captured):
                    entry_cached = cached_flags[idx] if cached_flags is not None else cached_input
                    self._record_call(settings, tokens_in=None if (cap_cached or entry_cached) else tin,
                                      tokens_out=tout, extra=extra, context=context)
                return
            self._record_call(settings, tokens_in=None if cached_input else fallback[0],
                              tokens_out=fallback[1], extra=extra, context=context)

        def bind_tools(self, *args: Any, **kwargs: Any) -> Any:
            return self._derive("bind_tools", args, kwargs)

        def with_structured_output(self, *args: Any, **kwargs: Any) -> Any:
            return self._derive("with_structured_output", args, kwargs)

        def _batch_as_completed(self, inputs: Any, config: Any = None, *, return_exceptions: bool = False,
                                **kwargs: Any) -> Any:
            for idx, (item, cfg) in enumerate(_batch_pairs(inputs, config)):
                try:
                    yield idx, (self.invoke(item, config=cfg, **kwargs) if cfg is not None else self.invoke(item, **kwargs))
                except Exception as exc:
                    if not return_exceptions:
                        raise
                    yield idx, exc

        async def _abatch_as_completed(self, inputs: Any, config: Any = None, *, return_exceptions: bool = False,
                                       **kwargs: Any) -> Any:
            for idx, (item, cfg) in enumerate(_batch_pairs(inputs, config)):
                try:
                    yield idx, await (self.ainvoke(item, config=cfg, **kwargs) if cfg is not None
                                      else self.ainvoke(item, **kwargs))
                except Exception as exc:
                    if not return_exceptions:
                        raise
                    yield idx, exc

        def _batch(self, *args: Any, **kwargs: Any) -> list[Any]:
            return [item for _, item in self._batch_as_completed(*args, **kwargs)]

        async def _abatch(self, *args: Any, **kwargs: Any) -> list[Any]:
            return [item async for _, item in self._abatch_as_completed(*args, **kwargs)]

        def __getattr__(self, name: str) -> Any:
            if name.startswith("_"):
                raise AttributeError(name)
            if name in _DERIVE_FALLBACKS:
                return lambda *args, **kwargs: self._derive(name, args, kwargs)
            if name in _SYNC_GENERATE:
                return lambda *args, **kwargs: self._call_sync(name, args, kwargs, is_generate=True)
            if name in _ASYNC_GENERATE:
                async def _async_gen(*args: Any, **kwargs: Any) -> Any:
                    return await self._call_async(name, args, kwargs, is_generate=True)
                return _async_gen
            if name in _BATCH_FALLBACKS:
                getattr(self._active(), name)
                return getattr(self, f"_{name}")
            return getattr(self._active(), name)

        def _stream_state(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _StreamState:
            def start(state: _StreamState) -> Any:
                otel_context = _current_otel_context()
                inner, settings, receipt_extra, release = self._acquire_target()
                try:
                    call_args, call_kwargs, captured = _with_capture_callback(inner, args, kwargs)
                except BaseException:
                    if release is not None:
                        release()
                    raise

                def finish(ran: bool, usage: tuple[Any, Any], *, cached_input: bool = False,
                           defer: bool = False, close_sync: bool = False) -> None:
                    def commit() -> None:
                        try:
                            if close_sync:
                                state.close_sync()
                        finally:
                            try:
                                if ran or captured:
                                    self._record_after_call(settings, receipt_extra, captured, usage,
                                                            cached_input=cached_input, context=otel_context)
                            finally:
                                if release is not None:
                                    release()

                    if defer:
                        if ran or captured or close_sync or release is not None:
                            self._receipts._defer(commit)
                    else:
                        commit()

                state._finish_fn = finish
                return getattr(inner, method)(*call_args, **call_kwargs)

            return _StreamState(start)

        def _finish_call(self, settings: Resolved | NodeSettings, extra: Mapping[str, Any],
                         captured: list[tuple[Any, Any, bool]] | None, result: Any, *,
                         succeeded: bool, is_generate: bool, release: Callable[[], None] | None) -> None:
            try:
                if succeeded or captured:
                    cached_flags: list[bool] | None = None
                    if not succeeded:
                        fallback, cached = (None, None), False
                    elif is_generate:
                        fallback, cached = _llm_usage_with_cache(result)
                        generations = getattr(result, "generations", None) or []
                        if captured and len(captured) == len(generations):
                            group_flags = [
                                any(_message_has_cached_input(getattr(g, "message", None)) for g in group)
                                for group in generations
                            ]
                            output_cached = _mapping_has_cached_input(getattr(result, "llm_output", None))
                            any_reported = any(flag or cap[2] for flag, cap in zip(group_flags, captured))
                            broadcast_out = output_cached and not any_reported
                            cached_flags = [flag or broadcast_out for flag in group_flags]
                    else:
                        fallback, cached = _message_usage(result) or (None, None), _message_has_cached_input(result)
                        if captured and len(captured) > 1:
                            cached_flags = [False] * (len(captured) - 1) + [cached]
                    self._record_after_call(settings, extra, captured, fallback, cached_input=cached,
                                            cached_flags=cached_flags)
            finally:
                if release is not None:
                    release()

        def _call_sync(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any], *,
                       is_generate: bool = False) -> Any:
            inner, settings, receipt_extra, release = self._acquire_target()
            captured, result, succeeded = None, None, False
            try:
                call_args, call_kwargs, captured = _with_capture_callback(inner, args, kwargs, as_callbacks=is_generate)
                result = getattr(inner, method)(*call_args, **call_kwargs)
                succeeded = True
                return result
            finally:
                self._finish_call(settings, receipt_extra, captured, result,
                                  succeeded=succeeded, is_generate=is_generate, release=release)

        async def _call_async(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any], *,
                              is_generate: bool = False) -> Any:
            inner, settings, receipt_extra, release = self._acquire_target()
            captured, result, succeeded = None, None, False
            try:
                call_args, call_kwargs, captured = _with_capture_callback(inner, args, kwargs, as_callbacks=is_generate)
                result = await getattr(inner, method)(*call_args, **call_kwargs)
                succeeded = True
                return result
            finally:
                self._finish_call(settings, receipt_extra, captured, result,
                                  succeeded=succeeded, is_generate=is_generate, release=release)

        def invoke(self, *args: Any, **kwargs: Any) -> Any:
            return self._call_sync("invoke", args, kwargs)

        async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
            return await self._call_async("ainvoke", args, kwargs)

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
        self.in_flight = {True: 0, False: 0}

    def track(self, strong: bool) -> Callable[[], None]:
        self.in_flight[strong] += 1
        released = False

        def release() -> None:
            nonlocal released
            with self.lock:
                if not released:
                    released = True
                    self.in_flight[strong] -= 1

        return release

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
                    _record_settings_safe(
                        self._receipts, settings, self._node, tokens_in=tokens_in, tokens_out=tokens_out,
                        on_index=self._set_turn, extra=extra, context=context, drain=False,
                    )
                return
            _record_settings_safe(
                self._receipts, settings, self._node, tokens_in=tokens_in, tokens_out=tokens_out, extra=extra,
                context=context,
            )

        def _pick(self, strong: bool, extra_meta: dict[str, Any], *, commit: bool) -> Any:
            model = self._model_for(strong)
            release = self._state.track(strong) if commit else None
            return model, (state.strong_settings if strong else state.cheap_settings), extra_meta, release

        def _select_target(self, *, commit: bool) -> Any:
            while True:
                self._receipts._drain()
                with self._lock:
                    if self._state.stepdown_turn is not None or self._state.in_flight[False]:
                        return self._pick(False, {"routing_mode": routing.mode, "routing_step": "cheap_stepdown"},
                                          commit=commit)
                    existing, has_pending = self._receipts._snapshot()
                    if has_pending and not self._receipts._is_draining():
                        continue
                    index = len(existing)
                    prev_tokens = 0 if index == 0 else _receipt_tokens(existing[-1])
                    decision = stepdown_allowed(index, prev_tokens, routing)
                    if decision.allowed and not self._state.in_flight[True]:
                        return self._pick(False, {"routing_mode": routing.mode, "routing_step": decision.routing_step},
                                          commit=commit)
                    step = "strong_prefix" if decision.allowed else decision.routing_step
                    reason = "unknown_tokens" if decision.allowed else decision.reason
                    return self._pick(True, {"routing_mode": routing.mode, "routing_step": step,
                                             "stepdown_reason": reason}, commit=commit)

        def _target(self) -> tuple[Any, Resolved | NodeSettings, dict[str, Any]]:
            return self._select_target(commit=False)[:3]

        def _acquire_target(self) -> tuple[Any, Resolved | NodeSettings, dict[str, Any], Callable[[], None] | None]:
            return self._select_target(commit=True)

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
    invoke = getattr(graph, "invoke", None)
    target = invoke if callable(invoke) else (graph if callable(graph) else None)
    if target is None:
        raise TypeError("build_graph must return a callable or an object with an invoke method.")
    if inspect.iscoroutinefunction(target):
        raise TypeError("build_graph must return a synchronous callable or invoke method.")
    result = target(prompt)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError("build_graph must return a synchronous callable or invoke method.")
    return result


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
    try:
        result = _invoke_graph(build_graph(cheap_model), prompt)
        receipts._drain()
        score = _score(check, result)
        if score is not None and score >= routing.threshold:  # type: ignore[operator]
            return result, RoutedAnswer(False, score, routing.cheap_model_id, routing.mode)
        strong = resolved.routed_settings(routing.strong_model_id)
        strong_model = _receipt_model(_make_model(strong, model_factory, extra), receipts, MAIN_NODE, strong,
                                      routing_step="strong", escalated=True)
        result = _invoke_graph(build_graph(strong_model), prompt)
        return result, RoutedAnswer(True, score, routing.strong_model_id, routing.mode)
    finally:
        receipts._drain()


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
