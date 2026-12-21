"""Per-node models, per-call receipts and routing helpers for a Strands agent (contract versions 6 to 8).

A Strands agent with in-process nodes, such as subagents called as tools,
builds each node's model with :func:`node_model`. The model is the node's
``BedrockModel`` with this call's settings, wrapped so that every model call
adds a receipt to ``receipts``:

    from humax_overrides import CallReceipts, Node, resolve, respond
    from humax_overrides.strands import node_model

    NODES = {"researcher": Node("eu.amazon.nova-pro-v1:0", max_tokens=1024),
             "writer": Node("eu.amazon.nova-lite-v1:0", max_tokens=512)}

    resolved = resolve(payload, ..., nodes=NODES)
    receipts = CallReceipts()
    researcher = Agent(model=node_model(resolved, "researcher", receipts), ...)
    writer = Agent(model=node_model(resolved, "writer", receipts), ...)
    ...
    return respond(answer, resolved, calls=receipts)

Each receipt names the node, the model, the tokens the model reported and the
node's max tokens and reasoning effort. The same values go on the Strands
model span as ``aq.call.*`` attributes. The wrapper does not change what the
model receives or returns.

For routing, :func:`cheap_first` (version 7), :func:`strong_first_stepdown`
(version 8) and :func:`route` wrap the agent's model in the agent's own code.

Strands is imported only when a function needs it, so ``aq_overrides`` keeps
no required dependencies.
"""
from __future__ import annotations

import inspect
import math
import threading
from collections.abc import Callable, Mapping
from typing import Any

from . import (
    MAIN_NODE, STRONG_FIRST_STEPDOWN, CallReceipts, NodeSettings, OverrideError, Resolved, RoutedAnswer, Routing,
    _count, _current_otel_context, stepdown_allowed, tracing_disabled,
)

__all__ = ["agent_model", "cheap_first", "node_model", "receipt_model", "route", "strong_first_stepdown"]

_CACHE_INPUT_KEYS = ("cacheReadInputTokens", "cacheWriteInputTokens")


def _has_cached_input(usage: Mapping[str, Any]) -> bool:
    """Whether ``usage`` reports any cache read/write tokens or a malformed cache count."""
    for key in _CACHE_INPUT_KEYS:
        raw = usage.get(key)
        if raw is None:
            continue
        count = _count(raw)
        if count is None or count > 0:
            return True
    return False


def _usage(event: Any) -> tuple[int | None, int | None] | None:
    """Receipt token counts of a Strands ``metadata`` event, leaving cached input unknown rather than mispriced."""
    metadata = event.get("metadata") if isinstance(event, Mapping) else None
    usage = metadata.get("usage") if isinstance(metadata, Mapping) else None
    if not isinstance(usage, Mapping):
        return None
    # A receipt has no cache field, so a cached call reports unknown input rather than a wrong price or prefix.
    tokens_in = None if _has_cached_input(usage) else _count(usage.get("inputTokens"))
    return tokens_in, _count(usage.get("outputTokens"))


def _receipt_tokens(receipt: Mapping[str, Any]) -> int | None:
    """Total tokens of ``receipt``, or None when either count is missing or not a non-bool whole number."""
    tokens_in, tokens_out = _count(receipt.get("tokens_in")), _count(receipt.get("tokens_out"))
    return tokens_in + tokens_out if tokens_in is not None and tokens_out is not None else None


def _current_span() -> Any:
    if tracing_disabled():
        return None
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    span = trace.get_current_span()
    return span if span.get_span_context().is_valid else None


class _AsyncStream:
    """Async stream proxy that records a receipt on completion, error after yield, or early close."""

    def __init__(
        self,
        start_fn: Callable[[], tuple[Any, Callable[..., None]]],
        observe_usage: Callable[[Any], tuple[int | None, int | None] | None] | None = None,
    ) -> None:
        self._start_fn = start_fn
        self._observe_usage = observe_usage
        self._stream: Any = None
        self._finish_fn: Callable[..., None] | None = None
        self._usage: tuple[int | None, int | None] = (None, None)
        self._started = False
        self._yielded = False
        self._completed = False
        self._recorded = False

    def __aiter__(self) -> _AsyncStream:
        return self

    async def _ensure_started(self) -> Any:
        if not self._started:
            self._started = True
            raw, self._finish_fn = self._start_fn()
            if inspect.isawaitable(raw):
                raw = await raw
            self._stream = raw.__aiter__()
        return self._stream

    def _record_once(self, *, defer: bool = False) -> None:
        if self._recorded:
            return
        self._recorded = True
        if self._finish_fn is not None and (self._completed or self._yielded):
            self._finish_fn(self._usage, defer=defer)

    async def _close_inner(self) -> None:
        aclose = getattr(self._stream, "aclose", None)
        if callable(aclose):
            await aclose()

    async def __anext__(self) -> Any:
        try:
            stream = await self._ensure_started()
            event = await stream.__anext__()
        except StopAsyncIteration:
            self._completed = True
            self._record_once()
            raise
        except BaseException:
            try:
                await self._close_inner()
            finally:
                self._record_once()
            raise
        self._yielded = True
        if self._observe_usage is not None:
            found = self._observe_usage(event)
            if found is not None:
                self._usage = found
        return event

    async def aclose(self) -> None:
        try:
            await self._close_inner()
        finally:
            self._record_once()

    async def __aenter__(self) -> _AsyncStream:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    def __del__(self) -> None:
        try:
            self._record_once(defer=True)
        except Exception:
            pass


def _receipt_proxy_class() -> type[Any]:
    """Build the shared Strands ``Model`` proxy base that records a receipt after each call."""
    from strands.models import Model

    class _ReceiptProxy(Model):
        def _target(self) -> tuple[Any, Resolved | NodeSettings, Mapping[str, Any]]:
            raise NotImplementedError

        def _active(self) -> Any:
            return self._target()[0]

        def _record_call(self, settings: Resolved | NodeSettings, *, tokens_in: int | None,
                         tokens_out: int | None, span: Any, extra: Mapping[str, Any],
                         context: Any = None) -> None:
            self._receipts._record_settings(settings, self._node, tokens_in=tokens_in, tokens_out=tokens_out,
                                            span=span, extra=extra, context=context)

        @property
        def config(self) -> Any:
            # Strands reads ``model.config["model_id"]`` to label its model span.
            inner = self._active()
            return inner.config if hasattr(inner, "config") else inner.get_config()

        @property
        def stateful(self) -> bool:
            return bool(getattr(self._active(), "stateful", False))

        def get_config(self) -> Any:
            return self._active().get_config()

        async def count_tokens(self, *args: Any, **kwargs: Any) -> int:
            inner = self._active()
            if hasattr(inner, "count_tokens"):
                return await inner.count_tokens(*args, **kwargs)
            return await super().count_tokens(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            if name == "inner" or name.startswith("_"):
                raise AttributeError(name)
            return getattr(self._active(), name)

        def _make_stream(
            self,
            method: str,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            *,
            observe_usage: Callable[[Any], tuple[int | None, int | None] | None] | None,
        ) -> _AsyncStream:
            def start() -> tuple[Any, Callable[..., None]]:
                inner, settings, receipt_extra = self._target()
                span = _current_span()
                otel_context = _current_otel_context() if span is None else None

                def finish(usage: tuple[int | None, int | None], *, defer: bool = False) -> None:
                    def commit() -> None:
                        self._record_call(settings, tokens_in=usage[0], tokens_out=usage[1], span=span,
                                          extra=receipt_extra, context=otel_context)

                    if defer:
                        self._receipts._defer(commit)
                    else:
                        commit()

                return getattr(inner, method)(*args, **kwargs), finish

            return _AsyncStream(start, observe_usage=observe_usage)

        def stream(self, *args: Any, **kwargs: Any) -> Any:
            return self._make_stream("stream", args, kwargs, observe_usage=_usage)

        def structured_output(self, *args: Any, **kwargs: Any) -> Any:
            # Strands gives no usage for a structured output call, so its tokens stay unknown.
            return self._make_stream("structured_output", args, kwargs, observe_usage=None)

    return _ReceiptProxy


def receipt_model(model: Any, receipts: CallReceipts, node: str, settings: Resolved | NodeSettings,
                  **extra: Any) -> Any:
    """``model``, a Strands model, wrapped so each call adds a receipt for ``node`` to ``receipts``.

    ``settings`` names the model, max tokens and reasoning effort the receipt
    reports: the settings ``model`` was built with. ``extra`` goes into every
    receipt of this model. The tokens are those of the model's ``metadata``
    event. A call without one is recorded with unknown tokens; one with cache
    read or write tokens leaves ``tokens_in`` unknown, because receipts carry
    no cache field.
    """
    proxy_base = _receipt_proxy_class()

    class ReceiptModel(proxy_base):  # type: ignore[valid-type,misc]
        def __init__(self) -> None:
            self.inner = model
            self._receipts = receipts
            self._node = node

        def _target(self) -> tuple[Any, Resolved | NodeSettings, dict[str, Any]]:
            return self.inner, settings, extra

        def update_config(self, **model_config: Any) -> None:
            self.inner.update_config(**model_config)

    return ReceiptModel()


def _stepdown_model(resolved: Resolved, receipts: CallReceipts, routing: Routing,
                    model_class: Callable[..., Any] | None, extra: dict[str, Any]) -> Any:
    """A Strands ``Model`` proxy that starts strong and steps down per :func:`stepdown_allowed`."""
    proxy_base = _receipt_proxy_class()
    strong_settings = resolved.routed_settings(routing.strong_model_id)
    cheap_settings = resolved.routed_settings(routing.cheap_model_id)

    class StepdownModel(proxy_base):  # type: ignore[valid-type,misc]
        def __init__(self) -> None:
            self._receipts = receipts
            self._node = MAIN_NODE
            self._lock = threading.RLock()
            self._models: dict[bool, Any] = {}
            self._config_updates: dict[str, Any] = {}
            self._stepdown_turn: int | None = None

        @property
        def stepdown_turn(self) -> int | None:
            self._receipts._drain()
            with self._lock:
                return self._stepdown_turn

        def _model_for(self, strong: bool) -> Any:
            model = self._models.get(strong)
            if model is None:
                settings = strong_settings if strong else cheap_settings
                model = _model(settings, model_class, extra)
                if self._config_updates:
                    model.update_config(**self._config_updates)
                self._models[strong] = model
            return model

        def update_config(self, **model_config: Any) -> None:
            with self._lock:
                self._config_updates.update(model_config)
                for instance in self._models.values():
                    instance.update_config(**model_config)

        def _set_turn(self, receipt: dict[str, Any]) -> None:
            if self._stepdown_turn is None:
                self._stepdown_turn = receipt["index"]
            receipt["stepdown_turn"] = self._stepdown_turn

        def _record_call(self, settings: Resolved | NodeSettings, *, tokens_in: int | None,
                         tokens_out: int | None, span: Any, extra: Mapping[str, Any],
                         context: Any = None) -> None:
            if extra.get("routing_step") == "cheap_stepdown":
                self._receipts._drain()
                with self._lock:
                    self._receipts._record_settings(
                        settings, self._node, tokens_in=tokens_in, tokens_out=tokens_out, span=span,
                        on_index=self._set_turn, extra=extra, context=context, drain=False,
                    )
                return
            self._receipts._record_settings(
                settings, self._node, tokens_in=tokens_in, tokens_out=tokens_out, span=span, extra=extra,
                context=context,
            )

        def _target(self) -> tuple[Any, Resolved | NodeSettings, dict[str, Any]]:
            while True:
                self._receipts._drain()
                with self._lock:
                    if self._stepdown_turn is not None:
                        return (
                            self._model_for(False),
                            cheap_settings,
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
                            cheap_settings,
                            {"routing_mode": routing.mode, "routing_step": decision.routing_step},
                        )
                    return (
                        self._model_for(True),
                        strong_settings,
                        {"routing_mode": routing.mode, "routing_step": decision.routing_step,
                         "stepdown_reason": decision.reason},
                    )

    return StepdownModel()


def node_model(resolved: Resolved, node: str, receipts: CallReceipts, *,
               model_class: Callable[..., Any] | None = None, **extra: Any) -> Any:
    """The Strands model of ``node`` for this call, recording a receipt per model call.

    ``model_class`` builds the model from ``node``'s ``bedrock_model_kwargs``
    plus ``extra`` (for example ``region_name``). It is Strands'
    ``BedrockModel`` by default.
    """
    return _build(resolved.node(node), node, receipts, model_class, extra)


def agent_model(resolved: Resolved, receipts: CallReceipts, *, model_class: Callable[..., Any] | None = None,
                **extra: Any) -> Any:
    """The Strands model of the agent itself for this call, recording receipts under ``MAIN_NODE``.

    Use it for the supervisor of an agent whose nodes are subagents, so the
    receipts cover every model call of the answer.
    """
    return _build(resolved, MAIN_NODE, receipts, model_class, extra)


def _build(settings: Resolved | NodeSettings, node: str, receipts: CallReceipts,
           model_class: Callable[..., Any] | None, extra: dict[str, Any]) -> Any:
    return receipt_model(_model(settings, model_class, extra), receipts, node, settings)


def _model(settings: Resolved | NodeSettings, model_class: Callable[..., Any] | None, extra: dict[str, Any]) -> Any:
    if model_class is None:
        from strands.models import BedrockModel
        model_class = BedrockModel
    return model_class(**settings.bedrock_model_kwargs(), **extra)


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


def cheap_first(resolved: Resolved, receipts: CallReceipts, build_agent: Callable[[Any], Any], prompt: Any,
                accept_checks: Mapping[str, Callable[[Any], Any]], *, model_class: Callable[..., Any] | None = None,
                **extra: Any) -> tuple[Any, RoutedAnswer]:
    """Answer with the cheap model, and with the strong model when the accept check fails (contract version 7).

    This runs in the agent's own code, where it builds its model. AQ is not in
    the request path. ``build_agent`` gets a Strands model and returns the agent
    to call with ``prompt``, so the agent keeps its prompt, tools and hooks.
    ``accept_checks`` maps each accept check name the agent passed to
    ``resolve`` to a function that scores an answer from 0 to 1. The cheap
    answer is accepted when its score is at least the threshold. A check that
    raises, or gives no score from 0 to 1, counts as failed, so an unchecked
    cheap answer is never accepted.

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
    try:
        result = build_agent(receipt_model(_model(cheap, model_class, extra), receipts, MAIN_NODE, cheap,
                                           routing_step="cheap", escalated=False))(prompt)
        receipts._drain()
        score = _score(check, result)
        if score is not None and score >= routing.threshold:  # type: ignore[operator]
            return result, RoutedAnswer(False, score, routing.cheap_model_id, routing.mode)
        strong = resolved.routed_settings(routing.strong_model_id)
        result = build_agent(receipt_model(_model(strong, model_class, extra), receipts, MAIN_NODE, strong,
                                           routing_step="strong", escalated=True))(prompt)
        return result, RoutedAnswer(True, score, routing.strong_model_id, routing.mode)
    finally:
        receipts._drain()


def strong_first_stepdown(resolved: Resolved, receipts: CallReceipts, build_agent: Callable[[Any], Any], prompt: Any,
                          *, model_class: Callable[..., Any] | None = None,
                          **extra: Any) -> tuple[Any, RoutedAnswer]:
    """Start on the strong model and step down to the cheap model when :func:`stepdown_allowed` allows (v8).

    ``build_agent`` receives one Strands model wrapper that decides before each
    model invocation whether to keep ``strong_model_id`` or step down to
    ``cheap_model_id`` based on the 0-based ``aq.calls`` index and the previous
    call's tokens. Once a request steps down on call ``k``, later calls in the
    same request stay on ``cheap_model_id``.

    Every call receipt records ``routing_mode="strong_first_stepdown"``,
    ``routing_step`` (``strong_pinned``, ``strong_prefix`` or
    ``cheap_stepdown``) and either ``stepdown_reason`` or ``stepdown_turn``.
    Pass the returned ``RoutedAnswer`` to ``respond(..., routed=...)``.
    """
    routing = _require_routing(resolved)
    if routing.mode != STRONG_FIRST_STEPDOWN:
        raise OverrideError(
            "This call asks for cheap_first routing, and strong_first_stepdown runs only strong_first_stepdown."
        )
    model = _stepdown_model(resolved, receipts, routing, model_class, extra)
    result = build_agent(model)(prompt)
    calls = receipts.receipts()
    answered_by = calls[-1]["model_id"] if calls else routing.strong_model_id
    return result, RoutedAnswer(False, None, answered_by, routing.mode, pin_strong=routing.pin_strong,
                                stepdown_turn=model.stepdown_turn)


def route(resolved: Resolved, receipts: CallReceipts, build_agent: Callable[[Any], Any], prompt: Any,
          accept_checks: Mapping[str, Callable[[Any], Any]] | None = None, *,
          model_class: Callable[..., Any] | None = None, **extra: Any) -> tuple[Any, RoutedAnswer]:
    """Run either :func:`cheap_first` or :func:`strong_first_stepdown` according to ``resolved.routing``."""
    routing = _require_routing(resolved)
    if routing.mode == STRONG_FIRST_STEPDOWN:
        return strong_first_stepdown(resolved, receipts, build_agent, prompt, model_class=model_class, **extra)
    return cheap_first(resolved, receipts, build_agent, prompt, accept_checks or {},
                       model_class=model_class, **extra)
