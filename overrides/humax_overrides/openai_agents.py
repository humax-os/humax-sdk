"""Apply a resolved AQ override and routing to an OpenAI Agents SDK agent.

Resolve the override against the agent's own settings, then run a copy of
the agent with the prompt, model and model settings the call uses:

    from humax_overrides.openai_agents import apply, describe_agent, resolve_for_agent

    described = describe_agent(payload, AGENT, allowed_models=ALLOWED)
    if described is not None:
        return described
    resolved = resolve_for_agent(payload, AGENT, allowed_models=ALLOWED)
    result = await Runner.run(apply(AGENT, resolved), payload["prompt"])

``resolve_for_agent`` is ``resolve`` with ``provider="openai"`` and the
agent's instructions, model, max tokens, reasoning effort, temperature and top_p as defaults.

``apply`` uses ``agent.clone``, so the agent you defined once is never
changed. The prompt becomes ``instructions``. ``max_tokens`` becomes
``ModelSettings(max_tokens=...)`` and ``reasoning_effort`` becomes
``ModelSettings(reasoning=Reasoning(effort=...))``, merged over the agent's
own model settings. Its temperature and top_p stay as they are.

For routing, :func:`cheap_first` (version 7), :func:`strong_first_stepdown`
(version 8), :func:`stepdown_model` and :func:`route` wrap the agent's model
so every call records a receipt in ``CallReceipts``.

The Agents SDK is imported only when a function needs it, so
``aq_overrides`` keeps no required dependencies.
"""
from __future__ import annotations

import copy
import inspect
import logging
import math
import threading
import weakref
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import is_dataclass, replace
from typing import Any

from . import (
    DESCRIBE_KEY, ENV_FLAG, MAIN_NODE, REASONING_EFFORTS, STRONG_FIRST_STEPDOWN, CallReceipts, Node, NodeSettings,
    OverrideError, Resolved, RoutedAnswer, Routing, _current_otel_context, _mark_describe_span, describe,
    openai_reasoning_check, overrides_enabled, resolve, stepdown_allowed,
)

_LOG = logging.getLogger("humax_overrides.openai_agents")

__all__ = [
    "apply",
    "apply_node",
    "cheap_first",
    "describe_agent",
    "model_settings",
    "receipt_hooks",
    "resolve_for_agent",
    "route",
    "stepdown_model",
    "strong_first_stepdown",
]


def _model_name(agent: Any) -> str:
    model = agent.model if isinstance(agent.model, str) else getattr(agent.model, "model", None)
    if not isinstance(model, str) or not model:
        raise OverrideError("The agent has no model name. Set model on the agent, for example \"gpt-4.1-mini\".")
    return model


def _defaults(agent: Any) -> dict[str, Any]:
    if not isinstance(agent.instructions, str):
        raise OverrideError("The agent's instructions are a function, so AQ cannot show or replace them. "
                            "Give the agent a fixed instructions string.")
    return {"system_prompt": agent.instructions, "model_id": _model_name(agent)}


def _nodes(nodes: Iterable[Any] | None) -> dict[str, Node] | None:
    """Node defaults from the node agents, keyed by agent name, so receipts and overrides use the same names."""
    if nodes is None:
        return None
    out: dict[str, Node] = {}
    for agent in nodes:
        settings = agent.model_settings
        if agent.name in out:
            raise ValueError(f"Two node agents are named {agent.name}. Give each node agent its own name.")
        out[agent.name] = Node(_model_name(agent), max_tokens=getattr(settings, "max_tokens", None),
                               temperature=getattr(settings, "temperature", None),
                               top_p=getattr(settings, "top_p", None))
    return out


def _check_inherited_effort(settings: Any, *, default_model: str, model_id: str,
                            temperature: float | None, top_p: float | None,
                            current: str | None) -> str | None:
    inherited = getattr(getattr(settings, "reasoning", None), "effort", None)
    if current is not None or inherited is None:
        return None
    if model_id != default_model:
        if inherited not in REASONING_EFFORTS:
            raise OverrideError(
                f"AQ cannot check inherited reasoning_effort {inherited!r} when switching models. "
                "Clear the agent's model_settings.reasoning, or request low, medium or high explicitly "
                "for a model that supports it.")
        openai_reasoning_check(model_id, inherited, temperature=temperature, top_p=top_p)
    return inherited


def resolve_for_agent(payload: Any, agent: Any, *, allowed_models: Iterable[str],
                      env: Mapping[str, str] | None = None,
                      authenticated_caller: str | None = None,
                      normal_context: Any = None,
                      allowed_contexts: Mapping[str, Mapping[str, Any]] | None = None,
                      context_resolver: Callable[[Any], Any] | None = None,
                      nodes: Iterable[Any] | None = None,
                      routing: Routing | None = None,
                      accept_checks: Iterable[str] | None = None,
                      routing_modes: Iterable[str] | None = None) -> Resolved:
    """``resolve`` with the agent's own instructions, model and model settings as the defaults.

    The agent's ``max_tokens``, ``temperature`` and ``top_p`` count as its
    own settings, so a requested reasoning effort OpenAI rejects with them is refused.
    An omitted effort keeps and reports the agent's own effort. A model
    change must also support that inherited effort.

    Caller-context arguments are host-owned inputs to :func:`resolve`, never
    request-body claims. The host must obtain the caller from its normal
    authentication path and use the returned ``effective_context`` through
    its normal authorization and tool/retrieval path. ``apply`` does not
    apply an authorization context.

    ``nodes`` are the other agents of the run, such as handoff targets or
    agents used as tools (contract version 6). Each node is named after its
    agent's ``name``, and its own model and model settings are its defaults.
    Run each one through :func:`apply_node`. Pass ``routing``,
    ``accept_checks`` and ``routing_modes`` for contract versions 7 and 8.
    """
    settings = agent.model_settings
    defaults = _defaults(agent)
    node_agents = list(nodes) if nodes is not None else None
    declared_nodes = _nodes(node_agents)
    resolved = resolve(payload, **defaults, allowed_models=allowed_models, env=env, provider="openai",
                       max_tokens=getattr(settings, "max_tokens", None),
                       temperature=getattr(settings, "temperature", None), top_p=getattr(settings, "top_p", None),
                       authenticated_caller=authenticated_caller, normal_context=normal_context,
                       allowed_contexts=allowed_contexts, context_resolver=context_resolver, nodes=declared_nodes,
                       routing=routing, accept_checks=accept_checks, routing_modes=routing_modes)
    changes: dict[str, Any] = {}
    if resolved.routing is None:
        inherited = _check_inherited_effort(
            settings, default_model=defaults["model_id"], model_id=resolved.model_id,
            temperature=resolved.temperature, top_p=resolved.top_p, current=resolved.reasoning_effort,
        )
        if inherited is not None:
            changes["reasoning_effort"] = inherited
    if node_agents and declared_nodes is not None and resolved.nodes is not None:
        updated_nodes: dict[str, NodeSettings] | None = None
        for node_agent in node_agents:
            name = node_agent.name
            node_settings = resolved.nodes[name]
            node_inherited = _check_inherited_effort(
                node_agent.model_settings, default_model=declared_nodes[name].model_id, model_id=node_settings.model_id,
                temperature=node_settings.temperature, top_p=node_settings.top_p,
                current=node_settings.reasoning_effort,
            )
            if node_inherited is not None:
                if updated_nodes is None:
                    updated_nodes = dict(resolved.nodes)
                updated_nodes[name] = replace(node_settings, reasoning_effort=node_inherited)
        if updated_nodes is not None:
            changes["nodes"] = updated_nodes
    return replace(resolved, **changes) if changes else resolved


def describe_agent(payload: Any, agent: Any, *, allowed_models: Iterable[str],
                   env: Mapping[str, str] | None = None,
                   allowed_contexts: Mapping[str, Mapping[str, Any]] | None = None,
                   context_resolver: Callable[[Any], Any] | None = None,
                   nodes: Iterable[Any] | None = None,
                   routing: Routing | None = None,
                   accept_checks: Iterable[str] | None = None,
                   routing_modes: Iterable[str] | None = None) -> dict[str, Any] | None:
    """``describe`` with the agent's own instructions and model. None when the payload is not a describe request.

    Pass the same host-owned mapping and resolver as ``resolve_for_agent``
    to advertise caller-context capability. This does not authorize a caller
    or report the private mapping. Pass the same ``nodes``, ``routing``,
    ``accept_checks`` and ``routing_modes`` to list them.
    """
    if not isinstance(payload, Mapping) or payload.get(DESCRIBE_KEY) is not True:
        return None
    _mark_describe_span(env)
    if not overrides_enabled(env):
        return {"aq": {"describe": None, "describe_ignored": f"{ENV_FLAG} is not set on this deployment"}}
    return describe(payload, **_defaults(agent), allowed_models=allowed_models, env=env,
                    allowed_contexts=allowed_contexts, context_resolver=context_resolver, nodes=_nodes(nodes),
                    routing=routing, accept_checks=accept_checks, routing_modes=routing_modes)


def model_settings(resolved: Resolved, base: Any = None) -> Any:
    """``ModelSettings`` with the call's ``max_tokens`` and ``reasoning_effort`` over ``base``.

    ``base`` is the agent's own ``ModelSettings``, or None. Values the
    override does not set keep their ``base`` value.
    """
    from agents import ModelSettings

    if resolved.reasoning_effort is not None and resolved.additional_request_fields:
        # A Bedrock resolve built a Bedrock field the Agents SDK cannot send.
        raise OverrideError("Resolve the override with provider=\"openai\" for an OpenAI Agents SDK agent.")
    changes: dict[str, Any] = {}
    if resolved.max_tokens is not None:
        changes["max_tokens"] = resolved.max_tokens
    if resolved.reasoning_effort is not None:
        from openai.types.shared import Reasoning
        current = getattr(base, "reasoning", None)
        if current is not None:
            changes["reasoning"] = current.model_copy(update={"effort": resolved.reasoning_effort})
        else:
            changes["reasoning"] = Reasoning(effort=resolved.reasoning_effort)
    base = base if base is not None else ModelSettings()
    return base.resolve(ModelSettings(**changes)) if changes else base


def apply(agent: Any, resolved: Resolved, *, model_factory: Callable[[str], Any] | None = None) -> Any:
    """A copy of ``agent`` with the instructions, model and model settings of this call.

    The model becomes ``resolved.model_id``, a name the Agents SDK looks up
    with its model provider. An agent built on a model object, for example
    ``OpenAIChatCompletionsModel`` with an Azure OpenAI client, keeps that
    object while the model is unchanged. To switch it, pass
    ``model_factory``, which gets the model ID and returns the model object.
    """
    return agent.clone(
        instructions=resolved.system_prompt,
        model=_model_for(agent, resolved, model_factory),
        model_settings=model_settings(resolved, agent.model_settings),
    )


def _model_for(agent: Any, settings: Resolved | NodeSettings, model_factory: Callable[[str], Any] | None) -> Any:
    if model_factory is not None:
        return model_factory(settings.model_id)
    if agent.model is not None and not isinstance(agent.model, str):
        if getattr(agent.model, "model", None) != settings.model_id:
            raise OverrideError(f"This agent runs a model object, so AQ cannot switch it to {settings.model_id} "
                                "by name. Pass model_factory to aq_overrides.openai_agents.apply.")
        return agent.model
    return settings.model_id


def apply_node(agent: Any, resolved: Resolved, *, model_factory: Callable[[str], Any] | None = None) -> Any:
    """A copy of the node agent ``agent`` with its node's model and model settings for this call.

    The node is ``agent.name``, as passed to ``resolve_for_agent(nodes=...)``.
    Its instructions stay its own: ``aq_overrides.system_prompt`` changes the
    main agent only. Use the copy in place of the node agent, for example in
    ``handoffs`` or ``as_tool``.
    """
    settings = resolved.node(agent.name)
    return agent.clone(model=_model_for(agent, settings, model_factory),
                       model_settings=model_settings(settings, agent.model_settings))  # type: ignore[arg-type]


# Tracks responses/streamed output items already recorded by a routing proxy per CallReceipts so
# receipt_hooks skips duplicates even when RunConfig(model_provider=...) leaves agent.model as a string.
_UNSET = object()
_DEAD_REF = object()
_FAKE_RESPONSE_ID = "__fake_id__"
_RECORDED_MARKERS_LOCK = threading.Lock()
_RECORDED_MARKERS: weakref.WeakKeyDictionary[Any, deque[tuple[str, Any]]] = weakref.WeakKeyDictionary()
_PENDING_CALLS: weakref.WeakKeyDictionary[Any, deque[_PendingCall]] = weakref.WeakKeyDictionary()


def _make_ref(obj: Any) -> tuple[bool, Any]:
    if obj is None:
        return (False, None)
    try:
        return (True, weakref.ref(obj))
    except TypeError:
        return (False, obj)


def _read_ref(pair: tuple[bool, Any]) -> Any:
    is_weak, val = pair
    if not is_weak:
        return val
    resolved = val()
    return _DEAD_REF if resolved is None else resolved


class _PendingCall:
    __slots__ = ("context_ref", "agent_ref", "input_items", "bound", "state")

    def __init__(self, context: Any, agent: Any, input_items: list[Any] | None) -> None:
        self.context_ref = _make_ref(context)
        self.agent_ref = _make_ref(agent)
        self.input_items = input_items
        self.bound = False
        self.state = "pending"


def _field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _valid_response_id(response: Any, primary: str, fallback: str) -> str | None:
    value = _field(response, primary, _UNSET)
    if value is _UNSET and isinstance(response, Mapping):
        value = response.get(fallback, _UNSET)
    if isinstance(value, str) and value and value != _FAKE_RESPONSE_ID:
        return value
    return None


def _get_pending_deque(receipts: Any, *, create: bool) -> deque[_PendingCall] | None:
    pending = getattr(receipts, "_oa_pending_calls", None)
    if pending is not None:
        return pending
    pending = _PENDING_CALLS.get(receipts)
    if pending is not None or not create:
        return pending
    pending = deque()
    try:
        setattr(receipts, "_oa_pending_calls", pending)
    except AttributeError:
        _PENDING_CALLS[receipts] = pending
    return pending


def _prune_pending(pending: deque[_PendingCall], dropped: list[Any]) -> None:
    for idx in range(len(pending) - 1, -1, -1):
        entry = pending[idx]
        if _read_ref(entry.context_ref) is _DEAD_REF or _read_ref(entry.agent_ref) is _DEAD_REF:
            dropped.append(entry)
            del pending[idx]


def _record_pending_call(receipts: Any, context: Any, agent: Any, input_items: Any) -> None:
    entry = _PendingCall(context, agent, input_items if isinstance(input_items, list) else None)
    dropped: list[Any] = []
    with _RECORDED_MARKERS_LOCK:
        pending = _get_pending_deque(receipts, create=True)
        assert pending is not None
        _prune_pending(pending, dropped)
        while len(pending) >= 64:
            dropped.append(pending.popleft())
        pending.append(entry)
    del dropped


def _bind_pending_call(receipts: Any, input_items: Any) -> _PendingCall | None:
    if not isinstance(input_items, list):
        return None
    dropped: list[Any] = []
    found: _PendingCall | None = None
    with _RECORDED_MARKERS_LOCK:
        pending = _get_pending_deque(receipts, create=False)
        if pending:
            _prune_pending(pending, dropped)
            for idx in range(len(pending) - 1, -1, -1):
                entry = pending[idx]
                if entry.state == "pending" and entry.input_items is input_items:
                    entry.bound = True
                    found = entry
                    break
    del dropped
    return found


def _consume_pending_call(receipts: Any, context: Any, agent: Any, response: Any) -> bool:
    output = _field(response, "output") if response is not None else None
    valid_id = _valid_response_id(response, "response_id", "id") if response is not None else None
    resp_is_empty_anon = response is not None and not output and valid_id is None
    preferred_state = "empty_anon" if resp_is_empty_anon else "other"
    dropped: list[Any] = []
    recorded = False
    with _RECORDED_MARKERS_LOCK:
        pending = _get_pending_deque(receipts, create=False)
        if pending:
            _prune_pending(pending, dropped)
            matches = [
                idx for idx in range(len(pending) - 1, -1, -1)
                if _read_ref(pending[idx].context_ref) is context and _read_ref(pending[idx].agent_ref) is agent
            ]
            chosen = next(
                (i for i in matches if pending[i].state == preferred_state
                 or (pending[i].state == "pending" and not pending[i].bound)),
                None,
            )
            if chosen is None:
                chosen = next((i for i in matches if pending[i].state == "pending"), None)
            if chosen is not None:
                entry = pending[chosen]
                dropped.append(entry)
                del pending[chosen]
                recorded = resp_is_empty_anon and entry.state == "empty_anon"
    del dropped
    return recorded


def _mark_proxy_recorded(receipts: Any, kind: str, target: Any) -> None:
    """Record that a routing proxy already logged a receipt for ``target`` on ``receipts``."""
    if target is _UNSET or target is None:
        return
    evicted: list[Any] = []
    with _RECORDED_MARKERS_LOCK:
        markers = _RECORDED_MARKERS.get(receipts)
        if markers is None:
            markers = deque()
            _RECORDED_MARKERS[receipts] = markers
        while len(markers) >= 64:
            evicted.append(markers.popleft())
        markers.append((kind, target))
    del evicted


def _consume_proxy_recorded(receipts: Any, response: Any) -> bool:
    """Return True and consume the marker if a proxy already recorded ``response`` on ``receipts``."""
    if response is None:
        return False
    drain = getattr(receipts, "_drain", None)
    if callable(drain):
        drain()
    output = _field(response, "output")
    valid_id = _valid_response_id(response, "response_id", "id")
    removed: Any = None
    found = False
    with _RECORDED_MARKERS_LOCK:
        markers = _RECORDED_MARKERS.get(receipts)
        if markers:
            for idx, (kind, target) in enumerate(markers):
                if kind == "response" and target is response:
                    removed = markers[idx]
                    del markers[idx]
                    found = True
                    break
                if kind == "output_item" and output and any(item is target for item in output):
                    removed = markers[idx]
                    del markers[idx]
                    found = True
                    break
                if kind == "empty_response" and not output:
                    marked_resp, marked_output, marked_id = target
                    if (marked_resp is response
                            or (marked_output is not None and marked_output is output)
                            or (marked_id is not None and valid_id == marked_id)):
                        removed = markers[idx]
                        del markers[idx]
                        found = True
                        break
    del removed
    return found


def receipt_hooks(receipts: CallReceipts, **extra: Any) -> Any:
    """``RunHooks`` that add a receipt to ``receipts`` after every model call of the run.

    Pass them as ``Runner.run(..., hooks=receipt_hooks(receipts))``. Each
    receipt is named after the agent that made the call: the main agent's
    name, or a node agent's name. It reports the agent's model, max tokens
    and reasoning effort, and the tokens of the response. A response that
    reports no requests has unknown tokens. Each receipt also gets its own
    ``aq.model_call`` span when OpenTelemetry is installed. Calls already
    recorded by an ``openai_agents`` routing proxy for the same ``receipts``
    are skipped so routing and hooks can be combined safely.
    """
    from agents import RunHooks

    class ReceiptHooks(RunHooks):
        async def on_llm_start(self, context: Any, agent: Any, system_prompt: Any, input_items: Any) -> None:
            if getattr(getattr(agent, "model", None), "_receipts", None) is not receipts:
                _record_pending_call(receipts, context, agent, input_items)

        async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
            drain = getattr(receipts, "_drain", None)
            if callable(drain):
                drain()
            pending_recorded = _consume_pending_call(receipts, context, agent, response)
            marker_recorded = _consume_proxy_recorded(receipts, response)
            if (pending_recorded or marker_recorded
                    or getattr(getattr(agent, "model", None), "_receipts", None) is receipts):
                return
            tokens_in, tokens_out = _usage_counts(_field(response, "usage"))
            settings = agent.model_settings
            receipts.record(agent.name, _model_name(agent), tokens_in=tokens_in, tokens_out=tokens_out,
                            max_tokens=getattr(settings, "max_tokens", None),
                            reasoning_effort=getattr(getattr(settings, "reasoning", None), "effort", None), **extra)

    return ReceiptHooks()


def _usage_counts(usage: Any) -> tuple[Any, Any]:
    """Input and output tokens from OpenAI Agents ``Usage`` or OpenAI ``ResponseUsage``."""
    if usage is None:
        return None, None
    requests = _field(usage, "requests", _UNSET)
    if requests is not _UNSET and (isinstance(requests, bool) or not isinstance(requests, int) or requests <= 0):
        return None, None
    tokens_in = _field(usage, "input_tokens")
    if tokens_in is None:
        tokens_in = _field(usage, "prompt_tokens")
    tokens_out = _field(usage, "output_tokens")
    if tokens_out is None:
        tokens_out = _field(usage, "completion_tokens")
    return tokens_in, tokens_out


def _stream_usage(event: Any) -> tuple[Any, Any] | None:
    """Usage tokens carried on a stream completion event, or None."""
    response = event.get("response") if isinstance(event, Mapping) else getattr(event, "response", None)
    if isinstance(response, Mapping):
        usage = response.get("usage")
    elif response is not None:
        usage = getattr(response, "usage", None)
    else:
        usage = event.get("usage") if isinstance(event, Mapping) else getattr(event, "usage", None)
    if usage is None:
        return None
    tokens_in, tokens_out = _usage_counts(usage)
    return (tokens_in, tokens_out) if (tokens_in is not None or tokens_out is not None) else None


def _receipt_tokens(receipt: Mapping[str, Any]) -> int | None:
    """Total tokens of ``receipt``, or None when either count is missing or not a non-bool whole number."""
    tokens_in, tokens_out = receipt.get("tokens_in"), receipt.get("tokens_out")
    if (isinstance(tokens_in, int) and not isinstance(tokens_in, bool) and tokens_in >= 0
            and isinstance(tokens_out, int) and not isinstance(tokens_out, bool) and tokens_out >= 0):
        return tokens_in + tokens_out
    return None


def _model_base() -> type[Any]:
    """Return ``agents.models.interface.Model`` when installed, or ``object``."""
    try:
        from agents.models.interface import Model
        return Model
    except ImportError:
        return object


def _build_model(settings: Resolved | NodeSettings, model_factory: Callable[..., Any] | None,
                 extra: Mapping[str, Any]) -> Any:
    """Build an OpenAI Agents ``Model`` for ``settings`` using ``model_factory`` or the SDK provider."""
    if model_factory is not None:
        return model_factory(settings.model_id, **extra) if extra else model_factory(settings.model_id)
    if extra and not any(k == "provider_map" or k.startswith("openai_") for k in extra):
        from agents.models.openai_provider import OpenAIProvider
        return OpenAIProvider(**extra).get_model(settings.model_id)
    from agents.models.multi_provider import MultiProvider
    return MultiProvider(**extra).get_model(settings.model_id)


def _apply_max_tokens(model_settings: Any, max_tokens: int | None, *, clear_reasoning: bool = False) -> Any:
    """Return a non-mutating copy of ``model_settings`` with routed ``max_tokens`` and optional reasoning reset."""
    if max_tokens is None and not clear_reasoning:
        return model_settings
    updated = model_settings
    if max_tokens is not None:
        if updated is None:
            try:
                from agents import ModelSettings

                return ModelSettings(max_tokens=max_tokens)
            except ImportError:
                return None
        resolve_fn = getattr(updated, "resolve", None)
        if callable(resolve_fn):
            try:
                from agents import ModelSettings

                updated = resolve_fn(ModelSettings(max_tokens=max_tokens))
            except ImportError:
                updated = resolve_fn({"max_tokens": max_tokens})
        elif is_dataclass(updated) and not isinstance(updated, type):
            updated = replace(updated, max_tokens=max_tokens)
        elif isinstance(updated, Mapping):
            updated = {**updated, "max_tokens": max_tokens}
        elif hasattr(updated, "__dict__"):
            copied = copy.copy(updated)
            copied.max_tokens = max_tokens
            updated = copied
    if clear_reasoning and updated is not None:
        if isinstance(updated, Mapping):
            if updated.get("reasoning") is not None:
                updated = {**updated, "reasoning": None}
        elif getattr(updated, "reasoning", None) is not None:
            if is_dataclass(updated) and not isinstance(updated, type) and "reasoning" in updated.__dataclass_fields__:
                updated = replace(updated, reasoning=None)
            elif hasattr(updated, "__dict__"):
                copied = copy.copy(updated)
                copied.reasoning = None
                updated = copied
    return updated


def _with_model_settings(args: tuple[Any, ...], kwargs: dict[str, Any],
                         max_tokens: int | None, *,
                         clear_reasoning: bool = False) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Apply routed ``max_tokens`` and reasoning reset to ``model_settings`` for model calls."""
    if max_tokens is None and not clear_reasoning:
        return args, kwargs
    if "model_settings" in kwargs:
        updated = dict(kwargs)
        updated["model_settings"] = _apply_max_tokens(
            updated["model_settings"], max_tokens, clear_reasoning=clear_reasoning,
        )
        return args, updated
    if len(args) >= 3:
        new_args = list(args)
        new_args[2] = _apply_max_tokens(new_args[2], max_tokens, clear_reasoning=clear_reasoning)
        return tuple(new_args), kwargs
    return args, kwargs


class _AsyncStream:
    """Async stream proxy that records receipts and dedup markers on completion, error after yield, or early close."""

    def __init__(
        self,
        start_fn: Callable[[], tuple[Any, Callable[..., None]]],
    ) -> None:
        self._start_fn = start_fn
        self._stream: Any = None
        self._finish_fn: Callable[..., None] | None = None
        self._usage: tuple[Any, Any] = (None, None)
        self._terminal_response: Any = None
        self._first_output_item: Any = None
        self._started = False
        self._yielded = False
        self._completed = False
        self._recorded = False
        self._closed = False

    def __aiter__(self) -> _AsyncStream:
        return self

    async def _ensure_started(self) -> Any:
        if self._closed:
            return None
        if not self._started:
            self._started = True
            raw, self._finish_fn = self._start_fn()
            if inspect.isawaitable(raw):
                raw = await raw
            stream = raw.__aiter__()
            if self._closed:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    await aclose()
                return None
            self._stream = stream
        return self._stream

    def _record_once(self, *, defer: bool = False) -> None:
        if self._recorded:
            return
        self._recorded = True
        if self._finish_fn is not None and (self._completed or self._yielded):
            if self._first_output_item is not None:
                self._finish_fn(self._usage, self._terminal_response, defer=defer,
                                first_output_item=self._first_output_item)
            else:
                self._finish_fn(self._usage, self._terminal_response, defer=defer)

    async def _close_inner(self) -> None:
        stream, self._stream = self._stream, None
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()

    async def __anext__(self) -> Any:
        if self._closed:
            raise StopAsyncIteration
        try:
            stream = await self._ensure_started()
            if stream is None:
                raise StopAsyncIteration
            event = await stream.__anext__()
            if self._closed:
                raise StopAsyncIteration
        except StopAsyncIteration:
            if not self._closed:
                self._completed = True
            self._closed = True
            self._record_once()
            raise
        except BaseException:
            self._closed = True
            try:
                await self._close_inner()
            except Exception:
                _LOG.warning("humax_overrides could not close stream after failure", exc_info=True)
            finally:
                try:
                    self._record_once()
                except Exception:
                    _LOG.warning("humax_overrides could not record call receipt after failure", exc_info=True)
            raise
        self._yielded = True
        self._usage = _stream_usage(event) or self._usage
        event_type = _field(event, "type")
        if self._first_output_item is None and event_type == "response.output_item.done":
            item = _field(event, "item")
            if item is not None:
                self._first_output_item = item
        if event_type == "response.completed":
            event_response = _field(event, "response")
            if event_response is not None:
                self._terminal_response = event_response
            self._completed = True
            self._record_once()
        return event

    async def aclose(self) -> None:
        self._closed = True
        try:
            await self._close_inner()
        finally:
            try:
                self._record_once()
            except Exception:
                _LOG.warning("humax_overrides could not record call receipt on close", exc_info=True)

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
    """Build the shared OpenAI Agents ``Model`` proxy base that records a receipt after each call."""

    class _ReceiptProxy(_model_base()):  # type: ignore[misc]
        def _target(self) -> tuple[Any, Resolved | NodeSettings, Mapping[str, Any]]:
            raise NotImplementedError

        def _active(self) -> Any:
            return self._target()[0]

        def _record_call(self, settings: Resolved | NodeSettings, *, tokens_in: int | None,
                         tokens_out: int | None, extra: Mapping[str, Any], context: Any = None) -> None:
            self._receipts._record_settings(settings, self._node, tokens_in=tokens_in, tokens_out=tokens_out,
                                            extra=extra, context=context)

        def __getattr__(self, name: str) -> Any:
            if name == "inner" or name.startswith("_"):
                raise AttributeError(name)
            return getattr(self._active(), name)

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            inner, settings, receipt_extra = self._target()
            call_args, call_kwargs = _with_model_settings(
                args, kwargs, settings.max_tokens, clear_reasoning=settings.reasoning_effort is None,
            )
            response = await inner.get_response(*call_args, **call_kwargs)
            try:
                tokens_in, tokens_out = _usage_counts(_field(response, "usage"))
                self._record_call(settings, tokens_in=tokens_in, tokens_out=tokens_out, extra=receipt_extra)
            except Exception:
                _LOG.warning("humax_overrides could not record call receipt", exc_info=True)
            _mark_proxy_recorded(self._receipts, "response", response)
            return response

        def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            def start() -> tuple[Any, Callable[..., None]]:
                inner, settings, receipt_extra = self._target()
                otel_context = _current_otel_context()
                input_items = args[1] if len(args) >= 2 else kwargs.get("input")
                pending_call = _bind_pending_call(self._receipts, input_items)
                call_args, call_kwargs = _with_model_settings(
                    args, kwargs, settings.max_tokens, clear_reasoning=settings.reasoning_effort is None,
                )

                def finish(usage: tuple[Any, Any], terminal_response: Any, *, defer: bool = False,
                           first_output_item: Any = None) -> None:
                    def commit() -> None:
                        try:
                            self._record_call(settings, tokens_in=usage[0], tokens_out=usage[1], extra=receipt_extra,
                                              context=otel_context)
                        except Exception:
                            _LOG.warning("humax_overrides could not record call receipt", exc_info=True)
                        is_empty_anon = False
                        if terminal_response is not None:
                            output = _field(terminal_response, "output")
                            has_output = isinstance(output, Sequence) and not isinstance(output, (str, bytes)) and bool(output)
                            if has_output:
                                _mark_proxy_recorded(self._receipts, "output_item", output[0])
                            elif first_output_item is not None:
                                _mark_proxy_recorded(self._receipts, "output_item", first_output_item)
                            else:
                                valid_id = _valid_response_id(terminal_response, "id", "response_id")
                                output_list = output if isinstance(output, list) else None
                                _mark_proxy_recorded(self._receipts, "empty_response",
                                                     (terminal_response, output_list, valid_id))
                                is_empty_anon = valid_id is None
                        released_input: Any = None
                        if pending_call is not None:
                            with _RECORDED_MARKERS_LOCK:
                                released_input, pending_call.input_items = pending_call.input_items, None
                                pending_call.bound = False
                                if terminal_response is not None:
                                    pending_call.state = "empty_anon" if is_empty_anon else "other"
                        del released_input

                    if defer:
                        self._receipts._defer(commit)
                    else:
                        commit()

                return inner.stream_response(*call_args, **call_kwargs), finish

            return _AsyncStream(start)

    return _ReceiptProxy


def _receipt_model(model: Any, receipts: CallReceipts, node: str, settings: Resolved | NodeSettings,
                   **extra: Any) -> Any:
    """Wrap an OpenAI Agents ``Model`` so each call adds a receipt for ``node`` to ``receipts``."""
    proxy_base = _receipt_proxy_class()

    class ReceiptModel(proxy_base):  # type: ignore[valid-type,misc]
        def __init__(self) -> None:
            self.inner = model
            self._receipts = receipts
            self._node = node

        @property
        def model(self) -> str:
            return settings.model_id

        def _target(self) -> tuple[Any, Resolved | NodeSettings, dict[str, Any]]:
            return self.inner, settings, extra

    return ReceiptModel()


def _require_routing(resolved: Resolved) -> Routing:
    if resolved.routing is None:
        raise OverrideError("This call has no routing. Pass routing to resolve, or send aq_overrides.routing.")
    return resolved.routing


async def _score(check: Callable[[Any], Any], result: Any) -> float | None:
    """The accept check's score of ``result``, or None when the check fails or gives no score from 0 to 1."""
    try:
        value = check(result)
        if inspect.isawaitable(value):
            value = await value
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) if 0 <= value <= 1 else None


async def _call_run(run_agent: Callable[[Any, Any], Any], model: Any, prompt: Any) -> Any:
    out = run_agent(model, prompt)
    return await out if inspect.isawaitable(out) else out


def stepdown_model(resolved: Resolved, receipts: CallReceipts, *,
                   model_factory: Callable[..., Any] | None = None, **extra: Any) -> Any:
    """Build an OpenAI Agents ``Model``-compatible proxy for ``strong_first_stepdown`` routing (v8).

    Starts on ``strong_model_id`` and checks :func:`stepdown_allowed` before each
    model call. Once a call completes on ``cheap_stepdown``, ``stepdown_turn`` is
    latched atomically at the receipt's ``aq.calls`` index and every later call
    of the request stays on ``cheap_model_id``.
    """
    routing = _require_routing(resolved)
    if routing.mode != STRONG_FIRST_STEPDOWN:
        raise OverrideError(
            "This call asks for cheap_first routing, and strong_first_stepdown runs only strong_first_stepdown."
        )
    proxy_base = _receipt_proxy_class()
    strong_settings = resolved.routed_settings(routing.strong_model_id)
    cheap_settings = resolved.routed_settings(routing.cheap_model_id)

    class StepdownModel(proxy_base):  # type: ignore[valid-type,misc]
        def __init__(self) -> None:
            self._receipts = receipts
            self._node = MAIN_NODE
            self._lock = threading.RLock()
            self._models: dict[bool, Any] = {}
            self._stepdown_turn: int | None = None

        @property
        def stepdown_turn(self) -> int | None:
            self._receipts._drain()
            with self._lock:
                return self._stepdown_turn

        @property
        def model(self) -> str:
            self._receipts._drain()
            with self._lock:
                return cheap_settings.model_id if self._stepdown_turn is not None else strong_settings.model_id

        def _model_for(self, strong: bool) -> Any:
            model = self._models.get(strong)
            if model is None:
                settings = strong_settings if strong else cheap_settings
                model = _build_model(settings, model_factory, extra)
                self._models[strong] = model
            return model

        def _set_turn(self, receipt: dict[str, Any]) -> None:
            if self._stepdown_turn is None:
                self._stepdown_turn = receipt["index"]
            receipt["stepdown_turn"] = self._stepdown_turn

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


async def cheap_first(resolved: Resolved, receipts: CallReceipts, run_agent: Callable[[Any, Any], Any], prompt: Any,
                      accept_checks: Mapping[str, Callable[[Any], Any]], *,
                      model_factory: Callable[..., Any] | None = None, **extra: Any) -> tuple[Any, RoutedAnswer]:
    """Answer with the cheap model, and escalate to the strong model when the accept check fails (v7).

    ``run_agent(model, prompt)`` runs the caller's agent with the wrapped
    ``Model`` proxy and ``prompt``. Every cheap-step call records
    ``routing_step="cheap"`` and ``escalated=False``; escalated strong calls
    record ``routing_step="strong"`` and ``escalated=True``.
    """
    routing = _require_routing(resolved)
    if routing.mode == STRONG_FIRST_STEPDOWN:
        raise OverrideError("This call asks for strong_first_stepdown routing, and cheap_first runs only cheap_first.")
    check = accept_checks.get(routing.accept_kind)  # type: ignore[arg-type]
    if check is None:
        raise OverrideError(f"The agent has no accept check named {routing.accept_kind}.")
    cheap = resolved.routed_settings(routing.cheap_model_id)
    cheap_model = _receipt_model(_build_model(cheap, model_factory, extra), receipts, MAIN_NODE, cheap,
                                 routing_step="cheap", escalated=False)
    try:
        result = await _call_run(run_agent, cheap_model, prompt)
        receipts._drain()
        score = await _score(check, result)
        if score is not None and score >= routing.threshold:  # type: ignore[operator]
            return result, RoutedAnswer(False, score, routing.cheap_model_id, routing.mode)
        strong = resolved.routed_settings(routing.strong_model_id)
        strong_model = _receipt_model(_build_model(strong, model_factory, extra), receipts, MAIN_NODE, strong,
                                      routing_step="strong", escalated=True)
        result = await _call_run(run_agent, strong_model, prompt)
        return result, RoutedAnswer(True, score, routing.strong_model_id, routing.mode)
    finally:
        receipts._drain()


async def strong_first_stepdown(resolved: Resolved, receipts: CallReceipts, run_agent: Callable[[Any, Any], Any],
                                  prompt: Any, *, model_factory: Callable[..., Any] | None = None,
                                  **extra: Any) -> tuple[Any, RoutedAnswer]:
    """Start on the strong model and step down to the cheap model when :func:`stepdown_allowed` allows (v8).

    ``run_agent(model, prompt)`` receives the :func:`stepdown_model` proxy and
    ``prompt``. Every receipt records ``routing_mode="strong_first_stepdown"``,
    ``routing_step`` and either ``stepdown_reason`` or ``stepdown_turn``.
    """
    proxy = stepdown_model(resolved, receipts, model_factory=model_factory, **extra)
    routing = _require_routing(resolved)
    result = await _call_run(run_agent, proxy, prompt)
    calls = receipts.receipts()
    answered_by = calls[-1]["model_id"] if calls else routing.strong_model_id
    return result, RoutedAnswer(False, None, answered_by, routing.mode, pin_strong=routing.pin_strong,
                                stepdown_turn=proxy.stepdown_turn)


async def route(resolved: Resolved, receipts: CallReceipts, run_agent: Callable[[Any, Any], Any], prompt: Any,
                accept_checks: Mapping[str, Callable[[Any], Any]] | None = None, *,
                model_factory: Callable[..., Any] | None = None, **extra: Any) -> tuple[Any, RoutedAnswer]:
    """Run either :func:`cheap_first` or :func:`strong_first_stepdown` according to ``resolved.routing``."""
    routing = _require_routing(resolved)
    if routing.mode == STRONG_FIRST_STEPDOWN:
        return await strong_first_stepdown(resolved, receipts, run_agent, prompt,
                                           model_factory=model_factory, **extra)
    return await cheap_first(resolved, receipts, run_agent, prompt, accept_checks or {},
                             model_factory=model_factory, **extra)
