"""Opt-in Humax OS prompt, model and inference overrides for Strands, LangGraph and OpenAI Agents SDK agents.

Implements the agent side of the Humax OS override contract. The agent reads
``aq_overrides`` from the request payload, uses it for that call only, records
what it used as span attributes and returns an ``aq`` object next to its answer.

Overrides are applied only when the deployment sets ``AQ_NON_PRODUCTION`` to a
true value. Without it the agent ignores them and says so in the ``aq`` object.

A describe request (``{"aq_describe": true}``) asks the agent for its current
system prompt, default model, allowed override models, contract version and
supported keys, so Humax OS can show them before a change. It is answered under
the same flag and never calls a model.

Contract version 3 adds ``max_tokens`` and ``reasoning_effort``. By default
the helper turns ``reasoning_effort`` into the Bedrock field of the model's
family and refuses a model without reasoning, or settings Bedrock rejects
with it. With ``provider="openai"`` it checks the rules of OpenAI models
instead, and ``provider="auto"`` picks the rules from the model ID. The
adapters in ``humax_overrides.langgraph`` and ``humax_overrides.openai_agents``
apply a resolved override in those frameworks.

Contract version 4 adds an approved caller-context selector. The host must
provide a trusted caller, an explicit bounded principal mapping and its normal
context resolver, then use the resolved context in its authorization path.

Contract version 5 adds pinned skills from an explicit host-owned catalog.
Selection is separate from verified loading and trigger coverage.

Contract version 6 adds ``nodes``: a model, max tokens and reasoning effort
per named in-process node, such as a subagent that runs inside the same
agent. The agent declares its nodes, so an unknown node name is refused. A
receipt per model call (``aq.calls``) says which node called which model and
how many tokens it used, so AQ can check every call and price the answer.
``aq_overrides.strands`` wraps a Strands model so it records them.

Contract version 7 adds cheap-first ``routing``. Version 8 adds the routing
mode ``strong_first_stepdown``: start on the strong model and step down to
the cheap one when :func:`stepdown_allowed` says so.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import re
import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

ENV_TRACING_DISABLED = "HUMAX_TRACING_DISABLED"
_LEGACY_TRACING_DISABLED_ENV = "AQ_TRACING_DISABLED"
_TRUE = {"1", "true", "yes", "on"}


def tracing_disabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``HUMAX_TRACING_DISABLED`` (or legacy ``AQ_TRACING_DISABLED``) is set to a truthy value."""
    values = os.environ if env is None else env
    raw = values.get(ENV_TRACING_DISABLED)
    if raw is None or not raw.strip():
        raw = values.get(_LEGACY_TRACING_DISABLED_ENV, "")
    return raw.strip().lower() in _TRUE


from .fail_open import (  # noqa: E402
    DEFAULT_CONNECT_TIMEOUT_S, DEFAULT_COOLDOWN_S, DEFAULT_FAILURE_THRESHOLD, ENV_PROXY_URL, ENV_ROUTING,
    ROUTE_FALLBACK_REASON_ATTR, ROUTE_PATH_ATTR, AsyncFailOpenTransport, BreakerTicket, CircuitBreaker,
    FailOpenTransport, RouteEvent, acall_with_fail_open, call_with_fail_open, get_circuit_breaker,
    get_route_metadata, normalize_proxy_origin, reset_circuit_breakers, wrap_fail_open,
)
from .skills import Skill, select_skills  # noqa: E402

__all__ = [
    "ALLOWED_KEYS",
    "CallReceipts",
    "CONTRACT_VERSION",
    "DESCRIBE_KEY",
    "DESCRIBE_SPAN_ATTR",
    "ENV_FLAG",
    "ENV_TRACING_DISABLED",
    "LEGACY_OVERRIDE_ATTR_PREFIX",
    "MAX_SYSTEM_PROMPT_CHARS",
    "MAX_TOKENS_LIMIT",
    "Node",
    "MAIN_NODE",
    "NODE_KEYS",
    "NodeSettings",
    "OVERRIDE_ATTR_PREFIX",
    "OverrideError",
    "PROVIDERS",
    "REASONING_EFFORTS",
    "Resolved",
    "ROUTING_KEYS",
    "ROUTING_MODES",
    "RoutedAnswer",
    "Routing",
    "STEPDOWN_KEYS",
    "Skill",
    "StepdownDecision",
    "anthropic_reasoning_params",
    "describe",
    "get_override_attribute",
    "openai_reasoning_check",
    "overrides_enabled",
    "provider_of",
    "reasoning_request_fields",
    "record_span_attributes",
    "resolve",
    "respond",
    "sha256",
    "stepdown_allowed",
    "tracing_disabled",
    "AsyncFailOpenTransport", "BreakerTicket", "CircuitBreaker", "DEFAULT_CONNECT_TIMEOUT_S",
    "DEFAULT_COOLDOWN_S", "DEFAULT_FAILURE_THRESHOLD", "ENV_PROXY_URL", "ENV_ROUTING",
    "FailOpenTransport", "ROUTE_FALLBACK_REASON_ATTR", "ROUTE_PATH_ATTR", "RouteEvent",
    "acall_with_fail_open", "call_with_fail_open", "get_circuit_breaker", "get_route_metadata",
    "normalize_proxy_origin", "reset_circuit_breakers", "wrap_fail_open",
]

ENV_FLAG = "AQ_NON_PRODUCTION"
OVERRIDE_ATTR_PREFIX = "humax.override."
LEGACY_OVERRIDE_ATTR_PREFIX = "aq.override."
DESCRIBE_KEY = "aq_describe"
DESCRIBE_SPAN_ATTR = "aq.describe"
CONTRACT_VERSION = 8
ALLOWED_KEYS = frozenset({"system_prompt", "model_id", "max_tokens", "reasoning_effort", "caller_context", "skills",
                          "nodes", "routing"})
# The settings ``aq_overrides.routing`` takes: version 7 cheap first, and version 8 the mode and the step-down.
ROUTING_KEYS = frozenset({"cheap_model_id", "strong_model_id", "accept", "mode", "stepdown", "pin_strong"})
CHEAP_FIRST, STRONG_FIRST_STEPDOWN = "cheap_first", "strong_first_stepdown"
ROUTING_MODES = (CHEAP_FIRST, STRONG_FIRST_STEPDOWN)
# The step-down guard in ``aq_overrides.routing.stepdown`` (contract version 8).
STEPDOWN_KEYS = frozenset({"min_turn", "max_prefix_tokens"})
_ACCEPT_KIND = re.compile(r"[a-z][a-z0-9_]{0,39}\Z")
# The settings one node takes in ``aq_overrides.nodes``.
NODE_KEYS = frozenset({"model_id", "max_tokens", "reasoning_effort"})
# The node name of the agent's own model in call receipts. A declared node cannot take it.
MAIN_NODE = "agent"
_NODE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_CONTEXT_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
MAX_SYSTEM_PROMPT_CHARS = 20_000
MAX_TOKENS_LIMIT = 64_000
REASONING_EFFORTS = ("low", "medium", "high")

# Bedrock model families with reasoning, by foundation model ID. Sources: the
# Amazon Nova 2 extended thinking guide and the Bedrock guides for Claude
# extended thinking and adaptive thinking.
NOVA_REASONING_MODELS = frozenset({"amazon.nova-2-lite-v1:0"})
CLAUDE_ADAPTIVE_MODELS = frozenset({
    "anthropic.claude-sonnet-4-6", "anthropic.claude-opus-4-6-v1", "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-4-8", "anthropic.claude-opus-5", "anthropic.claude-sonnet-5",
    "anthropic.claude-fable-5", "anthropic.claude-mythos-5", "anthropic.claude-fable-5-1",
    "anthropic.claude-mythos-5-1", "anthropic.claude-opus-5-5", "anthropic.claude-sonnet-5-5",
    "anthropic.claude-haiku-5-5", "anthropic.claude-opus-5-6", "anthropic.claude-sonnet-5-6",
    "anthropic.claude-fable-5-2", "anthropic.claude-mythos-5-2",
})
CLAUDE_BUDGET_MODELS = frozenset({
    "anthropic.claude-3-7-sonnet-20250219-v1:0", "anthropic.claude-sonnet-4-20250514-v1:0",
    "anthropic.claude-opus-4-20250514-v1:0", "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "anthropic.claude-opus-4-5-20251101-v1:0", "anthropic.claude-haiku-4-5-20251001-v1:0",
})
# Thinking budget per effort for Claude models that take ``budget_tokens``.
# 1,024 is the Bedrock minimum. The other two are AQ's choice.
CLAUDE_BUDGET_TOKENS = {"low": 1_024, "medium": 4_096, "high": 16_384}
_PROFILE_PREFIX = re.compile(r"^(eu|us|apac|global|jp|au|ca|us-gov)\.")

# Providers whose reasoning rules the helper knows. ``resolve`` also takes
# ``"auto"``, which picks one from the model ID.
PROVIDERS = ("bedrock", "openai", "anthropic")
# Provider prefixes as LangChain's init_chat_model ("openai:gpt-4.1-mini") and
# the OpenAI Agents SDK ("openai/gpt-4.1-mini") write them.
_PROVIDER_PREFIXES = {"openai": "openai", "azure_openai": "openai", "bedrock": "bedrock",
                      "bedrock_converse": "bedrock"}
_PREFIXED = re.compile(r"^([a-z][a-z0-9_]*)[:/](.+)$")
# OpenAI models that take no reasoning effort, and models that do. Matched on
# the start of the model name, so dated versions match too. Any other name,
# such as an Azure OpenAI deployment name, is passed through unchecked.
_OPENAI_NO_EFFORT = re.compile(r"^(gpt-4o|gpt-4\.1|gpt-4(-|$)|gpt-3\.5|chatgpt-|o1-mini|o1-preview|gpt-5(\.\d+)?-chat)")
_OPENAI_REASONING = re.compile(r"^(o\d|gpt-5|codex-)")
_OPENAI_NAME = re.compile(r"^(gpt-|o\d|chatgpt-|codex-)")


class OverrideError(ValueError):
    """The request carried an ``aq_overrides`` value the agent cannot use."""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def reasoning_request_fields(
    model_id: str,
    effort: str,
    *,
    max_tokens: int | None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> dict[str, Any]:
    """The Bedrock ``additionalModelRequestFields`` that apply ``effort`` to ``model_id``.

    ``max_tokens``, ``temperature`` and ``top_p`` are what the call will send
    with it. Raises :class:`OverrideError` for a model without reasoning and
    for a setting Bedrock rejects together with reasoning, so the two are
    never sent together.
    """
    if effort not in REASONING_EFFORTS:
        raise OverrideError("aq_overrides.reasoning_effort must be low, medium or high.")
    base = _PROFILE_PREFIX.sub("", model_id)
    sampling = [name for name, value in (("temperature", temperature), ("top_p", top_p)) if value is not None]
    if base in NOVA_REASONING_MODELS:
        if effort == "high":
            fixed = sampling + (["max_tokens"] if max_tokens is not None else [])
            if fixed:
                raise OverrideError(
                    f"Bedrock rejects {' and '.join(fixed)} with high reasoning effort on {model_id}. "
                    "This agent sets them, so it cannot run high effort. Use low or medium, or remove them "
                    "from the agent's model settings.")
        return {"reasoningConfig": {"type": "enabled", "maxReasoningEffort": effort}}
    if base in CLAUDE_ADAPTIVE_MODELS or base in CLAUDE_BUDGET_MODELS:
        return _claude_thinking(model_id, effort, adaptive=base in CLAUDE_ADAPTIVE_MODELS, max_tokens=max_tokens,
                                sampling=sampling, service="Bedrock")
    raise OverrideError(f"Model {model_id} does not support reasoning_effort. Leave it out for this model.")


def _claude_thinking(model_id: str, effort: str, *, adaptive: bool, max_tokens: int | None, sampling: list[str],
                     service: str) -> dict[str, Any]:
    """The thinking fields of a Claude model, the same in Bedrock and in the Claude API request body."""
    if sampling:
        raise OverrideError(
            f"{service} rejects {' and '.join(sampling)} while thinking is on for {model_id}. "
            "This agent sets them, so it cannot run with reasoning_effort. Remove them from the "
            "agent's model settings to use reasoning_effort.")
    if adaptive:
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
    budget = CLAUDE_BUDGET_TOKENS[effort]
    if max_tokens is None or max_tokens <= budget:
        raise OverrideError(
            f"{model_id} thinks with a budget of {budget} tokens at {effort} effort, and {service} needs "
            f"max_tokens above it. Send max_tokens of at least {budget + 1}.")
    return {"thinking": {"type": "enabled", "budget_tokens": budget}}


# A Claude model name without its cloud prefix and version: "eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
# "claude-sonnet-4-5@20250929" and "claude-sonnet-4-5-20250929" are all "claude-sonnet-4-5".
_CLAUDE_VERSION = re.compile(r"(@\d{8}|-\d{8}(-v\d+(:\d+)?)?|-v\d+(:\d+)?|-latest)$")


def _claude_family(model_id: str) -> str:
    name = _PROFILE_PREFIX.sub("", model_id)
    name = name[len("anthropic."):] if name.startswith("anthropic.") else name
    return _CLAUDE_VERSION.sub("", name)


_CLAUDE_ADAPTIVE_FAMILIES = frozenset(_claude_family(m) for m in CLAUDE_ADAPTIVE_MODELS)
_CLAUDE_BUDGET_FAMILIES = frozenset(_claude_family(m) for m in CLAUDE_BUDGET_MODELS)


def anthropic_reasoning_params(
    model_id: str,
    effort: str,
    *,
    max_tokens: int | None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> dict[str, Any]:
    """The Anthropic SDK request fields that apply ``effort`` to ``model_id``: ``thinking`` and ``output_config``.

    Takes the model names of every Anthropic SDK client: the Claude API
    (``claude-sonnet-4-5``), Vertex AI (``claude-sonnet-4-5@20250929``) and
    Bedrock (``eu.anthropic.claude-sonnet-4-5-20250929-v1:0``). The families
    and rules are those of :func:`reasoning_request_fields`. A model without
    reasoning, or a setting the provider rejects with it, raises :class:`OverrideError`.
    """
    if effort not in REASONING_EFFORTS:
        raise OverrideError("aq_overrides.reasoning_effort must be low, medium or high.")
    family = _claude_family(model_id)
    if family not in _CLAUDE_ADAPTIVE_FAMILIES | _CLAUDE_BUDGET_FAMILIES and family.endswith("-0"):
        family = family[:-2]  # the "claude-sonnet-4-0" alias
    if family not in _CLAUDE_ADAPTIVE_FAMILIES | _CLAUDE_BUDGET_FAMILIES:
        raise OverrideError(f"Model {model_id} does not support reasoning_effort. Leave it out for this model.")
    sampling = [name for name, value in (("temperature", temperature), ("top_p", top_p)) if value is not None]
    return _claude_thinking(model_id, effort, adaptive=family in _CLAUDE_ADAPTIVE_FAMILIES, max_tokens=max_tokens,
                            sampling=sampling, service="The Claude API")


def provider_of(model_id: str) -> tuple[str, str]:
    """The provider and the bare model name of ``model_id``.

    ``"openai:gpt-4.1-mini"`` and ``"openai/gpt-4.1-mini"`` give
    ``("openai", "gpt-4.1-mini")``. ``"bedrock_converse:eu.amazon.nova-lite-v1:0"``
    gives ``("bedrock", "eu.amazon.nova-lite-v1:0")``. A prefix the helper does
    not know, such as ``anthropic:`` or ``litellm/``, gives ``"other"``. A bare
    name that looks like an OpenAI model (``gpt-``, ``o3`` and so on) is
    ``"openai"``. Anything else, such as a Bedrock model ID or ARN, is ``"bedrock"``.
    """
    match = _PREFIXED.match(model_id)
    if match and match.group(1) != "arn":
        return _PROVIDER_PREFIXES.get(match.group(1), "other"), match.group(2)
    return ("openai" if _OPENAI_NAME.match(model_id) else "bedrock"), model_id


def openai_reasoning_check(
    model_id: str,
    effort: str,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
) -> None:
    """Refuse ``effort`` on an OpenAI model that cannot take it with these settings.

    OpenAI takes reasoning effort as a request parameter, so there is no field
    to build. A model known to have no reasoning effort (GPT-4o, GPT-4.1 and
    older, the chat variants) is refused. A reasoning model (o-series, GPT-5)
    is refused when the agent sets temperature or top_p, which OpenAI rejects
    with reasoning. Any other name, such as an Azure deployment name, passes,
    and the provider answers for it.
    """
    if effort not in REASONING_EFFORTS:
        raise OverrideError("aq_overrides.reasoning_effort must be low, medium or high.")
    _, name = provider_of(model_id)
    if _OPENAI_NO_EFFORT.match(name):
        raise OverrideError(f"Model {model_id} does not support reasoning_effort. Leave it out for this model.")
    sampling = [n for n, value in (("temperature", temperature), ("top_p", top_p)) if value is not None]
    if _OPENAI_REASONING.match(name) and sampling:
        raise OverrideError(
            f"OpenAI rejects {' and '.join(sampling)} with reasoning on {model_id}. This agent sets them, "
            "so it cannot run with reasoning_effort. Remove them from the agent's model settings to use it.")


def overrides_enabled(env: Mapping[str, str] | None = None) -> bool:
    value = (os.environ if env is None else env).get(ENV_FLAG, "")
    return value.strip().lower() in _TRUE


def _model_kwargs(settings: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"model_id": settings.model_id}
    for name in ("max_tokens", "temperature", "top_p"):
        if getattr(settings, name) is not None:
            out[name] = getattr(settings, name)
    if settings.additional_request_fields:
        out["additional_request_fields"] = dict(settings.additional_request_fields)
    return out


@dataclass(frozen=True)
class Node:
    """The agent's own model settings for one named in-process node, such as a subagent.

    ``max_tokens``, ``temperature`` and ``top_p`` are ``None`` when the node
    leaves them to the provider. AQ never overrides temperature or top_p.
    """

    model_id: str
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None


@dataclass(frozen=True)
class NodeSettings:
    """The model and inference settings one node uses for this call.

    It has the same model fields as :class:`Resolved`, so the framework
    adapters build a node's model from it the same way.
    """

    name: str
    model_id: str
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    additional_request_fields: Mapping[str, Any] | None = None
    provider: str = "bedrock"
    overrides_applied: bool = False

    def aq(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "max_tokens": self.max_tokens, "reasoning_effort": self.reasoning_effort,
                "overrides_applied": self.overrides_applied}

    def bedrock_model_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for Strands ``BedrockModel``: the node's model and its inference settings."""
        return _model_kwargs(self)


def _whole(value: Any, low: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= low


@dataclass(frozen=True)
class Routing:
    """How one call routes between a cheap and a strong model (contract versions 7 and 8).

    ``mode`` ``None`` or ``cheap_first`` (version 7): cheap first, then the
    strong model when the accept check fails. ``accept_kind`` names one of the
    agent's accept checks, and an answer is accepted when the check's score is
    at least ``threshold``. ``None`` means no mode was named, so the echo stays
    as in version 7.

    ``strong_first_stepdown`` (version 8): strong first, then the cheap model
    from the first call :func:`stepdown_allowed` allows. It takes ``min_turn``
    and ``max_prefix_tokens`` and no accept check. ``pin_strong`` keeps every
    call on the strong model.
    """

    cheap_model_id: str
    strong_model_id: str
    accept_kind: str | None = None
    threshold: float | None = None
    mode: str | None = None
    min_turn: int | None = None
    max_prefix_tokens: int | None = None
    pin_strong: bool = False

    def __post_init__(self) -> None:
        # The agent's own routing: a bad one is the agent's bug, so it raises ValueError.
        if self.mode not in (None, *ROUTING_MODES):
            raise ValueError("Routing mode must be cheap_first or strong_first_stepdown.")
        if self.mode == STRONG_FIRST_STEPDOWN:
            if (self.accept_kind is not None or self.threshold is not None or not _whole(self.min_turn, 0)
                    or not _whole(self.max_prefix_tokens, 1) or not isinstance(self.pin_strong, bool)):
                raise ValueError("A strong_first_stepdown Routing takes min_turn of 0 or more, max_prefix_tokens "
                                 "of 1 or more, pin_strong true or false, and no accept check.")
        elif (self.accept_kind is None or self.threshold is None or self.min_turn is not None
              or self.max_prefix_tokens is not None or self.pin_strong is not False):
            raise ValueError("A cheap_first Routing takes accept_kind and threshold, and no step-down setting.")

    def aq(self) -> dict[str, Any]:
        out: dict[str, Any] = {"cheap_model_id": self.cheap_model_id, "strong_model_id": self.strong_model_id}
        if self.accept_kind is not None:
            out["accept"] = {"kind": self.accept_kind, "threshold": self.threshold}
        if self.mode is not None:
            out.update(routing_mode=self.mode, pin_strong=self.pin_strong)
        if self.mode == STRONG_FIRST_STEPDOWN:
            out["stepdown"] = {"min_turn": self.min_turn, "max_prefix_tokens": self.max_prefix_tokens}
        return out


@dataclass(frozen=True)
class RoutedAnswer:
    """How one answer was routed: the accept score of the cheap answer and whether it went to the strong model.

    ``accept_score`` is ``None`` when the check failed to give a score. The
    answer then escalated, because an unchecked cheap answer is never accepted.
    ``model_id`` is the model of the answer's last call.

    Version 8: set ``routing_mode`` to ``resolved.routing.mode`` when it is not
    ``None``, and the echo adds ``routing_mode`` and ``stepdown_turn``.
    ``stepdown_turn`` is the ``aq.calls`` index of the first cheap call of a
    step-down, or ``None`` when every call stayed strong. A step-down never
    escalates and has no accept score. ``pin_strong`` left as ``None`` keeps the
    setting's own ``pin_strong`` in the echo.
    """

    escalated: bool
    accept_score: float | None
    model_id: str
    routing_mode: str | None = None
    pin_strong: bool | None = None
    stepdown_turn: int | None = None

    def aq(self) -> dict[str, Any]:
        out = {"escalated": self.escalated, "accept_score": self.accept_score, "answered_by": self.model_id}
        if self.routing_mode is not None:
            out.update(routing_mode=self.routing_mode, stepdown_turn=self.stepdown_turn)
        if self.routing_mode is not None and self.pin_strong is not None:
            out["pin_strong"] = self.pin_strong
        return out


class StepdownDecision(NamedTuple):
    """What :func:`stepdown_allowed` decided for one model call (contract version 8)."""

    allowed: bool
    # Why the call stays strong: pin_strong, min_turn, unknown_tokens or max_prefix_tokens. None when allowed.
    reason: str | None

    @property
    def routing_step(self) -> str:
        """The call's ``routing_step`` receipt value: cheap_stepdown, strong_pinned or strong_prefix."""
        if self.allowed:
            return "cheap_stepdown"
        return "strong_pinned" if self.reason == "pin_strong" else "strong_prefix"


def stepdown_allowed(index: int, previous_call_tokens: int | None, routing: Routing) -> StepdownDecision:
    """Whether model call ``index`` may step down to the cheap model (contract version 8).

    ``index`` is the call's 0-based ``aq.calls`` index: it counts every model
    call of the request, node calls too. ``previous_call_tokens`` is
    ``tokens_in + tokens_out`` from the receipt of call ``index - 1``, or
    ``None`` when either is unknown. Call 0 has no previous call, so its prefix
    is 0. A pinned routing, a call before ``min_turn``, unknown tokens and a
    prefix above ``max_prefix_tokens`` all keep the call on the strong model.

    It is pure, so every adapter uses it the same way: ask before each call
    until it allows the step-down, then keep every later call of the request on
    the cheap model. Record ``decision.routing_step`` on the call's receipt, and
    ``stepdown_reason=decision.reason`` when the call stays strong.
    """
    if routing.mode != STRONG_FIRST_STEPDOWN:
        raise ValueError("stepdown_allowed needs a strong_first_stepdown routing.")
    if not _whole(index, 0):
        raise ValueError("index must be a whole number of 0 or more.")
    if routing.pin_strong:
        return StepdownDecision(False, "pin_strong")
    if index < routing.min_turn:  # type: ignore[operator]
        return StepdownDecision(False, "min_turn")
    if index == 0:
        return StepdownDecision(True, None)
    if _count(previous_call_tokens) is None:
        return StepdownDecision(False, "unknown_tokens")
    if previous_call_tokens > routing.max_prefix_tokens:  # type: ignore[operator]
        return StepdownDecision(False, "max_prefix_tokens")
    return StepdownDecision(True, None)


class CallReceipts:
    """The receipt of every model call in one answer, in call order (contract version 6).

    Record one receipt per model call with :meth:`record`, then pass the
    receipts to :func:`respond`. AQ reads them from ``aq.calls`` to check
    which model each node used and to price the answer. A call that reports
    no token counts is recorded with ``None``, so AQ shows its cost as unknown
    rather than zero. Safe to use from several threads.
    """

    def __init__(self) -> None:
        self._calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        # Lock order: _drain_lock -> StepdownModel._lock -> _lock -> _RECORDED_MARKERS_LOCK.
        self._drain_lock = threading.Lock()
        self._pending: deque[Callable[[], None]] = deque()
        self._draining = threading.local()

    def _is_draining(self) -> bool:
        return bool(getattr(self._draining, "active", False))

    def _defer(self, callback: Callable[[], None]) -> None:
        """Queue a deferred recording callback without acquiring any lock (safe from ``__del__``)."""
        self._pending.append(callback)

    def _drain(self) -> None:
        """Run queued deferred callbacks iteratively outside ``_lock`` and serialized across threads."""
        if self._is_draining():
            return
        with self._drain_lock:
            self._draining.active = True
            try:
                while True:
                    try:
                        callback = self._pending.popleft()
                    except IndexError:
                        break
                    try:
                        callback()
                    except Exception:
                        logging.getLogger("humax_overrides").warning(
                            "humax_overrides could not flush deferred call receipt", exc_info=True,
                        )
            finally:
                self._draining.active = False

    def _snapshot(self) -> tuple[list[dict[str, Any]], bool]:
        """Return ``(receipts_copy, has_pending)`` under ``_lock`` without draining."""
        with self._lock:
            return [dict(c) for c in self._calls], bool(self._pending)

    def _record(self, node: str, model_id: str, *, tokens_in: int | None, tokens_out: int | None,
                max_tokens: int | None = None, reasoning_effort: str | None = None, span: Any = None,
                on_index: Callable[[dict[str, Any]], None] | None = None,
                extra: Mapping[str, Any] | None = None, context: Any = None,
                drain: bool = True) -> dict[str, Any]:
        if not isinstance(node, str) or not node or not isinstance(model_id, str) or not model_id:
            raise ValueError("A call receipt needs a node name and a model ID.")
        receipt: dict[str, Any] = {"node": node, "model_id": model_id, "tokens_in": _count(tokens_in),
                                   "tokens_out": _count(tokens_out), "max_tokens": max_tokens,
                                   "reasoning_effort": reasoning_effort}
        if extra:
            receipt.update(extra)
        if drain:
            self._drain()
        with self._lock:
            receipt["index"] = len(self._calls)
            if on_index is not None:
                on_index(receipt)
            self._calls.append(receipt)
        _set_call_attributes(receipt, span, context=context)
        return receipt

    def record(self, node: str, model_id: str, *, tokens_in: int | None, tokens_out: int | None,
               max_tokens: int | None = None, reasoning_effort: str | None = None, span: Any = None,
               **extra: Any) -> dict[str, Any]:
        """Add one model call. ``extra`` holds more JSON values for the receipt.

        The receipt's ``aq.call.*`` attributes go on ``span``. Without a span
        they go on a new ``aq.model_call`` span under the current one, when
        OpenTelemetry is installed, so each call has its own span.
        """
        return self._record(node, model_id, tokens_in=tokens_in, tokens_out=tokens_out, max_tokens=max_tokens,
                            reasoning_effort=reasoning_effort, span=span, extra=extra)

    def _record_settings(self, settings: Resolved | NodeSettings, node: str, *, tokens_in: int | None,
                         tokens_out: int | None, span: Any = None,
                         on_index: Callable[[dict[str, Any]], None] | None = None,
                         extra: Mapping[str, Any] | None = None, context: Any = None,
                         drain: bool = True) -> dict[str, Any]:
        return self._record(node, settings.model_id, tokens_in=tokens_in, tokens_out=tokens_out,
                            max_tokens=settings.max_tokens, reasoning_effort=settings.reasoning_effort, span=span,
                            on_index=on_index, extra=extra, context=context, drain=drain)

    def record_settings(self, settings: Resolved | NodeSettings, node: str, *, tokens_in: int | None,
                        tokens_out: int | None, span: Any = None, **extra: Any) -> dict[str, Any]:
        """:meth:`record` with the model, max tokens and reasoning effort of ``settings``."""
        return self._record_settings(settings, node, tokens_in=tokens_in, tokens_out=tokens_out, span=span,
                                     extra=extra)

    def receipts(self) -> list[dict[str, Any]]:
        while True:
            self._drain()
            snapshot, has_pending = self._snapshot()
            if not has_pending or self._is_draining():
                return snapshot

    def __len__(self) -> int:
        while True:
            self._drain()
            with self._lock:
                count = len(self._calls)
                if not self._pending or self._is_draining():
                    return count


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _current_otel_context() -> Any:
    """Return the active OpenTelemetry context, or None if OpenTelemetry is not installed."""
    try:
        from opentelemetry import context as otel_context
    except ImportError:
        return None
    return otel_context.get_current()


def _set_call_attributes(receipt: Mapping[str, Any], span: Any, *, context: Any = None) -> None:
    if tracing_disabled():
        return
    attributes = {"aq.call.index": receipt["index"], "aq.call.node": receipt["node"],
                  "aq.call.model_id": receipt["model_id"]}
    for key in ("tokens_in", "tokens_out", "max_tokens", "reasoning_effort"):
        if receipt.get(key) is not None:
            attributes[f"aq.call.{key}"] = receipt[key]
    # Cheap-first routing (contract version 7): which step of the route the call was, and whether it escalated.
    if isinstance(receipt.get("routing_step"), str):
        attributes["aq.call.routing_step"] = receipt["routing_step"]
    if isinstance(receipt.get("escalated"), bool):
        attributes["aq.call.escalated"] = receipt["escalated"]
    # Step-down routing (contract version 8): the mode, the first cheap call, and why a call stayed strong.
    for key in ("routing_mode", "stepdown_reason"):
        if isinstance(receipt.get(key), str):
            attributes[f"aq.call.{key}"] = receipt[key]
    if _count(receipt.get("stepdown_turn")) is not None:
        attributes["aq.call.stepdown_turn"] = receipt["stepdown_turn"]
    if span is not None:
        for key, value in attributes.items():
            span.set_attribute(key, value)
        return
    try:
        from opentelemetry import trace
    except ImportError:
        return
    tracer = trace.get_tracer("humax_overrides")
    cm = (tracer.start_as_current_span("aq.model_call") if context is None
          else tracer.start_as_current_span("aq.model_call", context=context))
    with cm as own:
        for key, value in attributes.items():
            own.set_attribute(key, value)


@dataclass(frozen=True)
class Resolved:
    """The prompt, model and inference settings one call uses, and whether overrides changed them.

    ``temperature`` and ``top_p`` are the agent's own settings. AQ never
    overrides them. ``additional_request_fields`` carries the Bedrock reasoning
    field. ``provider`` is whose rules were checked: ``bedrock``, ``openai`` or
    ``other``. The framework adapters use it to pick the model class.
    """

    system_prompt: str
    model_id: str
    overrides_applied: bool = False
    overrides_ignored: bool = False
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    additional_request_fields: Mapping[str, Any] | None = None
    provider: str = "bedrock"
    # Host-owned authorization context. Never serialize it or include it in repr.
    effective_context: Any = field(default=None, repr=False, compare=False)
    caller_context_ref: str | None = None
    caller_context_status: str | None = None
    skills: tuple[Skill, ...] | None = field(default=None, repr=False)
    # The settings of each declared node for this call. None when the agent declares no nodes.
    nodes: Mapping[str, NodeSettings] | None = None
    # Cheap-first routing for this call (contract version 7). None when the agent does not route.
    routing: Routing | None = None
    routing_applied: bool = False
    system_prompt_overridden: bool = field(default=False, repr=False, compare=False)
    max_tokens_overridden: bool = field(default=False, repr=False, compare=False)
    _auto_provider: bool = field(default=False, repr=False, compare=False)

    @property
    def system_prompt_sha256(self) -> str:
        return sha256(self.system_prompt)

    def node(self, name: str) -> NodeSettings:
        """The settings node ``name`` uses for this call. Raises ``KeyError`` for an undeclared node."""
        if not self.nodes or name not in self.nodes:
            raise KeyError(f"{name!r} is not a node passed to resolve(nodes=...).")
        return self.nodes[name]

    def aq(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model_id": self.model_id,
            "system_prompt_sha256": self.system_prompt_sha256,
            "overrides_applied": self.overrides_applied,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
        }
        if self.overrides_ignored:
            out["overrides_ignored"] = f"{ENV_FLAG} is not set on this deployment"
        if self.caller_context_status == "resolved":
            out["caller_context"] = {"version": 1, "identity_ref": self.caller_context_ref, "status": "resolved"}
        elif self.caller_context_status == "ignored":
            out["caller_context"] = {"status": "ignored", "reason": "non_production_disabled"}
        if self.skills is not None:
            out["skills"] = [skill.pin() for skill in self.skills]
        if self.nodes is not None:
            out["nodes"] = {name: node.aq() for name, node in sorted(self.nodes.items())}
        if self.routing is not None:
            out["routing"] = {**self.routing.aq(), "overrides_applied": self.routing_applied}
        return out

    def span_attributes(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            f"{OVERRIDE_ATTR_PREFIX}model_id": self.model_id,
            f"{OVERRIDE_ATTR_PREFIX}system_prompt_sha256": self.system_prompt_sha256,
            f"{OVERRIDE_ATTR_PREFIX}applied": self.overrides_applied,
            f"{OVERRIDE_ATTR_PREFIX}ignored": self.overrides_ignored,
        }
        if self.max_tokens is not None:
            out[f"{OVERRIDE_ATTR_PREFIX}max_tokens"] = self.max_tokens
        if self.reasoning_effort is not None:
            out[f"{OVERRIDE_ATTR_PREFIX}reasoning_effort"] = self.reasoning_effort
        if self.caller_context_status is not None:
            out["aq.caller_context.status"] = self.caller_context_status
        if self.caller_context_status == "resolved":
            out["aq.caller_context.version"] = 1
            out["aq.caller_context.identity_ref"] = self.caller_context_ref
        if self.skills is not None:
            out[f"{OVERRIDE_ATTR_PREFIX}skills"] = json.dumps([s.pin() for s in self.skills], separators=(",", ":"))
            out["aq.skills.catalog"] = json.dumps([s.receipt() for s in self.skills], separators=(",", ":"))
        if self.nodes is not None:
            out[f"{OVERRIDE_ATTR_PREFIX}nodes"] = json.dumps(
                {name: node.aq() for name, node in sorted(self.nodes.items())},
                separators=(",", ":"), sort_keys=True,
            )
        if self.routing is not None:
            out[f"{OVERRIDE_ATTR_PREFIX}routing"] = json.dumps(self.routing.aq(), separators=(",", ":"), sort_keys=True)
        return out

    def routed_settings(self, model_id: str) -> Resolved:
        """The agent's own settings with ``model_id``, for one step of cheap-first routing."""
        provider = provider_of(model_id)[0] if (self._auto_provider or self.provider not in PROVIDERS) else self.provider
        return replace(self, model_id=model_id, reasoning_effort=None, additional_request_fields=None,
                       provider=provider)

    def bedrock_model_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for Strands ``BedrockModel``: the model and its inference settings."""
        return _model_kwargs(self)


def _model_settings(label: str, new_model: Any, new_max: Any, effort: Any, *, model_id: str,
                    max_tokens: int | None, temperature: float | None, top_p: float | None, provider: str,
                    allowed: set[str]) -> tuple[str, int | None, str, dict[str, Any] | None]:
    """Check one model's override and return the model, max tokens, provider and Bedrock field it uses."""
    if new_model is not None and (not isinstance(new_model, str) or not new_model.strip()):
        raise OverrideError(f"{label}.model_id must be a non-empty string.")
    if new_model is not None and new_model not in allowed:
        raise OverrideError(f"Model {new_model} is not allowed on this deployment.")
    if new_max is not None and (isinstance(new_max, bool) or not isinstance(new_max, int)
                                or not 1 <= new_max <= MAX_TOKENS_LIMIT):
        raise OverrideError(f"{label}.max_tokens must be a whole number from 1 to {MAX_TOKENS_LIMIT}.")
    if effort is not None and effort not in REASONING_EFFORTS:
        raise OverrideError(f"{label}.reasoning_effort must be low, medium or high.")
    used_model = new_model if new_model is not None else model_id
    used_max = new_max if new_max is not None else max_tokens
    used_provider, bare = provider_of(used_model) if provider == "auto" else (provider, used_model)
    fields = None
    if effort is not None and used_provider == "bedrock":
        fields = reasoning_request_fields(bare, effort, max_tokens=used_max, temperature=temperature, top_p=top_p)
    elif effort is not None and used_provider == "openai":
        openai_reasoning_check(used_model, effort, temperature=temperature, top_p=top_p)
    elif effort is not None and used_provider == "anthropic":
        fields = anthropic_reasoning_params(used_model, effort, max_tokens=used_max, temperature=temperature,
                                            top_p=top_p)
    elif effort is not None:
        raise OverrideError(f"AQ applies reasoning_effort to Bedrock and OpenAI models only, not to {used_model}. "
                            "Leave it out for this model.")
    return used_model, used_max, used_provider, fields


def _declared_nodes(nodes: Mapping[str, Node | Mapping[str, Any]] | None) -> dict[str, Node] | None:
    """The agent's nodes as :class:`Node` values. A bad declaration is the agent's bug, so it raises ValueError."""
    if nodes is None:
        return None
    if not isinstance(nodes, Mapping) or not nodes:
        raise ValueError("nodes must map at least one node name to its model settings.")
    out: dict[str, Node] = {}
    for name, node in nodes.items():
        if not isinstance(name, str) or not _NODE_NAME.fullmatch(name):
            raise ValueError(f"Node name {name!r} must be 1 to 64 letters, digits, '.', '_' or '-'.")
        if name == MAIN_NODE:
            raise ValueError(f"{MAIN_NODE} names the agent's own model in call receipts. Give the node another name.")
        node = node if isinstance(node, Node) else Node(**dict(node))
        if not isinstance(node.model_id, str) or not node.model_id:
            raise ValueError(f"Node {name} needs its model_id.")
        out[name] = node
    return out


def _node_settings(raw: Any, declared: dict[str, Node] | None, *, provider: str,
                   allowed: set[str]) -> dict[str, NodeSettings] | None:
    """The settings of every declared node, with the overrides of ``aq_overrides.nodes`` applied."""
    if raw is not None:
        if not isinstance(raw, Mapping) or not raw:
            raise OverrideError("aq_overrides.nodes must be an object of node names.")
        if declared is None:
            raise OverrideError("This agent has no nodes, so it cannot take aq_overrides.nodes.")
        unknown = sorted(str(k) for k in raw if k not in declared)
        if unknown:
            raise OverrideError(f"Unknown node {', '.join(unknown)} in aq_overrides.nodes. "
                                f"This agent has {', '.join(sorted(declared))}.")
    if declared is None:
        return None
    out: dict[str, NodeSettings] = {}
    for name, node in declared.items():
        change = raw.get(name) if raw is not None else None
        detected = provider_of(node.model_id)[0] if provider == "auto" else provider
        if change is None:
            out[name] = NodeSettings(name, node.model_id, max_tokens=node.max_tokens, temperature=node.temperature,
                                     top_p=node.top_p, provider=detected)
            continue
        if not isinstance(change, Mapping) or not change:
            raise OverrideError(f"aq_overrides.nodes.{name} must set model_id, max_tokens or reasoning_effort.")
        extra = sorted(str(k) for k in change if k not in NODE_KEYS)
        if extra:
            raise OverrideError(f"Unknown key {', '.join(extra)} in aq_overrides.nodes.{name}. "
                                "Use model_id, max_tokens or reasoning_effort.")
        effort = change.get("reasoning_effort")
        model, max_tokens, used_provider, fields = _model_settings(
            f"aq_overrides.nodes.{name}", change.get("model_id"), change.get("max_tokens"), effort,
            model_id=node.model_id, max_tokens=node.max_tokens, temperature=node.temperature, top_p=node.top_p,
            # A node may always be sent its own model, as AQ does to run it again as a reference.
            provider=provider, allowed=allowed | {node.model_id})
        out[name] = NodeSettings(name, model, max_tokens=max_tokens, reasoning_effort=effort,
                                 temperature=node.temperature, top_p=node.top_p, additional_request_fields=fields,
                                 provider=used_provider,
                                 overrides_applied=any(change.get(k) is not None for k in NODE_KEYS))
    return out


def _accept_kinds(routing: Routing | None, accept_checks: Iterable[str] | None) -> frozenset[str] | None:
    """The accept checks the agent has. A bad declaration is the agent's bug, so it raises ValueError."""
    if accept_checks is None:
        if routing is not None and routing.accept_kind is not None:
            raise ValueError("Pass accept_checks with routing: the names of the accept checks the agent has.")
        return None
    kinds = frozenset(accept_checks)
    if not kinds or any(not isinstance(k, str) or not _ACCEPT_KIND.fullmatch(k) for k in kinds):
        raise ValueError("accept_checks must name at least one check of 1 to 40 lowercase letters, digits or _.")
    if routing is not None and routing.accept_kind is not None and routing.accept_kind not in kinds:
        raise ValueError(f"The routing's accept check {routing.accept_kind} is not in accept_checks.")
    return kinds


def _routing_modes(routing: Routing | None, kinds: frozenset[str] | None,
                   routing_modes: Iterable[str] | None) -> tuple[str, ...] | None:
    """The routing modes the agent runs, or None when it does not route. A bad declaration raises ValueError."""
    if routing_modes is None:
        modes: tuple[str, ...] = (CHEAP_FIRST,) if kinds is not None else ()
    else:
        given = set(routing_modes)
        if not given or not given <= set(ROUTING_MODES):
            raise ValueError("routing_modes must name cheap_first, strong_first_stepdown or both.")
        if CHEAP_FIRST in given and kinds is None:
            raise ValueError("cheap_first routing needs accept_checks: the names of the accept checks the agent has.")
        modes = tuple(m for m in ROUTING_MODES if m in given)
    if routing is not None and (routing.mode or CHEAP_FIRST) not in modes:
        raise ValueError(f"The agent's own routing is {routing.mode or CHEAP_FIRST}. List it in routing_modes.")
    return modes or None


def _routing(raw: Any, default: Routing | None, kinds: frozenset[str] | None, modes: tuple[str, ...] | None,
             allowed: set[str]) -> Routing:
    """The routing an ``aq_overrides.routing`` value asks for, checked like every other key."""
    if modes is None:
        raise OverrideError("This agent has no cheap-first routing, so it cannot take aq_overrides.routing.")
    if not isinstance(raw, Mapping) or not raw:
        raise OverrideError("aq_overrides.routing must be an object with cheap_model_id, strong_model_id and accept.")
    extra = sorted(str(k) for k in raw if k not in ROUTING_KEYS)
    if extra:
        raise OverrideError(f"Unknown key {', '.join(extra)} in aq_overrides.routing. "
                            "Use cheap_model_id, strong_model_id, accept, mode, stepdown and pin_strong.")
    mode = raw.get("mode")
    if mode is not None and mode not in ROUTING_MODES:
        raise OverrideError("aq_overrides.routing.mode must be cheap_first or strong_first_stepdown.")
    name = mode or CHEAP_FIRST  # no mode is version 7 cheap first
    if name not in modes:
        raise OverrideError(f"This agent does not run {name} routing. It runs {' and '.join(modes)}.")
    stepdown = name == STRONG_FIRST_STEPDOWN
    for key in ("accept",) if stepdown else ("stepdown", "pin_strong"):
        if key in raw:
            raise OverrideError(f"aq_overrides.routing.{key} does not go with mode {name}.")
    # Keys left out come from the agent's own routing, when it has the same mode.
    base = default if default is not None and (default.mode or CHEAP_FIRST) == name else None
    needed = ("cheap_model_id", "strong_model_id", "stepdown" if stepdown else "accept")
    missing = sorted(k for k in needed if k not in raw) if base is None else []
    if missing:
        own = "no routing" if default is None else f"no {name} routing"
        raise OverrideError(f"aq_overrides.routing needs {', '.join(missing)}: this agent has {own} of its own.")
    models = {}
    for key in ("cheap_model_id", "strong_model_id"):
        value = raw.get(key, getattr(base, key, None))
        if not isinstance(value, str) or not value.strip():
            raise OverrideError(f"aq_overrides.routing.{key} must be a non-empty string.")
        if key in raw and value not in allowed and value != getattr(default, key, None):
            raise OverrideError(f"Model {value} is not allowed on this deployment.")
        models[key] = value
    if models["cheap_model_id"] == models["strong_model_id"]:
        raise OverrideError("aq_overrides.routing needs two different models.")
    cheap, strong = models["cheap_model_id"], models["strong_model_id"]
    if stepdown:
        guard, pin = raw.get("stepdown"), raw.get("pin_strong", base.pin_strong if base else False)
        if guard is None and base is not None:
            min_turn, max_prefix = base.min_turn, base.max_prefix_tokens
        else:
            if not isinstance(guard, Mapping):
                raise OverrideError("aq_overrides.routing.stepdown must be an object with min_turn and "
                                    "max_prefix_tokens.")
            unknown = sorted(str(k) for k in guard if k not in STEPDOWN_KEYS)
            if unknown:
                raise OverrideError(f"Unknown key {', '.join(unknown)} in aq_overrides.routing.stepdown. "
                                    "Use min_turn and max_prefix_tokens.")
            min_turn, max_prefix = guard.get("min_turn"), guard.get("max_prefix_tokens")
            if not _whole(min_turn, 0):
                raise OverrideError("aq_overrides.routing.stepdown.min_turn must be a whole number of 0 or more.")
            if not _whole(max_prefix, 1):
                raise OverrideError("aq_overrides.routing.stepdown.max_prefix_tokens must be a whole number of 1 "
                                    "or more.")
        if not isinstance(pin, bool):
            raise OverrideError("aq_overrides.routing.pin_strong must be true or false.")
        return Routing(cheap, strong, mode=mode, min_turn=min_turn, max_prefix_tokens=max_prefix, pin_strong=pin)
    accept = raw.get("accept")
    if accept is None and base is not None:
        kind, threshold = base.accept_kind, base.threshold
    else:
        if not isinstance(accept, Mapping) or set(accept) != {"kind", "threshold"}:
            raise OverrideError("aq_overrides.routing.accept needs kind and threshold, and nothing else.")
        kind, threshold = accept["kind"], accept["threshold"]
        if kind not in kinds:  # type: ignore[operator]
            raise OverrideError(f"Unknown accept check {kind}. This agent has {', '.join(sorted(kinds or ()))}.")
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold)
                or not 0 <= threshold <= 1):
            raise OverrideError("aq_overrides.routing.accept.threshold must be a number from 0 to 1.")
    return Routing(cheap, strong, kind, float(threshold), mode=mode)  # type: ignore[arg-type]


def resolve(
    payload: Any,
    *,
    system_prompt: str,
    model_id: str,
    allowed_models: Iterable[str],
    env: Mapping[str, str] | None = None,
    max_system_prompt_chars: int = MAX_SYSTEM_PROMPT_CHARS,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    provider: str = "bedrock",
    authenticated_caller: str | None = None,
    normal_context: Any = None,
    allowed_contexts: Mapping[str, Mapping[str, Any]] | None = None,
    context_resolver: Callable[[Any], Any] | None = None,
    skill_catalog: Iterable[Skill] | None = None,
    nodes: Mapping[str, Node | Mapping[str, Any]] | None = None,
    routing: Routing | None = None,
    accept_checks: Iterable[str] | None = None,
    routing_modes: Iterable[str] | None = None,
) -> Resolved:
    """Return the prompt, model and inference settings for this call.

    ``allowed_models`` is required: list the model IDs this deployment may
    run. ``max_tokens``, ``temperature`` and ``top_p`` are the agent's own
    model settings, ``None`` when it leaves them to Bedrock. Raises
    :class:`OverrideError` for a malformed ``aq_overrides`` value, an unknown
    key (a misspelt key must not run the default silently), a system prompt
    longer than ``max_system_prompt_chars``, a model outside
    ``allowed_models``, a ``max_tokens`` outside 1 to ``MAX_TOKENS_LIMIT``, or a
    ``reasoning_effort`` the model cannot take with these settings, so the
    agent answers with an error instead.

    ``provider`` says whose rules ``reasoning_effort`` follows. ``"bedrock"``
    (the default) builds the Bedrock field and refuses unknown models.
    ``"openai"`` follows :func:`openai_reasoning_check` and builds no field,
    because OpenAI takes the effort as a request parameter. ``"anthropic"``
    follows :func:`anthropic_reasoning_params` for the Anthropic SDK clients and
    puts its ``thinking`` and ``output_config`` fields in
    ``additional_request_fields``. ``"auto"`` picks
    one per call from the model ID (see :func:`provider_of`), and refuses
    ``reasoning_effort`` for a provider it does not know.

    Version 4 accepts a ``caller_context`` selector only when the host supplies
    a trusted ``authenticated_caller``, an explicit ``allowed_contexts`` mapping
    from that caller to opaque test references and server-owned principals,
    and a synchronous normal ``context_resolver``. The returned
    ``effective_context`` must be used by the host's normal authorization path.
    Its receipt confirms resolution only, not retrieval access. Without a
    selector, or when disabled, ``normal_context`` is preserved by identity.

    Version 6 takes ``nodes``: the agent's in-process nodes by name, each a
    :class:`Node` (or a mapping with its fields) with the node's own model
    settings. ``aq_overrides.nodes`` may then change a node's ``model_id``,
    ``max_tokens`` and ``reasoning_effort``, under the same rules and the same
    ``allowed_models`` as the agent's own model. A node name the agent did not
    declare is refused. ``resolved.node(name)`` gives the settings a node uses.

    Version 7 takes ``routing``: the agent's own cheap-first setting, or None
    when it answers with one model by default, and ``accept_checks``: the names
    of the accept checks it has. ``aq_overrides.routing`` may then set the cheap
    model, the strong model and the accept check with its threshold. Both
    models must be in ``allowed_models``. An agent without ``accept_checks``
    refuses the key. ``resolved.routing`` is the setting for this call.

    Version 8 takes ``routing_modes``: the routing modes the agent's code
    runs, ``cheap_first`` (the default when it passes ``accept_checks``),
    ``strong_first_stepdown`` or both. A request for a mode the agent does not
    list is refused. A request without ``mode`` is version 7 cheap first. The
    agent's own ``routing`` applies without ``AQ_NON_PRODUCTION`` too.
    """
    if provider not in (*PROVIDERS, "auto"):
        raise ValueError(f"provider must be bedrock, openai, anthropic or auto, not {provider!r}.")
    declared = _declared_nodes(nodes)
    kinds = _accept_kinds(routing, accept_checks)
    modes = _routing_modes(routing, kinds, routing_modes)
    detected = provider_of(model_id)[0] if provider == "auto" else provider
    defaults = Resolved(system_prompt, model_id, max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                        provider=detected, effective_context=normal_context,
                        nodes=_node_settings(None, declared, provider=provider, allowed=set()), routing=routing,
                        _auto_provider=(provider == "auto"))
    raw = payload.get("aq_overrides") if isinstance(payload, Mapping) else None
    if raw is None or raw == {}:
        return defaults
    if not overrides_enabled(env):
        return replace(defaults, overrides_ignored=True,
                       caller_context_status="ignored" if isinstance(raw, Mapping) and "caller_context" in raw else None)
    if not isinstance(raw, Mapping):
        raise OverrideError("aq_overrides must be an object.")
    unknown = sorted(str(k) for k in raw if k not in ALLOWED_KEYS)
    if unknown:
        raise OverrideError(f"Unknown aq_overrides key {', '.join(unknown)}. "
                            "Use system_prompt, model_id, max_tokens, reasoning_effort, caller_context, skills "
                            "or nodes.")
    new_prompt, new_model = raw.get("system_prompt"), raw.get("model_id")
    if new_prompt is not None and (not isinstance(new_prompt, str) or not new_prompt.strip()):
        raise OverrideError("aq_overrides.system_prompt must be a non-empty string.")
    if new_prompt is not None and len(new_prompt) > max_system_prompt_chars:
        raise OverrideError(f"aq_overrides.system_prompt is longer than {max_system_prompt_chars} characters.")
    allowed = set(allowed_models)
    new_max, effort = raw.get("max_tokens"), raw.get("reasoning_effort")
    used_model, used_max, used_provider, fields = _model_settings(
        "aq_overrides", new_model, new_max, effort, model_id=model_id, max_tokens=max_tokens,
        temperature=temperature, top_p=top_p, provider=provider, allowed=allowed)
    node_settings = _node_settings(raw.get("nodes"), declared, provider=provider, allowed=allowed)
    routed = routing
    if "routing" in raw:
        if new_model is not None or effort is not None:
            raise OverrideError("aq_overrides.routing sets the models itself. Leave model_id and reasoning_effort "
                                "out of the same request.")
        routed = _routing(raw["routing"], routing, kinds, modes, allowed)
    skills = None
    if "skills" in raw:
        try:
            skills = select_skills(raw["skills"], skill_catalog)
        except ValueError as exc:
            raise OverrideError(str(exc)) from None
    context, context_ref = normal_context, None
    if "caller_context" in raw:
        selector = raw["caller_context"]
        if (not isinstance(selector, Mapping) or set(selector) != {"version", "identity_ref"}
                or type(selector.get("version")) is not int or selector["version"] != 1
                or not isinstance(selector.get("identity_ref"), str)
                or not _CONTEXT_REF.fullmatch(selector["identity_ref"])):
            raise OverrideError("caller_context needs version 1 and an opaque identity_ref of 1 to 64 letters, digits, _ or -.")
        context_ref = selector["identity_ref"]
        permitted = (allowed_contexts.get(authenticated_caller, {})
                     if isinstance(authenticated_caller, str) and authenticated_caller.strip()
                     and isinstance(allowed_contexts, Mapping) else {})
        if (not isinstance(permitted, Mapping) or context_ref not in permitted
                or permitted[context_ref] is None or not callable(context_resolver)):
            raise OverrideError("This caller is not authorized for the requested test context.")
        try:
            # Only the host's mapped principal enters its normal context resolver.
            context = context_resolver(permitted[context_ref])
        except Exception:
            raise OverrideError("The runtime could not resolve the authorized test context.") from None
        if inspect.isawaitable(context):
            if inspect.iscoroutine(context):
                context.close()
            raise OverrideError("The test context resolver must complete synchronously.")
        if context is None:
            raise OverrideError("The runtime could not resolve the authorized test context.")
    return replace(
        defaults,
        system_prompt=new_prompt if new_prompt is not None else system_prompt,
        model_id=used_model,
        max_tokens=used_max,
        reasoning_effort=effort,
        additional_request_fields=fields,
        provider=used_provider,
        overrides_applied=(skills is not None or any(v is not None for v in (new_prompt, new_model, new_max, effort))
                           or any(n.overrides_applied for n in (node_settings or {}).values())
                           or "routing" in raw),
        nodes=node_settings,
        routing=routed,
        routing_applied="routing" in raw,
        system_prompt_overridden=new_prompt is not None,
        max_tokens_overridden=new_max is not None,
        effective_context=context,
        caller_context_ref=context_ref,
        caller_context_status="resolved" if context_ref is not None else None,
        skills=skills,
    )


def _mark_describe_span(env: Mapping[str, str] | None = None) -> None:
    """Stamp ``aq.describe = True`` on the active OpenTelemetry span, if any is recording."""
    if tracing_disabled(env):
        return
    try:
        from opentelemetry import trace
    except ImportError:
        return
    span = trace.get_current_span()
    if span is not None and span.is_recording():
        span.set_attribute(DESCRIBE_SPAN_ATTR, True)


def describe(
    payload: Any,
    *,
    system_prompt: str,
    model_id: str,
    allowed_models: Iterable[str],
    env: Mapping[str, str] | None = None,
    allowed_contexts: Mapping[str, Mapping[str, Any]] | None = None,
    context_resolver: Callable[[Any], Any] | None = None,
    skill_catalog: Iterable[Skill] | None = None,
    nodes: Mapping[str, Node | Mapping[str, Any]] | None = None,
    routing: Routing | None = None,
    accept_checks: Iterable[str] | None = None,
    routing_modes: Iterable[str] | None = None,
) -> dict[str, Any] | None:
    """Answer a describe request, or return None when the payload is not one.

    Call it first in the entrypoint and return its answer as it is. It never
    calls a model. Without ``AQ_NON_PRODUCTION`` the prompt stays private and
    the answer says why. The answer names the contract version and the
    ``aq_overrides`` keys the agent takes, so AQ shows only those controls.
    Pass the same ``nodes`` as to ``resolve`` to list each node and its model,
    and the same ``routing``, ``accept_checks`` and ``routing_modes`` to list
    the agent's routing and the modes it runs.
    """
    if not isinstance(payload, Mapping) or payload.get(DESCRIBE_KEY) is not True:
        return None
    _mark_describe_span(env)
    if not overrides_enabled(env):
        return {"aq": {"describe": None, "describe_ignored": f"{ENV_FLAG} is not set on this deployment"}}
    declared = _declared_nodes(nodes)
    kinds = _accept_kinds(routing, accept_checks)
    modes = _routing_modes(routing, kinds, routing_modes)
    models = sorted(set(allowed_models) | {model_id} | {n.model_id for n in (declared or {}).values()}
                    | ({routing.cheap_model_id, routing.strong_model_id} if routing else set()))
    keys = ALLOWED_KEYS
    if not (allowed_contexts and callable(context_resolver)):
        keys = keys - {"caller_context"}
    if skill_catalog is None:
        keys = keys - {"skills"}
    if declared is None:
        keys = keys - {"nodes"}
    listed = modes is not None
    if not listed:
        keys = keys - {"routing"}
    out: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "supported_keys": sorted(keys),
        "system_prompt": system_prompt,
        "system_prompt_sha256": sha256(system_prompt),
        "model_id": model_id,
        "allowed_models": models,
    }
    if declared is not None:
        out["nodes"] = {name: {"model_id": node.model_id, "max_tokens": node.max_tokens}
                        for name, node in sorted(declared.items())}
    if listed:
        out["routing"] = {"modes": list(modes), "accept_checks": sorted(kinds or ()),  # type: ignore[arg-type]
                          "default": routing.aq() if routing else None}
    return {"aq": {"describe": out}}


def get_override_attribute(attributes: Mapping[str, Any], name: str, default: Any = None) -> Any:
    """Read ``humax.override.<name>`` first, falling back to legacy ``aq.override.<name>``."""
    key = f"{OVERRIDE_ATTR_PREFIX}{name}"
    if key in attributes:
        return attributes[key]
    return attributes.get(f"{LEGACY_OVERRIDE_ATTR_PREFIX}{name}", default)


def record_span_attributes(resolved: Resolved, span: Any = None) -> dict[str, Any]:
    """Set the ``humax.override.*`` attributes on ``span`` or the current span.

    Works without OpenTelemetry installed. Returns the attributes so the agent
    can also pass them to Strands as ``trace_attributes``.
    """
    attributes = resolved.span_attributes()
    if tracing_disabled():
        return attributes
    if span is None:
        try:
            from opentelemetry import trace
        except ImportError:
            return attributes
        span = trace.get_current_span()
    for key, value in attributes.items():
        span.set_attribute(key, value)
    return attributes


def respond(result: Any, resolved: Resolved, *, claimed_actions: Iterable[str] | None = None,
            unavailable_tools: Iterable[str] | None = None, calls: CallReceipts | None = None,
            routed: RoutedAnswer | None = None) -> dict[str, Any]:
    """The answer with its ``aq`` object.

    ``claimed_actions`` lists the tools the agent says it used for this answer, and
    ``unavailable_tools`` the tools it says it lacked. AQ checks them against the trace. Leave
    them out and that check says not checked. Pass an empty list when the agent claims nothing.

    ``calls`` are the receipts of the answer's model calls. They go in ``aq.calls``. An agent with
    nodes must pass them: without them AQ cannot confirm a node change and treats it as not applied.
    """
    aq = resolved.aq()
    if calls is not None:
        aq["calls"] = calls.receipts()
    if routed is not None:
        # How this answer was routed, next to the routing setting it used (contract versions 7 and 8).
        aq["routing"] = {**aq.get("routing", {}), **routed.aq()}
    if claimed_actions is not None:
        aq["claimed_actions"] = list(claimed_actions)
    if unavailable_tools is not None:
        aq["unavailable_tools"] = list(unavailable_tools)
    return {"result": result, "aq": aq}
