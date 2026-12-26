"""Traces and overrides for agents that call Claude through the Anthropic SDK.

One call wraps the client the agent already builds. Call sites do not change:

    import anthropic
    from humax_overrides.anthropic import wrap

    client = wrap(anthropic.AsyncAnthropic())     # or Anthropic, AnthropicVertex, AnthropicBedrock

Every ``messages.create``, ``messages.parse`` and ``messages.stream`` call
then gets a span with the OpenTelemetry GenAI attributes Humax OS reads: the
model, the provider (``anthropic``, ``gcp.vertex_ai`` or ``aws.bedrock``), the
region, the input, output and cache tokens, the messages, and the agent name
and run ID. So does the same call on ``client.beta.messages`` and through
``with_raw_response``. A raw response that streams gets a span without the
tokens and the answer, because only the caller reads it.
``messages.batches.create`` gets one span per batch request, and
``messages.batches.results`` joins each result to its request when the
results are read later, in the same process or another one.

``wrap`` also takes a client wrapper of your own, such as a usage logger, as
long as it has a ``messages`` attribute. Put ``wrap`` on the outside
(``wrap(your_wrapper(client))``): wrapping the SDK client first breaks a
wrapper that tells sync from async by the class name of ``client.messages``.

An agent that sends its Messages API calls itself, over plain HTTP, uses
:func:`model_call` around each call instead. It writes the span ``wrap``
writes. :func:`tool_call` writes a span for one tool run.

Overrides follow the Humax OS override contract:
``system_prompt``, ``model_id``, ``max_tokens`` and ``reasoning_effort``,
applied only when ``AQ_NON_PRODUCTION`` is true and recorded as
``humax.override.*`` attributes. They come from the request payload through
:func:`run`, or, for jobs without a payload such as a batch job, from the
``AQ_OVERRIDES`` environment variable (a JSON object) or the JSON file named
by ``AQ_OVERRIDES_FILE``. Without the flag nothing a call sends is changed.

The ``anthropic`` package is not imported here. This module reads the client
it is given, so ``humax_overrides`` keeps no required dependencies.
"""
from __future__ import annotations

import codecs
import contextvars
import hashlib
import inspect
import json
import logging
import math
import os
import re
import threading
import time
import traceback
from collections.abc import AsyncIterable, Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

from . import (
    MAIN_NODE, STRONG_FIRST_STEPDOWN, CallReceipts, OverrideError, Resolved, RoutedAnswer, Routing,
    overrides_enabled, resolve, stepdown_allowed, tracing_disabled,
)
from . import respond as _respond

__all__ = ["ENV_AGENT_NAME", "ENV_OVERRIDES", "ENV_OVERRIDES_FILE", "ENV_RUN_ID", "ModelCall", "Run", "ToolCall",
           "cheap_first", "model_call", "route", "run", "stepdown_client", "strong_first_stepdown", "tool_call", "wrap"]

ENV_OVERRIDES = "AQ_OVERRIDES"
ENV_OVERRIDES_FILE = "AQ_OVERRIDES_FILE"
ENV_RUN_ID = "AQ_RUN_ID"
ENV_AGENT_NAME = "AQ_AGENT_NAME"
# Cloud Run sets these: the service name, the job name and the ID of one job execution.
_CLOUD_RUN_NAMES = ("K_SERVICE", "CLOUD_RUN_JOB")
_CLOUD_RUN_EXECUTION = "CLOUD_RUN_EXECUTION"

# The provider and region attribute of each SDK client class. Classes whose
# model provider the wrapper cannot tell from the class are listed with None,
# so they do not count as the first-party client they extend.
_CLIENTS: dict[str, tuple[str | None, str | None]] = {
    "Anthropic": ("anthropic", None), "AsyncAnthropic": ("anthropic", None),
    "AnthropicVertex": ("gcp.vertex_ai", "region"), "AsyncAnthropicVertex": ("gcp.vertex_ai", "region"),
    "AnthropicBedrock": ("aws.bedrock", "aws_region"), "AsyncAnthropicBedrock": ("aws.bedrock", "aws_region"),
    "AnthropicBedrockMantle": ("aws.bedrock", "aws_region"),
    "AsyncAnthropicBedrockMantle": ("aws.bedrock", "aws_region"),
    "AnthropicAWS": (None, None), "AsyncAnthropicAWS": (None, None),
    "AnthropicGoogleCloud": (None, None), "AsyncAnthropicGoogleCloud": (None, None),
    "AnthropicFoundry": (None, None), "AsyncAnthropicFoundry": (None, None),
}
# Content larger than this per attribute loses its earliest messages first, as the SDK's own spans do.
MAX_CONTENT_CHARS = 750_000
_MAX_CONTENT_BLOCKS = 10_000
_UNSET: Any = object()
_WRAPPED = "_aq_wrapped"
# Where the Claude API ran a request (``usage.inference_geo``), such as ``global`` or ``us``.
_GEO = re.compile(r"[a-z]{2,16}\Z")
# Fingerprint span attributes, matching ``humax_sdk.fingerprints.fingerprint_attributes`` without
# requiring ``humax_sdk`` to be installed.
_FP_VERSION = 1
_FP_PARTS = ("prompt", "output_schema", "model")
_FP_SHA256 = re.compile(r"[0-9a-f]{64}")
_FP_FIELD = re.compile(r"[A-Za-z0-9_]{1,32}")
_FP_PREFIX = "aq.fingerprint."
_FP_FIX = "Make the fingerprint with humax_sdk.fingerprint, and pass it as it is."
log = logging.getLogger("humax_overrides.anthropic")


def _fingerprint_attributes(fp: Any) -> dict[str, str | int]:
    """Turn a fingerprint dict into ``aq.fingerprint.*`` span attributes, or {} when ``fp`` is None."""
    if fp is None:
        return {}
    if not isinstance(fp, Mapping):
        raise ValueError(f"The fingerprint is not a dict. {_FP_FIX}")
    if "checks" in fp:
        raise ValueError(f"The fingerprint holds checks. {_FP_FIX}")
    unknown = [k for k in fp if k not in ("version", *_FP_PARTS)]
    if unknown:
        shown = isinstance(unknown[0], str) and _FP_FIELD.fullmatch(unknown[0])
        msg = (f"The fingerprint has a part called {unknown[0]!r}, which Humax OS does not know."
               if shown else "The fingerprint has a part with a name Humax OS does not know.")
        raise ValueError(f"{msg} {_FP_FIX}")
    if type(fp.get("version")) is not int or fp["version"] != _FP_VERSION:
        raise ValueError(f"The fingerprint version is not {_FP_VERSION}. {_FP_FIX}")
    for part in _FP_PARTS:
        if part in fp and not (isinstance(fp[part], str) and _FP_SHA256.fullmatch(fp[part])):
            raise ValueError(f"The fingerprint part {part} is not a SHA-256 in 64 lowercase hex characters. {_FP_FIX}")
    if not any(part in fp for part in _FP_PARTS):
        raise ValueError("The fingerprint has no part, and a version alone says nothing about a request. "
                         "Pass the prompt, the output schema or the model to humax_sdk.fingerprint.")
    return {_FP_PREFIX + "version": _FP_VERSION,
            **{_FP_PREFIX + part: fp[part] for part in _FP_PARTS if part in fp}}


@dataclass(frozen=True)
class _Config:
    agent_name: str | None
    allowed_models: frozenset[str]
    provider: str | None
    region: str | None
    redact: Callable[[str], str | None] | None
    task_id: str | None
    env: Mapping[str, str] | None
    tracer_provider: Any
    fingerprint_attributes: Mapping[str, str | int] = field(default_factory=dict)


# ── The run of one request ────────────────────────────────────────────────


class Run:
    """One request of the agent: its overrides, its run ID and what its model calls used.

    :func:`run` makes one. Calls inside it read ``aq_overrides`` from the
    payload and add a receipt per model call. :meth:`respond` returns the
    answer with the ``aq`` object Humax OS checks.
    """

    def __init__(self, overrides: Any, run_id: str | None) -> None:
        self.overrides = overrides
        self.run_id = run_id
        self.receipts = CallReceipts()
        self.last: Resolved | None = None
        self.ignored = False
        self.trace_id: str | None = None

    def aq(self) -> dict[str, Any]:
        """The ``aq`` object of the answer: what the last model call used, and a receipt per call."""
        if self.last is not None:
            out = _respond(None, self.last, calls=self.receipts)["aq"]
        else:
            out = {"overrides_applied": False, "calls": []}
            if self.ignored:
                out["overrides_ignored"] = "AQ_NON_PRODUCTION is not set on this deployment"
        if self.trace_id is not None:
            out["trace_id"] = self.trace_id
        return out

    def respond(self, result: Any, **kwargs: Any) -> dict[str, Any]:
        """``{"result": ..., "aq": ...}`` for this request. ``kwargs`` go to ``aq_overrides.respond``."""
        if self.last is None:
            return {"result": result, "aq": self.aq()}
        out = _respond(result, self.last, calls=self.receipts, **kwargs)
        if self.trace_id is not None:
            out["aq"]["trace_id"] = self.trace_id
        return out


_RUN: contextvars.ContextVar[Run | None] = contextvars.ContextVar("aq_overrides_anthropic_run", default=None)


@contextmanager
def run(payload: Any = None, *, run_id: str | None = None, agent_name: str | None = None,
        tracer_provider: Any = None, fingerprint: Mapping[str, Any] | None = None,
        redact: Callable[[str], str | None] | None = None) -> Iterator[Run]:
    """One request of the agent, as an agent span around its model calls.

    ``payload`` is the request body. Its ``aq_overrides`` object applies to
    every wrapped call inside the block, under the same rules as ``resolve``.
    ``run_id`` defaults to ``AQ_RUN_ID``, then to ``CLOUD_RUN_EXECUTION`` on a
    Cloud Run job. ``agent_name`` defaults to ``AQ_AGENT_NAME``, then to the
    Cloud Run service or job name. ``fingerprint`` is the dict returned by
    ``humax_sdk.fingerprint(...)`` and sets ``aq.fingerprint.*`` on the agent
    span. When an exception escapes the block, only its exception type is
    recorded by default. Pass ``redact`` to also record the redacted message
    and stack trace.

        with run(payload) as request:
            answer = await handle(payload)          # calls client.messages.create(...)
        return request.respond(answer)
    """
    fp_attrs = _fingerprint_attributes(fingerprint)
    overrides = payload.get("aq_overrides") if isinstance(payload, Mapping) else None
    current = Run(overrides, run_id or _run_id(None))
    name = agent_name or _agent_name(None)
    tracer = _tracer(tracer_provider)
    attributes = {"gen_ai.operation.name": "invoke_agent", **_identity(name, current.run_id, None), **fp_attrs}
    token = _RUN.set(current)
    try:
        if tracer is None:
            yield current
            return
        from opentelemetry import trace
        from opentelemetry.trace import Status, StatusCode
        with tracer.start_as_current_span(
            f"invoke_agent {name}" if name else "invoke_agent",
            kind=trace.SpanKind.INTERNAL,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            current.trace_id = _trace_id(span)
            try:
                yield current
            except BaseException as exc:
                if isinstance(exc, GeneratorExit) or (isinstance(exc, SystemExit) and exc.code in (None, 0)):
                    raise
                try:
                    _record_exception(span, exc, redact, type_only=redact is None, escaped=True)
                    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                except Exception:
                    log.warning("aq_overrides could not record the exception on an agent span", exc_info=True)
                raise
    finally:
        _RUN.reset(token)


def _env(cfg_env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if cfg_env is None else cfg_env


def _agent_name(explicit: str | None, env: Mapping[str, str] | None = None) -> str | None:
    values = _env(env)
    return explicit or values.get(ENV_AGENT_NAME) or next((values[k] for k in _CLOUD_RUN_NAMES if values.get(k)), None)


def _run_id(env: Mapping[str, str] | None) -> str | None:
    current = _RUN.get()
    if current is not None and current.run_id:
        return current.run_id
    values = _env(env)
    return values.get(ENV_RUN_ID) or values.get(_CLOUD_RUN_EXECUTION) or None


def _identity(agent: str | None, run_id: str | None, task_id: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if agent:
        out["gen_ai.agent.name"] = agent
    if run_id:
        out["aq.run_id"] = run_id
    if task_id:
        out["aq.task_id"] = task_id
    return out


# ── Overrides ─────────────────────────────────────────────────────────────

_FILE_CACHE: dict[str, tuple[float, Any]] = {}
_FILE_LOCK = threading.Lock()


def _env_overrides(env: Mapping[str, str]) -> Any:
    """The overrides of ``AQ_OVERRIDES`` or ``AQ_OVERRIDES_FILE``. Read only when overrides are enabled."""
    text = env.get(ENV_OVERRIDES)
    if text:
        try:
            return json.loads(text)
        except ValueError:
            raise OverrideError(f"{ENV_OVERRIDES} must be a JSON object.") from None
    path = env.get(ENV_OVERRIDES_FILE)
    try:
        mtime = os.stat(path).st_mtime  # type: ignore[arg-type]
        with _FILE_LOCK:
            cached = _FILE_CACHE.get(path)  # type: ignore[arg-type]
            if cached is not None and cached[0] == mtime:
                return cached[1]
        with open(path, encoding="utf-8") as handle:  # type: ignore[arg-type]
            data = json.load(handle)
    except OSError:
        raise OverrideError(f"{ENV_OVERRIDES_FILE} names a file this job cannot read.") from None
    except ValueError:
        raise OverrideError(f"{ENV_OVERRIDES_FILE} must hold a JSON object.") from None
    with _FILE_LOCK:
        _FILE_CACHE[path] = (mtime, data)  # type: ignore[index]
    return data


def _system_text(system: Any) -> str:
    if not system:
        return ""
    if isinstance(system, str):
        return system
    if not isinstance(system, Iterable):
        return ""
    return "".join(str(_get(b, "text") or "") for b in system if _get(b, "type", "text") == "text")


def _number(value: Any) -> Any:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _resolve(cfg: _Config, params: Mapping[str, Any]) -> Resolved:
    """The settings one call uses: its own, or the override's in a non-production deployment."""
    env = _env(cfg.env)
    current = _RUN.get()
    raw = current.overrides if current is not None else None
    from_env = raw is None and bool(env.get(ENV_OVERRIDES) or env.get(ENV_OVERRIDES_FILE))
    if from_env and overrides_enabled(env):
        raw = _env_overrides(env)
    max_tokens = params.get("max_tokens")
    defaults = dict(system_prompt=_system_text(params.get("system")), model_id=str(params.get("model") or ""),
                    allowed_models=cfg.allowed_models, env=env,
                    max_tokens=max_tokens if isinstance(max_tokens, int) and not isinstance(max_tokens, bool)
                    else None,
                    temperature=_number(params.get("temperature")), top_p=_number(params.get("top_p")),
                    provider="anthropic")
    if from_env and not overrides_enabled(env):
        resolved = replace(resolve({}, **defaults), overrides_ignored=True)
    else:
        resolved = resolve({"aq_overrides": raw} if raw is not None else {}, **defaults)
    if current is not None and resolved.overrides_ignored:
        current.ignored = True
    if resolved.reasoning_effort is None:
        # The call's own effort, so the answer reports what the call used.
        effort = _get(params.get("output_config"), "effort")
        if isinstance(effort, str):
            resolved = replace(resolved, reasoning_effort=effort)
    return resolved


def _apply(params: dict[str, Any], resolved: Resolved, *, routed: bool = False) -> dict[str, Any]:
    """``params`` with the override or routed settings applied. The same object when nothing changes."""
    if not routed and not resolved.overrides_applied:
        return params
    out = dict(params)
    system = params.get("system")
    if (not routed or resolved.system_prompt_overridden) and resolved.system_prompt != _system_text(system):
        if resolved.system_prompt:
            out["system"] = _with_prompt(system, resolved.system_prompt)
    if resolved.model_id and resolved.model_id != params.get("model"):
        out["model"] = resolved.model_id
    if (resolved.max_tokens is not None
            and (not routed or resolved.max_tokens_overridden)
            and resolved.max_tokens != params.get("max_tokens")):
        out["max_tokens"] = resolved.max_tokens
    for key, value in (resolved.additional_request_fields or {}).items():
        current = params.get(key)
        if key == "output_config" and isinstance(current, Mapping):
            out[key] = {**current, **value}
        elif key == "thinking" and isinstance(current, Mapping) and current.get("type") == value.get("type"):
            out[key] = {**current, **value}  # keeps the call's own display setting
        else:
            out[key] = dict(value)
    return out


def _with_prompt(system: Any, prompt: str) -> Any:
    """The new system prompt, keeping the cache point of the call's last system block."""
    if isinstance(system, (list, tuple)) and system:
        cache = _get(system[-1], "cache_control")
        if cache is not None:
            return [{"type": "text", "text": prompt, "cache_control": cache}]
    return prompt


# ── Span attributes ───────────────────────────────────────────────────────


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _usage_attributes(usage: Any) -> dict[str, Any]:
    """GenAI token counts. Input tokens include cache reads and writes, as the GenAI convention and the SDK count them."""
    if usage is None:
        return {}
    out: dict[str, Any] = {}
    read = _count(_get(usage, "cache_read_input_tokens")) or 0
    write = _count(_get(usage, "cache_creation_input_tokens")) or 0
    tokens_in = _count(_get(usage, "input_tokens"))
    if tokens_in is not None:
        out["gen_ai.usage.input_tokens"] = tokens_in + read + write
        out["gen_ai.usage.cache_read.input_tokens"] = read
        out["gen_ai.usage.cache_creation.input_tokens"] = write
    tokens_out = _count(_get(usage, "output_tokens"))
    if tokens_out is not None:
        out["gen_ai.usage.output_tokens"] = tokens_out
    split = _get(usage, "cache_creation")
    if split is not None:
        # A one-hour cache write costs more than a five-minute one, so the price needs the split.
        out["aq.usage.cache_creation.ephemeral_1h_input_tokens"] = _count(_get(split, "ephemeral_1h_input_tokens")) or 0
    return out


def _parts(content: Any, redact: Callable[[str], str | None]) -> list[dict[str, Any]]:
    """GenAI message parts of Anthropic content: text, tool calls and tool results. Other blocks are left out."""
    if content is None:
        return []
    if isinstance(content, str):
        text = redact(content)
        return [{"type": "text", "content": text}] if text is not None else []
    if not content or not isinstance(content, Iterable):
        return []
    out: list[dict[str, Any]] = []
    for block in content:
        kind = _get(block, "type")
        if kind == "text":
            text = redact(str(_get(block, "text") or ""))
            if text is not None:
                out.append({"type": "text", "content": text})
        elif kind in ("tool_use", "server_tool_use"):
            arguments = redact(json.dumps(_plain(_get(block, "input")), ensure_ascii=False, default=str))
            part = {"type": "tool_call", "id": _get(block, "id"), "name": _get(block, "name")}
            if arguments is not None:
                part["arguments"] = arguments
            out.append(part)
        elif kind == "tool_result":
            inner = _get(block, "content")
            text = inner if isinstance(inner, str) else "".join(
                str(_get(b, "text") or "") for b in (inner or []) if _get(b, "type") == "text")
            result = redact(text)
            part = {"type": "tool_call_response", "id": _get(block, "tool_use_id")}
            if result is not None:
                part["response"] = result
            out.append(part)
    return out


def _plain(value: Any) -> Any:
    dump = getattr(value, "model_dump", None)
    return dump() if callable(dump) else value


def _clip(messages: list[Any]) -> tuple[list[Any], bool]:
    """Drop the earliest messages until the JSON fits ``MAX_CONTENT_CHARS``. The latest messages stay."""
    # Each item is measured once: its JSON, plus the two characters that separate or enclose it in the list.
    # Serialising the whole list again after each dropped message would block a long conversation for seconds.
    sizes = [len(json.dumps(m, ensure_ascii=False, default=str)) + 2 for m in messages]
    total, first = sum(sizes), 0
    while first < len(sizes) and total > MAX_CONTENT_CHARS:
        total -= sizes[first]
        first += 1
    return messages[first:], first > 0


# The fields of a tool definition a span can carry in full: the recorded form keeps them, or they do not change
# what the model is offered.
_TOOL_FIELDS = frozenset({"name", "description", "input_schema", "type", "cache_control", "eager_input_streaming"})


def _tool_definitions(tools: Any, redact: Callable[[str], str | None]) -> tuple[str, int] | None:
    """The request's tool definitions as JSON, and their number. None when the span cannot carry all of them.

    Only plain custom tools are recorded: a name, a description and an input schema. One server tool, or one tool
    with a field the recorded form would lose, leaves all of them out. So does a value over ``MAX_CONTENT_CHARS``.
    The list is never cut, so a span never holds half of what the model was offered.
    """
    if not isinstance(tools, (list, tuple)):
        return None  # reading any other iterable here could leave nothing for the call itself
    try:
        items: list[dict[str, Any]] = []
        for tool in tools:
            tool = _plain(tool)
            if not isinstance(tool, Mapping) or tool.get("type") not in (None, "custom"):
                return None
            if {key for key, value in tool.items() if value is not None} - _TOOL_FIELDS:
                return None
            name, schema = tool.get("name"), tool.get("input_schema")
            if not isinstance(name, str) or not name or not isinstance(schema, Mapping):
                return None
            item: dict[str, Any] = {"type": "function", "name": name}
            if isinstance(tool.get("description"), str) and tool["description"]:
                item["description"] = tool["description"]
            item["parameters"] = schema
            items.append(item)
        text = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return None  # a definition the wrapper cannot read is not recorded
    if not items or len(text) > MAX_CONTENT_CHARS:
        return None
    redacted = redact(text)  # an error here is a redaction error, so the span then carries no content at all
    if not isinstance(redacted, str):
        return None
    try:
        kept = [d["name"] for d in json.loads(redacted) if isinstance(d["parameters"], dict)]
    except Exception:
        return None  # the redaction did not leave a list of definitions
    return (redacted, len(items)) if kept == [item["name"] for item in items] else None


def _content(cfg: _Config, *, system: Any = None, messages: Any = None, output: Any = None,
             stop_reason: Any = None, tools: Any = None) -> dict[str, str | bool | int]:
    """Message attributes in the GenAI form, after the customer's own redaction. Nothing on a redaction error.

    ``tools`` adds the tool definitions and ``aq.content.tools_recorded``, their number, when the span can carry
    all of them.
    """
    redact = cfg.redact or (lambda text: text)
    defined = None
    try:
        out: dict[str, Any] = {}
        if system is not None:
            parts = _parts(system, redact)
            if parts:
                out["gen_ai.system_instructions"] = parts
        if messages is not None and bool(messages) and isinstance(messages, Iterable) and not isinstance(messages, (str, bytes, bytearray)):
            items = [{"role": str(_get(m, "role") or "user"), "parts": _parts(_get(m, "content"), redact)}
                     for m in messages]
            items = [m for m in items if m["parts"]]
            if items:
                out["gen_ai.input.messages"] = items
        if output is not None:
            parts = _parts(output, redact)
            if parts:
                message: dict[str, Any] = {"role": "assistant", "parts": parts}
                if stop_reason:
                    message["finish_reason"] = str(stop_reason)
                out["gen_ai.output.messages"] = [message]
        if tools:  # the SDK's "not given" values are false
            defined = _tool_definitions(tools, redact)
    except Exception:
        # The customer's redaction failed, so no content leaves the process.
        return {"aq.redaction.failed": True}
    attributes: dict[str, str | bool | int] = {}
    for key, value in out.items():
        value, clipped = _clip(value)
        if clipped:
            attributes["aq.content.truncated"] = True
        if value:
            attributes[key] = json.dumps(value, ensure_ascii=False, default=str)
    if defined is not None:
        attributes["gen_ai.tool.definitions"], attributes["aq.content.tools_recorded"] = defined
    return attributes


# The content blocks a span carries. A request block of any other type is counted in ``aq.content.not_recorded``.
_RECORDED_BLOCKS = frozenset({"text", "tool_use", "server_tool_use", "tool_result"})
_BLOCK_KIND = re.compile(r"[a-z_]{1,40}\Z")


def _not_recorded(params: Mapping[str, Any], tools_recorded: bool = False) -> dict[str, int]:
    """What the request held that its span does not carry. Kinds and counts only, never content.

    ``tools`` is the number of tool definitions, unless the span carries them (``tools_recorded``). ``tool_choice``
    is 1 when one was sent, and so is ``output_format``, for a structured output format (``output_format`` of
    ``parse``, or ``output_config.format``). ``thread`` is 1 when the request continues a thread, and
    ``mcp_servers`` is the number of MCP servers. Both are sent on ``client.beta.messages`` only. Every other key
    is the type of a content block of the system prompt or the messages, such as ``image`` or ``document``.
    """
    seen: dict[str, int] = {}

    def add(kind: Any, count: int = 1) -> None:
        name = kind if isinstance(kind, str) and _BLOCK_KIND.match(kind) else "other"
        seen[name] = seen.get(name, 0) + count

    def blocks(content: Any) -> None:
        if not content or isinstance(content, str) or not isinstance(content, Iterable):
            return
        for block in content:
            kind = _get(block, "type")
            if kind == "tool_result":
                inner = _get(block, "content")
                for part in (inner if inner and not isinstance(inner, str) and isinstance(inner, Iterable) else ()):
                    if _get(part, "type") != "text":
                        add(_get(part, "type"))
            elif kind not in _RECORDED_BLOCKS:
                add(kind)

    try:
        tools = params.get("tools")
        if tools and not tools_recorded:  # the SDK's "not given" values are false
            add("tools", len(tools) if hasattr(tools, "__len__") else 1)
        if _get(params.get("tool_choice") or None, "type"):
            add("tool_choice")
        if params.get("output_format") or _get(params.get("output_config") or None, "format"):
            add("output_format")  # a replay without the schema would grade free text against a structured answer
        if _get(params.get("thread") or None, "type") == "continue":
            add("thread")  # the API holds the earlier messages of the thread, and the span does not
        servers = params.get("mcp_servers")
        if servers:
            add("mcp_servers", len(servers) if hasattr(servers, "__len__") else 1)
        blocks(params.get("system") or None)
        for message in params.get("messages") or ():
            blocks(_get(message, "content"))
    except Exception:
        add("other")  # the request could not be read in full, so the span does not claim to hold all of it
    return seen


def _request_attributes(cfg: _Config, params: Mapping[str, Any], resolved: Resolved, *,
                        operation: str = "chat", run_id: Any = _UNSET) -> dict[str, Any]:
    out: dict[str, Any] = {"gen_ai.operation.name": operation}
    if cfg.provider:
        out["gen_ai.provider.name"] = cfg.provider
    region = cfg.region
    geo = params.get("inference_geo")
    if cfg.provider == "anthropic" and isinstance(geo, str) and geo:
        region = geo  # the first-party API prices a pinned inference region apart
    if region:
        out["cloud.region"] = region
    if params.get("model"):
        out["gen_ai.request.model"] = str(params["model"])
    for key, name in (("max_tokens", "gen_ai.request.max_tokens"), ("temperature", "gen_ai.request.temperature"),
                      ("top_p", "gen_ai.request.top_p")):
        if _number(params.get(key)) is not None:
            out[name] = params[key]
    resolved_run_id = _run_id(cfg.env) if run_id is _UNSET else run_id
    out.update(_identity(_agent_name(cfg.agent_name, cfg.env), resolved_run_id, cfg.task_id))
    if cfg.fingerprint_attributes:
        out.update(cfg.fingerprint_attributes)
    out.update(resolved.span_attributes())
    content = _content(cfg, system=params.get("system"), messages=params.get("messages"), tools=params.get("tools"))
    out.update(content)
    left_out = _not_recorded(params, tools_recorded="aq.content.tools_recorded" in content)
    if left_out:
        # A replay would not send what the model was sent, so Humax OS refuses to replay this request.
        out["aq.content.not_recorded"] = json.dumps(left_out, sort_keys=True)
    return out


def _response_attributes(cfg: _Config, message: Any) -> dict[str, Any]:
    if message is None:
        return {}
    out: dict[str, Any] = {}
    if _get(message, "model"):
        out["gen_ai.response.model"] = str(_get(message, "model"))
    if _get(message, "id"):
        out["gen_ai.response.id"] = str(_get(message, "id"))
    stop = _get(message, "stop_reason")
    if stop:
        out["gen_ai.response.finish_reasons"] = (str(stop),)
    usage = _get(message, "usage")
    geo = _get(usage, "inference_geo")
    if cfg.provider == "anthropic" and isinstance(geo, str) and _GEO.match(geo):
        out["cloud.region"] = geo  # where the request ran, which the first-party price depends on
    out.update(_usage_attributes(usage))
    out.update(_content(cfg, output=_get(message, "content"), stop_reason=stop))
    return out


# ── Tracing ───────────────────────────────────────────────────────────────

_TRACER_SLOT: list[Any] = [None, None]
_TRACER_LOCK = threading.Lock()


class _ChosenIds:
    """The SDK id generator of this module's own tracer, so a batch request gets IDs its results can find again."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.local = threading.local()

    def choose(self, trace_id: int, span_id: int) -> None:
        self.local.trace_id, self.local.span_id = trace_id, span_id

    def clear(self) -> None:
        self.local.trace_id = self.local.span_id = None

    def generate_trace_id(self) -> int:
        chosen = getattr(self.local, "trace_id", None)
        if chosen is None:
            return self.inner.generate_trace_id()
        self.local.trace_id = None
        return chosen

    def is_trace_id_random(self) -> bool:
        if getattr(self.local, "span_id", None) is not None:
            return False
        return bool(getattr(self.inner, "is_trace_id_random", lambda: False)())

    def generate_span_id(self) -> int:
        chosen = getattr(self.local, "span_id", None)
        if chosen is None:
            return self.inner.generate_span_id()
        self.local.span_id = None
        return chosen


def _tracer(provider: Any = None, env: Mapping[str, str] | None = None) -> Any:
    """This module's tracer on ``provider`` or the global provider, or None without OpenTelemetry or when disabled."""
    if tracing_disabled(env):
        return None
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    provider = provider if provider is not None else trace.get_tracer_provider()
    with _TRACER_LOCK:
        if _TRACER_SLOT[0] is provider:
            return _TRACER_SLOT[1]
        tracer = provider.get_tracer("humax_overrides.anthropic")
        if hasattr(tracer, "id_generator"):  # the OpenTelemetry SDK's tracer; only this tracer gets the wrapper
            tracer.id_generator = _ChosenIds(tracer.id_generator)
        _TRACER_SLOT[0], _TRACER_SLOT[1] = provider, tracer
        return tracer


def _trace_id(span: Any) -> str | None:
    context = span.get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


def _receipt_usage(usage: Any) -> tuple[int | None, int | None]:
    """Receipt token counts of Anthropic ``usage``, leaving cached input unknown rather than mispriced."""
    if usage is None:
        return None, None
    read = _count(_get(usage, "cache_read_input_tokens")) or 0
    write = _count(_get(usage, "cache_creation_input_tokens")) or 0
    # A receipt has no cache field, so a cached call reports unknown input rather than a wrong price.
    tokens_in = _count(_get(usage, "input_tokens")) if not (read or write) else None
    return tokens_in, _count(_get(usage, "output_tokens"))


def _materialize_iterable(value: Any, *, iter_only: bool = False) -> Any:
    if not value or isinstance(value, (str, bytes, bytearray, memoryview, list, tuple, Mapping)):
        return value
    return list(value) if isinstance(value, Iterator if iter_only else Iterable) else value


def _materialize_content(seq: Any, *, is_messages: bool) -> Any:
    seq = _materialize_iterable(seq, iter_only=not is_messages)
    if not isinstance(seq, (list, tuple)):
        return seq
    out: list[Any] | None = None
    for i, item in enumerate(seq):
        if not isinstance(item, Mapping) or "content" not in item or (not is_messages and item.get("type") != "tool_result"):
            continue
        content = item["content"]
        mat = _materialize_content(content, is_messages=False) if is_messages else _materialize_iterable(content, iter_only=True)
        if mat is not content:
            out = list(seq) if out is None else out
            out[i] = {**item, "content": mat}
    return seq if out is None else (tuple(out) if isinstance(seq, tuple) else out)


def _materialize_params(params: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    out = params
    changed = False
    for key in ("messages", "system"):
        if key in params:
            value = params[key]
            materialized = _materialize_content(value, is_messages=True) if key == "messages" else _materialize_iterable(value)
            if materialized is not value:
                if not changed:
                    out = dict(params)
                    changed = True
                out[key] = materialized
    return out, changed


class _Call:
    """The span of one model call, from the request to the end of its response."""

    def __init__(self, cfg: _Config, params: dict[str, Any], *,
                 resolved: Resolved | None = None, routed: bool = False,
                 record_fn: Callable[..., None] | None = None,
                 receipt_extra: Mapping[str, Any] | None = None) -> None:
        self.cfg = cfg
        self._run = _RUN.get()
        params, _ = _materialize_params(params)  # read once, for overrides, the span and the call
        self.resolved = resolved if resolved is not None else _resolve(cfg, params)
        self.params = _apply(params, self.resolved, routed=routed)
        self._record_fn = record_fn
        self._receipt_extra = receipt_extra
        self.span = None
        self.done = False
        try:
            tracer = _tracer(cfg.tracer_provider, cfg.env)
            if tracer is not None:
                from opentelemetry import trace
                model = self.params.get("model")
                self.span = tracer.start_span(f"chat {model}" if model else "chat", kind=trace.SpanKind.CLIENT,
                                              attributes=_request_attributes(cfg, self.params, self.resolved))
        except Exception:
            # Tracing never stops a model call.
            log.warning("aq_overrides could not start the span of a model call", exc_info=True)
            self.span = None

    def current(self) -> Any:
        """Our span as the current span, so the SDK's own span nests under it and is counted once."""
        return _current(self.span)

    def finish(self, message: Any) -> None:
        if self.done:
            return
        self.done = True
        try:
            self._record(message)
        except Exception:
            log.warning("aq_overrides could not record the receipt of a model call", exc_info=True)
        finally:
            if self.span is not None:
                _end(self.span, lambda: _response_attributes(self.cfg, message), answer=message)

    def _record(self, message: Any) -> None:
        usage = _get(message, "usage")
        span = self.span if self.span is not None else _NoSpan()
        if self._record_fn is not None:
            tokens_in, tokens_out = _receipt_usage(usage)
            sent_max = _count(self.params.get("max_tokens"))
            settings = replace(self.resolved, max_tokens=sent_max)
            self._record_fn(settings, tokens_in=tokens_in, tokens_out=tokens_out, span=span,
                            extra=self._receipt_extra or {})
        else:
            current = self._run
            if current is not None:
                current.last = self.resolved
                if self.span is not None and current.trace_id is None:
                    current.trace_id = _trace_id(self.span)
                tokens_in, tokens_out = _receipt_usage(usage)
                current.receipts.record_settings(self.resolved, MAIN_NODE, tokens_in=tokens_in,
                                                 tokens_out=tokens_out, span=span)

    def fail(self, exc: BaseException | None, message: Any = None, error: str | None = None) -> None:
        if self.done:
            return
        self.done = True
        if self.span is None:
            return
        _end(self.span, lambda: _response_attributes(self.cfg, message), exc, error, redact=self.cfg.redact)


@contextmanager
def _current(span: Any) -> Iterator[None]:
    """``span`` as the current span inside the block. Nothing changes when there is no span."""
    if span is None:
        yield
        return
    from opentelemetry import trace
    with trace.use_span(span, end_on_exit=False, record_exception=False, set_status_on_exception=False):
        yield


def _record_exception(span: Any, exc: BaseException, redact: Callable[[str], str | None] | None, *,
                      type_only: bool = False, escaped: bool = False) -> None:
    """Record ``exc`` on ``span``, running ``exception.message`` and ``exception.stacktrace`` through ``redact``."""
    if redact is None and not type_only:
        span.record_exception(exc)
        return
    module = type(exc).__module__
    qualname = type(exc).__qualname__
    attributes: dict[str, str] = {
        "exception.type": f"{module}.{qualname}" if module and module != "builtins" else qualname,
        "exception.escaped": "True" if escaped else "False",
    }
    if type_only:
        span.add_event("exception", attributes=attributes)
        return
    try:
        raw_message = str(exc)
        raw_stacktrace = "".join(traceback.format_exception(type(exc), value=exc, tb=exc.__traceback__))
    except Exception:
        # Reading a broken __str__ never blocks ending the span or leaks unredacted text.
        span.add_event("exception", attributes=attributes)
        return
    try:
        message = redact(raw_message)
        stacktrace = redact(raw_stacktrace)
    except Exception:
        # The customer's redaction failed, so neither the message nor the stacktrace leaves the process.
        span.set_attribute("aq.redaction.failed", True)
    else:
        if any(v is not None and not isinstance(v, str) for v in (message, stacktrace)):
            span.set_attribute("aq.redaction.failed", True)
            message = stacktrace = None
        if message is not None:
            attributes["exception.message"] = message
        if stacktrace is not None:
            attributes["exception.stacktrace"] = stacktrace
    span.add_event("exception", attributes=attributes)


def _set_ok(span: Any, answer: Any) -> None:
    """Status OK when Claude finished ``answer``: it stopped with ``end_turn`` or ``stop_sequence``.

    Humax OS reads status OK as delivered. Any other stop reason, such as a tool call or a token limit, leaves the
    status as it is. So does a stream that ended before ``message_stop``. A status that is already set stays.
    """
    from opentelemetry.trace import Status, StatusCode
    if (_get(answer, "stop_reason") in ("end_turn", "stop_sequence") and not _get(answer, "_partial")
            and getattr(getattr(span, "status", None), "status_code", None) is StatusCode.UNSET):
        span.set_status(Status(StatusCode.OK))


def _end(span: Any, attributes: Callable[[], dict[str, Any]], exc: BaseException | None = None,
         error: str | None = None, *, redact: Callable[[str], str | None] | None = None, answer: Any = None) -> None:
    """End ``span`` with its response attributes. A failure to read the response never reaches the caller.

    ``exc``, or an ``error`` text without an exception ("" for none), ends it with status ERROR. A finished
    ``answer`` ends it with status OK.
    """
    try:
        span.set_attributes(attributes())
        if exc is not None or error is not None:
            from opentelemetry.trace import Status, StatusCode
            if exc is not None:
                _record_exception(span, exc, redact)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__ if exc is not None else error or None))
        else:
            _set_ok(span, answer)
    except Exception:
        log.warning("aq_overrides could not read the response of a model call", exc_info=True)
    finally:
        span.end()


class _NoSpan:
    """Keeps a receipt off any span when OpenTelemetry is not installed."""

    def set_attribute(self, key: str, value: Any) -> None:
        pass


# ── Streams ───────────────────────────────────────────────────────────────


class _Accumulator:
    """The message a raw event stream builds: model, usage, text, thinking and tool calls."""

    def __init__(self) -> None:
        # ``_partial`` goes when the stream reaches ``message_stop``.
        self.message: dict[str, Any] = {"content": [], "usage": {}, "_partial": True}
        self._blocks: dict[int, dict[str, Any]] = {}
        self._chars, self._ignored_chars, self._max_idx = 0, 0, -1

    def _take(self, value: str, *, ignored: bool = False) -> str:
        used = self._ignored_chars if ignored else self._chars
        if not value or used >= MAX_CONTENT_CHARS:
            return ""
        room = MAX_CONTENT_CHARS - used
        kept = value[:room] if len(value) > room else value
        if ignored:
            self._ignored_chars += len(kept)
        else:
            self._chars += len(kept)
        return kept

    def _resolve_block(self, event: Any) -> dict[str, Any] | None:
        raw_index = _get(event, "index")
        if raw_index is None:
            return self.message["content"][-1] if self.message["content"] else None
        idx = _count(raw_index)
        return self._blocks.get(idx) if idx is not None else None

    def add(self, event: Any) -> None:
        kind = _get(event, "type")
        if kind == "message_start":
            start = _get(event, "message")
            usage = _plain(_get(start, "usage"))
            self._blocks = {}
            self._chars, self._ignored_chars, self._max_idx = 0, 0, -1
            self.message = {
                "id": _get(start, "id"),
                "model": _get(start, "model"),
                "content": [],
                "usage": dict(usage) if isinstance(usage, Mapping) else {},
                "_partial": True,
            }
        elif kind == "content_block_start":
            block = _plain(_get(event, "content_block")) or {}
            block = dict(block) if isinstance(block, Mapping) else {}
            if block.get("type") in ("tool_use", "server_tool_use"):
                block["_json"] = ""
            idx = _count(_get(event, "index"))
            if idx is None:
                idx = len(self._blocks)
                while idx in self._blocks:
                    idx += 1
            if idx not in self._blocks and len(self._blocks) >= _MAX_CONTENT_BLOCKS:
                return
            for k in ("text", "thinking", "signature", "_json"):
                if isinstance(block.get(k), str):
                    block[k] = self._take(block[k], ignored=k in ("thinking", "signature"))
            self._blocks[idx] = block
            if idx > self._max_idx:
                self.message["content"].append(block)
                self._max_idx = idx
            else:
                self.message["content"] = [self._blocks[k] for k in sorted(self._blocks)]
        elif kind == "content_block_delta":
            block = self._resolve_block(event)
            if block is None:
                return
            delta = _get(event, "delta")
            delta_type = _get(delta, "type")
            for dt, key, dkey in (("text_delta", "text", "text"), ("input_json_delta", "_json", "partial_json"),
                                  ("thinking_delta", "thinking", "thinking"), ("signature_delta", "signature", "signature")):
                if delta_type == dt:
                    piece = self._take(str(_get(delta, dkey) or ""), ignored=key in ("thinking", "signature"))
                    if piece:
                        prev = block.get(key)
                        block[key] = (prev if isinstance(prev, str) else "" if key == "_json" else str(prev or "")) + piece
                    break
        elif kind == "message_delta":
            stop_reason = _get(_get(event, "delta"), "stop_reason")
            if stop_reason is not None:
                self.message["stop_reason"] = stop_reason
            usage = _plain(_get(event, "usage")) or {}
            for key, value in (usage.items() if isinstance(usage, Mapping) else ()):
                if value is not None:
                    self.message["usage"][key] = value
        elif kind == "message_stop":
            self.message.pop("_partial", None)

    def result(self) -> dict[str, Any]:
        for block in self.message["content"]:
            if "_json" in block:
                text = block.pop("_json")
                if not isinstance(text, str):
                    continue
                try:
                    block["input"] = json.loads(text) if text else block.get("input")
                except ValueError:
                    block["input"] = text
        return self.message


class _Stream:
    """A raw event stream (``create(stream=True)``). The span ends when the stream is read or closed."""

    def __init__(self, inner: Any, call: _Call) -> None:
        self._inner, self._call, self._acc = inner, call, _Accumulator()
        self._error: str | None = None
        self._context_depth = 0
        self._ended = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _observe(self, event: Any) -> None:
        try:
            kind = _error_type(event)
            if kind is not None:
                self._error = kind
            else:
                self._acc.add(event)
        except Exception:
            log.warning("aq_overrides could not read a stream event", exc_info=True)

    def _finish(self, exc: BaseException | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        try:
            message: Any = self._acc.result()
        except Exception:
            log.warning("aq_overrides could not assemble the stream response", exc_info=True)
            message = None
        if exc is not None:
            if self._error is not None:
                self._call.fail(exc, message, self._error)
            else:
                self._call.fail(exc, message)
        elif self._error is not None:
            self._call.fail(None, message, self._error)
        else:
            self._call.finish(message)

    def _close(self, exc: BaseException | None = None) -> None:
        close_exc = exc
        try:
            close = getattr(self._inner, "close", None)
            if callable(close):
                close()
        except BaseException as err:
            if close_exc is None:
                close_exc = err
            raise
        finally:
            if not self._context_depth:
                self._finish(close_exc)

    def __iter__(self) -> Iterator[Any]:
        try:
            for event in self._inner:
                self._observe(event)
                yield event
        except GeneratorExit:
            # The caller stopped reading early. Inside a `with` block, `__exit__` ends the span so any
            # exception raised in the block is recorded as a failure rather than masked as OK.
            if not self._context_depth:
                self._finish()
            raise
        except BaseException as exc:
            self._finish(exc)
            raise
        if not self._context_depth:
            self._finish()

    def __next__(self) -> Any:
        try:
            event = next(self._inner)
        except StopIteration:
            if not self._context_depth:
                self._finish()
            raise
        except BaseException as exc:
            self._finish(exc)
            raise
        self._observe(event)
        return event

    def __enter__(self) -> _Stream:
        self._context_depth += 1
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        self._context_depth = max(0, self._context_depth - 1)
        if not self._context_depth:
            self._close(exc)

    def close(self) -> None:
        self._close()


class _AsyncStream:
    """The async raw event stream."""

    def __init__(self, inner: Any, call: _Call) -> None:
        self._inner, self._call, self._acc = inner, call, _Accumulator()
        self._error: str | None = None
        self._context_depth = 0
        self._ended = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _observe(self, event: Any) -> None:
        try:
            kind = _error_type(event)
            if kind is not None:
                self._error = kind
            else:
                self._acc.add(event)
        except Exception:
            log.warning("aq_overrides could not read a stream event", exc_info=True)

    def _finish(self, exc: BaseException | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        try:
            message: Any = self._acc.result()
        except Exception:
            log.warning("aq_overrides could not assemble the stream response", exc_info=True)
            message = None
        if exc is not None:
            if self._error is not None:
                self._call.fail(exc, message, self._error)
            else:
                self._call.fail(exc, message)
        elif self._error is not None:
            self._call.fail(None, message, self._error)
        else:
            self._call.finish(message)

    async def _close(self, exc: BaseException | None = None, *, prefer_aclose: bool = False) -> None:
        close_exc = exc
        try:
            names = ("aclose", "close") if prefer_aclose else ("close", "aclose")
            close = next((fn for n in names if callable(fn := getattr(self._inner, n, None))), None)
            if close is not None:
                res = close()
                if inspect.isawaitable(res):
                    await res
        except BaseException as err:
            if close_exc is None:
                close_exc = err
            raise
        finally:
            if not self._context_depth:
                self._finish(close_exc)

    async def __aiter__(self) -> Any:
        try:
            async for event in self._inner:
                self._observe(event)
                yield event
        except GeneratorExit:
            # The caller stopped reading early. Inside an `async with` block, `__aexit__` ends the span so any
            # exception raised in the block is recorded as a failure rather than masked as OK.
            if not self._context_depth:
                self._finish()
            raise
        except BaseException as exc:
            self._finish(exc)
            raise
        if not self._context_depth:
            self._finish()

    async def __anext__(self) -> Any:
        try:
            event = await self._inner.__anext__()
        except StopAsyncIteration:
            if not self._context_depth:
                self._finish()
            raise
        except BaseException as exc:
            self._finish(exc)
            raise
        self._observe(event)
        return event

    async def __aenter__(self) -> _AsyncStream:
        self._context_depth += 1
        return self

    async def __aexit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        self._context_depth = max(0, self._context_depth - 1)
        if not self._context_depth:
            await self._close(exc)

    async def close(self) -> None:
        await self._close()

    async def aclose(self) -> None:
        await self._close(prefer_aclose=True)


def _snapshot(stream: Any) -> Any:
    """The message an SDK ``MessageStream`` has built so far, or None before its first event."""
    try:
        getter = getattr(stream, "_current_snapshot_or_none", None)
        return getter() if callable(getter) else stream.current_message_snapshot
    except Exception:
        return None


class _StreamManager:
    """``messages.stream(...)``: the SDK's stream manager, with a span from entry to exit."""

    def __init__(self, inner: Any, call: _Call) -> None:
        self._inner, self._call, self._stream = inner, call, None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __enter__(self) -> Any:
        try:
            with self._call.current():
                self._stream = self._inner.__enter__()
        except BaseException as exc:
            self._call.fail(exc)
            raise
        return self._stream

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        exit_exc = exc
        try:
            return self._inner.__exit__(exc_type, exc, tb)
        except BaseException as err:
            if exit_exc is None:
                exit_exc = err
            raise
        finally:
            self._end(exit_exc)

    async def __aenter__(self) -> Any:
        try:
            with self._call.current():
                self._stream = await self._inner.__aenter__()
        except BaseException as error:
            self._call.fail(error)
            raise
        return self._stream

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        exit_exc = exc
        try:
            return await self._inner.__aexit__(exc_type, exc, tb)
        except BaseException as err:
            if exit_exc is None:
                exit_exc = err
            raise
        finally:
            self._end(exit_exc)

    def _end(self, exc: BaseException | None) -> None:
        message = _snapshot(self._stream) if self._stream is not None else None
        if exc is not None:
            self._call.fail(exc, message)
        else:
            self._call.finish(message)


# ── Batches ───────────────────────────────────────────────────────────────


def _batch_ids(batch_id: str, custom_id: str) -> tuple[int, int]:
    """The trace and span ID of one batch request, the same in every process that knows the two IDs."""
    digest = hashlib.sha256(f"aq.batch\0{batch_id}\0{custom_id}".encode()).digest()
    trace_id = int.from_bytes(digest[:16], "big") or 1
    span_id = int.from_bytes(digest[16:24], "big") or 1
    return trace_id, span_id


class _Batches:
    """``messages.batches``: a span per request at create, joined by the result span when results are read."""

    def __init__(self, inner: Any, cfg: _Config) -> None:
        self._inner, self._cfg = inner, cfg

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def with_raw_response(self) -> _RawBatches:
        return _RawBatches(self)

    @property
    def with_streaming_response(self) -> _StreamingBatches:
        return _StreamingBatches(self)

    def create(self, *args: Any, requests: Iterable[Any], **kwargs: Any) -> Any:
        return self._create(args, requests, kwargs, raw=False)

    def _plan_requests(self, requests: Iterable[Any]) -> tuple[list[Any], list[Any]]:
        requests = list(requests)
        planned = []
        changed = []
        for request in requests:
            raw_params = dict(_get(request, "params") or {})
            params, materialized = _materialize_params(raw_params)
            resolved = _resolve(self._cfg, params)
            sent = _apply(params, resolved)
            changed.append(materialized or sent is not params)
            planned.append((str(_get(request, "custom_id")), sent, resolved))
        if any(changed):
            requests = [
                ({**(dict(r) if isinstance(r, Mapping) else {"custom_id": custom_id}), "params": sent} if mod else r)
                for r, (custom_id, sent, _), mod in zip(requests, planned, changed, strict=True)
            ]
        return requests, planned

    @staticmethod
    def _record_run(current: Run | None, planned: list[Any]) -> None:
        if current is not None and (applied := next((r for _, _, r in reversed(planned) if r.overrides_applied), None)):
            current.last = applied

    def _create(self, args: tuple[Any, ...], requests: Iterable[Any], kwargs: Mapping[str, Any], *, raw: bool) -> Any:
        current, run_id = _RUN.get(), _run_id(self._cfg.env)
        mark = _response_mark(kwargs)
        is_raw, is_stream = raw or mark in ("raw", "true"), not raw and mark == "stream"
        requests, planned = self._plan_requests(requests)
        target = self._inner.with_raw_response if raw else self._inner
        started = time.time_ns()
        try:
            result = target.create(*args, requests=requests, **kwargs)
        except BaseException as exc:
            self._failed(exc, started, run_id=run_id)
            raise
        if inspect.isawaitable(result):
            return self._acreate(result, planned, started, is_raw, is_stream, current, run_id)
        if is_stream:
            return _wrap_streaming_batch_create(result, self, planned, started, current, run_id)
        self._submitted(result, planned, started, is_raw=is_raw, current=current, run_id=run_id)
        return result

    def _create_streaming(self, args: tuple[Any, ...], requests: Iterable[Any], kwargs: Mapping[str, Any]) -> Any:
        current, run_id = _RUN.get(), _run_id(self._cfg.env)
        items, planned = self._plan_requests(requests)
        call = _BatchCall(self, planned, time.time_ns(), current, run_id)
        try:
            manager = self._inner.with_streaming_response.create(*args, requests=items, **kwargs)
        except BaseException as exc:
            call.fail(exc)
            raise
        return _StreamingResponseManager(manager, call)  # type: ignore[arg-type]

    def _submitted(self, result: Any, planned: list[Any], started: int, *, is_raw: bool = False,
                   current: Run | None = None, run_id: Any = _UNSET) -> None:
        self._record_run(current, planned)
        try:
            batch = result.parse() if is_raw else result
            self._request_spans(batch, planned, started, run_id=run_id)
        except Exception:
            log.warning("aq_overrides could not record the requests of a batch", exc_info=True)

    async def _acreate(self, awaitable: Any, planned: list[Any], started: int, is_raw: bool = False,
                       is_stream: bool = False, current: Run | None = None, run_id: Any = _UNSET) -> Any:
        try:
            result = await awaitable
        except BaseException as exc:
            self._failed(exc, started, run_id=run_id)
            raise
        if is_stream:
            return _wrap_streaming_batch_create(result, self, planned, started, current, run_id)
        batch = result
        if is_raw:
            try:
                parsed = result.parse()
                batch = await parsed if inspect.isawaitable(parsed) else parsed
            except Exception:
                self._record_run(current, planned)
                log.warning("aq_overrides could not record the requests of a batch", exc_info=True)
                return result
        self._submitted(batch, planned, started, is_raw=False, current=current, run_id=run_id)
        return result

    def _failed(self, exc: BaseException, started: int, *, run_id: Any = _UNSET) -> None:
        span = None
        try:
            tracer = _tracer(self._cfg.tracer_provider, self._cfg.env)
            if tracer is None:
                return
            from opentelemetry.trace import Status, StatusCode
            rid = _run_id(self._cfg.env) if run_id is _UNSET else run_id
            span = tracer.start_span("anthropic.batch.create", start_time=started, attributes={
                "aq.batch": True, **_identity(_agent_name(self._cfg.agent_name, self._cfg.env), rid, self._cfg.task_id)})
            _record_exception(span, exc, self._cfg.redact)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
        except Exception:
            log.warning("aq_overrides could not record the failure of a batch request", exc_info=True)
        finally:
            if span is not None:
                try:
                    span.end()
                except Exception:
                    log.warning("aq_overrides could not end the failure span of a batch request", exc_info=True)

    def _request_spans(self, batch: Any, planned: list[Any], started: int, *, run_id: Any = _UNSET) -> None:
        """One root span per request, with IDs from the batch and custom IDs, so the result can join it."""
        tracer = _tracer(self._cfg.tracer_provider, self._cfg.env)
        batch_id = _get(batch, "id")
        if tracer is None or not batch_id:
            return
        from opentelemetry import trace
        caller = trace.get_current_span().get_span_context()
        links = [trace.Link(caller)] if caller.is_valid else None
        chooser = getattr(tracer, "id_generator", None)
        for custom_id, params, resolved in planned:
            attributes = _request_attributes(self._cfg, params, resolved, operation="invoke_agent", run_id=run_id)
            attributes.update({"aq.batch": True, "aq.batch.id": str(batch_id), "aq.batch.custom_id": custom_id})
            if isinstance(chooser, _ChosenIds):
                chooser.choose(*_batch_ids(str(batch_id), custom_id))
            try:
                span = tracer.start_span(f"batch_request {custom_id}", context=trace.set_span_in_context(
                    trace.INVALID_SPAN), kind=trace.SpanKind.CLIENT, attributes=attributes, links=links,
                    start_time=started)
            finally:
                if isinstance(chooser, _ChosenIds):
                    chooser.clear()
            span.end()

    def results(self, *args: Any, **kwargs: Any) -> Any:
        return self._results(args, kwargs, raw=False)

    def _results(self, args: tuple[Any, ...], kwargs: Mapping[str, Any], *, raw: bool) -> Any:
        batch_id = str(args[0] if args else kwargs.get("message_batch_id"))
        is_raw = raw or _response_mark(kwargs) in ("raw", "true", "stream")
        target = self._inner.with_raw_response if raw else self._inner
        result = target.results(*args, **kwargs)
        if inspect.isawaitable(result):
            return self._aresults(result, batch_id, is_raw)
        return _wrap_raw_results(result, self._cfg, batch_id) if is_raw else _Results(result, self._cfg, batch_id)

    def _results_streaming(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        batch_id = str(args[0] if args else kwargs.get("message_batch_id"))
        return _StreamingBatchResultsManager(self._inner.with_streaming_response.results(*args, **kwargs),
                                             self._cfg, batch_id)

    async def _aresults(self, awaitable: Any, batch_id: str, is_raw: bool = False) -> Any:
        awaited = await awaitable
        if is_raw:
            return _wrap_raw_results(awaited, self._cfg, batch_id, is_async=True)
        return _AsyncResults(awaited, self._cfg, batch_id)


class _RawBatches:
    """``messages.batches.with_raw_response``: returns the raw SDK response unchanged while emitting batch spans."""

    def __init__(self, batches: _Batches) -> None:
        self._batches = batches

    def __getattr__(self, name: str) -> Any:
        return getattr(self._batches._inner.with_raw_response, name)

    def create(self, *args: Any, requests: Iterable[Any], **kwargs: Any) -> Any:
        return self._batches._create(args, requests, kwargs, raw=True)

    def results(self, *args: Any, **kwargs: Any) -> Any:
        return self._batches._results(args, kwargs, raw=True)


class _BatchCall:
    """Adapter letting :class:`_StreamingResponseManager` trace ``batches.with_streaming_response.create``."""

    params: Mapping[str, Any] = {}

    def __init__(self, batches: _Batches, planned: list[Any], started: int,
                 current: Run | None = None, run_id: Any = _UNSET) -> None:
        self._batches, self._planned, self._started = batches, planned, started
        self._run, self._run_id = current, run_id

    def current(self) -> Any:
        self._started = time.time_ns()
        return _current(None)

    def finish(self, batch: Any) -> None:
        if batch is None:
            self._batches._record_run(self._run, self._planned)
            return
        self.fail(None, batch)

    def fail(self, exc: BaseException | None, batch: Any = None, error: str | None = None) -> None:
        if batch is not None:
            self._batches._submitted(batch, self._planned, self._started, is_raw=False,
                                     current=self._run, run_id=self._run_id)
        elif exc is not None:
            self._batches._failed(exc, self._started, run_id=self._run_id)


def _wrap_streaming_batch_create(response: Any, batches: _Batches, planned: list[Any], started: int,
                                 current: Run | None = None, run_id: Any = _UNSET) -> Any:
    try:
        tap = _ResponseTap(response, {})
    except Exception:
        return response
    call, done = _BatchCall(batches, planned, started, current, run_id), False

    def emit() -> None:
        nonlocal done
        if done:
            return
        done = True
        mgr = _StreamingResponseManager(None, call)  # type: ignore[arg-type]
        mgr._stream = tap
        mgr._end(None)

    close = getattr(response, "close", None)
    if callable(close):
        def traced_close(*args: Any, **kwargs: Any) -> Any:
            try:
                res = close(*args, **kwargs)
            except BaseException:
                emit()
                raise
            if not inspect.isawaitable(res):
                emit()
                return res

            async def _aclose() -> Any:
                try:
                    return await res
                finally:
                    emit()
            return _aclose()
        try:
            response.close = traced_close
        except Exception:
            pass
    return response


class _StreamingBatchResultsManager:
    """Context manager for ``messages.batches.with_streaming_response.results``."""

    def __init__(self, inner: Any, cfg: _Config, batch_id: str) -> None:
        self._inner, self._cfg, self._batch_id = inner, cfg, batch_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __enter__(self) -> Any:
        return _wrap_raw_results(self._inner.__enter__(), self._cfg, self._batch_id)

    def __exit__(self, *args: Any) -> Any:
        return self._inner.__exit__(*args)

    async def __aenter__(self) -> Any:
        return _wrap_raw_results(await self._inner.__aenter__(), self._cfg, self._batch_id, is_async=True)

    async def __aexit__(self, *args: Any) -> Any:
        return await self._inner.__aexit__(*args)


class _StreamingBatches:
    """``messages.batches.with_streaming_response``: traces batch calls while returning the SDK response."""

    def __init__(self, batches: _Batches) -> None:
        self._batches = batches

    def __getattr__(self, name: str) -> Any:
        return getattr(self._batches._inner.with_streaming_response, name)

    def create(self, *args: Any, requests: Iterable[Any], **kwargs: Any) -> Any:
        return self._batches._create_streaming(args, requests, kwargs)

    def results(self, *args: Any, **kwargs: Any) -> Any:
        return self._batches._results_streaming(args, kwargs)


def _wrap_raw_results(response: Any, cfg: _Config, batch_id: str, *, is_async: bool = False) -> Any:
    """Wrap ``response.parse`` on a raw batch-results response so iteration harvests each result span."""
    parse = getattr(response, "parse", None)
    if callable(parse):
        def traced_parse(*args: Any, **kwargs: Any) -> Any:
            decoder = parse(*args, **kwargs)
            if inspect.isawaitable(decoder):
                async def _aparse() -> Any:
                    dec = await decoder
                    return _AsyncResults(dec, cfg, batch_id) if hasattr(dec, "__aiter__") else _Results(dec, cfg, batch_id)
                return _aparse()
            wrap_cls = _AsyncResults if is_async and hasattr(decoder, "__aiter__") else _Results
            return wrap_cls(decoder, cfg, batch_id)
        try:
            response.parse = traced_parse
        except Exception:
            pass
    return response


def _harvest(cfg: _Config, batch_id: str, item: Any) -> None:
    try:
        _result_span(cfg, batch_id, item)
    except Exception:
        log.warning("aq_overrides could not record a batch result", exc_info=True)


def _result_span(cfg: _Config, batch_id: str, item: Any) -> None:
    """The model span of one batch result, a child of its request's span."""
    tracer = _tracer(cfg.tracer_provider, cfg.env)
    if tracer is None:
        return
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode
    custom_id = str(_get(item, "custom_id"))
    outcome = _get(item, "result")
    kind = str(_get(outcome, "type") or "unknown")
    message = _get(outcome, "message") if kind == "succeeded" else None
    attributes: dict[str, Any] = {"gen_ai.operation.name": "chat", "aq.batch": True, "aq.batch.id": batch_id,
                                  "aq.batch.custom_id": custom_id, "aq.batch.result": kind}
    if cfg.provider:
        attributes["gen_ai.provider.name"] = cfg.provider
    if cfg.region:
        attributes["cloud.region"] = cfg.region
    attributes.update(_identity(_agent_name(cfg.agent_name, cfg.env), _run_id(cfg.env), cfg.task_id))
    attributes.update(_response_attributes(cfg, message))
    if isinstance(getattr(tracer, "id_generator", None), _ChosenIds):
        trace_id, span_id = _batch_ids(batch_id, custom_id)
        parent = trace.NonRecordingSpan(trace.SpanContext(trace_id, span_id, is_remote=True,
                                                          trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED)))
        context = trace.set_span_in_context(parent)
    else:
        context = None  # without the OpenTelemetry SDK the IDs cannot be chosen, so the result stays apart
    model = _get(message, "model")
    span = tracer.start_span(f"chat {model}" if model else "chat", context=context, kind=trace.SpanKind.CLIENT,
                             attributes=attributes)
    if kind != "succeeded":
        error = _get(_get(_get(outcome, "error"), "error"), "type") or kind
        span.set_status(Status(StatusCode.ERROR, f"The batch request ended as {kind}: {error}."))
    else:
        _set_ok(span, message)
    span.end()


class _Results:
    """The results of a batch, read as they come, with a span per result."""

    def __init__(self, inner: Any, cfg: _Config, batch_id: str) -> None:
        self._inner, self._cfg, self._batch_id = inner, cfg, batch_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __iter__(self) -> Iterator[Any]:
        for item in self._inner:
            _harvest(self._cfg, self._batch_id, item)
            yield item

    def __next__(self) -> Any:
        item = next(self._inner)
        _harvest(self._cfg, self._batch_id, item)
        return item


class _AsyncResults:
    def __init__(self, inner: Any, cfg: _Config, batch_id: str) -> None:
        self._inner, self._cfg, self._batch_id = inner, cfg, batch_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def __aiter__(self) -> Any:
        async for item in self._inner:
            _harvest(self._cfg, self._batch_id, item)
            yield item

    async def __anext__(self) -> Any:
        item = await self._inner.__anext__()
        _harvest(self._cfg, self._batch_id, item)
        return item


# ── The client ────────────────────────────────────────────────────────────


# The SDK's own mark of a call whose caller asked for the response object, not the message. "raw" is
# ``with_raw_response`` ("true" in older SDK versions). "stream" is ``with_streaming_response``.
_RAW_HEADER = "X-Stainless-Raw-Response"


def _response_mark(params: Mapping[str, Any]) -> str | None:
    """The SDK's mark on a call made through ``client.with_raw_response`` or ``client.with_streaming_response``."""
    headers = params.get("extra_headers")
    mark = headers.get(_RAW_HEADER) if isinstance(headers, Mapping) else None
    return mark if isinstance(mark, str) and mark else None


def _parsed(response: Any, call: _Call, mark: str) -> Any:
    """The message of a raw response, read with the SDK's own ``parse``. An awaitable on an async client.

    None when only the caller can read the answer: a call that streams, or ``with_streaming_response``. The span
    of such a call has no tokens and no answer. The SDK keeps what ``parse`` returns, so the caller's own
    ``parse`` gets the same message.
    """
    if mark not in ("raw", "true") or call.params.get("stream"):
        return None
    try:
        return response.parse()
    except Exception:
        log.warning("aq_overrides could not read the raw response of a model call", exc_info=True)
        return None


class _Messages:
    """``client.messages`` or ``client.beta.messages``, with a span and the override on each model call.

    The model calls are ``create``, ``parse``, ``stream``, ``batches`` and ``with_raw_response``.
    """

    def __init__(self, inner: Any, cfg: _Config, *,
                 plan: Callable[[bool], tuple[Any, _Config, Resolved, Callable[..., None], Mapping[str, Any]]]
                 | None = None,
                 beta: bool = False) -> None:
        self._inner, self._cfg = inner, cfg
        self._plan_fn, self._beta = plan, beta
        self._batches: _Batches | None = None

    def _target(self) -> Any:
        return self._plan_fn(self._beta)[0] if self._plan_fn is not None else self._inner

    def _begin(self, params: dict[str, Any]) -> tuple[Any, _Call]:
        if self._plan_fn is None:
            return self._inner, _Call(self._cfg, params)
        inner, cfg, resolved, record_fn, extra = self._plan_fn(self._beta)
        return inner, _Call(cfg, params, resolved=resolved, routed=True, record_fn=record_fn, receipt_extra=extra)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._target(), name)

    @property
    def batches(self) -> _Batches:
        if self._plan_fn is not None:
            inner, cfg, _, _, _ = self._plan_fn(self._beta)
            return _Batches(inner.batches, cfg)
        if self._batches is None:
            self._batches = _Batches(self._inner.batches, self._cfg)
        return self._batches

    @property
    def with_raw_response(self) -> _RawMessages:
        return _RawMessages(self)

    @property
    def with_streaming_response(self) -> _StreamingMessages:
        return _StreamingMessages(self)

    def create(self, *args: Any, **params: Any) -> Any:
        return self._send("create", args, params)

    def parse(self, *args: Any, **params: Any) -> Any:
        return self._send("parse", args, params)

    def _send(self, method_name: str, args: tuple[Any, ...], params: dict[str, Any], raw: bool = False) -> Any:
        """One model call through ``method_name``. ``raw`` says the SDK returns its response object, not the message.

        The caller always gets that response object as the SDK made it.
        """
        inner, call = self._begin(params)
        try:
            target = inner.with_raw_response if raw else inner
            method = getattr(target, method_name)
            mark = "raw" if raw else _response_mark(call.params)
            with call.current():
                result = method(*args, **call.params)
        except BaseException as exc:
            call.fail(exc)
            raise
        if inspect.isawaitable(result):
            return self._asend(result, call, mark)
        if mark:
            call.finish(_parsed(result, call, mark))
            return result
        return self._done(result, call)

    async def _asend(self, awaitable: Any, call: _Call, mark: str | None) -> Any:
        try:
            with call.current():
                result = await awaitable
        except BaseException as exc:
            call.fail(exc)
            raise
        if not mark:
            return self._done(result, call)
        message = _parsed(result, call, mark)
        if inspect.isawaitable(message):
            try:
                message = await message
            except Exception:
                log.warning("aq_overrides could not read the raw response of a model call", exc_info=True)
                message = None
        call.finish(message)
        return result

    @staticmethod
    def _done(result: Any, call: _Call) -> Any:
        if call.params.get("stream") is True:
            return _AsyncStream(result, call) if hasattr(result, "__aiter__") else _Stream(result, call)
        call.finish(result)
        return result

    def stream(self, *args: Any, **params: Any) -> Any:
        inner, call = self._begin(params)
        try:
            manager = inner.stream(*args, **call.params)
        except BaseException as exc:
            call.fail(exc)
            raise
        return _StreamManager(manager, call)


class _RawMessages:
    """``messages.with_raw_response``. ``create``, ``parse`` and ``batches`` get spans and overrides.

    The caller gets the SDK's own response object. The span of a call with ``stream=True`` has no tokens and no
    answer, because only the caller reads its events. Everything else passes through as it is, such as
    ``count_tokens``.
    """

    def __init__(self, messages: _Messages) -> None:
        self._messages = messages

    def __getattr__(self, name: str) -> Any:
        return getattr(self._messages._target().with_raw_response, name)

    @property
    def batches(self) -> Any:
        return self._messages.batches.with_raw_response

    def create(self, *args: Any, **params: Any) -> Any:
        return self._messages._send("create", args, params, raw=True)

    def parse(self, *args: Any, **params: Any) -> Any:
        return self._messages._send("parse", args, params, raw=True)


class _ResponseTap:
    """Passively observes reads and parses on a ``with_streaming_response`` response without changing its class."""

    def __init__(self, response: Any, params: Mapping[str, Any]) -> None:
        headers = getattr(response, "headers", None)
        ct = str(headers.get("content-type") or "").lower() if hasattr(headers, "get") else ""
        enc = str(headers.get("content-encoding") or "").lower() if hasattr(headers, "get") else ""
        self._encoded = any(part.strip() not in ("", "identity") for part in enc.split(","))
        self._in_decoded = 0
        self._streaming = bool(getattr(response, "_is_sse_stream", False) or params.get("stream") is True
                               or "text/event-stream" in ct)
        self._acc, self._buf, self._chunks = _Accumulator(), bytearray(), []
        self._data_lines: list[str] = []
        self._buf_drop, self._data_chars, self._data_drop = False, 0, False
        self._event_name: str | None = None
        self._last_chunk_ended_cr = False
        self._bytes_seen = 0
        self._parsed: Any = None
        self.exc: BaseException | None = None
        self.error: str | None = None
        self._intercept(response, "parse", lambda orig: self._wrap_call(orig, is_parse=True))
        http = getattr(response, "http_response", None)
        if http is not None:
            for name, fn in (("iter_bytes", lambda o: self._wrap_iter(o, is_async=False)),
                             ("aiter_bytes", lambda o: self._wrap_iter(o, is_async=True)),
                             ("iter_raw", lambda o: self._wrap_iter(o, is_async=False, is_raw=True)),
                             ("aiter_raw", lambda o: self._wrap_iter(o, is_async=True, is_raw=True)),
                             ("read", self._wrap_call), ("aread", self._wrap_call)):
                self._intercept(http, name, fn)

    def _intercept(self, obj: Any, name: str, factory: Callable[[Any], Any]) -> None:
        orig = getattr(obj, name, None)
        if callable(orig):
            try:
                setattr(obj, name, factory(orig))
            except Exception:
                pass

    def _on_data(self, data: Any, is_parse: bool) -> Any:
        if is_parse:
            if not self._streaming:
                self._parsed = data
        elif isinstance(data, (bytes, bytearray)):
            self._observe(0, data)
        return data

    def _wrap_call(self, orig: Any, *, is_parse: bool = False) -> Any:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                out = orig(*args, **kwargs)
            except BaseException as exc:
                self.exc = exc
                raise
            if not inspect.isawaitable(out):
                return self._on_data(out, is_parse)

            async def _awaited() -> Any:
                try:
                    return self._on_data(await out, is_parse)
                except BaseException as exc:
                    self.exc = exc
                    raise
            return _awaited()
        return wrapped

    def _wrap_iter(self, orig: Any, *, is_async: bool, is_raw: bool = False) -> Any:
        def sync_iter(*args: Any, **kwargs: Any) -> Iterator[bytes]:
            offset = 0
            observe = not is_raw or (self._in_decoded == 0 and not self._encoded)
            if not is_raw:
                self._in_decoded += 1
            try:
                for chunk in orig(*args, **kwargs):
                    if observe and isinstance(chunk, (bytes, bytearray)):
                        offset = self._observe(offset, chunk)
                    yield chunk
            except GeneratorExit:
                raise
            except BaseException as exc:
                self.exc = exc
                raise
            finally:
                if not is_raw:
                    self._in_decoded -= 1

        def async_iter(*args: Any, **kwargs: Any) -> Any:
            async def _agen() -> Any:
                offset = 0
                observe = not is_raw or (self._in_decoded == 0 and not self._encoded)
                if not is_raw:
                    self._in_decoded += 1
                try:
                    async for chunk in orig(*args, **kwargs):
                        if observe and isinstance(chunk, (bytes, bytearray)):
                            offset = self._observe(offset, chunk)
                        yield chunk
                except GeneratorExit:
                    raise
                except BaseException as exc:
                    self.exc = exc
                    raise
                finally:
                    if not is_raw:
                        self._in_decoded -= 1
            return _agen()
        return async_iter if is_async else sync_iter

    def _observe(self, offset: int, chunk: bytes | bytearray) -> int:
        # Each HTTPX reader starts at byte zero, including reads served from its decoded cache.
        end = offset + len(chunk)
        if end > self._bytes_seen:
            skip = self._bytes_seen - offset
            self._bytes_seen = end
            self._feed(chunk[skip:])
        return end

    def _feed(self, chunk: bytes | bytearray) -> None:
        if not self._streaming:
            if self._bytes_seen <= MAX_CONTENT_CHARS * 4:
                self._chunks.append(bytes(chunk))
            else:
                self._chunks.clear()
            return
        # A CR ends its line immediately. Its optional LF can arrive in the next chunk.
        if self._last_chunk_ended_cr and chunk.startswith(b"\n"):
            chunk = chunk[1:]
        self._last_chunk_ended_cr = chunk.endswith(b"\r")
        self._buf_drop = _feed_sse_bytes(
            self._buf, self._buf_drop, bytes(chunk).replace(b"\r\n", b"\n").replace(b"\r", b"\n"),
            self._sse_line, on_drop=self._drop_sse_prefix)

    def _drop_sse_prefix(self, prefix: bytes) -> None:
        if prefix.startswith(b"data:"):
            self._data_lines.clear()
            self._data_chars = 0
            self._data_drop = True
        elif prefix.startswith(b"event:"):
            self._event_name = None

    def _sse_line(self, line: str) -> None:
        if line.startswith(":"):
            return
        if line.startswith("event:"):
            self._event_name = line[6:].strip() or None
            return
        if line.startswith("data:"):
            if self._data_drop:
                return
            piece = line[5:].removeprefix(" ")
            added = len(piece) + (1 if self._data_lines else 0)
            if self._data_chars + added > MAX_CONTENT_CHARS:
                self._data_lines.clear()
                self._data_chars = 0
                self._data_drop = True
                return
            self._data_lines.append(piece)
            self._data_chars += added
            return
        if line == "":
            self._flush_sse_data()

    def _flush_sse_data(self) -> None:
        event_name = self._event_name
        self._event_name = None
        dropped = self._data_drop
        self._data_drop = False
        self._data_chars = 0
        if dropped or not self._data_lines:
            self._data_lines.clear()
            if event_name == "error" and self.error is None:
                self.error = "error"
            return
        payload = "\n".join(self._data_lines).strip()
        self._data_lines.clear()
        if not payload or payload == "[DONE]":
            if event_name == "error" and self.error is None:
                self.error = "error"
            return
        try:
            event = json.loads(payload)
        except Exception:
            if event_name == "error" and self.error is None:
                self.error = "error"
            return
        if isinstance(event, Mapping):
            kind = _sse_error_kind(event_name, event)
            if kind is not None:
                self.error = kind
            else:
                try:
                    self._acc.add(event)
                except Exception:
                    log.warning("aq_overrides could not read a stream event", exc_info=True)
        elif event_name == "error" and self.error is None:
            self.error = "error"

    def _flush_sse(self) -> None:
        dropped, self._buf_drop = self._buf_drop, False
        if self._buf:
            line = bytes(self._buf).decode("utf-8", errors="replace")
            self._buf.clear()
            self._last_chunk_ended_cr = False
            if not dropped:
                self._sse_line(line)
        self._last_chunk_ended_cr = False
        self._flush_sse_data()

    def finish(self) -> Any:
        if self._parsed is not None:
            return self._parsed
        if self._streaming:
            self._flush_sse()
            msg = self._acc.message
            if not self._bytes_seen or not any(msg.get(k) for k in ("id", "model", "content", "usage")):
                return None
            return self._acc.result()
        if not self._chunks:
            return None
        try:
            data = json.loads(b"".join(self._chunks).decode("utf-8"))
        except Exception:
            return None
        return data if isinstance(data, Mapping) else None


class _StreamingResponseManager(_StreamManager):
    """Context manager for ``messages.with_streaming_response`` that traces reads without changing ``response``."""

    def __enter__(self) -> Any:
        entered = False
        try:
            with self._call.current():
                response = self._inner.__enter__()
            entered = True
            self._stream = _ResponseTap(response, self._call.params)
        except BaseException as exc:
            try:
                if entered:
                    self._inner.__exit__(type(exc), exc, exc.__traceback__)
            except Exception:
                log.warning("aq_overrides could not close the streaming response", exc_info=True)
            finally:
                self._call.fail(exc)
            raise
        return response

    async def __aenter__(self) -> Any:
        entered = False
        try:
            with self._call.current():
                response = await self._inner.__aenter__()
            entered = True
            self._stream = _ResponseTap(response, self._call.params)
        except BaseException as exc:
            try:
                if entered:
                    await self._inner.__aexit__(type(exc), exc, exc.__traceback__)
            except Exception:
                log.warning("aq_overrides could not close the streaming response", exc_info=True)
            finally:
                self._call.fail(exc)
            raise
        return response

    def _end(self, exc: BaseException | None) -> None:
        tap = self._stream
        message = None
        if tap is not None:
            try:
                message = tap.finish()
            except Exception:
                log.warning("aq_overrides could not read the streaming response", exc_info=True)
        err = exc if exc is not None else (tap.exc if tap is not None else None)
        err_kind = tap.error if tap is not None else None
        if err is not None or err_kind is not None:
            self._call.fail(err, message, err_kind)
        else:
            self._call.finish(message)


class _StreamingMessages:
    """``messages.with_streaming_response``. ``create`` and ``parse`` open traced response context managers."""

    def __init__(self, messages: _Messages) -> None:
        self._messages = messages

    def __getattr__(self, name: str) -> Any:
        return getattr(self._messages._target().with_streaming_response, name)

    @property
    def batches(self) -> Any:
        return self._messages.batches.with_streaming_response

    def create(self, *args: Any, **params: Any) -> Any:
        return self._open("create", args, params)

    def parse(self, *args: Any, **params: Any) -> Any:
        return self._open("parse", args, params)

    def _open(self, method_name: str, args: tuple[Any, ...], params: dict[str, Any]) -> Any:
        inner, call = self._messages._begin(params)
        try:
            method = getattr(inner.with_streaming_response, method_name)
            with call.current():
                manager = method(*args, **call.params)
        except BaseException as exc:
            call.fail(exc)
            raise
        return _StreamingResponseManager(manager, call)


def _wrap_beta(client: Any, cfg: _Config) -> None:
    """Trace ``client.beta.messages`` too. A client without it, or one that does not let it be set, stays as it is."""
    try:
        beta = getattr(client, "beta", None)
        inner = getattr(beta, "messages", None)
        if inner is not None and not isinstance(inner, _Messages):
            beta.messages = _Messages(inner, cfg)
    except Exception:
        log.warning("aq_overrides could not wrap client.beta.messages. Its calls are not traced.", exc_info=True)


def _find_client(obj: Any, depth: int = 3) -> Any:
    """The Anthropic SDK client in ``obj`` or in the attributes of a wrapper around it, or None."""
    seen: set[int] = set()
    level = [obj]
    for _ in range(depth + 1):
        following = []
        for item in level:
            if id(item) in seen or item is None or isinstance(item, (str, bytes, int, float, bool)):
                continue
            seen.add(id(item))
            if any(k.__name__ in _CLIENTS for k in type(item).__mro__):
                return item
            try:
                following.extend(vars(item).values())
            except TypeError:
                continue
        level = following
    return None


def _kind(client: Any) -> tuple[str | None, str | None]:
    for klass in type(client).__mro__:
        if klass.__name__ in _CLIENTS:
            provider, region_attribute = _CLIENTS[klass.__name__]
            region = getattr(client, region_attribute, None) if region_attribute else None
            return provider, region if isinstance(region, str) and region else None
    return None, None


_RESPONSE_MODES = ("with_raw_response", "with_streaming_response")


class _ResponseModeProxy:
    """Proxy for ``with_raw_response`` / ``with_streaming_response`` that keeps ``messages`` and ``beta`` wrapped."""

    def __init__(self, inner_fn: Callable[[], Any], mode: str, *,
                 messages: Any = None, beta_fn: Callable[[], Any] | None = None) -> None:
        self._inner_fn, self._mode, self._messages, self._beta_fn = inner_fn, mode, messages, beta_fn

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name == "messages" and self._messages is not None:
            return getattr(self._messages, self._mode)
        if name == "beta" and self._beta_fn is not None:
            beta = self._beta_fn()
            if beta is not None:
                return _ResponseModeProxy(lambda: getattr(self._inner_fn(), "beta"), self._mode, messages=beta.messages)
        return getattr(self._inner_fn(), name)


class _Beta:
    """Proxy for a ``beta`` namespace whose ``messages`` cannot be replaced in place."""

    def __init__(self, inner: Any, cfg: _Config) -> None:
        self._inner = inner
        msgs = inner.messages
        self.messages = msgs if isinstance(msgs, _Messages) else _Messages(msgs, cfg)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if name in _RESPONSE_MODES:
            return _ResponseModeProxy(lambda: attr, name, messages=self.messages)
        return attr


class _Client:
    """A wrapper whose ``messages`` cannot be replaced, with ``messages`` traced and the rest passed through."""

    def __init__(self, inner: Any, cfg: _Config) -> None:
        self._inner = inner
        self._cfg = cfg
        self.messages = _Messages(inner.messages, cfg)
        self._beta: _Beta | None = None
        setattr(self, _WRAPPED, cfg)

    def _get_beta(self) -> _Beta | None:
        beta = getattr(self._inner, "beta", None)
        if getattr(beta, "messages", None) is None:
            return None
        if self._beta is None or self._beta._inner is not beta:
            self._beta = _Beta(beta, self._cfg)
        return self._beta

    def __getattr__(self, name: str) -> Any:
        if name == "beta":
            beta = self._get_beta()
            if beta is not None:
                return beta
        attr = getattr(self._inner, name)
        if name in _RESPONSE_MODES:
            return _ResponseModeProxy(lambda: attr, name, messages=self.messages, beta_fn=self._get_beta)
        return attr


def _config(*, agent_name: str | None = None, allowed_models: Iterable[str] = (),
            redact: Callable[[str], str | None] | None = None, provider: str | None = None, region: str | None = None,
            task_id: str | None = None, env: Mapping[str, str] | None = None, tracer_provider: Any = None,
            fingerprint: Mapping[str, Any] | None = None) -> _Config:
    """The settings of ``wrap``, ``model_call`` and ``tool_call``. Raises ``ValueError`` for a bad fingerprint."""
    return _Config(agent_name=agent_name, allowed_models=frozenset(allowed_models), provider=provider,
                   region=region, redact=redact, task_id=task_id, env=env, tracer_provider=tracer_provider,
                   fingerprint_attributes=_fingerprint_attributes(fingerprint))


def wrap(client: Any, *, agent_name: str | None = None, allowed_models: Iterable[str] = (),
         redact: Callable[[str], str | None] | None = None, provider: str | None = None, region: str | None = None,
         task_id: str | None = None, env: Mapping[str, str] | None = None, tracer_provider: Any = None,
         fingerprint: Mapping[str, Any] | None = None) -> Any:
    """Trace ``client``'s model calls and apply AQ overrides to them. Returns the client to use.

    ``client`` is an ``Anthropic``, ``AsyncAnthropic``, ``AnthropicVertex`` or
    ``AnthropicBedrock`` client (sync or async), or your own wrapper with a
    ``messages`` attribute. Put ``wrap`` outside a custom wrapper
    (``wrap(your_wrapper(sdk_client))``). When wrapping an SDK client directly,
    the SDK client itself is returned with its ``messages`` and
    ``beta.messages`` replaced, so type checks and ``with_options`` keep
    working. When wrapping a custom wrapper, that wrapper is returned (or a
    thin proxy if ``messages`` cannot be replaced), and ``with_options`` on it
    is not re-wrapped: it returns a plain SDK client with no span and no
    override. Wrapping twice does nothing.

    - ``agent_name`` names the agent on every span. It defaults to
      ``AQ_AGENT_NAME``, then to the Cloud Run service or job name.
    - ``allowed_models`` lists the models an override may switch to. None by default.
    - ``redact`` runs on every text before it goes on a span, so your own
      redaction runs first. Return the text to send, or None to leave it out.
      If it raises, the span carries no content at all.
    - ``provider`` and ``region`` are read from the client. Pass them only for a
      wrapper that hides the SDK client.
    - ``task_id`` is the Humax OS task the agent serves (``aq.task_id``).
    - ``fingerprint`` is the dict returned by ``humax_sdk.fingerprint(...)`` and
      sets ``aq.fingerprint.*`` attributes on every model span.
    """
    if getattr(client, _WRAPPED, None) is not None:
        return client
    found = _find_client(client)
    kind_provider, kind_region = _kind(found) if found is not None else (None, None)
    cfg = _config(agent_name=agent_name, allowed_models=allowed_models, redact=redact,
                  provider=provider or kind_provider, region=region or kind_region, task_id=task_id, env=env,
                  tracer_provider=tracer_provider, fingerprint=fingerprint)
    snapshot_fp = {k.removeprefix(_FP_PREFIX): v for k, v in cfg.fingerprint_attributes.items()} or None
    if not hasattr(client, "messages"):
        raise TypeError("wrap needs an Anthropic SDK client, or a wrapper with a messages attribute.")
    try:
        client.messages = _Messages(client.messages, cfg)
        setattr(client, _WRAPPED, cfg)
    except (AttributeError, TypeError):
        return _Client(client, cfg)
    _wrap_beta(client, cfg)
    copy = getattr(client, "copy", None)
    if found is client and callable(copy):
        # A client made with with_options or copy keeps the wrapper and its settings.
        def copied(*args: Any, **kwargs: Any) -> Any:
            return wrap(copy(*args, **kwargs), agent_name=agent_name, allowed_models=cfg.allowed_models, redact=redact,
                        provider=provider, region=region, task_id=task_id, env=env,
                        tracer_provider=tracer_provider, fingerprint=snapshot_fp)
        client.copy = copied
        client.with_options = copied
    return client


# ── Calls the agent sends itself ──────────────────────────────────────────


class ModelCall:
    """One Messages API call that the agent sends itself. :func:`model_call` makes one."""

    def __init__(self, cfg: _Config, payload: Mapping[str, Any]) -> None:
        self._cfg, self._request = cfg, payload
        self._call: Any = None
        self._scope: Any = None
        self._message: Any = None
        self._events: _Accumulator | None = None
        self._error: str | None = None
        self._sse_buf = bytearray()
        self._sse_last_cr = False
        self._sse_data_lines: list[str] = []
        self._sse_buf_drop, self._sse_data_chars, self._sse_data_drop = False, 0, False
        self._sse_event_name: str | None = None

    @property
    def payload(self) -> dict[str, Any]:
        """The request to send: the payload as given, or a copy with the test override. Read it inside the block."""
        if self._call is None:
            raise RuntimeError("Read call.payload inside the with block of model_call.")
        return self._call.params

    def response(self, message: Any) -> None:
        """The answer of a call that does not stream: the response JSON, parsed."""
        try:
            self._sse_buf.clear()
            self._sse_buf_drop = False
            self._sse_last_cr = False
            self._reset_sse_data()
            self._sse_event_name = None
            self._message, self._events, self._error = message, None, _error_type(message)
        except Exception:
            log.warning("humax_overrides could not record model response", exc_info=True)

    def event(self, data: Any) -> None:
        """One event of a streamed answer: a parsed ``data:`` object. ``message_start`` starts the answer again."""
        try:
            if _get(data, "type") == "message_start":
                self._events, self._error = _Accumulator(), None
            elif self._events is None:
                self._events = _Accumulator()
            self._error = _error_type(data) or self._error
            self._events.add(data)
        except Exception:
            log.warning("humax_overrides could not record stream event", exc_info=True)

    def _dispatch_sse_dict(self, event: Mapping[str, Any]) -> None:
        kind = _sse_error_kind(self._sse_event_name, event)
        self._sse_event_name = None
        self.event(event)
        if kind is not None and self._error is None:
            self._error = kind

    def _reset_sse_data(self, *, drop: bool = False) -> None:
        self._sse_data_lines.clear()
        self._sse_data_chars, self._sse_data_drop = 0, drop

    def _flush_sse_data(self) -> None:
        event_name, self._sse_event_name = self._sse_event_name, None
        lines, dropped = list(self._sse_data_lines), self._sse_data_drop
        self._reset_sse_data()
        joined = "" if dropped or not lines else "\n".join(lines).strip()
        parsed = _parse_sse_json(joined) if joined and joined != "[DONE]" else _SSE_MISSING
        if parsed is not _SSE_MISSING and isinstance(parsed, Mapping):
            self._sse_event_name = event_name
            self._dispatch_sse_dict(parsed)
        elif event_name == "error" and self._error is None:
            self._error = "error"

    def _flush_sse(self) -> None:
        dropped, self._sse_buf_drop = self._sse_buf_drop, False
        if self._sse_buf:
            line = bytes(self._sse_buf).decode("utf-8", errors="replace")
            self._sse_buf.clear()
            self._sse_last_cr = False
            if not dropped:
                self.sse_line(line)
        self._sse_last_cr = False
        self._flush_sse_data()
        self._sse_event_name = None

    def _drop_sse_prefix(self, prefix: str | bytes | bytearray | memoryview) -> None:
        head = (bytes(prefix[:6]) if isinstance(prefix, (bytes, bytearray, memoryview))
                else prefix[:6].encode("utf-8", errors="ignore"))
        if head.startswith(b"data:"):
            self._reset_sse_data(drop=True)
        elif head.startswith(b"event:"):
            if self._sse_data_lines or self._sse_data_drop:
                self._flush_sse_data()
            self._sse_event_name = None

    def sse_line(self, line: str | bytes) -> None:
        """One line of an SSE stream (``str`` or ``bytes``). Ignores comments/blanks/``[DONE]``/bad JSON fail-open."""
        try:
            if isinstance(line, (str, bytes, bytearray, memoryview)) and len(line) > MAX_CONTENT_CHARS * 4:
                self._drop_sse_prefix(line)
                return
            text = _decode_sse_line(line)
            if text is None:
                return
            if text.startswith(":"):
                return
            if text.startswith("event:"):
                if self._sse_data_lines or self._sse_data_drop:
                    self._flush_sse_data()
                self._sse_event_name = text[6:].strip() or None
                return
            if text.startswith("data:"):
                piece = text[5:].removeprefix(" ")
                if len(piece) > MAX_CONTENT_CHARS:
                    self._reset_sse_data(drop=True)
                    return
                stripped = piece.strip()
                if stripped == "[DONE]":
                    self._flush_sse_data()
                    return
                if not stripped:
                    return
                single = _parse_sse_json(stripped)
                if single is not _SSE_MISSING:
                    if self._sse_data_lines or self._sse_data_drop:
                        self._flush_sse_data()
                    if isinstance(single, Mapping):
                        self._dispatch_sse_dict(single)
                    else:
                        if self._sse_event_name == "error" and self._error is None:
                            self._error = "error"
                        self._sse_event_name = None
                    return
                added = len(piece) + (1 if self._sse_data_lines else 0)
                if self._sse_data_drop or self._sse_data_chars + added > MAX_CONTENT_CHARS:
                    self._reset_sse_data(drop=True)
                    return
                self._sse_data_lines.append(piece)
                self._sse_data_chars += added
                return
            if text == "":
                self._flush_sse_data()
                self._sse_event_name = None
        except Exception:
            log.warning("humax_overrides could not parse SSE line", exc_info=True)

    def sse_chunk(self, chunk: str | bytes) -> None:
        """Feed a raw ``str`` or ``bytes`` chunk from an SSE stream using an incremental line buffer."""
        try:
            raw = (bytes(chunk) if isinstance(chunk, (bytes, bytearray, memoryview))
                   else chunk.encode("utf-8", errors="replace") if isinstance(chunk, str) else None)
            if not raw:
                return
            if self._sse_last_cr and raw.startswith(b"\n"):
                raw = raw[1:]
                if not raw:
                    self._sse_last_cr = False
                    return
            self._sse_last_cr = raw.endswith(b"\r")
            self._sse_buf_drop = _feed_sse_bytes(
                self._sse_buf, self._sse_buf_drop, raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n"),
                self.sse_line, on_drop=self._drop_sse_prefix)
        except Exception:
            log.warning("humax_overrides could not process SSE chunk", exc_info=True)

    def feed_sse(self, lines: Iterable[str | bytes] | str | bytes) -> None:
        """Feed SSE lines (or raw ``str``/``bytes`` chunks) into :meth:`sse_line` and :meth:`event`."""
        if lines is None:
            return
        if isinstance(lines, (str, bytes, bytearray, memoryview)):
            self.sse_chunk(lines)
            self._flush_sse()
            return
        feeder = _SseFeeder(self)
        try:
            for item in lines:
                feeder.feed(item)
        finally:
            feeder.flush()

    async def afeed_sse(self, lines: AsyncIterable[str | bytes] | Iterable[str | bytes] | str | bytes) -> None:
        """Async version of :meth:`feed_sse` for async SSE line or chunk iterators (e.g. ``httpx``/``aiohttp``)."""
        if lines is None:
            return
        if isinstance(lines, (str, bytes, bytearray, memoryview)):
            self.sse_chunk(lines)
            self._flush_sse()
            return
        if not hasattr(lines, "__aiter__"):
            self.feed_sse(lines)
            return
        feeder = _SseFeeder(self)
        try:
            async for item in lines:
                feeder.feed(item)
        finally:
            feeder.flush()

    def __enter__(self) -> ModelCall:
        self._call = _Call(self._cfg, self._request)  # type: ignore[arg-type]
        self._scope = _enter_scope(self._call.current())
        return self

    def __exit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
        self._scope = _exit_scope(self._scope)
        try:
            self._flush_sse()
            message = self._events.result() if self._events is not None else self._message
            if exc is None and self._error is None:
                self._call.finish(message)
            else:
                self._call.fail(exc, message, self._error)
        except Exception:
            # Tracing never stops a model call, and never hides the call's own error.
            log.warning("humax_overrides could not end the span of a model call", exc_info=True)

    async def __aenter__(self) -> ModelCall:
        return self.__enter__()

    async def __aexit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
        self.__exit__(kind, exc, tb)


def _feed_sse_bytes(
    buf: bytearray,
    drop: bool,
    data: bytes,
    on_line: Callable[[str], None],
    on_drop: Callable[[bytes], None] | None = None,
) -> bool:
    """Split normalized LF-delimited SSE bytes into ``on_line``, dropping lines over ``MAX_CONTENT_CHARS * 4``."""
    limit, start = MAX_CONTENT_CHARS * 4, 0
    while (nl := data.find(b"\n", start)) >= 0:
        if not drop and len(buf) + nl - start <= limit:
            seg = (bytes(buf) + data[start:nl]) if buf else data[start:nl]
            buf.clear()
            on_line(seg.decode("utf-8", errors="replace"))
        else:
            prefix = (bytes(buf[:6]) + data[start:min(nl, start + 6)])[:6] if not drop else b""
            buf.clear()
            if prefix and on_drop is not None:
                on_drop(prefix)
        drop, start = False, nl + 1
    if start < len(data) and not drop:
        if len(buf) + len(data) - start > limit:
            prefix = (bytes(buf[:6]) + data[start:start + 6])[:6]
            buf.clear()
            if on_drop is not None:
                on_drop(prefix)
            return True
        buf.extend(data[start:])
    return drop


class _SseFeeder:
    """Shared item-feeding and EOF-flushing state machine for :meth:`ModelCall.feed_sse` and :meth:`ModelCall.afeed_sse`."""

    def __init__(self, call: ModelCall) -> None:
        self._call = call
        self._in_chunks, self._in_lines = bool(call._sse_buf) or call._sse_buf_drop, False
        self._pending: str | bytes | None = None
        self._saw_blank = False
        self._deferred: list[str | bytes] | None = None
        self._deferred_size = 0

    def _drain_deferred(self, *, as_chunks: bool) -> None:
        items, self._deferred, self._deferred_size = self._deferred or [], None, 0
        if as_chunks:
            self._in_chunks, self._saw_blank = True, False
        else:
            self._in_lines = True
        for entry in items:
            if entry or not as_chunks:
                (self._call.sse_chunk if as_chunks else self._call.sse_line)(entry)

    def _flush_pending_and_queue(self, norm: str | bytes) -> None:
        assert self._pending is not None
        self._call.sse_line(self._pending)
        if self._saw_blank:
            self._call.sse_line("")
            self._saw_blank = False
        self._pending = None if _is_complete_json_data_line(norm) else norm
        if self._pending is None:
            self._call.sse_line(norm)

    def feed(self, item: Any) -> None:
        try:
            norm: str | bytes | None = (bytes(item) if isinstance(item, (bytearray, memoryview))
                                        else item if isinstance(item, (str, bytes)) else None)
            if norm is None:
                return
            if self._in_chunks:
                self._call.sse_chunk(norm)
                return
            has_nl = (b"\n" in norm or b"\r" in norm) if isinstance(norm, bytes) else ("\n" in norm or "\r" in norm)
            if self._deferred is not None:
                if has_nl or (norm and not _starts_sse_field(norm)):
                    self._drain_deferred(as_chunks=True)
                    if norm:
                        self._call.sse_chunk(norm)
                elif not norm:
                    self._deferred.append("")
                    self._deferred_size += 1
                    if self._deferred_size > MAX_CONTENT_CHARS:
                        self._drain_deferred(as_chunks=False)
                elif self._deferred_size + len(norm) > MAX_CONTENT_CHARS or _is_complete_json_data_line(norm, object_only=True):
                    self._drain_deferred(as_chunks=False)
                    self._pending = None if _is_complete_json_data_line(norm) else norm
                    if self._pending is None:
                        self._call.sse_line(norm)
                else:
                    self._deferred.append(norm)
                    self._deferred_size += len(norm)
                return
            if len(norm) == 0:
                if (self._pending is not None or self._call._sse_data_lines
                        or self._call._sse_event_name is not None or self._call._sse_data_drop):
                    self._saw_blank = True
                return
            if has_nl:
                if self._pending is not None:
                    starts_new = (
                        _starts_named_sse_field(norm)
                        if _is_partial_sse_prefix(self._pending)
                        else _starts_sse_field(norm)
                    )
                    if starts_new and not _is_incomplete_data_line(self._pending):
                        self._call.sse_line(self._pending)
                        if self._saw_blank:
                            self._call.sse_line("")
                    else:
                        self._call.sse_chunk(self._pending)
                    self._pending = None
                    self._saw_blank = False
                elif self._saw_blank:
                    if _starts_sse_field(norm):
                        self._call.sse_line("")
                    self._saw_blank = False
                self._in_chunks = True
                self._call.sse_chunk(norm)
            elif self._pending is None:
                if self._saw_blank:
                    if _starts_sse_field(norm):
                        self._call.sse_line("")
                    self._saw_blank = False
                if not _is_incomplete_data_line(norm) and _is_complete_json_data_line(norm):
                    self._call.sse_line(norm)
                else:
                    self._pending = norm
            elif ((_starts_named_sse_field(norm) if _is_partial_sse_prefix(self._pending) else not _starts_sse_field(self._pending))
                  or (_starts_sse_field(self._pending) and _starts_sse_field(norm)
                      and (self._in_lines or not _is_incomplete_data_line(self._pending)))):
                if _starts_sse_field(self._pending) and _starts_sse_field(norm):
                    self._in_lines = True
                self._flush_pending_and_queue(norm)
            elif not _is_partial_sse_prefix(self._pending) and _starts_sse_field(norm):
                total = len(self._pending) + len(norm) + (1 if self._saw_blank else 0)
                if total > MAX_CONTENT_CHARS or _is_complete_json_data_line(norm, object_only=True):
                    self._in_lines = True
                    self._flush_pending_and_queue(norm)
                else:
                    self._deferred = [self._pending, "", norm] if self._saw_blank else [self._pending, norm]
                    self._deferred_size, self._pending, self._saw_blank = total, None, False
            else:
                self._saw_blank = False
                self._in_chunks = True
                self._call.sse_chunk(self._pending)
                self._pending = None
                self._call.sse_chunk(norm)
        except Exception:
            log.warning("humax_overrides could not feed SSE item", exc_info=True)

    def flush(self) -> None:
        try:
            if self._deferred is not None:
                dec, parts = codecs.getincrementaldecoder("utf-8")(errors="replace"), []
                for entry in self._deferred:
                    if not entry:
                        continue
                    if isinstance(entry, str):
                        parts.extend((dec.decode(b"", final=True), entry))
                        dec.reset()
                    else:
                        parts.append(dec.decode(entry, final=False))
                parts.append(dec.decode(b"", final=True))
                self._drain_deferred(as_chunks=_is_complete_json_data_line("".join(parts)))
            if self._pending is not None:
                self._call.sse_line(self._pending)
                self._pending = None
            if self._saw_blank:
                self._call.sse_line("")
                self._saw_blank = False
            self._call._flush_sse()
        except Exception:
            log.warning("humax_overrides could not flush SSE stream", exc_info=True)


def _enter_scope(scope: Any) -> Any:
    try:
        scope.__enter__()
        return scope
    except Exception:
        log.warning("humax_overrides could not enter span context", exc_info=True)
        return None


def _exit_scope(scope: Any) -> None:
    if scope is None:
        return None
    try:
        scope.__exit__(None, None, None)
    except Exception:
        log.warning("humax_overrides could not exit span context", exc_info=True)
    return None


_SSE_MISSING = object()


def _decode_sse_line(raw: Any) -> str | None:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        text = bytes(raw).decode("utf-8", errors="replace")
    elif isinstance(raw, str):
        text = raw
    else:
        return None
    if text.endswith("\r\n"):
        return text[:-2]
    if text.endswith(("\r", "\n")):
        return text[:-1]
    return text


def _parse_sse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return _SSE_MISSING


_SSE_FIELD_NAMES = ("data:", "event:", "id:", "retry:")
_SSE_FIELD_NAMES_BYTES = (b"data:", b"event:", b"id:", b"retry:")


def _starts_named_sse_field(item: str | bytes) -> bool:
    if isinstance(item, bytes):
        return item.startswith(_SSE_FIELD_NAMES_BYTES)
    return item.startswith(_SSE_FIELD_NAMES)


def _is_partial_sse_prefix(item: str | bytes) -> bool:
    if not item:
        return False
    if isinstance(item, bytes):
        return any(name.startswith(item) and len(item) < len(name) for name in _SSE_FIELD_NAMES_BYTES)
    return any(name.startswith(item) and len(item) < len(name) for name in _SSE_FIELD_NAMES)


def _starts_sse_field(item: str | bytes) -> bool:
    if isinstance(item, bytes):
        return item == b"" or item.startswith((*_SSE_FIELD_NAMES_BYTES, b":"))
    return item == "" or item.startswith((*_SSE_FIELD_NAMES, ":"))


def _is_incomplete_data_line(item: str | bytes) -> bool:
    if len(item) > MAX_CONTENT_CHARS * 4:
        return False
    text = _decode_sse_line(item)
    if text is None or not text.startswith("data:"):
        return False
    stripped = text[5:].removeprefix(" ").strip()
    if not stripped or stripped == "[DONE]" or len(stripped) > MAX_CONTENT_CHARS:
        return False
    return _parse_sse_json(stripped) is _SSE_MISSING


def _is_complete_json_data_line(item: str | bytes, *, object_only: bool = False) -> bool:
    if len(item) > MAX_CONTENT_CHARS * 4:
        return False
    text = _decode_sse_line(item)
    if text is None or not text.startswith("data:"):
        return False
    stripped = text[5:].removeprefix(" ").strip()
    if not stripped or stripped == "[DONE]" or len(stripped) > MAX_CONTENT_CHARS:
        return False
    parsed = _parse_sse_json(stripped)
    if parsed is _SSE_MISSING:
        return False
    return (isinstance(parsed, Mapping) and bool(parsed)) if object_only else True


def _error_type(data: Any) -> str | None:
    """The type of an ``error`` answer or stream event, such as ``overloaded_error``. None for anything else."""
    if _get(data, "type") != "error":
        return None
    kind = _get(_get(data, "error"), "type")
    return kind if isinstance(kind, str) and _BLOCK_KIND.match(kind) else "error"


def _sse_error_kind(event_name: str | None, event: Mapping[str, Any]) -> str | None:
    """The error kind of an SSE frame (from ``event`` payload or an ``event: error`` header), or None."""
    kind = _error_type(event)
    if kind is not None:
        return kind
    if event_name == "error":
        raw_kind = _get(event, "type") or _get(_get(event, "error"), "type")
        return raw_kind if isinstance(raw_kind, str) and _BLOCK_KIND.match(raw_kind) else "error"
    return None


def _tool_text(cfg: _Config, key: str, value: Any) -> dict[str, Any]:
    """``value`` as the attribute ``key``: text as it is, anything else as JSON, after the customer's redaction.

    Text over ``MAX_CONTENT_CHARS`` is cut. A redaction error leaves the text out and sets ``aq.redaction.failed``.
    """
    try:
        text = value if isinstance(value, str) else json.dumps(_plain(value), ensure_ascii=False, default=str)
        text = cfg.redact(text) if cfg.redact is not None else text
    except Exception:
        return {"aq.redaction.failed": True}  # no content leaves the process
    if text is None:
        return {}
    if not isinstance(text, str):
        return {"aq.redaction.failed": True}
    if len(text) > MAX_CONTENT_CHARS:
        return {key: text[:MAX_CONTENT_CHARS], "aq.content.truncated": True}
    return {key: text}


class ToolCall:
    """One tool run. :func:`tool_call` makes one."""

    def __init__(self, cfg: _Config, name: str, arguments: Any, call_id: str | None) -> None:
        self._cfg, self._name, self._arguments, self._call_id = cfg, str(name), arguments, call_id
        self._span: Any = None
        self._scope: Any = None
        self._result: Any = None
        self._error: Any = None

    def result(self, result: Any, error: str | None = None) -> None:
        """What the tool returned. ``error`` marks the run failed, for a tool that returns its error."""
        self._result, self._error = result, error

    def __enter__(self) -> ToolCall:
        cfg = self._cfg
        try:
            tracer = _tracer(cfg.tracer_provider, cfg.env)
            if tracer is not None:
                from opentelemetry import trace
                attributes = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": self._name,
                              **_identity(_agent_name(cfg.agent_name, cfg.env), _run_id(cfg.env), cfg.task_id),
                              **_tool_text(cfg, "gen_ai.tool.call.arguments", self._arguments)}
                if self._call_id:
                    attributes["gen_ai.tool.call.id"] = str(self._call_id)
                self._span = tracer.start_span(f"execute_tool {self._name}", kind=trace.SpanKind.INTERNAL,
                                               attributes=attributes)
        except Exception:
            # Tracing never stops a tool.
            log.warning("humax_overrides could not start the span of a tool call", exc_info=True)
            self._span = None
        self._scope = _enter_scope(_current(self._span))
        return self

    def __exit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
        self._scope = _exit_scope(self._scope)
        if self._span is None:
            return
        ended = False
        try:
            # The error text is redacted like the result. "" still marks the run failed.
            try:
                error_attrs = {} if self._error is None else _tool_text(self._cfg, "error", str(self._error))
            except Exception:
                error_attrs = {}
            raw_err = None if self._error is None else error_attrs.get("error", "")
            error = raw_err if raw_err is None or isinstance(raw_err, str) else ""
            result = self._result

            def attributes() -> dict[str, Any]:
                out = {} if result is None else _tool_text(self._cfg, "gen_ai.tool.call.result", result)
                if error_attrs.get("aq.redaction.failed"):
                    out["aq.redaction.failed"] = True
                return out

            ended = True
            _end(self._span, attributes, exc, error, redact=self._cfg.redact)
        except Exception:
            # Tracing never stops a tool, and never hides the tool's own error.
            log.warning("humax_overrides could not end the span of a tool call", exc_info=True)
        finally:
            if not ended:
                self._span.end()

    async def __aenter__(self) -> ToolCall:
        return self.__enter__()

    async def __aexit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
        self.__exit__(kind, exc, tb)


def model_call(payload: Mapping[str, Any], *, agent_name: str | None = None, allowed_models: Iterable[str] = (),
               redact: Callable[[str], str | None] | None = None, provider: str | None = "anthropic",
               region: str | None = None, task_id: str | None = None, env: Mapping[str, str] | None = None,
               tracer_provider: Any = None, fingerprint: Mapping[str, Any] | None = None) -> ModelCall:
    """A span for one Messages API call that the agent sends itself, for example over plain HTTP.

    The span is the one ``wrap`` writes for ``messages.create``, and the options are the ones of ``wrap``.
    ``provider`` is ``anthropic``, the Claude API, unless you pass another one. Send ``call.payload``: it is
    ``payload`` itself unless ``AQ_NON_PRODUCTION`` is true and a test override applies. Supports both
    ``with`` and ``async with``.

        with model_call(payload) as call:
            answer = send(call.payload)
            call.response(answer)                # the response JSON, parsed

        async with model_call({**payload, "stream": True}) as call:
            async for line in lines:             # or await call.afeed_sse(lines) / call.feed_sse(lines) / call.event(data)
                call.sse_line(line)

    Put the block around the retries of one call: a stream that starts again with ``message_start`` records
    only its last attempt. An exception in the block ends the span with the error and is raised again. So does
    an ``error`` answer or stream event, without the raise. Without OpenTelemetry or a tracer provider, nothing
    is recorded.
    """
    return ModelCall(_config(agent_name=agent_name, allowed_models=allowed_models, redact=redact, provider=provider,
                             region=region, task_id=task_id, env=env, tracer_provider=tracer_provider,
                             fingerprint=fingerprint), payload)


def tool_call(name: str, arguments: Any, call_id: str | None = None, *, agent_name: str | None = None,
              redact: Callable[[str], str | None] | None = None, task_id: str | None = None,
              env: Mapping[str, str] | None = None, tracer_provider: Any = None) -> ToolCall:
    """An ``execute_tool <name>`` span for one tool run. Supports both ``with`` and ``async with``.

    ``arguments`` and the result go on the span as text, or as JSON when they are not text, after ``redact``.
    Each is cut to ``MAX_CONTENT_CHARS``. ``call_id`` is the ``id`` of the model's ``tool_use`` block.

        with tool_call(name, args, call_id=block["id"]) as tool:
            tool.result(run(name, args))         # tool.result(result, error="...") marks the run failed

    Open it next to the model calls, not inside ``model_call``, or the tool step is shown as part of the model
    call. An exception in the block ends the span with the error and is raised again.
    """
    return ToolCall(_config(agent_name=agent_name, redact=redact, task_id=task_id, env=env,
                            tracer_provider=tracer_provider), name, arguments, call_id)


# ── Routing (contract versions 7 and 8) ───────────────────────────────────

_CONFIG_KEYS = frozenset({
    "agent_name", "redact", "provider", "region", "task_id", "env", "tracer_provider", "fingerprint",
})


def _require_routing(resolved: Resolved) -> Routing:
    if resolved.routing is None:
        raise OverrideError("This call has no routing. Pass routing to resolve, or send aq_overrides.routing.")
    return resolved.routing


def _receipt_tokens(receipt: Mapping[str, Any]) -> int | None:
    """Total tokens of ``receipt``, or None when either count is missing or invalid."""
    tokens_in, tokens_out = _count(receipt.get("tokens_in")), _count(receipt.get("tokens_out"))
    return tokens_in + tokens_out if tokens_in is not None and tokens_out is not None else None


def _score(check: Callable[[Any], Any], result: Any) -> float | None:
    """The accept check's score of ``result``, or None when the check fails or gives no score from 0 to 1."""
    try:
        value = check(result)
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) if 0 <= value <= 1 else None


def _split_extra(extra: Mapping[str, Any]) -> tuple[_Config, dict[str, Any]]:
    remaining = dict(extra)
    cfg_kwargs = {key: remaining.pop(key) for key in list(remaining) if key in _CONFIG_KEYS}
    return _config(**cfg_kwargs), remaining


def _validate_client_args(client: Any, client_factory: Callable[..., Any] | None,
                          factory_extra: Mapping[str, Any]) -> None:
    if client is not None and client_factory is not None:
        raise ValueError("Pass either client or client_factory, not both.")
    if client is not None and factory_extra:
        raise TypeError(f"Unexpected keyword arguments when passing an existing client: "
                        f"{', '.join(sorted(factory_extra))}.")


def _unwrap_client(client: Any, base_cfg: _Config) -> tuple[Any, _Config]:
    wrapped = getattr(client, _WRAPPED, None)
    raw = client._inner if isinstance(client, _Client) else client
    if not hasattr(raw, "messages"):
        raise TypeError("An Anthropic client or wrapper needs a messages attribute.")
    found = _find_client(raw)
    kind_provider, kind_region = _kind(found) if found is not None else (None, None)
    cfg = base_cfg
    if wrapped is not None:
        cfg = _Config(
            agent_name=base_cfg.agent_name if base_cfg.agent_name is not None else wrapped.agent_name,
            allowed_models=wrapped.allowed_models,
            provider=base_cfg.provider or wrapped.provider or kind_provider,
            region=base_cfg.region or wrapped.region or kind_region,
            redact=base_cfg.redact if base_cfg.redact is not None else wrapped.redact,
            task_id=base_cfg.task_id if base_cfg.task_id is not None else wrapped.task_id,
            env=base_cfg.env if base_cfg.env is not None else wrapped.env,
            tracer_provider=(base_cfg.tracer_provider if base_cfg.tracer_provider is not None
                             else wrapped.tracer_provider),
            fingerprint_attributes=base_cfg.fingerprint_attributes or wrapped.fingerprint_attributes,
        )
    elif ((base_cfg.provider is None and kind_provider is not None)
          or (base_cfg.region is None and kind_region is not None)):
        cfg = replace(base_cfg, provider=base_cfg.provider or kind_provider, region=base_cfg.region or kind_region)
    return raw, cfg


def _derive_cfg(parent_raw: Any, parent_cfg: _Config, base_cfg: _Config) -> _Config:
    """Keep the parent's merged config across ``with_options``/``copy`` while letting auto-detected provider/region refresh."""
    found = _find_client(parent_raw)
    old_provider, old_region = _kind(found) if found is not None else (None, None)
    return replace(
        parent_cfg,
        provider=None if base_cfg.provider is None and parent_cfg.provider == old_provider else parent_cfg.provider,
        region=None if base_cfg.region is None and parent_cfg.region == old_region else parent_cfg.region,
    )


def _messages_of(raw_client: Any, beta: bool) -> Any:
    target = raw_client.beta if beta else raw_client
    msgs = target.messages
    return msgs._inner if isinstance(msgs, _Messages) else msgs


def _is_async_callable(run_agent: Any) -> bool:
    return inspect.iscoroutinefunction(run_agent) or (
        callable(run_agent) and inspect.iscoroutinefunction(type(run_agent).__call__)
    )


def _make_client(settings: Resolved, client: Any, client_factory: Callable[..., Any] | None,
                 factory_extra: Mapping[str, Any], *, default_async: Any = False) -> Any:
    if client is not None:
        return client
    if client_factory is not None:
        return client_factory(settings, **factory_extra)
    import anthropic
    is_async = bool(default_async[0]) if isinstance(default_async, list) else bool(default_async)
    cls = anthropic.AsyncAnthropic if is_async else anthropic.Anthropic
    return cls(**factory_extra)


class _BetaProxy:
    """Lazy ``client.beta`` proxy whose ``messages`` participates in routing."""

    def __init__(self, plan_fn: Callable[[bool], tuple[Any, _Config, Resolved, Callable[..., None], Mapping[str, Any]]],
                 cfg: _Config, active_fn: Callable[[], Any]) -> None:
        self._active_fn = active_fn
        self.messages = _Messages(None, cfg, plan=plan_fn, beta=True)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        attr = getattr(self._active_fn().beta, name)
        if name in _RESPONSE_MODES:
            return _ResponseModeProxy(lambda m=name: getattr(self._active_fn().beta, m), name, messages=self.messages)
        return attr


class _RoutedClient:
    """Non-mutating lazy proxy around an Anthropic client for one fixed routing step (``cheap_first``)."""

    def __init__(self, build_fn: Callable[[], tuple[Any, _Config]], base_cfg: _Config, settings: Resolved,
                 receipts: CallReceipts, receipt_extra: dict[str, Any]) -> None:
        self._lock, self._pair = threading.Lock(), None
        self._base_cfg, self._settings, self._receipts, self._receipt_extra = (
            base_cfg, settings, receipts, receipt_extra
        )

        def ensure() -> tuple[Any, _Config]:
            with self._lock:
                if self._pair is None:
                    self._pair = build_fn()
                return self._pair

        def record_fn(call_settings: Resolved, *, tokens_in: int | None, tokens_out: int | None,
                      span: Any, extra: Mapping[str, Any]) -> None:
            receipts._record_settings(call_settings, MAIN_NODE, tokens_in=tokens_in, tokens_out=tokens_out,
                                      span=span, extra=extra)

        def plan_fn(beta: bool) -> tuple[Any, _Config, Resolved, Callable[..., None], dict[str, Any]]:
            raw_client, cfg = ensure()
            return _messages_of(raw_client, beta), cfg, settings, record_fn, receipt_extra

        self._ensure = ensure
        self.messages = _Messages(None, base_cfg, plan=plan_fn, beta=False)
        self.beta = _BetaProxy(plan_fn, base_cfg, lambda: ensure()[0])

    def __getattr__(self, name: str) -> Any:
        if name == "inner" or name.startswith("_"):
            raise AttributeError(name)
        raw_client, parent_cfg = self._ensure()
        attr = getattr(raw_client, name)
        if name in _RESPONSE_MODES:
            return _ResponseModeProxy(lambda m=name: getattr(self._ensure()[0], m), name,
                                      messages=self.messages, beta_fn=lambda: self.beta)
        if name in ("with_options", "copy") and callable(attr):
            def derived(*args: Any, **kwargs: Any) -> _RoutedClient:
                copied = attr(*args, **kwargs)
                derived_base = _derive_cfg(raw_client, parent_cfg, self._base_cfg)
                return _RoutedClient(
                    lambda: _unwrap_client(copied, derived_base),
                    self._base_cfg, self._settings, self._receipts, self._receipt_extra,
                )

            return derived
        return attr


def _routed_client(settings: Resolved, receipts: CallReceipts, base_cfg: _Config, *, client: Any,
                   client_factory: Callable[..., Any] | None, factory_extra: Mapping[str, Any],
                   default_async: Any = False, **receipt_extra: Any) -> _RoutedClient:
    if client is not None:
        _unwrap_client(client, base_cfg)
    return _RoutedClient(
        lambda: _unwrap_client(
            _make_client(settings, client, client_factory, factory_extra, default_async=default_async), base_cfg),
        base_cfg, settings, receipts, receipt_extra,
    )


def _stepdown_client(resolved: Resolved, receipts: CallReceipts, client: Any = None, *,
                     client_factory: Callable[..., Any] | None = None, default_async: Any = False,
                     extra: Mapping[str, Any] | None = None) -> Any:
    routing = _require_routing(resolved)
    if routing.mode != STRONG_FIRST_STEPDOWN:
        raise OverrideError(
            "This call asks for cheap_first routing, and strong_first_stepdown runs only strong_first_stepdown."
        )
    base_cfg, factory_extra = _split_extra(extra or {})
    _validate_client_args(client, client_factory, factory_extra)
    if client is not None:
        _unwrap_client(client, base_cfg)
    strong_settings = resolved.routed_settings(routing.strong_model_id)
    cheap_settings = resolved.routed_settings(routing.cheap_model_id)

    class StepdownClient:
        """Anthropic client proxy that starts strong and steps down per :func:`stepdown_allowed`."""

        def __init__(self, *, _root: StepdownClient | None = None,
                     _transforms: tuple[tuple[str, tuple[Any, ...], dict[str, Any]], ...] = (),
                     _initial: tuple[bool, tuple[Any, _Config]] | None = None) -> None:
            self._root = self if _root is None else _root
            self._transforms = _transforms
            self._clients: dict[bool, tuple[Any, _Config]] = {}
            if _initial is not None:
                self._clients[_initial[0]] = _initial[1]
            if _root is None:
                self._receipts = receipts
                # Always acquire StepdownClient._lock before CallReceipts._lock so concurrent receipts never deadlock.
                self._lock = threading.RLock()
                self._stepdown_turn: int | None = None
            else:
                self._receipts = _root._receipts
                self._lock = _root._lock
            self.messages = _Messages(None, base_cfg, plan=self._plan, beta=False)
            self.beta = _BetaProxy(self._plan, base_cfg, self._active)

        @property
        def stepdown_turn(self) -> int | None:
            with self._lock:
                return self._root._stepdown_turn

        def _client_for(self, strong: bool) -> tuple[Any, _Config]:
            pair = self._clients.get(strong)
            if pair is not None:
                return pair
            if self._root is not self:
                parent_raw, root_cfg = self._root._client_for(strong)
                derived = parent_raw
                for method, args, kwargs in self._transforms:
                    derived = getattr(derived, method)(*args, **kwargs)
                pair = _unwrap_client(derived, _derive_cfg(parent_raw, root_cfg, base_cfg))
            else:
                settings = strong_settings if strong else cheap_settings
                built = _make_client(settings, client, client_factory, factory_extra, default_async=default_async)
                pair = _unwrap_client(built, base_cfg)
            self._clients[strong] = pair
            return pair

        def _set_turn(self, receipt: dict[str, Any]) -> None:
            if self._root._stepdown_turn is None:
                self._root._stepdown_turn = receipt["index"]
            receipt["stepdown_turn"] = self._root._stepdown_turn

        def _record_call(self, settings: Resolved, *, tokens_in: int | None, tokens_out: int | None,
                         span: Any, extra: Mapping[str, Any]) -> None:
            if extra.get("routing_step") == "cheap_stepdown":
                with self._lock:
                    self._receipts._record_settings(
                        settings, MAIN_NODE, tokens_in=tokens_in, tokens_out=tokens_out, span=span,
                        on_index=self._set_turn, extra=extra,
                    )
                return
            self._receipts._record_settings(settings, MAIN_NODE, tokens_in=tokens_in, tokens_out=tokens_out,
                                            span=span, extra=extra)

        def _decision(self) -> Any:
            if self._root._stepdown_turn is not None:
                return None
            existing = self._receipts.receipts()
            prev_tokens = 0 if not existing else _receipt_tokens(existing[-1])
            return stepdown_allowed(len(existing), prev_tokens, routing)

        def _target(self) -> tuple[Any, _Config, Resolved, dict[str, Any]]:
            with self._lock:
                decision = self._decision()
                if decision is None:
                    raw, cfg = self._client_for(False)
                    return raw, cfg, cheap_settings, {"routing_mode": routing.mode, "routing_step": "cheap_stepdown"}
                raw, cfg = self._client_for(not decision.allowed)
                step_settings = cheap_settings if decision.allowed else strong_settings
                call_extra = {"routing_mode": routing.mode, "routing_step": decision.routing_step}
                if not decision.allowed:
                    call_extra["stepdown_reason"] = decision.reason
                return raw, cfg, step_settings, call_extra

        def _active_entry(self) -> tuple[bool, Any, _Config]:
            with self._lock:
                decision = self._decision()
                strong = decision is not None and not decision.allowed
                raw, cfg = self._client_for(strong)
                return strong, raw, cfg

        def _active(self) -> Any:
            return self._active_entry()[1]

        def _plan(self, beta: bool) -> tuple[Any, _Config, Resolved, Callable[..., None], dict[str, Any]]:
            raw, cfg, settings, call_extra = self._target()
            return _messages_of(raw, beta), cfg, settings, self._record_call, call_extra

        def __getattr__(self, name: str) -> Any:
            if name == "inner" or name.startswith("_"):
                raise AttributeError(name)
            strong, raw, parent_cfg = self._active_entry()
            attr = getattr(raw, name)
            if name in _RESPONSE_MODES:
                return _ResponseModeProxy(lambda m=name: getattr(self._active(), m), name,
                                          messages=self.messages, beta_fn=lambda: self.beta)
            if name in ("with_options", "copy") and callable(attr):
                def derived(*args: Any, **kwargs: Any) -> StepdownClient:
                    copied = attr(*args, **kwargs)
                    return StepdownClient(
                        _root=self._root,
                        _transforms=(*self._transforms, (name, args, kwargs)),
                        _initial=(strong, _unwrap_client(copied, _derive_cfg(raw, parent_cfg, base_cfg))),
                    )

                return derived
            return attr

    return StepdownClient()


def stepdown_client(resolved: Resolved, receipts: CallReceipts, client: Any = None, *,
                    client_factory: Callable[..., Any] | None = None, **extra: Any) -> Any:
    """Wrap a sync or async Anthropic client (or lazily build via ``client_factory``) for ``strong_first_stepdown`` (v8).

    Evaluates :func:`stepdown_allowed` before each ``.messages`` call (``create``,
    ``parse``, ``stream``, ``with_raw_response`` and ``beta.messages``), applies
    ``resolved.routed_settings(...)``, records receipts in ``receipts``, stamps
    ``aq.call.*`` attributes on the model span, and latches ``stepdown_turn``
    atomically on the first completed ``cheap_stepdown`` call.
    """
    return _stepdown_client(resolved, receipts, client=client, client_factory=client_factory, extra=extra)


async def _afinish_strong(awaitable: Any, score: float | None, routing: Routing) -> tuple[Any, RoutedAnswer]:
    return await awaitable, RoutedAnswer(True, score, routing.strong_model_id, routing.mode)


async def _acheap_first(awaitable: Any, run_agent: Callable[[Any, Any], Any], prompt: Any,
                        check: Callable[[Any], Any], routing: Routing,
                        make_step: Callable[[str, str, bool], _RoutedClient]) -> tuple[Any, RoutedAnswer]:
    result = await awaitable
    score = _score(check, result)
    if score is not None and score >= routing.threshold:  # type: ignore[operator]
        return result, RoutedAnswer(False, score, routing.cheap_model_id, routing.mode)
    strong_result = run_agent(make_step(routing.strong_model_id, "strong", True), prompt)
    if inspect.isawaitable(strong_result):
        strong_result = await strong_result
    return strong_result, RoutedAnswer(True, score, routing.strong_model_id, routing.mode)


def cheap_first(resolved: Resolved, receipts: CallReceipts, run_agent: Callable[[Any, Any], Any], prompt: Any,
                accept_checks: Mapping[str, Callable[[Any], Any]], *, client: Any = None,
                client_factory: Callable[..., Any] | None = None, **extra: Any) -> Any:
    """Answer with the cheap model, and escalate to the strong model when the accept check fails (v7).

    Supports both synchronous and asynchronous ``run_agent(routed_client,
    prompt)`` callbacks (returning an awaitable when ``run_agent`` returns one).
    Pass either an existing ``client`` or ``client_factory(settings, **extra)``.
    Every cheap-step call records ``routing_step="cheap"`` and ``escalated=False``;
    escalated strong calls record ``routing_step="strong"`` and ``escalated=True``.
    """
    routing = _require_routing(resolved)
    if routing.mode == STRONG_FIRST_STEPDOWN:
        raise OverrideError("This call asks for strong_first_stepdown routing, and cheap_first runs only cheap_first.")
    check = accept_checks.get(routing.accept_kind)  # type: ignore[arg-type]
    if check is None:
        raise OverrideError(f"The agent has no accept check named {routing.accept_kind}.")
    base_cfg, factory_extra = _split_extra(extra)
    _validate_client_args(client, client_factory, factory_extra)
    async_mode = [_is_async_callable(run_agent)]

    def make_step(model_id: str, step: str, escalated: bool) -> _RoutedClient:
        return _routed_client(
            resolved.routed_settings(model_id), receipts, base_cfg, client=client, client_factory=client_factory,
            factory_extra=factory_extra, default_async=async_mode, routing_step=step, escalated=escalated,
        )

    result = run_agent(make_step(routing.cheap_model_id, "cheap", False), prompt)
    if inspect.isawaitable(result):
        async_mode[0] = True
        return _acheap_first(result, run_agent, prompt, check, routing, make_step)
    score = _score(check, result)
    if score is not None and score >= routing.threshold:  # type: ignore[operator]
        return result, RoutedAnswer(False, score, routing.cheap_model_id, routing.mode)
    strong_result = run_agent(make_step(routing.strong_model_id, "strong", True), prompt)
    if inspect.isawaitable(strong_result):
        async_mode[0] = True
        return _afinish_strong(strong_result, score, routing)
    return strong_result, RoutedAnswer(True, score, routing.strong_model_id, routing.mode)


def _stepdown_answer(result: Any, receipts: CallReceipts, routing: Routing, proxy: Any) -> tuple[Any, RoutedAnswer]:
    calls = receipts.receipts()
    answered_by = calls[-1]["model_id"] if calls else routing.strong_model_id
    return result, RoutedAnswer(False, None, answered_by, routing.mode, pin_strong=routing.pin_strong,
                                stepdown_turn=proxy.stepdown_turn)


async def _astepdown_finish(awaitable: Any, receipts: CallReceipts, routing: Routing,
                            proxy: Any) -> tuple[Any, RoutedAnswer]:
    return _stepdown_answer(await awaitable, receipts, routing, proxy)


def strong_first_stepdown(resolved: Resolved, receipts: CallReceipts, run_agent: Callable[[Any, Any], Any],
                          prompt: Any, *, client: Any = None, client_factory: Callable[..., Any] | None = None,
                          **extra: Any) -> Any:
    """Start on the strong model and step down to the cheap model when :func:`stepdown_allowed` allows (v8).

    Supports both synchronous and asynchronous ``run_agent(routed_client,
    prompt)`` callbacks (returning an awaitable when ``run_agent`` returns one).
    Falls back to ``routing.strong_model_id`` for ``answered_by`` when no calls
    are made.
    """
    async_mode = [_is_async_callable(run_agent)]
    proxy = _stepdown_client(resolved, receipts, client=client, client_factory=client_factory,
                             default_async=async_mode, extra=extra)
    routing = _require_routing(resolved)
    result = run_agent(proxy, prompt)
    if inspect.isawaitable(result):
        async_mode[0] = True
        return _astepdown_finish(result, receipts, routing, proxy)
    return _stepdown_answer(result, receipts, routing, proxy)


def route(resolved: Resolved, receipts: CallReceipts, run_agent: Callable[[Any, Any], Any], prompt: Any,
          accept_checks: Mapping[str, Callable[[Any], Any]] | None = None, *, client: Any = None,
          client_factory: Callable[..., Any] | None = None, **extra: Any) -> Any:
    """Run either :func:`cheap_first` or :func:`strong_first_stepdown` according to ``resolved.routing``."""
    routing = _require_routing(resolved)
    if routing.mode == STRONG_FIRST_STEPDOWN:
        return strong_first_stepdown(resolved, receipts, run_agent, prompt, client=client,
                                     client_factory=client_factory, **extra)
    return cheap_first(resolved, receipts, run_agent, prompt, accept_checks or {}, client=client,
                       client_factory=client_factory, **extra)
