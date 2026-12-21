"""Trace a Claude call that the agent sends itself, over plain HTTP, and a tool run.

    import humax_sdk as humax

    with humax.model_call(payload) as call:      # a "chat <model>" span
        call.response(send(call.payload))

    with humax.tool_call(name, args) as tool:    # an "execute_tool <name>" span
        tool.result(run(name, args))

These are ``model_call`` and ``tool_call`` of ``humax_overrides.anthropic``, the module of the Anthropic SDK
wrapper, so a call gets the span the wrapper writes. That package is installed apart from this one.
"""
from __future__ import annotations

import importlib
from typing import Any

from .config import tracing_disabled
from .errors import HumaxError

__all__ = ["model_call", "tool_call"]


class _NoopModelCall:
    """No-op model call handle returned when tracing is disabled."""

    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def response(self, message: Any) -> None:
        return None

    def event(self, data: Any) -> None:
        return None

    def sse_line(self, line: Any) -> None:
        return None

    def sse_chunk(self, chunk: Any) -> None:
        return None

    def feed_sse(self, lines: Any) -> Any:
        if hasattr(lines, "__aiter__"):
            async def _noop() -> None:
                return None
            return _noop()
        return None

    async def afeed_sse(self, lines: Any) -> None:
        return None

    def __enter__(self) -> _NoopModelCall:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    async def __aenter__(self) -> _NoopModelCall:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None


class _NoopToolCall:
    """No-op tool call handle returned when tracing is disabled."""

    def result(self, result: Any, error: str | None = None) -> None:
        return None

    def __enter__(self) -> _NoopToolCall:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    async def __aenter__(self) -> _NoopToolCall:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None


def _module() -> Any:
    try:
        return importlib.import_module("humax_overrides.anthropic")
    except ImportError as exc:
        raise HumaxError(f"Tracing a model call or a tool call needs a package that is not installed ({exc.name}).",
                         'Install it with: pip install "humax-overrides>=0.1.1".') from exc


def model_call(payload: Any, **options: Any) -> Any:
    """A span for one Messages API call. See ``humax_overrides.anthropic.model_call`` for the options."""
    if tracing_disabled(options.get("env")):
        try:
            mod = importlib.import_module("humax_overrides.anthropic")
        except ImportError:
            return _NoopModelCall(payload)
        return mod.model_call(payload, **options)
    return _module().model_call(payload, **options)


def tool_call(name: str, arguments: Any, call_id: str | None = None, **options: Any) -> Any:
    """A span for one tool run. See ``humax_overrides.anthropic.tool_call`` for the options."""
    if tracing_disabled(options.get("env")):
        return _NoopToolCall()
    return _module().tool_call(name, arguments, call_id, **options)
