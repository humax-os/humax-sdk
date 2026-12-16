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

from .errors import HumaxError

__all__ = ["model_call", "tool_call"]


def _module() -> Any:
    try:
        return importlib.import_module("humax_overrides.anthropic")
    except ImportError as exc:
        raise HumaxError(f"Tracing a model call or a tool call needs a package that is not installed ({exc.name}).",
                         "Copy the humax_overrides folder of the humax-overrides package next to your code.") from exc


def model_call(payload: Any, **options: Any) -> Any:
    """A span for one Messages API call. See ``humax_overrides.anthropic.model_call`` for the options."""
    return _module().model_call(payload, **options)


def tool_call(name: str, arguments: Any, call_id: str | None = None, **options: Any) -> Any:
    """A span for one tool run. See ``humax_overrides.anthropic.tool_call`` for the options."""
    return _module().tool_call(name, arguments, call_id, **options)
