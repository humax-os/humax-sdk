"""Turn on tracing for an agent framework, so its spans go to Humax OS.

    import humax_sdk as humax

    humax.init(project="my-agent")
    humax.instrument("langgraph")        # or "openai-agents"

``instrument`` uses the OpenInference instrumentor of the framework. Each one
is an optional extra of this package, so install the one you need:

    pip install "humax-sdk[langgraph]"
    pip install "humax-sdk[openai-agents]"

The spans go to the tracer provider that ``init`` set up, so they reach the Humax OS
OTLP endpoint with the same service name as your other spans.

The OpenAI Agents SDK has its own tracing, which sends traces to the OpenAI
platform by default. ``instrument("openai-agents")`` replaces the SDK's trace
processors with the OpenInference one, so its traces go only to Humax OS and no
OpenAI key is needed for tracing. Pass ``exclusive_processor=False`` to keep
the SDK's own export as well. Do not call ``agents.set_tracing_disabled(True)``
with it: that turns off the SDK's tracing, and Humax OS then gets no agent spans.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from opentelemetry.sdk.trace import TracerProvider

from . import tracing
from .config import tracing_disabled
from .errors import HumaxError

__all__ = ["FRAMEWORKS", "instrument", "instrumented", "uninstrument"]


@dataclass(frozen=True)
class _Framework:
    label: str
    extra: str
    module: str
    instrumentor: str


FRAMEWORKS = {
    "langgraph": _Framework("LangGraph and LangChain", "langgraph", "openinference.instrumentation.langchain",
                            "LangChainInstrumentor"),
    "openai-agents": _Framework("OpenAI Agents SDK", "openai-agents", "openinference.instrumentation.openai_agents",
                                "OpenAIAgentsInstrumentor"),
}
_ALIASES = {
    "langgraph": "langgraph", "langchain": "langgraph",
    "openai-agents": "openai-agents", "openai_agents": "openai-agents", "openai-agents-sdk": "openai-agents",
    "agents": "openai-agents",
}
_active: dict[str, Any] = {}


def _name(framework: str) -> str:
    key = str(framework).strip().lower().replace(" ", "-")
    if key not in _ALIASES:
        raise HumaxError(f"Humax OS cannot instrument {framework!r}.",
                      "Use \"langgraph\" (also for LangChain) or \"openai-agents\".")
    return _ALIASES[key]


def _load(name: str) -> type:
    """The instrumentor class for ``name``. Raises ``HumaxError`` naming the pip extra when it is missing."""
    spec = FRAMEWORKS[name]
    try:
        module = importlib.import_module(spec.module)
    except ImportError as exc:
        raise HumaxError(f"Tracing for the {spec.label} needs a package that is not installed ({exc.name}).",
                      f'Install it with: pip install "humax-sdk[{spec.extra}]"') from exc
    return getattr(module, spec.instrumentor)


def instrumented() -> list[str]:
    """The frameworks ``instrument`` turned on in this process."""
    return sorted(_active)


def instrument(framework: str, *, tracer_provider: TracerProvider | None = None, **options: Any) -> Any:
    """Send the spans of ``framework`` to Humax OS. Returns the OpenInference instrumentor.

    ``framework`` is ``"langgraph"`` (``"langchain"`` works too) or
    ``"openai-agents"``. Call ``init`` first: the spans go to the tracer
    provider it set up. Pass ``tracer_provider`` to use another provider, for
    example one with an in-memory exporter in tests. ``options`` go to the
    instrumentor's ``instrument`` call.

    Calling it again for the same framework does nothing and returns the same
    instrumentor. Raises ``HumaxError`` for an unknown framework, a missing
    package (the message names the pip extra), when ``init`` was not called,
    or when the installed framework version does not fit the instrumentor.
    """
    name = _name(framework)
    if tracing_disabled():
        return None
    if name in _active:
        return _active[name]
    provider = tracer_provider or tracing._provider
    if provider is None:
        raise HumaxError("Tracing is not set up yet, so the framework's spans would go nowhere.",
                      f"Call humax.init(project=...) before humax.instrument({name!r}).")
    instrumentor = _load(name)()
    if getattr(instrumentor, "is_instrumented_by_opentelemetry", False):
        # Instrumented outside the SDK, for example by another library. Keep it.
        _active[name] = instrumentor
        return instrumentor
    try:
        instrumentor.instrument(tracer_provider=provider, raise_exception_on_conflict=True, **options)
    except Exception as exc:
        if type(exc).__name__ != "DependencyConflictError":
            raise
        raise HumaxError(f"The installed {FRAMEWORKS[name].label} does not fit its tracing package: {exc}",
                      f'Upgrade both with: pip install -U "humax-sdk[{FRAMEWORKS[name].extra}]"') from exc
    if not getattr(instrumentor, "is_instrumented_by_opentelemetry", True):
        raise HumaxError(f"Tracing for the {FRAMEWORKS[name].label} could not be turned on.",
                      f'Check that the framework is installed: pip install -U "humax-sdk[{FRAMEWORKS[name].extra}]"')
    _active[name] = instrumentor
    return instrumentor


def uninstrument(framework: str) -> None:
    """Turn off what ``instrument`` turned on for ``framework``. Mostly for tests."""
    instrumentor = _active.pop(_name(framework), None)
    if instrumentor is not None and getattr(instrumentor, "is_instrumented_by_opentelemetry", False):
        instrumentor.uninstrument()
