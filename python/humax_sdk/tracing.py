"""Send spans to Humax OS over OpenTelemetry, and add your own spans.

``setup`` points an OTLP exporter at ``<endpoint>/v1/otel/v1/traces`` with the
API key. If your program already created an OpenTelemetry tracer provider
(for example through Strands), the exporter is added to it. Otherwise a new
provider is installed. Traces map to a connected agent by ``service.name``,
which is the ``project`` you pass to ``init``.
"""
from __future__ import annotations

import atexit
import functools
import inspect
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from typing import Any
from weakref import WeakKeyDictionary

from opentelemetry import trace as otel_trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode

from .config import Config

class _DelegatingSpanProcessor(SpanProcessor):
    def __init__(self, inner: SpanProcessor | None) -> None:
        self._lock = threading.Lock()
        self._inner = inner

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        with self._lock:
            inner = self._inner
        if inner is not None:
            inner.on_start(span, parent_context)

    def on_end(self, span: Any) -> None:
        with self._lock:
            inner = self._inner
        if inner is not None:
            inner.on_end(span)

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        with self._lock:
            inner = self._inner
        return True if inner is None else bool(inner.force_flush(timeout_millis))

    def shutdown(self) -> None:
        with self._lock:
            prev = self._inner
            self._inner = None
        if prev is not None:
            prev.shutdown()

    def is_active(self) -> bool:
        with self._lock:
            return self._inner is not None

    def swap(self, next_proc: SpanProcessor | None) -> SpanProcessor | None:
        with self._lock:
            prev = self._inner
            self._inner = next_proc
        return prev


TRACES_PATH = "/v1/otel/v1/traces"
_lock = threading.Lock()
_delegates: WeakKeyDictionary[TracerProvider, _DelegatingSpanProcessor] = WeakKeyDictionary()
_provider: TracerProvider | None = None
_active_marker: tuple[str, str] | None = None
_exit_hook = False


def _shutdown_quietly(proc: SpanProcessor | None) -> None:
    if proc is None:
        return
    try:
        proc.shutdown()
    except Exception:
        pass


def setup(config: Config) -> TracerProvider | None:
    """Install or replace the exporter for ``config``'s endpoint and key. Returns the provider that carries it.

    OpenTelemetry's global tracer provider keeps its initial ``service.name`` resource if ``project`` changes later.
    """
    global _provider, _active_marker, _exit_hook
    endpoint = config.endpoint.rstrip("/")
    marker = (endpoint, config.api_key)
    with _lock:
        current = otel_trace.get_tracer_provider()
        existing = current if isinstance(current, TracerProvider) else None
        if (_provider is not None and existing is _provider and _active_marker == marker
                and (active_slot := _delegates.get(_provider)) is not None and active_slot.is_active()):
            return _provider

    exporter = OTLPSpanExporter(endpoint=endpoint + TRACES_PATH,
                                headers={"Authorization": f"Bearer {config.api_key}"})
    next_proc: SpanProcessor = BatchSpanProcessor(exporter)
    detached: list[SpanProcessor] = []
    attached = False
    try:
        with _lock:
            current = otel_trace.get_tracer_provider()
            existing = current if isinstance(current, TracerProvider) else None
            if (_provider is not None and existing is _provider and _active_marker == marker
                    and (active_slot := _delegates.get(_provider)) is not None and active_slot.is_active()):
                detached.append(next_proc)
                target = _provider
            else:
                if existing is not None:
                    slot = _delegates.get(existing)
                    if slot is None:
                        slot = _DelegatingSpanProcessor(next_proc)
                        existing.add_span_processor(slot)
                        _delegates[existing] = slot
                    else:
                        prev = slot.swap(next_proc)
                        if prev is not None:
                            detached.append(prev)
                    attached = True
                    target = existing
                else:
                    resource = Resource.create({"service.name": config.project} if config.project else {})
                    created = TracerProvider(resource=resource)
                    slot = _DelegatingSpanProcessor(next_proc)
                    created.add_span_processor(slot)
                    otel_trace.set_tracer_provider(created)
                    _delegates[created] = slot
                    attached = True
                    target = created
                if _provider is not None and _provider is not target:
                    old_slot = _delegates.get(_provider)
                    old = old_slot.swap(None) if old_slot is not None else None
                    if old is not None:
                        detached.append(old)
                _provider = target
                _active_marker = marker
                if not _exit_hook:
                    _exit_hook = True
                    atexit.register(flush)
    except BaseException:
        if not attached:
            _shutdown_quietly(next_proc)
        raise
    for proc in detached:
        _shutdown_quietly(proc)
    return target


def shutdown() -> None:
    """Detach and shut down the active span processor."""
    global _provider, _active_marker
    with _lock:
        slot = _delegates.get(_provider) if _provider is not None else None
        prev = slot.swap(None) if slot is not None else None
        _provider = None
        _active_marker = None
    if prev is not None:
        prev.shutdown()


def reset_tracing() -> None:
    """Forget what ``setup`` installed. For tests."""
    global _provider, _active_marker
    with _lock:
        slot = _delegates.get(_provider) if _provider is not None else None
        prev = slot.swap(None) if slot is not None else None
        _delegates.clear()
        _provider = None
        _active_marker = None
    _shutdown_quietly(prev)


def flush(timeout_ms: int = 10_000) -> bool:
    """Send the spans that are still waiting. Call it before a short script ends."""
    with _lock:
        provider = _provider
    return True if provider is None else bool(provider.force_flush(timeout_ms))


def _tracer() -> otel_trace.Tracer:
    return otel_trace.get_tracer("humax_sdk")


def _attribute(value: Any) -> Any:
    return value if isinstance(value, (str, bool, int, float)) else str(value)


# Whether a block of an open span went wrong: it raised, ended with ERROR, recorded an exception, or holds a
# span of this module that did. One flag per open span, innermost last.
_failed: ContextVar[list[bool] | None] = ContextVar("humax_sdk_span_failed", default=None)


@contextmanager
def _span(name: str, attributes: dict[str, Any], ok: list[bool]) -> Iterator[otel_trace.Span]:
    """``ok[0]`` says whether a block that ends normally may end with status OK. The caller can clear it."""
    parent, mine = _failed.get(), [False]
    token = _failed.set(mine)
    try:
        with _tracer().start_as_current_span(name) as current:
            for key, value in attributes.items():
                current.set_attribute(key, _attribute(value))
            try:
                yield current
            except BaseException:
                mine[0] = True
                raise
            status = getattr(current, "status", None)
            mine[0] = mine[0] or (status is not None and status.status_code is StatusCode.ERROR) \
                or any(e.name == "exception" for e in getattr(current, "events", ()))
            # The status stays as it is when the block set one, went wrong as above, or ended the span itself.
            if (ok[0] and not mine[0] and current.is_recording() and status is not None
                    and status.status_code is StatusCode.UNSET):
                current.set_status(Status(StatusCode.OK))
    finally:
        if parent is not None and mine[0]:
            parent[0] = True
        try:
            _failed.reset(token)
        except ValueError:  # Left in another context, for example another task. Nothing to restore there.
            pass


def span(name: str, **attributes: Any) -> AbstractContextManager[otel_trace.Span]:
    """A custom span. An exception inside the block is recorded on the span, which ends with status ERROR, and
    raised again. A block that ends normally ends with status OK, unless it set a status itself,
    recorded an exception it handled, or holds a span of this SDK that went wrong. Humax OS counts a request as
    delivered only when its trace status is OK.

        with humax_sdk.span("lookup", customer_tier="gold") as s:
            s.set_attribute("rows", 12)
    """
    return _span(name, attributes, [True])


def _lazy(result: Any) -> bool:
    """A result whose work runs after the span ends: an awaitable, a generator or an async iterator."""
    return inspect.isawaitable(result) or inspect.isgenerator(result) or inspect.isasyncgen(result) \
        or hasattr(result, "__anext__")


def trace(fn: Callable[..., Any] | None = None, *, name: str | None = None, **attributes: Any):
    """Decorator that wraps a function, sync or async, in a span named after it.

        @humax_sdk.trace
        def plan(question): ...

        @humax_sdk.trace(name="search", index="faq")
        async def search(query): ...
    """
    def wrap(f: Callable[..., Any]) -> Callable[..., Any]:
        label = name or f.__qualname__
        if inspect.iscoroutinefunction(f):
            @functools.wraps(f)
            async def awrapper(*args: Any, **kwargs: Any) -> Any:
                with _span(label, attributes, [True]):
                    return await f(*args, **kwargs)
            return awrapper

        @functools.wraps(f)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            ok = [True]
            with _span(label, attributes, ok):
                result = f(*args, **kwargs)
                # The span ends before a lazy result does its work, so it says nothing about that work.
                ok[0] = not _lazy(result)
                return result
        return wrapper
    return wrap(fn) if fn is not None else wrap
