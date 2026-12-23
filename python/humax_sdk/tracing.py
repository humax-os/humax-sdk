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
import os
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
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

from .config import ENV_ONLY_OWN_SPANS, Config, env_flag, tracing_disabled
from .errors import HumaxError


Redact = Callable[[str], str | None]
_redact: Redact | None = None  # Set by ``init``. Read when spans leave, so it covers the spans that wait.
KEEP_REDACT: Any = object()  # ``init`` without ``redact``: the function that is set stays.
_ERROR_TEXTS = ("exception.message", "exception.stacktrace")


def set_redact(redact: Redact | None) -> None:
    """Pass the error texts of every span through ``redact`` before the span leaves for Humax OS. None sends them raw."""
    global _redact
    if redact is not None and not callable(redact):
        raise HumaxError("redact must be a function from text to text or None.",
                         "Pass redact=my_function to init(), or leave it out.")
    _redact = redact


# The tracer names of the Humax packages. A name with a dot after one of these is ours too.
_OWN_SCOPES = ("humax_sdk", "humax_overrides")
_only_own: bool | None = None  # Set by ``init``. None: the environment variable decides.


def set_only_own_spans(value: bool) -> None:
    """True sends only the spans that the Humax packages make. False sends every span of the process."""
    global _only_own
    _only_own = value


def only_own_spans() -> bool:
    """What the last ``init`` that named it said, else ``HUMAX_ONLY_OWN_SPANS``."""
    return env_flag(ENV_ONLY_OWN_SPANS) if _only_own is None else _only_own


def _is_own(span: Any) -> bool:
    """Whether a Humax package made ``span``. A span whose scope cannot be read counts as not ours."""
    try:
        return (span.instrumentation_scope.name + ".").startswith(tuple(f"{name}." for name in _OWN_SCOPES))
    except Exception:  # noqa: BLE001 - this runs in the customer's code, when any library ends a span
        return False


class _Copy:
    """A finished span or event with some fields replaced. The original stays as it is, because every exporter of the
    tracer provider gets the same object."""

    def __init__(self, original: Any, **replaced: Any) -> None:
        self.__dict__.update(replaced, _original=original)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_original"], name)


def _redacted(span: Any, redact: Redact) -> Any:
    """``span`` with its ERROR status text and the message and stack trace of its exceptions through ``redact``. A text
    for which ``redact`` returns None is left out, and the status then names the type of the exception. When
    ``redact`` fails, all of them are left out and ``aq.redaction.failed`` says so."""
    status, events = span.status, span.events
    text = status.description if status is not None and status.status_code is StatusCode.ERROR else None
    if not text and not any(key in (event.attributes or {}) for event in events for key in _ERROR_TEXTS):
        return span

    def clean(raw: Any) -> str | None:
        out = redact(str(raw))
        if out is not None and not isinstance(out, str):
            raise TypeError("redact did not return text or None")
        return out

    def rebuild(through: Callable[[Any], str | None]) -> dict[str, Any]:
        copies, kind = [], None
        for event in events:
            attributes = dict(event.attributes or {})
            kind = attributes.get("exception.type", kind)
            for key in _ERROR_TEXTS:
                if key in attributes and (value := through(attributes.pop(key))) is not None:
                    attributes[key] = value
            copies.append(_Copy(event, attributes=attributes))
        if not text:
            return {"events": copies}
        description = through(text)
        if description is None and kind is not None:
            description = str(kind).rpartition(".")[2]
        return {"events": copies, "status": Status(StatusCode.ERROR, description)}

    try:
        return _Copy(span, **rebuild(clean))
    except Exception:  # noqa: BLE001 - the customer's function failed, so none of the texts leaves the process
        return _Copy(span, attributes={**(span.attributes or {}), "aq.redaction.failed": True},
                     **rebuild(lambda raw: None))


class _KillSwitchSpanExporter(SpanExporter):
    """Drop all OTLP exports immediately with zero network I/O when tracing is disabled."""

    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner

    def export(self, spans: Any) -> SpanExportResult:
        global _last_failure
        if tracing_disabled():
            return SpanExportResult.SUCCESS
        result = SpanExportResult.FAILURE
        try:
            redact = _redact
            result = self._inner.export(spans if redact is None else [_redacted(span, redact) for span in spans])
            return result
        finally:
            if result is not SpanExportResult.SUCCESS:
                _last_failure = object()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        if tracing_disabled():
            return True
        return bool(self._inner.force_flush(timeout_millis))

    def shutdown(self) -> None:
        self._inner.shutdown()

class _DelegatingSpanProcessor(SpanProcessor):
    def __init__(self, inner: SpanProcessor | None) -> None:
        self._lock = threading.Lock()
        self._inner = inner

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        if tracing_disabled():
            return
        with self._lock:
            inner = self._inner
        if inner is not None:
            inner.on_start(span, parent_context)

    def on_end(self, span: Any) -> None:
        if tracing_disabled() or (only_own_spans() and not _is_own(span)):
            return
        with self._lock:
            inner = self._inner
        if inner is not None:
            inner.on_end(span)

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        if tracing_disabled():
            return True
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
    Returns ``None`` without creating an exporter or background processor when tracing is disabled.
    """
    global _provider, _active_marker, _exit_hook
    if tracing_disabled():
        shutdown()
        return None
    endpoint = config.endpoint.rstrip("/")
    marker = (endpoint, config.api_key)
    with _lock:
        current = otel_trace.get_tracer_provider()
        existing = current if isinstance(current, TracerProvider) else None
        if (_provider is not None and existing is _provider and _active_marker == marker
                and (active_slot := _delegates.get(_provider)) is not None and active_slot.is_active()):
            return _provider

    exporter = _KillSwitchSpanExporter(OTLPSpanExporter(
        endpoint=endpoint + TRACES_PATH,
        headers={"Authorization": f"Bearer {config.api_key}"},
    ))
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
    global _provider, _active_marker, _redact, _only_own
    _redact = _only_own = None
    with _lock:
        slot = _delegates.get(_provider) if _provider is not None else None
        prev = slot.swap(None) if slot is not None else None
        _delegates.clear()
        _provider = None
        _active_marker = None
    _shutdown_quietly(prev)


# OpenTelemetry's batch processor ignores the timeout of ``force_flush`` in current versions, and it answers True for
# spans the server refused. So the flush runs on a thread of its own, and the exporter above notes each failure.
_last_failure: object | None = None  # A new object for each export that failed.
_flush_lock = threading.RLock()  # Reentrant: a signal handler may flush while its thread is in here.
_flush_calls: list[_FlushCall] = []  # Not yet picked up by the thread.
_flush_thread: threading.Thread | None = None


class _FlushCall:
    def __init__(self, timeout_ms: float) -> None:
        self.timeout_ms = timeout_ms
        self.failure_before = _last_failure
        self.sent = False
        self.done = threading.Event()


def _run_flushes() -> None:
    """Answer the waiting calls, then end. Calls that wait together share one flush, so callers do not pile up
    threads while Humax OS is down. A call never joins a flush that already runs: that one may have missed its spans."""
    global _flush_thread
    while True:
        with _flush_lock:
            calls = _flush_calls[:]
            _flush_calls.clear()
            if not calls:
                _flush_thread = None
                return
        provider, flushed = _provider, False
        try:
            flushed = provider is None or bool(provider.force_flush(max(call.timeout_ms for call in calls)))
        except BaseException:  # noqa: BLE001 - a processor that breaks must not leave the callers without an answer
            pass
        for call in calls:
            call.sent = flushed and _last_failure is call.failure_before
            call.done.set()


def _forget_flushes() -> None:
    """In a forked child the flush thread is gone, and the lock may be held for good."""
    global _flush_lock, _flush_thread
    _flush_lock, _flush_thread = threading.RLock(), None
    _flush_calls.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_flushes)


def flush(timeout_ms: int = 10_000) -> bool:
    """Send the spans that are still waiting, and wait for that no longer than ``timeout_ms``. Call it before a short
    script ends.

    True means that every one of them was sent. False means that some were not: the time ran out, and the send goes on
    in the background, or Humax OS refused them or could not be reached. It never raises.
    """
    global _flush_thread
    if tracing_disabled() or _provider is None:
        return True
    timeout_ms = min(timeout_ms, threading.TIMEOUT_MAX * 1000)
    call = _FlushCall(timeout_ms)
    with _flush_lock:
        _flush_calls.append(call)
        if _flush_thread is None:
            thread = threading.Thread(target=_run_flushes, name="humax-sdk-flush", daemon=True)
            try:
                thread.start()
            except RuntimeError:  # No new thread can start. The batch processor still sends the spans on its own.
                _flush_calls.clear()
                return False
            _flush_thread = thread
    return call.done.wait(timeout_ms / 1000) and call.sent


def _tracer() -> otel_trace.Tracer:
    return otel_trace.get_tracer("humax_sdk")


def _attribute(value: Any) -> Any:
    """The value as OpenTelemetry takes it: text, a number, a bool, or a list of one of these types. Else text."""
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        kinds = {next((kind for kind in (str, bool, int, float) if isinstance(item, kind)), None) for item in value}
        if len(kinds) <= 1 and None not in kinds:
            # OpenTelemetry drops a list that holds a subclass, such as an enum, so each item becomes the plain type.
            # str() of a text enum is its name, not its value.
            return [str.__str__(item) if isinstance(item, str) else next(iter(kinds))(item) for item in value]
    return str(value)


# Whether a block of an open span went wrong: it raised, ended with ERROR, recorded an exception, or holds a
# span of this module that did. One flag per open span, innermost last.
_failed: ContextVar[list[bool] | None] = ContextVar("humax_sdk_span_failed", default=None)


@contextmanager
def _span(name: str, attributes: dict[str, Any], ok: list[bool]) -> Iterator[otel_trace.Span]:
    """``ok[0]`` says whether a block that ends normally may end with status OK. The caller can clear it."""
    if tracing_disabled():
        yield otel_trace.INVALID_SPAN
        return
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
