"""Agent-side fail-open routing proxy wrapper, circuit breaker, and OTel telemetry.

Routes calls through ``proxy_base_url`` (or ``AQ_ROUTING_PROXY_URL``) with a 0.5 s
default connect timeout, falls back to ``direct_base_url`` before the first response
byte on proxy connect/header failures, HTTP ``502``/``503``/``504``, or proxy-marked
``5xx`` responses, maintains one process-wide :class:`CircuitBreaker` per origin,
and records ``aq.call.route_path`` / ``aq.call.route_fallback_reason`` on OTel spans.
"""
from __future__ import annotations

import asyncio
import inspect
import os
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, TypeVar

from . import tracing_disabled
from urllib.parse import urlsplit, urlunsplit
from weakref import WeakKeyDictionary

try:
    import httpx
except ImportError:  # pragma: no cover - optional runtime dependency
    httpx = None  # type: ignore[assignment]

try:
    import httpx2
except ImportError:  # pragma: no cover - optional runtime dependency
    httpx2 = None  # type: ignore[assignment]


def _http_modules() -> tuple[Any, ...]:
    return tuple(dict.fromkeys(m for m in (httpx, httpx2) if m is not None))


def _match_client(obj: Any) -> tuple[Any, bool] | None:
    for mod in _http_modules():
        if isinstance(obj, mod.AsyncClient):
            return mod, True
        if isinstance(obj, mod.Client):
            return mod, False
    return None


def _module_for_request(request: Any) -> Any:
    mods = _http_modules()
    for mod in mods:
        if isinstance(request, mod.Request):
            return mod
    if mods:
        return mods[0]
    raise ImportError("httpx or httpx2 is required to build HTTP requests.")

__all__ = [
    "AsyncFailOpenTransport", "BreakerTicket", "CircuitBreaker", "DEFAULT_CONNECT_TIMEOUT_S",
    "DEFAULT_COOLDOWN_S", "DEFAULT_FAILURE_THRESHOLD", "ENV_PROXY_URL", "ENV_ROUTING",
    "FailOpenTransport", "ROUTE_FALLBACK_REASON_ATTR", "ROUTE_PATH_ATTR", "RouteEvent",
    "acall_with_fail_open", "call_with_fail_open", "get_circuit_breaker", "get_route_metadata",
    "normalize_proxy_origin", "reset_circuit_breakers", "wrap_fail_open",
]

DEFAULT_CONNECT_TIMEOUT_S, DEFAULT_FAILURE_THRESHOLD, DEFAULT_COOLDOWN_S = 0.5, 3, 30.0
ENV_PROXY_URL, ENV_ROUTING = "AQ_ROUTING_PROXY_URL", "AQ_ROUTING"
ROUTE_PATH_ATTR, ROUTE_FALLBACK_REASON_ATTR = "aq.call.route_path", "aq.call.route_fallback_reason"
_GATEWAY_STATUSES, _NO_BODY_STATUSES = frozenset({502, 503, 504}), frozenset({204, 304})
_PROXY_ERROR_HEADERS = ("x-humax-proxy-error", "x-aq-proxy-error")
_FALSY, _DEFAULT_PORTS = frozenset({"0", "false", "no", "off", ""}), {"http": 80, "https": 443}
_MAX_EXC_CHAIN_DEPTH = 8
_T = TypeVar("_T")
BreakerState = Literal["closed", "open", "half_open"]
RoutePath = Literal["proxy", "direct_fallback", "direct"]


@dataclass(frozen=True)
class RouteEvent:
    """Routing decision and fallback metadata recorded for one model call."""

    route_path: RoutePath
    fallback_reason: str | None = None
    proxy_url: str | None = None
    direct_url: str | None = None
    breaker_state: str | None = None
    status_code: int | None = None


BreakerTicket = NamedTuple("BreakerTicket", [("allowed", bool), ("is_probe", bool), ("epoch", int)])
_METADATA_BY_OBJ: WeakKeyDictionary[Any, RouteEvent] = WeakKeyDictionary()
_REGISTRY_LOCK = threading.Lock()
_BREAKERS: dict[tuple[str, str, int | None], CircuitBreaker] = {}


def get_route_metadata(obj: Any) -> RouteEvent | None:
    """Return :class:`RouteEvent` attached to an ``httpx``/``httpx2`` response or call result, if any."""
    ext = getattr(obj, "extensions", None)
    if isinstance(ext, Mapping) and isinstance(ext.get("aq_route"), RouteEvent):
        return ext["aq_route"]
    try:
        return _METADATA_BY_OBJ.get(obj)
    except TypeError:
        return None


def _attach_meta(obj: Any, event: RouteEvent) -> None:
    if isinstance(ext := getattr(obj, "extensions", None), dict):
        ext["aq_route"] = event
    try:
        _METADATA_BY_OBJ[obj] = event
    except TypeError:
        pass


def normalize_proxy_origin(url: str) -> tuple[str, str, int | None]:
    """Normalize a proxy or endpoint URL into ``(scheme, host, port)``."""
    p = urlsplit(url.strip())
    scheme, host = p.scheme.lower(), (p.hostname or "").lower()
    if not scheme or not host:
        raise ValueError(f"Expected an absolute HTTP(S) URL, got {url!r}.")
    return (scheme, host, p.port if p.port is not None else _DEFAULT_PORTS.get(scheme))


def _resolve_urls(request_url: str, *, proxy_base_url: str | None, direct_base_url: str | None) -> tuple[str | None, str]:
    """Return ``(proxy_url, direct_url)`` for ``request_url`` preserving path and query."""
    if not proxy_base_url or not (direct_base_url and direct_base_url.strip()):
        return None, request_url
    req, origin = urlsplit(request_url), normalize_proxy_origin(request_url)
    p_parsed = urlsplit(proxy_base_url.strip())
    p_orig, p_path = normalize_proxy_origin(proxy_base_url), p_parsed.path.rstrip("/")
    def _matches(orig: tuple[str, str, int | None], bp: str) -> bool:
        return origin == orig and (not bp or req.path == bp or req.path.startswith(f"{bp}/"))
    def _swap(fp: str, dst: Any) -> str:
        return urlunsplit((dst.scheme, dst.netloc, f"{dst.path.rstrip('/')}{req.path[len(fp):]}" or "/", req.query, req.fragment))
    d_parsed = urlsplit(direct_base_url.strip())
    d_orig, d_path = normalize_proxy_origin(direct_base_url), d_parsed.path.rstrip("/")
    if _matches(d_orig, d_path):
        return _swap(d_path, p_parsed), request_url
    return (request_url, _swap(p_path, d_parsed)) if _matches(p_orig, p_path) else (None, request_url)


def _header_value(headers: Any, name: str) -> str | None:
    if hasattr(headers, "get") and (val := headers.get(name)) is not None:
        return str(val)
    if isinstance(headers, Mapping):
        return next((str(v) for k, v in headers.items() if str(k).lower() == name.lower()), None)
    return None


def _classify_error_response(status_code: int, headers: Any) -> str | None:
    if status_code in _GATEWAY_STATUSES:
        return f"http_{status_code}"
    if 500 <= status_code < 600:
        if any((raw := _header_value(headers, h)) is not None and raw.strip().lower() not in _FALSY for h in _PROXY_ERROR_HEADERS):
            return "proxy_5xx"
        if (origin := _header_value(headers, "x-humax-proxy-origin")) is not None and origin.strip().lower() == "proxy":
            return "proxy_5xx"
    return None


def _classify_single_exception(exc: BaseException) -> tuple[bool, str | None]:
    for mod in _http_modules():
        if isinstance(exc, mod.ConnectTimeout):
            return False, "connect_timeout"
        if isinstance(exc, mod.ConnectError):
            return False, "connect_error"
        if isinstance(exc, mod.TimeoutException):
            return False, "header_timeout"
        if isinstance(exc, mod.ProxyError):
            return False, "proxy_error"
        if isinstance(exc, mod.RemoteProtocolError):
            return False, "remote_protocol_error"
        if isinstance(exc, mod.ReadError):
            return False, "read_error"
        if isinstance(exc, mod.WriteError):
            return False, "write_error"
    for obj in (getattr(exc, "response", None), exc):
        if obj is not None:
            status = getattr(obj, "status_code", getattr(obj, "status", None))
            if isinstance(status, int) and not isinstance(status, bool):
                return True, _classify_error_response(status, getattr(obj, "headers", None))
    if isinstance(exc, ConnectionError):
        return False, "connect_error"
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return False, "header_timeout"
    return False, None


def _classify_exception(exc: BaseException) -> str | None:
    cur: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(_MAX_EXC_CHAIN_DEPTH + 1):
        if cur is None or id(cur) in seen:
            return None
        seen.add(id(cur))
        has_status, reason = _classify_single_exception(cur)
        if has_status or reason is not None:
            return reason
        if cur.__cause__ is not None:
            cur = cur.__cause__
        elif not getattr(cur, "__suppress_context__", False) and cur.__context__ is not None:
            cur = cur.__context__
        else:
            return None
    return None


def _writable_span(span: Any) -> Any:
    if tracing_disabled():
        return None
    if span is None:
        try:
            from opentelemetry import trace
            span = trace.get_current_span()
        except ImportError:
            return None
    is_rec = getattr(span, "is_recording", None)
    return span if (span is not None and (not callable(is_rec) or is_rec())) else None


def _emit_breaker_event(span: Any, moved: tuple[str, str] | None) -> None:
    if moved and (t := _writable_span(span)) is not None and callable(add := getattr(t, "add_event", None)):
        add("aq.route.breaker", attributes={"from_state": moved[0], "to_state": moved[1]})


class CircuitBreaker:
    """Thread-safe and async-safe per-process circuit breaker for one proxy origin."""

    def __init__(self, failure_threshold: int = DEFAULT_FAILURE_THRESHOLD, cooldown_s: float = DEFAULT_COOLDOWN_S,
                 *, clock: Callable[[], float] | None = None) -> None:
        if isinstance(failure_threshold, bool) or failure_threshold < 1:
            raise ValueError("failure_threshold must be an integer >= 1.")
        if isinstance(cooldown_s, bool) or cooldown_s < 0:
            raise ValueError("cooldown_s must be a number >= 0.")
        self.failure_threshold, self.cooldown_s = failure_threshold, float(cooldown_s)
        self._clock, self._lock, self._state = clock or time.monotonic, threading.Lock(), "closed"
        self._consecutive_failures, self._opened_at, self._probe_in_flight, self._epoch = 0, None, False, 0

    @property
    def state(self) -> BreakerState:
        """Current effective state: ``closed``, ``open``, or ``half_open``."""
        with self._lock:
            if self._state == "open" and self._opened_at is not None and (self._clock() - self._opened_at) >= self.cooldown_s:
                return "half_open"
            return self._state  # type: ignore[return-value]

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    def _move(self, new_state: BreakerState) -> tuple[str, str]:
        old = self._state
        self._state, self._epoch = new_state, self._epoch + 1
        return (old, new_state)

    def acquire(self, *, span: Any = None) -> BreakerTicket:
        """Acquire a lease to try the proxy (allows a single probe in ``half_open``)."""
        moved: tuple[str, str] | None = None
        with self._lock:
            if self._state == "closed":
                return BreakerTicket(True, False, self._epoch)
            if self._state == "open":
                if self._opened_at is not None and (self._clock() - self._opened_at) < self.cooldown_s:
                    return BreakerTicket(False, False, self._epoch)
                self._probe_in_flight, moved = True, self._move("half_open")
            elif self._probe_in_flight:
                return BreakerTicket(False, False, self._epoch)
            else:
                self._probe_in_flight = True
            ticket = BreakerTicket(True, True, self._epoch)
        _emit_breaker_event(span, moved)
        return ticket

    def release(self, ticket: BreakerTicket) -> None:
        """Release an unfinished probe lease without deadlocking ``half_open``."""
        if ticket.is_probe:
            with self._lock:
                if ticket.epoch == self._epoch and self._state == "half_open":
                    self._probe_in_flight = False

    def record_success(self, ticket: BreakerTicket | None = None, *, span: Any = None) -> None:
        """Record a healthy proxy response (including upstream 4xx/unmarked 5xx)."""
        moved: tuple[str, str] | None = None
        with self._lock:
            if ticket is not None and ticket.epoch != self._epoch:
                return
            self._consecutive_failures, self._opened_at, self._probe_in_flight = 0, None, False
            if self._state != "closed":
                moved = self._move("closed")
        _emit_breaker_event(span, moved)

    def record_failure(self, ticket: BreakerTicket | None = None, *, span: Any = None) -> None:
        """Record a proxy-fail-open failure and open the breaker at threshold."""
        moved: tuple[str, str] | None = None
        with self._lock:
            if ticket is not None and ticket.epoch != self._epoch:
                return
            if self._state == "half_open" or (ticket is not None and ticket.is_probe):
                self._opened_at, self._probe_in_flight = self._clock(), False
                self._consecutive_failures, moved = self.failure_threshold, self._move("open")
            elif self._state == "closed":
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.failure_threshold:
                    self._opened_at, moved = self._clock(), self._move("open")
            else:
                self._opened_at = self._clock()
        _emit_breaker_event(span, moved)

    def reset(self) -> None:
        """Reset the breaker back to ``closed``."""
        with self._lock:
            self._consecutive_failures, self._opened_at, self._probe_in_flight = 0, None, False
            self._move("closed")


def get_circuit_breaker(proxy_base_url: str, *, failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
                        cooldown_s: float = DEFAULT_COOLDOWN_S, clock: Callable[[], float] | None = None) -> CircuitBreaker:
    """Return the process-wide :class:`CircuitBreaker` for ``proxy_base_url``'s origin."""
    origin = normalize_proxy_origin(proxy_base_url)
    with _REGISTRY_LOCK:
        return _BREAKERS[origin] if origin in _BREAKERS else _BREAKERS.setdefault(origin, CircuitBreaker(failure_threshold, cooldown_s, clock=clock))


def reset_circuit_breakers() -> None:
    """Clear the process-wide circuit breaker registry (primarily for tests)."""
    with _REGISTRY_LOCK:
        _BREAKERS.clear()


class _ProxyFallback(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _resolve_proxy_config(proxy_base_url: str | None, env: Mapping[str, str] | None) -> tuple[str | None, bool]:
    src = os.environ if env is None else env
    local_off = (raw_r := src.get(ENV_ROUTING)) is not None and raw_r.strip().lower() in _FALSY
    resolved = (src.get(ENV_PROXY_URL, "") if proxy_base_url is None else proxy_base_url).strip() or None
    return resolved, local_off


def _snapshot_proxy_config(proxy_base_url: str | None, env: Mapping[str, str] | None) -> tuple[str | None, bool, dict[str, str]]:
    resolved, local_off = _resolve_proxy_config(proxy_base_url, env)
    return resolved, local_off, ({ENV_ROUTING: "off"} if local_off else {})


def _require_direct_base_url(direct_base_url: str | None, *, include_client: bool = False) -> str:
    subject = "direct_base_url or client.base_url" if include_client else "direct_base_url"
    if direct_base_url is not None and not isinstance(direct_base_url, str):
        raise ValueError(f"{subject} must be an absolute HTTP(S) URL string.")
    cleaned = direct_base_url.strip() if direct_base_url else ""
    if not cleaned:
        raise ValueError(f"{subject} is required when a proxy is set, so requests to unrelated hosts are not sent to the proxy.")
    scheme, _, _ = normalize_proxy_origin(cleaned)
    if scheme not in ("http", "https"):
        raise ValueError(f"Expected an absolute HTTP(S) URL, got {cleaned!r}.")
    return cleaned


class _FailOpenCore:
    """Shared routing state, breaker coordination, URL/header logic, and OTel emission."""

    def __init__(
        self, *, proxy_base_url: str | None = None, direct_base_url: str | None = None,
        connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S, header_timeout_s: float | None = None,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD, cooldown_s: float = DEFAULT_COOLDOWN_S,
        breaker: CircuitBreaker | None = None, proxy_headers: Mapping[str, str] | None = None,
        on_route: Callable[[RouteEvent], None] | None = None, env: Mapping[str, str] | None = None,
        span: Any = None, clock: Callable[[], float] | None = None, http_module: Any = None,
    ) -> None:
        if isinstance(connect_timeout_s, bool) or connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be > 0.")
        if header_timeout_s is not None and (isinstance(header_timeout_s, bool) or header_timeout_s <= 0):
            raise ValueError("header_timeout_s must be > 0 when provided.")
        self._http = http_module
        self.proxy_base_url, self.local_off = _resolve_proxy_config(proxy_base_url, env)
        self.direct_base_url = direct_base_url.strip() if isinstance(direct_base_url, str) and direct_base_url.strip() else None
        self.connect_timeout_s, self.header_timeout_s = float(connect_timeout_s), (float(header_timeout_s) if header_timeout_s is not None else None)
        self.proxy_headers, self.on_route, self.span, self.last_route = (dict(proxy_headers) if proxy_headers else {}), on_route, span, None
        self.breaker = breaker or (get_circuit_breaker(self.proxy_base_url, failure_threshold=failure_threshold, cooldown_s=cooldown_s, clock=clock)
                                   if (self.proxy_base_url is not None and not self.local_off) else None)

    def pre_attempt(self, request_url: str, *, rewrite: bool = True) -> tuple[RoutePath, str | None, str, BreakerTicket | None, str | None]:
        proxy_url, direct_url = (_resolve_urls(request_url, proxy_base_url=self.proxy_base_url, direct_base_url=self.direct_base_url)
                                 if rewrite else (self.proxy_base_url, request_url))
        if self.local_off:
            return "direct", None, direct_url, None, "local_off"
        if proxy_url is None or self.breaker is None:
            return "direct", None, direct_url, None, None
        ticket = self.breaker.acquire(span=self.span)
        return ("proxy", proxy_url, direct_url, ticket, None) if ticket.allowed else ("direct_fallback", proxy_url, direct_url, None, "circuit_open")

    def _on_ok(self, ticket: BreakerTicket | None, proxy_url: str | None, direct_url: str, status: int | None, res: Any) -> Any:
        if self.breaker is not None:
            self.breaker.record_success(ticket, span=self.span)
        self.emit("proxy", proxy_url=proxy_url, direct_url=direct_url, status_code=status, target_obj=res)
        return res

    def _on_exc(self, exc: BaseException, ticket: BreakerTicket | None) -> str:
        reason = exc.reason if isinstance(exc, _ProxyFallback) else _classify_exception(exc)
        if reason is None:
            if ticket is not None and self.breaker is not None:
                self.breaker.release(ticket)
            raise exc
        if self.breaker is not None:
            self.breaker.record_failure(ticket, span=self.span)
        return reason

    def execute(self, request_url: str, try_proxy: Callable[[str], tuple[int | None, Any]],
                run_direct: Callable[[str], _T], *, rewrite: bool = True) -> _T:
        """Run ``try_proxy`` with fail-open fallback to ``run_direct``."""
        mode, proxy_url, direct_url, ticket, reason = self.pre_attempt(request_url, rewrite=rewrite)
        if mode == "proxy":
            done = False
            try:
                status, res = try_proxy(proxy_url)  # type: ignore[arg-type]
                done = True
                return self._on_ok(ticket, proxy_url, direct_url, status, res)
            except Exception as exc:
                reason, done = self._on_exc(exc, ticket), True
            finally:
                if not done and ticket is not None and self.breaker is not None:
                    self.breaker.release(ticket)
            mode = "direct_fallback"
        event = self.emit(mode, reason, proxy_url=proxy_url, direct_url=direct_url)
        res = run_direct(direct_url)
        _attach_meta(res, event)
        return res

    async def aexecute(self, request_url: str, try_proxy: Callable[[str], Awaitable[tuple[int | None, Any]]],
                       run_direct: Callable[[str], Awaitable[_T]], *, rewrite: bool = True) -> _T:
        """Async counterpart to :meth:`execute`."""
        mode, proxy_url, direct_url, ticket, reason = self.pre_attempt(request_url, rewrite=rewrite)
        if mode == "proxy":
            done = False
            try:
                status, res = await try_proxy(proxy_url)  # type: ignore[arg-type]
                done = True
                return self._on_ok(ticket, proxy_url, direct_url, status, res)
            except Exception as exc:
                reason, done = self._on_exc(exc, ticket), True
            finally:
                if not done and ticket is not None and self.breaker is not None:
                    self.breaker.release(ticket)
            mode = "direct_fallback"
        event = self.emit(mode, reason, proxy_url=proxy_url, direct_url=direct_url)
        res = await run_direct(direct_url)
        _attach_meta(res, event)
        return res

    def build_request(self, request: Any, target_url: str, *, is_proxy: bool) -> Any:
        http_mod = self._http or _module_for_request(request)
        url = http_mod.URL(target_url)
        headers, ext = request.headers.copy(), dict(request.extensions)
        headers["host"] = url.netloc.decode("ascii")
        if is_proxy:
            headers.update(self.proxy_headers)
            t = dict(ext.get("timeout") or {})
            t["connect"] = self.connect_timeout_s if t.get("connect") is None else min(float(t["connect"]), self.connect_timeout_s)
            if self.header_timeout_s is not None:
                t["read"] = self.header_timeout_s if t.get("read") is None else min(float(t["read"]), self.header_timeout_s)
            ext["timeout"] = t
        return http_mod.Request(request.method, url, headers=headers, stream=request.stream, extensions=ext)

    def emit(self, route_path: RoutePath, fallback_reason: str | None = None, *, proxy_url: str | None = None,
             direct_url: str | None = None, status_code: int | None = None, target_obj: Any = None) -> RouteEvent:
        event = RouteEvent(route_path, fallback_reason, proxy_url, direct_url,
                           self.breaker.state if self.breaker is not None else None, status_code)
        self.last_route = event
        if (target := _writable_span(self.span)) is not None:
            target.set_attribute(ROUTE_PATH_ATTR, event.route_path)
            if event.fallback_reason is not None:
                target.set_attribute(ROUTE_FALLBACK_REASON_ATTR, event.fallback_reason)
        if target_obj is not None:
            _attach_meta(target_obj, event)
        if self.on_route is not None:
            self.on_route(event)
        return event


class _FallbackSyncStream:
    pass


class _FallbackAsyncStream:
    pass


_HTTP_MODULES = _http_modules()
_DEFAULT_HTTP = _HTTP_MODULES[0] if _HTTP_MODULES else None
_SyncTransportBase = _DEFAULT_HTTP.BaseTransport if _DEFAULT_HTTP is not None else object
_AsyncTransportBase = _DEFAULT_HTTP.AsyncBaseTransport if _DEFAULT_HTTP is not None else object
_SyncStreamBase = _DEFAULT_HTTP.SyncByteStream if _DEFAULT_HTTP is not None else _FallbackSyncStream
_AsyncStreamBase = _DEFAULT_HTTP.AsyncByteStream if _DEFAULT_HTTP is not None else _FallbackAsyncStream
_SYNC_TRANSPORT_BASES = tuple(dict.fromkeys(m.BaseTransport for m in _HTTP_MODULES)) or (_SyncTransportBase,)
_ASYNC_TRANSPORT_BASES = tuple(dict.fromkeys(m.AsyncBaseTransport for m in _HTTP_MODULES)) or (_AsyncTransportBase,)


class _PrefixedStreamMixin:
    def __init__(self, first: bytes, rest: Any, resp: Any) -> None:
        self._first: bytes | None = first
        self._rest, self._resp = rest, resp

    def __iter__(self) -> Any:
        if self._first is not None:
            chunk, self._first = self._first, None
            yield chunk
        yield from self._rest

    async def __aiter__(self) -> Any:
        if self._first is not None:
            chunk, self._first = self._first, None
            yield chunk
        async for chunk in self._rest:
            yield chunk

    def close(self) -> None:
        if callable(c := getattr(self._rest, "close", None)):
            c()
        self._resp.close()

    async def aclose(self) -> None:
        if callable(c := getattr(self._rest, "aclose", None)):
            await c()
        await self._resp.aclose()


class _PrefixedStream(_PrefixedStreamMixin, _SyncStreamBase, _AsyncStreamBase):
    pass


def _build_prefixed_stream_classes() -> dict[Any, type[_PrefixedStreamMixin]]:
    classes: dict[Any, type[_PrefixedStreamMixin]] = {_DEFAULT_HTTP: _PrefixedStream} if _DEFAULT_HTTP is not None else {}
    for mod in _HTTP_MODULES:
        if mod not in classes:
            bases = tuple(dict.fromkeys((_PrefixedStreamMixin, mod.SyncByteStream, mod.AsyncByteStream)))
            classes[mod] = type(f"_PrefixedStream_{mod.__name__}", bases, {})
    return classes


_PREFIXED_STREAM_CLASSES = _build_prefixed_stream_classes()


def _make_prefixed_stream(http_mod: Any, first: bytes, rest: Any, resp: Any) -> Any:
    cls = _PREFIXED_STREAM_CLASSES.get(http_mod)
    if cls is None:
        bases = tuple(dict.fromkeys((_PrefixedStreamMixin, http_mod.SyncByteStream, http_mod.AsyncByteStream)))
        cls = _PREFIXED_STREAM_CLASSES.setdefault(http_mod, type(f"_PrefixedStream_{http_mod.__name__}", bases, {}))
    return cls(first, rest, resp)


def _should_peek(method: str, status: int) -> bool:
    return method.upper() != "HEAD" and 200 <= status < 400 and status not in _NO_BODY_STATUSES


def _committed(resp: Any, stream: Any, http_mod: Any) -> Any:
    return http_mod.Response(resp.status_code, headers=resp.headers, stream=stream, extensions=dict(resp.extensions))


def _effective_header_timeout(request: Any, header_timeout_s: float | None) -> float | None:
    if header_timeout_s is None:
        return None
    orig_t = request.extensions.get("timeout")
    orig_read = orig_t.get("read") if isinstance(orig_t, Mapping) else None
    return header_timeout_s if orig_read is None else min(float(orig_read), header_timeout_s)


def _restore_read_timeout(proxy_req: Any, orig_request: Any) -> None:
    orig_t = orig_request.extensions.get("timeout")
    cur_t = dict(proxy_req.extensions.get("timeout") or {})
    if isinstance(orig_t, Mapping) and "read" in orig_t:
        cur_t["read"] = orig_t["read"]
    else:
        cur_t.pop("read", None)
    proxy_req.extensions["timeout"] = cur_t


@contextmanager
def _bounded_first_byte_read(resp: Any, proxy_req: Any, deadline: float | None, *, is_async: bool, http_mod: Any) -> Iterator[bool]:
    """Clamp ``network_stream.read`` to ``deadline`` only while awaiting byte 1."""
    if deadline is None or resp.extensions.get("http_version") == b"HTTP/2":
        yield False
        return
    ns = resp.extensions.get("network_stream")
    orig_read = getattr(ns, "read", None)
    if ns is None or not callable(orig_read):
        yield False
        return
    ns_dict = getattr(ns, "__dict__", None)
    had_own = isinstance(ns_dict, dict) and "read" in ns_dict
    prev_attr = ns_dict.get("read") if had_own else None
    if is_async:
        async def _bounded_read(max_bytes: int, timeout: float | None = None) -> bytes:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise http_mod.ReadTimeout("Timed out waiting for first response byte", request=proxy_req)
            eff = rem if timeout is None else min(timeout, rem)
            return await orig_read(max_bytes, timeout=eff)
    else:
        def _bounded_read(max_bytes: int, timeout: float | None = None) -> bytes:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise http_mod.ReadTimeout("Timed out waiting for first response byte", request=proxy_req)
            eff = rem if timeout is None else min(timeout, rem)
            return orig_read(max_bytes, timeout=eff)
    try:
        ns.read = _bounded_read
    except (AttributeError, TypeError):
        yield False
        return
    try:
        yield True
    finally:
        if had_own:
            ns.read = prev_attr
        else:
            delattr(ns, "read")


async def _anext_nonempty_with_deadline(aiter: Any, deadline: float, request: Any, *, http_mod: Any) -> bytes | None:
    try:
        import anyio
    except ImportError:
        anyio = None
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise http_mod.ReadTimeout("Timed out waiting for first response byte", request=request)
        try:
            if anyio is not None:
                with anyio.fail_after(rem):
                    chunk = await aiter.__anext__()
            else:
                chunk = await asyncio.wait_for(aiter.__anext__(), timeout=rem)
        except StopAsyncIteration:
            return None
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise http_mod.ReadTimeout("Timed out waiting for first response byte", request=request) from exc
        if chunk:
            return chunk


def _module_for_transport(transport: Any) -> Any:
    if transport is None:
        return None
    if isinstance(transport, _BaseFailOpenTransport):
        return transport._http
    matched = [m for m in _http_modules() if isinstance(transport, (m.BaseTransport, m.AsyncBaseTransport))]
    return matched[0] if len(matched) == 1 else None


def _resolve_http_module(http_module: Any, *transports: Any, owner: str) -> Any:
    mods = _http_modules()
    if http_module is not None:
        if not any(http_module is m for m in mods):
            raise ValueError(f"http_module must be an installed httpx or httpx2 module, got {http_module!r}.")
        for tr in transports:
            tr_mod = _module_for_transport(tr)
            if tr_mod is not None and tr_mod is not http_module:
                raise TypeError(f"Cannot use a {tr_mod.__name__} transport with {owner} configured for {http_module.__name__}.")
        return http_module
    detected = tuple(dict.fromkeys(m for tr in transports if (m := _module_for_transport(tr)) is not None))
    if len(detected) > 1:
        raise TypeError(f"Cannot mix httpx and httpx2 transports in {owner}.")
    if detected:
        return detected[0]
    if mods:
        return mods[0]
    raise ImportError(f"httpx or httpx2 is required to use {owner}.")


class _BaseFailOpenTransport:
    def __init__(self, *, proxy_transport: Any = None, direct_transport: Any = None, transport: Any = None,
                 http_module: Any = None, **core_kwargs: Any) -> None:
        self._http = _resolve_http_module(http_module, proxy_transport, direct_transport, transport, owner=type(self).__name__)
        resolved_proxy, local_off, snap_env = _snapshot_proxy_config(core_kwargs.get("proxy_base_url"), core_kwargs.get("env"))
        snapped = {**core_kwargs, "proxy_base_url": resolved_proxy, "env": snap_env}
        if resolved_proxy is not None and not local_off:
            snapped["direct_base_url"] = _require_direct_base_url(core_kwargs.get("direct_base_url"))
        self.core = _FailOpenCore(**snapped, http_module=self._http)
        cls = self._http.AsyncHTTPTransport if isinstance(self, AsyncFailOpenTransport) else self._http.HTTPTransport
        self.proxy_transport, self.direct_transport = proxy_transport or transport or cls(), direct_transport or transport or cls()
        self._close_proxy, self._close_direct = True, True


class FailOpenTransport(_BaseFailOpenTransport, *_SYNC_TRANSPORT_BASES):
    """Synchronous ``httpx``/``httpx2`` transport failing open from proxy to direct before byte 1."""

    def handle_request(self, request: Any) -> Any:
        http_mod = self._http
        def try_proxy(proxy_url: str) -> tuple[int, Any]:
            if not isinstance(request.stream, http_mod.ByteStream):
                request.read()
            proxy_req = self.core.build_request(request, proxy_url, is_proxy=True)
            eff_header_timeout = _effective_header_timeout(request, self.core.header_timeout_s)
            deadline = (time.monotonic() + eff_header_timeout) if eff_header_timeout is not None else None
            resp = self.proxy_transport.handle_request(proxy_req)
            is_h2 = resp.extensions.get("http_version") == b"HTTP/2"
            if eff_header_timeout is not None and not is_h2:
                _restore_read_timeout(proxy_req, request)
            try:
                if (reason := _classify_error_response(resp.status_code, resp.headers)) is not None:
                    raise _ProxyFallback(reason)
                if _should_peek(request.method, resp.status_code):
                    with _bounded_first_byte_read(resp, proxy_req, deadline, is_async=False, http_mod=http_mod):
                        it = iter(resp.stream)
                        for chunk in it:
                            if chunk:
                                return resp.status_code, _committed(resp, _make_prefixed_stream(http_mod, chunk, it, resp), http_mod)
                    resp.close()
                    return resp.status_code, _committed(resp, http_mod.ByteStream(b""), http_mod)
                return resp.status_code, resp
            except Exception:
                resp.close()
                raise
            finally:
                if eff_header_timeout is not None and is_h2:
                    _restore_read_timeout(proxy_req, request)
        return self.core.execute(str(request.url), try_proxy, lambda u: self.direct_transport.handle_request(self.core.build_request(request, u, is_proxy=False)))

    def close(self) -> None:
        if self._close_proxy:
            self.proxy_transport.close()
        if self._close_direct and self.direct_transport is not self.proxy_transport:
            self.direct_transport.close()


class AsyncFailOpenTransport(_BaseFailOpenTransport, *_ASYNC_TRANSPORT_BASES):
    """Asynchronous ``httpx``/``httpx2`` transport failing open from proxy to direct before byte 1."""

    async def handle_async_request(self, request: Any) -> Any:
        http_mod = self._http
        async def try_proxy(proxy_url: str) -> tuple[int, Any]:
            if not isinstance(request.stream, http_mod.ByteStream):
                await request.aread()
            proxy_req = self.core.build_request(request, proxy_url, is_proxy=True)
            eff_header_timeout = _effective_header_timeout(request, self.core.header_timeout_s)
            deadline = (time.monotonic() + eff_header_timeout) if eff_header_timeout is not None else None
            resp = await self.proxy_transport.handle_async_request(proxy_req)
            is_h2 = resp.extensions.get("http_version") == b"HTTP/2"
            if eff_header_timeout is not None and not is_h2:
                _restore_read_timeout(proxy_req, request)
            try:
                if (reason := _classify_error_response(resp.status_code, resp.headers)) is not None:
                    raise _ProxyFallback(reason)
                if _should_peek(request.method, resp.status_code):
                    with _bounded_first_byte_read(resp, proxy_req, deadline, is_async=True, http_mod=http_mod) as bounded_ns:
                        aiter = resp.stream.__aiter__()
                        if deadline is not None and not is_h2 and not bounded_ns and not isinstance(resp.stream, http_mod.ByteStream):
                            chunk = await _anext_nonempty_with_deadline(aiter, deadline, proxy_req, http_mod=http_mod)
                            if chunk is not None:
                                return resp.status_code, _committed(resp, _make_prefixed_stream(http_mod, chunk, aiter, resp), http_mod)
                        else:
                            async for chunk in aiter:
                                if chunk:
                                    return resp.status_code, _committed(resp, _make_prefixed_stream(http_mod, chunk, aiter, resp), http_mod)
                    await resp.aclose()
                    return resp.status_code, _committed(resp, http_mod.ByteStream(b""), http_mod)
                return resp.status_code, resp
            except Exception:
                await resp.aclose()
                raise
            finally:
                if eff_header_timeout is not None and is_h2:
                    _restore_read_timeout(proxy_req, request)
        return await self.core.aexecute(str(request.url), try_proxy, lambda u: self.direct_transport.handle_async_request(self.core.build_request(request, u, is_proxy=False)))

    async def aclose(self) -> None:
        if self._close_proxy:
            await self.proxy_transport.aclose()
        if self._close_direct and self.direct_transport is not self.proxy_transport:
            await self.direct_transport.aclose()


def _check_result(res: Any) -> tuple[int | None, Any]:
    status = getattr(res, "status_code", getattr(res, "status", None))
    if isinstance(status, int) and (reason := _classify_error_response(status, getattr(res, "headers", None))) is not None:
        raise _ProxyFallback(reason)
    return status if isinstance(status, int) else None, res


def call_with_fail_open(call: Callable[[str], _T], *, direct_base_url: str, **core_kwargs: Any) -> _T:
    """Invoke ``call(base_url)`` via proxy with fail-open fallback to ``direct_base_url``."""
    return _FailOpenCore(direct_base_url=direct_base_url, **core_kwargs).execute(direct_base_url, lambda u: _check_result(call(u)), call, rewrite=False)


async def acall_with_fail_open(call: Callable[[str], Awaitable[_T]], *, direct_base_url: str, **core_kwargs: Any) -> _T:
    """Async counterpart to :func:`call_with_fail_open`."""
    async def try_proxy(u: str) -> tuple[int | None, _T]:
        return _check_result(await call(u))
    return await _FailOpenCore(direct_base_url=direct_base_url, **core_kwargs).aexecute(direct_base_url, try_proxy, call, rewrite=False)


def _resolve_client_proxy_transport(
    client: Any, proxy_base_url: str | None, cls: type[Any], env: Mapping[str, str] | None, http_mod: Any,
) -> Any:
    raw_url, local_off = _resolve_proxy_config(proxy_base_url, env)
    if not raw_url or local_off:
        return None
    try:
        transport = client._transport_for_url(http_mod.URL(raw_url))
    except Exception:
        return None
    return transport.proxy_transport if isinstance(transport, cls) else transport


def wrap_fail_open(target: Any, proxy_base_url: str | None = None, direct_base_url: str | None = None, *,
                   proxy_transport: Any = None, direct_transport: Any = None, **core_kwargs: Any) -> Any:
    """One-line wrapper adding fail-open proxy routing to an ``httpx``/``httpx2``/SDK client or callable."""
    opts = {"proxy_base_url": proxy_base_url, **core_kwargs}
    if (matched := _match_client(target)) is not None:
        http_mod, is_async = matched
        cls = AsyncFailOpenTransport if is_async else FailOpenTransport
        explicit_http = opts.pop("http_module", None)
        if explicit_http is not None and explicit_http is not http_mod:
            raise TypeError(f"Cannot wrap a {http_mod.__name__} client with http_module={explicit_http!r}.")
        mounts = getattr(target, "_mounts", None)
        _resolve_http_module(
            http_mod, proxy_transport, direct_transport, target._transport,
            *(mounts.values() if isinstance(mounts, dict) else ()), owner=cls.__name__,
        )
        base = direct_base_url if direct_base_url is not None else (str(target.base_url) or None)
        resolved_proxy, local_off, snap_env = _snapshot_proxy_config(proxy_base_url, core_kwargs.get("env"))
        if resolved_proxy is not None and not local_off:
            base = _require_direct_base_url(base, include_client=True)
        wrap_opts = {**opts, "proxy_base_url": resolved_proxy, "env": snap_env, "http_module": http_mod}
        resolved_proxy_tr = proxy_transport or _resolve_client_proxy_transport(target, resolved_proxy, cls, snap_env, http_mod)
        owned: set[int] = set()

        def _register_existing(tr: Any) -> None:
            owned.add(id(tr.proxy_transport))
            owned.add(id(tr.direct_transport))

        def _wrap_transport(existing: Any) -> Any:
            p_tr = resolved_proxy_tr or existing
            d_tr = direct_transport or existing
            close_p = id(p_tr) not in owned
            owned.add(id(p_tr))
            close_d = id(d_tr) not in owned
            owned.add(id(d_tr))
            wrapped = cls(direct_base_url=base, proxy_transport=p_tr, direct_transport=d_tr, **wrap_opts)
            wrapped._close_proxy, wrapped._close_direct = close_p, close_d
            return wrapped

        if isinstance(target._transport, cls):
            _register_existing(target._transport)
        if isinstance(mounts, dict):
            for mounted in mounts.values():
                if isinstance(mounted, cls):
                    _register_existing(mounted)

        if not isinstance(target._transport, cls):
            target._transport = _wrap_transport(target._transport)

        if isinstance(mounts, dict):
            for pattern, mounted in list(mounts.items()):
                if mounted is not None and not isinstance(mounted, cls):
                    mounts[pattern] = _wrap_transport(mounted)
        return target
    if (inner := getattr(target, "_client", None)) is not None and _match_client(inner) is not None:
        base = direct_base_url if direct_base_url is not None else (str(getattr(target, "base_url", "") or inner.base_url or "") or None)
        wrap_fail_open(inner, direct_base_url=base, proxy_transport=proxy_transport, direct_transport=direct_transport, **opts)
        return target
    if callable(target):
        if not direct_base_url:
            raise ValueError("direct_base_url is required when wrapping a callable.")
        if inspect.iscoroutinefunction(target):
            async def _awrap(*args: Any, **kwargs: Any) -> Any:
                return await acall_with_fail_open(lambda url: target(url, *args, **kwargs), direct_base_url=direct_base_url, **opts)
            return _awrap
        def _wrap(*args: Any, **kwargs: Any) -> Any:
            return call_with_fail_open(lambda url: target(url, *args, **kwargs), direct_base_url=direct_base_url, **opts)
        return _wrap
    raise TypeError(f"wrap_fail_open cannot wrap object of type {type(target).__name__}.")
