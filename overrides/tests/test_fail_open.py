"""Tests for humax_overrides.fail_open: fail-open proxy wrapper, breaker, and OTel telemetry."""
from __future__ import annotations

import asyncio
import builtins
import socket
import threading
import time
from types import SimpleNamespace

import pytest

httpx = pytest.importorskip("httpx")

from humax_overrides import (  # noqa: E402
    DEFAULT_CONNECT_TIMEOUT_S,
    ENV_PROXY_URL,
    ENV_ROUTING,
    ROUTE_FALLBACK_REASON_ATTR,
    ROUTE_PATH_ATTR,
    AsyncFailOpenTransport,
    CircuitBreaker,
    FailOpenTransport,
    acall_with_fail_open,
    call_with_fail_open,
    get_circuit_breaker,
    get_route_metadata,
    normalize_proxy_origin,
    reset_circuit_breakers,
    wrap_fail_open,
)

PROXY_URL = "http://proxy.local:4000/v1"
DIRECT_URL = "https://provider.example/v1"


@pytest.fixture(autouse=True)
def _clean_breakers():
    reset_circuit_breakers()
    yield
    reset_circuit_breakers()


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class RecordingSpan:
    def __init__(self, recording: bool = True) -> None:
        self.attributes: dict[str, object] = {}
        self.events: list[tuple[str, dict[str, object]]] = []
        self._recording = recording

    def is_recording(self) -> bool:
        return self._recording

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, object] | None = None) -> None:
        self.events.append((name, dict(attributes or {})))


def _make_client(proxy_handler, direct_handler, **kwargs) -> httpx.Client:
    transport = FailOpenTransport(
        proxy_base_url=PROXY_URL,
        direct_base_url=DIRECT_URL,
        proxy_transport=httpx.MockTransport(proxy_handler),
        direct_transport=httpx.MockTransport(direct_handler),
        **kwargs,
    )
    return httpx.Client(base_url=DIRECT_URL, transport=transport)


def _make_async_client(proxy_handler, direct_handler, **kwargs) -> httpx.AsyncClient:
    transport = AsyncFailOpenTransport(
        proxy_base_url=PROXY_URL,
        direct_base_url=DIRECT_URL,
        proxy_transport=httpx.MockTransport(proxy_handler),
        direct_transport=httpx.MockTransport(direct_handler),
        **kwargs,
    )
    return httpx.AsyncClient(base_url=DIRECT_URL, transport=transport)


# ── Healthy proxy & URL rewriting ─────────────────────────────────────────


def test_healthy_proxy_serves_request_and_never_calls_direct():
    proxy_reqs: list[httpx.Request] = []
    header_timeouts: list[dict[str, object]] = []
    direct_calls = 0
    span = RecordingSpan()
    events = []

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        proxy_reqs.append(request)
        header_timeouts.append(dict(request.extensions["timeout"]))
        return httpx.Response(200, json={"via": "proxy"})

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"via": "direct"})

    client = _make_client(
        proxy_handler,
        direct_handler,
        proxy_headers={"X-Proxy-Auth": "tok"},
        header_timeout_s=4.0,
        span=span,
        on_route=events.append,
    )
    resp = client.post("/chat/completions?stream=false", json={"model": "m1"})

    assert resp.status_code == 200
    assert resp.json() == {"via": "proxy"}
    assert direct_calls == 0
    assert len(proxy_reqs) == 1
    assert str(proxy_reqs[0].url) == f"{PROXY_URL}/chat/completions?stream=false"
    assert proxy_reqs[0].headers["host"] == "proxy.local:4000"
    assert proxy_reqs[0].headers["x-proxy-auth"] == "tok"
    assert header_timeouts[0]["connect"] == DEFAULT_CONNECT_TIMEOUT_S
    assert header_timeouts[0]["read"] == 4.0
    assert proxy_reqs[0].extensions["timeout"]["read"] == 5.0
    assert span.attributes == {ROUTE_PATH_ATTR: "proxy"}
    assert events[0].route_path == "proxy" and events[0].fallback_reason is None
    assert get_route_metadata(resp) == events[0]


# ── Connect errors, connect timeouts, header timeouts ─────────────────────


def test_connect_error_and_stopped_local_port_fall_back_to_direct():
    direct_reqs: list[httpx.Request] = []
    span = RecordingSpan()

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    def direct_handler(request: httpx.Request) -> httpx.Response:
        direct_reqs.append(request)
        return httpx.Response(200, json={"via": "direct"})

    client = _make_client(proxy_handler, direct_handler, proxy_headers={"X-Proxy-Only": "secret"}, span=span)
    resp = client.post("/chat/completions", json={"ok": True})

    assert resp.status_code == 200 and resp.json() == {"via": "direct"}
    assert len(direct_reqs) == 1
    assert str(direct_reqs[0].url) == f"{DIRECT_URL}/chat/completions"
    assert "x-proxy-only" not in direct_reqs[0].headers
    assert span.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: "connect_error",
    }
    meta = get_route_metadata(resp)
    assert meta is not None and meta.route_path == "direct_fallback" and meta.fallback_reason == "connect_error"


def test_real_stopped_local_proxy_falls_back_within_connect_timeout():
    # Find an unbound localhost port that immediately refuses TCP connections.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]

    direct_calls = 0
    span = RecordingSpan()

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"ok": True})

    transport = FailOpenTransport(
        proxy_base_url=f"http://127.0.0.1:{closed_port}/v1",
        direct_base_url=DIRECT_URL,
        direct_transport=httpx.MockTransport(direct_handler),
        connect_timeout_s=0.5,
        span=span,
    )
    with httpx.Client(base_url=DIRECT_URL, transport=transport) as client:
        resp = client.post("/chat/completions", json={"hi": 1})

    assert resp.status_code == 200 and direct_calls == 1
    assert span.attributes[ROUTE_PATH_ATTR] == "direct_fallback"
    assert span.attributes[ROUTE_FALLBACK_REASON_ATTR] == "connect_error"


def test_slow_connect_timeout_falls_back_to_direct():
    seen_connect_timeouts: list[float] = []
    direct_calls = 0
    span = RecordingSpan()

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        seen_connect_timeouts.append(request.extensions["timeout"]["connect"])
        raise httpx.ConnectTimeout("timed out after 0.5s", request=request)

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"ok": "direct"})

    client = _make_client(proxy_handler, direct_handler, span=span)
    resp = client.post("/chat/completions", json={"q": "hi"})

    assert resp.json() == {"ok": "direct"}
    assert direct_calls == 1
    assert seen_connect_timeouts == [0.5]
    assert span.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: "connect_timeout",
    }


def test_header_timeout_before_headers_and_before_first_byte_fall_back():
    direct_calls = 0
    span = RecordingSpan()

    class TimeoutBeforeFirstByteStream(httpx.SyncByteStream):
        def __init__(self, req: httpx.Request) -> None:
            self._req = req

        def __iter__(self):
            raise httpx.ReadTimeout("no first byte", request=self._req)
            yield b""  # pragma: no cover

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"via": "direct"})

    # 1) ReadTimeout before headers
    c1 = _make_client(
        lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("header timeout", request=req)),
        direct_handler,
        header_timeout_s=0.25,
        span=span,
    )
    r1 = c1.post("/chat/completions", json={"a": 1})
    assert r1.json() == {"via": "direct"} and direct_calls == 1
    assert span.attributes[ROUTE_FALLBACK_REASON_ATTR] == "header_timeout"

    # 2) Headers arrive (200 OK), then ReadTimeout before first byte
    span2 = RecordingSpan()
    c2 = _make_client(
        lambda req: httpx.Response(200, stream=TimeoutBeforeFirstByteStream(req)),
        direct_handler,
        span=span2,
    )
    r2 = c2.post("/chat/completions", json={"a": 2})
    assert r2.json() == {"via": "direct"} and direct_calls == 2
    assert span2.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: "header_timeout",
    }


def test_real_socket_slow_headers_triggers_header_timeout_fallback():
    ready = threading.Event()
    release = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def accept_and_stall() -> None:
        srv.settimeout(2.0)
        ready.set()
        conn, _ = srv.accept()
        try:
            conn.recv(1024)
            release.wait(timeout=2.0)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=accept_and_stall, daemon=True)
    t.start()
    ready.wait(timeout=1.0)

    span = RecordingSpan()
    transport = FailOpenTransport(
        proxy_base_url=f"http://127.0.0.1:{port}/v1",
        direct_base_url=DIRECT_URL,
        direct_transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"via": "direct"})),
        connect_timeout_s=0.5,
        header_timeout_s=0.1,
        span=span,
    )
    try:
        with httpx.Client(base_url=DIRECT_URL, transport=transport) as client:
            resp = client.post("/chat/completions", json={"q": "hi"})
        assert resp.json() == {"via": "direct"}
        assert span.attributes == {
            ROUTE_PATH_ATTR: "direct_fallback",
            ROUTE_FALLBACK_REASON_ATTR: "header_timeout",
        }
    finally:
        release.set()
        t.join(timeout=1.0)


# ── HTTP status fallback vs non-fallback boundaries ───────────────────────


@pytest.mark.parametrize(
    "status,headers,expected_reason",
    [
        (502, {}, "http_502"),
        (503, {}, "http_503"),
        (504, {}, "http_504"),
        (500, {"X-Humax-Proxy-Error": "true"}, "proxy_5xx"),
        (500, {"X-AQ-Proxy-Error": "gateway_overloaded"}, "proxy_5xx"),
        (505, {"X-Humax-Proxy-Origin": "proxy"}, "proxy_5xx"),
    ],
)
def test_gateway_statuses_and_proxy_marked_5xx_fall_back_cleanly(status, headers, expected_reason):
    direct_calls = 0
    span = RecordingSpan()

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=headers, json={"error": "proxy"})

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"via": "direct"})

    client = _make_client(proxy_handler, direct_handler, span=span)
    resp = client.post("/messages", json={"hi": 1})

    assert resp.status_code == 200 and resp.json() == {"via": "direct"}
    assert direct_calls == 1
    assert span.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: expected_reason,
    }


@pytest.mark.parametrize(
    "status,headers",
    [
        (400, {}),
        (401, {}),
        (403, {}),
        (422, {}),
        (429, {}),
        (500, {}),
        (501, {}),
        (529, {}),
        (500, {"X-Humax-Proxy-Error": "false"}),
        (500, {"X-Humax-Proxy-Origin": "upstream"}),
    ],
)
def test_4xx_and_unmarked_upstream_5xx_never_fall_back_or_trip_breaker(status, headers):
    direct_calls = 0
    breaker = CircuitBreaker(failure_threshold=2, cooldown_s=30.0)
    span = RecordingSpan()

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=headers, json={"error": "upstream", "status": status})

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"via": "direct"})

    client = _make_client(proxy_handler, direct_handler, breaker=breaker, span=span)
    for _ in range(4):
        resp = client.post("/messages", json={"hi": 1})
        assert resp.status_code == status
        assert resp.json()["status"] == status

    assert direct_calls == 0
    assert breaker.state == "closed" and breaker.consecutive_failures == 0
    assert span.attributes == {ROUTE_PATH_ATTR: "proxy"}


# ── Mid-stream boundary: NEVER fall back after first byte ─────────────────


def test_mid_stream_error_after_first_byte_raises_with_zero_fallback():
    direct_calls = 0
    span = RecordingSpan()

    class MidStreamFailStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b""
            yield b'data: {"delta":"hello"}\n\n'
            raise httpx.ReadError("socket reset mid-stream")

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=MidStreamFailStream(), headers={"content-type": "text/event-stream"})

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, content=b"should never run")

    client = _make_client(proxy_handler, direct_handler, span=span)

    # Streaming consumer sees first byte, then fails cleanly with ZERO direct fallback.
    received: list[bytes] = []
    with pytest.raises(httpx.ReadError, match="socket reset mid-stream"):
        with client.stream("POST", "/messages", json={"stream": True}) as resp:
            for chunk in resp.iter_bytes():
                received.append(chunk)

    assert received == [b'data: {"delta":"hello"}\n\n']
    assert direct_calls == 0
    assert span.attributes == {ROUTE_PATH_ATTR: "proxy"}

    # Non-streaming consumer also gets the exception cleanly with ZERO fallback.
    with pytest.raises(httpx.ReadError):
        client.post("/messages", json={"stream": True})
    assert direct_calls == 0


def test_async_transport_healthy_fallback_and_mid_stream_boundary():
    async def run() -> None:
        direct_calls = 0
        mode = "fail_503"

        class AsyncMidStreamFail(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: chunk1\n\n"
                raise httpx.ReadTimeout("mid-stream async timeout")

        def proxy_handler(request: httpx.Request) -> httpx.Response:
            if mode == "fail_503":
                return httpx.Response(503, json={"err": "unavailable"})
            if mode == "ok":
                return httpx.Response(200, json={"via": "async-proxy"})
            return httpx.Response(200, stream=AsyncMidStreamFail())

        def direct_handler(request: httpx.Request) -> httpx.Response:
            nonlocal direct_calls
            direct_calls += 1
            return httpx.Response(200, json={"via": "async-direct"})

        span = RecordingSpan()
        async with _make_async_client(proxy_handler, direct_handler, span=span) as client:
            r1 = await client.post("/messages", json={"q": 1})
            assert r1.json() == {"via": "async-direct"} and direct_calls == 1
            assert span.attributes[ROUTE_FALLBACK_REASON_ATTR] == "http_503"

            mode = "ok"
            r2 = await client.post("/messages", json={"q": 2})
            assert r2.json() == {"via": "async-proxy"} and direct_calls == 1

            mode = "mid_stream_fail"
            chunks: list[bytes] = []
            with pytest.raises(httpx.ReadTimeout, match="mid-stream async timeout"):
                async with client.stream("POST", "/messages", json={"stream": True}) as resp:
                    async for chunk in resp.aiter_bytes():
                        chunks.append(chunk)
            assert chunks == [b"data: chunk1\n\n"]
            assert direct_calls == 1

    asyncio.run(run())


# ── Per-process circuit breaker & origin registry ─────────────────────────


def test_normalize_proxy_origin_and_process_wide_registry():
    o1 = normalize_proxy_origin("HTTP://Proxy.Example:4000/v1")
    o2 = normalize_proxy_origin("http://proxy.example:4000/anthropic")
    assert o1 == o2 == ("http", "proxy.example", 4000)
    assert normalize_proxy_origin("https://proxy.example") == ("https", "proxy.example", 443)

    b1 = get_circuit_breaker("http://proxy.example:4000/v1", failure_threshold=2, cooldown_s=10.0)
    b2 = get_circuit_breaker("HTTP://PROXY.EXAMPLE:4000/other")
    assert b1 is b2


def test_per_process_circuit_breaker_opens_bypasses_and_recovers_after_cooldown():
    clock = FakeClock(1000.0)
    proxy_calls = 0
    direct_calls = 0
    proxy_healthy = False

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal proxy_calls
        proxy_calls += 1
        if not proxy_healthy:
            return httpx.Response(503, json={"err": "down"})
        return httpx.Response(200, json={"via": "proxy"})

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"via": "direct"})

    # Two independent clients in the same process sharing the normalized origin breaker.
    s1, s2 = RecordingSpan(), RecordingSpan()
    c1 = _make_client(proxy_handler, direct_handler, failure_threshold=3, cooldown_s=30.0, clock=clock, span=s1)
    c2 = _make_client(proxy_handler, direct_handler, failure_threshold=3, cooldown_s=30.0, clock=clock, span=s2)
    assert c1._transport.core.breaker is c2._transport.core.breaker
    breaker = c1._transport.core.breaker

    # 3 consecutive failures across caller 1 & caller 2 trip the breaker.
    assert c1.post("/messages", json={}).json() == {"via": "direct"}
    assert breaker.state == "closed"
    assert c2.post("/messages", json={}).json() == {"via": "direct"}
    assert breaker.state == "closed"
    assert c1.post("/messages", json={}).json() == {"via": "direct"}
    assert breaker.state == "open"
    assert proxy_calls == 3 and direct_calls == 3

    # Subsequent calls bypass proxy immediately with circuit_open.
    s3 = RecordingSpan()
    c3 = _make_client(proxy_handler, direct_handler, span=s3)
    assert c3.post("/messages", json={}).json() == {"via": "direct"}
    assert proxy_calls == 3 and direct_calls == 4
    assert s3.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: "circuit_open",
    }

    # Half-open probe fails -> re-opens immediately.
    clock.advance(30.0)
    assert breaker.state == "half_open"
    assert c2.post("/messages", json={}).json() == {"via": "direct"}
    assert proxy_calls == 4 and direct_calls == 5
    assert breaker.state == "open"

    # Still open during new cooldown -> bypasses immediately.
    clock.advance(10.0)
    assert c1.post("/messages", json={}).json() == {"via": "direct"}
    assert proxy_calls == 4 and direct_calls == 6

    # Cooldown elapses and proxy is healthy -> single half-open probe succeeds and closes breaker.
    s1.attributes.clear()
    clock.advance(20.0)
    proxy_healthy = True
    assert c1.post("/messages", json={}).json() == {"via": "proxy"}
    assert breaker.state == "closed"
    assert proxy_calls == 5 and direct_calls == 6
    assert s1.attributes == {ROUTE_PATH_ATTR: "proxy"}


def test_half_open_allows_only_one_concurrent_probe():
    clock = FakeClock(50.0)
    breaker = CircuitBreaker(failure_threshold=1, cooldown_s=5.0, clock=clock)
    t1 = breaker.acquire()
    breaker.record_failure(t1)
    assert breaker.state == "open"

    clock.advance(5.0)
    probe = breaker.acquire()
    concurrent = breaker.acquire()
    assert probe.allowed and probe.is_probe
    assert not concurrent.allowed and not concurrent.is_probe

    breaker.record_success(probe)
    assert breaker.state == "closed"
    next_ticket = breaker.acquire()
    assert next_ticket.allowed and not next_ticket.is_probe


# ── wrap_fail_open, call_with_fail_open, env controls ─────────────────────


def test_wrap_fail_open_for_httpx_sdk_duck_type_and_callable():
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.host == "proxy.local":
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, json={"ok": True})

    # Duck-typed OpenAI/Anthropic SDK client wrapping an httpx.Client on ._client
    inner = httpx.Client(base_url=DIRECT_URL, transport=httpx.MockTransport(handler))
    sdk_client = SimpleNamespace(_client=inner, base_url=DIRECT_URL)
    span = RecordingSpan()
    wrapped_sdk = wrap_fail_open(sdk_client, PROXY_URL, span=span)
    assert wrapped_sdk is sdk_client

    resp = sdk_client._client.post("/messages", json={"x": 1})
    assert resp.json() == {"ok": True}
    assert seen_urls == [f"{PROXY_URL}/messages", f"{DIRECT_URL}/messages"]
    assert span.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: "http_502",
    }

    # Callable wrapper via call_with_fail_open
    calls: list[str] = []

    def generic_call(base_url: str, payload: dict) -> dict:
        calls.append(base_url)
        if "proxy2.local" in base_url:
            raise ConnectionError("proxy down")
        return {"url": base_url, "payload": payload}

    wrapped_fn = wrap_fail_open(generic_call, "http://proxy2.local:4000/v1", DIRECT_URL)
    out = wrapped_fn({"hi": 1})
    assert out == {"url": DIRECT_URL, "payload": {"hi": 1}}
    assert calls == ["http://proxy2.local:4000/v1", DIRECT_URL]

    # Async generic call_with_fail_open
    async def run_async() -> None:
        async def acall(base_url: str):
            if base_url == "http://proxy3.local:4000":
                return SimpleNamespace(status_code=504, headers={})
            return SimpleNamespace(status_code=200, headers={}, via="direct")

        s = RecordingSpan()
        res = await acall_with_fail_open(
            acall,
            proxy_base_url="http://proxy3.local:4000",
            direct_base_url=DIRECT_URL,
            span=s,
        )
        assert res.via == "direct"
        assert s.attributes == {
            ROUTE_PATH_ATTR: "direct_fallback",
            ROUTE_FALLBACK_REASON_ATTR: "http_504",
        }

    asyncio.run(run_async())


def test_disabled_or_local_off_routes_direct_cleanly():
    direct_calls = 0

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"via": "direct"})

    def fail_proxy(request: httpx.Request) -> httpx.Response:
        raise AssertionError("proxy must not be called when disabled")

    # 1) No proxy URL configured
    s1 = RecordingSpan()
    c1 = httpx.Client(
        base_url=DIRECT_URL,
        transport=FailOpenTransport(
            direct_base_url=DIRECT_URL,
            proxy_transport=httpx.MockTransport(fail_proxy),
            direct_transport=httpx.MockTransport(direct_handler),
            env={},
            span=s1,
        ),
    )
    assert c1.post("/chat/completions", json={}).json() == {"via": "direct"}
    assert s1.attributes == {ROUTE_PATH_ATTR: "direct"}

    # 2) Break-glass AQ_ROUTING=off
    s2 = RecordingSpan()
    c2 = httpx.Client(
        base_url=DIRECT_URL,
        transport=FailOpenTransport(
            direct_base_url=DIRECT_URL,
            proxy_transport=httpx.MockTransport(fail_proxy),
            direct_transport=httpx.MockTransport(direct_handler),
            env={ENV_PROXY_URL: PROXY_URL, ENV_ROUTING: "off"},
            span=s2,
        ),
    )
    assert c2.post("/chat/completions", json={}).json() == {"via": "direct"}
    assert s2.attributes == {ROUTE_PATH_ATTR: "direct", ROUTE_FALLBACK_REASON_ATTR: "local_off"}
    assert direct_calls == 2


def test_httpx_replayable_stream_body_on_fallback():
    seen_bodies: list[bytes] = []

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(request.read())
        return httpx.Response(503)

    def direct_handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(request.read())
        return httpx.Response(200, content=b"ok")

    def chunks():
        yield b'{"msg":'
        yield b'"hello"}'

    client = _make_client(proxy_handler, direct_handler)
    resp = client.post("/messages", content=chunks())
    assert resp.status_code == 200 and resp.content == b"ok"
    assert seen_bodies == [b'{"msg":"hello"}', b'{"msg":"hello"}']


# ── OpenTelemetry integration and zero-dependency safety ──────────────────


def test_otel_in_memory_exporter_records_route_path_and_fallback_reason():
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test.fail_open")

    client = _make_client(
        lambda req: httpx.Response(200, json={"via": "proxy"})
        if "healthy" in str(req.url)
        else httpx.Response(502),
        lambda req: httpx.Response(200, json={"via": "direct"}),
    )

    with trace.use_span(tracer.start_span("call.healthy"), end_on_exit=True):
        assert client.post("/healthy", json={}).json() == {"via": "proxy"}

    with trace.use_span(tracer.start_span("call.fallback"), end_on_exit=True):
        assert client.post("/broken", json={}).json() == {"via": "direct"}

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert spans[0].attributes[ROUTE_PATH_ATTR] == "proxy"
    assert ROUTE_FALLBACK_REASON_ATTR not in spans[0].attributes
    assert spans[1].attributes[ROUTE_PATH_ATTR] == "direct_fallback"
    assert spans[1].attributes[ROUTE_FALLBACK_REASON_ATTR] == "http_502"


def test_works_gracefully_when_opentelemetry_is_unavailable(monkeypatch):
    real_import = builtins.__import__

    def block_otel(name, *args, **kwargs):
        if name == "opentelemetry" or name.startswith("opentelemetry."):
            raise ImportError("no opentelemetry")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_otel)

    class FakeResp:
        def __init__(self, status_code: int, url: str = "") -> None:
            self.status_code = status_code
            self.headers: dict[str, str] = {}
            self.url = url

    out = call_with_fail_open(
        lambda base_url: FakeResp(200, url=base_url) if base_url == DIRECT_URL else FakeResp(503),
        proxy_base_url=PROXY_URL,
        direct_base_url=DIRECT_URL,
    )
    assert out.url == DIRECT_URL
    meta = get_route_metadata(out)
    assert meta is not None and meta.route_path == "direct_fallback" and meta.fallback_reason == "http_503"


# ── Pre-byte-1 httpx transport errors & post-byte-1 boundary ─────────────


@pytest.mark.parametrize(
    "exc_cls,expected_reason",
    [
        (httpx.RemoteProtocolError, "remote_protocol_error"),
        (httpx.ReadError, "read_error"),
        (httpx.WriteError, "write_error"),
        (httpx.ProxyError, "proxy_error"),
    ],
)
def test_pre_byte_1_httpx_transport_errors_fail_open_and_trip_breaker(exc_cls, expected_reason):
    direct_calls = 0
    breaker = CircuitBreaker(failure_threshold=2, cooldown_s=30.0)
    span = RecordingSpan()

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"via": "direct"})

    # 1) Raised during handle_request (before response headers)
    c1 = _make_client(
        lambda req: (_ for _ in ()).throw(exc_cls("proxy dropped", request=req)),
        direct_handler,
        breaker=breaker,
        span=span,
    )
    r1 = c1.post("/messages", json={"a": 1})
    assert r1.json() == {"via": "direct"} and direct_calls == 1
    assert span.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: expected_reason,
    }
    assert breaker.consecutive_failures == 1 and breaker.state == "closed"

    # 2) Headers arrive (200 OK), then transport error before byte 1 -> closes response, falls back, trips breaker
    closed = False

    class FailBeforeByte1(httpx.SyncByteStream):
        def __init__(self, req: httpx.Request) -> None:
            self._req = req

        def __iter__(self):
            raise exc_cls("dropped before byte 1", request=self._req)
            yield b""  # pragma: no cover

        def close(self) -> None:
            nonlocal closed
            closed = True

    span2 = RecordingSpan()
    c2 = _make_client(
        lambda req: httpx.Response(200, stream=FailBeforeByte1(req)),
        direct_handler,
        breaker=breaker,
        span=span2,
    )
    r2 = c2.post("/messages", json={"a": 2})
    assert r2.json() == {"via": "direct"} and direct_calls == 2
    assert closed is True
    assert span2.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: expected_reason,
    }
    assert breaker.state == "open"


def test_local_protocol_error_never_falls_back_or_trips_breaker():
    direct_calls = 0
    breaker = CircuitBreaker(failure_threshold=1, cooldown_s=30.0)

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, json={"via": "direct"})

    client = _make_client(
        lambda req: (_ for _ in ()).throw(httpx.LocalProtocolError("bad caller header", request=req)),
        direct_handler,
        breaker=breaker,
    )
    with pytest.raises(httpx.LocalProtocolError, match="bad caller header"):
        client.post("/messages", json={"a": 1})
    assert direct_calls == 0
    assert breaker.state == "closed" and breaker.consecutive_failures == 0


@pytest.mark.parametrize(
    "exc_cls,expected_reason",
    [
        (httpx.RemoteProtocolError, "remote_protocol_error"),
        (httpx.ReadError, "read_error"),
        (httpx.WriteError, "write_error"),
        (httpx.ProxyError, "proxy_error"),
    ],
)
def test_async_pre_byte_1_httpx_transport_errors_fail_open(exc_cls, expected_reason):
    async def run() -> None:
        direct_calls = 0
        breaker = CircuitBreaker(failure_threshold=2, cooldown_s=30.0)

        class AsyncFailBeforeByte1(httpx.AsyncByteStream):
            def __init__(self, req: httpx.Request) -> None:
                self._req = req

            async def __aiter__(self):
                raise exc_cls("async drop before byte 1", request=self._req)
                yield b""  # pragma: no cover

        def direct_handler(request: httpx.Request) -> httpx.Response:
            nonlocal direct_calls
            direct_calls += 1
            return httpx.Response(200, json={"via": "async-direct"})

        span1 = RecordingSpan()
        async with _make_async_client(
            lambda req: (_ for _ in ()).throw(exc_cls("async pre-header drop", request=req)),
            direct_handler,
            breaker=breaker,
            span=span1,
        ) as c1:
            r1 = await c1.post("/messages", json={"a": 1})
            assert r1.json() == {"via": "async-direct"} and direct_calls == 1
            assert span1.attributes[ROUTE_FALLBACK_REASON_ATTR] == expected_reason

        span2 = RecordingSpan()
        async with _make_async_client(
            lambda req: httpx.Response(200, stream=AsyncFailBeforeByte1(req)),
            direct_handler,
            breaker=breaker,
            span=span2,
        ) as c2:
            r2 = await c2.post("/messages", json={"a": 2})
            assert r2.json() == {"via": "async-direct"} and direct_calls == 2
            assert span2.attributes[ROUTE_FALLBACK_REASON_ATTR] == expected_reason
            assert breaker.state == "open"

    asyncio.run(run())


@pytest.mark.parametrize("exc_cls", [httpx.RemoteProtocolError, httpx.ReadError])
def test_mid_stream_transport_error_after_byte_1_never_falls_back_sync_and_async(exc_cls):
    direct_calls = 0
    breaker = CircuitBreaker(failure_threshold=1, cooldown_s=30.0)
    span = RecordingSpan()

    class SyncMidFail(httpx.SyncByteStream):
        def __iter__(self):
            yield b"data: first\n\n"
            raise exc_cls("broken after byte 1")

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, content=b"forbidden fallback")

    client = _make_client(
        lambda req: httpx.Response(200, stream=SyncMidFail()),
        direct_handler,
        breaker=breaker,
        span=span,
    )
    chunks: list[bytes] = []
    with pytest.raises(exc_cls, match="broken after byte 1"):
        with client.stream("POST", "/messages", json={"stream": True}) as resp:
            for chunk in resp.iter_bytes():
                chunks.append(chunk)
    assert chunks == [b"data: first\n\n"]
    assert direct_calls == 0
    assert breaker.state == "closed" and breaker.consecutive_failures == 0
    assert span.attributes == {ROUTE_PATH_ATTR: "proxy"}

    async def run_async() -> None:
        class AsyncMidFail(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: async-first\n\n"
                raise exc_cls("async broken after byte 1")

        aspan = RecordingSpan()
        async with _make_async_client(
            lambda req: httpx.Response(200, stream=AsyncMidFail()),
            direct_handler,
            breaker=breaker,
            span=aspan,
        ) as aclient:
            achunks: list[bytes] = []
            with pytest.raises(exc_cls, match="async broken after byte 1"):
                async with aclient.stream("POST", "/messages", json={"stream": True}) as resp:
                    async for chunk in resp.aiter_bytes():
                        achunks.append(chunk)
            assert achunks == [b"data: async-first\n\n"]
            assert direct_calls == 0
            assert breaker.state == "closed" and breaker.consecutive_failures == 0
            assert aspan.attributes == {ROUTE_PATH_ATTR: "proxy"}

    asyncio.run(run_async())


# ── SDK-wrapped exception chain classification ────────────────────────────


class _FakeAPIConnectionError(Exception):
    """Duck-type of openai/anthropic APIConnectionError (no status_code)."""


class _FakeAPITimeoutError(_FakeAPIConnectionError):
    """Duck-type of openai/anthropic APITimeoutError."""


class _FakeAPIStatusError(Exception):
    """Duck-type of openai/anthropic APIStatusError carrying status_code."""

    def __init__(self, status_code: int, headers: dict[str, str] | None = None) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.headers = headers or {}


@pytest.mark.parametrize(
    "inner_exc,wrapper_cls,via_context,expected_reason",
    [
        (httpx.ConnectError("refused"), _FakeAPIConnectionError, False, "connect_error"),
        (httpx.RemoteProtocolError("eof"), _FakeAPIConnectionError, False, "remote_protocol_error"),
        (httpx.ReadError("reset"), _FakeAPIConnectionError, True, "read_error"),
        (httpx.WriteError("broken pipe"), _FakeAPIConnectionError, False, "write_error"),
        (httpx.ProxyError("tunnel failed"), _FakeAPIConnectionError, False, "proxy_error"),
        (httpx.ConnectTimeout("connect timed out"), _FakeAPITimeoutError, False, "connect_timeout"),
        (httpx.ReadTimeout("header timed out"), _FakeAPITimeoutError, True, "header_timeout"),
    ],
)
def test_sdk_wrapped_transport_and_timeout_errors_fail_open(inner_exc, wrapper_cls, via_context, expected_reason):
    calls: list[str] = []
    span = RecordingSpan()

    def sdk_call(base_url: str) -> dict[str, str]:
        calls.append(base_url)
        if base_url == PROXY_URL:
            try:
                raise inner_exc
            except Exception as err:
                if via_context:
                    raise wrapper_cls("wrapped via context")
                raise wrapper_cls("wrapped via cause") from err
        return {"via": "direct"}

    out = call_with_fail_open(sdk_call, proxy_base_url=PROXY_URL, direct_base_url=DIRECT_URL, span=span)
    assert out == {"via": "direct"}
    assert calls == [PROXY_URL, DIRECT_URL]
    assert span.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: expected_reason,
    }


def test_sdk_wrapped_multi_hop_and_async_callable_fail_open():
    async def run() -> None:
        span = RecordingSpan()

        async def asdk_call(base_url: str) -> dict[str, str]:
            if base_url == PROXY_URL:
                try:
                    try:
                        raise httpx.RemoteProtocolError("proxy dropped keepalive")
                    except Exception as e1:
                        raise RuntimeError("mid wrapper") from e1
                except Exception as e2:
                    raise _FakeAPIConnectionError("top wrapper") from e2
            return {"via": "async-direct"}

        wrapped = wrap_fail_open(asdk_call, PROXY_URL, DIRECT_URL, span=span)
        assert await wrapped() == {"via": "async-direct"}
        assert span.attributes == {
            ROUTE_PATH_ATTR: "direct_fallback",
            ROUTE_FALLBACK_REASON_ATTR: "remote_protocol_error",
        }

    asyncio.run(run())


def test_sdk_wrapped_status_errors_cycles_suppressed_context_and_depth_limit():
    direct_calls = 0

    def direct_sentinel(base_url: str) -> str:
        nonlocal direct_calls
        direct_calls += 1
        return "direct"

    # 1) HTTP 4xx / unmarked 500 NEVER fall back even when __context__ is a ConnectError
    for status in (400, 401, 429, 500):
        def raise_status(base_url: str, st: int = status) -> str:
            if base_url == PROXY_URL:
                try:
                    raise httpx.ConnectError("unrelated earlier error")
                except Exception:
                    raise _FakeAPIStatusError(st)
            return direct_sentinel(base_url)

        with pytest.raises(_FakeAPIStatusError):
            call_with_fail_open(raise_status, proxy_base_url=PROXY_URL, direct_base_url=DIRECT_URL)
    assert direct_calls == 0

    # 2) Wrapped 503 DOES fall back
    def raise_503(base_url: str) -> str:
        if base_url == PROXY_URL:
            try:
                raise _FakeAPIStatusError(503)
            except Exception as err:
                raise RuntimeError("outer") from err
        return direct_sentinel(base_url)

    assert call_with_fail_open(raise_503, proxy_base_url=PROXY_URL, direct_base_url=DIRECT_URL) == "direct"
    assert direct_calls == 1

    # 3) Explicitly suppressed context (`raise ... from None`) does NOT fall back
    def raise_suppressed(base_url: str) -> str:
        if base_url == PROXY_URL:
            try:
                raise httpx.ConnectError("suppressed")
            except Exception:
                raise ValueError("caller error") from None
        return direct_sentinel(base_url)

    with pytest.raises(ValueError, match="caller error"):
        call_with_fail_open(raise_suppressed, proxy_base_url=PROXY_URL, direct_base_url=DIRECT_URL)
    assert direct_calls == 1

    # 4) Cycle in __cause__ terminates safely without hanging or falling back
    def raise_cycle(base_url: str) -> str:
        if base_url == PROXY_URL:
            e1, e2 = RuntimeError("a"), RuntimeError("b")
            e1.__cause__ = e2
            e2.__cause__ = e1
            raise e1
        return direct_sentinel(base_url)

    with pytest.raises(RuntimeError, match="a"):
        call_with_fail_open(raise_cycle, proxy_base_url=PROXY_URL, direct_base_url=DIRECT_URL)
    assert direct_calls == 1

    # 5) Chain deeper than max depth (8) stops safely without falling back
    def raise_deep(base_url: str) -> str:
        if base_url == PROXY_URL:
            err: Exception = httpx.ConnectError("too deep")
            for i in range(10):
                outer = RuntimeError(f"hop-{i}")
                outer.__cause__ = err
                err = outer
            raise err
        return direct_sentinel(base_url)

    with pytest.raises(RuntimeError, match="hop-9"):
        call_with_fail_open(raise_deep, proxy_base_url=PROXY_URL, direct_base_url=DIRECT_URL)
    assert direct_calls == 1


# ── header_timeout_s scoped strictly to pre-byte-1 window ────────────────


def _start_chunked_tcp_server(
    *,
    before_first_chunk_s: float = 0.0,
    between_chunks_s: float = 0.0,
    before_third_chunk_s: float | None = None,
    chunks: tuple[bytes, ...] = (b"data: c1\n\n", b"data: c2\n\n"),
):
    ready = threading.Event()
    stop = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _send_chunk(conn: socket.socket, payload: bytes) -> None:
        conn.sendall(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n")

    def _read_request(conn: socket.socket) -> bytes:
        buf = b""
        while b"\r\n\r\n" not in buf:
            part = conn.recv(4096)
            if not part:
                return buf
            buf += part
        head, rest = buf.split(b"\r\n\r\n", 1)
        cl = 0
        for line in head.split(b"\r\n")[1:]:
            if line.lower().startswith(b"content-length:"):
                cl = int(line.split(b":", 1)[1].strip())
        while len(rest) < cl:
            part = conn.recv(4096)
            if not part:
                break
            rest += part
        return head + b"\r\n\r\n" + rest

    def serve() -> None:
        srv.settimeout(3.0)
        ready.set()
        try:
            conn, _ = srv.accept()
        except OSError:
            srv.close()
            return
        try:
            _read_request(conn)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
            if before_first_chunk_s > 0:
                if stop.wait(before_first_chunk_s):
                    return
            _send_chunk(conn, chunks[0])
            if len(chunks) > 1:
                if between_chunks_s > 0:
                    if stop.wait(between_chunks_s):
                        return
                _send_chunk(conn, chunks[1])
            if before_third_chunk_s is not None:
                stop.wait(before_third_chunk_s)
                return
            conn.sendall(b"0\r\n\r\n")
            stop.wait(0.5)
        except OSError:
            pass
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    ready.wait(timeout=1.0)
    return port, stop, t


def test_real_socket_streaming_survives_post_byte_1_pause_longer_than_header_timeout():
    port, stop, t = _start_chunked_tcp_server(between_chunks_s=0.25)
    direct_calls = 0
    span = RecordingSpan()

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, content=b"should not fallback")

    transport = FailOpenTransport(
        proxy_base_url=f"http://127.0.0.1:{port}/v1",
        direct_base_url=DIRECT_URL,
        direct_transport=httpx.MockTransport(direct_handler),
        connect_timeout_s=0.5,
        header_timeout_s=0.08,
        span=span,
    )
    try:
        with httpx.Client(base_url=DIRECT_URL, transport=transport, timeout=httpx.Timeout(2.0)) as client:
            received: list[bytes] = []
            with client.stream("POST", "/messages", json={"stream": True}) as resp:
                for chunk in resp.iter_bytes():
                    received.append(chunk)
        assert b"".join(received) == b"data: c1\n\ndata: c2\n\n"
        assert direct_calls == 0
        assert span.attributes == {ROUTE_PATH_ATTR: "proxy"}
    finally:
        stop.set()
        t.join(timeout=1.0)


def test_real_socket_stall_after_headers_before_first_byte_triggers_header_timeout():
    port, stop, t = _start_chunked_tcp_server(before_first_chunk_s=1.0)
    span = RecordingSpan()

    transport = FailOpenTransport(
        proxy_base_url=f"http://127.0.0.1:{port}/v1",
        direct_base_url=DIRECT_URL,
        direct_transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"via": "direct"})),
        connect_timeout_s=0.5,
        header_timeout_s=0.1,
        span=span,
    )
    t0 = time.monotonic()
    try:
        with httpx.Client(base_url=DIRECT_URL, transport=transport, timeout=httpx.Timeout(3.0)) as client:
            resp = client.post("/messages", json={"stream": True})
        elapsed = time.monotonic() - t0
        assert resp.json() == {"via": "direct"}
        assert elapsed < 0.7
        assert span.attributes == {
            ROUTE_PATH_ATTR: "direct_fallback",
            ROUTE_FALLBACK_REASON_ATTR: "header_timeout",
        }
    finally:
        stop.set()
        t.join(timeout=1.0)


def test_real_socket_caller_read_timeout_still_enforced_post_byte_1():
    port, stop, t = _start_chunked_tcp_server(between_chunks_s=0.1, before_third_chunk_s=1.0)
    direct_calls = 0

    def direct_handler(request: httpx.Request) -> httpx.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx.Response(200, content=b"forbidden fallback")

    transport = FailOpenTransport(
        proxy_base_url=f"http://127.0.0.1:{port}/v1",
        direct_base_url=DIRECT_URL,
        direct_transport=httpx.MockTransport(direct_handler),
        connect_timeout_s=0.5,
        header_timeout_s=0.05,
    )
    try:
        with httpx.Client(base_url=DIRECT_URL, transport=transport, timeout=httpx.Timeout(connect=1.0, read=0.22, write=1.0, pool=1.0)) as client:
            received: list[bytes] = []
            with pytest.raises(httpx.ReadTimeout):
                with client.stream("POST", "/messages", json={"stream": True}) as resp:
                    for chunk in resp.iter_bytes():
                        received.append(chunk)
        assert b"".join(received) == b"data: c1\n\ndata: c2\n\n"
        assert direct_calls == 0
    finally:
        stop.set()
        t.join(timeout=1.0)


def test_real_socket_async_streaming_header_timeout_scoping():
    async def run() -> None:
        async def handle_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                head = await reader.readuntil(b"\r\n\r\n")
                cl = 0
                for line in head.split(b"\r\n")[1:]:
                    if line.lower().startswith(b"content-length:"):
                        cl = int(line.split(b":", 1)[1].strip())
                if cl:
                    await reader.readexactly(cl)
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                await writer.drain()
                if b"/stall-first" in head:
                    await asyncio.sleep(0.5)
                    return
                writer.write(b"a\r\ndata: c1\n\n\r\n")
                await writer.drain()
                await asyncio.sleep(0.25)
                writer.write(b"a\r\ndata: c2\n\n\r\n0\r\n\r\n")
                await writer.drain()
            except (OSError, asyncio.IncompleteReadError):
                pass
            finally:
                writer.close()

        server = await asyncio.start_server(handle_conn, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        direct_calls = 0

        def direct_handler(request: httpx.Request) -> httpx.Response:
            nonlocal direct_calls
            direct_calls += 1
            return httpx.Response(200, json={"via": "async-direct"})

        span1, span2 = RecordingSpan(), RecordingSpan()
        try:
            # 1) Post-byte-1 pause > header_timeout_s succeeds via proxy
            tr1 = AsyncFailOpenTransport(
                proxy_base_url=f"http://127.0.0.1:{port}/v1",
                direct_base_url=DIRECT_URL,
                direct_transport=httpx.MockTransport(direct_handler),
                connect_timeout_s=0.5,
                header_timeout_s=0.08,
                span=span1,
            )
            async with httpx.AsyncClient(base_url=DIRECT_URL, transport=tr1, timeout=httpx.Timeout(2.0)) as client:
                chunks: list[bytes] = []
                async with client.stream("POST", "/think", json={"stream": True}) as resp:
                    async for chunk in resp.aiter_bytes():
                        chunks.append(chunk)
            assert b"".join(chunks) == b"data: c1\n\ndata: c2\n\n"
            assert direct_calls == 0
            assert span1.attributes == {ROUTE_PATH_ATTR: "proxy"}

            # 2) Pre-byte-1 stall after 200 headers triggers header_timeout fallback
            tr2 = AsyncFailOpenTransport(
                proxy_base_url=f"http://127.0.0.1:{port}/v1",
                direct_base_url=DIRECT_URL,
                direct_transport=httpx.MockTransport(direct_handler),
                connect_timeout_s=0.5,
                header_timeout_s=0.08,
                span=span2,
            )
            async with httpx.AsyncClient(base_url=DIRECT_URL, transport=tr2, timeout=httpx.Timeout(2.0)) as client:
                r = await client.post("/stall-first", json={"stream": True})
            assert r.json() == {"via": "async-direct"} and direct_calls == 1
            assert span2.attributes == {
                ROUTE_PATH_ATTR: "direct_fallback",
                ROUTE_FALLBACK_REASON_ATTR: "header_timeout",
            }
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run())


def test_http2_restores_read_timeout_after_first_byte_without_patching_network_stream():
    read_timeouts_during_chunks: list[float | None] = []

    class SentinelNetworkStream:
        def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
            return b""

    sentinel_ns = SentinelNetworkStream()
    original_read_fn = sentinel_ns.read

    class H2Stream(httpx.SyncByteStream):
        def __init__(self, req: httpx.Request) -> None:
            self._req = req

        def __iter__(self):
            assert sentinel_ns.read == original_read_fn
            read_timeouts_during_chunks.append(self._req.extensions["timeout"]["read"])
            yield b"chunk-1"
            read_timeouts_during_chunks.append(self._req.extensions["timeout"]["read"])
            yield b"chunk-2"

    client = _make_client(
        lambda req: httpx.Response(
            200,
            stream=H2Stream(req),
            extensions={"http_version": b"HTTP/2", "network_stream": sentinel_ns},
        ),
        lambda req: httpx.Response(200, content=b"direct"),
        header_timeout_s=0.2,
    )
    client.timeout = httpx.Timeout(7.5)
    with client.stream("POST", "/messages", json={}) as resp:
        body = b"".join(resp.iter_bytes())
    assert body == b"chunk-1chunk-2"
    assert read_timeouts_during_chunks == [0.2, 7.5]


def test_async_mock_stream_header_timeout_and_none_read_timeout_restoration():
    async def run() -> None:
        class SlowFirstByteAsyncStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                await asyncio.sleep(0.25)
                yield b"too late"

        class SlowSecondChunkAsyncStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"first-"
                await asyncio.sleep(0.15)
                yield b"second"

        seen_proxy_reqs: list[httpx.Request] = []
        direct_calls = 0

        def direct_handler(req: httpx.Request) -> httpx.Response:
            nonlocal direct_calls
            direct_calls += 1
            return httpx.Response(200, json={"via": "async-direct"})

        # 1) Custom AsyncByteStream (no network_stream) stalling before byte 1 triggers header_timeout fallback
        span1 = RecordingSpan()
        async with _make_async_client(
            lambda req: httpx.Response(200, stream=SlowFirstByteAsyncStream()),
            direct_handler,
            header_timeout_s=0.06,
            span=span1,
        ) as c1:
            r1 = await c1.post("/messages", json={})
            assert r1.json() == {"via": "async-direct"} and direct_calls == 1
            assert span1.attributes == {
                ROUTE_PATH_ATTR: "direct_fallback",
                ROUTE_FALLBACK_REASON_ATTR: "header_timeout",
            }

        # 2) Post-byte-1 pause > header_timeout_s succeeds, and timeout=None restores read=None
        async with _make_async_client(
            lambda req: (seen_proxy_reqs.append(req), httpx.Response(200, stream=SlowSecondChunkAsyncStream()))[1],
            direct_handler,
            header_timeout_s=0.06,
        ) as c2:
            c2.timeout = httpx.Timeout(None)
            async with c2.stream("POST", "/messages", json={}) as resp:
                body = b"".join([chunk async for chunk in resp.aiter_bytes()])
            assert body == b"first-second"
            assert direct_calls == 1
            assert seen_proxy_reqs[0].extensions["timeout"]["read"] is None

    asyncio.run(run())


# ── wrap_fail_open handles target._mounts ─────────────────────────────────


def test_wrap_fail_open_wraps_httpx_client_mounts_sync_and_async():
    class CountingMockTransport(httpx.MockTransport):
        def __init__(self, handler) -> None:
            super().__init__(handler)
            self.close_count = 0

        def close(self) -> None:
            self.close_count += 1

        async def aclose(self) -> None:
            self.close_count += 1

    seen_proxy: list[str] = []
    seen_direct: list[str] = []

    http_mount = CountingMockTransport(
        lambda req: (seen_proxy.append(str(req.url)), httpx.Response(503, text="proxy down"))[1]
    )
    https_mount = CountingMockTransport(
        lambda req: (seen_direct.append(str(req.url)), httpx.Response(200, json={"via": "https-mount-direct"}))[1]
    )
    default_tr = CountingMockTransport(lambda req: httpx.Response(200, json={"via": "default"}))

    client = httpx.Client(
        base_url=DIRECT_URL,
        transport=default_tr,
        mounts={
            "https://": https_mount,
            "http://": http_mount,
            "http://passthrough.local": None,
        },
    )
    span = RecordingSpan()
    wrap_fail_open(client, PROXY_URL, span=span)

    # Mounted transports are wrapped, while explicit None mounts remain None.
    assert isinstance(client._transport, FailOpenTransport)
    wrapped_mounts = list(client._mounts.items())
    assert any(p.pattern == "http://passthrough.local" and tr is None for p, tr in wrapped_mounts)
    for pattern, tr in wrapped_mounts:
        if pattern.pattern != "http://passthrough.local":
            assert isinstance(tr, FailOpenTransport)

    # Idempotent: wrapping a second time does not double-wrap _transport or _mounts.
    before_transport = client._transport
    before_mounts = dict(client._mounts)
    wrap_fail_open(client, PROXY_URL, span=span)
    assert client._transport is before_transport
    assert client._mounts == before_mounts

    resp = client.post("/messages", json={"x": 1})
    assert resp.json() == {"via": "https-mount-direct"}
    assert seen_proxy == [f"{PROXY_URL}/messages"]
    assert seen_direct == [f"{DIRECT_URL}/messages"]
    assert span.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: "http_503",
    }

    # Closing the client closes each underlying transport exactly once.
    client.close()
    assert default_tr.close_count == 1
    assert http_mount.close_count == 1
    assert https_mount.close_count == 1

    # AsyncClient + SDK duck-type client with _mounts
    async def run_async() -> None:
        aseen: list[str] = []

        def ahandler(req: httpx.Request) -> httpx.Response:
            aseen.append(str(req.url))
            if req.url.host == "proxy.local":
                raise httpx.RemoteProtocolError("proxy reset", request=req)
            return httpx.Response(200, json={"via": "async-mount-direct"})

        all_mount = CountingMockTransport(ahandler)
        adefault = CountingMockTransport(ahandler)
        inner = httpx.AsyncClient(
            base_url=DIRECT_URL,
            transport=adefault,
            mounts={"all://": all_mount},
        )
        sdk_client = SimpleNamespace(_client=inner, base_url=DIRECT_URL)
        aspan = RecordingSpan()
        wrap_fail_open(sdk_client, PROXY_URL, span=aspan)

        for tr in inner._mounts.values():
            assert isinstance(tr, AsyncFailOpenTransport)

        r = await inner.post("/messages", json={"y": 2})
        assert r.json() == {"via": "async-mount-direct"}
        assert aseen == [f"{PROXY_URL}/messages", f"{DIRECT_URL}/messages"]
        assert aspan.attributes == {
            ROUTE_PATH_ATTR: "direct_fallback",
            ROUTE_FALLBACK_REASON_ATTR: "remote_protocol_error",
        }
        await inner.aclose()
        assert adefault.close_count == 1
        assert all_mount.close_count == 1

    asyncio.run(run_async())


def test_wrap_fail_open_requires_base_url_when_proxy_set_sync_and_async(monkeypatch):
    from collections.abc import Mapping

    from humax_overrides import fail_open

    other_url = "https://other.example/secret"
    reset_circuit_breakers()

    def make_client(is_async: bool, handler, *, base_url: str = "", mounts: dict | None = None):
        cls = httpx.AsyncClient if is_async else httpx.Client
        tr = httpx.MockTransport(handler)
        kw = {"transport": tr, "mounts": mounts} if mounts is not None else {"transport": tr}
        if base_url:
            kw["base_url"] = base_url
        return cls(**kw), tr

    # 1. Sync & async clients without base_url/direct_base_url must fail closed without mutating the client.
    for is_async in (False, True):
        mount_tr = httpx.MockTransport(lambda req: httpx.Response(200))
        client, orig_tr = make_client(is_async, lambda req: httpx.Response(200), mounts={"https://": mount_tr})
        try:
            with pytest.raises(ValueError, match="direct_base_url or client.base_url"):
                wrap_fail_open(client, PROXY_URL, env={})
            assert client._transport is orig_tr
            assert list(client._mounts.values()) == [mount_tr]

            with pytest.raises(ValueError, match="direct_base_url or client.base_url"):
                wrap_fail_open(client, env={ENV_PROXY_URL: PROXY_URL})
            assert client._transport is orig_tr

            for blank in ("", "   "):
                with pytest.raises(ValueError, match="direct_base_url or client.base_url"):
                    wrap_fail_open(client, PROXY_URL, direct_base_url=blank, env={})

            sdk = SimpleNamespace(_client=client)
            with pytest.raises(ValueError, match="direct_base_url or client.base_url"):
                wrap_fail_open(sdk, PROXY_URL, env={})
            assert client._transport is orig_tr
            assert list(client._mounts.values()) == [mount_tr]

            monkeypatch.setenv(ENV_PROXY_URL, PROXY_URL)
            monkeypatch.delenv(ENV_ROUTING, raising=False)
            with pytest.raises(ValueError, match="direct_base_url or client.base_url"):
                wrap_fail_open(client)
            assert client._transport is orig_tr
            monkeypatch.delenv(ENV_PROXY_URL, raising=False)
        finally:
            asyncio.run(client.aclose()) if is_async else client.close()

        # Blank direct_base_url also rejected even when client (or SDK wrapper) has base_url.
        c_with_base, orig_b = make_client(is_async, lambda req: httpx.Response(200), base_url=DIRECT_URL)
        try:
            with pytest.raises(ValueError, match="direct_base_url or client.base_url"):
                wrap_fail_open(c_with_base, PROXY_URL, direct_base_url="   ", env={})
            assert c_with_base._transport is orig_b

            sdk_with_base = SimpleNamespace(_client=c_with_base, base_url=DIRECT_URL)
            with pytest.raises(ValueError, match="direct_base_url or client.base_url"):
                wrap_fail_open(sdk_with_base, PROXY_URL, direct_base_url="", env={})
            assert c_with_base._transport is orig_b

            for bad in ("/v1", "//provider.example/v1", "http://", "https://", "ftp://provider.example/v1"):
                with pytest.raises(ValueError, match="absolute HTTP"):
                    wrap_fail_open(c_with_base, PROXY_URL, direct_base_url=bad, env={})
            with pytest.raises(ValueError, match="absolute HTTP\\(S\\) URL string"):
                wrap_fail_open(c_with_base, PROXY_URL, direct_base_url=httpx.URL(DIRECT_URL), env={})  # type: ignore[arg-type]
            assert c_with_base._transport is orig_b
        finally:
            asyncio.run(c_with_base.aclose()) if is_async else c_with_base.close()

        # Relative client.base_url rejected at wrap time.
        c_rel, orig_rel = make_client(is_async, lambda req: httpx.Response(200), base_url="/v1")
        try:
            with pytest.raises(ValueError, match="absolute HTTP"):
                wrap_fail_open(c_rel, PROXY_URL, env={})
            assert c_rel._transport is orig_rel
        finally:
            asyncio.run(c_rel.aclose()) if is_async else c_rel.close()

    # Direct transport construction with a proxy and no/invalid direct_base_url also fails closed without registering a breaker.
    with pytest.raises(ValueError, match="direct_base_url"):
        FailOpenTransport(proxy_base_url=PROXY_URL, env={})
    with pytest.raises(ValueError, match="direct_base_url"):
        AsyncFailOpenTransport(env={ENV_PROXY_URL: PROXY_URL})
    with pytest.raises(ValueError, match="absolute HTTP"):
        FailOpenTransport(proxy_base_url=PROXY_URL, direct_base_url="ftp://provider.example", env={})
    assert fail_open._BREAKERS == {}

    # Defense in depth: _resolve_urls never rewrites arbitrary hosts when direct_base_url is missing/blank.
    assert fail_open._resolve_urls(other_url, proxy_base_url=PROXY_URL, direct_base_url=None) == (None, other_url)
    assert fail_open._resolve_urls(other_url, proxy_base_url=PROXY_URL, direct_base_url="   ") == (None, other_url)

    # Dynamic/mutating env is snapshotted once (no TOCTOU bypass or partial mount mutation).
    class FlipEnv(Mapping[str, str]):
        def __init__(self) -> None:
            self.calls = 0

        def __getitem__(self, key: str) -> str:
            self.calls += 1
            if key == ENV_PROXY_URL and self.calls >= 3:
                return PROXY_URL
            raise KeyError(key)

        def __iter__(self):
            return iter(())

        def __len__(self) -> int:
            return 0

    ft = FailOpenTransport(env=FlipEnv())
    try:
        assert ft.core.proxy_base_url is None
        assert ft.core.breaker is None
    finally:
        ft.close()

    c_flip, _ = make_client(False, lambda req: httpx.Response(200), mounts={"https://": httpx.MockTransport(lambda req: httpx.Response(200))})
    try:
        wrap_fail_open(c_flip, env=FlipEnv())
        assert c_flip._transport.core.proxy_base_url is None
        assert all(m.core.proxy_base_url is None for m in c_flip._mounts.values())
    finally:
        c_flip.close()
    assert fail_open._BREAKERS == {}

    # 2. With base_url or direct_base_url set, unrelated hosts and their auth headers never hit proxy_transport.
    for use_client_base in (True, False):
        proxy_seen_sync: list[tuple[str, str | None, str | None]] = []
        direct_seen_sync: list[tuple[str, str | None, str | None]] = []

        def _rec(bucket, req: httpx.Request) -> httpx.Response:
            bucket.append((str(req.url), req.headers.get("authorization"), req.headers.get("x-proxy-only")))
            return httpx.Response(200, json={"host": req.url.host})

        cs = httpx.Client(base_url=DIRECT_URL) if use_client_base else httpx.Client()
        try:
            wrap_fail_open(
                cs, PROXY_URL, direct_base_url=None if use_client_base else DIRECT_URL,
                proxy_transport=httpx.MockTransport(lambda req, b=proxy_seen_sync: _rec(b, req)),
                direct_transport=httpx.MockTransport(lambda req, b=direct_seen_sync: _rec(b, req)),
                proxy_headers={"X-Proxy-Only": "1"}, env={},
            )
            cs.post(f"{DIRECT_URL}/messages", headers={"Authorization": "Bearer provider-key"})
            r_other = cs.get(other_url, headers={"Authorization": "Bearer unrelated-secret"})
            assert proxy_seen_sync == [(f"{PROXY_URL}/messages", "Bearer provider-key", "1")]
            assert direct_seen_sync == [(other_url, "Bearer unrelated-secret", None)]
            assert get_route_metadata(r_other).route_path == "direct"
        finally:
            cs.close()

        proxy_seen_async: list[tuple[str, str | None, str | None]] = []
        direct_seen_async: list[tuple[str, str | None, str | None]] = []

        async def run_checked() -> None:
            ca = httpx.AsyncClient(base_url=DIRECT_URL) if use_client_base else httpx.AsyncClient()
            try:
                wrap_fail_open(
                    ca, PROXY_URL, direct_base_url=None if use_client_base else DIRECT_URL,
                    proxy_transport=httpx.MockTransport(lambda req, b=proxy_seen_async: _rec(b, req)),
                    direct_transport=httpx.MockTransport(lambda req, b=direct_seen_async: _rec(b, req)),
                    proxy_headers={"X-Proxy-Only": "1"}, env={},
                )
                await ca.post(f"{DIRECT_URL}/messages", headers={"Authorization": "Bearer provider-key"})
                r_other = await ca.get(other_url, headers={"Authorization": "Bearer unrelated-secret"})
                assert get_route_metadata(r_other).route_path == "direct"
            finally:
                await ca.aclose()

        asyncio.run(run_checked())
        assert proxy_seen_async == [(f"{PROXY_URL}/messages", "Bearer provider-key", "1")]
        assert direct_seen_async == [(other_url, "Bearer unrelated-secret", None)]

    # 3. With no proxy set (or AQ_ROUTING=off break-glass), behavior is unchanged even without base_url.
    for is_async in (False, True):
        for kw in (
            {"env": {}},
            {"proxy_base_url": "", "env": {ENV_PROXY_URL: PROXY_URL}},
            {"env": {ENV_PROXY_URL: PROXY_URL, ENV_ROUTING: "off"}},
            {"proxy_base_url": PROXY_URL, "env": {ENV_ROUTING: "0"}},
            {"proxy_base_url": PROXY_URL, "env": {ENV_ROUTING: "false"}},
        ):
            seen: list[str] = []

            def h(req: httpx.Request, _seen=seen) -> httpx.Response:
                _seen.append(str(req.url))
                return httpx.Response(200)

            async def ah(req: httpx.Request, _seen=seen) -> httpx.Response:
                _seen.append(str(req.url))
                return httpx.Response(200)

            c, _ = make_client(is_async, ah if is_async else h)
            try:
                assert wrap_fail_open(c, **kw) is c
                if is_async:
                    asyncio.run(c.get(other_url))
                else:
                    c.get(other_url)
                assert seen == [other_url]
                # Re-wrapping the same bare client with an active proxy still fails closed without replacing _transport.
                wrapped_tr = c._transport
                with pytest.raises(ValueError, match="direct_base_url or client.base_url"):
                    wrap_fail_open(c, PROXY_URL, env={})
                assert c._transport is wrapped_tr
            finally:
                asyncio.run(c.aclose()) if is_async else c.close()
