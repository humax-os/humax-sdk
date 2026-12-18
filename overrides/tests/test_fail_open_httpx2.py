"""Tests for humax_overrides.fail_open with httpx2 and httpx side by side."""
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

httpx2 = pytest.importorskip("httpx2")

from humax_overrides import (  # noqa: E402
    ROUTE_FALLBACK_REASON_ATTR,
    ROUTE_PATH_ATTR,
    AsyncFailOpenTransport,
    CircuitBreaker,
    FailOpenTransport,
    acall_with_fail_open,
    call_with_fail_open,
    get_route_metadata,
    reset_circuit_breakers,
    wrap_fail_open,
)

PKG_ROOT = Path(__file__).resolve().parents[1]
PROXY_URL = "http://proxy.example:4000/v1"
PROXY_ROOT = "http://proxy.example:4000"
DIRECT_URL = "https://provider.example/v1"


def _anthropic_message(text: str) -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }


def _anthropic_sse_chunks(text: str) -> list[bytes]:
    return [
        (
            "event: message_start\n"
            'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant",'
            '"model":"claude-sonnet-4-5","content":[],"stop_reason":null,"stop_sequence":null,'
            '"usage":{"input_tokens":3,"output_tokens":0}}}\n\n'
        ).encode(),
        (
            "event: content_block_start\n"
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
            "event: content_block_delta\n"
            f'data: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":{json.dumps(text)}}}}}\n\n'
            "event: content_block_stop\n"
            'data: {"type":"content_block_stop","index":0}\n\n'
            "event: message_delta\n"
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}\n\n'
            "event: message_stop\n"
            'data: {"type":"message_stop"}\n\n'
        ).encode(),
    ]


def _openai_chat(text: str) -> dict[str, object]:
    return {
        "id": "chatcmpl_1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def _openai_sse_chunks(text: str) -> list[bytes]:
    return [
        (
            f'data: {{"id":"chatcmpl_1","object":"chat.completion.chunk","created":1,"model":"gpt-4.1-mini",'
            f'"choices":[{{"index":0,"delta":{{"role":"assistant","content":{json.dumps(text)}}},"finish_reason":null}}]}}\n\n'
        ).encode(),
        (
            'data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":1,"model":"gpt-4.1-mini",'
            '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        ).encode(),
    ]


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
    def __init__(self) -> None:
        self.attributes: dict[str, object] = {}
        self.events: list[tuple[str, dict[str, object]]] = []

    def is_recording(self) -> bool:
        return True

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, object] | None = None) -> None:
        self.events.append((name, dict(attributes or {})))


def _run_subprocess(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(PKG_ROOT)}
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PKG_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _start_chunked_tcp_server(*, before_first_s: float = 0.0, between_s: float = 0.0):
    ready = threading.Event()
    stop = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _send_chunk(conn: socket.socket, payload: bytes) -> None:
        conn.sendall(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n")

    def serve() -> None:
        srv.settimeout(3.0)
        ready.set()
        try:
            conn, _ = srv.accept()
        except OSError:
            srv.close()
            return
        try:
            buf = b""
            while b"\r\n\r\n" not in buf:
                part = conn.recv(4096)
                if not part:
                    break
                buf += part
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
            if before_first_s > 0 and stop.wait(before_first_s):
                return
            _send_chunk(conn, b"data: c1\n\n")
            if between_s > 0 and stop.wait(between_s):
                return
            _send_chunk(conn, b"data: c2\n\n")
            conn.sendall(b"0\r\n\r\n")
            stop.wait(0.5)
        except OSError:
            pass
        finally:
            conn.close()
            srv.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    ready.wait(timeout=1.0)
    return port, stop, thread


# ── Real Anthropic & OpenAI SDK clients on httpx2 ─────────────────────────


def _make_proxy_failure(kind: str, request: httpx2.Request) -> httpx2.Response:
    if kind == "502":
        return httpx2.Response(502, text="bad gateway")
    if kind == "503":
        return httpx2.Response(503, text="service unavailable")
    if kind == "504":
        return httpx2.Response(504, text="gateway timeout")
    if kind == "proxy_header_humax":
        return httpx2.Response(500, headers={"X-Humax-Proxy-Error": "true"}, text="proxy failure")
    if kind == "proxy_header_aq":
        return httpx2.Response(500, headers={"X-AQ-Proxy-Error": "overloaded"}, text="proxy failure")
    if kind == "proxy_origin":
        return httpx2.Response(505, headers={"X-Humax-Proxy-Origin": "proxy"}, text="proxy failure")
    if kind == "connect_error":
        raise httpx2.ConnectError("connection refused", request=request)
    if kind == "connect_timeout":
        raise httpx2.ConnectTimeout("connect timed out", request=request)
    if kind == "read_timeout_headers":
        raise httpx2.ReadTimeout("header timed out", request=request)
    if kind == "read_timeout_pre_byte1":
        class _FailStream(httpx2.SyncByteStream, httpx2.AsyncByteStream):
            def __iter__(self):
                raise httpx2.ReadTimeout("no first byte", request=request)
                yield b""  # pragma: no cover

            async def __aiter__(self):
                raise httpx2.ReadTimeout("no first byte", request=request)
                yield b""  # pragma: no cover

        return httpx2.Response(200, stream=_FailStream())
    raise AssertionError(f"Unknown failure kind: {kind}")


FAILURE_CASES = [
    ("502", "http_502"),
    ("503", "http_503"),
    ("504", "http_504"),
    ("proxy_header_humax", "proxy_5xx"),
    ("proxy_header_aq", "proxy_5xx"),
    ("proxy_origin", "proxy_5xx"),
    ("connect_error", "connect_error"),
    ("connect_timeout", "connect_timeout"),
    ("read_timeout_headers", "header_timeout"),
    ("read_timeout_pre_byte1", "header_timeout"),
]


@pytest.mark.parametrize("sdk_name", ["anthropic", "openai"])
def test_real_sync_sdk_clients_proxy_success_and_metadata(sdk_name: str):
    sdk = pytest.importorskip(sdk_name)
    seen_proxy: list[str] = []
    seen_direct: list[str] = []
    events = []
    span = RecordingSpan()

    def proxy_handler(req: httpx2.Request) -> httpx2.Response:
        assert isinstance(req, httpx2.Request)
        seen_proxy.append(str(req.url))
        assert req.headers["x-proxy-auth"] == "tok"
        payload = _anthropic_message("via-proxy") if sdk_name == "anthropic" else _openai_chat("via-proxy")
        return httpx2.Response(200, json=payload)

    def direct_handler(req: httpx2.Request) -> httpx2.Response:
        seen_direct.append(str(req.url))
        return httpx2.Response(200, json={})

    proxy_base = PROXY_ROOT if sdk_name == "anthropic" else PROXY_URL
    if sdk_name == "anthropic":
        client = sdk.Anthropic(api_key="test-key", max_retries=0)
    else:
        client = sdk.OpenAI(api_key="test-key", max_retries=0)

    assert isinstance(client._client, httpx2.Client)
    wrapped = wrap_fail_open(
        client,
        proxy_base,
        proxy_transport=httpx2.MockTransport(proxy_handler),
        direct_transport=httpx2.MockTransport(direct_handler),
        proxy_headers={"X-Proxy-Auth": "tok"},
        on_route=events.append,
        span=span,
    )
    assert wrapped is client
    assert isinstance(client._client._transport, FailOpenTransport)
    assert isinstance(client._client._transport, httpx2.BaseTransport)

    if sdk_name == "anthropic":
        raw = client.messages.with_raw_response.create(
            model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "hi"}],
        )
        assert raw.parse().content[0].text == "via-proxy"
        assert seen_proxy == [f"{PROXY_ROOT}/v1/messages"]
    else:
        raw = client.chat.completions.with_raw_response.create(
            model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}],
        )
        assert raw.parse().choices[0].message.content == "via-proxy"
        assert seen_proxy == [f"{PROXY_URL}/chat/completions"]

    assert seen_direct == []
    assert isinstance(raw.http_response, httpx2.Response)
    assert events[-1].route_path == "proxy" and events[-1].fallback_reason is None
    assert get_route_metadata(raw.http_response) == events[-1]
    assert span.attributes == {ROUTE_PATH_ATTR: "proxy"}


@pytest.mark.parametrize("sdk_name", ["anthropic", "openai"])
def test_real_async_sdk_clients_proxy_success_and_metadata(sdk_name: str):
    sdk = pytest.importorskip(sdk_name)

    async def run() -> None:
        seen_proxy: list[str] = []
        seen_direct: list[str] = []
        events = []

        def proxy_handler(req: httpx2.Request) -> httpx2.Response:
            seen_proxy.append(str(req.url))
            payload = _anthropic_message("via-async-proxy") if sdk_name == "anthropic" else _openai_chat("via-async-proxy")
            return httpx2.Response(200, json=payload)

        def direct_handler(req: httpx2.Request) -> httpx2.Response:
            seen_direct.append(str(req.url))
            return httpx2.Response(200, json={})

        proxy_base = PROXY_ROOT if sdk_name == "anthropic" else PROXY_URL
        client = (
            sdk.AsyncAnthropic(api_key="test-key", max_retries=0)
            if sdk_name == "anthropic"
            else sdk.AsyncOpenAI(api_key="test-key", max_retries=0)
        )
        assert isinstance(client._client, httpx2.AsyncClient)
        wrap_fail_open(
            client,
            proxy_base,
            proxy_transport=httpx2.MockTransport(proxy_handler),
            direct_transport=httpx2.MockTransport(direct_handler),
            on_route=events.append,
        )
        assert isinstance(client._client._transport, AsyncFailOpenTransport)
        assert isinstance(client._client._transport, httpx2.AsyncBaseTransport)

        if sdk_name == "anthropic":
            raw = await client.messages.with_raw_response.create(
                model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "hi"}],
            )
            parsed = await raw.parse()
            assert parsed.content[0].text == "via-async-proxy"
        else:
            raw = await client.chat.completions.with_raw_response.create(
                model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}],
            )
            assert raw.parse().choices[0].message.content == "via-async-proxy"

        assert len(seen_proxy) == 1 and seen_direct == []
        assert get_route_metadata(raw.http_response) == events[-1]
        assert events[-1].route_path == "proxy"
        await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("sdk_name", ["anthropic", "openai"])
@pytest.mark.parametrize("kind,expected_reason", FAILURE_CASES)
def test_real_sync_sdk_clients_fail_open(sdk_name: str, kind: str, expected_reason: str):
    sdk = pytest.importorskip(sdk_name)
    seen_urls: list[str] = []
    span = RecordingSpan()

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen_urls.append(str(req.url))
        if req.url.host == "proxy.example":
            return _make_proxy_failure(kind, req)
        payload = _anthropic_message("via-direct") if sdk_name == "anthropic" else _openai_chat("via-direct")
        return httpx2.Response(200, json=payload)

    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    proxy_base = PROXY_ROOT if sdk_name == "anthropic" else PROXY_URL
    client = (
        sdk.Anthropic(api_key="test-key", max_retries=0, http_client=http_client)
        if sdk_name == "anthropic"
        else sdk.OpenAI(api_key="test-key", max_retries=0, http_client=http_client)
    )
    wrap_fail_open(client, proxy_base, span=span, header_timeout_s=0.5)

    if sdk_name == "anthropic":
        res = client.messages.create(model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "hi"}])
        assert res.content[0].text == "via-direct"
        assert seen_urls == [f"{PROXY_ROOT}/v1/messages", "https://api.anthropic.com/v1/messages"]
    else:
        res = client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}])
        assert res.choices[0].message.content == "via-direct"
        assert seen_urls == [f"{PROXY_URL}/chat/completions", "https://api.openai.com/v1/chat/completions"]

    assert span.attributes == {
        ROUTE_PATH_ATTR: "direct_fallback",
        ROUTE_FALLBACK_REASON_ATTR: expected_reason,
    }


@pytest.mark.parametrize("sdk_name", ["anthropic", "openai"])
@pytest.mark.parametrize("kind,expected_reason", FAILURE_CASES)
def test_real_async_sdk_clients_fail_open(sdk_name: str, kind: str, expected_reason: str):
    sdk = pytest.importorskip(sdk_name)

    async def run() -> None:
        seen_urls: list[str] = []
        span = RecordingSpan()

        def handler(req: httpx2.Request) -> httpx2.Response:
            seen_urls.append(str(req.url))
            if req.url.host == "proxy.example":
                return _make_proxy_failure(kind, req)
            payload = _anthropic_message("via-direct") if sdk_name == "anthropic" else _openai_chat("via-direct")
            return httpx2.Response(200, json=payload)

        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        proxy_base = PROXY_ROOT if sdk_name == "anthropic" else PROXY_URL
        client = (
            sdk.AsyncAnthropic(api_key="test-key", max_retries=0, http_client=http_client)
            if sdk_name == "anthropic"
            else sdk.AsyncOpenAI(api_key="test-key", max_retries=0, http_client=http_client)
        )
        wrap_fail_open(client, proxy_base, span=span, header_timeout_s=0.5)

        if sdk_name == "anthropic":
            res = await client.messages.create(
                model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "hi"}],
            )
            assert res.content[0].text == "via-direct"
        else:
            res = await client.chat.completions.create(
                model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}],
            )
            assert res.choices[0].message.content == "via-direct"

        assert len(seen_urls) == 2
        assert span.attributes == {
            ROUTE_PATH_ATTR: "direct_fallback",
            ROUTE_FALLBACK_REASON_ATTR: expected_reason,
        }
        await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("sdk_name", ["anthropic", "openai"])
def test_real_sdk_streaming_and_mid_stream_boundary(sdk_name: str):
    sdk = pytest.importorskip(sdk_name)
    mode = "ok"
    direct_calls = 0
    breaker = CircuitBreaker(failure_threshold=1, cooldown_s=30.0)
    span = RecordingSpan()

    class _SyncMidStreamFail(httpx2.SyncByteStream):
        def __init__(self, first: bytes, req: httpx2.Request) -> None:
            self._first = first
            self._req = req

        def __iter__(self):
            yield self._first
            raise httpx2.ReadTimeout("dropped after byte 1", request=self._req)

    def proxy_handler(req: httpx2.Request) -> httpx2.Response:
        chunks = _anthropic_sse_chunks("stream-ok") if sdk_name == "anthropic" else _openai_sse_chunks("stream-ok")
        if mode == "ok":
            return httpx2.Response(200, content=b"".join(chunks), headers={"content-type": "text/event-stream"})
        if mode == "fail_503":
            return httpx2.Response(503, text="down")
        return httpx2.Response(200, stream=_SyncMidStreamFail(chunks[0], req), headers={"content-type": "text/event-stream"})

    def direct_handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal direct_calls
        direct_calls += 1
        chunks = _anthropic_sse_chunks("stream-direct") if sdk_name == "anthropic" else _openai_sse_chunks("stream-direct")
        return httpx2.Response(200, content=b"".join(chunks), headers={"content-type": "text/event-stream"})

    proxy_base = PROXY_ROOT if sdk_name == "anthropic" else PROXY_URL
    client = (
        sdk.Anthropic(api_key="test-key", max_retries=0)
        if sdk_name == "anthropic"
        else sdk.OpenAI(api_key="test-key", max_retries=0)
    )
    wrap_fail_open(
        client,
        proxy_base,
        proxy_transport=httpx2.MockTransport(proxy_handler),
        direct_transport=httpx2.MockTransport(direct_handler),
        breaker=breaker,
        span=span,
    )

    def _consume() -> str:
        if sdk_name == "anthropic":
            with client.messages.stream(
                model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "hi"}],
            ) as stream:
                return "".join(stream.text_stream)
        stream = client.chat.completions.create(
            model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}], stream=True,
        )
        return "".join(ch.choices[0].delta.content or "" for ch in stream)

    # 1) Healthy stream via proxy
    assert _consume() == "stream-ok"
    assert direct_calls == 0

    # 2) Mid-stream ReadTimeout after byte 1 never falls back or trips breaker
    mode = "mid_fail"
    with pytest.raises(sdk.APITimeoutError) as exc_info:
        _consume()
    assert isinstance(exc_info.value.__cause__, httpx2.ReadTimeout)
    assert direct_calls == 0
    assert breaker.state == "closed" and breaker.consecutive_failures == 0

    # 3) Pre-byte-1 503 falls back cleanly
    mode = "fail_503"
    assert _consume() == "stream-direct"
    assert direct_calls == 1
    assert breaker.state == "open"


@pytest.mark.parametrize("sdk_name", ["anthropic", "openai"])
def test_real_async_sdk_streaming_and_mid_stream_boundary(sdk_name: str):
    sdk = pytest.importorskip(sdk_name)

    async def run() -> None:
        direct_calls = 0

        class _AsyncMidFail(httpx2.AsyncByteStream):
            def __init__(self, first: bytes, req: httpx2.Request) -> None:
                self._first = first
                self._req = req

            async def __aiter__(self):
                yield self._first
                raise httpx2.ReadError("async reset mid-stream", request=self._req)

        def proxy_handler(req: httpx2.Request) -> httpx2.Response:
            chunks = _anthropic_sse_chunks("x") if sdk_name == "anthropic" else _openai_sse_chunks("x")
            return httpx2.Response(200, stream=_AsyncMidFail(chunks[0], req), headers={"content-type": "text/event-stream"})

        def direct_handler(req: httpx2.Request) -> httpx2.Response:
            nonlocal direct_calls
            direct_calls += 1
            return httpx2.Response(200, content=b"")

        proxy_base = PROXY_ROOT if sdk_name == "anthropic" else PROXY_URL
        client = (
            sdk.AsyncAnthropic(api_key="test-key", max_retries=0)
            if sdk_name == "anthropic"
            else sdk.AsyncOpenAI(api_key="test-key", max_retries=0)
        )
        wrap_fail_open(
            client,
            proxy_base,
            proxy_transport=httpx2.MockTransport(proxy_handler),
            direct_transport=httpx2.MockTransport(direct_handler),
        )

        with pytest.raises(sdk.APIConnectionError) as exc_info:
            if sdk_name == "anthropic":
                async with client.messages.stream(
                    model="claude-sonnet-4-5", max_tokens=16, messages=[{"role": "user", "content": "hi"}],
                ) as stream:
                    async for _ in stream.text_stream:
                        pass
            else:
                stream = await client.chat.completions.create(
                    model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}], stream=True,
                )
                async for _ in stream:
                    pass
        assert isinstance(exc_info.value.__cause__, httpx2.ReadError)
        assert direct_calls == 0
        await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("sdk_name", ["anthropic", "openai"])
def test_real_sdk_with_options_and_copy_preserve_fail_open(sdk_name: str):
    sdk = pytest.importorskip(sdk_name)
    seen_urls: list[str] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen_urls.append(str(req.url))
        if req.url.host == "proxy.example":
            return httpx2.Response(503)
        payload = _anthropic_message("fallback") if sdk_name == "anthropic" else _openai_chat("fallback")
        return httpx2.Response(200, json=payload)

    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    proxy_base = PROXY_ROOT if sdk_name == "anthropic" else PROXY_URL
    client = (
        sdk.Anthropic(api_key="test-key", max_retries=0, http_client=http_client)
        if sdk_name == "anthropic"
        else sdk.OpenAI(api_key="test-key", max_retries=0, http_client=http_client)
    )
    wrap_fail_open(client, proxy_base)

    for derived in (client.with_options(timeout=9.0), client.copy(timeout=8.0)):
        seen_urls.clear()
        if sdk_name == "anthropic":
            out = derived.messages.create(model="claude-sonnet-4-5", max_tokens=8, messages=[{"role": "user", "content": "hi"}])
            assert out.content[0].text == "fallback"
        else:
            out = derived.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}])
            assert out.choices[0].message.content == "fallback"
        assert len(seen_urls) == 2 and "proxy.example" in seen_urls[0]


def test_real_sdk_circuit_breaker_and_non_retryable_status():
    openai = pytest.importorskip("openai")
    clock = FakeClock(50.0)
    proxy_calls = 0
    direct_calls = 0
    mode = "400"

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal proxy_calls, direct_calls
        if req.url.host == "proxy.example":
            proxy_calls += 1
            if mode == "400":
                return httpx2.Response(400, json={"error": {"message": "bad request", "type": "invalid_request_error"}})
            if mode == "500":
                return httpx2.Response(500, json={"error": {"message": "upstream err", "type": "server_error"}})
            if mode == "503":
                return httpx2.Response(503, text="down")
            return httpx2.Response(200, json=_openai_chat("recovered"))
        direct_calls += 1
        return httpx2.Response(200, json=_openai_chat("direct"))

    client = openai.OpenAI(api_key="test-key", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    span = RecordingSpan()
    wrap_fail_open(client, PROXY_URL, failure_threshold=2, cooldown_s=10.0, clock=clock, span=span)

    # 400 and unmarked 500 never fall back or trip breaker
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}])
    mode = "500"
    with pytest.raises(openai.InternalServerError):
        client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}])
    assert proxy_calls == 2 and direct_calls == 0

    # Two 503s open the breaker
    mode = "503"
    assert client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content == "direct"
    assert client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content == "direct"
    assert proxy_calls == 4 and direct_calls == 2

    # Open breaker bypasses proxy immediately
    assert client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content == "direct"
    assert proxy_calls == 4 and direct_calls == 3
    assert span.attributes[ROUTE_FALLBACK_REASON_ATTR] == "circuit_open"

    # Cooldown elapses and proxy recovers
    clock.advance(10.0)
    mode = "ok"
    assert client.chat.completions.create(model="gpt-4.1-mini", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content == "recovered"
    assert proxy_calls == 5 and direct_calls == 3
    assert span.attributes[ROUTE_PATH_ATTR] == "proxy"


# ── Direct transport construction, strict backend classes, mounts, sockets ─


def test_direct_transport_construction_and_backend_detection():
    httpx = pytest.importorskip("httpx")

    # Default with no transports/http_module preserves httpx when both are installed.
    t_default = FailOpenTransport(env={})
    try:
        assert isinstance(t_default.proxy_transport, httpx.HTTPTransport)
        assert isinstance(t_default.direct_transport, httpx.HTTPTransport)
        assert isinstance(t_default, httpx.BaseTransport)
    finally:
        t_default.close()

    # Explicit http_module=httpx2 uses httpx2 transports.
    t2 = FailOpenTransport(http_module=httpx2, env={})
    try:
        assert isinstance(t2, httpx2.BaseTransport)
        assert isinstance(t2.proxy_transport, httpx2.HTTPTransport)
        assert isinstance(t2.direct_transport, httpx2.HTTPTransport)
        assert not isinstance(t2.proxy_transport, httpx.HTTPTransport)
    finally:
        t2.close()

    # Auto-detects httpx2 from direct_transport / proxy_transport / transport.
    mock2 = httpx2.MockTransport(lambda req: httpx2.Response(200))
    t2_auto = FailOpenTransport(direct_transport=mock2, env={})
    try:
        assert isinstance(t2_auto, httpx2.BaseTransport)
        assert isinstance(t2_auto.proxy_transport, httpx2.HTTPTransport)
        assert not isinstance(t2_auto.proxy_transport, httpx.HTTPTransport)
    finally:
        t2_auto.close()

    at2 = AsyncFailOpenTransport(http_module=httpx2, env={})
    try:
        assert isinstance(at2, httpx2.AsyncBaseTransport)
        assert isinstance(at2.proxy_transport, httpx2.AsyncHTTPTransport)
        assert isinstance(at2.direct_transport, httpx2.AsyncHTTPTransport)
        assert not isinstance(at2.proxy_transport, httpx.AsyncHTTPTransport)
    finally:
        asyncio.run(at2.aclose())

    # Mixing httpx and httpx2 transports raises TypeError.
    with pytest.raises(TypeError, match="mix httpx and httpx2"):
        FailOpenTransport(
            proxy_transport=httpx.MockTransport(lambda r: httpx.Response(200)),
            direct_transport=httpx2.MockTransport(lambda r: httpx2.Response(200)),
            env={},
        )
    with pytest.raises(TypeError):
        FailOpenTransport(http_module=httpx2, proxy_transport=httpx.MockTransport(lambda r: httpx.Response(200)), env={})
    with pytest.raises(ValueError, match="http_module"):
        FailOpenTransport(http_module=types.ModuleType("not_httpx"), env={})

    # Mixing via wrap_fail_open fails without mutating client._transport or _mounts.
    mount_tr = httpx2.MockTransport(lambda r: httpx2.Response(200))
    c2 = httpx2.Client(base_url=DIRECT_URL, transport=mock2, mounts={"https://": mount_tr})
    with pytest.raises(TypeError):
        wrap_fail_open(c2, PROXY_URL, proxy_transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    assert c2._transport is mock2
    assert list(c2._mounts.values()) == [mount_tr]

    with pytest.raises(TypeError):
        wrap_fail_open(c2, PROXY_URL, http_module=httpx)
    assert c2._transport is mock2


def test_httpx2_strict_types_for_request_response_stream_and_empty_body():
    httpx = pytest.importorskip("httpx")
    seen_reqs: list[object] = []

    def proxy_handler(req: httpx2.Request) -> httpx2.Response:
        seen_reqs.append(req)
        if str(req.url).endswith("/empty"):
            return httpx2.Response(200, content=b"")
        return httpx2.Response(200, content=b"hello")

    tr = FailOpenTransport(
        proxy_base_url=PROXY_URL,
        direct_base_url=DIRECT_URL,
        proxy_transport=httpx2.MockTransport(proxy_handler),
        direct_transport=httpx2.MockTransport(lambda r: httpx2.Response(200)),
    )
    resp = tr.handle_request(httpx2.Request("GET", f"{DIRECT_URL}/data"))
    assert isinstance(seen_reqs[-1], httpx2.Request) and not isinstance(seen_reqs[-1], httpx.Request)
    assert isinstance(resp, httpx2.Response) and not isinstance(resp, httpx.Response)
    assert isinstance(resp.stream, httpx2.SyncByteStream) and not isinstance(resp.stream, httpx.SyncByteStream)
    assert resp.read() == b"hello"

    empty_resp = tr.handle_request(httpx2.Request("GET", f"{DIRECT_URL}/empty"))
    assert isinstance(empty_resp.stream, httpx2.ByteStream) and not isinstance(empty_resp.stream, httpx.ByteStream)
    assert empty_resp.read() == b""

    async def run_async() -> None:
        atr = AsyncFailOpenTransport(
            proxy_base_url=PROXY_URL,
            direct_base_url=DIRECT_URL,
            proxy_transport=httpx2.MockTransport(proxy_handler),
            direct_transport=httpx2.MockTransport(lambda r: httpx2.Response(200)),
        )
        aresp = await atr.handle_async_request(httpx2.Request("GET", f"{DIRECT_URL}/data"))
        assert isinstance(aresp, httpx2.Response) and not isinstance(aresp, httpx.Response)
        assert isinstance(aresp.stream, httpx2.AsyncByteStream) and not isinstance(aresp.stream, httpx.AsyncByteStream)
        assert await aresp.aread() == b"hello"

    asyncio.run(run_async())


def test_httpx2_client_mounts_idempotency_close_once_and_base_url_validation():
    class CountingMock(httpx2.MockTransport):
        def __init__(self, handler) -> None:
            super().__init__(handler)
            self.close_count = 0

        def close(self) -> None:
            self.close_count += 1

        async def aclose(self) -> None:
            self.close_count += 1

    seen_proxy: list[str] = []
    seen_direct: list[str] = []
    http_mount = CountingMock(lambda req: (seen_proxy.append(str(req.url)), httpx2.Response(503))[1])
    https_mount = CountingMock(lambda req: (seen_direct.append(str(req.url)), httpx2.Response(200, json={"ok": True}))[1])
    default_tr = CountingMock(lambda req: httpx2.Response(200))

    client = httpx2.Client(
        base_url=DIRECT_URL,
        transport=default_tr,
        mounts={"https://": https_mount, "http://": http_mount, "http://skip.example": None},
    )
    wrap_fail_open(client, PROXY_URL)
    before_tr, before_mounts = client._transport, dict(client._mounts)
    wrap_fail_open(client, PROXY_URL)
    assert client._transport is before_tr and client._mounts == before_mounts
    assert any(p.pattern == "http://skip.example" and tr is None for p, tr in client._mounts.items())

    assert client.post("/messages", json={"x": 1}).json() == {"ok": True}
    assert seen_proxy == [f"{PROXY_URL}/messages"]
    assert seen_direct == [f"{DIRECT_URL}/messages"]

    client.close()
    assert (default_tr.close_count, http_mount.close_count, https_mount.close_count) == (1, 1, 1)

    # Missing or httpx2.URL direct_base_url rejected without mutation.
    bare_tr = httpx2.MockTransport(lambda r: httpx2.Response(200))
    bare = httpx2.Client(transport=bare_tr)
    with pytest.raises(ValueError, match="direct_base_url or client.base_url"):
        wrap_fail_open(bare, PROXY_URL, env={})
    assert bare._transport is bare_tr
    with pytest.raises(ValueError, match="absolute HTTP\\(S\\) URL string"):
        wrap_fail_open(bare, PROXY_URL, direct_base_url=httpx2.URL(DIRECT_URL), env={})  # type: ignore[arg-type]
    assert bare._transport is bare_tr


def test_httpx2_replayable_stream_body_sync_and_async():
    seen: list[bytes] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        seen.append(req.read())
        return httpx2.Response(503) if req.url.host == "proxy.example" else httpx2.Response(200, content=b"ok")

    c = wrap_fail_open(httpx2.Client(base_url=DIRECT_URL, transport=httpx2.MockTransport(handler)), PROXY_URL)
    assert c.post("/x", content=iter([b"part1-", b"part2"])).content == b"ok"
    assert seen == [b"part1-part2", b"part1-part2"]

    async def run_async() -> None:
        aseen: list[bytes] = []

        async def ahandler(req: httpx2.Request) -> httpx2.Response:
            aseen.append(await req.aread())
            return httpx2.Response(503) if req.url.host == "proxy.example" else httpx2.Response(200, content=b"aok")

        async def gen():
            yield b"a1-"
            yield b"a2"

        async with httpx2.AsyncClient(base_url=DIRECT_URL, transport=httpx2.MockTransport(ahandler)) as ac:
            wrap_fail_open(ac, PROXY_URL)
            assert (await ac.post("/x", content=gen())).content == b"aok"
        assert aseen == [b"a1-a2", b"a1-a2"]

    asyncio.run(run_async())


def test_httpx2_real_socket_header_timeout_scoping_sync_and_async():
    # Sync: post-byte-1 pause > header_timeout_s succeeds via proxy.
    port, stop, thread = _start_chunked_tcp_server(between_s=0.22)
    direct_calls = 0

    def direct_handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal direct_calls
        direct_calls += 1
        return httpx2.Response(200, json={"via": "direct"})

    tr = FailOpenTransport(
        proxy_base_url=f"http://127.0.0.1:{port}/v1",
        direct_base_url=DIRECT_URL,
        direct_transport=httpx2.MockTransport(direct_handler),
        header_timeout_s=0.07,
    )
    try:
        with httpx2.Client(base_url=DIRECT_URL, transport=tr, timeout=httpx2.Timeout(2.0)) as c:
            with c.stream("POST", "/messages", json={}) as resp:
                assert b"".join(resp.iter_bytes()) == b"data: c1\n\ndata: c2\n\n"
        assert direct_calls == 0
    finally:
        stop.set()
        thread.join(timeout=1.0)

    # Sync: pre-byte-1 stall > header_timeout_s falls back with header_timeout.
    port2, stop2, thread2 = _start_chunked_tcp_server(before_first_s=0.8)
    span = RecordingSpan()
    tr2 = FailOpenTransport(
        proxy_base_url=f"http://127.0.0.1:{port2}/v1",
        direct_base_url=DIRECT_URL,
        direct_transport=httpx2.MockTransport(direct_handler),
        header_timeout_s=0.08,
        span=span,
    )
    t0 = time.monotonic()
    try:
        with httpx2.Client(base_url=DIRECT_URL, transport=tr2, timeout=httpx2.Timeout(3.0)) as c2:
            assert c2.post("/messages", json={}).json() == {"via": "direct"}
        assert time.monotonic() - t0 < 0.6
        assert span.attributes[ROUTE_FALLBACK_REASON_ATTR] == "header_timeout"
    finally:
        stop2.set()
        thread2.join(timeout=1.0)

    # Async: mock stream stalling before byte 1 raises httpx2.ReadTimeout internally and falls back.
    async def run_async() -> None:
        class _SlowFirst(httpx2.AsyncByteStream):
            async def __aiter__(self):
                await asyncio.sleep(0.25)
                yield b"late"

        aspan = RecordingSpan()
        atr = AsyncFailOpenTransport(
            proxy_base_url=PROXY_URL,
            direct_base_url=DIRECT_URL,
            proxy_transport=httpx2.MockTransport(lambda r: httpx2.Response(200, stream=_SlowFirst())),
            direct_transport=httpx2.MockTransport(direct_handler),
            header_timeout_s=0.05,
            span=aspan,
        )
        async with httpx2.AsyncClient(base_url=DIRECT_URL, transport=atr) as ac:
            assert (await ac.post("/messages", json={})).json() == {"via": "direct"}
        assert aspan.attributes[ROUTE_FALLBACK_REASON_ATTR] == "header_timeout"

        # Verify _anext_nonempty_with_deadline raises httpx2.ReadTimeout (not httpx.ReadTimeout).
        from humax_overrides.fail_open import _anext_nonempty_with_deadline

        req2 = httpx2.Request("GET", PROXY_URL)
        with pytest.raises(httpx2.ReadTimeout):
            await _anext_nonempty_with_deadline(_SlowFirst().__aiter__(), time.monotonic() + 0.02, req2, http_mod=httpx2)

        # Real async local TCP socket: post-byte-1 pause succeeds and pre-byte-1 stall falls back.
        async def handle_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                head = await reader.readuntil(b"\r\n\r\n")
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                await writer.drain()
                if b"/stall" in head:
                    await asyncio.sleep(0.5)
                    return
                writer.write(b"a\r\ndata: c1\n\n\r\n")
                await writer.drain()
                await asyncio.sleep(0.22)
                writer.write(b"a\r\ndata: c2\n\n\r\n0\r\n\r\n")
                await writer.drain()
            except (OSError, asyncio.IncompleteReadError):
                pass
            finally:
                writer.close()

        server = await asyncio.start_server(handle_conn, "127.0.0.1", 0)
        aport = server.sockets[0].getsockname()[1]
        try:
            atr_ok = AsyncFailOpenTransport(
                proxy_base_url=f"http://127.0.0.1:{aport}/v1",
                direct_base_url=DIRECT_URL,
                direct_transport=httpx2.MockTransport(direct_handler),
                header_timeout_s=0.07,
            )
            async with httpx2.AsyncClient(base_url=DIRECT_URL, transport=atr_ok, timeout=httpx2.Timeout(2.0)) as ac_ok:
                async with ac_ok.stream("POST", "/ok", json={}) as resp:
                    assert b"".join([ch async for ch in resp.aiter_bytes()]) == b"data: c1\n\ndata: c2\n\n"

            span_stall = RecordingSpan()
            atr_stall = AsyncFailOpenTransport(
                proxy_base_url=f"http://127.0.0.1:{aport}/v1",
                direct_base_url=DIRECT_URL,
                direct_transport=httpx2.MockTransport(direct_handler),
                header_timeout_s=0.07,
                span=span_stall,
            )
            async with httpx2.AsyncClient(base_url=DIRECT_URL, transport=atr_stall, timeout=httpx2.Timeout(2.0)) as ac_st:
                assert (await ac_st.post("/stall", json={})).json() == {"via": "direct"}
            assert span_stall.attributes[ROUTE_FALLBACK_REASON_ATTR] == "header_timeout"
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run_async())


@pytest.mark.parametrize(
    "exc,expected_reason",
    [
        (httpx2.ConnectTimeout("ct"), "connect_timeout"),
        (httpx2.ConnectError("ce"), "connect_error"),
        (httpx2.ReadTimeout("rt"), "header_timeout"),
        (httpx2.WriteTimeout("wt"), "header_timeout"),
        (httpx2.PoolTimeout("pt"), "header_timeout"),
        (httpx2.ProxyError("pe"), "proxy_error"),
        (httpx2.RemoteProtocolError("rpe"), "remote_protocol_error"),
        (httpx2.ReadError("re"), "read_error"),
        (httpx2.WriteError("we"), "write_error"),
    ],
)
def test_call_with_fail_open_classifies_httpx2_exceptions(exc: Exception, expected_reason: str):
    span = RecordingSpan()

    def fn(base_url: str) -> str:
        if base_url == PROXY_URL:
            try:
                raise exc
            except Exception as err:
                raise RuntimeError("wrapped sdk error") from err
        return "direct"

    assert call_with_fail_open(fn, proxy_base_url=PROXY_URL, direct_base_url=DIRECT_URL, span=span) == "direct"
    assert span.attributes[ROUTE_FALLBACK_REASON_ATTR] == expected_reason

    async def afn(base_url: str) -> str:
        if base_url == PROXY_URL:
            raise exc
        return "async-direct"

    aspan = RecordingSpan()
    assert asyncio.run(acall_with_fail_open(afn, proxy_base_url=PROXY_URL, direct_base_url=DIRECT_URL, span=aspan)) == "async-direct"
    assert aspan.attributes[ROUTE_FALLBACK_REASON_ATTR] == expected_reason


def test_call_with_fail_open_does_not_retry_httpx2_local_protocol_error():
    direct_calls = 0

    def fn(base_url: str) -> str:
        nonlocal direct_calls
        if base_url == PROXY_URL:
            raise httpx2.LocalProtocolError("bad request")
        direct_calls += 1
        return "direct"

    with pytest.raises(httpx2.LocalProtocolError):
        call_with_fail_open(fn, proxy_base_url=PROXY_URL, direct_base_url=DIRECT_URL)
    assert direct_calls == 0


# ── Side-by-side httpx 0.x and httpx2 in the same process ─────────────────


def test_httpx_and_httpx2_side_by_side_same_process():
    httpx = pytest.importorskip("httpx")
    anthropic = pytest.importorskip("anthropic")
    proxy_hits: list[str] = []

    def h1(req: httpx.Request) -> httpx.Response:
        assert isinstance(req, httpx.Request) and not isinstance(req, httpx2.Request)
        if req.url.host == "proxy.example":
            proxy_hits.append("httpx")
            return httpx.Response(503)
        return httpx.Response(200, json={"backend": "httpx"})

    def h2(req: httpx2.Request) -> httpx2.Response:
        assert isinstance(req, httpx2.Request) and not isinstance(req, httpx.Request)
        if req.url.host == "proxy.example":
            proxy_hits.append("httpx2")
            return httpx2.Response(503)
        return httpx2.Response(200, json={"backend": "httpx2"})

    c1 = wrap_fail_open(httpx.Client(base_url=DIRECT_URL, transport=httpx.MockTransport(h1)), PROXY_URL, failure_threshold=2)
    c2 = wrap_fail_open(httpx2.Client(base_url=DIRECT_URL, transport=httpx2.MockTransport(h2)), PROXY_URL, failure_threshold=2)
    ac = wrap_fail_open(
        anthropic.Anthropic(api_key="test-key", max_retries=0),
        PROXY_ROOT,
        proxy_transport=httpx2.MockTransport(lambda r: (_ for _ in ()).throw(AssertionError("breaker should be open"))),
        direct_transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=_anthropic_message("bypassed"))),
    )

    assert isinstance(c1._transport, httpx.BaseTransport)
    assert isinstance(c2._transport, httpx2.BaseTransport)
    assert c1._transport.core.breaker is c2._transport.core.breaker is ac._client._transport.core.breaker

    r1 = c1.get("/ping")
    r2 = c2.get("/ping")
    assert isinstance(r1, httpx.Response) and not isinstance(r1, httpx2.Response)
    assert isinstance(r2, httpx2.Response) and not isinstance(r2, httpx.Response)
    assert r1.json() == {"backend": "httpx"}
    assert r2.json() == {"backend": "httpx2"}
    assert proxy_hits == ["httpx", "httpx2"]

    # Shared breaker is now open, so Anthropic bypasses proxy immediately.
    msg = ac.messages.create(model="claude-sonnet-4-5", max_tokens=8, messages=[{"role": "user", "content": "hi"}])
    assert msg.content[0].text == "bypassed"
    assert get_route_metadata(r1).fallback_reason == "http_503"
    assert get_route_metadata(r2).fallback_reason == "http_503"


# ── Subprocess isolation: httpx2-only, httpx-only, and alias_httpx ────────


def test_subprocess_httpx2_only():
    code = """
import asyncio, sys

class _Block:
    def find_spec(self, fullname, path, target=None):
        if fullname == "httpx" or fullname.startswith("httpx."):
            raise ModuleNotFoundError("No module named 'httpx'", name=fullname)
        return None

for k in list(sys.modules):
    if k == "httpx" or k.startswith("httpx."):
        del sys.modules[k]
sys.modules["httpx"] = None
sys.meta_path.insert(0, _Block())

import httpx2
from humax_overrides import AsyncFailOpenTransport, FailOpenTransport, fail_open, get_route_metadata, wrap_fail_open

assert fail_open.httpx is None
assert fail_open.httpx2 is httpx2

t = FailOpenTransport(env={})
assert isinstance(t, httpx2.BaseTransport)
assert isinstance(t.proxy_transport, httpx2.HTTPTransport)
t.close()

def handler(req):
    assert isinstance(req, httpx2.Request)
    if req.url.host == "proxy.example":
        return httpx2.Response(502)
    return httpx2.Response(200, json={"ok": True})

c = wrap_fail_open(httpx2.Client(base_url="https://provider.example/v1", transport=httpx2.MockTransport(handler)), "http://proxy.example:4000/v1")
r = c.post("/chat", json={"a": 1})
assert isinstance(r, httpx2.Response) and r.json() == {"ok": True}
assert get_route_metadata(r).fallback_reason == "http_502"

async def run():
    async with httpx2.AsyncClient(base_url="https://provider.example/v1", transport=httpx2.MockTransport(handler)) as ac:
        wrap_fail_open(ac, "http://proxy.example:4000/v1")
        assert isinstance(ac._transport, AsyncFailOpenTransport)
        assert isinstance(ac._transport, httpx2.AsyncBaseTransport)
        ar = await ac.post("/chat", json={"a": 2})
        assert ar.json() == {"ok": True}

asyncio.run(run())
print("HTTPX2_ONLY_OK")
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "HTTPX2_ONLY_OK" in proc.stdout


def test_subprocess_httpx_only():
    pytest.importorskip("httpx")
    code = """
import sys

class _Block:
    def find_spec(self, fullname, path, target=None):
        if fullname == "httpx2" or fullname.startswith("httpx2."):
            raise ModuleNotFoundError("No module named 'httpx2'", name=fullname)
        return None

for k in list(sys.modules):
    if k == "httpx2" or k.startswith("httpx2."):
        del sys.modules[k]
sys.modules["httpx2"] = None
sys.meta_path.insert(0, _Block())

import httpx
from humax_overrides import FailOpenTransport, fail_open, get_route_metadata, wrap_fail_open

assert fail_open.httpx is httpx
assert fail_open.httpx2 is None

t = FailOpenTransport(env={})
assert isinstance(t, httpx.BaseTransport)
assert isinstance(t.proxy_transport, httpx.HTTPTransport)
t.close()

def handler(req):
    assert isinstance(req, httpx.Request)
    if req.url.host == "proxy.example":
        raise httpx.ConnectError("down", request=req)
    return httpx.Response(200, json={"ok": True})

c = wrap_fail_open(httpx.Client(base_url="https://provider.example/v1", transport=httpx.MockTransport(handler)), "http://proxy.example:4000/v1")
r = c.get("/chat")
assert isinstance(r, httpx.Response) and r.json() == {"ok": True}
assert get_route_metadata(r).fallback_reason == "connect_error"
print("HTTPX_ONLY_OK")
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "HTTPX_ONLY_OK" in proc.stdout


def test_subprocess_httpx2_alias_httpx():
    code = """
import sys
for k in list(sys.modules):
    if k in ("httpx", "httpcore") or k.startswith(("httpx.", "httpcore.")):
        del sys.modules[k]

import httpx2
httpx2.alias_httpx()
import httpx
assert httpx is httpx2

from humax_overrides import FailOpenTransport, fail_open, wrap_fail_open

assert fail_open.httpx is httpx2 and fail_open.httpx2 is httpx2
c = wrap_fail_open(
    httpx.Client(base_url="https://provider.example/v1", transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"ok": 1}))),
    "http://proxy.example:4000/v1",
)
assert isinstance(c._transport, FailOpenTransport)
assert c.get("/ping").json() == {"ok": 1}
print("ALIAS_HTTPX_OK")
"""
    proc = _run_subprocess(code)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "ALIAS_HTTPX_OK" in proc.stdout
