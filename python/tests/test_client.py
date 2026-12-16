"""Regression tests for Client HTTP status handling, non-JSON responses, and Retry-After."""
from __future__ import annotations

import httpx
import pytest

from humax_sdk import Client, HumaxError
from humax_sdk.config import Config


def test_redirect_302_raises_humax_error_instead_of_json_decode_error() -> None:
    client = Client(
        Config(None, "test-key", "https://aq.test", "https://aq.test"),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(302, headers={"Location": "https://login.example.com"}, text="<html>Login</html>")
        ),
        sleep=lambda _: None,
    )
    try:
        with pytest.raises(HumaxError) as exc:
            client.datasets()
        assert exc.value.status == 302
    finally:
        client.close()


def test_200_html_non_json_raises_humax_error_with_invalid_response_code() -> None:
    client = Client(
        Config(None, "test-key", "https://aq.test", "https://aq.test"),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, headers={"Content-Type": "text/html"}, text="<html><body>Sign in</body></html>")
        ),
        sleep=lambda _: None,
    )
    try:
        with pytest.raises(HumaxError) as exc:
            client.datasets()
        assert exc.value.status == 200
        assert exc.value.code == "invalid_response"
    finally:
        client.close()


@pytest.mark.parametrize("retry_after", ["NaN", "inf", "-inf"])
def test_429_non_finite_retry_after_falls_back_to_default_wait(retry_after: str) -> None:
    sleeps: list[float] = []
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": retry_after}, json={"detail": "rate limited"})
        return httpx.Response(200, json=[])

    client = Client(
        Config(None, "test-key", "https://aq.test", "https://aq.test"),
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
    )
    try:
        assert client.datasets() == []
        assert sleeps == [10.0]
    finally:
        client.close()


def test_204_no_content_returns_none() -> None:
    client = Client(
        Config(None, "test-key", "https://aq.test", "https://aq.test"),
        transport=httpx.MockTransport(lambda _: httpx.Response(204)),
        sleep=lambda _: None,
    )
    try:
        assert client.request("DELETE", "/v1/items/1") is None
    finally:
        client.close()
