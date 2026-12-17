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


def test_path_segments_are_encoded_and_invalid_ids_rejected() -> None:
    import hashlib
    import json
    from urllib.parse import quote

    from humax_sdk import client as client_mod

    seen: list[str] = []
    valid_uuid = "a0000000-0000-0000-0000-000000000001"
    canonical = json.dumps({"k": "v"}, sort_keys=True, separators=(",", ":"))
    bundle = {
        "id": hashlib.sha256(canonical.encode()).hexdigest(),
        "resource_id": valid_uuid,
        "agent_id": valid_uuid,
        "canonical_content": canonical,
        "content": {"k": "v"},
        "label": "prod",
        "label_revision": 1,
    }

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.raw_path.decode("ascii"))
        if "/rows" in req.url.path:
            return httpx.Response(200, json=[])
        if "/configuration-label" in req.url.path:
            return httpx.Response(200, json=bundle)
        return httpx.Response(200, json={})

    client = Client(
        Config(None, "test-key", "https://aq.test", "https://aq.test"),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    try:
        weird = "../a/b?c=1#d"
        enc = quote(weird, safe="")
        client.rows(weird)
        client._reconcile_reported_check({"id": weird, "name": "c", "kind": "reported", "decides_by": None}, "model", fill_decides_by=True)
        client.experiment(weird)
        client.development_check(weird)
        client.task_verdict(weird, "t-1")
        client.outcome_label_map(weird)
        client.cancel(weird)
        client.configuration(valid_uuid, "prod")
        client.pr_decision(valid_uuid, experiment_id=valid_uuid)
        client.pr_replay(valid_uuid)

        assert seen == [
            f"/v1/datasets/{enc}/rows?limit=1000&offset=0",
            f"/v1/scorers/{enc}",
            f"/v1/experiments/{enc}",
            f"/v1/experiments/{enc}?development_must_pass=true",
            f"/v1/experiments/{enc}/verdict?task_id=t-1",
            f"/v1/agent-tasks/{enc}/outcome-label-map",
            f"/v1/experiments/{enc}/cancel",
            f"/v1/connected-agents/{valid_uuid}/configuration-label?label=prod",
            f"/v1/agent-tasks/{valid_uuid}/pr-decision?experiment_id={valid_uuid}",
            f"/v1/experiments/pr-replay/{valid_uuid}",
        ]

        seen.clear()
        for bad in ("", ".", "..", "bad\nid", "bad\x00id", None):
            with pytest.raises(HumaxError):
                client_mod._encode_segment(bad, "id")  # type: ignore[arg-type]
            with pytest.raises(HumaxError):
                client.rows(bad)  # type: ignore[arg-type]
            with pytest.raises(HumaxError):
                client._reconcile_reported_check({"id": bad, "name": "c", "kind": "reported", "decides_by": None}, "model", fill_decides_by=True)
            with pytest.raises(HumaxError):
                client.experiment(bad)  # type: ignore[arg-type]
            with pytest.raises(HumaxError):
                client.development_check(bad)  # type: ignore[arg-type]
            with pytest.raises(HumaxError):
                client.task_verdict(bad, "t-1")  # type: ignore[arg-type]
            with pytest.raises(HumaxError):
                client.outcome_label_map(bad)  # type: ignore[arg-type]
            with pytest.raises(HumaxError):
                client.cancel(bad)  # type: ignore[arg-type]
        assert seen == []
    finally:
        client.close()
