"""Hardening tests for Client, HumaxError, and config helpers."""
from __future__ import annotations

import http.server
import threading
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from humax_sdk import Client, HumaxError, build
from humax_sdk import client as client_mod
from humax_sdk.config import Config, FINAL_CHECK_GRANT_HEADER, check_humax_api_key, resolve_final_check_grant


def _make_client(
    handler: Any,
    *,
    api_key: str = "k",
    endpoint: str = "https://aq.test",
    sleeps: list[float] | None = None,
    timeout_s: float = 60.0,
) -> Client:
    return Client(
        Config(None, api_key, endpoint, "https://aq.test"),
        transport=httpx.MockTransport(handler),
        sleep=(sleeps.append if sleeps is not None else (lambda _: None)),
        timeout_s=timeout_s,
    )


class _BrokenStr:
    def __str__(self) -> str:
        raise RuntimeError("str failed")


# ── Error scrubbing, capping, and safe coercion ──────────────────────────


def test_error_scrubs_known_token_patterns_in_message_fix_code_string_and_list() -> None:
    sk_token = "-".join(["sk", "synthetic1234567890abcdef"])
    tokens = [
        "humax_live_synthetic_token_val",
        "aq_live_synthetic_token_val",
        "Bearer synthetic_bearer_tok",
        "fcg_synthetic_grant_tok",
        sk_token,
    ]
    payloads: list[Any] = [
        {
            "code": "bad_humax_live_code_secret",
            "message": f"Rejected {' '.join(tokens)}",
            "fix": "Retry without humax_live_fix_secret or fcg_fix_secret",
        },
        f"Leak {' '.join(tokens)}",
        [{"loc": ["body", "token"], "msg": f"Invalid {' '.join(tokens)}"}],
    ]
    for detail in payloads:
        c = _make_client(lambda _, d=detail: httpx.Response(400, json={"detail": d}))
        try:
            with pytest.raises(HumaxError) as exc:
                c.datasets()
            err = exc.value
            combined = f"{err} {err.message} {err.fix or ''} {err.code or ''}"
            for tok in tokens:
                assert tok not in combined
            assert "humax_live_fix_secret" not in combined
            assert "fcg_fix_secret" not in combined
            assert "humax_live_code_secret" not in combined
            assert "[REDACTED]" in combined
        finally:
            c.close()


def test_error_scrubs_opaque_api_key_and_grant_across_all_client_methods() -> None:
    opaque_key = "opaqueKeyValue98765"
    opaque_grant = "opaqueGrantValue43210"
    payloads: list[Any] = [
        {"message": f"bad {opaque_key}", "fix": f"drop {opaque_grant}", "code": f"err_{opaque_key}"},
        f"echo {opaque_key} and {opaque_grant}",
        [{"loc": ["body", "field"], "msg": f"rejected {opaque_key} / {opaque_grant}"}],
    ]
    for detail in payloads:
        c = _make_client(lambda _, d=detail: httpx.Response(400, json={"detail": d}), api_key=opaque_key)
        try:
            for call in (
                lambda: c.get("/v1/datasets", final_check_grant=opaque_grant),
                lambda: c.post("/v1/items", {"ok": True}, final_check_grant=opaque_grant),
                lambda: c.request("GET", "/v1/datasets", final_check_grant=opaque_grant),
                lambda: c.rows("ds-1", split="held_out", final_check_grant=opaque_grant),
            ):
                with pytest.raises(HumaxError) as exc:
                    call()
                err = exc.value
                combined = f"{err} {err.message} {err.fix or ''} {err.code or ''}"
                assert opaque_key not in combined
                assert opaque_grant not in combined
                assert "[REDACTED]" in combined
        finally:
            c.close()


def test_error_does_not_mangle_short_api_key_or_grant() -> None:
    c = _make_client(
        lambda _: httpx.Response(400, json={"detail": "unknown key format"}),
        api_key="k",
    )
    try:
        with pytest.raises(HumaxError) as exc:
            c.get("/v1/datasets", final_check_grant="key")
        assert exc.value.message == "unknown key format"
    finally:
        c.close()


def test_error_caps_detail_lengths_and_scrubs_before_truncating() -> None:
    c = _make_client(
        lambda _: httpx.Response(
            500,
            json={"detail": {"message": "m" * 5000, "fix": "f" * 5000, "code": "c" * 5000}},
        )
    )
    try:
        with pytest.raises(HumaxError) as exc:
            c.datasets()
        assert len(exc.value.message) <= 1000
        assert len(exc.value.fix or "") <= 1000
        assert len(exc.value.code or "") <= 1000
    finally:
        c.close()

    c_str = _make_client(lambda _: httpx.Response(400, json={"detail": "s" * 5000}))
    try:
        with pytest.raises(HumaxError) as exc:
            c_str.datasets()
        assert len(exc.value.message) <= 300
    finally:
        c_str.close()

    c_list = _make_client(
        lambda _: httpx.Response(422, json={"detail": [{"loc": ["body"] + ["x"] * 2000, "msg": "e" * 5000}]})
    )
    try:
        with pytest.raises(HumaxError) as exc:
            c_list.datasets()
        assert len(exc.value.message) <= 1000
    finally:
        c_list.close()

    boundary_token = "-".join(["sk", "boundary1234567890abcdef"])
    c_bound = _make_client(lambda _: httpx.Response(400, json={"detail": {"message": "a" * 995 + boundary_token}}))
    try:
        with pytest.raises(HumaxError) as exc:
            c_bound.datasets()
        assert len(exc.value.message) <= 1000
        assert "sk-boundary" not in exc.value.message
    finally:
        c_bound.close()


def test_error_handles_non_sequence_loc_and_non_dict_list_items() -> None:
    for detail in (
        [{"loc": "body.field", "msg": "bad"}],
        [{"loc": 123, "msg": "bad"}],
        [{"loc": {"a": 1}, "msg": "bad"}],
        [{"loc": None, "msg": "bad"}],
        ["not-a-dict"],
        [123],
        [None],
        [],
    ):
        c = _make_client(lambda _, d=detail: httpx.Response(422, json={"detail": d}))
        try:
            with pytest.raises(HumaxError) as exc:
                c.datasets()
            assert exc.value.status == 422
            assert isinstance(str(exc.value), str)
            assert "o.d.y" not in exc.value.message
        finally:
            c.close()

    class _FakeResp:
        status_code = 422

        def json(self) -> Any:
            return {"detail": [{"loc": ("body", "nested", 0, _BrokenStr()), "msg": _BrokenStr()}]}

    err = client_mod._error(_FakeResp())  # type: ignore[arg-type]
    assert "nested.0.[unstringifiable]" in err.message
    assert isinstance(str(err), str)

    class _BytesLocResp:
        status_code = 422

        def json(self) -> Any:
            return {"detail": [{"loc": b"body", "msg": "bad"}]}

    err_bytes = client_mod._error(_BytesLocResp())  # type: ignore[arg-type]
    assert "111.100" not in err_bytes.message


def _refusal(detail: Any, *, status: int = 422, api_key: str = "k") -> HumaxError:
    c = _make_client(lambda _: httpx.Response(status, json={"detail": detail}), api_key=api_key)
    try:
        with pytest.raises(HumaxError) as exc:
            c.datasets()
        return exc.value
    finally:
        c.close()


def test_error_names_the_refused_fields_of_an_object_detail() -> None:
    opaque_key = "opaqueKeyValue98765"
    base = {"code": "invalid_request", "message": "Some fields are not valid.", "fix": "Check the fields named in errors."}
    errors: list[Any] = [
        {"type": "greater_than_equal", "loc": ["body", "discovery_budget", "monthly_budget_usd"],
         "msg": "Input should be greater than or equal to 0", "input": "INPUT_VALUE"},
        {"loc": ["body", "rows", 3, "split"], "msg": f"Rejected {opaque_key} and humax_live_synthetic_token_val."},
        {"loc": ["query", "limit"], "msg": "Input should be less than or equal to 500"},
        {"loc": ["body"], "msg": "Field required"},
    ]
    malformed: list[Any] = [None, 7, "text", [], {}, {"msg": "no loc"}, {"loc": ["body", "x"]}, {"loc": "body.x", "msg": "bad"}, {"loc": [], "msg": "bad"},
                            {"loc": ["body", {"input": "INPUT_VALUE"}], "msg": "bad"}, {"loc": ["body", "x"], "msg": {"input": "INPUT_VALUE"}},
                            {"loc": ["body", "x"], "msg": " "}]
    err = _refusal({**base, "errors": [*malformed, *errors]}, api_key=opaque_key)
    assert err.message == (
        "Some fields are not valid. discovery_budget.monthly_budget_usd: Input should be greater than or equal to 0; "
        "rows.3.split: Rejected [REDACTED] and [REDACTED]; query.limit: Input should be less than or equal to 500; body: Field required.")
    assert (err.fix, err.code, err.status) == (base["fix"], "invalid_request", 422)
    # At most five fields, inside the limit of every message, and a cut never leaves part of a secret.
    many = _refusal({**base, "errors": [{"loc": ["body", f"field_{i}"], "msg": "Field required"} for i in range(9)]})
    assert many.message.count("Field required") == 5 and "field_4" in many.message and "field_5" not in many.message
    text = "x" * (1000 - len(base["message"]) - len(" a: ") - 6)
    assert "opaque" not in _refusal({**base, "errors": [{"loc": ["body", "a"], "msg": text + opaque_key}]}, api_key=opaque_key).message
    assert len(_refusal({**base, "errors": [{"loc": ["body"] + ["x"] * 2000, "msg": "e" * 5000}]}).message) == 1000
    # Without a usable list, and for any other status, the answer reads as before.
    for unusable in (None, {}, "text", 7, [], malformed, {"loc": ["body", "x"], "msg": "bad"}):
        assert _refusal({**base, "errors": unusable}).message == base["message"]
    assert _refusal(base).message == base["message"]
    assert _refusal({**base, "errors": errors}, status=409).message == base["message"]


def test_error_coerces_non_string_detail_fields_and_humax_error_str_never_raises() -> None:
    for detail in (
        {"message": 42, "fix": 99, "code": 7},
        {"message": {"nested": "value"}, "fix": ["x"], "code": {"k": "v"}},
        {"message": ["a", "b"], "fix": None, "code": None},
        {"message": None, "fix": None, "code": None},
        {"message": "", "fix": None, "code": None},
        {"message": {}, "fix": None, "code": None},
        {"message": [], "fix": None, "code": None},
    ):
        c = _make_client(lambda _, d=detail: httpx.Response(400, json={"detail": d}))
        try:
            with pytest.raises(HumaxError) as exc:
                c.datasets()
            assert isinstance(exc.value.message, str)
            assert exc.value.message != ""
            assert exc.value.fix is None
            assert exc.value.code is None
            assert isinstance(str(exc.value), str)
        finally:
            c.close()

    class _BrokenMsgResp:
        status_code = 400

        def json(self) -> Any:
            return {"detail": {"message": _BrokenStr(), "fix": _BrokenStr(), "code": _BrokenStr()}}

    err = client_mod._error(_BrokenMsgResp())  # type: ignore[arg-type]
    assert err.message == "[unstringifiable]"
    assert isinstance(str(err), str)

    for msg, fix in (
        (123, None),
        (123, 0),
        (123, False),
        (123, ""),
        (None, None),
        (_BrokenStr(), _BrokenStr()),
        ({"a": 1}, ["b"]),
    ):
        e = HumaxError(msg, fix)  # type: ignore[arg-type]
        assert isinstance(e.message, str)
        assert isinstance(str(e), str)

    mutated = HumaxError("ok")
    mutated.message = 456  # type: ignore[assignment]
    mutated.fix = 0  # type: ignore[assignment]
    assert isinstance(str(mutated), str)

    c_401 = _make_client(lambda _: httpx.Response(401, json={"detail": {"message": "denied", "fix": 123}}))
    try:
        with pytest.raises(HumaxError) as exc:
            c_401.datasets()
        assert exc.value.fix and "API key" in exc.value.fix
    finally:
        c_401.close()

    for raw_body in (b"null", b"[]", b'"plain"', b"123"):
        c_raw = _make_client(lambda _, b=raw_body: httpx.Response(400, content=b, headers={"Content-Type": "application/json"}))
        try:
            with pytest.raises(HumaxError) as exc:
                c_raw.datasets()
            assert exc.value.status == 400
            assert isinstance(str(exc.value), str)
        finally:
            c_raw.close()


def test_transport_error_scrubs_embedded_credentials_and_opaque_secrets() -> None:
    opaque_key = "opaqueEndpointKey99"

    def boom(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    c = _make_client(boom, api_key=opaque_key, endpoint=f"https://user:pass@aq.test/{opaque_key}")
    try:
        with pytest.raises(HumaxError) as exc:
            c.datasets()
        text = str(exc.value)
        assert "pass" not in text
        assert opaque_key not in text
        assert "[REDACTED]" in text
    finally:
        c.close()


# ── Timeout, header validation, non-retryable errors, JSON bodies ────────


@pytest.mark.parametrize("bad", [True, False, "5", None, float("nan"), float("inf"), float("-inf"), -0.001, -1])
def test_client_rejects_invalid_timeout_s(bad: Any) -> None:
    with pytest.raises(HumaxError) as exc:
        _make_client(lambda _: httpx.Response(200, json=[]), timeout_s=bad)
    assert "timeout_s" in exc.value.message
    assert exc.value.fix


@pytest.mark.parametrize("good", [0, 0.0, 1.5, 60])
def test_client_accepts_non_negative_finite_timeout_s(good: float) -> None:
    c = _make_client(lambda _: httpx.Response(200, json=[]), timeout_s=good)
    try:
        assert c.datasets() == []
    finally:
        c.close()


@pytest.mark.parametrize("bad", [True, False, "5", None, float("nan"), float("inf"), float("-inf"), -1])
def test_request_rejects_invalid_timeout_override(bad: Any) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls > 5:
            raise AssertionError("unbounded loop")
        return httpx.Response(200, json=[])

    c = _make_client(handler)
    try:
        with pytest.raises(HumaxError) as exc:
            c.request("GET", "/v1/datasets", timeout=bad)
        assert "timeout" in exc.value.message
        assert exc.value.fix
        assert calls == 0
    finally:
        c.close()


def test_request_allows_valid_timeout_override() -> None:
    c = _make_client(lambda _: httpx.Response(200, json=[]))
    try:
        assert c.request("GET", "/v1/datasets", timeout=0) == []
        assert c.request("GET", "/v1/datasets", timeout=httpx.Timeout(5.0)) == []
    finally:
        c.close()


@pytest.mark.parametrize(
    "bad_char",
    ["\x00", "\x01", "\x09", "\x0a", "\x0b", "\x0c", "\x0d", "\x1f", "\x7f", "\x80", "\x85", "\x9f", "\xa0", "\xe9", "\xff", "\u0100", "\u2603"],
)
def test_config_rejects_control_and_non_ascii_chars_in_api_key_and_grant(bad_char: str) -> None:
    for bad_key in (f"opaque_key_{bad_char}_tail", f"opaque_key_tail{bad_char}"):
        with pytest.raises(HumaxError) as exc:
            check_humax_api_key(bad_key)
        assert exc.value.code == "invalid_api_key"
        assert exc.value.fix
        assert "opaque_key_" not in str(exc.value)
        assert bad_char not in str(exc.value)

    for bad_grant in (f"opaque_grant_{bad_char}_tail", f"opaque_grant_tail{bad_char}"):
        with pytest.raises(HumaxError) as exc:
            resolve_final_check_grant(bad_grant)
        assert exc.value.fix
        assert "opaque_grant_" not in str(exc.value)
        assert bad_char not in str(exc.value)


def test_config_accepts_space_padded_key_and_grant_and_blank_grant() -> None:
    assert check_humax_api_key("  humax_live_valid  ") == "humax_live_valid"
    assert resolve_final_check_grant("  fcg_valid  ") == "fcg_valid"
    assert resolve_final_check_grant("   ") is None
    assert resolve_final_check_grant(None) is None
    cfg = build("p", "  humax_live_valid  ", "https://aq.test")
    assert cfg.api_key == "humax_live_valid"


def test_custom_headers_reject_invalid_names_and_values_before_network() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={})

    c = _make_client(handler, sleeps=sleeps)
    try:
        for bad_char in ("\x00", "\x09", "\x0a", "\x0b", "\x0c", "\x0d", "\x1f", "\x7f", "\x80", "\x85", "\x9f", "\xa0", "\xe9", "\u0100", "\u2603"):
            with pytest.raises(HumaxError) as exc:
                c.get("/v1/items", headers={"X-Custom": f"hdr_secret_{bad_char}_tail"})
            assert "hdr_secret_" not in str(exc.value)
            assert bad_char not in str(exc.value)
            assert exc.value.fix

        for bad_name in ("", "Bad Header", "X:Bad", "X\nBad", "X\x00Bad", "X-\xe9", 123):
            with pytest.raises(HumaxError) as exc:
                c.get("/v1/items", headers={bad_name: "ok"})  # type: ignore[dict-item]
            assert exc.value.fix

        with pytest.raises(HumaxError):
            c.get("/v1/items", headers={"X-Custom": 123})  # type: ignore[dict-item]

        with pytest.raises(HumaxError):
            c.request("GET", "/v1/items", headers=[("X-Custom", "ok")])

        assert calls == 0
        assert sleeps == []
    finally:
        c.close()


def test_httpx_accepts_every_printable_ascii_char_allowed_by_validator() -> None:
    for cp in range(0x20, 0x7F):
        ch = chr(cp)
        key = f"a{ch}b"
        assert check_humax_api_key(key) == key
        assert resolve_final_check_grant(key) == key
        req = httpx.Request("GET", "https://aq.test/v1/items", headers={"X-Test": key})
        assert req.headers["X-Test"] == key


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda s: httpx.LocalProtocolError(f"Illegal header Bearer {s}"),
        lambda s: httpx.InvalidURL(f"Bad URL https://user:{s}@aq.test"),
        lambda s: httpx.UnsupportedProtocol(f"Unsupported scheme for {s}"),
        lambda s: UnicodeEncodeError("ascii", s, 0, 1, "ordinal not in range(128)"),
    ],
)
def test_request_does_not_retry_local_protocol_invalid_url_or_unsupported_protocol(exc_factory: Any) -> None:
    secret = "opaqueLocalErrSecret99"
    calls = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise exc_factory(secret)

    c = _make_client(handler, api_key=secret, sleeps=sleeps)
    try:
        with pytest.raises(HumaxError) as exc:
            c.get("/v1/datasets")
        assert calls == 1
        assert sleeps == []
        assert secret not in str(exc.value)
        assert exc.value.fix
    finally:
        c.close()


def test_request_still_retries_remote_protocol_error_on_reads() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.RemoteProtocolError("server closed early")
        return httpx.Response(200, json=[])

    c = _make_client(handler, sleeps=sleeps)
    try:
        assert c.datasets() == []
        assert calls == 2
        assert sleeps == [1]
    finally:
        c.close()


def test_request_does_not_retry_non_json_serializable_bodies() -> None:
    calls = 0
    sleeps: list[float] = []
    seen_ct: list[str | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        seen_ct.append(req.headers.get("content-type"))
        return httpx.Response(200, json={"ok": True})

    c = _make_client(handler, sleeps=sleeps)
    try:
        circular: dict[str, Any] = {}
        circular["self"] = circular
        for bad_body in (
            {"x": object()},
            {"x": float("nan")},
            {"x": float("inf")},
            circular,
            {"x": "\ud800"},
        ):
            with pytest.raises(HumaxError) as exc:
                c.request("POST", "/v1/items", json=bad_body, retry_server_errors=True)
            assert "JSON" in exc.value.message
            assert "could not be reached" not in exc.value.message
            assert exc.value.fix
        assert calls == 0
        assert sleeps == []

        assert c.post("/v1/items", {"ok": True}, headers={"content-type": "application/merge-patch+json"}) == {"ok": True}
        assert c.post("/v1/items", {"ok": True}) == {"ok": True}
        assert c.request("POST", "/v1/items", json=None) == {"ok": True}
        assert seen_ct == ["application/merge-patch+json", "application/json", None]
    finally:
        c.close()


def test_local_server_205_and_local_protocol_error_not_retried() -> None:
    hits = 0

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nonlocal hits
            hits += 1
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            self.send_response(205)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            nonlocal hits
            hits += 1
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"[]")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    sleeps: list[float] = []
    client = Client(
        Config(None, "  k_valid  ", f"http://127.0.0.1:{port}", f"http://127.0.0.1:{port}"),
        sleep=sleeps.append,
    )
    try:
        assert client.post("/v1/reset", {}) is None
        assert hits == 1

        with pytest.raises(HumaxError) as exc:
            client.get("/v1/items", headers={"X-Space": " padded "})
        assert "LocalProtocolError" in exc.value.message
        assert sleeps == []
        assert hits == 1
    finally:
        client.close()
        server.shutdown()
        server.server_close()


def test_grant_header_deduplicates_case_insensitively() -> None:
    seen: list[list[tuple[str, str]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append([(k, v) for k, v in req.headers.multi_items() if k.lower() == FINAL_CHECK_GRANT_HEADER.lower()])
        return httpx.Response(200, json={})

    c = _make_client(handler)
    try:
        c.get("/v1/items", headers={"x-humax-final-check-grant": "old"}, final_check_grant="new")
        assert seen == [[(FINAL_CHECK_GRANT_HEADER.lower(), "new")]]
    finally:
        c.close()


# ── rows() pagination guards ─────────────────────────────────────────────


@pytest.mark.parametrize("payload", ['{"rows":[]}', '"oops"', "123", "null", "true"])
def test_rows_rejects_non_list_json(payload: str) -> None:
    c = _make_client(lambda _: httpx.Response(200, content=payload.encode("utf-8"), headers={"Content-Type": "application/json"}))
    try:
        with pytest.raises(HumaxError) as exc:
            c.rows("ds-1")
        assert exc.value.code == "invalid_response"
        assert exc.value.fix
    finally:
        c.close()


@pytest.mark.parametrize("bad_size", [0, -1, 1.5, True, "2"])
def test_rows_rejects_invalid_page_size(monkeypatch: pytest.MonkeyPatch, bad_size: Any) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls > 5:
            raise AssertionError("unbounded loop")
        return httpx.Response(200, json=[])

    monkeypatch.setattr(client_mod, "PAGE", bad_size)
    c = _make_client(handler)
    try:
        with pytest.raises(HumaxError) as exc:
            c.rows("ds-1")
        assert exc.value.fix
        assert calls == 0
    finally:
        c.close()


def test_rows_stops_on_repeated_full_page_with_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_mod, "PAGE", 2)

    calls = 0

    def repeat_handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls > 5:
            raise AssertionError("unbounded loop")
        return httpx.Response(200, json=[{"id": "r1"}, {"id": "r2"}])

    c = _make_client(repeat_handler)
    try:
        with pytest.raises(HumaxError) as exc:
            c.rows("ds-1")
        assert exc.value.code == "invalid_response"
        assert calls == 2
    finally:
        c.close()

    cycle_pages = [[{"id": 1}, {"id": 2}], [{"id": 3}, {"id": 4}], [{"id": 1}, {"id": 3}]]
    idx = 0

    def cycle_handler(_: httpx.Request) -> httpx.Response:
        nonlocal idx
        page = cycle_pages[idx]
        idx += 1
        return httpx.Response(200, json=page)

    c_cycle = _make_client(cycle_handler)
    try:
        with pytest.raises(HumaxError) as exc:
            c_cycle.rows("ds-1")
        assert exc.value.code == "invalid_response"
        assert idx == 3
    finally:
        c_cycle.close()

    overlap_pages = [[{"id": "r1"}, {"id": "r2"}], [{"id": "r2"}, {"id": "r3"}], []]
    oidx = 0

    def overlap_handler(_: httpx.Request) -> httpx.Response:
        nonlocal oidx
        page = overlap_pages[oidx]
        oidx += 1
        return httpx.Response(200, json=page)

    c_overlap = _make_client(overlap_handler)
    try:
        assert len(c_overlap.rows("ds-1")) == 4
    finally:
        c_overlap.close()


def test_rows_stops_on_consecutive_repeated_idless_full_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_mod, "PAGE", 2)

    pages = [[{"a": 1, "b": 2}, {"input": "y"}], [{"b": 2, "a": 1}, {"input": "y"}]]
    idx = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal idx
        if idx >= len(pages):
            raise AssertionError("unbounded loop")
        p = pages[idx]
        idx += 1
        return httpx.Response(200, json=p)

    c = _make_client(handler)
    try:
        with pytest.raises(HumaxError) as exc:
            c.rows("ds-1")
        assert exc.value.code == "invalid_response"
        assert idx == 2
    finally:
        c.close()

    mixed_pages = [
        [{"input": "x"}, {"input": "y"}],
        [{"id": "r1", "input": "1"}, {"id": "r2", "input": "2"}],
        [{"input": "x"}, {"input": "y"}],
        [],
    ]
    midx = 0

    def mixed_handler(_: httpx.Request) -> httpx.Response:
        nonlocal midx
        p = mixed_pages[midx] if midx < len(mixed_pages) else []
        midx += 1
        return httpx.Response(200, json=p)

    c_mixed = _make_client(mixed_handler)
    try:
        assert len(c_mixed.rows("ds-1")) == 6
    finally:
        c_mixed.close()

    bool_pages = [[{"id": True}, {"id": False}], [{"id": 1}, {"id": 0}]]
    bidx = 0

    def bool_handler(_: httpx.Request) -> httpx.Response:
        nonlocal bidx
        p = bool_pages[bidx] if bidx < len(bool_pages) else []
        bidx += 1
        return httpx.Response(200, json=p)

    c_bool = _make_client(bool_handler)
    try:
        assert len(c_bool.rows("ds-1")) == 4
    finally:
        c_bool.close()


def test_rows_stops_at_max_row_pages_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_mod, "PAGE", 1)
    monkeypatch.setattr(client_mod, "MAX_ROW_PAGES", 3)
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls > 10:
            raise AssertionError("unbounded loop")
        return httpx.Response(200, json=[{"id": f"r{calls}"}])

    c = _make_client(handler)
    try:
        with pytest.raises(HumaxError) as exc:
            c.rows("ds-1")
        assert exc.value.code == "invalid_response"
        assert calls == 3
    finally:
        c.close()


# ── Retry-After HTTP-date parsing and 205 Reset Content ──────────────────


@pytest.mark.parametrize(
    "header,expected",
    [
        ("Thu, 17 Dec 2026 12:00:12 GMT", 12.0),
        ("Thu, 17 Dec 2026 11:59:00 GMT", 1.0),
        ("Thu, 17 Dec 2026 12:05:00 GMT", 30.0),
        ("Thursday, 17-Dec-26 12:00:14 GMT", 14.0),
        ("Sunday, 06-Nov-94 08:49:37 GMT", 1.0),
        ("Friday, 17-Dec-77 12:00:00 GMT", 1.0),
        ("Thursday, 17-Dec-76 12:00:00 GMT", 30.0),
        ("Thu Dec 17 12:00:18 2026", 18.0),
        ("Thu Dec  6 12:00:18 2026", 1.0),
        ("2.5", 2.5),
        ("0", 1.0),
        ("0.2", 1.0),
        ("  15  ", 15.0),
        ("9" * 308, 30.0),
        ("9" * 500, 10.0),
        ("-5", 10.0),
        ("5abc", 10.0),
        ("1.2.3", 10.0),
        ("NaN", 10.0),
        ("inf", 10.0),
        ("-inf", 10.0),
        ("", 10.0),
        (None, 10.0),
        ("not-a-date", 10.0),
        ("Thu, 2026-12-17T12:00:15Z", 10.0),
        ("Thu, 17 Dec 2026 12:00:15 +0000", 10.0),
        ("Foo, 17 Dec 2026 12:00:15 GMT", 10.0),
        ("Thu Dec 17 12:00:15 2026 GMT", 10.0),
        ("December 17, 2026 12:00:15 GMT", 10.0),
        ("Mon 123", 10.0),
        ("Thu, 30 Feb 2026 12:00:12 GMT", 10.0),
        ("Thu, 17 Dec 0000 12:00:12 GMT", 10.0),
        ("Thu, 17 Dec 2026 25:00:12 GMT", 10.0),
        ("Thu, 17 Dec 2026 12:00:12 GMT extra", 10.0),
    ],
)
def test_retry_after_parses_strict_http_dates_and_seconds(
    monkeypatch: pytest.MonkeyPatch, header: str | None, expected: float
) -> None:
    fixed_now = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC).timestamp()
    monkeypatch.setattr(time, "time", lambda: fixed_now)
    sleeps: list[float] = []
    first = True

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal first
        if first:
            first = False
            hdrs = {} if header is None else {"Retry-After": header}
            return httpx.Response(429, headers=hdrs, json={"detail": "slow"})
        return httpx.Response(200, json=[])

    c = _make_client(handler, sleeps=sleeps)
    try:
        assert c.datasets() == []
        assert sleeps == [expected]
    finally:
        c.close()


def test_retry_after_rejects_non_ascii_digits_in_helper() -> None:
    assert client_mod._parse_retry_after_s("\u0661\u0662") == 10.0


def test_205_reset_content_returns_none() -> None:
    c = _make_client(lambda _: httpx.Response(205))
    try:
        assert c.post("/v1/reset", {}) is None
    finally:
        c.close()


# ── Follow-up review hardening regressions ───────────────────────────────


def test_local_protocol_and_unicode_encode_errors_omit_raw_header_bytes() -> None:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    sleeps: list[float] = []
    client = Client(
        Config(None, "k", f"http://127.0.0.1:{port}", f"http://127.0.0.1:{port}"),
        sleep=sleeps.append,
    )
    try:
        with pytest.raises(HumaxError) as exc_grant:
            client.get("/v1/items", headers={FINAL_CHECK_GRANT_HEADER: "opaque\\grant12345 "})
        msg_grant = str(exc_grant.value)
        assert "LocalProtocolError" in msg_grant
        assert "grant12345" not in msg_grant
        assert "opaque" not in msg_grant

        with pytest.raises(HumaxError) as exc_auth:
            client.get("/v1/items", headers={"Authorization": "Token opaqueSecret12345 "})
        msg_auth = str(exc_auth.value)
        assert "LocalProtocolError" in msg_auth
        assert "opaqueSecret12345" not in msg_auth
        assert "Token" not in msg_auth
        assert sleeps == []
    finally:
        client.close()
        server.shutdown()
        server.server_close()

    def raise_unicode(_: httpx.Request) -> httpx.Response:
        raise UnicodeEncodeError("ascii", "custom_non_ascii_secr\xe9t", 21, 22, "ordinal not in range(128)")

    c_uni = _make_client(raise_unicode, sleeps=sleeps)
    try:
        with pytest.raises(HumaxError) as exc_uni:
            c_uni.get("/v1/items")
        msg_uni = str(exc_uni.value)
        assert "UnicodeEncodeError" in msg_uni
        assert "custom_non_ascii_secr" not in msg_uni
        assert sleeps == []
    finally:
        c_uni.close()


def test_rows_handles_large_integer_ids_without_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_mod, "PAGE", 1)
    big_id = 10**400 + 7
    pages = [[{"id": big_id}], [{"id": big_id + 1}], []]
    idx = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal idx
        p = pages[idx]
        idx += 1
        return httpx.Response(200, json=p)

    c = _make_client(handler)
    try:
        rows = c.rows("ds-1")
        assert [r["id"] for r in rows] == [big_id, big_id + 1]
    finally:
        c.close()

    rep_calls = 0

    def repeat_handler(_: httpx.Request) -> httpx.Response:
        nonlocal rep_calls
        rep_calls += 1
        if rep_calls > 5:
            raise AssertionError("unbounded loop")
        return httpx.Response(200, json=[{"id": big_id}])

    c_rep = _make_client(repeat_handler)
    try:
        with pytest.raises(HumaxError) as exc:
            c_rep.rows("ds-1")
        assert exc.value.code == "invalid_response"
        assert rep_calls == 2
    finally:
        c_rep.close()


@pytest.mark.parametrize(
    "other",
    [{"content": b"raw"}, {"content": ""}, {"data": {"a": "1"}}, {"files": {"f": b"x"}}],
)
def test_request_rejects_conflicting_body_args_with_json(other: dict[str, Any]) -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"ok": True})

    c = _make_client(handler, sleeps=sleeps)
    try:
        with pytest.raises(HumaxError) as exc:
            c.request("POST", "/v1/items", json={"ok": True}, retry_server_errors=True, **other)
        assert exc.value.fix
        assert calls == 0
        assert sleeps == []
        assert c.request("POST", "/v1/items", json={"ok": True}, content=None) == {"ok": True}
        assert c.request("POST", "/v1/items", json=None, content=b"raw") == {"ok": True}
    finally:
        c.close()


@pytest.mark.parametrize("huge", [10**400, -(10**400)], ids=["pos_10e400", "neg_10e400"])
def test_timeout_rejects_overflowing_integers(huge: int) -> None:
    with pytest.raises(HumaxError) as exc_init:
        _make_client(lambda _: httpx.Response(200, json=[]), timeout_s=huge)
    assert "timeout_s" in exc_init.value.message
    assert exc_init.value.fix

    c = _make_client(lambda _: httpx.Response(200, json=[]))
    try:
        with pytest.raises(HumaxError) as exc_req:
            c.request("GET", "/v1/items", timeout=huge)
        assert "timeout" in exc_req.value.message
        assert exc_req.value.fix
    finally:
        c.close()


def test_request_rejects_deeply_nested_json_with_humax_error() -> None:
    calls = 0
    nested: Any = []
    for _ in range(12000):
        nested = [nested]

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={})

    c = _make_client(handler)
    try:
        with pytest.raises(HumaxError) as exc:
            c.request("POST", "/v1/items", json=nested, retry_server_errors=True)
        assert "JSON" in exc.value.message
        assert exc.value.fix
        assert calls == 0
    finally:
        c.close()


def test_rows_idless_signature_uses_safe_error_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_mod, "PAGE", 1)
    c = _make_client(lambda _: httpx.Response(200, json=[]))
    calls = 0

    def fake_get(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls > 5:
            raise AssertionError("unbounded loop")
        return [{"x": _BrokenStr()}]

    monkeypatch.setattr(c, "get", fake_get)
    try:
        with pytest.raises(HumaxError) as exc:
            c.rows("ds-1")
        assert exc.value.code == "invalid_response"
        assert calls == 2
    finally:
        c.close()


def test_safe_error_text_normalizes_str_subclass_with_throwing_bool() -> None:
    class _WeirdStr(str):
        def __bool__(self) -> bool:
            raise RuntimeError("bool failed")

        def __len__(self) -> int:
            raise RuntimeError("len failed")

    class _ReturnsWeirdStr:
        def __str__(self) -> str:
            return _WeirdStr("normalized")

    err = HumaxError(_ReturnsWeirdStr(), _ReturnsWeirdStr(), code=_ReturnsWeirdStr())  # type: ignore[arg-type]
    assert type(err.message) is str
    assert type(err.fix) is str
    assert type(err.code) is str
    assert str(err) == "normalized normalized"
