"""Tests for ``humax doctor`` read-only preflight CLI."""
from __future__ import annotations

import io
import json
from typing import Any

import httpx
import pytest

from humax_sdk import cli, doctor


def _healthy_routes() -> dict[str, tuple[int, Any]]:
    return {
        "/healthz": (200, {"status": "ok"}),
        "/readyz": (200, {"status": "ready"}),
        "/auth/config": (200, {
            "mode": "oidc",
            "authority": "https://idp.example.com",
            "client_id": "humax-web",
            "redirect_uri": "https://humax.example.com/callback",
            "scope": "openid profile",
        }),
        "/v1/auth/me": (200, {
            "workspace_id": "ws-1",
            "user_id": "u-1",
            "role": "owner",
            "workspace_name": "Acme Prod",
            "user_name": "Operator",
        }),
        "/v1/llm-provider": (200, {
            "kind": "bedrock",
            "label": "AWS Bedrock",
            "min_retention_class": "Z",
            "retention": {"class": "Z", "effective_class": "Z", "basis": "contract"},
        }),
        "/v1/evidence/settings": (200, {
            "configured": True,
            "backend": "aws_kms",
            "algorithm": "ECDSA_SHA_256",
            "tsa_url": "https://tsa.example.com",
        }),
        "/v1/connections": (200, [
            {"id": "c-1", "kind": "aws", "name": "AWS Prod", "status": "ok", "last_test": {"ok": True}},
        ]),
        "/v1/connected-agents": (200, [
            {"id": "a-1", "name": "Support bot", "kind": "http", "last_trace_at": "2026-11-21T10:00:00Z"},
            {"id": "a-2", "name": "Sales bot", "kind": "otlp", "last_trace_at": None},
        ]),
    }


def _mock_transport(
    routes: dict[str, tuple[int, Any] | httpx.Response | Exception],
    seen: list[httpx.Request] | None = None,
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        outcome = routes.get(request.url.path)
        if outcome is None:
            return httpx.Response(404, json={"detail": "Not found"})
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, httpx.Response):
            return outcome
        status, body = outcome
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


def _run_cli(
    argv: list[str],
    routes: dict[str, tuple[int, Any] | Exception],
    *,
    seen: list[httpx.Request] | None = None,
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, out=out, err=err, transport=_mock_transport(routes, seen))
    return code, out.getvalue(), err.getvalue()


def test_doctor_all_healthy_authenticated_json_and_readonly(monkeypatch):
    monkeypatch.delenv("HUMAX_API_KEY", raising=False)
    monkeypatch.delenv("AQ_API_KEY", raising=False)
    seen: list[httpx.Request] = []
    code, stdout, stderr = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--token", "tok-live-secret-123", "--json"],
        _healthy_routes(),
        seen=seen,
    )
    assert code == 0
    assert stderr == ""
    data = json.loads(stdout)
    assert data["ok"] is True
    assert data["url"] == "https://humax.example.com"
    assert data["summary"] == {"pass": 8, "warn": 0, "fail": 0, "skip": 0}
    assert [c["id"] for c in data["checks"]] == [
        "liveness",
        "readiness",
        "auth_config",
        "identity",
        "llm_provider",
        "evidence_signing",
        "connections",
        "connected_agents",
    ]
    assert all(c["status"] == "pass" for c in data["checks"])
    # Strictly read-only GET requests, and public endpoints never receive the bearer token.
    assert len(seen) == 8
    assert all(req.method == "GET" for req in seen)
    for req in seen:
        if req.url.path in ("/healthz", "/readyz", "/auth/config"):
            assert "authorization" not in req.headers
        else:
            assert req.headers.get("authorization") == "Bearer tok-live-secret-123"
    assert "tok-live-secret-123" not in stdout


def test_doctor_unauthenticated_skips_authenticated_checks(monkeypatch):
    for var in ("HUMAX_TOKEN", "AQ_TOKEN", "HUMAX_API_KEY", "AQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    seen: list[httpx.Request] = []
    code, stdout, stderr = _run_cli(
        ["doctor", "--url", "https://humax.example.com"],
        _healthy_routes(),
        seen=seen,
    )
    assert code == 0
    assert stderr == ""
    assert [req.url.path for req in seen] == ["/healthz", "/readyz", "/auth/config"]
    assert "PASS" in stdout
    assert "SKIP" in stdout
    assert "--token / --api-key" in stdout
    assert "Summary: 3 pass, 0 warn, 0 fail, 5 skip (OK)" in stdout


def test_doctor_narrow_sdk_api_key_handles_403_gracefully():
    routes = _healthy_routes()
    routes["/v1/auth/me"] = (403, {"detail": "API key cannot read member identity"})
    routes["/v1/llm-provider"] = (403, {"detail": "Forbidden"})
    routes["/v1/evidence/settings"] = (403, {"detail": "Forbidden"})
    routes["/v1/connections"] = (403, {"detail": "Forbidden"})
    code, stdout, _ = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--api-key", "aq_live_narrow_key", "--json"],
        routes,
    )
    assert code == 0
    data = json.loads(stdout)
    by_id = {c["id"]: c for c in data["checks"]}
    assert by_id["identity"]["status"] == "pass"
    assert "Scoped SDK API key accepted" in by_id["identity"]["detail"]
    assert by_id["llm_provider"]["status"] == "skip"
    assert by_id["evidence_signing"]["status"] == "skip"
    assert by_id["connections"]["status"] == "skip"
    assert by_id["connected_agents"]["status"] == "pass"
    assert data["summary"] == {"pass": 5, "warn": 0, "fail": 0, "skip": 3}
    assert "aq_live_narrow_key" not in stdout


def test_doctor_403_on_me_and_agents_warns():
    routes = _healthy_routes()
    routes["/v1/auth/me"] = (403, {"detail": "Forbidden"})
    routes["/v1/connected-agents"] = (403, {"detail": "Forbidden"})
    code, stdout, _ = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--api-key", "aq_live_traces_only", "--json"],
        routes,
    )
    assert code == 0
    by_id = {c["id"]: c for c in json.loads(stdout)["checks"]}
    assert by_id["identity"]["status"] == "warn"
    assert by_id["identity"]["fix"] is not None
    assert by_id["connected_agents"]["status"] == "skip"


def test_doctor_warns_return_exit_zero_with_actionable_fixes():
    routes = _healthy_routes()
    routes["/auth/config"] = (200, {"mode": "development"})
    routes["/v1/llm-provider"] = (200, {
        "kind": "openai_compatible",
        "min_retention_class": "Z",
        "retention": {"class": "T", "effective_class": None, "basis": "unverified"},
    })
    routes["/v1/evidence/settings"] = (200, {"configured": False, "backend": None})
    routes["/v1/connections"] = (200, [
        {"id": "c-1", "kind": "aws", "name": "AWS Staging", "status": "ok", "last_test": {"ok": True}},
        {"id": "c-2", "kind": "azure", "name": "Azure Broken", "status": "failing", "last_test": {"ok": False}},
    ])
    routes["/v1/connected-agents"] = (200, [
        {"id": "a-1", "name": "New bot", "kind": "otlp", "last_trace_at": None},
    ])

    code, stdout, _ = _run_cli(
        ["doctor", "--url", "https://prod.example.com", "--token", "tok-1"],
        routes,
    )
    assert code == 0
    assert "Summary: 3 pass, 5 warn, 0 fail, 0 skip (OK)" in stdout
    assert stdout.count("Fix:") == 5
    assert "Azure Broken" in stdout
    assert "0 with live traces yet" in stdout


def test_doctor_development_auth_on_localhost_passes():
    routes = _healthy_routes()
    routes["/auth/config"] = (200, {"mode": "development"})
    code, stdout, _ = _run_cli(
        ["doctor", "--url", "http://localhost:8000", "--token", "tok-dev", "--json"],
        routes,
    )
    assert code == 0
    by_id = {c["id"]: c for c in json.loads(stdout)["checks"]}
    assert by_id["auth_config"]["status"] == "pass"
    assert "localhost" in by_id["auth_config"]["detail"]


def test_doctor_retention_below_minimum_warns():
    routes = _healthy_routes()
    routes["/v1/llm-provider"] = (200, {
        "kind": "anthropic",
        "min_retention_class": "Z",
        "retention": {"class": "T", "effective_class": "T", "basis": "account_setting"},
    })
    code, stdout, _ = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--token", "tok-1", "--json"],
        routes,
    )
    assert code == 0
    by_id = {c["id"]: c for c in json.loads(stdout)["checks"]}
    assert by_id["llm_provider"]["status"] == "warn"
    assert "below workspace minimum Z" in by_id["llm_provider"]["detail"]


def test_doctor_zero_agents_warns_and_zero_connections_passes():
    routes = _healthy_routes()
    routes["/v1/connections"] = (200, [])
    routes["/v1/connected-agents"] = (200, [])
    code, stdout, _ = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--token", "tok-1", "--json"],
        routes,
    )
    assert code == 0
    by_id = {c["id"]: c for c in json.loads(stdout)["checks"]}
    assert by_id["connections"]["status"] == "pass"
    assert by_id["connected_agents"]["status"] == "warn"
    assert "0 connected agents" in by_id["connected_agents"]["detail"]
    assert by_id["connected_agents"]["fix"] is not None


def test_doctor_hard_failures_return_exit_one():
    routes: dict[str, tuple[int, Any] | Exception] = _healthy_routes()
    routes["/healthz"] = httpx.ConnectError("connection refused")
    routes["/readyz"] = (503, {"status": "not_ready"})
    routes["/auth/config"] = (503, {"detail": "OIDC issuer URL is missing"})
    routes["/v1/auth/me"] = (401, {"detail": "Invalid token"})

    code, stdout, _ = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--token", "bad-tok", "--json"],
        routes,
    )
    assert code == 1
    data = json.loads(stdout)
    assert data["ok"] is False
    by_id = {c["id"]: c for c in data["checks"]}
    assert by_id["liveness"]["status"] == "fail"
    assert by_id["readiness"]["status"] == "fail"
    assert by_id["auth_config"]["status"] == "fail"
    assert by_id["identity"]["status"] == "fail"
    assert data["summary"]["fail"] == 4


def test_doctor_never_leaks_secrets_in_text_or_json():
    secret = "aq_live_SUPER_SECRET_NEVER_PRINT_99999"
    url_secret = "EMBEDDED_URL_PASSWORD_88888"
    routes: dict[str, tuple[int, Any] | Exception] = _healthy_routes()
    # Even if a server echoed the token back in an error detail, doctor must redact it.
    routes["/auth/config"] = (503, {"detail": f"echoed {secret}"})

    for extra_args in ([], ["--json"]):
        code, stdout, stderr = _run_cli(
            [
                "doctor",
                "--url", f"https://admin:{url_secret}@humax.example.com:8443/",
                "--api-key", secret,
                *extra_args,
            ],
            routes,
        )
        assert code == 1
        assert secret not in stdout
        assert secret not in stderr
        assert url_secret not in stdout
        assert url_secret not in stderr
        assert "https://humax.example.com:8443" in stdout


def test_doctor_reads_env_vars(monkeypatch):
    monkeypatch.setenv("AQ_API_URL", "https://env.example.com/")
    monkeypatch.setenv("HUMAX_API_KEY", "aq_live_env_secret")
    code, stdout, stderr = _run_cli(["doctor", "--json"], _healthy_routes())
    assert code == 0
    assert stderr == ""
    data = json.loads(stdout)
    assert data["url"] == "https://env.example.com"
    assert data["summary"]["pass"] == 8
    assert "aq_live_env_secret" not in stdout


@pytest.mark.parametrize("argv", [
    ["doctor"],
    ["doctor", "--url", "ftp://bad.example.com"],
    ["doctor", "--url", "https://humax.example.com", "--timeout", "0"],
    ["doctor", "--url", "https://humax.example.com", "--timeout", "-2"],
])
def test_doctor_invalid_arguments_exit_two(monkeypatch, argv):
    for var in ("HUMAX_API_URL", "AQ_API_URL", "HUMAX_ENDPOINT", "AQ_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)
    code, stdout, stderr = _run_cli(argv, _healthy_routes())
    assert code == doctor.USAGE
    assert stdout == ""
    assert "Error:" in stderr


def test_doctor_refuses_plain_http_with_credentials_for_non_localhost(monkeypatch):
    for var in ("HUMAX_TOKEN", "AQ_TOKEN", "HUMAX_API_KEY", "AQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    seen: list[httpx.Request] = []
    code, stdout, stderr = _run_cli(
        ["doctor", "--url", "http://humax.example.com", "--api-key", "humax_live_secret"],
        _healthy_routes(),
        seen=seen,
    )
    assert code == doctor.USAGE
    assert stdout == ""
    assert "Error:" in stderr and "https://" in stderr
    assert "humax_live_secret" not in stderr
    assert seen == []

    with pytest.raises(ValueError, match="https://"):
        doctor.run_doctor(
            "http://humax.example.com",
            token="humax_live_secret",
            transport=_mock_transport(_healthy_routes(), seen),
        )
    assert seen == []


def test_doctor_allows_http_localhost_with_credentials_and_remote_http_without_credentials(monkeypatch):
    for var in ("HUMAX_TOKEN", "AQ_TOKEN", "HUMAX_API_KEY", "AQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    routes = _healthy_routes()
    routes["/auth/config"] = (200, {"mode": "development"})

    code_local, stdout_local, stderr_local = _run_cli(
        ["doctor", "--url", "http://127.0.0.1:8000", "--api-key", "humax_live_secret", "--json"],
        routes,
    )
    assert code_local == 0 and stderr_local == ""
    assert json.loads(stdout_local)["ok"] is True

    code_unauth, stdout_unauth, stderr_unauth = _run_cli(
        ["doctor", "--url", "http://humax.example.com", "--json"],
        _healthy_routes(),
    )
    assert code_unauth == 0 and stderr_unauth == ""
    assert json.loads(stdout_unauth)["summary"] == {"pass": 3, "warn": 0, "fail": 0, "skip": 5}

    local_report = doctor.run_doctor(
        "http://127.0.0.1:8000",
        token="humax_live_secret",
        transport=_mock_transport(routes),
    )
    assert local_report.ok is True
    remote_unauth_report = doctor.run_doctor(
        "http://humax.example.com",
        token=None,
        transport=_mock_transport(_healthy_routes()),
    )
    assert remote_unauth_report.ok is True


def test_doctor_scoped_api_key_skips_401_human_session_checks_when_sdk_route_succeeds():
    routes = _healthy_routes()
    for path in ("/v1/auth/me", "/v1/llm-provider", "/v1/evidence/settings", "/v1/connections"):
        routes[path] = (401, {"detail": "Browser session required"})

    code, stdout, stderr = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--api-key", "humax_live_scoped_key", "--json"],
        routes,
    )
    assert code == 0
    assert stderr == ""
    data = json.loads(stdout)
    assert data["ok"] is True
    assert data["summary"] == {"pass": 4, "warn": 0, "fail": 0, "skip": 4}
    by_id = {c["id"]: c for c in data["checks"]}
    for check_id in ("identity", "llm_provider", "evidence_signing", "connections"):
        assert by_id[check_id]["status"] == "skip"
        assert "Requires browser session" in by_id[check_id]["detail"]
        assert by_id[check_id]["fix"] is None
    assert by_id["connected_agents"]["status"] == "pass"
    assert "humax_live_scoped_key" not in stdout


def test_doctor_invalid_or_revoked_api_key_fails_closed_when_sdk_route_returns_401():
    routes = _healthy_routes()
    for path in ("/v1/auth/me", "/v1/llm-provider", "/v1/evidence/settings", "/v1/connections", "/v1/connected-agents"):
        routes[path] = (401, {"detail": "Invalid or revoked API key"})

    code, stdout, stderr = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--api-key", "humax_live_revoked_key", "--json"],
        routes,
    )
    assert code == 1
    assert stderr == ""
    data = json.loads(stdout)
    assert data["ok"] is False
    assert data["summary"] == {"pass": 3, "warn": 0, "fail": 5, "skip": 0}
    by_id = {c["id"]: c for c in data["checks"]}
    for check_id in ("identity", "llm_provider", "evidence_signing", "connections", "connected_agents"):
        assert by_id[check_id]["status"] == "fail"
    assert "humax_live_revoked_key" not in stdout


def test_doctor_browser_token_401_fails_closed_even_when_connected_agents_returns_200():
    routes = _healthy_routes()
    for path in ("/v1/auth/me", "/v1/llm-provider", "/v1/evidence/settings", "/v1/connections"):
        routes[path] = (401, {"detail": "Session expired"})

    code, stdout, stderr = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--token", "eyJhbGciOiJSUzI1NiJ9.expired.sig", "--json"],
        routes,
    )
    assert code == 1
    assert stderr == ""
    data = json.loads(stdout)
    assert data["ok"] is False
    assert data["summary"] == {"pass": 4, "warn": 0, "fail": 4, "skip": 0}
    by_id = {c["id"]: c for c in data["checks"]}
    for check_id in ("identity", "llm_provider", "evidence_signing", "connections"):
        assert by_id[check_id]["status"] == "fail"
    assert by_id["connected_agents"]["status"] == "pass"


def test_doctor_scoped_api_key_fails_closed_on_non_list_html_agents_403_or_500():
    # 1. Proxy/SPA returning 200 HTML on /v1/connected-agents must not cause 401 checks to skip.
    html_routes: dict[str, tuple[int, Any] | httpx.Response | Exception] = _healthy_routes()
    for path in ("/v1/auth/me", "/v1/llm-provider", "/v1/evidence/settings", "/v1/connections"):
        html_routes[path] = (401, {"detail": "Browser session required"})
    html_routes["/v1/connected-agents"] = httpx.Response(
        200,
        text="<!doctype html><html><body>SPA fallback</body></html>",
        headers={"content-type": "text/html"},
    )
    code, stdout, _ = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--api-key", "humax_live_scoped_key", "--json"],
        html_routes,
    )
    assert code == 1
    data = json.loads(stdout)
    assert data["ok"] is False
    by_id = {c["id"]: c for c in data["checks"]}
    for check_id in ("identity", "llm_provider", "evidence_signing", "connections", "connected_agents"):
        assert by_id[check_id]["status"] == "fail"

    # 2. Valid key lacking agents:read (403 on /v1/connected-agents) fails closed on 401 human-only routes.
    forbidden_routes = _healthy_routes()
    for path in ("/v1/auth/me", "/v1/llm-provider", "/v1/evidence/settings", "/v1/connections"):
        forbidden_routes[path] = (401, {"detail": "Browser session required"})
    forbidden_routes["/v1/connected-agents"] = (403, {"detail": "Missing scope agents:read"})
    code, stdout, _ = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--api-key", "humax_live_traces_only", "--json"],
        forbidden_routes,
    )
    assert code == 1
    data = json.loads(stdout)
    assert data["ok"] is False
    by_id = {c["id"]: c for c in data["checks"]}
    assert by_id["connected_agents"]["status"] == "skip"
    for check_id in ("identity", "llm_provider", "evidence_signing", "connections"):
        assert by_id[check_id]["status"] == "fail"

    # 3. Non-401 HTTP 500 on a human-only route still fails closed even for an accepted scoped API key.
    server_err_routes = _healthy_routes()
    server_err_routes["/v1/auth/me"] = (401, {"detail": "Browser session required"})
    server_err_routes["/v1/llm-provider"] = (500, {"detail": "Internal error"})
    server_err_routes["/v1/evidence/settings"] = (401, {"detail": "Browser session required"})
    server_err_routes["/v1/connections"] = (401, {"detail": "Browser session required"})
    code, stdout, _ = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--api-key", "humax_live_scoped_key", "--json"],
        server_err_routes,
    )
    assert code == 1
    data = json.loads(stdout)
    assert data["ok"] is False
    by_id = {c["id"]: c for c in data["checks"]}
    assert by_id["llm_provider"]["status"] == "fail"
    assert by_id["identity"]["status"] == "skip"
    assert by_id["evidence_signing"]["status"] == "skip"
    assert by_id["connections"]["status"] == "skip"
    assert by_id["connected_agents"]["status"] == "pass"


def test_doctor_humax_api_key_env_var_skips_401_human_session_checks(monkeypatch):
    for var in ("HUMAX_TOKEN", "AQ_TOKEN", "HUMAX_API_KEY", "AQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HUMAX_API_KEY", "custom_env_scoped_key")

    routes = _healthy_routes()
    for path in ("/v1/auth/me", "/v1/llm-provider", "/v1/evidence/settings", "/v1/connections"):
        routes[path] = (401, {"detail": "Browser session required"})

    code, stdout, stderr = _run_cli(
        ["doctor", "--url", "https://humax.example.com", "--json"],
        routes,
    )
    assert code == 0
    assert stderr == ""
    data = json.loads(stdout)
    assert data["ok"] is True
    assert data["summary"] == {"pass": 4, "warn": 0, "fail": 0, "skip": 4}
    by_id = {c["id"]: c for c in data["checks"]}
    for check_id in ("identity", "llm_provider", "evidence_signing", "connections"):
        assert by_id[check_id]["status"] == "skip"
        assert "Requires browser session" in by_id[check_id]["detail"]
    assert by_id["connected_agents"]["status"] == "pass"
    assert "custom_env_scoped_key" not in stdout
