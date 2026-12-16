"""``humax doctor``: read-only preflight checks against a live Humax OS host.

    humax doctor --url https://humax.example.com --token "$TOKEN"
    humax doctor --url https://humax.example.com --api-key "$HUMAX_API_KEY" --json

Runs strictly read-only ``GET`` requests for liveness, database readiness, auth/OIDC
configuration, caller identity, model provider ZDR retention posture, evidence
signing (KMS), cloud connections, and connected agents / live trace arrival.
Never prints tokens, API keys, or embedded URL credentials.

Exit codes: 0 when no check failed (PASS/WARN/SKIP only), 1 when any check
failed, 2 when CLI arguments are invalid.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Literal, TextIO
from urllib.parse import urlsplit, urlunsplit

import httpx

from . import __version__

OK, FAILED, USAGE = 0, 1, 2

CheckStatus = Literal["pass", "warn", "fail", "skip"]

_CLASS_RANK: dict[str, int] = {"X": 0, "T": 1, "Z": 2, "S": 3}
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_API_KEY_TOKEN = re.compile(r"\b(?:humax|aq)_live_\S+", re.IGNORECASE)
_BROWSER_SESSION_SKIP_DETAIL = "Requires browser session; skipped for scoped API key."


@dataclass(frozen=True)
class DoctorCheck:
    id: str
    name: str
    endpoint: str
    status: CheckStatus
    detail: str
    fix: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "endpoint": self.endpoint,
            "status": self.status,
            "detail": self.detail,
            "fix": self.fix,
        }


@dataclass(frozen=True)
class DoctorReport:
    url: str
    checks: tuple[DoctorCheck, ...]

    @property
    def summary(self) -> dict[str, int]:
        counts = {"pass": 0, "warn": 0, "fail": 0, "skip": 0}
        for check in self.checks:
            counts[check.status] += 1
        return counts

    @property
    def ok(self) -> bool:
        return self.summary["fail"] == 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "url": self.url,
            "summary": self.summary,
            "checks": [check.as_dict() for check in self.checks],
        }


def add_parser(sub: Any) -> None:
    doc = sub.add_parser(
        "doctor",
        help="Run read-only preflight checks against a Humax OS host.",
        description="Verifies API liveness, database readiness, auth/OIDC config, identity, "
                    "model provider retention posture, KMS evidence signing, cloud connections, "
                    "and connected agents / live trace arrival. Strictly read-only; never prints secrets.",
    )
    doc.add_argument(
        "--url", "--endpoint", dest="url",
        help="Humax OS base URL. Default: HUMAX_API_URL, AQ_API_URL, HUMAX_ENDPOINT, or AQ_ENDPOINT.",
    )
    auth = doc.add_mutually_exclusive_group()
    auth.add_argument("--token", help="Bearer session token for authenticated checks (never printed).")
    auth.add_argument(
        "--api-key", dest="api_key",
        help="Humax OS API key for authenticated checks (default: HUMAX_API_KEY / AQ_API_KEY; never printed).",
    )
    doc.add_argument("--timeout", type=float, default=10.0, help="Per-request timeout in seconds. Default: 10.")
    doc.add_argument("--json", action="store_true", help="Print deterministic JSON instead of a table.")


def _resolve_url(explicit: str | None) -> str | None:
    for candidate in (
        explicit,
        os.environ.get("HUMAX_API_URL"),
        os.environ.get("AQ_API_URL"),
        os.environ.get("HUMAX_ENDPOINT"),
        os.environ.get("AQ_ENDPOINT"),
    ):
        if candidate and candidate.strip():
            return candidate.strip().rstrip("/")
    return None


def _resolve_auth(token: str | None, api_key: str | None) -> tuple[str | None, bool]:
    for candidate, is_api_key in (
        (token, False),
        (api_key, True),
        (os.environ.get("HUMAX_TOKEN"), False),
        (os.environ.get("AQ_TOKEN"), False),
        (os.environ.get("HUMAX_API_KEY"), True),
        (os.environ.get("AQ_API_KEY"), True),
    ):
        if candidate and candidate.strip():
            return candidate.strip(), is_api_key
    return None, False


def _resolve_secret(token: str | None, api_key: str | None) -> str | None:
    return _resolve_auth(token, api_key)[0]


def _is_localhost(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host in _LOCAL_HOSTS or host.endswith(".localhost")


def _sanitize_url(url: str) -> str:
    """Drop any embedded userinfo from URLs before displaying or serializing."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def _scrub(text: str | None, secret: str | None) -> str | None:
    if text is None:
        return None
    cleaned = text.replace(secret, "[REDACTED]") if secret else text
    return _API_KEY_TOKEN.sub("[REDACTED]", cleaned)


def _extract_error_message(resp: httpx.Response) -> str | None:
    try:
        payload = resp.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    detail = payload.get("detail")
    if isinstance(detail, dict):
        msg = detail.get("message")
        return str(msg)[:200] if isinstance(msg, str) and msg.strip() else None
    if isinstance(detail, str) and detail.strip():
        return detail.strip()[:200]
    return None


@dataclass(frozen=True)
class _Probe:
    status_code: int | None
    payload: Any
    error: str | None
    error_detail: str | None


def _probe(client: httpx.Client, path: str, *, auth_header: str | None = None) -> _Probe:
    headers = {"Accept": "application/json", "User-Agent": f"humax-sdk/{__version__}"}
    if auth_header:
        headers["Authorization"] = auth_header
    try:
        resp = client.get(path, headers=headers)
    except httpx.TimeoutException:
        return _Probe(None, None, "Request timed out", None)
    except httpx.TransportError as exc:
        return _Probe(None, None, f"Unreachable ({type(exc).__name__})", None)
    payload: Any = None
    try:
        payload = resp.json()
    except ValueError:
        payload = None
    return _Probe(resp.status_code, payload, None, _extract_error_message(resp) if resp.status_code >= 400 else None)


def _check_liveness(probe: _Probe) -> DoctorCheck:
    if probe.error:
        return DoctorCheck(
            "liveness", "Liveness", "GET /healthz", "fail",
            f"{probe.error}.",
            "Verify the host URL, TLS/network path, and that the Humax OS API container is running.",
        )
    if probe.status_code != 200:
        return DoctorCheck(
            "liveness", "Liveness", "GET /healthz", "fail",
            f"HTTP {probe.status_code} from /healthz.",
            "Check API container logs and reverse proxy routing for /healthz.",
        )
    status = probe.payload.get("status") if isinstance(probe.payload, dict) else None
    if status is not None and str(status).lower() not in ("ok", "healthy", "ready"):
        return DoctorCheck(
            "liveness", "Liveness", "GET /healthz", "fail",
            f"Unexpected liveness status={status!r}.",
            "Inspect API container logs and process health.",
        )
    return DoctorCheck("liveness", "Liveness", "GET /healthz", "pass", f"API is alive (status={status or 'ok'}).")


def _check_readiness(probe: _Probe) -> DoctorCheck:
    if probe.error:
        return DoctorCheck(
            "readiness", "Readiness / DB", "GET /readyz", "fail",
            f"{probe.error}.",
            "Check database connectivity, startup migrations, and API readiness logs.",
        )
    if probe.status_code == 503:
        state = probe.payload.get("status") if isinstance(probe.payload, dict) else "not_ready"
        return DoctorCheck(
            "readiness", "Readiness / DB", "GET /readyz", "fail",
            f"API reported {state} (HTTP 503).",
            "Database or schema migrations may not be ready. Check PostgreSQL health and API startup logs.",
        )
    if probe.status_code != 200:
        return DoctorCheck(
            "readiness", "Readiness / DB", "GET /readyz", "fail",
            f"HTTP {probe.status_code} from /readyz.",
            "Verify the API release supports /readyz and that database permissions are intact.",
        )
    state = probe.payload.get("status") if isinstance(probe.payload, dict) else "ready"
    if state is not None and str(state).lower() not in ("ready", "ok"):
        return DoctorCheck(
            "readiness", "Readiness / DB", "GET /readyz", "fail",
            f"Unexpected readiness status={state!r}.",
            "Check PostgreSQL connectivity and API startup logs.",
        )
    return DoctorCheck("readiness", "Readiness / DB", "GET /readyz", "pass", "Database and application schema are ready.")


def _check_auth_config(probe: _Probe, *, is_local: bool) -> DoctorCheck:
    if probe.error:
        return DoctorCheck(
            "auth_config", "Auth / OIDC config", "GET /auth/config", "fail",
            f"{probe.error}.",
            "Verify the API is reachable and /auth/config is forwarded by the reverse proxy.",
        )
    if probe.status_code is not None and probe.status_code >= 500:
        extra = f" ({probe.error_detail})" if probe.error_detail else ""
        return DoctorCheck(
            "auth_config", "Auth / OIDC config", "GET /auth/config", "fail",
            f"Auth configuration error: HTTP {probe.status_code}{extra}.",
            "Verify OIDC settings (AQ_OIDC_ISSUER_URL, AQ_OIDC_JWKS_URL, AQ_OIDC_AUDIENCE, "
            "AQ_OIDC_CLIENT_ID, AQ_OIDC_REDIRECT_URI) and restart the API.",
        )
    if probe.status_code != 200 or not isinstance(probe.payload, dict):
        return DoctorCheck(
            "auth_config", "Auth / OIDC config", "GET /auth/config", "fail",
            f"HTTP {probe.status_code} from /auth/config.",
            "Check authentication configuration and reverse proxy routing for /auth/config.",
        )
    mode = probe.payload.get("mode")
    if mode == "oidc":
        authority = probe.payload.get("authority")
        client_id = probe.payload.get("client_id")
        if not authority or not client_id:
            return DoctorCheck(
                "auth_config", "Auth / OIDC config", "GET /auth/config", "fail",
                "OIDC mode returned incomplete authority or client_id.",
                "Set AQ_OIDC_ISSUER_URL and AQ_OIDC_CLIENT_ID and restart the API.",
            )
        return DoctorCheck("auth_config", "Auth / OIDC config", "GET /auth/config", "pass",
                           f"OIDC configured (authority={authority}).")
    if mode == "development":
        if not is_local:
            return DoctorCheck(
                "auth_config", "Auth / OIDC config", "GET /auth/config", "warn",
                "Auth mode is 'development' on a non-localhost URL.",
                "Switch to production OIDC (AQ_AUTH_MODE=oidc) before sharing this host or admitting customer data.",
            )
        return DoctorCheck("auth_config", "Auth / OIDC config", "GET /auth/config", "pass",
                           "Auth mode is 'development' (localhost).")
    if mode == "password":
        return DoctorCheck("auth_config", "Auth / OIDC config", "GET /auth/config", "pass",
                           "Auth mode is 'password' (pilot sign-in).")
    return DoctorCheck(
        "auth_config", "Auth / OIDC config", "GET /auth/config", "warn",
        f"Unrecognized auth mode {mode!r}.",
        "Verify AQ_AUTH_MODE and /auth/config response.",
    )


def _is_scoped_api_key_accepted(
    token: str | None,
    *,
    api_key_auth: bool,
    agents: _Probe | None,
) -> bool:
    """True when an API key authenticated on SDK routes (GET /v1/connected-agents returned 200 JSON list)."""
    if agents is None or agents.status_code != 200 or not isinstance(agents.payload, list):
        return False
    return api_key_auth or (token is not None and _API_KEY_TOKEN.fullmatch(token.strip()) is not None)


def _check_identity(
    me_probe: _Probe | None,
    agents_probe: _Probe | None,
    *,
    scoped_api_key: bool = False,
) -> DoctorCheck:
    if me_probe is None:
        return DoctorCheck(
            "identity", "Identity", "GET /v1/auth/me", "skip",
            "Skipped (no token or API key provided). Pass --token / --api-key or set HUMAX_API_KEY.",
        )
    if me_probe.error:
        return DoctorCheck(
            "identity", "Identity", "GET /v1/auth/me", "fail",
            f"{me_probe.error}.",
            "Check network connectivity and API availability.",
        )
    if me_probe.status_code == 200 and isinstance(me_probe.payload, dict):
        role = me_probe.payload.get("role") or "unknown"
        ws = me_probe.payload.get("workspace_name") or me_probe.payload.get("workspace_id") or "unknown"
        return DoctorCheck("identity", "Identity", "GET /v1/auth/me", "pass",
                           f"Authenticated as role={role} in workspace={ws}.")
    if me_probe.status_code == 401:
        if scoped_api_key:
            return DoctorCheck(
                "identity", "Identity", "GET /v1/auth/me", "skip",
                _BROWSER_SESSION_SKIP_DETAIL,
            )
        return DoctorCheck(
            "identity", "Identity", "GET /v1/auth/me", "fail",
            "Authentication failed (HTTP 401).",
            "Check that your bearer token or API key is valid, not expired or revoked, and belongs to this host.",
        )
    if me_probe.status_code == 403:
        if agents_probe is not None and agents_probe.status_code == 200:
            return DoctorCheck(
                "identity", "Identity", "GET /v1/auth/me", "pass",
                "Scoped SDK API key accepted (GET /v1/auth/me returned 403; GET /v1/connected-agents succeeded).",
            )
        if agents_probe is not None and agents_probe.status_code == 401:
            return DoctorCheck(
                "identity", "Identity", "GET /v1/auth/me", "fail",
                "Credential rejected (HTTP 403 on /v1/auth/me, HTTP 401 on /v1/connected-agents).",
                "Verify the token or API key is valid and active.",
            )
        return DoctorCheck(
            "identity", "Identity", "GET /v1/auth/me", "warn",
            "HTTP 403 on /v1/auth/me (credential is not a workspace member session or lacks workspace access).",
            "Use a workspace member bearer token or an API key with agents:read scope for full preflight checks.",
        )
    return DoctorCheck(
        "identity", "Identity", "GET /v1/auth/me", "fail",
        f"HTTP {me_probe.status_code} from /v1/auth/me.",
        "Check API logs and authorization service (OpenFGA) connectivity.",
    )


def _check_llm_provider(probe: _Probe | None, *, scoped_api_key: bool = False) -> DoctorCheck:
    if probe is None:
        return DoctorCheck(
            "llm_provider", "Model provider & ZDR", "GET /v1/llm-provider", "skip",
            "Skipped (no token or API key provided).",
        )
    if probe.error:
        return DoctorCheck(
            "llm_provider", "Model provider & ZDR", "GET /v1/llm-provider", "fail",
            f"{probe.error}.",
            "Check API availability and try again.",
        )
    if probe.status_code == 403:
        return DoctorCheck(
            "llm_provider", "Model provider & ZDR", "GET /v1/llm-provider", "skip",
            "Skipped (HTTP 403: narrow API key cannot read workspace model provider settings).",
        )
    if probe.status_code == 401:
        if scoped_api_key:
            return DoctorCheck(
                "llm_provider", "Model provider & ZDR", "GET /v1/llm-provider", "skip",
                _BROWSER_SESSION_SKIP_DETAIL,
            )
        return DoctorCheck(
            "llm_provider", "Model provider & ZDR", "GET /v1/llm-provider", "fail",
            "Unauthorized (HTTP 401).",
            "Provide a valid bearer token or API key.",
        )
    if probe.status_code != 200 or not isinstance(probe.payload, dict):
        return DoctorCheck(
            "llm_provider", "Model provider & ZDR", "GET /v1/llm-provider", "fail",
            f"HTTP {probe.status_code} from /v1/llm-provider.",
            "Check API logs and model provider configuration.",
        )
    kind = probe.payload.get("kind") or "unknown"
    min_cls = str(probe.payload.get("min_retention_class") or "Z")
    retention = probe.payload.get("retention") if isinstance(probe.payload.get("retention"), dict) else {}
    effective = retention.get("effective_class")
    basis = retention.get("basis") or "unknown"
    if not effective or effective not in _CLASS_RANK or basis == "unverified":
        return DoctorCheck(
            "llm_provider", "Model provider & ZDR", "GET /v1/llm-provider", "warn",
            f"Provider {kind}: min_retention_class={min_cls}, effective_class={effective or 'unverified'} (basis={basis}).",
            "Verify upstream retention posture or record a retention contract attestation in Settings -> Model provider.",
        )
    if min_cls in _CLASS_RANK and _CLASS_RANK[str(effective)] < _CLASS_RANK[min_cls]:
        return DoctorCheck(
            "llm_provider", "Model provider & ZDR", "GET /v1/llm-provider", "warn",
            f"Provider {kind}: effective retention class {effective} is below workspace minimum {min_cls} (basis={basis}).",
            "Switch to a compliant provider/region or update retention settings in Settings -> Model provider.",
        )
    return DoctorCheck(
        "llm_provider", "Model provider & ZDR", "GET /v1/llm-provider", "pass",
        f"Provider {kind}: min_retention_class={min_cls}, effective_class={effective} (basis={basis}).",
    )


def _check_evidence_signing(probe: _Probe | None, *, scoped_api_key: bool = False) -> DoctorCheck:
    if probe is None:
        return DoctorCheck(
            "evidence_signing", "Evidence signing / KMS", "GET /v1/evidence/settings", "skip",
            "Skipped (no token or API key provided).",
        )
    if probe.error:
        return DoctorCheck(
            "evidence_signing", "Evidence signing / KMS", "GET /v1/evidence/settings", "fail",
            f"{probe.error}.",
            "Check API availability and try again.",
        )
    if probe.status_code == 403:
        return DoctorCheck(
            "evidence_signing", "Evidence signing / KMS", "GET /v1/evidence/settings", "skip",
            "Skipped (HTTP 403: narrow API key cannot read evidence signing settings).",
        )
    if probe.status_code == 401:
        if scoped_api_key:
            return DoctorCheck(
                "evidence_signing", "Evidence signing / KMS", "GET /v1/evidence/settings", "skip",
                _BROWSER_SESSION_SKIP_DETAIL,
            )
        return DoctorCheck(
            "evidence_signing", "Evidence signing / KMS", "GET /v1/evidence/settings", "fail",
            "Unauthorized (HTTP 401).",
            "Provide a valid bearer token or API key.",
        )
    if probe.status_code != 200 or not isinstance(probe.payload, dict):
        return DoctorCheck(
            "evidence_signing", "Evidence signing / KMS", "GET /v1/evidence/settings", "fail",
            f"HTTP {probe.status_code} from /v1/evidence/settings.",
            "Check API logs and evidence signing settings.",
        )
    configured = bool(probe.payload.get("configured"))
    backend = probe.payload.get("backend") or "none"
    if not configured:
        return DoctorCheck(
            "evidence_signing", "Evidence signing / KMS", "GET /v1/evidence/settings", "warn",
            f"Evidence signing is not configured (backend={backend}).",
            "Configure AWS KMS, Azure Key Vault, or GCP Cloud KMS in Settings -> Evidence signing before signing release packs.",
        )
    parts = [f"backend={backend}"]
    if probe.payload.get("algorithm"):
        parts.append(f"algorithm={probe.payload['algorithm']}")
    if probe.payload.get("tsa_url"):
        parts.append("tsa=configured")
    return DoctorCheck(
        "evidence_signing", "Evidence signing / KMS", "GET /v1/evidence/settings", "pass",
        f"Evidence signing configured ({', '.join(parts)}).",
    )


def _check_connections(probe: _Probe | None, *, scoped_api_key: bool = False) -> DoctorCheck:
    if probe is None:
        return DoctorCheck(
            "connections", "Cloud connections", "GET /v1/connections", "skip",
            "Skipped (no token or API key provided).",
        )
    if probe.error:
        return DoctorCheck(
            "connections", "Cloud connections", "GET /v1/connections", "fail",
            f"{probe.error}.",
            "Check API availability and try again.",
        )
    if probe.status_code == 403:
        return DoctorCheck(
            "connections", "Cloud connections", "GET /v1/connections", "skip",
            "Skipped (HTTP 403: narrow API key cannot list cloud connections).",
        )
    if probe.status_code == 401:
        if scoped_api_key:
            return DoctorCheck(
                "connections", "Cloud connections", "GET /v1/connections", "skip",
                _BROWSER_SESSION_SKIP_DETAIL,
            )
        return DoctorCheck(
            "connections", "Cloud connections", "GET /v1/connections", "fail",
            "Unauthorized (HTTP 401).",
            "Provide a valid bearer token or API key.",
        )
    if probe.status_code != 200 or not isinstance(probe.payload, list):
        return DoctorCheck(
            "connections", "Cloud connections", "GET /v1/connections", "fail",
            f"HTTP {probe.status_code} from /v1/connections.",
            "Check API logs and cloud connection configuration.",
        )
    total = len(probe.payload)
    failing: list[str] = []
    active = 0
    for item in probe.payload:
        if not isinstance(item, dict):
            continue
        status = item.get("status")
        last_test = item.get("last_test")
        test_failed = isinstance(last_test, dict) and last_test.get("ok") is False
        if status == "failing" or test_failed:
            failing.append(str(item.get("name") or item.get("id") or "unnamed"))
        elif status == "ok":
            active += 1
    if failing:
        names = ", ".join(failing[:5]) + ("..." if len(failing) > 5 else "")
        return DoctorCheck(
            "connections", "Cloud connections", "GET /v1/connections", "warn",
            f"{total} connection(s): {active} active, {len(failing)} failing ({names}).",
            "Open Settings -> Connections and re-test or repair the failing cloud connection(s).",
        )
    if total == 0:
        return DoctorCheck(
            "connections", "Cloud connections", "GET /v1/connections", "pass",
            "0 cloud connections configured (HTTP and OTLP agents do not require one).",
        )
    other = total - active
    extra = f", {other} untested/other" if other else ""
    return DoctorCheck(
        "connections", "Cloud connections", "GET /v1/connections", "pass",
        f"{total} connection(s): {active} active, 0 failing{extra}.",
    )


def _check_connected_agents(probe: _Probe | None) -> DoctorCheck:
    if probe is None:
        return DoctorCheck(
            "connected_agents", "Connected agents & traces", "GET /v1/connected-agents", "skip",
            "Skipped (no token or API key provided).",
        )
    if probe.error:
        return DoctorCheck(
            "connected_agents", "Connected agents & traces", "GET /v1/connected-agents", "fail",
            f"{probe.error}.",
            "Check API availability and try again.",
        )
    if probe.status_code == 403:
        return DoctorCheck(
            "connected_agents", "Connected agents & traces", "GET /v1/connected-agents", "skip",
            "Skipped (HTTP 403: credential lacks agents:read permission).",
        )
    if probe.status_code == 401:
        return DoctorCheck(
            "connected_agents", "Connected agents & traces", "GET /v1/connected-agents", "fail",
            "Unauthorized (HTTP 401).",
            "Provide a valid bearer token or API key.",
        )
    if probe.status_code != 200 or not isinstance(probe.payload, list):
        return DoctorCheck(
            "connected_agents", "Connected agents & traces", "GET /v1/connected-agents", "fail",
            f"HTTP {probe.status_code} from /v1/connected-agents.",
            "Check API logs and connected agent configuration.",
        )
    agents = [item for item in probe.payload if isinstance(item, dict)]
    total = len(agents)
    with_traces = sum(1 for item in agents if item.get("last_trace_at") is not None)
    if total == 0:
        return DoctorCheck(
            "connected_agents", "Connected agents & traces", "GET /v1/connected-agents", "warn",
            "0 connected agents configured.",
            "Add your first agent in the Humax OS UI (Agents -> Add agent) and send a test trace.",
        )
    if with_traces == 0:
        return DoctorCheck(
            "connected_agents", "Connected agents & traces", "GET /v1/connected-agents", "warn",
            f"{total} connected agent(s), 0 with live traces yet.",
            "Send a test trace via humax-sdk / OTLP (or invoke the agent) and confirm its service_name matches.",
        )
    return DoctorCheck(
        "connected_agents", "Connected agents & traces", "GET /v1/connected-agents", "pass",
        f"{total} connected agent(s); {with_traces} of {total} have received live traces.",
    )


def run_doctor(
    url: str,
    *,
    token: str | None = None,
    timeout: float = 10.0,
    transport: httpx.BaseTransport | None = None,
    api_key_auth: bool = False,
) -> DoctorReport:
    """Execute read-only preflight checks against ``url`` and return a structured report."""
    clean_url = url.strip().rstrip("/")
    safe_url = _sanitize_url(clean_url)
    auth_header = f"Bearer {token}" if token else None
    is_local = _is_localhost(clean_url)
    parts = urlsplit(clean_url)
    if (token or parts.username is not None or parts.password is not None) and parts.scheme == "http" and not is_local:
        raise ValueError("Plain http:// with credentials is allowed only for localhost; use https://.")

    with httpx.Client(base_url=clean_url, timeout=timeout, transport=transport, follow_redirects=False) as client:
        healthz = _probe(client, "/healthz")
        readyz = _probe(client, "/readyz")
        auth_cfg = _probe(client, "/auth/config")

        if auth_header is not None:
            me = _probe(client, "/v1/auth/me", auth_header=auth_header)
            llm_provider = _probe(client, "/v1/llm-provider", auth_header=auth_header)
            evidence_settings = _probe(client, "/v1/evidence/settings", auth_header=auth_header)
            connections = _probe(client, "/v1/connections", auth_header=auth_header)
            agents = _probe(client, "/v1/connected-agents", auth_header=auth_header)
        else:
            me = llm_provider = evidence_settings = connections = agents = None

    scoped_api_key = _is_scoped_api_key_accepted(
        token,
        api_key_auth=api_key_auth,
        agents=agents,
    )
    raw_checks = (
        _check_liveness(healthz),
        _check_readiness(readyz),
        _check_auth_config(auth_cfg, is_local=is_local),
        _check_identity(me, agents, scoped_api_key=scoped_api_key),
        _check_llm_provider(llm_provider, scoped_api_key=scoped_api_key),
        _check_evidence_signing(evidence_settings, scoped_api_key=scoped_api_key),
        _check_connections(connections, scoped_api_key=scoped_api_key),
        _check_connected_agents(agents),
    )
    scrubbed = tuple(
        DoctorCheck(
            id=c.id,
            name=c.name,
            endpoint=c.endpoint,
            status=c.status,
            detail=_scrub(c.detail, token) or "",
            fix=_scrub(c.fix, token),
        )
        for c in raw_checks
    )
    return DoctorReport(url=safe_url, checks=scrubbed)


def format_table(report: DoctorReport) -> str:
    lines = [
        f"Humax OS doctor: {report.url}",
        "",
        f"{'STATUS':<6}  {'CHECK':<26}  DETAIL",
    ]
    for check in report.checks:
        lines.append(f"{check.status.upper():<6}  {check.name:<26}  {check.detail}")
        if check.fix and check.status in ("warn", "fail"):
            lines.append(f"{'':<8}Fix: {check.fix}")
    s = report.summary
    verdict = "OK" if report.ok else "FAILED"
    lines.append("")
    lines.append(
        f"Summary: {s['pass']} pass, {s['warn']} warn, {s['fail']} fail, {s['skip']} skip ({verdict})"
    )
    return "\n".join(lines)


def run(
    args: argparse.Namespace,
    out: TextIO,
    err: TextIO,
    *,
    transport: httpx.BaseTransport | None = None,
) -> int:
    url = _resolve_url(getattr(args, "url", None))
    if not url or not url.startswith(("http://", "https://")) or not urlsplit(url).hostname:
        print(
            "Error: humax doctor needs a valid http:// or https:// URL. "
            "Pass --url or set HUMAX_API_URL / AQ_API_URL.",
            file=err,
        )
        return USAGE
    timeout = getattr(args, "timeout", 10.0)
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        print("Error: --timeout must be a positive number of seconds.", file=err)
        return USAGE
    secret, api_key_auth = _resolve_auth(getattr(args, "token", None), getattr(args, "api_key", None))
    url_parts = urlsplit(url)
    if ((secret or url_parts.username is not None or url_parts.password is not None)
            and url_parts.scheme == "http" and not _is_localhost(url)):
        print("Error: Plain http:// with credentials is allowed only for localhost; use https://.", file=err)
        return USAGE
    report = run_doctor(url, token=secret, timeout=float(timeout), transport=transport, api_key_auth=api_key_auth)
    if getattr(args, "json", False):
        print(json.dumps(report.as_dict(), indent=2), file=out)
    else:
        print(format_table(report), file=out)
    return OK if report.ok else FAILED
