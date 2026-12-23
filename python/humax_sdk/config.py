"""Where the SDK finds the Humax OS address and key: ``init`` arguments first, then the environment."""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .errors import HumaxError

ENV_KEY = "HUMAX_API_KEY"
ENV_ENDPOINT = "HUMAX_ENDPOINT"
ENV_UI = "HUMAX_UI_URL"
ENV_PROJECT = "HUMAX_PROJECT"
ENV_FINAL_CHECK_GRANT = "HUMAX_FINAL_CHECK_GRANT"
ENV_TRACING_DISABLED = "HUMAX_TRACING_DISABLED"
ENV_ONLY_OWN_SPANS = "HUMAX_ONLY_OWN_SPANS"
FINAL_CHECK_GRANT_HEADER = "X-Humax-Final-Check-Grant"
# The earlier names still work. The HUMAX_ name wins when both are set.
LEGACY_ENV = {
    ENV_KEY: "AQ_API_KEY",
    ENV_ENDPOINT: "AQ_ENDPOINT",
    ENV_UI: "AQ_UI_URL",
    ENV_PROJECT: "AQ_PROJECT",
    ENV_TRACING_DISABLED: "AQ_TRACING_DISABLED",
    ENV_ONLY_OWN_SPANS: "AQ_ONLY_OWN_SPANS",
}
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_GITHUB_TOKEN_PREFIXES = ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_")
# Reject C0 controls, DEL, C1 controls, and non-ASCII bytes (httpx encodes headers as ASCII).
INVALID_HEADER_VALUE = re.compile(r"[^\x20-\x7e]")


def check_humax_api_key(key: str) -> str:
    """Refuse GitHub repository tokens and malformed keys on Humax OS endpoints before network."""
    if not isinstance(key, str):
        raise HumaxError("The Humax OS API key is not valid.", f"Pass a Humax OS API key via api_key or {ENV_KEY}.", code="invalid_api_key")
    clean, gh_env = key.strip(), (os.environ.get("GITHUB_TOKEN") or "").strip()
    if not clean or clean.lower().startswith(_GITHUB_TOKEN_PREFIXES) or (gh_env and clean == gh_env):
        raise HumaxError("A GitHub token cannot be sent to Humax OS.",
                         f"Pass a Humax OS API key via api_key or {ENV_KEY}, never GITHUB_TOKEN.", code="github_token_refused")
    if INVALID_HEADER_VALUE.search(key):
        raise HumaxError(
            "The Humax OS API key must contain only single-line printable ASCII characters without control characters.",
            f"Pass a single-line printable ASCII Humax OS API key via api_key or {ENV_KEY}.",
            code="invalid_api_key",
        )
    return clean


def env(name: str) -> str | None:
    """The value of ``name``, or of its earlier ``AQ_`` name when ``name`` is not set."""
    return os.environ.get(name) or os.environ.get(LEGACY_ENV.get(name, name)) or None


def env_flag(name: str, environ: Mapping[str, str] | None = None) -> bool:
    """Return True when ``name``, or its earlier ``AQ_`` name when ``name`` is blank, is set to a truthy value."""
    values = os.environ if environ is None else environ
    raw = values.get(name)
    if raw is None or not raw.strip():
        raw = values.get(LEGACY_ENV[name], "")
    return raw.strip().lower() in _TRUTHY_ENV


def tracing_disabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when ``HUMAX_TRACING_DISABLED`` (or legacy ``AQ_TRACING_DISABLED``) is set to a truthy value."""
    return env_flag(ENV_TRACING_DISABLED, environ)


def resolve_final_check_grant(final_check_grant: str | None = None, *, allow_env: bool = False) -> str | None:
    """Resolve an explicit Final check grant, or fall back to HUMAX_FINAL_CHECK_GRANT only when allowed."""
    raw = final_check_grant
    if raw is not None and not isinstance(raw, str):
        raise HumaxError("final_check_grant must be a string.",
                         "Pass the Final check grant token from Humax OS, or leave it unset.")
    if (raw is None or not raw.strip()) and allow_env:
        raw = os.environ.get(ENV_FINAL_CHECK_GRANT)
    if raw is None:
        return None
    token = raw.strip()
    if not token:
        return None
    if INVALID_HEADER_VALUE.search(raw):
        raise HumaxError(
            "The Final check grant token contains invalid characters.",
            "Copy the single-line printable ASCII Final check grant token from Humax OS.",
        )
    return token


@dataclass(frozen=True)
class Config:
    project: str | None
    api_key: str = field(repr=False)
    endpoint: str
    ui_url: str


_current: Config | None = None


def build(project: str | None = None, api_key: str | None = None, endpoint: str | None = None,
          ui_url: str | None = None) -> Config:
    key = api_key or env(ENV_KEY)
    if not key:
        raise HumaxError("There is no Humax OS API key.", f"Pass api_key to init(), or set {ENV_KEY}. "
                      "Create a key in Humax OS under Settings, API keys.")
    key = check_humax_api_key(key)
    address = (endpoint or env(ENV_ENDPOINT) or "").strip().rstrip("/")
    if not address.startswith(("http://", "https://")):
        raise HumaxError("There is no Humax OS address, or it does not start with http:// or https://.",
                      f"Pass endpoint to init(), or set {ENV_ENDPOINT}, for example https://humax.example.com.")
    parts = urlsplit(address)
    local = parts.hostname in ("localhost", "127.0.0.1", "::1") or (parts.hostname or "").endswith(".localhost")
    if parts.scheme == "http" and not local:
        raise HumaxError("The Humax OS address uses http://, so the API key would travel in clear text.",
                      "Use the https:// address. Plain http:// is allowed only for localhost.")
    ui = (ui_url or env(ENV_UI) or address).strip().rstrip("/")
    return Config(project=project or env(ENV_PROJECT), api_key=key, endpoint=address, ui_url=ui)


def set_config(config: Config | None) -> None:
    global _current
    _current = config


def get_config() -> Config:
    """The settings from ``init``, or from the environment when ``init`` was not called."""
    return _current if _current is not None else build()
