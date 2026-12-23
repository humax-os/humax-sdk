"""A small client for the Humax OS routes the SDK and CLI use. Only a key with the right scopes works."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import warnings
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import quote

import httpx

from . import __version__
from .config import (
    FINAL_CHECK_GRANT_HEADER,
    INVALID_HEADER_VALUE,
    Config,
    check_humax_api_key,
    get_config,
    resolve_final_check_grant,
)
from .errors import HumaxError, safe_error_text
from .feedback import scrub_text

UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
COMMIT_SHA = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
TERMINAL = frozenset({"completed", "stopped_budget", "failed", "cancelled", "interrupted"})
DECIDES_BY = frozenset({"rule", "model"})
MAX_CHECK_NAME = 200
MAX_CHECK_DESCRIPTION = 2000
PAGE = 1000
MAX_ROW_PAGES = 10_000
RETRY_AFTER_CAP_S = 30.0
MAX_ERROR_DETAIL_CHARS = 1000
MAX_STRING_DETAIL_CHARS = 300
MAX_ERROR_FIELDS = 5
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_HEADER_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+", re.ASCII)
_RETRY_AFTER_SECONDS = re.compile(r"\d+(?:\.\d+)?", re.ASCII)
_HTTP_MONTHS = {
    m: i for i, m in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1
    )
}
_HTTP_MONTH = "|".join(_HTTP_MONTHS)
_IMF_FIXDATE = re.compile(
    rf"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), (?P<d>\d{{2}}) (?P<m>{_HTTP_MONTH}) (?P<y>\d{{4}}) "
    rf"(?P<H>\d{{2}}):(?P<M>\d{{2}}):(?P<S>\d{{2}}) GMT",
    re.ASCII,
)
_RFC850_DATE = re.compile(
    rf"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), (?P<d>\d{{2}})-(?P<m>{_HTTP_MONTH})-(?P<y2>\d{{2}}) "
    rf"(?P<H>\d{{2}}):(?P<M>\d{{2}}):(?P<S>\d{{2}}) GMT",
    re.ASCII,
)
_ASCTIME_DATE = re.compile(
    rf"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (?P<m>{_HTTP_MONTH}) (?P<d> \d|\d{{2}}) "
    rf"(?P<H>\d{{2}}):(?P<M>\d{{2}}):(?P<S>\d{{2}}) (?P<y>\d{{4}})",
    re.ASCII,
)


def _check_timeout(value: Any, name: str) -> float:
    try:
        numeric = float("nan") if isinstance(value, bool) or not isinstance(value, (int, float)) else float(value)
    except OverflowError:
        numeric = float("nan")
    if not math.isfinite(numeric) or numeric < 0:
        raise HumaxError(f"{name} must be a finite, non-negative number.", "Pass 0 or a positive number of seconds.")
    return numeric


def _error_secrets(*values: Any) -> tuple[str, ...]:
    out: list[str] = []
    for value in values:
        if isinstance(value, str):
            clean = value.strip()
            if len(clean) >= 8 and clean not in out:
                out.append(clean)
    return tuple(out)


def _clean_error_text(value: str, max_chars: int, secrets: Sequence[str] = ()) -> str:
    return scrub_text(value, secrets)[:max_chars]


def _parse_retry_after_s(header: str | None) -> float:
    raw = header.strip() if isinstance(header, str) else ""
    wait = 10.0
    if raw:
        if _RETRY_AFTER_SECONDS.fullmatch(raw):
            parsed = float(raw)
            if math.isfinite(parsed):
                wait = parsed
        elif match := (_IMF_FIXDATE.fullmatch(raw) or _RFC850_DATE.fullmatch(raw) or _ASCTIME_DATE.fullmatch(raw)):
            groups = match.groupdict()
            now = datetime.fromtimestamp(time.time(), tz=UTC)
            if "y2" in groups:
                year = (now.year // 100) * 100 + int(groups["y2"])
                if year - now.year > 50:
                    year -= 100
            else:
                year = int(groups["y"])
            try:
                target = datetime(
                    year, _HTTP_MONTHS[groups["m"]], int(groups["d"]),
                    int(groups["H"]), int(groups["M"]), int(groups["S"]),
                    tzinfo=UTC,
                )
            except ValueError:
                pass
            else:
                wait = (target - now).total_seconds()
    return min(max(wait, 1.0), RETRY_AFTER_CAP_S)


def _encode_segment(value: str, name: str) -> str:
    if not isinstance(value, str) or value in ("", ".", "..") or _CONTROL_CHARS.search(value):
        raise HumaxError(f"{name} must be a valid non-empty identifier.", f"Pass a valid {name}.")
    return quote(value, safe="")


def _refused_fields(errors: Any, secrets: Sequence[str]) -> str:
    """Each refused field with its reason, from ``loc`` and ``msg`` only, scrubbed. An entry in another form is left out."""
    fields: list[str] = []
    for entry in errors if isinstance(errors, list) else ():
        loc, msg = (entry.get("loc"), entry.get("msg")) if isinstance(entry, Mapping) else (None, None)
        if not (isinstance(loc, list) and loc and all(type(part) in (str, int) for part in loc) and isinstance(msg, str) and msg.strip()):
            continue
        where = loc[1:] if loc[0] == "body" and len(loc) > 1 else loc
        fields.append(scrub_text(f"{'.'.join(map(str, where))}: {msg.strip().rstrip('.')}", secrets))
        if len(fields) == MAX_ERROR_FIELDS:
            break
    return "; ".join(fields)


def _error(resp: httpx.Response, *, secrets: Sequence[str] = ()) -> HumaxError:
    message, fix, code = f"Humax OS answered {resp.status_code}.", None, None
    try:
        body = resp.json()
        detail = body.get("detail") if isinstance(body, Mapping) else None
    except (ValueError, AttributeError, TypeError):
        detail = None
    if isinstance(detail, Mapping):
        raw_message = detail.get("message")
        if raw_message is not None and not (isinstance(raw_message, (str, dict, list)) and not raw_message):
            cleaned = _clean_error_text(safe_error_text(raw_message), MAX_ERROR_DETAIL_CHARS, secrets)
            if cleaned:
                message = cleaned
        if resp.status_code == 422 and (refused := _refused_fields(detail.get("errors"), secrets)):
            message = f"{message} {refused}."[:MAX_ERROR_DETAIL_CHARS]
        raw_fix = detail.get("fix")
        if isinstance(raw_fix, str):
            fix = _clean_error_text(raw_fix, MAX_ERROR_DETAIL_CHARS, secrets)
        raw_code = detail.get("code")
        if isinstance(raw_code, str):
            code = _clean_error_text(raw_code, MAX_ERROR_DETAIL_CHARS, secrets)
    elif isinstance(detail, str):
        cleaned = _clean_error_text(detail, MAX_STRING_DETAIL_CHARS, secrets)
        if cleaned:
            message = cleaned
    elif isinstance(detail, list) and detail:
        first = detail[0] if isinstance(detail[0], Mapping) else {}
        raw_loc = first.get("loc")
        where = ".".join(safe_error_text(p) for p in raw_loc[1:]) if isinstance(raw_loc, (list, tuple)) else ""
        raw_msg = first.get("msg")
        msg = safe_error_text(raw_msg) if raw_msg is not None else ""
        cleaned = _clean_error_text(
            f"Humax OS did not accept the request. {where}: {msg}".strip(),
            MAX_ERROR_DETAIL_CHARS,
            secrets,
        )
        if cleaned:
            message = cleaned
        fix = "Check the values you pass."
    if resp.status_code == 401 and fix is None:
        fix = "Check the API key. It may be wrong, revoked or meant for another Humax OS address."
    return HumaxError(message, fix, status=resp.status_code, code=code)


def _grant_headers(final_check_grant: str | None,
                   headers: Mapping[str, str] | None = None) -> dict[str, str] | None:
    merged: dict[str, str] | None = None
    if headers is not None:
        if not isinstance(headers, Mapping):
            raise HumaxError("Request headers must be a mapping of header names to strings.",
                             "Pass a dict of HTTP header names and values.")
        merged = {}
        for name, value in headers.items():
            if not isinstance(name, str) or not _HEADER_NAME.fullmatch(name):
                raise HumaxError("Request header name is not valid.",
                                 "Use standard HTTP header names without spaces, colons, or control characters.")
            if not isinstance(value, str) or INVALID_HEADER_VALUE.search(value):
                raise HumaxError(f"Request header {name} contains invalid characters.",
                                 "Use printable ASCII characters without control or non-ASCII characters.")
            merged = {k: v for k, v in merged.items() if k.lower() != name.lower()}
            merged[name] = value
    token = resolve_final_check_grant(final_check_grant, allow_env=False)
    if token is not None:
        merged = {k: v for k, v in (merged or {}).items() if k.lower() != FINAL_CHECK_GRANT_HEADER.lower()}
        merged[FINAL_CHECK_GRANT_HEADER] = token
    return merged


def _header_kwargs(final_check_grant: str | None,
                   headers: Mapping[str, str] | None = None) -> dict[str, Any]:
    merged = _grant_headers(final_check_grant, headers)
    return {"headers": merged} if merged is not None else {}


class Client:
    def __init__(self, config: Config | None = None, *, transport: httpx.BaseTransport | None = None,
                 timeout_s: float = 60.0, sleep=time.sleep) -> None:
        self.config = config or get_config()
        clean_key = check_humax_api_key(self.config.api_key)
        timeout_s = _check_timeout(timeout_s, "timeout_s")
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=self.config.endpoint, transport=transport, timeout=timeout_s,
            headers={"Authorization": f"Bearer {clean_key}", "User-Agent": f"humax-sdk/{__version__}"})

    def close(self) -> None:
        self._http.close()

    def request(self, method: str, path: str, *, retry_server_errors: bool = False,
                final_check_grant: str | None = None, **kwargs: Any) -> Any:
        """One call. Rate limits wait and retry. A server error retries only for reads."""
        headers = _grant_headers(final_check_grant, kwargs.pop("headers", None))
        header_grant = next(
            (v for k, v in (headers or {}).items() if k.lower() == FINAL_CHECK_GRANT_HEADER.lower()),
            None,
        )
        secrets = _error_secrets(self.config.api_key, header_grant)
        if "timeout" in kwargs and not isinstance(kwargs["timeout"], httpx.Timeout):
            kwargs["timeout"] = _check_timeout(kwargs["timeout"], "timeout")
        if "json" in kwargs and kwargs["json"] is not None:
            if any(kwargs.get(k) is not None for k in ("content", "data", "files")):
                raise HumaxError(
                    "Cannot pass json together with content, data, or files.",
                    "Pass only one request body parameter.",
                )
            payload = kwargs.pop("json")
            try:
                encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
            except (TypeError, ValueError, RecursionError) as exc:
                reason = (
                    _clean_error_text(safe_error_text(exc), MAX_ERROR_DETAIL_CHARS, secrets)
                    or "value is not JSON-serializable"
                )
                raise HumaxError(
                    f"Request body could not be encoded as JSON: {reason}.",
                    "Pass a JSON-serializable value without NaN, Infinity, or circular references.",
                ) from None
            kwargs["content"] = encoded
            if headers is None:
                headers = {"Content-Type": "application/json"}
            elif not any(k.lower() == "content-type" for k in headers):
                headers["Content-Type"] = "application/json"
        if headers is not None:
            kwargs["headers"] = headers
        attempts = 0
        while True:
            attempts += 1
            try:
                resp = self._http.request(method, path, **kwargs)
            except (httpx.LocalProtocolError, httpx.InvalidURL, httpx.UnsupportedProtocol, UnicodeEncodeError) as exc:
                detail = (
                    "" if isinstance(exc, (httpx.LocalProtocolError, UnicodeEncodeError))
                    else _clean_error_text(safe_error_text(exc), MAX_ERROR_DETAIL_CHARS, secrets)
                )
                raise HumaxError(
                    f"Humax OS request is not valid ({type(exc).__name__}): {detail}"
                    if detail else f"Humax OS request is not valid ({type(exc).__name__}).",
                    "Check the Humax OS endpoint URL, request path, headers, and input values.",
                ) from None
            except httpx.TransportError as exc:
                if retry_server_errors and attempts < 3:
                    self._sleep(attempts)
                    continue
                msg = _clean_error_text(
                    f"Humax OS could not be reached at {self.config.endpoint}: {type(exc).__name__}.",
                    MAX_ERROR_DETAIL_CHARS,
                    secrets,
                )
                raise HumaxError(msg, "Check the address and your network, then run it again.") from None
            if resp.status_code == 429 and attempts <= 5:
                self._sleep(_parse_retry_after_s(resp.headers.get("Retry-After")))
                continue
            if resp.status_code in (502, 503, 504) and retry_server_errors and attempts < 3:
                self._sleep(attempts)
                continue
            if resp.status_code >= 300:
                raise _error(resp, secrets=secrets)
            if resp.status_code in (204, 205):
                return None
            try:
                return resp.json()
            except ValueError:
                raise HumaxError(
                    f"Humax OS answered {resp.status_code} with an invalid JSON response.",
                    "Check the Humax OS endpoint address and try again.",
                    status=resp.status_code,
                    code="invalid_response",
                ) from None

    def get(self, path: str, *, headers: Mapping[str, str] | None = None,
            final_check_grant: str | None = None, **params: Any) -> Any:
        return self.request("GET", path, retry_server_errors=True,
                            params={k: v for k, v in params.items() if v is not None},
                            **_header_kwargs(final_check_grant, headers))

    def post(self, path: str, body: dict[str, Any], *, headers: Mapping[str, str] | None = None,
             final_check_grant: str | None = None) -> Any:
        return self.request("POST", path, json=body, **_header_kwargs(final_check_grant, headers))

    def put(self, path: str, body: dict[str, Any], *, headers: Mapping[str, str] | None = None,
            final_check_grant: str | None = None) -> Any:
        return self.request("PUT", path, json=body, **_header_kwargs(final_check_grant, headers))

    # ── Datasets, scorers, agents ────────────────────────────────────────

    def datasets(self) -> list[dict[str, Any]]:
        return self.get("/v1/datasets")

    def dataset(self, name_or_id: str) -> dict[str, Any]:
        return _pick(self.datasets(), name_or_id, "dataset", "Open Datasets in Humax OS to see the names.")

    def rows(self, dataset_id: str, version: int | None = None, *, split: str | None = None,
             final_check_grant: str | None = None) -> list[dict[str, Any]]:
        encoded_id = _encode_segment(dataset_id, "dataset_id")
        size = PAGE
        if type(size) is not int or size <= 0:
            raise HumaxError("Page size must be a positive integer.", "Set PAGE to an integer greater than 0.")
        grant = resolve_final_check_grant(final_check_grant, allow_env=split == "held_out")
        kwargs = _header_kwargs(grant)
        rows: list[dict[str, Any]] = []
        seen_ids: set[str | int | float] = set()
        prev_no_id_page: str | None = None
        for _ in range(MAX_ROW_PAGES):
            page = self.get(f"/v1/datasets/{encoded_id}/rows", version=version, split=split,
                            limit=size, offset=len(rows), **kwargs)
            if not isinstance(page, list):
                raise HumaxError(
                    "Humax OS returned an invalid dataset rows response.",
                    "Check the Humax OS endpoint address and try again.",
                    code="invalid_response",
                )
            rows.extend(page)
            if len(page) < size:
                return rows
            all_have_ids = True
            added = 0
            for row in page:
                rid = row.get("id") if isinstance(row, Mapping) else None
                if (isinstance(rid, str) and rid != "") or (
                    not isinstance(rid, bool)
                    and (isinstance(rid, int) or (isinstance(rid, float) and math.isfinite(rid)))
                ):
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        added += 1
                else:
                    all_have_ids = False
            if all_have_ids:
                prev_no_id_page = None
                if added == 0:
                    raise HumaxError(
                        "Humax OS repeated the same page of dataset rows without advancing.",
                        "Check that the Humax OS server supports offset pagination for dataset rows.",
                        code="invalid_response",
                    )
            else:
                sig = json.dumps(page, sort_keys=True, default=safe_error_text)
                if sig == prev_no_id_page:
                    raise HumaxError(
                        "Humax OS repeated the same page of dataset rows without advancing.",
                        "Check that the Humax OS server supports offset pagination for dataset rows.",
                        code="invalid_response",
                    )
                prev_no_id_page = sig
        raise HumaxError(
            "The dataset row pagination limit was reached.",
            "Check that the dataset size is expected and the server supports offset pagination.",
            code="invalid_response",
        )

    def scorers(self) -> list[dict[str, Any]]:
        return self.get("/v1/scorers")

    def scorer(self, name_or_id: str) -> dict[str, Any]:
        return _pick(self.scorers(), name_or_id, "scorer", "Open Scorers in Humax OS to see the names.")

    def ensure_check(self, name: str, *, decides_by: str, threshold: float | None = None,
                     description: str | None = None, fill_decides_by: bool = True) -> dict[str, Any]:
        """Create or update a reported check with ``decides_by`` (``"rule"`` or ``"model"``).

        Creates a check of kind ``reported`` when the name is missing. Refuses an existing check
        of another kind. On an existing ``reported`` check with no ``decides_by``, sets it while
        preserving all other settings; if ``decides_by`` is already set, leaves the check alone. With
        ``fill_decides_by=False`` an existing check is returned unchanged even when it does not say: "not said"
        may be a choice made on its page. ``decides_by`` then applies only to a check it creates.

        With an API key (``checks:report``), Humax OS lets a key say only ``"model"``, and only on a check it
        created: ``"rule"`` takes a check off the judges a bar needs validated, so a person says it.
        For ``"rule"`` the check is created without it, or left as it is, and a warning says to set Rule on the
        check's page. Any other refusal raises, unless the check turns out to say what decides it already.
        """
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > MAX_CHECK_NAME:
            raise HumaxError(f"A check name must be text of 1 to {MAX_CHECK_NAME} characters.",
                             "Pass a non-empty check name.")
        clean_name = name.strip()
        if not isinstance(fill_decides_by, bool):
            raise HumaxError("fill_decides_by must be True or False.",
                             "Pass a bool, not text read from a setting such as \"false\".")
        if not isinstance(decides_by, str) or decides_by not in DECIDES_BY:
            raise HumaxError("decides_by must be 'rule' or 'model'.",
                             "Pass decides_by='rule' for plain code or decides_by='model' for a model judge.")
        if threshold is not None:
            if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                    or not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0)):
                raise HumaxError("threshold must be a number between 0 and 1.",
                                 "Pass a pass mark between 0 and 1, or leave threshold unset.")
        clean_description: str | None = None
        if description is not None:
            if not isinstance(description, str) or len(description.strip()) > MAX_CHECK_DESCRIPTION:
                raise HumaxError(f"description must be text of at most {MAX_CHECK_DESCRIPTION} characters.",
                                 "Shorten the description of what your code checks.")
            clean_description = description.strip() or None

        existing = _find_check_by_name(self.scorers(), clean_name)
        if existing is not None:
            return self._reconcile_reported_check(existing, decides_by, fill_decides_by=fill_decides_by)

        body: dict[str, Any] = {
            "name": clean_name,
            "kind": "reported",
            "config": {"description": clean_description} if clean_description is not None else {},
            "decides_by": decides_by,
        }
        if threshold is not None:
            body["threshold"] = float(threshold)
        try:
            return self.post("/v1/scorers", body)
        except HumaxError as exc:
            if exc.code == "sdk_rule_needs_member":
                return self._create_without_rule(body, fill_decides_by=fill_decides_by)
            if exc.status != 409:
                raise
        existing = _find_check_by_name(self.scorers(), clean_name)
        if existing is None:
            raise HumaxError(f"A check called {clean_name} exists but could not be read.",
                             "Check the key can read checks (scorers:read), then run it again.")
        return self._reconcile_reported_check(existing, decides_by, fill_decides_by=fill_decides_by)

    def _create_without_rule(self, body: dict[str, Any], *, fill_decides_by: bool) -> dict[str, Any]:
        """An API key may not say rule: create the check without it, then say so once.

        A check someone else created at the same moment is held to the same rules as one found by name: of
        another kind it is refused, and with ``fill_decides_by=False`` it is returned as it is, without a warning.
        """
        try:
            made = self.post("/v1/scorers", {**body, "decides_by": None})
        except HumaxError as exc:
            if exc.status != 409:
                raise HumaxError(f"{exc.message} (Sent without decides_by, because an API key cannot say rule.)",
                                 exc.fix, status=exc.status, code=exc.code) from None
            # Created at the same moment by someone else: check its kind, and change nothing.
            found = _find_check_by_name(self.scorers(), body["name"])
            if found is None:
                raise
            made = self._reconcile_reported_check(found, "rule", fill_decides_by=False)
            if not fill_decides_by:
                return made
        if made.get("decides_by") is None:
            _left_to_a_person(made["name"], stacklevel=4)
        return made

    def _reconcile_reported_check(self, check: dict[str, Any], decides_by: str, *,
                                  fill_decides_by: bool) -> dict[str, Any]:
        kind = check.get("kind")
        if kind != "reported":
            raise HumaxError(
                f"The check {check['name']} is of kind {kind}, not reported.",
                "Choose another name, or use a check of kind reported.",
                code="wrong_check_kind",
            )
        if check.get("decides_by") is not None or not fill_decides_by:
            return check
        config = dict(check["config"]) if isinstance(check.get("config"), dict) else {}
        try:
            return self.put(f"/v1/scorers/{_encode_segment(check['id'], 'check_id')}", {
                "name": check["name"],
                "kind": "reported",
                "config": config,
                "threshold": check.get("threshold"),
                "decides_by": decides_by,
            })
        except HumaxError as exc:
            if exc.code == "sdk_rule_needs_member":
                _left_to_a_person(check["name"], stacklevel=4)
                return check
            if exc.code != "sdk_check_change_refused":
                raise
            # Refused because someone set it in the meantime is no failure. Any other reason stops, as before.
            try:
                now = _find_check_by_name(self.scorers(), check["name"])
            except HumaxError:
                now = None
            if now is not None and now.get("id") == check.get("id") and now.get("decides_by") is not None:
                return now
            raise

    def agents(self) -> list[dict[str, Any]]:
        return self.get("/v1/connected-agents")

    def agent(self, name: str) -> dict[str, Any]:
        found = [a for a in self.agents() if name in (a["name"], a["id"], a.get("service_name"))]
        if len(found) == 1:
            return found[0]
        names = ", ".join(sorted(a["name"] for a in self.agents())) or "none"
        if found:
            raise HumaxError(f"More than one connected agent is called {name}.", "Pass the agent ID instead.")
        raise HumaxError(f"There is no connected agent called {name}. Connected agents: {names}.",
                      "Connect the agent in Humax OS first, or check the name.")

    def configuration(self, agent_id: str, label: str = "prod") -> dict[str, Any]:
        """Read the current bundle at a label. Requires ``configurations:read``.

        Each call resolves the label again. Keep the returned immutable version
        when recording what your application used. This read does not apply the
        bundle, move a label or start an experiment.
        """
        if not isinstance(agent_id, str) or not UUID.fullmatch(agent_id):
            raise HumaxError("A configuration lookup needs a connected agent UUID.",
                          "Pass the agent ID shown in Humax OS, not its name or endpoint.")
        if label not in ("dev", "staging", "prod"):
            raise HumaxError("A configuration label must be dev, staging or prod.",
                          "Choose one of the agent's environment labels.")
        try:
            bundle = self.get(f"/v1/connected-agents/{_encode_segment(agent_id, 'agent_id')}/configuration-label", label=label)
            if not isinstance(bundle, dict):
                raise ValueError
            canonical = bundle["canonical_content"]
            content = bundle["content"]
            if not isinstance(canonical, str) or not isinstance(content, dict):
                raise ValueError
            encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                 allow_nan=False)
            if canonical != encoded:
                raise ValueError
            if bundle["id"] != hashlib.sha256(canonical.encode("utf-8")).hexdigest():
                raise ValueError
            if not isinstance(bundle["resource_id"], str) or not UUID.fullmatch(bundle["resource_id"]):
                raise ValueError
            if not isinstance(bundle["agent_id"], str) or bundle["agent_id"].lower() != agent_id.lower():
                raise ValueError
            revision = bundle["label_revision"]
            if bundle["label"] != label or type(revision) is not int or revision < 1:
                raise ValueError
        except (HumaxError, KeyError, TypeError, ValueError, RecursionError) as exc:
            if isinstance(exc, HumaxError) and exc.code != "invalid_response":
                raise
            raise HumaxError("Humax OS returned a configuration whose identity could not be verified.",
                          "Check the saved bundle and label in Humax OS before using it.",
                          code="invalid_configuration") from None
        return bundle

    # ── Experiments ──────────────────────────────────────────────────────

    def experiments(self, **filters: Any) -> list[dict[str, Any]]:
        return self.get("/v1/experiments", limit=200, **filters)

    def experiment(self, experiment_id: str) -> dict[str, Any]:
        return self.get(f"/v1/experiments/{_encode_segment(experiment_id, 'experiment_id')}")

    def development_check(self, experiment_id: str) -> dict[str, Any] | None:
        """Read frozen development must-pass observations. This is not release acceptance."""
        return self.get(f"/v1/experiments/{_encode_segment(experiment_id, 'experiment_id')}", development_must_pass="true").get("development_check")

    def compare(self, base: str, candidate: str, *, slices: Sequence[str] = (),
                slice_min_difference: float | None = None) -> dict[str, Any]:
        """The paired compare. ``slices`` adds the compare on each slice of these dimensions (``slice_compare``)."""
        if not slices:
            return self.get("/v1/compare", base=base, candidate=candidate)
        return self.get("/v1/compare", base=base, candidate=candidate, slice=list(slices),
                        slice_min_difference=slice_min_difference)

    def tasks(self, *, agent_id: str | None = None) -> list[dict[str, Any]]:
        """List tasks in the workspace, optionally filtered by agent."""
        return self.get("/v1/agent-tasks", agent_id=agent_id)

    def task(self, name_or_id: str, *, agent_id: str, dataset_id: str) -> dict[str, Any]:
        """Resolve a task name or ID within the selected agent and dataset."""
        task = _pick(self.get("/v1/agent-tasks", agent_id=agent_id), name_or_id, "task",
                     "Open the agent's Overview in Humax OS to see its tasks.")
        if task.get("agent_id") != agent_id or task.get("dataset_id") != dataset_id:
            raise HumaxError("The task does not evaluate the selected agent and dataset.",
                          "Choose the task's agent and dataset. No run was started.")
        if not task.get("bar"):
            raise HumaxError("This task has no signed bar.", "Have the owner sign a bar before running the task gate.")
        return task

    def resolve_task(self, name_or_id: str | None = None, *, agent_id: str,
                     dataset_id: str | None = None) -> dict[str, Any]:
        """Resolve a task for ``agent_id``, auto-selecting when only one task matches."""
        items = self.tasks(agent_id=agent_id)
        if dataset_id is not None:
            items = [t for t in items if t.get("dataset_id") == dataset_id]
        if name_or_id:
            task = _pick(items, name_or_id, "task", "Open the agent's Overview in Humax OS to see its tasks.")
        elif len(items) == 1:
            task = items[0]
        elif not items:
            raise HumaxError("This agent has no task configured" + (" for this dataset." if dataset_id else "."),
                             "Create a task and sign its bar in Humax OS first.")
        else:
            names = ", ".join(sorted(str(t.get("name") or t.get("id")) for t in items))
            raise HumaxError(f"More than one task exists for this agent ({names}).",
                             "Pass --task with the task name or ID.")
        if task.get("agent_id") != agent_id or (dataset_id is not None and task.get("dataset_id") != dataset_id):
            raise HumaxError("The task does not evaluate the selected agent and dataset.",
                             "Choose the task's agent and dataset. No run was started.")
        if not task.get("bar"):
            raise HumaxError("This task has no signed bar.", "Have the owner sign a bar before running the task gate.")
        return task

    def task_verdict(self, experiment_id: str, task_id: str, *, commit_sha: str | None = None) -> dict[str, Any]:
        """Read the server's verdict against the named task's current signed bar."""
        if commit_sha is not None and (not isinstance(commit_sha, str) or not COMMIT_SHA.fullmatch(commit_sha)):
            raise HumaxError("commit_sha must be a 40 or 64 character hexadecimal SHA.", "Pass the full Git commit SHA.")
        params: dict[str, Any] = {"task_id": task_id}
        if commit_sha is not None:
            params["commit_sha"] = commit_sha
        return self.get(f"/v1/experiments/{_encode_segment(experiment_id, 'experiment_id')}/verdict", **params)

    def pr_decision(self, task_id: str, *, commit_sha: str | None = None,
                    experiment_id: str | None = None) -> dict[str, Any]:
        """Read the content-free recorded decision and freshness state for a pull request check."""
        if not isinstance(task_id, str) or not UUID.fullmatch(task_id):
            raise HumaxError("task_id must be a valid UUID.", "Pass the task ID returned by Humax OS.")
        if commit_sha is None and experiment_id is None:
            raise HumaxError("Pass commit_sha or experiment_id to look up a PR decision.", "Provide commit_sha or experiment_id.")
        if commit_sha is not None and (not isinstance(commit_sha, str) or not COMMIT_SHA.fullmatch(commit_sha)):
            raise HumaxError("commit_sha must be a 40 or 64 character hexadecimal SHA.", "Pass the full Git commit SHA.")
        if experiment_id is not None and (not isinstance(experiment_id, str) or not UUID.fullmatch(experiment_id)):
            raise HumaxError("experiment_id must be a valid UUID.", "Pass the experiment ID returned by Humax OS.")
        data = self.get(f"/v1/agent-tasks/{_encode_segment(task_id, 'task_id')}/pr-decision", commit_sha=commit_sha, experiment_id=experiment_id)
        if not isinstance(data, dict):
            raise HumaxError("Humax OS returned an invalid PR decision response.", "Check the endpoint address and try again.", code="invalid_response")
        return data

    # ── Outcome labels ───────────────────────────────────────────────────

    def outcome(self, body: dict[str, Any]) -> dict[str, Any]:
        """Post what a person later did with an answer, against a trace or an answer id.

        The label ``edited`` also takes ``draft``, the text the agent wrote, and ``sent``, the text the person
        sent in its place. The server keeps both and returns the lines that differ as ``delta``.
        """
        return self.post("/v1/outcome-labels", body)

    def outcomes(self, **filters: Any) -> list[dict[str, Any]]:
        return self.get("/v1/outcome-labels", limit=200, **filters)

    def outcome_summary(self, **filters: Any) -> dict[str, Any]:
        return self.get("/v1/outcome-labels/summary", **filters)

    def outcome_label_map(self, task_id: str) -> dict[str, Any]:
        """The task's current customer-label vocabulary and its earlier versions."""
        return self.get(f"/v1/agent-tasks/{_encode_segment(task_id, 'task_id')}/outcome-label-map")

    def start(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.post("/v1/experiments", body)

    def estimate(self, body: dict[str, Any]) -> dict[str, Any]:
        return self.post("/v1/experiments/estimate", body)

    def upload(self, body: dict[str, Any], *, final_check_grant: str | None = None) -> dict[str, Any]:
        grant = resolve_final_check_grant(final_check_grant, allow_env=body.get("row_scope") == "held_out")
        return self.post("/v1/experiments/upload", body, **_header_kwargs(grant))

    def cancel(self, experiment_id: str) -> dict[str, Any]:
        return self.post(f"/v1/experiments/{_encode_segment(experiment_id, 'experiment_id')}/cancel", {})

    # ── PR shadow/sandbox replay ─────────────────────────────────────────

    def start_pr_replay(
        self, agent_id: str, *, commit_sha: str | None = None, pr_number: int | None = None,
        system_prompt: str | None = None, model_id: str | None = None, max_tokens: int | None = None,
        mock_tools: Mapping[str, Mapping[str, Any]] | None = None, sample_size: int = 20,
        max_budget_usd: Decimal | str | float | int | None = None, window_hours: int | None = None,
        window_days: int | None = None, seed: str | None = None, reuse_tools: Sequence[str] | None = None,
        write_tools: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Run an isolated PR shadow/sandbox replay on stratified live traces.

        ``reuse_tools`` names tools whose recorded answers may come from other requests of the agent. Name only tools
        that change nothing and whose answer depends on their arguments alone.

        ``write_tools`` names tools that change something. A call that differs from the recorded request ends its
        replay as a different write instead of diverged. A recorded call with ``aq.tool.effect = write`` counts too,
        also without a name here. No tool is ever called.

        Matches ``PrReplayCreateIn`` on ``POST /v1/experiments/pr-replay``. ``window_hours`` is a convenience
        alias that rounds up to whole ``window_days`` (mutually exclusive with ``window_days``).
        """
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise HumaxError("agent_id must be a non-empty connected agent ID.", "Pass the agent ID.")
        for name, val, lo, hi in (("sample_size", sample_size, 1, 100), ("pr_number", pr_number, 1, 2_147_483_647),
                                  ("max_tokens", max_tokens, 1, 64_000), ("window_days", window_days, 1, 365),
                                  ("window_hours", window_hours, 1, 365 * 24)):
            if val is not None and (type(val) is not int or not lo <= val <= hi):
                raise HumaxError(f"{name} must be an integer from {lo} to {hi}.", f"Choose a valid {name}.")
        if window_hours is not None and window_days is not None:
            raise HumaxError("Pass window_hours or window_days, not both.", "Choose one lookback window option.")
        body: dict[str, Any] = {"agent_id": agent_id.strip(), "sample_size": sample_size}
        for key, val in (("commit_sha", commit_sha), ("pr_number", pr_number), ("system_prompt", system_prompt),
                         ("model_id", model_id), ("max_tokens", max_tokens), ("seed", seed)):
            if val is not None:
                body[key] = val
        if window_days is not None or window_hours is not None:
            body["window_days"] = window_days if window_days is not None else max(1, math.ceil(window_hours / 24))
        if max_budget_usd is not None:
            try:
                budget = Decimal("NaN") if isinstance(max_budget_usd, bool) else Decimal(str(max_budget_usd))
            except (InvalidOperation, ValueError):
                budget = Decimal("NaN")
            if not budget.is_finite() or not (Decimal(0) <= budget <= Decimal("10000")):
                raise HumaxError("max_budget_usd must be a finite number from 0 to 10000.", "Pass a USD cap such as 2.50.")
            body["max_budget_usd"] = str(budget)
        if mock_tools is not None:
            if not isinstance(mock_tools, Mapping):
                raise HumaxError("mock_tools must map tool names to JSON objects.", "Pass a dict of tool responses.")
            try:
                body["mock_tools"] = {k.strip(): json.loads(json.dumps(dict(v), allow_nan=False))
                                      for k, v in mock_tools.items() if isinstance(k, str) and k.strip() and isinstance(v, Mapping)}
            except (TypeError, ValueError):
                raise HumaxError("mock_tools payloads must be valid JSON.", "Use plain JSON values.") from None
            if len(body["mock_tools"]) != len(mock_tools):
                raise HumaxError("Each mock_tools entry must map a tool name to a JSON object.", "Provide read-only dicts only.")
        for field, value, example in (("reuse_tools", reuse_tools, "search_kb"), ("write_tools", write_tools, "issue_refund")):
            names = [] if value is None or isinstance(value, str) else list(value)
            if isinstance(value, str) or any(not isinstance(n, str) or not n.strip() for n in names):
                raise HumaxError(f"{field} must be a list of tool names.", f'Pass a list such as ["{example}"].')
            # An empty write_tools still tells the server that this client can show a different write.
            if names or field == "write_tools":
                body[field] = [n.strip() for n in names]
        return self.post("/v1/experiments/pr-replay", body)

    def pr_replay(self, replay_id: str) -> dict[str, Any]:
        if not isinstance(replay_id, str) or not UUID.fullmatch(replay_id):
            raise HumaxError("replay_id must be a valid UUID.", "Pass the replay ID returned by Humax OS.")
        return self.get(f"/v1/experiments/pr-replay/{_encode_segment(replay_id, 'replay_id')}")

    def list_pr_replays(self, agent_id: str | None = None, *, limit: int = 20) -> list[dict[str, Any]]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise HumaxError("limit must be an integer from 1 to 100.", "Pass a limit from 1 to 100.")
        return self.get("/v1/experiments/pr-replay", agent_id=agent_id, limit=limit)

    def find_experiment(self, ref: str, *, dataset_id: str, agent_id: str | None) -> dict[str, Any]:
        """An experiment by ID, by name, or ``current`` for the agent's current version."""
        if UUID.match(ref):
            exp = self.experiment(ref)
            if exp["dataset_id"] != dataset_id:
                raise HumaxError(f"The experiment {exp['name']} ran on another dataset.",
                              "Pick an experiment that ran on the same dataset.")
            return exp
        if ref.lower() == "current":
            found = self.experiments(dataset_id=dataset_id, agent_id=agent_id, role="current")
            if not found:
                raise HumaxError("This dataset has no current-version experiment for this agent.",
                              "Run the agent as it is in Humax OS and mark it as the current version, or name another experiment.")
            return found[0]
        found = [e for e in self.experiments(dataset_id=dataset_id) if e["name"] == ref and e["status"] == "completed"]
        if len(found) > 1:
            raise HumaxError(f"{len(found)} completed experiments on this dataset are called {ref}.",
                          "Use the experiment ID, or rename the duplicates in Humax OS.")
        if not found:
            raise HumaxError(f"No completed experiment called {ref} ran on this dataset.",
                          "Use an experiment ID, an exact experiment name, or current.")
        return found[0]

    def _cancel_quietly(self, experiment_id: str) -> None:
        try:
            self.cancel(experiment_id)
        except HumaxError:
            pass

    def wait(self, experiment_id: str, *, poll_s: float = 3.0, timeout_s: float = 3600.0,
             on_progress=None, cancel_on_interrupt: bool = True) -> dict[str, Any]:
        """Wait for the run and pending scores. Return incomplete completed runs at the deadline for reporting."""
        deadline = time.monotonic() + timeout_s
        last = None
        try:
            while True:
                exp = self.experiment(experiment_id)
                pending = any(sc.get("pending", 0) for sc in (exp.get("summary") or {}).get("scorers", []))
                if exp["status"] in TERMINAL and (exp["status"] != "completed" or not pending):
                    return exp
                done = (exp.get("progress") or {}).get("finished")
                if on_progress and done != last:
                    on_progress(exp)
                    last = done
                if time.monotonic() > deadline:
                    if exp["status"] == "completed":
                        # The target already finished. Keep the pending grades and do not cancel or restart it.
                        return exp
                    if cancel_on_interrupt:
                        self._cancel_quietly(experiment_id)
                        raise HumaxError(
                            f"The experiment did not finish within {int(timeout_s)} seconds, so it was cancelled in Humax OS.",
                            "Run it again with a longer timeout, or with fewer rows.", code="wait_timeout")
                    raise HumaxError(
                        f"The experiment did not finish within {int(timeout_s)} seconds.",
                        "Run it again with a longer timeout, or inspect the experiment in Humax OS.",
                        code="wait_timeout")
                self._sleep(poll_s)
        except (KeyboardInterrupt, SystemExit):
            if cancel_on_interrupt:
                self._cancel_quietly(experiment_id)
            raise


def _pick(items: list[dict[str, Any]], ref: str, what: str, hint: str) -> dict[str, Any]:
    exact = [i for i in items if ref in (i["name"], i["id"])]
    loose = exact or [i for i in items if i["name"].casefold() == ref.casefold()]
    if len(loose) == 1:
        return loose[0]
    if len(loose) > 1:
        raise HumaxError(f"More than one {what} is called {ref}.", f"Pass the {what} ID instead.")
    names = ", ".join(sorted(i["name"] for i in items)) or "none"
    raise HumaxError(f"There is no {what} called {ref}. Found: {names}.", hint)


def _left_to_a_person(name: str, *, stacklevel: int) -> None:
    """Humax OS does not let an API key say plain code decides a check. A person sets it."""
    warnings.warn(f"{name} does not say what decides it: an API key cannot say plain code (rule) does. "
                  "Set Rule on the check's page in Humax OS.", stacklevel=stacklevel)


def _find_check_by_name(items: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    exact = [i for i in items if i.get("name") == name]
    matched = exact or [i for i in items if isinstance(i.get("name"), str) and i["name"].casefold() == name.casefold()]
    if len(matched) == 1:
        return matched[0]
    if len(matched) > 1:
        raise HumaxError(
            f"More than one check is called {name}.",
            "Rename the duplicate checks in Humax OS, or pass the exact saved name.",
        )
    return None
