"""Neutral ``knowledge-flag/v1`` helpers, write-only ``report_knowledge_gap`` MCP tool, and local JSONL sink.

Implements the ``knowledge-flag/v1`` edge contract (Control 12 write-only trust
boundary) with stdlib only so any agent runtime can mount ``report_knowledge_gap``.
"""
from __future__ import annotations

import copy
import json
import os
import re
import stat
import sys
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, TextIO, runtime_checkable

from .feedback import _ensure_safe_parent_dir

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

SCHEMA_VERSION, TOOL_NAME, MCP_PROTOCOL_VERSION = "knowledge-flag/v1", "report_knowledge_gap", "2024-11-05"
VALID_KINDS: tuple[str, ...] = ("missing", "wrong", "stale", "conflicting")
VALID_ACL_VISIBILITIES: tuple[str, ...] = ("shared", "team", "user", "restricted")
MAX_FLAG_ID_LENGTH, MAX_ITEM_REF_LENGTH, MAX_OBSERVED_LENGTH, MAX_SUGGESTED_FIX_LENGTH, MAX_IDENTIFIER_LENGTH = 128, 500, 4000, 4000, 256
_ALLOWED_TOOL_ARGS = frozenset({"kind", "item_ref", "observed", "suggested_fix"})
_REQUIRED_KEYS = frozenset({"schema_version", "flag_id", "recorded_at", "kind", "observed", "agent_id", "session_id", "taint", "acl_scope"})
_ALLOWED_KEYS = _REQUIRED_KEYS | frozenset({"item_ref", "suggested_fix", "trace_id"})
_RFC3339_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$")
_TOOL_DESCRIPTOR: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Report missing, wrong, stale, or conflicting curated knowledge observed during a turn. "
        "Write-only: appends a flag to an isolated queue and never reads back queued flags or edits knowledge bundles."
    ),
    "inputSchema": {
        "type": "object", "additionalProperties": False, "required": ["kind", "observed"],
        "properties": {
            "kind": {"type": "string", "enum": list(VALID_KINDS), "description": "Category of gap: missing, wrong, stale, or conflicting."},
            "item_ref": {"type": ["string", "null"], "maxLength": MAX_ITEM_REF_LENGTH, "description": "Optional knowledge page, skill, or source reference."},
            "observed": {"type": "string", "minLength": 1, "maxLength": MAX_OBSERVED_LENGTH, "description": "Concise description of the observed gap or discrepancy."},
            "suggested_fix": {"type": ["string", "null"], "maxLength": MAX_SUGGESTED_FIX_LENGTH, "description": "Optional suggested correction or authoritative reference."},
        },
    },
}


def tool_descriptor() -> dict[str, Any]:
    """Return a fresh deep copy of the ``report_knowledge_gap`` MCP tool descriptor."""
    return copy.deepcopy(_TOOL_DESCRIPTOR)


def __getattr__(name: str) -> Any:
    if name == "TOOL_DESCRIPTOR":
        return tool_descriptor()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), "TOOL_DESCRIPTOR"])


class _ToolDescriptorAttr:
    def __get__(self, instance: Any, owner: Any = None) -> dict[str, Any]:
        return tool_descriptor()


def _clean_id(value: Any, field: str, *, required: bool) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not (cleaned := value.strip()):
        if required:
            raise ValueError(f"{field} must be a non-empty string")
        return None
    if len(cleaned) > MAX_IDENTIFIER_LENGTH:
        raise ValueError(f"{field} exceeds {MAX_IDENTIFIER_LENGTH} characters")
    return cleaned


def _clean_str_tuple(values: Sequence[str], field: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field} must be a sequence of strings")
    out: list[str] = []
    for item in values:
        if not isinstance(item, str):
            raise TypeError(f"{field} entries must be strings")
        if cleaned := item.strip():
            if len(cleaned) > MAX_IDENTIFIER_LENGTH:
                raise ValueError(f"{field} entry exceeds {MAX_IDENTIFIER_LENGTH} characters")
            out.append(cleaned)
    return tuple(out)


@dataclass(frozen=True)
class TurnContext:
    """Trusted runtime turn metadata attached to every recorded flag."""

    agent_id: str
    session_id: str
    trace_id: str | None = None
    tainted: bool = False
    taint_sources: Sequence[str] = ()
    acl_visibility: str = "shared"
    principal_id: str | None = None
    on_behalf_of: str | None = None
    acl_scopes: Sequence[str] = ()

    def __post_init__(self) -> None:
        for attr, req in (("agent_id", True), ("session_id", True), ("trace_id", False), ("principal_id", False), ("on_behalf_of", False)):
            object.__setattr__(self, attr, _clean_id(getattr(self, attr), attr, required=req))
        if self.acl_visibility not in VALID_ACL_VISIBILITIES:
            raise ValueError(f"acl_visibility must be one of {VALID_ACL_VISIBILITIES}, got {self.acl_visibility!r}")
        for attr in ("taint_sources", "acl_scopes"):
            object.__setattr__(self, attr, _clean_str_tuple(getattr(self, attr), attr))
        object.__setattr__(self, "tainted", bool(self.tainted) or bool(self.taint_sources))


@dataclass(frozen=True)
class FlagCaps:
    """Per-session and per-agent UTC daily caps enforced by :class:`KnowledgeFlagTool`."""

    per_session: int = 5
    per_agent_per_day: int = 25

    def __post_init__(self) -> None:
        for name in ("per_session", "per_agent_per_day"):
            if isinstance(val := getattr(self, name), bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {val!r}")


@runtime_checkable
class FlagSink(Protocol):
    """Write-only destination for ``knowledge-flag/v1`` records."""

    def write(self, record: dict[str, Any]) -> None: ...


class JsonlFileFlagSink:
    """Write-only local JSON Lines (``.jsonl``) sink with ``O_APPEND`` + ``O_NOFOLLOW`` + ``flock`` + ``0o600`` (no read-back API)."""

    def __init__(self, path: str | Path) -> None:
        self.path, self._lock = Path(path), threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        payload = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            target = Path(os.path.abspath(os.fspath(self.path)))
            _ensure_safe_parent_dir(target.parent)
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            fd, locked = os.open(os.fspath(target), flags, 0o600), False
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()):
                    raise OSError("knowledge flag sink target must be a regular file owned by current user")
                if hasattr(os, "fchmod") and (stat.S_IMODE(st.st_mode) & 0o077):
                    os.fchmod(fd, 0o600)
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    locked = True
                view, written = memoryview(payload), 0
                while written < len(payload):
                    if (n := os.write(fd, view[written:])) <= 0:
                        raise OSError("Short write to knowledge flag sink")
                    written += n
                os.fsync(fd)
            finally:
                try:
                    if locked and fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _validate_tool_args(arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(arguments, Mapping):
        return None, "invalid_arguments"
    if set(arguments) - _ALLOWED_TOOL_ARGS:
        return None, "unknown_arguments"
    if not isinstance(kind := arguments.get("kind"), str) or kind not in VALID_KINDS:
        return None, "invalid_kind"
    observed = arguments["observed"].strip() if isinstance(arguments.get("observed"), str) else ""
    if not observed or len(observed) > MAX_OBSERVED_LENGTH:
        return None, "invalid_observed"
    parsed: dict[str, Any] = {"kind": kind, "observed": observed}
    for key, max_len, reason in (("item_ref", MAX_ITEM_REF_LENGTH, "invalid_item_ref"), ("suggested_fix", MAX_SUGGESTED_FIX_LENGTH, "invalid_suggested_fix")):
        raw = arguments.get(key)
        if raw is None or (isinstance(raw, str) and len(raw.strip()) <= max_len):
            parsed[key] = raw.strip() or None if isinstance(raw, str) else None
        else:
            return None, reason
    return parsed, None


def build_flag_record(arguments: Mapping[str, Any], *, context: TurnContext, flag_id: str | None = None, recorded_at: datetime | None = None) -> dict[str, Any]:
    """Validate tool arguments and build a canonical ``knowledge-flag/v1`` record."""
    if not isinstance(context, TurnContext):
        raise TypeError("context must be a TurnContext")
    parsed, err = _validate_tool_args(arguments)
    if err is not None or parsed is None:
        raise ValueError(err or "invalid_arguments")
    resolved_id = str(uuid.uuid4()) if flag_id is None else flag_id.strip()
    if not resolved_id or len(resolved_id) > MAX_FLAG_ID_LENGTH:
        raise ValueError("flag_id must be 1..128 characters")
    ts = datetime.now(UTC) if recorded_at is None else _as_utc(recorded_at)
    return {
        "schema_version": SCHEMA_VERSION, "flag_id": resolved_id, "recorded_at": ts.isoformat().replace("+00:00", "Z"),
        **parsed, "agent_id": context.agent_id, "session_id": context.session_id, "trace_id": context.trace_id,
        "taint": {"tainted": context.tainted, "sources": list(context.taint_sources)},
        "acl_scope": {"visibility": context.acl_visibility, "principal_id": context.principal_id, "on_behalf_of": context.on_behalf_of, "scopes": list(context.acl_scopes)},
    }


def _bad_str(val: Any, max_len: int, required: bool) -> bool:
    return (val is not None or required) and (not isinstance(val, str) or (required and not val) or len(val) > max_len)


def _bad_list(obj: Mapping[str, Any], key: str) -> bool:
    return key in obj and (not isinstance(v := obj[key], list) or any(_bad_str(s, MAX_IDENTIFIER_LENGTH, True) for s in v))


def _valid_ts(ts: Any) -> bool:
    try:
        return isinstance(ts, str) and bool(_RFC3339_RE.fullmatch(ts)) and bool(datetime.fromisoformat(ts.replace("Z", "+00:00").replace("z", "+00:00")))
    except ValueError:
        return False


def validate_flag_record(record: Mapping[str, Any]) -> list[str]:
    """Validate a ``knowledge-flag/v1`` record without third-party dependencies; returns failing paths."""
    if not isinstance(record, Mapping):
        return ["<root>"]
    errors: list[str] = ["<root>"] if (not _REQUIRED_KEYS.issubset(record) or (set(record) - _ALLOWED_KEYS)) else []
    if record.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version")
    for field, max_len, req in (("flag_id", MAX_FLAG_ID_LENGTH, True), ("observed", MAX_OBSERVED_LENGTH, True), ("agent_id", MAX_IDENTIFIER_LENGTH, True), ("session_id", MAX_IDENTIFIER_LENGTH, True), ("item_ref", MAX_ITEM_REF_LENGTH, False), ("suggested_fix", MAX_SUGGESTED_FIX_LENGTH, False), ("trace_id", MAX_IDENTIFIER_LENGTH, False)):
        if field in record and _bad_str(record[field], max_len, req):
            errors.append(field)
    if "recorded_at" in record and not _valid_ts(record["recorded_at"]):
        errors.append("recorded_at")
    if "kind" in record and (not isinstance(record["kind"], str) or record["kind"] not in VALID_KINDS):
        errors.append("kind")
    if isinstance(taint := record.get("taint"), Mapping):
        if set(taint) != {"tainted", "sources"}:
            errors.append("taint")
        if "tainted" in taint and not isinstance(taint["tainted"], bool):
            errors.append("taint.tainted")
        if _bad_list(taint, "sources"):
            errors.append("taint.sources")
    elif "taint" in record:
        errors.append("taint")
    if isinstance(acl := record.get("acl_scope"), Mapping):
        if "visibility" not in acl or (set(acl) - {"visibility", "principal_id", "on_behalf_of", "scopes"}):
            errors.append("acl_scope")
        if "visibility" in acl and (not isinstance(acl["visibility"], str) or acl["visibility"] not in VALID_ACL_VISIBILITIES):
            errors.append("acl_scope.visibility")
        for opt in ("principal_id", "on_behalf_of"):
            if opt in acl and _bad_str(acl[opt], MAX_IDENTIFIER_LENGTH, False):
                errors.append(f"acl_scope.{opt}")
        if _bad_list(acl, "scopes"):
            errors.append("acl_scope.scopes")
    elif "acl_scope" in record:
        errors.append("acl_scope")
    return errors


class KnowledgeFlagTool:
    """Write-only ``report_knowledge_gap`` MCP tool with session and daily caps."""

    name, descriptor = TOOL_NAME, _ToolDescriptorAttr()

    def __init__(self, sink: FlagSink, *, caps: FlagCaps | None = None, enabled: bool = True, clock: Callable[[], datetime] | None = None, id_factory: Callable[[], str] | None = None) -> None:
        self._sink, self.caps, self.enabled = sink, (caps if caps is not None else FlagCaps()), bool(enabled)
        self._clock, self._id_factory = clock or (lambda: datetime.now(UTC)), id_factory or (lambda: str(uuid.uuid4()))
        self._lock, self._session_counts, self._daily_counts = threading.Lock(), {}, {}

    def call(self, arguments: Mapping[str, Any] | None, *, context: TurnContext) -> dict[str, Any]:
        """Record a knowledge gap flag and return a non-blocking acknowledgement."""
        try:
            if not self.enabled or not isinstance(context, TurnContext):
                return {"status": "ignored", "reason": "disabled" if not self.enabled else "invalid_context"}
            parsed, err = _validate_tool_args(arguments)
            if err is not None or parsed is None:
                return {"status": "ignored", "reason": err or "invalid_arguments"}
            with self._lock:
                now_utc = _as_utc(self._clock())
                s_key, d_key = (context.agent_id, context.session_id), (context.agent_id, now_utc.date().isoformat())
                if self._session_counts.get(s_key, 0) >= self.caps.per_session:
                    return {"status": "capped", "reason": "session_cap"}
                if self._daily_counts.get(d_key, 0) >= self.caps.per_agent_per_day:
                    return {"status": "capped", "reason": "daily_cap"}
                raw_id = str(self._id_factory()).strip()
                flag_id = raw_id if raw_id and len(raw_id) <= MAX_FLAG_ID_LENGTH else str(uuid.uuid4())
                try:
                    self._sink.write(build_flag_record(parsed, context=context, flag_id=flag_id, recorded_at=now_utc))
                except Exception:  # noqa: BLE001 - sink I/O errors return non-blocking ack
                    return {"status": "ignored", "reason": "sink_error"}
                self._session_counts[s_key] = self._session_counts.get(s_key, 0) + 1
                self._daily_counts[d_key] = self._daily_counts.get(d_key, 0) + 1
                return {"status": "recorded", "flag_id": flag_id}
        except Exception:  # noqa: BLE001 - non-blocking ack must never derail a turn
            return {"status": "ignored", "reason": "internal_error"}


def _rpc(req_id: Any, *, result: dict[str, Any] | None = None, error: tuple[int, str] | None = None) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": error[0], "message": error[1]}} if error else {"jsonrpc": "2.0", "id": req_id, "result": result}


def handle_mcp_request(request: Mapping[str, Any], *, tool: KnowledgeFlagTool, context: TurnContext) -> dict[str, Any]:
    """Handle one MCP JSON-RPC 2.0 request exposing ONLY ``report_knowledge_gap``."""
    if not isinstance(request, Mapping) or not isinstance(method := request.get("method"), str) or not method:
        return _rpc(request.get("id") if isinstance(request, Mapping) else None, error=(-32600, "Invalid Request"))
    req_id = request.get("id")
    if method == "initialize":
        return _rpc(req_id, result={"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {"tools": {}}, "serverInfo": {"name": "knowledge-flag-tool", "version": "1.0.0"}})
    if method in ("notifications/initialized", "tools/list"):
        return _rpc(req_id, result={} if method == "notifications/initialized" else {"tools": [tool_descriptor()]})
    if method == "tools/call":
        if not isinstance(params := request.get("params"), Mapping) or params.get("name") != TOOL_NAME:
            msg = "Invalid params: object expected" if not isinstance(request.get("params"), Mapping) else f"Unknown tool: {request['params'].get('name')!r}"
            return _rpc(req_id, error=(-32602, msg))
        ack = tool.call({} if params.get("arguments") is None else params.get("arguments"), context=context)
        return _rpc(req_id, result={"content": [{"type": "text", "text": json.dumps(ack, ensure_ascii=False, separators=(",", ":"))}], "structuredContent": ack, "isError": False})
    return _rpc(req_id, error=(-32601, f"Method not found: {method}"))


def serve_mcp_stdio(tool: KnowledgeFlagTool, context_provider: Callable[[], TurnContext], *, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
    """Line-delimited JSON-RPC stdio loop for mounting ``report_knowledge_gap`` standalone."""
    in_stream, out_stream = stdin or sys.stdin, stdout or sys.stdout
    for raw_line in in_stream:
        if not (line := raw_line.strip()):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            response = _rpc(None, error=(-32700, "Parse error"))
        else:
            if isinstance(payload, Mapping) and payload.get("id") is None and payload.get("method") == "notifications/initialized":
                continue
            response = handle_mcp_request(payload, tool=tool, context=context_provider())
        out_stream.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
        out_stream.flush()
