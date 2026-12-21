"""Neutral ``agent-feedback/v1`` helpers, canonical ``aq.feedback.*`` span attributes, MCP drop-in tool, and JSONL sink."""
from __future__ import annotations

import copy
import inspect
import json
import os
import re
import stat
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

SCHEMA_VERSION, TOOL_NAME = "agent-feedback/v1", "send_feedback"
VALID_KINDS: tuple[str, ...] = ("bug", "confusing", "missing", "slow", "other")
VALID_ACL_VISIBILITIES: tuple[str, ...] = ("shared", "team", "user", "restricted")
DEFAULT_SESSION_CAP, FEEDBACK_FILE_ENV, TELEMETRY_RETENTION_CLASS = 5, "HUMAX_FEEDBACK_FILE", "S"
_TRACING_DISABLED_ENV, _LEGACY_TRACING_DISABLED_ENV = "HUMAX_TRACING_DISABLED", "AQ_TRACING_DISABLED"
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


def _tracing_disabled() -> bool:
    raw = os.environ.get(_TRACING_DISABLED_ENV)
    if raw is None or not raw.strip():
        raw = os.environ.get(_LEGACY_TRACING_DISABLED_ENV, "")
    return raw.strip().lower() in _TRUTHY_ENV
MAX_FEEDBACK_ID_LENGTH, MAX_TOOL_LENGTH, MAX_OBSERVED_LENGTH, MAX_SUGGESTED_FIX_LENGTH, MAX_INTENT_LENGTH, MAX_IDENTIFIER_LENGTH = 128, 256, 4000, 4000, 1000, 256
FEEDBACK_SCHEMA_VERSION_ATTR, FEEDBACK_ID_ATTR, FEEDBACK_STATUS_ATTR, FEEDBACK_RETENTION_ATTR = "aq.feedback.schema_version", "aq.feedback.id", "aq.feedback.status", "aq.feedback.retention_class"
FEEDBACK_TOOL_ATTR, FEEDBACK_KIND_ATTR, FEEDBACK_OBSERVED_ATTR, FEEDBACK_SUGGESTED_FIX_ATTR = "aq.feedback.tool", "aq.feedback.kind", "aq.feedback.observed", "aq.feedback.suggested_fix"
FEEDBACK_INTENT_ATTR, FEEDBACK_TURN_ID_ATTR, FEEDBACK_PRINCIPAL_ID_ATTR, FEEDBACK_ON_BEHALF_OF_ATTR = "aq.feedback.intent", "aq.feedback.turn_id", "aq.feedback.principal_id", "aq.feedback.on_behalf_of"
FEEDBACK_ACL_VISIBILITY_ATTR, FEEDBACK_SCOPES_ATTR, FEEDBACK_EVENT_NAME = "aq.feedback.acl_visibility", "aq.feedback.scopes", "aq.feedback"
_UNSET = object()
_ALLOWED_TOOL_ARGS = frozenset({"tool", "kind", "observed", "suggested_fix", "intent"})
_REQUIRED_KEYS = frozenset({"schema_version", "feedback_id", "recorded_at", "kind", "observed", "caller"})
_ALLOWED_KEYS = _REQUIRED_KEYS | frozenset({"tool", "suggested_fix", "intent", "turn_id", "span_id", "trace_id"})
_RFC3339_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$")
_QUOTED_SECRET = "|".join((
    r'\\"(?:\\\\\\"|\\\\(?!\\")|\\[^"\\\r\n]|[^"\\\r\n])*(?:\\")?',
    r"\\'(?:\\\\\\'|\\\\(?!\\')|\\[^'\\\r\n]|[^'\\\r\n])*(?:\\')?",
    r'"(?:\\[^\r\n]|[^"\\\r\n])*"?',
    r"'(?:\\[^\r\n]|[^'\\\r\n])*'?",
))
_SCRUB_PATTERNS = (
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|$)"), "[REDACTED]"),
    (re.compile(r"""(?<![a-z0-9+.-])([a-z][a-z0-9+.-]*://)([^\s/?#"'<>]+)@""", re.IGNORECASE), r"\1[REDACTED]@"),
    (re.compile(rf"\b(?:Bearer|Authorization\s*[:=]\s*(?:Basic|Token))\s+(?:{_QUOTED_SECRET}|(?:\\[^\s\"'\r\n]|[^\s\"'\\])+)", re.IGNORECASE | re.MULTILINE), "[REDACTED]"),
    (re.compile(rf"\b(?:x-humax-final-check-grant|x-api-key)[ \t]*[:=][ \t]*(?:{_QUOTED_SECRET}|[^\s&\"'\\]+)", re.IGNORECASE | re.MULTILINE), "[REDACTED]"),
    (re.compile(r"\b[Bb][Aa][Ss][Ii][Cc]\s+(?:[A-Za-z0-9+/]{4,}={1,2}(?![\w+/=])|(?=[A-Za-z0-9+/]{8,}(?![\w+/=]))[A-Za-z0-9+/][a-z]*[A-Z0-9+/][A-Za-z0-9+/]*(?![\w+/=]))", re.MULTILINE), "[REDACTED]"),
    (re.compile(r"(?:(?:humax|aq)_(?:live|test)_|\b\w*fcg_)[^\s\"'\\]+", re.IGNORECASE), "[REDACTED]"),
    (re.compile(r"\b(?:AKIA|ASIA|AROA|AIDA|AIPA|ANPA|ANVA|AGPA)[A-Z0-9]{16}\b"), "[REDACTED]"),
    (re.compile(r"\b(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]+\b|\bAIza[0-9A-Za-z\-_]{20,}\b|\bxox[baprs]-[A-Za-z0-9-]+\b"), "[REDACTED]"),
    (re.compile(r"(?:(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_=-]*|sk-(?:ant-|proj-|live-|test-)?[\w-]{16,}|x-amz-(?:security-token|signature|credential)\s*[:=]\s*[^\s&\"'\\]+)", re.IGNORECASE), "[REDACTED]"),
)
_TOOL_DESCRIPTOR: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": "Report a bug, confusing behavior, missing capability, or slowness encountered while using tools. Write-only and non-blocking: records scrubbed feedback on the active span or local sink up to the session cap and returns 'recorded', 'capped', or 'ignored' so the turn continues.",
    "inputSchema": {
        "type": "object", "additionalProperties": False, "required": ["kind", "observed"],
        "properties": {
            "tool": {"type": "string", "maxLength": MAX_TOOL_LENGTH, "description": "Optional name of the tool the feedback is about."},
            "kind": {"type": "string", "enum": list(VALID_KINDS), "description": "Category of feedback: bug, confusing, missing, slow, or other."},
            "observed": {"type": "string", "minLength": 1, "maxLength": MAX_OBSERVED_LENGTH, "description": "Concise description of what happened or got in the way."},
            "suggested_fix": {"type": "string", "maxLength": MAX_SUGGESTED_FIX_LENGTH, "description": "Optional suggested fix or improvement."},
            "intent": {"type": "string", "maxLength": MAX_INTENT_LENGTH, "description": "Optional one-sentence note on why you are calling this tool."},
        },
    },
    "annotations": {"title": "Send tool feedback", "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
}


def tool_descriptor() -> dict[str, Any]:
    """Return a fresh deep copy of the ``send_feedback`` MCP tool descriptor."""
    return copy.deepcopy(_TOOL_DESCRIPTOR)


def __getattr__(name: str) -> Any:
    if name == "TOOL_DESCRIPTOR":
        return tool_descriptor()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), "TOOL_DESCRIPTOR"])


def scrub_text(text: str, secrets: Sequence[str] = ()) -> str:
    """Strip NUL bytes and redact secrets, tokens, API keys, and embedded URL credentials."""
    cleaned = text.replace("\x00", "")
    if secrets:
        normalized = sorted(
            dict.fromkeys(stripped for secret in secrets if secret and (stripped := secret.replace("\x00", ""))),
            key=len,
            reverse=True,
        )
        for secret in normalized:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pat, repl in _SCRUB_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


def default_feedback_path() -> Path:
    """Resolve the default JSONL feedback file (``HUMAX_FEEDBACK_FILE`` or ``~/.humax/feedback.jsonl``)."""
    return Path(p).expanduser() if (p := os.environ.get(FEEDBACK_FILE_ENV, "").strip()) else (Path.home() / ".humax" / "feedback.jsonl")


def span_ids(span: Any) -> tuple[str | None, str | None]:
    """Extract lowercase hex ``(trace_id, span_id)`` from an OpenTelemetry-like span if available."""
    if not callable(get_ctx := getattr(span, "get_span_context", None)):
        return None, None
    sc = get_ctx()
    tid, sid = getattr(sc, "trace_id", 0), getattr(sc, "span_id", 0)
    return (f"{tid:032x}" if isinstance(tid, int) and tid else None, f"{sid:016x}" if isinstance(sid, int) and sid else None)


def _clean_opt_id(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if len(cleaned := value.replace("\x00", "").strip()) > MAX_IDENTIFIER_LENGTH:
        raise ValueError(f"{field} exceeds {MAX_IDENTIFIER_LENGTH} characters")
    return cleaned or None


@dataclass(frozen=True)
class FeedbackContext:
    """Trusted runtime turn and caller metadata attached to every ``agent-feedback/v1`` record."""

    turn_id: str | None = None
    span_id: str | None = None
    trace_id: str | None = None
    principal_id: str | None = None
    on_behalf_of: str | None = None
    acl_visibility: str = "shared"
    scopes: Sequence[str] = ()

    def __post_init__(self) -> None:
        for attr in ("turn_id", "span_id", "trace_id", "principal_id", "on_behalf_of"):
            object.__setattr__(self, attr, _clean_opt_id(getattr(self, attr), attr))
        if self.acl_visibility not in VALID_ACL_VISIBILITIES:
            raise ValueError(f"acl_visibility must be one of {VALID_ACL_VISIBILITIES}, got {self.acl_visibility!r}")
        if isinstance(self.scopes, (str, bytes)):
            raise TypeError("scopes must be a sequence of strings")
        object.__setattr__(self, "scopes", tuple(c for item in self.scopes if (c := _clean_opt_id(item, "scopes entry")) is not None))


@dataclass(frozen=True)
class FeedbackRecord:
    """Typed representation of an ``agent-feedback/v1`` record."""

    feedback_id: str
    recorded_at: str
    kind: str
    observed: str
    tool: str | None = None
    suggested_fix: str | None = None
    intent: str | None = None
    turn_id: str | None = None
    span_id: str | None = None
    trace_id: str | None = None
    principal_id: str | None = None
    on_behalf_of: str | None = None
    acl_visibility: str = "shared"
    scopes: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "feedback_id": self.feedback_id, "recorded_at": self.recorded_at, "tool": self.tool, "kind": self.kind, "observed": self.observed, "suggested_fix": self.suggested_fix, "intent": self.intent, "turn_id": self.turn_id, "span_id": self.span_id, "trace_id": self.trace_id, "caller": {"principal_id": self.principal_id, "on_behalf_of": self.on_behalf_of, "acl_visibility": self.acl_visibility, "scopes": list(self.scopes)}}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeedbackRecord:
        c = data.get("caller") if isinstance(data.get("caller"), Mapping) else {}
        return cls(schema_version=str(data.get("schema_version") or SCHEMA_VERSION), feedback_id=str(data["feedback_id"]), recorded_at=str(data["recorded_at"]), tool=data.get("tool"), kind=str(data["kind"]), observed=str(data["observed"]), suggested_fix=data.get("suggested_fix"), intent=data.get("intent"), turn_id=data.get("turn_id"), span_id=data.get("span_id"), trace_id=data.get("trace_id"), principal_id=c.get("principal_id"), on_behalf_of=c.get("on_behalf_of"), acl_visibility=str(c.get("acl_visibility") or "shared"), scopes=tuple(c.get("scopes") or ()))


@runtime_checkable
class FeedbackSink(Protocol):
    """Write-only destination for ``agent-feedback/v1`` records."""

    def write(self, record: dict[str, Any]) -> None: ...


def _allowed_symlink_ancestors() -> set[str]:
    allowed: set[str] = {"/var", "/tmp", "/etc"} if sys.platform == "darwin" else set()
    for get_base in (tempfile.gettempdir, Path.home, os.getcwd):
        try:
            base = get_base()
            if not base:
                continue
            cur = os.path.abspath(os.fspath(base))
        except Exception:  # noqa: BLE001 - unavailable default directory still allows explicit paths
            continue
        while True:
            allowed.add(cur)
            up = os.path.dirname(cur)
            if up == cur:
                break
            cur = up
    return allowed


def _ensure_safe_parent_dir(parent: Path) -> None:
    """Create missing parent directories top-down, rejecting symlinks outside allowlisted system ancestors."""
    allowed = _allowed_symlink_ancestors()
    chain: list[str] = []
    cur = os.path.abspath(os.fspath(parent))
    while True:
        chain.append(cur)
        up = os.path.dirname(cur)
        if up == cur:
            break
        cur = up
    for directory in reversed(chain):
        try:
            st = os.lstat(directory)
        except FileNotFoundError:
            try:
                os.mkdir(directory, 0o700)
                continue
            except FileExistsError:
                st = os.lstat(directory)
        if stat.S_ISLNK(st.st_mode):
            if directory not in allowed:
                raise OSError("sink parent directory must not be a symlink")
            if not stat.S_ISDIR(os.stat(directory).st_mode):
                raise OSError("sink parent path is not a directory")
        elif not stat.S_ISDIR(st.st_mode):
            raise OSError("sink parent path is not a directory")


class FileFeedbackSink:
    """Write-only local JSON Lines (``.jsonl``) sink with ``O_APPEND`` + ``O_NOFOLLOW`` + ``flock`` + ``0o600``."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self._raw_path, self._lock = path, threading.Lock()

    @property
    def path(self) -> Path:
        return Path(self._raw_path).expanduser() if self._raw_path is not None else default_feedback_path()

    def write(self, record: FeedbackRecord | Mapping[str, Any]) -> None:
        data = record.to_dict() if isinstance(record, FeedbackRecord) else dict(record)
        payload = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8", errors="replace")
        with self._lock:
            target = Path(os.path.abspath(os.fspath(self.path)))
            _ensure_safe_parent_dir(target.parent)
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            fd, locked = os.open(os.fspath(target), flags, 0o600), False
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()):
                    raise OSError("feedback sink target must be a regular file owned by current user")
                if hasattr(os, "fchmod") and (stat.S_IMODE(st.st_mode) & 0o077):
                    os.fchmod(fd, 0o600)
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    locked = True
                view, written = memoryview(payload), 0
                while written < len(payload):
                    if (n := os.write(fd, view[written:])) <= 0:
                        raise OSError("Short write to agent feedback sink")
                    written += n
                os.fsync(fd)
            finally:
                try:
                    if locked and fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)


def validate_feedback_args(arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Validate raw ``send_feedback`` tool arguments; returns ``(parsed, error_reason)``."""
    if not isinstance(arguments, Mapping):
        return None, "invalid_arguments"
    if set(arguments) - _ALLOWED_TOOL_ARGS:
        return None, "unknown_arguments"
    if not isinstance(kind := arguments.get("kind"), str) or kind not in VALID_KINDS:
        return None, "invalid_kind"
    observed = arguments["observed"].replace("\x00", "").strip() if isinstance(arguments.get("observed"), str) else ""
    if not observed or len(observed) > MAX_OBSERVED_LENGTH:
        return None, "invalid_observed"
    parsed: dict[str, Any] = {"kind": kind, "observed": observed}
    for key, max_len, reason in (("tool", MAX_TOOL_LENGTH, "invalid_tool"), ("suggested_fix", MAX_SUGGESTED_FIX_LENGTH, "invalid_suggested_fix"), ("intent", MAX_INTENT_LENGTH, "invalid_intent")):
        raw = arguments.get(key)
        if raw is None or (isinstance(raw, str) and len(raw.replace("\x00", "").strip()) <= max_len):
            parsed[key] = raw.replace("\x00", "").strip() or None if isinstance(raw, str) else None
        else:
            return None, reason
    return parsed, None


def build_feedback_record(arguments: Mapping[str, Any], *, context: FeedbackContext | None = None, feedback_id: str | None = None, recorded_at: datetime | None = None, secrets: Sequence[str] = ()) -> dict[str, Any]:
    """Validate tool arguments, scrub secrets, and build a canonical ``agent-feedback/v1`` record."""
    ctx = FeedbackContext() if context is None else context
    if not isinstance(ctx, FeedbackContext):
        raise TypeError("context must be a FeedbackContext")
    parsed, err = validate_feedback_args(arguments)
    if err is not None or parsed is None:
        raise ValueError(err or "invalid_arguments")
    resolved_id = str(uuid.uuid4()) if feedback_id is None else feedback_id.strip()
    if not resolved_id or len(resolved_id) > MAX_FEEDBACK_ID_LENGTH:
        raise ValueError("feedback_id must be 1..128 characters")
    ts = datetime.now(UTC) if recorded_at is None else (recorded_at.replace(tzinfo=UTC) if recorded_at.tzinfo is None else recorded_at.astimezone(UTC))
    opt = lambda k, lim: scrub_text(parsed[k], secrets)[:lim] if parsed[k] is not None else None  # noqa: E731
    return FeedbackRecord(feedback_id=resolved_id, recorded_at=ts.isoformat().replace("+00:00", "Z"), kind=parsed["kind"], observed=scrub_text(parsed["observed"], secrets)[:MAX_OBSERVED_LENGTH], tool=opt("tool", MAX_TOOL_LENGTH), suggested_fix=opt("suggested_fix", MAX_SUGGESTED_FIX_LENGTH), intent=opt("intent", MAX_INTENT_LENGTH), turn_id=ctx.turn_id, span_id=ctx.span_id, trace_id=ctx.trace_id, principal_id=ctx.principal_id, on_behalf_of=ctx.on_behalf_of, acl_visibility=ctx.acl_visibility, scopes=tuple(ctx.scopes)).to_dict()


def _bad_str(val: Any, max_len: int, required: bool) -> bool:
    return (val is not None or required) and (not isinstance(val, str) or (required and not val) or len(val) > max_len)


def validate_feedback_record(record: FeedbackRecord | Mapping[str, Any]) -> list[str]:
    """Validate an ``agent-feedback/v1`` record using stdlib only; returns failing paths."""
    if not isinstance(data := (record.to_dict() if isinstance(record, FeedbackRecord) else record), Mapping):
        return ["<root>"]
    errors: list[str] = ["<root>"] if (not _REQUIRED_KEYS.issubset(data) or (set(data) - _ALLOWED_KEYS)) else []
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version")
    errors.extend(f for f, lim, req in (("feedback_id", MAX_FEEDBACK_ID_LENGTH, True), ("observed", MAX_OBSERVED_LENGTH, True), ("tool", MAX_TOOL_LENGTH, False), ("suggested_fix", MAX_SUGGESTED_FIX_LENGTH, False), ("intent", MAX_INTENT_LENGTH, False), ("turn_id", MAX_IDENTIFIER_LENGTH, False), ("span_id", MAX_IDENTIFIER_LENGTH, False), ("trace_id", MAX_IDENTIFIER_LENGTH, False)) if f in data and _bad_str(data[f], lim, req))
    if "recorded_at" in data:
        try:
            if not (isinstance(ts := data["recorded_at"], str) and _RFC3339_RE.fullmatch(ts) and datetime.fromisoformat(ts.replace("Z", "+00:00").replace("z", "+00:00"))):
                errors.append("recorded_at")
        except ValueError:
            errors.append("recorded_at")
    if "kind" in data and (not isinstance(data["kind"], str) or data["kind"] not in VALID_KINDS):
        errors.append("kind")
    if isinstance(c := data.get("caller"), Mapping):
        if "acl_visibility" not in c or (set(c) - {"principal_id", "on_behalf_of", "acl_visibility", "scopes"}):
            errors.append("caller")
        if "acl_visibility" in c and (not isinstance(c["acl_visibility"], str) or c["acl_visibility"] not in VALID_ACL_VISIBILITIES):
            errors.append("caller.acl_visibility")
        errors.extend(f"caller.{o}" for o in ("principal_id", "on_behalf_of") if o in c and _bad_str(c[o], MAX_IDENTIFIER_LENGTH, False))
        if "scopes" in c and (not isinstance(s := c["scopes"], list) or any(_bad_str(x, MAX_IDENTIFIER_LENGTH, True) for x in s)):
            errors.append("caller.scopes")
    elif "caller" in data:
        errors.append("caller")
    return errors


def feedback_span_attributes(record: FeedbackRecord | Mapping[str, Any], *, status: str = "recorded") -> dict[str, Any]:
    """Build canonical ``aq.feedback.*`` OpenTelemetry span attributes for an ``agent-feedback/v1`` record."""
    data = record.to_dict() if isinstance(record, FeedbackRecord) else record
    c = data.get("caller") if isinstance(data.get("caller"), Mapping) else {}
    attrs: dict[str, Any] = {FEEDBACK_SCHEMA_VERSION_ATTR: str(data.get("schema_version") or SCHEMA_VERSION), FEEDBACK_ID_ATTR: str(data["feedback_id"]), FEEDBACK_STATUS_ATTR: status, FEEDBACK_RETENTION_ATTR: TELEMETRY_RETENTION_CLASS, FEEDBACK_KIND_ATTR: str(data["kind"]), FEEDBACK_OBSERVED_ATTR: str(data["observed"])}
    for src, key, attr in ((data, "tool", FEEDBACK_TOOL_ATTR), (data, "suggested_fix", FEEDBACK_SUGGESTED_FIX_ATTR), (data, "intent", FEEDBACK_INTENT_ATTR), (data, "turn_id", FEEDBACK_TURN_ID_ATTR), (c, "acl_visibility", FEEDBACK_ACL_VISIBILITY_ATTR), (c, "principal_id", FEEDBACK_PRINCIPAL_ID_ATTR), (c, "on_behalf_of", FEEDBACK_ON_BEHALF_OF_ATTR)):
        if (val := src.get(key)) is not None:
            attrs[attr] = str(val)
    if scopes := c.get("scopes"):
        attrs[FEEDBACK_SCOPES_ATTR] = list(scopes)
    return attrs


def record_feedback_on_span(span: Any, record: FeedbackRecord | Mapping[str, Any], *, emit_event: bool = False) -> dict[str, Any]:
    """Attach canonical ``aq.feedback.*`` attributes (and optional ``aq.feedback`` event) to a recording span."""
    attrs = feedback_span_attributes(record)
    if _tracing_disabled() or span is None or (callable(is_rec := getattr(span, "is_recording", None)) and not is_rec()):
        return attrs
    for key, value in attrs.items():
        span.set_attribute(key, value)
    if emit_event and hasattr(span, "add_event"):
        span.add_event(FEEDBACK_EVENT_NAME, attributes={("feedback_id" if k == FEEDBACK_ID_ATTR else k.removeprefix("aq.feedback.")): v for k, v in attrs.items() if k != FEEDBACK_STATUS_ATTR})
    return attrs


def _current_otel_span() -> Any | None:
    try:
        from opentelemetry import trace as otel_trace
        span = otel_trace.get_current_span()
        return span if callable(is_rec := getattr(span, "is_recording", None)) and is_rec() else None
    except ImportError:
        return None


def _try_ok(fn: Callable[[], Any]) -> bool:
    try:
        fn()
        return True
    except Exception:  # noqa: BLE001 - non-blocking telemetry / sink I/O
        return False


def _mark_span(span: Any, status: str) -> None:
    if span is not None:
        _try_ok(lambda: span.set_attribute(FEEDBACK_SCHEMA_VERSION_ATTR, SCHEMA_VERSION))
        _try_ok(lambda: span.set_attribute(FEEDBACK_STATUS_ATTR, status))


def send_feedback_handler(*, sink: FeedbackSink | None = None, context_provider: Callable[[], FeedbackContext] | None = None, span_provider: Callable[[], Any] | None = None, session_cap: int = DEFAULT_SESSION_CAP, emit_event: bool = False, fallback_to_file: bool = True, fallback_sink: FeedbackSink | None | object = _UNSET, secrets: Sequence[str] = (), clock: Callable[[], datetime] | None = None, id_factory: Callable[[], str] | None = None) -> Callable[..., dict[str, Any]]:
    """Build a non-blocking, write-only ``send_feedback`` handler accepting either a dict or keyword args.

    ``session_cap`` is enforced per handler across calls and callers.
    """
    if isinstance(session_cap, bool) or not isinstance(session_cap, int) or session_cap < 0:
        raise ValueError(f"session_cap must be an integer >= 0, got {session_cap!r}")
    frozen_secrets = tuple(secrets)
    lock, count, now_fn, id_fn = threading.Lock(), [0], clock or (lambda: datetime.now(UTC)), id_factory or (lambda: str(uuid.uuid4()))

    def handle(arguments: Mapping[str, Any] | None = None, /, **kwargs: Any) -> dict[str, Any]:
        rec_span: Any = None
        try:
            span = None if _tracing_disabled() else (span_provider() if span_provider is not None else _current_otel_span())
            span_rec = span is not None and (not callable(is_rec := getattr(span, "is_recording", None)) or bool(is_rec()))
            rec_span = span if span_rec else None
            raw: Any = ({**arguments, **kwargs} if isinstance(arguments, Mapping) else arguments) if (arguments is not None and kwargs) else (arguments if arguments is not None else kwargs)
            parsed, err = validate_feedback_args(raw)
            if err is not None or parsed is None:
                _mark_span(rec_span, "ignored")
                return {"status": "ignored", "reason": err or "invalid_arguments"}
            eff_sink: FeedbackSink | None = sink if sink is not None else (None if span_rec else (fallback_sink if fallback_sink is not _UNSET else (FileFeedbackSink() if fallback_to_file else None)))  # type: ignore[assignment]
            if not span_rec and eff_sink is None:
                return {"status": "ignored", "reason": "tracing_disabled"}
            with lock:
                if count[0] >= session_cap:
                    _mark_span(rec_span, "capped")
                    return {"status": "capped", "reason": "session_cap"}
                ctx = context_provider() if context_provider is not None else FeedbackContext()
                if not isinstance(ctx, FeedbackContext):
                    _mark_span(rec_span, "ignored")
                    return {"status": "ignored", "reason": "invalid_context"}
                if span_rec and (ctx.trace_id is None or ctx.span_id is None):
                    tid, sid = span_ids(span)
                    ctx = replace(ctx, span_id=ctx.span_id or sid, trace_id=ctx.trace_id or tid)
                fid = raw_id if (raw_id := str(id_fn()).strip()) and len(raw_id) <= MAX_FEEDBACK_ID_LENGTH else str(uuid.uuid4())
                record = build_feedback_record(parsed, context=ctx, feedback_id=fid, recorded_at=now_fn(), secrets=frozen_secrets)
                span_ok = span_rec and _try_ok(lambda: record_feedback_on_span(span, record, emit_event=emit_event))
                sink_ok = eff_sink is not None and _try_ok(lambda: eff_sink.write(record))
                if not span_ok and not sink_ok:
                    _mark_span(rec_span, "ignored")
                    return {"status": "ignored", "reason": "sink_error" if eff_sink is not None else "internal_error"}
                count[0] += 1
            part = ("file" if isinstance(eff_sink, FileFeedbackSink) else "custom") if sink_ok else None
            return {"status": "recorded", "feedback_id": record["feedback_id"], "sink": f"span+{part}" if (span_ok and part) else ("span" if span_ok else part)}
        except Exception:  # noqa: BLE001 - write-only feedback must never derail a turn
            _mark_span(rec_span, "ignored")
            return {"status": "ignored", "reason": "internal_error"}

    handle.name, handle.descriptor, handle.count_ref = TOOL_NAME, tool_descriptor(), count  # type: ignore[attr-defined]
    return handle


def register_send_feedback_tool(server_or_registry: Any, *, sink: FeedbackSink | None = None, context_provider: Callable[[], FeedbackContext] | None = None, span_provider: Callable[[], Any] | None = None, session_cap: int = DEFAULT_SESSION_CAP, emit_event: bool = False, fallback_to_file: bool = True) -> Callable[..., dict[str, Any]]:
    """Register ``send_feedback`` on a FastMCP/MCP server, custom registry, or dict in one call."""
    handler = send_feedback_handler(sink=sink, context_provider=context_provider, span_provider=span_provider, session_cap=session_cap, emit_event=emit_event, fallback_to_file=fallback_to_file)

    def send_feedback(kind: str, observed: str, tool: str | None = None, suggested_fix: str | None = None, intent: str | None = None) -> dict[str, Any]:
        return handler({"kind": kind, "observed": observed, **({} if tool is None else {"tool": tool}), **({} if suggested_fix is None else {"suggested_fix": suggested_fix}), **({} if intent is None else {"intent": intent})})

    send_feedback.__doc__, meta = _TOOL_DESCRIPTOR["description"], {"name": TOOL_NAME, "description": _TOOL_DESCRIPTOR["description"]}
    fit = lambda fn: meta if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in inspect.signature(fn).parameters.values()) else {k: v for k, v in meta.items() if k in inspect.signature(fn).parameters}  # noqa: E731
    if callable(reg := getattr(server_or_registry, "register_tool", None)):
        reg(tool_descriptor(), handler)
    elif callable(add := getattr(server_or_registry, "add_tool", None)):
        req_pos = [p for p in inspect.signature(add).parameters.values() if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        add(tool_descriptor(), handler) if len(req_pos) >= 2 else add(send_feedback, **fit(add))
    elif callable(tool_dec := getattr(server_or_registry, "tool", None)) and callable(res := tool_dec(**fit(tool_dec))):
        res(send_feedback)
    elif isinstance(server_or_registry, MutableMapping):
        server_or_registry[TOOL_NAME] = handler
    else:
        raise TypeError("server_or_registry must provide add_tool, tool, register_tool, or be a MutableMapping")
    return handler
