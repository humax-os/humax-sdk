"""Run a task over a dataset from Humax OS, score it with Humax OS scorers and upload the experiment.

``Eval`` runs your function on your machine, one call per dataset row (and
attempt). It sends the outputs to Humax OS. Humax OS scores them with the scorers you
saved in the app, the same code the app uses, so the numbers sit next to
experiments started in the app and compare with them. The experiment is
stored with source "sdk". Humax OS did not run the task, so its cost shows as
unknown.

``local_scorers`` are scorer functions of your own, such as exact domain checks
that no built-in scorer covers. They run next to the task on your
machine and report their scores with the upload. Each is named after a scorer
of the kind "Reported by your code" saved in Humax OS, so its scores compare and
gate like any other. A scorer function can say its check does not apply to a
row (``raise NotApplicable("why")``) and report what its own judge call
cost (``cost_usd``, ``model`` and ``usage`` in its dict).
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import re
import sys
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, TextIO
from urllib.parse import urlencode

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider

from . import __version__, fingerprints, report
from .client import COMMIT_SHA, Client, _encode_segment, _pick
from .config import FINAL_CHECK_GRANT_HEADER, resolve_final_check_grant, tracing_disabled
from .errors import HumaxError, RegressionError
from .tracing import span

MAX_ERROR_CHARS = 300
REPORTED = "reported"
SCORER_ARGS = ("input", "output", "expected", "metadata")
# The model IDs Humax OS accepts, such as vertex_ai/gemini-3.8-flash.
MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")
MAX_ROW_COST = Decimal("1000000")
# The most one answer's metadata may take as compact JSON text, as the server checks it.
MAX_METADATA_CHARS = 16_384
MAX_STOP_REASON_CHARS = 64
USAGE_KEYS = (("tokens_in", ("input_tokens", "prompt_tokens")), ("tokens_out", ("output_tokens", "completion_tokens")))
_VERSION_FIX = "Pass a dataset version of 1 or more, or leave it out."
_REPEATS_FIX = "Pass a positive whole number such as 1 or 3, or leave it out."
_ALLOW_ERRORS_FIX = "Pass a whole number of 0 or more, such as 0 or 2."
_CONCURRENCY_FIX = "Pass a positive whole number such as 4, or leave it out."


def _exact_str(value: str) -> str:
    return value if type(value) is str else str.__str__(value)


def _type_name(value: object, default: str = "Error") -> str:
    try:
        raw = type(value).__name__
        if not isinstance(raw, str):
            return default
        return _exact_str(str(raw)) or default
    except Exception:
        return default


def _safe_text(value: object) -> str:
    """Convert a value to text without raising even when ``__str__`` or ``__repr__`` fails."""
    try:
        return _exact_str(str(value))
    except Exception:
        name = _type_name(value, default="")
        return f"<unprintable {name}>" if name else "<unprintable>"


def _error_text(exc: BaseException) -> str:
    return f"{_type_name(exc, 'Error')}: {_safe_text(exc)}"[:MAX_ERROR_CHARS]


def _require_int(name: str, value: Any, *, minimum: int, fix: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise HumaxError(f"{name} must be a whole number of {minimum} or more.", fix)
    return value


def _require_concurrency(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HumaxError("concurrency must be a whole number.", _CONCURRENCY_FIX)
    return max(1, value)


def _clone_value(value: Any) -> Any:
    """Copy a value for isolation across repeats and scorers, falling back to JSON round-trip."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return json.loads(json.dumps(value))


class _RowFingerprintObservation:
    """Fingerprint span attributes observed on child spans of one ``Eval`` task call."""

    def __init__(self, root_span_id: int) -> None:
        self.root_span_id = root_span_id
        self.child_spans = 0
        self.saw_any_fp = False
        self.has_v1 = False
        self.parts: dict[str, set[str]] = {part: set() for part in fingerprints.PARTS}
        self.unreadable: set[str] = set()

    def observe(self, attrs: Mapping[str, Any]) -> None:
        self.child_spans += 1
        fp_keys = [k for k in attrs if k.startswith(fingerprints.SPAN_PREFIX)]
        if not fp_keys:
            return
        self.saw_any_fp = True
        version = attrs.get(fingerprints.SPAN_PREFIX + "version")
        if ((isinstance(version, (int, float)) and not isinstance(version, bool) and version == fingerprints.VERSION)
                or version == str(fingerprints.VERSION)):
            self.has_v1 = True
        for part in fingerprints.PARTS:
            key = fingerprints.SPAN_PREFIX + part
            if key not in attrs:
                continue
            val = attrs[key]
            if isinstance(val, str) and fingerprints.SHA256_HEX.fullmatch(val):
                self.parts[part].add(val)
            else:
                self.unreadable.add(part)


class _EvalFingerprintObserver(SpanProcessor):
    """Lightweight span processor that inspects child spans of active ``Eval`` rows."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[int, _RowFingerprintObservation] = {}
        self._attached: weakref.WeakSet[Any] = weakref.WeakSet()

    def ensure_attached(self) -> bool:
        if tracing_disabled():
            return False
        try:
            tracer = otel_trace.get_tracer("humax_sdk")
            sp = getattr(tracer, "span_processor", None)
            if sp is not None and callable(getattr(sp, "add_span_processor", None)):
                with self._lock:
                    if sp not in self._attached:
                        sp.add_span_processor(self)
                        self._attached.add(sp)
                return True
            provider = otel_trace.get_tracer_provider()
            if isinstance(provider, TracerProvider):
                target = getattr(provider, "_active_span_processor", provider)
                with self._lock:
                    if target not in self._attached:
                        provider.add_span_processor(self)
                        self._attached.add(target)
                return True
        except Exception:
            return False
        return False

    def track(self, trace_id: int, root_span_id: int) -> _RowFingerprintObservation:
        obs = _RowFingerprintObservation(root_span_id)
        with self._lock:
            self._active[trace_id] = obs
        return obs

    def untrack(self, trace_id: int) -> None:
        with self._lock:
            self._active.pop(trace_id, None)

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        return None

    def on_end(self, span: Any) -> None:
        if not self._active:
            return
        ctx = span.get_span_context()
        with self._lock:
            obs = self._active.get(ctx.trace_id)
        if obs is None or ctx.span_id == obs.root_span_id:
            return
        obs.observe(span.attributes or {})

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


_fp_observer = _EvalFingerprintObserver()


def _fingerprint_span_warning(expected: Mapping[str, Any],
                              observations: Sequence[_RowFingerprintObservation]) -> str | None:
    """Warn once when traced task spans omit or disagree with the fingerprint uploaded by ``Eval``."""
    traced = [o for o in observations if o.child_spans > 0]
    if not traced:
        return None
    expected_parts = [p for p in fingerprints.PARTS if p in expected]
    if not expected_parts:
        return None
    if all(not o.saw_any_fp for o in traced):
        return ("Warning: spans from the task did not carry the fingerprint uploaded by Eval. "
                "Pass humax.fingerprint_attributes(fp) to your production spans so Humax OS can compare this "
                "test with live requests.")
    if any(o.saw_any_fp and not o.has_v1 for o in traced):
        return ("Warning: spans from the task carried a fingerprint without version 1. "
                "Make the span attributes with humax.fingerprint_attributes(fp).")
    differing: list[str] = []
    missing: list[str] = []
    for part in expected_parts:
        expected_hash = expected[part]
        has_diff = any(part in o.unreadable or any(v != expected_hash for v in o.parts[part]) for o in traced)
        has_missing = any(expected_hash not in o.parts[part] for o in traced)
        if has_diff:
            differing.append(part)
        elif has_missing:
            missing.append(part)
    if differing:
        return (f"Warning: spans from the task carried a different fingerprint ({', '.join(differing)}) "
                "than the fingerprint uploaded by Eval. Make sure production code and Eval use the same fingerprint.")
    if missing:
        return (f"Warning: spans from the task did not carry all parts of the fingerprint uploaded by Eval "
                f"(missing {', '.join(missing)}). Make sure production code and Eval use the same fingerprint.")
    return None


class NotApplicable(Exception):
    """Raised by a local scorer function when its check does not apply to the row.

        def workout_band(input, output, expected):
            if "band" not in expected:
                raise NotApplicable("This report has no workout.")
            ...

    Humax OS stores the row as not applicable: no score, no verdict and no
    error, left out of the check's mean, pass rate and comparison. Returning
    ``{"not_applicable": True, "reason": "..."}`` does the same. Returning
    ``None`` is still an error, so a forgotten ``return`` never reads as this.

    A judge call made before deciding is still paid for. Pass what it
    cost: ``raise NotApplicable("why", cost_usd=0.002, model="...", usage={...})``.
    """

    def __init__(self, reason: str = "", *, cost_usd: Any = None, model: Any = None, usage: Any = None):
        super().__init__(reason)
        self.cost_usd, self.model, self.usage = cost_usd, model, usage


@dataclass
class TaskOutput:
    """What a task returns when it also knows the model it called and what the call used.

        def task(row):
            resp = litellm.completion(model="vertex_ai/gemini-3.8-flash", messages=...)
            return TaskOutput(resp.choices[0].message.content, model=resp.model, usage=resp.usage,
                              cost_usd=litellm.completion_cost(resp),
                              stop_reason=resp.choices[0].finish_reason)

    ``output`` is what Humax OS and your local scorers score. ``usage`` is a dict
    or object with ``input_tokens`` and ``output_tokens`` (or ``prompt_tokens``
    and ``completion_tokens``, as LiteLLM and OpenAI give them). ``cost_usd`` is
    the cost of the call in US dollars. Leave out what you do not know: Humax OS
    shows it as unknown, never zero. A plain return value sends none of this.

    ``prompt_sha256`` is the SHA-256 hex digest of the system prompt that
    answered. With ``model`` on every row, it is the receipt Humax OS
    needs before a Final check upload can be marked and a version saved from it.

    ``metadata`` is a dict of your own diagnostics about the answer, such as why
    a part of it was removed. Humax OS stores it and shows it with the
    result. It is never scored as the answer and live match never compares it,
    so ``output`` can stay the bare answer production gives. It must be JSON of
    at most ``MAX_METADATA_CHARS`` characters, or it is left out and said once.
    Local scorers still get the row's metadata, not this.

    ``stop_reason`` is the provider's finish or stop reason for the answer,
    such as ``resp.choices[0].finish_reason`` (for example ``"end_turn"`` or
    ``"length"``). Humax OS stores it with the answer and fails delivery as
    truncated when the model stopped at a token limit (``"max_tokens"``,
    ``"length"``, ``"max_output_tokens"``, or
    ``"model_context_window_exceeded"``). Must be a non-empty string of at most
    ``MAX_STOP_REASON_CHARS`` characters, or it is left out and said once.
    """
    output: Any
    model: str | None = None
    usage: Any = None
    cost_usd: Any = None
    prompt_sha256: str | None = None
    metadata: dict[str, Any] | None = None
    stop_reason: str | None = None


ROW_SCOPES = ("all", "development", "held_out")
PROMPT_HASH = re.compile(r"[0-9a-f]{64}")


def scope_rows(rows: list[dict[str, Any]], scope: str) -> list[dict[str, Any]]:
    """The rows of one scope, as the server schedules them: a row with no split is a Practice row."""
    if scope == "all":
        return rows
    held = scope == "held_out"
    # A row whose expected answer was rejected is left out of a scoped run, as the server schedules it.
    return [r for r in rows if (r.get("split") == "held_out") == held and r.get("expected_status") != "rejected"]


def _valid_model(value: Any) -> bool:
    return isinstance(value, str) and MODEL_ID.fullmatch(value) is not None


def _tokens(value: Any) -> int | None:
    value = _plain(value)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _usage_value(usage: Any, names: Sequence[str],
                 on_error: Callable[[str], None] | None = None) -> Any:
    for name in names:
        try:
            value = usage.get(name) if isinstance(usage, Mapping) else getattr(usage, name, None)
        except Exception:
            if on_error is None:
                raise
            on_error(name)
            continue
        if value is not None:
            return value
    return None


def _cost_text(value: Any) -> str | None:
    """A cost as the decimal text the upload sends, or None when it is not a finite amount from 0 up."""
    value = _plain(value)
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        amount = Decimal(_safe_text(value).strip())
    except InvalidOperation:
        return None
    if not amount.is_finite() or not Decimal(0) <= amount <= MAX_ROW_COST:
        return None
    return format(amount, "f")


@dataclass
class EvalResult:
    experiment: dict[str, Any]
    compare: dict[str, Any] | None = None
    compare_error: str | None = None
    link: str | None = None
    exit_code: int = report.OK
    reason: str | None = None
    errors: list[str] = field(default_factory=list)
    purpose: str | None = None
    pass_rate_hidden: bool = False

    @property
    def verdict(self) -> str | None:
        return None if self.compare is None else self.compare["verdict"]

    @property
    def regression(self) -> bool:
        return self.verdict == "regression"


def _is_judge_labels_run(started: Mapping[str, Any] | None, exp: Mapping[str, Any] | None = None) -> bool:
    for payload in (started, exp):
        if isinstance(payload, Mapping) and (
            payload.get("purpose") == "judge_labels" or payload.get("pass_rate_hidden") is True
        ):
            return True
    return False


def _sanitize_hidden_experiment(exp: dict[str, Any], started: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a copy of a labelling run without pass rates or means exposed."""
    cleaned = copy.deepcopy(exp)
    if isinstance(started, Mapping) and started.get("purpose") and not cleaned.get("purpose"):
        cleaned["purpose"] = started["purpose"]
    cleaned["pass_rate_hidden"] = True
    summary = cleaned.get("summary")
    if isinstance(summary, dict) and isinstance(summary.get("scorers"), list):
        for sc in summary["scorers"]:
            if isinstance(sc, dict):
                sc["pass_rate"] = None
                sc["mean"] = None
    return cleaned


def _jsonable(value: Any) -> Any:
    """Outputs travel as JSON. Anything else is sent as its text, such as a Strands result."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return _safe_text(value)


def _call(task: Callable[[Any], Any], value: Any) -> Any:
    out = task(value)
    return asyncio.run(_await(out)) if inspect.isawaitable(out) else out


async def _await(awaitable: Any) -> Any:
    return await awaitable


def _scorer_kwargs(fn: Callable[..., Any], values: dict[str, Any]) -> dict[str, Any]:
    """The arguments a scorer function takes: all of them with ``**kwargs``, else the ones it names."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return values
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return values
    names = {p.name for p in params}
    return {k: v for k, v in values.items() if k in names}


def _scorer_takes_expected(fn: Callable[..., Any]) -> bool:
    """Whether a local scorer explicitly declares an ``expected`` parameter."""
    try:
        return "expected" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _plain(value: Any) -> Any:
    """A numpy scalar (np.float32, np.bool_) as the Python number or bool it holds. Anything else as it is."""
    if type(value).__module__ == "numpy":
        try:
            item = getattr(value, "item", None)
            if callable(item):
                return item()
        except Exception:
            return value
    return value


def _valid_score(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def _bad_return(value: Any) -> dict[str, Any]:
    shown = _safe_text(value)[:60] if isinstance(value, (int, float)) else f"a {_type_name(value, 'object')}"
    return {"error": f"The scorer returned {shown}, not a number from 0 to 1, a bool or a dict with a score."}


def _report(value: Any) -> dict[str, Any]:
    """What one scorer function returned, as the upload sends it. Anything else is an error, never a zero."""
    value = _plain(value)
    if isinstance(value, bool):
        return {"score": 1.0 if value else 0.0, "passed": value}
    if _valid_score(value):
        return {"score": float(value)}
    # not_applicable false says the check applies, the same as leaving it out.
    flag = _plain(value.get("not_applicable")) if isinstance(value, Mapping) else None
    if isinstance(value, Mapping) and flag not in (None, False):
        if flag is not True or any(value.get(k) is not None for k in ("score", "passed", "error")):
            return {"error": "The scorer returned not_applicable with a score, a verdict or an error. Return "
                             "not_applicable as true alone, with a reason if you want."}
        out = {"not_applicable": True}
        if value.get("reason") is not None:
            out["reason"] = _safe_text(value["reason"])[:2000]
        return out
    if isinstance(value, Mapping):
        score, passed = _plain(value.get("score")), _plain(value.get("passed"))
        if isinstance(score, bool):
            out: dict[str, Any] = {"score": 1.0 if score else 0.0, "passed": score}
        elif _valid_score(score):
            out = {"score": float(score)}
        else:
            return _bad_return(value)
        if isinstance(passed, bool):
            out["passed"] = passed
        if value.get("reason") is not None:
            out["reason"] = _safe_text(value["reason"])[:2000]
        return out
    return _bad_return(value)


def resolve_plan(client: Client, dataset: str, *, agent: str | None, compare_to: str | None,
                 version: int | None, repeats: int | None, scorers: Sequence[str],
                 agent_hint: str | None = None, has_local_scorers: bool = False) -> dict[str, Any]:
    """Everything a run needs from Humax OS before it starts: dataset, version, rows' scorers, agent and the base.

    ``agent_hint`` (the project from ``init``) picks the agent only when it matches one. A named ``agent`` must exist.
    With ``compare_to``, the dataset version, the repeats and, when none are
    named, the scorers come from the base experiment, so the two can pair.
    """
    if version is not None:
        _require_int("dataset_version", version, minimum=1, fix=_VERSION_FIX)
    if repeats is not None:
        _require_int("repeats", repeats, minimum=1, fix=_REPEATS_FIX)
    ds = client.dataset(dataset)
    agent_row = client.agent(agent) if agent else None
    if agent_row is None and agent_hint:
        agent_row = next((a for a in client.agents() if agent_hint in (a["name"], a.get("service_name"))), None)
    base = (client.find_experiment(compare_to, dataset_id=ds["id"], agent_id=agent_row["id"] if agent_row else None)
            if compare_to else None)
    if base is not None and agent_row is None and base.get("agent_id"):
        agent_row = next((a for a in client.agents() if a["id"] == base["agent_id"]), None)
    number = version if version is not None else (base["dataset_version"] if base else ds["current_version"])
    if scorers:
        chosen = [client.scorer(s) for s in scorers]
    elif base is not None:
        chosen = [{"id": s["id"], "name": s["name"], "kind": s.get("kind")} for s in base["scorers"]]
    elif has_local_scorers:
        chosen = []
    else:
        raise HumaxError("No scorer was named.", "Name at least one scorer, or compare to an experiment to reuse its scorers.")
    return {"dataset": ds, "version": number, "base": base, "agent": agent_row, "scorers": chosen,
            "repeats": repeats if repeats is not None else (base["repeats"] if base else 1)}


@dataclass
class _RunState:
    """Mutable state scoped to one ``Eval.run()``, ``rejudge()``, or ``judge_written()`` call."""
    left_out: dict[str, int] = field(default_factory=dict)
    local: list[tuple[str, Callable[..., Any]]] = field(default_factory=list)
    local_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    observe_spans: bool = False
    span_observations: list[_RowFingerprintObservation] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class _EvalRun:
    """Local scoring and result reporting shared by task runs and stored-answer replays."""

    def __init__(self, local_scorers: Mapping[str, Callable[..., Any]] | None, *,
                 out: TextIO | None, model: str | None = None, fail_on: str | None = None,
                 allow_errors: int = 0, fingerprint: Mapping[str, Any] | None = None) -> None:
        _require_int("allow_errors", allow_errors, minimum=0, fix=_ALLOW_ERRORS_FIX)
        self.out = out or sys.stdout
        self._out_lock = threading.Lock()
        self.model, self.fail_on, self.allow_errors = model, fail_on, allow_errors
        self.fingerprint = fingerprint
        self.local_scorers = dict(local_scorers or {})
        for name, fn in self.local_scorers.items():
            if not callable(fn):
                raise HumaxError(f"The local scorer {_safe_text(name)} is not a function.",
                                 "Map each scorer name to a function that takes the output and returns a score.")

    def _say(self, text: str) -> None:
        with self._out_lock:
            print(text, file=self.out, flush=True)

    def _read_field(self, state: _RunState, getter: Callable[[], Any], label: str,
                    *, rethrow: bool = False) -> tuple[bool, Any]:
        try:
            return True, getter()
        except Exception:
            if rethrow:
                raise
            self._leave_out(label, state)
            return False, None

    def _stop_reason(self, value: Any, state: _RunState) -> dict[str, Any]:
        """An answer's finish/stop reason as the upload sends it, or left out and said."""
        if not isinstance(value, str):
            self._leave_out(f"non-string stop_reason ({_type_name(value, 'object')})", state)
            return {}
        try:
            raw_cleaned = value.strip()
        except Exception:
            self._leave_out("an unreadable stop_reason", state)
            return {}
        if not isinstance(raw_cleaned, str):
            self._leave_out("an unreadable stop_reason", state)
            return {}
        cleaned = _exact_str(raw_cleaned)
        if not cleaned:
            self._leave_out("blank stop_reason", state)
            return {}
        if len(cleaned) > MAX_STOP_REASON_CHARS:
            self._leave_out(f"stop_reason longer than {MAX_STOP_REASON_CHARS} characters", state)
            return {}
        return {"stop_reason": cleaned}

    def _leave_out(self, what: str, state: _RunState) -> None:
        with state.lock:
            state.left_out[what] = state.left_out.get(what, 0) + 1

    def _usage(self, out: TaskOutput, state: _RunState, judge: bool = False) -> dict[str, Any]:
        """The model, tokens and cost of one row (or of a local judge's call, ``judge``) as the upload sends them.

        A bad value is left out and said once.
        """
        fields: dict[str, Any] = {}
        ok_model, model = self._read_field(state, lambda: out.model, "an unreadable model", rethrow=judge)
        if ok_model and model is not None:
            if not _valid_model(model):
                self._leave_out(f"the model {_safe_text(model)[:80]!r}, which is not a model ID", state)
            elif not judge and self.model is not None and model != self.model:
                self._leave_out(f"the model {_safe_text(model)}, which is not the model of this run ({_safe_text(self.model)})", state)
            else:
                fields["model"] = model
        ok_usage, usage = self._read_field(state, lambda: out.usage, "unreadable token usage", rethrow=judge)
        if ok_usage and usage is not None:
            def _on_token_error(name: str) -> None:
                self._leave_out(f"an unreadable token count ({name})", state)

            on_error = None if judge else _on_token_error
            for key, names in USAGE_KEYS:
                raw = _usage_value(usage, names, on_error=on_error)
                if raw is None:
                    continue
                count = _tokens(raw)
                if count is None:
                    self._leave_out(f"a token count that is not a whole number from 0 up ({_safe_text(raw)[:40]})", state)
                else:
                    fields[key] = count
        if not judge:
            ok_hash, prompt_sha = self._read_field(state, lambda: out.prompt_sha256, "an unreadable prompt hash")
            if ok_hash and prompt_sha is not None:
                lowered: str | None = None
                if isinstance(prompt_sha, str):
                    ok_lower, raw_lower = self._read_field(state, lambda: prompt_sha.lower(), "an unreadable prompt hash")
                    if not ok_lower or not isinstance(raw_lower, str):
                        if ok_lower:
                            self._leave_out("an unreadable prompt hash", state)
                        prompt_sha = None
                    else:
                        lowered = _exact_str(raw_lower)
                if prompt_sha is not None:
                    if lowered is not None and PROMPT_HASH.fullmatch(lowered):
                        fields["prompt_sha256"] = lowered
                    else:
                        self._leave_out(f"a prompt hash that is not 64 lowercase hex characters ({_safe_text(prompt_sha)[:20]})", state)
        ok_cost, cost_usd = self._read_field(state, lambda: out.cost_usd, "an unreadable cost", rethrow=judge)
        if ok_cost and cost_usd is not None:
            cost = _cost_text(cost_usd)
            if cost is None:
                self._leave_out(f"a cost that is not an amount in US dollars from 0 up ({_safe_text(cost_usd)[:40]})", state)
            else:
                fields["cost_usd"] = cost
        return fields

    def _score(self, fn: Callable[..., Any], values: dict[str, Any], state: _RunState) -> dict[str, Any]:
        try:
            value = _call(lambda v: fn(**_scorer_kwargs(fn, v)), values)
        except NotApplicable as exc:
            reason = _safe_text(exc)
            out = {"not_applicable": True, **({"reason": reason[:2000]} if reason else {})}
            try:
                out.update(self._usage(TaskOutput(None, model=exc.model, usage=exc.usage, cost_usd=exc.cost_usd),
                                       state, judge=True))
            except Exception as bad:
                # Usage that cannot be read is an error on this row, never a failed run.
                return {"error": f"Could not read the judge usage of NotApplicable: {_error_text(bad)}"[:MAX_ERROR_CHARS]}
            return out
        except Exception as exc:
            return {"error": _error_text(exc)}
        try:
            out = _report(value)
            # The judge's cost goes with an error too: the call was paid for.
            if isinstance(value, Mapping):
                out.update(self._usage(TaskOutput(None, model=value.get("model"), usage=value.get("usage"),
                                                  cost_usd=value.get("cost_usd")), state, judge=True))
        except Exception as exc:
            # A return value that cannot be read is an error on this row, never a failed run.
            return {"error": f"Could not read what the scorer returned: {_error_text(exc)}"[:MAX_ERROR_CHARS]}
        return out

    def _resolve_local(self, client: Client, chosen: list[dict[str, Any]], state: _RunState) -> list[str]:
        """The scorer IDs of the upload: the chosen ones, then the local ones. Checked before any task runs."""
        state.local = []
        state.local_meta = {}
        saved = client.scorers() if self.local_scorers else []
        for name, fn in self.local_scorers.items():
            sc = _pick(saved, name, "scorer", "Open Scorers in Humax OS to see the names.")
            if sc.get("kind") != REPORTED:
                raise HumaxError(f"The scorer {sc['name']} is not of the kind Reported by your code, so Humax OS "
                                 "scores it itself.",
                                 "Create a scorer of the kind Reported by your code in Humax OS with this name, "
                                 "or pass this one in scorers.")
            state.local.append((sc["id"], fn))
            state.local_meta[sc["id"]] = {"name": sc["name"], "decides_by": sc.get("decides_by")}
        local_ids = {sid for sid, _ in state.local}
        missing = [s["name"] for s in chosen if s.get("kind") == REPORTED and s["id"] not in local_ids]
        if missing:
            raise HumaxError(f"The scorer {', '.join(missing)} takes the score your own code reports, and no "
                             "function was given for it.",
                             "Pass the function in local_scorers under that name, or leave the scorer out.")
        ids = [s["id"] for s in chosen]
        return ids + [sid for sid, _ in state.local if sid not in ids]

    def _fingerprint(self, state: _RunState) -> dict[str, Any] | None:
        """The fingerprint to send: the one given, with the version of each local scorer's code. None when empty."""
        checks: dict[str, str] = {}
        for (sid, fn), name in zip(state.local, self.local_scorers):
            version = fingerprints.check_version(fn)
            if version is None:
                self._say(f"Left out the version of the check {name}: its code cannot be read. Set humax_version on "
                          "the function to name its version. Until then a prompt fix cannot tell whether it changed.")
            else:
                checks[sid] = version
        fp = {**(self.fingerprint or {"version": fingerprints.VERSION}), **({"checks": checks} if checks else {})}
        return fp if set(fp) - {"version"} else None

    def _finish(self, client: Client, exp: dict[str, Any], base: dict[str, Any] | None, errors: list[str],
                *, started: Mapping[str, Any] | None = None) -> EvalResult:
        if _is_judge_labels_run(started, exp):
            if exp["status"] != "completed":
                why = exp.get("stop_reason") or "No reason was given."
                raise HumaxError(f"The experiment ended as {exp['status']}. {why}")
            clean_exp = _sanitize_hidden_experiment(exp, started)
            run_id = clean_exp.get("id") or (started.get("id") if isinstance(started, Mapping) else None)
            self._say(f"Uploaded judge-labels run {run_id} for labelling (pass rate hidden under D-035).")
            if self.fail_on is not None:
                raise HumaxError(
                    "This run was uploaded for labelling (pass rate hidden under D-035), "
                    "so it cannot be judged against a baseline or bar."
                )
            return EvalResult(
                experiment=clean_exp,
                compare=None,
                compare_error=None,
                link=None,
                exit_code=report.OK,
                reason=None,
                errors=errors,
                purpose=clean_exp.get("purpose"),
                pass_rate_hidden=True,
            )
        for line in report.summary_lines(exp):
            self._say(line)
        cmp = cmp_error = None
        if base is not None and exp["status"] == "completed":
            try:
                cmp = client.compare(base["id"], exp["id"])
                for line in report.compare_lines(cmp):
                    self._say(line)
            except HumaxError as err:
                cmp_error = _safe_text(err)
                self._say(f"The comparison could not be made. {cmp_error}")
        url = report.link(client.config, exp, base["id"] if base else None)
        if url:
            self._say(f"Open the {'comparison' if base else 'experiment'}: {url}")
        else:
            self._say(f"Experiment ID: {exp['id']}. It has no agent, so the app shows it only by its ID.")
        code, reason = report.outcome(exp, cmp, cmp_error, compare_wanted=base is not None, fail_on=self.fail_on,
                                      allow_errors=self.allow_errors)
        purpose = exp.get("purpose") or (started.get("purpose") if isinstance(started, Mapping) else None)
        result = EvalResult(experiment=exp, compare=cmp, compare_error=cmp_error, link=url, exit_code=code,
                            reason=reason, errors=errors, purpose=purpose, pass_rate_hidden=False)
        if code == report.REGRESSION:
            raise RegressionError(reason or "Regression.")
        if code != report.OK:
            raise HumaxError(reason or "The run could not be judged.")
        return result

    def _report_left_out(self, state: _RunState) -> None:
        with state.lock:
            items = sorted(state.left_out.items())
        for what, n in items:
            self._say(f"Left out {what} on {n} row{'s' if n != 1 else ''}. Humax OS shows it as unknown.")


class Eval(_EvalRun):
    """Run ``task`` on every row of ``dataset``, score it in Humax OS and upload the experiment.

        result = Eval(dataset="weather", task=lambda row: agent(row["prompt"]),
                      scorers=["States the true value"], compare_to="current").run()

    ``task`` gets the row's input as saved in Humax OS and returns the output. A
    task that raises is stored as an error for that row. It is never a zero.
    ``budget_usd`` caps what judge scorers may cost. Without it Humax OS uses its default.

    ``model`` names the model under test, such as ``vertex_ai/gemini-3.8-flash``.
    A task that returns ``TaskOutput`` also sends the model, tokens and cost of
    each row, so Humax OS shows the cost per row and in total.

    ``local_scorers`` maps the name of a saved scorer of the kind "Reported by
    your code" to a function of yours. It gets ``input``, ``output``,
    ``expected`` and ``metadata`` by keyword (only the ones it names, unless it
    takes ``**kwargs``) and returns a score from 0 to 1, a bool (pass or fail)
    or ``{"score": ..., "passed": ..., "reason": ...}``. It runs on rows where the
    task gave an output. A function that raises or returns anything else is
    stored as a scorer error for that row, never a zero.

        Eval(dataset="programs", task=generate, scorers=["Valid JSON"],
             local_scorers={"Intensity band": lambda output, expected: in_band(output, expected)}).run()

    ``system_prompt`` is the system prompt your task sends, the same text on every row. Humax OS keeps it for a
    prompt fix and shows it to no route. ``fingerprint`` is what ``humax_sdk.fingerprint`` makes from
    the prompt, the output schema and the model settings. With local scorers, ``Eval`` adds the
    version of each one's code to it. A judge prompt kept outside the scorer function is not part of that code:
    set ``fn.humax_version`` on such a function and change it whenever the judge prompt changes.
    """

    def __init__(self, dataset: str, task: Callable[[Any], Any], scorers: Sequence[str] = (), *,
                 name: str | None = None, agent: str | None = None, dataset_version: int | None = None,
                 compare_to: str | None = None, repeats: int | None = None, concurrency: int = 4,
                 fail_on: str | None = None, allow_errors: int = 0, budget_usd: str | None = None,
                 local_scorers: Mapping[str, Callable[..., Any]] | None = None, model: str | None = None,
                 system_prompt: str | None = None, fingerprint: Mapping[str, Any] | None = None,
                 client: Client | None = None, out: TextIO | None = None, poll_s: float = 3.0,
                 row_scope: str = "all", final_check_grant: str | None = None,
                 commit: str | None = None) -> None:
        if commit is not None and (not isinstance(commit, str) or not COMMIT_SHA.fullmatch(commit)):
            raise HumaxError("commit must be a full 40 or 64 character hexadecimal Git commit SHA.",
                             "Pass the full commit SHA, or leave commit unset.")
        self.commit = commit
        if row_scope not in ROW_SCOPES:
            raise HumaxError(f"row_scope {_safe_text(row_scope)[:40]!r} is not one of {', '.join(ROW_SCOPES)}.",
                             "Use \"held_out\" for the Final check rows, \"development\" for the Practice rows, or leave it out.")
        self.row_scope = row_scope
        self._final_check_grant = resolve_final_check_grant(final_check_grant, allow_env=False)
        if fail_on not in (None, "regression"):
            raise HumaxError("fail_on must be regression or empty.", "Use fail_on=\"regression\".")
        if fail_on and not compare_to:
            raise HumaxError("fail_on needs compare_to.", "Name the experiment to compare with, or use compare_to=\"current\".")
        if dataset_version is not None:
            _require_int("dataset_version", dataset_version, minimum=1, fix=_VERSION_FIX)
        if repeats is not None:
            _require_int("repeats", repeats, minimum=1, fix=_REPEATS_FIX)
        self.dataset, self.task, self.scorers = dataset, task, list(scorers)
        self.name, self.agent, self.dataset_version, self.compare_to = name, agent, dataset_version, compare_to
        self.repeats, self.concurrency = repeats, _require_concurrency(concurrency)
        self.budget_usd, self.client, self.poll_s = budget_usd, client, poll_s
        if model is not None and not _valid_model(model):
            raise HumaxError(f"The model {_safe_text(model)[:80]!r} is not a model ID.",
                             "Pass the model ID your task calls, such as vertex_ai/gemini-3.8-flash, or leave it out.")
        if system_prompt is not None:
            fingerprints.check_prompt(system_prompt)  # the server's rules, before any task runs
        self.system_prompt = system_prompt
        super().__init__(local_scorers, out=out, model=model, fail_on=fail_on, allow_errors=allow_errors,
                         fingerprint=fingerprints.check(fingerprint) if fingerprint is not None else None)
        if (self.fingerprint is not None and system_prompt is not None and "prompt" in self.fingerprint
                and self.fingerprint["prompt"] != fingerprints.sha256_text(system_prompt)):
            raise HumaxError("The prompt part of the fingerprint is not the hash of system_prompt.",
                             "Make the fingerprint from the same prompt text you pass as system_prompt.")

    @staticmethod
    def rejudge(experiment_id: str, *, local_scorers: Mapping[str, Callable[..., Any]],
                client: Client | None = None, out: TextIO | None = None, poll_s: float = 3.0,
                final_check_grant: str | None = None) -> EvalResult:
        """Score the source run's stored answers with local reported checks. Never calls a task."""
        grant = resolve_final_check_grant(final_check_grant, allow_env=False)
        if not local_scorers:
            raise HumaxError("Re-judging needs at least one function in local_scorers.")
        exp_segment = _encode_segment(experiment_id, "experiment_id")
        client = client or Client()
        run = _EvalRun(local_scorers, out=out)
        state = _RunState()
        ids = run._resolve_local(client, [], state)
        req_headers = {FINAL_CHECK_GRANT_HEADER: grant} if grant is not None else None
        source = (client.get(f"/v1/experiments/{exp_segment}", rejudge="true", headers=req_headers)
                  if req_headers is not None
                  else client.get(f"/v1/experiments/{exp_segment}", rejudge="true"))
        plan = source.get("rejudge")
        if plan is None:
            raise HumaxError("This Humax OS server does not support re-judging stored answers.",
                             "Update the server before using Eval.rejudge.")
        # Read metadata through the dataset's own access check, on the source version.
        if grant is not None:
            source_scope = (source.get("progress") or {}).get("row_scope")
            row_split = "held_out" if source_scope in (None, "held_out") else source_scope
            source_rows = client.rows(source["dataset_id"], source["dataset_version"],
                                      split=row_split, final_check_grant=grant)
        else:
            source_rows = client.rows(source["dataset_id"], source["dataset_version"])
        metadata = {r["id"]: r.get("metadata") or {} for r in source_rows}
        if any(row["row_id"] not in metadata for row in plan["rows"]):
            raise HumaxError("A source question is missing from the frozen dataset version.")
        scores = {}
        for row in plan["rows"]:
            values = {"input": row["input"], "output": row["output"], "expected": row.get("expected"),
                      "metadata": metadata[row["row_id"]]}
            scores[row["row_id"]] = {sid: run._score(fn, copy.deepcopy(values), state) for sid, fn in state.local}
        run._report_left_out(state)
        body = {"scorer_ids": ids, "snapshot": plan["snapshot"], "scores": scores}
        if fp := run._fingerprint(state):
            body["fingerprint"] = fp
        query = urlencode({"rejudge_of": source["id"]})
        started = (client.post(f"/v1/experiments/upload?{query}", body, headers=req_headers)
                   if req_headers is not None
                   else client.post(f"/v1/experiments/upload?{query}", body))
        return run._finish(client, client.wait(started["id"], poll_s=poll_s), None, [], started=started)

    @staticmethod
    def judge_written(task_id: str, *, local_scorers: Mapping[str, Callable[..., Any]],
                      client: Client | None = None, out: TextIO | None = None) -> dict[str, int]:
        """Judge the task's answers written to fail with local reported checks, and send the verdicts. Never calls a
        task: runs leave written answers out, so this is how a check your code reports judges them.
        Returns how many verdicts each check sent. An error or not_applicable is left out and said."""
        if not local_scorers:
            raise HumaxError("Judging written answers needs at least one function in local_scorers.")
        task_segment = _encode_segment(task_id, "task_id")
        client = client or Client()
        run = _EvalRun(local_scorers, out=out)
        state = _RunState()
        run._resolve_local(client, [], state)
        versions = (run._fingerprint(state) or {}).get("checks", {})
        sent: dict[str, int] = {}
        for (sid, fn), name in zip(state.local, local_scorers):
            listed = client.get(f"/v1/agent-tasks/{task_segment}/written-answers", scorer_id=sid)["answers"]
            verdicts, left_out = [], 0
            for answer in listed:
                output = answer["output"] if answer.get("output") is not None else answer.get("output_text")
                got = run._score(fn, {"input": answer.get("input"), "output": output,
                                      "expected": answer.get("expected"), "metadata": answer.get("metadata") or {}},
                                 state)
                if got.get("error") or got.get("not_applicable") or (got.get("score") is None and got.get("passed") is None):
                    left_out += 1
                    continue
                verdicts.append({"item_id": answer["item_id"],
                                 **{k: got[k] for k in ("score", "passed", "reason") if got.get(k) is not None}})
            for start in range(0, len(verdicts), 500):
                client.post(f"/v1/agent-tasks/{task_segment}/written-answers/verdicts",
                            {"scorer_id": sid, "verdicts": verdicts[start:start + 500],
                             "check_version": versions.get(sid)})
            sent[name] = len(verdicts)
            if not listed:
                run._say(f"{name}: no answers written to fail are waiting in the task's queues for this check.")
            else:
                run._say(f"{name}: judged {len(verdicts)} of {len(listed)} answers written to fail."
                         + (f" Left out {left_out}: the check gave an error or said it does not apply." if left_out else ""))
        return sent

    def _run_task(self, row: dict[str, Any], attempt: int, state: _RunState) -> dict[str, Any]:
        started = time.perf_counter()
        result: dict[str, Any] = {"row_id": row["id"], "attempt": attempt}
        try:
            with span("aq.eval.task", **{"aq.eval.row_id": row["id"], "aq.eval.attempt": attempt}) as task_span:
                ctx = task_span.get_span_context()
                tracking = state.observe_spans and ctx.is_valid
                obs = _fp_observer.track(ctx.trace_id, ctx.span_id) if tracking else None
                try:
                    value = _call(self.task, _clone_value(row["input"]))
                finally:
                    if tracking:
                        _fp_observer.untrack(ctx.trace_id)
                if obs is not None:
                    with state.lock:
                        state.span_observations.append(obs)
            if isinstance(value, TaskOutput):
                result.update(self._usage(value, state))
                ok_meta, meta = self._read_field(state, lambda: value.metadata, "unreadable metadata")
                if ok_meta and meta is not None:
                    result.update(self._metadata(meta, state))
                ok_stop, stop = self._read_field(state, lambda: value.stop_reason, "an unreadable stop_reason")
                if ok_stop and stop is not None:
                    result.update(self._stop_reason(stop, state))
                value = value.output
            result["output"] = _jsonable(value)
        except Exception as exc:
            result.update(status="error", error=_error_text(exc))
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        if state.local and result.get("status") != "error":
            base_values = {"input": row["input"], "output": result["output"], "metadata": row.get("metadata") or {}}
            scores: dict[str, Any] = {}
            is_held_out = self.row_scope == "held_out" or row.get("split") == "held_out"
            for sid, fn in state.local:
                # On Final check rows, pass expected only to human-declared rule scorers (D-040).
                hide_expected = (is_held_out
                                 and state.local_meta.get(sid, {}).get("decides_by") != "rule")
                raw_values = {**base_values, "expected": None if hide_expected else row.get("expected")}
                try:
                    values = {k: _clone_value(v) for k, v in raw_values.items()}
                except Exception as exc:
                    scores[sid] = {"error": f"Could not copy scorer inputs: {_error_text(exc)}"[:MAX_ERROR_CHARS]}
                    continue
                scores[sid] = self._score(fn, values, state)
            result["scores"] = scores
        return result

    def _metadata(self, value: Any, state: _RunState) -> dict[str, Any]:
        """An answer's metadata as the upload sends it: a JSON object the server takes, or left out and said."""
        if not isinstance(value, Mapping):
            self._leave_out(f"metadata that is a {_type_name(value, 'object')}, not a dict", state)
            return {}
        try:
            # A value JSON cannot hold, such as a datetime, is sent as its text, as outputs are; NaN is still left out.
            text = json.dumps(dict(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_safe_text)
        except Exception as exc:
            self._leave_out(f"metadata that is not JSON ({_type_name(exc, 'Error')})", state)
            return {}
        if len(text) > MAX_METADATA_CHARS:
            self._leave_out(f"metadata longer than {MAX_METADATA_CHARS:,} characters as JSON", state)
            return {}
        return {"metadata": json.loads(text)}

    def run(self) -> EvalResult:
        _require_int("allow_errors", self.allow_errors, minimum=0, fix=_ALLOW_ERRORS_FIX)
        concurrency = _require_concurrency(self.concurrency)
        if self.dataset_version is not None:
            _require_int("dataset_version", self.dataset_version, minimum=1, fix=_VERSION_FIX)
        if self.repeats is not None:
            _require_int("repeats", self.repeats, minimum=1, fix=_REPEATS_FIX)
        client = self.client or Client()
        grant = resolve_final_check_grant(self._final_check_grant, allow_env=self.row_scope == "held_out")
        plan = resolve_plan(client, self.dataset, agent=self.agent, compare_to=self.compare_to,
                            version=self.dataset_version, repeats=self.repeats, scorers=self.scorers,
                            agent_hint=client.config.project, has_local_scorers=bool(self.local_scorers))
        ds, base, agent = plan["dataset"], plan["base"], plan["agent"]
        state = _RunState()
        scorer_ids = self._resolve_local(client, plan["scorers"], state)
        fp = self._fingerprint(state)
        row_kwargs = {"final_check_grant": grant} if grant is not None else {}
        rows = scope_rows(client.rows(ds["id"], plan["version"], split=self.row_scope, **row_kwargs), self.row_scope)
        if not rows and self.row_scope == "held_out":
            raise HumaxError(f"Version {plan['version']} of {ds['name']} has no Final check rows.",
                             "Mark Final check rows on the test set in Humax OS, then run its new version.")
        if not rows:
            raise HumaxError(f"Version {plan['version']} of {ds['name']} has no rows.", "Add rows to the dataset in Humax OS.")
        held_out_rows = rows if self.row_scope == "held_out" else [r for r in rows if r.get("split") == "held_out"]
        if held_out_rows and state.local:
            need_expected = [
                state.local_meta[sid]["name"] for sid, fn in state.local
                if state.local_meta.get(sid, {}).get("decides_by") == "rule" and _scorer_takes_expected(fn)
            ]
            if need_expected and all(r.get("expected") is None for r in held_out_rows):
                names = ", ".join(need_expected)
                raise HumaxError(
                    f"Final check rows returned no confirmed expected answers for rule check(s): {names}. "
                    "Stopped before running the task to avoid silently scoring 0%.",
                    "Confirm that the Final check grant includes expected answers (bar has an active reported "
                    "check with decides_by='rule') and that Final check rows have confirmed expected answers, "
                    "then mint a fresh Final check grant in Humax OS.",
                )
        work = [(row, attempt) for attempt in range(plan["repeats"]) for row in rows]
        self._say(f"Running {getattr(self.task, '__name__', 'the task')} on {len(rows)} rows of {ds['name']} "
                  f"(version {plan['version']}), {plan['repeats']} attempt{'s' if plan['repeats'] != 1 else ''} each.")
        state.observe_spans = bool(fp and any(p in fp for p in fingerprints.PARTS) and _fp_observer.ensure_attached())
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(lambda w: self._run_task(*w, state), work))
        if state.observe_spans and fp is not None:
            warning = _fingerprint_span_warning(fp, state.span_observations)
            if warning is not None:
                self._say(warning)
        failed = [r for r in results if r.get("status") == "error"]
        self._report_left_out(state)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        body = {"name": self.name or f"SDK run on {ds['name']} {stamp}", "dataset_id": ds["id"],
                "dataset_version": plan["version"], "agent_id": agent["id"] if agent else None,
                "scorer_ids": scorer_ids, "repeats": plan["repeats"], "results": results,
                "task_label": getattr(self.task, "__name__", None), "sdk_version": __version__,
                "budget_usd": self.budget_usd, "row_scope": self.row_scope}
        if self.model is not None:
            body["model"] = self.model
        if self.system_prompt is not None:
            body["system_prompt"] = self.system_prompt
        if fp is not None:
            body["fingerprint"] = fp
        if self.commit is not None:
            body["commit_sha"] = self.commit
        upload_kwargs = {"final_check_grant": grant} if grant is not None else {}
        started = client.upload(body, **upload_kwargs)
        if (self.system_prompt is not None or fp is not None) and not (started.get("target") or {}).get("fingerprint"):
            # Older Humax OS servers ignore both fields.
            self._say("Humax OS did not store the system prompt or the fingerprint you sent. Update Humax OS to a "
                      "version that takes them.")
        if not _is_judge_labels_run(started):
            self._say(f"Uploaded {len(results)} results ({len(failed)} task errors). Humax OS is scoring them.")
        exp = client.wait(started["id"], poll_s=self.poll_s)
        return self._finish(client, exp, base, [r["error"] for r in failed], started=started)
