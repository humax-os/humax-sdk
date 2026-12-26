"""Words and exit codes for a finished run. The CLI and ``Eval`` share them.

Exit codes of ``humax eval run``:

- 0: the run is fine. With ``--fail-on regression`` it is not a regression.
- 1: the named task is below its bar, or the requested comparison gate found a regression,
  overall or, with ``--fail-on-slice``, in a slice it could test.
- 2: the command or the connection is wrong. Nothing was judged.
- 3: the run cannot be judged. It did not finish, it had task errors, or no
  rows could be compared. A run that cannot be judged never passes.
"""
from __future__ import annotations

import html
import math
import re
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from uuid import UUID
from typing import Any
from urllib.parse import quote, urlsplit

from .config import Config
from .errors import HumaxError, safe_error_text as _safe_str

OK, REGRESSION, USAGE, UNJUDGED = 0, 1, 2, 3
DEVELOPMENT_UNKNOWN = "Development check unknown: frozen must-pass evidence could not be verified."
VERDICT_WORDS = {"improvement": "Improvement", "regression": "Regression", "no_clear_difference": "No clear difference"}
DECISION_WORDS = {"adopt_candidate": "Adopt candidate", "keep_current": "Keep current"}
PR_REPLAY_VERDICTS = ("improvement", "regression", "no_clear_difference", "inconclusive_diverged", "error")
PR_REPLAY_FAIL_ON = ("regression", "inconclusive", "never")
_XML_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]|\x1b")
_MD_ESCAPE = re.compile(r"([\\`*_{}\[\]<>#|~])")
_NEWLINE_RE = re.compile(r"\r\n|[\r\n]")
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_PUBLIC_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\b(?:humax|aq)_live_\S+"),
    re.compile(r"\beyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]*"),
    re.compile(r"\b(?:Bearer|Basic)\s+\S{8,}", re.IGNORECASE),
    re.compile(r"-----BEGIN\s+(?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    re.compile(
        r"\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|client[_-]?secret|auth[_-]?token|bearer[_-]?token|"
        r"refresh[_-]?token|session[_-]?token|id[_-]?token|password|passwd|secret|private[_-]?key)"
        r"\s*[:=]\s*['\"]?[^\s'\"]{4,}['\"]?",
        re.IGNORECASE,
    ),
)


def _scrub_public_secrets(text: str) -> str:
    """Scrub credential/token patterns before rendering into public PR comments, Check Runs, or JUnit XML."""
    out = text
    for pat in _PUBLIC_SECRET_PATTERNS:
        out = pat.sub("[redacted]", out)
    return out


def _text(v: Any, fallback: str = "unknown") -> str:
    return fallback if v is None else _safe_str(v)

def _as_dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}

def _as_list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else []

def _word(table: dict[str, str], key: Any) -> str | None:
    return table.get(key) if isinstance(key, str) else None

def _count(v: Any, fallback: str = "unknown") -> str:
    return fallback if (n := _finite(v)) is None else str(n)

def _scale_pct(v: Any) -> float | int | None:
    try:
        return None if (n := _finite(v)) is None else _finite(n * 100)
    except OverflowError:
        return None

def _fmt_pct(v: Any, digits: int) -> str | None:
    return None if (s := _scale_pct(v)) is None else f"{s:.{digits}f}%"

def _scorer_names(scorers: Any) -> dict[str, Any]:
    return {x["scorer_id"]: x.get("name") for x in _as_list(scorers) if isinstance(x, dict) and isinstance(x.get("scorer_id"), str)}

def _driven_by_names(names: dict[str, Any], driven_by: Any) -> str:
    return ", ".join(_safe_str((names.get(i) or i) if isinstance(i, str) else i) for i in _as_list(driven_by)) or "a scorer"


def link(config: Config, candidate: dict[str, Any], base_id: str | None) -> str | None:
    """The comparison page in the Humax OS app, or the experiment page when there is no base."""
    raw_ui = getattr(config, "ui_url", None)
    if not isinstance(raw_ui, str) or not isinstance(candidate, dict):
        return None
    ui_url = str.__str__(raw_ui)
    if "?" in ui_url or "#" in ui_url or any(c.isspace() or ord(c) < 32 or ord(c) == 0x7f or c == "\\" for c in ui_url):
        return None
    try:
        ui_url.encode("utf-8")
        ui = urlsplit(ui_url)
        ui.port
        if ui.scheme not in ("http", "https") or not ui.hostname or ui.username is not None or ui.password is not None:
            return None
    except (ValueError, UnicodeEncodeError):
        return None
    agent, cand_id = candidate.get("agent_id"), candidate.get("id")
    if not isinstance(agent, str) or not isinstance(cand_id, str) or (base_id is not None and not isinstance(base_id, str)):
        return None
    agent, cand_id, base_s = str.__str__(agent), str.__str__(cand_id), "" if base_id is None else str.__str__(base_id)
    if not agent or not cand_id:
        return None
    try:
        a, c = quote(agent, safe=""), quote(cand_id, safe="")
        return f"{ui_url}/#/agents/{a}/compare?base={quote(base_s, safe='')}&candidate={c}" if base_s else f"{ui_url}/#/agents/{a}/experiments/{c}"
    except (TypeError, UnicodeEncodeError, ValueError):
        return None


def _rows(n: Any) -> str:
    return "unknown rows" if (v := _finite(n)) is None else (f"{v} row" if v == 1 else f"{v} rows")


def _num(value: Any) -> str:
    return "unknown" if (n := _finite(value)) is None else f"{n:.2f}"


def _signed(value: Any) -> str:
    return "unknown" if (n := _finite(value)) is None else f"{n:+.2f}"


def _exact(value: float | int | None) -> str:
    """A limit or a whole-millisecond time exactly as it is. Rounding it would move it against its bar."""
    return "unknown" if (n := _finite(value)) is None else format(Decimal(repr(n)), "f")


def _cost(value: float | int | None, *, up: bool = True) -> str:
    """Dollars at six decimals. An upper bound and a measured cost round up, a known lower bound down."""
    if (n := _finite(value)) is None:
        return "unknown"
    try:
        return format(Decimal(repr(n)).quantize(Decimal("0.000001"), rounding=ROUND_CEILING if up else ROUND_FLOOR), "f")
    except InvalidOperation:
        return "unknown"


def _lower(value: float | int, limit: float | int | None) -> str:
    """A known lower bound, rounded down. One that is over its limit still prints over it."""
    shown = _cost(value, up=False)
    if shown == "unknown" or limit is None or not value > limit or Decimal(shown) > Decimal(repr(limit)):
        return shown
    return format(Decimal(repr(value)), "f")


def _ceiling_timing(evidence: dict[str, Any]) -> str:
    """When the ceiling was set against stored costs. It claims only what the server counted."""
    requests = evidence.get("cost_requests_before_ceiling")
    if type(evidence.get("cost_runs_before_ceiling")) is not int:
        return ""
    # A bound means no saved test had shown a cost. A ceiling set after one is unknown and has no bound.
    if requests is True:
        return "; set after cost was already stored for this agent in its requests"
    if requests is False:
        return ("; no saved test and no stored request of this agent had shown a cost when it was set "
                "(Playground tries and removed tests or requests were not counted)")
    return ("; no saved test of this agent had shown a cost when it was set "
            "(Playground tries, live requests and removed tests were not counted)")


def _resource_observation(t: dict[str, Any]) -> tuple[str, list[str]]:
    """A latency or cost row, and what a cost bound rests on. A number never reads better than it is."""
    cost = t.get("metric") != "latency_p95_ms"
    evidence = t.get("resource_bound") if isinstance(t.get("resource_bound"), dict) else {}
    lower = cost and (t.get("cost_is_lower_bound") is True or t.get("cost_status") in ("partial", "unknown"))
    observed = _finite(t.get("observed"))
    limit = _finite(t.get("value"))
    shown = ((_lower(observed, limit) if lower and observed is not None else _cost(observed)) if cost else _exact(observed))
    shown += " known lower bound" if lower and observed is not None else " observed"
    bound = _finite(t.get("bound")) if evidence.get("eligible") is True else None
    if bound is not None:
        shown += f", upper bound {_cost(bound) if cost else _exact(bound)}"
    notes = []
    ceiling = evidence.get("cost_ceiling_usd")
    if cost and bound is not None and isinstance(ceiling, str):
        notes.append(f"holds only if no question can cost more than {ceiling}; a declared ceiling, not checked by Humax OS"
                     + _ceiling_timing(evidence)
                     + ("; cost is the model usage the agent itself reported, with cache tokens not priced"
                        if "model_tokens" in _as_list(evidence.get("cost_scopes")) else ""))
    return f"{shown}; bar: ≤ {_exact(limit)}", notes


def summary_lines(exp: dict[str, Any]) -> list[str]:
    if not isinstance(exp, dict):
        exp = {}
    if exp.get("purpose") == "judge_labels" or exp.get("pass_rate_hidden") is True:
        return [f"Uploaded judge-labels run {_text(exp.get('id'))} for labelling (pass rate hidden under D-035)."]
    s = _as_dict(exp.get("summary"))
    te, to = s.get("target_errors"), s.get("timeouts")
    errors = str(te + to) if type(te) is int and te >= 0 and type(to) is int and to >= 0 else "unknown"
    lines = [f"Experiment \"{_text(exp.get('name'))}\" {_text(exp.get('status'))}. {_count(s.get('rows'), '?')} rows, "
             f"{_count(s.get('attempts'), '?')} attempts, {errors} task errors."]
    target, progress = _as_dict(exp.get("target")), _as_dict(exp.get("progress"))
    req_count = len(_as_list(_as_dict(progress.get("http_check")).get("requests")))
    if target.get("kind") == "http":
        if target.get("budget_scope") in ("http_judges", "judges"):
            lines.append("The HTTP agent's own cost is not included. External task cost and billing remain unknown.")
            lines.append(f"HTTP resource sends: {req_count} of "
                         f"{_count(target.get('request_limit'))}. Budget covers judge model calls only.")
        else:
            lines.append("HTTP task costs cover reported model-token subtotals only, when available. "
                         "Complete task cost, hosting and billing remain unknown.")
    elif target.get("budget_scope") == "judges":
        lines.append("The remote agent's own cost is not included. External task cost and billing remain unknown.")
        lines.append(f"Remote requests: {req_count} of "
                     f"{_count(target.get('request_limit'))}. Budget covers judge model calls only.")
    for sc in _as_list(s.get("scorers")):
        if not isinstance(sc, dict):
            continue
        rate = "" if (rp := _fmt_pct(sc.get("pass_rate"), 0)) is None else f", pass rate {rp}"
        err = f", {sc_e} scorer errors" if (sc_e := _finite(sc.get("errors"))) else ""
        na = f", {sc_n} not applicable" if (sc_n := _finite(sc.get("not_applicable"))) else ""
        lines.append(f"  {_text(sc.get('name'))}: mean {_num(sc.get('mean'))}{rate}{err}{na}")
    planning = _as_dict(progress.get("planning"))
    if isinstance(planning.get("text"), str) and planning["text"]:
        lines.append(planning["text"])
    return lines


def _finite(value: Any) -> float | int | None:
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def _bounds_line(sc: dict[str, Any]) -> str:
    interval = sc.get("interval")
    interval = interval if isinstance(interval, dict) else {}
    lower, upper = _finite(interval.get("lower")), _finite(interval.get("upper"))
    if lower is not None and upper is not None and lower > upper:
        lower = upper = None
    methods = {"bonferroni-clopper-pearson-discordance": "Paired-difference confidence bounds",
               "bootstrap-percentile-paired-difference": "Descriptive paired-difference bounds"}
    method = interval.get("method")
    method = method if isinstance(method, str) and method in methods else "unknown"
    def bound(value):
        return "unknown" if value is None else f"{value:+.6g}"
    def alpha(value):
        value = _finite(value)
        return f"{value:.6g}" if value is not None and 0 < value < 1 else "unknown"
    # The API's interval.alpha belongs to the lower endpoint. Never infer the upper alpha from it.
    return (f"  {_text(sc.get('name'))}: {methods.get(method, 'Paired-difference bounds')} (candidate minus baseline): "
            f"lower {bound(lower)}, upper {bound(upper)}, method {method}, "
            f"lower one-sided alpha {alpha(interval.get('alpha'))}, "
            f"upper one-sided alpha {alpha(sc.get('alpha_regression'))}.")


REPEAT_LABELS = {"fixed": "Fixed", "regressed": "Regressed", "now_flaky": "Now flaky, read these", "still_failing": "Still failing"}
_HEX32 = re.compile(r"[0-9a-fA-F]{32}")


def _ref_id(value: Any) -> str:
    """The canonical form of a question or check ID, as the TypeScript SDK reads it.

    UUID() also takes what int() takes: a sign, 0x, underscores, spaces and non-ASCII digits. Refuse those.
    """
    if not isinstance(value, str):
        raise TypeError("ID is not a string")
    if not _HEX32.fullmatch(value.replace("urn:", "").replace("uuid:", "").strip("{}").replace("-", "")):
        raise ValueError("badly formed ID")
    return str(UUID(value))


def repeat_metadata(cmp: dict[str, Any]) -> dict[str, Any]:
    """Allowlist content-free display metadata. It cannot affect any gate or publish private text."""
    if not isinstance(cmp, dict):
        return {}
    counts = cmp.get("repeat_counts")
    if not isinstance(counts, dict) or any(type(counts.get(k)) is not int or counts[k] < 0 for k in REPEAT_LABELS):
        return {}
    safe: dict[str, Any] = {"repeat_counts": {k: counts[k] for k in REPEAT_LABELS}}
    lists = cmp.get("repeat_changes")
    if not isinstance(lists, dict):
        return safe
    refs = {}
    for key in REPEAT_LABELS:
        items = lists.get(key)
        if not isinstance(items, list) or len(items) != counts[key]:
            return safe
        projected, seen = [], set()
        for item in items:
            if not isinstance(item, dict):
                return safe
            try:
                pair = tuple(_ref_id(item[k]) for k in ("row_id", "scorer_id"))
            except (ValueError, TypeError, AttributeError, KeyError):
                return safe
            if pair in seen:
                return safe
            seen.add(pair)
            projected.append(dict(zip(("row_id", "scorer_id"), pair)))
        refs[key] = projected
    safe["repeat_changes"] = refs
    return safe


def repeat_lines(cmp: dict[str, Any]) -> list[str]:
    value = repeat_metadata(cmp)
    counts = value.get("repeat_counts")
    if counts is None:
        return ["Repeat change lists unavailable for this report."]
    lines = ["Question/check changes (display only; lists can overlap):"]
    for key, label in REPEAT_LABELS.items():
        lines.append(f"{label}: {counts[key]}.")
        for item in value.get("repeat_changes", {}).get(key, [])[:10]:
            lines.append(f"  Question {item['row_id']} · check {item['scorer_id']}.")
        if counts[key] > 10 and "repeat_changes" in value:
            lines.append("  First 10 shown; open the comparison for the full list.")
    if "repeat_changes" not in value:
        lines.append("Question details unavailable.")
    lines.append("One attempt cannot show flakiness. The check gate still uses the paired verdict.")
    return lines


def compare_lines(cmp: dict[str, Any], *, with_repeat: bool = True) -> list[str]:
    if not isinstance(cmp, dict):
        return ["Comparison unavailable."]
    base = _as_dict(cmp.get("base"))
    lines = [f"Compared with \"{_text(base.get('name'))}\" on {_count(cmp.get('matched_rows'))} matched rows: "
             f"{_word(VERDICT_WORDS, cmp.get('verdict')) or _text(cmp.get('verdict'))}. {_word(DECISION_WORDS, cmp.get('decision')) or _text(cmp.get('decision'))}."]
    if with_repeat:
        lines.extend(repeat_lines(cmp))
    for side in ("base", "candidate"):
        scope = _as_dict(_as_dict(cmp.get(side)).get("target")).get("budget_scope")
        if scope == "http_judges":
            lines.append(f"{side.title()} HTTP check: The HTTP agent's own cost is not included. "
                         "Its budget covers judge model calls only. External task billing remains unknown.")
        elif scope == "judges":
            lines.append(f"{side.title()} judge-only check: The remote agent's own cost is not included. "
                         "Its budget covers judge model calls only. External task billing remains unknown.")
    if isinstance(cmp.get("note"), str) and cmp["note"]:
        lines.append(f"  {cmp['note']}")
    for sc in _as_list(cmp.get("scorers")):
        if not isinstance(sc, dict):
            continue
        if sc.get("status") != "compared":
            lines.append(f"  {_text(sc.get('name'))}: not compared. {_text(sc.get('note'), '')}".rstrip())
            continue
        lines.append(f"  {_text(sc.get('name'))}: {_num(sc.get('base_mean'))} to {_num(sc.get('candidate_mean'))} "
                     f"({_signed(sc.get('difference'))}), better on {_rows(sc.get('improved'))}, worse on {_count(sc.get('regressed'))}. "
                     f"{_word(VERDICT_WORDS, sc.get('verdict')) or _text(sc.get('verdict'))}.")
        if "unchanged" in sc:
            lines.append(f"  {_text(sc.get('name'))}: {_count(sc.get('unchanged'))} same, {_count(0 if sc.get('excluded') is None else sc.get('excluded'))} excluded.")
        lines.append(_bounds_line(sc))
    return lines


def _short_of_questions(part: dict[str, Any], words: str) -> str:
    """``words`` when the server says that only the number of questions keeps this result below, else nothing."""
    return words if part.get("status") == "below" and part.get("too_few_questions") is True else ""


def task_outcome(exp: dict[str, Any], verdict: dict[str, Any] | None,
                 error: str | None = None) -> tuple[int, str | None]:
    """Use the server's task verdict; never derive a second bar or confidence bound."""
    if (not isinstance(exp, dict) or not isinstance(exp.get("id"), str)
            or not isinstance(verdict, dict) or verdict.get("experiment_id") != exp["id"]
            or type(verdict.get("bar_version")) is not int or verdict["bar_version"] < 1
            or verdict.get("status") not in ("meets", "below", "unknown", "not_evaluable")):
        return UNJUDGED, f"The candidate's task verdict could not be verified. {_text(error, '')}".strip()
    acceptance_reason = verdict.get("acceptance_reason")
    if acceptance_reason == "commit_mismatch":
        recorded = verdict.get("commit_sha")
        requested = verdict.get("requested_commit_sha")
        if isinstance(recorded, str) and recorded and isinstance(requested, str) and requested:
            return UNJUDGED, f"The experiment ran on commit {recorded}, which does not match --commit {requested}."
        return UNJUDGED, "The experiment's recorded commit SHA does not match the requested --commit."
    if acceptance_reason == "commit_unbound":
        requested = verdict.get("requested_commit_sha")
        if isinstance(requested, str) and requested:
            return UNJUDGED, f"The experiment has no recorded commit SHA, so it cannot be verified against --commit {requested}."
        return UNJUDGED, "The experiment has no recorded commit SHA, so it cannot be verified against --commit."
    if verdict["status"] == "below":
        return REGRESSION, (f"The candidate is below the task's signed bar version {verdict['bar_version']}"
                            f"{_short_of_questions(verdict, ': not enough questions to confirm it')}.")
    thresholds = verdict.get("thresholds")
    requirements = verdict.get("requirements", [])
    slices = verdict.get("slices", [])
    worst = verdict.get("worst_slice")
    waiting = verdict.get("adopt_waits_for")
    if waiting is not None and not isinstance(waiting, list):
        return UNJUDGED, "Judge validation status could not be verified; the task verdict cannot pass the gate."
    if isinstance(waiting, list) and len(waiting) > 0:
        return UNJUDGED, "Judge validation is pending or failed; the task verdict cannot pass the gate."
    if verdict.get("acceptance_reason") == "held_out_required":
        return (
            UNJUDGED,
            "This run did not use Final check (held-out) rows. An API key can run Practice rows to block a "
            "failing change, but cannot pass a task bar for a run it starts. Run a Final check in Humax OS "
            "and pass gate --experiment to gate on that run.",
        )
    if verdict.get("adoptable") is False:
        return UNJUDGED, "The candidate is not adoptable under the task's signed bar."
    if (verdict["status"] != "meets" or not isinstance(thresholds, list) or not thresholds
            or any(not isinstance(t, dict) or t.get("status") != "meets"
                   or t.get("metric") == "must_pass" and (type(t.get("failures")) is not int or t["failures"] != 0
                       or t.get("must_pass_status") != "meets" or t.get("paired_quality_status") != "meets"
                       or (t.get("cases") is not None and (type(t["cases"]) is not int or t["cases"] < 1))
                       or any(t.get(k) is not None and (type(t[k]) is not int or t[k] != 0)
                              for k in ("unresolved", "uncategorized_cases", "undeclared_category_cases")))
                   for t in thresholds)
            or not isinstance(requirements, list)
            or any(not isinstance(r, dict) or r.get("status") != "meets" for r in requirements)
            or verdict.get("slice_metadata_status", "valid") != "valid" or not isinstance(slices, list)
            or any(not isinstance(s, dict) or s.get("status") != "meets" for s in slices)
            or worst is not None and (not isinstance(worst, dict) or worst.get("status") != "meets")
            or verdict.get("acceptance_reason")):
        return UNJUDGED, "The candidate's task acceptance is unresolved. Its task verdict cannot pass the gate."
    return OK, None


def _task_measurement_lines(v: dict[str, Any]) -> list[str]:
    lines = []
    def pct(value):
        return _fmt_pct(value, 1) or "unknown"
    for t in _as_list(v.get("thresholds")):
        if not isinstance(t, dict):
            continue
        metric = t.get("metric")
        names = {"quality": "Quality", "completion": "Completion", "must_pass": "Must-pass cases",
                 "latency_p95_ms": "Latency p95 (ms)", "cost_per_row_usd": "Historical cost per attempted row (USD)",
                 "cost_per_correct_task_usd": "Cost per fully correct task (USD)"}
        if not isinstance(metric, str) or metric not in names:
            continue
        label = names[metric] + (f" · {_safe_str(t['category'])}" if t.get("category") else "")
        label += f" · {_safe_str(t['scorer'])}" if t.get("scorer") else ""
        if metric == "must_pass":
            observation = (f"{_count(t.get('failures'))} failures in {_count(t.get('cases'))} cases, "
                           f"failure rate up to {pct(t.get('bound'))}; bar: 0 failures")
            if (u := _finite(t.get("unresolved"))):
                observation += f"; {u} unresolved"
            for field, words in (("uncategorized_cases", "uncategorized must-pass cases"),
                                 ("undeclared_category_cases", "must-pass cases in undeclared categories")):
                if (val := _finite(t.get(field))):
                    observation += f"; {val} {words}"
            observation += (f"; must-pass half: {_text(t.get('must_pass_status'))}; "
                            f"paired answerable half: {_text(t.get('paired_quality_status'))}")
        elif metric in ("quality", "completion"):
            observation = (f"{pct(t.get('observed'))} of {_count(t.get('cases'))} rows, "
                           f"{pct(t.get('bound'))} lower bound; bar: ≥ {pct(t.get('value'))}")
        else:
            observation, notes = _resource_observation(t)
        lines.append(f"  {label}: {observation}. {_text(t.get('status'))}{_short_of_questions(t, ', not enough questions')}.")
        if metric in ("latency_p95_ms", "cost_per_row_usd", "cost_per_correct_task_usd"):
            lines.extend("    " + note for note in notes)
        if t.get("reason"):
            lines.append("    " + _safe_str(t["reason"]).replace("_", " "))
    if v.get("acceptance_reason"):
        lines.append("  Acceptance unresolved: " + _safe_str(v["acceptance_reason"]).replace("_", " ") + ".")
    for r in _as_list(v.get("requirements")):
        if isinstance(r, dict) and r.get("status") != "meets":
            lines.append(f"  Acceptance requirement {_text(r.get('code'))}: {_text(r.get('status'))}.")
    for w in _as_list(v.get("adopt_waits_for")):
        if isinstance(w, dict):
            label = _text((w.get("name") or w.get("scorer_name") or w.get("scorer_id")) or None, "judge")
            why = _text((w.get("reason") or w.get("status") or w.get("stage")) or None, "validation required")
            lines.append(f"  Judge validation hold ({label}): {why}.")
    return lines


def task_lines(task: dict[str, Any], verdict: dict[str, Any] | None) -> list[str]:
    """Show the same task counts and server-provided bounds as the board."""
    t, v = _as_dict(task), _as_dict(verdict)
    lines = [f"Task \"{_text(t.get('name'))}\" ({_text(t.get('id'))}): {_text(v.get('status'))}"
             f"{_short_of_questions(v, ', not enough questions')}. "
             f"Signed bar version {_count(v.get('bar_version'))}.", *_task_measurement_lines(v)]
    if "slice_metadata_status" in v:
        lines.append(f"  Slice metadata: {_text(v.get('slice_metadata_status'))}.")
    worst = v.get("worst_slice")
    if isinstance(worst, dict):
        lines.append(f"  Worst required slice: {_text(worst.get('dimension'))}="
                     f"{_text(worst.get('value'))} ({_text(worst.get('status'))}).")
    for s in _as_list(v.get("slices")):
        if not isinstance(s, dict) or s.get("status") == "meets":
            continue
        lines.append(f"  Required slice {_text(s.get('dimension'))}="
                     f"{_text(s.get('value'))}: "
                     f"{_text(s.get('status'))}{_short_of_questions(s, ', not enough questions')}, {_count(s.get('cases'))} cases.")
        lines.extend("  " + line for line in _task_measurement_lines(s))
        if s.get("reason"):
            lines.append("    " + _safe_str(s["reason"]).replace("_", " ") + ".")
    return lines


SLICE_RESULTS = ("improvement", "regression", "no_clear_difference", "undetectable")
SLICE_UNVERIFIED = "The per-slice comparison could not be verified. The slice rule cannot pass the gate."


def _slice_name(s: dict[str, Any]) -> str:
    return f"{_text(s.get('dimension'))}={_text(s.get('value'), '(no tag)')}"


def _slice_verdict(scorers: list[Any]) -> str | None:
    """The compare's overall rule over one slice's scorers. None when a scorer entry is not readable."""
    if any(not isinstance(sc, dict) or not isinstance(sc.get("verdict"), str) or sc["verdict"] not in VERDICT_WORDS
           for sc in scorers):
        return None
    verdicts = {sc["verdict"] for sc in scorers if sc.get("status") == "compared"}
    if not verdicts:
        return None
    return "regression" if "regression" in verdicts else "improvement" if "improvement" in verdicts else "no_clear_difference"


def slice_outcome(cmp: dict[str, Any] | None, dimensions: list[str],
                  min_difference: float | None = None) -> tuple[int, str | None]:
    """The per-slice rule from the server's per-slice compare. Never derive a second bound.

    A regression in a slice the compare could test exits 1. A slice too small to tell is never a pass or a fail.
    A missing, malformed or inconsistent result, or a dimension no compared row is tagged with, exits 3.
    """
    if not isinstance(dimensions, (list, tuple)):
        return UNJUDGED, SLICE_UNVERIFIED
    dimensions = list(dimensions)
    sc = cmp.get("slice_compare") if isinstance(cmp, dict) else None
    if (not isinstance(sc, dict) or sc.get("dimensions") != list(dimensions)
            or sc.get("min_difference") != min_difference):
        return UNJUDGED, SLICE_UNVERIFIED
    missing, slices = sc.get("missing_dimensions", []), sc.get("slices")
    if (not isinstance(missing, list) or any(not isinstance(d, str) or d not in dimensions for d in missing)
            or not isinstance(slices, list) or not slices and len(missing) != len(dimensions)):
        return UNJUDGED, SLICE_UNVERIFIED
    for s in slices:
        if (not isinstance(s, dict) or not isinstance(s.get("dimension"), str) or s["dimension"] not in dimensions
                or s["dimension"] in missing or not isinstance(s.get("result"), str) or s["result"] not in SLICE_RESULTS
                or type(s.get("rows")) is not int or s["rows"] < 1
                or not isinstance(s.get("scorers"), list) or not isinstance(s.get("driven_by", []), list)
                or (s["result"] == "undetectable") != (not s["scorers"])
                or s["result"] != "undetectable" and _slice_verdict(s["scorers"]) != s["result"]):
            return UNJUDGED, SLICE_UNVERIFIED
    if any(d not in missing and not any(s["dimension"] == d for s in slices) for d in dimensions):
        return UNJUDGED, SLICE_UNVERIFIED
    if missing:
        return UNJUDGED, f"No compared row has a tag for {', '.join(missing)}, so the slice rule cannot be checked."
    if sc.get("slice_metadata_status") != "valid":
        # As in task verdicts: rows whose tags are not valid leave every slice unresolved.
        return UNJUDGED, "Some compared rows have slice tags that are not valid, so the slice rule cannot be checked."
    regressed = [s for s in slices if s["result"] == "regression"]
    if regressed:
        names = _scorer_names(cmp.get("scorers")) if isinstance(cmp, dict) else {}
        parts = [f"{_slice_name(s)} on {_driven_by_names(names, s.get('driven_by'))}" for s in regressed]
        return REGRESSION, "Regression in slice " + " and in slice ".join(parts) + "."
    return OK, None


def slice_lines(cmp: dict[str, Any] | None, dimensions: list[str]) -> list[str]:
    """Each slice with its result and N, from the server's per-slice compare."""
    dims = dimensions if isinstance(dimensions, (list, tuple)) else []
    lines = [f"Slice rule: a regression in any slice of {', '.join(_text(d) for d in dims)} fails the check."]
    sc = cmp.get("slice_compare") if isinstance(cmp, dict) else None
    slices = sc.get("slices") if isinstance(sc, dict) else None
    if not isinstance(slices, list):
        return [*lines, "Slice results unavailable."]
    def number(value):
        value = _finite(value)
        return "unknown" if value is None else f"{value:.6g}"

    lines.append(f"{_count(sc.get('tested'))} of {len(slices)} slices tested. An improvement in a slice needs each "
                 f"scorer's evidence at {number(sc.get('alpha_improvement'))} per side (the alpha split over "
                 f"{_count(sc.get('comparisons'))} comparisons: scorers times tested slices). "
                 f"A regression needs {number(sc.get('alpha_regression'))} per side.")
    wanted = _finite(sc.get("min_difference"))
    shown = f"a difference of {wanted:g}" if wanted is not None else "a clear difference"
    share = _fmt_pct(sc.get("discordance"), 0)
    where = "as in the last compare of the current version" if sc.get("discordance_source") == "last_compare" else "the default"
    lines.append(f"Slices that cannot show {shown} are too small to tell. They are never a pass or a fail. "
                 f"The limits assume that the two versions disagree on "
                 f"{'an unknown share' if share is None else share} of rows, {where}.")
    names = _scorer_names(cmp.get("scorers")) if isinstance(cmp, dict) else {}
    for s in slices:
        if not isinstance(s, dict):
            continue
        clusters = _finite(s.get("clusters"))
        n = f"N={_count(s.get('rows'))} rows" + (f" in {clusters} clusters" if clusters else "")
        result = s.get("result")
        if result == "undetectable":
            visible = _finite(s.get("min_difference"))
            words = ("Too small to tell, cannot show a clear difference" if visible is None
                     else f"Too small to tell, can only show a difference of about {visible:.2f} or more")
        elif result == "regression":
            words = "Regression on " + _driven_by_names(names, s.get("driven_by"))
        else:
            words = _word(VERDICT_WORDS, result) or "unknown"
        lines.append(f"  {_slice_name(s)}: {words}. {n}.")
        for x in _as_list(s.get("scorers")):
            if isinstance(x, dict) and x.get("status") == "compared":
                imp, reg, unch = x.get("improved"), x.get("regressed"), x.get("unchanged")
                lines.append(f"    {_text(x.get('name'))}: better on {_rows(0 if imp is None else imp)}, "
                             f"worse on {_count(0 if reg is None else reg)}, {_count(0 if unch is None else unch)} same.")
    for d in _as_list(sc.get("missing_dimensions")):
        lines.append(f"  {_text(d)}: no compared row has a tag.")
    return lines


def development_outcome(exp: dict[str, Any], check: dict[str, Any] | None) -> tuple[int, str | None]:
    """Validate server observations. Never derive a second release bar or confidence bound."""
    unverified = (UNJUDGED, DEVELOPMENT_UNKNOWN)
    if not isinstance(exp, dict) or not isinstance(exp.get("id"), str) or not isinstance(check, dict):
        return unverified
    if (check.get("kind") != "development_must_pass" or check.get("release_acceptance") is not False
            or check.get("row_scope") != "development" or _as_dict(exp.get("progress")).get("row_scope") != "development"
            or check.get("experiment_id") != exp["id"]
            or any(check.get(key) != exp.get(key) or exp.get(key) is None for key in
                   ("dataset_id", "dataset_version_id", "dataset_version", "repeats"))
            or any(type(check.get(k)) is not int or check[k] < 1 for k in ("dataset_version", "repeats"))
            or check.get("reason") is not None):
        return unverified
    def integer(value):
        return type(value) is int and value >= 0
    if any(not integer(check.get(k)) for k in ("dataset_rows", "cases", "failures", "unresolved")):
        return unverified
    n, failed, unknown = (check[k] for k in ("cases", "failures", "unresolved"))
    if not n or n > check["dataset_rows"] or failed > n or unknown > n:
        return unverified
    for key, count in (("failed_rows", failed), ("unknown_rows", unknown)):
        values = check.get(key)
        if (not isinstance(values, list) or len(values) != count
                or any(type(v) is not int or not 0 < v <= check["dataset_rows"] for v in values) or len(set(values)) != count):
            return unverified
    expected = "failed" if failed else "unknown" if unknown else "passed"
    specs, observations = exp.get("scorers"), check.get("scorers")
    if (check.get("status") != expected or not isinstance(specs, list) or not specs
            or not isinstance(observations, list) or len(observations) != len(specs)
            or any(not isinstance(s, dict) or not isinstance(s.get("id"), str) for s in specs)
            or len({s["id"] for s in specs}) != len(specs)
            or any(not isinstance(s, dict) or not isinstance(s.get("scorer_id"), str) or type(s.get("cases")) is not int or s["cases"] != n
                   or any(not integer(s.get(k)) or s[k] > n for k in ("failures", "unresolved")) for s in observations)
            or {s["scorer_id"] for s in observations} != {s["id"] for s in specs}
            or len({s["scorer_id"] for s in observations}) != len(observations)
            or not max(s["failures"] for s in observations) <= failed <= sum(s["failures"] for s in observations)
            or not max(s["unresolved"] for s in observations) <= unknown <= sum(s["unresolved"] for s in observations)):
        return unverified
    for observed in (check, *observations):
        bound = _finite(observed.get("bound"))
        if observed["unresolved"] and bound is not None or not observed["unresolved"] and (bound is None or not 0 <= bound <= 1):
            return unverified
    if failed:
        return REGRESSION, f"Development check failed: {failed} of {n} must-pass cases failed."
    if unknown:
        return UNJUDGED, f"Development check unknown: {unknown} of {n} must-pass cases could not be scored."
    return OK, None


def development_lines(result: dict[str, Any]) -> list[str]:
    """Fixed wording and numeric ordinals only. Never render case content or private labels."""
    if not isinstance(result, dict):
        result = {}
    check = result.get("development_check")
    checked, reason = development_outcome(_as_dict(result.get("experiment")), check)
    lines = ["## Humax OS development check", "Development only. Not release acceptance."]
    if checked != OK:
        lines.append(reason or DEVELOPMENT_UNKNOWN)
    else:
        lines.append(f"Development must-pass condition passed: all {check['cases']} cases passed.")
        if type(ec := result.get("exit_code")) is not int or ec != OK:
            lines.append("Development check did not pass the other existing check controls.")
    if isinstance(check, dict) and reason != DEVELOPMENT_UNKNOWN:
        for key, label in (("failed_rows", "Failed must-pass rows"), ("unknown_rows", "Unknown must-pass rows")):
            values = _as_list(check.get(key))
            lines.append(label + ": " + (", ".join(str(v) for v in values) if values else "none") + ".")
        lines.append(f"Row numbers refer to frozen dataset version {check['dataset_version']}.")
        bound = _finite(check.get("bound"))
        lines.append("Must-pass failure-rate upper bound: " + (f"{bound:.6g}." if bound is not None else "unknown."))
    cmp = _as_dict(result.get("compare"))
    lines.append("Statistical result: " + (_word(VERDICT_WORDS, cmp.get("verdict")) or "unknown") + ".")
    return lines


def outcome(exp: dict[str, Any], cmp: dict[str, Any] | None, compare_error: str | None, *, compare_wanted: bool,
            fail_on: str | None, allow_errors: int = 0, task_wanted: bool = False,
            task_verdict: dict[str, Any] | None = None, task_error: str | None = None,
            development_wanted: bool = False, development_check: dict[str, Any] | None = None,
            slice_dimensions: list[str] | None = None,
            slice_min_difference: float | None = None) -> tuple[int, str | None]:
    """The exit code and the reason. See the module notes for what each code means.

    ``slice_dimensions`` turns on the per-slice rule. It applies after every other gate has passed.
    """
    if type(allow_errors) is not int or allow_errors < 0:
        raise HumaxError("allow_errors must be a non-negative integer.", "Pass a whole number of 0 or greater for allow_errors.")
    if not isinstance(exp, dict):
        return UNJUDGED, "The experiment response could not be verified, so the run cannot be judged."
    if development_wanted:
        if task_wanted:
            return UNJUDGED, "Development checks cannot establish signed task acceptance."
        code, reason = development_outcome(exp, development_check)
        if code != OK:
            return code, reason
    if exp.get("status") != "completed":
        why = _safe_str(exp["stop_reason"]) if exp.get("stop_reason") else "No reason was given."
        return UNJUDGED, f"The experiment ended as {_text(exp.get('status'))}. {why}"
    if task_wanted:
        task_code, task_reason = task_outcome(exp, task_verdict, task_error)
        if task_code != OK:
            return task_code, task_reason
    s = _as_dict(exp.get("summary"))
    if (raw_scorers := s.get("scorers")) is not None and (not isinstance(raw_scorers, list) or any(not isinstance(sc, dict) for sc in raw_scorers)):
        return UNJUDGED, "Scoring is incomplete or unverified for the candidate."
    pending = [_text(sc.get("name")) for sc in _as_list(raw_scorers) if sc.get("pending", 0)]
    if pending:
        return UNJUDGED, "Scoring is incomplete. Still waiting for: " + ", ".join(pending) + "."
    if not fail_on:
        return OK, None
    if compare_wanted and cmp is None:
        return UNJUDGED, f"The comparison could not be made. {_text(compare_error, '')}".strip()
    if cmp is not None and (not isinstance(cmp, dict) or not isinstance(cmp.get("scorers"), list)
                            or any(not isinstance(sc, dict) for sc in cmp["scorers"])):
        return UNJUDGED, "The comparison could not be verified, so the run cannot be judged."
    if cmp is not None and cmp.get("matched_rows") == 0:
        return UNJUDGED, "No rows could be compared, so nothing was judged. Check that both runs scored the same rows."
    if cmp is not None and not any(sc.get("status") == "compared" for sc in cmp["scorers"]):
        return UNJUDGED, "No scorer could be compared, so nothing was judged."
    if not isinstance(exp_scorers := exp.get("scorers"), list) or any(
            not isinstance(sc, dict) or not isinstance(sc.get("id"), str) or not sc["id"] for sc in exp_scorers):
        return UNJUDGED, "The experiment did not report its requested scorers, so the gate cannot be checked."
    required = {sc["id"]: _text(sc.get("name"), sc["id"]) for sc in exp_scorers}
    if not required:
        return UNJUDGED, "The experiment did not report its requested scorers, so the gate cannot be checked."
    for side in (exp, cmp.get("base")) if cmp is not None else (exp,):
        if not isinstance(side, dict):
            return UNJUDGED, "The candidate or baseline has incomplete or unverified planned attempts."
        summary = _as_dict(side.get("summary"))
        progress = _as_dict(side.get("progress"))
        rows, repeats = summary.get("rows"), side.get("repeats")
        if (side.get("status") != "completed"
                or type(rows) is not int or rows <= 0 or type(repeats) is not int or repeats <= 0
                or type(summary.get("attempts")) is not int or summary["attempts"] != rows * repeats
                or type(summary.get("ok")) is not int or not 0 < summary["ok"] <= rows * repeats
                or any(type(summary.get(key)) is not int or summary[key] < 0
                       for key in ("target_errors", "timeouts"))
                or summary["ok"] + summary["target_errors"] + summary["timeouts"] != rows * repeats
                or any(key in summary and (type(summary[key]) is not int or summary[key] != 0)
                       for key in ("not_run", "rows_not_run"))
                or any(key in progress and (type(progress[key]) is not int or progress[key] != rows * repeats)
                       for key in ("total", "finished"))):
            return UNJUDGED, "The candidate or baseline has incomplete or unverified planned attempts."
        if (side_scorers := summary.get("scorers")) is not None and (not isinstance(side_scorers, list) or any(not isinstance(sc, dict) for sc in side_scorers)):
            return UNJUDGED, "Scoring is incomplete or unverified for the candidate or baseline."
        summaries = {sc["scorer_id"]: sc for sc in _as_list(side_scorers) if isinstance(sc.get("scorer_id"), str)}
        missing = [name for sid, name in required.items() if sid not in summaries]
        if missing:
            return UNJUDGED, "Scoring is incomplete. No result was reported for: " + ", ".join(missing) + "."
        incomplete = [name for sid, name in required.items()
                      if type(summaries[sid].get("errors")) is not int or summaries[sid]["errors"] != 0
                      or type(summaries[sid].get("pending")) is not int or summaries[sid]["pending"] != 0
                      or type(summaries[sid].get("scored")) is not int
                      or summaries[sid]["scored"] != summary["ok"]]
        if incomplete:
            return UNJUDGED, "Scoring is incomplete or errored for: " + ", ".join(incomplete) + "."
    errors = s["target_errors"] + s["timeouts"]
    if errors > allow_errors:
        return UNJUDGED, (f"{errors} rows had task errors, and {allow_errors} are allowed. "
                          "Fix the task or raise the allowed errors.")
    if cmp is not None:
        compared_list = [sc for sc in cmp["scorers"] if sc.get("status") == "compared"
                         and isinstance(sc.get("scorer_id"), str)]
        compared = {sc["scorer_id"] for sc in compared_list}
        unavailable = [name for sid, name in required.items() if sid not in compared]
        if unavailable:
            return UNJUDGED, "Requested scorers are not all comparable: " + ", ".join(unavailable) + "."
        unpaired = [_text(sc.get("name")) for sc in compared_list
                    if sc["scorer_id"] in required
                    and any(_finite(sc.get(field)) is None
                            for field in ("base_mean", "candidate_mean", "difference"))]
        if unpaired:
            return UNJUDGED, "No scored pairs were reported for: " + ", ".join(unpaired) + "."
    if cmp is not None:
        verdict = cmp.get("verdict")
        if not isinstance(verdict, str) or verdict not in VERDICT_WORDS:
            return UNJUDGED, "The comparison verdict is missing or unrecognized, so the run cannot be judged."
        if verdict == "regression":
            by_id = _scorer_names(cmp["scorers"])
            return REGRESSION, f"Regression on {_driven_by_names(by_id, cmp.get('driven_by'))}."
    if slice_dimensions:
        return slice_outcome(cmp, slice_dimensions, slice_min_difference)
    return OK, None


def _markdown(text: Any) -> str:
    cleaned = _ANSI_RE.sub("", _safe_str(text))
    escaped = html.escape(cleaned).replace("@", "&#64;")
    return _NEWLINE_RE.sub(" ", _MD_ESCAPE.sub(r"\\\1", escaped))


def pr_summary(result: dict[str, Any]) -> str:
    """Render only aggregate report fields. Never include row inputs, outputs, keys or target settings."""
    if not isinstance(result, dict):
        return "## Humax OS evaluation\n\nResult: not judged.\n"
    if result.get("kind") == "pr_replay" and isinstance(result.get("pr_replay"), dict):
        return pr_replay_summary(result["pr_replay"], base_url=result.get("ui_url") or result.get("base_url"))
    if result.get("development_must_pass") is True:
        return "\n\n".join(development_lines(result)) + "\n"
    code = raw if type(raw := result.get("exit_code")) is int else None
    exp, cmp = (result.get(k) if isinstance(result.get(k), dict) else None for k in ("experiment", "compare"))
    task = result.get("task") if isinstance(result.get("task"), dict) else None
    lines = ["## Humax OS evaluation"]
    if code == REGRESSION:
        verdict = _as_dict(result.get("task_verdict"))
        lines.append(f"Result: below the task bar{_short_of_questions(verdict, ', not enough questions')}."
                     if verdict.get("status") == "below" else "Result: regression.")
    elif code != OK:
        lines.append("Result: not judged.")
    elif task is not None:
        lines.append("Result: meets the task bar.")
    elif cmp is not None:
        lines.append(f"Result: {_word(VERDICT_WORDS, cmp.get('verdict')) or _markdown(_text(cmp.get('verdict')))}.")
    else:
        lines.append("Evaluation completed; no comparison verdict.")
    if cmp:
        lines.extend(_markdown(line) for line in repeat_lines(cmp))
    if exp:
        lines.extend(_markdown(line) for line in summary_lines(exp))
        commit = _as_dict(exp.get("target")).get("commit_sha")
        if isinstance(commit, str) and commit:
            lines.append("Caller-declared commit: " + _markdown(commit) + ". Deployment identity is not attested.")
    if cmp:
        lines.extend(_markdown(line) for line in compare_lines(cmp, with_repeat=False))
    if task:
        lines.extend(_markdown(line) for line in task_lines(task, result.get("task_verdict")))
    rule = result.get("slice_rule")
    if isinstance(rule, dict) and isinstance(rule.get("dimensions"), list):
        lines.extend(_markdown(line) for line in slice_lines(cmp, rule["dimensions"]))
    if isinstance(reason := result.get("reason"), str) and reason:
        lines.append(_markdown(reason))
    url = result.get("link")
    if isinstance(url, str):
        url = str.__str__(url)
        try:
            parsed = urlsplit(url)
            valid = (parsed.scheme in ("http", "https") and parsed.hostname
                     and parsed.username is None and parsed.password is None
                     and not parsed.query
                     and not any(c.isspace() or ord(c) < 32 or c == "\\" for c in parsed.netloc))
            parsed.port  # Reject malformed ports without including the URL in an error.
            safe = quote(url, safe=":/?#[]@!$&'*,;=+%") if valid else None
        except (ValueError, UnicodeEncodeError):
            valid = False
        if valid:
            lines.append(f"[Open evaluation]({safe})")
    return "\n\n".join(lines) + "\n"


def comment_marker(key: str) -> str:
    """A stable caller-chosen check key, independent of the tested commit."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", key):
        raise ValueError("The comment key must be 1–80 letters, digits, dots, underscores or hyphens.")
    return f"<!-- aq-evaluation:{key} -->"


def existing_comment_id(comments: list[dict[str, Any]], *, key: str, author_id: int) -> int | None:
    """Select the oldest exact marked comment by the authenticated publisher, never another user's comment.

    The caller supplies all pages and performs the create/update using its separate repository credentials.
    """
    if type(author_id) is not int or author_id <= 0:
        raise ValueError("A trusted publisher user ID is required.")
    marker = comment_marker(key)
    matches = [c["id"] for c in _as_list(comments) if isinstance(c, dict) and type(c.get("id")) is int
               and _as_dict(c.get("user")).get("id") == author_id
               and (c["body"] if isinstance(c.get("body"), str) else "").splitlines()[:1] == [marker]]
    return min(matches) if matches else None


def junit_xml(result: dict[str, Any]) -> str:
    """Render a clean, valid JUnit XML report with per-threshold testcases for CI systems."""
    if not isinstance(result, dict):
        result = {"exit_code": UNJUDGED}
    if result.get("kind") == "pr_replay" and isinstance(result.get("pr_replay"), dict):
        fail_on = result.get("fail_on")
        return pr_replay_junit_xml(result["pr_replay"], fail_on=fail_on if isinstance(fail_on, str) and fail_on else "regression")
    task = result.get("task") if isinstance(result.get("task"), dict) else {}
    verdict = result.get("task_verdict") if isinstance(result.get("task_verdict"), dict) else {}
    exp = result.get("experiment") if isinstance(result.get("experiment"), dict) else {}
    task_name = (task["name"] if isinstance(task.get("name"), str) and task["name"]
                 else exp["name"] if isinstance(exp.get("name"), str) and exp["name"] else "humax-gate")
    bar_ver = _finite(verdict.get("bar_version"))
    suite_name = f"{task_name} (bar v{bar_ver})" if bar_ver is not None else task_name
    task_id = (task["id"] if isinstance(task.get("id"), str) and task["id"]
               else exp["id"] if isinstance(exp.get("id"), str) and exp["id"] else "gate")
    classname = f"humax.task.{task_id}"
    reason = result["reason"] if isinstance(result.get("reason"), str) and result["reason"] else None

    cases: list[tuple[str, str | None, str | None, str | None]] = []  # (name, kind: None|failure|error, type, message)

    for idx, t in enumerate(_as_list(verdict.get("thresholds")), 1):
        if not isinstance(t, dict):
            continue
        metric = t["metric"] if isinstance(t.get("metric"), str) and t["metric"] else f"threshold_{idx}"
        parts = [metric]
        if t.get("category"):
            parts.append(_safe_str(t["category"]))
        if t.get("scorer"):
            parts.append(_safe_str(t["scorer"]))
        elif t.get("scorer_id"):
            parts.append(_safe_str(t["scorer_id"]))
        name = " · ".join(parts)
        status = t.get("status")
        detail = f"status={_text(status)}, observed={_count(t.get('observed'))}, bound={_count(t.get('bound'))}, bar={_count(t.get('value'))}"
        if t.get("reason"):
            detail += f", reason={_safe_str(t['reason'])}"
        if status == "meets" and not (
            metric == "must_pass"
            and (type(t.get("failures")) is not int or t["failures"] != 0 or t.get("must_pass_status") != "meets" or t.get("paired_quality_status") != "meets")
        ):
            cases.append((name, None, None, None))
        elif status == "below":
            cases.append((name, "failure", "below_bar", detail))
        else:
            cases.append((name, "error", "unresolved", detail))

    for r in _as_list(verdict.get("requirements")):
        if not isinstance(r, dict):
            continue
        req_name = f"requirement · {_text(r.get('code') or None)}"
        if r.get("status") == "meets":
            cases.append((req_name, None, None, None))
        else:
            msg = _safe_str(r["issue"]) if r.get("issue") else f"status={_text(r.get('status'))}"
            cases.append((req_name, "error", "requirement_unmet", msg))

    waiting = verdict.get("adopt_waits_for")
    for w in waiting if isinstance(waiting, list) else ():
        if not isinstance(w, dict):
            continue
        label = _text((w.get("name") or w.get("scorer_name") or w.get("scorer_id")) or None, "judge")
        why = _text((w.get("reason") or w.get("status") or w.get("stage")) or None, "judge validation required")
        cases.append((f"judge_validation · {label}", "error", "judge_validation_hold", why))

    if verdict.get("acceptance_reason"):
        cases.append(("acceptance", "error", "acceptance_unresolved", _safe_str(verdict["acceptance_reason"])))

    for s in _as_list(verdict.get("slices")):
        if not isinstance(s, dict) or s.get("status") == "meets":
            continue
        s_status = _text(s.get("status"))
        s_name = f"slice · {_text(s.get('dimension'))}={_text(s.get('value'))}"
        kind = "failure" if s.get("status") == "below" else "error"
        cases.append((s_name, kind, f"slice_{s_status}",
                      _safe_str(s["reason"]) if s.get("reason") else f"status={s_status}, cases={_count(s.get('cases'))}"))

    code = raw if type(raw := result.get("exit_code")) is int else None
    if not cases:
        if code == OK:
            cases.append(("gate", None, None, None))
        elif code == REGRESSION:
            cases.append(("gate", "failure", "below_bar", reason or "Below bar."))
        else:
            cases.append(("gate", "error", "unjudged", reason or "Gate could not be judged."))
    elif code != OK and all(k is None for _, k, _, _ in cases):
        kind = "failure" if code == REGRESSION else "error"
        cases.append(("gate", kind, "gate_failed", reason or "Gate failed."))

    return _render_junit("humax-gate", suite_name, classname, cases)


def _render_junit(root_name: str, suite_name: str, classname: str, cases: list[tuple[str, str | None, str | None, str | None]]) -> str:
    failures, errors = sum(1 for _, k, _, _ in cases if k == "failure"), sum(1 for _, k, _, _ in cases if k == "error")
    def esc(v: Any) -> str:
        s = _xml_safe(v, limit=None)
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&apos;")
    cls, body = esc(classname), []
    for name, kind, typ, msg in cases:
        attrs = f'classname="{cls}" name="{esc(name)}"'
        if kind is None:
            body.append(f"      <testcase {attrs} />")
        else:
            tag, m = (kind if kind in ("failure", "error") else "error"), esc("" if msg is None else msg)
            body.append(f'      <testcase {attrs}>\n        <{tag} message="{m}" type="{esc(typ or tag)}">{m}</{tag}>\n      </testcase>')
    return "\n".join(['<?xml version="1.0" encoding="UTF-8"?>',
                      f'<testsuites name="{esc(root_name)}" tests="{len(cases)}" failures="{failures}" errors="{errors}">',
                      f'  <testsuite name="{esc(suite_name)}" tests="{len(cases)}" failures="{failures}" errors="{errors}">',
                      *body, "  </testsuite>", "</testsuites>", ""])

def _md_safe(text: Any, limit: int = 240) -> str:
    clean = _scrub_public_secrets(" ".join(_ANSI_RE.sub("", "" if text is None else _safe_str(text)).replace("\r", " ").replace("\n", " ").split()))
    return _markdown(clean[: max(1, limit - 3)].rstrip() + "..." if len(clean) > limit else clean)

def _xml_safe(text: Any, limit: int | None = 500) -> str:
    clean = _scrub_public_secrets(_XML_CTRL.sub("", "" if text is None else _safe_str(text)))
    return clean[: max(1, limit - 3)].rstrip() + "..." if limit is not None and len(clean) > limit else clean

def _safe_http_url(url: Any) -> str | None:
    if not isinstance(url, str) or not (stripped := str.__str__(url).strip()):
        return None
    try:
        p = urlsplit(stripped)
        p.port
        ok = p.scheme in ("http", "https") and p.hostname and p.username is None and p.password is None and not p.query and not any(c.isspace() or ord(c) < 32 or c == "\\" for c in p.netloc)
        return quote(stripped, safe=":/?#[]@!$&'*,;=+%") if ok else None
    except (ValueError, UnicodeEncodeError):
        return None

def pr_replay_comment_marker(agent_id: str | None = None) -> str:
    return f"<!-- humax-pr-replay:{re.sub(r'-{2,}', '-', re.sub(r'[^A-Za-z0-9_.-]', '-', _safe_str(agent_id or 'default'))).strip('-')[:80] or 'default'} -->"

def pr_replay_link(config: Config, run: dict[str, Any]) -> str | None:
    base, agent = _safe_http_url(getattr(config, "ui_url", None)), _safe_str(run.get("agent_id") or "") if isinstance(run, dict) else ""
    return f"{base.rstrip('/')}/#/agents/{agent}/monitor" if base and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", agent) else None

WRITE_CHANGES = {"changed": "other arguments", "new": "not in the recording", "repeated": "made again", "missing": "not made"}

def _different_writes(s: dict[str, Any]) -> tuple[int, list[str]]:
    """How many requests ended at a different write, and each kind of write once with its count. No argument values."""
    count = s.get("different_write_count")
    seen: dict[str, int] = {}
    for w in _as_list(s.get("different_writes")):
        if isinstance(w, dict) and isinstance(w.get("tool"), str) and (what := _word(WRITE_CHANGES, w.get("change"))) is not None:
            # The model chose these names, so they stay on one line and hold no secret.
            tool, *names = (_scrub_public_secrets(" ".join(_safe_str(x).split()))[:80] for x in (w["tool"], *_as_list(w.get("arguments"))) if isinstance(x, str))
            text = f"{tool} ({what}" + (": " + ", ".join(names[:6]) if names else "") + ")"
            seen[text] = seen.get(text, 0) + 1
    return (count if type(count) is int and count > 0 else 0), [t + (f" x{n}" if n > 1 else "") for t, n in seen.items()]

def _writes_lead(v: Any, s: dict[str, Any]) -> int:
    """The different writes, when they matter more than the verdict: the pass rates say nothing about those requests."""
    return _different_writes(s)[0] if v in ("improvement", "no_clear_difference") else 0

def pr_replay_outcome(run: dict[str, Any], *, fail_on: str = "regression") -> tuple[int, str | None]:
    if fail_on not in PR_REPLAY_FAIL_ON:
        raise ValueError(f"fail_on must be one of {', '.join(PR_REPLAY_FAIL_ON)}.")
    if not isinstance(run, dict) or run.get("verdict") not in PR_REPLAY_VERDICTS:
        return USAGE, "Replay verdict is missing or unrecognized."
    v, s = run["verdict"], (run.get("summary") if isinstance(run.get("summary"), dict) else {})
    if v == "error" or run.get("status") == "failed":
        return USAGE, f"Replay failed closed ({_safe_str(s.get('reason') or 'replay_failed')})."
    if run.get("status") != "completed":
        return USAGE, f"Replay did not complete (status={_safe_str(run.get('status') or 'unknown')})."
    if v == "regression":
        return (OK, None) if fail_on == "never" else (REGRESSION, "Paired replay detected a statistically significant regression.")
    if v == "inconclusive_diverged":
        div, tot = s.get("diverged_count"), s.get("total_traces") or run.get("sample_size")
        msg = f"Tool replay diverged on {div}/{tot} traces." if type(div) is int and type(tot) is int else "Tool replay diverged above 20%."
        return (USAGE, msg) if fail_on == "inconclusive" else (OK, None)
    if fail_on == "inconclusive" and (n := _writes_lead(v, s)):
        return USAGE, f"The candidate wrote something else than the recording on {n}/{_count(s.get('total_traces'))} traces."
    return OK, None

def _pr_replay_headline(run: dict[str, Any], *, escape_md: bool) -> str:
    v, s = (run.get("verdict") if isinstance(run, dict) else None), (run.get("summary") if isinstance(run, dict) and isinstance(run.get("summary"), dict) else {})
    status = run.get("status") if isinstance(run, dict) else None
    if v != "error" and status != "completed":
        st_label = _md_safe(status or "unknown", 60) if escape_md else " ".join(_safe_str(status or "unknown").split())[:60]
        return f"Replay did not complete (status {st_label})"
    if n := _writes_lead(v, s):
        return f"Different writes on {n}/{_count(s.get('total_traces'))} traces"
    if (word := _word(VERDICT_WORDS, v)) is not None:
        return word
    if v == "inconclusive_diverged":
        div, tot = s.get("diverged_count"), s.get("total_traces") or run.get("sample_size")
        return f"Inconclusive (tool replay diverged on {div}/{tot} traces)" if type(div) is int and type(tot) is int and tot > 0 else "Inconclusive (tool replay diverged)"
    reason = _safe_str(s.get("reason") or ("unknown verdict" if v != "error" else "replay_failed"))
    return f"Replay failed closed ({_md_safe(reason, 120) if escape_md else _scrub_public_secrets(' '.join(reason.split()))[:120]})"

def _fmt_rate_ci(rate: Any, wilson: Any) -> str:
    if (r_pct := _fmt_pct(rate, 1)) is None:
        return "n/a"
    ok_w = isinstance(wilson, (list, tuple)) and len(wilson) == 2 and None not in (lo := _fmt_pct(wilson[0], 1), hi := _fmt_pct(wilson[1], 1))
    return f"{r_pct} (95% CI {lo}–{hi})" if ok_w else r_pct

def _fmt_diff_p(s: dict[str, Any]) -> tuple[str, str]:
    e, lo, hi, p = _scale_pct(s.get("diff_estimate")), _scale_pct(s.get("diff_ci_low")), _scale_pct(s.get("diff_ci_high")), _finite(s.get("mcnemar_mid_p"))
    return ("n/a" if None in (e, lo, hi) else f"{e:+.1f} pp (95% CI {lo:+.1f} to {hi:+.1f} pp)"), ("n/a" if p is None else ("< 0.0001" if p < 0.0001 else f"{p:.4f}"))

def _fmt_lat(s: dict[str, Any], pct: str) -> str:
    b, c, d = _finite(s.get(f"baseline_latency_{pct}_ms")), _finite(s.get(f"candidate_latency_{pct}_ms")), _finite(s.get(f"latency_{pct}_delta_ms"))
    return "n/a" if d is None else (f"{b:.1f} ms -> {c:.1f} ms ({d:+.1f} ms)" if b is not None and c is not None else f"{d:+.1f} ms")

def _cluster_md_lines(title: str, clusters: Any, *, include_quotes: bool = False) -> list[str]:
    items = [c for c in _as_list(clusters) if isinstance(c, dict)]
    if not items:
        return []
    lines = [f"### {title}"]
    for cl in items[:5]:
        cnt = cl.get("count") if type(cl.get("count")) is int else len(_as_list(cl.get("trace_ids")))
        lines.append(f"- **{_md_safe(cl.get('title') or cl.get('failure_class') or 'Failure cluster', 140)}** ({_md_safe(cl.get('failure_class') or 'unknown', 60)}, {cnt} {'trace' if cnt == 1 else 'traces'})")
        for cit in [x for x in _as_list(cl.get("citations")) if isinstance(x, dict)][:2]:
            sha = _safe_str(cit.get("source_sha256") or "")
            refs = [*([f"{k} {_md_safe(cit[f], 64)}" for k, f in (("trace", "trace_id"), ("span", "span_id")) if cit.get(f)]), *([f"sha256 {sha[:12]}"] if _HEX64.fullmatch(sha) else [])]
            if include_quotes and cit.get("quote"):
                lines.append(f"  - Quote: \"{_md_safe(cit.get('quote') or '', 200)}\"" + (f" ({', '.join(refs)})" if refs else ""))
            elif refs:
                lines.append(f"  - Evidence: {', '.join(refs)}")
    return lines + ([f"- ...and {len(items) - 5} more clusters."] if len(items) > 5 else [])

def pr_replay_summary(run: dict[str, Any], *, base_url: str | None = None, include_quotes: bool = False) -> str:
    """Render a Markdown-safe PR comment for a shadow/sandbox replay run. Raw trace/span quotes are omitted by default."""
    if not isinstance(run, dict):
        raise ValueError("A PR replay run dictionary is required.")
    s, verdict = (run.get("summary") if isinstance(run.get("summary"), dict) else {}), run.get("verdict")
    lines = [pr_replay_comment_marker(run.get("agent_id")), f"## Humax PR Replay: {_pr_replay_headline(run, escape_md=True)}"]
    safe_base, agent_id = _safe_http_url(base_url), _safe_str(run.get("agent_id") or "")
    meta = [x for x in (("Commit: " + _md_safe(_safe_str(run["commit_sha"])[:40], 40)) if run.get("commit_sha") else "", f"PR {run['pr_number']}" if type(run.get("pr_number")) is int and run["pr_number"] > 0 else "", ("Run: " + _md_safe(run["id"], 64)) if run.get("id") else "", f"[View in Humax OS]({safe_base.rstrip('/')}/#/agents/{agent_id}/monitor)" if safe_base and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", agent_id) else "") if x]
    if meta:
        lines.append(" · ".join(meta))
    paired_n = s.get("paired_n") if type(s.get("paired_n")) is int else 0
    total_n = s.get("total_traces") if type(s.get("total_traces")) is int else (run.get("sample_size") if type(run.get("sample_size")) is int else 0)
    div_cnt, gz_cnt = (s.get(k) if type(s.get(k)) is int else 0 for k in ("diverged_count", "gray_zone_verified_count"))
    div_tools = [t for t in _as_list(s.get("diverged_tools")) if isinstance(t, str) and t.strip()]
    diff_str, p_str = _fmt_diff_p(s)
    if verdict == "no_clear_difference":
        lines.append("No eligible paired traces were available for comparison; raw swings are not reported as pass/fail." if paired_n == 0 else f"No clear difference: the 95% paired difference interval crosses zero or sample size (n={paired_n}) is underpowered (McNemar mid-p {p_str}). Raw percentage changes are not treated as an improvement or regression.")
    base_r, cand_r = (s.get(k) if s.get(k) is not None else run.get(k) for k in ("baseline_pass_rate", "candidate_pass_rate"))
    sample_cell = f"{paired_n} paired / {total_n} total" + (f" (both pass {s['both_pass']}, candidate only {s['candidate_only']}, baseline only {s['baseline_only']}, both fail {s['both_fail']})" if all(type(s.get(k)) is int for k in ("both_pass", "candidate_only", "baseline_only", "both_fail")) else "")
    div_pct = _fmt_pct(div_cnt / total_n, 1) if div_cnt > 0 and total_n > 0 and None not in (_finite(div_cnt), _finite(total_n)) else None
    div_cell = f"{div_cnt} / {total_n}" + (f" ({div_pct})" if div_pct is not None else "") + (" — missing read-only mocks: " + ", ".join(_md_safe(t, 80) for t in div_tools[:12]) if div_cnt > 0 and div_tools else "")
    if type(s.get("not_replayable_count")) is int and s["not_replayable_count"] > 0:
        div_cell += f"; {s['not_replayable_count']} more could not be replayed"
    other_n, answers_n, other_tr = (s.get(k) if type(s.get(k)) is int else None for k in ("other_request_answers", "tool_answers", "other_request_traces"))
    # A server older than this count never took an answer from another request, so the row is left out.
    other_row = [] if None in (other_n, answers_n, other_tr) else [f"| Tool answers from other requests | {other_n} / {answers_n}" + (f" (in {other_tr} traces)" if other_n else "") + " |"]
    write_n, write_list = _different_writes(s)
    if write_n:
        lines.append(f"The candidate wrote something else than the recorded request on {write_n} of {total_n} traces. Nothing was executed. Check these writes before you merge. None of these traces counts as passed.")
        other_row.insert(0, f"| Different writes | {write_n} / {total_n}" + (": " + ", ".join(_md_safe(t, 200) for t in write_list[:12]) if write_list else "") + " |")
    cost_d = _finite(s.get("cost_delta_usd"))
    cost_cell = (f"{cost_d:+.6f} USD" if cost_d is not None else "n/a") + (f" · replay spend {_md_safe(run['cost_usd'], 24)} USD" if isinstance(run.get("cost_usd"), str) and run["cost_usd"].strip() else "")
    lines.append("\n".join(["| Metric | Value |", "| --- | --- |", f"| Baseline pass rate (Wilson 95% CI) | {_fmt_rate_ci(base_r, s.get('baseline_wilson'))} |", f"| Candidate pass rate (Wilson 95% CI) | {_fmt_rate_ci(cand_r, s.get('candidate_wilson'))} |", f"| Paired difference (95% CI) | {diff_str} |", f"| McNemar mid-p | {p_str} |", f"| Sample size | {sample_cell} |", f"| Diverged traces | {div_cell} |", *other_row, f"| Gray-zone execution-verified traces | {gz_cnt} |", f"| Cost delta vs production baseline | {cost_cell} |", f"| Latency p50 delta | {_fmt_lat(s, 'p50')} |", f"| Latency p95 delta | {_fmt_lat(s, 'p95')} |"]))
    if verdict == "inconclusive_diverged" and div_tools:
        lines.append("Provide declarative read-only JSON responses via mock tools for: " + ", ".join(_md_safe(t, 80) for t in div_tools[:12]) + ". For a tool that only reads and answers everyone the same, `--reuse-tools` can take the answer from other requests.")
    lines.extend("\n".join(b) for title, key in (("New failure clusters", "new_failure_clusters"), ("Resolved failure clusters", "resolved_failure_clusters")) if (b := _cluster_md_lines(title, s.get(key), include_quotes=include_quotes)))
    return "\n\n".join(lines) + "\n"

def pr_replay_lines(run: dict[str, Any], *, base_url: str | None = None) -> list[str]:
    if not isinstance(run, dict):
        run = {}
    s = run.get("summary") if isinstance(run.get("summary"), dict) else {}
    diff_str, p_str = _fmt_diff_p(s)
    base_r, cand_r = (s.get(k) if s.get(k) is not None else run.get(k) for k in ("baseline_pass_rate", "candidate_pass_rate"))
    div_tools = [t for t in _as_list(s.get("diverged_tools")) if isinstance(t, str) and t.strip()]
    return [f"PR Replay verdict: {_pr_replay_headline(run, escape_md=False)}", f"  Baseline: {_fmt_rate_ci(base_r, s.get('baseline_wilson'))} | Candidate: {_fmt_rate_ci(cand_r, s.get('candidate_wilson'))}", f"  Paired diff: {diff_str}, McNemar mid-p {p_str} | Sample: {_count(s.get('paired_n', 0))}/{_count(s.get('total_traces', run.get('sample_size', 0)))}, diverged {_count(s.get('diverged_count', 0))}, gray-zone {_count(s.get('gray_zone_verified_count', 0))}", *([f"  Different writes: {_different_writes(s)[0]}: " + ", ".join(_different_writes(s)[1][:12])] if _different_writes(s)[0] else []), *(["  Missing read-only mock tools: " + ", ".join(div_tools)] if div_tools else []), *([f"  Monitor: {_safe_str(base_url)}"] if base_url else [])]

def pr_replay_junit_xml(run: dict[str, Any], *, fail_on: str = "regression", include_quotes: bool = False) -> str:
    """Render a valid JUnit XML report for a PR shadow/sandbox replay run."""
    if not isinstance(run, dict):
        raise ValueError("A PR replay run dictionary is required.")
    s, verdict, (code, reason) = (run.get("summary") if isinstance(run.get("summary"), dict) else {}), _safe_str(run.get("verdict") or "unknown"), pr_replay_outcome(run, fail_on=fail_on)
    agent_id = _xml_safe(run.get("agent_id") or "agent", 80)
    div_tools = _as_list(s.get("diverged_tools"))
    detail = (f"{reason} (" if reason else "") + f"verdict={verdict}, paired_n={_safe_str(s.get('paired_n'))}, total={_safe_str(s.get('total_traces', run.get('sample_size')))}, diff_ci=[{_safe_str(s.get('diff_ci_low'))}, {_safe_str(s.get('diff_ci_high'))}], mcnemar_mid_p={_safe_str(s.get('mcnemar_mid_p'))}, diverged={_safe_str(s.get('diverged_count', 0))}" + (", missing_mock_tools=" + ",".join(_safe_str(t) for t in div_tools) if div_tools else "") + (")" if reason else "")
    cases: list[tuple[str, str | None, str | None, str | None]] = [("paired_verdict", None, None, None) if code == OK else ("paired_verdict", "failure" if code == REGRESSION else "error", "regression" if code == REGRESSION else _xml_safe(verdict, 64), _xml_safe(detail))]
    for idx, cl in enumerate([c for c in _as_list(s.get("new_failure_clusters")) if isinstance(c, dict)], 1):
        title, fclass = _xml_safe(cl.get("title") or cl.get("failure_class") or f"cluster_{idx}", 140), _xml_safe(cl.get("failure_class") or "new_failure_cluster", 64)
        cnt, cits = (cl.get("count") if type(cl.get("count")) is int else len(_as_list(cl.get("trace_ids")))), [x for x in _as_list(cl.get("citations")) if isinstance(x, dict)]
        suffix = ""
        if cits:
            first = cits[0]
            sha = _safe_str(first.get("source_sha256") or "")
            refs = [*([f"trace={_xml_safe(first['trace_id'], 64)}"] if first.get("trace_id") else []), *([f"sha256={sha[:12]}"] if _HEX64.fullmatch(sha) else [])]
            if include_quotes and first.get("quote"):
                refs.append(f"quote={_xml_safe(first.get('quote'), 180)}")
            if refs:
                suffix = "; " + ", ".join(refs)
        cases.append((f"new_failure_cluster · {title}", "failure" if code == REGRESSION else None, fclass, _xml_safe(f"{cnt} traces ({fclass}){suffix}")))
    return _render_junit("humax-pr-replay", f"humax-pr-replay ({agent_id})", f"humax.pr_replay.{agent_id}", cases)
