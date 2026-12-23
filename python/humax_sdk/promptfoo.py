"""Convert promptfoo evaluation JSON into the open ``humax.results/1`` format.

    humax convert promptfoo results.json --agent-key my-agent \\
        --split selection --evidence-class development --output results-v1.json

Everything runs offline using the Python standard library only. Nothing is sent
anywhere. Output conforms to ``specs/results/v1/schema.json``:

- Non-empty results: empty promptfoo exports are refused.
- Non-evaluable separation: provider failures (``failureReason == 2``), harness
  timeouts (``response.metadata.harnessTimeout``), execution errors, and
  conflicting provider runtime observations become ``evaluable: false``,
  ``passed: false``, ``decision: "blocked"``, and ``execution_status: "incomplete"``.
- Execution errors never fabricate scores: a non-empty ``error`` forces
  ``score: null``, except on a wrong answer.
- A wrong answer stays a wrong answer: promptfoo also writes the reason of a
  failed check into ``error``. ``failureReason == 1`` marks that case, so the row
  counts as a fail with its score, and the reason goes to ``diagnosis``. When the
  model that grades failed itself, nothing was graded and the row stays blocked.
  Only promptfoo 0.121.7 and newer mark that. In a file that does not name such a
  version, every row with an ``error`` stays blocked.
- Unknown is ``null``, never ``0``: missing ``score``, ``cost_usd``, and
  ``latency_ms`` stay ``null``.
- Observed runtime identity only: ``runtime`` reads only ``response`` and
  ``providerResponse`` (never declared ``testCase.vars`` / ``testCase.metadata``).

Exit codes: ``0`` on success, ``2`` on invalid arguments, unreadable files,
malformed JSON, or schema/identity validation errors.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, TextIO

SCHEMA_VERSION = "humax.results/1"

ALLOWED_SPLITS = frozenset({
    "train",
    "selection",
    "validation",
    "development",
    "held_out",
    "locked_test",
    "confirm",
})
_CONFIRM_SPLIT_RE = re.compile(r"^confirm-[0-9]+$")

ALLOWED_EVIDENCE_CLASSES = frozenset({
    "development",
    "formal",
    "live",
    "historical",
    "synthetic",
    "fixture",
    "unattested",
})

ALLOWED_ROLES = frozenset({"baseline", "candidate"})
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

_IDENTITY_KEYS = (
    "instruction_sha256",
    "image_digest",
    "config_hash",
    "candidate_id",
    "model_id",
    "lane",
    "django_bedrockAgentId",
    "bedrockAgentId",
)

# promptfoo's own values of ``failureReason``: 0 none, 1 a check failed, 2 an error.
_CHECK_FAILED, _RUN_ERROR = 1, 2

# Since this version promptfoo marks a check whose grading model failed. Before it,
# such a row looks the same as a wrong answer.
_MARKS_GRADER_ERRORS_SINCE = (0, 121, 7)
_VERSION_RE = re.compile(r"^v?([0-9]+)\.([0-9]+)\.([0-9]+)")

# Explicit trace ids first, then the runtime session id, which locates the
# trace in the agent runtime's own observability.
_TRACE_REF_KEYS = ("trace_id", "traceId", "session_id", "sessionId")

OK, USAGE = 0, 2


def add_parser(sub: Any) -> Any:
    """Register ``humax convert promptfoo`` on the CLI parser and return its subparsers."""
    conv = sub.add_parser(
        "convert",
        help="Convert external evaluation outputs into Humax OS results/v1.",
    ).add_subparsers(dest="command", required=True)
    pf = conv.add_parser(
        "promptfoo",
        help="Convert a promptfoo results JSON file into humax.results/1.",
        description=(
            "Reads a promptfoo eval JSON export and writes a humax.results/1 "
            "document to stdout or --output. Runs offline and sends nothing."
        ),
    )
    pf.add_argument("input", help="Path to the promptfoo results JSON file.")
    pf.add_argument("-o", "--output", help="Write converted JSON to this path instead of stdout.")
    pf.add_argument("--agent-key", required=True, help="Stable identifier for the evaluated agent.")
    pf.add_argument(
        "--split",
        required=True,
        help="Evaluation split (train, selection, validation, development, held_out, locked_test, confirm, or confirm-<n>).",
    )
    pf.add_argument(
        "--evidence-class",
        required=True,
        help="Provenance class (development, formal, live, historical, synthetic, fixture, or unattested).",
    )
    pf.add_argument(
        "--model",
        "--model-id",
        dest="model",
        help="Evaluated model identifier. Extracted from promptfoo provider/runtime metadata when omitted.",
    )
    pf.add_argument(
        "--instruction-sha256",
        help="Lowercase 64-character hex SHA-256 digest of the system instruction or prompt.",
    )
    pf.add_argument(
        "--corpus-sha256",
        "--corpus-manifest-sha256",
        dest="corpus_sha256",
        help="Lowercase 64-character hex SHA-256 digest of the frozen evaluation corpus manifest.",
    )
    pf.add_argument(
        "--grader-set-sha256",
        help="Lowercase 64-character hex SHA-256 digest of the frozen grader set.",
    )
    pf.add_argument(
        "--k",
        type=int,
        help="Planned attempts per case (>= 1). Inferred from repeated case IDs when omitted.",
    )
    pf.add_argument(
        "--role",
        choices=sorted(ALLOWED_ROLES),
        default="candidate",
        help="Declared comparison role (baseline or candidate). Default: candidate.",
    )
    pf.add_argument("--configuration-id", help="Saved configuration identifier or content hash.")
    pf.add_argument("--campaign-id", help="Qualification campaign identifier.")
    pf.add_argument("--candidate-id", help="Candidate identifier within a campaign.")
    pf.add_argument(
        "--run-id",
        help="Optional run identifier stamped on each case. Defaults to promptfoo evalId when present.",
    )
    pf.add_argument(
        "--created-at",
        help="Optional RFC 3339 / ISO 8601 UTC timestamp stamped on each case. Defaults to promptfoo timestamp when present.",
    )
    return conv


def convert_promptfoo_results(
    raw: dict[str, Any] | list[Any],
    *,
    agent_key: str,
    split: str,
    evidence_class: str,
    model: str | None = None,
    model_id: str | None = None,
    instruction_sha256: str | None = None,
    corpus_sha256: str | None = None,
    corpus_manifest_sha256: str | None = None,
    grader_set_sha256: str | None = None,
    k: int | None = None,
    role: str | None = "candidate",
    configuration_id: str | None = None,
    campaign_id: str | None = None,
    candidate_id: str | None = None,
    run_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Convert a parsed promptfoo results payload into a ``humax.results/1`` dict.

    Accepts promptfoo v2/v3 export objects (``{"results": {"results": [...]}}``),
    flat objects (``{"results": [...]}``), table exports
    (``{"table": {"body": [...]}}``), or a bare list of result objects.

    Raises ``ValueError`` with actionable guidance when required run identity
    fields are missing/invalid or when the promptfoo payload has no cases.
    """
    validated_agent_key = _validate_required_str(agent_key, "agent_key")
    validated_split = _validate_split(split)
    validated_evidence = _validate_evidence_class(evidence_class)
    validated_role = _validate_role(role)
    resolved_model = _resolve_alias(model, model_id, "model", "model_id")
    if resolved_model is not None:
        resolved_model = _validate_required_str(resolved_model, "model_id")
    resolved_corpus = _resolve_alias(
        corpus_sha256, corpus_manifest_sha256, "corpus_sha256", "corpus_manifest_sha256",
    )
    validated_instruction = _validate_sha256(instruction_sha256, "instruction_sha256")
    validated_corpus = _validate_sha256(resolved_corpus, "corpus_manifest_sha256")
    validated_grader = _validate_sha256(grader_set_sha256, "grader_set_sha256")
    validated_config_id = _validate_optional_str(configuration_id, "configuration_id")
    validated_campaign_id = _validate_optional_str(campaign_id, "campaign_id")
    validated_candidate_id = _validate_optional_str(candidate_id, "candidate_id")
    validated_run_id = _validate_optional_str(run_id, "run_id")
    validated_created_at = _validate_datetime(created_at, "created_at") if created_at is not None else None
    if k is not None:
        validated_k: int | None = _validate_k(k)
    else:
        validated_k = None

    rows = _extract_result_rows(raw)
    dict_rows = [row for row in rows if isinstance(row, dict)]
    if not dict_rows:
        raise ValueError(
            "Promptfoo results contain no case results; humax.results/1 requires at least one case."
        )

    effective_run_id = validated_run_id if validated_run_id is not None else _extract_run_id(raw)
    effective_created_at = (
        validated_created_at if validated_created_at is not None else _extract_created_at(raw)
    )

    grader_errors_marked = _marks_grader_errors(raw)
    seen_attempts: dict[str, int] = {}
    cases: list[dict[str, Any]] = []
    for index, row in enumerate(dict_rows):
        case_id = _case_id(row, fallback=f"case-{index}")
        attempt = seen_attempts.get(case_id, 0)
        seen_attempts[case_id] = attempt + 1
        cases.append(
            _convert_row(
                row,
                case_id=case_id,
                attempt=attempt,
                split=validated_split,
                run_id=effective_run_id,
                created_at=effective_created_at,
                grader_errors_marked=grader_errors_marked,
            )
        )

    inferred_k = max(seen_attempts.values())
    effective_k = validated_k if validated_k is not None else inferred_k
    effective_model = (
        resolved_model if resolved_model is not None else _extract_model_id(raw, dict_rows, cases)
    )

    run_obj: dict[str, Any] = {
        "agent_key": validated_agent_key,
        "split": validated_split,
        "evidence_class": validated_evidence,
        "k": effective_k,
    }
    if validated_role is not None:
        run_obj["role"] = validated_role
    if validated_config_id is not None:
        run_obj["configuration_id"] = validated_config_id
    if validated_campaign_id is not None:
        run_obj["campaign_id"] = validated_campaign_id
    if validated_candidate_id is not None:
        run_obj["candidate_id"] = validated_candidate_id
    if effective_model is not None:
        run_obj["model_id"] = effective_model
    if validated_instruction is not None:
        run_obj["instruction_sha256"] = validated_instruction
    if validated_corpus is not None:
        run_obj["corpus_manifest_sha256"] = validated_corpus
    if validated_grader is not None:
        run_obj["grader_set_sha256"] = validated_grader

    return {
        "schema": SCHEMA_VERSION,
        "run": run_obj,
        "cases": cases,
    }


def convert_promptfoo_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    agent_key: str,
    split: str,
    evidence_class: str,
    model: str | None = None,
    model_id: str | None = None,
    instruction_sha256: str | None = None,
    corpus_sha256: str | None = None,
    corpus_manifest_sha256: str | None = None,
    grader_set_sha256: str | None = None,
    k: int | None = None,
    role: str | None = "candidate",
    configuration_id: str | None = None,
    campaign_id: str | None = None,
    candidate_id: str | None = None,
    run_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Read a promptfoo JSON file, convert it to ``humax.results/1``, and optionally write it."""
    src = Path(input_path)
    raw_text = src.read_text(encoding="utf-8")
    try:
        raw_payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{src} is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno}).") from exc

    doc = convert_promptfoo_results(
        raw_payload,
        agent_key=agent_key,
        split=split,
        evidence_class=evidence_class,
        model=model,
        model_id=model_id,
        instruction_sha256=instruction_sha256,
        corpus_sha256=corpus_sha256,
        corpus_manifest_sha256=corpus_manifest_sha256,
        grader_set_sha256=grader_set_sha256,
        k=k,
        role=role,
        configuration_id=configuration_id,
        campaign_id=campaign_id,
        candidate_id=candidate_id,
        run_id=run_id,
        created_at=created_at,
    )
    if output_path is not None:
        Path(output_path).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def run(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    """Execute ``humax convert promptfoo``."""
    try:
        doc = convert_promptfoo_file(
            args.input,
            args.output,
            agent_key=args.agent_key,
            split=args.split,
            evidence_class=args.evidence_class,
            model=args.model,
            instruction_sha256=args.instruction_sha256,
            corpus_sha256=args.corpus_sha256,
            grader_set_sha256=args.grader_set_sha256,
            k=args.k,
            role=args.role,
            configuration_id=args.configuration_id,
            campaign_id=args.campaign_id,
            candidate_id=args.candidate_id,
            run_id=args.run_id,
            created_at=args.created_at,
        )
    except OSError as exc:
        target = exc.filename or args.output or args.input
        print(f"Error: {target} could not be accessed: {exc.strerror}.", file=err)
        return USAGE
    except (UnicodeDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=err)
        return USAGE

    if args.output is None:
        print(json.dumps(doc, indent=2), file=out)
    return OK


# ── Validation helpers ─────────────────────────────────────────────────────


def _validate_required_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _validate_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    return _validate_required_str(value, name)


def _resolve_alias(primary: str | None, alias: str | None, primary_name: str, alias_name: str) -> str | None:
    if primary is not None and alias is not None and primary != alias:
        raise ValueError(f"Pass either {primary_name} or {alias_name}, not conflicting values.")
    return primary if primary is not None else alias


def _validate_split(split: Any) -> str:
    if isinstance(split, str) and (split in ALLOWED_SPLITS or _CONFIRM_SPLIT_RE.fullmatch(split)):
        return split
    allowed = ", ".join(sorted(ALLOWED_SPLITS))
    raise ValueError(
        f"Invalid split {split!r}. Expected one of: {allowed}, or 'confirm-<n>' (for example 'confirm-1')."
    )


def _validate_evidence_class(evidence_class: Any) -> str:
    if isinstance(evidence_class, str) and evidence_class in ALLOWED_EVIDENCE_CLASSES:
        return evidence_class
    allowed = ", ".join(sorted(ALLOWED_EVIDENCE_CLASSES))
    raise ValueError(f"Invalid evidence_class {evidence_class!r}. Expected one of: {allowed}.")


def _validate_role(role: Any) -> str | None:
    if role is None:
        return None
    if isinstance(role, str) and role in ALLOWED_ROLES:
        return role
    raise ValueError(f"Invalid role {role!r}. Expected 'baseline', 'candidate', or None.")


def _validate_sha256(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _SHA256_HEX_RE.fullmatch(value):
        raise ValueError(
            f"{name} must be a 64-character lowercase hexadecimal SHA-256 digest (got {value!r})."
        )
    return value


def _validate_k(k: Any) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1 (got {k!r}).")
    return k


def _validate_datetime(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be an ISO 8601 / RFC 3339 timestamp with timezone (e.g. '2026-03-15T10:00:00Z').")
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a valid ISO 8601 / RFC 3339 timestamp with timezone (got {value!r})."
        ) from exc
    if parsed.tzinfo is None:
        raise ValueError(
            f"{name} must include a timezone offset or 'Z' (got {value!r})."
        )
    return text


# ── Promptfoo payload extraction ───────────────────────────────────────────


def _extract_result_rows(raw: dict[str, Any] | list[Any]) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, dict):
        raise ValueError("Promptfoo results must be a JSON object or array.")
    results = raw.get("results")
    if isinstance(results, list):
        return results
    if isinstance(results, dict):
        inner = results.get("results")
        if isinstance(inner, list):
            return inner
    table = raw.get("table")
    if isinstance(table, dict) and isinstance(table.get("body"), list):
        return table["body"]
    return []


def _extract_run_id(raw: dict[str, Any] | list[Any]) -> str | None:
    if not isinstance(raw, dict):
        return None
    for scope in (raw, raw.get("results")):
        if isinstance(scope, dict):
            val = scope.get("evalId")
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _marks_grader_errors(raw: dict[str, Any] | list[Any]) -> bool:
    """Whether the file names a promptfoo version that tells a failed grader from a wrong answer. Up to 0.117
    promptfoo set ``failureReason`` without its version in the file, so a file without one may be that old."""
    metadata = raw.get("metadata") if isinstance(raw, dict) else None
    version = metadata.get("promptfooVersion") if isinstance(metadata, dict) else None
    match = _VERSION_RE.match(version) if isinstance(version, str) else None
    return match is not None and tuple(map(int, match.groups())) >= _MARKS_GRADER_ERRORS_SINCE


def _extract_created_at(raw: dict[str, Any] | list[Any]) -> str | None:
    if not isinstance(raw, dict):
        return None
    for scope in (raw, raw.get("results")):
        if not isinstance(scope, dict):
            continue
        for key in ("timestamp", "createdAt"):
            normalized = _normalize_timestamp(scope.get(key))
            if normalized is not None:
                return normalized
    return None


def _normalize_timestamp(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        text = value.strip()
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.isoformat()
        if "T" in text or "t" in text:
            return text
        return parsed.isoformat()
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        seconds = value / 1000.0 if value > 1e12 else float(value)
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    return None


def _provider_id(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, dict):
        for key in ("id", "label"):
            val = value.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _extract_model_id(
    raw: dict[str, Any] | list[Any],
    rows: list[dict[str, Any]],
    cases: list[dict[str, Any]],
) -> str | None:
    # 1. Row-level provider ids (standard promptfoo v2/v3 export shape)
    row_providers = {pid for row in rows if (pid := _provider_id(row.get("provider"))) is not None}
    if len(row_providers) == 1:
        return next(iter(row_providers))

    # 2. Top-level results.prompts / config.providers
    if isinstance(raw, dict):
        results = raw.get("results")
        if isinstance(results, dict) and isinstance(results.get("prompts"), list):
            prompt_providers = {
                pid
                for p in results["prompts"]
                if isinstance(p, dict) and (pid := _provider_id(p.get("provider"))) is not None
            }
            if len(prompt_providers) == 1:
                return next(iter(prompt_providers))

        config = raw.get("config")
        if isinstance(config, dict) and isinstance(config.get("providers"), list):
            cfg_providers = {
                pid for p in config["providers"] if (pid := _provider_id(p)) is not None
            }
            if len(cfg_providers) == 1:
                return next(iter(cfg_providers))

    # 3. Observed provider runtime model_id when all observing rows agree
    observed_models = {
        m
        for case in cases
        if isinstance(case.get("runtime"), dict)
        and isinstance((m := case["runtime"].get("model_id")), str)
        and m.strip()
    }
    if len(observed_models) == 1:
        return next(iter(observed_models))

    return None


# ── Per-case conversion ────────────────────────────────────────────────────


def _convert_row(
    row: dict[str, Any],
    *,
    case_id: str,
    attempt: int,
    split: str,
    run_id: str | None,
    created_at: str | None,
    grader_errors_marked: bool,
) -> dict[str, Any]:
    error_text = _error(row)
    wrong_answer = grader_errors_marked and _is_wrong_answer(row)
    error_str = None if wrong_answer else error_text
    runtime_observed = _runtime(row)
    reason_code: str | None = None
    if runtime_observed is None:
        reason_code = "identity_mismatch"
    elif error_str is not None or not _evaluable(row):
        reason_code = "not_evaluable"

    evaluable = reason_code is None
    raw_passed = _passed(row)
    passed = raw_passed if evaluable else False
    decision = "blocked" if not evaluable else ("pass" if passed else "fail")
    execution_status = "completed" if evaluable else "incomplete"
    # Invariant: execution errors cannot fabricate scores; missing scores stay null.
    score = None if not evaluable else _score(row, case_id=case_id)

    record: dict[str, Any] = {
        "case_id": case_id,
        "attempt": attempt,
        "split": split,
        "capability": _capability(row),
        "passed": passed,
        "score": score,
        "evaluable": evaluable,
        "execution_status": execution_status,
        "decision": decision,
        "reason_code": reason_code,
        "diagnosis": _diagnosis(row, error_str=error_text),
        "trace_ref": _trace_ref(row),
        "cost_usd": _cost_usd(row),
        "latency_ms": _latency_ms(row),
        "runtime": runtime_observed or {},
    }
    if error_str is not None:
        record["error"] = error_str
    if run_id is not None:
        record["run_id"] = run_id
    if created_at is not None:
        record["created_at"] = created_at
    return record


def _case_id(row: dict[str, Any], *, fallback: str) -> str:
    """Resolve a stable, content-free case identifier matching promptfoo_adapter."""
    test_case = row.get("testCase") or row.get("test")
    if isinstance(test_case, dict):
        for scope in (test_case.get("vars"), test_case.get("metadata")):
            if isinstance(scope, dict):
                for key in ("case_id", "caseId", "id"):
                    val = scope.get(key)
                    if val is not None and str(val) != "":
                        return str(val)
    else:
        for key in ("case_id", "id"):
            val = row.get(key)
            if val is not None and str(val) != "":
                return str(val)
        test_case = {}
    if row.get("case_id") is not None and str(row["case_id"]) != "":
        return str(row["case_id"])
    description = test_case.get("description")
    if description:
        return "desc-" + hashlib.sha256(str(description).encode("utf-8")).hexdigest()[:16]
    if row.get("testIdx") is not None:
        return str(row["testIdx"])
    return fallback


def _is_wrong_answer(row: dict[str, Any]) -> bool:
    """A check failed on a real answer, so ``error`` holds the reason and not an execution error."""
    reason = row.get("failureReason")
    if isinstance(reason, bool) or reason != _CHECK_FAILED:
        return False
    if _passed(row) or not _evaluable(row) or _response_error(row) is not None:
        return False
    return not _grader_failed(row.get("gradingResult"))


def _grader_failed(grading: Any) -> bool:
    if not isinstance(grading, dict):
        return False
    metadata = grading.get("metadata")
    if isinstance(metadata, dict) and metadata.get("graderError") is True:
        return True
    components = grading.get("componentResults")
    return isinstance(components, list) and any(_grader_failed(c) for c in components)


def _error(row: dict[str, Any]) -> str | None:
    err = row.get("error")
    if isinstance(err, str) and err.strip():
        return err
    return _response_error(row)


def _response_error(row: dict[str, Any]) -> str | None:
    for field in ("response", "providerResponse"):
        response = row.get(field)
        if isinstance(response, dict):
            resp_err = response.get("error")
            if isinstance(resp_err, str) and resp_err.strip():
                return resp_err
    return None


def _evaluable(row: dict[str, Any]) -> bool:
    """Provider/timeout/harness failures are not product failures."""
    if row.get("failureReason") == _RUN_ERROR:
        return False
    for field in ("response", "providerResponse"):
        response = row.get(field)
        meta = response.get("metadata") if isinstance(response, dict) else None
        if isinstance(meta, dict) and meta.get("harnessTimeout") is True:
            return False
    return True


def _passed(row: dict[str, Any]) -> bool:
    if "success" in row and row["success"] is not None:
        return bool(row["success"])
    grading = row.get("gradingResult")
    if isinstance(grading, dict):
        if "pass" in grading and grading["pass"] is not None:
            return bool(grading["pass"])
        components = grading.get("componentResults")
        if isinstance(components, list) and components and all(isinstance(c, dict) and "pass" in c for c in components):
            return all(bool(c["pass"]) for c in components)
    if "pass" in row and row["pass"] is not None:
        return bool(row["pass"])
    score = row.get("score")
    if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
        return float(score) >= 1.0
    return False


def _score(row: dict[str, Any], *, case_id: str) -> float | None:
    """Return explicit numeric score in [0.0, 1.0], or None when ungraded (unknown-never-zero)."""
    candidates: list[Any] = []
    if "score" in row:
        candidates.append(row["score"])
    grading = row.get("gradingResult")
    if isinstance(grading, dict) and "score" in grading:
        candidates.append(grading["score"])

    for raw in candidates:
        if raw is None:
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Case {case_id!r} has non-numeric score {raw!r}.")
        val = float(raw)
        if not math.isfinite(val) or not 0.0 <= val <= 1.0:
            raise ValueError(f"Case {case_id!r} has score {val!r} outside the valid [0.0, 1.0] range.")
        return val
    return None


def _diagnosis(row: dict[str, Any], *, error_str: str | None) -> str | None:
    grading = row.get("gradingResult")
    if isinstance(grading, dict):
        reason = grading.get("reason")
        if isinstance(reason, str) and reason:
            return reason
        components = grading.get("componentResults")
        if isinstance(components, str) and components:
            return components
        if isinstance(components, list):
            summary = _format_component_results(components)
            if summary:
                return summary
    if error_str is not None:
        return error_str
    return None


def _format_component_results(components: list[Any]) -> str | None:
    entries = [c for c in components if isinstance(c, dict)]
    if not entries:
        return None
    failed = [c for c in entries if c.get("pass") is False]
    selected = failed or entries
    parts: list[str] = []
    for item in selected:
        status = "pass" if item.get("pass") else "fail"
        assertion = item.get("assertion")
        label = assertion.get("type") if isinstance(assertion, dict) and isinstance(assertion.get("type"), str) else None
        reason = item.get("reason") if isinstance(item.get("reason"), str) and item.get("reason") else None
        if label and reason:
            parts.append(f"[{status}] {label}: {reason}")
        elif reason:
            parts.append(f"[{status}] {reason}")
        elif label:
            parts.append(f"[{status}] {label}")
    return "; ".join(parts) if parts else None


def _identity_fields(blob: Any) -> dict[str, str]:
    if not isinstance(blob, dict):
        return {}
    out: dict[str, str] = {}
    for key in _IDENTITY_KEYS:
        val = blob.get(key)
        if val:
            out[key] = str(val)
    return out


def _runtime(row: dict[str, Any]) -> dict[str, str] | None:
    """Read observed provider identity only. Empty means unobserved; None means contradictory."""
    observed: dict[str, str] = {}
    for field in ("response", "providerResponse"):
        response = row.get(field)
        if not isinstance(response, dict):
            continue
        for source in (response, response.get("metadata")):
            for key, value in _identity_fields(source).items():
                if key in observed and observed[key] != value:
                    return None
                observed[key] = value
    return observed


def _trace_ref(row: dict[str, Any]) -> str | None:
    for blob in (row, row.get("metadata"), row.get("response"), row.get("providerResponse")):
        if not isinstance(blob, dict):
            continue
        for scope in (blob, blob.get("metadata")):
            if not isinstance(scope, dict):
                continue
            for key in _TRACE_REF_KEYS:
                val = scope.get(key)
                if isinstance(val, str) and val:
                    return val
    return None


def _capability(row: dict[str, Any]) -> str | None:
    test_case = row.get("testCase") or row.get("test")
    if isinstance(test_case, dict):
        for scope in (test_case.get("vars"), test_case.get("metadata")):
            if isinstance(scope, dict) and scope.get("capability"):
                return str(scope["capability"])
    return None


def _non_negative_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _cost_usd(row: dict[str, Any]) -> float | None:
    cost = _non_negative_number(row.get("cost"))
    if cost is not None:
        return cost
    response = row.get("response")
    if isinstance(response, dict):
        return _non_negative_number(response.get("cost"))
    return None


def _latency_ms(row: dict[str, Any]) -> int | None:
    raw = row.get("latencyMs")
    if raw is None:
        raw = row.get("latency_ms")
    num = _non_negative_number(raw)
    return int(num) if num is not None else None
