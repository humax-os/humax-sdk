"""Convert Phoenix, Arize AX, LangSmith, and Braintrust eval exports into ``humax.results/1``.

Offline, stdlib-only converters conforming to ``specs/results/v1/schema.json``: empty
exports are refused, unknown stays ``null``, execution errors and ungraded rows force
``evaluable: false`` / ``score: null``, and per-check scores map to ``/v1/experiments/upload``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .promptfoo import (
    ALLOWED_ROLES, OK, SCHEMA_VERSION, USAGE, _resolve_alias, _validate_datetime,
    _validate_evidence_class, _validate_k, _validate_optional_str,
    _validate_required_str, _validate_role, _validate_sha256, _validate_split,
)

REPORTED_CHECKS_KEY = "reported_checks_json"
_EVAL_COL_RE = re.compile(r"^eval\.(.+)\.(label|score|explanation|reason|passed|error)$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")
_THINKING_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL)
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_CSV_MAX_FIELD, _ROW_SCOPES = 10 * 1024 * 1024, frozenset({"all", "development", "held_out"})
_MISSING = frozenset({"", "none", "null", "nan", "na", "n/a"})
_POS_LABELS = frozenset("pass passed true yes correct factual relevant grounded helpful safe compliant good valid accurate non-toxic not_toxic non_toxic not-toxic not_hallucinated not-hallucinated supported qa_correct thumbs-up thumbs_up clean ok".split())
_NEG_LABELS = frozenset("fail failed false no incorrect hallucinated partially_hallucinated partially-hallucinated irrelevant unrelated ungrounded unhelpful unsafe harmful non_compliant non-compliant bad invalid inaccurate toxic unsupported qa_incorrect thumbs-down thumbs_down error".split())
_CLI_KEYS = tuple("agent_key split evidence_class model instruction_sha256 corpus_sha256 grader_set_sha256 k role configuration_id campaign_id candidate_id run_id created_at check pass_threshold invert_checks".split())
_COMMON: dict[str, tuple[str, ...]] = {
    "cid": ("case_id", "caseId", "id"), "in": ("input",), "out": ("output",),
    "trace": ("trace_id", "traceId", "span_id", "session_id", "id"), "model": ("model_id", "model_name", "model"),
    "tin": ("prompt_tokens", "input_tokens", "tokens_in"), "tout": ("completion_tokens", "output_tokens", "tokens_out"),
    "cost": ("cost_usd", "total_cost", "cost"), "ms": ("latency_ms", "latencyMs", "duration_ms"),
    "sec": ("duration", "latency", "latency_s"), "start": ("start_time",), "end": ("end_time",),
    "cap": ("capability", "metadata.capability"), "ts": ("created_at", "start_time", "timestamp", "end_time"),
}
_FMT_PATHS: dict[str, dict[str, tuple[str, ...]]] = {
    "phoenix": {
        "cid": ("case_id", "caseId", "row_id", "dataset_row_id", "example_id", "exampleId", "attributes.metadata.case_id", "attributes.case_id", "attributes.eval.case_id", "context.span_id", "span_id", "spanId"),
        "in": ("attributes.input.value", "input.value"), "out": ("attributes.output.value", "output.value"),
        "trace": ("context.trace_id", "trace_id", "traceId", "context.span_id", "span_id", "attributes.session.id"),
        "model": ("attributes.llm.model_name", "attributes.gen_ai.request.model", "attributes.gen_ai.response.model", "llm.model_name"),
        "tin": ("attributes.llm.token_count.prompt", "attributes.gen_ai.usage.input_tokens", "llm.token_count.prompt"),
        "tout": ("attributes.llm.token_count.completion", "attributes.gen_ai.usage.output_tokens", "llm.token_count.completion"),
        "cost": ("cost_usd", "attributes.llm.cost.total", "llm.cost.total"), "cap": ("capability", "attributes.capability", "attributes.metadata.capability"),
    },
    "langsmith": {
        "cid": ("case_id", "example_id", "reference_example_id", "metadata.case_id", "extra.metadata.case_id"), "in": ("inputs",), "out": ("outputs",),
        "model": ("extra.metadata.ls_model_name", "extra.metadata.model_name", "extra.invocation_params.model", "extra.invocation_params.model_name", "metadata.ls_model_name"),
        "tin": ("prompt_tokens", "input_tokens", "tokens_in", "usage_metadata.input_tokens"),
        "tout": ("completion_tokens", "output_tokens", "tokens_out", "usage_metadata.output_tokens"), "cap": ("capability", "metadata.capability", "extra.metadata.capability"),
    },
    "braintrust": {
        "cid": ("case_id", "dataset_record_id", "origin.id", "metadata.case_id", "span_id", "root_span_id"),
        "trace": ("root_span_id", "span_id", "trace_id"), "model": ("metadata.model", "metrics.model"),
        "tin": ("metrics.prompt_tokens", "metrics.input_tokens"), "tout": ("metrics.completion_tokens", "metrics.output_tokens"),
        "cost": ("metrics.estimated_cost", "metrics.cost"), "sec": ("metrics.duration",),
        "start": ("metrics.start",), "end": ("metrics.end",), "ts": ("created", "created_at", "metrics.start"),
    },
}

def add_convert_subparsers(conv: Any) -> None:
    """Register ``phoenix``, ``arize``, ``langsmith``, and ``braintrust`` under ``humax convert``."""
    opts = (
        (("--agent-key",), {"required": True}), (("--split",), {"required": True}), (("--evidence-class",), {"required": True}),
        (("--model", "--model-id"), {"dest": "model"}), (("--corpus-sha256", "--corpus-manifest-sha256"), {"dest": "corpus_sha256"}),
        (("--k",), {"type": int}), (("--role",), {"choices": sorted(ALLOWED_ROLES), "default": "candidate"}),
        (("--pass-threshold",), {"type": float, "default": 0.5}), (("--invert-check",), {"dest": "invert_checks", "action": "append", "default": None}),
    )
    for name in ("phoenix", "arize", "langsmith", "braintrust"):
        desc = f"Convert a {name} evaluation export into humax.results/1."
        p = conv.add_parser(name, help=desc, description=f"{desc} Runs offline and sends nothing.")
        p.add_argument("input", help=f"Path to the {name} export file.")
        p.add_argument("-o", "--output", help="Write converted JSON to this path instead of stdout.")
        for flags, kw in (*opts, *((([f], {})) for f in "--instruction-sha256 --grader-set-sha256 --configuration-id --campaign-id --candidate-id --run-id --created-at --check".split())):
            p.add_argument(*flags, **kw)

def run(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    """Execute ``humax convert <phoenix|arize|langsmith|braintrust>``."""
    kw = {k: getattr(args, k) for k in _CLI_KEYS}
    try:
        if args.command in ("phoenix", "arize"):
            doc = convert_arize_phoenix_file(args.input, args.output, source_format=args.command, **kw)
        elif (fn := {"langsmith": convert_langsmith_file, "braintrust": convert_braintrust_file}.get(args.command)):
            doc = fn(args.input, args.output, **kw)
        else:
            raise ValueError(f"Unsupported convert command {args.command!r}.")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        msg = f"{exc.filename or args.output or args.input} could not be accessed: {exc.strerror}." if isinstance(exc, OSError) else str(exc)
        print(f"Error: {msg}", file=err)
        return USAGE
    if args.output is None:
        print(json.dumps(doc, indent=2, allow_nan=False), file=out)
    return OK

def _convert_file(inp: str | Path, out: str | Path | None, allow_csv: bool, fn: Callable[..., dict[str, Any]], kw: dict[str, Any]) -> dict[str, Any]:
    doc = fn(_load_export_file(Path(inp), allow_csv=allow_csv), **kw)
    if out is not None:
        Path(out).write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return doc

def convert_arize_phoenix_export(raw: dict[str, Any] | list[Any], *, agent_key: str, split: str, evidence_class: str, source_format: str = "phoenix", **options: Any) -> dict[str, Any]:
    """Convert Phoenix or Arize AX span-eval table rows or span annotations into ``humax.results/1``."""
    return _convert(raw, _validate_required_str(source_format, "source_format"), _extract_phoenix, ("run_id", "experiment_id", "eval_id", "project_name"), ("created_at", "timestamp"), agent_key=agent_key, split=split, evidence_class=evidence_class, **options)

def convert_arize_phoenix_file(input_path: str | Path, output_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
    return _convert_file(input_path, output_path, True, convert_arize_phoenix_export, kwargs)

def convert_langsmith_export(raw: dict[str, Any] | list[Any], *, agent_key: str, split: str, evidence_class: str, **options: Any) -> dict[str, Any]:
    """Convert a LangSmith experiment runs export into ``humax.results/1``."""
    return _convert(raw, "langsmith", lambda d, thr, inv: [_parse_langsmith_row(r, i, thr, inv) for i, r in enumerate(_extract_list(d, ("runs", "results", "data", "records"), "LangSmith"))], ("experiment_id", "session_id", "session_name", "run_id"), ("created_at", "start_time", "timestamp"), agent_key=agent_key, split=split, evidence_class=evidence_class, **options)

def convert_langsmith_file(input_path: str | Path, output_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
    return _convert_file(input_path, output_path, False, convert_langsmith_export, kwargs)

def convert_braintrust_export(raw: dict[str, Any] | list[Any], *, agent_key: str, split: str, evidence_class: str, **options: Any) -> dict[str, Any]:
    """Convert a Braintrust experiment export into ``humax.results/1``."""
    return _convert(raw, "braintrust", _extract_braintrust, ("experiment_id", "id", "run_id"), ("created_at", "created", "timestamp"), agent_key=agent_key, split=split, evidence_class=evidence_class, **options)

def convert_braintrust_file(input_path: str | Path, output_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
    return _convert_file(input_path, output_path, False, convert_braintrust_export, kwargs)

def extract_reported_checks(case: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Read per-check reported scores preserved on a ``humax.results/1`` case record."""
    enc = case["runtime"].get(REPORTED_CHECKS_KEY) if isinstance(case.get("runtime"), Mapping) else None
    parsed = _maybe_json(enc) if isinstance(enc, str) and enc.strip() else None
    return {k: v for k, v in parsed.items() if isinstance(k, str) and isinstance(v, dict)} if isinstance(parsed, dict) else {}

def results_v1_to_upload_payload(
    doc: Mapping[str, Any], *, dataset_id: str, dataset_version: int = 1, scorer_id_by_name: Mapping[str, str],
    name: str | None = None, agent_id: str | None = None, row_id_by_case_id: Mapping[str, str] | None = None,
    output_by_case_id: Mapping[str, Any] | None = None, default_output: Any = None, model: str | None = None,
    row_scope: str = "all", task_label: str | None = None, commit_sha: str | None = None, binary_label_score: bool = True,
) -> dict[str, Any]:
    """Map a ``humax.results/1`` document into a ``POST /v1/experiments/upload`` request payload."""
    _req(isinstance(doc, Mapping) and doc.get("schema") in (SCHEMA_VERSION, "aq.results/1"), "Expected a humax.results/1 document.")
    raw_cases = doc.get("cases")
    _req(isinstance(raw_cases, list) and 1 <= len(raw_cases) <= 5000 and all(isinstance(c, Mapping) for c in raw_cases), "Upload requires 1..5000 case objects.")
    _req(row_scope in _ROW_SCOPES, f"row_scope must be one of {sorted(_ROW_SCOPES)} (got {row_scope!r}).")
    _req(bool(scorer_id_by_name) and _is_int(dataset_version) and dataset_version >= 1, "Upload requires dataset_version >= 1 and non-empty scorer_id_by_name.")
    ds_id = _validate_required_str(dataset_id, "dataset_id")
    scorer_ids = list(dict.fromkeys(_validate_required_str(sid, "scorer_id") for sid in scorer_id_by_name.values()))
    _req(1 <= len(scorer_ids) <= 10, f"Upload requires between 1 and 10 unique scorers (got {len(scorer_ids)}).")
    run_meta = doc.get("run") if isinstance(doc.get("run"), Mapping) else {}
    run_k = run_meta.get("k")
    _req(run_k is None or (_is_int(run_k) and 1 <= run_k <= 5), f"Upload supports repeats between 1 and 5 (got k={run_k!r}).")
    results, models, fmts, seen_pairs, max_att = [], set(), set(), set(), 0
    for idx, case in enumerate(raw_cases):
        cid, att = case.get("case_id"), case.get("attempt", 0)
        _req(isinstance(cid, str) and bool(cid.strip()), f"Case at index {idx} is missing a valid case_id.")
        _req(_is_int(att) and 0 <= att <= 4, f"Case {cid!r} has invalid attempt {att!r} (upload allows 0..4).")
        _req(row_id_by_case_id is None or cid in row_id_by_case_id, f"Case {cid!r} is missing from row_id_by_case_id.")
        rid = str(row_id_by_case_id[cid]) if row_id_by_case_id is not None else cid
        _req((rid, att) not in seen_pairs, f"Duplicate upload result for row_id={rid!r}, attempt={att}.")
        seen_pairs.add((rid, att))
        max_att = max(max_att, att)
        rt = case.get("runtime") if isinstance(case.get("runtime"), Mapping) else {}
        if fmt := _clean_str(rt.get("source_format")):
            fmts.add(fmt)
        item: dict[str, Any] = {"row_id": rid, "attempt": att, **{tk: v for tk in ("tokens_in", "tokens_out") if _is_int(v := rt.get(tk)) and v >= 0}}
        if (cost := case.get("cost_usd")) is not None:
            cnum = _parse_float(cost, err=f"Case {cid!r} has invalid cost_usd {cost!r}.")
            _req(cnum is not None and math.isfinite(cnum) and 0.0 <= cnum <= 1_000_000.0, f"Case {cid!r} cost_usd {cost!r} must be in [0, 1000000].")
            item["cost_usd"] = cnum
        if (lat := case.get("latency_ms")) is not None:
            _req(_is_int(lat) and lat >= 0, f"Case {cid!r} has invalid latency_ms {lat!r}.")
            item["latency_ms"] = lat
        if (rm := _clean_str(rt.get("model_id"))) and _MODEL_ID_RE.fullmatch(rm):
            item["model"] = rm
            models.add(rm)
        if case.get("evaluable") is False or bool(_clean_str(case.get("error"))):
            item.update(status="error", error=(_clean_str(case.get("error")) or _clean_str(case.get("diagnosis")) or _clean_str(case.get("reason_code")) or "Non-evaluable external result")[:2000])
        else:
            out_val = output_by_case_id[cid] if output_by_case_id is not None and cid in output_by_case_id else (_maybe_json(rt["output"]) if "output" in rt else default_output)
            _req(_has_visible_output(out_val), f"Case {cid!r} has missing or blank output; pass output_by_case_id or default_output so uploaded scores are not blocked.")
            item.update(status="ok", output=_sanitize_json(out_val), **({"scores": scores} if (scores := _map_case_scores(case, scorer_id_by_name, binary_label_score)) else {}))
        results.append(item)
    repeats = max(run_k or 1, max_att + 1)
    _req(repeats <= 5, f"Upload supports repeats between 1 and 5 (got {repeats}).")
    src = next(iter(fmts)) if len(fmts) == 1 else "external"
    cand_model = _clean_str(model) or (next(iter(models)) if len(models) == 1 else (_clean_str(run_meta.get("model_id")) if not models else None))
    return {
        "name": _validate_required_str(name or f"Imported {src} eval ({run_meta.get('agent_key', 'agent')})", "name")[:200],
        "dataset_id": ds_id, "dataset_version": dataset_version, "scorer_ids": scorer_ids, "repeats": repeats,
        "row_scope": row_scope, "task_label": (task_label or f"import:{src}")[:200], "sdk_version": __version__, "results": results,
        **({"agent_id": _validate_required_str(agent_id, "agent_id")} if agent_id is not None else {}),
        **({"commit_sha": commit_sha} if commit_sha is not None else {}),
        **({"model": cand_model} if cand_model and _MODEL_ID_RE.fullmatch(cand_model) and (not models or models == {cand_model}) else {}),
    }

def _convert(
    raw: dict[str, Any] | list[Any], fmt: str, extractor: Callable[..., list[dict[str, Any]]],
    run_keys: tuple[str, ...], ts_keys: tuple[str, ...], *,
    agent_key: str, split: str, evidence_class: str, model: str | None = None, model_id: str | None = None,
    instruction_sha256: str | None = None, corpus_sha256: str | None = None, corpus_manifest_sha256: str | None = None,
    grader_set_sha256: str | None = None, k: int | None = None, role: str | None = "candidate",
    configuration_id: str | None = None, campaign_id: str | None = None, candidate_id: str | None = None,
    run_id: str | None = None, created_at: str | None = None, check: str | None = None,
    pass_threshold: float = 0.5, invert_checks: Iterable[str] | None = None,
) -> dict[str, Any]:
    rm, rc = _resolve_alias(model, model_id, "model", "model_id"), _resolve_alias(corpus_sha256, corpus_manifest_sha256, "corpus_sha256", "corpus_manifest_sha256")
    thr = _parse_float(pass_threshold, err=f"pass_threshold must be a finite number in [0.0, 1.0] (got {pass_threshold!r}).") if isinstance(pass_threshold, (int, float)) and not isinstance(pass_threshold, bool) else None
    _req(thr is not None and math.isfinite(thr) and 0.0 <= thr <= 1.0, f"pass_threshold must be a finite number in [0.0, 1.0] (got {pass_threshold!r}).")
    _req(not isinstance(invert_checks, (str, bytes)), "invert_checks must be an iterable of check names, not a string.")
    inv = frozenset(_validate_required_str(x, "invert_checks") for x in (invert_checks or ()))
    ident = {
        "agent_key": _validate_required_str(agent_key, "agent_key"), "split": _validate_split(split),
        "evidence_class": _validate_evidence_class(evidence_class), "role": _validate_role(role),
        "model_id": _validate_required_str(rm, "model_id") if rm is not None else None,
        "instruction_sha256": _validate_sha256(instruction_sha256, "instruction_sha256"),
        "corpus_manifest_sha256": _validate_sha256(rc, "corpus_manifest_sha256"),
        "grader_set_sha256": _validate_sha256(grader_set_sha256, "grader_set_sha256"),
        "k": _validate_k(k) if k is not None else None, "created_at": _validate_datetime(created_at, "created_at") if created_at is not None else None,
        **{n: _validate_optional_str(v, n) for n, v in (("configuration_id", configuration_id), ("campaign_id", campaign_id), ("candidate_id", candidate_id), ("run_id", run_id), ("check", check))},
    }
    _req(bool(items := extractor(raw, thr, inv)), f"{fmt} export contains no case results; humax.results/1 requires at least one case.")
    _req(ident["check"] is None or any(ident["check"] in it["checks"] for it in items), f"Check {ident['check']!r} was not found in any row of the {fmt} export.")
    eff_run = ident["run_id"] if ident["run_id"] is not None else (_first_str(raw, *run_keys) if isinstance(raw, Mapping) else None)
    eff_ts = ident["created_at"] if ident["created_at"] is not None else (next((t for tk in ts_keys if (t := _norm_ts(_get_nested(raw, tk)))), None) if isinstance(raw, Mapping) else None)
    seen: dict[str, int] = {}
    cases, models = [], set()
    for item in items:
        cid, checks, err_str = item["case_id"], item["checks"], item["error"]
        attempt = seen.get(cid, 0)
        seen[cid] = attempt + 1
        sel = [checks[ident["check"]]] if ident["check"] and ident["check"] in checks else ([] if ident["check"] else list(checks.values()))
        if err_str is not None or not sel or any(c.get("error") or c.get("passed") is None for c in sel):
            bad = [c for c in sel if c.get("error") or c.get("passed") is None]
            diag = err_str if err_str is not None else (_fmt_diag(bad) if bad else (f"Missing check {ident['check']!r}" if ident["check"] else "No evaluation checks present"))
            evaluable, passed, score, decision, status, rcode = False, False, None, "blocked", "incomplete", "not_evaluable"
        else:
            evaluable, sc = True, [c["score"] for c in sel if c["score"] is not None]
            passed, score = all(c["passed"] is True for c in sel), (sum(sc) / len(sc)) if sc else None
            diag, decision, status, rcode = (_fmt_diag([c for c in sel if c["passed"] is False] or sel) or None), ("pass" if passed else "fail"), "completed", None
        out_val = _sanitize_json(item["output"]) if item["output"] is not None else None
        rt: dict[str, Any] = {
            "source_format": fmt, **({"model_id": item["model_id"]} if item["model_id"] else {}),
            **{tk: item[tk] for tk in ("tokens_in", "tokens_out") if item[tk] is not None},
            **({"output": out_val if isinstance(out_val, str) else json.dumps(out_val, ensure_ascii=False, default=str, allow_nan=False)} if out_val is not None else {}),
            **({REPORTED_CHECKS_KEY: json.dumps(checks, sort_keys=True, ensure_ascii=False, allow_nan=False)} if checks else {}),
        }
        if item["model_id"]:
            models.add(item["model_id"])
        ts = ident["created_at"] if ident["created_at"] is not None else (item["created_at"] or eff_ts)
        cases.append({
            "case_id": cid, "attempt": attempt, "split": ident["split"], "capability": item["capability"],
            "passed": passed, "score": score, "evaluable": evaluable, "execution_status": status, "decision": decision,
            "reason_code": rcode, "diagnosis": diag, "trace_ref": item["trace_ref"], "cost_usd": item["cost_usd"],
            "latency_ms": item["latency_ms"], "runtime": rt, **({"error": err_str} if err_str is not None else {}),
            **({"run_id": eff_run} if eff_run is not None else {}), **({"created_at": ts} if ts is not None else {}),
        })
    eff_model = ident["model_id"] or (next(iter(models)) if len(models) == 1 else None)
    run_obj = {
        "agent_key": ident["agent_key"], "split": ident["split"], "evidence_class": ident["evidence_class"],
        "k": ident["k"] if ident["k"] is not None else max(seen.values()), **({"model_id": eff_model} if eff_model is not None else {}),
        **{k: ident[k] for k in ("role", "configuration_id", "campaign_id", "candidate_id", "instruction_sha256", "corpus_manifest_sha256", "grader_set_sha256") if ident[k] is not None},
    }
    return {"schema": SCHEMA_VERSION, "run": run_obj, "cases": cases}

def _telemetry(row: dict[str, Any], idx: int, fmt: str) -> dict[str, Any]:
    def keys(f: str) -> tuple[str, ...]:
        return _FMT_PATHS[fmt].get(f, ()) + _COMMON[f]
    raw_in = _first_present(row, *keys("in"))
    in_t = None if raw_in is None else (raw_in if isinstance(raw_in, str) else json.dumps(_sanitize_json(raw_in), sort_keys=True, ensure_ascii=False, default=str, allow_nan=False))
    cid = _first_str(row, *keys("cid")) or (("input-" + hashlib.sha256(in_t.encode("utf-8")).hexdigest()[:16]) if in_t and in_t.strip() else f"case-{idx}")
    tin, tout = _non_neg_float(_first_present(row, *keys("tin"))), _non_neg_float(_first_present(row, *keys("tout")))
    return {
        "case_id": cid, "checks": {}, "error": None, "trace_ref": _first_str(row, *keys("trace")), "model_id": _first_str(row, *keys("model")),
        "output": next((v for p in keys("out") if (v := _clean_output(_get_nested(row, p))) is not None), None),
        "tokens_in": int(tin) if tin is not None and tin.is_integer() else None, "tokens_out": int(tout) if tout is not None and tout.is_integer() else None,
        "cost_usd": _non_neg_float(_first_present(row, *keys("cost"))), "latency_ms": _parse_latency_ms(row, keys("ms"), keys("sec"), keys("start"), keys("end")),
        "capability": _first_str(row, *keys("cap")), "created_at": next((t for p in keys("ts") if (t := _norm_ts(_get_nested(row, p)))), None),
    }

def _is_phoenix_ann(r: dict[str, Any]) -> bool:
    return (isinstance(r.get("name"), str) and bool(r["name"].strip()) and not any(isinstance(k, str) and _EVAL_COL_RE.fullmatch(k) for k in r)
            and not isinstance(r.get("eval"), dict) and not isinstance(r.get("evals"), dict)
            and ("result" in r or "annotator_kind" in r or any(isinstance(k, str) and k.startswith("result.") for k in r))
            and any(k in r for k in ("span_id", "spanId", "context.span_id", "case_id", "caseId", "trace_id", "traceId", "annotator_kind")))

def _extract_phoenix(raw: dict[str, Any] | list[Any], thr: float, inv: frozenset[str]) -> list[dict[str, Any]]:
    _req(isinstance(raw, (dict, list)), "Phoenix/Arize export must be a JSON object or array.")
    if isinstance(raw, dict) and isinstance(raw.get("annotations"), list):
        _req(raw.get("spans") is None or isinstance(raw.get("spans"), list), "Phoenix/Arize 'spans' must be a list of JSON objects.")
        return _parse_phoenix_annotations(raw["annotations"], raw.get("spans") or [], thr, inv)
    rows = _extract_list(raw, ("records", "spans", "rows", "results", "data"), "Phoenix/Arize")
    return _parse_phoenix_annotations(rows, [], thr, inv) if all(_is_phoenix_ann(r) for r in rows) else [_parse_phoenix_table_row(r, i, thr, inv) for i, r in enumerate(rows)]

def _parse_phoenix_annotations(annotations: list[Any], spans: list[Any], thr: float, inv: frozenset[str]) -> list[dict[str, Any]]:
    anns, sp_list = _require_dict_list(annotations, "Phoenix/Arize annotation"), _require_dict_list(spans, "Phoenix/Arize span")
    _req(bool(anns or sp_list), "Phoenix/Arize export contains no case results; humax.results/1 requires at least one case.")
    grouped = {f"span:{sid}" if (sid := _first_str(sp, "context.span_id", "span_id", "spanId", "id")) else f"span_idx:{i}": _parse_phoenix_table_row(sp, i, thr, inv) for i, sp in enumerate(sp_list)}
    for idx, ann in enumerate(anns):
        sid, ann_cid = _first_str(ann, "span_id", "spanId", "context.span_id"), _first_str(ann, "case_id", "caseId", "example_id", "row_id")
        gkey = f"span:{sid}" if sid else f"case:{ann_cid or _first_str(ann, 'trace_id', 'traceId', 'id') or f'idx-{idx}'}"
        item = grouped.setdefault(gkey, {**_telemetry({}, len(grouped), "phoenix"), "case_id": ann_cid or sid or _first_str(ann, "trace_id", "traceId", "id") or f"case-{idx}"})
        item.update(
            case_id=ann_cid or item["case_id"],
            trace_ref=item["trace_ref"] or _first_str(ann, "trace_id", "traceId", "span_id", "spanId", "context.span_id"),
            created_at=item["created_at"] or _norm_ts(_first_present(ann, "created_at", "timestamp")),
            model_id=item["model_id"] or _first_str(ann, "metadata.model_id", "metadata.model_name", "metadata.model", "model_id", "model"),
            output=_clean_output(_first_present(ann, "metadata.output", "output")) if item["output"] is None else item["output"],
        )
        cname = _clean_str(ann.get("name")) or "eval"
        _req(cname not in item["checks"], f"Duplicate Phoenix/Arize annotation check {cname!r} for {sid or item['case_id']!r}.")
        item["checks"][cname] = _build_check(cname, _first_present(ann, "result.score", "score"), _first_present(ann, "result.label", "label"), _first_present(ann, "result.passed", "passed"), _first_present(ann, "result.explanation", "result.reason", "explanation", "reason"), _first_present(ann, "error", "result.error"), item["case_id"], thr, allow_bool=False, invert=cname in inv)
    return list(grouped.values())

def _parse_phoenix_table_row(row: dict[str, Any], idx: int, thr: float, inv: frozenset[str]) -> dict[str, Any]:
    item, raw_checks = _telemetry(row, idx, "phoenix"), {}
    for k, v in row.items():
        if isinstance(k, str) and (m := _EVAL_COL_RE.fullmatch(k)):
            raw_checks.setdefault(m.group(1), {})[m.group(2)] = v
    for ck in ("eval", "evals"):
        for name, entry in (row.get(ck) if isinstance(row.get(ck), dict) else {}).items():
            if isinstance(name, str) and isinstance(entry, dict):
                raw_checks.setdefault(name, {}).update(entry)
    err, sc = _error_str(row.get("error")) or _first_str(row, "attributes.exception.message", "exception.message"), _first_present(row, "status_code", "status.code")
    sc_err = (_is_int(sc) and sc == 2) or (isinstance(sc, str) and sc.strip().upper() in ("ERROR", "STATUS_CODE_ERROR", "2"))
    return {
        **item,
        "checks": {n: _build_check(n, f.get("score"), f.get("label"), f.get("passed"), f.get("explanation") if f.get("explanation") is not None else f.get("reason"), f.get("error"), item["case_id"], thr, allow_bool=False, invert=n in inv) for n, f in raw_checks.items()},
        "error": err or ((_first_str(row, "status_message", "status.message") or "Span status ERROR") if sc_err else None),
    }

def _parse_langsmith_row(row: dict[str, Any], idx: int, thr: float, inv: frozenset[str]) -> dict[str, Any]:
    if isinstance(row.get("run"), dict):
        ex, rn = (row.get("example") if isinstance(row.get("example"), dict) else {}), row["run"]
        row = {**rn, **({"example_id": ex["id"]} if ex.get("id") else {}), **({"inputs": ex["inputs"]} if ex.get("inputs") else {}), **{k: row[k] for k in ("evaluation_results", "feedbacks", "feedback_results", "feedback_stats", "case_id", "example_id") if row.get(k)}}
    item, checks = _telemetry(row, idx, "langsmith"), {}
    for fb in (row.get("feedbacks") or row.get("feedback_results") or _get_nested(row, "evaluation_results.results") or ()):
        if isinstance(fb, dict) and (key := _clean_str(fb.get("key") or fb.get("name"))):
            val = fb.get("value")
            sc = fb.get("score") if fb.get("score") is not None else (val if isinstance(val, (bool, int, float)) else None)
            checks[key] = _build_check(key, sc, val if isinstance(val, str) else None, ((not val) if key in inv else val) if isinstance(val, bool) else fb.get("passed"), fb.get("comment") if fb.get("comment") is not None else fb.get("reason"), fb.get("error"), item["case_id"], thr, allow_bool=True, invert=key in inv)
    for key, st in (row.get("feedback_stats") if isinstance(row.get("feedback_stats"), dict) else {}).items():
        if isinstance(key, str) and key.strip() and key not in checks:
            d = st if isinstance(st, dict) else None
            val, vals, errs = (d.get("value"), d.get("values"), d.get("errors")) if d else (None, None, None)
            lbl = val if isinstance(val, str) else (next(iter(vals)) if isinstance(vals, dict) and len(vals) == 1 and isinstance(next(iter(vals)), str) else None)
            err_v = (d.get("error") or (f"{errs} evaluator error(s)" if _is_int(errs) and errs > 0 else None)) if d else None
            checks[key] = _build_check(key, (d["avg"] if d.get("avg") is not None else d.get("score")) if d else st, lbl, ((not val) if key in inv else val) if isinstance(val, bool) else None, (d.get("comment") or d.get("reason")) if d else None, err_v, item["case_id"], thr, allow_bool=True, invert=key in inv)
    return {**item, "checks": checks, "error": _error_str(row.get("error"))}

def _extract_braintrust(raw: dict[str, Any] | list[Any], thr: float, inv: frozenset[str]) -> list[dict[str, Any]]:
    rows = _extract_list(raw, ("events", "records", "results", "rows", "data"), "Braintrust")
    kinds = [(_clean_str(_get_nested(r, "span_attributes.type")) or "").lower() for r in rows]
    if "eval" not in kinds:
        return [_parse_braintrust_row(r, i, thr, inv) for i, r in enumerate(rows)]
    roll: dict[str, dict[str, Any]] = {}
    for r, k in zip(rows, kinds, strict=True):
        if k == "llm" and (rid := _first_str(r, "root_span_id", "trace_id")):
            t, acc = _telemetry(r, 0, "braintrust"), roll.setdefault(rid, {"tokens_in": None, "tokens_out": None, "cost_usd": None, "models": set(), "missing": set()})
            for tk in ("tokens_in", "tokens_out", "cost_usd"):
                if t[tk] is None:
                    acc["missing"].add(tk)
                else:
                    acc[tk] = (acc[tk] or 0) + t[tk]
            if t["model_id"]:
                acc["models"].add(t["model_id"])
    out = []
    for i, (r, k) in enumerate(zip(rows, kinds, strict=True)):
        if k == "eval":
            item = _parse_braintrust_row(r, i, thr, inv)
            if (rid := _first_str(r, "root_span_id", "span_id", "trace_id")) and (acc := roll.get(rid)):
                for tk in ("tokens_in", "tokens_out", "cost_usd"):
                    item[tk] = acc[tk] if item[tk] is None and tk not in acc["missing"] and acc[tk] is not None else item[tk]
                item["model_id"] = next(iter(acc["models"])) if item["model_id"] is None and len(acc["models"]) == 1 else item["model_id"]
            out.append(item)
    return out

def _parse_braintrust_row(row: dict[str, Any], idx: int, thr: float, inv: frozenset[str]) -> dict[str, Any]:
    item, smeta, checks = _telemetry(row, idx, "braintrust"), (row.get("score_metadata") if isinstance(row.get("score_metadata"), dict) else {}), {}
    for name, val in (row.get("scores") if isinstance(row.get("scores"), dict) else {}).items():
        if isinstance(name, str) and name.strip():
            ex, d = (smeta.get(name) if isinstance(smeta.get(name), dict) else {}), (val if isinstance(val, dict) else None)
            checks[name] = _build_check(name, d.get("score") if d else val, d.get("label") if d else None, d.get("passed") if d else None, (d.get("rationale") or d.get("reason") or d.get("explanation") or ex.get("rationale")) if d else (ex.get("rationale") or ex.get("reason")), d.get("error") if d else None, item["case_id"], thr, allow_bool=True, invert=name in inv)
    return {**item, "checks": checks, "error": _error_str(row.get("error"))}

def _build_check(name: str, score: Any, label: Any, passed: Any, reason: Any, error: Any, cid: str, thr: float, *, allow_bool: bool, invert: bool) -> dict[str, Any]:
    clabel, creason, cerr = _clean_str(label), _clean_str(reason), _error_str(error)
    pscore, bpass = _parse_score(score, cid, name, allow_bool)
    if invert:
        pscore, bpass = (round(1.0 - pscore, 12) if pscore is not None else None), ((not bpass) if bpass is not None else None)
    arg_pass = passed if isinstance(passed, bool) else (lo in ("true", "yes", "1") if isinstance(passed, str) and (lo := passed.strip().lower()) in ("true", "yes", "1", "false", "no", "0") else None)
    lbl_pass = (True if clabel.lower() in _POS_LABELS else (False if clabel.lower() in _NEG_LABELS else None)) if clabel is not None else None
    _req(cerr is not None or pscore is None or lbl_pass is None or not ((lbl_pass is False and pscore >= thr) or (lbl_pass is True and pscore < thr)),
         f"Case {cid!r} check {name!r} has conflicting label {clabel!r} and score {pscore!r} (threshold {thr:g}); pass --invert-check {name} or invert_checks=[{name!r}] if higher scores mean failure.")
    explicit = arg_pass if arg_pass is not None else (bpass if bpass is not None else lbl_pass)
    ppass = explicit if explicit is not None else ((pscore >= thr) if pscore is not None else None)
    return {"name": name, "score": None if cerr else pscore, "passed": False if cerr else ppass, "label": clabel, "reason": creason,
            **({"explicit_passed": explicit} if not cerr and explicit is not None else {}), **({"error": cerr} if cerr else {})}

def _map_case_scores(case: Mapping[str, Any], scorer_id_by_name: Mapping[str, str], binary_label_score: bool) -> dict[str, dict[str, Any]]:
    checks = extract_reported_checks(case)
    if not checks and len(scorer_id_by_name) == 1 and case.get("score") is not None:
        return {next(iter(scorer_id_by_name.values())): {"score": case["score"], "passed": bool(case.get("passed")), **({"reason": str(case["diagnosis"])[:2000]} if _clean_str(case.get("diagnosis")) else {})}}
    out: dict[str, dict[str, Any]] = {}
    for cname, sid in scorer_id_by_name.items():
        if not (chk := checks.get(cname)):
            continue
        if chk.get("error"):
            out[sid] = {"error": str(chk["error"])[:500]}
            continue
        reason = " — ".join(p for p in (f"Label: {chk['label']}" if chk.get("label") else None, chk.get("reason")) if p)[:2000] or None
        epass = chk.get("explicit_passed") if isinstance(chk.get("explicit_passed"), bool) else None
        sval = float(chk["score"]) if chk.get("score") is not None else ((1.0 if chk["passed"] else 0.0) if binary_label_score and isinstance(chk.get("passed"), bool) else None)
        if sval is not None:
            out[sid] = {"score": sval, **({"passed": epass} if epass is not None else {}), **({"reason": reason} if reason else {})}
    return out

def _load_export_file(path: Path, *, allow_csv: bool) -> dict[str, Any] | list[Any]:
    text, suffix = path.read_text(encoding="utf-8-sig"), path.suffix.lower()
    if allow_csv and suffix == ".csv":
        old = csv.field_size_limit()
        try:
            csv.field_size_limit(max(old, _CSV_MAX_FIELD))
            reader = csv.DictReader(io.StringIO(text))
            _req(bool(reader.fieldnames) and any(f and f.strip() for f in reader.fieldnames), f"{path} has no CSV header columns.")
            rows = list(reader)
        except csv.Error as exc:
            raise ValueError(f"{path} is not valid CSV: {exc}.") from exc
        finally:
            csv.field_size_limit(old)
        _req(all(None not in r for r in rows), f"{path} has extra columns beyond the CSV header.")
        return rows
    def _parse_jsonl() -> list[dict[str, Any]]:
        rows = []
        for n, ln in enumerate(text.splitlines(), 1):
            if s := ln.strip():
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} line {n} is not valid JSON: {exc.msg}.") from exc
                _req(isinstance(obj, dict), f"{path} line {n} must be a JSON object.")
                rows.append(obj)
        return rows
    if suffix in (".jsonl", ".ndjson"):
        return _parse_jsonl()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        if text.lstrip().startswith("{") and len([ln for ln in text.splitlines() if ln.strip()]) > 1:
            try:
                return _parse_jsonl()
            except ValueError:
                pass
        raise ValueError(f"{path} is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno}).") from exc

def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)

def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)

def _require_dict_list(seq: list[Any], label: str) -> list[dict[str, Any]]:
    for i, item in enumerate(seq):
        _req(isinstance(item, dict), f"{label} entry {i} must be a JSON object.")
    return seq

def _extract_list(raw: dict[str, Any] | list[Any], keys: tuple[str, ...], label: str) -> list[dict[str, Any]]:
    _req(isinstance(raw, (list, dict)), f"{label} export must be a JSON object or array.")
    rows = _require_dict_list(raw if isinstance(raw, list) else next((raw[k] for k in keys if isinstance(raw.get(k), list)), []), f"{label} export")
    _req(bool(rows), f"{label} export contains no case results; humax.results/1 requires at least one case.")
    return rows

def _fmt_diag(checks: list[dict[str, Any]]) -> str:
    return "; ".join(f"[{'error' if c.get('error') else ('pass' if c.get('passed') is True else ('fail' if c.get('passed') is False else 'ungraded'))}] {c['name']}" + (f": {d}" if (d := c.get("error") or c.get("reason") or c.get("label")) else "") for c in checks)

def _sanitize_json(v: Any) -> Any:
    return (None if not math.isfinite(v) else v) if isinstance(v, float) else ([_sanitize_json(x) for x in v] if isinstance(v, list) else ({str(k): _sanitize_json(val) for k, val in v.items()} if isinstance(v, dict) else v))

def _clean_output(v: Any) -> Any:
    return None if (v is None or (isinstance(v, float) and not math.isfinite(v)) or (isinstance(v, str) and (not v.strip() or v.strip().lower() == "nan"))) else v

def _has_visible_output(v: Any) -> bool:
    return False if v is None else (bool(re.search(r"\S", _THINKING_RE.sub(" ", v))) if isinstance(v, str) else (any(isinstance(m, dict) and isinstance(m.get("content"), str) and _has_visible_output(m["content"]) for m in v["messages"]) if isinstance(v, dict) and isinstance(v.get("messages"), list) else True))

def _maybe_json(v: Any) -> Any:
    try:
        return json.loads(v) if isinstance(v, str) and v.lstrip()[:1] in ("{", "[") else v
    except ValueError:
        return v

def _get_nested(row: Mapping[str, Any], path: str) -> Any:
    if path in row:
        return row[path]
    cur, parts = row, path.split(".")
    for i, part in enumerate(parts):
        if not isinstance(cur, Mapping):
            return None
        if (rest := ".".join(parts[i:])) in cur:
            return cur[rest]
        cur = cur.get(part)
    return cur

def _first_present(row: Mapping[str, Any], *paths: str) -> Any:
    return next((v for p in paths if (v := _get_nested(row, p)) is not None and not (isinstance(v, str) and v.strip().lower() in _MISSING)), None)

def _clean_str(v: Any) -> str | None:
    return None if not isinstance(v, str) or (t := v.strip()).lower() in _MISSING else t

def _first_str(row: Mapping[str, Any], *paths: str) -> str | None:
    return next((c if (c := _clean_str(v := _get_nested(row, p))) is not None else str(v) for p in paths if _clean_str(v := _get_nested(row, p)) is not None or _is_int(v) or (isinstance(v, float) and math.isfinite(v))), None)

def _error_str(v: Any) -> str | None:
    return _clean_str(v) if isinstance(v, str) else ((_clean_str(v.get("message")) or json.dumps(_sanitize_json(v), sort_keys=True, ensure_ascii=False, allow_nan=False)) if isinstance(v, dict) and v else None)

def _parse_float(v: Any, *, err: str | None = None) -> float | None:
    if v is None or (isinstance(v, str) and v.strip().lower() in _MISSING):
        return None
    try:
        _req(not isinstance(v, bool) and isinstance(v, (int, float, str)), err or "")
        return None if math.isnan(num := float(v.strip() if isinstance(v, str) else v)) else num
    except (ValueError, OverflowError) as exc:
        if err:
            raise ValueError(err) from exc
        return None

def _non_neg_float(v: Any) -> float | None:
    return num if (num := _parse_float(v)) is not None and math.isfinite(num) and num >= 0.0 else None

def _parse_score(val: Any, cid: str, cname: str, allow_bool: bool) -> tuple[float | None, bool | None]:
    if isinstance(val, bool) and allow_bool:
        return (1.0 if val else 0.0), val
    num = _parse_float(val, err=f"Case {cid!r} check {cname!r} has non-numeric score {val!r}.")
    _req(num is None or (math.isfinite(num) and 0.0 <= num <= 1.0), f"Case {cid!r} check {cname!r} has score {num!r} outside the valid [0.0, 1.0] range.")
    return num, None

def _epoch_ns(v: Any) -> int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int) or (isinstance(v, str) and v.strip().isdigit()):
        iv = int(v)
        return None if iv <= 0 else (iv if iv >= 10**17 else (iv * 1_000 if iv >= 10**14 else (iv * 1_000_000 if iv >= 10**11 else iv * 1_000_000_000)))
    if (num := _non_neg_float(v)) is not None and num > 0:
        return round(num) if num >= 1e17 else (round(num * 1e3) if num >= 1e14 else (round(num * 1e6) if num >= 1e11 else round(num * 1e9)))
    if isinstance(v, str) and v.strip():
        try:
            delta = (dt if (dt := datetime.fromisoformat(v.strip())).tzinfo is not None else dt.replace(tzinfo=timezone.utc)) - _EPOCH_UTC
            return ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1_000
        except ValueError:
            return None
    return None

def _norm_ts(v: Any) -> str | None:
    if isinstance(v, str) and (s := v.strip()):
        try:
            return (dt if (dt := datetime.fromisoformat(s)).tzinfo is not None else dt.replace(tzinfo=timezone.utc)).isoformat()
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp(ns / 1_000_000_000, tz=timezone.utc).isoformat() if (ns := _epoch_ns(v)) is not None else None
    except (OverflowError, OSError, ValueError):
        return None

def _parse_latency_ms(row: Mapping[str, Any], ms_k: tuple[str, ...], sec_k: tuple[str, ...], s_k: tuple[str, ...], e_k: tuple[str, ...]) -> int | None:
    if (ms := _non_neg_float(_first_present(row, *ms_k))) is not None:
        return int(ms)
    if (sec := _non_neg_float(_first_present(row, *sec_k))) is not None:
        return int(round(sec * 1000.0))
    s, e = _epoch_ns(_first_present(row, *s_k)), _epoch_ns(_first_present(row, *e_k))
    return (e - s + 500_000) // 1_000_000 if s is not None and e is not None and e >= s else None
