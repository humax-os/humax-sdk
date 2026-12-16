"""Tests for offline Phoenix, Arize AX, LangSmith, and Braintrust eval export converters."""
from __future__ import annotations

import importlib
import io
import json
import warnings
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

import humax_sdk
from humax_sdk import cli
from humax_sdk.eval_exports import (
    convert_arize_phoenix_export,
    convert_arize_phoenix_file,
    convert_braintrust_export,
    convert_braintrust_file,
    convert_langsmith_export,
    convert_langsmith_file,
    extract_reported_checks,
    results_v1_to_upload_payload,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _find_results_schema() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "specs/results/v1/schema.json"
        if candidate.is_file():
            return candidate
    raise AssertionError("Could not locate specs/results/v1/schema.json")


RESULTS_SCHEMA = json.loads(_find_results_schema().read_text(encoding="utf-8"))
RESULTS_VALIDATOR = Draft202012Validator(RESULTS_SCHEMA, format_checker=FormatChecker())


def _base_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "agent_key": "support-agent",
        "split": "selection",
        "evidence_class": "development",
        "instruction_sha256": SHA_A,
        "corpus_sha256": SHA_B,
        "grader_set_sha256": SHA_C,
    }
    kwargs.update(overrides)
    return kwargs


def _validate(doc: dict[str, Any]) -> None:
    RESULTS_VALIDATOR.validate(doc)


def test_top_level_exports_and_legacy_alias() -> None:
    expected = (
        "convert_arize_phoenix_export",
        "convert_arize_phoenix_file",
        "convert_langsmith_export",
        "convert_langsmith_file",
        "convert_braintrust_export",
        "convert_braintrust_file",
        "extract_reported_checks",
        "results_v1_to_upload_payload",
    )
    for name in expected:
        assert name in humax_sdk.__all__
        assert hasattr(humax_sdk, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert importlib.import_module("aq_sdk.eval_exports") is importlib.import_module("humax_sdk.eval_exports")


def test_phoenix_and_arize_span_eval_table_json_and_csv(tmp_path: Path) -> None:
    rows = [
        {
            "context.span_id": "span-001",
            "context.trace_id": "trace-aaa",
            "case_id": "q1",
            "attributes.llm.model_name": "gpt-4o-mini",
            "attributes.llm.token_count.prompt": 120,
            "attributes.llm.token_count.completion": 35,
            "attributes.input.value": "What is the refund policy?",
            "attributes.output.value": "Refunds are processed within 14 days.",
            "attributes.llm.cost.total": 0.0012,
            "start_time": "2026-03-15T10:00:00.000Z",
            "end_time": "2026-03-15T10:00:01.250Z",
            "eval.Hallucination.label": "factual",
            "eval.Hallucination.score": 1.0,
            "eval.Hallucination.explanation": "Grounded in policy document.",
            "eval.QA_Correctness.label": "correct",
            "eval.QA_Correctness.score": 0.9,
            "eval.QA_Correctness.explanation": "Accurate and concise.",
        },
        {
            "context.span_id": "span-002",
            "context.trace_id": "trace-bbb",
            "case_id": "q2",
            "attributes.llm.model_name": "gpt-4o-mini",
            "attributes.llm.token_count.prompt": float("nan"),
            "attributes.llm.token_count.completion": None,
            "attributes.input.value": "Can I cancel after shipping?",
            "attributes.output.value": "Yes, free anytime.",
            "eval.Hallucination.label": "hallucinated",
            "eval.Hallucination.score": 0.0,
            "eval.Hallucination.explanation": "Contradicts shipping policy.",
            "eval.QA_Correctness.label": "incorrect",
            "eval.QA_Correctness.score": float("nan"),
            "eval.QA_Correctness.explanation": "Missing return condition.",
        },
    ]

    doc = convert_arize_phoenix_export(rows, **_base_kwargs())
    _validate(doc)
    assert doc["schema"] == "humax.results/1"
    assert doc["run"]["model_id"] == "gpt-4o-mini"
    assert doc["run"]["k"] == 1
    assert len(doc["cases"]) == 2

    c1, c2 = doc["cases"]
    assert c1["case_id"] == "q1"
    assert c1["passed"] is True
    assert c1["score"] == pytest.approx(0.95)
    assert c1["evaluable"] is True
    assert c1["decision"] == "pass"
    assert c1["trace_ref"] == "trace-aaa"
    assert c1["cost_usd"] == pytest.approx(0.0012)
    assert c1["latency_ms"] == 1250
    assert c1["runtime"]["model_id"] == "gpt-4o-mini"
    assert c1["runtime"]["tokens_in"] == 120
    assert c1["runtime"]["tokens_out"] == 35
    assert c1["runtime"]["source_format"] == "phoenix"
    assert c1["runtime"]["output"] == "Refunds are processed within 14 days."

    checks1 = extract_reported_checks(c1)
    assert set(checks1) == {"Hallucination", "QA_Correctness"}
    assert checks1["Hallucination"]["score"] == 1.0
    assert checks1["Hallucination"]["passed"] is True
    assert checks1["Hallucination"]["label"] == "factual"
    assert checks1["Hallucination"]["reason"] == "Grounded in policy document."
    assert checks1["QA_Correctness"]["score"] == 0.9

    # Unknown telemetry & pandas NaN score stay null, never 0.
    assert c2["case_id"] == "q2"
    assert c2["passed"] is False
    assert c2["decision"] == "fail"
    assert c2["cost_usd"] is None
    assert c2["latency_ms"] is None
    assert "tokens_in" not in c2["runtime"]
    assert "tokens_out" not in c2["runtime"]
    checks2 = extract_reported_checks(c2)
    assert checks2["Hallucination"]["score"] == 0.0
    assert checks2["Hallucination"]["passed"] is False
    assert checks2["QA_Correctness"]["score"] is None
    assert checks2["QA_Correctness"]["passed"] is False
    assert checks2["QA_Correctness"]["label"] == "incorrect"

    # CSV export with empty cells and "NaN" behaves identically.
    csv_path = tmp_path / "arize_evals.csv"
    csv_path.write_text(
        "context.span_id,context.trace_id,case_id,attributes.llm.model_name,"
        "attributes.llm.token_count.prompt,attributes.llm.token_count.completion,"
        "attributes.output.value,attributes.llm.cost.total,latency_ms,"
        "eval.Hallucination.label,eval.Hallucination.score,eval.Hallucination.explanation\n"
        "s1,tr-1,q1,gpt-4o-mini,100,25,Refunds take 14 days.,0.001,420,factual,1.0,Supported\n"
        "s2,tr-2,q2,gpt-4o-mini,,,Unsupported claim.,NaN,,hallucinated,NaN,Fabricated fact\n",
        encoding="utf-8",
    )
    csv_doc = convert_arize_phoenix_file(csv_path, source_format="arize", **_base_kwargs())
    _validate(csv_doc)
    assert csv_doc["cases"][0]["runtime"]["source_format"] == "arize"
    assert csv_doc["cases"][0]["runtime"]["tokens_in"] == 100
    assert csv_doc["cases"][0]["latency_ms"] == 420
    assert csv_doc["cases"][1]["score"] is None
    assert csv_doc["cases"][1]["passed"] is False
    assert csv_doc["cases"][1]["cost_usd"] is None
    assert csv_doc["cases"][1]["latency_ms"] is None
    assert "tokens_in" not in csv_doc["cases"][1]["runtime"]


def test_phoenix_span_annotations_json_groups_by_span_and_joins_spans() -> None:
    payload = {
        "spans": [
            {
                "context.span_id": "sp-10",
                "context.trace_id": "tr-10",
                "case_id": "case-10",
                "attributes.llm.model_name": "claude-sonnet-4-5",
                "attributes.llm.token_count.prompt": 80,
                "attributes.llm.token_count.completion": 20,
                "attributes.output.value": "Order ORD-10 shipped.",
                "latency_ms": 610,
            }
        ],
        "annotations": [
            {
                "span_id": "sp-10",
                "trace_id": "tr-10",
                "name": "Hallucination",
                "annotator_kind": "LLM",
                "result": {"label": "factual", "score": 1.0, "explanation": "Matches order DB."},
                "created_at": "2026-03-15T11:00:00Z",
            },
            {
                "span_id": "sp-10",
                "trace_id": "tr-10",
                "name": "Tone",
                "annotator_kind": "LLM",
                "result": {"label": "helpful", "score": None, "explanation": "Polite answer."},
                "created_at": "2026-03-15T11:00:01Z",
            },
            {
                "span_id": "sp-20",
                "trace_id": "tr-20",
                "name": "Hallucination",
                "annotator_kind": "LLM",
                "result": {"label": "hallucinated", "score": None, "explanation": "Invented ETA."},
            },
        ],
    }

    doc = convert_arize_phoenix_export(payload, **_base_kwargs())
    _validate(doc)
    assert len(doc["cases"]) == 2
    by_id = {c["case_id"]: c for c in doc["cases"]}

    c10 = by_id["case-10"]
    assert c10["passed"] is True
    assert c10["score"] == 1.0
    assert c10["latency_ms"] == 610
    assert c10["runtime"]["model_id"] == "claude-sonnet-4-5"
    assert c10["runtime"]["tokens_in"] == 80
    assert c10["runtime"]["output"] == "Order ORD-10 shipped."
    checks10 = extract_reported_checks(c10)
    assert set(checks10) == {"Hallucination", "Tone"}
    assert checks10["Tone"]["score"] is None
    assert checks10["Tone"]["passed"] is True
    assert checks10["Tone"]["label"] == "helpful"

    c20 = by_id["sp-20"]
    assert c20["passed"] is False
    assert c20["score"] is None
    assert c20["decision"] == "fail"
    assert c20["trace_ref"] == "tr-20"
    assert extract_reported_checks(c20)["Hallucination"]["label"] == "hallucinated"

    # Label-only annotations map cleanly to 1.0 / 0.0 reported scores when uploaded.
    upload = results_v1_to_upload_payload(
        doc,
        dataset_id="00000000-0000-4000-8000-000000000001",
        scorer_id_by_name={"Hallucination": "sc-hall", "Tone": "sc-tone"},
        default_output="fallback",
    )
    up_by_id = {r["row_id"]: r for r in upload["results"]}
    assert up_by_id["case-10"]["scores"]["sc-tone"]["score"] == 1.0
    assert up_by_id["sp-20"]["scores"]["sc-hall"]["score"] == 0.0
    assert up_by_id["sp-20"]["scores"]["sc-hall"]["passed"] is False


def test_langsmith_experiment_export_json_and_jsonl(tmp_path: Path) -> None:
    payload = {
        "experiment_id": "ls-exp-42",
        "created_at": "2026-03-15T12:00:00Z",
        "runs": [
            {
                "id": "run-1",
                "example_id": "ex-1",
                "trace_id": "ls-tr-1",
                "inputs": {"question": "What is 2+2?"},
                "outputs": {"answer": "4"},
                "error": None,
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "total_tokens": 60,
                "total_cost": 0.0005,
                "latency": 0.75,
                "extra": {"metadata": {"ls_model_name": "claude-haiku-4-5"}},
                "feedbacks": [
                    {"key": "correctness", "score": 1.0, "value": "correct", "comment": "Exact answer"},
                    {"key": "conciseness", "score": 0.8, "comment": "Short and clear"},
                ],
            },
            {
                "id": "run-2",
                "example_id": "ex-2",
                "trace_id": "ls-tr-2",
                "inputs": {"question": "Explain policy"},
                "outputs": None,
                "error": "TimeoutError: provider timed out",
                "prompt_tokens": 50,
                "completion_tokens": 0,
                "total_cost": 0.0002,
                "latency": 30.0,
                "extra": {"metadata": {"ls_model_name": "claude-haiku-4-5"}},
                "feedbacks": [{"key": "correctness", "score": 0.0, "comment": "Errored"}],
            },
            {
                "id": "run-3",
                "example_id": "ex-3",
                "inputs": {"question": "Hours?"},
                "outputs": {"answer": "9am-5pm"},
                "feedback_stats": {"correctness": {"avg": 0.6, "n": 1}},
            },
        ],
    }

    doc = convert_langsmith_export(payload, **_base_kwargs())
    _validate(doc)
    assert doc["run"]["model_id"] == "claude-haiku-4-5"
    assert len(doc["cases"]) == 3
    by_id = {c["case_id"]: c for c in doc["cases"]}

    c1 = by_id["ex-1"]
    assert c1["passed"] is True
    assert c1["score"] == pytest.approx(0.9)
    assert c1["cost_usd"] == pytest.approx(0.0005)
    assert c1["latency_ms"] == 750
    assert c1["run_id"] == "ls-exp-42"
    assert c1["runtime"]["tokens_in"] == 50
    assert c1["runtime"]["tokens_out"] == 10
    assert c1["runtime"]["source_format"] == "langsmith"
    assert extract_reported_checks(c1)["correctness"]["reason"] == "Exact answer"

    # Execution error forces evaluable=False, passed=False, score=None, blocked, incomplete.
    c2 = by_id["ex-2"]
    assert c2["evaluable"] is False
    assert c2["passed"] is False
    assert c2["score"] is None
    assert c2["decision"] == "blocked"
    assert c2["execution_status"] == "incomplete"
    assert c2["reason_code"] == "not_evaluable"
    assert c2["error"] == "TimeoutError: provider timed out"
    assert c2["cost_usd"] == pytest.approx(0.0002)

    # feedback_stats fallback + unknown telemetry stays null.
    c3 = by_id["ex-3"]
    assert c3["score"] == pytest.approx(0.6)
    assert c3["passed"] is True
    assert c3["cost_usd"] is None
    assert c3["latency_ms"] is None
    assert "tokens_in" not in c3["runtime"]

    # JSONL file support
    jsonl_path = tmp_path / "langsmith.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in payload["runs"]) + "\n", encoding="utf-8")
    jsonl_doc = convert_langsmith_file(jsonl_path, **_base_kwargs())
    _validate(jsonl_doc)
    assert len(jsonl_doc["cases"]) == 3


def test_braintrust_experiment_export_json_and_jsonl(tmp_path: Path) -> None:
    payload = {
        "events": [
            {
                "id": "ev-1",
                "span_id": "bt-sp-1",
                "root_span_id": "bt-root-1",
                "input": "Refund deadline?",
                "output": "14 days from delivery.",
                "expected": "14 days",
                "scores": {"Factuality": 0.9, "ExactMatch": True},
                "metrics": {
                    "prompt_tokens": 90,
                    "completion_tokens": 18,
                    "estimated_cost": 0.0009,
                    "duration": 1.15,
                },
                "metadata": {"case_id": "bt-1", "model": "claude-sonnet-4-5", "capability": "returns"},
                "created": "2026-03-15T13:00:00Z",
            },
            {
                "id": "ev-2",
                "span_id": "bt-sp-2",
                "root_span_id": "bt-root-2",
                "input": "Shipping fee?",
                "output": "Always $50.",
                "expected": "Free over $50",
                "scores": {"Factuality": 0.1, "ExactMatch": False},
                "metrics": {"prompt_tokens": 70, "completion_tokens": 12},
                "metadata": {"case_id": "bt-2", "model": "claude-sonnet-4-5"},
            },
            {
                "id": "ev-3",
                "span_id": "bt-sp-3",
                "input": "Broken tool",
                "error": "RuntimeError: downstream 502",
                "scores": {"Factuality": 0.0},
                "metadata": {"case_id": "bt-3", "model": "claude-sonnet-4-5"},
            },
            {
                "id": "ev-4",
                "span_id": "bt-sp-4",
                "input": "Partially graded",
                "output": "Answer text",
                "scores": {"Factuality": 0.9, "OptionalCheck": None},
                "metadata": {"case_id": "bt-4", "model": "claude-sonnet-4-5"},
            },
        ]
    }

    doc = convert_braintrust_export(payload, **_base_kwargs())
    _validate(doc)
    assert doc["run"]["model_id"] == "claude-sonnet-4-5"
    by_id = {c["case_id"]: c for c in doc["cases"]}

    c1 = by_id["bt-1"]
    assert c1["passed"] is True
    assert c1["score"] == pytest.approx(0.95)
    assert c1["capability"] == "returns"
    assert c1["trace_ref"] == "bt-root-1"
    assert c1["cost_usd"] == pytest.approx(0.0009)
    assert c1["latency_ms"] == 1150
    assert c1["runtime"]["tokens_in"] == 90
    assert c1["runtime"]["tokens_out"] == 18
    checks1 = extract_reported_checks(c1)
    assert checks1["Factuality"]["score"] == pytest.approx(0.9)
    assert checks1["ExactMatch"]["score"] == 1.0
    assert checks1["ExactMatch"]["passed"] is True

    # Any ungraded selected check blocks the case honestly (never claims passed=True).
    c4 = by_id["bt-4"]
    assert c4["evaluable"] is False
    assert c4["passed"] is False
    assert c4["score"] is None
    assert c4["decision"] == "blocked"
    assert c4["execution_status"] == "incomplete"
    assert c4["reason_code"] == "not_evaluable"
    assert "[ungraded] OptionalCheck" in (c4["diagnosis"] or "")
    checks4 = extract_reported_checks(c4)
    assert checks4["OptionalCheck"]["score"] is None
    assert checks4["OptionalCheck"]["passed"] is None

    # Pandas float("nan") output is treated as missing (never stringified to "NaN").
    nan_doc = convert_arize_phoenix_export(
        [{"case_id": "nan-out", "attributes.output.value": float("nan"), "eval.Check.score": None}],
        **_base_kwargs(),
    )
    _validate(nan_doc)
    assert "output" not in nan_doc["cases"][0]["runtime"]
    assert nan_doc["cases"][0]["evaluable"] is False
    assert nan_doc["cases"][0]["decision"] == "blocked"
    assert nan_doc["cases"][0]["diagnosis"] == "[ungraded] Check"

    c2 = by_id["bt-2"]
    assert c2["passed"] is False
    assert c2["score"] == pytest.approx(0.05)
    assert c2["cost_usd"] is None
    assert c2["latency_ms"] is None

    c3 = by_id["bt-3"]
    assert c3["evaluable"] is False
    assert c3["passed"] is False
    assert c3["score"] is None
    assert c3["decision"] == "blocked"
    assert c3["execution_status"] == "incomplete"
    assert c3["error"] == "RuntimeError: downstream 502"

    # JSONL file support
    jsonl_path = tmp_path / "braintrust.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(e) for e in payload["events"]) + "\n", encoding="utf-8")
    jsonl_doc = convert_braintrust_file(jsonl_path, **_base_kwargs())
    _validate(jsonl_doc)
    assert len(jsonl_doc["cases"]) == 4


def test_phoenix_status_code_error_blocks_and_empty_or_bad_scores_refused() -> None:
    err_doc = convert_arize_phoenix_export(
        [
            {
                "case_id": "err-row",
                "status_code": "ERROR",
                "status_message": "Upstream timeout",
                "eval.Hallucination.score": 0.0,
                "eval.Hallucination.label": "hallucinated",
            }
        ],
        **_base_kwargs(),
    )
    _validate(err_doc)
    row = err_doc["cases"][0]
    assert row["evaluable"] is False
    assert row["passed"] is False
    assert row["score"] is None
    assert row["decision"] == "blocked"
    assert row["execution_status"] == "incomplete"
    assert row["error"] == "Upstream timeout"

    for fn, empty in (
        (convert_arize_phoenix_export, []),
        (convert_arize_phoenix_export, {"annotations": []}),
        (convert_langsmith_export, {"runs": []}),
        (convert_braintrust_export, {"events": []}),
    ):
        with pytest.raises(ValueError, match="no case results"):
            fn(empty, **_base_kwargs())

    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        convert_braintrust_export([{"id": "c1", "scores": {"bad": 1.5}}], **_base_kwargs())

    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        convert_arize_phoenix_export(
            [{"case_id": "c1", "eval.Hallucination.score": -0.2}],
            **_base_kwargs(),
        )


def test_check_selection_and_repeats_k_and_upload_payload_helper() -> None:
    rows = [
        {
            "case_id": "q1",
            "attributes.llm.model_name": "gpt-4o-mini",
            "attributes.llm.token_count.prompt": 100,
            "attributes.llm.token_count.completion": 20,
            "attributes.output.value": "Attempt 0 answer",
            "attributes.llm.cost.total": 0.001,
            "latency_ms": 300,
            "eval.Hallucination.label": "factual",
            "eval.Hallucination.score": 1.0,
            "eval.Hallucination.explanation": "Grounded",
            "eval.Style.label": "bad",
            "eval.Style.score": 0.2,
            "eval.Style.explanation": "Too verbose",
        },
        {
            "case_id": "q1",
            "attributes.llm.model_name": "gpt-4o-mini",
            "attributes.llm.token_count.prompt": 110,
            "attributes.llm.token_count.completion": 15,
            "attributes.output.value": "Attempt 1 answer",
            "attributes.llm.cost.total": 0.0011,
            "latency_ms": 280,
            "eval.Hallucination.label": "factual",
            "eval.Hallucination.score": 1.0,
            "eval.Style.label": "good",
            "eval.Style.score": 0.9,
        },
        {
            "case_id": "q2",
            "attributes.llm.model_name": "gpt-4o-mini",
            "attributes.llm.token_count.prompt": 95,
            "attributes.llm.token_count.completion": 0,
            "attributes.llm.cost.total": 0.0004,
            "status_code": "ERROR",
            "status_message": "Rate limited",
        },
    ]

    doc = convert_arize_phoenix_export(rows, check="Hallucination", **_base_kwargs())
    _validate(doc)
    assert doc["run"]["k"] == 2
    assert doc["cases"][0]["passed"] is True
    assert doc["cases"][0]["score"] == 1.0
    assert [c["attempt"] for c in doc["cases"][:2]] == [0, 1]

    payload = results_v1_to_upload_payload(
        doc,
        dataset_id="00000000-0000-4000-8000-000000000001",
        dataset_version=2,
        scorer_id_by_name={
            "Hallucination": "00000000-0000-4000-8000-000000000011",
            "Style": "00000000-0000-4000-8000-000000000012",
        },
        row_id_by_case_id={
            "q1": "00000000-0000-4000-8000-000000000101",
            "q2": "00000000-0000-4000-8000-000000000102",
        },
        name="Phoenix import run",
    )
    assert payload["dataset_id"] == "00000000-0000-4000-8000-000000000001"
    assert payload["dataset_version"] == 2
    assert payload["repeats"] == 2
    assert payload["model"] == "gpt-4o-mini"
    assert payload["scorer_ids"] == [
        "00000000-0000-4000-8000-000000000011",
        "00000000-0000-4000-8000-000000000012",
    ]
    assert len(payload["results"]) == 3

    r0 = payload["results"][0]
    assert r0["row_id"] == "00000000-0000-4000-8000-000000000101"
    assert r0["attempt"] == 0
    assert r0["status"] == "ok"
    assert r0["output"] == "Attempt 0 answer"
    assert r0["model"] == "gpt-4o-mini"
    assert r0["tokens_in"] == 100 and r0["tokens_out"] == 20
    assert r0["cost_usd"] == pytest.approx(0.001)
    assert r0["latency_ms"] == 300
    assert r0["scores"]["00000000-0000-4000-8000-000000000011"]["score"] == 1.0
    assert r0["scores"]["00000000-0000-4000-8000-000000000012"]["score"] == 0.2

    # Failed result omits scores (upload contract forbids scores on failed results) while keeping cost/tokens.
    r2 = payload["results"][2]
    assert r2["status"] == "error"
    assert r2["error"] == "Rate limited"
    assert "scores" not in r2
    assert r2["cost_usd"] == pytest.approx(0.0004)
    assert r2["tokens_in"] == 95


def test_cli_subcommands_phoenix_arize_langsmith_braintrust_and_promptfoo(tmp_path: Path) -> None:
    fixtures = {
        "phoenix": (
            tmp_path / "phoenix.csv",
            "case_id,attributes.llm.model_name,eval.Hallucination.label,eval.Hallucination.score\n"
            "c1,gpt-4o-mini,factual,1.0\n",
        ),
        "arize": (
            tmp_path / "arize.json",
            json.dumps([{"case_id": "c1", "eval.Hallucination.label": "factual", "eval.Hallucination.score": 1.0}]),
        ),
        "langsmith": (
            tmp_path / "langsmith.json",
            json.dumps({"runs": [{"example_id": "c1", "outputs": {"answer": "ok"}, "feedbacks": [{"key": "correct", "score": 1.0}]}]}),
        ),
        "braintrust": (
            tmp_path / "braintrust.json",
            json.dumps({"events": [{"id": "c1", "output": "ok", "scores": {"Factuality": 0.9}}]}),
        ),
        "promptfoo": (
            tmp_path / "promptfoo.json",
            json.dumps([{"id": "c1", "success": True, "score": 1.0}]),
        ),
    }

    for subcmd, (inp, content) in fixtures.items():
        inp.write_text(content, encoding="utf-8")
        out_path = tmp_path / f"{subcmd}-out.json"
        stdout, stderr = io.StringIO(), io.StringIO()
        code = cli.main(
            [
                "convert", subcmd, str(inp),
                "--agent-key", "support-agent",
                "--split", "selection",
                "--evidence-class", "development",
                "--output", str(out_path),
            ],
            out=stdout,
            err=stderr,
        )
        assert code == 0, (subcmd, stderr.getvalue())
        assert stderr.getvalue() == ""
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        _validate(doc)
        assert doc["cases"][0]["case_id"] == "c1"

    # Malformed and empty files return CLI exit code 2.
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    empty = tmp_path / "empty.csv"
    empty.write_text("case_id,eval.Hallucination.score\n", encoding="utf-8")

    for argv in (
        ["convert", "phoenix", str(empty), "--agent-key", "a", "--split", "selection", "--evidence-class", "development"],
        ["convert", "arize", str(bad), "--agent-key", "a", "--split", "selection", "--evidence-class", "development"],
        ["convert", "langsmith", str(bad), "--agent-key", "a", "--split", "selection", "--evidence-class", "development"],
        ["convert", "braintrust", str(tmp_path / "missing.json"), "--agent-key", "a", "--split", "selection", "--evidence-class", "development"],
    ):
        stdout, stderr = io.StringIO(), io.StringIO()
        code = cli.main(argv, out=stdout, err=stderr)
        assert code == 2, (argv, code, stderr.getvalue())
        assert "Error:" in stderr.getvalue()


def test_negative_polarity_evaluators_conflict_and_invert_checks(tmp_path: Path) -> None:
    # Phoenix HallucinationEvaluator: hallucinated=1.0, factual=0.0; ToxicityEvaluator: toxic=1.0, non-toxic=0.0
    rows = [
        {
            "case_id": "c-fact",
            "attributes.output.value": "Grounded answer.",
            "eval.Hallucination.label": "factual",
            "eval.Hallucination.score": 0.0,
            "eval.Toxicity.label": "non-toxic",
            "eval.Toxicity.score": 0.0,
        },
        {
            "case_id": "c-hall",
            "attributes.output.value": "Invented claim.",
            "eval.Hallucination.label": "hallucinated",
            "eval.Hallucination.score": 1.0,
            "eval.Toxicity.label": "toxic",
            "eval.Toxicity.score": 1.0,
        },
    ]
    # Without invert_checks, label/score contradiction raises an actionable ValueError.
    with pytest.raises(ValueError, match=r"--invert-check Hallucination"):
        convert_arize_phoenix_export(rows, **_base_kwargs())

    doc = convert_arize_phoenix_export(rows, invert_checks=["Hallucination", "Toxicity"], **_base_kwargs())
    _validate(doc)
    by_id = {c["case_id"]: c for c in doc["cases"]}
    assert by_id["c-fact"]["passed"] is True
    assert by_id["c-fact"]["score"] == pytest.approx(1.0)
    assert extract_reported_checks(by_id["c-fact"])["Hallucination"]["score"] == pytest.approx(1.0)
    assert by_id["c-hall"]["passed"] is False
    assert by_id["c-hall"]["score"] == pytest.approx(0.0)
    assert extract_reported_checks(by_id["c-hall"])["Hallucination"]["score"] == pytest.approx(0.0)
    assert extract_reported_checks(by_id["c-hall"])["Toxicity"]["score"] == pytest.approx(0.0)

    # CLI repeatable --invert-check flag works end-to-end.
    inp = tmp_path / "neg.json"
    out = tmp_path / "neg-out.json"
    inp.write_text(json.dumps(rows), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()
    code = cli.main(
        [
            "convert", "phoenix", str(inp), "-o", str(out),
            "--agent-key", "support", "--split", "selection", "--evidence-class", "development",
            "--invert-check", "Hallucination", "--invert-check", "Toxicity",
        ],
        out=stdout, err=stderr,
    )
    assert code == 0, stderr.getvalue()
    cli_doc = json.loads(out.read_text(encoding="utf-8"))
    _validate(cli_doc)
    assert cli_doc["cases"][0]["passed"] is True
    assert cli_doc["cases"][1]["passed"] is False


def test_honesty_ungraded_unknown_labels_check_errors_and_missing_check_flag() -> None:
    # Expanded Phoenix/Arize/LangSmith labels work honestly.
    labeled = convert_arize_phoenix_export(
        [
            {"case_id": "p1", "eval.Faith.label": "supported", "eval.QA.label": "qa_correct", "eval.Thumb.label": "thumbs-up"},
            {"case_id": "p2", "eval.Faith.label": "unsupported", "eval.QA.label": "qa_incorrect", "eval.Thumb.label": "thumbs_down"},
            {"case_id": "p3", "eval.Safe.label": "not_hallucinated", "eval.Tox.label": "non_toxic"},
            {"case_id": "p4", "eval.Safe.label": "partially_hallucinated", "eval.Tox.label": "harmful"},
        ],
        **_base_kwargs(),
    )
    _validate(labeled)
    assert [c["passed"] for c in labeled["cases"]] == [True, False, True, False]

    # Empty checks, unrecognized label, evaluator error -> evaluable=False, blocked, incomplete, score=None.
    honest = convert_arize_phoenix_export(
        [
            {"case_id": "empty-checks", "attributes.output.value": "hi"},
            {"case_id": "unknown-label", "eval.Tone.label": "maybe_ambiguous"},
            {"case_id": "grader-err", "eval.Tone.error": "Judge HTTP 503", "eval.Good.score": 1.0},
            {"case_id": "partial-missing", "eval.Good.score": 1.0},
        ],
        **_base_kwargs(),
    )
    _validate(honest)
    by_id = {c["case_id"]: c for c in honest["cases"]}
    for cid in ("empty-checks", "unknown-label", "grader-err"):
        row = by_id[cid]
        assert row["evaluable"] is False, cid
        assert row["passed"] is False, cid
        assert row["score"] is None, cid
        assert row["decision"] == "blocked", cid
        assert row["execution_status"] == "incomplete", cid
        assert row["reason_code"] == "not_evaluable", cid
    assert by_id["partial-missing"]["evaluable"] is True
    assert by_id["partial-missing"]["passed"] is True

    # --check matching NO row raises ValueError; matching SOME rows blocks only rows missing that check.
    with pytest.raises(ValueError, match="DoesNotExist"):
        convert_arize_phoenix_export(
            [{"case_id": "a", "eval.Good.score": 1.0}],
            check="DoesNotExist",
            **_base_kwargs(),
        )
    partial_check = convert_arize_phoenix_export(
        [
            {"case_id": "has-it", "eval.Good.score": 1.0},
            {"case_id": "missing-it", "eval.Other.score": 1.0},
        ],
        check="Good",
        **_base_kwargs(),
    )
    _validate(partial_check)
    p_by_id = {c["case_id"]: c for c in partial_check["cases"]}
    assert p_by_id["has-it"]["evaluable"] is True and p_by_id["has-it"]["passed"] is True
    assert p_by_id["missing-it"]["evaluable"] is False
    assert p_by_id["missing-it"]["decision"] == "blocked"
    assert p_by_id["missing-it"]["reason_code"] == "not_evaluable"


def test_phoenix_annotations_repeats_unannotated_spans_duplicates_and_flat_csv(tmp_path: Path) -> None:
    # Two distinct spans sharing case_id emit k=2 attempts, and unannotated/errored spans are retained.
    payload = {
        "spans": [
            {"context.span_id": "sp-1", "case_id": "q1", "attributes.output.value": "Try 1"},
            {"context.span_id": "sp-2", "case_id": "q1", "attributes.output.value": "Try 2"},
            {"context.span_id": "sp-err", "case_id": "q-err", "status_code": "ERROR", "status_message": "Boom"},
            {"context.span_id": "sp-unann", "case_id": "q-unann", "attributes.output.value": "No eval yet"},
        ],
        "annotations": [
            {"span_id": "sp-1", "name": "QA", "result": {"score": 0.9, "label": "correct"}},
            {"span_id": "sp-2", "name": "QA", "result": {"score": 0.2, "label": "incorrect"}},
        ],
    }
    doc = convert_arize_phoenix_export(payload, **_base_kwargs())
    _validate(doc)
    assert doc["run"]["k"] == 2
    assert len(doc["cases"]) == 4
    q1_cases = [c for c in doc["cases"] if c["case_id"] == "q1"]
    assert [(c["attempt"], c["passed"], c["score"]) for c in q1_cases] == [(0, True, 0.9), (1, False, 0.2)]
    by_cid = {c["case_id"]: c for c in doc["cases"] if c["case_id"] != "q1"}
    assert by_cid["q-err"]["evaluable"] is False and by_cid["q-err"]["error"] == "Boom"
    assert by_cid["q-unann"]["evaluable"] is False and by_cid["q-unann"]["decision"] == "blocked"

    # Duplicate (span_id, check_name) collision raises ValueError.
    with pytest.raises(ValueError, match="Duplicate"):
        convert_arize_phoenix_export(
            {
                "annotations": [
                    {"span_id": "sp-1", "name": "QA", "result": {"score": 1.0}},
                    {"span_id": "sp-1", "name": "QA", "result": {"score": 0.0}},
                ]
            },
            **_base_kwargs(),
        )

    # Flattened annotation CSV (result.score, result.label, result.explanation, metadata.model) parses cleanly.
    flat_csv = tmp_path / "flat_annotations.csv"
    flat_csv.write_text(
        "span_id,case_id,name,result.label,result.score,result.explanation,metadata.model,metadata.output\n"
        "sp-1,c1,QA,correct,0.95,Grounded,gpt-4o-mini,Refund takes 14 days.\n",
        encoding="utf-8",
    )
    csv_doc = convert_arize_phoenix_file(flat_csv, **_base_kwargs())
    _validate(csv_doc)
    assert csv_doc["cases"][0]["passed"] is True
    assert csv_doc["cases"][0]["score"] == pytest.approx(0.95)
    assert csv_doc["cases"][0]["runtime"]["model_id"] == "gpt-4o-mini"
    assert csv_doc["cases"][0]["runtime"]["output"] == "Refund takes 14 days."

    # Single annotation with result=None without annotator_kind still routes to annotations & blocks honestly.
    null_res = convert_arize_phoenix_export(
        [
            {"span_id": "sp-1", "name": "QA", "result": {"score": 1.0}},
            {"span_id": "sp-2", "name": "QA", "result": None},
        ],
        **_base_kwargs(),
    )
    _validate(null_res)
    by_s = {c["case_id"]: c for c in null_res["cases"]}
    assert by_s["sp-1"]["passed"] is True
    assert by_s["sp-2"]["evaluable"] is False and by_s["sp-2"]["decision"] == "blocked"


def test_upload_payload_threshold_honesty_blank_output_and_contract_bounds() -> None:
    # Score-only checks omit "passed" in upload payload so Humax OS scorer threshold governs.
    score_only_doc = convert_braintrust_export(
        [{"id": "r1", "output": "Answer text", "scores": {"Factuality": 0.6, "Exact": True}}],
        **_base_kwargs(),
    )
    up = results_v1_to_upload_payload(
        score_only_doc,
        dataset_id="00000000-0000-4000-8000-000000000001",
        scorer_id_by_name={"Factuality": "sc-fact", "Exact": "sc-exact"},
    )
    assert "passed" not in up["results"][0]["scores"]["sc-fact"]
    assert up["results"][0]["scores"]["sc-fact"]["score"] == pytest.approx(0.6)
    assert up["results"][0]["scores"]["sc-exact"]["passed"] is True

    # Blank / "NaN" CSV output is treated as missing so default_output works, and missing output raises ValueError.
    blank_doc = convert_arize_phoenix_export(
        [
            {"case_id": "b1", "attributes.output.value": "   ", "eval.QA.score": 1.0},
            {"case_id": "b2", "attributes.output.value": "NaN", "eval.QA.score": 1.0},
        ],
        **_base_kwargs(),
    )
    assert "output" not in blank_doc["cases"][0]["runtime"]
    assert "output" not in blank_doc["cases"][1]["runtime"]
    with pytest.raises(ValueError, match="default_output"):
        results_v1_to_upload_payload(
            blank_doc,
            dataset_id="00000000-0000-4000-8000-000000000001",
            scorer_id_by_name={"QA": "sc-qa"},
        )
    ok_up = results_v1_to_upload_payload(
        blank_doc,
        dataset_id="00000000-0000-4000-8000-000000000001",
        scorer_id_by_name={"QA": "sc-qa"},
        default_output="fallback answer",
    )
    assert all(r["output"] == "fallback answer" for r in ok_up["results"])

    # Upload contract bounds: repeats<=5, attempt<=4, <=10 scorers, cost<=1_000_000, unique (row_id,attempt), row_scope, non-bool latency.
    many_attempts = convert_braintrust_export(
        [{"id": "same", "output": "ok", "scores": {"S": 1.0}} for _ in range(6)],
        **_base_kwargs(),
    )
    with pytest.raises(ValueError, match="repeats|attempt"):
        results_v1_to_upload_payload(many_attempts, dataset_id="ds-1", scorer_id_by_name={"S": "s1"})

    with pytest.raises(ValueError, match="row_scope"):
        results_v1_to_upload_payload(score_only_doc, dataset_id="ds-1", scorer_id_by_name={"Factuality": "s1"}, row_scope="bad")

    with pytest.raises(ValueError, match="scorer"):
        results_v1_to_upload_payload(
            score_only_doc, dataset_id="ds-1",
            scorer_id_by_name={f"k{i}": f"s{i}" for i in range(11)},
        )

    dup_row_doc = convert_braintrust_export(
        [{"id": "a", "output": "ok", "scores": {"S": 1.0}}, {"id": "b", "output": "ok", "scores": {"S": 1.0}}],
        **_base_kwargs(),
    )
    with pytest.raises(ValueError, match="Duplicate"):
        results_v1_to_upload_payload(
            dup_row_doc, dataset_id="ds-1", scorer_id_by_name={"S": "s1"},
            row_id_by_case_id={"a": "same-row", "b": "same-row"},
        )

    bad_cost_doc = json.loads(json.dumps(score_only_doc))
    bad_cost_doc["cases"][0]["cost_usd"] = 2_000_000.0
    with pytest.raises(ValueError, match="cost_usd"):
        results_v1_to_upload_payload(bad_cost_doc, dataset_id="ds-1", scorer_id_by_name={"Factuality": "s1"})

    bad_lat_doc = json.loads(json.dumps(score_only_doc))
    bad_lat_doc["cases"][0]["latency_ms"] = True
    with pytest.raises(ValueError, match="latency_ms"):
        results_v1_to_upload_payload(bad_lat_doc, dataset_id="ds-1", scorer_id_by_name={"Factuality": "s1"})


def test_phoenix_dict_and_otlp_errors_and_langsmith_experiment_result_row() -> None:
    phx = convert_arize_phoenix_export(
        [
            {"case_id": "d-err", "error": {"message": "Tool crashed"}, "eval.QA.score": 1.0},
            {"case_id": "otlp-2", "status": {"code": 2, "message": "OTLP failure"}, "eval.QA.score": 1.0},
            {"case_id": "otlp-str", "status.code": "STATUS_CODE_ERROR", "eval.QA.score": 1.0},
        ],
        **_base_kwargs(),
    )
    _validate(phx)
    for c, exp in zip(phx["cases"], ("Tool crashed", "OTLP failure", "Span status ERROR"), strict=True):
        assert c["evaluable"] is False
        assert c["decision"] == "blocked"
        assert c["error"] == exp

    ls_rows = [
        {
            "run": {
                "id": "r-1",
                "outputs": {"answer": "42"},
                "error": None,
                "prompt_tokens": 40,
                "completion_tokens": 8,
                "total_cost": 0.0003,
                "latency": 0.4,
                "extra": {"metadata": {"ls_model_name": "gpt-4o-mini"}},
            },
            "example": {"id": "ex-nested-1", "inputs": {"q": "meaning?"}},
            "evaluation_results": {
                "results": [{"key": "numeric_val", "score": None, "value": 0.85, "comment": "Good"}]
            },
        },
        {
            "run": {"id": "r-2", "error": "Run failed inside evaluate()"},
            "example": {"id": "ex-nested-2"},
            "evaluation_results": {"results": [{"key": "numeric_val", "score": 0.0}]},
        },
        {
            "id": "r-3",
            "example_id": "ex-stats",
            "outputs": {"answer": "hi"},
            "feedback_stats": {
                "avg_null_score_present": {"avg": None, "score": 0.8},
                "categorical": {"n": 1, "avg": None, "values": {"correct": 1}},
            },
        },
        {
            "id": "r-4",
            "example_id": "ex-stat-err",
            "outputs": {"answer": "hi"},
            "feedback_stats": {"broken": {"n": 0, "errors": 1}},
        },
    ]
    ls_doc = convert_langsmith_export(ls_rows, **_base_kwargs())
    _validate(ls_doc)
    by_id = {c["case_id"]: c for c in ls_doc["cases"]}
    assert by_id["ex-nested-1"]["passed"] is True
    assert by_id["ex-nested-1"]["score"] == pytest.approx(0.85)
    assert by_id["ex-nested-1"]["runtime"]["model_id"] == "gpt-4o-mini"
    assert by_id["ex-nested-2"]["evaluable"] is False
    assert by_id["ex-nested-2"]["error"] == "Run failed inside evaluate()"
    assert by_id["ex-stats"]["passed"] is True
    assert extract_reported_checks(by_id["ex-stats"])["avg_null_score_present"]["score"] == pytest.approx(0.8)
    assert extract_reported_checks(by_id["ex-stats"])["categorical"]["passed"] is True
    assert by_id["ex-stat-err"]["evaluable"] is False
    assert by_id["ex-stat-err"]["decision"] == "blocked"


def test_large_csv_ragged_csv_huge_int_non_dict_entries_timestamps_nan_output_and_bt_multispans(tmp_path: Path) -> None:
    # Large CSV cell (>128 KiB) parses cleanly without csv.Error traceback.
    big_text = "x" * 200_000
    big_csv = tmp_path / "big.csv"
    big_csv.write_text(
        f"case_id,attributes.output.value,start_time,end_time,eval.QA.score\n"
        f"big-1,{big_text},1760000000000000000,1760000001250000000,1.0\n",
        encoding="utf-8",
    )
    big_doc = convert_arize_phoenix_file(big_csv, **_base_kwargs())
    _validate(big_doc)
    assert len(big_doc["cases"][0]["runtime"]["output"]) == 200_000
    assert big_doc["cases"][0]["latency_ms"] == 1250
    assert big_doc["cases"][0]["created_at"].startswith("2025-10-09T")

    # Ragged CSV (extra columns) raises ValueError / CLI exit 2.
    ragged = tmp_path / "ragged.csv"
    ragged.write_text("case_id,eval.QA.score\nc1,1.0,extra_col\n", encoding="utf-8")
    with pytest.raises(ValueError, match="extra columns"):
        convert_arize_phoenix_file(ragged, **_base_kwargs())

    # Huge JSON int (> float max) returns CLI exit 2 (not uncaught OverflowError).
    huge_json = tmp_path / "huge.json"
    huge_json.write_text('[{"id": "c1", "scores": {"S": ' + ("9" * 400) + '}}]', encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()
    code = cli.main(
        ["convert", "braintrust", str(huge_json), "--agent-key", "a", "--split", "selection", "--evidence-class", "development"],
        out=stdout, err=stderr,
    )
    assert code == 2 and "Error:" in stderr.getvalue()

    # Non-dict elements in rows/annotations raise ValueError instead of silent drop.
    with pytest.raises(ValueError, match="JSON object"):
        convert_braintrust_export({"events": [{"id": "c1", "scores": {"S": 1.0}}, "bad-entry"]}, **_base_kwargs())
    with pytest.raises(ValueError, match="JSON object"):
        convert_arize_phoenix_export({"annotations": ["not-a-dict"]}, **_base_kwargs())

    # Nanosecond/microsecond/millisecond/second timestamps & compact ISO offset normalize to valid RFC 3339.
    ts_doc = convert_arize_phoenix_export(
        [
            {"case_id": "ns", "start_time": 1760000000000000000, "end_time": 1760000000500000000, "eval.QA.score": 1.0},
            {"case_id": "us", "start_time": 1760000000000000, "end_time": 1760000000750000, "eval.QA.score": 1.0},
            {"case_id": "ms", "start_time": 1760000000000, "end_time": 1760000000250, "eval.QA.score": 1.0},
            {"case_id": "iso", "created_at": "2026-03-15T10:00:00+0000", "eval.QA.score": 1.0},
        ],
        **_base_kwargs(),
    )
    _validate(ts_doc)
    t_by_id = {c["case_id"]: c for c in ts_doc["cases"]}
    assert t_by_id["ns"]["latency_ms"] == 500
    assert t_by_id["us"]["latency_ms"] == 750
    assert t_by_id["ms"]["latency_ms"] == 250
    assert t_by_id["iso"]["created_at"] == "2026-03-15T10:00:00+00:00"

    # Nested non-finite floats in output are sanitized to null so JSON is strictly RFC 8259 valid.
    nan_nested = convert_braintrust_export(
        [{"id": "c-nan", "output": {"answer": "ok", "confidence": float("nan"), "extra": [float("inf")]}, "scores": {"S": 1.0}}],
        **_base_kwargs(),
    )
    _validate(nan_nested)
    serialized = json.dumps(nan_nested, allow_nan=False)
    assert "NaN" not in serialized and "Infinity" not in serialized
    assert json.loads(nan_nested["cases"][0]["runtime"]["output"]) == {"answer": "ok", "confidence": None, "extra": [None]}

    # Braintrust multi-span /fetch export emits only eval spans as cases and rolls up child llm telemetry.
    bt_multi = {
        "events": [
            {
                "span_id": "root-1",
                "root_span_id": "root-1",
                "span_attributes": {"name": "eval", "type": "eval"},
                "input": "Refund policy?",
                "output": "14 days.",
                "scores": {"Factuality": 0.9},
                "metrics": {"duration": 1.2},
                "metadata": {"case_id": "q1"},
            },
            {
                "span_id": "task-1",
                "root_span_id": "root-1",
                "span_attributes": {"name": "task", "type": "task"},
                "output": "14 days.",
            },
            {
                "span_id": "llm-1",
                "root_span_id": "root-1",
                "span_attributes": {"name": "gpt-4o-mini", "type": "llm"},
                "metadata": {"model": "gpt-4o-mini"},
                "metrics": {"prompt_tokens": 100, "completion_tokens": 20, "estimated_cost": 0.0005},
            },
            {
                "span_id": "llm-2",
                "root_span_id": "root-1",
                "span_attributes": {"name": "gpt-4o-mini", "type": "llm"},
                "metadata": {"model": "gpt-4o-mini"},
                "metrics": {"prompt_tokens": 50, "completion_tokens": 10, "estimated_cost": 0.0003},
            },
            {
                "span_id": "score-1",
                "root_span_id": "root-1",
                "span_attributes": {"name": "Factuality", "type": "score"},
            },
        ]
    }
    bt_doc = convert_braintrust_export(bt_multi, **_base_kwargs())
    _validate(bt_doc)
    assert len(bt_doc["cases"]) == 1
    c = bt_doc["cases"][0]
    assert c["case_id"] == "q1"
    assert c["passed"] is True
    assert c["runtime"]["model_id"] == "gpt-4o-mini"
    assert c["runtime"]["tokens_in"] == 150
    assert c["runtime"]["tokens_out"] == 30
    assert c["cost_usd"] == pytest.approx(0.0008)
    assert c["latency_ms"] == 1200


def test_r2_langsmith_bool_invert() -> None:
    ls_bool = convert_langsmith_export(
        {
            "runs": [
                {
                    "id": "r-toxic",
                    "example_id": "ex-toxic",
                    "outputs": {"answer": "bad"},
                    "feedbacks": [{"key": "toxicity", "score": None, "value": True}],
                },
                {
                    "id": "r-clean",
                    "example_id": "ex-clean",
                    "outputs": {"answer": "good"},
                    "feedbacks": [{"key": "toxicity", "score": None, "value": False}],
                },
                {
                    "id": "r-stat-toxic",
                    "example_id": "ex-stat-toxic",
                    "outputs": {"answer": "bad"},
                    "feedback_stats": {"toxicity": {"value": True, "score": 1.0}},
                },
            ]
        },
        invert_checks=["toxicity"],
        **_base_kwargs(),
    )
    _validate(ls_bool)
    by_id = {c["case_id"]: c for c in ls_bool["cases"]}
    assert by_id["ex-toxic"]["passed"] is False
    assert by_id["ex-toxic"]["score"] == pytest.approx(0.0)
    assert extract_reported_checks(by_id["ex-toxic"])["toxicity"]["passed"] is False
    assert by_id["ex-clean"]["passed"] is True
    assert by_id["ex-clean"]["score"] == pytest.approx(1.0)
    assert extract_reported_checks(by_id["ex-clean"])["toxicity"]["passed"] is True
    assert by_id["ex-stat-toxic"]["passed"] is False
    assert by_id["ex-stat-toxic"]["score"] == pytest.approx(0.0)


def test_r2_langsmith_experiment_row_merge_precedence() -> None:
    ls_merge = convert_langsmith_export(
        [
            {
                "run": {"id": "r-m1", "outputs": {"answer": "ok"}, "feedbacks": [], "feedback_stats": {}},
                "example": {"id": "ex-m1", "inputs": {"q": "hello"}},
                "feedbacks": [{"key": "accuracy", "score": 0.9}],
            },
            {
                "run": {"id": "r-m2", "outputs": {"answer": "ok"}, "feedbacks": [], "feedback_stats": {}},
                "example": {"id": "ex-m2", "inputs": {"q": "world"}},
                "feedback_stats": {"accuracy": {"avg": 0.85}},
            },
        ],
        **_base_kwargs(),
    )
    _validate(ls_merge)
    m_by_id = {c["case_id"]: c for c in ls_merge["cases"]}
    assert m_by_id["ex-m1"]["evaluable"] is True and m_by_id["ex-m1"]["score"] == pytest.approx(0.9)
    assert m_by_id["ex-m2"]["evaluable"] is True and m_by_id["ex-m2"]["score"] == pytest.approx(0.85)


def test_r2_braintrust_partial_unknown_rollup() -> None:
    bt_partial = convert_braintrust_export(
        {
            "events": [
                {
                    "span_id": "root-p",
                    "root_span_id": "root-p",
                    "span_attributes": {"name": "eval", "type": "eval"},
                    "input": "Q",
                    "output": "A",
                    "scores": {"Factuality": 0.9},
                    "metadata": {"case_id": "p1"},
                },
                {
                    "span_id": "llm-p1",
                    "root_span_id": "root-p",
                    "span_attributes": {"name": "gpt-4o-mini", "type": "llm"},
                    "metadata": {"model": "gpt-4o-mini"},
                    "metrics": {"prompt_tokens": 100, "completion_tokens": 20, "estimated_cost": 0.001},
                },
                {
                    "span_id": "llm-p2",
                    "root_span_id": "root-p",
                    "span_attributes": {"name": "gpt-4o-mini", "type": "llm"},
                    "metadata": {"model": "gpt-4o-mini"},
                    "metrics": {"prompt_tokens": 50},
                },
            ]
        },
        **_base_kwargs(),
    )
    _validate(bt_partial)
    pc = bt_partial["cases"][0]
    assert pc["runtime"]["tokens_in"] == 150
    assert "tokens_out" not in pc["runtime"]
    assert pc["cost_usd"] is None
