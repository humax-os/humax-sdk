"""Tests for offline promptfoo -> humax.results/1 converter and CLI."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

import humax_sdk
from humax_sdk import cli
from humax_sdk.promptfoo import (
    SCHEMA_VERSION,
    convert_promptfoo_file,
    convert_promptfoo_results,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _base_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "agent_key": "example_agent",
        "split": "selection",
        "evidence_class": "development",
        "model": "claude-sonnet-4-5",
        "instruction_sha256": SHA_A,
        "corpus_sha256": SHA_B,
        "grader_set_sha256": SHA_C,
    }
    kwargs.update(overrides)
    return kwargs


def test_top_level_sdk_exports() -> None:
    assert humax_sdk.convert_promptfoo_results is convert_promptfoo_results
    assert humax_sdk.convert_promptfoo_file is convert_promptfoo_file
    assert "convert_promptfoo_results" in humax_sdk.__all__
    assert "convert_promptfoo_file" in humax_sdk.__all__


def test_convert_nested_v3_promptfoo_payload_with_defaults() -> None:
    raw = {
        "evalId": "eval-pf-2026-03-15",
        "results": {
            "version": 3,
            "timestamp": "2026-03-15T10:00:00.000Z",
            "results": [
                {
                    "id": "per-result-uuid-1",
                    "provider": {"id": "anthropic:messages:claude-sonnet-4-5", "label": "sonnet"},
                    "success": True,
                    "score": 1.0,
                    "cost": 0.0042,
                    "latencyMs": 1450,
                    "testCase": {
                        "vars": {"case_id": "c1", "capability": "example_agent"},
                    },
                    "gradingResult": {"pass": True, "score": 1.0, "reason": "Exact match"},
                    "metadata": {"traceId": "tr-1"},
                    "response": {
                        "model_id": "claude-sonnet-4-5",
                        "metadata": {"instruction_sha256": SHA_A},
                    },
                },
                {
                    "id": "per-result-uuid-2",
                    "provider": {"id": "anthropic:messages:claude-sonnet-4-5"},
                    "success": False,
                    "score": 0.25,
                    "cost": 0.0031,
                    "latencyMs": 980.9,
                    "testCase": {"metadata": {"caseId": "c2", "capability": "org_chart"}},
                    "gradingResult": {"pass": False, "score": 0.25, "reason": "Wrong manager"},
                    "response": {"metadata": {"sessionId": "sess-2"}},
                },
            ],
        },
    }
    doc = convert_promptfoo_results(
        raw,
        agent_key="example_agent",
        split="selection",
        evidence_class="development",
        instruction_sha256=SHA_A,
        corpus_sha256=SHA_B,
        grader_set_sha256=SHA_C,
        configuration_id="cfg-01",
        campaign_id="camp-01",
        candidate_id="cand-01",
        role="baseline",
    )
    assert doc["schema"] == SCHEMA_VERSION
    assert doc["run"] == {
        "agent_key": "example_agent",
        "split": "selection",
        "evidence_class": "development",
        "k": 1,
        "role": "baseline",
        "configuration_id": "cfg-01",
        "campaign_id": "camp-01",
        "candidate_id": "cand-01",
        "model_id": "anthropic:messages:claude-sonnet-4-5",
        "instruction_sha256": SHA_A,
        "corpus_manifest_sha256": SHA_B,
        "grader_set_sha256": SHA_C,
    }
    assert len(doc["cases"]) == 2
    first, second = doc["cases"]
    assert first == {
        "case_id": "c1",
        "attempt": 0,
        "split": "selection",
        "capability": "example_agent",
        "passed": True,
        "score": 1.0,
        "evaluable": True,
        "execution_status": "completed",
        "decision": "pass",
        "reason_code": None,
        "diagnosis": "Exact match",
        "trace_ref": "tr-1",
        "cost_usd": 0.0042,
        "latency_ms": 1450,
        "runtime": {"model_id": "claude-sonnet-4-5", "instruction_sha256": SHA_A},
        "run_id": "eval-pf-2026-03-15",
        "created_at": "2026-03-15T10:00:00.000Z",
    }
    assert second["case_id"] == "c2"
    assert second["passed"] is False
    assert second["decision"] == "fail"
    assert second["score"] == 0.25
    assert second["latency_ms"] == 980
    assert second["trace_ref"] == "sess-2"
    assert second["capability"] == "org_chart"


def test_convert_flat_results_and_table_and_bare_list_shapes() -> None:
    row = {"id": "case-a", "success": True, "score": 1.0}
    for payload in (
        {"results": [row]},
        {"table": {"body": [row]}},
        [row],
    ):
        doc = convert_promptfoo_results(payload, **_base_kwargs())
        assert len(doc["cases"]) == 1
        assert doc["cases"][0]["case_id"] == "case-a"
        assert doc["cases"][0]["passed"] is True


def test_execution_errors_and_timeouts_and_identity_conflicts_are_blocked() -> None:
    raw = {
        "results": [
            {
                "id": "err-top",
                "success": True,  # Even contradictory success/score must be neutralized
                "score": 0.0,
                "error": "HTTP 502 Bad Gateway",
            },
            {
                "id": "err-resp",
                "success": False,
                "score": 0,
                "response": {"error": "RateLimitError: 429"},
            },
            {
                "id": "provider-fail",
                "success": False,
                "failureReason": 2,
            },
            {
                "id": "harness-timeout",
                "success": False,
                "response": {"metadata": {"harnessTimeout": True}},
            },
            {
                "id": "conflict",
                "success": True,
                "score": 1.0,
                "response": {"model_id": "model-a"},
                "providerResponse": {"metadata": {"model_id": "model-b"}},
            },
        ]
    }
    doc = convert_promptfoo_results(raw, **_base_kwargs())
    by_id = {c["case_id"]: c for c in doc["cases"]}

    assert by_id["err-top"]["evaluable"] is False
    assert by_id["err-top"]["passed"] is False
    assert by_id["err-top"]["decision"] == "blocked"
    assert by_id["err-top"]["execution_status"] == "incomplete"
    assert by_id["err-top"]["reason_code"] == "not_evaluable"
    assert by_id["err-top"]["score"] is None
    assert by_id["err-top"]["error"] == "HTTP 502 Bad Gateway"
    assert by_id["err-top"]["diagnosis"] == "HTTP 502 Bad Gateway"

    assert by_id["err-resp"]["evaluable"] is False
    assert by_id["err-resp"]["passed"] is False
    assert by_id["err-resp"]["decision"] == "blocked"
    assert by_id["err-resp"]["score"] is None
    assert by_id["err-resp"]["error"] == "RateLimitError: 429"

    assert by_id["provider-fail"]["evaluable"] is False
    assert by_id["provider-fail"]["passed"] is False
    assert by_id["provider-fail"]["decision"] == "blocked"
    assert by_id["provider-fail"]["score"] is None

    assert by_id["harness-timeout"]["evaluable"] is False
    assert by_id["harness-timeout"]["passed"] is False
    assert by_id["harness-timeout"]["decision"] == "blocked"
    assert by_id["harness-timeout"]["score"] is None

    assert by_id["conflict"]["evaluable"] is False
    assert by_id["conflict"]["passed"] is False
    assert by_id["conflict"]["decision"] == "blocked"
    assert by_id["conflict"]["reason_code"] == "identity_mismatch"
    assert by_id["conflict"]["runtime"] == {}


def test_unknown_never_zero_for_score_cost_and_latency() -> None:
    raw = [
        {"id": "ungraded-pass", "success": True},
        {"id": "explicit-null", "success": False, "score": None, "cost": None, "latencyMs": None},
        {"id": "explicit-zero", "success": False, "score": 0.0, "cost": 0.0, "latencyMs": 0},
        {"id": "negative-telemetry", "success": True, "score": 1.0, "cost": -0.5, "latencyMs": -10},
    ]
    doc = convert_promptfoo_results(raw, **_base_kwargs())
    by_id = {c["case_id"]: c for c in doc["cases"]}

    assert by_id["ungraded-pass"]["score"] is None
    assert by_id["ungraded-pass"]["cost_usd"] is None
    assert by_id["ungraded-pass"]["latency_ms"] is None

    assert by_id["explicit-null"]["score"] is None
    assert by_id["explicit-null"]["cost_usd"] is None
    assert by_id["explicit-null"]["latency_ms"] is None

    assert by_id["explicit-zero"]["score"] == 0.0
    assert by_id["explicit-zero"]["cost_usd"] == 0.0
    assert by_id["explicit-zero"]["latency_ms"] == 0

    assert by_id["negative-telemetry"]["cost_usd"] is None
    assert by_id["negative-telemetry"]["latency_ms"] is None


def test_component_results_graders_and_multi_repeat_k() -> None:
    raw = {
        "results": {
            "prompts": [{"provider": "openai:gpt-4o-mini"}],
            "results": [
                {
                    "testCase": {"vars": {"case_id": "math-1"}},
                    "gradingResult": {
                        "pass": False,
                        "score": 0.5,
                        "componentResults": [
                            {"pass": True, "score": 1.0, "reason": "Valid JSON", "assertion": {"type": "is-json"}},
                            {"pass": False, "score": 0.0, "reason": "Missing total", "assertion": {"type": "contains"}},
                        ],
                    },
                },
                {
                    "testCase": {"vars": {"case_id": "math-1"}},
                    "gradingResult": {
                        "score": 1.0,
                        "componentResults": [
                            {"pass": True, "score": 1.0, "reason": "Valid JSON", "assertion": {"type": "is-json"}},
                            {"pass": True, "score": 1.0, "reason": "Contains 42", "assertion": {"type": "contains"}},
                        ],
                    },
                },
                {
                    "testCase": {"vars": {"case_id": "math-1"}},
                    "gradingResult": {
                        "pass": True,
                        "score": 1.0,
                        "reason": "All checks passed",
                        "componentResults": [
                            {"pass": True, "score": 1.0, "reason": "Valid JSON", "assertion": {"type": "is-json"}},
                        ],
                    },
                },
            ],
        }
    }
    doc = convert_promptfoo_results(
        raw,
        agent_key="math_agent",
        split="confirm-1",
        evidence_class="formal",
    )
    assert doc["run"]["k"] == 3
    assert doc["run"]["model_id"] == "openai:gpt-4o-mini"
    assert [c["attempt"] for c in doc["cases"]] == [0, 1, 2]
    assert doc["cases"][0]["passed"] is False
    assert doc["cases"][0]["score"] == 0.5
    assert doc["cases"][0]["diagnosis"] == "[fail] contains: Missing total"
    assert doc["cases"][1]["passed"] is True
    assert "[pass] is-json: Valid JSON" in doc["cases"][1]["diagnosis"]
    assert doc["cases"][2]["diagnosis"] == "All checks passed"


def test_model_extraction_fallbacks_and_multi_provider_ambiguity() -> None:
    # From config.providers
    from_cfg = convert_promptfoo_results(
        {"config": {"providers": [{"id": "bedrock:nova-pro"}]}, "results": [{"id": "c1", "success": True, "score": 1}]},
        agent_key="a", split="selection", evidence_class="development",
    )
    assert from_cfg["run"]["model_id"] == "bedrock:nova-pro"

    # From observed runtime.model_id
    from_runtime = convert_promptfoo_results(
        [{"id": "c1", "success": True, "score": 1, "response": {"model_id": "served-v2"}}],
        agent_key="a", split="selection", evidence_class="development",
    )
    assert from_runtime["run"]["model_id"] == "served-v2"

    # Multiple distinct providers without explicit model -> model_id omitted (not guessed)
    ambiguous = convert_promptfoo_results(
        [
            {"id": "c1", "provider": "openai:gpt-4o", "success": True, "score": 1},
            {"id": "c2", "provider": "anthropic:claude-sonnet", "success": True, "score": 1},
        ],
        agent_key="a", split="selection", evidence_class="development",
    )
    assert "model_id" not in ambiguous["run"]


def test_timestamp_normalization_epoch_and_naive_iso() -> None:
    ms_doc = convert_promptfoo_results(
        {"timestamp": 1773568800000, "results": [{"id": "c1", "success": True, "score": 1}]},
        **_base_kwargs(),
    )
    assert ms_doc["cases"][0]["created_at"].endswith("+00:00")

    naive_doc = convert_promptfoo_results(
        {"createdAt": "2026-03-15T10:00:00", "results": [{"id": "c1", "success": True, "score": 1}]},
        **_base_kwargs(),
    )
    assert naive_doc["cases"][0]["created_at"] == "2026-03-15T10:00:00+00:00"


@pytest.mark.parametrize(
    ("raw", "kwargs", "match"),
    [
        ([], _base_kwargs(), "no case results"),
        ({"results": {"results": []}}, _base_kwargs(), "no case results"),
        ("not-an-object", _base_kwargs(), "JSON object or array"),
        ([{"id": "c1", "success": True}], _base_kwargs(agent_key=""), "agent_key"),
        ([{"id": "c1", "success": True}], _base_kwargs(split="unknown_split"), "Invalid split"),
        ([{"id": "c1", "success": True}], _base_kwargs(evidence_class="bogus"), "Invalid evidence_class"),
        ([{"id": "c1", "success": True}], _base_kwargs(role="champion"), "Invalid role"),
        ([{"id": "c1", "success": True}], _base_kwargs(instruction_sha256="A" * 64), "instruction_sha256"),
        ([{"id": "c1", "success": True}], _base_kwargs(corpus_sha256="1234"), "corpus_manifest_sha256"),
        ([{"id": "c1", "success": True}], _base_kwargs(grader_set_sha256="g" * 64), "grader_set_sha256"),
        ([{"id": "c1", "success": True}], _base_kwargs(k=0), "k must be an integer >= 1"),
        ([{"id": "c1", "success": True}], _base_kwargs(k=True), "k must be an integer >= 1"),
        ([{"id": "c1", "success": True}], _base_kwargs(created_at="2026-03-15T10:00:00"), "timezone"),
        ([{"id": "c1", "success": True}], _base_kwargs(created_at="not-a-date"), "ISO 8601"),
        ([{"id": "c1", "success": True, "score": 1.5}], _base_kwargs(), r"\[0.0, 1.0\]"),
        ([{"id": "c1", "success": True, "score": -0.1}], _base_kwargs(), r"\[0.0, 1.0\]"),
        ([{"id": "c1", "success": True, "score": True}], _base_kwargs(), "non-numeric score"),
        ([{"id": "c1", "success": True}], _base_kwargs(model="a", model_id="b"), "conflicting"),
        (
            [{"id": "c1", "success": True}],
            _base_kwargs(corpus_sha256=SHA_A, corpus_manifest_sha256=SHA_B),
            "conflicting",
        ),
    ],
)
def test_validation_errors_are_clear_and_strict(raw: Any, kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        convert_promptfoo_results(raw, **kwargs)


def test_convert_promptfoo_file_and_cli_stdout_and_output_file(tmp_path: Path) -> None:
    inp = tmp_path / "pf.json"
    out_file = tmp_path / "results-v1.json"
    inp.write_text(
        json.dumps(
            {
                "evalId": "eval-cli-1",
                "results": {
                    "timestamp": "2026-03-15T12:00:00Z",
                    "results": [
                        {"testCase": {"vars": {"case_id": "c1"}}, "success": True, "score": 1.0, "cost": 0.002, "latencyMs": 320},
                        {"testCase": {"vars": {"case_id": "c2"}}, "success": False, "error": "upstream 503", "score": 0.0},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    # Direct file helper
    helper_doc = convert_promptfoo_file(inp, out_file, **_base_kwargs())
    assert json.loads(out_file.read_text(encoding="utf-8")) == helper_doc

    # CLI -> stdout
    stdout, stderr = io.StringIO(), io.StringIO()
    code = cli.main(
        [
            "convert", "promptfoo", str(inp),
            "--agent-key", "example_agent",
            "--split", "selection",
            "--evidence-class", "development",
            "--model", "claude-sonnet-4-5",
            "--instruction-sha256", SHA_A,
            "--corpus-sha256", SHA_B,
            "--grader-set-sha256", SHA_C,
        ],
        out=stdout,
        err=stderr,
    )
    assert code == 0
    assert stderr.getvalue() == ""
    cli_doc = json.loads(stdout.getvalue())
    assert cli_doc == helper_doc

    # CLI -> --output with schema-name aliases (--model-id, --corpus-manifest-sha256)
    cli_out = tmp_path / "cli-out.json"
    stdout2, stderr2 = io.StringIO(), io.StringIO()
    code2 = cli.main(
        [
            "convert", "promptfoo", str(inp),
            "--output", str(cli_out),
            "--agent-key", "example_agent",
            "--split", "selection",
            "--evidence-class", "development",
            "--model-id", "claude-sonnet-4-5",
            "--instruction-sha256", SHA_A,
            "--corpus-manifest-sha256", SHA_B,
            "--grader-set-sha256", SHA_C,
            "--role", "baseline",
            "--configuration-id", "cfg-9",
            "--run-id", "override-run-1",
        ],
        out=stdout2,
        err=stderr2,
    )
    assert code2 == 0
    assert stdout2.getvalue() == ""
    assert stderr2.getvalue() == ""
    written = json.loads(cli_out.read_text(encoding="utf-8"))
    assert written["run"]["role"] == "baseline"
    assert written["run"]["configuration_id"] == "cfg-9"
    assert all(c["run_id"] == "override-run-1" for c in written["cases"])


def test_cli_non_zero_exits_on_bad_input_or_missing_fields(tmp_path: Path) -> None:
    # Missing required flags -> argparse SystemExit(2)
    with pytest.raises(SystemExit) as exc:
        cli.main(["convert", "promptfoo", str(tmp_path / "missing.json")])
    assert exc.value.code == 2

    # Missing file -> exit 2
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(
        [
            "convert", "promptfoo", str(tmp_path / "does-not-exist.json"),
            "--agent-key", "a", "--split", "selection", "--evidence-class", "development",
        ],
        out=out, err=err,
    )
    assert code == 2
    assert "Error:" in err.getvalue()

    # Invalid JSON -> exit 2
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(
        [
            "convert", "promptfoo", str(bad_json),
            "--agent-key", "a", "--split", "selection", "--evidence-class", "development",
        ],
        out=out, err=err,
    )
    assert code == 2
    assert "not valid JSON" in err.getvalue()

    # Empty cases -> exit 2
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(
        [
            "convert", "promptfoo", str(empty),
            "--agent-key", "a", "--split", "selection", "--evidence-class", "development",
        ],
        out=out, err=err,
    )
    assert code == 2
    assert "no case results" in err.getvalue()

    # Invalid SHA-256 -> exit 2
    good = tmp_path / "good.json"
    good.write_text(json.dumps([{"id": "c1", "success": True, "score": 1.0}]), encoding="utf-8")
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(
        [
            "convert", "promptfoo", str(good),
            "--agent-key", "a", "--split", "selection", "--evidence-class", "development",
            "--instruction-sha256", "not-a-sha",
        ],
        out=out, err=err,
    )
    assert code == 2
    assert "instruction_sha256" in err.getvalue()
