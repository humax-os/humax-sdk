"""Regression tests for promptfoo providerResponse errors, timeouts, and non-evaluable scores."""
from __future__ import annotations

from humax_sdk.promptfoo import convert_promptfoo_results


def test_provider_response_errors_timeouts_and_failure_reason_block_with_null_score() -> None:
    raw = {
        "results": [
            {
                "id": "prov-err",
                "success": False,
                "score": 0.0,
                "providerResponse": {"error": "Upstream provider timeout"},
            },
            {
                "id": "prov-timeout",
                "success": False,
                "score": 0.0,
                "providerResponse": {"metadata": {"harnessTimeout": True}},
            },
            {
                "id": "fail-reason-2",
                "success": False,
                "score": 0.0,
                "failureReason": 2,
            },
            {
                "id": "identity-conflict",
                "success": True,
                "score": 1.0,
                "response": {"model_id": "model-a"},
                "providerResponse": {"metadata": {"model_id": "model-b"}},
            },
        ]
    }

    doc = convert_promptfoo_results(
        raw,
        agent_key="example_agent",
        split="selection",
        evidence_class="development",
        model="claude-sonnet-4-5",
    )
    by_id = {case["case_id"]: case for case in doc["cases"]}

    for case_id in ("prov-err", "prov-timeout", "fail-reason-2", "identity-conflict"):
        case = by_id[case_id]
        assert case["evaluable"] is False
        assert case["passed"] is False
        assert case["decision"] == "blocked"
        assert case["execution_status"] == "incomplete"
        assert case["score"] is None

    assert by_id["prov-err"]["error"] == "Upstream provider timeout"
    assert by_id["prov-err"]["reason_code"] == "not_evaluable"
    assert by_id["prov-timeout"]["reason_code"] == "not_evaluable"
    assert by_id["fail-reason-2"]["reason_code"] == "not_evaluable"
    assert by_id["identity-conflict"]["reason_code"] == "identity_mismatch"
