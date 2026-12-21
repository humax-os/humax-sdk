"""Commit-bound verification for humax gate --experiment --commit."""
from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET

import pytest

from conftest import AGENT, DS, SC1
from humax_sdk import cli, report
from humax_sdk.errors import HumaxError

TASK = "d0000000-0000-0000-0000-000000000099"
SHA_A = "a" * 40
SHA_A_UPPER = "A" * 40
SHA_B = "b" * 40
SHA_64 = "c" * 64


def _run(client, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(list(argv), out=out, err=err, client=client)
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def commit_aq(aq):
    aq.tasks = [{
        "id": TASK, "name": "Release quality", "agent_id": AGENT, "dataset_id": DS,
        "bar": {"version": 3, "thresholds": [{"metric": "quality", "scorer_id": SC1, "value": 0.8}]},
    }]
    aq.result["target"] = {"kind": "agentcore", "agent_id": AGENT, "commit_sha": SHA_A}
    aq.task_verdict = {
        "status": "meets", "bar_version": 3, "experiment_id": aq.result["id"],
        "adoptable": True, "adopt_waits_for": [],
        "thresholds": [{"metric": "quality", "scorer_id": SC1, "scorer": "States the value",
                        "value": 0.8, "status": "meets", "observed": 0.95, "bound": 0.86, "cases": 30}],
        "requirements": [{"code": "held_out_present", "status": "meets"}],
    }
    return aq


def test_gate_experiment_without_commit_stays_unchanged(client, commit_aq):
    commit_aq.result["target"].pop("commit_sha", None)
    code, out, _ = _run(client, "gate", "--experiment", commit_aq.result["id"], "--poll", "0")
    assert code == 0 and "Result: pass." in out
    assert len(commit_aq.verdict_queries) == 1
    assert dict(commit_aq.verdict_queries[0]) == {"task_id": TASK}


@pytest.mark.parametrize("stored,passed", [(SHA_A, SHA_A_UPPER), (SHA_64, SHA_64.upper())])
def test_gate_experiment_matching_commit_passes_case_insensitively_and_sends_query(
    client, commit_aq, stored, passed,
):
    commit_aq.result["target"]["commit_sha"] = stored
    code, out, _ = _run(
        client, "gate", "--experiment", commit_aq.result["id"], "--commit", passed, "--poll", "0",
    )
    assert code == 0 and "Result: pass." in out
    assert len(commit_aq.verdict_queries) == 1
    assert dict(commit_aq.verdict_queries[0]) == {"task_id": TASK, "commit_sha": passed}


@pytest.mark.parametrize("underlying_status", ["meets", "below"])
def test_gate_experiment_mismatched_commit_exits_3_with_clear_reason(
    client, commit_aq, tmp_path, underlying_status,
):
    commit_aq.task_verdict["status"] = underlying_status
    if underlying_status == "below":
        commit_aq.task_verdict["adoptable"] = False
        commit_aq.task_verdict["thresholds"][0]["status"] = "below"
    md = tmp_path / "report.md"
    junit = tmp_path / "gate.xml"
    code, out, _ = _run(
        client, "gate", "--experiment", commit_aq.result["id"], "--commit", SHA_B,
        "--poll", "0", "--json", "--report-file", str(md), "--junit", str(junit),
    )
    assert code == report.UNJUDGED
    payload = json.loads(out)
    assert payload["exit_code"] == report.UNJUDGED
    assert SHA_A in payload["reason"] and SHA_B in payload["reason"]
    assert "does not match" in payload["reason"]
    assert not any(m == "GET" and "/verdict" in p for m, p, _ in commit_aq.calls)
    assert "Result: not judged." in md.read_text(encoding="utf-8")
    root = ET.fromstring(junit.read_text(encoding="utf-8"))
    assert int(root.attrib["errors"]) == 1 and int(root.attrib["failures"]) == 0


@pytest.mark.parametrize("stored_sha", [None, "", "   "])
def test_gate_experiment_without_stored_commit_exits_3_with_clear_reason(
    client, commit_aq, tmp_path, stored_sha,
):
    if stored_sha is None:
        commit_aq.result["target"].pop("commit_sha", None)
    else:
        commit_aq.result["target"]["commit_sha"] = stored_sha
    junit = tmp_path / "unbound.xml"
    code, out, _ = _run(
        client, "gate", "--experiment", commit_aq.result["id"], "--commit", SHA_A,
        "--poll", "0", "--json", "--junit", str(junit),
    )
    assert code == report.UNJUDGED
    payload = json.loads(out)
    assert payload["exit_code"] == report.UNJUDGED
    assert "no recorded commit SHA" in payload["reason"]
    assert SHA_A in payload["reason"]
    assert not any(m == "GET" and "/verdict" in p for m, p, _ in commit_aq.calls)
    root = ET.fromstring(junit.read_text(encoding="utf-8"))
    assert int(root.attrib["errors"]) == 1 and int(root.attrib["failures"]) == 0


def test_gate_experiment_invalid_commit_sha_exits_2(client, commit_aq):
    code, _, err = _run(client, "gate", "--experiment", commit_aq.result["id"], "--commit", "not-a-sha")
    assert code == report.USAGE and "40 or 64" in err


def test_client_task_verdict_validates_commit_sha(client, commit_aq):
    with pytest.raises(HumaxError, match="40 or 64"):
        client.task_verdict(commit_aq.result["id"], TASK, commit_sha="short")


@pytest.mark.parametrize("reason,expected_text", [
    ("commit_mismatch", "does not match"),
    ("commit_unbound", "no recorded commit SHA"),
])
@pytest.mark.parametrize("status", ["unknown", "below"])
def test_report_task_outcome_treats_server_commit_reasons_as_unjudged(reason, expected_text, status):
    exp = {"id": "exp-1", "status": "completed"}
    verdict = {
        "experiment_id": "exp-1", "bar_version": 1, "status": status, "adoptable": False,
        "acceptance_reason": reason, "commit_sha": SHA_A if reason == "commit_mismatch" else None,
        "requested_commit_sha": SHA_B, "thresholds": [], "requirements": [],
    }
    code, message = report.task_outcome(exp, verdict)
    assert code == report.UNJUDGED
    assert message is not None and expected_text in message
