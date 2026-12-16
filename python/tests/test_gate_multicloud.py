"""Multi-cloud CLI parity, unified `humax gate` command, and JUnit XML output."""
from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET

import pytest

from humax_sdk import cli
from conftest import AGENT, DS, SC1


TASK = "d0000000-0000-0000-0000-000000000099"


def _run(client, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(list(argv), out=out, err=err, client=client)
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def gated_aq(aq):
    aq.tasks = [{
        "id": TASK, "name": "Release quality", "agent_id": AGENT, "dataset_id": DS,
        "bar": {"version": 3, "thresholds": [{"metric": "quality", "scorer_id": SC1, "value": 0.8}]},
    }]
    aq.task_verdict = {
        "status": "meets", "bar_version": 3, "experiment_id": aq.result["id"],
        "adoptable": True, "adopt_waits_for": [],
        "thresholds": [{"metric": "quality", "scorer_id": SC1, "scorer": "States the value",
                        "value": 0.8, "status": "meets", "observed": 0.95, "bound": 0.86, "cases": 30}],
        "requirements": [{"code": "held_out_present", "status": "meets"}],
    }
    return aq


@pytest.mark.parametrize("agent_kind,expected_target_kind,expected_scope", [
    ("agentcore_runtime", "agentcore", None),
    ("azure_foundry_agent", "azure_foundry_agent", "judges"),
    ("gcp_agent_engine", "gcp_agent_engine", "judges"),
    ("http", "http", "judges"),
])
def test_gate_succeeds_across_all_clouds_and_writes_valid_junit(
    client, gated_aq, tmp_path, agent_kind, expected_target_kind, expected_scope
):
    gated_aq.agents[0]["kind"] = agent_kind
    if agent_kind == "http":
        gated_aq.agents[0]["http_pr_checks_enabled"] = True
    junit = tmp_path / "gate.xml"
    code, out, err = _run(
        client, "gate", "--agent", "my-agent", "--budget", "2.00", "--max-requests", "15",
        "--poll", "0", "--junit", str(junit), "--json",
    )
    assert code == 0, err
    data = json.loads(out)
    assert data["exit_code"] == 0 and data["task"]["id"] == TASK
    sent = gated_aq.sent("POST", "/v1/experiments")
    assert sent["target"]["kind"] == expected_target_kind
    assert sent["scorer_ids"] == [SC1]
    if expected_scope is not None:
        assert sent["target"]["budget_scope"] == expected_scope
        assert sent["target"]["request_limit"] == 15
        assert sent["concurrency"] == 1
        assert "cost_note" in data
    root = ET.fromstring(junit.read_text(encoding="utf-8"))
    assert root.tag == "testsuites"
    assert root.attrib["tests"] == "2" and root.attrib["failures"] == "0" and root.attrib["errors"] == "0"
    names = [tc.attrib["name"] for tc in root.findall(".//testcase")]
    assert "quality · States the value" in names


def test_eval_run_supports_foundry_and_gcp_with_judge_scope(client, aq):
    for kind in ("azure_foundry_agent", "gcp_agent_engine"):
        aq.calls.clear()
        aq.agents[0]["kind"] = kind
        code, out, err = _run(
            client, "eval", "run", "--dataset", "weather", "--target", "my-agent",
            "--scorer", "States the value", "--budget", "1.50", "--max-requests", "12", "--poll", "0", "--json",
        )
        assert code == 0, err
        sent = aq.sent("POST", "/v1/experiments")
        assert sent["target"]["kind"] == kind
        assert sent["target"]["budget_scope"] == "judges"
        assert sent["target"]["request_limit"] == 12
        assert sent["concurrency"] == 1


def test_gate_fails_on_below_bar_and_emits_junit_failure(client, gated_aq, tmp_path):
    gated_aq.task_verdict.update(status="below", adoptable=False)
    gated_aq.task_verdict["thresholds"][0].update(status="below", observed=0.5, bound=0.41)
    junit = tmp_path / "below.xml"
    code, out, _ = _run(client, "gate", "--agent", "my-agent", "--task", TASK, "--budget", "1.00",
                        "--poll", "0", "--junit", str(junit))
    assert code == 1 and "Result: fail." in out
    root = ET.fromstring(junit.read_text(encoding="utf-8"))
    assert root.attrib["failures"] == "1"
    failure = root.find(".//testcase/failure")
    assert failure is not None and failure.attrib["type"] == "below_bar"


def test_gate_blocks_on_judge_validation_hold_and_emits_junit_error(client, gated_aq, tmp_path):
    gated_aq.task_verdict.update(
        status="unknown", adoptable=False, acceptance_reason="judge_not_validated",
        adopt_waits_for=[{"scorer_id": SC1, "name": "States the value", "stage": "triage"}],
    )
    junit = tmp_path / "hold.xml"
    code, out, _ = _run(client, "gate", "--agent", "my-agent", "--task", TASK, "--budget", "1.00",
                        "--poll", "0", "--junit", str(junit))
    assert code == 3 and "Judge validation" in out and "triage" in out
    root = ET.fromstring(junit.read_text(encoding="utf-8"))
    assert int(root.attrib["errors"]) >= 1
    hold = root.find(".//testcase/error[@type='judge_validation_hold']")
    assert hold is not None and hold.attrib["message"] == "triage"


def test_gate_preserves_below_bar_failure_when_judge_is_unvalidated(client, gated_aq, tmp_path):
    gated_aq.task_verdict.update(
        status="below", adoptable=False, acceptance_reason="judge_not_validated",
        adopt_waits_for=[{"scorer_id": SC1, "name": "States the value", "stage": "triage"}],
    )
    gated_aq.task_verdict["thresholds"][0].update(status="below", observed=0.5, bound=0.41)
    junit = tmp_path / "below_hold.xml"
    code, out, _ = _run(client, "gate", "--agent", "my-agent", "--task", TASK, "--budget", "1.00",
                        "--poll", "0", "--junit", str(junit))
    assert code == 1 and "Result: fail." in out
    root = ET.fromstring(junit.read_text(encoding="utf-8"))
    assert root.attrib["failures"] == "1"
    assert root.find(".//testcase/failure[@type='below_bar']") is not None


def test_gate_inspects_existing_experiment_without_starting_new_one(client, gated_aq, tmp_path):
    junit = tmp_path / "existing.xml"
    code, out, _ = _run(client, "gate", "--experiment", gated_aq.result["id"], "--poll", "0", "--junit", str(junit))
    assert code == 0 and "Result: pass." in out
    assert not any(m == "POST" for m, _, _ in gated_aq.calls)
    assert ET.fromstring(junit.read_text(encoding="utf-8")).attrib["failures"] == "0"


def test_gate_explains_held_out_required_for_api_key_runs(client, gated_aq):
    gated_aq.task_verdict.update(status="unknown", adoptable=False, acceptance_reason="held_out_required")
    code, out, _ = _run(client, "gate", "--agent", "my-agent", "--task", TASK, "--budget", "1.00", "--poll", "0")
    assert code == 3
    assert gated_aq.sent("POST", "/v1/experiments")["row_scope"] == "development"
    assert "Result: not judged. This run did not use Final check (held-out) rows." in out
    assert "gate --experiment" in out
