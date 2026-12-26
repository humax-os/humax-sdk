"""Task PR gates consume the existing API verdict; no model or endpoint calls."""
from copy import deepcopy
import json

import pytest

from humax_sdk import report
from conftest import AGENT, DS, SC1
from test_cli import run

TASK = "d0000000-0000-0000-0000-000000000001"


@pytest.fixture
def task_gate(aq):
    aq.tasks = [{"id": TASK, "name": "Answer questions", "agent_id": AGENT, "dataset_id": DS,
                 "bar": {"version": 2}}]
    aq.task_verdict = {"status": "meets", "bar_version": 2, "experiment_id": aq.result["id"],
                       "thresholds": [{"metric": "quality", "value": 0.8, "scorer_id": SC1,
                                       "status": "meets", "observed": 1, "bound": 0.91, "cases": 30}],
                       "requirements": []}
    return aq


@pytest.mark.parametrize("reference", [TASK, "Answer questions"])
def test_named_task_passes_only_with_the_candidate_server_verdict(client, task_gate, reference, tmp_path):
    path = tmp_path / "task.md"
    code, output, err = run(client, "--compare-to", "current", "--task", reference,
                            "--json", "--report-file", str(path))
    result = json.loads(output)
    assert code == 0 and "Error:" not in err
    assert result["task"]["id"] == TASK and result["task_verdict"] == task_gate.task_verdict
    assert "Result: meets the task bar." in path.read_text()
    assert "91.0% lower bound" in path.read_text() and "bar: ≥ 80.0%" in path.read_text()
    assert len([p for m, p, _ in task_gate.calls if m == "POST"]) == 1


def test_task_gate_needs_no_comparison_when_scorers_are_explicit(client, task_gate):
    code, output, _ = run(client, "--scorer", "States the value", "--task", TASK)
    assert code == 0 and "Result: pass. The candidate meets the task's signed bar." in output
    assert not any(p == "/v1/compare" for _, p, _ in task_gate.calls)


@pytest.mark.parametrize("reference", ["", "   "])
def test_empty_task_selector_refuses_before_any_call(client, aq, reference):
    code, _, err = run(client, "--compare-to", "current", "--task", reference)
    assert code == 2 and "--task needs" in err and not aq.calls


@pytest.mark.parametrize("status,code", [("below", 1), ("unknown", 3)])
def test_required_slice_uses_server_overall_verdict_and_reports_its_bound(client, task_gate, tmp_path, status, code):
    threshold = {**task_gate.task_verdict["thresholds"][0], "cases": 10, "observed": 0.7,
                 "bound": 0.4321 if status == "below" else None, "status": status}
    task_gate.task_verdict.update(status=status, aggregate_status="meets", slice_metadata_status="valid",
        worst_slice={"dimension": "language", "value": "tr", "status": status},
        slices=[{"dimension": "language", "value": "tr", "cases": 10, "status": status, "thresholds": [threshold]}])
    path = tmp_path / "slice.md"
    actual, output, _ = run(client, "--compare-to", "current", "--task", TASK, "--report-file", str(path))
    assert actual == code
    for text in (output, path.read_text()):
        assert f"Worst required slice: language=tr ({status})" in text
        assert f"Required slice language=tr: {status}, 10 cases" in text
        assert ("43.2% lower bound" if status == "below" else "unknown lower bound") in text


def test_missing_slice_tag_stays_unknown_and_is_reported(client, task_gate, tmp_path):
    task_gate.task_verdict.update(status="unknown", slice_metadata_status="unknown", slices=[{
        "dimension": "entity", "value": None, "cases": 3, "status": "unknown", "thresholds": [],
        "reason": "missing_slice_tag"}])
    path = tmp_path / "missing-tag.md"
    code, _, _ = run(client, "--compare-to", "current", "--task", TASK, "--report-file", str(path))
    assert code == 3
    assert "Slice metadata: unknown" in path.read_text() and "missing slice tag" in path.read_text()


@pytest.mark.parametrize("comparison", ["improvement", "no_clear_difference"])
def test_below_task_blocks_even_when_comparison_would_pass(client, task_gate, comparison, tmp_path):
    task_gate.compare["verdict"] = comparison
    task_gate.task_verdict["status"] = "below"
    task_gate.task_verdict["thresholds"][0].update(status="below", observed=0.7, bound=0.55)
    path = tmp_path / "task.md"
    code, output, _ = run(client, "--compare-to", "current", "--fail-on", "regression", "--task", TASK,
                          "--json", "--report-file", str(path))
    assert code == 1 and "below the task's signed bar version 2" in json.loads(output)["reason"]
    assert "Result: below the task bar." in path.read_text() and "55.0% lower bound" in path.read_text()


@pytest.mark.parametrize("short", [True, False, None])
def test_a_verdict_below_only_for_too_few_questions_says_so_and_still_exits_1(client, task_gate, tmp_path, short):
    """The words come from the server's field. An older server sends none, and the output stays as it was."""
    field = {} if short is None else {"too_few_questions": short}
    row = {**task_gate.task_verdict["thresholds"][0], "status": "below", "observed": 0.9, "bound": 0.7, **field}
    task_gate.task_verdict.update(status="below", thresholds=[row], **field, slices=[
        {"dimension": "language", "value": "tr", "cases": 10, "status": "below", "thresholds": [row], **field}])
    path = tmp_path / "short.md"
    code, output, _ = run(client, "--compare-to", "current", "--task", TASK, "--report-file", str(path))
    assert code == 1
    words = ", not enough questions" if short else ""
    assert f"signed bar version 2{': not enough questions to confirm it' if short else ''}." in output
    assert f"Result: below the task bar{words}." in path.read_text()
    for text in (output, path.read_text()):
        assert f"): below{words}. Signed bar version 2." in text.replace("\\", "")
        assert f"70.0% lower bound; bar: ≥ 80.0%. below{words}." in text
        assert f"Required slice language=tr: below{words}, 10 cases." in text


def test_one_must_pass_failure_blocks_and_reports_the_exact_server_bound(client, task_gate, tmp_path):
    task_gate.task_verdict.update(status="below", thresholds=[{
        "metric": "must_pass", "value": 0, "scorer_id": SC1, "category": "refuse", "status": "below",
        "must_pass_status": "below", "paired_quality_status": "meets", "failures": 1, "cases": 30,
        "bound": 0.143234, "unresolved": 0}])
    path = tmp_path / "must-pass.md"
    code, output, _ = run(client, "--compare-to", "current", "--task", TASK, "--report-file", str(path))
    assert code == 1
    for text in (output, path.read_text()):
        assert "1 failures in 30 cases, failure rate up to 14.3%" in text
        assert "must-pass half: below; paired answerable half: meets" in text


@pytest.mark.parametrize("change", [
    {"status": "unknown"}, {"status": "not_evaluable"}, {"status": "unrecognized"},
    {"experiment_id": "another-experiment"}, {"bar_version": None}, {"bar_version": True},
    {"thresholds": []}, {"acceptance_reason": "held_out_required"},
    {"adopt_waits_for": "pending"}, {"adopt_waits_for": {"pending": True}}, {"adopt_waits_for": 123},
    {"requirements": [{"code": "slice_coverage", "status": "unknown"}]},
    {"thresholds": [{"metric": "must_pass", "status": "meets", "failures": 1}]},
    {"thresholds": [{"metric": "quality", "status": "unknown"}]},
])
def test_unknown_incomplete_or_conflicting_task_evidence_cannot_pass(client, task_gate, change):
    task_gate.task_verdict.update(deepcopy(change))
    code, output, _ = run(client, "--compare-to", "current", "--task", TASK, "--json")
    assert code == 3 and json.loads(output)["reason"]
    if "adopt_waits_for" in change:
        assert report.task_lines({"id": TASK, "name": "Answer questions"}, task_gate.task_verdict)
        assert report.junit_xml({"exit_code": 3, "task": {"id": TASK, "name": "Answer questions"},
                                 "task_verdict": task_gate.task_verdict})


def test_unavailable_task_verdict_keeps_the_run_without_retrying_it(client, task_gate, tmp_path):
    task_gate.errors[("GET", f"/v1/experiments/{task_gate.result['id']}/verdict")] = (
        409, {"code": "no_bar", "message": "The task bar is unavailable."})
    path = tmp_path / "unknown.md"
    code, output, _ = run(client, "--compare-to", "current", "--task", TASK,
                          "--json", "--report-file", str(path))
    assert code == 3 and json.loads(output)["task_verdict"] is None
    assert "Result: not judged." in path.read_text()
    assert len([p for m, p, _ in task_gate.calls if m == "POST"]) == 1


@pytest.mark.parametrize("change", [{"agent_id": "another-agent"}, {"dataset_id": "another-dataset"}, {"bar": None}])
def test_wrong_agent_dataset_or_unsigned_task_refuses_before_submission(client, task_gate, change):
    task_gate.tasks[0].update(change)
    code, _, err = run(client, "--compare-to", "current", "--task", TASK)
    assert code == 2 and err
    assert not any(m == "POST" for m, _, _ in task_gate.calls)


def test_ambiguous_task_name_refuses_before_submission(client, task_gate):
    task_gate.tasks.append({**task_gate.tasks[0], "id": "another-task"})
    code, _, err = run(client, "--compare-to", "current", "--task", "Answer questions")
    assert code == 2 and "More than one task" in err
    assert not any(m == "POST" for m, _, _ in task_gate.calls)


def test_comparison_regression_still_blocks_a_task_that_meets(client, task_gate):
    task_gate.compare["verdict"] = "regression"
    code, output, _ = run(client, "--compare-to", "current", "--fail-on", "regression", "--task", TASK)
    assert code == 1 and "Regression on" in output


def test_task_failure_is_retained_even_with_other_unresolved_scoring(task_gate):
    task_gate.result["summary"]["scorers"][0]["pending"] = 1
    task_gate.task_verdict["status"] = "below"
    code, _ = report.outcome(task_gate.result, None, None, compare_wanted=False, fail_on=None,
                            task_wanted=True, task_verdict=task_gate.task_verdict)
    assert code == 1


def test_latency_and_cost_lines_never_read_better_than_they_are():
    """A limit prints exactly, an upper bound and a measured cost round up, and a cost bound names its ceiling."""
    from humax_sdk import report

    bound = {"eligible": True, "cost_ceiling_usd": "0.2", "cost_runs_before_ceiling": 0, "cost_requests_before_ceiling": True,
             "cost_scopes": ["model_tokens"]}
    lines = report.task_lines({"name": "Fictional task", "id": "t"}, {"status": "meets", "bar_version": 1, "thresholds": [
        {"metric": "cost_per_correct_task_usd", "value": .1, "observed": .07, "bound": .0904162470004, "status": "meets",
         "resource_bound": bound},
        {"metric": "cost_per_correct_task_usd", "value": .005, "observed": .0149, "bound": None, "status": "below"},
        {"metric": "cost_per_correct_task_usd", "value": .1, "observed": .10429, "bound": None, "status": "below",
         "cost_is_lower_bound": True},
        {"metric": "latency_p95_ms", "value": 2000, "observed": 1996, "bound": 2004, "status": "unknown",
         "resource_bound": {"eligible": True}}]})
    assert lines[1] == "  Cost per fully correct task (USD): 0.070000 observed, upper bound 0.090417; bar: ≤ 0.1. meets."
    assert lines[2] == ("    holds only if no question can cost more than 0.2; a declared ceiling, not checked by Humax OS; "
                        "set after cost was already stored for this agent in its requests; "
                        "cost is the model usage the agent itself reported, with cache tokens not priced")
    # Two decimals printed these as "0.01 observed; bar: ≤ 0.01" and "0.10".
    assert lines[3] == "  Cost per fully correct task (USD): 0.014900 observed; bar: ≤ 0.005. below."
    assert lines[4] == "  Cost per fully correct task (USD): 0.104290 known lower bound; bar: ≤ 0.1. below."
    assert lines[5] == "  Latency p95 (ms): 1996 observed, upper bound 2004; bar: ≤ 2000. unknown."


def test_the_ceiling_line_claims_only_what_was_counted_and_a_breaching_lower_bound_prints_over_its_limit():
    def note(**seen):
        row = {"metric": "cost_per_correct_task_usd", "value": .1, "observed": .07, "bound": .09, "status": "meets",
               "resource_bound": {"eligible": True, "cost_ceiling_usd": "0.2", **seen}}
        return report.task_lines({"name": "Fictional task", "id": "t"}, {"status": "meets", "bar_version": 1, "thresholds": [row]})[2]

    assert note(cost_runs_before_ceiling=0, cost_agent_runs_before_ceiling=0, cost_requests_before_ceiling=False).endswith(
        "no saved test and no stored request of this agent had shown a cost when it was set "
        "(Playground tries and removed tests or requests were not counted)")
    assert note(cost_runs_before_ceiling=0).endswith(
        "no saved test of this agent had shown a cost when it was set "
        "(Playground tries, live requests and removed tests were not counted)")
    assert note(cost_runs_before_ceiling=0, cost_agent_runs_before_ceiling=0, cost_requests_before_ceiling=True).endswith(
        "set after cost was already stored for this agent in its requests")
    assert "before any test" not in note(cost_runs_before_ceiling=0)
    assert note().endswith("not checked by Humax OS")  # Nothing recorded, nothing claimed.

    lines = report.task_lines({"name": "Fictional task", "id": "t"}, {"status": "below", "bar_version": 1, "thresholds": [
        {"metric": "cost_per_correct_task_usd", "value": .1, "observed": .1000004, "bound": None, "status": "below",
         "cost_is_lower_bound": True},
        {"metric": "cost_per_correct_task_usd", "value": .1, "observed": .0999999, "bound": None, "status": "unknown",
         "cost_is_lower_bound": True}]})
    # Six decimals rounded down printed "0.100000 known lower bound" beside "bar: ≤ 0.1".
    assert lines[1] == "  Cost per fully correct task (USD): 0.1000004 known lower bound; bar: ≤ 0.1. below."
    assert lines[2] == "  Cost per fully correct task (USD): 0.099999 known lower bound; bar: ≤ 0.1. unknown."
