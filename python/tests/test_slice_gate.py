"""The PR check's per-slice rule reads the server's per-slice compare. No model or endpoint calls."""
from __future__ import annotations

import io
import json
from copy import deepcopy
from pathlib import Path

import pytest

from humax_sdk import cli, report
from conftest import AGENT, BASE, DS, SC1
from test_cli import run

TASK = "d0000000-0000-0000-0000-000000000001"
GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "slice-rule-off.json").read_text(encoding="utf-8"))


def scorer(verdict: str, improved: int, regressed: int, unchanged: int) -> dict:
    return {"scorer_id": SC1, "name": "States the value", "base_mean": 0.5, "candidate_mean": 0.5,
            "difference": (improved - regressed) / (improved + regressed + unchanged), "improved": improved,
            "regressed": regressed, "unchanged": unchanged, "excluded": 0, "verdict": verdict, "status": "compared",
            "interval": {"lower": None, "upper": None, "method": "bonferroni-clopper-pearson-discordance",
                         "alpha": 0.025}, "alpha_improvement": 0.025, "alpha_regression": 0.05}


def sliced(fi: str = "regression") -> dict:
    """English gains, Finnish loses 25 of 50 (or not), Swedish is too small to tell."""
    fi_scorer = scorer("regression", 0, 25, 25) if fi == "regression" else scorer("no_clear_difference", 2, 3, 45)
    return {
        "dimensions": ["language"], "missing_dimensions": [], "tested": 2, "comparisons": 2,
        "alpha_improvement": 0.025, "alpha_regression": 0.05, "min_difference": None, "discordance": 0.3,
        "discordance_source": "default", "slice_metadata_status": "valid",
        "verdict": "regression" if fi == "regression" else "improvement",
        "slices": [
            {"dimension": "language", "value": "en", "rows": 100, "units": 100, "clusters": None,
             "min_difference": 0.185, "result": "improvement", "driven_by": [SC1],
             "scorers": [scorer("improvement", 60, 0, 40)]},
            {"dimension": "language", "value": "fi", "rows": 50, "units": 50, "clusters": None,
             "min_difference": 0.256, "result": fi, "driven_by": [SC1] if fi == "regression" else [],
             "scorers": [fi_scorer]},
            {"dimension": "language", "value": "sv", "rows": 8, "units": 8, "clusters": None,
             "min_difference": None, "result": "undetectable", "driven_by": [], "scorers": []},
        ]}


@pytest.fixture
def gain(aq):
    """The overall compare is a clear gain."""
    aq.compare["verdict"], aq.compare["decision"], aq.compare["driven_by"] = "improvement", "adopt_candidate", [SC1]
    aq.compare["scorers"] = [scorer("improvement", 60, 33, 65)]
    aq.slice_compare = sliced()
    return aq


def slice_queries(aq) -> list[list[tuple[str, str]]]:
    return [[(k, v) for k, v in q if k.startswith("slice")] for q in aq.compare_queries]


# ── Tests first: the cases the issue names ─────────────────────────────────

def test_a_gain_overall_with_a_regression_in_one_slice_fails(client, gain, tmp_path):
    path = tmp_path / "report.md"
    code, out, err = run(client, "--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language",
                         "--report-file", str(path))
    assert code == report.REGRESSION and "Error:" not in err
    assert slice_queries(gain) == [[("slice", "language")]]
    assert "Result: fail. Regression in slice language=fi on States the value." in out
    md = path.read_text()
    assert "Result: regression." in md and "Regression in slice language=fi on States the value." in md
    # Every slice is listed with its result and N.
    for text in (out, md.replace("\\", "")):
        assert "language=en: Improvement. N=100 rows." in text
        assert "language=fi: Regression on States the value. N=50 rows." in text
        assert "language=sv: Too small to tell, cannot show a clear difference. N=8 rows." in text


def test_without_the_slice_regression_the_same_gain_passes(client, gain):
    gain.slice_compare = sliced(fi="no_clear_difference")
    code, out, _ = run(client, "--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language")
    assert code == report.OK
    assert "language=fi: No clear difference. N=50 rows." in out
    assert "Result: pass. No regression, and no regression in a tested slice." in out


def test_small_slices_are_reported_as_undetectable_never_pass_or_fail(client, gain):
    # Only the 8 Swedish rows regressed, and they are too few to tell: the check passes and says so.
    gain.slice_compare = sliced(fi="no_clear_difference")
    gain.slice_compare["slices"][2].update(min_difference=0.62)
    gain.slice_compare["min_difference"] = 0.2  # The server says which difference it used.
    code, out, _ = run(client, "--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language",
                       "--slice-min-difference", "0.2")
    assert code == report.OK
    assert slice_queries(gain) == [[("slice", "language"), ("slice_min_difference", "0.2")]]
    assert "language=sv: Too small to tell, can only show a difference of about 0.62 or more. N=8 rows." in out
    assert "Slices that cannot show a difference of 0.2 are too small to tell. They are never a pass or a fail." in out
    # A result the server did not send cannot turn an undetectable slice into a fail or a pass.
    gain.slice_compare["slices"][2]["scorers"] = [scorer("regression", 0, 8, 0)]
    code, out, _ = run(client, "--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language",
                       "--slice-min-difference", "0.2")
    assert code == report.UNJUDGED and "per-slice comparison could not be verified" in out


def test_the_output_shows_the_alpha_split_over_scorers_times_slices(client, gain):
    gain.slice_compare.update(comparisons=4, alpha_improvement=0.0125)
    _, out, _ = run(client, "--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language")
    assert ("2 of 3 slices tested. An improvement in a slice needs each scorer's evidence at 0.0125 per side "
            "(the alpha split over 4 comparisons: scorers times tested slices). A regression needs 0.05 per side.") in out


def test_rule_off_gives_the_old_result_byte_for_byte(client, aq, tmp_path):
    # The fixture was recorded from the code before per-slice gating (task gate, compare and --fail-on regression).
    aq.tasks = [{"id": TASK, "name": "Answer questions", "agent_id": AGENT, "dataset_id": DS, "bar": {"version": 2}}]
    aq.task_verdict = {"status": "meets", "bar_version": 2, "experiment_id": aq.result["id"],
                       "thresholds": [{"metric": "quality", "value": 0.8, "scorer_id": SC1,
                                       "status": "meets", "observed": 1, "bound": 0.91, "cases": 30}],
                       "requirements": []}
    aq.slice_compare = sliced()  # Never asked for, so never sent.
    for mode, extra in (("json", ["--json"]), ("text", [])):
        aq.statuses = ["running", "completed"]
        path = tmp_path / f"{mode}.md"
        out, err = io.StringIO(), io.StringIO()
        code = cli.main(["eval", "run", "--dataset", "weather", "--target", "my-agent", "--poll", "0", "--budget", "1",
                         "--compare-to", "current", "--fail-on", "regression", "--task", TASK,
                         "--report-file", str(path), *extra], out=out, err=err, client=client)
        got = {"code": code, "out": out.getvalue(), "err": err.getvalue(), "report": path.read_text(encoding="utf-8")}
        assert got == GOLDEN[mode]
    assert all(q == [("base", BASE), ("candidate", aq.result["id"])] for q in aq.compare_queries)


# ── Next to the task verdict, and what cannot be checked ───────────────────

def test_slices_are_listed_next_to_the_task_verdict(client, gain, tmp_path):
    gain.tasks = [{"id": TASK, "name": "Answer questions", "agent_id": AGENT, "dataset_id": DS, "bar": {"version": 2}}]
    gain.task_verdict = {"status": "meets", "bar_version": 2, "experiment_id": gain.result["id"],
                         "thresholds": [{"metric": "quality", "value": 0.8, "scorer_id": SC1,
                                         "status": "meets", "observed": 1, "bound": 0.91, "cases": 30}],
                         "requirements": []}
    path = tmp_path / "task.md"
    code, out, _ = run(client, "--compare-to", "current", "--fail-on", "regression", "--task", TASK,
                       "--fail-on-slice", "language", "--report-file", str(path), "--json")
    result = json.loads(out)
    assert code == report.REGRESSION and result["exit_code"] == 1
    assert result["slice_rule"] == {"dimensions": ["language"], "min_difference": None}
    assert result["compare"]["slice_compare"] == gain.slice_compare
    md = path.read_text().replace("\\", "")
    task_at, slices_at = md.index("Task &quot;Answer questions&quot;"), md.index("Slice rule: a regression in any slice")
    assert task_at < slices_at and "N=50 rows" in md[slices_at:]


def test_a_dimension_without_tags_or_a_missing_slice_result_is_not_judged(client, gain):
    gain.slice_compare.update(dimensions=["language", "entity"], missing_dimensions=["entity"])
    code, out, _ = run(client, "--compare-to", "current", "--fail-on", "regression",
                       "--fail-on-slice", "language", "--fail-on-slice", "entity")
    assert code == report.UNJUDGED
    assert "No compared row has a tag for entity, so the slice rule cannot be checked." in out
    assert "entity: no compared row has a tag." in out
    gain.slice_compare = None  # An older server ignores the parameter.
    code, out, _ = run(client, "--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language")
    assert code == report.UNJUDGED and "per-slice comparison could not be verified" in out


@pytest.mark.parametrize("mutate", [
    lambda s: s["slices"][1].update(result="no_clear_difference"),  # Says no difference, but a scorer regressed.
    lambda s: s["slices"][1].update(result="no_clear_difference", scorers=[{**s["slices"][1]["scorers"][0], "status": "not_compared", "verdict": "no_clear_difference"}]),
    lambda s: s["slices"][0].update(dimension="entity"),
    lambda s: s["slices"][0].update(rows=0),
    lambda s: s.update(slices=[]),
    lambda s: s.update(min_difference=0.3),  # Not the difference the check asked for.
    lambda s: s.update(slice_metadata_status="unknown"),
])
def test_a_slice_result_that_does_not_add_up_cannot_pass(gain, mutate):
    cmp = {**gain.compare, "slice_compare": deepcopy(gain.slice_compare)}
    mutate(cmp["slice_compare"])
    assert report.slice_outcome(cmp, ["language"])[0] == report.UNJUDGED


@pytest.mark.parametrize("argv,words", [
    (["--compare-to", "current", "--fail-on-slice", "language"], "--fail-on-slice needs --fail-on regression"),
    (["--compare-to", "current", "--fail-on", "regression", "--slice-min-difference", "0.2"],
     "--slice-min-difference needs --fail-on-slice"),
    (["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language",
      "--slice-min-difference", "1.5"], "above 0 and at most 1"),
    (["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", " "], "--fail-on-slice needs"),
])
def test_bad_slice_options_refuse_before_any_call(client, aq, argv, words):
    code, _, err = run(client, *argv)
    assert code == report.USAGE and words in err and not aq.calls
