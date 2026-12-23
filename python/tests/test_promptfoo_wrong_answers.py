"""A wrong answer in a promptfoo export arrives as a wrong answer, not as "not scored".

``fixtures/promptfoo-0.128.0.json`` is a real export: promptfoo 0.128.0 ran against a
local provider and a local grader that refuses. Token counts and stack traces are cut.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from humax_sdk.promptfoo import convert_promptfoo_results

EXPORT = json.loads((Path(__file__).parent / "fixtures" / "promptfoo-0.128.0.json").read_text(encoding="utf-8"))
ROWS = {row["testCase"]["description"]: row for row in EXPORT["results"]["results"]}


def _convert(*rows: dict[str, Any], version: str | None = "0.128.0") -> list[dict[str, Any]]:
    raw: dict[str, Any] = {"results": {"version": 3, "results": list(rows)}}
    if version is not None:
        raw["metadata"] = {"promptfooVersion": version}
    return convert_promptfoo_results(raw, agent_key="a", split="selection", evidence_class="development")["cases"]


def _row(description: str, **changes: Any) -> dict[str, Any]:
    row = copy.deepcopy(ROWS[description])
    for key, value in changes.items():
        if value is ...:
            row.pop(key, None)
        else:
            row[key] = value
    return row


# description of the row in the export, failureReason, has an error text, success, score -> decision, score
REAL_ROWS = [
    ("right answer", 0, False, True, 1, "pass", 1.0),
    ("wrong answer", 1, True, False, 0, "fail", 0.0),
    ("half right", 1, True, False, 0.5, "fail", 0.5),
    ("below threshold", 1, True, False, 0.5, "fail", 0.5),
    ("above threshold", 0, False, True, 0.5, "pass", 0.5),
    ("empty reason", 1, False, False, 0, "fail", 0.0),
    ("check code crashes", 1, True, False, 0, "fail", 0.0),
    ("no checks", 0, False, True, 1, "pass", 1.0),
    ("refused call", 2, True, False, 0, "blocked", None),
    ("thrown call", 2, True, False, 0, "blocked", None),
    ("no output", 2, True, False, 0, "blocked", None),
    ("slow call", 2, True, False, 0, "blocked", None),
    ("judge refused", 1, True, False, 0, "blocked", None),
    ("judge refused and one check wrong", 1, True, False, 0, "blocked", None),
    ("judge refused and one check right, low threshold", 0, False, True, 0.5, "pass", 0.5),
]


def test_the_table_covers_every_row_of_the_export() -> None:
    assert {case[0] for case in REAL_ROWS} == set(ROWS)


@pytest.mark.parametrize(("name", "reason", "has_error", "success", "score", "decision", "want_score"), REAL_ROWS,
                         ids=[case[0] for case in REAL_ROWS])
def test_each_row_of_a_real_export(name: str, reason: int, has_error: bool, success: bool, score: float,
                                   decision: str, want_score: float | None) -> None:
    row = ROWS[name]
    assert (row["failureReason"], bool(row.get("error")), row["success"], row["score"]) == (reason, has_error, success, score)

    [case] = _convert(row)

    assert (case["decision"], case["score"]) == (decision, want_score)
    assert case["passed"] is (decision == "pass")
    assert case["evaluable"] is (decision != "blocked")
    assert case["execution_status"] == ("incomplete" if decision == "blocked" else "completed")
    assert case["reason_code"] == ("not_evaluable" if decision == "blocked" else None)
    # The format refuses an `error` on a scored case, so the reason of a wrong answer is the diagnosis.
    assert ("error" in case) is (decision == "blocked")
    if row.get("error"):
        assert case["diagnosis"] == row["error"]


def test_the_counts_match_promptfoo_except_for_the_two_refused_judges() -> None:
    decisions = [case["decision"] for case in _convert(*ROWS.values())]
    stats = EXPORT["results"]["stats"]
    assert decisions.count("pass") == stats["successes"] == 4
    assert decisions.count("fail") == stats["failures"] - 2 == 5
    assert decisions.count("blocked") == stats["errors"] + 2 == 6


BLOCKED_AS_BEFORE = {
    "an export without failureReason": (_row("wrong answer", failureReason=...), "0.128.0"),
    "failureReason 0 with an error text": (_row("wrong answer", failureReason=0), "0.128.0"),
    "failureReason 1 on a row that passed": (_row("wrong answer", success=True), "0.128.0"),
    "failureReason that is not a number": (_row("wrong answer", failureReason=True), "0.128.0"),
    "a refused call marked as a failed check": (_row("refused call", failureReason=1), "0.128.0"),
    "a version that does not mark a refused judge": (_row("wrong answer"), "0.121.5"),
    "a file that names no version": (_row("wrong answer"), None),
    # Promptfoo 0.105 to 0.117 write such a file: the reason in `error`, no version, and no mark on a refused judge.
    "a refused judge in a file that names no version": (_row("judge refused", gradingResult=None), None),
    "a version that is not a number": (_row("wrong answer"), "canary"),
}


@pytest.mark.parametrize("name", BLOCKED_AS_BEFORE)
def test_rows_that_stay_not_scored(name: str) -> None:
    row, version = BLOCKED_AS_BEFORE[name]
    [case] = _convert(row, version=version)
    assert (case["decision"], case["score"], case["evaluable"]) == ("blocked", None, False)
    assert case["error"] == row["error"]


@pytest.mark.parametrize("version", ["0.121.7", "0.128.0", "v0.128.0", "1.0.0"])
def test_a_wrong_answer_counts_from_the_first_version_that_marks_a_refused_judge(version: str) -> None:
    [case] = _convert(_row("wrong answer"), version=version)
    assert (case["decision"], case["score"]) == ("fail", 0.0)


def test_a_wrong_answer_without_grading_details_keeps_its_reason() -> None:
    # PROMPTFOO_STRIP_GRADING_RESULT writes null here.
    row = _row("wrong answer", gradingResult=None)
    [case] = _convert(row)
    assert (case["decision"], case["diagnosis"]) == ("fail", row["error"])


def test_a_harness_timeout_is_never_a_wrong_answer() -> None:
    row = _row("wrong answer", response={"output": "late", "metadata": {"harnessTimeout": True}})
    [case] = _convert(row)
    assert (case["decision"], case["score"]) == ("blocked", None)
