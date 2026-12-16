"""Eval runs the rows of one scope and sends the prompt hash of each answer."""
from __future__ import annotations

import io

import pytest

from humax_sdk import Eval, HumaxError, TaskOutput

from conftest import ROWS

HASH = "c" * 64


@pytest.fixture
def held_out_q3(monkeypatch):
    monkeypatch.setitem(ROWS[2], "split", "held_out")


def run(client, task, **kw):
    out = io.StringIO()
    Eval("weather", task, ["States the value"], client=client, out=out, poll_s=0, **kw).run()
    return out.getvalue()


def prompts(aq) -> list[str]:
    by_id = {r["id"]: r["input"]["prompt"] for r in ROWS}
    return sorted(by_id[r["row_id"]] for r in aq.sent("POST", "/v1/experiments/upload")["results"])


def test_held_out_runs_only_the_final_check_rows_and_says_so(client, aq, held_out_q3):
    run(client, lambda row: "x", row_scope="held_out")
    assert prompts(aq) == ["question 3"]
    assert aq.sent("POST", "/v1/experiments/upload")["row_scope"] == "held_out"


def test_development_runs_every_other_row(client, aq, held_out_q3):
    run(client, lambda row: "x", row_scope="development")
    assert prompts(aq) == ["question 1", "question 2"]
    assert aq.sent("POST", "/v1/experiments/upload")["row_scope"] == "development"


def test_the_default_runs_every_row(client, aq, held_out_q3):
    run(client, lambda row: "x")
    assert prompts(aq) == ["question 1", "question 2", "question 3"]
    assert aq.row_splits == ["all"]
    assert aq.sent("POST", "/v1/experiments/upload")["row_scope"] == "all"


def test_held_out_on_a_version_without_final_check_rows_stops_before_the_task_runs(client, aq):
    calls = []
    with pytest.raises(HumaxError, match="Final check"):
        run(client, lambda row: calls.append(row) or "x", row_scope="held_out")
    assert calls == []


def test_an_unknown_scope_is_refused():
    with pytest.raises(HumaxError):
        Eval("weather", lambda row: "x", row_scope="final")


def test_the_prompt_hash_of_each_answer_is_sent_and_a_bad_one_is_left_out(client, aq):
    def task(row):
        return TaskOutput("x", model="vertex_ai/gemini-3.8-flash",
                          prompt_sha256={"question 1": HASH, "question 2": HASH.upper()}.get(row["prompt"], "not-a-hash"))

    said = run(client, task)
    by_id = {r["id"]: r["input"]["prompt"] for r in ROWS}
    sent = {by_id[r["row_id"]]: r for r in aq.sent("POST", "/v1/experiments/upload")["results"]}
    assert sent["question 1"]["prompt_sha256"] == HASH == sent["question 2"]["prompt_sha256"]
    assert "prompt_sha256" not in sent["question 3"]
    assert "prompt hash" in said


def test_a_scoped_run_leaves_out_a_rejected_row_as_the_server_does(client, aq, monkeypatch):
    monkeypatch.setitem(ROWS[1], "split", "held_out")
    monkeypatch.setitem(ROWS[2], "split", "held_out")
    monkeypatch.setitem(ROWS[2], "expected_status", "rejected")
    run(client, lambda row: "x", row_scope="held_out")
    assert prompts(aq) == ["question 2"]
