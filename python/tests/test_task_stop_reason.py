"""Stop reason reported by a task on TaskOutput and uploaded by Eval.run()."""
from __future__ import annotations

import io

from humax_sdk import Eval, TaskOutput
from humax_sdk.evals import MAX_STOP_REASON_CHARS

from conftest import ROWS


def run(client, task, **kw):
    kw.setdefault("scorers", ["States the value"])
    out = io.StringIO()
    Eval("weather", task, client=client, out=out, poll_s=0, **kw).run()
    return out.getvalue()


def sent(aq) -> dict[str, dict]:
    prompt = {r["id"]: r["input"]["prompt"] for r in ROWS}
    return {prompt[r["row_id"]]: r for r in aq.sent("POST", "/v1/experiments/upload")["results"]}


def test_task_output_stop_reason_is_sent_and_trimmed(client, aq):
    max_len = "x" * MAX_STOP_REASON_CHARS

    def task(row):
        if row["prompt"] == "question 1":
            return TaskOutput("partial", model="vertex_ai/gemini-3.8-flash", stop_reason="length")
        if row["prompt"] == "question 2":
            return TaskOutput("ok", stop_reason="  end_turn  ")
        return TaskOutput("bounded", stop_reason=max_len)

    said = run(client, task)
    got = sent(aq)
    assert got["question 1"]["output"] == "partial"
    assert got["question 1"]["stop_reason"] == "length"
    assert got["question 2"]["stop_reason"] == "end_turn"
    assert got["question 3"]["stop_reason"] == max_len
    assert "Left out" not in said


def test_without_stop_reason_nothing_is_sent(client, aq):
    def task(row):
        if row["prompt"] == "question 1":
            return TaskOutput("a")
        return {"output": "b", "stop_reason": "length"}

    run(client, task)
    got = sent(aq)
    assert "stop_reason" not in got["question 1"]
    assert got["question 2"]["output"] == {"output": "b", "stop_reason": "length"}
    assert "stop_reason" not in got["question 2"]


def test_invalid_blank_or_oversized_stop_reason_is_left_out_and_said(client, aq):
    def task(row):
        if row["prompt"] == "question 1":
            return TaskOutput("a", stop_reason=123)  # type: ignore[arg-type]
        if row["prompt"] == "question 2":
            return TaskOutput("b", stop_reason="   ")
        return TaskOutput("c", stop_reason="x" * (MAX_STOP_REASON_CHARS + 1))

    said = run(client, task)
    got = sent(aq)
    assert [got[f"question {i}"]["output"] for i in (1, 2, 3)] == ["a", "b", "c"]
    assert not any("stop_reason" in got[f"question {i}"] for i in (1, 2, 3))
    assert said.count("Left out") == 3 and "stop_reason" in said
