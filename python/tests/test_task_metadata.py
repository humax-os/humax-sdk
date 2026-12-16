"""Metadata of an answer, sent with the upload and never scored as the answer."""
from __future__ import annotations

import io

from humax_sdk import Eval, TaskOutput
from humax_sdk.evals import MAX_METADATA_CHARS

from conftest import ROWS

DIAG = {"recovery_guard_drop": "rest day after a hard session", "strict_schema_ok": False,
        "lenient_fallback": True, "model_id": "vertex_ai/gemini-3.8-flash"}


def run(client, task, **kw):
    kw.setdefault("scorers", ["States the value"])
    out = io.StringIO()
    Eval("weather", task, client=client, out=out, poll_s=0, **kw).run()
    return out.getvalue()


def sent(aq) -> dict[str, dict]:
    prompt = {r["id"]: r["input"]["prompt"] for r in ROWS}
    return {prompt[r["row_id"]]: r for r in aq.sent("POST", "/v1/experiments/upload")["results"]}


def test_task_output_metadata_is_sent_next_to_the_output_not_in_it(client, aq):
    run(client, lambda row: TaskOutput({"report": row["prompt"]}, metadata=DIAG))
    got = sent(aq)["question 1"]
    assert got["output"] == {"report": "question 1"}
    assert got["metadata"] == DIAG


def test_without_metadata_nothing_is_sent(client, aq):
    run(client, lambda row: TaskOutput("a"))
    assert "metadata" not in sent(aq)["question 1"]


def test_a_plain_dict_with_a_metadata_key_is_the_answer(client, aq):
    run(client, lambda row: {"metadata": {"x": 1}})
    got = sent(aq)["question 1"]
    assert got["output"] == {"metadata": {"x": 1}} and "metadata" not in got


def test_local_scorers_get_the_row_metadata_not_the_answer_metadata(client, aq):
    seen = []

    def band(output, metadata):
        seen.append(metadata)
        return 1.0

    run(client, lambda row: TaskOutput("a", metadata=DIAG), local_scorers={"Intensity band": band})
    assert seen == [{}, {}, {}]


def test_metadata_that_is_not_a_json_object_or_too_large_is_left_out_and_said(client, aq):
    def task(row):
        if row["prompt"] == "question 1":
            return TaskOutput("a", metadata=["not", "an", "object"])
        if row["prompt"] == "question 2":
            return TaskOutput("b", metadata={"score": float("nan")})
        return TaskOutput("c", metadata={"big": "x" * MAX_METADATA_CHARS})

    said = run(client, task)
    got = sent(aq)
    assert [got[f"question {i}"]["output"] for i in (1, 2, 3)] == ["a", "b", "c"]
    assert not any("metadata" in got[f"question {i}"] for i in (1, 2, 3))
    assert said.count("Left out") == 3 and "metadata" in said


def test_a_value_json_cannot_hold_is_sent_as_its_text_and_the_rest_is_kept(client, aq):
    # Review round 2: one datetime used to drop the whole dict, strict_schema_ok included. Outputs already become text.
    import datetime
    when = datetime.datetime(2026, 11, 15, 12, 0)
    run(client, lambda row: TaskOutput("a", metadata={"strict_schema_ok": False, "at": when}))
    assert sent(aq)["question 1"]["metadata"] == {"strict_schema_ok": False, "at": str(when)}
