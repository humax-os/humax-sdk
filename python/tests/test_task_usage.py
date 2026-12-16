"""The model under test and what each call used, sent with the upload."""
from __future__ import annotations

import io
from decimal import Decimal
from types import SimpleNamespace

from humax_sdk import Eval, TaskOutput

from conftest import ROWS

GEMINI = "vertex_ai/gemini-3.8-flash"


def run(client, task, **kw):
    kw.setdefault("scorers", ["States the value"])
    out = io.StringIO()
    Eval("weather", task, client=client, out=out, poll_s=0, **kw).run()
    return out.getvalue()


def sent(aq) -> dict[str, dict]:
    """Prompt to the uploaded result of its row."""
    prompt = {r["id"]: r["input"]["prompt"] for r in ROWS}
    return {prompt[r["row_id"]]: r for r in aq.sent("POST", "/v1/experiments/upload")["results"]}


def test_a_task_output_sends_its_model_tokens_and_cost_and_the_output_alone_is_scored(client, aq):
    seen = []

    def band(output):
        seen.append(output)
        return 1.0

    def task(row):
        return TaskOutput(f"answer for {row['prompt']}", model=GEMINI,
                          usage={"input_tokens": 1200, "output_tokens": 340}, cost_usd=Decimal("0.0012"))

    run(client, task, model=GEMINI, local_scorers={"Intensity band": band})
    body = aq.sent("POST", "/v1/experiments/upload")
    assert body["model"] == GEMINI
    got = sent(aq)["question 1"]
    assert got["output"] == "answer for question 1"
    assert (got["model"], got["tokens_in"], got["tokens_out"], got["cost_usd"]) == (GEMINI, 1200, 340, "0.0012")
    assert sorted(seen) == [f"answer for question {i}" for i in (1, 2, 3)]


def test_litellm_and_openai_usage_objects_are_read(client, aq):
    usage = SimpleNamespace(prompt_tokens=50, completion_tokens=7, total_tokens=57)

    def task(row):
        if row["prompt"] == "question 1":
            return TaskOutput("a", usage=usage, cost_usd=0.0001)
        if row["prompt"] == "question 2":
            return TaskOutput("b", usage={"prompt_tokens": 9, "completion_tokens": 3})
        return TaskOutput("c")

    run(client, task)
    got = sent(aq)
    assert (got["question 1"]["tokens_in"], got["question 1"]["tokens_out"], got["question 1"]["cost_usd"]) == (50, 7, "0.0001")
    assert (got["question 2"]["tokens_in"], got["question 2"]["tokens_out"]) == (9, 3)
    assert "cost_usd" not in got["question 2"]
    assert not {"model", "tokens_in", "tokens_out", "cost_usd"} & set(got["question 3"])


def test_a_plain_output_sends_no_usage_even_a_dict_with_a_usage_key(client, aq):
    run(client, lambda row: {"output": "x", "usage": {"input_tokens": 1}})
    got = sent(aq)["question 1"]
    assert got["output"] == {"output": "x", "usage": {"input_tokens": 1}}
    assert not {"model", "tokens_in", "tokens_out", "cost_usd"} & set(got)
    assert "model" not in aq.sent("POST", "/v1/experiments/upload")


def test_bad_usage_is_left_out_with_a_warning_and_the_row_still_counts(client, aq):
    def task(row):
        if row["prompt"] == "question 1":
            return TaskOutput("a", usage={"input_tokens": -3, "output_tokens": True}, cost_usd="a lot")
        if row["prompt"] == "question 2":
            return TaskOutput("b", model="gemini flash", cost_usd=float("nan"))
        return TaskOutput("c", model="vertex_ai/example-other-model", cost_usd=0.5)

    said = run(client, task, model=GEMINI)
    got = sent(aq)
    assert got["question 1"]["output"] == "a"
    assert not {"model", "tokens_in", "tokens_out", "cost_usd"} & set(got["question 1"])
    assert not {"model", "cost_usd"} & set(got["question 2"])
    # A row from another model is not sent as this experiment's model. Its cost still counts.
    assert "model" not in got["question 3"] and got["question 3"]["cost_usd"] == "0.5"
    assert "Left out" in said and "vertex_ai/example-other-model" in said


def test_numpy_style_numbers_are_plain_numbers(client, aq):
    class Int:  # a numpy integer as the SDK sees it: a numpy type that is not an int, with item()
        def __init__(self, v): self.v = v
        def item(self): return self.v
    Int.__module__ = "numpy"

    run(client, lambda row: TaskOutput("a", usage={"input_tokens": Int(4), "output_tokens": Int(2)}))
    got = sent(aq)["question 1"]
    assert (got["tokens_in"], got["tokens_out"]) == (4, 2)
