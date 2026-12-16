"""Scorer functions that run on your machine and report their scores to Humax OS."""
from __future__ import annotations

import io

import pytest

from humax_sdk import Eval, HumaxError

from conftest import BASE, ROWS, SC1, SC3, experiment


def run(client, local_scorers, task=lambda x: f"answer for {x['prompt']}", **kw):
    kw.setdefault("scorers", ["States the value"])
    ev = Eval("weather", task, local_scorers=local_scorers, client=client, out=io.StringIO(), poll_s=0, **kw)
    return ev.run()


def scores(aq) -> dict[str, dict]:
    """Prompt to the ``scores`` entry of its result, or None."""
    prompt = {r["id"]: r["input"]["prompt"] for r in ROWS}
    return {prompt[r["row_id"]]: r.get("scores") for r in aq.sent("POST", "/v1/experiments/upload")["results"]}


def test_a_local_scorer_runs_per_row_and_its_scores_are_uploaded(client, aq):
    seen = []

    def band(input, output, expected):
        seen.append((input["prompt"], output, expected["value"]))
        return {"score": 1.0, "reason": "in band"} if input["prompt"] == "question 1" else 0.25

    run(client, {"Intensity band": band})
    body = aq.sent("POST", "/v1/experiments/upload")
    assert body["scorer_ids"] == [SC1, SC3]
    assert sorted(seen) == [(f"question {i}", f"answer for question {i}", f"answer {i}") for i in (1, 2, 3)]
    got = scores(aq)
    assert got["question 1"] == {SC3: {"score": 1.0, "reason": "in band"}}
    assert got["question 2"] == {SC3: {"score": 0.25}}


def test_a_bool_is_a_pass_or_a_fail_and_an_int_is_a_score(client, aq):
    run(client, {"Intensity band": lambda input, output, expected: input["prompt"] != "question 2"}, scorers=[])
    got = scores(aq)
    assert got["question 1"] == {SC3: {"score": 1.0, "passed": True}}
    assert got["question 2"] == {SC3: {"score": 0.0, "passed": False}}
    assert aq.sent("POST", "/v1/experiments/upload")["scorer_ids"] == [SC3]


def test_a_scorer_may_take_only_the_arguments_it_needs_and_may_be_async(client, aq):
    async def band(output, **_):
        return 1 if output.endswith("1") else 0

    run(client, {"Intensity band": band})
    got = scores(aq)
    assert got["question 1"] == {SC3: {"score": 1.0}} and got["question 3"] == {SC3: {"score": 0.0}}


def test_a_scorer_that_raises_or_returns_a_bad_value_is_sent_as_an_error_never_a_zero(client, aq):
    def band(input, output, expected):
        if input["prompt"] == "question 1":
            raise KeyError("one_rm")
        if input["prompt"] == "question 2":
            return 1.5
        return "fine"

    run(client, {"Intensity band": band})
    got = scores(aq)
    assert got["question 1"] == {SC3: {"error": "KeyError: 'one_rm'"}}
    assert "1.5" in got["question 2"][SC3]["error"] and "score" not in got["question 2"][SC3]
    assert "str" in got["question 3"][SC3]["error"]


def test_no_score_is_sent_for_a_row_where_the_task_raised(client, aq):
    calls = []

    def task(x):
        if x["prompt"] == "question 2":
            raise ValueError("boom")
        return "ok"

    run(client, {"Intensity band": lambda **kw: calls.append(kw) or 1.0}, task=task)
    got = scores(aq)
    assert got["question 2"] is None and len(calls) == 2


def test_a_local_scorer_must_be_a_saved_reported_scorer(client, aq):
    ran = []
    with pytest.raises(HumaxError) as err:
        run(client, {"States the value": lambda **_: 1.0}, task=lambda x: ran.append(x))
    assert "Reported by your code" in str(err.value) and not ran
    with pytest.raises(HumaxError):
        run(client, {"No such scorer": lambda **_: 1.0})
    with pytest.raises(HumaxError) as err:
        run(client, {"Intensity band": "not a function"})
    assert "function" in str(err.value)


def test_a_base_with_a_reported_scorer_needs_its_function(client, aq):
    aq.base = experiment(BASE, "Current version", role="current", source="sdk",
                         scorers=[{"id": SC1, "name": "States the value", "kind": "contains"},
                                  {"id": SC3, "name": "Intensity band", "kind": "reported"}])
    with pytest.raises(HumaxError) as err:
        run(client, {}, compare_to="current", scorers=[])
    assert "Intensity band" in str(err.value) and "local_scorers" in str(err.value)
    run(client, {"Intensity band": lambda **_: 1.0}, compare_to="current", scorers=[])
    assert aq.sent("POST", "/v1/experiments/upload")["scorer_ids"] == [SC1, SC3]


def test_numpy_scalars_and_a_bool_score_in_a_dict_are_scores(client, aq):
    np = pytest.importorskip("numpy")
    answers = {"question 1": np.float32(0.5), "question 2": np.bool_(True), "question 3": {"score": True, "reason": "ok"}}
    run(client, {"Intensity band": lambda input, **_: answers[input["prompt"]]})
    got = scores(aq)
    assert got["question 1"] == {SC3: {"score": 0.5}}
    assert got["question 2"] == {SC3: {"score": 1.0, "passed": True}}
    assert got["question 3"] == {SC3: {"score": 1.0, "passed": True, "reason": "ok"}}


def test_the_scorer_list_is_read_once_for_every_local_scorer(client, aq):
    aq.scorers.append({"id": "5c000000-0000-0000-0000-000000000004", "name": "Fabricated metrics", "kind": "reported"})
    run(client, {"Intensity band": lambda **_: 1.0, "Fabricated metrics": lambda **_: 1.0}, scorers=[])
    assert sum(1 for m, p, _ in aq.calls if (m, p) == ("GET", "/v1/scorers")) == 1


# ── A check that does not apply to a row ──────────────────────────────────

def test_a_scorer_can_say_its_check_does_not_apply_to_a_row(client, aq):
    from humax_sdk import NotApplicable

    def band(input, output, expected):
        if input["prompt"] == "question 1":
            raise NotApplicable("No workout fields on this row.")
        if input["prompt"] == "question 2":
            return {"not_applicable": True}
        return 1.0

    run(client, {"Intensity band": band}, scorers=[])
    got = scores(aq)
    assert got["question 1"] == {SC3: {"not_applicable": True, "reason": "No workout fields on this row."}}
    assert got["question 2"] == {SC3: {"not_applicable": True}}
    assert got["question 3"] == {SC3: {"score": 1.0}}


def test_none_is_still_an_error_so_a_forgotten_return_never_reads_as_not_applicable(client, aq):
    run(client, {"Intensity band": lambda output: None}, scorers=[])
    assert all("error" in s[SC3] for s in scores(aq).values())


def test_not_applicable_with_a_score_is_an_error(client, aq):
    run(client, {"Intensity band": lambda output: {"not_applicable": True, "score": 1.0}}, scorers=[])
    assert all("error" in s[SC3] for s in scores(aq).values())


def test_a_judge_that_decides_the_check_does_not_apply_still_reports_its_cost(client, aq):
    from humax_sdk import NotApplicable

    def judge(output):
        raise NotApplicable("No workout.", cost_usd=0.002, model="anthropic/claude-sonnet-5-5")

    run(client, {"Intensity band": judge}, scorers=[])
    assert all(s[SC3] == {"not_applicable": True, "reason": "No workout.", "cost_usd": "0.002",
                          "model": "anthropic/claude-sonnet-5-5"} for s in scores(aq).values())


def test_a_return_value_that_cannot_be_read_is_an_error_on_that_row_only(client, aq):
    class Broken(dict):
        def get(self, *a, **k):
            raise RuntimeError("boom")

    run(client, {"Intensity band": lambda output: Broken(score=1.0)}, scorers=[])
    assert all("error" in s[SC3] for s in scores(aq).values())


def test_a_numpy_true_says_the_check_does_not_apply(client, aq):
    np = pytest.importorskip("numpy")
    run(client, {"Intensity band": lambda output: {"not_applicable": np.bool_(True)}}, scorers=[])
    assert all(s[SC3] == {"not_applicable": True} for s in scores(aq).values())


def test_unreadable_usage_on_not_applicable_is_an_error_on_that_row_only(client, aq):
    from humax_sdk import NotApplicable

    class Broken(dict):
        def get(self, *a, **k):
            raise RuntimeError("boom")

    def judge(output):
        raise NotApplicable("No workout.", usage=Broken(prompt_tokens=1))

    run(client, {"Intensity band": judge}, scorers=[])
    assert all("error" in s[SC3] for s in scores(aq).values())


def test_not_applicable_false_says_the_check_applies(client, aq):
    run(client, {"Intensity band": lambda output: {"not_applicable": False, "score": 1.0}}, scorers=[])
    assert all(s[SC3] == {"score": 1.0} for s in scores(aq).values())


# ── What a judge in your code cost ────────────────────────────────────────

def test_a_scorer_sends_what_its_judge_call_cost_and_used(client, aq):
    def judge(output):
        return {"score": 0.75, "reason": "Rated 4 of 5.", "cost_usd": 0.0123, "model": "anthropic/claude-sonnet-5-5",
                "usage": {"prompt_tokens": 900, "completion_tokens": 120}}

    run(client, {"Intensity band": judge}, scorers=[])
    got = scores(aq)["question 1"][SC3]
    assert got == {"score": 0.75, "reason": "Rated 4 of 5.", "cost_usd": "0.0123",
                   "model": "anthropic/claude-sonnet-5-5", "tokens_in": 900, "tokens_out": 120}


def test_a_bad_judge_cost_is_left_out_with_a_warning_and_the_score_still_counts(client, aq):
    def judge(output):
        return {"score": 1.0, "cost_usd": "a lot", "model": "claude sonnet", "usage": {"input_tokens": -1}}

    out = io.StringIO()
    Eval("weather", lambda x: "a", local_scorers={"Intensity band": judge}, scorers=[], client=client, out=out,
         poll_s=0).run()
    assert scores(aq)["question 1"][SC3] == {"score": 1.0}
    assert "Left out" in out.getvalue()


def test_a_judge_cost_goes_with_a_score_the_scorer_got_wrong(client, aq):
    # The call was paid for, so its cost is sent even when the returned score is not one.
    run(client, {"Intensity band": lambda output: {"score": 4, "cost_usd": 0.01}}, scorers=[])
    got = scores(aq)["question 1"][SC3]
    assert "error" in got and got["cost_usd"] == "0.01"
