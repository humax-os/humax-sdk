"""Re-judge a frozen set of answers without running a task."""
import io

import pytest

from humax_sdk import Eval, HumaxError

from conftest import BASE, DS, SC3


def test_rejudge_runs_only_local_checks_and_uploads_only_their_verdicts(client, aq, monkeypatch):
    rows = [{"row_id": "r1", "input": {"prompt": "q"}, "output": {"list": [" original "]},
             "expected": False, "metadata": {"category": "sleep"}},
            {"row_id": "r2", "input": 0, "output": "", "expected": None, "metadata": {}}]
    metadata_reads = []
    def frozen_rows(dataset_id, version):
        metadata_reads.append((dataset_id, version))
        return [{"id": r["row_id"], "metadata": r["metadata"]} for r in rows]
    monkeypatch.setattr(client, "rows", frozen_rows)

    def get(path, **params):
        if path == f"/v1/experiments/{BASE}" and params == {"rejudge": "true"}:
            return {**aq.base, "rejudge": {"snapshot": "a" * 64, "rows": [{k: v for k, v in r.items() if k != "metadata"} for r in rows]}}
        return real_get(path, **params)

    real_get = client.get
    monkeypatch.setattr(client, "get", get)
    monkeypatch.setattr(Eval, "_run_task", lambda *_: pytest.fail("replay ran a task"))
    seen = []
    def judge(**values):
        seen.append(values)
        return {"score": 0.75, "reason": "rechecked", "cost_usd": 0.02}

    sent = []
    def post(path, body, **kw):
        sent.append((path, body, kw))
        return aq.result
    monkeypatch.setattr(client, "post", post)
    result = Eval.rejudge(BASE, local_scorers={"Intensity band": judge}, client=client, poll_s=0, out=io.StringIO())
    assert result.experiment["id"] == aq.result["id"]
    assert seen == [{k: v for k, v in r.items() if k != "row_id"} for r in rows]
    path, body, _ = sent[0]
    assert path == f"/v1/experiments/upload?rejudge_of={BASE}"
    assert body["snapshot"] == "a" * 64
    assert body["scorer_ids"] == [SC3]
    assert body["scores"] == {r["row_id"]: {SC3: {"score": 0.75, "reason": "rechecked", "cost_usd": "0.02"}}
                              for r in rows}
    assert not (set(body) - {"snapshot", "scorer_ids", "scores", "fingerprint"})
    assert metadata_reads == [(DS, aq.base["dataset_version"])]
    assert all(m == "GET" for m, _, _ in aq.calls)


def test_older_server_cannot_turn_rejudge_into_a_normal_upload(client, aq):
    seen = []
    with pytest.raises(HumaxError, match="re-judg"):
        Eval.rejudge(BASE, local_scorers={"Intensity band": lambda **kw: seen.append(kw)}, client=client)
    assert not seen and all(m == "GET" for m, _, _ in aq.calls)


def test_rejudge_requires_at_least_one_local_scorer(client):
    with pytest.raises(HumaxError, match="local_scorers"):
        Eval.rejudge(BASE, local_scorers={}, client=client)


@pytest.mark.parametrize("code", ["missing_rejudge_answer", "duplicate_rejudge_answer"])
def test_preflight_coverage_error_runs_no_local_check(client, aq, code):
    aq.errors["GET", f"/v1/experiments/{BASE}"] = (422, {"code": code, "message": "Invalid stored answers."})
    ran = []
    with pytest.raises(HumaxError) as error:
        Eval.rejudge(BASE, local_scorers={"Intensity band": lambda **kw: ran.append(kw)}, client=client)
    assert error.value.code == code and not ran
    assert all(m == "GET" for m, _, _ in aq.calls)


@pytest.mark.parametrize("grant", [None, "fcg_test_token"])
def test_rejudge_encodes_experiment_id_and_rejects_invalid_ids(client, monkeypatch, grant):
    seen_paths = []
    real_get = client.get

    def get(path, **params):
        if path.startswith("/v1/experiments/"):
            seen_paths.append(path)
            return {"rejudge": None}
        return real_get(path, **params)

    monkeypatch.setattr(client, "get", get)
    with pytest.raises(HumaxError, match="re-judg"):
        Eval.rejudge("../a/b?c=1#d", local_scorers={"Intensity band": lambda **kw: True},
                     client=client, final_check_grant=grant)
    assert seen_paths == ["/v1/experiments/..%2Fa%2Fb%3Fc%3D1%23d"]

    calls_before = len(seen_paths)
    for bad in ("", ".", "..", "bad\nid", "bad\x00id"):
        with pytest.raises(HumaxError, match="experiment_id"):
            Eval.rejudge(bad, local_scorers={"Intensity band": lambda **kw: True},
                         client=client, final_check_grant=grant)
    assert len(seen_paths) == calls_before
