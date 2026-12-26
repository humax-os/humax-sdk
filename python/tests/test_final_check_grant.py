"""D-035 Final check grant header support, scoping safety, and judge-labels output."""
from __future__ import annotations

import importlib
import io
import logging
import traceback
import warnings

import httpx
import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from humax_sdk import Client, Eval, HumaxError, report
from humax_sdk.config import Config, FINAL_CHECK_GRANT_HEADER, set_config

from conftest import BASE, DS, ROWS, FakeAQ


@pytest.fixture
def held_out_row(monkeypatch):
    monkeypatch.setitem(ROWS[2], "split", "held_out")


@pytest.fixture(autouse=True)
def clear_grant_env(monkeypatch):
    monkeypatch.delenv("HUMAX_FINAL_CHECK_GRANT", raising=False)


class RecordingAQ(FakeAQ):
    def __init__(self) -> None:
        super().__init__()
        self.headers_by_call: list[tuple[str, str, str | None]] = []
        self.rejudge_plan: dict[str, object] | None = None
        self.base_row_scope: str | None = None

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.headers_by_call.append((req.method, req.url.path, req.headers.get(FINAL_CHECK_GRANT_HEADER)))
        resp = super().__call__(req)
        if (req.method, req.url.path) == ("GET", f"/v1/experiments/{BASE}") and req.url.params.get("rejudge") == "true" and resp.status_code == 200:
            payload = resp.json()
            if self.base_row_scope is not None:
                payload["progress"] = {**payload["progress"], "row_scope": self.base_row_scope}
            if self.rejudge_plan is not None:
                payload["rejudge"] = self.rejudge_plan
            return httpx.Response(200, json=payload)
        return resp


@pytest.fixture
def rec_aq() -> RecordingAQ:
    return RecordingAQ()


@pytest.fixture
def rec_client(rec_aq: RecordingAQ) -> Client:
    config = Config(project="my-agent", api_key="aq_live_test_key", endpoint="https://aq.test", ui_url="https://app.test")
    set_config(config)
    c = Client(config, transport=httpx.MockTransport(rec_aq), sleep=lambda s: None)
    yield c
    set_config(None)


def test_explicit_grant_attaches_header_only_on_held_out_rows_and_upload(rec_client, rec_aq, held_out_row):
    grant = "fcg_live_explicit_secret_123"
    out = io.StringIO()
    ev = Eval("weather", lambda row: "answer", ["States the value"],
              client=rec_client, out=out, poll_s=0, row_scope="held_out", final_check_grant=grant)
    result = ev.run()

    assert result.experiment["id"] == rec_aq.result["id"]
    grant_calls = [(m, p) for m, p, h in rec_aq.headers_by_call if h == grant]
    assert grant_calls == [("GET", f"/v1/datasets/{DS}/rows"), ("POST", "/v1/experiments/upload")]
    non_grant_calls = [(m, p) for m, p, h in rec_aq.headers_by_call if h is None]
    assert ("GET", "/v1/datasets") in non_grant_calls
    assert ("GET", "/v1/scorers") in non_grant_calls
    assert ("GET", f"/v1/experiments/{rec_aq.result['id']}") in non_grant_calls
    assert grant not in repr(rec_aq.sent("POST", "/v1/experiments/upload"))


def test_env_fallback_attaches_header_on_held_out_eval_and_rows_with_pagination(
        rec_client, rec_aq, held_out_row, monkeypatch):
    import humax_sdk.client as client_mod

    env_grant = "fcg_env_secret_456"
    monkeypatch.setenv("HUMAX_FINAL_CHECK_GRANT", env_grant)
    monkeypatch.setattr(client_mod, "PAGE", 2)

    rows = rec_client.rows(DS, 3, split="held_out")
    assert len(rows) == 3
    assert rec_aq.headers_by_call == [
        ("GET", f"/v1/datasets/{DS}/rows", env_grant),
        ("GET", f"/v1/datasets/{DS}/rows", env_grant),
    ]

    rec_aq.headers_by_call.clear()
    out = io.StringIO()
    Eval("weather", lambda row: "answer", ["States the value"],
         client=rec_client, out=out, poll_s=0, row_scope="held_out").run()
    assert [(m, p) for m, p, h in rec_aq.headers_by_call if h == env_grant] == [
        ("GET", f"/v1/datasets/{DS}/rows"),
        ("GET", f"/v1/datasets/{DS}/rows"),
        ("POST", "/v1/experiments/upload"),
    ]


def test_explicit_grant_wins_over_env_fallback(rec_client, rec_aq, held_out_row, monkeypatch):
    monkeypatch.setenv("HUMAX_FINAL_CHECK_GRANT", "fcg_env_should_lose")
    Eval("weather", lambda row: "answer", ["States the value"],
         client=rec_client, out=io.StringIO(), poll_s=0,
         row_scope="held_out", final_check_grant="fcg_arg_wins").run()
    sent_grants = {h for _, _, h in rec_aq.headers_by_call if h is not None}
    assert sent_grants == {"fcg_arg_wins"}


@pytest.mark.parametrize("scope", ["development", "all"])
def test_practice_and_all_eval_do_not_attach_env_grant(rec_client, rec_aq, held_out_row, monkeypatch, scope):
    monkeypatch.setenv("HUMAX_FINAL_CHECK_GRANT", "fcg_env_must_stay_unused")
    Eval("weather", lambda row: "answer", ["States the value"],
         client=rec_client, out=io.StringIO(), poll_s=0, row_scope=scope).run()
    assert all(h is None for _, _, h in rec_aq.headers_by_call)


@pytest.mark.parametrize("split", [None, "development", "all"])
def test_client_rows_does_not_attach_env_grant_unless_held_out(rec_client, rec_aq, monkeypatch, split):
    monkeypatch.setenv("HUMAX_FINAL_CHECK_GRANT", "fcg_env_must_stay_unused")
    rec_client.rows(DS, 3, split=split)
    assert all(h is None for _, _, h in rec_aq.headers_by_call)


def test_client_get_post_and_request_support_grant_header(rec_client, rec_aq):
    rec_client.get("/v1/datasets", final_check_grant="fcg_get")
    rec_client.post("/v1/experiments/upload", {"row_scope": "held_out"}, final_check_grant="fcg_post")
    rec_client.request("GET", "/v1/scorers", final_check_grant="fcg_req")
    assert rec_aq.headers_by_call == [
        ("GET", "/v1/datasets", "fcg_get"),
        ("POST", "/v1/experiments/upload", "fcg_post"),
        ("GET", "/v1/scorers", "fcg_req"),
    ]


def test_rejudge_attaches_grant_on_source_read_metadata_and_upload(rec_client, rec_aq):
    grant = "fcg_rejudge_secret_789"
    # Stored answers for Final check never carry expected answers under D-035.
    rec_aq.base_row_scope = "held_out"
    rec_aq.rejudge_plan = {
        "snapshot": "b" * 64,
        "rows": [
            {"row_id": ROWS[0]["id"], "input": ROWS[0]["input"], "output": "stored answer 1"},
            {"row_id": ROWS[1]["id"], "input": ROWS[1]["input"], "output": "stored answer 2"},
            {"row_id": ROWS[2]["id"], "input": ROWS[2]["input"], "output": "stored answer 3"},
        ],
    }
    seen = []
    result = Eval.rejudge(
        BASE,
        local_scorers={"Intensity band": lambda input, output, expected, metadata: seen.append(expected) or 1.0},
        client=rec_client,
        out=io.StringIO(),
        poll_s=0,
        final_check_grant=grant,
    )
    assert result.experiment["id"] == rec_aq.result["id"]
    assert seen == [None, None, None]
    assert rec_aq.row_splits == ["held_out"]
    grant_calls = [(m, p) for m, p, h in rec_aq.headers_by_call if h == grant]
    assert grant_calls == [
        ("GET", f"/v1/experiments/{BASE}"),
        ("GET", f"/v1/datasets/{DS}/rows"),
        ("POST", "/v1/experiments/upload"),
    ]


def test_rejudge_does_not_use_env_grant_automatically(rec_client, rec_aq, monkeypatch):
    monkeypatch.setenv("HUMAX_FINAL_CHECK_GRANT", "fcg_env_not_for_practice_rejudge")
    rec_aq.rejudge_plan = {
        "snapshot": "b" * 64,
        "rows": [{"row_id": r["id"], "input": r["input"], "output": "ans", "expected": r["expected"]} for r in ROWS],
    }
    Eval.rejudge(BASE, local_scorers={"Intensity band": lambda **kw: 1.0},
                 client=rec_client, out=io.StringIO(), poll_s=0)
    assert all(h is None for _, _, h in rec_aq.headers_by_call)


def test_raw_grant_never_leaks_in_repr_traces_logs_output_or_errors(
        rec_client, rec_aq, held_out_row, monkeypatch, caplog):
    secret = "fcg_top_secret_never_leak_xyz"
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))

    out = io.StringIO()
    with caplog.at_level(logging.DEBUG):
        ev = Eval("weather", lambda row: f"ok {row['prompt']}", ["States the value"],
                  client=rec_client, out=out, poll_s=0, row_scope="held_out", final_check_grant=secret)
        result = ev.run()

    for text in (
        repr(ev), str(ev), repr(rec_client), repr(rec_client.config),
        repr(result), str(result), out.getvalue(), caplog.text,
    ):
        assert secret not in text
    for sp in exporter.get_finished_spans():
        assert secret not in sp.name
        assert all(secret not in str(v) for v in (sp.attributes or {}).values())

    bad = "fcg_invalid\nline_secret"
    with pytest.raises(HumaxError) as exc:
        Eval("weather", lambda row: "x", ["States the value"], final_check_grant=bad)
    assert bad not in str(exc.value) and "fcg_invalid" not in str(exc.value)


@pytest.mark.parametrize("flags", [
    {"purpose": "judge_labels", "pass_rate_hidden": True},
    {"purpose": "judge_labels"},
    {"pass_rate_hidden": True},
])
def test_judge_labels_run_prints_only_run_id_and_notice_and_hides_pass_rate_and_bar(
        rec_client, rec_aq, held_out_row, flags):
    rec_aq.result.update({**flags, "target": {"kind": "sdk", "fingerprint": {"version": 1}}})
    out = io.StringIO()
    ev = Eval("weather", lambda row: "answer", local_scorers={"Intensity band": lambda **kw: True},
              compare_to="current", client=rec_client, out=out, poll_s=0,
              row_scope="held_out", final_check_grant="fcg_labels")
    result = ev.run()

    printed = out.getvalue()
    run_id = rec_aq.result["id"]
    notice = f"Uploaded judge-labels run {run_id} for labelling (pass rate hidden under D-035)."
    lines = printed.strip().splitlines()
    assert len(lines) == 2 and lines[1] == notice
    for forbidden in ("67%", "100%", "0%", "mean", "Compared with", "Regression", "Improvement",
                      "No clear difference", "Open the comparison", "Open the experiment"):
        assert forbidden not in printed
    assert not any(p == "/v1/compare" for _, p, _ in rec_aq.calls)
    assert result.experiment["id"] == run_id
    assert result.pass_rate_hidden is True
    assert result.compare is None and result.verdict is None and result.regression is False and result.link is None
    assert result.exit_code == 0
    assert result.experiment["summary"]["scorers"][0]["pass_rate"] is None
    assert result.experiment["summary"]["scorers"][0]["mean"] is None
    assert report.summary_lines(rec_aq.result) == [
        f"Uploaded judge-labels run {run_id} for labelling (pass rate hidden under D-035)."
    ]


def test_judge_labels_rejudge_suppresses_pass_rate_and_prints_notice(rec_client, rec_aq):
    rec_aq.result.update(purpose="judge_labels", pass_rate_hidden=True)
    rec_aq.base_row_scope = "held_out"
    rec_aq.rejudge_plan = {
        "snapshot": "b" * 64,
        "rows": [{"row_id": r["id"], "input": r["input"], "output": "ans"} for r in ROWS],
    }
    out = io.StringIO()
    result = Eval.rejudge(BASE, local_scorers={"Intensity band": lambda **kw: True},
                          client=rec_client, out=out, poll_s=0, final_check_grant="fcg_rejudge_labels")
    run_id = rec_aq.result["id"]
    assert out.getvalue().strip() == f"Uploaded judge-labels run {run_id} for labelling (pass rate hidden under D-035)."
    assert result.pass_rate_hidden is True and result.purpose == "judge_labels"
    assert result.compare is None and result.verdict is None and result.exit_code == 0


def test_judge_labels_refuses_fail_on_regression_gate(rec_client, rec_aq, held_out_row):
    rec_aq.result.update(purpose="judge_labels", pass_rate_hidden=True)
    ev = Eval("weather", lambda row: "answer", ["States the value"],
              compare_to="current", fail_on="regression",
              client=rec_client, out=io.StringIO(), poll_s=0,
              row_scope="held_out", final_check_grant="fcg_labels")
    with pytest.raises(HumaxError, match="labelling"):
        ev.run()
    assert not any(p == "/v1/compare" for _, p, _ in rec_aq.calls)


def test_final_check_purpose_keeps_normal_summary_comparison_and_return(rec_client, rec_aq, held_out_row):
    rec_aq.result.update(purpose="final_check", pass_rate_hidden=False)
    out = io.StringIO()
    ev = Eval("weather", lambda row: "answer", ["States the value"],
              compare_to="current", client=rec_client, out=out, poll_s=0,
              row_scope="held_out", final_check_grant="fcg_final")
    result = ev.run()

    printed = out.getvalue()
    assert "pass rate 67%" in printed
    assert "Compared with \"Current version\"" in printed
    assert f"/compare?base={BASE}&candidate={rec_aq.result['id']}" in printed
    assert result.purpose == "final_check" and result.pass_rate_hidden is False
    assert result.experiment["id"] == rec_aq.result["id"]
    assert result.verdict == "no_clear_difference" and result.exit_code == 0


def test_a_refused_final_check_upload_says_what_to_send(rec_client, rec_aq, held_out_row, monkeypatch):
    """The server refuses answers of two prompts. The last line the user reads is its message and its fix."""
    answer = type(rec_aq).__call__

    def refuse(self, req):
        resp = answer(self, req)
        if req.url.path != "/v1/experiments/upload":
            return resp
        return httpx.Response(422, json={"detail": {
            "code": "receipts_conflict", "message": "The answers of this upload report more than one model or prompt.",
            "fix": "Run every row with one model and one prompt, and upload again."}})

    monkeypatch.setattr(type(rec_aq), "__call__", refuse)
    out = io.StringIO()
    with pytest.raises(HumaxError) as exc:
        Eval("weather", lambda row: "answer", ["States the value"], client=rec_client, out=out, poll_s=0,
             row_scope="held_out", final_check_grant="fcg_refused").run()
    assert (exc.value.status, exc.value.code) == (422, "receipts_conflict")
    assert "".join(traceback.format_exception(exc.value)).splitlines()[-1] == (
        "humax_sdk.errors.HumaxError: The answers of this upload report more than one model or prompt. "
        "Run every row with one model and one prompt, and upload again.")
    # Sent once, never as uploaded, and without the grant in what is printed.
    assert [p for m, p, _ in rec_aq.headers_by_call if m == "POST"] == ["/v1/experiments/upload"]
    assert "Uploaded" not in out.getvalue() and "fcg_refused" not in out.getvalue() + str(exc.value)


def test_aq_sdk_alias_supports_final_check_grant(rec_client, rec_aq, held_out_row):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        aq_mod = importlib.import_module("aq_sdk")
    out = io.StringIO()
    result = aq_mod.Eval("weather", lambda row: "answer", ["States the value"],
                         client=rec_client, out=out, poll_s=0,
                         row_scope="held_out", final_check_grant="fcg_alias").run()
    assert result.experiment["id"] == rec_aq.result["id"]
    assert ("POST", "/v1/experiments/upload", "fcg_alias") in rec_aq.headers_by_call


def test_d040_mixed_bar_held_out_passes_expected_only_to_rule_scorers(rec_client, rec_aq, held_out_row):
    rule_id = "5c000000-0000-0000-0000-000000000010"
    model_id = "5c000000-0000-0000-0000-000000000011"
    undeclared_id = "5c000000-0000-0000-0000-000000000012"
    rec_aq.scorers.extend([
        {"id": rule_id, "name": "Rule check", "kind": "reported", "decides_by": "rule"},
        {"id": model_id, "name": "Model judge", "kind": "reported", "decides_by": "model"},
        {"id": undeclared_id, "name": "Undeclared check", "kind": "reported", "decides_by": None},
    ])
    seen: dict[str, list[object]] = {"rule": [], "model": [], "undeclared": []}

    def rule_fn(input, output, expected):
        seen["rule"].append(expected)
        return output == expected["value"]

    def model_fn(input, output, expected):
        seen["model"].append(expected)
        return True

    def undeclared_fn(**kw):
        seen["undeclared"].append(kw["expected"])
        return True

    Eval(
        "weather",
        lambda row: "answer 3",
        local_scorers={
            "Rule check": rule_fn,
            "Model judge": model_fn,
            "Undeclared check": undeclared_fn,
        },
        client=rec_client,
        out=io.StringIO(),
        poll_s=0,
        row_scope="held_out",
        final_check_grant="fcg_mixed_bar",
    ).run()

    assert seen["rule"] == [{"value": "answer 3"}]
    assert seen["model"] == [None]
    assert seen["undeclared"] == [None]
    uploaded = rec_aq.sent("POST", "/v1/experiments/upload")
    assert uploaded["results"][0]["scores"][rule_id] == {"score": 1.0, "passed": True}


def test_d040_development_scope_still_passes_expected_to_non_rule_scorers(rec_client, rec_aq, held_out_row):
    model_id = "5c000000-0000-0000-0000-000000000021"
    undeclared_id = "5c000000-0000-0000-0000-000000000022"
    rec_aq.scorers.extend([
        {"id": model_id, "name": "Model judge", "kind": "reported", "decides_by": "model"},
        {"id": undeclared_id, "name": "Undeclared check", "kind": "reported", "decides_by": None},
    ])
    seen_model: list[object] = []
    seen_undeclared: list[object] = []

    Eval(
        "weather",
        lambda row: "ans",
        local_scorers={
            "Model judge": lambda output, expected: seen_model.append(expected) or True,
            "Undeclared check": lambda output, expected: seen_undeclared.append(expected) or True,
        },
        client=rec_client,
        out=io.StringIO(),
        poll_s=0,
        row_scope="development",
    ).run()

    assert seen_model == [{"value": "answer 1"}, {"value": "answer 2"}]
    assert seen_undeclared == [{"value": "answer 1"}, {"value": "answer 2"}]


def test_d040_fail_fast_when_held_out_rows_have_no_expected_for_rule_scorer(
        rec_client, rec_aq, held_out_row, monkeypatch):
    rule_id = "5c000000-0000-0000-0000-000000000030"
    rec_aq.scorers.append({"id": rule_id, "name": "Clause rule", "kind": "reported", "decides_by": "rule"})
    monkeypatch.setitem(ROWS[2], "expected", None)
    monkeypatch.setitem(ROWS[2], "expected_status", "none")

    task_calls: list[object] = []
    grant_secret = "fcg_secret_must_not_leak_fail_fast"

    with pytest.raises(HumaxError) as exc:
        Eval(
            "weather",
            lambda row: task_calls.append(row) or "answer",
            local_scorers={"Clause rule": lambda input, output, expected: output == expected},
            client=rec_client,
            out=io.StringIO(),
            poll_s=0,
            row_scope="held_out",
            final_check_grant=grant_secret,
        ).run()

    msg = str(exc.value)
    assert "Clause rule" in msg
    assert "0%" in msg
    assert grant_secret not in msg
    assert task_calls == []
    assert not any(m == "POST" and p == "/v1/experiments/upload" for m, p, _ in rec_aq.calls)


def test_d040_rule_scorer_without_expected_param_still_runs_when_expected_is_none(
        rec_client, rec_aq, held_out_row, monkeypatch):
    rule_id = "5c000000-0000-0000-0000-000000000040"
    model_id = "5c000000-0000-0000-0000-000000000041"
    rec_aq.scorers.extend([
        {"id": rule_id, "name": "Format rule", "kind": "reported", "decides_by": "rule"},
        {"id": model_id, "name": "Model judge", "kind": "reported", "decides_by": "model"},
    ])
    monkeypatch.setitem(ROWS[2], "expected", None)
    monkeypatch.setitem(ROWS[2], "expected_status", "none")

    seen_model: list[object] = []
    result = Eval(
        "weather",
        lambda row: "valid json",
        local_scorers={
            "Format rule": lambda input, output: bool(output),
            "Model judge": lambda input, output, expected: seen_model.append(expected) or True,
        },
        client=rec_client,
        out=io.StringIO(),
        poll_s=0,
        row_scope="held_out",
        final_check_grant="fcg_no_expected_needed",
    ).run()

    assert result.experiment["id"] == rec_aq.result["id"]
    assert seen_model == [None]
    uploaded = rec_aq.sent("POST", "/v1/experiments/upload")
    assert uploaded["results"][0]["scores"][rule_id] == {"score": 1.0, "passed": True}


def test_d040_mixed_bar_all_scope_hides_expected_only_on_held_out_rows_for_non_rule_scorers(
        rec_client, rec_aq, held_out_row):
    rule_id = "5c000000-0000-0000-0000-000000000050"
    model_id = "5c000000-0000-0000-0000-000000000051"
    undeclared_id = "5c000000-0000-0000-0000-000000000052"
    rec_aq.scorers.extend([
        {"id": rule_id, "name": "Rule check", "kind": "reported", "decides_by": "rule"},
        {"id": model_id, "name": "Model judge", "kind": "reported", "decides_by": "model"},
        {"id": undeclared_id, "name": "Undeclared check", "kind": "reported", "decides_by": None},
    ])
    seen: dict[str, list[object]] = {"rule": [], "model": [], "undeclared": []}

    def rule_fn(input, output, expected):
        seen["rule"].append(expected)
        return output == expected["value"]

    def model_fn(input, output, expected):
        seen["model"].append(expected)
        return True

    def undeclared_fn(**kw):
        seen["undeclared"].append(kw["expected"])
        return True

    Eval(
        "weather",
        lambda row: "answer 3",
        local_scorers={
            "Rule check": rule_fn,
            "Model judge": model_fn,
            "Undeclared check": undeclared_fn,
        },
        client=rec_client,
        out=io.StringIO(),
        poll_s=0,
        row_scope="all",
        final_check_grant="fcg_mixed_bar_all",
    ).run()

    assert seen["rule"] == [{"value": "answer 1"}, {"value": "answer 2"}, {"value": "answer 3"}]
    assert seen["model"] == [{"value": "answer 1"}, {"value": "answer 2"}, None]
    assert seen["undeclared"] == [{"value": "answer 1"}, {"value": "answer 2"}, None]


def test_d040_fail_fast_when_all_scope_held_out_rows_have_no_expected_for_rule_scorer(
        rec_client, rec_aq, held_out_row, monkeypatch):
    rule_id = "5c000000-0000-0000-0000-000000000060"
    rec_aq.scorers.append({"id": rule_id, "name": "Clause rule", "kind": "reported", "decides_by": "rule"})
    monkeypatch.setitem(ROWS[2], "expected", None)
    monkeypatch.setitem(ROWS[2], "expected_status", "none")

    task_calls: list[object] = []
    grant_secret = "fcg_secret_must_not_leak_all_scope"

    with pytest.raises(HumaxError) as exc:
        Eval(
            "weather",
            lambda row: task_calls.append(row) or "answer",
            local_scorers={"Clause rule": lambda input, output, expected: output == expected},
            client=rec_client,
            out=io.StringIO(),
            poll_s=0,
            row_scope="all",
            final_check_grant=grant_secret,
        ).run()

    msg = str(exc.value)
    assert "Clause rule" in msg
    assert "0%" in msg
    assert grant_secret not in msg
    assert task_calls == []
    assert not any(m == "POST" and p == "/v1/experiments/upload" for m, p, _ in rec_aq.calls)
