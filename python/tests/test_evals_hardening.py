"""Hardening tests for Eval, resolve_plan, and get_dataset."""
from __future__ import annotations

import copy
import io
import json
import threading
from collections.abc import Mapping
from typing import Any

import httpx
import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import humax_sdk
from humax_sdk import Client, Eval, HumaxError, NotApplicable, TaskOutput, fingerprint, get_dataset
from humax_sdk.config import Config
from humax_sdk.evals import resolve_plan

from conftest import AGENT, DS, ROWS, SC3, experiment

SC4 = "5c000000-0000-0000-0000-000000000004"
INVALID_POSITIVE_INTS = [False, True, 0, -1, 1.5, 1.0, float("nan"), float("inf"), float("-inf"), "2"]
INVALID_NON_NEGATIVE_INTS = [False, True, -1, 0.5, float("nan"), float("inf"), float("-inf"), "0", None]
INVALID_CONCURRENCIES = [False, True, 1.5, 1.0, float("nan"), float("inf"), float("-inf"), "4", None]


class Unprintable:
    def __str__(self) -> str:
        raise RuntimeError("str failed")

    def __repr__(self) -> str:
        raise RuntimeError("repr failed")


class UnprintableError(RuntimeError):
    def __str__(self) -> str:
        raise RuntimeError("error str failed")

    def __repr__(self) -> str:
        raise RuntimeError("error repr failed")


class UnprintableStr(str):
    def __str__(self) -> str:
        raise RuntimeError("str subclass failed")


class BrokenMapping(Mapping[str, Any]):
    def __init__(self, exc: Exception | None = None) -> None:
        self._exc = exc or RuntimeError("mapping failed")

    def __getitem__(self, key: str) -> Any:
        raise self._exc

    def __iter__(self):
        raise self._exc

    def __len__(self) -> int:
        return 1


class BrokenUsageObject:
    @property
    def input_tokens(self) -> int:
        raise RuntimeError("input_tokens failed")

    @property
    def output_tokens(self) -> int:
        return 7


class BrokenTaskOutput(TaskOutput):
    @property  # type: ignore[override]
    def model(self) -> str:
        raise RuntimeError("model failed")

    @model.setter
    def model(self, value: Any) -> None:
        pass

    @property  # type: ignore[override]
    def prompt_sha256(self) -> str:
        raise RuntimeError("prompt_sha256 failed")

    @prompt_sha256.setter
    def prompt_sha256(self, value: Any) -> None:
        pass

    @property  # type: ignore[override]
    def cost_usd(self) -> Any:
        raise RuntimeError("cost_usd failed")

    @cost_usd.setter
    def cost_usd(self, value: Any) -> None:
        pass

    @property  # type: ignore[override]
    def metadata(self) -> Any:
        raise RuntimeError("metadata failed")

    @metadata.setter
    def metadata(self, value: Any) -> None:
        pass

    @property  # type: ignore[override]
    def stop_reason(self) -> Any:
        raise RuntimeError("stop_reason failed")

    @stop_reason.setter
    def stop_reason(self, value: Any) -> None:
        pass


def _make_eval(client: Client, task=lambda x: f"answer for {x['prompt']}", **kw: Any) -> tuple[Eval, io.StringIO]:
    out = io.StringIO()
    kw.setdefault("scorers", ["States the value"])
    return Eval("weather", task, client=client, out=out, poll_s=0, **kw), out


# ── Numeric parameter validation ──────────────────────────────────────────

@pytest.mark.parametrize("bad", INVALID_POSITIVE_INTS)
def test_eval_rejects_invalid_repeats_before_network(client: Client, aq: Any, bad: Any) -> None:
    with pytest.raises(HumaxError) as err:
        _make_eval(client, repeats=bad)
    assert "repeats" in str(err.value)
    assert err.value.fix
    assert not aq.calls


@pytest.mark.parametrize("bad", INVALID_POSITIVE_INTS)
def test_resolve_plan_rejects_invalid_repeats_before_network(client: Client, aq: Any, bad: Any) -> None:
    with pytest.raises(HumaxError) as err:
        resolve_plan(client, "weather", agent=None, compare_to="current", version=None, repeats=bad, scorers=[])
    assert "repeats" in str(err.value)
    assert err.value.fix
    assert not aq.calls


@pytest.mark.parametrize("bad", INVALID_POSITIVE_INTS)
def test_eval_and_resolve_plan_reject_invalid_dataset_version_before_network(client: Client, aq: Any, bad: Any) -> None:
    with pytest.raises(HumaxError) as err:
        _make_eval(client, dataset_version=bad, compare_to="current", scorers=[])
    assert "version" in str(err.value)
    assert err.value.fix
    with pytest.raises(HumaxError) as err2:
        resolve_plan(client, "weather", agent=None, compare_to="current", version=bad, repeats=None, scorers=[])
    assert "version" in str(err2.value)
    assert err2.value.fix
    assert not aq.calls


def test_resolve_plan_accepts_none_and_positive_ints(client: Client, aq: Any) -> None:
    aq.base["dataset_version"], aq.base["repeats"] = 2, 4
    inherited = resolve_plan(client, "weather", agent=None, compare_to="current", version=None, repeats=None, scorers=[])
    assert inherited["version"] == 2 and inherited["repeats"] == 4
    explicit = resolve_plan(client, "weather", agent=None, compare_to="current", version=1, repeats=2, scorers=[])
    assert explicit["version"] == 1 and explicit["repeats"] == 2


@pytest.mark.parametrize("field,bad", [("repeats", 0), ("dataset_version", 0), ("allow_errors", -1)])
def test_eval_run_rejects_mutated_invalid_numeric_fields_before_network(
    client: Client, aq: Any, field: str, bad: Any,
) -> None:
    ev, _ = _make_eval(client)
    setattr(ev, field, bad)
    with pytest.raises(HumaxError) as err:
        ev.run()
    assert err.value.fix
    assert not aq.calls


@pytest.mark.parametrize("bad", INVALID_NON_NEGATIVE_INTS)
def test_eval_rejects_invalid_allow_errors_before_network(client: Client, aq: Any, bad: Any) -> None:
    with pytest.raises(HumaxError) as err:
        _make_eval(client, allow_errors=bad)
    assert "allow_errors" in str(err.value)
    assert err.value.fix
    assert not aq.calls


@pytest.mark.parametrize("bad", INVALID_CONCURRENCIES)
def test_eval_rejects_non_int_concurrency_before_network(client: Client, aq: Any, bad: Any) -> None:
    with pytest.raises(HumaxError) as err:
        _make_eval(client, concurrency=bad)
    assert "concurrency" in str(err.value)
    assert err.value.fix
    assert not aq.calls


def test_eval_accepts_valid_allow_errors_and_clamps_int_concurrency(client: Client) -> None:
    assert _make_eval(client, allow_errors=0)[0].allow_errors == 0
    assert _make_eval(client, allow_errors=3)[0].allow_errors == 3
    assert _make_eval(client, concurrency=0)[0].concurrency == 1
    assert _make_eval(client, concurrency=3)[0].concurrency == 3


# ── Per-run state isolation ───────────────────────────────────────────────

def test_sequential_runs_do_not_leak_left_out_or_span_warnings(
    client: Client, aq: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))

    fp = fingerprint(prompt="system prompt")
    attrs = humax_sdk.fingerprint_attributes(fp)
    aq.result["target"] = {"kind": "sdk", "fingerprint": fp}
    phase = {"run": 1}

    def task(row: dict[str, Any]) -> TaskOutput:
        if phase["run"] == 1:
            with humax_sdk.span("child"):
                return TaskOutput("a", stop_reason="   ")
        with humax_sdk.span("child", **attrs):
            return TaskOutput("b", stop_reason="end_turn")

    ev, out = _make_eval(client, task, fingerprint=fp)
    ev.run()
    first_out = out.getvalue()
    assert "Left out blank stop_reason on 3 rows." in first_out
    assert "Warning: spans from the task did not carry the fingerprint" in first_out

    phase["run"] = 2
    ev.run()
    second_out = out.getvalue()[len(first_out):]
    assert "Left out" not in second_out
    assert "Warning:" not in second_out


def test_concurrent_runs_do_not_mix_left_out_local_meta_or_span_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))

    fp = fingerprint(prompt="system prompt")
    attrs = humax_sdk.fingerprint_attributes(fp)
    lock = threading.Lock()
    scorer_calls = 0
    row_calls = 0
    uploads: list[dict[str, Any]] = []
    run1_in_task = threading.Event()
    run2_in_task = threading.Event()
    seen_expected: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal scorer_calls, row_calls
        path, method = req.url.path, req.method
        if (method, path) == ("GET", "/v1/datasets"):
            return httpx.Response(200, json=[{"id": DS, "name": "weather", "current_version": 1, "row_count": 1}])
        if (method, path) == ("GET", "/v1/connected-agents"):
            return httpx.Response(200, json=[{"id": AGENT, "name": "my-agent", "service_name": "my-agent"}])
        if (method, path) == ("GET", "/v1/scorers"):
            with lock:
                scorer_calls += 1
                idx = scorer_calls
            sid = "sc-run-1" if idx == 1 else "sc-run-2"
            decides_by = "rule" if idx == 1 else "judge"
            return httpx.Response(200, json=[{"id": sid, "name": "Intensity band", "kind": "reported", "decides_by": decides_by}])
        if (method, path) == ("GET", f"/v1/datasets/{DS}/rows"):
            with lock:
                row_calls += 1
                idx = row_calls
            return httpx.Response(200, json=[{
                "id": f"row-{idx}",
                "split": "held_out",
                "input": {"prompt": f"run-{idx}"},
                "expected": {"secret": f"exp-{idx}"},
            }])
        if (method, path) == ("POST", "/v1/experiments/upload"):
            body = json.loads(req.content)
            with lock:
                uploads.append(body)
                upload_num = len(uploads)
            exp = experiment(f"exp-{upload_num}", "concurrent", target={"kind": "sdk", "fingerprint": fp})
            return httpx.Response(201, json=exp)
        if method == "GET" and path.startswith("/v1/experiments/"):
            exp = experiment(path.rsplit("/", 1)[-1], "concurrent", target={"kind": "sdk", "fingerprint": fp})
            return httpx.Response(200, json=exp)
        return httpx.Response(404, json={"detail": {"message": "not found"}})

    cfg = Config(project="my-agent", api_key="aq_live_test_key", endpoint="https://aq.test", ui_url="https://app.test")
    client = Client(cfg, transport=httpx.MockTransport(handler), sleep=lambda s: None)

    def task(row: dict[str, Any]) -> TaskOutput:
        if row["prompt"] == "run-1":
            run1_in_task.set()
            assert run2_in_task.wait(timeout=5)
            with humax_sdk.span("child"):
                return TaskOutput("out-1", stop_reason="   ")
        assert run1_in_task.wait(timeout=5)
        run2_in_task.set()
        with humax_sdk.span("child", **attrs):
            return TaskOutput("out-2", stop_reason=123)  # type: ignore[arg-type]

    def scorer(input: dict[str, Any], expected: Any) -> float:
        with lock:
            seen_expected[input["prompt"]] = expected
        return 1.0

    out = io.StringIO()
    ev = Eval(
        "weather",
        task,
        local_scorers={"Intensity band": scorer},
        fingerprint=fp,
        concurrency=1,
        client=client,
        out=out,
        poll_s=0,
    )

    errors: list[BaseException] = []

    def worker() -> None:
        try:
            ev.run()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    assert run1_in_task.wait(timeout=5)
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert not t1.is_alive() and not t2.is_alive()
    assert not errors
    assert len(uploads) == 2
    by_row = {u["results"][0]["row_id"]: u for u in uploads}
    assert by_row["row-1"]["scorer_ids"] == ["sc-run-1"]
    assert list(by_row["row-1"]["results"][0]["scores"]) == ["sc-run-1"]
    assert by_row["row-2"]["scorer_ids"] == ["sc-run-2"]
    assert list(by_row["row-2"]["results"][0]["scores"]) == ["sc-run-2"]
    assert seen_expected == {"run-1": {"secret": "exp-1"}, "run-2": None}

    said = out.getvalue()
    assert said.count("Left out blank stop_reason on 1 row.") == 1
    assert said.count("Left out non-string stop_reason (int) on 1 row.") == 1
    assert said.count("Warning: spans from the task did not carry the fingerprint") == 1


# ── Safe text formatting & guarded property reads ─────────────────────────

def test_safe_text_handles_unprintable_objects_deterministically() -> None:
    from humax_sdk.evals import _safe_text

    text = _safe_text(Unprintable())
    assert isinstance(text, str) and "Unprintable" in text
    assert _safe_text(Unprintable()) == text
    assert _safe_text("plain") == "plain"


def test_unprintable_task_and_scorer_errors_do_not_crash_run(client: Client, aq: Any) -> None:
    def task(row: dict[str, Any]) -> Any:
        if row["prompt"] == "question 1":
            raise UnprintableError("hidden")
        if row["prompt"] == "question 2":
            return Unprintable()
        return "ok"

    def scorer(input: dict[str, Any], output: Any) -> Any:
        if input["prompt"] == "question 2":
            raise UnprintableError("scorer boom")
        raise NotApplicable(Unprintable())  # type: ignore[arg-type]

    ev, _ = _make_eval(client, task, local_scorers={"Intensity band": scorer})
    result = ev.run()
    prompt = {r["id"]: r["input"]["prompt"] for r in ROWS}
    by_prompt = {prompt[r["row_id"]]: r for r in aq.sent("POST", "/v1/experiments/upload")["results"]}

    assert by_prompt["question 1"]["status"] == "error"
    assert "UnprintableError" in by_prompt["question 1"]["error"]
    assert len(result.errors) == 1
    assert "status" not in by_prompt["question 2"]
    assert isinstance(by_prompt["question 2"]["output"], str)
    assert "UnprintableError" in by_prompt["question 2"]["scores"][SC3]["error"]
    assert by_prompt["question 3"]["scores"][SC3]["not_applicable"] is True
    assert isinstance(by_prompt["question 3"]["scores"][SC3]["reason"], str)


def test_unprintable_and_raising_task_output_fields_are_left_out_without_failing_row(
    client: Client, aq: Any,
) -> None:
    def task(row: dict[str, Any]) -> TaskOutput:
        if row["prompt"] == "question 1":
            return TaskOutput(
                "a",
                model=Unprintable(),  # type: ignore[arg-type]
                usage={"input_tokens": Unprintable()},
                prompt_sha256=Unprintable(),  # type: ignore[arg-type]
                cost_usd=Unprintable(),
                metadata={"ok": True, "bad": Unprintable()},
                stop_reason=Unprintable(),  # type: ignore[arg-type]
            )
        if row["prompt"] == "question 2":
            return BrokenTaskOutput("b", usage=BrokenUsageObject())
        return TaskOutput(
            "c",
            model=UnprintableStr("vertex_ai/other-model"),
            cost_usd=UnprintableStr("0.5"),
            metadata=BrokenMapping(),  # type: ignore[arg-type]
        )

    ev, out = _make_eval(client, task, model="vertex_ai/gemini-3.8-flash")
    ev.run()
    prompt = {r["id"]: r["input"]["prompt"] for r in ROWS}
    by_prompt = {prompt[r["row_id"]]: r for r in aq.sent("POST", "/v1/experiments/upload")["results"]}

    r1 = by_prompt["question 1"]
    assert r1["output"] == "a" and "status" not in r1
    assert not {"model", "tokens_in", "prompt_sha256", "cost_usd", "stop_reason"} & set(r1)
    assert r1["metadata"]["ok"] is True and isinstance(r1["metadata"]["bad"], str)

    r2 = by_prompt["question 2"]
    assert r2["output"] == "b" and "status" not in r2
    assert r2["tokens_out"] == 7 and "tokens_in" not in r2
    assert not {"model", "prompt_sha256", "cost_usd", "metadata", "stop_reason"} & set(r2)

    r3 = by_prompt["question 3"]
    assert r3["output"] == "c" and "status" not in r3
    assert not {"model", "cost_usd", "metadata"} & set(r3)
    assert "Left out" in out.getvalue()


def test_unprintable_scorer_reasons_and_unreadable_judge_usage(client: Client, aq: Any) -> None:
    def scorer(input: dict[str, Any]) -> Any:
        if input["prompt"] == "question 1":
            return {"score": 0.5, "reason": Unprintable()}
        if input["prompt"] == "question 2":
            return {"not_applicable": True, "reason": Unprintable()}
        raise NotApplicable("skip", usage=BrokenMapping(UnprintableError()))

    ev, _ = _make_eval(client, scorers=[], local_scorers={"Intensity band": scorer})
    ev.run()
    prompt = {r["id"]: r["input"]["prompt"] for r in ROWS}
    by_prompt = {prompt[r["row_id"]]: r["scores"][SC3] for r in aq.sent("POST", "/v1/experiments/upload")["results"]}

    assert by_prompt["question 1"]["score"] == 0.5
    assert isinstance(by_prompt["question 1"]["reason"], str)
    assert by_prompt["question 2"]["not_applicable"] is True
    assert isinstance(by_prompt["question 2"]["reason"], str)
    assert "Could not read the judge usage of NotApplicable" in by_prompt["question 3"]["error"]


def test_unprintable_judge_usage_values_and_compare_error(
    client: Client, aq: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class UnprintableHumaxError(HumaxError):
        def __str__(self) -> str:
            raise RuntimeError("humax str failed")

    monkeypatch.setattr(client, "compare", lambda *a, **k: (_ for _ in ()).throw(UnprintableHumaxError("cmp")))

    def scorer(output: Any) -> Any:
        raise NotApplicable("skip", model=Unprintable(), cost_usd=Unprintable())

    ev, out = _make_eval(client, compare_to="current", scorers=[], local_scorers={"Intensity band": scorer})
    result = ev.run()
    assert isinstance(result.compare_error, str) and "UnprintableHumaxError" in result.compare_error
    assert "Left out" in out.getvalue()

    with pytest.raises(HumaxError):
        Eval("weather", lambda x: x, row_scope=Unprintable(), client=client)  # type: ignore[arg-type]
    with pytest.raises(HumaxError):
        Eval("weather", lambda x: x, model=Unprintable(), client=client)  # type: ignore[arg-type]


# ── Defensive copy isolation ──────────────────────────────────────────────

def test_task_mutating_input_does_not_affect_later_repeats_or_local_scorers(
    client: Client, aq: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_rows = [{
        "id": ROWS[0]["id"],
        "input": {"prompt": "q1", "tags": ["a"], "nested": {"count": 0}},
        "expected": {"items": [1]},
        "metadata": {"flags": ["orig"]},
    }]
    monkeypatch.setattr(client, "rows", lambda *a, **k: source_rows)
    seen_task: list[dict[str, Any]] = []
    seen_scorer: list[dict[str, Any]] = []

    def task(value: dict[str, Any]) -> str:
        seen_task.append(copy.deepcopy(value))
        value["tags"].append("mutated")
        value["nested"]["count"] += 1
        return "ok"

    def scorer(input: dict[str, Any]) -> float:
        seen_scorer.append(copy.deepcopy(input))
        return 1.0

    ev, _ = _make_eval(client, task, repeats=2, concurrency=1, local_scorers={"Intensity band": scorer})
    ev.run()

    expected_input = {"prompt": "q1", "tags": ["a"], "nested": {"count": 0}}
    assert seen_task == [expected_input, expected_input]
    assert seen_scorer == [expected_input, expected_input]
    assert source_rows[0]["input"] == expected_input


def test_local_scorer_mutating_values_does_not_affect_other_scorers_or_upload(
    client: Client, aq: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    aq.scorers.append({"id": SC4, "name": "Second check", "kind": "reported"})
    source_rows = [{
        "id": ROWS[0]["id"],
        "input": {"prompt": "q1", "tags": ["in"]},
        "expected": {"tags": ["exp"]},
        "metadata": {"tags": ["meta"]},
    }]
    monkeypatch.setattr(client, "rows", lambda *a, **k: source_rows)
    seen_second: list[dict[str, Any]] = []

    def first_scorer(input: Any, output: Any, expected: Any, metadata: Any) -> float:
        input["tags"].append("bad")
        output["tags"].append("bad")
        expected["tags"].append("bad")
        metadata["tags"].append("bad")
        return 1.0

    def second_scorer(input: Any, output: Any, expected: Any, metadata: Any) -> float:
        seen_second.append(copy.deepcopy({"input": input, "output": output, "expected": expected, "metadata": metadata}))
        return 0.5

    ev, _ = _make_eval(
        client,
        task=lambda x: {"tags": ["out"]},
        scorers=[],
        local_scorers={"Intensity band": first_scorer, "Second check": second_scorer},
    )
    ev.run()

    assert seen_second == [{
        "input": {"prompt": "q1", "tags": ["in"]},
        "output": {"tags": ["out"]},
        "expected": {"tags": ["exp"]},
        "metadata": {"tags": ["meta"]},
    }]
    uploaded = aq.sent("POST", "/v1/experiments/upload")["results"][0]
    assert uploaded["output"] == {"tags": ["out"]}
    assert source_rows[0]["input"] == {"prompt": "q1", "tags": ["in"]}
    assert source_rows[0]["expected"] == {"tags": ["exp"]}
    assert source_rows[0]["metadata"] == {"tags": ["meta"]}


# ── get_dataset version validation ────────────────────────────────────────

@pytest.mark.parametrize("bad", INVALID_POSITIVE_INTS)
def test_get_dataset_rejects_invalid_version_before_network(monkeypatch: pytest.MonkeyPatch, bad: Any) -> None:
    def fail_client() -> Any:
        raise AssertionError("_client must not be called for an invalid version")

    monkeypatch.setattr(humax_sdk, "_client", fail_client)
    with pytest.raises(HumaxError) as err:
        get_dataset("weather", version=bad)
    assert "version" in str(err.value)
    assert err.value.fix


def test_get_dataset_none_uses_current_version_and_positive_int_passes_through(
    client: Client, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(humax_sdk, "_client", lambda: client)
    assert get_dataset("weather")["version"] == 3
    assert get_dataset("weather", version=None)["version"] == 3
    assert get_dataset("weather", version=2)["version"] == 2


# ── Review regression tests ───────────────────────────────────────────────

class SelfStr(str):
    def __str__(self) -> str:
        return self

    def __repr__(self) -> str:
        raise RuntimeError("repr failed")

    def __getitem__(self, key: Any) -> str:
        raise RuntimeError("getitem failed")

    def strip(self, *args: Any, **kwargs: Any) -> str:
        raise RuntimeError("strip failed")


class BadNameMeta(type):
    @property
    def __name__(cls) -> str:
        raise RuntimeError("name failed")


def _nested_dict(depth: int) -> dict[str, Any]:
    node: dict[str, Any] = {"leaf": 1}
    for _ in range(depth):
        node = {"child": node}
    return node


def test_local_scorer_clones_non_copyable_dict_subclass_and_deeply_nested_json(
    client: Client, aq: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LockDict(dict):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.lock = threading.Lock()

    class BadDeepcopyDict(dict):
        def __deepcopy__(self, memo: Any) -> Any:
            raise RuntimeError("deepcopy failed")

    deep = _nested_dict(500)
    with pytest.raises(RecursionError):
        copy.deepcopy(deep)

    source_rows = [
        {"id": ROWS[0]["id"], "input": {"prompt": "lock"}, "expected": None, "metadata": {}},
        {"id": ROWS[1]["id"], "input": {"prompt": "badcopy"}, "expected": None, "metadata": {}},
        {"id": ROWS[2]["id"], "input": {"prompt": "deep", "nested": deep}, "expected": None, "metadata": {}},
        {"id": "b0000004-0000-0000-0000-000000000000", "input": {"prompt": "rawlock"},
         "expected": None, "metadata": {"lock": threading.Lock()}},
    ]
    monkeypatch.setattr(client, "rows", lambda *a, **k: source_rows)
    aq.scorers.append({"id": SC4, "name": "Second check", "kind": "reported"})
    second_seen: dict[str, Any] = {}

    def task(value: dict[str, Any]) -> Any:
        if value["prompt"] == "lock":
            return LockDict(items=[1])
        if value["prompt"] == "badcopy":
            return BadDeepcopyDict(k="v")
        if value["prompt"] == "deep":
            return _nested_dict(500)
        return "ok"

    def first_scorer(input: Any, output: Any) -> float:
        if input["prompt"] == "lock":
            output["items"].append(2)
        return 1.0

    def second_scorer(input: Any, output: Any) -> float:
        if input["prompt"] != "deep":
            second_seen[input["prompt"]] = output
        return 0.5

    ev, _ = _make_eval(client, task, scorers=[], local_scorers={"Intensity band": first_scorer, "Second check": second_scorer})
    ev.run()

    by_id = {r["row_id"]: r for r in aq.sent("POST", "/v1/experiments/upload")["results"]}
    assert by_id[ROWS[0]["id"]]["output"] == {"items": [1]}
    assert by_id[ROWS[0]["id"]]["scores"][SC3] == {"score": 1.0}
    assert second_seen["lock"] == {"items": [1]}
    assert by_id[ROWS[1]["id"]]["scores"][SC3] == {"score": 1.0}
    assert second_seen["badcopy"] == {"k": "v"}
    assert by_id[ROWS[2]["id"]]["scores"][SC3] == {"score": 1.0}
    assert "Could not copy scorer inputs" in by_id["b0000004-0000-0000-0000-000000000000"]["scores"][SC3]["error"]


def test_safe_text_normalizes_self_returning_str_subclass(client: Client, aq: Any) -> None:
    from humax_sdk.evals import _safe_text

    text = _safe_text(SelfStr("hello"))
    assert type(text) is str and text == "hello"

    ev, out = _make_eval(
        client,
        lambda row: TaskOutput("a", model=SelfStr("bad model"), cost_usd=SelfStr("0.25")),
    )
    ev.run()
    results = aq.sent("POST", "/v1/experiments/upload")["results"]
    assert all(r["output"] == "a" and r["cost_usd"] == "0.25" and "model" not in r for r in results)
    assert "Left out" in out.getvalue()

    with pytest.raises(HumaxError):
        Eval("weather", lambda x: x, row_scope=SelfStr("invalid"), client=client)
    with pytest.raises(HumaxError):
        Eval("weather", lambda x: x, model=SelfStr("bad model"), client=client)


def test_error_text_and_type_name_handle_raising_metaclass_name(client: Client, aq: Any) -> None:
    from humax_sdk.evals import _error_text, _safe_text

    class BadNameError(RuntimeError, metaclass=BadNameMeta):
        pass

    class BadNameObj(metaclass=BadNameMeta):
        pass

    class BadNameUnprintable(metaclass=BadNameMeta):
        def __str__(self) -> str:
            raise RuntimeError("str failed")

    assert _error_text(BadNameError("boom")) == "Error: boom"
    assert _safe_text(BadNameUnprintable()) == "<unprintable>"

    def task(row: dict[str, Any]) -> Any:
        if row["prompt"] == "question 1":
            raise BadNameError("boom")
        return TaskOutput("ok", stop_reason=BadNameObj(), metadata=BadNameObj())  # type: ignore[arg-type]

    ev, out = _make_eval(client, task, scorers=[], local_scorers={"Intensity band": lambda output: BadNameObj()})
    ev.run()
    prompt = {r["id"]: r["input"]["prompt"] for r in ROWS}
    by_prompt = {prompt[r["row_id"]]: r for r in aq.sent("POST", "/v1/experiments/upload")["results"]}

    assert by_prompt["question 1"]["error"] == "Error: boom"
    assert by_prompt["question 2"]["output"] == "ok"
    assert "a object" in by_prompt["question 2"]["scores"][SC3]["error"]
    said = out.getvalue()
    assert "non-string stop_reason (object)" in said
    assert "metadata that is a object" in said


def test_eager_lower_property_and_non_str_strip_or_lower_returns(client: Client, aq: Any) -> None:
    class RaisingLowerStr(str):
        @property  # type: ignore[override]
        def lower(self) -> Any:
            raise RuntimeError("lower attr failed")

    class NonStrLowerStr(str):
        def lower(self) -> Any:
            return 123

    class SelfStrLower(str):
        def lower(self) -> Any:
            return SelfStr("a" * 64)

    class NonStrStripStr(str):
        def strip(self, *args: Any, **kwargs: Any) -> Any:
            return 123

    class SelfStrStrip(str):
        def strip(self, *args: Any, **kwargs: Any) -> Any:
            return SelfStr("end_turn")

    def task(row: dict[str, Any]) -> TaskOutput:
        if row["prompt"] == "question 1":
            return TaskOutput("a", prompt_sha256=RaisingLowerStr("a" * 64), stop_reason=NonStrStripStr("ok"))
        if row["prompt"] == "question 2":
            return TaskOutput("b", prompt_sha256=NonStrLowerStr("a" * 64))
        return TaskOutput("c", prompt_sha256=SelfStrLower("A" * 64), stop_reason=SelfStrStrip(" end_turn "))

    ev, out = _make_eval(client, task)
    ev.run()
    prompt = {r["id"]: r["input"]["prompt"] for r in ROWS}
    by_prompt = {prompt[r["row_id"]]: r for r in aq.sent("POST", "/v1/experiments/upload")["results"]}

    assert by_prompt["question 1"]["output"] == "a"
    assert "prompt_sha256" not in by_prompt["question 1"] and "stop_reason" not in by_prompt["question 1"]
    assert by_prompt["question 2"]["output"] == "b" and "prompt_sha256" not in by_prompt["question 2"]
    assert by_prompt["question 3"]["prompt_sha256"] == "a" * 64
    assert by_prompt["question 3"]["stop_reason"] == "end_turn"
    assert "Left out" in out.getvalue()

    from humax_sdk.evals import _RunState

    direct_stop = ev._stop_reason(SelfStrStrip(" end_turn "), _RunState())["stop_reason"]
    direct_hash = ev._usage(TaskOutput(None, prompt_sha256=SelfStrLower("A" * 64)), _RunState())["prompt_sha256"]
    assert type(direct_stop) is str and direct_stop == "end_turn"
    assert type(direct_hash) is str and direct_hash == "a" * 64


@pytest.mark.parametrize("field,bad", [
    ("repeats", 0), ("dataset_version", 0), ("allow_errors", -1),
    ("concurrency", "4"), ("concurrency", True), ("concurrency", 1.5),
])
def test_eval_run_validates_mutated_fields_before_creating_default_client(
    monkeypatch: pytest.MonkeyPatch, field: str, bad: Any,
) -> None:
    def fail_client() -> Any:
        raise AssertionError("Client must not be called")

    monkeypatch.setattr(humax_sdk.evals, "Client", fail_client)
    ev = Eval("weather", lambda x: x, scorers=["States the value"], out=io.StringIO())
    setattr(ev, field, bad)
    with pytest.raises(HumaxError) as err:
        ev.run()
    assert err.value.fix


def test_eval_run_clamps_mutated_zero_concurrency(client: Client) -> None:
    ev, _ = _make_eval(client)
    ev.concurrency = 0
    assert ev.run().exit_code == 0
