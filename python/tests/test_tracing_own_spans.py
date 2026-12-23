"""``init(only_own_spans=...)``: which spans of the process go to Humax OS.

"Own" is a span of humax_sdk or humax_overrides. "Other" is a span of any other library on the same tracer provider.
Another exporter on that provider gets every span in every row.

| Row | Input                                                            | Humax OS gets                              |
|-----|------------------------------------------------------------------|--------------------------------------------|
| 1   | option left out, variable not set                                | own and other                              |
| 2   | only_own_spans=True                                              | own                                        |
| 3   | only_own_spans=False, variable on                                | own and other: the argument wins           |
| 4   | option left out, variable 1, true, yes or on, or the AQ_ name    | own                                        |
| 5   | option left out, variable blank, 0, false or another word        | own and other                              |
| 6   | True, scope is one of our names or a dotted child of one         | the span                                   |
| 7   | True, scope only looks like ours, or is empty                    | nothing                                    |
| 8   | True, scope is missing, not text, or raises when read            | nothing, and the program sees no error     |
| 9   | init again with another value, same address and key              | what the new value says, each span once    |
| 10  | init or setup again without the option                           | what the earlier init said                 |
| 11  | init again with another value and another key                    | the old key gets nothing it was not to get |
| 12  | init again with another value, and init fails                    | own: True takes effect, False does not     |
| 13  | True, kill switch on, then off again                             | nothing, then own                          |
| 14  | True, flush, then shutdown                                       | the waiting own spans, then nothing        |
| 15  | True, own span inside an other span                              | the own span, trace ID and parent ID kept  |
| 16  | True, together with redact                                       | own, error texts through redact            |
| 17  | True, an Eval run                                                | own, and the run and its warnings the same |
| 18  | a value that is not True, False or None                          | HumaxError, and nothing changes            |
| 19  | every tracer name in the source of both packages                 | is one of ours                             |
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.trace.v1 import trace_pb2
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

import humax_sdk
from humax_sdk import tracing

PACKAGES = Path(__file__).resolve().parents[2]
OVERRIDES = PACKAGES / ("aq-overrides" if (PACKAGES / "aq-overrides").is_dir() else "overrides")
OWN, OTHER = ["own"], ["other", "own"]


class Wire(SpanExporter):
    """Stands in for an OTLP exporter and keeps the spans as they would travel."""

    def __init__(self, **kwargs: Any) -> None:
        self.spans: list[trace_pb2.Span] = []
        self.closed = False

    def export(self, spans: Any) -> SpanExportResult:
        for resource in encode_spans(spans).resource_spans:
            self.spans += [span for scope in resource.scope_spans for span in scope.spans]
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self.closed = True

    def names(self) -> list[str]:
        return sorted(span.name for span in self.spans)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    """The SDK, another library and a customer's own exporter on one real tracer provider."""
    for name in ("TRACING_DISABLED", "ONLY_OWN_SPANS"):
        monkeypatch.delenv(f"HUMAX_{name}", raising=False)
        monkeypatch.delenv(f"AQ_{name}", raising=False)
    provider, customer, made = TracerProvider(shutdown_on_exit=False), Wire(), []

    def make(**kwargs: Any) -> Wire:
        made.append(Wire())
        return made[-1]

    provider.add_span_processor(SimpleSpanProcessor(customer))
    monkeypatch.setattr(tracing, "OTLPSpanExporter", make)
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    monkeypatch.setattr(tracing.atexit, "register", lambda fn: None)
    tracing.reset_tracing()

    class World:
        exporters = made
        everything = customer
        tracer = staticmethod(provider.get_tracer)
        other = provider.get_tracer("google.cloud.bigquery", "3.40.0")

        def init(self, key: str = "humax_live_k", **kwargs: Any) -> None:
            humax_sdk.init("p", key, "https://humax.example.com", **kwargs)

        def work(self) -> list[str]:
            """One own and one other span. Returns the names that reached Humax OS because of them."""
            before = [len(wire.spans) for wire in made]
            with humax_sdk.span("own"):
                pass
            with self.other.start_as_current_span("other", attributes={"table": "customers"}):
                pass
            assert humax_sdk.flush() is True
            return sorted(s.name for wire, n in zip(made, before, strict=True) for s in wire.spans[n:])

    yield World()
    tracing.reset_tracing()
    humax_sdk.set_config(None)


def test_row_1_without_the_option_every_span_is_sent_as_today(world):
    world.init()
    assert world.work() == OTHER == world.everything.names()


def test_row_2_the_option_sends_own_spans_and_other_exporters_still_get_everything(world):
    world.init(only_own_spans=True)
    assert world.work() == OWN
    assert world.everything.names() == OTHER


def test_row_3_the_argument_wins_over_the_variable(world, monkeypatch):
    monkeypatch.setenv("HUMAX_ONLY_OWN_SPANS", "1")
    world.init(only_own_spans=False)
    assert world.work() == OTHER


@pytest.mark.parametrize("name", ["HUMAX_ONLY_OWN_SPANS", "AQ_ONLY_OWN_SPANS"])
@pytest.mark.parametrize("raw", ["1", "true", " TRUE ", "Yes", "on"])
def test_row_4_the_variable_turns_it_on(world, monkeypatch, name, raw):
    monkeypatch.setenv(name, raw)
    world.init()
    assert world.work() == OWN


@pytest.mark.parametrize("raw", ["", "  ", "0", "false", "off", "enabled"])
def test_row_5_any_other_value_leaves_it_off(world, monkeypatch, raw):
    monkeypatch.setenv("HUMAX_ONLY_OWN_SPANS", raw)
    world.init()
    assert world.work() == OTHER


def test_row_5_the_humax_name_wins_over_the_earlier_one(world, monkeypatch):
    monkeypatch.setenv("AQ_ONLY_OWN_SPANS", "1")
    monkeypatch.setenv("HUMAX_ONLY_OWN_SPANS", "0")
    world.init()
    assert world.work() == OTHER


@pytest.mark.parametrize("scope,sent", [
    ("humax_sdk", True), ("humax_overrides", True), ("humax_overrides.anthropic", True), ("humax_sdk.later", True),
    ("humax_sdk_other", False), ("humax_overridesx.anthropic", False), ("my.humax_sdk", False), ("humax", False),
    ("Humax_SDK", False), ("humax_sdk ", False), ("", False), ("openinference.instrumentation.langchain", False)])
def test_rows_6_and_7_the_scope_name_decides(world, scope, sent):
    world.init(only_own_spans=True)
    with world.tracer(scope).start_as_current_span("work"):
        pass
    assert humax_sdk.flush() is True
    assert world.exporters[0].names() == (["work"] if sent else [])
    assert world.everything.names() == ["work"]


def test_row_6_the_calls_of_humax_overrides_are_sent(world, monkeypatch):
    monkeypatch.syspath_prepend(str(OVERRIDES))
    world.init(only_own_spans=True)
    with humax_sdk.model_call({"model": "m", "messages": []}) as call:
        call.response({"model": "m", "content": [], "usage": {"input_tokens": 1, "output_tokens": 1}})
    with humax_sdk.tool_call("lookup", {"id": 1}) as tool:
        tool.result("found")
    assert humax_sdk.flush() is True
    assert world.exporters[0].names() == ["chat m", "execute_tool lookup"]


class Unreadable:
    @property
    def instrumentation_scope(self) -> Any:
        raise RuntimeError("no scope")


@pytest.mark.parametrize("ended", [
    SimpleNamespace(), SimpleNamespace(instrumentation_scope=None), Unreadable(),
    SimpleNamespace(instrumentation_scope=SimpleNamespace(name=None)),
    SimpleNamespace(instrumentation_scope=SimpleNamespace(name=b"humax_sdk"))],
    ids=["no scope attribute", "scope None", "scope raises", "name None", "name bytes"])
def test_row_8_a_scope_that_cannot_be_read_is_not_sent(world, monkeypatch, ended):
    handed: list[Any] = []
    processor = tracing._DelegatingSpanProcessor(SimpleNamespace(on_end=handed.append))
    processor.on_end(ended)
    assert handed == [ended]  # Without the option the scope is not looked at.
    monkeypatch.setenv("HUMAX_ONLY_OWN_SPANS", "1")
    processor.on_end(ended)
    assert handed == [ended]


def test_row_9_another_value_takes_effect_with_the_same_address_and_key(world):
    world.init()
    assert world.work() == OTHER
    world.init(only_own_spans=True)
    assert world.work() == OWN
    world.init(only_own_spans=True)
    assert world.work() == OWN
    world.init(only_own_spans=False)
    assert world.work() == OTHER
    assert world.everything.names() == sorted(OTHER * 4)


def test_row_10_an_init_or_setup_that_does_not_name_it_keeps_it(world, monkeypatch):
    """A second module of the same service may call init() too, and the MCP server calls setup()."""
    world.init(only_own_spans=True)
    world.init()
    assert world.work() == OWN
    world.init("humax_live_2")
    assert world.work() == OWN
    tracing.setup(humax_sdk.Config("p", "humax_live_3", "https://humax.example.com", "https://humax.example.com"))
    assert world.work() == OWN
    monkeypatch.setenv("HUMAX_ONLY_OWN_SPANS", "0")
    world.init()
    assert world.work() == OWN


@pytest.mark.parametrize("before,after", [(True, False), (False, True)])
def test_row_11_a_new_key_with_a_new_value(world, before, after):
    world.init(only_own_spans=before)
    for tracer, name in ((world.tracer("humax_sdk"), "own"), (world.other, "other")):
        tracer.start_span(name).end()  # Still waiting when init() is called again.
    world.init("humax_live_2", only_own_spans=after)
    old, new = world.exporters
    assert (old.names(), old.closed) == (OWN if before else OTHER, True)
    assert world.work() == (OWN if after else OTHER) == new.names()


@pytest.mark.parametrize("before,after", [(True, False), (False, True)])
def test_row_12_an_init_that_fails_leaves_the_narrower_of_the_two(world, monkeypatch, before, after):
    world.init(only_own_spans=before)
    with monkeypatch.context() as patch:
        patch.setattr(tracing, "BatchSpanProcessor", lambda exporter: (_ for _ in ()).throw(RuntimeError("no thread")))
        with pytest.raises(RuntimeError):
            world.init("humax_live_2", only_own_spans=after)
    assert world.work() == OWN


def test_row_13_the_kill_switch_stops_own_spans_too(world, monkeypatch):
    world.init(only_own_spans=True)
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "1")
    assert world.work() == []
    monkeypatch.delenv("HUMAX_TRACING_DISABLED")
    assert world.work() == OWN


def test_row_14_flush_and_shutdown_send_the_waiting_own_spans(world):
    world.init(only_own_spans=True)
    assert world.work() == OWN  # work() checks that flush() answers True.
    for tracer, name in ((world.tracer("humax_sdk"), "own"), (world.other, "other")):
        tracer.start_span(name).end()
    humax_sdk.shutdown()
    assert (world.exporters[0].names(), world.exporters[0].closed) == (OWN * 2, True)
    assert world.work() == [] and world.exporters[0].names() == OWN * 2


def test_row_15_own_spans_under_a_left_out_parent_stay_one_trace(world):
    world.init(only_own_spans=True)
    with world.other.start_as_current_span("GET /ask") as request:
        with humax_sdk.span("first"):
            with world.other.start_as_current_span("query") as query:
                with humax_sdk.span("inside the query"):
                    pass
        with humax_sdk.span("second"):
            pass
    assert humax_sdk.flush() is True
    sent = {span.name: span for span in world.exporters[0].spans}
    assert sorted(sent) == ["first", "inside the query", "second"]
    root, inner = request.get_span_context(), query.get_span_context()
    assert {span.trace_id for span in sent.values()} == {root.trace_id.to_bytes(16, "big")}
    assert {name: span.parent_span_id for name, span in sent.items()} == {
        "first": root.span_id.to_bytes(8, "big"), "second": root.span_id.to_bytes(8, "big"),
        "inside the query": inner.span_id.to_bytes(8, "big")}


def test_row_16_redact_still_covers_the_own_spans(world):
    world.init(only_own_spans=True, redact=lambda text: "masked")
    for tracer in (world.tracer("humax_sdk"), world.other):
        with pytest.raises(ValueError):
            with tracer.start_as_current_span("own" if tracer is not world.other else "other"):
                raise ValueError("anna@example.test")
    assert humax_sdk.flush() is True
    (span,) = world.exporters[0].spans
    assert (span.name, span.status.message) == ("own", "masked")


def test_row_17_an_eval_run_is_the_same_with_the_option_on(world, aq, client):
    fp = humax_sdk.fingerprint(prompt="Answer briefly.")

    def run(only_own_spans: bool) -> tuple[Any, ...]:
        world.init("aq_live_test_key", only_own_spans=only_own_spans)
        before, calls = len(world.exporters[0].spans), len(aq.calls)
        aq.statuses = ["running", "completed"]

        def task(row: dict) -> str:
            with humax_sdk.span("own"):
                # The fingerprint sits on the other library's span, as a framework would carry it.
                with world.other.start_as_current_span("other", attributes=humax_sdk.fingerprint_attributes(fp)):
                    return f"answer to {row['prompt']}"

        out = io.StringIO()
        result = humax_sdk.Eval(dataset="weather", task=task, scorers=["States the value"], name="run", fingerprint=fp,
                                client=client, out=out).run()
        assert humax_sdk.flush() is True
        uploads = [body for method, path, body in aq.calls[calls:] if path == "/v1/experiments/upload"]
        for upload in uploads:
            for row in upload["results"]:
                row.pop("latency_ms", None)
        assert len(uploads) == 1 and len(uploads[0]["results"]) == 3
        return (result.exit_code, result.verdict, uploads, out.getvalue(),
                {span.name for span in world.exporters[0].spans[before:]})

    *with_all, all_names = run(False)
    *with_own, own_names = run(True)
    assert with_own == with_all and "Warning" not in with_all[-1]
    assert "other" in all_names and own_names == all_names - {"other"}


@pytest.mark.parametrize("value", ["true", "false", 1, 0, []])
def test_row_18_a_value_that_is_not_a_boolean_is_refused(world, value):
    with pytest.raises(humax_sdk.HumaxError, match="only_own_spans"):
        world.init(only_own_spans=value, redact=lambda text: "masked")
    assert world.exporters == [] and tracing._redact is None and tracing.only_own_spans() is False


def test_row_19_every_tracer_name_in_the_source_is_one_of_ours():
    """A new tracer with another name would be left out without a word."""
    names, calls = set(), 0
    for folder in (Path(humax_sdk.__file__).parent, OVERRIDES / "humax_overrides"):
        sources = sorted(folder.glob("*.py"))
        assert sources, folder
        for source in sources:
            text = source.read_text(encoding="utf-8")
            calls += len(re.findall(r"\bget_tracer\(", text))
            names |= (found := set(re.findall(r'\bget_tracer\("([^"]+)"', text)))
            assert all(tracing._is_own(SimpleNamespace(instrumentation_scope=SimpleNamespace(name=n))) for n in found)
    assert names == {"humax_sdk", "humax_overrides", "humax_overrides.anthropic"}
    assert calls == 4, "A tracer whose name is not written out in the call is not checked here."
