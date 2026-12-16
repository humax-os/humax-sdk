from __future__ import annotations

import asyncio

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import humax_sdk
from humax_sdk import tracing


@pytest.fixture
def memory(monkeypatch):
    """A provider that keeps spans in memory, standing in for the global one."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    return exporter


def test_context_manager_sets_attributes_and_records_exceptions(memory):
    with humax_sdk.span("lookup", tier="gold", count=3, odd=object()) as s:
        s.set_attribute("extra", True)
    with pytest.raises(ValueError):
        with humax_sdk.span("broken"):
            raise ValueError("boom")
    ok, bad = memory.get_finished_spans()
    assert ok.name == "lookup" and ok.attributes["tier"] == "gold" and ok.attributes["count"] == 3
    assert isinstance(ok.attributes["odd"], str) and ok.attributes["extra"] is True
    assert bad.status.status_code.name == "ERROR" and bad.events[0].name == "exception"


def test_a_block_that_ends_normally_reads_ok_unless_it_set_a_status(memory):
    """Humax OS counts a request as delivered when its trace status is OK. UNSET read as unknown."""
    from opentelemetry.trace import Status, StatusCode

    with humax_sdk.span("intake request", **{"input.value": "q"}) as root:
        with humax_sdk.span("model call"):
            pass
        root.set_attribute("output.value", "a")
    with humax_sdk.span("refused") as s:
        s.set_status(Status(StatusCode.ERROR, "no answer"))

    @humax_sdk.trace
    def plan(x):
        return x

    @humax_sdk.trace(name="async plan")
    async def aplan(x):
        return x

    @humax_sdk.trace(name="stream")
    def stream():
        yield 1

    @humax_sdk.trace(name="async stream")
    async def astream():
        yield 1

    plan(1)
    asyncio.run(aplan(1))
    list(stream())
    astream()
    # A handled error recorded on the span, and a span the block ended itself, keep their status.
    with humax_sdk.span("fallback") as s:
        try:
            raise TimeoutError("model timed out")
        except TimeoutError as exc:
            s.record_exception(exc)
    with humax_sdk.span("ended early") as s:
        s.end()
    # A request that caught a failed model call is not marked OK either.
    with humax_sdk.span("caught child"):
        try:
            with humax_sdk.span("failed call"):
                raise TimeoutError("model timed out")
        except TimeoutError:
            pass

    async def later():
        return 1

    @humax_sdk.trace(name="returns a coroutine")
    def ask():
        return later()

    asyncio.run(ask())
    by_name = {s.name: s for s in memory.get_finished_spans()}
    assert by_name["intake request"].status.status_code == StatusCode.OK
    assert by_name["model call"].status.status_code == StatusCode.OK
    # A status the block set itself is kept.
    assert by_name["refused"].status.status_code == StatusCode.ERROR
    assert by_name["refused"].status.description == "no answer"
    assert next(s for n, s in by_name.items() if n.endswith("plan") and n != "async plan").status.status_code == StatusCode.OK
    assert by_name["async plan"].status.status_code == StatusCode.OK
    # A generator's span ends before its work runs, so it says nothing about the work.
    assert by_name["stream"].status.status_code == StatusCode.UNSET
    assert by_name["async stream"].status.status_code == StatusCode.UNSET
    assert by_name["fallback"].status.status_code == StatusCode.UNSET
    assert by_name["ended early"].status.status_code == StatusCode.UNSET
    assert by_name["failed call"].status.status_code == StatusCode.ERROR
    assert by_name["caught child"].status.status_code == StatusCode.UNSET
    assert by_name["returns a coroutine"].status.status_code == StatusCode.UNSET
    # After a failed request, the next one starts clean.
    with humax_sdk.span("next request"):
        pass
    assert memory.get_finished_spans()[-1].status.status_code == StatusCode.OK


def test_decorator_wraps_sync_async_and_keeps_the_function(memory):
    @humax_sdk.trace
    def plain(x):
        """doc"""
        return x + 1

    @humax_sdk.trace(name="searching", index="faq")
    async def fetch(x):
        return x * 2

    assert plain(1) == 2 and plain.__doc__ == "doc" and plain.__name__ == "plain"
    assert asyncio.run(fetch(4)) == 8
    names = [s.name for s in memory.get_finished_spans()]
    assert names[0].endswith("plain") and names[1] == "searching"
    assert memory.get_finished_spans()[1].attributes["index"] == "faq"


def test_init_installs_an_otlp_exporter_to_the_aq_endpoint_with_the_key(monkeypatch):
    added = []

    class Fake(TracerProvider):
        def add_span_processor(self, processor):
            added.append(processor)

    made = []

    class FakeExporter:
        def __init__(self, **kwargs):
            made.append(kwargs)

        def export(self, spans):
            from opentelemetry.sdk.trace.export import SpanExportResult
            return SpanExportResult.SUCCESS

        def shutdown(self):
            pass

        def force_flush(self, timeout_millis=0):
            return True

    monkeypatch.setattr(tracing, "OTLPSpanExporter", FakeExporter)
    provider = Fake()
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(tracing, "_installed", set())
    monkeypatch.setattr(tracing, "_provider", None)
    monkeypatch.setattr(tracing.atexit, "register", lambda fn: None)
    humax_sdk.init("my-agent", "aq_live_k", "https://aq.example/")
    humax_sdk.init("my-agent", "aq_live_k", "https://aq.example/")
    assert len(added) == 1 and len(made) == 1
    assert made[0]["endpoint"] == "https://aq.example/v1/otel/v1/traces"
    assert made[0]["headers"] == {"Authorization": "Bearer aq_live_k"}


def test_init_without_tracing_only_sets_the_config(monkeypatch):
    monkeypatch.setattr(tracing, "setup", lambda config: pytest.fail("traces were off"))
    import humax_sdk as module
    monkeypatch.setattr(module, "setup", lambda config: pytest.fail("traces were off"))
    config = humax_sdk.init("p", "k", "https://aq.example", traces=False)
    assert config.endpoint == "https://aq.example"
