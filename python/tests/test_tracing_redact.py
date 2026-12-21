"""``init(redact=...)`` covers the error texts of every span the SDK sends, whatever library made it (#3995)."""
from __future__ import annotations

import asyncio
import re
import threading
from typing import Any

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.trace.v1 import trace_pb2
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

import humax_sdk
from humax_sdk import tracing

EMAIL = "anna@example.test"
ERROR = trace_pb2.Status.STATUS_CODE_ERROR


def mask(text: str) -> str:
    return re.sub(r"\S+@example\.test", "[email]", text)


def drop(text: str) -> None:
    return None


def broken(text: str) -> str:
    raise RuntimeError(f"cannot mask {text}")


class NotFound(Exception):
    pass


class Wire(SpanExporter):
    """Stands in for an OTLP exporter and keeps the bytes that would travel."""

    def __init__(self, **kwargs: Any) -> None:
        self.sent: list[bytes] = []
        self.threads: set[int] = set()

    def export(self, spans: Any) -> SpanExportResult:
        self.sent += [encode_spans([span]).SerializeToString() for span in spans]
        self.threads.add(threading.get_ident())
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass

    def spans(self) -> dict[str, trace_pb2.Span]:
        found = {}
        for body in self.sent:
            for resource in trace_pb2.TracesData.FromString(body).resource_spans:
                for scope in resource.scope_spans:
                    found.update({span.name: span for span in scope.spans})
        return found


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """The SDK next to a customer's own exporter, both on one provider."""
    monkeypatch.delenv("HUMAX_TRACING_DISABLED", raising=False)
    monkeypatch.delenv("AQ_TRACING_DISABLED", raising=False)
    own, made = Wire(), []

    def make(**kwargs: Any) -> Wire:
        made.append(Wire())
        return made[-1]

    provider = TracerProvider(shutdown_on_exit=False, span_limits=getattr(request, "param", SpanLimits()))
    provider.add_span_processor(SimpleSpanProcessor(own))
    monkeypatch.setattr(tracing, "OTLPSpanExporter", make)
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    monkeypatch.setattr(tracing.atexit, "register", lambda fn: None)
    tracing.reset_tracing()

    class World:
        customer = own
        exporters = made
        other_library = provider.get_tracer("fastmcp", "3.4.6")

        def init(self, **kwargs: Any) -> None:
            humax_sdk.init("p", kwargs.pop("api_key", "humax_live_k"), "https://humax.example.com", **kwargs)

        def sent(self) -> dict[str, trace_pb2.Span]:
            assert humax_sdk.flush() is True
            return {name: span for wire in made for name, span in wire.spans().items()}

    yield World()
    tracing.reset_tracing()
    humax_sdk.set_config(None)


def by_span() -> None:
    with humax_sdk.span("work", customer=EMAIL):
        raise NotFound(f"no user {EMAIL}")


@humax_sdk.trace(name="work", customer=EMAIL)
def by_trace() -> None:
    raise NotFound(f"no user {EMAIL}")


@humax_sdk.trace(name="work", customer=EMAIL)
async def by_async_trace() -> None:
    raise NotFound(f"no user {EMAIL}")


def by_other_library() -> None:
    with otel_trace.get_tracer("fastmcp").start_as_current_span("work", attributes={"customer": EMAIL}):
        raise NotFound(f"no user {EMAIL}")


EVERY_KIND = pytest.mark.parametrize("fail", [by_span, by_trace, lambda: asyncio.run(by_async_trace()),
                                              by_other_library], ids=["span", "trace", "async trace", "other library"])


def attributes(holder: Any) -> dict[str, Any]:
    return {a.key: getattr(a.value, a.value.WhichOneof("value")) for a in holder.attributes}


def failed_span(world: Any, fail: Any) -> tuple[trace_pb2.Span, dict[str, Any]]:
    with pytest.raises(NotFound, match=EMAIL) as caught:
        fail()
    assert caught.value.args == (f"no user {EMAIL}",)
    span = world.sent()["work"]
    assert span.end_time_unix_nano > 0 and span.status.code == ERROR
    # Attributes are the caller's.
    assert attributes(span)["customer"] == EMAIL
    (event,) = span.events
    assert event.name == "exception" and attributes(event)["exception.type"].endswith("NotFound")
    # A customer's own exporter on the same provider keeps the original.
    original = world.customer.spans()["work"]
    assert original.status.message == f"NotFound: no user {EMAIL}"
    assert EMAIL in attributes(original.events[0])["exception.message"]
    return span, attributes(event)


@EVERY_KIND
def test_without_redact_the_bytes_are_those_of_today(world, fail):
    world.init()
    span, event = failed_span(world, fail)
    assert world.exporters[0].sent == world.customer.sent
    assert span.status.message == f"NotFound: no user {EMAIL}"


@EVERY_KIND
def test_redact_returns_text(world, fail):
    world.init(redact=mask)
    span, event = failed_span(world, fail)
    assert span.status.message == "NotFound: no user [email]"
    assert event["exception.message"] == "no user [email]"
    assert "Traceback" in event["exception.stacktrace"] and "no user [email]" in event["exception.stacktrace"]
    assert EMAIL not in event["exception.stacktrace"]
    assert "aq.redaction.failed" not in attributes(span)
    assert world.exporters[0].threads.isdisjoint({threading.get_ident()})


@EVERY_KIND
def test_redact_returns_none(world, fail):
    world.init(redact=drop)
    span, event = failed_span(world, fail)
    assert span.status.message == "NotFound"
    assert not {"exception.message", "exception.stacktrace"} & set(event)
    assert "aq.redaction.failed" not in attributes(span)


@EVERY_KIND
@pytest.mark.parametrize("redact", [broken, lambda text: text.encode()], ids=["raises", "not text"])
def test_redact_fails(world, fail, redact, caplog):
    world.init(redact=redact)
    span, event = failed_span(world, fail)
    assert span.status.message == "NotFound"
    assert not {"exception.message", "exception.stacktrace"} & set(event)
    assert attributes(span)["aq.redaction.failed"] is True
    assert "aq.redaction.failed" not in attributes(world.customer.spans()["work"])
    assert EMAIL not in caplog.text


def test_redact_that_fails_on_one_text_sends_none_of_them(world):
    def picky(text: str) -> str:
        if "Traceback" in text:
            raise ValueError("too long")
        return text

    world.init(redact=picky)
    span, event = failed_span(world, by_span)
    assert span.status.message == "NotFound" and "exception.message" not in event
    assert attributes(span)["aq.redaction.failed"] is True


def test_a_block_that_ends_normally_and_its_spans_stay_as_they_are(world):
    seen: list[str] = []
    world.init(redact=lambda text: seen.append(text) or "changed")
    with humax_sdk.span("fine", note=EMAIL) as span:
        span.add_event("progress", {"note": EMAIL})
    with world.other_library.start_as_current_span("unset") as span:
        span.add_event("progress", {"note": EMAIL})
    world.sent()
    assert seen == [] and sorted(world.exporters[0].sent) == sorted(world.customer.sent)


def test_a_parent_of_a_failed_span_is_still_marked_as_failed(world):
    world.init(redact=mask)
    with humax_sdk.span("parent"):
        with pytest.raises(NotFound):
            by_span()
    assert world.sent()["parent"].status.code == trace_pb2.Status.STATUS_CODE_UNSET


@pytest.mark.parametrize("world", [SpanLimits(max_event_attributes=5, max_events=2)], indirect=True)
def test_every_error_text_of_a_span_is_covered_and_the_rest_is_kept(world):
    """A handled error, a text without an exception, and what OpenTelemetry had already dropped."""
    from opentelemetry.trace import Link, Status, StatusCode

    world.init(redact=mask)
    with world.other_library.start_as_current_span("linked") as first:
        link = Link(first.get_span_context(), {"why": "retry"})
    with world.other_library.start_as_current_span("handled", links=[link],
                                                   kind=otel_trace.SpanKind.SERVER) as span:
        span.add_event("dropped by the limit")
        span.record_exception(NotFound(f"first {EMAIL}"), attributes={"attempt": 1, "note": EMAIL})
        span.add_event("later", {"note": EMAIL})
    with world.other_library.start_as_current_span("text only") as span:
        span.set_status(Status(StatusCode.ERROR, f"refused {EMAIL}"))
    sent, original = world.sent(), world.customer.spans()
    assert attributes(sent["handled"].events[1]) == {"note": EMAIL}
    assert EMAIL not in str([v for k, v in attributes(sent["handled"].events[0]).items() if k.startswith("exception.")])
    assert sent["text only"].status.message == "refused [email]"
    # Apart from the error texts, the span on the wire is the original, counts of dropped parts included.
    assert original["handled"].dropped_events_count == 1 and original["handled"].events[0].dropped_attributes_count > 0
    copy, whole = sent["handled"], original["handled"]
    assert copy.events[0].dropped_attributes_count == whole.events[0].dropped_attributes_count
    assert copy.events[0].time_unix_nano == whole.events[0].time_unix_nano
    copy.ClearField("events"), whole.ClearField("events")
    assert copy == whole


def test_a_text_without_an_exception_that_redact_leaves_out(world):
    from opentelemetry.trace import Status, StatusCode

    world.init(redact=drop)
    with world.other_library.start_as_current_span("text only") as span:
        span.set_status(Status(StatusCode.ERROR, f"refused {EMAIL}"))
    status = world.sent()["text only"].status
    assert status.code == ERROR and status.message == ""


def test_the_last_init_decides_and_a_failed_one_changes_nothing(world, monkeypatch):
    world.init(redact=mask)
    world.init(redact=drop)
    assert failed_span(world, by_span)[0].status.message == "NotFound"
    # The MCP server and other callers of setup() do not turn it off.
    tracing.setup(humax_sdk.Config("p", "humax_live_k", "https://humax.example.com", "https://humax.example.com"))
    assert failed_span(world, by_span)[0].status.message == "NotFound"
    with monkeypatch.context() as patch:
        patch.setattr(tracing, "BatchSpanProcessor", lambda exporter: (_ for _ in ()).throw(RuntimeError("no thread")))
        with pytest.raises(RuntimeError):
            world.init(api_key="humax_live_2")
    assert failed_span(world, by_span)[0].status.message == "NotFound"
    # Spans that wait while init() changes the key and drops redact were made under the old promise.
    with pytest.raises(NotFound):
        by_span()
    world.init(api_key="humax_live_2", redact=None)
    assert world.exporters[0].spans()["work"].status.message == "NotFound"
    assert failed_span(world, by_span)[0].status.message == f"NotFound: no user {EMAIL}"


def test_an_init_that_does_not_name_redact_keeps_it(world):
    """A second module of the same service may call init() too."""
    world.init(redact=mask)
    world.init()
    assert failed_span(world, by_span)[0].status.message == "NotFound: no user [email]"
    world.init(api_key="humax_live_2")
    assert failed_span(world, by_span)[0].status.message == "NotFound: no user [email]"


def test_redact_must_be_a_function(world):
    with pytest.raises(humax_sdk.HumaxError, match="redact"):
        world.init(redact="[email]")
    with pytest.raises(TypeError):
        humax_sdk.init("p", "humax_live_k", "https://humax.example.com", None, True, mask)
    assert world.exporters == []


def test_a_text_that_was_masked_before_passes_again_unharmed(world):
    world.init(redact=mask)
    with pytest.raises(NotFound):
        with humax_sdk.span("work"):
            raise NotFound(mask(f"no user {EMAIL}"))
    assert world.sent()["work"].status.message == "NotFound: no user [email]"
