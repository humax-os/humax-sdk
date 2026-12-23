"""``flush`` stops at its timeout and says whether the spans arrived (#3995).

The sends go to a real HTTP server on localhost that answers when the test lets it.
"""
from __future__ import annotations

import gzip
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider

import humax_sdk
from humax_sdk import tracing

ROOT = Path(__file__).resolve().parents[1]


class SlowServer:
    """Takes spans on localhost. Each request waits for ``answer`` before the server replies with ``status``.
    With ``answer_after``, the server sets ``answer`` itself as soon as a span of each of these names is there."""

    def __init__(self) -> None:
        self.answer, self.reached, self.status = threading.Event(), threading.Event(), 200
        self.names: list[str] = []
        self.arrived: set[str] = set()  # Also the spans of requests that still wait.
        self.answer_after: set[str] = set()
        self.answer.set()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                body = gzip.decompress(body) if self.headers.get("content-encoding") == "gzip" else body
                request = ExportTraceServiceRequest()
                request.ParseFromString(body)
                names = [s.name for r in request.resource_spans for g in r.scope_spans for s in g.spans]
                outer.arrived.update(names)
                outer.reached.set()
                if outer.answer_after and outer.answer_after <= outer.arrived:
                    outer.answer.set()
                outer.answer.wait(30)
                if outer.status == 200:
                    outer.names += names
                try:
                    self.send_response(outer.status)
                    self.send_header("content-length", "0")
                    self.end_headers()
                except OSError:  # The sender gave up.
                    pass

            def log_message(self, *args: Any) -> None:
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()

    def close(self) -> None:
        self.answer.set()
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[SlowServer]:
    monkeypatch.delenv("HUMAX_TRACING_DISABLED", raising=False)
    monkeypatch.delenv("AQ_TRACING_DISABLED", raising=False)
    running = SlowServer()
    yield running
    running.close()


@pytest.fixture
def start(server: SlowServer, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], TracerProvider]]:
    """Call it to point the SDK at the server, on a provider of this test's own."""
    provider = TracerProvider(shutdown_on_exit=False)
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    monkeypatch.setattr(tracing.atexit, "register", lambda fn: None)
    tracing.reset_tracing()

    def run() -> TracerProvider:
        humax_sdk.init("p", "humax_live_k", server.url)
        return provider

    yield run
    server.answer.set()
    tracing.reset_tracing()
    humax_sdk.set_config(None)


def timed(timeout_ms: int | None = None) -> tuple[bool, float]:
    begin = time.monotonic()
    sent = humax_sdk.flush() if timeout_ms is None else humax_sdk.flush(timeout_ms)
    return sent, time.monotonic() - begin


def one_span(name: str = "work") -> None:
    with humax_sdk.span(name):
        pass


def test_all_spans_sent_in_time_reads_true(server, start):
    start()
    one_span()
    assert humax_sdk.flush() is True
    assert server.names == ["work"]
    # Nothing is waiting now.
    assert humax_sdk.flush(1_000) is True


def test_a_slow_server_reads_false_at_the_timeout_and_the_send_goes_on(server, start):
    start()
    server.answer.clear()
    one_span()
    sent, took = timed(200)
    assert sent is False and 0.15 < took < 1.0
    assert server.names == []
    server.answer.set()
    assert humax_sdk.flush(5_000) is True
    assert server.names == ["work"]


def test_a_processor_that_ignores_its_timeout_does_not_hold_the_caller(start):
    """OpenTelemetry's batch processor ignores the timeout since it was rewritten. This one does so on any version."""
    let_go = threading.Event()

    class Deaf(SpanProcessor):
        def force_flush(self, timeout_millis: int = 30_000) -> bool:
            return let_go.wait(5)

    start().add_span_processor(Deaf())
    sent, took = timed(200)
    let_go.set()
    assert sent is False and took < 1.0


@pytest.mark.parametrize("status", [401, 400])
def test_spans_the_server_refused_read_false(server, start, status):
    start()
    server.status = status
    one_span()
    assert humax_sdk.flush() is False
    # The refused spans are gone. The next flush speaks for its own spans only.
    server.status = 200
    one_span("next")
    assert humax_sdk.flush() is True
    assert server.names == ["next"]


def test_an_exporter_or_processor_that_raises_reads_false(start, monkeypatch):
    class Broken(tracing.OTLPSpanExporter):
        def export(self, spans: Any) -> Any:
            raise RuntimeError("exporter broke")

    monkeypatch.setattr(tracing, "OTLPSpanExporter", Broken)
    provider = start()
    one_span()
    assert humax_sdk.flush() is False
    assert humax_sdk.flush() is True

    class Raising(SpanProcessor):
        def force_flush(self, timeout_millis: int = 30_000) -> bool:
            raise RuntimeError("processor broke")

    provider.add_span_processor(Raising())
    assert humax_sdk.flush() is False


def test_no_provider_or_tracing_disabled_reads_true_at_once(server, start, monkeypatch):
    sent, took = timed()
    assert sent is True and took < 0.1
    start()
    server.answer.clear()
    one_span()
    monkeypatch.setenv("HUMAX_TRACING_DISABLED", "1")
    sent, took = timed()
    assert sent is True and took < 0.1


def test_a_batch_the_background_thread_is_sending_counts(server, start, monkeypatch):
    """The span is no longer in the queue, but it has not arrived either."""
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "20")
    start()
    server.answer.clear()
    one_span()
    assert server.reached.wait(5)
    assert humax_sdk.flush(200) is False
    server.status = 401
    threading.Timer(0.2, server.answer.set).start()
    assert humax_sdk.flush(5_000) is False


def test_calls_at_the_same_time_each_keep_their_own_timeout(server, start):
    start()
    server.answer.clear()
    one_span()
    results: dict[int, tuple[bool, float]] = {}
    callers = [threading.Thread(target=lambda ms=ms: results.__setitem__(ms, timed(ms))) for ms in (100, 400, 10_000)]
    for caller in callers:
        caller.start()
    callers[0].join()
    callers[1].join()
    assert results[100][0] is False and 0.05 < results[100][1] < 0.35
    assert results[400][0] is False and 0.35 < results[400][1] < 1.0
    server.answer.set()
    callers[2].join()
    assert results[10_000][0] is True and results[10_000][1] < 5


def test_flushes_against_a_dead_server_do_not_pile_up_threads(server, start):
    start()
    server.answer.clear()
    before = threading.active_count()
    for i in range(20):
        one_span(f"request {i}")
        assert humax_sdk.flush(10) is False
    # One thread flushes, and the server uses one for the open request.
    assert threading.active_count() <= before + 2
    server.answer.set()
    assert humax_sdk.flush() is True
    assert sorted(server.names) == sorted(f"request {i}" for i in range(20))


def test_no_new_thread_can_start(server, start, monkeypatch):
    start()
    one_span()

    def refuse(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", refuse)
        sent, took = timed(200)
    assert sent is False and took < 0.5
    assert humax_sdk.flush() is True
    assert server.names == ["work"]


def test_a_very_long_timeout_is_accepted(server, start):
    start()
    one_span()
    assert humax_sdk.flush(10**15) is True


def run_script(server: SlowServer, body: str) -> tuple[str, float]:
    script = f"import humax_sdk\nhumax_sdk.init('p', 'humax_live_k', {server.url!r})\n{body}"
    env = {k: v for k, v in os.environ.items() if not k.endswith("_TRACING_DISABLED")}
    begin = time.monotonic()
    done = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60,
                          env={**env, "no_proxy": "*"})
    assert done.returncode == 0 and "Traceback" not in done.stderr, done.stderr
    return done.stdout, time.monotonic() - begin


def test_a_short_script_delivers_its_spans_at_exit(server):
    run_script(server, "with humax_sdk.span('short script'): pass")
    assert server.names == ["short script"]


def test_a_script_that_cannot_start_a_thread_at_exit_still_delivers(server):
    run_script(server, """
import atexit, threading
def refuse(self): raise RuntimeError("can't create new thread at interpreter shutdown")
def no_threads(): threading.Thread.start = refuse
with humax_sdk.span('short script'): pass
atexit.register(no_threads)
""")
    assert server.names == ["short script"]


def test_flush_at_exit_waits_no_longer_than_its_timeout(server):
    server.answer.clear()
    out, _ = run_script(server, """
import atexit, os, time
def at_exit():
    begin = time.monotonic()
    print(humax_sdk.flush(200), time.monotonic() - begin < 1.0, flush=True)
    os._exit(0)
with humax_sdk.span('short script'): pass
atexit.register(at_exit)
""")
    assert out.split() == ["False", "True"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_can_flush_while_the_parent_is_flushing(server):
    # No request gets an answer until the child's span is there too, so the parent's flush is open during the fork.
    # The parent flushes on a second thread, because old OpenTelemetry versions end a flush at its timeout.
    server.answer.clear()
    server.answer_after = {"parent", "child"}
    out, _ = run_script(server, """
import os, threading, time
from humax_sdk import tracing
with humax_sdk.span('parent'): pass
sent = []
waiting = threading.Thread(target=lambda: sent.append(humax_sdk.flush(30_000)))
waiting.start()
while tracing._flush_thread is None: time.sleep(0.01)
print('parent', humax_sdk.flush(200), flush=True)
pid = os.fork()
if pid == 0:
    with humax_sdk.span('child'): pass
    print('child', humax_sdk.flush(8_000), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
waiting.join()
print('parent', *sent, flush=True)
""")
    assert out.splitlines() == ["parent False", "child True", "parent True"]
    assert sorted(server.names) == ["child", "parent"]


@pytest.mark.skipif(sys.platform == "win32", reason="needs setitimer")
def test_a_signal_handler_can_flush_while_a_flush_is_waiting(server):
    """Cloud Run sends SIGTERM, and our guide says to flush there."""
    server.answer.clear()
    out, _ = run_script(server, """
import os, signal, time
def on_signal(*_): print('handler', humax_sdk.flush(200), flush=True)
signal.signal(signal.SIGALRM, on_signal)
with humax_sdk.span('work'): pass
signal.setitimer(signal.ITIMER_REAL, 0.1)
begin = time.monotonic()
print('main', humax_sdk.flush(600), time.monotonic() - begin < 1.5, flush=True)
os._exit(0)
""")
    assert out.splitlines() == ["handler False", "main False True"]
