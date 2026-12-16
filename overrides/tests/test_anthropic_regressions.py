"""Regression tests for Anthropic adapter safety and core resolve gating."""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

import humax_overrides.anthropic as ant
from humax_overrides import ENV_FLAG, CallReceipts, OverrideError, Routing, resolve

ON = {ENV_FLAG: "true"}
OFF: dict[str, str] = {}
HAIKU = "claude-haiku-4-5"
SONNET = "claude-sonnet-4-6"
OPUS = "claude-opus-4-7"
FP_A = "a" * 64
FP_B = "b" * 64


def _make_tracer_provider():
    otel_sdk = pytest.importorskip("opentelemetry.sdk.trace")
    export = pytest.importorskip("opentelemetry.sdk.trace.export")
    mem = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    exporter = mem.InMemorySpanExporter()
    tp = otel_sdk.TracerProvider()
    tp.add_span_processor(export.SimpleSpanProcessor(exporter))
    return tp, exporter


@contextmanager
def _fake_anthropic_server(*, fail_message: str | None = None):
    received: list[tuple[str, dict[str, Any]]] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8"))
            with lock:
                received.append((self.path, body))
            if fail_message is not None:
                payload = json.dumps({
                    "type": "error",
                    "error": {"type": "api_error", "message": fail_message},
                }).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path.endswith("/messages/batches"):
                resp = {
                    "id": "msgbatch_test_1",
                    "type": "message_batch",
                    "processing_status": "in_progress",
                    "request_counts": {"processing": len(body.get("requests", [])), "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0},
                    "ended_at": None,
                    "created_at": "2026-01-01T00:00:00Z",
                    "expires_at": "2026-01-02T00:00:00Z",
                    "archived_at": None,
                    "cancel_initiated_at": None,
                    "results_url": None,
                }
                data = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            model = body.get("model", SONNET)
            if body.get("stream") is True:
                events = [
                    ("message_start", {"type": "message_start", "message": {"id": "msg_s1", "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 7, "output_tokens": 0}}}),
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 3}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                chunks = "".join(f"event: {name}\ndata: {json.dumps(ev)}\n\n" for name, ev in events).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(chunks)))
                self.end_headers()
                self.wfile.write(chunks)
                return
            resp = {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 2},
            }
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# ── C1: AQ_NON_PRODUCTION checked before aq_overrides type ───────────────


@pytest.mark.parametrize("bad", ["not-an-object", "caller_context", 123, ["x"], True, False])
def test_resolve_ignores_non_mapping_aq_overrides_without_flag(bad: Any) -> None:
    res = resolve({"aq_overrides": bad}, system_prompt="p", model_id=SONNET, allowed_models=[HAIKU], env=OFF)
    assert res.overrides_ignored is True
    assert res.overrides_applied is False
    assert res.caller_context_status is None

    with pytest.raises(OverrideError, match="aq_overrides must be an object"):
        resolve({"aq_overrides": bad}, system_prompt="p", model_id=SONNET, allowed_models=[HAIKU], env=ON)


def test_real_anthropic_run_ignores_non_mapping_aq_overrides_in_prod() -> None:
    anthropic = pytest.importorskip("anthropic")
    with _fake_anthropic_server() as (base_url, received):
        client = ant.wrap(anthropic.Anthropic(api_key="test-key", base_url=base_url), env=OFF, allowed_models=[HAIKU])
        with ant.run({"aq_overrides": "not-an-object"}) as req:
            client.messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "hi"}])
        assert req.aq()["overrides_ignored"] == "AQ_NON_PRODUCTION is not set on this deployment"
        assert req.aq()["overrides_applied"] is False
        assert received[0][1]["model"] == SONNET


# ── A1: run() exception recording ────────────────────────────────────────


def test_run_records_only_exception_type_by_default_and_redacted_when_given() -> None:
    from opentelemetry.trace import StatusCode

    tp, exporter = _make_tracer_provider()
    secret = "TOKEN_VALUE_999"

    # Default (no redact): type only, no message or stacktrace, no secret anywhere.
    with pytest.raises(RuntimeError):
        with ant.run({"q": "hi"}, agent_name="agent", tracer_provider=tp):
            raise RuntimeError(f"boom {secret}")
    span = exporter.get_finished_spans()[-1]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "RuntimeError"
    assert len(span.events) == 1
    ev_attrs = dict(span.events[0].attributes or {})
    assert ev_attrs["exception.type"] == "RuntimeError"
    assert ev_attrs["exception.escaped"] == "True"
    assert "exception.message" not in ev_attrs
    assert "exception.stacktrace" not in ev_attrs
    assert secret not in json.dumps(ev_attrs)

    # With redact: redacted message and stacktrace recorded, no secret anywhere.
    exporter.clear()
    with pytest.raises(RuntimeError):
        with ant.run({"q": "hi"}, agent_name="agent", tracer_provider=tp, redact=lambda s: s.replace(secret, "[MASKED]")):
            raise RuntimeError(f"boom {secret}")
    span = exporter.get_finished_spans()[-1]
    assert span.status.description == "RuntimeError"
    ev_attrs = dict(span.events[0].attributes or {})
    assert "[MASKED]" in ev_attrs["exception.message"]
    assert "[MASKED]" in ev_attrs["exception.stacktrace"]
    assert secret not in json.dumps(ev_attrs)

    # With redact returning None: message and stacktrace omitted.
    exporter.clear()
    with pytest.raises(RuntimeError):
        with ant.run({"q": "hi"}, agent_name="agent", tracer_provider=tp, redact=lambda _: None):
            raise RuntimeError(f"boom {secret}")
    ev_attrs = dict(exporter.get_finished_spans()[-1].events[0].attributes or {})
    assert ev_attrs["exception.type"] == "RuntimeError"
    assert "exception.message" not in ev_attrs
    assert "exception.stacktrace" not in ev_attrs

    # With redact raising: original exception propagates, aq.redaction.failed=True, no secret.
    exporter.clear()
    def failing_redact(_: str) -> str:
        raise ValueError("redactor down")
    with pytest.raises(RuntimeError, match=secret):
        with ant.run({"q": "hi"}, agent_name="agent", tracer_provider=tp, redact=failing_redact):
            raise RuntimeError(f"boom {secret}")
    span = exporter.get_finished_spans()[-1]
    assert span.attributes["aq.redaction.failed"] is True
    ev_attrs = dict(span.events[0].attributes or {})
    assert "exception.message" not in ev_attrs
    assert "exception.stacktrace" not in ev_attrs


def test_real_anthropic_run_does_not_leak_api_error_text() -> None:
    anthropic = pytest.importorskip("anthropic")
    tp, exporter = _make_tracer_provider()
    secret = "API_SECRET_777"
    with _fake_anthropic_server(fail_message=f"bad payload {secret}") as (base_url, _):
        client = ant.wrap(
            anthropic.Anthropic(api_key="test-key", base_url=base_url, max_retries=0),
            redact=lambda s: s.replace(secret, "[MASKED]"),
            tracer_provider=tp,
        )
        with pytest.raises(anthropic.InternalServerError):
            with ant.run({"q": "hi"}, agent_name="agent", tracer_provider=tp):
                client.messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "hi"}])
    spans = exporter.get_finished_spans()
    agent_span = next(s for s in spans if s.attributes.get("gen_ai.operation.name") == "invoke_agent")
    assert agent_span.status.description == "InternalServerError"
    ev_attrs = dict(agent_span.events[0].attributes or {})
    assert "exception.message" not in ev_attrs
    assert "exception.stacktrace" not in ev_attrs
    assert secret not in json.dumps(ev_attrs)


# ── A2: routed with_options/copy keeps redact and tracer_provider ────────


def test_routed_with_options_preserves_redact_and_tracer_provider_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry import trace

    tp_priv, exp_priv = _make_tracer_provider()
    tp_glob, exp_glob = _make_tracer_provider()
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: tp_glob)
    monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: tp_glob.get_tracer(*a, **kw))

    def fake_create(**kw: Any) -> Any:
        return SimpleNamespace(id="m1", model=kw["model"], content=[SimpleNamespace(type="text", text="ok")], stop_reason="end_turn", usage=SimpleNamespace(input_tokens=3, output_tokens=1))

    class ReadOnlyClient:
        @property
        def messages(self) -> Any:
            return SimpleNamespace(create=fake_create)
        def with_options(self, **kw: Any) -> ReadOnlyClient:
            return ReadOnlyClient()
        def copy(self, **kw: Any) -> ReadOnlyClient:
            return ReadOnlyClient()

    class WritableCustomWrapper:
        def __init__(self) -> None:
            self.messages = SimpleNamespace(create=fake_create)
        def with_options(self, **kw: Any) -> Any:
            return SimpleNamespace(messages=SimpleNamespace(create=fake_create))

    def redact(s: str) -> str:
        return s.replace("SENSITIVE", "[MASKED]")
    routing_sd = Routing(HAIKU, SONNET, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
    res_sd = resolve({}, system_prompt="p", model_id=SONNET, allowed_models=[HAIKU, SONNET], env=OFF, routing=routing_sd, routing_modes=["strong_first_stepdown"])

    for raw_cls in (ReadOnlyClient, WritableCustomWrapper):
        exp_priv.clear()
        exp_glob.clear()
        wrapped = ant.wrap(raw_cls(), redact=redact, agent_name="priv", tracer_provider=tp_priv)
        proxy = ant.stepdown_client(res_sd, CallReceipts(), client=wrapped)
        proxy.messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "SENSITIVE_1"}])
        proxy.with_options(timeout=5).messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "SENSITIVE_2"}])
        if hasattr(proxy, "copy"):
            proxy.copy(timeout=5).messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "SENSITIVE_3"}])
        assert len(exp_glob.get_finished_spans()) == 0
        priv_spans = exp_priv.get_finished_spans()
        assert len(priv_spans) >= 2
        for sp in priv_spans:
            assert sp.attributes["gen_ai.agent.name"] == "priv"
            assert "SENSITIVE" not in sp.attributes["gen_ai.input.messages"]
            assert "[MASKED]" in sp.attributes["gen_ai.input.messages"]

    # Also cheap_first with chained with_options
    exp_priv.clear()
    exp_glob.clear()
    routing_cf = Routing(HAIKU, SONNET, accept_kind="ok", threshold=0.5)
    res_cf = resolve({}, system_prompt="p", model_id=SONNET, allowed_models=[HAIKU, SONNET], env=OFF, routing=routing_cf, accept_checks=["ok"])
    wrapped_ro = ant.wrap(ReadOnlyClient(), redact=redact, agent_name="priv", tracer_provider=tp_priv)
    ant.cheap_first(
        res_cf,
        CallReceipts(),
        lambda c, _: c.with_options(timeout=5).with_options(max_retries=1).messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "SENSITIVE_CF"}]),
        "q",
        {"ok": lambda _: 1.0},
        client=wrapped_ro,
    )
    assert len(exp_glob.get_finished_spans()) == 0
    assert len(exp_priv.get_finished_spans()) == 1
    assert "SENSITIVE" not in exp_priv.get_finished_spans()[0].attributes["gen_ai.input.messages"]


def test_real_anthropic_routed_readonly_wrapper_with_options_preserves_redact(monkeypatch: pytest.MonkeyPatch) -> None:
    anthropic = pytest.importorskip("anthropic")
    from opentelemetry import trace

    tp_priv, exp_priv = _make_tracer_provider()
    tp_glob, exp_glob = _make_tracer_provider()
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: tp_glob)
    monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: tp_glob.get_tracer(*a, **kw))

    with _fake_anthropic_server() as (base_url, _):
        class ReadOnlySDKWrapper:
            def __init__(self, inner: Any) -> None:
                self._sdk = inner
            @property
            def messages(self) -> Any:
                return self._sdk.messages
            def with_options(self, **kw: Any) -> Any:
                return self._sdk.with_options(**kw)

        inner = anthropic.Anthropic(api_key="test-key", base_url=base_url)
        wrapped = ant.wrap(ReadOnlySDKWrapper(inner), redact=lambda s: s.replace("PRIVATE_VAL", "[MASKED]"), agent_name="priv", tracer_provider=tp_priv)
        routing_sd = Routing(HAIKU, SONNET, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
        res_sd = resolve({}, system_prompt="p", model_id=SONNET, allowed_models=[HAIKU, SONNET], env=OFF, routing=routing_sd, routing_modes=["strong_first_stepdown"])
        proxy = ant.stepdown_client(res_sd, CallReceipts(), client=wrapped)
        proxy.with_options(timeout=5).messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "PRIVATE_VAL"}])
        # Anthropic SDK 2.x may emit its own metadata-only `anthropic.messages.create` span to the global provider;
        # confirm our wrapper emitted zero `chat` spans globally and no private text reached the global provider.
        global_spans = exp_glob.get_finished_spans()
        assert [s for s in global_spans if s.name.startswith("chat")] == []
        assert all("PRIVATE_VAL" not in json.dumps(dict(s.attributes or {})) for s in global_spans)
        assert len(exp_priv.get_finished_spans()) == 1
        assert "PRIVATE_VAL" not in exp_priv.get_finished_spans()[0].attributes["gen_ai.input.messages"]
        inner.close()


# ── A3: NOT_GIVEN / omit and generator system / messages ─────────────────


def test_anthropic_not_given_and_generators_stub() -> None:
    tp, exporter = _make_tracer_provider()

    class NotGiven:
        def __bool__(self) -> bool:
            return False
    ng = NotGiven()

    assert ant._system_text(ng) == ""
    assert ant._parts(ng, lambda s: s) == []
    attrs = ant._content(ant._config(), system=ng, messages=[{"role": "user", "content": "hello"}])
    assert "aq.redaction.failed" not in attrs
    assert "gen_ai.input.messages" in attrs
    assert "gen_ai.system_instructions" not in attrs
    # Empty string still preserved
    assert ant._parts("", lambda s: s) == [{"type": "text", "content": ""}]

    with ant.model_call({"model": SONNET, "messages": ({"role": "user", "content": t} for t in ("a", "b")), "system": ng}, tracer_provider=tp) as mc:
        assert mc.payload["system"] is ng
        assert mc.payload["messages"] == [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    assert "aq.redaction.failed" not in exporter.get_finished_spans()[-1].attributes

    # _not_recorded handles tool_result with content=NOT_GIVEN without blocking replay or hiding later blocks.
    assert ant._not_recorded({"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": ng}]}]}) == {}
    assert ant._not_recorded({"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": ng}, {"type": "image"}]}]}) == {"image": 1}


def test_real_anthropic_not_given_omit_and_generators() -> None:
    anthropic = pytest.importorskip("anthropic")
    tp, exporter = _make_tracer_provider()
    expected_sys = [{"type": "text", "text": "keep", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": " more"}]
    expected_msgs = [{"role": "user", "content": "first"}, {"role": "user", "content": "second"}]

    with _fake_anthropic_server() as (base_url, received):
        plain = anthropic.Anthropic(api_key="test-key", base_url=base_url)
        wrapped = ant.wrap(anthropic.Anthropic(api_key="test-key", base_url=base_url), allowed_models=[HAIKU], env=ON, tracer_provider=tp)
        try:
            for sentinel in (anthropic.NOT_GIVEN, anthropic.omit):
                received.clear()
                exporter.clear()
                plain.messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "hi"}], system=sentinel)
                wrapped.messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "hi"}], system=sentinel)
                assert received[0][1] == received[1][1]
                assert "system" not in received[1][1]
                span = exporter.get_finished_spans()[-1]
                assert "aq.redaction.failed" not in span.attributes
                assert "gen_ai.input.messages" in span.attributes

                # With model override, system stays omitted.
                received.clear()
                with ant.run({"aq_overrides": {"model_id": HAIKU}}, tracer_provider=tp):
                    wrapped.messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "hi"}], system=sentinel)
                assert received[0][1]["model"] == HAIKU
                assert "system" not in received[0][1]

            # Generators without override and with model_id override
            for payload, want_model in (({}, SONNET), ({"aq_overrides": {"model_id": HAIKU}}, HAIKU)):
                received.clear()
                exporter.clear()
                with ant.run(payload, tracer_provider=tp):
                    wrapped.messages.create(
                        model=SONNET,
                        max_tokens=10,
                        system=(dict(b) for b in expected_sys),
                        messages=(dict(m) for m in expected_msgs),
                    )
                assert received[0][1]["model"] == want_model
                assert received[0][1]["system"] == expected_sys
                assert received[0][1]["messages"] == expected_msgs
                chat = next(s for s in exporter.get_finished_spans() if s.attributes.get("gen_ai.operation.name") == "chat")
                assert "keep" in chat.attributes["gen_ai.system_instructions"]
                assert "first" in chat.attributes["gen_ai.input.messages"]
                assert "second" in chat.attributes["gen_ai.input.messages"]

            # Generator system with system_prompt override keeps cache_control on last block
            received.clear()
            sys_with_tail_cache = [{"type": "text", "text": "old", "cache_control": {"type": "ephemeral"}}]
            with ant.run({"aq_overrides": {"system_prompt": "new prompt"}}, tracer_provider=tp):
                wrapped.messages.create(
                    model=SONNET,
                    max_tokens=10,
                    system=(dict(b) for b in sys_with_tail_cache),
                    messages=[{"role": "user", "content": "hi"}],
                )
            assert received[0][1]["system"] == [{"type": "text", "text": "new prompt", "cache_control": {"type": "ephemeral"}}]

            # Batches with generators and omit, both without and with override
            for payload, want_model in (({}, SONNET), ({"aq_overrides": {"model_id": HAIKU}}, HAIKU)):
                received.clear()
                exporter.clear()
                with ant.run(payload, tracer_provider=tp):
                    wrapped.messages.batches.create(requests=[
                        {
                            "custom_id": "req-gen",
                            "params": {
                                "model": SONNET,
                                "max_tokens": 10,
                                "system": (dict(b) for b in expected_sys),
                                "messages": (dict(m) for m in expected_msgs),
                            },
                        },
                        {
                            "custom_id": "req-omit",
                            "params": {
                                "model": SONNET,
                                "max_tokens": 10,
                                "system": anthropic.omit,
                                "messages": [{"role": "user", "content": "hi"}],
                            },
                        },
                    ])
                reqs = received[0][1]["requests"]
                assert reqs[0]["params"]["model"] == want_model
                assert reqs[0]["params"]["system"] == expected_sys
                assert reqs[0]["params"]["messages"] == expected_msgs
                assert "system" not in reqs[1]["params"]
                req_spans = [s for s in exporter.get_finished_spans() if s.attributes.get("aq.batch.custom_id") == "req-gen" or "keep" in str(s.attributes.get("gen_ai.system_instructions", ""))]
                assert len(req_spans) >= 1
                assert "first" in req_spans[0].attributes["gen_ai.input.messages"]
        finally:
            plain.close()
            wrapped.close()


# ── A4: wrap() freezes allowed_models and fingerprint across clones ──────


def test_real_anthropic_wrap_with_options_uses_frozen_allowed_models_and_fingerprint() -> None:
    anthropic = pytest.importorskip("anthropic")
    tp, exporter = _make_tracer_provider()
    with _fake_anthropic_server() as (base_url, received):
        allowed_list = [HAIKU]
        fp = {"version": 1, "model": FP_A}
        client = ant.wrap(anthropic.Anthropic(api_key="test-key", base_url=base_url), allowed_models=allowed_list, fingerprint=fp, env=ON, tracer_provider=tp)
        try:
            allowed_list.append(OPUS)
            fp["model"] = FP_B
            clone = client.with_options(timeout=5)
            with ant.run({"aq_overrides": {"model_id": OPUS}}, tracer_provider=tp):
                with pytest.raises(OverrideError):
                    clone.messages.create(model=HAIKU, max_tokens=10, messages=[{"role": "user", "content": "hi"}])
            fp["bad"] = "invalid"
            clone2 = client.copy(timeout=5)
            exporter.clear()
            clone2.messages.create(model=HAIKU, max_tokens=10, messages=[{"role": "user", "content": "hi"}])
            chat = exporter.get_finished_spans()[-1]
            assert chat.attributes["aq.fingerprint.model"] == FP_A

            # Generator allowed_models stays populated on clone
            gen_client = ant.wrap(anthropic.Anthropic(api_key="test-key", base_url=base_url), allowed_models=(m for m in [HAIKU]), env=ON, tracer_provider=tp)
            try:
                received.clear()
                with ant.run({"aq_overrides": {"model_id": HAIKU}}, tracer_provider=tp):
                    gen_client.with_options(timeout=5).messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "hi"}])
                assert received[0][1]["model"] == HAIKU
            finally:
                gen_client.close()
        finally:
            client.close()


# ── A5: _Call.finish() writes to starting Run ────────────────────────────


def test_real_anthropic_stream_records_to_starting_run() -> None:
    anthropic = pytest.importorskip("anthropic")
    tp, _ = _make_tracer_provider()
    with _fake_anthropic_server() as (base_url, _):
        client = ant.wrap(anthropic.Anthropic(api_key="test-key", base_url=base_url), allowed_models=[HAIKU], env=ON, tracer_provider=tp)
        try:
            with ant.run({"aq_overrides": {"model_id": HAIKU}}, run_id="run-A", tracer_provider=tp) as req_a:
                stream_a = client.messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "hi"}], stream=True)
            with ant.run({}, run_id="run-B", tracer_provider=tp) as req_b:
                list(stream_a)
            aq_a = req_a.aq()
            aq_b = req_b.aq()
            assert aq_a["overrides_applied"] is True
            assert aq_a["model_id"] == HAIKU
            assert len(aq_a["calls"]) == 1
            assert aq_a["calls"][0]["tokens_in"] == 7
            assert aq_a["calls"][0]["tokens_out"] == 3
            assert aq_b["overrides_applied"] is False
            assert aq_b["calls"] == []

            # Consumed after run exits with no active run
            with ant.run({"aq_overrides": {"model_id": HAIKU}}, run_id="run-C", tracer_provider=tp) as req_c:
                stream_c = client.messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "hi"}], stream=True)
            list(stream_c)
            assert len(req_c.aq()["calls"]) == 1

            # Started outside any run and consumed inside run-D does not leak into run-D
            stream_d = client.messages.create(model=SONNET, max_tokens=10, messages=[{"role": "user", "content": "hi"}], stream=True)
            with ant.run({}, run_id="run-D", tracer_provider=tp) as req_d:
                list(stream_d)
            assert req_d.aq()["calls"] == []
            assert req_d.aq()["overrides_applied"] is False
        finally:
            client.close()
