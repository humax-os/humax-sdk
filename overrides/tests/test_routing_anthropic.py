"""Cheap-first and strong-first step-down routing (contract versions 7 and 8) for Anthropic SDK clients.

Uses lightweight sync/async fake Anthropic clients and OpenTelemetry InMemorySpanExporter so every test runs with zero
optional runtime dependencies installed.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from humax_overrides import ENV_FLAG, CallReceipts, Node, OverrideError, Resolved, Routing, resolve, respond
import humax_overrides.anthropic as ant

ON = {ENV_FLAG: "true"}
SONNET = "claude-sonnet-4-6"
HAIKU = "claude-haiku-4-5"
OPUS = "claude-opus-4-6"
ALLOWED = [SONNET, HAIKU, OPUS]
CHECKS = ["confidence", "cites_station"]
BASE = {
    "system_prompt": "p",
    "model_id": SONNET,
    "allowed_models": ALLOWED,
    "max_tokens": 512,
    "provider": "anthropic",
    "accept_checks": CHECKS,
}
BOTH = {**BASE, "routing_modes": ["cheap_first", "strong_first_stepdown"]}
SETTING = {"cheap_model_id": HAIKU, "strong_model_id": SONNET, "accept": {"kind": "confidence", "threshold": 0.7}}
ANSWERS = {HAIKU: "Rain was 98.3 mm, I think.", SONNET: "Rain was 98.3 mm at GM000010147."}


def _msg(model: str, text: str = "ok", *, usage: object = "default", stop_reason: str = "end_turn",
         tool: tuple[str, dict] | None = None, msg_id: str = "msg_1"):
    if usage == "default":
        usage = SimpleNamespace(input_tokens=50, output_tokens=9)
    content = [{"type": "text", "text": text}]
    if tool is not None:
        content.append({"type": "tool_use", "id": "toolu_1", "name": tool[0], "input": tool[1]})
        stop_reason = "tool_use"
    return SimpleNamespace(id=msg_id, type="message", role="assistant", model=model,
                           stop_reason=stop_reason, content=content, usage=usage)


def _stream_events(model: str, text: str = "streamed", *, usage: object = "default",
                   tool: tuple[str, dict] | None = None, fail_after: int | None = None):
    if usage == "default":
        start_usage = {"input_tokens": 30, "output_tokens": 1}
        end_usage = {"output_tokens": 10}
    elif usage is None:
        start_usage = None
        end_usage = None
    else:
        start_usage = {k: v for k, v in usage.items() if k != "output_tokens"}
        end_usage = {"output_tokens": usage["output_tokens"]} if "output_tokens" in usage else {}
    events = [
        {"type": "message_start", "message": {"id": "msg_s", "model": model, "usage": start_usage or {}}},
        {"type": "content_block_start", "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
    ]
    if tool is not None:
        events.extend([
            {"type": "content_block_start", "content_block": {"type": "tool_use", "id": "toolu_1", "name": tool[0]}},
            {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": json.dumps(tool[1])}},
        ])
    events.append({
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use" if tool else "end_turn"},
        "usage": end_usage or {},
    })
    events.append({"type": "message_stop"})
    for idx, event in enumerate(events):
        if fail_after is not None and idx == fail_after:
            raise RuntimeError("stream interrupted")
        yield event


class _FakeStreamCtx:
    def __init__(self, final_msg, *, is_async: bool = False, on_enter=None, on_exit=None, fail_on_enter: bool = False):
        self._final = final_msg
        self._is_async = is_async
        self._on_enter = on_enter
        self._on_exit = on_exit
        self._fail_on_enter = fail_on_enter
        self._read = False

    def _current_snapshot_or_none(self):
        return self._final if self._read else None

    def get_final_text(self) -> str:
        self._read = True
        return "".join(b["text"] for b in self._final.content if b.get("type") == "text")

    async def aget_final_text(self) -> str:
        return self.get_final_text()

    def __enter__(self):
        if self._fail_on_enter:
            raise RuntimeError("enter failed")
        if self._on_enter is not None:
            self._on_enter()
        return self

    def __exit__(self, *exc):
        if self._on_exit is not None:
            self._on_exit()

    async def __aenter__(self):
        if self._fail_on_enter:
            raise RuntimeError("enter failed")
        if self._on_enter is not None:
            out = self._on_enter()
            if asyncio.iscoroutine(out):
                await out
        return self

    async def __aexit__(self, *exc):
        if self._on_exit is not None:
            out = self._on_exit()
            if asyncio.iscoroutine(out):
                await out


class FakeAnthropicClient:
    """Sync or async stub Anthropic client recording every call payload and supporting create, parse, stream and beta."""

    def __init__(self, settings: Resolved | None = None, *, is_async: bool = False,
                 script: list[dict] | None = None, sent: list[tuple[str, dict]] | None = None,
                 seen_extras: list[dict] | None = None, **extra) -> None:
        self.settings = settings
        self.is_async = is_async
        self.script = script
        self.sent = sent if sent is not None else []
        self.seen_extras = seen_extras if seen_extras is not None else []
        self.extra = dict(extra)
        self.custom_tag = f"tag:{settings.model_id if settings else 'shared'}"
        self.messages = _FakeMessages(self, "messages")
        self.beta = SimpleNamespace(messages=_FakeMessages(self, "beta.messages"))

    def copy(self, **extra):
        return FakeAnthropicClient(
            self.settings, is_async=self.is_async, script=self.script, sent=self.sent,
            seen_extras=self.seen_extras, **{**self.extra, **extra},
        )

    with_options = copy


class _FakeMessages:
    def __init__(self, owner: FakeAnthropicClient, label: str) -> None:
        self._owner = owner
        self._label = label
        self.with_raw_response = _FakeRawMessages(self)

    def _next(self, params: dict) -> dict:
        self._owner.sent.append((self._label, dict(params)))
        self._owner.seen_extras.append(dict(self._owner.extra))
        if self._owner.script is not None:
            return self._owner.script.pop(0)
        model = params.get("model") or (self._owner.settings.model_id if self._owner.settings else SONNET)
        return {"text": ANSWERS.get(model, f"answer from {model}")}

    def _build_message(self, params: dict, step: dict):
        if step.get("error"):
            raise RuntimeError(step["error"])
        model = params.get("model") or (self._owner.settings.model_id if self._owner.settings else SONNET)
        text = step.get("text", f"answer from {model}")
        usage = step["usage"] if "usage" in step else "default"
        return _msg(model, text, usage=usage, tool=step.get("tool"))

    def create(self, **params):
        step = self._next(params)
        if params.get("stream"):
            model = params.get("model") or SONNET
            kwargs = {"usage": step.get("stream_usage", "default"), "tool": step.get("tool"),
                      "fail_after": step.get("fail_after")}
            if self._owner.is_async:
                async def _make_async():
                    if "on_call" in step:
                        await step["on_call"]()

                    async def _agen():
                        for ev in _stream_events(model, step.get("text", f"stream from {model}"), **kwargs):
                            yield ev

                    return _agen()

                return _make_async()
            return _stream_events(model, step.get("text", f"stream from {model}"), **kwargs)

        if self._owner.is_async:
            async def _acreate():
                if "on_call" in step:
                    await step["on_call"]()
                return self._build_message(params, step)

            return _acreate()
        return self._build_message(params, step)

    def parse(self, **params):
        step = self._next(params)
        if self._owner.is_async:
            async def _aparse():
                if "on_call" in step:
                    await step["on_call"]()
                msg = self._build_message(params, step)
                msg.parsed_output = SimpleNamespace(answer=msg.content[0]["text"])
                return msg

            return _aparse()
        msg = self._build_message(params, step)
        msg.parsed_output = SimpleNamespace(answer=msg.content[0]["text"])
        return msg

    def stream(self, **params):
        step = self._next(params)
        msg = self._build_message(params, step)
        return _FakeStreamCtx(msg, is_async=self._owner.is_async, on_enter=step.get("on_enter"),
                              on_exit=step.get("on_exit"), fail_on_enter=bool(step.get("fail_on_enter")))


class _FakeRawMessages:
    def __init__(self, messages: _FakeMessages) -> None:
        self._messages = messages

    def create(self, **params):
        res = self._messages.create(**params)
        if asyncio.iscoroutine(res):
            async def _awrap():
                parsed = await res
                return SimpleNamespace(parse=lambda: parsed)

            return _awrap()
        return SimpleNamespace(parse=lambda: res)


def _otel_exporter(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    return exporter


def _text(message) -> str:
    return "".join(b["text"] for b in message.content if b.get("type") == "text")


def _run_turns_sync(client, prompt, *, form: str = "create"):
    messages = [{"role": "user", "content": prompt}]
    while True:
        if form == "stream":
            with client.messages.stream(model=SONNET, max_tokens=256, messages=messages) as s:
                out = s.get_final_text()
            snap = s._current_snapshot_or_none()
            tools = [b for b in snap.content if b.get("type") == "tool_use"]
            if not tools:
                return out
            messages.append({"role": "tool", "content": tools[0]["name"]})
            continue
        if form == "raw_stream":
            chunks = []
            tool_seen = False
            for ev in client.messages.create(model=SONNET, max_tokens=256, stream=True, messages=messages):
                if ev["type"] == "content_block_delta" and ev["delta"]["type"] == "text_delta":
                    chunks.append(ev["delta"]["text"])
                elif ev["type"] == "content_block_start" and ev["content_block"].get("type") == "tool_use":
                    tool_seen = True
            if not tool_seen:
                return "".join(chunks)
            messages.append({"role": "tool", "content": "lookup"})
            continue
        if form == "parse":
            resp = client.messages.parse(model=SONNET, max_tokens=256, messages=messages)
        elif form == "beta":
            resp = client.beta.messages.create(model=SONNET, max_tokens=256, messages=messages)
        elif form == "raw":
            resp = client.messages.with_raw_response.create(model=SONNET, max_tokens=256, messages=messages).parse()
        else:
            resp = client.messages.create(model=SONNET, max_tokens=256, messages=messages)
        tools = [b for b in resp.content if b.get("type") == "tool_use"]
        if not tools:
            return _text(resp)
        messages.append({"role": "tool", "content": tools[0]["name"]})


async def _run_turns_async(client, prompt, *, form: str = "create"):
    messages = [{"role": "user", "content": prompt}]
    while True:
        if form == "stream":
            async with client.messages.stream(model=SONNET, max_tokens=256, messages=messages) as s:
                out = await s.aget_final_text()
            snap = s._current_snapshot_or_none()
            tools = [b for b in snap.content if b.get("type") == "tool_use"]
            if not tools:
                return out
            messages.append({"role": "tool", "content": tools[0]["name"]})
            continue
        if form == "raw_stream":
            chunks = []
            tool_seen = False
            stream = await client.messages.create(model=SONNET, max_tokens=256, stream=True, messages=messages)
            async for ev in stream:
                if ev["type"] == "content_block_delta" and ev["delta"]["type"] == "text_delta":
                    chunks.append(ev["delta"]["text"])
                elif ev["type"] == "content_block_start" and ev["content_block"].get("type") == "tool_use":
                    tool_seen = True
            if not tool_seen:
                return "".join(chunks)
            messages.append({"role": "tool", "content": "lookup"})
            continue
        if form == "parse":
            resp = await client.messages.parse(model=SONNET, max_tokens=256, messages=messages)
        elif form == "beta":
            resp = await client.beta.messages.create(model=SONNET, max_tokens=256, messages=messages)
        elif form == "raw":
            raw = await client.messages.with_raw_response.create(model=SONNET, max_tokens=256, messages=messages)
            resp = raw.parse()
        else:
            resp = await client.messages.create(model=SONNET, max_tokens=256, messages=messages)
        tools = [b for b in resp.content if b.get("type") == "tool_use"]
        if not tools:
            return _text(resp)
        messages.append({"role": "tool", "content": tools[0]["name"]})


# ── Zero runtime dependency ───────────────────────────────────────────────

def test_anthropic_routing_imports_lazily_and_exports_public_api():
    code = (
        "import sys; sys.modules['anthropic'] = None; sys.modules['opentelemetry'] = None\n"
        "from humax_overrides import CallReceipts, Routing, resolve, respond\n"
        "import humax_overrides.anthropic as a\n"
        "assert {'cheap_first', 'route', 'stepdown_client', 'strong_first_stepdown'} <= set(a.__all__)\n"
        "class Fake:\n"
        "    class messages:\n"
        "        @staticmethod\n"
        "        def create(**p): return {'id': 'm1', 'model': p['model'], 'content': [{'type': 'text', 'text': 'hi'}], "
        "'usage': {'input_tokens': 10, 'output_tokens': 2}}\n"
        "r = resolve({}, env={'AQ_NON_PRODUCTION': 'true'}, system_prompt='p', model_id='m1', "
        "allowed_models=['m1', 'm2'], routing=Routing('m1', 'm2', mode='strong_first_stepdown', min_turn=0, "
        "max_prefix_tokens=100), routing_modes=['strong_first_stepdown'], provider='anthropic')\n"
        "receipts = CallReceipts()\n"
        "res, routed = a.strong_first_stepdown(r, receipts, lambda c, q: c.messages.create(messages=[])['content'][0]"
        "['text'], 'q', client=Fake())\n"
        "out = respond(res, r, calls=receipts, routed=routed)\n"
        "assert out['aq']['routing']['answered_by'] == 'm1' and out['aq']['calls'][0]['stepdown_turn'] == 0\n"
    )
    pkg = pathlib.Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, cwd=pkg)
    assert proc.returncode == 0


# ── Cheap first (contract versions 7 and 8) ───────────────────────────────

@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("use_factory", [False, True])
def test_cheap_first_sync_and_async_keep_passing_cheap_answer(is_async, use_factory):
    resolved = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
    receipts = CallReceipts()
    sent: list[tuple[str, dict]] = []
    built: list[str] = []
    raw_client = FakeAnthropicClient(is_async=is_async, sent=sent)

    def factory(settings, **extra):
        built.append(settings.model_id)
        return FakeAnthropicClient(settings, is_async=is_async, sent=sent, **extra)

    kwargs = {"client_factory": factory} if use_factory else {"client": raw_client}
    if is_async:
        result, routed = asyncio.run(ant.cheap_first(
            resolved, receipts, lambda c, p: _run_turns_async(c, p), "q", {"confidence": lambda _: 0.9}, **kwargs
        ))
    else:
        result, routed = ant.cheap_first(
            resolved, receipts, lambda c, p: _run_turns_sync(c, p), "q", {"confidence": lambda _: 0.9}, **kwargs
        )
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert out["result"] == ANSWERS[HAIKU]
    assert [(c["node"], c["model_id"], c["routing_step"], c["escalated"], c["tokens_in"], c["tokens_out"])
            for c in out["aq"]["calls"]] == [("agent", HAIKU, "cheap", False, 50, 9)]
    assert out["aq"]["routing"]["escalated"] is False and out["aq"]["routing"]["answered_by"] == HAIKU
    assert sent[0][1]["model"] == HAIKU and "system" not in sent[0][1] and sent[0][1]["max_tokens"] == 256
    if use_factory:
        assert built == [HAIKU]
    else:
        assert not hasattr(raw_client, "_aq_wrapped")


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("check", [
    lambda result: 0.3,
    lambda result: 1 / 0,
    lambda result: "high",
    lambda result: True,
    lambda result: False,
    lambda result: 2.0,
    lambda result: -0.1,
    lambda result: float("nan"),
    lambda result: float("inf"),
])
def test_cheap_first_escalates_on_failed_or_invalid_check(is_async, check):
    resolved = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
    receipts = CallReceipts()
    built: list[str] = []

    def factory(settings, **extra):
        built.append(settings.model_id)
        return FakeAnthropicClient(settings, is_async=is_async, **extra)

    if is_async:
        result, routed = asyncio.run(ant.cheap_first(
            resolved, receipts, lambda c, p: _run_turns_async(c, p), "q", {"confidence": check},
            client_factory=factory,
        ))
    else:
        result, routed = ant.cheap_first(
            resolved, receipts, lambda c, p: _run_turns_sync(c, p), "q", {"confidence": check},
            client_factory=factory,
        )
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert built == [HAIKU, SONNET]
    assert out["result"] == ANSWERS[SONNET]
    assert [(c["model_id"], c["routing_step"], c["escalated"]) for c in out["aq"]["calls"]] == [
        (HAIKU, "cheap", False),
        (SONNET, "strong", True),
    ]
    assert out["aq"]["routing"]["escalated"] is True and out["aq"]["routing"]["answered_by"] == SONNET


def test_cheap_first_v7_vs_v8_echo_extra_and_otel_spans(monkeypatch):
    exporter = _otel_exporter(monkeypatch)
    seen_extra: list[dict] = []

    def factory(settings, **extra):
        seen_extra.append(extra)
        return FakeAnthropicClient(settings, **extra)

    r_v7 = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
    rec7 = CallReceipts()
    res7, rt7 = ant.cheap_first(r_v7, rec7, _run_turns_sync, "q", {"confidence": lambda _: 0.3},
                                client_factory=factory, agent_name="inv-bot", timeout=15)
    v7 = respond(res7, r_v7, calls=rec7, routed=rt7)["aq"]
    assert not {"routing_mode", "pin_strong", "stepdown_turn"} & set(v7["routing"])
    assert seen_extra == [{"timeout": 15}, {"timeout": 15}]

    r_v8 = resolve({"aq_overrides": {"routing": {**SETTING, "mode": "cheap_first"}}}, env=ON, **BASE)
    rec8 = CallReceipts()
    res8, rt8 = ant.cheap_first(r_v8, rec8, _run_turns_sync, "q", {"confidence": lambda _: 0.3},
                                client_factory=factory)
    v8 = respond(res8, r_v8, calls=rec8, routed=rt8)["aq"]
    assert [(c["routing_step"], c["escalated"]) for c in v8["calls"]] == [("cheap", False), ("strong", True)]
    assert {k: v8["routing"][k] for k in ("routing_mode", "pin_strong", "stepdown_turn", "answered_by")} == {
        "routing_mode": "cheap_first", "pin_strong": False, "stepdown_turn": None, "answered_by": SONNET}

    tagged = [s for s in exporter.get_finished_spans() if "aq.call.index" in (s.attributes or {})]
    assert len(tagged) == 4
    assert tagged[0].name == f"chat {HAIKU}"
    assert tagged[0].attributes["gen_ai.agent.name"] == "inv-bot"
    assert (tagged[0].attributes["aq.call.routing_step"], tagged[0].attributes["aq.call.escalated"]) == ("cheap", False)
    assert (tagged[1].attributes["aq.call.routing_step"], tagged[1].attributes["aq.call.escalated"]) == ("strong", True)


def test_cheap_first_requires_routing_check_and_mode():
    plain = resolve({}, env=ON, **BASE)
    with pytest.raises(OverrideError, match="no routing"):
        ant.cheap_first(plain, CallReceipts(), lambda c, p: "ok", "q", {}, client=FakeAnthropicClient())
    r = resolve({"aq_overrides": {"routing": {**SETTING, "accept": {"kind": "cites_station", "threshold": 0.5}}}},
                env=ON, **BASE)
    with pytest.raises(OverrideError, match="no accept check named cites_station"):
        ant.cheap_first(r, CallReceipts(), lambda c, p: "ok", "q", {"confidence": lambda _: 1},
                        client=FakeAnthropicClient())
    stepdown = {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU, "strong_model_id": SONNET,
                "stepdown": {"min_turn": 1, "max_prefix_tokens": 1000}}
    r_step = resolve({"aq_overrides": {"routing": stepdown}}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="cheap_first runs only cheap_first"):
        ant.cheap_first(r_step, CallReceipts(), lambda c, p: "ok", "q", {"confidence": lambda _: 1},
                        client=FakeAnthropicClient())


# ── Strong-first step-down (contract version 8) ──────────────────────────

def _run_stepdown(script: list[dict], *, min_turn: int = 2, max_prefix_tokens: int = 500,
                  pin_strong: bool = False, env=ON, own_routing: Routing | None = None,
                  extra_options: dict | None = None, use_route: bool = False, is_async: bool = False,
                  form: str = "create", use_shared_client: bool = False, **extra):
    built: list[tuple[str, dict]] = []
    sent: list[tuple[str, dict]] = []
    shared_script = list(script)
    payload = {} if own_routing is not None else {
        "aq_overrides": {"routing": {
            "mode": "strong_first_stepdown",
            "cheap_model_id": HAIKU,
            "strong_model_id": SONNET,
            "stepdown": {"min_turn": min_turn, "max_prefix_tokens": max_prefix_tokens},
            "pin_strong": pin_strong,
        }},
    }
    options = {**BOTH, **(extra_options or {})}
    if own_routing is not None:
        options["routing"] = own_routing
    resolved = resolve(payload, env=env, **options)
    receipts = CallReceipts()

    if use_shared_client:
        client = FakeAnthropicClient(is_async=is_async, script=shared_script, sent=sent)
        client_kw = {"client": client, **extra}
    else:
        def factory(settings, **model_extra):
            built.append((settings.model_id, dict(model_extra)))
            return FakeAnthropicClient(settings, is_async=is_async, script=shared_script, sent=sent, **model_extra)

        client_kw = {"client_factory": factory, **extra}

    if is_async:
        async def drive():
            fn = ant.route if use_route else ant.strong_first_stepdown
            args = (resolved, receipts, lambda c, p: _run_turns_async(c, p, form=form), "q")
            if use_route:
                return await fn(*args, {"confidence": lambda _: 1.0}, **client_kw)
            return await fn(*args, **client_kw)

        result, routed = asyncio.run(drive())
    else:
        fn = ant.route if use_route else ant.strong_first_stepdown
        args = (resolved, receipts, lambda c, p: _run_turns_sync(c, p, form=form), "q")
        if use_route:
            result, routed = fn(*args, {"confidence": lambda _: 1.0}, **client_kw)
        else:
            result, routed = fn(*args, **client_kw)
    return respond(result, resolved, calls=receipts, routed=routed), built, sent


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("form", ["create", "stream", "raw_stream", "parse", "beta", "raw"])
def test_stepdown_multi_turn_sync_and_async_across_call_forms(is_async, form):
    stream_usage = {"input_tokens": 40, "output_tokens": 10}
    out, built, _ = _run_stepdown([
        {"tool": ("lookup", {"q": "a"}), "usage": SimpleNamespace(input_tokens=40, output_tokens=10),
         "stream_usage": stream_usage},
        {"tool": ("lookup", {"q": "b"}), "usage": SimpleNamespace(input_tokens=50, output_tokens=10),
         "stream_usage": {"input_tokens": 50, "output_tokens": 10}},
        {"tool": ("lookup", {"q": "c"}), "usage": SimpleNamespace(input_tokens=400, output_tokens=300),
         "stream_usage": {"input_tokens": 400, "output_tokens": 300}},
        {"usage": SimpleNamespace(input_tokens=450, output_tokens=20),
         "stream_usage": {"input_tokens": 450, "output_tokens": 20}},
    ], min_turn=2, max_prefix_tokens=500, is_async=is_async, form=form, timeout=30)

    assert built == [(SONNET, {"timeout": 30}), (HAIKU, {"timeout": 30})]
    expected_prefix = "stream from " if form == "raw_stream" else "answer from "
    assert out["result"] == f"{expected_prefix}{HAIKU}"
    calls = out["aq"]["calls"]
    assert [(c["index"], c["node"], c["model_id"], c["routing_mode"], c["routing_step"],
             c.get("stepdown_reason"), c.get("stepdown_turn"), c["max_tokens"]) for c in calls] == [
        (0, "agent", SONNET, "strong_first_stepdown", "strong_prefix", "min_turn", None, 256),
        (1, "agent", SONNET, "strong_first_stepdown", "strong_prefix", "min_turn", None, 256),
        (2, "agent", HAIKU, "strong_first_stepdown", "cheap_stepdown", None, 2, 256),
        (3, "agent", HAIKU, "strong_first_stepdown", "cheap_stepdown", None, 2, 256),
    ]
    assert "stepdown_turn" not in calls[0] and "stepdown_turn" not in calls[1]
    assert "stepdown_reason" not in calls[2] and "stepdown_reason" not in calls[3]
    assert out["aq"]["routing"] == {
        "cheap_model_id": HAIKU,
        "strong_model_id": SONNET,
        "routing_mode": "strong_first_stepdown",
        "pin_strong": False,
        "stepdown": {"min_turn": 2, "max_prefix_tokens": 500},
        "overrides_applied": True,
        "escalated": False,
        "accept_score": None,
        "answered_by": HAIKU,
        "stepdown_turn": 2,
    }


def test_stepdown_single_turn_stays_strong_and_never_builds_cheap():
    out, built, _ = _run_stepdown([{}], min_turn=2, max_prefix_tokens=500)
    assert [m for m, _ in built] == [SONNET]
    assert out["result"] == f"answer from {SONNET}"
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason")) for c in out["aq"]["calls"]] == [
        (0, SONNET, "strong_prefix", "min_turn"),
    ]
    assert "stepdown_turn" not in out["aq"]["calls"][0]
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == SONNET


def test_stepdown_min_turn_zero_and_pin_strong():
    out0, built0, _ = _run_stepdown([{"tool": ("lookup", {"q": "a"})}, {}], min_turn=0, max_prefix_tokens=500)
    assert [m for m, _ in built0] == [HAIKU]
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_turn")) for c in out0["aq"]["calls"]] == [
        (0, HAIKU, "cheap_stepdown", 0),
        (1, HAIKU, "cheap_stepdown", 0),
    ]
    assert out0["aq"]["routing"]["stepdown_turn"] == 0 and out0["aq"]["routing"]["answered_by"] == HAIKU

    out_pin, built_pin, _ = _run_stepdown(
        [{"tool": ("lookup", {"q": "a"})}, {"tool": ("lookup", {"q": "b"})}, {}],
        min_turn=0, max_prefix_tokens=500, pin_strong=True,
    )
    assert [m for m, _ in built_pin] == [SONNET]
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason"),
             "stepdown_turn" in c) for c in out_pin["aq"]["calls"]] == [
        (0, SONNET, "strong_pinned", "pin_strong", False),
        (1, SONNET, "strong_pinned", "pin_strong", False),
        (2, SONNET, "strong_pinned", "pin_strong", False),
    ]
    assert out_pin["aq"]["routing"]["pin_strong"] is True
    assert out_pin["aq"]["routing"]["stepdown_turn"] is None
    assert out_pin["aq"]["routing"]["answered_by"] == SONNET


def test_stepdown_max_prefix_tokens_boundary():
    stayed, _, _ = _run_stepdown([
        {"tool": ("lookup", {"q": "a"}), "usage": SimpleNamespace(input_tokens=80, output_tokens=21)},
        {"usage": SimpleNamespace(input_tokens=90, output_tokens=30)},
    ], min_turn=1, max_prefix_tokens=100)
    assert [(c["model_id"], c["routing_step"], c.get("stepdown_reason")) for c in stayed["aq"]["calls"]] == [
        (SONNET, "strong_prefix", "min_turn"),
        (SONNET, "strong_prefix", "max_prefix_tokens"),
    ]
    assert stayed["aq"]["routing"]["stepdown_turn"] is None and stayed["aq"]["routing"]["answered_by"] == SONNET

    stepped, _, _ = _run_stepdown([
        {"tool": ("lookup", {"q": "a"}), "usage": SimpleNamespace(input_tokens=80, output_tokens=21)},
        {"tool": ("lookup", {"q": "b"}), "usage": SimpleNamespace(input_tokens=70, output_tokens=30)},
        {},
    ], min_turn=1, max_prefix_tokens=100)
    assert [(c["index"], c["model_id"], c["routing_step"], c.get("stepdown_reason"),
             c.get("stepdown_turn")) for c in stepped["aq"]["calls"]] == [
        (0, SONNET, "strong_prefix", "min_turn", None),
        (1, SONNET, "strong_prefix", "max_prefix_tokens", None),
        (2, HAIKU, "cheap_stepdown", None, 2),
    ]
    assert stepped["aq"]["routing"]["stepdown_turn"] == 2 and stepped["aq"]["routing"]["answered_by"] == HAIKU


@pytest.mark.parametrize("bad_usage,expected_tokens", [
    (None, (None, None)),
    (SimpleNamespace(input_tokens=30), (30, None)),
    (SimpleNamespace(output_tokens=10), (None, 10)),
    (SimpleNamespace(input_tokens=True, output_tokens=10), (None, 10)),
    (SimpleNamespace(input_tokens=-1, output_tokens=10), (None, 10)),
    (SimpleNamespace(input_tokens=30, output_tokens=10, cache_read_input_tokens=5), (None, 10)),
    (SimpleNamespace(input_tokens=30, output_tokens=10, cache_creation_input_tokens=4), (None, 10)),
])
def test_stepdown_unknown_and_cached_tokens_keep_call_strong(bad_usage, expected_tokens):
    out, _, _ = _run_stepdown([
        {"tool": ("lookup", {"q": "a"}), "usage": bad_usage},
        {"tool": ("lookup", {"q": "b"}), "usage": SimpleNamespace(input_tokens=20, output_tokens=10)},
        {},
    ], min_turn=1, max_prefix_tokens=500)
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
             c.get("stepdown_reason"), c.get("stepdown_turn")) for c in out["aq"]["calls"]] == [
        (0, SONNET, *expected_tokens, "strong_prefix", "min_turn", None),
        (1, SONNET, 20, 10, "strong_prefix", "unknown_tokens", None),
        (2, HAIKU, 50, 9, "cheap_stepdown", None, 2),
    ]
    assert out["aq"]["routing"]["stepdown_turn"] == 2 and out["aq"]["routing"]["answered_by"] == HAIKU


def test_stepdown_applies_routed_settings_and_preserves_cache_point():
    resolved = resolve(
        {"aq_overrides": {
            "system_prompt": "Strict override.",
            "max_tokens": 2048,
            "routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU, "strong_model_id": SONNET,
                        "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}},
        }},
        env=ON, **BOTH,
    )
    sent: list[tuple[str, dict]] = []
    client = FakeAnthropicClient(sent=sent, script=[{}, {}])
    receipts = CallReceipts()
    proxy = ant.stepdown_client(resolved, receipts, client=client)

    proxy.messages.create(
        model="wrong-model",
        max_tokens=128,
        system=[{"type": "text", "text": "Old.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        messages=[{"role": "user", "content": "turn 0"}],
    )
    proxy.messages.create(messages=[{"role": "user", "content": "turn 1"}])

    assert sent[0][1]["model"] == SONNET
    assert sent[0][1]["max_tokens"] == 2048
    assert sent[0][1]["system"] == [{"type": "text", "text": "Strict override.",
                                     "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    assert sent[1][1]["model"] == HAIKU
    assert sent[1][1]["max_tokens"] == 2048
    assert sent[1][1]["system"] == "Strict override."

    # routed_settings clears reasoning/thinking so cheap models are not sent incompatible thinking fields,
    # while caller-provided thinking/output_config pass through and _apply(..., routed=True) supports thinking fields.
    custom = Resolved(
        system_prompt="Reasoning prompt.",
        model_id=SONNET,
        overrides_applied=True,
        max_tokens=4096,
        reasoning_effort="low",
        additional_request_fields={"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
        provider="anthropic",
        routing=Routing(HAIKU, SONNET, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500),
    )
    sent_fields: list[tuple[str, dict]] = []
    proxy_fields = ant.stepdown_client(custom, CallReceipts(), client=FakeAnthropicClient(sent=sent_fields, script=[{}]))
    proxy_fields.messages.create(
        model="ignored",
        thinking={"type": "enabled", "budget_tokens": 1024},
        output_config={"format": {"type": "json_schema", "schema": {"type": "object"}}},
        messages=[{"role": "user", "content": "hi"}],
    )
    assert sent_fields[0][1]["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert sent_fields[0][1]["output_config"] == {"format": {"type": "json_schema", "schema": {"type": "object"}}}
    applied = ant._apply({"model": "ignored",
                          "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}},
                          "messages": [{"role": "user", "content": "hi"}]}, custom, routed=True)
    assert applied["thinking"] == {"type": "adaptive"}
    assert applied["output_config"] == {
        "format": {"type": "json_schema", "schema": {"type": "object"}}, "effort": "low"}


def test_stepdown_errors_and_early_stream_close(monkeypatch):
    exporter = _otel_exporter(monkeypatch)
    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU,
                                      "strong_model_id": SONNET, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    client = FakeAnthropicClient(script=[
        {"error": "boom"},
        {"fail_on_enter": True},
        {"fail_after": 2},
        {"stream_usage": {"input_tokens": 18, "output_tokens": 4}},
    ])
    proxy = ant.stepdown_client(resolved, receipts, client=client)

    with pytest.raises(RuntimeError, match="boom"):
        proxy.messages.create(model=SONNET, messages=[{"role": "user", "content": "1"}])
    with pytest.raises(RuntimeError, match="enter failed"):
        with proxy.messages.stream(model=SONNET, messages=[{"role": "user", "content": "2"}]):
            pass
    with pytest.raises(RuntimeError, match="stream interrupted"):
        list(proxy.messages.create(model=SONNET, stream=True, messages=[{"role": "user", "content": "3"}]))
    assert receipts.receipts() == []

    # Early stream close records the accumulated message once and ends the span without error.
    events = iter(proxy.messages.create(model=SONNET, stream=True, messages=[{"role": "user", "content": "4"}]))
    assert next(events)["type"] == "message_start"
    events.close()
    assert [(c["index"], c["model_id"], c["tokens_in"], c["routing_step"]) for c in receipts.receipts()] == [
        (0, SONNET, 18, "strong_prefix"),
    ]
    spans = [s for s in exporter.get_finished_spans() if s.attributes.get("gen_ai.operation.name") == "chat"]
    assert [s.status.status_code.name for s in spans] == ["ERROR", "ERROR", "ERROR", "UNSET"]


def test_stepdown_otel_spans_and_wrapped_client_dedup(monkeypatch):
    exporter = _otel_exporter(monkeypatch)
    _run_stepdown([
        {"tool": ("lookup", {"q": "a"})},
        {"tool": ("lookup", {"q": "b"})},
        {},
    ], min_turn=2, max_prefix_tokens=500, agent_name="anthropic-router")
    _run_stepdown([{}], min_turn=0, max_prefix_tokens=500, pin_strong=True, agent_name="anthropic-router")

    tagged = [s for s in exporter.get_finished_spans() if "aq.call.index" in (s.attributes or {})]
    assert len(tagged) == 4
    s0, s1, s2, s_pinned = tagged
    assert s0.name == f"chat {SONNET}"
    assert {k: s0.attributes[k] for k in ("gen_ai.agent.name", "aq.call.index", "aq.call.model_id",
                                          "aq.call.routing_mode", "aq.call.routing_step",
                                          "aq.call.stepdown_reason")} == {
        "gen_ai.agent.name": "anthropic-router",
        "aq.call.index": 0,
        "aq.call.model_id": SONNET,
        "aq.call.routing_mode": "strong_first_stepdown",
        "aq.call.routing_step": "strong_prefix",
        "aq.call.stepdown_reason": "min_turn",
    }
    assert "aq.call.stepdown_turn" not in s0.attributes
    assert s1.attributes["aq.call.index"] == 1 and s1.attributes["aq.call.stepdown_reason"] == "min_turn"
    assert s2.name == f"chat {HAIKU}"
    assert {k: s2.attributes[k] for k in ("aq.call.index", "aq.call.model_id", "aq.call.routing_mode",
                                          "aq.call.routing_step", "aq.call.stepdown_turn")} == {
        "aq.call.index": 2,
        "aq.call.model_id": HAIKU,
        "aq.call.routing_mode": "strong_first_stepdown",
        "aq.call.routing_step": "cheap_stepdown",
        "aq.call.stepdown_turn": 2,
    }
    assert "aq.call.stepdown_reason" not in s2.attributes
    assert {k: s_pinned.attributes[k] for k in ("aq.call.routing_mode", "aq.call.routing_step",
                                                "aq.call.stepdown_reason")} == {
        "aq.call.routing_mode": "strong_first_stepdown",
        "aq.call.routing_step": "strong_pinned",
        "aq.call.stepdown_reason": "pin_strong",
    }

    # Passing an already wrap()ped client produces one span and one receipt per call (no duplicate span/receipt).
    exporter.clear()
    wrapped = ant.wrap(FakeAnthropicClient(script=[{"tool": ("lookup", {"q": "a"})}, {}]),
                       agent_name="wrapped-router", provider="anthropic")
    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU,
                                      "strong_model_id": SONNET, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    receipts = CallReceipts()
    res, routed = ant.strong_first_stepdown(resolved, receipts, _run_turns_sync, "q", client=wrapped)
    out = respond(res, resolved, calls=receipts, routed=routed)
    assert len(out["aq"]["calls"]) == 2 and out["aq"]["routing"]["stepdown_turn"] == 1
    assert len([s for s in exporter.get_finished_spans() if s.attributes.get("gen_ai.operation.name") == "chat"]) == 2


def test_stepdown_warmup_midflight_concurrent_async_and_threads(monkeypatch):
    exporter = _otel_exporter(monkeypatch)
    # 1) Warmup node call shifts stepdown index to 1.
    resolved_warm = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU,
                                      "strong_model_id": SONNET, "stepdown": {"min_turn": 1, "max_prefix_tokens": 50}}}},
        env=ON, **BOTH, nodes={"researcher": Node(OPUS, max_tokens=256)},
    )
    warm_receipts = CallReceipts()
    warm_receipts.record_settings(resolved_warm.node("researcher"), "researcher", tokens_in=25, tokens_out=15)
    warm_res, warm_routed = ant.strong_first_stepdown(
        resolved_warm, warm_receipts, _run_turns_sync, "q",
        client_factory=lambda s, **kw: FakeAnthropicClient(s, script=[{}], **kw),
    )
    warm_out = respond(warm_res, resolved_warm, calls=warm_receipts, routed=warm_routed)
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn"))
            for c in warm_out["aq"]["calls"]] == [
        (0, "researcher", OPUS, None, None),
        (1, "agent", HAIKU, "cheap_stepdown", 1),
    ]
    assert warm_out["aq"]["routing"]["stepdown_turn"] == 1

    # 2) Mid-flight node call while cheap_stepdown is open shifts stepdown_turn atomically across receipt & span.
    exporter.clear()
    resolved_mid = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU,
                                      "strong_model_id": SONNET, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH, nodes={"researcher": Node(OPUS, max_tokens=256)},
    )
    mid_receipts = CallReceipts()

    async def complete_node_midstream():
        mid_receipts.record_settings(resolved_mid.node("researcher"), "researcher", tokens_in=25, tokens_out=15)

    shared_script = [
        {"tool": ("lookup", {"q": "a"}), "usage": SimpleNamespace(input_tokens=20, output_tokens=10)},
        {"tool": ("lookup", {"q": "b"}), "on_enter": complete_node_midstream},
        {},
    ]
    mid_res, mid_routed = asyncio.run(ant.strong_first_stepdown(
        resolved_mid, mid_receipts, lambda c, p: _run_turns_async(c, p, form="stream"), "q",
        client_factory=lambda s, **kw: FakeAnthropicClient(s, is_async=True, script=shared_script, **kw),
    ))
    mid_out = respond(mid_res, resolved_mid, calls=mid_receipts, routed=mid_routed)
    assert [(c["index"], c["node"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn"))
            for c in mid_out["aq"]["calls"]] == [
        (0, "agent", SONNET, "strong_prefix", None),
        (1, "researcher", OPUS, None, None),
        (2, "agent", HAIKU, "cheap_stepdown", 2),
        (3, "agent", HAIKU, "cheap_stepdown", 2),
    ]
    tagged_mid = {s.attributes["aq.call.index"]: s for s in exporter.get_finished_spans()
                  if "aq.call.index" in (s.attributes or {})}
    assert tagged_mid[2].attributes["aq.call.stepdown_turn"] == 2
    assert tagged_mid[3].attributes["aq.call.stepdown_turn"] == 2

    # 3) Concurrent async streams share first completed cheap_stepdown turn.
    exporter.clear()
    first_started = asyncio.Event()
    second_finished = asyncio.Event()

    class ConcurrentClient:
        def __init__(self, settings) -> None:
            self.settings = settings
            self.messages = self

        def stream(self, **params):
            tag = params["messages"][0]["content"]
            msg = _msg(params["model"], f"{tag}:{params['model']}", usage=SimpleNamespace(input_tokens=20, output_tokens=10))

            async def _enter():
                if tag == "first-cheap":
                    first_started.set()
                    await second_finished.wait()
                elif tag == "second-cheap":
                    await first_started.wait()

            async def _exit():
                if tag == "second-cheap":
                    second_finished.set()

            return _FakeStreamCtx(msg, is_async=True, on_enter=_enter, on_exit=_exit)

    conc_receipts = CallReceipts()

    async def drive_conc(client, prompt):
        async def one(tag: str):
            async with client.messages.stream(model=SONNET, max_tokens=100,
                                              messages=[{"role": "user", "content": tag}]) as s:
                await s.aget_final_text()

        await one("strong-0")
        await asyncio.gather(one("first-cheap"), one("second-cheap"))
        return "ok"

    conc_res, conc_routed = asyncio.run(ant.strong_first_stepdown(
        resolved_mid, conc_receipts, drive_conc, "q", client_factory=lambda s, **kw: ConcurrentClient(s),
    ))
    conc_out = respond(conc_res, resolved_mid, calls=conc_receipts, routed=conc_routed)
    assert [(c["index"], c["model_id"], c.get("routing_step"), c.get("stepdown_turn"))
            for c in conc_out["aq"]["calls"]] == [
        (0, SONNET, "strong_prefix", None),
        (1, HAIKU, "cheap_stepdown", 1),
        (2, HAIKU, "cheap_stepdown", 1),
    ]
    assert conc_out["aq"]["routing"]["stepdown_turn"] == 1
    tagged_conc = {s.attributes["aq.call.index"]: s for s in exporter.get_finished_spans()
                   if "aq.call.index" in (s.attributes or {})}
    assert tagged_conc[1].attributes["aq.call.stepdown_turn"] == 1
    assert tagged_conc[2].attributes["aq.call.stepdown_turn"] == 1

    # 4) Multithreaded sync calls + concurrent node calls do not deadlock.
    thread_receipts = CallReceipts()

    def run_threaded(client, prompt):
        client.messages.create(model=SONNET, messages=[{"role": "user", "content": "turn0"}])

        def call_agent(i):
            return client.messages.create(model=SONNET, messages=[{"role": "user", "content": f"agent-{i}"}])

        def call_node(i):
            return thread_receipts.record_settings(resolved_mid.node("researcher"), "researcher",
                                                   tokens_in=10 + i, tokens_out=5)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(call_agent, i) for i in range(4)] + [pool.submit(call_node, i) for i in range(2)]
            for f in futures:
                f.result(timeout=5)
        return "ok"

    t_res, t_routed = ant.strong_first_stepdown(
        resolved_mid, thread_receipts, run_threaded, "q",
        client_factory=lambda s, **kw: FakeAnthropicClient(s),
    )
    t_out = respond(t_res, resolved_mid, calls=thread_receipts, routed=t_routed)
    agent_cheap = [c for c in t_out["aq"]["calls"] if c.get("routing_step") == "cheap_stepdown"]
    assert len(agent_cheap) == 4
    first_cheap_index = min(c["index"] for c in agent_cheap)
    assert t_out["aq"]["routing"]["stepdown_turn"] == first_cheap_index
    assert all(c["stepdown_turn"] == first_cheap_index for c in agent_cheap)


def test_stepdown_zero_calls_saved_messages_ref_attr_passthrough_and_validation():
    resolved = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU,
                                      "strong_model_id": SONNET, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    built: list[str] = []
    receipts = CallReceipts()
    proxy = ant.stepdown_client(resolved, receipts,
                                client_factory=lambda s, **kw: built.append(s.model_id) or FakeAnthropicClient(s))
    assert proxy.stepdown_turn is None and built == []

    res, routed = ant.strong_first_stepdown(
        resolved, receipts, lambda c, p: f"cached:{p}", "q",
        client_factory=lambda s, **kw: built.append(s.model_id) or FakeAnthropicClient(s),
    )
    out = respond(res, resolved, calls=receipts, routed=routed)
    assert built == []
    assert out["result"] == "cached:q" and out["aq"]["calls"] == []
    assert out["aq"]["routing"]["routing_mode"] == "strong_first_stepdown"
    assert out["aq"]["routing"]["pin_strong"] is False
    assert out["aq"]["routing"]["escalated"] is False
    assert out["aq"]["routing"]["stepdown_turn"] is None
    assert out["aq"]["routing"]["answered_by"] == SONNET

    # Saved proxy.messages reference still switches models after stepdown, and proxy delegates custom attrs.
    receipts2 = CallReceipts()
    proxy2 = ant.stepdown_client(resolved, receipts2,
                                 client_factory=lambda s, **kw: FakeAnthropicClient(s))
    assert proxy2.custom_tag == f"tag:{SONNET}"
    msgs = proxy2.messages
    msgs.create(model=SONNET, messages=[{"role": "user", "content": "0"}])
    assert proxy2.stepdown_turn is None and proxy2.custom_tag == f"tag:{HAIKU}"
    msgs.create(model=SONNET, messages=[{"role": "user", "content": "1"}])
    assert proxy2.stepdown_turn == 1 and proxy2.custom_tag == f"tag:{HAIKU}"
    assert [c["model_id"] for c in receipts2.receipts()] == [SONNET, HAIKU]

    # Validation errors.
    plain = resolve({}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="no routing"):
        ant.stepdown_client(plain, CallReceipts(), client=FakeAnthropicClient())
    with pytest.raises(OverrideError, match="no routing"):
        ant.strong_first_stepdown(plain, CallReceipts(), lambda c, p: "ok", "q", client=FakeAnthropicClient())
    for setting in (SETTING, {**SETTING, "mode": "cheap_first"}):
        bad = resolve({"aq_overrides": {"routing": setting}}, env=ON, **BOTH)
        with pytest.raises(OverrideError, match="strong_first_stepdown runs only strong_first_stepdown"):
            ant.stepdown_client(bad, CallReceipts(), client=FakeAnthropicClient())
    with pytest.raises(ValueError, match="either client or client_factory"):
        ant.stepdown_client(resolved, CallReceipts(), client=FakeAnthropicClient(),
                            client_factory=lambda s: FakeAnthropicClient(s))
    with pytest.raises(TypeError, match="messages"):
        ant.stepdown_client(resolved, CallReceipts(), client=object())
    with pytest.raises(TypeError, match="timeout"):
        ant.stepdown_client(resolved, CallReceipts(), client=FakeAnthropicClient(), timeout=5)


def test_route_dispatches_sync_and_async_including_own_routing_in_production():
    plain = resolve({}, env=ON, **BOTH)
    with pytest.raises(OverrideError, match="no routing"):
        ant.route(plain, CallReceipts(), lambda c, p: "ok", "q", client=FakeAnthropicClient())

    own = Routing(HAIKU, SONNET, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
    prod, _, sent = _run_stepdown([{"tool": ("lookup", {"q": "a"})}, {}], env={}, own_routing=own, use_route=True,
                                  use_shared_client=True)
    assert prod["aq"]["routing"]["overrides_applied"] is False
    assert prod["aq"]["routing"]["routing_mode"] == "strong_first_stepdown"
    assert prod["aq"]["routing"]["stepdown_turn"] == 1
    assert prod["aq"]["routing"]["answered_by"] == HAIKU
    assert [params["model"] for _, params in sent] == [SONNET, HAIKU]
    calls = prod["aq"]["calls"]
    assert all(calls[i]["max_tokens"] == sent[i][1]["max_tokens"] for i in range(len(calls)))

    for extra_mode in ({}, {"mode": "cheap_first"}):
        r = resolve({"aq_overrides": {"routing": {**SETTING, **extra_mode}}}, env=ON, **BOTH)
        with pytest.raises(OverrideError, match="no accept check named confidence"):
            ant.route(r, CallReceipts(), lambda c, p: "ok", "q", client=FakeAnthropicClient())
        receipts = CallReceipts()
        result, routed = asyncio.run(ant.route(
            r, receipts, lambda c, p: _run_turns_async(c, p), "q", {"confidence": lambda _: 0.9},
            client_factory=lambda s, **kw: FakeAnthropicClient(s, is_async=True, **kw),
        ))
        out = respond(result, r, calls=receipts, routed=routed)
        assert out["aq"]["routing"]["answered_by"] == HAIKU and out["aq"]["routing"]["escalated"] is False


def test_default_sdk_client_detection_sync_async_lambda_and_callable(monkeypatch):
    constructed: list[tuple[str, dict]] = []

    class FakeSDKAnthropic(FakeAnthropicClient):
        def __init__(self, **kw):
            constructed.append(("sync", dict(kw)))
            super().__init__(is_async=False, **kw)

    class FakeSDKAsyncAnthropic(FakeAnthropicClient):
        def __init__(self, **kw):
            constructed.append(("async", dict(kw)))
            super().__init__(is_async=True, **kw)

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(
        Anthropic=FakeSDKAnthropic, AsyncAnthropic=FakeSDKAsyncAnthropic,
    ))

    r_cf = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
    r_sd = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU,
                                      "strong_model_id": SONNET, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )

    # 1) Sync def -> Anthropic
    constructed.clear()
    res, rt = ant.cheap_first(r_cf, CallReceipts(), _run_turns_sync, "q", {"confidence": lambda _: 0.9})
    assert rt.model_id == HAIKU and constructed == [("sync", {})]

    # 2) async def -> AsyncAnthropic
    constructed.clear()
    res, rt = asyncio.run(ant.cheap_first(
        r_cf, CallReceipts(), _run_turns_async, "q", {"confidence": lambda _: 0.2},
    ))
    assert rt.model_id == SONNET and constructed == [("async", {}), ("async", {})]

    # 3) lambda returning awaitable -> deferred client picks AsyncAnthropic for both cheap_first and stepdown
    constructed.clear()
    res, rt = asyncio.run(ant.cheap_first(
        r_cf, CallReceipts(), lambda c, p: _run_turns_async(c, p), "q", {"confidence": lambda _: 0.2},
    ))
    assert rt.model_id == SONNET and constructed == [("async", {}), ("async", {})]

    constructed.clear()
    res, rt = asyncio.run(ant.strong_first_stepdown(
        r_sd, CallReceipts(), lambda c, p: _run_turns_async(c, p), "q",
    ))
    assert rt.model_id == SONNET and constructed == [("async", {})]

    # 4) Async callable object (class with async def __call__) -> AsyncAnthropic
    class AsyncCallable:
        async def __call__(self, c, p):
            return await _run_turns_async(c, p)

    constructed.clear()
    res, rt = asyncio.run(ant.cheap_first(
        r_cf, CallReceipts(), AsyncCallable(), "q", {"confidence": lambda _: 0.9},
    ))
    assert rt.model_id == HAIKU and constructed == [("async", {})]

    constructed.clear()
    res, rt = asyncio.run(ant.strong_first_stepdown(r_sd, CallReceipts(), AsyncCallable(), "q"))
    assert rt.model_id == SONNET and constructed == [("async", {})]

    # 5) stepdown_client directly with omitted client/client_factory defaults lazily to sync Anthropic
    constructed.clear()
    proxy = ant.stepdown_client(r_sd, CallReceipts())
    assert constructed == []
    proxy.messages.create(model=SONNET, max_tokens=256, messages=[{"role": "user", "content": "hi"}])
    assert constructed == [("sync", {})]


def test_routed_receipt_and_span_max_tokens_match_sent_when_unapplied_or_unset(monkeypatch):
    exporter = _otel_exporter(monkeypatch)
    sent: list[tuple[str, dict]] = []
    client = FakeAnthropicClient(sent=sent, script=[{}, {}])

    # 1) Overrides not applied (own_routing in production) with resolve(max_tokens=512), caller sends max_tokens=256.
    own = Routing(HAIKU, SONNET, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
    r_prod = resolve({}, env={}, **{**BOTH, "routing": own})
    rec1 = CallReceipts()
    proxy1 = ant.stepdown_client(r_prod, rec1, client=client)
    proxy1.messages.create(model=SONNET, max_tokens=256, messages=[{"role": "user", "content": "0"}])
    proxy1.messages.create(model=SONNET, max_tokens=128, messages=[{"role": "user", "content": "1"}])
    calls1 = rec1.receipts()
    assert [calls1[i]["max_tokens"] for i in range(2)] == [sent[i][1]["max_tokens"] for i in range(2)] == [256, 128]
    spans1 = [s for s in exporter.get_finished_spans() if "aq.call.index" in (s.attributes or {})]
    assert [s.attributes["aq.call.max_tokens"] for s in spans1] == [256, 128]

    # 2) Overrides applied with resolve(max_tokens=None), caller sends max_tokens=300.
    exporter.clear()
    sent.clear()
    base_no_max = {**BOTH, "max_tokens": None}
    r_none = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU,
                                      "strong_model_id": SONNET, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **base_no_max,
    )
    rec2 = CallReceipts()
    proxy2 = ant.stepdown_client(r_none, rec2, client=FakeAnthropicClient(sent=sent, script=[{}]))
    proxy2.messages.create(model=SONNET, max_tokens=300, messages=[{"role": "user", "content": "0"}])
    calls2 = rec2.receipts()
    assert calls2[0]["max_tokens"] == sent[0][1]["max_tokens"] == 300
    [span2] = [s for s in exporter.get_finished_spans() if "aq.call.index" in (s.attributes or {})]
    assert span2.attributes["aq.call.max_tokens"] == 300


def test_routed_calls_preserve_per_call_system_and_max_tokens(monkeypatch):
    exporter = _otel_exporter(monkeypatch)
    # 1) aq_overrides={"routing": ...} (no system_prompt / max_tokens override) keeps each call's own system & max_tokens.
    r_step = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU,
                                      "strong_model_id": SONNET, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **{**BOTH, "system_prompt": "STATIC AGENT PROMPT", "max_tokens": 1024},
    )
    sent: list[tuple[str, dict]] = []
    rec = CallReceipts()

    def run_multi(client, prompt):
        client.messages.create(model=SONNET, max_tokens=4096, system="Main context",
                               messages=[{"role": "user", "content": prompt}])
        client.messages.create(model=SONNET, max_tokens=200, system="Summarize.",
                               messages=[{"role": "user", "content": "sum"}])
        client.messages.create(model=SONNET, messages=[{"role": "user", "content": "no sys or max"}])
        return "done"

    res, rt = ant.strong_first_stepdown(r_step, rec, run_multi, "q",
                                        client=FakeAnthropicClient(sent=sent, script=[{}, {}, {}]))
    assert rt.model_id == HAIKU
    assert [(p.get("model"), p.get("system"), p.get("max_tokens"), "system" in p, "max_tokens" in p)
            for _, p in sent] == [
        (SONNET, "Main context", 4096, True, True),
        (HAIKU, "Summarize.", 200, True, True),
        (HAIKU, None, None, False, False),
    ]
    assert [c["max_tokens"] for c in rec.receipts()] == [4096, 200, None]
    spans = [s for s in exporter.get_finished_spans() if "aq.call.index" in (s.attributes or {})]
    assert [s.attributes.get("aq.call.max_tokens") for s in spans] == [4096, 200, None]

    # 2) cheap_first keeps each call's own system & max_tokens on both cheap and escalated strong steps.
    sent_cf: list[tuple[str, dict]] = []
    r_cf = resolve({"aq_overrides": {"routing": SETTING}}, env=ON,
                   **{**BOTH, "system_prompt": "STATIC AGENT PROMPT", "max_tokens": 1024})
    rec_cf = CallReceipts()

    def run_cf(client, prompt):
        client.messages.create(model=SONNET, max_tokens=300, system="Per-step prompt",
                               messages=[{"role": "user", "content": prompt}])
        return "low"

    ant.cheap_first(r_cf, rec_cf, run_cf, "q", {"confidence": lambda _: 0.2},
                    client=FakeAnthropicClient(sent=sent_cf, script=[{}, {}]))
    assert [(p.get("model"), p.get("system"), p.get("max_tokens")) for _, p in sent_cf] == [
        (HAIKU, "Per-step prompt", 300),
        (SONNET, "Per-step prompt", 300),
    ]
    assert [c["max_tokens"] for c in rec_cf.receipts()] == [300, 300]

    # 3) Production (own_routing, no aq_overrides) does not inject SYSTEM_PROMPT or max_tokens when omitted.
    sent_prod: list[tuple[str, dict]] = []
    own = Routing(HAIKU, SONNET, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=500)
    r_prod = resolve({}, env={}, **{**BOTH, "system_prompt": "STATIC AGENT PROMPT", "max_tokens": 1024, "routing": own})
    rec_prod = CallReceipts()
    proxy_prod = ant.stepdown_client(r_prod, rec_prod, client=FakeAnthropicClient(sent=sent_prod, script=[{}]))
    proxy_prod.messages.create(model=SONNET, messages=[{"role": "user", "content": "hi"}])
    assert "system" not in sent_prod[0][1] and "max_tokens" not in sent_prod[0][1]
    assert rec_prod.receipts()[0]["max_tokens"] is None


@pytest.mark.parametrize("use_factory", [False, True])
def test_with_options_and_copy_stay_routed_in_cheap_first_and_stepdown(use_factory):
    # 1) cheap_first: with_options and copy route both cheap and escalated strong calls and record receipts.
    r_cf = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BOTH)
    rec_cf = CallReceipts()
    sent_cf: list[tuple[str, dict]] = []
    extras_cf: list[dict] = []

    def factory_cf(settings, **extra):
        return FakeAnthropicClient(settings, sent=sent_cf, seen_extras=extras_cf, **extra)

    kw_cf = ({"client_factory": factory_cf} if use_factory
             else {"client": FakeAnthropicClient(sent=sent_cf, seen_extras=extras_cf)})

    def run_cf(client, prompt):
        opt = client.with_options(timeout=30)
        opt.messages.create(model=SONNET, max_tokens=200, messages=[{"role": "user", "content": prompt}])
        opt.copy(max_retries=1).beta.messages.create(model=SONNET, max_tokens=150,
                                                     messages=[{"role": "user", "content": "b"}])
        return "low"

    _, rt_cf = ant.cheap_first(r_cf, rec_cf, run_cf, "q", {"confidence": lambda _: 0.2}, **kw_cf)
    assert rt_cf.escalated is True and rt_cf.model_id == SONNET
    assert [(lbl, p["model"], p["max_tokens"]) for lbl, p in sent_cf] == [
        ("messages", HAIKU, 200),
        ("beta.messages", HAIKU, 150),
        ("messages", SONNET, 200),
        ("beta.messages", SONNET, 150),
    ]
    assert extras_cf == [{"timeout": 30}, {"timeout": 30, "max_retries": 1},
                         {"timeout": 30}, {"timeout": 30, "max_retries": 1}]
    assert [c["model_id"] for c in rec_cf.receipts()] == [HAIKU, HAIKU, SONNET, SONNET]

    # 2) strong_first_stepdown: with_options and copy share stepdown state and propagate options across step-down.
    r_sd = resolve(
        {"aq_overrides": {"routing": {"mode": "strong_first_stepdown", "cheap_model_id": HAIKU,
                                      "strong_model_id": SONNET, "stepdown": {"min_turn": 1, "max_prefix_tokens": 500}}}},
        env=ON, **BOTH,
    )
    rec_sd = CallReceipts()
    sent_sd: list[tuple[str, dict]] = []
    extras_sd: list[dict] = []

    def factory_sd(settings, **extra):
        return FakeAnthropicClient(settings, sent=sent_sd, seen_extras=extras_sd, **extra)

    kw_sd = ({"client_factory": factory_sd} if use_factory
             else {"client": FakeAnthropicClient(sent=sent_sd, seen_extras=extras_sd)})

    def run_sd(client, prompt):
        derived = client.with_options(timeout=30).copy(max_retries=2)
        derived.messages.create(model=SONNET, max_tokens=200, messages=[{"role": "user", "content": "0"}])
        derived.beta.messages.create(model=SONNET, max_tokens=150, messages=[{"role": "user", "content": "1"}])
        client.messages.create(model=SONNET, max_tokens=100, messages=[{"role": "user", "content": "2"}])
        return "ok"

    _, rt_sd = ant.strong_first_stepdown(r_sd, rec_sd, run_sd, "q", **kw_sd)
    assert rt_sd.stepdown_turn == 1 and rt_sd.model_id == HAIKU
    assert [(lbl, p["model"], p["max_tokens"]) for lbl, p in sent_sd] == [
        ("messages", SONNET, 200),
        ("beta.messages", HAIKU, 150),
        ("messages", HAIKU, 100),
    ]
    assert extras_sd == [{"timeout": 30, "max_retries": 2}, {"timeout": 30, "max_retries": 2}, {}]
    assert [(c["model_id"], c["routing_step"], c.get("stepdown_turn")) for c in rec_sd.receipts()] == [
        (SONNET, "strong_prefix", None),
        (HAIKU, "cheap_stepdown", 1),
        (HAIKU, "cheap_stepdown", 1),
    ]
