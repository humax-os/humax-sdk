"""Stream and structured_output lifecycle tests for humax_overrides.strands.

Runs with or without the optional ``strands`` package installed by stubbing
``strands.models.Model`` when absent.
"""
from __future__ import annotations

import asyncio
from contextlib import aclosing
import sys
import types

import pytest

from humax_overrides import ENV_FLAG, CallReceipts, resolve, respond
import humax_overrides.strands as st

ON = {ENV_FLAG: "true"}
LITE, PRO, MICRO = "eu.amazon.nova-lite-v1:0", "eu.amazon.nova-pro-v1:0", "eu.amazon.nova-micro-v1:0"
ALLOWED = [LITE, PRO, MICRO]
BOTH = {
    "system_prompt": "p",
    "model_id": LITE,
    "allowed_models": ALLOWED,
    "max_tokens": 512,
    "accept_checks": ["confidence"],
    "routing_modes": ["cheap_first", "strong_first_stepdown"],
}


@pytest.fixture
def strands_model_base(monkeypatch):
    try:
        from strands.models import Model
        return Model
    except ImportError:
        class _StubModel:
            pass

        pkg = types.ModuleType("strands")
        models_mod = types.ModuleType("strands.models")
        models_mod.Model = _StubModel
        pkg.models = models_mod
        monkeypatch.setitem(sys.modules, "strands", pkg)
        monkeypatch.setitem(sys.modules, "strands.models", models_mod)
        return _StubModel


def _make_tracking_model_cls(model_base, closed_log, stream_queue, structured_queue):
    class TrackingBedrock(model_base):
        def __init__(self, **kwargs):
            self.config = dict(kwargs)

        def update_config(self, **model_config):
            self.config.update(model_config)

        def get_config(self):
            return self.config

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            tag, events = stream_queue.pop(0)
            try:
                for ev in events:
                    if isinstance(ev, BaseException):
                        raise ev
                    yield ev
            finally:
                closed_log.append(f"stream:{tag}")

        async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
            tag, events = structured_queue.pop(0)
            try:
                for ev in events:
                    if isinstance(ev, BaseException):
                        raise ev
                    yield ev
            finally:
                closed_log.append(f"structured:{tag}")

    return TrackingBedrock


def _stepdown_resolved():
    return resolve(
        {"aq_overrides": {"routing": {
            "mode": "strong_first_stepdown",
            "cheap_model_id": MICRO,
            "strong_model_id": PRO,
            "stepdown": {"min_turn": 1, "max_prefix_tokens": 500},
        }}},
        env=ON,
        **BOTH,
    )


def test_strands_stream_early_break_and_midstream_error_record_receipts_and_close_inner(strands_model_base):
    closed_log: list[str] = []
    stream_queue = [
        # Call 0: normal completion with small tokens (would allow stepdown on call 1 if call 1 were dropped).
        ("ok0", [
            {"messageStart": {"role": "assistant"}},
            {"metadata": {"usage": {"inputTokens": 20, "outputTokens": 10}}},
        ]),
        # Call 1: early break with aclosing -> must close inner and record (None, None).
        ("early-aclosing", [
            {"messageStart": {"role": "assistant"}},
            {"metadata": {"usage": {"inputTokens": 20, "outputTokens": 10}}},
        ]),
        # Call 2: mid-stream error after yielding first event -> must close inner and record (None, None).
        ("mid-err", [
            {"messageStart": {"role": "assistant"}},
            RuntimeError("stream cut"),
        ]),
        # Pre-chunk connection error -> must close inner and NOT record a receipt.
        ("pre-err", [
            RuntimeError("connect error"),
        ]),
        # Call 3: bare break without aclosing -> must record via __del__ before call 4 runs.
        ("bare-break", [
            {"messageStart": {"role": "assistant"}},
            {"metadata": {"usage": {"inputTokens": 20, "outputTokens": 10}}},
        ]),
        # Call 4: normal completion; must see unknown_tokens from call 3 (not stale tokens).
        ("ok4", [
            {"messageStart": {"role": "assistant"}},
            {"metadata": {"usage": {"inputTokens": 15, "outputTokens": 5}}},
        ]),
    ]
    model_cls = _make_tracking_model_cls(strands_model_base, closed_log, stream_queue, [])
    resolved = _stepdown_resolved()
    receipts = CallReceipts()

    def build_agent(model):
        def run(prompt):
            async def drive():
                async for _ in model.stream([prompt]):
                    pass
                # Stepdown is allowed on call 1 because call 0 had 30 <= 500 tokens!
                async with aclosing(model.stream([prompt])) as s:
                    async for _ in s:
                        break
                with pytest.raises(RuntimeError, match="stream cut"):
                    async for _ in model.stream([prompt]):
                        pass
                with pytest.raises(RuntimeError, match="connect error"):
                    async for _ in model.stream([prompt]):
                        pass
                unused = model.stream([prompt])
                await unused.aclose()
                async for _ in model.stream([prompt]):
                    break
                async for _ in model.stream([prompt]):
                    pass
                return "done"

            return asyncio.run(drive())

        return run

    result, routed = st.strong_first_stepdown(resolved, receipts, build_agent, "q", model_class=model_cls)
    out = respond(result, resolved, calls=receipts, routed=routed)
    assert out["result"] == "done"
    assert "stream:early-aclosing" in closed_log
    assert "stream:mid-err" in closed_log
    assert "stream:pre-err" in closed_log
    # Call 0 (PRO, 20, 10) -> Call 1 stepped down to MICRO, early break records (None, None) and latches stepdown_turn=1.
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"])
            for c in out["aq"]["calls"]] == [
        (0, PRO, 20, 10, "strong_prefix"),
        (1, MICRO, None, None, "cheap_stepdown"),
        (2, MICRO, None, None, "cheap_stepdown"),
        (3, MICRO, None, None, "cheap_stepdown"),
        (4, MICRO, 15, 5, "cheap_stepdown"),
    ]


def test_strands_stepdown_sees_unknown_tokens_after_stream_or_structured_early_break_and_error(strands_model_base):
    # Specifically test when call 0 (strong) breaks early or errors mid-stream:
    # Call 1 MUST stay strong with stepdown_reason="unknown_tokens" (NOT see stale tokens or miss call 0).
    for kind in ("stream", "structured_output"):
        for failure in ("aclosing_break", "bare_break", "mid_error"):
            closed_log: list[str] = []
            first_events = (
                [{"messageStart": {"role": "assistant"}}, RuntimeError("boom")]
                if failure == "mid_error"
                else [{"messageStart": {"role": "assistant"}}, {"metadata": {"usage": {"inputTokens": 20, "outputTokens": 5}}}]
            )
            stream_q = [("c0", first_events)] if kind == "stream" else []
            struct_q = [("c0", first_events)] if kind == "structured_output" else []
            stream_q.append(("c1", [
                {"messageStart": {"role": "assistant"}},
                {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 5}}},
            ]))
            model_cls = _make_tracking_model_cls(strands_model_base, closed_log, stream_q, struct_q)
            resolved = _stepdown_resolved()
            receipts = CallReceipts()

            def build_agent(model):
                def run(prompt):
                    async def drive():
                        call_stream = (
                            model.stream([prompt])
                            if kind == "stream"
                            else model.structured_output(dict, prompt)
                        )
                        if failure == "aclosing_break":
                            async with aclosing(call_stream) as s:
                                async for _ in s:
                                    break
                        elif failure == "bare_break":
                            async for _ in call_stream:
                                break
                            del call_stream
                        else:
                            with pytest.raises(RuntimeError, match="boom"):
                                async for _ in call_stream:
                                    pass
                        # Call 1 must see call 0's (None, None) receipt -> stays strong with unknown_tokens!
                        async for _ in model.stream([prompt]):
                            pass
                        return "ok"

                    return asyncio.run(drive())

                return run

            result, routed = st.strong_first_stepdown(resolved, receipts, build_agent, "q", model_class=model_cls)
            out = respond(result, resolved, calls=receipts, routed=routed)
            assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"], c["routing_step"],
                     c.get("stepdown_reason")) for c in out["aq"]["calls"]] == [
                (0, PRO, None, None, "strong_prefix", "min_turn"),
                (1, PRO, 10, 5, "strong_prefix", "unknown_tokens"),
            ], f"failed for {kind}/{failure}"
            assert out["aq"]["routing"]["stepdown_turn"] is None
            if failure in ("aclosing_break", "mid_error"):
                expected_tag = f"{'stream' if kind == 'stream' else 'structured'}:c0"
                assert expected_tag in closed_log


def test_strands_structured_output_pre_error_and_unopened_close_do_not_record(strands_model_base):
    closed_log: list[str] = []
    struct_q = [
        ("pre-err", [RuntimeError("connect error")]),
        ("ok", [{"output": {"answer": "ok"}}]),
    ]
    model_cls = _make_tracking_model_cls(strands_model_base, closed_log, [], struct_q)
    resolved = _stepdown_resolved()
    receipts = CallReceipts()
    wrapped = st.receipt_model(model_cls(model_id=PRO), receipts, "agent", resolved.routed_settings(PRO))

    async def drive():
        with pytest.raises(RuntimeError, match="connect error"):
            async for _ in wrapped.structured_output(dict, "q"):
                pass
        unused = wrapped.structured_output(dict, "q")
        await unused.aclose()
        async with wrapped.structured_output(dict, "q") as s:
            events = [ev async for ev in s]
        await s.aclose()  # second close must be a no-op (single-shot)
        return events

    events = asyncio.run(drive())
    assert events == [{"output": {"answer": "ok"}}]
    assert closed_log == ["structured:pre-err", "structured:ok"]
    assert [(c["index"], c["model_id"], c["tokens_in"], c["tokens_out"]) for c in receipts.receipts()] == [
        (0, PRO, None, None),
    ]
