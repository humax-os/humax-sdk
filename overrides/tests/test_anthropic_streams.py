"""Raw streams and content clipping of the Anthropic adapter. Needs no SDK and no OpenTelemetry."""
from __future__ import annotations

import asyncio
import json

import pytest

from humax_overrides import anthropic as adapter

EVENTS = [{"type": "message_start", "message": {"id": "msg_1", "model": "claude-test", "usage": {"input_tokens": 5}}},
          {"type": "content_block_start", "content_block": {"type": "text", "text": ""}},
          {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "travel"}},
          {"type": "message_stop"}]


class Call:
    """Stands in for the span of one model call: it records how the call ended."""

    def __init__(self) -> None:
        self.ended: list[tuple[str, dict]] = []
        self.failures: list[tuple[BaseException | None, dict | None, str | None]] = []

    def finish(self, message):
        self.ended.append(("finished", message))

    def fail(self, exc, message=None, error=None):
        self.ended.append(("failed", message))
        self.failures.append((exc, message, error))


def test_stopping_a_raw_stream_early_ends_the_span_without_an_error():
    call = Call()
    events = iter(adapter._Stream(iter(EVENTS), call))
    assert next(events)["type"] == "message_start"
    events.close()  # what leaving a for loop with break does
    [(how, message)] = call.ended
    assert how == "finished" and message["model"] == "claude-test"


def test_stopping_an_async_raw_stream_early_ends_the_span_without_an_error():
    call = Call()

    async def source():
        for event in EVENTS:
            yield event

    async def main():
        events = adapter._AsyncStream(source(), call).__aiter__()
        await events.__anext__()
        await events.aclose()

    asyncio.run(main())
    assert [how for how, _ in call.ended] == ["finished"]


def test_a_raw_stream_that_breaks_still_ends_the_span_with_the_error():
    call = Call()

    def source():
        yield EVENTS[0]
        raise RuntimeError("connection lost")

    with pytest.raises(RuntimeError):
        list(adapter._Stream(source(), call))
    assert [how for how, _ in call.ended] == ["failed"]


@pytest.mark.parametrize("limit", [0, 1, 20, 21, 22, 43, 44, 45, 66, 67, 500])
def test_clipping_drops_the_earliest_messages_and_keeps_all_that_fit(monkeypatch, limit):
    monkeypatch.setattr(adapter, "MAX_CONTENT_CHARS", limit)
    messages = [{"n": i, "text": "é" * (i % 3)} for i in range(6)]
    kept, clipped = adapter._clip(list(messages))
    size = len(json.dumps(kept, ensure_ascii=False, default=str))
    assert kept == messages[len(messages) - len(kept):] and clipped is (len(kept) < len(messages))
    assert not kept or size <= limit
    if clipped:
        # One more message would not have fitted.
        longer = messages[len(messages) - len(kept) - 1:]
        assert len(json.dumps(longer, ensure_ascii=False, default=str)) > limit


def test_stream_and_async_stream_fail_on_streamed_error_events():
    err_event = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    seq = [*EVENTS[:3], err_event]

    # Sync: full iteration
    call = Call()
    got = list(adapter._Stream(iter(seq), call))
    assert got[-1] == err_event
    assert [how for how, _ in call.ended] == ["failed"]
    assert call.failures == [(None, call.ended[0][1], "overloaded_error")]
    assert call.ended[0][1]["content"][0]["text"] == "travel"

    # Sync: __next__ until StopIteration
    call_next = Call()
    stream = adapter._Stream(iter(seq), call_next)
    seen = []
    while True:
        try:
            seen.append(next(stream))
        except StopIteration:
            break
    assert len(seen) == len(seq)
    assert [how for how, _ in call_next.ended] == ["failed"]
    assert call_next.failures[0][2] == "overloaded_error"

    # Sync: break immediately after error event (GeneratorExit)
    call_break = Call()
    for ev in adapter._Stream(iter([*seq, EVENTS[-1]]), call_break):
        if ev["type"] == "error":
            break
    assert [how for how, _ in call_break.ended] == ["failed"]
    assert call_break.failures[0][2] == "overloaded_error"

    # Async: full iteration, __anext__, and early break
    async def run_async():
        async def source(items):
            for item in items:
                yield item

        c_iter = Call()
        got_async = [ev async for ev in adapter._AsyncStream(source(seq), c_iter)]
        assert got_async[-1] == err_event

        c_next = Call()
        astream = adapter._AsyncStream(source(seq), c_next)
        while True:
            try:
                await astream.__anext__()
            except StopAsyncIteration:
                break

        c_break = Call()
        agen = adapter._AsyncStream(source([*seq, EVENTS[-1]]), c_break).__aiter__()
        while True:
            ev = await agen.__anext__()
            if ev["type"] == "error":
                await agen.aclose()
                break

        return c_iter, c_next, c_break

    c_iter, c_next, c_break = asyncio.run(run_async())
    for c in (c_iter, c_next, c_break):
        assert [how for how, _ in c.ended] == ["failed"]
        assert c.failures[0][0] is None and c.failures[0][2] == "overloaded_error"


def test_stream_and_async_stream_context_manager_records_with_block_exceptions():
    class ClosableSync:
        def __init__(self, items):
            self._it = iter(items)
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._it)

        def close(self):
            self.closed = True

    class ClosableAsync:
        def __init__(self, items):
            self._items = list(items)
            self._idx = 0
            self.closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._idx >= len(self._items):
                raise StopAsyncIteration
            item = self._items[self._idx]
            self._idx += 1
            return item

        async def close(self):
            self.closed = True

    # Sync: exception raised before iterating
    call_before = Call()
    inner_before = ClosableSync(EVENTS)
    with pytest.raises(ValueError, match="before"):
        with adapter._Stream(inner_before, call_before):
            raise ValueError("before")
    assert inner_before.closed is True
    assert [how for how, _ in call_before.ended] == ["failed"]
    assert isinstance(call_before.failures[0][0], ValueError)

    # Sync: exception raised mid-loop inside `with` (must not be masked by GeneratorExit!)
    call_mid = Call()
    inner_mid = ClosableSync(EVENTS)
    with pytest.raises(RuntimeError, match="mid-loop"):
        with adapter._Stream(inner_mid, call_mid) as stream:
            for ev in stream:
                if ev["type"] == "content_block_delta":
                    raise RuntimeError("mid-loop")
    assert inner_mid.closed is True
    assert [how for how, _ in call_mid.ended] == ["failed"]
    assert isinstance(call_mid.failures[0][0], RuntimeError)
    assert call_mid.ended[0][1]["content"][0]["text"] == "travel"

    # Sync: normal early break inside `with` still finishes as OK
    call_ok = Call()
    inner_ok = ClosableSync(EVENTS)
    with adapter._Stream(inner_ok, call_ok) as stream:
        for ev in stream:
            if ev["type"] == "message_start":
                break
    assert inner_ok.closed is True
    assert [how for how, _ in call_ok.ended] == ["finished"]

    # Async: exception before iterating, mid-loop, and clean early break
    async def run_async():
        c_before = Call()
        a_before = ClosableAsync(EVENTS)
        with pytest.raises(ValueError, match="async-before"):
            async with adapter._AsyncStream(a_before, c_before):
                raise ValueError("async-before")

        c_mid = Call()
        a_mid = ClosableAsync(EVENTS)
        with pytest.raises(RuntimeError, match="async-mid"):
            async with adapter._AsyncStream(a_mid, c_mid) as astream:
                async for ev in astream:
                    if ev["type"] == "content_block_delta":
                        raise RuntimeError("async-mid")

        c_ok = Call()
        a_ok = ClosableAsync(EVENTS)
        async with adapter._AsyncStream(a_ok, c_ok) as astream:
            async for ev in astream:
                if ev["type"] == "message_start":
                    break

        return (c_before, a_before), (c_mid, a_mid), (c_ok, a_ok)

    (c_before, a_before), (c_mid, a_mid), (c_ok, a_ok) = asyncio.run(run_async())
    assert a_before.closed and [how for how, _ in c_before.ended] == ["failed"]
    assert isinstance(c_before.failures[0][0], ValueError)
    assert a_mid.closed and [how for how, _ in c_mid.ended] == ["failed"]
    assert isinstance(c_mid.failures[0][0], RuntimeError)
    assert c_mid.ended[0][1]["content"][0]["text"] == "travel"
    assert a_ok.closed and [how for how, _ in c_ok.ended] == ["finished"]


def test_stream_and_async_stream_nested_with_and_explicit_close_inside_with():
    class ClosableSync:
        def __init__(self, items):
            self._it = iter(items)
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            if self.closed:
                raise RuntimeError("closed prematurely")
            return next(self._it)

        def close(self):
            self.closed = True

    class ClosableAsync:
        def __init__(self, items):
            self._items = list(items)
            self._idx = 0
            self.closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.closed:
                raise RuntimeError("closed prematurely")
            if self._idx >= len(self._items):
                raise StopAsyncIteration
            item = self._items[self._idx]
            self._idx += 1
            return item

        async def close(self):
            self.closed = True

    # Sync: nested `with` keeps inner open and lets outer continue iterating.
    c_cont = Call()
    inner_cont = ClosableSync(EVENTS)
    with adapter._Stream(inner_cont, c_cont) as outer:
        with outer as inner:
            assert next(inner)["type"] == "message_start"
        assert inner_cont.closed is False
        assert c_cont.ended == []
        rest = list(outer)
        assert [ev["type"] for ev in rest] == ["content_block_start", "content_block_delta", "message_stop"]
    assert inner_cont.closed is True
    assert [how for how, _ in c_cont.ended] == ["finished"]
    assert c_cont.ended[0][1]["content"][0]["text"] == "travel"

    # Sync: nested `with` where outer raises after inner exits records outer failure.
    c_outer_err = Call()
    inner_outer_err = ClosableSync(EVENTS)
    with pytest.raises(RuntimeError, match="outer boom"):
        with adapter._Stream(inner_outer_err, c_outer_err) as outer:
            with outer:
                assert next(outer)["type"] == "message_start"
            assert c_outer_err.ended == []
            raise RuntimeError("outer boom")
    assert inner_outer_err.closed is True
    assert [how for how, _ in c_outer_err.ended] == ["failed"]
    assert isinstance(c_outer_err.failures[0][0], RuntimeError)

    # Sync: explicit `stream.close()` inside `with` before raising still records failure on `__exit__`.
    c_close_err = Call()
    inner_close_err = ClosableSync(EVENTS)
    with pytest.raises(ValueError, match="after close"):
        with adapter._Stream(inner_close_err, c_close_err) as stream:
            assert next(stream)["type"] == "message_start"
            stream.close()
            assert inner_close_err.closed is True
            assert c_close_err.ended == []
            raise ValueError("after close")
    assert [how for how, _ in c_close_err.ended] == ["failed"]
    assert isinstance(c_close_err.failures[0][0], ValueError)

    # Async: same three scenarios (nested continue, nested outer raise, close() inside async with before raise).
    async def run_async():
        ac_cont = Call()
        ai_cont = ClosableAsync(EVENTS)
        async with adapter._AsyncStream(ai_cont, ac_cont) as outer:
            async with outer as inner:
                assert (await inner.__anext__())["type"] == "message_start"
            assert ai_cont.closed is False
            assert ac_cont.ended == []
            rest = [ev async for ev in outer]
            assert [ev["type"] for ev in rest] == ["content_block_start", "content_block_delta", "message_stop"]

        ac_outer = Call()
        ai_outer = ClosableAsync(EVENTS)
        with pytest.raises(RuntimeError, match="async outer boom"):
            async with adapter._AsyncStream(ai_outer, ac_outer) as outer:
                async with outer:
                    assert (await outer.__anext__())["type"] == "message_start"
                assert ac_outer.ended == []
                raise RuntimeError("async outer boom")

        ac_close = Call()
        ai_close = ClosableAsync(EVENTS)
        with pytest.raises(ValueError, match="async after close"):
            async with adapter._AsyncStream(ai_close, ac_close) as astream:
                assert (await astream.__anext__())["type"] == "message_start"
                await astream.close()
                assert ai_close.closed is True
                assert ac_close.ended == []
                raise ValueError("async after close")

        return (ac_cont, ai_cont), (ac_outer, ai_outer), (ac_close, ai_close)

    (ac_cont, ai_cont), (ac_outer, ai_outer), (ac_close, ai_close) = asyncio.run(run_async())
    assert ai_cont.closed and [how for how, _ in ac_cont.ended] == ["finished"]
    assert ac_cont.ended[0][1]["content"][0]["text"] == "travel"
    assert ai_outer.closed and [how for how, _ in ac_outer.ended] == ["failed"]
    assert isinstance(ac_outer.failures[0][0], RuntimeError)
    assert ai_close.closed and [how for how, _ in ac_close.ended] == ["failed"]
    assert isinstance(ac_close.failures[0][0], ValueError)


def test_accumulator_respects_index_accumulates_thinking_and_preserves_stop_reason():
    acc = adapter._Accumulator()
    # Out-of-bounds delta before any content_block_start must not crash.
    acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ignored"}})
    acc.add({"type": "message_start", "message": {"id": "msg_t", "model": "claude-sonnet-4-6",
                                                  "usage": {"input_tokens": 10}}})
    # Out-of-order block starts: index 1 (text) before index 0 (thinking), plus index 2 (tool_use).
    acc.add({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}})
    acc.add({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}})
    acc.add({"type": "content_block_start", "index": 2,
             "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}})

    # Interleaved deltas across indices plus invalid/out-of-bounds indices (ignored safely).
    acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Step 1. "}})
    acc.add({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hello "}})
    acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Step 2."}})
    acc.add({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig_a"}})
    acc.add({"type": "content_block_delta", "index": 2,
             "delta": {"type": "input_json_delta", "partial_json": '{"id": '}})
    acc.add({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "world!"}})
    acc.add({"type": "content_block_delta", "index": 2,
             "delta": {"type": "input_json_delta", "partial_json": '"42"}'}})
    acc.add({"type": "content_block_delta", "index": 99, "delta": {"type": "text_delta", "text": "oob"}})
    acc.add({"type": "content_block_delta", "index": -1, "delta": {"type": "text_delta", "text": "neg"}})
    acc.add({"type": "content_block_delta", "index": True, "delta": {"type": "text_delta", "text": "bool"}})

    # First message_delta sets stop_reason; trailing usage-only message_delta with stop_reason=None must not clobber it.
    acc.add({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
             "usage": {"output_tokens": 25}})
    acc.add({"type": "message_delta", "delta": {"stop_reason": None}, "usage": {"output_tokens": 30}})
    acc.add({"type": "message_delta", "usage": {"output_tokens": 35}})

    msg = acc.result()
    assert msg["id"] == "msg_t" and msg["model"] == "claude-sonnet-4-6"
    assert msg["stop_reason"] == "tool_use"
    assert msg["usage"] == {"input_tokens": 10, "output_tokens": 35}
    assert msg["content"] == [
        {"type": "thinking", "thinking": "Step 1. Step 2.", "signature": "sig_a"},
        {"type": "text", "text": "Hello world!"},
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"id": "42"}},
    ]
