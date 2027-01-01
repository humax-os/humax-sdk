# Changelog

All notable changes to `humax-overrides` are recorded here.

## 0.1.4

- **Reasoning effort on the newest Claude models:** `reasoning_effort` now works for Claude Sonnet 5.6, Opus 5.6, Fable 5.2 and Mythos 5.2, by their Bedrock names, and by their Claude API and Vertex AI names with `provider="anthropic"` or the Anthropic wrapper. Before, it was refused with "does not support reasoning_effort".
- **Fail-open transports:** Removed the undocumented attribute `core.last_route`. `on_route` and `get_route_metadata()` give the same event.

## 0.1.3

- **Tracing kill switch:** Setting `HUMAX_TRACING_DISABLED` (or legacy `AQ_TRACING_DISABLED`) to `1`, `true`, `yes`, or `on` (case-insensitive) skips OpenTelemetry span creation and span attribute writes across `anthropic.wrap()`, `anthropic.run()`, `model_call()`, `tool_call()`, `CallReceipts`, `record_span_attributes()`, `Skill.load()`, `fail_open`, `openai_agents`, and `strands` without altering calls, routing, or receipts. Added `ENV_TRACING_DISABLED` and `tracing_disabled()`.
- **A finished Claude answer ends with status OK:** `anthropic.wrap()` and `model_call()` now end the span with OpenTelemetry status OK when the stop reason is `end_turn` or `stop_sequence`, so Humax OS reads a request traced only by the wrapper as delivered. The same holds for a stream read to its end and for a batch result that succeeded. Any other stop reason, such as `tool_use`, `pause_turn`, `refusal` or `max_tokens`, leaves the status unset, as before. So does a stream that was closed before its answer was complete or that broke off, and a response the wrapper could not read. A call that raised still ends with ERROR, and a status that is already set is kept.

## 0.1.2

- **HTTPX 2 fail-open support:** `wrap_fail_open`, `FailOpenTransport`, and `AsyncFailOpenTransport` now work with `httpx2` alongside `httpx` 0.x (including newer sync and async `anthropic` and `openai` clients), while keeping `humax-overrides` zero-dependency.
- **Anthropic adapter hardening:** Guarded call completion, stream cleanup, `ToolCall` spans, redaction return types, and batch failure spans so errors never leave spans open or leak raw values. Added `aclose()` on async streams, proxied `batches.with_streaming_response` and read-only `beta` / `with_raw_response` / `with_streaming_response` wrappers, tapped `iter_raw` / `aiter_raw`, cleared `_ChosenIds` on span-start failure, handled empty or non-object `event: error` frames, capped streaming SSE buffers and accumulator memory with separate budgets for recorded and ignored text, removed quadratic SSE re-parsing, preserved SSE line-versus-chunk framing, recorded `Run.last` on batch submission, materialized nested content iterators without mutating caller containers, and captured the starting `Run` before async batch calls.
- **OpenAI Agents adapter hardening:** Fixed receipt deduplication for empty-output streams (including missing and sentinel IDs, mapping events, atomic marker cleanup, and leak-free pending-call tracking), preserved upstream stream exceptions during close or recording, stopped re-iteration after close or failed start, validated `requests` and mapping usage counts, checked inherited node reasoning effort in `resolve_for_agent`, awaited async accept checks in `cheap_first`, and checked `AQ_NON_PRODUCTION` and stamped `aq.describe` before inspecting agent objects in `describe_agent`.
- **LangGraph adapter hardening:** Rejected extra keyword arguments that collide with resolved model settings, fixed fallback usage and multi-prompt `LLMResult` token summing, scoped cached-input masking per prompt and to the final retry attempt, prevented later zero-token deltas from overwriting positive counts or aborted streams from recording partial usage, proxied `generate` / `agenerate` and derivation methods, copied `CallbackManager` instances instead of unpacking them, preserved upstream stream errors on close failure, fixed concurrent `StepdownModel` turn monotonicity and in-flight gating, blocked iteration after close, rejected async graph callables in sync routing helpers, and deep-copied `additional_request_fields`.
- **Deferred receipt draining:** `cheap_first` now drains deferred stream receipts and spans across the OpenAI Agents, LangGraph, and Strands adapters before checking, escalating, or returning.

## 0.1.1

### Security and isolation
- **Anthropic `run()` exception recording:** Disabled default OpenTelemetry exception message and stack trace capture on the `invoke_agent` span. By default only `exception.type` is recorded. Added an optional `redact` argument to `run()` to record redacted exception messages and stack traces when provided.
- **Anthropic routed client clones:** Preserved merged client configuration (including `redact` and `tracer_provider`) across `.with_options()` and `.copy()` on `_RoutedClient` and `StepdownClient`, including read-only and custom client wrappers, while still allowing auto-detected `provider` and `region` to refresh.
- **Anthropic `wrap()` configuration snapshots:** Passed the frozen `allowed_models` set and a snapshot derived from validated fingerprint attributes into `copy()` and `with_options()` closures so post-wrap mutations or exhausted generators do not change derived clients.
- **Anthropic stream run binding:** Bound `_Call` to the `Run` active at call start so deferred or interleaved streams write receipts and override status to their starting run rather than the run active at completion.
- **Fail-open proxy base URL check:** Required an absolute `http://` or `https://` `client.base_url` or `direct_base_url` string in `wrap_fail_open`, `FailOpenTransport`, and `AsyncFailOpenTransport` when a proxy is active, snapshotting proxy environment variables once and preventing unrelated hosts from being routed to the proxy. Added documentation for `wrap_fail_open` (including the current `httpx2` limitation) to `README.md`.
- **Production flag gating order:** Checked `AQ_NON_PRODUCTION` before validating `isinstance(raw, Mapping)` in `resolve()` so non-object `aq_overrides` values are ignored rather than raising `OverrideError` when overrides are disabled.

### Reliability and streaming
- **Anthropic SDK sentinels and generators:** Passed `NOT_GIVEN` and `omit` sentinels through unchanged (including in `_not_recorded` `tool_result` blocks) and materialized top-level generator or iterator `system` and `messages` values once before resolving overrides, building spans, or calling the SDK (including `model_call` and `messages.batches.create`).
- **Lock-free stream finalizers:** Added a lock-free deferred queue and serialized drain (`CallReceipts._defer` / `_drain`) with a strict lock order so `__del__` in `openai_agents`, `langgraph`, and `strands` stream proxies never acquires locks, preventing self-deadlocks during garbage collection and AB-BA deadlocks across shared `CallReceipts`. Deferred `langgraph._SyncStream` inner close inside the same queue and preserved `StopIteration` / `StopAsyncIteration` on re-iteration of exhausted or closed streams.
- **Deferred OpenTelemetry context capture:** Captured the active OpenTelemetry context at stream start in `openai_agents`, `langgraph`, and `strands` (when no span was captured) so deferred `aq.model_call` spans attach to their starting trace context (or stay root spans).
- **Immediate OpenAI Agents stream completion:** Recorded the receipt and deduplication marker as soon as `response.completed` arrives in `openai_agents._AsyncStream`.

## 0.1.0

- Initial public release.
