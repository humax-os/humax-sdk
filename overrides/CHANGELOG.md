# Changelog

All notable changes to `humax-overrides` are recorded here.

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
