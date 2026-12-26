# Changelog

All notable changes to `@humax-os/sdk` are recorded here.

## 0.1.5

- **A finished Claude answer ends with status OK:** `wrapAnthropic()` and `modelCall()` now end the span with OpenTelemetry status OK when the stop reason is `end_turn` or `stop_sequence`, so Humax OS reads a request traced only by the wrapper as delivered. The same holds for a stream read to its end. Any other stop reason, such as `tool_use`, `pause_turn`, `refusal` or `max_tokens`, leaves the status unset, as before. So does a stream that was closed before its answer was complete, and a response the wrapper could not read. A call that failed still ends with ERROR, and a status that is already set is kept.
- **A block that ends normally ends with status OK:** `span()` and `traced()` now end their span with OpenTelemetry status OK when the block ends normally, as the Python SDK does, so Humax OS can read a request traced inside them as delivered. Before, the status stayed unset. A block that throws or rejects still ends with ERROR, and a status set inside the block is kept. The status stays unset when the block recorded an exception, holds a span of `span()` or `traced()` that failed, ended the span itself, or returned a generator, an async iterator or a stream.
- **"Not enough questions" in the task verdict:** When a share is at or above its level and only its 95% lower bound is under it, `humax-js gate` and `humax-js eval run --task` now print "below, not enough questions" instead of "below" for that row, its slice and the verdict. The exit code stays `1`. It needs a Humax OS server that sends `too_few_questions` with the verdict. With an older server the text stays as it was.

## 0.1.4

- **`init({ onlyOwnSpans: true })`:** Sends only the spans that this SDK and its Anthropic, OpenAI Agents and LangGraph helpers make, instead of every OpenTelemetry span of the process. `HUMAX_ONLY_OWN_SPANS` (or `AQ_ONLY_OWN_SPANS`) set to `1`, `true`, `yes` or `on` does the same. It also covers `spanProcessor()`. A span whose maker cannot be read is not sent. Other exporters on the same tracer provider still get every span. A later `init` without the option keeps the setting. Without it, nothing changes.

## 0.1.3

- **Tracing kill switch:** Setting `HUMAX_TRACING_DISABLED` (or legacy `AQ_TRACING_DISABLED`) to `1`, `true`, `yes`, or `on` (case-insensitive) cleanly skips OpenTelemetry exporter creation, background processor scheduling, span creation, framework instrumentation, Anthropic wrapper/call spans, feedback span writes, and network export across `init()`, `spanProcessor()`, `span()`, `traced()`, `instrument()`, `wrapAnthropic()`, `modelCall()`, `toolCall()`, `createSendFeedbackHandler()`, and `flush()` without altering application or model calls. Added `ENV_TRACING_DISABLED` and `isTracingDisabled()`.
- **Commit-bound CI gate:** `humax-js gate --experiment <id> --commit <sha>` now checks the experiment's recorded commit SHA case-insensitively (40- or 64-character hex) and sends `commit_sha` to the server's verdict endpoint. If the experiment ran on a different commit or has no recorded commit SHA, the gate exits with code `3` (cannot be judged) and a clear reason instead of passing or reporting below-bar. Without `--commit`, behavior is unchanged.
- **Client:** `Client.taskVerdict()` now accepts an optional `{ commitSha }` option and forwards `commit_sha` to the verdict endpoint when set.
- **`flush()` has a timeout:** `flush(timeoutMs = 10_000)` now resolves to `false` at its timeout, and the send goes on in the background. Before, it waited for as long as the send took. It now also waits for a send that was already under way, so `true` means that the server took every waiting span.
- **`init({ redact })`:** A function from text to text or `null` that covers the error texts of every span the SDK sends: the status text, and the message and stack trace of each exception. That includes the spans of other instrumented libraries in the process, and those sent by `spanProcessor()`. Attributes stay as they are. A later `init` without it keeps the function, and `null` turns it off. Without it, nothing changes.

## 0.1.2

- **Anthropic SDK from 0.80.0:** The package now installs next to `@anthropic-ai/sdk` 0.80.0 and later. The limit was 0.134.0, and npm refused the install on an older SDK. `messages.stream` also ends its span on those versions when a `connect` listener throws.

## 0.1.1

- **Anthropic tracing and SSE parsing:** Fixed span tracking without a registered OpenTelemetry context manager, ended spans on stream `connect` errors, pre-iteration aborts, `parse()`, `_thenUnwrap()`, and missing streamed bodies, preserved original wrap options when `beta.messages` is attached later, routed interleaved content block deltas by index, capped streaming SSE buffers and removed quadratic re-parsing, preserved SSE line-versus-chunk framing, and handled unstringifiable `ToolCall.result()` errors and non-iterable message content without setting `aq.redaction.failed`.
- **LangGraph, OpenAI Agents, and helpers:** Preserved `tags` and `metadata` when LangGraph creates a callback manager from scratch, stripped hidden `thinking` and `reasoning` blocks from `output.value`, guarded role lookups against prototype keys, fell back to `completion.usage` when `usage` has no token fields, counted Unicode code points in `checkPrompt()`, made `listDatasets` / `listScorers` / `getScorer` reject asynchronously when unconfigured, and kept explicit `version: 0` in `getDataset()`.
- **HTTP client and errors:** Scrubbed secrets (including opaque configured keys and grants) and capped error messages in `toError()`, rejected invalid header names, control characters, non-Latin-1 header values, invalid timeouts, and non-serializable bodies before retrying, canceled unconsumed retry response bodies, guarded `rows()` against invalid page sizes, repeated pages, non-array JSON, and huge pages, parsed strict RFC 9110 `Retry-After` HTTP-dates, and returned `undefined` for `205 Reset Content`.
- **Feedback sink and packaging:** Created `FileFeedbackSink` parent directories non-recursively while rejecting symlink ancestors, expanded secret scrubbing in `scrubText()`, added optional `zod` peer dependency and `./package.json` export, returned cloned feedback JSON schemas, snapshotted handler options, scoped `sessionCap` per caller `principal_id`, and avoided lone UTF-16 surrogates when truncating fields.
- **Evaluations, reports, and CLI:** Enforced safe integer bounds on `repeats`, `dataset-version`, and `allow-errors`, isolated per-run `leftOut` warning maps across concurrent `Eval.run()` calls, guarded non-stringifiable errors and throwing getters across `evals.ts`, `report.ts`, and `cli.ts`, cloned mutable task inputs and scorer arguments, rejected `gate --http-pr-check` on non-HTTP agents, bounded `--system-prompt-file` reads to regular files, improved `scorerTakesExpected()` scanning, stripped illegal XML 1.0 characters and ANSI escape sequences (and escaped `~` and `\r` in Markdown), guarded threshold metric lookups against prototype keys, percent-encoded IDs in `report.link()`, preserved fail-closed gating on malformed inputs, and isolated CLI report output failures while keeping `--json` `exit_code` aligned with the process exit code.

## 0.1.0

- Initial public release.
