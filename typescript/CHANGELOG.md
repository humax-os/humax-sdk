# Changelog

All notable changes to `@humax-os/sdk` are recorded here.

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
