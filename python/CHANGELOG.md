# Changelog

All notable changes to `humax-sdk` are recorded here.

## 0.1.3

- **Tracing kill switch:** Setting `HUMAX_TRACING_DISABLED` (or legacy `AQ_TRACING_DISABLED`) to `1`, `true`, `yes`, or `on` (case-insensitive) cleanly skips OpenTelemetry exporter creation, background processor scheduling, span creation, framework instrumentation, feedback span writes, and network export across `init()`, `setup()`, `span()`, `trace()`, `instrument()`, `model_call()`, `tool_call()`, `send_feedback_handler()`, `MCPServer`, and `flush()` without altering application or model calls. Added `ENV_TRACING_DISABLED` and `tracing_disabled()`.
- **Commit-bound CI gate:** `humax gate --experiment <id> --commit <sha>` now checks the experiment's recorded commit SHA case-insensitively (40- or 64-character hex) and sends `commit_sha` to the server's verdict endpoint. If the experiment ran on a different commit or has no recorded commit SHA, the gate exits with code `3` (cannot be judged) and a clear reason instead of passing or reporting below-bar. Without `--commit`, behavior is unchanged.
- **Client:** `Client.task_verdict()` now accepts an optional `commit_sha` keyword argument.
- **`flush()` keeps its timeout:** `flush(timeout_ms)` now returns at its timeout, and the send goes on in the background. Before, a slow or unreachable server held the caller for as long as the send took, whatever the timeout. It now returns `False` when a span was not sent: the time ran out, or the server refused the spans or could not be reached. Before, it could return `True` in these cases. It no longer raises when a span processor raises.
- **`init(redact=...)`:** A function from text to text or `None` that covers the error texts of every span the SDK sends: the status text, and the message and stack trace of each exception. That includes the spans of other instrumented libraries in the process. Attributes stay as they are. A later `init` without it keeps the function, and `None` turns it off. Without it, nothing changes.

## 0.1.2

- **Clearer errors for bad settings:** `Eval`, `get_dataset()`, `humax eval run` and `humax gate` now stop with a clear error when `repeats` or the dataset version is below `1`, or when `allow_errors` is below `0`. The CLI exits with code `2` in these cases. Before, a version of `0` fell back to the baseline or latest version. Bad timeouts, header values and request bodies now also raise `HumaxError`.
- **Safer client:** Error details from the server are now cleaned of keys and kept short. `Client.rows()` stops with an error when pages do not advance. `Retry-After` dates are now understood. A `205` response now returns `None` instead of raising an error.
- **Safer feedback files:** Feedback and knowledge flag files are no longer written through a symlinked folder. These writes now raise `OSError`. `scrub_text()` removes more kinds of keys and passwords, including URL passwords that contain `@`.
- **Separate runs stay separate:** Each `Eval.run()`, `Eval.rejudge()` and `Eval.judge_written()` call now keeps its own warnings and scorer state. Inputs are copied before each call, so a task that changes its input no longer affects the next repeat. `TOOL_DESCRIPTOR` now returns a fresh copy each time.
- **Reports:** JUnit XML, Markdown and `report.link()` now handle unusual characters safely. `report.link()` also percent-encodes IDs. Reports with broken fields no longer crash, and gate checks treat them as `UNJUDGED`.
- **CLI:** `humax gate --http-pr-check` now rejects agents that are not HTTP before the run starts. `--system-prompt-file` must be a regular UTF-8 file of at most 201,024 bytes. If writing one output fails, the other outputs are still written and an otherwise passing run exits with code `3`. In `humax gate --experiment`, agent, `--http-pr-check` and dataset validation errors now exit with code `2` instead of `3`.

## 0.1.1

- **Gate checks:** Return `UNJUDGED` (exit code 3) when a comparison verdict is missing or unrecognized, when `adopt_waits_for` is neither `None` nor a list (and guard iteration when formatting task lines and JUnit XML), or when a slice has no compared scorers. Undetectable slices with an empty scorer list remain unchanged.
- **Tracing re-initialization and shutdown:** Calling `init()` or `setup()` with a different endpoint or API key now replaces the previous exporter behind a single per-provider span processor and shuts the old processor down, instead of adding a second exporter. External replacement of the global tracer provider and direct `provider.shutdown()` calls are detected so a later `init()` creates a fresh exporter. Added `shutdown()`, and moved `set_config()` after `setup()` in `init()` so a failed `setup()` leaves the previous configuration intact.
- **URL path encoding:** Percent-encoded every interpolated ID path segment and rejected non-strings, empty strings, `.`, `..`, and ASCII control characters across `Client`, `Eval.rejudge`, and `Eval.judge_written`.
- **Optional overrides install hint:** Updated the missing-package hint for `model_call` and `tool_call` to suggest `pip install "humax-overrides>=0.1.1"`.

## 0.1.0

- Initial public release.
