# Changelog

All notable changes to `humax-sdk` are recorded here.

## Unreleased

- **"Not enough questions" in the task verdict:** When a share is at or above its level and only its 95% lower bound is under it, `humax gate` and `humax eval run --task` now print "below, not enough questions" instead of "below" for that row, its slice and the verdict. The exit code stays `1`. It needs a Humax OS server that sends `too_few_questions` with the verdict. With an older server the text stays as it was.

## 0.1.4

- **`init(only_own_spans=True)`:** Sends only the spans that `humax_sdk` and `humax_overrides` make, instead of every OpenTelemetry span of the process. `HUMAX_ONLY_OWN_SPANS` (or `AQ_ONLY_OWN_SPANS`) set to `1`, `true`, `yes` or `on` does the same. The framework spans of `instrument()` are left out too, because OpenInference makes them. A span whose maker cannot be read is not sent. Other exporters on the same tracer provider still get every span. A later `init` without the argument keeps the setting. Without it, nothing changes.
- **Issues and proposals in `humax mcp`:** `list_issues` and `get_issue` read one agent's issues. `propose_alert`, `propose_pattern`, `propose_discovery_budget` and `propose_investigation` ask for a change that a signed-in person accepts or refuses in Humax OS. The key needs the new scopes `issues:read` and `proposals:write`. `--read-only` leaves the proposal tools out. They need a Humax OS server that has the issue and proposal routes.
- **Refused fields are named:** When Humax OS refuses a request because fields are missing or not valid, the error now names up to five of them, each with the reason. `humax mcp` shows the same text.
- **Lists stay lists on a span:** `span()` and `trace()` now send a list of texts, numbers or booleans as a list. Before, it became Python text, so Humax OS could not read `gen_ai.response.finish_reasons` set this way and did not notice an answer that was cut off. A list of mixed types is still sent as text.
- **PR replay can reuse recorded tool answers:** `humax replay --reuse-tools` and `Client.start_pr_replay(reuse_tools=...)` name tools whose recorded answers may come from other requests of the agent. Name only tools that change nothing and whose answer depends on their arguments alone. The report shows how many answers came from other requests, and how many requests could not be replayed. Without a name, nothing is reused.
- **PR replay shows different writes:** `humax replay --write-tools` and `Client.start_pr_replay(write_tools=...)` name tools that change something, such as `issue_refund`. The report lists each write that differs from the recorded request, and such a request never counts as passed. A call recorded with `aq.tool.effect` set to `write` is compared too, also when you name no tool, so a replay of such an agent can show another result than before. `--fail-on inconclusive` then exits with code `2`.
- **Wrong answers in `humax convert promptfoo`:** A wrong answer now arrives as a fail with its score and its reason in `diagnosis`. promptfoo writes the reason of a failed check into the `error` field with `failureReason` `1`, and the converter read every `error` as "not scored". Rows with `failureReason` `2`, rows whose grading model failed, files without `failureReason`, files from promptfoo before 0.121.7, and files that do not name their promptfoo version stay `blocked` as before.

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
