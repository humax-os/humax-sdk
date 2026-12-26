# @humax-os/sdk

The TypeScript and JavaScript SDK for [Humax OS](https://github.com/humax-os/humax-sdk).
Send your agent's OpenTelemetry traces to Humax OS and run evaluations from your
code and from your CI. It calls the same Humax OS routes as the Python SDK
(`humax-sdk`) and uses the datasets and scorers saved in your Humax OS workspace,
so runs from code appear next to runs started in the app and compare with them.

Requires Node.js 20.3 or newer. ESM only. Licensed under the Apache License, Version 2.0.

## Install

Install from npm:

```bash
npm install @humax-os/sdk
```

### Install from a local build or self-hosted tarball

If you are working from source or installing in an air-gapped environment:

```bash
npm ci
npm run build
npm pack   # creates humax-os-sdk-0.1.5.tgz
npm install ./humax-os-sdk-0.1.5.tgz
```

Import and CLI:

```ts
import * as humax from "@humax-os/sdk";
```

The CLI command is `humax-js`. Offline helpers (`humax.fingerprint`,
`humax.fingerprintAttributes`, `humax.canonicalJson`) and `humax-js --version`
work without any Humax OS server address or API key set.

## Create a key

In Humax OS open **Settings → API keys**, and create a key with these scopes.

| Scope | What it allows |
|---|---|
| `traces:write` | Send traces (`init`) |
| `datasets:read` | Read datasets and their rows |
| `scorers:read` | Read scorers |
| `agents:read` | List connected agents, to pick a target. The list shows each agent's resource ARN, so give this scope only to keys that need it |
| `experiments:read` | Read experiments and comparisons |
| `experiments:write` | Start an experiment, upload results, cancel a run |

A key works on those routes only. Over plain `http://` the SDK refuses to send
the key, except to localhost. It is not a member sign-in. It cannot change
datasets, scorers, agents, connections or settings, and it cannot create keys.
Experiments it starts are always candidates marked "SDK", and a key can cancel
only the experiments it started. Only a member marks the current version in
the app. A key starts an experiment only on a connected agent, with that
agent's own connection and settings, and always with a budget. The server cuts
the budget to its limit (5 USD by default). Each key may send 120 requests a
minute unless you set another limit on it.

Set the address and the key in the environment, or pass them to `init`:

```bash
export HUMAX_ENDPOINT=https://humax.example.com
export HUMAX_API_KEY=humax_live_...
export HUMAX_UI_URL=https://humax.example.com   # only if the app is on another address than the API
```

## Evaluate an agent in ten lines

This runs your agent on every row of a dataset from Humax OS and scores the
answers with a scorer from Humax OS. It compares the result with the current
version and fails when it is worse.

```ts
import * as humax from "@humax-os/sdk";
import { weatherAgent } from "./agent.js"; // your agent: (input) => answer

humax.init({ project: "my-agent" }); // reads HUMAX_API_KEY and HUMAX_ENDPOINT
await new humax.Eval({
  dataset: "weather-questions",
  task: (row) => weatherAgent(row.prompt),
  scorers: ["States the true value"],
  compareTo: "current",
  failOn: "regression",
}).run();
await humax.flush();
```

What happens:

1. `init` sends the agent's OpenTelemetry spans to Humax OS. `project` is the
   OpenTelemetry service name. Humax OS shows the traces on the connected agent
   whose service name is the same. Set the service name when you connect the
   agent. Other traces are stored without an agent.
2. `Eval` reads the dataset (the version of the `compareTo` experiment, so the
   rows pair), calls `task` once per row with the row's input, and uploads
   the outputs.
3. Humax OS scores the outputs with the saved scorers. This is the same code
   the app uses, so the numbers are the same kind of numbers.
4. The result is stored as an experiment with the source "SDK". It prints the
   scores, the comparison and a link to the comparison in the app.
5. With `failOn: "regression"`, a regression throws `humax.RegressionError`.
   A run that cannot be judged throws `humax.HumaxError`. It never passes.

A task that throws is stored as an error for that row. It is not scored and it
is not a zero. Humax OS did not run the task, so the cost of the run shows as
unknown.

Things to know:

- `task` gets the row's input as saved in Humax OS and may be sync or async.
  Return a string or JSON. Anything else, such as a class instance, is sent as
  its text.
- Scorers that read the trace ("tool was called") need Humax OS to run the
  agent, so they are not available here. Use the CLI below for those. Judge
  scorers work and bill the AWS connection set on the judge.
- A judge scorer on an upload has a budget, 5 USD by default (`budgetUsd`),
  checked against an estimate before anything is stored. An upload is limited
  to 20 MB and its outputs are cut at 50,000 characters. Two uploads at most
  are scored at once per workspace.
- A scorer that checks latency is not available here, because Humax OS cannot
  measure your own code. The latency you send is shown but never scored.
- `Eval` also takes `repeats`, `concurrency`, `datasetVersion`, `agent`, `name`,
  `budgetUsd` and `allowErrors`. With `compareTo`, the repeats and the scorers
  default to the ones of that experiment.
- `run()` returns an `EvalResult` with `experiment`, `compare`, `verdict`,
  `regression`, `link`, `exitCode`, `reason` and the task `errors`.
- Ctrl-C or SIGTERM while Humax OS scores cancels the experiment in Humax OS.
  Pass your own `signal` (an `AbortSignal`) to decide yourself, or
  `stopOnSignals: false`.

### Score with your own code (`localScorers`)

Create a scorer of kind **Reported by your code** in Humax OS, then pass a sync or
async function under that name in `localScorers`:

```ts
await new humax.Eval({
  dataset: "quote-requests",
  task: generate,
  scorers: ["Valid JSON"],
  localScorers: {
    "Discount band": ({ input, output, expected, metadata }) => {
      if (!expected?.band) throw new humax.NotApplicable("No discount band on this row.");
      return { score: inBand(output, expected.band) ? 1 : 0, reason: "Checked band." };
    },
  },
}).run();
```

- Each function receives `{ input, output, expected, metadata }` and returns a number
  in `[0, 1]`, a `boolean`, or `{ score, passed?, reason?, costUsd?, model?, usage? }`.
  Throw `new humax.NotApplicable("why")` or return `{ notApplicable: true, reason? }`
  when a check does not apply to a row.
- Returning anything else or throwing another error is stored as a scorer error for
  that row, never as `0`. Local scorers only run on rows where `task` succeeded.
- On `rowScope: "held_out"` (Final check) runs, `expected` is passed only to
  human-declared rule scorers (`decides_by === "rule"`) and hidden (`undefined`) for
  other local scorers. If a rule scorer reads `expected` and Final check rows return
  no confirmed expected answers, `Eval.run()` fails fast before calling `task`.
- Attach `fn.humaxVersion = "v2"` to version a local scorer whose logic lives outside
  the function body (such as an external judge prompt).

## Traces and custom spans

```ts
humax.init({ project: "my-agent", apiKey: "humax_live_...", endpoint: "https://humax.example.com" });

const plan = humax.traced(async function plan(question: string) { /* ... */ });
const search = humax.traced(searchIndex, { name: "search", attributes: { index: "faq" } });

await humax.span("lookup", { tier: "gold" }, async (s) => {
  s.setAttribute("rows", 12);
});
```

`span` works with sync and async functions. An error inside is recorded on the
span and thrown again.

`span` and `traced` end their span with status OK when the block ends normally,
and with status ERROR when it throws or rejects. A status you set in the block
is kept. A block that recorded an exception, or holds a span of `span` or
`traced` that failed, is not marked OK. Neither is a function that returns a
generator, an async iterator or a stream, because the span ends before that work
runs. Humax OS counts a request as delivered only when its root span and the
span that holds its answer end with status OK.

If your program already registered an OpenTelemetry
tracer provider, `init` adds the Humax OS exporter to it. If that cannot be done,
call `init` with `traces: false` and add `humax.spanProcessor(config)` to your
provider's `spanProcessors`. Await `humax.flush()` at the end of a short script.

`humax.flush(timeoutMs)` waits no longer than its timeout, 10 seconds by
default, and never rejects. It resolves to `true` when every waiting span was
sent. It resolves to `false` when the time ran out, and the send then goes on in
the background, or when Humax OS refused the spans or could not be reached.

### What is sent

By default `init` sends every OpenTelemetry span of the process, not only the
spans of your agent. Many libraries make spans on their own as soon as a tracer
provider exists. The Google BigQuery client, for example, records the project,
the job ID and the table. In a service that does more than run one agent, spans
of unrelated requests are sent too.

To send only the spans that this SDK makes:

```ts
humax.init({ project: "my-agent", onlyOwnSpans: true }); // or set HUMAX_ONLY_OWN_SPANS=1
```

- This sends the spans of `span`, `traced`, `wrapAnthropic`, `modelCall`,
  `toolCall` and `instrument`. It also covers `humax.spanProcessor(config)`.
- What you or the SDK write on another library's span, such as a fingerprint or
  the feedback of `send_feedback`, is left out with that span.
- The argument wins over the variable. A later `init` without it keeps what an
  earlier one said. Other exporters on your tracer provider still get every span.
- A span whose parent was left out stays in its trace. Humax OS shows one
  request, says that some of its details are missing, and does not score it
  with online scoring. This happens when a web framework's span is the outer one,
  and with the Anthropic SDK's `toolRunner`.
- The Anthropic SDK (from 0.134) makes its own span around each `toolRunner` run
  and each tool call, also when `wrapAnthropic` wraps the client. Both are left
  out, so the tool steps are missing. `humax.span` around the run does not close
  the gap. To close it, create the client with `openTelemetry: false`, put
  `humax.span` around the run and use `toolCall` in your tools. Your other
  exporters then get no spans from the Anthropic SDK either.
- Masking covers only the spans that this SDK makes: `wrapAnthropic`,
  `modelCall` and `toolCall` take a `redact` for prompts, answers and tool data.
  The attributes of other libraries' spans are sent as they are. For the error
  texts of all spans, see [below](#keep-personal-data-out-of-error-texts).

### Keep personal data out of error texts

An error often quotes the input, for example `no user anna@example.com`. Pass
a function to `init` that takes a text and returns the text to send:

```ts
humax.init({ project: "my-agent", redact: myRedact });
```

- By default `init` sends the spans of every OpenTelemetry-instrumented library in the
  process, not only your own. `redact` covers the error texts of all of them,
  but not their attributes: the status text of a failed span, and the message
  and stack trace of each exception. It also covers `humax.spanProcessor(config)`.
- Return `null` to leave a text out. The span then names only the type of the
  error. If `redact` throws, all error texts of that span stay out, and the span
  carries `aq.redaction.failed`. It must not be async.
- It runs just before the spans leave. Other exporters on your tracer provider
  still get the original texts.
- `wrapAnthropic`, `modelCall` and `toolCall` still take their own `redact`, for
  prompts, answers and tool data. A later `init`
  without `redact` keeps the function, and `redact: null` turns it off.

### Send the fingerprint from production and Eval

Make one fingerprint from what production sends and pass it to both your spans
and `Eval`, so Humax OS can compare live requests against uploaded tests part
by part (`prompt`, `output_schema`, `model`). It produces the same SHA-256
hashes as Python `humax_sdk.fingerprint` and works completely offline.

```ts
const FP = humax.fingerprint({
  prompt: SYSTEM_PROMPT,
  outputSchema: reportSchema,
  model: MODEL,
  modelSettings: SETTINGS,
});
const FP_SPAN = humax.fingerprintAttributes(FP); // once, at start-up

// Production: attach to a span around the traced model call, or pass directly to wrapAnthropic.
await humax.span("write report", FP_SPAN, async () => callModel(...));
const client = humax.wrapAnthropic(new Anthropic(), { fingerprint: FP });

// Eval: sends the same fingerprint (and optional systemPrompt) with the upload.
await new humax.Eval({
  dataset: "support-reports",
  task: writeReport,
  scorers: ["Correct"],
  systemPrompt: SYSTEM_PROMPT,
  fingerprint: FP,
}).run();
```

## LangGraph and the OpenAI Agents SDK

```ts
humax.init({ project: "my-agent" });
await humax.instrument("langgraph");      // or "openai-agents"
```

- `langgraph` adds a LangChain callback handler to every run. Each graph,
  node, model call, tool call and retriever call becomes a span, with the same
  parent as in the graph. The graph run is marked as the agent. The LangGraph
  `thread_id` becomes the session. Needs `@langchain/core` in your app.
- `openai-agents` adds a trace processor to the OpenAI Agents SDK. Each agent,
  turn, model call, tool call, handoff and guardrail becomes a span. The trace
  `groupId` becomes the session. Needs `@openai/agents` in your app. The SDK
  still sends its own traces to OpenAI as well. Pass `{ exclusive: true }` to
  replace the SDK's other processors with Humax OS's processor. Set this on the
  first `instrument` call, before running the agent. If the SDK has no
  `setTraceProcessors` API, or an earlier call started additive tracing,
  initialization fails with a next step. It never silently falls back to
  additive tracing.

Spans carry both the OpenTelemetry GenAI attributes (`gen_ai.*`) and the
OpenInference attributes (`openinference.span.kind`, `input.value`, `llm.*`),
so model, tokens, messages and tool calls show up in Humax OS. A run inside an
`Eval` task nests under that row's `aq.eval.task` span.

With a bundler, the SDK may not find the framework. Pass it in:
`instrument("openai-agents", { module: agents })`, or for LangGraph
`{ module: callbacksManager, tracersModule: tracersBase }` from
`@langchain/core/callbacks/manager` and `@langchain/core/tracers/base`.

## The Anthropic SDK

For an agent that calls Claude through `@anthropic-ai/sdk` directly. Wrap the
client once where the agent builds it. Call sites do not change. The wrapper
works with `@anthropic-ai/sdk` 0.80.0 and later.

```ts
import Anthropic from "@anthropic-ai/sdk";
import * as humax from "@humax-os/sdk";

humax.init({ project: "invoice-classifier" });
const client = humax.wrapAnthropic(new Anthropic(), { agentName: "invoice-classifier" });

const message = await client.messages.create({
  model: "claude-opus-5-5",
  max_tokens: 1024,
  messages: [{ role: "user", content: "Taxi to the airport, 42 EUR" }],
});
```

Every `messages.create` call (also with `stream: true`), `messages.stream`
call and `messages.parse` call then gets one model span. The span has the same
attributes as the Python wrapper (`humax_overrides.anthropic.wrap`) writes, so
Humax OS reads a TypeScript trace like a Python one. The result of the call is
not changed. An error is recorded on the span and thrown again as it is.

| Attribute | Value |
|---|---|
| `gen_ai.operation.name` | `chat` |
| `gen_ai.provider.name` | `anthropic` for `Anthropic`, `gcp.vertex_ai` for `AnthropicVertex`, `aws.bedrock` for `AnthropicBedrock` |
| `cloud.region` | The Vertex client's `region` or the Bedrock client's `awsRegion`. On the Claude API, the request's `inference_geo`, then the `usage.inference_geo` of the response |
| `gen_ai.request.model`, `gen_ai.response.model` | The model as sent and as answered |
| `gen_ai.request.max_tokens`, `gen_ai.request.temperature`, `gen_ai.request.top_p` | As sent |
| `gen_ai.response.id`, `gen_ai.response.finish_reasons` | The message ID and the stop reason |
| `gen_ai.usage.input_tokens` | All input tokens: Anthropic's `input_tokens` plus cache reads and cache writes |
| `gen_ai.usage.output_tokens` | `output_tokens` |
| `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_creation.input_tokens` | The cache reads and writes, 0 when there are none |
| `aq.usage.cache_creation.ephemeral_1h_input_tokens` | The cache writes kept for one hour, when the response splits them |
| `gen_ai.agent.name` | `agentName`, else `AQ_AGENT_NAME`, else the Cloud Run service or job name (`K_SERVICE`, `CLOUD_RUN_JOB`) |
| `aq.run_id` | `AQ_RUN_ID`, else the Cloud Run job execution (`CLOUD_RUN_EXECUTION`) |
| `aq.task_id` | `taskId`, when you pass it |
| `aq.fingerprint.*` | `aq.fingerprint.version` (1) and each hash part present when you pass `fingerprint` (from `humax.fingerprint(...)`) |
| `gen_ai.system_instructions`, `gen_ai.input.messages`, `gen_ai.output.messages` | Text, tool calls and tool results, after your `redact` function |
| `gen_ai.tool.definitions`, `aq.content.tools_recorded` | Plain custom tool definitions as JSON and their count, after `redact` |
| `aq.content.not_recorded` | Set when the request held something the span does not carry: unrecorded tools, `tool_choice`, `thread`, `mcp_servers`, `output_format`, or content blocks such as images and documents (JSON counts, never content) |

`wrapAnthropic(client, { redact: fn })` runs `fn` on every text and tool definition before it goes
on a span. Return the text to send, or `null` to leave it out. If `fn` throws,
the span carries no content at all and sets `aq.redaction.failed`.

The SDK's own OpenTelemetry spans nest under this span, so Humax OS counts the
tokens once (`client.messages` and `client.beta.messages` `create`, `stream`, `parse`).
A client made with `client.withOptions(...)` stays wrapped. For a
wrapper of your own around the client, pass an object with a
`messages.create` function. If it hides the SDK client, also pass `provider`
and `region`.

The TypeScript wrapper traces only. It applies no model or parameter
overrides and writes no `humax.override.*` attributes. Those exist only in the
Python package `humax-overrides`.

### Plain HTTP calls (`modelCall` and `toolCall`)

If your agent calls the Claude Messages API over `fetch` instead of the
Anthropic SDK, wrap each model call with `humax.modelCall` and each tool run
with `humax.toolCall`:

```ts
await humax.span("invoke_agent my-agent", {
  "gen_ai.operation.name": "invoke_agent",
  "gen_ai.agent.name": "my-agent",
}, async () => {
  const answer = await humax.modelCall(payload, async (call) => {
    const res = await fetch(url, { method: "POST", headers, body: JSON.stringify(call.payload) });
    const data = await res.json();
    call.response(data);
    return data;
  });

  await humax.modelCall({ ...payload, stream: true }, async (call) => {
    const res = await fetch(url, { method: "POST", headers, body: JSON.stringify(call.payload) });
    await call.feedSse(res.body); // or call.sseLine(line) / call.sseChunk(chunk) / call.event(data)
  });

  await humax.toolCall("lookup_invoice", { id: "42" }, { callId: "toolu_1" }, async (tool) => {
    const result = await lookupInvoice("42");
    tool.result(result); // pass error string or { error } for a tool that returns its error
  });
});
```

`modelCall` defaults `provider` to `"anthropic"` and emits the same OpenTelemetry
attributes, redaction, error isolation, and stream handling as `wrapAnthropic`.
`toolCall` emits an `execute_tool <name>` span with redacted arguments and
results.

Not covered:

- `messages.batches` and `messages.countTokens` get no span.
- A raw response (`.asResponse()`) gets a span with the request only: no
  tokens and no output. `.withResponse()` gets the full span.
- Non-custom tools, `tool_choice`, `thread`, `mcp_servers`,
  structured output formats (`output_config.format`, or `output_format`), and
  request content other than text, tool calls and tool results (images,
  documents, thinking blocks) are only counted in `aq.content.not_recorded`.
- A span ends when the call is awaited, or when a stream is read to its end
  or stopped. A call that is never awaited, or a stream that is never read,
  sends no span.
- The provider is read from the class name of the client. In a bundle with
  minified class names, pass `provider`.
- A model call started in a `messages.stream` event handler, inside a span of
  your own that the handler opens, stays under the span of the stream. Humax OS
  then counts no tokens for it.

## Drop-in `send_feedback` MCP tool (`agent-feedback/v1`)

Add a write-only, non-blocking `send_feedback` tool to any TypeScript MCP server (`@modelcontextprotocol/sdk` v1.x, `@modelcontextprotocol/server` v2.x, or a custom server) in under 10 lines. Feedback is scrubbed for secrets and recorded as canonical `aq.feedback.*` OpenTelemetry span attributes and/or appended to a local `0o600` JSONL file (`HUMAX_FEEDBACK_FILE` or `~/.humax/feedback.jsonl`). For MCP `McpServer`, `registerSendFeedbackTool` automatically builds a Zod raw shape when `zod` is installed (or accepts explicit `zod` / `inputSchema` options for v1.x) and includes a zero-dependency `StandardSchemaWithJSON` (`FEEDBACK_INPUT_STANDARD_SCHEMA`) for v2.x:

```ts
import { FileFeedbackSink, registerSendFeedbackTool } from "@humax-os/sdk";

registerSendFeedbackTool(mcpServer, {
  sink: new FileFeedbackSink(),
  contextProvider: () => ({ turn_id: turnId, principal_id: "svc-bot", on_behalf_of: userEmail, acl_visibility: "user" }),
});
```

## Read what you set up in the app

```ts
await humax.listDatasets();
const ds = await humax.getDataset("weather-questions");   // rows: id, input, expected
await humax.getDataset("weather-questions", 2);           // a given version
await humax.listScorers();
await humax.getScorer("States the true value");
```

## CLI

The CLI starts the same experiment as the app does. Humax OS runs the connected
agent in your AWS account, with the overrides you give, and scores it. The
command is `humax-js`, so it does not clash with the Python `humax` CLI.

```bash
npx humax-js eval run --dataset weather-questions --target my-agent \
  --compare-to current --fail-on regression --budget 2
```

`--target` is the name of a connected agent that Humax OS can run. Options:

| Option | Meaning |
|---|---|
| `--compare-to` | An experiment ID, an exact experiment name, or `current` |
| `--task NAME` | Task name or ID on the selected agent and dataset. Gate on its signed Task Bar |
| `--development-must-pass` | Fail on any frozen development must-pass failure (`development` rows only; cannot combine with `--task`) |
| `--fail-on regression` | Exit 1 when the comparison finds a regression |
| `--fail-on-slice DIMENSION` | With `--fail-on regression`, also exit 1 on a regression in any slice of this dimension. Repeat for more |
| `--slice-min-difference D` | With `--fail-on-slice`, smallest slice difference worth catching (above 0 and at most 1) |
| `--scorer NAME` | Repeat for more. Default: the scorers of the `--compare-to` experiment |
| `--system-prompt TEXT` or `--system-prompt-file PATH` | Override the agent's prompt for this run |
| `--model-id ID` | Override the agent's model for this run |
| `--budget USD` | Needed. Most the run may spend (or judge-only budget for HTTP, Azure Foundry, and GCP Agent Engine). Cut to the server limit |
| `--http-pr-check` | Opt-in HTTP check mode for an owner-enabled HTTP agent. `--budget` covers judge model calls only. Runs `development` rows only with concurrency 1 |
| `--request-limit N` | Request limit for HTTP, Azure Foundry, and GCP Agent Engine runs (1 to 100, default 10, alias `--max-requests`) |
| `--dataset-version`, `--repeats`, `--concurrency`, `--name` | As in the app |
| `--row-scope` | `all` (default), `development` or `held_out` |
| `--commit SHA` | Full 40 or 64 character hex commit SHA. With `humax-js gate --experiment`, verifies the experiment's recorded commit SHA case-insensitively and exits `3` on mismatch or if absent |
| `--allow-errors N` | With `--fail-on`, rows with errors that are still fine |
| `--report-file PATH` | Write a Markdown evaluation summary for a pull request |
| `--junit PATH` | Write a JUnit XML report with per-threshold testcases |
| `--timeout`, `--poll` | Seconds to wait in all (3600) and between checks (3) |
| `--endpoint`, `--ui-url` | Instead of `HUMAX_ENDPOINT` and `HUMAX_UI_URL` |
| `--json` | Print one JSON result |

Overrides only work on agents marked as supporting overrides and non-production.
API-key CLI runs require `--budget`. For an HTTP target, pass `--http-pr-check`
on an owner-enabled HTTP agent together with `--budget` (covering judge model
calls only, not the HTTP agent's own cost) and optional `--request-limit` (1 to
100, default 10, alias `--max-requests`). HTTP PR checks run `development` rows
only with concurrency 1. Without `--http-pr-check`, `eval run` rejects HTTP
targets (run them as a signed-in member in the app without a budget instead).
(`humax-js gate` also accepts `--http-pr-check` for owner-enabled HTTP agents. To verify that an existing Final check run matches the commit under release, pass `humax-js gate --experiment <id> --commit <sha>` with a full 40- or 64-character hex commit SHA; if the recorded commit differs or is missing, the gate exits `3` instead of `0` or `1`.)

Exit codes:

| Code | Meaning |
|---|---|
| 0 | Fine. With `--fail-on regression`, there is no regression (and any requested `--task` or `--development-must-pass` gate passed) |
| 1 | A requested gate failed: `--fail-on regression` found an overall regression (or a regression in a tested slice when `--fail-on-slice` is set), `--development-must-pass` found a frozen development must-pass failure, or `--task` (or `humax-js gate`) was below its signed Task Bar |
| 2 | The command, the key or the connection is wrong, or an unexpected error came before the run started. Nothing was judged |
| 3 | The run cannot be judged. It did not finish, it timed out or was stopped (it is then cancelled in Humax OS when started by the CLI), rows had errors, no rows could be compared, a `--development-must-pass` case was unresolved, a `--task` verdict could not pass (for example, Practice-only rows cannot pass a signed Task Bar), or `humax-js gate --experiment --commit` found a missing or mismatched commit SHA |

Ctrl-C and SIGTERM cancel an experiment started by the CLI in Humax OS (they do
not cancel an existing run inspected with `humax-js gate --experiment`). Only a
regression (including `--fail-on-slice`), a `--development-must-pass` failure,
or a below-bar `--task` verdict exits 1. When too few questions are all that
keeps that verdict `below`, the output says "not enough questions" and the exit
code is still 1.

Use repeats of 3 or more in CI. A baseline of 20 rows with one attempt each is
noisy: the same agent can score 40% and 60% on two runs, and a clearly worse
prompt can still read as "No clear difference". Run the current version in the
app with 3 repeats. `compareTo` and `--compare-to` then use 3 repeats too.

Wiring this into CI is your choice. Any CI that can run a command and read its
exit code works. Put the key in the CI secret store, install the package, run
the command above, and fail the job on a non-zero exit. To gate on your own
code instead of a connected agent, run a script with `Eval` and
`failOn: "regression"`. It exits 1 on a regression and with another non-zero
code on any other failure.

## Earlier names

Earlier versions used the command `aq-js`, the error class `AQError`, and the
environment variables `AQ_API_KEY`, `AQ_ENDPOINT`, `AQ_UI_URL`, and `AQ_PROJECT`.
They remain supported as compatibility aliases: `aq-js` emits a deprecation
warning on stderr and runs the same CLI; `AQError` is an alias for `HumaxError`;
and when both `HUMAX_*` and `AQ_*` variables are set, `HUMAX_*` takes precedence.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE)
for attribution details. Source and issue tracker:
<https://github.com/humax-os/humax-sdk>.
