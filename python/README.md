# humax-sdk

The Python SDK for [Humax OS](https://github.com/humax-os/humax-sdk). Send your
agent's traces to Humax OS, run evaluations from your code and CI, verify signed
evidence packs offline, and convert evaluation exports (such as promptfoo) into
the open `humax.results/1` format.

Requires Python 3.11 or newer. Licensed under the Apache License, Version 2.0.

## Install

Install from PyPI:

```bash
pip install humax-sdk
```

With optional extras:

```bash
pip install "humax-sdk[langgraph]"       # LangGraph / LangChain tracing
pip install "humax-sdk[openai-agents]"   # OpenAI Agents SDK tracing
pip install "humax-sdk[evidence]"        # Offline signed evidence pack verification
```

### Install from a self-hosted Humax OS instance

If you run a self-hosted Humax OS deployment or an air-gapped environment, your
Humax OS server also serves the wheel directly. Replace `https://humax.example.com`
with your Humax OS address:

```bash
pip install "humax-sdk @ https://humax.example.com/sdk/humax_sdk-0.1.4-py3-none-any.whl"
pip install "humax-sdk[langgraph] @ https://humax.example.com/sdk/humax_sdk-0.1.4-py3-none-any.whl"
pip install "humax-sdk[openai-agents] @ https://humax.example.com/sdk/humax_sdk-0.1.4-py3-none-any.whl"
pip install "humax-sdk[evidence] @ https://humax.example.com/sdk/humax_sdk-0.1.4-py3-none-any.whl"
```

Import and CLI:

```python
import humax_sdk as humax
```

The CLI command is `humax`. Offline commands and helpers (`humax --version`,
`humax evidence verify`, `humax convert promptfoo`, `humax.fingerprint`,
`humax.convert_promptfoo_results`, and `humax_sdk.evidence_verify.verify_envelope`)
work without any Humax OS server address or API key set.

## Create a key

In Humax OS open Settings, API keys, and create a key with these scopes.

| Scope | What it allows |
|---|---|
| `traces:write` | Send traces (`init`) |
| `datasets:read` | Read datasets and their rows |
| `scorers:read` | Read scorers |
| `agents:read` | List connected agents, to pick a target. The list shows each agent's resource ARN, so give this scope only to keys that need it |
| `configurations:read` | Read saved configuration bundles by environment label. Does not permit label changes |
| `experiments:read` | Read experiments and comparisons |
| `experiments:write` | Start an experiment, upload results, cancel a run |
| `checks:report` | Create a check your code reports, and say that a model decides one the same key created (`ensure_check`). Needs `scorers:read` too. It cannot say plain code decides a check, or change any other check |
| `outcomes:read` | Read recorded outcomes, their accepted rate and a task's label map. An `edited` outcome comes with the agent's draft and the text the person sent |
| `outcomes:write` | Post what a person later did with an answer (`outcome`). A mapped outcome also proposes the answer as a case for an owner to confirm. The label `edited` also takes `draft` and `sent`, and proposes no case. It cannot sign a label map |

A key works on those routes only. Over plain `http://` the SDK refuses to send
the key, except to localhost. A key is not a member sign-in. It cannot change
datasets, agents, connections or settings, it changes checks only as
`checks:report` allows, and it cannot create keys.
Experiments it starts are always candidates marked "SDK", and a key can cancel
only the experiments it started. Only a member marks the current version in
the app. A key starts an experiment only on a connected agent, with that
agent's own connection and settings, and always with a budget. The server cuts
the budget to its limit (5 USD by default). A key cannot run a bare model or an
address of its own. Each key may send 120 requests a minute unless you set
another limit on it.

Set the address and the key in the environment, or pass them to `init`.

```bash
export HUMAX_ENDPOINT=https://humax.example.com
export HUMAX_API_KEY=humax_live_...
export HUMAX_UI_URL=https://humax.example.com   # only if the app is on another address than the API
```

## Send traces

```python
import os
import humax_sdk as humax

humax.init("my-agent", os.environ["HUMAX_API_KEY"], "https://humax.example.com")

@humax.trace                      # or @humax.trace(name="search", index="faq")
def plan(question): ...

with humax.span("lookup", tier="gold") as s:
    s.set_attribute("rows", 12)
```

`init` sends the agent's OpenTelemetry spans to Humax OS. The first argument is
the OpenTelemetry service name. Humax OS shows the traces on the connected
agent with the same service name. Set the service name when you connect the
agent. Other traces are stored without an agent.

An attribute can be text, a number, a boolean, or a list of one of these types.
Any other value is sent as text. Names with dots go in as a dictionary, for
example `humax.span("chat", **{"gen_ai.response.finish_reasons": ["length"]})`.

`span` and `trace` end their span with status OK when the block ends normally,
and with status ERROR when it raises. A status you set in the block is kept. A
block that recorded an exception, or holds a span of this SDK that failed, is
not marked OK. Humax OS counts a request as delivered only when its root span
and the span that holds its answer end with status OK. Spans from
`instrument()` and other OpenTelemetry libraries keep the status they set.

### What is sent

By default `init` sends every OpenTelemetry span of the process, not only the
spans of your agent. Many libraries make spans on their own as soon as a tracer
provider exists. The Google BigQuery client, for example, records the project,
the job ID and the table. In a service that does more than run one agent, spans
of unrelated requests are sent too.

To send only the spans that the Humax packages make:

```python
humax.init(project="my-agent", only_own_spans=True)   # or set HUMAX_ONLY_OWN_SPANS=1
```

- This sends the spans of `humax_sdk` (`span`, `trace`) and `humax_overrides`
  (`wrap`, `model_call`, `tool_call`). It leaves out the framework spans that
  `humax.instrument` turns on, because OpenInference makes them.
- What you or the SDK write on another library's span, such as a fingerprint or
  the feedback of `send_feedback`, is left out with that span.
- The argument wins over the variable. A later `init` without it keeps what an
  earlier one said. Other exporters on your tracer provider still get every span.
- A span whose parent was left out stays in its trace. Humax OS shows one
  request, says that some of its details are missing, and does not score it
  with online scoring. This happens when a web framework's span is the outer one,
  and with the Anthropic SDK's `tool_runner`.
- The Anthropic SDK makes its own span around each `tool_runner` run and each
  tool call, also when `wrap` wraps the client. Both are left out, so the tool
  steps are missing. `humax.span` around the run does not close the gap. To
  close it, create the client with `open_telemetry=False`, put `humax.span`
  around the run and use `tool_call` in your tools. Your other exporters then
  get no spans from the Anthropic SDK either.
- Masking covers only the spans that the Humax packages make: `wrap`,
  `model_call` and `tool_call` take a `redact` for prompts, answers and tool
  data. The attributes of other libraries' spans are sent as they are. For the
  error texts of all spans, see [below](#keep-personal-data-out-of-error-texts).

### Measure response time

For response-time percentiles, set `aq.first_output_ms` on the request's root
span when the first answer output is actually sent. It is the non-negative
elapsed time in milliseconds from that span's start, not a model-call duration.
If the runtime owns the root span, put it on the request's agent span instead;
Humax OS adds the time between the root and agent span starts, and requires a
complete trace. Optionally set `aq.response_mode` to `streaming` or
`non_streaming` or a customer-defined product mode on that span (up to 64
characters; do not put personal data in the mode). Record a monotonic start time at the beginning of
the span and set the attribute at the first emitted answer chunk. Do not set it
when no output was observed. Unrecorded or invalid values (including values
over 24 hours) stay unknown, and requests without a recognized mode appear
under “Mode unknown”. If more than 50 modes are present, the most frequent 50
are shown and the omitted count is stated. Conflicting root and agent markers
remain unknown. These measurements do not prove the browser received it.

For example, when the runtime creates the root, keep an application agent
span open around the entire response stream. The `invoke_agent` attribute lets
Humax OS identify this as the request's agent span; place it outside any nested
agent spans. Replace `policy` with the actual product mode.

```python
import time
import humax_sdk as humax

def stream_answer(make_chunks):
    with humax.span("serve answer", **{"gen_ai.operation.name": "invoke_agent",
                                       "aq.response_mode": "policy"}) as span:
        start = time.monotonic()
        first = True
        for chunk in make_chunks():
            if first and chunk:
                span.set_attribute("aq.first_output_ms", (time.monotonic() - start) * 1000)
                first = False
            yield chunk
```

Do not wrap a generator with `@humax.trace` for this purpose: the decorator
does not keep the span open while a synchronous generator is consumed.

If your program already set up an OpenTelemetry tracer provider, `init` adds
the Humax OS exporter to it. Call `humax.flush()` at the end of a short script.

`humax.flush(timeout_ms)` waits no longer than its timeout, 10 seconds by
default, and never raises. It returns `True` when every waiting span was sent.
It returns `False` when the time ran out, and the send then goes on in the
background, or when Humax OS refused the spans or could not be reached.

### Keep personal data out of error texts

An error often quotes the input, for example `no user anna@example.com`. Pass
a function to `init` that takes a text and returns the text to send:

```python
humax.init(project="my-agent", redact=my_redact)
```

- By default `init` sends the spans of every OpenTelemetry-instrumented library in the
  process, not only your own. `redact` covers the error texts of all of them,
  but not their attributes: the status text of a failed span, and the message
  and stack trace of each exception.
- Return `None` to leave a text out. The span then names only the type of the
  error. If `redact` raises, all error texts of that span stay out, and the
  span carries `aq.redaction.failed`.
- It runs on a background thread, just before the spans leave. Other exporters
  on your tracer provider still get the original texts.
- `wrap`, `model_call` and `tool_call` still take their own `redact`, for
  prompts, answers and tool data. A later `init`
  without `redact` keeps the function, and `redact=None` turns it off.

### Send the fingerprint from production

Humax OS compares a test run with the agent's live requests part by part: the
prompt, the output schema, and the model with its settings. It can do that
only when live requests carry the same fingerprint as the test run. Until they
do, it compares the shape of the answers alone and says "Live requests carry
no fingerprint".

Make the fingerprint once, from what production sends, and use it in both
places.

```python
FP = humax.fingerprint(prompt=SYSTEM_PROMPT, output_schema=Report, model=MODEL, model_settings=SETTINGS)
FP_SPAN = humax.fingerprint_attributes(FP)           # the span attributes, made once at start-up

def write_report(question):                          # production code, runs in every live request
    with humax.span("write report", **FP_SPAN):      # around the model call, which is traced with its answer
        return call_model(MODEL, SYSTEM_PROMPT, question, Report, **SETTINGS)   # the values FP was made from

# The test calls the same code and sends the same FP.
humax.Eval(dataset="support-reports", task=write_report, scorers=["Correct"],
           system_prompt=SYSTEM_PROMPT, fingerprint=FP).run()
```

- **The request must arrive with its answer.** Humax OS reads the fingerprint
  only from live requests it stores with their answer. `humax.span` and
  `@humax.trace` record no answer themselves. So the model call inside the
  span must be traced with its answer, as `call_model` is above: by
  `humax.instrument`, by the instrumentation of your framework or model
  client, or by `humax_overrides.anthropic.wrap`. A request that an agent span
  already traces with its answer works too: put the attributes on any span
  inside it. A span with nothing else does not work. Its request shows
  **No output recorded** in **Live → Requests**, and Humax OS does not read it.
- **The fingerprint says only what `FP` was made from.** Build the model
  request from the same prompt, schema, model and settings values, as above.
  Otherwise the hash and the real call can differ, and the check cannot see
  it.
- **One fingerprint per request**, on the model call that makes the answer.
  Humax OS joins the parts from all spans of a request and compares each part
  on its own, not as a set. With two fingerprints in one request, the prompt
  of one call and the model of another can both match, though production
  never runs them together.
- `fingerprint_attributes` returns `aq.fingerprint.version` (the number 1) and,
  for each part the fingerprint has, `aq.fingerprint.prompt`,
  `aq.fingerprint.output_schema` or `aq.fingerprint.model`. They hold hashes
  only. The prompt text never reaches a span.
- There are other ways to carry them. As a decorator:
  `@humax.trace(name="write report", **FP_SPAN)`. On a span a framework
  opened: `opentelemetry.trace.get_current_span().set_attributes(FP_SPAN)`, or
  the framework's own setting, such as `trace_attributes=FP_SPAN` on a Strands
  agent.
- Use one `FP` for the test and for production. Two fingerprints made with
  other spellings, such as `vertex_ai/gemini-3.8-flash` and
  `gemini-3.8-flash`, have two model hashes, and Humax OS then says the model
  differs.
- Hash the prompt template, the same text on every request. A hash of each
  rendered prompt differs on every request, and the prompt is then not
  compared.
- `fingerprint_attributes` refuses what `Eval` refuses, and a fingerprint with
  no part. Call it at start-up, so a bad fingerprint stops the program there
  and not in a request.
- A part is compared when at least 20 live requests carry it.

## Trace a LangGraph or OpenAI Agents SDK agent

`instrument` turns on the framework's spans and sends them to Humax OS with
the rest. It uses the OpenInference instrumentor of the framework, which comes
with the `langgraph` or `openai-agents` extra of this package (see Install).

```python
humax.init(project="my-agent")
humax.instrument("langgraph")        # or "openai-agents"
```

What you get:

- LangGraph and LangChain: a span for the graph and each node, one `LLM`
  span per model call with its messages, model name and settings, and one
  `TOOL` span per tool call. `"langchain"` is accepted as another name.
- OpenAI Agents SDK: a span for the run (`Agent workflow`), one per agent,
  one `LLM` span per model call and one `TOOL` span per function tool.
  `"openai_agents"` and `"agents"` are accepted as other names.

Things to know:

- Call `init` first. The spans go to the tracer provider it set up, so they
  carry the same service name. Pass `tracer_provider=` to use another
  provider, for example one with an in-memory exporter in tests.
- Calling it twice for the same framework does nothing and returns the same
  instrumentor. `humax.instrumented()` lists what is on and
  `humax.uninstrument(name)` turns one off.
- It returns the OpenInference instrumentor. Other keyword arguments go to
  its `instrument` call.
- A missing package raises `HumaxError` with the `pip install` line to run.
  So does a framework version the instrumentor does not support.
- The OpenAI Agents SDK sends its traces to the OpenAI platform by default.
  `instrument("openai-agents")` replaces the SDK's trace processors, so the
  traces go only to Humax OS and tracing needs no OpenAI key. Pass
  `exclusive_processor=False` to keep the SDK's own export too. Do not call
  `agents.set_tracing_disabled(True)` with it: that turns off the spans
  Humax OS would get.

## Trace Claude calls made over plain HTTP

An agent that sends Claude Messages API requests with its own HTTP client
cannot use the Anthropic SDK wrapper. `model_call` and `tool_call` trace each
call and each tool run instead. Install `humax-overrides` first with
`pip install "humax-overrides>=0.1.1"`. Without it they raise `HumaxError`.

```python
humax.init(project="my-agent")

with humax.model_call(payload) as call:     # a "chat <model>" span
    call.response(send(call.payload))       # or call.event(data) for each event of a stream
with humax.tool_call(name, args) as tool:   # an "execute_tool <name>" span
    tool.result(run(name, args))
```

The model span is the one the wrapper writes: the model, the tokens with
cache reads and writes, the messages and the tool calls. Put the calls of one
answer inside one `humax.span`, so they are one request. The `humax-overrides`
README has the options.

## Evaluate an agent from code

This runs your agent on every row of a dataset from Humax OS and scores the
answers with a scorer from Humax OS. It compares the result with the current
version and fails when it is worse.

```python
import os
import humax_sdk as humax
from my_agent import invoke  # your agent

humax.init("my-agent", os.environ["HUMAX_API_KEY"], os.environ["HUMAX_ENDPOINT"])
humax.Eval(dataset="weather-questions", task=lambda row: invoke(row)["result"],
           scorers=["States the true value"], compare_to="current", fail_on="regression").run()
```

What happens:

1. `Eval` reads the dataset (the version of the `compare_to` experiment, so
   the rows pair), calls `task` once per row with the row's input, and uploads
   the outputs.
2. Humax OS scores the outputs with the saved scorers. This is the same code
   the app uses, so the numbers are the same kind of numbers.
3. The result is stored as an experiment with the source "SDK". It prints the
   scores, the comparison and a link to the comparison in the app.
4. With `fail_on="regression"`, a regression raises `humax_sdk.RegressionError`.
   A run that cannot be judged raises `humax_sdk.HumaxError`. It never passes.

A task that raises is stored as an error for that row. It is not scored and it
is not a zero. Humax OS did not run the task, so the cost of the run shows as
unknown.

Things to know:

- `task` gets the row's input as saved in Humax OS and may be sync or async.
  Return a string or JSON. Anything else is sent as its text.
- Scorers that read the run's steps ("tool was called") need Humax OS to run
  the agent, so they are not available here. Use the CLI below for those.
  Judge scorers work and bill the AWS connection set on the judge.
- A judge scorer on an upload has a budget, 5 USD by default (`budget_usd=`),
  checked against an estimate before anything is stored. An upload is limited
  to 20 MB and its outputs are cut at 50,000 characters. Two uploads at most
  are scored at once per workspace.
- A scorer that checks latency is not available here, because Humax OS cannot
  measure your own code. The latency you send is shown but never scored.
- `Eval` takes `repeats`, `concurrency`, `dataset_version`, `agent`, `name`,
  `budget_usd`, `allow_errors`, `local_scorers` and `row_scope` (see "Upload a
  Final check"). With `compare_to`, the
  repeats and the scorers default to the ones of that experiment.

To run only local checks on answers Humax OS already stores, call
`Eval.rejudge(experiment_id, local_scorers={"Check name": check_fn})`.
It returns an `EvalResult` for a new run on the original questions.

### Score with your own code

Some checks are exact domain logic that no built-in scorer covers, for example
"the quoted discount stays inside the approved margin band". Keep them as Python
and report their scores with the upload:

1. In Humax OS, create a check of the type **Reported by your code** and name
   it, for example "Discount band". Set its pass mark and whether plain code
   (`rule`) or a model (`model`) decides it. Or create it from code with
   `Client.ensure_check`:

```python
client = humax.Client()
client.ensure_check(
    "Discount band",
    decides_by="rule",        # "rule" for plain code, "model" for an LLM judge
    threshold=0.75,           # optional pass mark from 0 to 1
    description="Discount stays in the approved band.",
)
```

   `ensure_check` creates a `reported` check when none has that name, refuses an
   existing check of another kind, and fills in `decides_by` on an existing
   `reported` check that has none while leaving its other settings and any
   `decides_by` chosen on the check's page alone. Pass `fill_decides_by=False`
   to leave an existing check as it is even when it does not say, since that
   may be a choice made on its page. With an API key, it needs
   `checks:report` and `scorers:read`. A key may say `"model"`, only on a check
   it created, and never `"rule"`, which takes the check off the judges a bar
   needs validated. For `"rule"` with a key, the check is created without
   `decides_by`, or left as it is, and a warning says to set Rule on the
   check's page. With `fill_decides_by=False`, a check that already existed
   gets no warning: it is returned as it is, so check its `decides_by`. Any other refusal raises.

2. Pass a function under that name in `local_scorers`:

```python
def discount_band(input, output, expected):
    ratio = output["discount_usd"] / input["list_price_usd"]
    low, high = expected["band"]
    return {"score": 1.0 if low <= ratio <= high else 0.0,
            "reason": f"Discount is {ratio:.0%} of list price, band {low:.0%} to {high:.0%}."}

humax.Eval(dataset="quote-requests", task=generate, scorers=["Valid JSON"],
           local_scorers={"Discount band": discount_band}, compare_to="current").run()
```

- The function runs on your machine, next to the task, on every row where the
  task gave an output. It gets `input`, `output`, `expected` and `metadata` by
  keyword, but only the ones it names unless it takes `**kwargs`. It may be async.
- Return a score from 0 to 1, a bool (pass or fail), or a dict with `score`
  and, if you want, `passed` and `reason`. Without `passed`, the check's pass
  mark decides the row.
- A function that raises, or returns anything else, is stored as a scorer
  error for that row. It is never a zero.
- When the check does not apply to a row, for example a discount check on a
  summary with no price quote, `raise NotApplicable("This report has no quote.")` (from
  `humax_sdk`), or return `{"not_applicable": True, "reason": "..."}`. Humax OS
  stores it with no score and no error, counts it apart ("2 do not apply"),
  and leaves the row out of that check's mean, pass rate and comparison.
  Returning `None` is still an error, so a forgotten `return` never reads as
  not applicable.
- A scorer that calls a model, such as an LLM judge, can report what the call
  cost: add `cost_usd`, and if you want `model` and `usage`, to its dict, as for
  `TaskOutput` below. The cost shows on the score and counts in the
  experiment's total. Once one score of a check reports a cost, a score of that
  check without one makes the total partial. A bad value is left out and the
  run says so.
- Humax OS stores the scores and compares and gates on them like any other
  check, but it cannot compute them itself. A check of this type is not
  offered for runs Humax OS makes, such as the Playground or online scoring.
- Over HTTP, each result of `POST /v1/experiments/upload` takes
  `"scores": {"<scorer id>": {"score": 0.8, "passed": true, "reason": "..."}}`,
  `{"not_applicable": true, "reason": "..."}` when the check does not apply to
  that row, or `{"error": "..."}` when your scorer failed on that row. Each may
  also carry `"cost_usd"`, `"model"`, `"tokens_in"` and `"tokens_out"` for the
  scorer's own model call.

### Record the model and its cost

Humax OS does not run your task, so by itself it cannot tell which model
answered or what it cost. Name the model under test with `model`, and return a
`TaskOutput` from the task with what each call used:

```python
import litellm
from humax_sdk import TaskOutput

MODEL = "vertex_ai/gemini-3.8-flash"

def task(row):
    resp = litellm.completion(model=MODEL, messages=build_messages(row))
    return TaskOutput(resp.choices[0].message.content, model=MODEL, usage=resp.usage,
                      cost_usd=litellm.completion_cost(resp),
                      stop_reason=resp.choices[0].finish_reason)

humax.Eval(dataset="support-reports", task=task, scorers=["Grounded"], model=MODEL).run()
```

- `output` is what the checks score. `usage` is a dict or object with
  `input_tokens` and `output_tokens`, or `prompt_tokens` and
  `completion_tokens` as LiteLLM and OpenAI give them. `cost_usd` is the cost
  of the call in US dollars. `stop_reason` is the provider's stop or finish
  reason (at most 64 characters); token-limit stops (`"max_tokens"`,
  `"length"`, `"max_output_tokens"`, `"model_context_window_exceeded"`) fail
  delivery as truncated.
- Humax OS shows the tokens and cost of each row and the total of the
  experiment. A row without a cost makes the total partial. It is never a zero.
- Without `model`, Humax OS names the experiment's model from the models the
  rows report. A row from another model than `model` is sent without its model
  (its cost still counts), and the run says so. Run each model as its own
  experiment, then compare them.
- A value that is not what it says, such as a negative token count or an
  invalid or over-64-character `stop_reason`, is left out of that row, and the
  run says so. The row is still scored.
- A plain return value sends none of this, even a dict with a `usage` key.
- Over HTTP, the upload takes `"model"`, and each result takes `"model"`,
  `"tokens_in"`, `"tokens_out"`, `"cost_usd"` (a number or a decimal
  string such as `"0.0012"`) and `"stop_reason"`.

### Keep your own diagnostics next to the answer

Return the bare answer production gives as `output`, and put your own
diagnostics in `metadata`:

```python
return TaskOutput(report, model=MODEL,
                  metadata={"recovery_guard_drop": dropped, "strict_schema_ok": ok})
```

- Humax OS stores `metadata` with the result and returns it as `metadata` on
  `GET /v1/experiments/{id}/results`. No check scores it, and live match
  never compares it with live requests.
- It is a dict of at most 16,384 characters as JSON. A value JSON cannot
  hold, such as a datetime, is sent as its text. Anything else (not a dict,
  NaN, too long) is left out of that row, and the run says so.
- Local scorers still get the row's `metadata` from the dataset, not this.
- Over HTTP, each result takes `"metadata"` (a JSON object). A larger one is
  refused as `metadata_too_large`.

### Upload a Final check

A task's headline and decisions read a **Final check**: a run of the test
set's Final check rows only (`held_out`). To make one from your own code:

```python
import hashlib

def task(row):
    resp = generate(row)                                   # your code
    return TaskOutput(resp.text, model=resp.model,
                      prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest())

humax.Eval("support-reports", task, local_scorers=checks, model=MODEL, row_scope="held_out").run()
```

- `row_scope` is `"all"` (the default), `"development"` (the Practice rows,
  including rows with no split) or `"held_out"` (the Final check rows). `Eval`
  runs only those rows and the server refuses a row outside the scope.
- An upload never makes itself the Final check, as an API key never starts
  one. A workspace owner, admin or builder marks it with
  `POST /v1/experiments/{id}/final-check`, signed in as themselves. An API key
  gets 403.
- Marking needs a receipt on every answer: the `model` and the `prompt_sha256`
  of the system prompt that answered, the same on every row. Without them the
  mark is refused with `receipts_missing`. The receipt is what lets the owner
  save the version that runs now from the run, and then record Keep current or
  Adopt.
- Over HTTP, the upload takes `"row_scope"`, and each result takes
  `"prompt_sha256"` (64 lowercase hex characters).

### Send the prompt and a fingerprint

Send the system prompt your task uses, and a fingerprint of what it runs. A
prompt fix needs the prompt to edit it. The fingerprint lets Humax OS tell
which part changed between two runs: the prompt, the output schema, the model
and its settings, or the code of a check.

```python
SYSTEM_PROMPT = open("prompts/report.txt").read()   # the text your task sends, the same on every row
SETTINGS = {"temperature": 0.2, "max_output_tokens": 8192}

fp = humax.fingerprint(prompt=SYSTEM_PROMPT, output_schema=Report, model=MODEL, model_settings=SETTINGS)
humax.Eval(dataset="support-reports", task=task, local_scorers={"Report sections": sections},
           model=MODEL, system_prompt=SYSTEM_PROMPT, fingerprint=fp).run()
```

- Hash what production sends. `output_schema` is the schema your code passes
  to the model, as a dict or a pydantic model. `model_settings` holds the
  settings that change answers, such as temperature, top_p, max output tokens,
  seed and stop sequences. Leave out timeouts, retries, project, region and keys.
- A part you do not pass is unknown, and an unknown part never matches.
- `Eval` adds the version of each local scorer: a hash of its function's
  source. That source does not include what the function calls. **A judge
  prompt kept outside the function needs a declared version, or a change to it
  will not show.** Set one on the function and change it with the prompt:
  `sections.humax_version = "4"`. A lambda's version is its own text, not its
  whole line. A function whose source cannot be read, such as a
  `functools.partial`, has no version until you set one, and the run says so.
- The prompt can hold your customer's text. Humax OS keeps it as it keeps the
  uploaded answers: no route returns it, the results retention deletes it, and
  a person erasure masks it. Only its hash shows on the experiment
  (`target.fingerprint`). To keep the text, send the fingerprint alone.
- A prompt over 50,000 characters or with a NUL character, or a fingerprint
  whose `prompt` part is not the hash of `system_prompt`, is refused before
  the task runs.
- The `prompt` part uses the same rule as an answer's own prompt hash
  (`prompt_sha256`): `humax.fingerprint(prompt=SYSTEM_PROMPT)["prompt"]`
  gives both. The answer's hash says what answered, and the fingerprint says
  what the upload ran. When an answer's hash differs, Humax OS refuses the
  upload.
- Over HTTP, the upload takes `"system_prompt"` and `"fingerprint"`. Each part
  is a SHA-256 hex digest computed over UTF-8 prompt text or RFC 8785 canonical
  JSON so Python and TypeScript produce identical hashes.
- Humax OS compares the fingerprint with live requests when production sends
  the same one on its spans:
  [Send the fingerprint from production](#send-the-fingerprint-from-production).

## Read what you set up in the app

```python
humax.list_datasets()
ds = humax.get_dataset("weather-questions")      # rows: id, input, expected
humax.list_scorers()
humax.get_scorer("States the true value")
```

### Fetch a saved configuration by label

Use the connected agent's UUID and a `dev`, `staging` or `prod` label. The
label is `prod` when you leave it out. The key needs `configurations:read`.
Each call resolves the label afresh. Keep the returned version with your run's
records so a later label move does not change what the run records.

```python
client = humax.Client()
try:
    configuration = client.configuration(agent_id="00000000-0000-0000-0000-000000000001", label="prod")
finally:
    client.close()
```

This reads the saved bundle. It does not invoke an agent, apply settings or
move a label. Missing labels and access refusals raise `HumaxError`. The SDK
does not fall back to another label. Prompts and tool descriptions can contain
private information, so do not print the returned content in public logs.

## CLI

The CLI starts an experiment on a connected agent that supports its required
budget. Humax OS runs the agent in your AWS account, with the overrides you
give, and scores it. HTTP targets need the opt-in HTTP check below, because
HTTP costs cannot be measured or capped. A signed-in member can run an HTTP
target in the app without a budget.

```bash
humax eval run --dataset weather-questions --target my-agent \
  --compare-to current --fail-on regression --budget 2
```

`--target` is the name of a connected agent that Humax OS can run. Options:

| Option | Meaning |
|---|---|
| `--compare-to` | An experiment ID, an exact experiment name, or `current` |
| `--fail-on regression` | Exit 1 when the comparison finds a regression |
| `--fail-on-slice DIMENSION` | With `--fail-on`, also exit 1 on a regression in any slice. See below |
| `--scorer NAME` | Repeat for more. Default: the scorers of the `--compare-to` experiment |
| `--system-prompt TEXT` or `--system-prompt-file PATH` | Override the agent's prompt for this run |
| `--model-id ID` | Override the agent's model for this run |
| `--budget USD` | Needed. Most the run may spend. Cut to the server limit |
| `--dataset-version`, `--repeats`, `--concurrency`, `--name` | As in the app |
| `--allow-errors N` | With `--fail-on`, rows with errors that are still fine |
| `--json` | Print one JSON result |

Overrides only work on agents marked as supporting overrides and
non-production.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | Fine. With `--fail-on regression`, there is no regression |
| 1 | `--fail-on regression` and the comparison found a regression, overall or with `--fail-on-slice` in a slice |
| 2 | The command, the key or the connection is wrong, or an unexpected error came before the run started. Nothing was judged |
| 3 | The run cannot be judged. It did not finish, rows had errors, requested scoring is incomplete or errored, or requested scorers could not all be compared |

Ctrl-C and SIGTERM cancel the experiment in Humax OS. Only a regression exits
1. The CLI waits for pending scores after target calls finish, within the same
`--timeout`. A deadline while target calls are running requests cancellation.
A deadline while only scores are pending reports an incomplete result without
cancelling or restarting the completed target run. With `--fail-on regression`,
every requested scorer must have settled results and a comparison.

Use repeats of 3 or more in CI. A baseline of 20 rows with one attempt each is
noisy: the same agent can score 40% and 60% on two runs, and a clearly worse
prompt can still read as "No clear difference". Run the current version in the
app with 3 repeats. `compare_to` and `--compare-to` then use 3 repeats too.

Any CI that can run a command and read its exit code works. Put the key in the
CI secret store, install the package, run the command above, and fail the job
on a non-zero exit.

### Evaluate a branch endpoint

`--agent-endpoint` selects an AgentCore endpoint on the connected runtime for
one run. The name has 1 to 48 letters, digits or underscores and starts with a
letter. Connect another origin as a separate agent. Saved credentials are not
forwarded there. `--endpoint` still means the Humax OS API address. These
options do not deploy an agent or change its connected defaults. Deploy your
branch first, then give the endpoint that serves that commit.

```text
humax eval run --dataset DATASET_ID --target AGENT_ID --agent-endpoint pr_42 --commit FULL_COMMIT_SHA --compare-to current --fail-on regression --budget 1 --report-file evaluation.md --json
```

Take `HUMAX_API_KEY` from your repository's secret store and `HUMAX_ENDPOINT`
as the API address. Do not print the key or put it in command arguments,
artifacts or comments. The key needs `datasets:read`, `scorers:read`,
`agents:read`, `experiments:read` and `experiments:write`.

`--commit` takes a full 40 or 64 character hexadecimal commit SHA and records
what you declare. It does not check which code the endpoint serves. An
explicit endpoint change cannot be marked as the connected agent's current
version. Before the run starts, the CLI checks that the server confirms the
endpoint and commit. If the started experiment does not match, the CLI asks
for it to be cancelled and reports a result that cannot be judged.

`--row-scope development` limits the run to development rows. The default is
`all`. A comparison baseline with pinned row IDs is refused, because the CLI
cannot keep that subset.

### Reports

`--report-file` writes a Markdown summary with the comparison words and
counts and the app link. It leaves out row inputs, outputs and target
credentials. With `--json`, standard output is one result with `exit_code`,
`reason`, `verdict`, `experiment`, `compare` and `link`. Progress goes to
standard error. "No clear difference" is an ordinary verdict. It passes the
regression gate only when all requested scorers have settled, comparable
results.

Keep the evaluation's exit code when you publish a report: 0 means no
regression under the requested gate, 1 a regression, 2 a failure before the
experiment started, and 3 a result that cannot be judged or is incomplete.
Posting a comment does not turn a non-zero exit into a passing check.

### Post the summary on a GitHub pull request

`humax_sdk.publish_pr_comment` posts the summary to a pull request with a
separate repository token. Pass the CLI JSON result, and the repository, PR
number and numeric publisher identity from trusted CI context:

```python
from humax_sdk import publish_pr_comment

publication = publish_pr_comment(
    result, repository=repository, pull_request=pr_number,
    check_key="agent.dataset", github_token=repository_token,
    publisher_id=publisher_id,
)
evaluation_exit_code = publication.evaluation_exit_code
```

The publisher ID is the account or bot that writes comments with that token.
It is not the workflow trigger's `GITHUB_ACTOR_ID` and not a value from a PR
artifact. Use one stable check key per agent and dataset (1 to 80 letters,
digits, dots, underscores or hyphens). Run one publisher at a time per
repository, PR and check key. Never give repository or Humax OS credentials to
code from forks.

The publisher updates its own earlier comment for the same check key and never
edits another author's comment. It talks only to `api.github.com`, does not
follow redirects, and never sends the Humax OS key.

`publication.status` is `created`, `updated`, `unchanged`, `reconciled`,
`failed` or `uncertain`. After a timeout or server error it only reads, to find
out whether the write happened. If the status stays `uncertain`, retry with
`reconcile_only=True`, which never writes.

### Gate on a task's bar

Add `--task <task name or ID>` to check the candidate against an existing
task's current signed bar. The task must belong to the selected agent and
dataset and have a signed bar before the run starts. The key needs
`experiments:read`. The verdict comes from the server. The SDK does not
calculate a second one or change the bar.

A task verdict of `below`, including any must-pass failure, exits 1. `meets`
passes. Unknown, incomplete or conflicting results exit 3. When too few questions
are all that keeps the verdict `below`, the output says "not enough questions" and
the exit code is still 1. With
`--fail-on regression`, both the task and the comparison must pass. Without a
comparison, name the scorers with `--scorer`.

### Fail on a regression in any slice

A clear gain on one slice can hide a regression on another, for example one
language. Add `--fail-on-slice <dimension>` to `--fail-on regression` to
run the paired comparison again on the rows of each value of that slice
dimension. Repeat it for more dimensions. The dimensions are the ones in the
workspace's slice settings, and rows carry their tags in `metadata.slices`.

```bash
humax eval run --dataset questions --target my-agent --compare-to current \
  --fail-on regression --fail-on-slice language --budget 2
```

- Any slice with a regression exits 1, even when the overall comparison is
  an improvement.
- A slice too small to show a difference is reported as too small to tell.
  It is never a pass or a fail. `--slice-min-difference D` (above 0, at most
  1) sets the smallest difference worth catching. A slice that cannot show
  it is too small to tell. By default any clear difference counts. The
  limits use the same planning numbers as the cost estimate.
- Each slice tests an improvement at the alpha split over scorers times
  tested slices. A regression keeps the per-side alpha of the comparison.
- When rows carry a cluster key, each slice counts clusters, as the overall
  comparison does.
- A dimension that no compared row is tagged with, or a server that does not
  send the slice results, exits 3.

The output lists each slice with its result and N, next to the task verdict.
`--json` adds `slice_rule` and the server's `compare.slice_compare`. Without
`--fail-on-slice` the check and its output are exactly as before.

### Development must-pass checks

`--development-must-pass` enforces rows marked `metadata.must_pass: true` in
the dataset version that ran. It selects development rows and cannot be
combined with `--task`, `--row-scope all` or `--row-scope held_out`. One
failed critical case exits 1, whatever the statistical result. Unscored or
incomplete cases exit 3 and are listed as unknown. No marked cases also means
unknown. The result and the PR comment say **development only, not release
acceptance**.

### HTTP agents

A workspace owner or admin first turns on PR checks for the connected HTTP
agent. It is off by default. Changing the agent's address or sign-in turns it
off again. API keys cannot turn it on.

```text
humax eval run --dataset development-check --target connected-http-agent \
  --compare-to current --fail-on regression --http-pr-check \
  --request-limit 10 --budget 1 --row-scope development --report-file report.md
```

The HTTP agent's own cost is not included. `--budget` covers judge model calls
only. `--request-limit` counts requests sent to the agent, including a sign-in
retry, and defaults to 10. The run is serial and stops on an answer it cannot
confirm, a missing judge cost or a full request limit.

## Verify a signed evidence pack

Humax OS can sign an evidence pack for each release decision with your own KMS
key and an RFC 3161 time-stamp. Check a downloaded pack offline with no Humax OS
server address configured:

```bash
pip install "humax-sdk[evidence]"
humax evidence verify evidence-<id>.json --key-fingerprint <sha256 of your key> --tsa-cert tsa-chain.pem
```

It sends nothing. Exit code 0 means every check passed, 1 that a check
failed, 2 that the command or a file is wrong. Without `--key-fingerprint` or
`--public-key` it only shows the pack is unchanged since it was signed, not
who signed it.

## Convert promptfoo results to `results/v1`

If you already run evaluations with [promptfoo](https://www.promptfoo.dev/), convert
your promptfoo JSON export offline into the open `humax.results/1` format:

```bash
humax convert promptfoo promptfoo-results.json \
  --agent-key my-agent \
  --split selection \
  --evidence-class development \
  --model claude-sonnet-4-5 \
  --instruction-sha256 <64-hex-sha256> \
  --corpus-sha256 <64-hex-sha256> \
  --grader-set-sha256 <64-hex-sha256> \
  --output results-v1.json
```

It runs offline using the Python standard library only and sends nothing. Omit
`--output` to write the converted JSON to stdout. When omitted, `--model`,
`--run-id`, `--created-at`, and `--k` are inferred from the promptfoo export
when available. Missing scores, costs, and latencies stay `null` (never `0`),
and execution errors, provider outages, timeouts, and conflicting provider
runtime identities are marked `evaluable: false` and `decision: "blocked"`.

A wrong answer is a fail with its score, and its reason is in `diagnosis`.
promptfoo writes that reason into its `error` field and sets `failureReason` to
`1`, and the converter reads both. Version 0.1.3 and earlier marked such a row as
not scored. When the model that grades an answer failed itself, the row stays
`blocked`, because nothing was graded. promptfoo marks that since 0.121.7. A file
from an older version, or one that does not name its version, keeps every row
with an `error` as `blocked`. So convert the whole export, not only its rows.

In Python:

```python
from humax_sdk import convert_promptfoo_results

doc = convert_promptfoo_results(
    raw_promptfoo_json,
    agent_key="my-agent",
    split="selection",
    evidence_class="development",
)
```

## Report knowledge gaps (`knowledge-flag/v1`)

Mount the write-only `report_knowledge_gap` MCP tool and local JSONL sink offline via `humax_sdk.knowledge_flag` (`KnowledgeFlagTool`, `JsonlFileFlagSink`, `TurnContext`).

## Earlier names

Earlier versions used the import name `aq_sdk`, the command `aq`, and the
environment variables `AQ_API_KEY`, `AQ_ENDPOINT`, and `AQ_UI_URL`. They remain
supported as compatibility aliases: `import aq_sdk` emits a `DeprecationWarning`
and loads `humax_sdk`; `aq` warns on stderr and delegates to `humax`. When both
`HUMAX_*` and `AQ_*` variables are set, `HUMAX_*` takes precedence. `AQError`
is an alias for `HumaxError`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE)
for attribution details. Source and issue tracker:
<https://github.com/humax-os/humax-sdk>.
