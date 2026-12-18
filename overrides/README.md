# humax-overrides

Opt-in prompt, model, and inference overrides for Strands, LangGraph, OpenAI
Agents SDK, and Anthropic SDK agents, so [Humax OS](https://github.com/humax-os/humax-sdk)
can test a changed system prompt, a different model, max tokens, or reasoning
effort against a deployed non-production agent without a new deployment.

Requires Python 3.10 or newer. Zero required runtime dependencies. Licensed
under the Apache License, Version 2.0.

## Install

Install from PyPI:

```bash
pip install humax-overrides
```

With optional extras:

```bash
pip install "humax-overrides[otel]"           # OpenTelemetry span attributes
pip install "humax-overrides[langgraph]"      # LangGraph / LangChain adapter
pip install "humax-overrides[openai-agents]"  # OpenAI Agents SDK adapter
pip install "humax-overrides[anthropic]"      # Anthropic SDK wrapper
```

### Install from a local build or self-hosted wheel

If you are building from source or installing in an air-gapped environment:

```bash
pip install ./humax_overrides-0.1.2-py3-none-any.whl
```

The package has no required dependencies and works completely offline without
any Humax OS server address set. OpenTelemetry is used automatically when
installed. The framework adapters import their framework only when called;
`humax_overrides.anthropic` never imports `anthropic` and inspects the client
object directly.

## What it does

For one request it:

1. Reads `aq_overrides` (`system_prompt`, `model_id`, `max_tokens`,
   `reasoning_effort`) from the request payload. Every key is optional.
   Contract version 4 also accepts the separately authorized `caller_context`
   selector described below.
2. Applies them for that call only, and only when the deployment sets
   `AQ_NON_PRODUCTION=true`. Without that variable the overrides are ignored
   and the response says so.
3. Records `humax.override.model_id` and `humax.override.system_prompt_sha256` as
   span attributes, plus `humax.override.applied` and `humax.override.ignored`, and
   `humax.override.max_tokens` and `humax.override.reasoning_effort` when set.
4. Returns an `aq` object next to the answer:

```json
{"result": "agent answer",
 "aq": {"model_id": "eu.amazon.nova-pro-v1:0",
        "system_prompt_sha256": "…",
        "overrides_applied": true,
        "max_tokens": 1024,
        "reasoning_effort": null}}
```

`max_tokens` and `reasoning_effort` are the values the call used: the
override, or the agent's own setting. Humax OS treats a missing or different echo
as an error.

`resolve` raises `OverrideError` when:

- `aq_overrides` is not an object, or a prompt or model value is not a
  non-empty string,
- it has any key other than `system_prompt`, `model_id`, `max_tokens`,
  `reasoning_effort`, or `caller_context` (a misspelt `system_promt` must not
  run the default prompt silently, and `temperature` or `top_p` are not part of
  the contract),
- `system_prompt` is longer than 20,000 characters (`max_system_prompt_chars`),
- `model_id` is not in `allowed_models`,
- `max_tokens` is not a whole number from 1 to 64,000,
- `reasoning_effort` is not `low`, `medium` or `high`,
- the model has no reasoning, or the call would send a setting the provider
  rejects with reasoning. See the next two sections.

## Reasoning effort per model family (Bedrock)

This is what `resolve` does by default, with `provider="bedrock"`.

`reasoning_effort` becomes a field in Bedrock's `additionalModelRequestFields`.
The helper checks the model the call uses, after a `model_id` override.
Inference profile prefixes such as `eu.` or `global.` are ignored.

| Family | Models | Field sent | Refused with |
|---|---|---|---|
| Amazon Nova 2 | `amazon.nova-2-lite-v1:0` | `{"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "<effort>"}}` | high effort with temperature, top_p or max tokens |
| Claude, adaptive thinking | Sonnet 4.6, Opus 4.6, Opus 4.7, Opus 4.8, and the Claude 5 models | `{"thinking": {"type": "adaptive"}, "output_config": {"effort": "<effort>"}}` | temperature or top_p |
| Claude, thinking budget | 3.7 Sonnet, Sonnet 4, Opus 4, Sonnet 4.5, Opus 4.5, Haiku 4.5 | `{"thinking": {"type": "enabled", "budget_tokens": N}}` with N 1,024, 4,096 or 16,384 for low, medium, high | temperature or top_p, and max tokens not above N |
| Any other model | | nothing | always: the model does not support reasoning effort |

The thinking budget per effort is Humax OS's default mapping (1,024 is the
Bedrock minimum). Bedrock rejects temperature and top_p while Claude thinks, and
temperature, top_p and max tokens with high effort on Nova 2. The helper never
sends them together. It refuses the call and says which setting is in the way,
because the setting is the agent's own and Humax OS does not change it. An agent
that sets a temperature therefore runs Claude reasoning or Nova 2 high effort
only after it drops that setting.

`allowed_models` is a required argument. Pass the model IDs the deployment
may run, and keep the execution role's Bedrock permissions to the same list.
The agent fails the call rather than quietly running its default, so an
experiment never scores the wrong prompt or model.

## Reasoning effort on OpenAI models

OpenAI takes reasoning effort as a request parameter, so there is no field to
build. With `provider="openai"`, `resolve` only checks that the model can
take it, and the framework adapter sends it.

| Models | `reasoning_effort` |
|---|---|
| o-series (`o3`, `o4-mini` and newer), GPT-5 (`gpt-5`, `gpt-5-mini`, `gpt-5.1` and so on) | Sent. Refused when the agent sets temperature or top_p, which OpenAI rejects with reasoning |
| GPT-4o, GPT-4.1, GPT-4, GPT-3.5, `o1-mini`, `o1-preview`, the `-chat` variants of GPT-5 | Refused: the model does not support reasoning effort |
| Any other name, such as an Azure OpenAI deployment name | Sent unchecked. The provider answers for it |

Azure deployment names say nothing about the model behind them, so the
helper cannot check them. A wrong effort then fails in Azure and Humax OS shows
the call as an error.

### Pick the rules per model

`provider` is an argument of `resolve`:

| `provider` | Rules |
|---|---|
| `"bedrock"` (default) | The Bedrock table above. Unknown models are refused |
| `"openai"` | The OpenAI table above |
| `"auto"` | Picked per call from the model ID, see below. Any other provider is refused for `reasoning_effort` |

`provider_of(model_id)` reads the model ID the way `"auto"` does. A prefix in
LangChain's `init_chat_model` style or the Agents SDK style names the
provider: `openai:` and `openai/` and `azure_openai:` mean OpenAI,
`bedrock:` and `bedrock_converse:` mean Bedrock, any other prefix (such as
`anthropic:` or `litellm/`) means another provider. A bare name that starts
like an OpenAI model (`gpt-`, `o3`) is OpenAI. Anything else, such as a
Bedrock model ID or ARN, is Bedrock.

`resolved.provider` says whose rules were checked. The adapters use it to
pick the model class.

## Describe

Humax OS's Playground asks the agent for its current prompt and allowed models
with `{"aq_describe": true}`. The answer also names the contract version (8) and
the `aq_overrides` keys the agent takes, so Humax OS shows only those controls.
`describe` answers it without a model call, and only when `AQ_NON_PRODUCTION`
is set. Call it first in the entrypoint:

```python
described = describe(payload, system_prompt=SYSTEM_PROMPT, model_id=MODEL_ID,
                     allowed_models=ALLOWED_MODELS)
if described is not None:
    return described
```

With it, the Playground shows the real prompt, lets a change add to it, and
lists only the models the agent allows. Without it, the prompt box starts
empty and Humax OS warns that typed text replaces the whole prompt.

## Use it in a Strands agent

```python
from humax_overrides import describe, record_span_attributes, resolve, respond
from strands import Agent
from strands.models import BedrockModel

@app.entrypoint
def invoke(payload, context=None):
    described = describe(payload, system_prompt=SYSTEM_PROMPT, model_id=MODEL_ID,
                         allowed_models=ALLOWED_MODELS)
    if described is not None:
        return described
    resolved = resolve(payload, system_prompt=SYSTEM_PROMPT, model_id=MODEL_ID,
                       allowed_models=ALLOWED_MODELS, max_tokens=1024)
    attributes = record_span_attributes(resolved)  # current span
    agent = Agent(
        # model, max_tokens, and the reasoning field when reasoning_effort is set
        model=BedrockModel(**resolved.bedrock_model_kwargs()),
        system_prompt=resolved.system_prompt,
        tools=TOOLS,
        trace_attributes=attributes,  # Strands copies these onto its agent span
    )
    return respond(str(agent(payload["prompt"])), resolved)
```

Set the flag only on non-production deployments:

```bash
agentcore deploy --env AQ_NON_PRODUCTION=true
```

Humax OS sends overrides only to agents marked `supports_overrides` and
`non_production`. Both the agent flag and the Humax OS setting must agree.

## Nodes and call receipts (contract version 6)

An agent that runs parts of its work on their own models in the same process,
such as a supervisor with subagents, declares those parts as nodes. Humax OS
can then change one node's model, max tokens or reasoning effort, and check
which model every call of the answer used.

```python
from humax_overrides import CallReceipts, Node, describe, record_span_attributes, resolve, respond
from humax_overrides.strands import agent_model, node_model

NODES = {"stations": Node("eu.amazon.nova-micro-v1:0", max_tokens=512),
         "observations": Node("eu.amazon.nova-lite-v1:0", max_tokens=1024)}

@app.entrypoint
def invoke(payload, context=None):
    described = describe(payload, system_prompt=SYSTEM_PROMPT, model_id=MODEL_ID,
                         allowed_models=ALLOWED_MODELS, nodes=NODES)
    if described is not None:
        return described
    resolved = resolve(payload, system_prompt=SYSTEM_PROMPT, model_id=MODEL_ID,
                       allowed_models=ALLOWED_MODELS, max_tokens=1024, nodes=NODES)
    receipts = CallReceipts()
    stations = Agent(model=node_model(resolved, "stations", receipts), tools=[find_stations], ...)
    observations = Agent(model=node_model(resolved, "observations", receipts), tools=[...], ...)
    supervisor = Agent(model=agent_model(resolved, receipts), system_prompt=resolved.system_prompt,
                       tools=[ask_stations, ask_observations],
                       trace_attributes=record_span_attributes(resolved))
    return respond(str(supervisor(payload["prompt"])), resolved, calls=receipts)
```

- `aq_overrides.nodes` maps a node name to `model_id`, `max_tokens` and
  `reasoning_effort`. A node the agent did not declare is refused, and so is
  any other key. Each node's model must be in `allowed_models`, or be the
  node's own model, and follows the same reasoning rules as the agent's model.
  Without `AQ_NON_PRODUCTION` the change is ignored and the answer says so.
- `resolved.node(name)` is the node's settings for this call, with
  `bedrock_model_kwargs()` like `resolved`. `agent` is reserved for the
  agent's own model and cannot name a node.
- `node_model` and `agent_model` build Strands' `BedrockModel` (or
  `model_class`) and wrap it so every model call adds a receipt: the node,
  the model, the tokens from the model's usage event, and its max tokens and
  reasoning effort. A call with cache read or write tokens reports `tokens_in`
  of `null`, because a receipt has no cache field. The receipt also goes on
  Strands' model span as `aq.call.*` attributes. The wrapper does not change
  what the model gets or returns. `receipt_model` wraps a model you built
  yourself.
- `respond(..., calls=receipts)` puts the receipts in `aq.calls`, and the
  answer echoes every node's settings in `aq.nodes`.
- `describe(..., nodes=NODES)` lists the nodes and adds their models to
  `allowed_models`.

Humax OS treats a row as not applied when a changed node is not echoed, when
`aq.calls` is missing, or when a receipt of that node names another model,
max tokens or effort. It prices the answer from the receipts, each call at
its own model. A call without token counts makes the cost unknown.

`CallReceipts.record(node, model_id, tokens_in=..., tokens_out=...)` records a
call from any framework. Without a span it starts an `aq.model_call` span for
the receipt, when OpenTelemetry is installed.

## Cheap first, then a strong model (contract version 7)

The agent answers with a cheap model and asks a strong model only when its own
accept check fails. This runs in the agent's code, at the point where it builds
its model. Humax OS is never in the request path. Humax OS only sends a setting
to try and reads the receipts.

```python
from humax_overrides import CallReceipts, describe, resolve, respond
from humax_overrides.strands import cheap_first

def cites_station(result) -> float:      # the agent's own check, a score from 0 to 1
    ...

ACCEPT_CHECKS = {"cites_station": cites_station}

resolved = resolve(payload, ..., accept_checks=list(ACCEPT_CHECKS))   # and routing=Routing(...) for a default
if resolved.routing is not None:
    receipts = CallReceipts()
    result, routed = cheap_first(resolved, receipts,
                                 lambda model: Agent(model=model, system_prompt=resolved.system_prompt, tools=TOOLS),
                                 prompt, ACCEPT_CHECKS)
    return respond(str(result), resolved, calls=receipts, routed=routed)
```

- `aq_overrides.routing` takes `cheap_model_id`, `strong_model_id` and
  `accept: {kind, threshold}`. Both models must be in `allowed_models` and
  differ. The kind must be one of `accept_checks`, the threshold a number from
  0 to 1. An agent without `accept_checks` refuses the key. With the agent's
  own `routing`, a request may change part of it. It cannot go with
  `model_id` or `reasoning_effort` in the same request.
- `cheap_first` calls the cheap model, scores the answer, and calls the strong
  model when the score is under the threshold. A check that raises or gives no
  score from 0 to 1 counts as failed, so an unchecked cheap answer is never
  kept. Every call's receipt has `routing_step` (`cheap` or `strong`) and
  `escalated`, on the receipt and on the span.
- `respond(..., routed=routed)` adds `escalated`, `accept_score` and
  `answered_by` to `aq.routing`, next to the setting the call used.
- `describe(..., accept_checks=..., routing=...)` lists the checks and the
  default setting, and adds both models to `allowed_models`.

Humax OS treats a row as not applied when the echo or the receipts do not match
the setting it sent. Its model test can compare up to three settings against
the cheap model alone and the strong model alone.

> **Warning: the agent's own routing runs in production.** A setting from
> Humax OS applies only with `AQ_NON_PRODUCTION`. A `routing=Routing(...)`
> you pass to `resolve` is your own code, so it applies without the flag and
> routes production traffic too. Humax OS has no quality floors, kill switch or
> audit for it. This holds for both routing modes.

## Strong first, then step down (contract version 8)

The session starts on `strong_model_id` and steps down to `cheap_model_id` on
later calls when `stepdown_allowed` allows it. All four framework adapters —
`humax_overrides.strands`, `humax_overrides.langgraph`,
`humax_overrides.openai_agents`, and `humax_overrides.anthropic` — run this
step-down via `strong_first_stepdown` (or `route` for agents supporting both
modes). Humax OS checks version 8 describe answers, echoes, and call receipts;
server-resolved quality floors, cheap-first drift reconciliation, and UI controls
follow in later releases.

```python
from humax_overrides import CallReceipts, resolve, respond
from humax_overrides.strands import route

resolved = resolve(payload, ..., accept_checks=list(ACCEPT_CHECKS),
                   routing_modes=["cheap_first", "strong_first_stepdown"])
if resolved.routing is not None:
    receipts = CallReceipts()
    # Use strong_first_stepdown(resolved, receipts, build_agent, prompt) for step-down only,
    # or route(...) when the agent supports both cheap_first and strong_first_stepdown.
    result, routed = route(
        resolved, receipts,
        lambda model: Agent(model=model, system_prompt=resolved.system_prompt, tools=TOOLS),
        prompt, ACCEPT_CHECKS,
    )
    return respond(str(result), resolved, calls=receipts, routed=routed)
```

- `aq_overrides.routing.mode` is `cheap_first` or `strong_first_stepdown`. A
  request without `mode` is version 7 cheap first and echoes exactly as in
  version 7.
- `strong_first_stepdown` needs `stepdown: {"min_turn": ..., "max_prefix_tokens":
  ...}` and takes `pin_strong` (true or false). It refuses `accept`.
  `cheap_first` needs `accept` and refuses `stepdown` and `pin_strong`.
  `min_turn` is a whole number of 0 or more, `max_prefix_tokens` of 1 or more.
  `strong_to_cheap_price_ratio` is not part of version 8, and the helper
  refuses it as an unknown key.
- `routing_modes` lists the modes your code runs. It is `cheap_first` by default
  when you pass `accept_checks`. A request for another mode is refused.
  `describe(..., routing_modes=..., accept_checks=..., routing=...)` lists
  `routing.modes`, `accept_checks` (`[]` when `cheap_first` is omitted), and
  `default` for every routing-enabled agent, including
  `strong_first_stepdown`-only agents and step-down defaults.
- `stepdown_allowed(index, previous_call_tokens, routing)` decides one model
  call. `index` is the call's `aq.calls` index, counting every call of the
  request, node calls too. `previous_call_tokens` is `tokens_in + tokens_out`
  from the previous call's receipt, or `None` when unknown. The call stays on
  the strong model when `pin_strong` is true, when `index` is below `min_turn`,
  when the tokens are unknown, or when they are above `max_prefix_tokens`.
  `decision.reason` says which. Call 0 has no previous call, so its prefix is 0.
  Ask before each call until it allows the step-down, then keep the request's
  later calls on the cheap model.
- `strong_first_stepdown` wraps the adapter's model or client (`stepdown_model`
  in OpenAI Agents, `stepdown_client` in Anthropic) so each invocation evaluates
  `stepdown_allowed`, switches from `strong_model_id` to `cheap_model_id` at
  the first allowed call, and keeps subsequent calls on `cheap_model_id`.
- Each receipt carries `decision.routing_step` (`strong_prefix`,
  `cheap_stepdown`, or `strong_pinned` when `pin_strong: true` was sent),
  `routing_mode`, `stepdown_reason` on a strong call and `stepdown_turn` on a
  cheap call. They go on the model or `aq.model_call` span as `aq.call.*` too.
- `RoutedAnswer(False, None, model_id, routing_mode, stepdown_turn=...)` adds
  `routing_mode` and `stepdown_turn` to `aq.routing`, next to the setting's
  `pin_strong`. `answered_by` stays the model ID of the last call (falling back
  to `strong_model_id` when zero calls ran).

## Use it in a LangGraph agent

`humax_overrides.langgraph` turns a resolved override into the chat model, the
system message and the run config of a LangGraph or LangChain agent.
Resolve with `provider="auto"` and model IDs in `init_chat_model` style.

```python
from humax_overrides import describe, record_span_attributes, resolve, respond
from humax_overrides.langgraph import chat_model, run_config, system_message
from langchain_core.messages import HumanMessage

def handle(payload):
    described = describe(payload, system_prompt=SYSTEM_PROMPT, model_id="openai:gpt-4.1-mini",
                         allowed_models=ALLOWED_MODELS)
    if described is not None:
        return described
    resolved = resolve(payload, system_prompt=SYSTEM_PROMPT, model_id="openai:gpt-4.1-mini",
                       allowed_models=ALLOWED_MODELS, max_tokens=1024, provider="auto")
    record_span_attributes(resolved)
    graph = build_graph(chat_model(resolved).bind_tools(TOOLS))
    state = graph.invoke({"messages": [system_message(resolved), HumanMessage(payload["prompt"])]},
                         config=run_config(resolved))
    return respond(state["messages"][-1].content, resolved)
```

| Function | Returns |
|---|---|
| `chat_model(resolved, **extra)` | `ChatOpenAI`, `AzureChatOpenAI` (for `azure_openai:<deployment>`) or `ChatBedrockConverse`, built with the call's settings |
| `chat_model_kwargs(resolved)` | The keyword arguments for those classes: `model` (bare name), `max_tokens`, `temperature`, `top_p`, and `reasoning_effort` (OpenAI) or `additional_model_request_fields` (Bedrock) |
| `init_chat_model_kwargs(resolved)` | The same for `init_chat_model`, with the prefixed ID and `model_provider` when the ID has no prefix |
| `system_message(resolved)` | The `SystemMessage` with the call's prompt |
| `run_config(resolved, config=None)` | A run config with the `humax.override.*` values in its `metadata`, merged over `config` |
| `chat_model(resolved, node="router", receipts=receipts)` | The model of a declared node, with a callback that adds a receipt per call. Without `node`, the agent's own model, recorded as `agent` |
| `receipt_callback(receipts, node, settings)` | The LangChain callback alone, for a model you build yourself. `chat_model_kwargs(resolved.node(name))` gives that node's settings |
| `cheap_first(resolved, receipts, build_graph, prompt, accept_checks, *, model_factory=None, **extra)` | Runs cheap-first routing with a receipt-recording chat model proxy, escalating to strong when the check fails |
| `strong_first_stepdown(resolved, receipts, build_graph, prompt, *, model_factory=None, **extra)` | Runs step-down routing with a `StepdownModel` proxy across `invoke`, `ainvoke`, `stream`, `astream`, `bind_tools` and `with_structured_output` |
| `route(resolved, receipts, build_graph, prompt, accept_checks=None, *, model_factory=None, **extra)` | Dispatches to `cheap_first` or `strong_first_stepdown` from `resolved.routing` |

`chat_model` needs `langchain-openai` for OpenAI and Azure OpenAI models and
`langchain-aws` for Bedrock models. For any other provider, build the model
yourself from `chat_model_kwargs` or pass `model_factory(settings, **extra)` to
the routing helpers. `build_graph(model)` may return either a compiled graph
with `.invoke(prompt)` or a callable taking `prompt`. A reasoning effort the
adapter cannot map raises `OverrideError`.

## Use it in an OpenAI Agents SDK agent

`humax_overrides.openai_agents` runs a copy of your agent with the call's
prompt, model and model settings. The agent you defined once is never
changed.

```python
from agents import Agent, ModelSettings, Runner
from humax_overrides import record_span_attributes, respond
from humax_overrides.openai_agents import apply, describe_agent, resolve_for_agent

AGENT = Agent(name="Support", instructions=SYSTEM_PROMPT, model="gpt-4.1-mini",
              model_settings=ModelSettings(max_tokens=1024), tools=TOOLS)

async def handle(payload):
    described = describe_agent(payload, AGENT, allowed_models=ALLOWED_MODELS)
    if described is not None:
        return described
    resolved = resolve_for_agent(payload, AGENT, allowed_models=ALLOWED_MODELS)
    record_span_attributes(resolved)
    result = await Runner.run(apply(AGENT, resolved), payload["prompt"])
    return respond(str(result.final_output), resolved)
```

| Function | Does |
|---|---|
| `resolve_for_agent(payload, agent, *, allowed_models, env=None, authenticated_caller=None, normal_context=None, allowed_contexts=None, context_resolver=None)` | `resolve` with `provider="openai"`, the agent's own model settings and optional trusted host context arguments |
| `describe_agent(payload, agent, *, allowed_models, env=None, allowed_contexts=None, context_resolver=None)` | `describe` with the agent's instructions, model and configured context capability |
| `apply(agent, resolved, *, model_factory=None)` | `agent.clone(...)` with `instructions`, `model` and `model_settings` for the call |
| `model_settings(resolved, base=None)` | `ModelSettings(max_tokens=..., reasoning=Reasoning(effort=...))` merged over `base` |
| `resolve_for_agent(..., nodes=[BILLING])`, `describe_agent(..., nodes=[BILLING])` | Declare other agents of the run, such as handoff targets, as nodes named after each agent's `name`, with its model and model settings as defaults |
| `resolve_for_agent(..., routing=..., accept_checks=..., routing_modes=...)`, `describe_agent(...)` | Forward routing defaults, accept checks, and supported modes to `resolve` and `describe` |
| `apply_node(BILLING, resolved)` | A copy of the node agent with its node's model and model settings. Its own instructions stay |
| `receipt_hooks(receipts)` | `RunHooks` for `Runner.run(..., hooks=...)` that add a receipt after every model call, named after the agent that made it |
| `stepdown_model(resolved, receipts, *, model_factory=None, **extra)` | `Model` proxy for `strong_first_stepdown` routing across `get_response` and `stream_response` |
| `cheap_first(resolved, receipts, run_agent, prompt, accept_checks, *, model_factory=None, **extra)` | Async helper (`await cheap_first(...)`) calling `run_agent(model, prompt)` on the cheap model and escalating to strong on failed/missing accept checks |
| `strong_first_stepdown(resolved, receipts, run_agent, prompt, *, model_factory=None, **extra)` | Async helper running `run_agent(stepdown_model(...), prompt)` with per-call step-down receipts and `aq.model_call` spans |
| `route(resolved, receipts, run_agent, prompt, accept_checks=None, *, model_factory=None, **extra)` | Async helper dispatching to `cheap_first` or `strong_first_stepdown` from `resolved.routing` |

The agent's instructions must be a fixed string, so Humax OS can show and
replace them. An agent built on a model object, for example
`OpenAIChatCompletionsModel` with an Azure OpenAI client, keeps that object
while the model is unchanged. To let Humax OS switch it, pass `model_factory`,
a function that gets the model ID and returns the model object:

```python
apply(AGENT, resolved, model_factory=lambda name: OpenAIChatCompletionsModel(model=name, openai_client=azure))
```

## Use it with the Anthropic SDK

`humax_overrides.anthropic` is for an agent that calls Claude through the
Anthropic SDK directly: `Anthropic`, `AsyncAnthropic`, `AnthropicVertex` or
`AnthropicBedrock`, sync or async. It suits an agent on Google Cloud (Cloud Run
services and jobs) as well as anywhere else. Wrap the client once where the
agent builds it. Call sites do not change.

```python
import anthropic
import humax_sdk as humax
from humax_overrides.anthropic import wrap

humax.init("invoice-classifier")                      # sends spans to Humax OS
client = wrap(anthropic.AsyncAnthropic())             # the client the agent already builds
```

Every `messages.create` (also with `stream=True`), `messages.parse` and
`messages.stream` call then gets one model span. So does the same call on
`client.beta.messages`, and a call through `with_raw_response`. The SDK's tool
runner (`client.beta.messages.tool_runner`) gets one span for each model call
it makes. A call that fails ends its span with the error.

| Attribute | Value |
|---|---|
| `gen_ai.operation.name` | `chat` |
| `gen_ai.provider.name` | `anthropic` for `Anthropic` and `AsyncAnthropic`, `gcp.vertex_ai` for `AnthropicVertex`, `aws.bedrock` for `AnthropicBedrock` |
| `cloud.region` | The Vertex client's `region` (`global`, `eu`, `europe-west1` ...) or the Bedrock client's `aws_region`. On the Claude API, the request's `inference_geo`, then the `usage.inference_geo` of the response |
| `gen_ai.request.model`, `gen_ai.response.model` | The model as sent and as answered |
| `gen_ai.usage.input_tokens` | All input tokens: Anthropic's `input_tokens` plus cache reads and cache writes, as the GenAI convention and the SDK's own spans count them |
| `gen_ai.usage.output_tokens` | `output_tokens` |
| `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_creation.input_tokens` | The cache reads and writes, 0 when there are none |
| `aq.usage.cache_creation.ephemeral_1h_input_tokens` | The cache writes kept for one hour, when the response splits them |
| `gen_ai.agent.name` | `agent_name`, else `AQ_AGENT_NAME`, else the Cloud Run service or job name (`K_SERVICE`, `CLOUD_RUN_JOB`) |
| `aq.run_id` | The `run_id` of `run()`, else `AQ_RUN_ID`, else the Cloud Run job execution (`CLOUD_RUN_EXECUTION`) |
| `aq.task_id` | `task_id`, when you pass it |
| `gen_ai.system_instructions`, `gen_ai.input.messages`, `gen_ai.output.messages` | Text, tool calls and tool results, after your `redact` function |
| `gen_ai.tool.definitions`, `aq.content.tools_recorded` | The tool definitions of the request, and their number. A JSON list of `{"type": "function", "name": ..., "description": ..., "parameters": ...}`, after your `redact` function. Set only when the span carries all of them: every tool is a plain custom tool (a name, a description and an input schema), and the list fits one attribute. They are never cut. Otherwise neither is set, and `aq.content.not_recorded` counts the tools |
| `aq.content.not_recorded` | Set when the request held something the span does not carry: tool definitions that were not recorded, a tool choice, a structured output format (`output_format`), content blocks such as images and documents, MCP servers (`mcp_servers`), or the earlier messages of a thread that the API holds (`thread`). A JSON object of kinds and counts, for example `{"image": 2, "tool_choice": 1, "tools": 3}`. Never content. Humax OS does not replay such a request |
| `aq.fingerprint.*` | `aq.fingerprint.version` (1) and each hash part present when you pass `fingerprint=fp` (from `humax_sdk.fingerprint(...)`) to `wrap` or `run` |
| `humax.override.*` | What the call used, as for every adapter |

If the SDK's own OpenTelemetry spans are on too, they nest under this span,
and Humax OS counts the tokens once.

**Your own client wrapper.** Many agents send every call through a wrapper of
their own, for cost logging or input budgets. Wrap theirs, so `wrap` is outermost:

```python
client = wrap(UsageLogger(anthropic.AsyncAnthropic()))   # wrap theirs: needs a `messages` attribute
```

Being wrapped by it (`UsageLogger(wrap(anthropic.AsyncAnthropic()))`) works only
when the wrapper does not inspect `client.messages`. After `wrap`, `client.messages`
is this package's proxy, so a wrapper that tells sync from async by the class name
of `client.messages` (looking for `Async` in it) takes an async client for a sync
one. The call still answers, but that wrapper's own usage rows are lost. When in
doubt, wrap theirs.

The provider and region are read from the SDK client inside your wrapper.
Pass `provider=` and `region=` only when the wrapper hides it. When you wrap an
SDK client directly, `wrap` returns that SDK client itself, so type checks keep
working and `with_options` returns a wrapped client. When you wrap your own
wrapper, `wrap` returns your wrapper (or a thin proxy if its `messages` attribute
cannot be replaced), and `with_options` on it is not re-wrapped: it returns a
plain SDK client with no span and no override. Wrapping twice does nothing.

**Redaction before export.** `wrap(client, redact=fn)` runs `fn` on every text
before it goes on a span: the system prompt, message text, tool arguments,
tool results and the tool definitions. Return the text to send, or `None` to
leave it out. The tool definitions are one JSON text. If `fn` leaves them out,
renames a tool or breaks the JSON, they are not recorded. If `fn` raises, the
span carries no content at all and sets `aq.redaction.failed`. Humax OS
redaction still runs on what arrives.

**One request, one answer.** In a service, put the handler in `run(payload)`.
The model calls of the request then sit under one agent span, and
`aq_overrides` in the payload applies to them:

```python
from humax_overrides.anthropic import run

async def handle(payload):
    with run(payload) as request:
        answer = await classify(payload["prompt"])     # calls client.messages.create(...)
    return request.respond(answer)                     # {"result": ..., "aq": {...}}
```

`request.respond` echoes what the last model call used, a receipt per call
in `aq.calls` and the trace ID in `aq.trace_id`. A call with cache tokens has
`tokens_in` of `null` in its receipt, because a receipt has no cache field.
For describe requests, call `humax_overrides.describe` with the agent's prompt
and model, as in the Strands example above.

**Overrides.** `system_prompt`, `model_id`, `max_tokens` and `reasoning_effort`
change the call's `system`, `model`, `max_tokens`, and `thinking` with
`output_config.effort`, only when `AQ_NON_PRODUCTION` is true. A new prompt
keeps the cache point of the call's last system block. The effort joins the
call's own `output_config`. Pass the models an override may use as
`wrap(client, allowed_models=[...])`. None are allowed by default. Without the
flag nothing the call sends changes, and the span and the answer say the
override was ignored.

Reasoning effort follows the Claude rows of the Bedrock table above
(`provider="anthropic"`, `anthropic_reasoning_params`). It reads every
client's model names: `claude-sonnet-4-5`, `claude-sonnet-4-5@20250929` on
Vertex, `eu.anthropic.claude-sonnet-4-5-20250929-v1:0` on Bedrock.

A job without a request payload, such as a scheduled batch job, takes the
override from `AQ_OVERRIDES` (a JSON object, the same keys) or from the JSON
file `AQ_OVERRIDES_FILE` names, for example one file per run. A payload
override in `run()` comes first. Both need `AQ_NON_PRODUCTION`. Without it the
variables are not even read.

**Batches.** `messages.batches.create` applies the override to every request
and writes one span per request, with `aq.batch` true, `aq.batch.id` and
`aq.batch.custom_id`. Each request is one answer: the root of its own trace,
an agent span with the request's messages. Its trace and span IDs come from
the batch ID and the custom ID. When `messages.batches.results` is read
later, in the same process or a separate harvest job, each result adds the
model span with the tokens and the answer under its request. A result that
errored, expired or was canceled ends its span with that error. The IDs need
the OpenTelemetry SDK, which `humax.init` installs. Without it each result gets
a span of its own, not joined. The SDK's Vertex client has no batches, so a
batch job on Google Cloud uses `Anthropic` or `AsyncAnthropic`.

**Raw responses.** A call through `with_raw_response`, `messages.with_streaming_response`
or `messages.batches.with_raw_response` returns the SDK's own response or context-manager
object unchanged. Its span records usage, tokens, output and errors (using `parse` for raw
non-streaming calls, deterministic batch IDs for raw batches, and passive read/parse
observation for `messages.with_streaming_response`). When only the caller can read the
answer, the span has the request and the override, but no tokens and no
answer. That is a raw response with `stream=True`, and
`client.with_streaming_response`.

**Calls the agent sends itself.** An agent that sends Messages API requests
with its own HTTP client, not the SDK, puts `model_call` around each call and
`tool_call` around each tool run. The model span is the one `wrap` writes,
with the same options. `provider` is `anthropic` unless you pass another one.

```python
from humax_overrides.anthropic import model_call, tool_call

with model_call(payload) as call:
    call.response(send(call.payload))          # send call.payload: it holds a test override
with model_call({**payload, "stream": True}) as call:
    call.feed_sse(lines)                       # sync line/chunk iterable, or call.event(data)
async with model_call({**payload, "stream": True}) as call:
    async for line in lines:                   # or call.sse_chunk(chunk) / call.event(data)
        call.sse_line(line)
with tool_call(name, args, call_id=block["id"]) as tool:
    tool.result(run(name, args))               # error="..." marks a tool that returns its error
```

Both `model_call` and `tool_call` support `with` and `async with`. `call.sse_line(line)`
and `call.feed_sse(lines)` accept `str` or `bytes` SSE lines/chunks, ignore comments,
blank lines, `[DONE]`, and invalid JSON fail-open, and pass parsed event dicts to
`call.event(data)`. A `message_start` starts the answer again, so put the block around the
retries of one call. The tool span, `execute_tool <name>`, has
`gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.tool.call.arguments` and
`gen_ai.tool.call.result`: text as it is, anything else as JSON, after your
`redact` function, each cut to the length limit of the messages. Open it next
to the model calls, not inside `model_call`. An exception in either block ends
the span with the error and is raised again. An `error` answer or stream event
given to `model_call` ends its span with the error type too.

**Routing (contract versions 7 and 8).** `humax_overrides.anthropic` also
exports `stepdown_client`, `cheap_first`, `strong_first_stepdown`, and `route`
for agents using the Anthropic SDK directly (sync or async):

```python
from humax_overrides import CallReceipts, resolve, respond
from humax_overrides.anthropic import route

resolved = resolve(payload, system_prompt=SYSTEM_PROMPT, model_id=MODEL_ID,
                   allowed_models=ALLOWED_MODELS, max_tokens=1024, provider="anthropic",
                   accept_checks=list(ACCEPT_CHECKS),
                   routing_modes=["cheap_first", "strong_first_stepdown"])
if resolved.routing is not None:
    receipts = CallReceipts()
    # Sync `run_agent`: call `route(...)` directly. Async `run_agent`: `await route(...)`.
    result, routed = route(
        resolved, receipts, run_agent, payload["prompt"], ACCEPT_CHECKS,
        client=anthropic_client,
    )
    return respond(result, resolved, calls=receipts, routed=routed)
```

- Pass either an existing sync/async `client` or `client_factory(settings, **extra)`.
  When both are omitted, `stepdown_client` defaults lazily to sync `Anthropic`,
  while `cheap_first`, `strong_first_stepdown`, and `route` build `Anthropic`
  or `AsyncAnthropic` lazily based on `run_agent`.
- `stepdown_client(resolved, receipts, client=None, *, client_factory=None, **extra)`
  wraps `.messages` (`create`, `stream`, `parse`, `with_raw_response`, plus
  `beta.messages`) and re-wraps `with_options` / `copy`, evaluates
  `stepdown_allowed` before each call, switches `model` while keeping each
  call's own `system` and `max_tokens` unless overridden in `aq_overrides`,
  records receipts, stamps `aq.call.*` attributes onto the `chat <model>` span,
  and latches `stepdown_turn` atomically on the first completed
  `cheap_stepdown` call.
- Consistent with `wrap` and `run`, a call whose usage includes cache read or
  creation tokens reports `tokens_in: null` in its receipt, so
  `stepdown_allowed` keeps the next call strong with `unknown_tokens`.
- `cheap_first`, `strong_first_stepdown`, and `route` return `(result,
  RoutedAnswer)` directly for synchronous `run_agent`, or a coroutine resolving
  to `(result, RoutedAnswer)` when `run_agent` returns an awaitable. When zero
  calls run in `strong_first_stepdown`, `answered_by` falls back to
  `routing.strong_model_id`.

## Report the actions an answer claims

Humax OS checks the tools an agent says it used against the trace. It never
guesses them from the answer text, so the agent reports them in its `aq` object:

```python
return respond(answer, resolved, claimed_actions=["send_email"], unavailable_tools=[])
```

An empty list means the agent claims no action. Without the argument, the check
says not checked. The check covers this list only.

## Pinned skills (contract version 5)

`skills` is an ordered list of `{runtime_ref, sha256}` pins. Enable it only by
passing an explicit host-owned `skill_catalog` to `resolve` and `describe`.
The catalog contains `Skill(runtime_ref, name, version, sha256, reader)` objects.
The reader is a host callback that returns the exact UTF-8 artifact text.
Requests cannot supply a reader, path, URL, command or skill instructions.
The non-production flag is still required. Unknown pins, duplicate pins and
two versions of the same named skill are refused. `[]` clears selected skills.

`resolved.skills` contains selected artifacts for this call only. Selection
does not load instructions. When the host's trigger policy calls for one,
call `skill.load(span)` in a tool span and use the returned instructions.
The helper verifies the bytes and records name, version, hash and runtime in
`aq.skill.*` attributes. It does not log instruction contents or execute scripts.
The ordinary `aq.skills` echo confirms selected pins, not observed loading.

For absence checks, the host also records its runtime reference and marks
`aq.skills.capture_complete=true` on the invocation agent span only after the
loading path and answer finish. Retain actual load span IDs in
`aq.skills.load_span_ids` and their count in `aq.skills.load_count`, including
an explicit empty manifest when none loaded. Roll-up counts cannot detect a
lost load span. `record_span_attributes` supplies the selected
pins and catalog identities. Missing capture remains unknown. Hash verification
does not establish safety or answer quality; retain independent trigger,
non-trigger, hostile-skill and answer checks.

## Approved test caller contexts (contract version 4)

A context selector uses the existing `aq_overrides` object:

```json
{"prompt": "same fictional question",
 "aq_overrides": {"caller_context": {"version": 1, "identity_ref": "test-entity-a"}}}
```

The selector contains only a non-identifying, approved test reference, 1–64
letters, digits, `_` or `-`, starting with a letter or digit. It cannot assert
an employer, country, agency, group, authenticated caller or permission.
The runtime's server-owned mapping selects the approved test principal;
its normal context resolver derives that principal's attributes and access.
Use a new reference when the approved context changes. Keep real identities
and that mapping private and outside dataset inputs and prompt text.

`resolve` accepts four optional host-supplied keyword arguments:

- `authenticated_caller`: the caller verified by the runtime's existing
  authentication path, never read from the request body.
- `normal_context`: the ordinary context that caller would use.
- `allowed_contexts`: an explicit mapping from authorized authenticated
  callers to `{opaque_test_reference: server_owned_principal}` mappings.
  The default grants no test identities. Do not construct this mapping from
  user claims or use wildcard principals.
- `context_resolver`: the runtime's synchronous normal context resolver,
  called with the mapped server principal only after authorization. It must
  raise on denial or return `None`; failures produce a sanitized
  `OverrideError`. An awaitable result is refused.

The host must pass `resolved.effective_context` to its **existing normal
request authorization and tool/retrieval path**. Resolving a context does
not make a model-only adapter apply it. The helper does not change process
globals, workspace roles or permissions. Do not add a parallel impersonation
path. Missing configuration, unauthorized callers/references, raw attribute
claims, malformed selectors and unsupported versions fail before resolution.
The environment flag alone never authorizes a context change.

The OpenAI Agents adapter accepts these same four host arguments in
`resolve_for_agent`. Pass the mapping and resolver to `describe_agent` as
well, so configured hosts advertise the capability without exposing the
mapping. For example, after the host has authenticated the caller:

```python
resolved = resolve_for_agent(
    payload, AGENT, allowed_models=ALLOWED_MODELS,
    authenticated_caller=verified_caller,
    normal_context=ordinary_context,
    allowed_contexts=approved_test_contexts,
    context_resolver=resolve_normal_context,
)
```

These values come from the host, not `payload`. The host must then use
`resolved.effective_context` in its normal request authorization and
tool/retrieval path. `apply(AGENT, resolved)` changes model controls only;
it does not attach an authorization context or execute a request. An
unchanged default caller still uses the original `normal_context` object.

Humax OS dataset-write/run permissions allow submitting a reference; Humax OS
does not authorize the selected identity. The host mapping keyed by its verified
`authenticated_caller` is the sole identity authorization boundary. If several
Humax OS users or workspaces reach a runtime through the same authenticated
role, they share its allowed test identities. Do not treat a workspace/user
label or request field as a separately authenticated caller. The runtime owner
must explicitly approve that shared scope or use distinct verified callers in
its integration.

With no selector, `effective_context` is the original `normal_context` object.
With `AQ_NON_PRODUCTION` disabled it also remains that same object, the test
resolver is never called, and the receipt says:

```json
{"caller_context": {"status": "ignored", "reason": "non_production_disabled"}}
```

A successful resolution reports only
`{"version":1,"identity_ref":"test-entity-a","status":"resolved"}` in
`aq.caller_context`, and matching `aq.caller_context.version`,
`aq.caller_context.identity_ref` and `aq.caller_context.status` span attributes.
The effective context and authenticated caller are excluded from receipts,
span attributes and `Resolved`'s representation. Resolution does not set the
model-controls `overrides_applied` flag. It is **not** proof that the host
used that context for retrieval or that an access policy passed.

Pass the same `allowed_contexts` and `context_resolver` to `describe` to
advertise this capability. Unconfigured hosts omit the key. Describe never
lists the authorized callers, references or mapped principals.

In Humax OS dataset cases, put the selector in `metadata.caller_context`,
alongside `input` and `expected`. The existing dataset version freezes and
hashes it. Humax OS sends it through `aq_overrides.caller_context` only for
opted-in non-production **AgentCore** targets and requires the matching
resolution receipt. Other target kinds refuse context cases. SDK-uploaded
context results are recorded as unsupported errors without scoring; even an
uploaded matching receipt is client-supplied and cannot attest execution.
Row-supplied prompt/model controls remain stripped. Global experiment controls
and the case selector are composed without changing either snapshot. A missing,
ignored or mismatched context receipt is an error, never an ordinary-context
score. Stored comparisons and task acceptance also verify the original receipt
and its experiment/case/attempt binding; historical scores remain intact while
unverified context evidence cannot establish acceptance.

## Fail-open proxy routing (`wrap_fail_open`)

Use `wrap_fail_open` to route an `httpx` client, an SDK client wrapping `httpx`,
or a callable through a proxy and fall back directly to the provider before the
first response byte on connect errors, timeouts, or gateway failures:

```python
import httpx
from humax_overrides import wrap_fail_open

client = wrap_fail_open(
    httpx.Client(base_url="https://provider.example/v1"),
    proxy_base_url="http://proxy.example:4000/v1",
)
```

- When `proxy_base_url` is omitted, `wrap_fail_open` reads
  `AQ_ROUTING_PROXY_URL`. Setting `AQ_ROUTING=off` disables proxy routing and
  sends requests directly.
- When a proxy is active, either `client.base_url` or `direct_base_url` must be
  set to an absolute `http://` or `https://` URL (the same check applies to
  `FailOpenTransport` and `AsyncFailOpenTransport`). Otherwise `wrap_fail_open`
  raises `ValueError` so requests to unrelated hosts (and their authorization
  headers) are not sent to the proxy. When no proxy is set, clients without a
  base URL keep working unchanged.
- Wrapping `httpx` clients requires the optional `httpx` `v0.x` package
  (`pip install "httpx<1"`). Wrapping callables works without `httpx`.
- **`httpx2` support:** Both `httpx2` (used by recent `anthropic` and `openai`
  Python SDK releases) and `httpx` `v0.x` are supported, including side by side
  in the same process. Pass either client (or an SDK client wrapping one) to
  `wrap_fail_open`, and install whichever optional package you use.

## Earlier names

Earlier versions used the import name `aq_overrides` and the span attribute
prefix `aq.override.*`. `import aq_overrides` remains supported as a deprecated
alias that emits a `DeprecationWarning` and re-exports `humax_overrides`, and
`get_override_attribute` reads `humax.override.*` first with fallback to
`aq.override.*`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE)
for attribution details. Source and issue tracker:
<https://github.com/humax-os/humax-sdk>.
