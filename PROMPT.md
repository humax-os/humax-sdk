# Humax OS Coding-Agent Setup Prompt

Paste this prompt into a coding agent (Claude Code, Cursor, Codex, or OpenCode) inside an AI agent repository. The coding agent will instrument the agent to export OpenTelemetry or OpenInference spans to Humax OS, configure a local `humax mcp` connection, and confirm that a first trace arrived using allowlisted read checks.

## Goal

Connect this repository's AI agent to Humax OS in three bounded steps:

1. Add OpenTelemetry or OpenInference trace instrumentation pointing to `${HUMAX_ENDPOINT}/v1/otel/v1/traces`.
2. Configure `humax mcp` with `--read-only` and environment-variable secret expansion.
3. Send one local test trace and confirm arrival for this agent's `service.name` using allowlisted read checks only (`humax doctor` and `GET /v1/connected-agents`).

## Prerequisites and Secret Rules

Before editing code, confirm these inputs exist in the environment or ask the user to set them in their shell or secret manager:

- `HUMAX_ENDPOINT`: the Humax OS base URL. Require `https://` for any non-localhost host. Plain `http://` is allowed for `localhost` only.
- `HUMAX_API_KEY`: a least-privilege scoped API key from **Settings -> API keys** in Humax OS.
- Agent `service.name`: the exact **Agent ID in requests** configured for the connected agent in Humax OS.

Use the narrowest scopes required:

- Trace export and arrival check: `traces:write` and `agents:read`.
- Read-only MCP inspection (`humax mcp --read-only`): add `datasets:read`, `scorers:read`, `experiments:read`, and optionally `configurations:read`.
- Bounded Practice candidate runs (only when the user asks to run tests): add `experiments:write` (and `checks:report` only for checks reported by code).

Never write a literal API key into source code, `.mcp.json`, `.cursor/mcp.json`, `.env` files tracked in git, tests, or terminal output.

## Step 1: Instrument the Agent for Trace Export

Inspect the repository first to detect the language, model client, and agent framework. Make the smallest non-breaking edit that exports spans to `POST /v1/otel/v1/traces` with header `Authorization: Bearer ${HUMAX_API_KEY}` and resource attribute `service.name` set to the agent ID.

### Python with `humax-sdk`

Install `humax-sdk` from the workspace wheel (or from PyPI once published):

```bash
pip install "humax-sdk @ https://<your-humax-host>/sdk/humax_sdk-0.1.4-py3-none-any.whl"
# Optional framework extras (OpenInference instrumentors):
pip install "humax-sdk[langgraph] @ https://<your-humax-host>/sdk/humax_sdk-0.1.4-py3-none-any.whl"
pip install "humax-sdk[openai-agents] @ https://<your-humax-host>/sdk/humax_sdk-0.1.4-py3-none-any.whl"
```

For `humax-sdk` setups (except LiteLLM below), initialize tracing once at agent startup so `HUMAX_ENDPOINT` and `HUMAX_API_KEY` are read from the environment:

```python
import humax_sdk as humax

humax.init("<agent-service-name>")
```

Add the framework or client instrumentation that matches the repository:

- LangGraph or LangChain (OpenInference): call `humax.instrument("langgraph")` after `humax.init(...)`.
- OpenAI Agents SDK (OpenInference): call `humax.instrument("openai-agents")` after `humax.init(...)`. Do not call `agents.set_tracing_disabled(True)`.
- `google-genai` SDK (OpenTelemetry GenAI): install `opentelemetry-instrumentation-google-genai`, set `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY`, and call `GoogleGenAiSdkInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())`.
- `google-genai` SDK (OpenInference): install `openinference-instrumentation-google-genai` and call `GoogleGenAIInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())`.
- LiteLLM (OpenTelemetry): use LiteLLM's built-in `otel` callback env vars instead of calling `humax.init(...)` (avoiding a redundant `TracerProvider`). Set `litellm.callbacks = ["otel"]`, `LITELLM_OTEL_V2=true`, `OTEL_EXPORTER=otlp_http`, `OTEL_ENDPOINT="${HUMAX_ENDPOINT}/v1/otel/v1/traces"`, `OTEL_HEADERS="Authorization=Bearer%20${HUMAX_API_KEY}"`, and `OTEL_SERVICE_NAME="<agent-service-name>"`.
- Short-lived scripts or serverless jobs: call `humax.flush()` before exit so buffered spans export.

### TypeScript / Node.js (`@humax-os/sdk`) or Generic OpenTelemetry

- TypeScript / Node.js (`@humax-os/sdk`, ESM-only, installed from a local build tarball or npm once published): use a namespace import (`import * as humax from "@humax-os/sdk"`), call `humax.init({ project: "<agent-service-name>" })`, attach instrumentation so spans are emitted (`await humax.instrument("langgraph")`, `await humax.instrument("openai-agents")`, `humax.wrapAnthropic(client)`, or `humax.span(...)` / `humax.modelCall(...)` / `humax.toolCall(...)`), and call `await humax.flush()` before exit.
- Generic OpenTelemetry or existing Sentry, Arize, or Phoenix tracing: keep existing exporters intact and attach an additional OTLP/HTTP `OTLPSpanExporter` pointing to `${HUMAX_ENDPOINT}/v1/otel/v1/traces` with `Authorization: Bearer $HUMAX_API_KEY` and `service.name` equal to the agent ID, or configure standard environment variables:

```bash
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="${HUMAX_ENDPOINT}/v1/otel/v1/traces"
export OTEL_EXPORTER_OTLP_TRACES_HEADERS="Authorization=Bearer%20${HUMAX_API_KEY}"
export OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf
export OTEL_SERVICE_NAME="<agent-service-name>"
```

## Step 2: Connect the Coding Agent Through `humax mcp`

Configure `humax mcp` over stdio using environment-variable expansion. The `--read-only` flag is opt-in on `humax mcp`; pass `["mcp", "--read-only"]` by default here so write and feedback tools stay off unless the user explicitly asks for bounded Practice candidate runs.

### Claude Code (`.mcp.json` or `~/.claude.json`)

```json
{
  "mcpServers": {
    "humax-os": {
      "command": "humax",
      "args": ["mcp", "--read-only"],
      "env": {
        "HUMAX_ENDPOINT": "${HUMAX_ENDPOINT}",
        "HUMAX_API_KEY": "${HUMAX_API_KEY}"
      }
    }
  }
}
```

### Cursor (`.cursor/mcp.json` or `~/.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "humax-os": {
      "command": "humax",
      "args": ["mcp", "--read-only"],
      "env": {
        "HUMAX_ENDPOINT": "${env:HUMAX_ENDPOINT}",
        "HUMAX_API_KEY": "${env:HUMAX_API_KEY}"
      }
    }
  }
}
```

If `humax` lives inside a virtual environment not on `PATH`, set `"command"` to that environment's Python binary and `"args"` to `["-m", "humax_sdk.mcp", "--read-only"]`.

### Available `humax mcp` Tools

- Read-only inspection tools (always enabled): `list_agents`, `list_tasks`, `list_datasets`, `list_dataset_rows`, `list_checks`, `list_experiments`, `get_experiment`, `get_verdict`, `compare_experiments`, `get_configuration_label`, `list_issues`, `get_issue`, `doctor_preflight`.
- Bounded candidate and check tools (omitted when `--read-only` is passed): `estimate_experiment`, `run_experiment`, `cancel_experiment`, `ensure_reported_check`, `send_feedback`.
- Proposal tools (omitted when `--read-only` is passed): `propose_alert`, `propose_pattern`, `propose_discovery_budget`, `propose_investigation`. Each one stores a request. Nothing changes until a signed-in person accepts it in Humax OS.

Practice-only rule: `list_dataset_rows` and `compare_experiments` access assigned Practice (`development`) rows only, and reading Practice rows reserves them for development even when `--read-only` is set. If you enable MCP tool tracing with `--trace-service humax-mcp`, give it its own service name, never the evaluated agent's `service.name`.

## Step 3: Send One Test Trace and Confirm First-Trace Arrival (Allowlisted Checks Only)

Run one minimal local invocation of the agent and flush spans. Verify that the OTLP export to `POST /v1/otel/v1/traces` succeeds with HTTP 200 and reports zero `rejectedSpans` and no unmapped `service.name` warning in `partialSuccess`.

Confirm arrival in Humax OS using allowlisted read routes only:

1. Run `humax doctor --json` with `HUMAX_ENDPOINT` and `HUMAX_API_KEY` set in the environment, or call `doctor_preflight` through `humax mcp`. This probes `GET /healthz`, `GET /readyz`, `GET /auth/config`, and `GET /v1/connected-agents` without printing secrets. Browser-only checks reporting `skip` are expected for a scoped API key.
2. Because `humax doctor` summarizes trace arrival across all workspace agents rather than one specific agent, verify your exact agent directly via `GET /v1/connected-agents` using `list_agents` in `humax mcp` (or `humax_sdk.Client().agents()`, or an authenticated `GET /v1/connected-agents` request with `Authorization: Bearer ${HUMAX_API_KEY}`).
3. Locate the agent entry whose `service_name` equals your configured `service.name` and verify that `first_trace_at` or `last_trace_at` is non-null (and `trace_count_24h` is above zero for recent traffic).

API keys cannot read raw trace payloads. Have a signed-in workspace member inspect individual trace content in Humax OS under **Live -> Requests**.

## Step 4: Governance Boundaries (Human-Only Actions)

You and your scoped API key must strictly respect the Humax OS governance boundary, which is enforced both by `humax mcp` and by the Humax OS API allowlist. Never attempt or claim to perform any of these human-only actions:

- Never sign a quality bar (Task Bar).
- Never accept or validate a check or judge, and never set `decides_by` to `rule`.
- Never record a release decision, adopt a version, or mark a Final check.
- Never edit or create a dataset, confirm expected answers, or submit or adjudicate human review labels.
- Never read Final check (`held_out`) questions or answers.
- Never deploy to production, change production agent defaults, delete agents, change retention or privacy settings, or mint API keys.
- Never request a human browser session token or call HTTP routes outside the API key allowlist.
