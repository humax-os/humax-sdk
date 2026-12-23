---
name: humax-connect
description: Instrument an AI agent with OpenTelemetry or OpenInference to send traces to Humax OS, configure Claude Code or Cursor through humax mcp, and confirm first-trace arrival with allowlisted read checks.
---

# Connect an Agent to Humax OS (`humax-connect`)

Use this skill when connecting an AI agent repository to Humax OS for tracing and bounded inspection through `humax mcp`.

## Secret and Scope Rules

- Read `HUMAX_ENDPOINT` and `HUMAX_API_KEY` from the shell environment or secret store. Never hardcode an API key in source code, MCP config files, tests, or logs.
- Require `https://` for `HUMAX_ENDPOINT` unless targeting `localhost`.
- Request the least-privilege API key scopes needed: `traces:write` and `agents:read` for trace export and arrival checks, plus `datasets:read`, `scorers:read`, `experiments:read`, and optional `configurations:read` for `humax mcp --read-only`. Add `experiments:write` (or `checks:report`) only when the user explicitly requests bounded Practice candidate runs.

## Step 1: Add OpenTelemetry or OpenInference Instrumentation

Inspect the codebase to identify the runtime and framework, then make the smallest edit that exports spans to `POST /v1/otel/v1/traces` with `Authorization: Bearer ${HUMAX_API_KEY}` and resource attribute `service.name` equal to the agent's **Agent ID in requests** in Humax OS:

1. **Python (`humax-sdk`):** install from the workspace wheel (`pip install "humax-sdk @ https://<your-humax-host>/sdk/humax_sdk-0.1.4-py3-none-any.whl"`, or with extras such as `pip install "humax-sdk[langgraph] @ https://<your-humax-host>/sdk/humax_sdk-0.1.4-py3-none-any.whl"` or `[openai-agents]`). Call `humax.init("<agent-service-name>")` at startup, enable the framework hook (`humax.instrument("langgraph")` or `humax.instrument("openai-agents")` for OpenInference, `GoogleGenAiSdkInstrumentor` with `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY` or OpenInference `GoogleGenAIInstrumentor` for `google-genai`), and call `humax.flush()` before short-lived processes exit. For LiteLLM, configure `litellm.callbacks = ["otel"]`, `LITELLM_OTEL_V2=true`, `OTEL_EXPORTER=otlp_http`, `OTEL_ENDPOINT="${HUMAX_ENDPOINT}/v1/otel/v1/traces"`, `OTEL_HEADERS="Authorization=Bearer%20${HUMAX_API_KEY}"`, and `OTEL_SERVICE_NAME="<agent-service-name>"` instead of calling `humax.init(...)`.
2. **TypeScript / Node.js (`@humax-os/sdk`, ESM-only):** install from the local build tarball (or npm once published), import with `import * as humax from "@humax-os/sdk"`, call `humax.init({ project: "<agent-service-name>" })`, attach instrumentation so spans are emitted (`await humax.instrument("langgraph")`, `await humax.instrument("openai-agents")`, `humax.wrapAnthropic(client)`, or `humax.span(...)` / `humax.modelCall(...)` / `humax.toolCall(...)`), and call `await humax.flush()` on exit.
3. **Existing OpenTelemetry / OpenInference setup:** keep existing exporters untouched and add a second OTLP/HTTP `OTLPSpanExporter` targeting `${HUMAX_ENDPOINT}/v1/otel/v1/traces` with `Authorization: Bearer $HUMAX_API_KEY` and `service.name` set to the agent ID.

## Step 2: Connect Through `humax mcp`

The `--read-only` flag is opt-in on `humax mcp`. Pass `["mcp", "--read-only"]` by default here so write, proposal and feedback tools (`estimate_experiment`, `run_experiment`, `cancel_experiment`, `ensure_reported_check`, `propose_alert`, `propose_pattern`, `propose_discovery_budget`, `propose_investigation`, `send_feedback`) stay omitted unless the user explicitly asks for bounded Practice candidate runs.

Claude Code (`.mcp.json` or `~/.claude.json`):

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

Cursor (`.cursor/mcp.json` or `~/.cursor/mcp.json`):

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

Read-only MCP tools are `list_agents`, `list_tasks`, `list_datasets`, `list_dataset_rows`, `list_checks`, `list_experiments`, `get_experiment`, `get_verdict`, `compare_experiments`, `get_configuration_label`, `list_issues`, `get_issue`, and `doctor_preflight`. Reading `list_dataset_rows` or `compare_experiments` accesses assigned Practice (`development`) rows only and reserves read rows for development even when `--read-only` is set.

## Step 3: Send One Test Trace and Confirm First-Trace Arrival

Trigger one local agent request and flush buffered spans. Confirm arrival using allowlisted read checks only:

1. Verify `POST /v1/otel/v1/traces` returned HTTP 200 without `rejectedSpans` or an unmapped `service.name` warning in `partialSuccess`.
2. Run `humax doctor --json` (or call `doctor_preflight` via `humax mcp`) to verify host reachability (`GET /healthz`, `GET /readyz`, `GET /auth/config`), API key auth, and workspace-level agent status. Browser-only checks reporting `skip` are expected for a scoped API key.
3. Because `humax doctor` checks aggregate trace presence across the workspace, confirm your specific agent by querying `GET /v1/connected-agents` via `list_agents` in `humax mcp` (or `humax_sdk.Client().agents()`, or an authenticated `GET /v1/connected-agents` request) and checking that the entry matching `service_name` has a non-null `first_trace_at` or `last_trace_at` (and `trace_count_24h` > 0 for recent traffic).

Do not attempt to read raw trace payloads with an API key. A signed-in user inspects individual traces in Humax OS under **Live -> Requests**.

## Governance Boundaries (Must Not Cross)

Never attempt, automate, or claim to perform human-only governance actions:

- Never sign a quality bar (Task Bar).
- Never accept or validate a check or judge, and never set `decides_by` to `rule`.
- Never record a release decision, adopt a version, or mark a Final check.
- Never edit or create a dataset, confirm expected answers, or adjudicate human review labels.
- Never read Final check (`held_out`) questions or answers.
- Never deploy to production, alter production agent defaults, delete agents, change retention settings, or mint API keys.
