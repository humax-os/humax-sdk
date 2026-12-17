# Humax OS Open Edge Contracts & SDKs (`humax-os/humax-sdk`)

Apache-2.0 open edge contracts, offline evidence pack verifier, client SDKs, and
opt-in agent override shim for **Humax OS**.

## Repository Layout

| Directory | Package / Contract | Description |
|---|---|---|
| [`PROMPT.md`](PROMPT.md) | Coding-Agent Setup Prompt | Copy-paste setup prompt that instruments an AI agent with OpenTelemetry or OpenInference, checks first-trace arrival via allowlisted read endpoints, and connects `humax mcp`. |
| [`skills/humax-connect/`](skills/humax-connect/SKILL.md) | Claude Code & Cursor Skill | Agent skill ([`SKILL.md`](skills/humax-connect/SKILL.md)) and Cursor rule ([`humax-connect.mdc`](skills/humax-connect/humax-connect.mdc)) for instrumenting an agent and connecting through `humax mcp --read-only`. |
| [`specs/`](specs/README.md) | Open Edge Specifications | Versioned JSON Schema Draft 2020-12 contracts and valid/invalid conformance fixtures for [`evidence-pack/v1`](specs/evidence-pack/v1/SPEC.md), [`results/v1`](specs/results/v1/SPEC.md), [`portable-export/v1`](specs/portable-export/v1/SPEC.md), [`knowledge-flag/v1`](specs/knowledge-flag/v1/SPEC.md), and [`agent-feedback/v1`](specs/agent-feedback/v1/SPEC.md). |
| [`python/`](python/README.md) | [`humax-sdk`](python/pyproject.toml) | Python SDK, `humax` CLI, offline signed evidence pack verifier (`humax evidence verify`), offline promptfoo-to-`results/v1` converter (`humax convert promptfoo`), write-only `report_knowledge_gap` (`humax_sdk.knowledge_flag`), and drop-in `send_feedback` helper + JSONL sink (`humax_sdk.feedback`). |
| [`typescript/`](typescript/README.md) | [`@humax-os/sdk`](typescript/package.json) | TypeScript / JavaScript SDK (Node.js 20.3+, ESM), `humax-js` CLI, OpenTelemetry tracing, and cross-language fingerprint utilities. |
| [`overrides/`](overrides/README.md) | [`humax-overrides`](overrides/pyproject.toml) | Zero-dependency Python shim for opt-in non-production prompt, model, and inference overrides across Strands, LangGraph, OpenAI Agents SDK, and Anthropic SDK agents. |

## Quick Start

### Python SDK & Offline Evidence Verifier

```bash
pip install humax-sdk
pip install "humax-sdk[evidence]"
```

Verify a signed evidence pack completely offline (no Humax OS server required):

```bash
humax evidence verify specs/evidence-pack/v1/fixtures/valid/signed-release-pack.json \
  --public-key specs/evidence-pack/v1/fixtures/valid/signed-release-pack.key.pem \
  --tsa-cert specs/evidence-pack/v1/fixtures/valid/signed-release-pack.tsa-root.pem
```

### TypeScript / JavaScript SDK

```bash
npm install @humax-os/sdk
```

### Agent Override Shim (Python)

```bash
pip install humax-overrides
```

### Coding-Agent Setup (Claude Code & Cursor)

Give a coding agent [`PROMPT.md`](PROMPT.md) or install the [`humax-connect`](skills/humax-connect/SKILL.md) skill:

- **Claude Code / Agent Skills:** copy `skills/humax-connect/SKILL.md` into `.claude/skills/humax-connect/SKILL.md` (or `~/.claude/skills/humax-connect/SKILL.md`).
- **Cursor:** copy `skills/humax-connect/humax-connect.mdc` into `.cursor/rules/humax-connect.mdc`.

Both configure OpenTelemetry or OpenInference export to `/v1/otel/v1/traces`, verify first-trace arrival with `humax doctor` and `GET /v1/connected-agents`, and connect `humax mcp --read-only` using environment-variable secret expansion (`${HUMAX_API_KEY}` / `${env:HUMAX_API_KEY}`). Human-only governance actions (signing quality bars, accepting checks or judges, recording decisions, editing datasets, reading Final check answers, and deploying to production) remain structurally out of reach.

## Running Tests & Spec Conformance Locally

```bash
# Python SDK
cd python && pip install -e ".[test,evidence]" && pytest tests/

# Overrides shim (requires the Python SDK in the same environment)
cd overrides && pip install -e ../python -e ".[test,otel]" && pytest tests/

# TypeScript SDK
cd typescript && npm ci && npm run check

# Open Edge Contract Specs (Draft 2020-12 schemas + valid/invalid fixtures + offline verifier)
pip install -e "./python[evidence]" "jsonschema>=4.20"
python scripts/validate_specs.py
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE)
for attribution details.
