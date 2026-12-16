# Knowledge Flag v1 Specification

- **Status:** Draft (v1)
- **Schema identifier:** `knowledge-flag/v1`
- **Schema:** [`schema.json`](schema.json) (JSON Schema Draft 2020-12)
- **MCP tool:** `report_knowledge_gap(kind, item_ref?, observed, suggested_fix?)`

---

## 1. Overview

`knowledge-flag/v1` is a runtime-neutral, write-only edge contract that lets any agent runtime (AgentCore, Foundry, LangGraph, or custom orchestrators) record suspected gaps in curated knowledge without requiring a hosted curation service.

During normal execution, an agent calls the `report_knowledge_gap` MCP tool when it notices missing, wrong, stale, or conflicting knowledge. The runtime enriches the flag with trusted turn metadata (`agent_id`, `session_id`, `trace_id`, `taint`, and `acl_scope`), enforces per-session and per-agent daily caps, appends a single schema-valid record to a write-only sink (such as a local JSON Lines file), and returns a non-blocking acknowledgement so the agent turn continues uninterrupted.

---

## 2. Core Invariants

1. **Write-only trust boundary (Control 12):** `report_knowledge_gap` MUST ONLY append records to a downstream proposal queue or local file sink. It MUST NEVER read back queued flags, list pending flags, or mutate any curated knowledge bundle or live agent configuration.
2. **Turn taint propagation:** Every flag MUST record `taint` (`{ "tainted": boolean, "sources": string[] }`) sourced from the runtime's turn state, never cleared or overridden by untrusted tool arguments. Downstream curators MUST treat tainted flag text as untrusted input subject to scanning and review before drafting changes.
3. **ACL scope preservation:** Every flag MUST record `acl_scope` (`visibility`, plus optional `principal_id`, `on_behalf_of`, and `scopes`) injected from the runtime's caller identity context. Downstream curation MUST ensure that any curated knowledge derived from a flag never has a read audience wider than the narrowest `acl_scope` of its cited sources, preventing data read on behalf of one user from leaking into shared knowledge.
4. **Configurable rate caps:** Flag emission is opt-in per agent and MUST enforce both a `per_session` cap and a `per_agent_per_day` (UTC day) cap.
5. **Non-blocking acknowledgements:** Tool invocations MUST return a structured acknowledgement and MUST NOT raise an unhandled error that derails the active agent turn:
   - `{"status": "recorded", "flag_id": "<id>"}` when accepted and written to the sink.
   - `{"status": "capped", "reason": "session_cap" | "daily_cap"}` when a cap is reached (nothing is written).
   - `{"status": "ignored", "reason": "<code>"}` when disabled, when arguments fail validation, or when the sink is unavailable (nothing is written).
6. **Strict schema closedness:** Top-level records, `taint`, and `acl_scope` disallow undeclared properties (`additionalProperties: false`).

---

## 3. MCP Tool Surface

An MCP server implementing `knowledge-flag/v1` exposes a single tool in `tools/list`:

- **Name:** `report_knowledge_gap`
- **Arguments:**
  - `kind` (string, required): `"missing" | "wrong" | "stale" | "conflicting"`
  - `item_ref` (string | null, optional, max 500 chars): Identifier of the affected knowledge page, skill, or source reference.
  - `observed` (string, required, 1..4000 chars): Description of the observed knowledge gap or discrepancy.
  - `suggested_fix` (string | null, optional, max 4000 chars): Suggested correction or pointer to the authoritative source.

Identity, taint, and ACL scope fields are NOT accepted as tool arguments; they MUST be bound from the runtime's authenticated turn context.

---

## 4. Record Format

### 4.1 Top-Level Fields

| Field | Type | Required | Constraints / Description |
|---|---|---|---|
| `schema_version` | string | Yes | Constant `"knowledge-flag/v1"`. |
| `flag_id` | string | Yes | Non-empty unique flag identifier (1..128 chars, e.g. UUIDv4). |
| `recorded_at` | string | Yes | RFC 3339 date-time string (e.g. `"2026-11-23T12:00:00Z"`). |
| `kind` | string | Yes | One of `"missing"`, `"wrong"`, `"stale"`, `"conflicting"`. |
| `item_ref` | string \| null | Optional | Affected knowledge page, skill, or source ref (max 500 chars). |
| `observed` | string | Yes | Non-empty description of what was observed (1..4000 chars). |
| `suggested_fix` | string \| null | Optional | Optional suggested correction or authoritative reference (max 4000 chars). |
| `agent_id` | string | Yes | Stable agent identifier (1..256 chars). |
| `session_id` | string | Yes | Session identifier for the turn (1..256 chars). |
| `trace_id` | string \| null | Optional | Optional trace pointer for the originating turn (max 256 chars). |
| `taint` | object | Yes | Turn taint metadata (see §4.2). |
| `acl_scope` | object | Yes | Caller ACL scope metadata (see §4.3). |

### 4.2 `taint` Object

| Field | Type | Required | Constraints / Description |
|---|---|---|---|
| `tainted` | boolean | Yes | Whether the turn observed untrusted or external tool outputs. |
| `sources` | array of string | Yes | List of taint source identifiers (each 1..256 chars; empty array when untainted). |

### 4.3 `acl_scope` Object

| Field | Type | Required | Constraints / Description |
|---|---|---|---|
| `visibility` | string | Yes | Read audience level: `"shared"`, `"team"`, `"user"`, or `"restricted"`. |
| `principal_id` | string \| null | Optional | Caller or runtime principal identifier (max 256 chars). |
| `on_behalf_of` | string \| null | Optional | End-user identifier when executing on behalf of a specific user (max 256 chars). |
| `scopes` | array of string | Optional | Active ACL group, tenant, or resource scope identifiers (each 1..256 chars). |

---

## 5. Local File Sink Format

The reference local file sink appends one UTF-8 JSON object conforming to [`schema.json`](schema.json) per line (`\n`-terminated, JSON Lines / `.jsonl`), opened in write-only append mode with exclusive file locking so concurrent turns do not interleave partial records.

---

## 6. Conformance Fixtures

- **Valid fixtures** (`fixtures/valid/`):
  - `missing.json` — `kind: "missing"` in a shared, untainted turn with `item_ref: null`.
  - `wrong.json` — `kind: "wrong"` referencing a concept page with a `suggested_fix` in a team-scoped turn.
  - `stale.json` — `kind: "stale"` raised in a tainted, user-scoped turn carrying `principal_id` and `on_behalf_of`.
  - `conflicting.json` — `kind: "conflicting"` raised in a tainted, restricted-scope turn with multiple taint sources.
- **Invalid fixtures** (`fixtures/invalid/`):
  - Rejected records covering bad `kind`, missing/empty `observed`, missing/invalid `acl_scope`, missing `taint`, unsupported `schema_version`, invalid `recorded_at`, and undeclared extra properties, indexed in [`fixtures/invalid/manifest.json`](fixtures/invalid/manifest.json).
