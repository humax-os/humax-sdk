# Agent Feedback v1 Specification

- **Schema identifier:** `agent-feedback/v1` ([`schema.json`](schema.json), JSON Schema Draft 2020-12)
- **MCP tool:** `send_feedback(kind, observed, tool?, suggested_fix?, intent?)`

## 1. Overview & Invariants

`agent-feedback/v1` is a runtime-neutral, write-only contract letting any MCP server or agent runtime record structured tool feedback from an active turn onto OpenTelemetry span attributes (`aq.feedback.*`) and/or a local JSON Lines file sink.

1. **Write-only & non-blocking:** `send_feedback` MUST ONLY append records to the active span or write-only sink, MUST NEVER read back stored feedback, and MUST return a structured acknowledgement (`recorded`, `capped`, or `ignored`) without raising into the active turn.
2. **Caller identity binding:** `caller` (`principal_id`, `on_behalf_of`, `acl_visibility`, `scopes`) and turn pointers (`turn_id`, `span_id`, `trace_id`) MUST come from trusted runtime context and MUST NEVER be accepted as tool arguments.
3. **Secret scrubbing:** Runtimes MUST strip NUL bytes and redact URL credentials, bearer tokens, `humax_live_*` / `aq_live_*` keys, cloud access keys, provider secrets, and JWTs before writing span attributes or JSONL lines.
4. **Closed schema:** Top-level records and `caller` enforce `additionalProperties: false`.

## 2. Record Format & Canonical Span Attributes

Top-level fields: `schema_version` (`"agent-feedback/v1"`), `feedback_id` (1..128), `recorded_at` (RFC 3339), `tool` (<=256 | null), `kind` (`"bug" | "confusing" | "missing" | "slow" | "other"`), `observed` (1..4000), `suggested_fix` (<=4000 | null), `intent` (<=1000 | null), `turn_id` / `span_id` / `trace_id` (<=256 | null), and `caller` (`principal_id`, `on_behalf_of`, `acl_visibility` in `"shared" | "team" | "user" | "restricted"`, `scopes: string[]`).

**Span attributes are the primary record.** Humax OS trace ingest preserves span attributes (applying the same redaction/hygiene rules as span I/O) and drops custom span events. Runtimes MAY optionally also emit an `aq.feedback` span event (`emit_event=True`), but consumers MUST read these attributes:

| Span Attribute | Source | Presence |
|---|---|---|
| `aq.feedback.schema_version` | `schema_version` | Always (`"agent-feedback/v1"`) |
| `aq.feedback.id` / `status` / `retention_class` | `feedback_id`, status, `"S"` | `status` always (`recorded`/`capped`/`ignored`); others when recorded |
| `aq.feedback.kind` / `observed` | `kind`, `observed` | Always when recorded |
| `aq.feedback.tool` / `suggested_fix` / `intent` / `turn_id` | matching top-level fields | When non-null |
| `aq.feedback.acl_visibility` | `caller.acl_visibility` | Always when recorded |
| `aq.feedback.principal_id` / `on_behalf_of` | `caller.principal_id`, `caller.on_behalf_of` | When non-null |
| `aq.feedback.scopes` | `caller.scopes` | When non-empty (`string[]`) |

## 3. Local JSONL Sink & Fixtures

When OTLP tracing is disabled or a file sink is configured, records append one UTF-8 JSON line per record (`\n`-terminated, `0o600`, exclusive `flock`). Default path: `HUMAX_FEEDBACK_FILE` or `~/.humax/feedback.jsonl`.

- **Valid (`fixtures/valid/`):** `agent-feedback-record.json` (user-scoped turn with `on_behalf_of`).
- **Invalid (`fixtures/invalid/`):** `bad-kind.json` (indexed in `manifest.json`).
