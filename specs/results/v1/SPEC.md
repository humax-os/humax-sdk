# Results v1 Specification (Bring Your Own Evals)

- **Status:** Stable (v1)
- **Schema identifier:** `humax.results/1` (legacy `aq.results/1` accepted for compatibility)
- **Schema:** [`schema.json`](schema.json) (JSON Schema Draft 2020-12)
- **Offline reference converter:** `humax_sdk.promptfoo` (`humax convert promptfoo`)

---

## 1. Overview

`results/v1` is the open edge contract for bringing per-case evaluation results from **any external evaluation harness** (Promptfoo, Inspect AI, DeepEval, Braintrust, custom Python/TypeScript test runners) into Humax OS without giving up provenance, statistical rigor, or repeat (`pass^k`) semantics.

A `results/v1` JSON document pairs:

1. **`run`** — immutable run identity describing *what* was evaluated (`agent_key`, `split`, `evidence_class`, `k`, optional `role`, `configuration_id`, `campaign_id`, `candidate_id`, `model_id`, and SHA-256 digests of the instruction/prompt, corpus manifest, and grader set).
2. **`cases`** — a non-empty array of per-case, per-attempt graded outcomes (`CaseResultRecord` shape) with explicit evaluability separation and unknown-never-zero semantics.

---

## 2. Core Invariants

1. **Non-empty results:** A run MUST contain at least one case result (`cases.length >= 1`). Empty result files are refused at ingestion.
2. **Non-evaluable is never a quality pass or fail:** Provider outages, harness timeouts (`failureReason: 2`, `harnessTimeout: true`), or contradictory runtime identity observations (`identity_mismatch`) MUST set `evaluable: false`, `passed: false`, and `decision: "blocked"`. A non-evaluable attempt MUST NEVER be coerced into `passed: true` or `decision: "pass"` / `"fail"`.
3. **Unknown is `null`, never `0`:** Missing `cost_usd`, `latency_ms`, or ungraded `score` MUST be serialized as `null` (or omitted where optional), never fabricated as `0` or `0.0`.
4. **Execution errors cannot pass or fabricate scores:** When a harness attaches a non-empty `error` string to a case attempt, that attempt MUST have `evaluable: false`, `passed: false`, `decision: "blocked"`, and `score: null`.
5. **Incomplete execution status cannot be evaluable:** If `execution_status` is `"failed"`, `"cancelled"`, `"uncertain"`, or `"incomplete"`, `evaluable` MUST be `false`.
6. **Stable, content-free `case_id`:** Every case MUST carry a non-empty `case_id` that is stable across runs and repeats (`attempt` 0, 1, ..., `k-1`), never a per-result random UUID and never raw prompt/PII text. When adapting raw promptfoo exports without explicit IDs, `promptfoo_adapter` derives `"desc-" + sha256(description)[:16]`.
7. **Trace pointers, never raw traces:** `trace_ref` holds a pointer to an external trace or runtime session ID (`trace_id`, `traceId`, `session_id`, `sessionId`), never raw trace payloads containing private source content.
8. **Observed runtime identity only:** `runtime` records identity attributes observed directly from provider responses (`model_id`, `instruction_sha256`, `image_digest`, `config_hash`, `candidate_id`, `lane`, `django_bedrockAgentId`, `bedrockAgentId`). Conflicting observations within a single case attempt MUST block that attempt (`evaluable: false`, `decision: "blocked"`, `reason_code: "identity_mismatch"`, `runtime: {}`).
9. **Immutable grades per `(case_id, attempt)`:** Original grades for a `(run_id, case_id, attempt)` tuple are never overwritten. For repeated runs (`k > 1`), attempts are indexed sequentially from `0`. When computing `pass^k` per case, every attempt of a case must be evaluable and passed; any non-evaluable attempt makes the case non-evaluable, never a quality fail.

---

## 3. Top-Level Document

| Field | Type | Required | Description |
|---|---|---|---|
| `schema` | string | Yes | `"humax.results/1"` (legacy `"aq.results/1"` accepted). |
| `run` | object | Yes | Run identity metadata (see §3.1). |
| `cases` | array | Yes | Non-empty array (`minItems: 1`) of per-case attempt results (see §3.2). |

### 3.1 `run` Object (Run Identity)

Run identity fields:

| Field | Type | Required | Constraints / Description |
|---|---|---|---|
| `agent_key` | string | Yes | Non-empty stable identifier for the evaluated agent. |
| `split` | string | Yes | Evaluation split: `"train"`, `"selection"`, `"validation"`, `"development"`, `"held_out"`, `"locked_test"`, `"confirm"`, or `"confirm-<n>"` (e.g. `"confirm-1"`). |
| `evidence_class` | string | Yes | Provenance/rigor class: `"development"`, `"formal"`, `"live"`, `"historical"`, `"synthetic"`, `"fixture"`, or `"unattested"`. |
| `k` | integer | Optional | Planned attempts per case (`>= 1`, default `1`). |
| `role` | string \| null | Optional | Declared comparison role: `"baseline"`, `"candidate"`, or `null`. |
| `configuration_id` | string \| null | Optional | Saved configuration identifier or content hash. |
| `campaign_id` | string \| null | Optional | Qualification campaign identifier. |
| `candidate_id` | string \| null | Optional | Candidate identifier within a campaign. |
| `model_id` | string \| null | Optional | Evaluated model identifier (e.g. `"claude-sonnet-4-5"`, `"eu.amazon.nova-pro-v1:0"`). |
| `instruction_sha256` | string \| null | Optional | Lowercase 64-hex SHA-256 digest of the system instruction / prompt. |
| `corpus_manifest_sha256` | string \| null | Optional | Lowercase 64-hex SHA-256 digest of the frozen evaluation corpus manifest. |
| `grader_set_sha256` | string \| null | Optional | Lowercase 64-hex SHA-256 digest of the frozen grader / scorer set. |

### 3.2 `cases[]` Item Object (Per-Case Attempt Result)

Per-case attempt result fields:

| Field | Type | Required | Constraints / Description |
|---|---|---|---|
| `case_id` | string | Yes | Non-empty stable case identifier across runs and repeats. |
| `passed` | boolean | Yes | Product assertion outcome. Meaningful only when `evaluable` is `true`; MUST be `false` when `evaluable` is `false`. |
| `score` | number \| null | Yes | Numeric score in `[0.0, 1.0]`, or `null` when unknown / ungraded (unknown-never-zero). |
| `attempt` | integer | Optional | 0-based repetition index (`>= 0`, default `0`). |
| `evaluable` | boolean | Optional | Whether the attempt produced a valid product observation (default `true`). |
| `execution_status` | string \| null | Optional | `"completed"`, `"failed"`, `"cancelled"`, `"uncertain"`, `"incomplete"`, or `null`. Non-`"completed"` non-null statuses require `evaluable: false`. |
| `decision` | string \| null | Optional | Qualification state: `"pass"`, `"fail"`, `"blocked"`, or `null`. |
| `reason_code` | string \| null | Optional | Machine-readable reason when blocked or degraded (e.g. `"not_evaluable"`, `"identity_mismatch"`, `"numeric_grade_unavailable"`). |
| `diagnosis` | string \| null | Optional | Grader rationale or failure explanation. |
| `error` | string \| null | Optional | Harness/provider execution error message. If non-empty string, requires `evaluable: false`, `passed: false`, `decision: "blocked"`, and `score: null`. |
| `split` | string \| null | Optional | Split name for this case (defaults to `run.split`). |
| `capability` | string \| null | Optional | Capability or domain slice label (e.g. `"example_agent"`). |
| `trace_ref` | string \| null | Optional | Pointer to external trace or runtime session ID (never raw trace content). |
| `cost_usd` | number \| null | Optional | Observed execution cost in USD (`>= 0`), or `null` when unknown (never `0` for missing). |
| `latency_ms` | integer \| null | Optional | Observed latency in milliseconds (`>= 0`), or `null` when unknown (never `0` for missing). |
| `runtime` | object | Optional | Observed provider runtime identity attributes (`model_id`, `instruction_sha256`, `image_digest`, `config_hash`, `candidate_id`, `lane`, `django_bedrockAgentId`, `bedrockAgentId`, etc.). |
| `run_id` | string \| null | Optional | Server-assigned run UUID when exported from persistence. |
| `created_at` | string \| null | Optional | ISO 8601 UTC timestamp when recorded. |

---

## 4. Mapping from Promptfoo Exports

When converting raw Promptfoo JSON exports (`{"results": {"results": [...]}}`, `{"results": [...]}`, `{"table": {"body": [...]}}`, or a bare list), use the offline CLI in `humax-sdk` (`humax convert promptfoo <input.json> --agent-key ... --split ... --evidence-class ... [--output <out.json>]` or `humax_sdk.convert_promptfoo_results()`) to map each row into the `cases[]` schema above:

1. `case_id` resolution priority: `testCase.vars.{case_id,caseId,id}` → `testCase.metadata.{case_id,caseId,id}` → bare row `{case_id,id}` → `"desc-" + sha256(testCase.description)[:16]` → `testIdx` → `"case-{i}"`.
2. `evaluable` becomes `false` (with `execution_status: "incomplete"`, `decision: "blocked"`, `passed: false`) if `runtime` has conflicting provider observations (`reason_code: "identity_mismatch"`) or if `failureReason == 2` or `response.metadata.harnessTimeout is True` (`reason_code: "not_evaluable"`).
3. `attempt` is assigned sequentially (`0, 1, ...`) per distinct `case_id` in appearance order.
4. A non-empty row `error` blocks the attempt, except on a wrong answer. Promptfoo writes the reason of a failed check into `error` and sets `failureReason: 1`. Such a row stays `evaluable: true` with `decision: "fail"` and its score, the reason goes to `diagnosis`, and `error` is left out. It is blocked all the same when a check carries `metadata.graderError: true` (the grading model failed), or when the export does not name Promptfoo 0.121.7 or newer in `metadata.promptfooVersion`. Older versions do not write that mark.
5. Missing `cost` or `latencyMs` stay `null`, never `0`.
6. `trace_ref` is extracted from `{trace_id, traceId, session_id, sessionId}` on the row/metadata/response and excluded from `runtime`.

---

## 5. Conformance Fixtures

- **Valid fixtures** (`fixtures/valid/`):
  - `qualification-run.json` — full run with immutable SHA-256 identity hashes, passing/failing/non-evaluable cases, repeat attempts (`k: 2`), trace pointers, runtime observations, and `null` unknown cost/latency.
  - `minimal-run.json` — minimal valid `humax.results/1` document with only required fields.
  - `legacy-aq-prefix-run.json` — compatibility fixture using legacy `"aq.results/1"` schema identifier.
- **Invalid fixtures** (`fixtures/invalid/`):
  - One fixture per schema and semantic rejection condition, indexed in [`fixtures/invalid/manifest.json`](fixtures/invalid/manifest.json).
