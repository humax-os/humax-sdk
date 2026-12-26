# Portable Workspace Export, Format 1

- **Status:** Stable (Format 1)
- **Format identifier:** `aq.workspace-export`
- **Format version:** `1`
- **Schema:** [`schema.json`](schema.json) (JSON Schema Draft 2020-12 — manifest + all 19 JSONL part record schemas)
- **License:** Apache-2.0

A workspace owner can download the whole evaluation work of a workspace as one file and take it to another Humax OS install. This is the exit route promised for portability: a manifest over parts that are already portable. `POST /v1/workspace/import` brings the file into an empty workspace of another install (see [Import](#import)).

---

## Getting the File

`GET /v1/workspace/export` answers with `application/zip` and a file name such as `aq-workspace-export-20261113.zip`.

- Only a workspace owner may export. Route permission `can_manage_workspace`, and the handler also requires the owner role in every sign-in mode, as the privacy erasure does. An API key cannot export. An admin gets `403 owner_required`. A role without `can_manage_workspace` is refused with `403` before the handler runs.
- The export changes no data. It reads in one `REPEATABLE READ` transaction, so every part comes from the same committed state. A score that lands during the export cannot split a run from its verdict. No write waits for the export.
- Before that transaction starts, the export takes the workspace's shared privacy lock. An erasure that is running then finishes first, so the export sees its result, and no erasure starts until the export ends.
- It records one audit event, `wb.workspace.exported`, with the SHA-256 of the zip file and the row count of each part. No content. The owner can see later which copies left the install.
- Before the bundle leaves, every part goes through the check the database runs on each write for content that a person erasure removed. The workspace name in the manifest does too. If erased content is found, the export stops with `409 erased_content_found` and nothing is downloaded.

---

## The File

A zip file. The first member is `manifest.json`. Then one member per part, in the import order below.

- Each part is JSON Lines: UTF-8, one record per line, each line ends with a line feed (`\n`). Keys are sorted and there are no spaces between tokens. The characters `U+2028`, `U+2029`, and `U+0085` inside a value are written as `\u` escapes, so a reader that ends a line at any Unicode line break still gets one record per line.
- Records are in a fixed order (given per part), and every member has the date `1980-01-01 00:00:00`. So two exports of unchanged data give the same part files, byte for byte. Only `manifest.json` changes.
- Times are ISO 8601 in UTC with timezone offset. Money is a decimal string, for example `"0.015125"`, so no digit is lost. IDs are lowercase UUID text. JSON columns are JSON values. A missing value is `null`, never zero.

---

## Manifest

Validated by the top-level schema in [`schema.json`](schema.json).

| Field | Means |
|---|---|
| `format` | Always `"aq.workspace-export"` |
| `format_version` | `1`. An importer refuses a version it does not know (`422 import_format_version`) |
| `workspace` | `id` (UUID) and `name` (string or `null`) of the exported workspace |
| `exported_at` | ISO 8601 UTC timestamp when the snapshot was taken. A row stored after this moment is not in the bundle |
| `exported_by` | 64-hex reference of the owner who exported (see [People](#people)) |
| `humax_os` | `version` of the API, and `build`, the deployed commit when the host sets it, else `null` |
| `people` | Description of how member references are made (`"sha256 of the workspace ID, a zero byte and the member ID"`) |
| `parts` | One entry per part, in import order: `name`, `file`, `schema_version` (`1`), `rows` (records in the file), `bytes`, and `sha256` (lowercase 64-hex of the file bytes) |
| `left_out` | Array of plain sentences stating what the bundle does not hold and what the signed envelopes keep |

---

## People

A member ID never leaves as it is. Every place that names a member holds a reference instead: the lowercase 64-character hex SHA-256 of the workspace ID, a zero byte (`0x00`), and the member ID (`sha256(workspace_id + "\x00" + member_id)`). The signed audit export (`POST /v1/audit/exports`) uses the same reference as `actor_ref`, so the two can be read together. The same person always has the same reference inside one workspace.

- The columns `created_by`, `updated_by`, `accepted_by`, `written_by`, `started_by`, `signed_by`, `decided_by`, `owner_id`, and `approver_id`, `expected_origin.by` of a test set row, and `owner_id` and `approver_id` in a decision binding always hold a reference, whatever their value.
- Inside other values, a whole string becomes a reference only when it is the ID of a current member, a UUID that one of the columns above holds (so a member who left and signed something is covered too), or a current member's email in any letter case. An email becomes the reference of that member's ID.
- After a signer is reassigned, a task's `owner` and `approver` hold the member's label, which can be an email. It is replaced. A name a person typed stays as typed.
- Other text stays as stored, even when it equals a value of a people column that is not a member ID, such as a typed signer name.

---

## Route and Credential Settings

Humax OS strips where the customer's agent, model provider, or knowledge base lives, and the name of the secret that signs in to it, at these known paths:

| Part and field | Taken out |
|---|---|
| `experiments.target` | Top level: `connection_id`, `region`, `http`, `knowledge_base`, `agent_endpoint`, `effective_agent_endpoint`. Of the frozen `agent` only `id`, `name`, `kind`, `supports_overrides`, and `non_production` stay |
| `experiments.target.simulation` | Top level: `connection_id`, `judge_connection_id`, `region`. Its `provider`: `base_url`, `project`, `credentials_secret`, `google_identity`, `connection_id`, `region`, `endpoint_host` |
| `experiments.scorers[]` and `tasks.eval_setup.checks` | `judge_connection_id`. Top level of `config`: `connection_id`, `judge_connection_id`, `region`. Provider keys above from `judge_provider` |
| `checks.config` | Top level: `connection_id`, `judge_connection_id`, `region` |
| `experiment_scores.details` of a judge | Provider keys above at top level, in `judge_provider`, and in each entry of `steps` |
| `experiment_results.record.runtime` | `retrieval.knowledge_base_id`, provider keys above from `replay.provider`, and `fix` |
| `experiment_results.error` and `experiments.stop_reason` | Whole names of stored workspace secrets, replaced by `[secret]` |

Nothing below these paths changes. What the customer wrote keeps its own keys (check schemas, rubrics, patterns, tool arguments, test set row `input`/`expected`/`suggested_expected`/`metadata`, and answer `input`/`expected`/`output`/`output_text`). `configurations.content` stays canonical JSON text whose SHA-256 is `content_hash`. `evidence_packs.envelope` stays byte for byte as signed.

Taking route settings out changes decision binding hashes (`scorers_sha256`, `target_sha256`). An importer compares `verdict_sha256`, not binding hashes.

---

## Parts (in Import Order)

Every part has `schema_version: 1`. Field names are the API's names: `dataset_id` names a test set and `scorer_id` names a check. In the product, Practice is `development` and Final check is `held_out`. Each part's exact JSON record schema is defined in `schema.json#/$defs/part_<name>`.

1. **`slice_settings.jsonl`** (at most 1 record) — Fields: `dimensions`, `retired`, `group_only` *(optional field added later; defaults to `[]` when omitted or `null`)*, `updated_at`. No record means the default list.
2. **`agents.jsonl`** (order: `created_at`, `id`) — Fields: `id`, `kind`, `name`, `supports_overrides`, `non_production`, `last_configuration_version`, `created_by`, `created_at`, `archived_at`. Route fields are left out.
3. **`configurations.jsonl`** (order: `agent_id`, `created_at`, `id`) — Fields: `id`, `agent_id`, `version_number`, `content_hash`, `content`, `change_note`, `created_by`, `created_at`. `content` is canonical JSON text whose SHA-256 is `content_hash`.
4. **`configuration_labels.jsonl`** (order: `agent_id`, `label`) — Fields: `id`, `agent_id`, `label`, `bundle_id`, `revision`, `updated_by`, `updated_at`.
5. **`test_sets.jsonl`** (order: `created_at`, `id`) — Fields: `id`, `name`, `description`, `current_version`, `cluster_field`, `created_by`, `created_at`, `updated_at`, `archived_at`.
6. **`test_set_rows.jsonl`** (order: `dataset_id`, `created_at`, `id`) — Fields: `id`, `dataset_id`, `input`, `expected`, `expected_status`, `suggested_expected`, `expected_origin`, `metadata`, `split`, `source_trace_id`, `development_reserved_at`, `development_exposure_tracked`, `created_by`, `created_at`, `updated_at`, `deleted_at`.
7. **`test_set_versions.jsonl`** (order: `dataset_id`, `version`) — Fields: `id`, `dataset_id`, `version`, `content_hash`, `row_count`, `change_note`, `rows`, `split_manifest`, `created_by`, `created_at`.
8. **`checks.jsonl`** (order: `created_at`, `id`) — Fields: `id`, `name`, `kind`, `config`, `threshold`, `agreement_targets`, `decides_by`, `created_by`, `created_at`, `updated_at`, `archived_at`.
9. **`experiments.jsonl`** (order: `created_at`, `id`) — Fields: `id`, `agent_id`, `name`, `dataset_id`, `dataset_version_id`, `target`, `scorers`, `repeats`, `concurrency`, `budget_usd`, `estimated_cost_usd`, `actual_cost_usd`, `cost_status`, `status`, `stop_reason`, `progress`, `summary`, `role`, `source`, `started_by`, `created_at`, `started_at`, `finished_at`.
10. **`upload_prompts.jsonl`** *(optional part, added after format 1 first shipped; order: `experiment_id`)* — Fields: `experiment_id`, `system_prompt`, `created_at`. Older format 1 bundles omit this part and member.
11. **`experiment_results.jsonl`** (order: experiments in order, then `created_at`, `id`) — Fields: `id`, `experiment_id`, `row_id`, `attempt`, `input`, `expected`, `output`, `output_text`, `status`, `error`, `latency_ms`, `tokens_in`, `tokens_out`, `cost_usd`, `session_id`, `trace_id`, `record`, `created_at`, `delivery_state`, `delivery_reason`.
12. **`experiment_scores.jsonl`** (order: `experiment_id`, `result_id`, `scorer_id`, `id`) — Fields: `id`, `experiment_id`, `result_id`, `scorer_id`, `score`, `passed`, `reason`, `error`, `cost_usd`, `details`, `created_at`.
13. **`tasks.jsonl`** (order: `created_at`, `id`) — Fields: `id`, `agent_id`, `name`, `dataset_id`, `owner`, `approver`, `owner_id`, `approver_id`, `value_inputs`, `question_triage`, `eval_setup`, `bar_ended` *(optional field added later; `null`, or the bar version that counts for nothing until the owner signs again, with the checks that were `changed` or `removed`)*, `created_by`, `created_at`, `archived_at`, `model_choice` (derived: `current_experiment_id`, `current_model_id`, `prod_configuration_id`, `prod_model_id`).
14. **`bars.jsonl`** (order: `task_id`, `version`) — Fields: `id`, `task_id`, `version`, `thresholds`, `signed_by`, `note`, `bar_judges` *(optional field added later; stored as `null` on import)*, `created_by`, `created_at`.
15. **`evidence_packs.jsonl`** (order: `created_at`, `id`) — Fields: `id`, `agent_id`, `base_experiment_id`, `candidate_experiment_id`, `fallback_experiment_id`, `decision`, `comparison_verdict`, `envelope`, `withheld`, `pack_sha256`, `public_key_sha256`, `timestamped_at`, `created_by`, `created_at`. `envelope` is preserved byte for byte so `humax evidence verify` still succeeds (or `null` with `withheld: "control_mapping_pending_review"` when pending legal review).
16. **`decisions.jsonl`** (order: `task_id`, `created_at`, `id`) — Fields: `id`, `task_id`, `experiment_id`, `bar_version`, `decision`, `decided_by`, `note`, `evidence_pack_id`, `binding`, `conduct`, `created_by`, `created_at`.
17. **`verdicts.jsonl`** (order: tasks by `created_at`, `id`, then experiments by `created_at`, `id`) — Fields: `task_id`, `experiment_id`, `bar_version`, `verdict`, `strict`, `verdict_sha256`, `verdict_rules_version`. Computed at export time as the round-trip verification oracle.
18. **`agent_overviews.jsonl`** *(optional part, added after format 1 first shipped; order: `agent_id`, `version`)* — Fields: `id`, `agent_id`, `version`, `state`, `revision`, `content` (`lines` and `not_known`), `created_by`, `created_at`, `updated_by`, `updated_at`, `accepted_by`, `accepted_at`, `closed_at`. Older format 1 bundles omit this part and member.
19. **`owner_answers.jsonl`** *(optional part, added after format 1 first shipped; order: `agent_id`, `written_at`, `id`)* — Fields: `id`, `agent_id`, `version`, `status`, `question`, `rule`, `expires_at`, `history` (the texts before each change), `written_by`, `written_at`, `closed_at`. Older format 1 bundles omit this part and member.

---

## Import

`POST /v1/workspace/import` takes the zip file as the request body (`application/zip`) and imports it into an empty workspace in one transaction (all or nothing).

### Validation Checks & Rejection Conditions

| Condition | HTTP Status & Error Code |
|---|---|
| Caller is not workspace owner or uses an API key | `403 owner_required` |
| Target workspace already contains evaluation work (including archived) | `409 workspace_not_empty` |
| Any record ID already exists anywhere in the install | `409 already_imported` |
| Concurrent import wrote conflicting primary keys | `409 import_conflict` |
| Export or import contains person-erased content | `409 erased_content_found` |
| Database step or privacy-lock wait exceeds 30 seconds | `409 import_timeout` |
| Upload > 50 MB, `manifest.json` > 1 MB, any decompressed part > 100 MB, or total decompressed bundle > 200 MB | `413 import_too_large` |
| `format_version` is not `1` (or not an integer) | `422 import_format_version` |
| Recomputed `verdict_sha256` differs from `verdicts.jsonl`, is missing, or has extra verdicts | `422 import_verdicts_differ` |
| Not a zip file, extra/missing/duplicate zip member, `format != "aq.workspace-export"`, wrong part order/filename/schema_version, byte count or SHA-256 mismatch, row count mismatch, missing trailing LF, non-UTF-8, invalid JSON / repeated key / `NaN` / `Infinity` / nesting depth > 128, missing or extra record fields, wrong field type, non-64-hex person reference, timestamp or `pending_since` outside `[2000-01-01T00:00:00Z, now + 1 day]`, duplicate record ID within a part, > 1 `slice_settings` row, duplicate `(task_id, experiment_id)` in `verdicts`, non-canonical or hash-mismatched or credential-bearing configuration, or `evidence_packs` row disagreeing with its signed `envelope` | `422 import_invalid` |

### Limits

| Limit | Size |
|---|---|
| Upload (zip as sent) | 50 MB |
| `manifest.json` (decompressed) | 1 MB |
| Each part file (decompressed) | 100 MB |
| All part files together (decompressed) | 200 MB |
| Maximum JSON nesting depth (records and evidence envelopes) | 128 levels |

---

## Conformance Fixtures

- **Valid fixtures** (`fixtures/valid/`):
  - `manifest.json` — valid Format 1 manifest matching `bundle.zip`.
  - `bundle.zip` — complete deterministic Format 1 ZIP bundle with sample records across the parts (including canonical configuration and a signed evidence pack envelope) that passes both `schema.json` and `workspace_import.read_bundle()`.
  - `parts/` — unpacked canonical JSONL part files matching `bundle.zip` byte for byte.
- **Invalid fixtures** (`fixtures/invalid/`):
  - One fixture per documented manifest, archive, JSONL, and semantic rejection condition, indexed in [`fixtures/invalid/manifest.json`](fixtures/invalid/manifest.json).
