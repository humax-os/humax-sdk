# Humax OS Open Edge Contracts

This directory contains the Apache-2.0 edge specifications for Humax OS. You can verify their fixtures directly from a source checkout or an SDK export.

Each contract is versioned, defined by a prose specification (`SPEC.md`), a JSON Schema Draft 2020-12 (`schema.json`), and executable valid/invalid conformance fixtures (`fixtures/valid/` and `fixtures/invalid/`).

## Specifications

| Contract | Directory | Wire Identifier | Purpose |
|---|---|---|---|
| **Evidence Pack v1** | [`evidence-pack/v1/`](evidence-pack/v1/SPEC.md) | Envelope `aq.signed-evidence/1`, Pack `aq.evidence-pack/1` | Signed, RFC 3161 time-stamped release-decision evidence envelope verifiable offline via `humax evidence verify` without trusting Humax OS servers. |
| **Results v1** | [`results/v1/`](results/v1/SPEC.md) | `humax.results/1` (legacy `aq.results/1` accepted) | Inbound per-case evaluation results from any external eval harness (Bring Your Own Evals), carrying immutable run identity hashes and unknown-never-zero semantics. |
| **Portable Export v1** | [`portable-export/v1/`](portable-export/v1/SPEC.md) | `aq.workspace-export`, `format_version: 1` | Full workspace exit and portability bundle: a deterministic ZIP archive with `manifest.json` and 17 canonical JSON Lines part files, verified round-trip by verdict hashes. |
| **Knowledge Flag v1** | [`knowledge-flag/v1/`](knowledge-flag/v1/SPEC.md) | `knowledge-flag/v1` | Runtime-neutral, write-only record format and MCP tool contract (`report_knowledge_gap`) for flagging missing, wrong, stale, or conflicting curated knowledge with turn taint and ACL scope. |
| **Agent Feedback v1** | [`agent-feedback/v1/`](agent-feedback/v1/SPEC.md) | `agent-feedback/v1` | Runtime-neutral, write-only record format, canonical `aq.feedback.*` span attributes, and drop-in MCP tool (`send_feedback`) for reporting tool friction with caller identity and `on_behalf_of` scope. |

## Prefix Compatibility Policy

Public packages, CLIs, and API keys use the `humax` namespace (`humax-sdk`, `@humax-os/sdk`, `humax-overrides`, CLIs `humax` and `humax-js`, API key prefix `humax_live_`). On OpenTelemetry spans, the SDKs emit standard `gen_ai.*` and `openinference.*` attributes alongside Humax-specific attributes that mostly retain the `aq.*` prefix (such as `aq.fingerprint.*`, `aq.feedback.*`, `aq.eval.*`, `aq.content.*`, `aq.redaction.*`, `aq.run_id`, `aq.task_id`, `aq.call.*`, and `aq.skill.*`). Only `humax-overrides` currently emits `humax.override.*` span attributes (JUnit XML classnames also use `humax.*`). Existing wire identifiers minted before the rename (`aq.signed-evidence/1`, `aq.evidence-pack/1`, `aq.workspace-export`) remain frozen at v1 so already-signed evidence packs and existing workspace exports never break verification. New v1 contracts (`humax.results/1`) accept legacy `aq.*` equivalents for compatibility.

## Validating Fixtures

### JSON Schema Validation (Draft 2020-12)

Every `schema.json` is a valid JSON Schema Draft 2020-12 document. Validate any fixture in Python with `jsonschema`:

```python
import json
from pathlib import Path
from jsonschema import Draft202012Validator

schema = json.loads(Path("specs/evidence-pack/v1/schema.json").read_text())
Draft202012Validator.check_schema(schema)
validator = Draft202012Validator(schema)

instance = json.loads(Path("specs/evidence-pack/v1/fixtures/valid/signed-release-pack.json").read_text())
validator.validate(instance)
```

### Offline Evidence Pack Verification

From the checkout root, activate a Python 3.11 or newer virtual environment. Run the command for your checkout.

| Checkout | Install the verifier |
|---|---|
| Product source | `python -m pip install './packages/aq-sdk[evidence]'` |
| Standalone SDK export | `python -m pip install './python[evidence]'` |

Then verify the signed fixture offline. The key and certificate below belong to the example:

```bash
humax evidence verify specs/evidence-pack/v1/fixtures/valid/signed-release-pack.json \
  --public-key specs/evidence-pack/v1/fixtures/valid/signed-release-pack.key.pem \
  --tsa-cert specs/evidence-pack/v1/fixtures/valid/signed-release-pack.tsa-root.pem
```

### Standalone Conformance Validator

From the root of a standalone SDK export, validate all five Draft 2020-12 schemas (evidence-pack, results, portable-export, knowledge-flag, and agent-feedback) and their fixtures with:

```bash
python -m pip install -e './python[evidence]' 'jsonschema>=4.20'
python scripts/validate_specs.py
```

## License

Apache-2.0.
