# Evidence Pack v1 Specification

- **Status:** Stable (v1)
- **Envelope format identifier:** `aq.signed-evidence/1`
- **Inner pack schema identifier:** `aq.evidence-pack/1`
- **Schema:** [`schema.json`](schema.json) (JSON Schema Draft 2020-12)
- **Offline verifier:** `humax_sdk.evidence_verify` (`humax evidence verify`)

> **Evidence, not certification.** An evidence pack records evaluation evidence for one release decision. It is not a legal certification and does not certify compliance with any law or regulation. Legal control mappings are omitted from new packs pending legal review.

---

## 1. Overview

An Evidence Pack v1 document is a JSON **signed envelope** (`aq.signed-evidence/1`) containing:

1. **`pack`** — the content-free evaluation evidence payload (`aq.evidence-pack/1`) comparing a current baseline (`base`) and a release candidate (`candidate`) on a frozen dataset version. A pack holds IDs, SHA-256 digests, counts, intervals, and review decisions; it **never** contains raw prompts, dataset row contents, or agent outputs.
2. **`pack_sha256`** — lowercase 64-character hex SHA-256 digest of the canonical JSON serialization of `pack`.
3. **`signature`** — an asymmetric cryptographic signature over `pack` (produced by AWS KMS, Azure Key Vault, Google Cloud KMS, or a local test key) together with the signing algorithm, key identifier, and DER SubjectPublicKeyInfo PEM public key.
4. **`timestamp`** — an RFC 3161 `TimeStampToken` (CMS `SignedData` encapsulating `TSTInfo`) over the digest of the raw signature bytes, proving the signature existed at the time-stamped instant.

Anyone holding the JSON file, an independently obtained expected signer public key (or its SHA-256 fingerprint), and optionally trusted TSA root/intermediate certificates can verify the pack completely offline using `humax evidence verify` without contacting Humax OS servers.

---

## 2. Canonical JSON & Digest Calculation

The canonical serialization of `pack` MUST be computed as:

- UTF-8 encoded JSON
- Object keys sorted lexicographically by Unicode code point (`sort_keys=True`)
- Compact separators with no insignificant whitespace (`","` between items, `":"` between keys and values)
- Non-ASCII characters preserved verbatim (`ensure_ascii=False`)
- `NaN`, `Infinity`, and `-Infinity` forbidden (`allow_nan=False`)

In Python:

```python
canonical = json.dumps(
    pack,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
).encode("utf-8")
pack_sha256 = hashlib.sha256(canonical).hexdigest()
```

### Duplicate JSON Key Rejection

JSON parsers used to read a signed envelope MUST reject duplicate object keys at any nesting depth. A file with a repeated key could display one value to a reader that keeps the first key while verifying a different value signed under the last key. `humax evidence verify` rejects any duplicate key with exit code `2`.

---

## 3. Signed Envelope Structure (`aq.signed-evidence/1`)

| Field | Type | Required | Description |
|---|---|---|---|
| `format` | string | Yes | Must be exactly `"aq.signed-evidence/1"`. |
| `pack` | object | Yes | The evidence pack payload (`schema: "aq.evidence-pack/1"`). |
| `pack_sha256` | string | Yes | Lowercase 64-hex SHA-256 digest of `canonical_bytes(pack)`. |
| `signature` | object | Yes | Signature metadata and base64-encoded signature bytes (see §3.1). |
| `timestamp` | object | Standard\* | RFC 3161 time-stamp object (see §3.2). \*Required by default; omitted or `null` only when the verifier explicitly runs with `require_timestamp=False` (`--allow-no-timestamp`). Malformed non-object values are always rejected. |

### 3.1 `signature` Object

| Field | Type | Required | Description |
|---|---|---|---|
| `algorithm` | string | Yes | One of `"ECDSA_SHA_256"`, `"ECDSA_SHA_384"`, `"RSASSA_PSS_SHA_256"`, `"RSASSA_PKCS1_V1_5_SHA_256"` (AWS KMS algorithm names). |
| `key_id` | string | Yes | Key identifier in the signing backend (e.g. AWS KMS ARN, Azure Key Vault Key Identifier URL, GCP Cloud KMS CryptoKeyVersion resource name, or local test ID). |
| `public_key` | string | Yes | PEM-encoded `SubjectPublicKeyInfo` public key (`-----BEGIN PUBLIC KEY-----...`). |
| `public_key_sha256` | string | Recommended | Lowercase 64-hex SHA-256 of the DER-encoded `SubjectPublicKeyInfo` bytes of `public_key`. If present, MUST match `public_key`. |
| `value` | string | Yes | Standard base64-encoded signature bytes. |
| `backend` | string | Optional | Signing backend identifier: `"aws_kms"`, `"azure_key_vault"`, `"gcp_cloud_kms"`, or `"local"`. May be omitted on envelopes created before multi-cloud support. |
| `signed_at` | string | Optional | ISO 8601 timestamp recorded by the signer. **Unsigned metadata:** not covered by the signature and never reported as authenticated time by the verifier. |

#### Signature Input & Encoding Rules

- **Digest signed:**
  - `ECDSA_SHA_256`, `RSASSA_PSS_SHA_256`, `RSASSA_PKCS1_V1_5_SHA_256`: 32-byte `SHA-256(canonical_bytes(pack))`.
  - `ECDSA_SHA_384`: 48-byte `SHA-384(canonical_bytes(pack))`. Note that `pack_sha256` in the envelope is ALWAYS SHA-256.
- **Key compatibility:**
  - `ECDSA_SHA_256` requires a NIST P-256 (`SECP256R1`) EC public key.
  - `ECDSA_SHA_384` requires a NIST P-384 (`SECP384R1`) EC public key.
  - `RSASSA_PSS_SHA_256` requires an RSA public key; PSS uses MGF1-SHA256 with salt length 32 bytes (matching AWS KMS, Azure Key Vault `PS256`, and GCP Cloud KMS).
  - `RSASSA_PKCS1_V1_5_SHA_256` requires an RSA public key with PKCS#1 v1.5 padding and SHA-256.
- **ECDSA signature encoding:** Both ASN.1 DER (`SEQUENCE { r INTEGER, s INTEGER }`, emitted by AWS KMS and GCP Cloud KMS) and raw IEEE P1363 `R || S` fixed-width concatenation (64 bytes for P-256, 96 bytes for P-384, emitted by Azure Key Vault) are accepted.
- **Independent signer pin required:** An embedded `signature.public_key` cannot establish its own authority. Offline verification MUST be supplied an expected public key (`--public-key`) or 64-hex SHA-256 fingerprint (`--key-fingerprint`) obtained via a trusted channel. Verification fails if no expected signer is supplied.

### 3.2 `timestamp` Object

| Field | Type | Required | Description |
|---|---|---|---|
| `token` | string | Yes | Standard base64-encoded DER `TimeStampToken` (RFC 3161 CMS `ContentInfo` containing `SignedData` over `TSTInfo`). |
| `tsa_url` | string | Optional | URL of the TSA that issued the token (unsigned metadata). |
| `gen_time` | string | Optional | ISO 8601 representation of `TSTInfo.genTime` (unsigned metadata; authoritative time comes from inside the signed `TSTInfo`). |
| `serial` | string | Optional | Decimal serial number of the time-stamp (unsigned metadata). |
| `policy` | string | Optional | Dotted OID string of the TSA policy (unsigned metadata). |
| `imprint_sha256` | string | Optional | Lowercase 64-hex SHA-256 of the raw `signature.value` bytes (unsigned metadata). |

#### RFC 3161 Verification Requirements

1. `timestamp.token` MUST decode as valid base64 and strict DER with no trailing bytes, no multi-byte tags, and no indefinite lengths.
2. Outer CMS `ContentInfo` MUST have contentType `SignedData` (`1.2.840.113549.1.7.2`), encapsulating `TSTInfo` (`1.2.840.113549.1.9.16.1.4`) with version `1`, and exactly one `SignerInfo`.
3. `TSTInfo.messageImprint` MUST use a supported hash algorithm (`SHA-256`, `SHA-384`, or `SHA-512`), have the exact digest length for that algorithm, and equal `hash(raw_signature_bytes)`.
4. `SignerInfo` MUST contain signed attributes (with no duplicate attribute OIDs) including:
   - `contentType` (`1.2.840.113549.1.9.3`) equal to `id-ct-TSTInfo` (`1.2.840.113549.1.9.16.1.4`).
   - `messageDigest` (`1.2.840.113549.1.9.4`) equal to `hash(encapContentInfo.eContent)` (the DER `TSTInfo` bytes).
   - At least one signed ESS certificate binding attribute: `id-aa-signingCertificate` (`1.2.840.113549.1.9.16.2.12`) or `id-aa-signingCertificateV2` (`1.2.840.113549.1.9.16.2.47`) whose first `ESSCertID` / `ESSCertIDv2` hash (and optional `issuerSerial`) matches the signing TSA certificate (RFC 3161 / RFC 5816). Tokens lacking a signed ESS certificate binding are refused.
5. The signing certificate MUST be present in the token's `certificates` set (matched by `IssuerAndSerialNumber` or `SubjectKeyIdentifier`), valid at `TSTInfo.genTime`, have a **critical** `ExtendedKeyUsage` extension containing **only** `id-kp-timeStamping` (`1.3.6.1.5.5.7.3.8`), have no unsupported critical extensions (only `BasicConstraints`, `KeyUsage`, and `ExtendedKeyUsage` are accepted as critical), and if `KeyUsage` is present, permit `digital_signature` or `content_commitment`.
6. The CMS signature over the signed attributes (re-tagged as DER `SET` `0x31`) MUST verify under the TSA certificate's public key using a supported algorithm (ECDSA SHA-256/384/512, RSA PKCS#1 v1.5 SHA-256/384/512, or RSA-PSS with explicit parameters matching the digest).
7. When trusted TSA anchor certificates are supplied (`--tsa-cert`), the TSA leaf certificate MUST match a pinned anchor or chain through authorized CA certificates (valid at `genTime`, `BasicConstraints.ca=true`, `path_length` respected, `key_cert_sign` if `KeyUsage` present, `id-kp-timeStamping` or `anyExtendedKeyUsage` if `ExtendedKeyUsage` present, no unsupported critical extensions, bounded path depth `< 8` and max 128 issuance checks).

---

## 4. Inner Pack Payload (`aq.evidence-pack/1`)

A full release decision pack built by Humax OS contains the following sections (defined in [`schema.json#/$defs/releaseEvidencePack`](schema.json)):

| Section | Description |
|---|---|
| `schema` | `"aq.evidence-pack/1"`. |
| `id` | Unique pack identifier. |
| `created_at` | ISO 8601 UTC timestamp of pack creation. |
| `wording` | Explicit statement that the pack is evaluation evidence, not a certification, and omits legal control mappings pending legal review. |
| `evidence_origin` | Authoritative aggregate provenance of the underlying attempts: `"real"`, `"simulated"`, `"mixed"`, or `"unknown"`. |
| `decision` | Human release decision: `outcome` (`"release"` or `"do_not_release"`), `reason`, `comparison_verdict` (`"improvement"`, `"regression"`, `"no_clear_difference"`), `comparison_decision` (`"adopt_candidate"`, `"keep_current"`), and `follows_comparison` (boolean). |
| `agent` | Frozen agent identity (`id`, `name`, `kind`, `region`, `resource_id`, `resource_arn`, `endpoint_name`, `alias_id`, `non_production`), or `null`. |
| `versions` | `base` and `candidate` frozen experiment snapshots: experiment metadata, `evidence_origin`, `model_id`, `model_overridden`, `prompt_sha256`, `prompt_overridden`, `runs_as_is`, execution `config_sha256` (excluding declared retrieval metadata), `config_version`, `declared_retrieval_versions` (`corpus_version`, `index_version`), optional `observed_retrieval`, inference settings, repeats, and cost. Never holds raw prompt text. |
| `dataset` | Dataset `id`, `name`, `version`, `version_id`, `content_sha256`, `row_count`, `split`, `rows_compared`, and `includes_rejected_rows`. |
| `judges` | Every scorer used on the candidate. Model-backed judges include `model_id`, `region`, frozen `provider` identity, `rubric_sha256`, and `validation` (`status`: `"not_checked"`, `"checked"`, `"out_of_date"`, or `"incomplete"`, with `reasons` and check summary counts — never raw check rows). |
| `scores` | Per-scorer `base` and `candidate` scores over paired rows with 95% intervals (`method`: `"wilson"` for yes-or-no checks, `"bootstrap-percentile"` for graded judges, or `null` when unsupported), `n`, `left_out`, `scorer_config_sha256`, and `comparison_status`. |
| `regression` | Paired comparison (`verdict`, `decision`, `driven_by`, `matched_rows`, `attempts`, `same_dataset_version`, `rows_with_errors`, `rows_not_run`, `note`, and per-scorer paired differences, intervals, `improved`/`regressed`/`unchanged`/`excluded`, optional `not_applicable`, and `sign_test_p`). |
| `review` | Human governance record: `approver`, `approver_role`, `approved_at`, `reviewers`, and `labels` (or `null`). |
| `monitoring` | Live scoring and alert rule configuration snapshot. |
| `retention` | Trace retention days and audit log mode. |
| `register` | DORA register of information fields (`aq_prefilled` and `entity_supplied`). |
| `adversarial` | Optional adversarial/security evaluation summary, or `null`. |
| `fallback` | Optional alternative-model fallback qualification (`outcome`: `"meets_bar"`, `"below_bar"`, or `"not_shown"`, `margin`, `versions`, `scorers`), or `null`. |
| `must_pass` | Optional per-side (`base`, `candidate`) frozen-scope must-pass observations with exact one-sided 95% Clopper-Pearson upper bounds (unknown when incomplete or empty), or `null`. |
| `slice_observations` | Optional content-free per-side marginal slice observations (dimension + local ordinal only, labels withheld), or `null`. |
| `bar_judges` | List of signed task bar judge validation snapshots (frozen at signing vs. at pack time). |
| `task_bars` | Optional list of linked signed task bar records (`task_id`, `task_name`, `bar_version`, `bar_signed_at`, `bar_signed_by`, `pass_marks`, `result` with strict threshold outcomes including optional evidence-only `corrected_rate` per judge threshold, `adopt_waits_for`, optional `cost_ceiling_usd`, and optional `corrected_rate_summary` summarizing the recorded top-level thresholds in `result.thresholds`, optional `live_delivery` objective, and `recorded_decision` with optional `newer_decision`). Omitted when not attached. |
| `data_handling` | Optional workspace data-path and retention-class assessment summary. |
| `limitations` | Explicit list of `{source: "aq" | "approver", text}` entries describing what the evidence does not show. |
| `controls` | **Omitted from new packs pending legal review.** May exist on historical signed packs; offline verification retains compatibility without altering signed bytes. |

> **Minimal envelopes:** Envelopes carrying a reduced `pack` object (containing at minimum `schema`, `id`, and `decision.outcome`) are valid under the envelope verifier and top-level `schema.json`. Full release packs additionally conform to `schema.json#/$defs/releaseEvidencePack`.

---

## 5. Verification Checks & Failure Conditions

`verify_envelope()` executes checks in order and never raises on a malformed pack. It returns a `Report` with `ok: bool`, `key_fingerprint`, `key_pinned`, `tsa_trusted`, `timestamped_at`, and `checks: [{name, ok, detail}]`. Every check must pass for `ok` to be `true`.

| Check Name | Failure Condition | Representative Detail / Behavior |
|---|---|---|
| *(CLI parse)* | Duplicate JSON key or unreadable JSON | Exit code `2`: `repeats the key <k>` or `is not JSON` |
| `format` | Envelope is not an object or `format != "aq.signed-evidence/1"` | `Not a signed evidence pack: format must be aq.signed-evidence/1.` (stops further checks) |
| `content` | `pack` cannot be canonicalized (e.g. `NaN`) or `SHA-256(canonical_bytes(pack)) != pack_sha256` | `The pack does not match pack_sha256. It was changed after it was signed.` |
| `signature` | `signature` missing / not an object | `The pack has no signature.` |
| `signature` | `signature.value` is not valid base64, or `signature.public_key` is not a valid PEM key | `The signature or its key cannot be read: ...` |
| `signature` | `signature.backend` is present and not in `aws_kms`, `azure_key_vault`, `gcp_cloud_kms`, `local` | `Unsupported signing backend ...` |
| `signature` | `signature.algorithm` not in the 4 supported KMS algorithm names | `Unsupported signing algorithm ...` |
| `signature` | Cryptographic signature does not verify against the pack digest and public key | `The signature does not match the pack.` |
| `key` | No `expected_public_key_pem` or `expected_fingerprint` provided | `An expected signer is required. Obtain its public key or fingerprint independently.` |
| `key` | `expected_fingerprint` is not a 64-hex SHA-256 digest | `The expected signer fingerprint must be a SHA-256 hex digest.` |
| `key` | Embedded public key fingerprint does not match expected signer pin | `The pack was signed with key <actual>, not the expected key <expected>.` |
| `key` | `signature.public_key_sha256` is present and disagrees with `public_key_fingerprint(signature.public_key)` | `signature.public_key_sha256 does not match signature.public_key.` |
| `timestamp` | `timestamp` is missing or `null` while `require_timestamp=True` | `The pack has no RFC 3161 time-stamp.` |
| `timestamp` | `timestamp` is present but not an object (rejected even when `require_timestamp=False`) | `The time-stamp must be an object when present.` |
| `timestamp` | `timestamp.token` is not valid base64, invalid DER, invalid CMS `SignedData`/`TSTInfo`, missing ESS cert binding, wrong EKU, expired cert, or invalid CMS signature | Specific `EvidenceFormatError` message (e.g. `The time-stamp signature has no signed TSA certificate binding`) |
| `timestamp` | `TSTInfo.messageImprint` does not match `hash(signature_bytes)` | `The time-stamp does not cover this signature.` |
| `tsa` | Trusted TSA PEM cannot be parsed, or TSA certificate fails chain/validity/CA/EKU validation at `genTime` | `The time-stamp certificate does not chain to a trusted TSA certificate at the stamped time.` |

---

## 6. Conformance Fixtures

- **Valid fixtures** (`fixtures/valid/`):
  - `signed-release-pack.json` — full release decision pack (`build_pack()` + `sign_pack()`) with ECDSA P-256 signature and RFC 3161 ESS time-stamp token. Verified with `signed-release-pack.key.pem` and `signed-release-pack.tsa-root.pem`.
  - `minimal-sdk-pack.json` — minimal signed envelope with RFC 3161 ESS time-stamp token. Verified with `minimal-sdk-pack.key.pem` and `minimal-sdk-pack.tsa-root.pem`.
- **Invalid fixtures** (`fixtures/invalid/`):
  - One fixture per schema and verifier failure mode, indexed in [`fixtures/invalid/manifest.json`](fixtures/invalid/manifest.json).
