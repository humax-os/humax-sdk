#!/usr/bin/env python3
"""Standalone Open Edge Contract conformance validator for humax-os/humax-sdk.

Validates all five Apache-2.0 contract specifications under ``specs/``:
1. ``specs/evidence-pack/v1`` (Draft 2020-12 JSON Schema, valid/invalid fixtures,
   ``humax_sdk.evidence_verify.verify_envelope``, and ``humax evidence verify`` CLI)
2. ``specs/results/v1`` (Draft 2020-12 JSON Schema + valid/invalid fixtures)
3. ``specs/portable-export/v1`` (Draft 2020-12 JSON Schema, ZIP/JSONL SHA-256 parity,
   per-part record schemas, and embedded signed evidence pack verification)
4. ``specs/knowledge-flag/v1`` (Draft 2020-12 JSON Schema, valid/invalid fixtures,
   and ``humax_sdk.knowledge_flag`` tool/sink roundtrip)
5. ``specs/agent-feedback/v1`` (Draft 2020-12 JSON Schema, valid/invalid fixtures,
   and ``humax_sdk.feedback`` helper/sink roundtrip)
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource

REPO_ROOT = Path(__file__).resolve().parents[1]
SPECS_ROOT = REPO_ROOT / "specs"
PYTHON_SDK_DIR = REPO_ROOT / "python"

if PYTHON_SDK_DIR.is_dir() and str(PYTHON_SDK_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_SDK_DIR))

from humax_sdk import cli as humax_cli  # noqa: E402
from humax_sdk.evidence_verify import verify_envelope  # noqa: E402
from humax_sdk.feedback import FeedbackContext, FileFeedbackSink, send_feedback_handler, validate_feedback_record  # noqa: E402
from humax_sdk.knowledge_flag import JsonlFileFlagSink, KnowledgeFlagTool, TurnContext, validate_flag_record  # noqa: E402


def _load_schema(rel_path: str) -> dict[str, Any]:
    return json.loads((SPECS_ROOT / rel_path).read_text(encoding="utf-8"))


def _validator(schema: dict[str, Any], subschema_ref: str | None = None) -> Draft202012Validator:
    Draft202012Validator.check_schema(schema)
    if subschema_ref is None:
        return Draft202012Validator(schema, format_checker=FormatChecker())
    resource = Resource.from_contents(schema)
    registry = Registry().with_resource(schema["$id"], resource)
    return Draft202012Validator(
        {"$ref": f"{schema['$id']}{subschema_ref}"},
        registry=registry,
        format_checker=FormatChecker(),
    )


def _error_paths(validator: Draft202012Validator, instance: Any) -> list[str]:
    paths: list[str] = []
    for err in validator.iter_errors(instance):
        path = ".".join(str(p) for p in err.absolute_path)
        paths.append(path or "<root>")
    return paths


def validate_spec_trees() -> None:
    if not (SPECS_ROOT / "README.md").read_text(encoding="utf-8").strip():
        raise AssertionError("specs/README.md is empty")
    for spec_name in ("evidence-pack/v1", "results/v1", "portable-export/v1", "knowledge-flag/v1", "agent-feedback/v1"):
        spec_dir = SPECS_ROOT / spec_name
        if not (spec_dir / "SPEC.md").read_text(encoding="utf-8").strip():
            raise AssertionError(f"{spec_name}/SPEC.md is empty")
        schema = json.loads((spec_dir / "schema.json").read_text(encoding="utf-8"))
        if schema.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
            raise AssertionError(f"{spec_name}/schema.json must declare Draft 2020-12")
        Draft202012Validator.check_schema(schema)


def validate_evidence_pack() -> tuple[int, int]:
    schema = _load_schema("evidence-pack/v1/schema.json")
    envelope_validator = _validator(schema)
    release_validator = _validator(schema, "#/$defs/releaseEvidencePack")

    valid_dir = SPECS_ROOT / "evidence-pack/v1/fixtures/valid"
    valid_manifest = json.loads((valid_dir / "manifest.json").read_text(encoding="utf-8"))
    listed_valid = {item["file"] for item in valid_manifest["fixtures"]}
    actual_valid = {p.name for p in valid_dir.glob("*.json") if p.name != "manifest.json"}
    if not listed_valid or listed_valid != actual_valid:
        raise AssertionError(f"evidence-pack valid fixture mismatch: {listed_valid} != {actual_valid}")

    for item in valid_manifest["fixtures"]:
        pack_path = valid_dir / item["file"]
        key_path = valid_dir / item["public_key_file"]
        tsa_path = valid_dir / item["tsa_cert_file"]
        env = json.loads(pack_path.read_text(encoding="utf-8"))

        envelope_validator.validate(env)
        if item["full_release_pack"]:
            release_validator.validate(env["pack"])

        report = verify_envelope(
            env,
            expected_fingerprint=item["key_fingerprint"],
            tsa_certificates_pem=tsa_path.read_bytes(),
        )
        if not (report.ok and report.key_pinned and report.tsa_trusted):
            raise AssertionError(f"{item['file']} failed verify_envelope: {report.as_dict()}")

        out, err = io.StringIO(), io.StringIO()
        code = humax_cli.main(
            ["evidence", "verify", str(pack_path), "--public-key", str(key_path), "--tsa-cert", str(tsa_path)],
            out=out,
            err=err,
        )
        if code != 0 or err.getvalue() != "":
            raise AssertionError(f"humax evidence verify failed on {item['file']}: code={code} err={err.getvalue()!r}")

    invalid_dir = SPECS_ROOT / "evidence-pack/v1/fixtures/invalid"
    invalid_manifest = json.loads((invalid_dir / "manifest.json").read_text(encoding="utf-8"))
    listed_invalid = {item["file"] for item in invalid_manifest["fixtures"]}
    actual_invalid = {p.name for p in invalid_dir.glob("*.json") if p.name != "manifest.json"}
    if len(listed_invalid) < 15 or listed_invalid != actual_invalid:
        raise AssertionError(f"evidence-pack invalid fixture mismatch: {listed_invalid} != {actual_invalid}")

    for item in invalid_manifest["fixtures"]:
        fixture_path = invalid_dir / item["file"]
        if item["cli_exit_code"] is not None:
            out, err = io.StringIO(), io.StringIO()
            argv = ["evidence", "verify", str(fixture_path)]
            if item["expected_fingerprint"]:
                argv += ["--key-fingerprint", item["expected_fingerprint"]]
            code = humax_cli.main(argv, out=out, err=err)
            if code != item["cli_exit_code"] or item["cli_err_contains"] not in err.getvalue():
                raise AssertionError(f"{item['file']}: unexpected CLI result code={code} err={err.getvalue()!r}")
            continue

        data = json.loads(fixture_path.read_text(encoding="utf-8"))
        if envelope_validator.is_valid(data) is not item["schema_valid"]:
            raise AssertionError(f"{item['file']}: schema_valid mismatch: {_error_paths(envelope_validator, data)}")

        tsa_bytes = (invalid_dir / item["tsa_cert_file"]).read_bytes() if item["tsa_cert_file"] else None
        report = verify_envelope(
            data,
            expected_fingerprint=item["expected_fingerprint"],
            tsa_certificates_pem=tsa_bytes,
        )
        if report.ok:
            raise AssertionError(f"{item['file']} unexpectedly verified")
        failed = [c for c in report.checks if c.name == item["verifier_check"] and not c.ok]
        if not failed or not any(item["verifier_detail_contains"] in c.detail for c in failed):
            raise AssertionError(f"{item['file']}: expected check {item['verifier_check']} failed={failed}")

    return len(valid_manifest["fixtures"]), len(invalid_manifest["fixtures"])


def validate_results() -> tuple[int, int]:
    schema = _load_schema("results/v1/schema.json")
    validator = _validator(schema)

    valid_dir = SPECS_ROOT / "results/v1/fixtures/valid"
    valid_files = sorted(valid_dir.glob("*.json"))
    if len(valid_files) < 2:
        raise AssertionError("results/v1 requires at least 2 valid fixtures")
    for path in valid_files:
        validator.validate(json.loads(path.read_text(encoding="utf-8")))

    invalid_dir = SPECS_ROOT / "results/v1/fixtures/invalid"
    manifest = json.loads((invalid_dir / "manifest.json").read_text(encoding="utf-8"))
    listed = {item["file"] for item in manifest["fixtures"]}
    actual = {p.name for p in invalid_dir.glob("*.json") if p.name != "manifest.json"}
    if len(listed) < 15 or listed != actual:
        raise AssertionError(f"results/v1 invalid fixture mismatch: {listed} != {actual}")

    for item in manifest["fixtures"]:
        doc = json.loads((invalid_dir / item["file"]).read_text(encoding="utf-8"))
        paths = _error_paths(validator, doc)
        if not paths or item["expected_error_path"] not in paths:
            raise AssertionError(f"{item['file']}: expected {item['expected_error_path']}, got {paths}")

    return len(valid_files), len(manifest["fixtures"])


def validate_portable_export() -> tuple[int, int]:
    schema = _load_schema("portable-export/v1/schema.json")
    manifest_validator = _validator(schema)

    valid_dir = SPECS_ROOT / "portable-export/v1/fixtures/valid"
    manifest = json.loads((valid_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_validator.validate(manifest)

    bundle_bytes = (valid_dir / "bundle.zip").read_bytes()
    embedded_pack_envelope: dict[str, Any] | None = None
    with zipfile.ZipFile(io.BytesIO(bundle_bytes)) as zf:
        for entry in manifest["parts"]:
            zip_bytes = zf.read(entry["file"])
            disk_bytes = (valid_dir / "parts" / entry["file"]).read_bytes()
            if zip_bytes != disk_bytes:
                raise AssertionError(f"bundle.zip {entry['file']} differs from parts/{entry['file']}")
            if len(zip_bytes) != entry["bytes"]:
                raise AssertionError(f"byte count mismatch for {entry['file']}")
            if hashlib.sha256(zip_bytes).hexdigest() != entry["sha256"]:
                raise AssertionError(f"sha256 mismatch for {entry['file']}")

            part_validator = _validator(schema, f"#/$defs/part_{entry['name']}")
            lines = zip_bytes.decode("utf-8").splitlines()
            if len(lines) != entry["rows"]:
                raise AssertionError(f"row count mismatch for {entry['file']}")
            for line in lines:
                record = json.loads(line)
                part_validator.validate(record)
                if entry["name"] == "evidence_packs":
                    embedded_pack_envelope = json.loads(record["envelope"])

    if embedded_pack_envelope is None:
        raise AssertionError("portable-export valid fixture missing embedded evidence pack")
    ev_schema = _load_schema("evidence-pack/v1/schema.json")
    _validator(ev_schema).validate(embedded_pack_envelope)
    ev_valid_dir = SPECS_ROOT / "evidence-pack/v1/fixtures/valid"
    report = verify_envelope(
        embedded_pack_envelope,
        expected_public_key_pem=(ev_valid_dir / "signed-release-pack.key.pem").read_text(encoding="utf-8"),
        tsa_certificates_pem=(ev_valid_dir / "signed-release-pack.tsa-root.pem").read_bytes(),
    )
    if not report.ok:
        raise AssertionError(f"embedded evidence pack failed offline verification: {report.as_dict()}")

    invalid_dir = SPECS_ROOT / "portable-export/v1/fixtures/invalid"
    invalid_manifest = json.loads((invalid_dir / "manifest.json").read_text(encoding="utf-8"))
    listed_zips = {item["zip_file"] for item in invalid_manifest["fixtures"]}
    actual_zips = {p.name for p in invalid_dir.glob("*.zip")}
    if len(listed_zips) < 15 or listed_zips != actual_zips:
        raise AssertionError(f"portable-export invalid zip mismatch: {listed_zips} != {actual_zips}")
    for item in invalid_manifest["fixtures"]:
        if item["kind"] == "manifest":
            bad_manifest = json.loads((invalid_dir / item["file"]).read_text(encoding="utf-8"))
            if manifest_validator.is_valid(bad_manifest) is not item["schema_valid"]:
                raise AssertionError(f"{item['file']}: schema_valid mismatch")

    return len(manifest["parts"]), len(invalid_manifest["fixtures"])


def validate_knowledge_flag() -> tuple[int, int]:
    validator = _validator(_load_schema("knowledge-flag/v1/schema.json"))
    valid_files = sorted((SPECS_ROOT / "knowledge-flag/v1/fixtures/valid").glob("*.json"))
    if {p.stem for p in valid_files} != {"missing", "wrong", "stale", "conflicting"}:
        raise AssertionError("knowledge-flag/v1 valid fixtures mismatch")
    for path in valid_files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        validator.validate(doc)
        if errs := validate_flag_record(doc):
            raise AssertionError(f"{path.name}: {errs}")
    invalid_dir = SPECS_ROOT / "knowledge-flag/v1/fixtures/invalid"
    manifest = json.loads((invalid_dir / "manifest.json").read_text(encoding="utf-8"))
    if {i["file"] for i in manifest["fixtures"]} != {p.name for p in invalid_dir.glob("*.json") if p.name != "manifest.json"}:
        raise AssertionError("knowledge-flag/v1 invalid fixture mismatch")
    for item in manifest["fixtures"]:
        doc = json.loads((invalid_dir / item["file"]).read_text(encoding="utf-8"))
        if item["expected_error_path"] not in _error_paths(validator, doc) or not validate_flag_record(doc):
            raise AssertionError(f"{item['file']}: expected invalid at {item['expected_error_path']}")
    with tempfile.TemporaryDirectory() as tmp:
        sink = Path(tmp) / "flags.jsonl"
        ack = KnowledgeFlagTool(JsonlFileFlagSink(sink)).call({"kind": "missing", "observed": "Missing policy."}, context=TurnContext("agent", "sess"))
        if ack.get("status") != "recorded":
            raise AssertionError(f"KnowledgeFlagTool roundtrip failed: {ack}")
        validator.validate(json.loads(sink.read_text(encoding="utf-8").splitlines()[0]))
    return len(valid_files), len(manifest["fixtures"])


def validate_agent_feedback() -> tuple[int, int]:
    validator = _validator(_load_schema("agent-feedback/v1/schema.json"))
    valid_files = sorted((SPECS_ROOT / "agent-feedback/v1/fixtures/valid").glob("*.json"))
    if not valid_files:
        raise AssertionError("agent-feedback/v1 requires valid fixtures")
    for path in valid_files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        validator.validate(doc)
        if errs := validate_feedback_record(doc):
            raise AssertionError(f"{path.name}: {errs}")
    invalid_dir = SPECS_ROOT / "agent-feedback/v1/fixtures/invalid"
    manifest = json.loads((invalid_dir / "manifest.json").read_text(encoding="utf-8"))
    if {i["file"] for i in manifest["fixtures"]} != {p.name for p in invalid_dir.glob("*.json") if p.name != "manifest.json"}:
        raise AssertionError("agent-feedback/v1 invalid fixture mismatch")
    for item in manifest["fixtures"]:
        doc = json.loads((invalid_dir / item["file"]).read_text(encoding="utf-8"))
        if item["expected_error_path"] not in _error_paths(validator, doc) or item["expected_error_path"] not in validate_feedback_record(doc):
            raise AssertionError(f"{item['file']}: expected invalid at {item['expected_error_path']}")
    with tempfile.TemporaryDirectory() as tmp:
        sink, ctx = Path(tmp) / "feedback.jsonl", FeedbackContext(turn_id="t1", principal_id="svc", on_behalf_of="u@example.com", acl_visibility="user")
        ack = send_feedback_handler(sink=FileFeedbackSink(sink), context_provider=lambda: ctx, span_provider=lambda: None)({"kind": "bug", "observed": "Missing pagination hint."})
        if ack.get("status") != "recorded":
            raise AssertionError(f"send_feedback roundtrip failed: {ack}")
        validator.validate(json.loads(sink.read_text(encoding="utf-8").splitlines()[0]))
    return len(valid_files), len(manifest["fixtures"])


def main() -> int:
    validate_spec_trees()
    ev_valid, ev_invalid = validate_evidence_pack()
    res_valid, res_invalid = validate_results()
    pe_parts, pe_invalid = validate_portable_export()
    kf_valid, kf_invalid = validate_knowledge_flag()
    af_valid, af_invalid = validate_agent_feedback()
    print(
        "Specs conformance OK: "
        f"evidence-pack/v1 ({ev_valid} valid, {ev_invalid} invalid), "
        f"results/v1 ({res_valid} valid, {res_invalid} invalid), "
        f"portable-export/v1 ({pe_parts} parts, {pe_invalid} invalid), "
        f"knowledge-flag/v1 ({kf_valid} valid, {kf_invalid} invalid), "
        f"agent-feedback/v1 ({af_valid} valid, {af_invalid} invalid)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
