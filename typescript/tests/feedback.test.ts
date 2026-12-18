import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { context, propagation, trace } from "@opentelemetry/api";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";

import * as humax from "../src/index.js";
import {
  buildFeedbackRecord,
  createSendFeedbackHandler,
  DEFAULT_FEEDBACK_SESSION_CAP,
  defaultFeedbackPath,
  FEEDBACK_ACL_VISIBILITIES,
  FEEDBACK_ACL_VISIBILITY_ATTR,
  FEEDBACK_EVENT_NAME,
  FEEDBACK_ID_ATTR,
  FEEDBACK_INTENT_ATTR,
  FEEDBACK_KIND_ATTR,
  FEEDBACK_KINDS,
  FEEDBACK_OBSERVED_ATTR,
  FEEDBACK_ON_BEHALF_OF_ATTR,
  FEEDBACK_PRINCIPAL_ID_ATTR,
  FEEDBACK_RETENTION_ATTR,
  FEEDBACK_RETENTIONS,
  FEEDBACK_SCHEMA_VERSION,
  FEEDBACK_SCHEMA_VERSION_ATTR,
  FEEDBACK_SCOPES_ATTR,
  FEEDBACK_STATUS_ATTR,
  FEEDBACK_STATUSES,
  FEEDBACK_SUGGESTED_FIX_ATTR,
  FEEDBACK_TOOL_ATTR,
  FEEDBACK_TOOL_DEFINITION,
  FEEDBACK_TOOL_NAME,
  FEEDBACK_TURN_ID_ATTR,
  feedbackSpanAttributes,
  FileFeedbackSink,
  recordFeedbackOnSpan,
  registerSendFeedbackTool,
  scrubText,
  validateFeedbackArgs,
  validateFeedbackRecord,
  type FeedbackRecord,
  type FeedbackSink,
  type FeedbackSpanLike,
} from "../src/feedback.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PKG_ROOT = path.resolve(HERE, "..");

function findSpecDir(): string {
  let dir = PKG_ROOT;
  for (let i = 0; i < 6; i++) {
    const candidate = path.join(dir, "specs", "agent-feedback", "v1");
    if (fs.existsSync(path.join(candidate, "schema.json"))) return candidate;
    dir = path.dirname(dir);
  }
  throw new Error("Could not locate specs/agent-feedback/v1/schema.json");
}

const SPEC_DIR = findSpecDir();

function readJsonl(filePath: string): FeedbackRecord[] {
  if (!fs.existsSync(filePath)) return [];
  return fs
    .readFileSync(filePath, "utf8")
    .split("\n")
    .filter((line) => line.trim().length > 0)
    .map((line) => JSON.parse(line) as FeedbackRecord);
}

function makeTempDir(): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), "humax-fb-ts-"));
}

const tempDirs: string[] = [];
const savedEnv: Record<string, string | undefined> = {};

function tmpDir(): string {
  const dir = makeTempDir();
  tempDirs.push(dir);
  return dir;
}

beforeEach(() => {
  savedEnv.HUMAX_FEEDBACK_FILE = process.env.HUMAX_FEEDBACK_FILE;
  trace.disable();
  context.disable();
  propagation.disable();
});

afterEach(() => {
  if (savedEnv.HUMAX_FEEDBACK_FILE === undefined) delete process.env.HUMAX_FEEDBACK_FILE;
  else process.env.HUMAX_FEEDBACK_FILE = savedEnv.HUMAX_FEEDBACK_FILE;
  trace.disable();
  context.disable();
  propagation.disable();
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe("exports, constants, and spec fixtures", () => {
  it("re-exports feedback API cleanly from package index", () => {
    expect(humax.FEEDBACK_SCHEMA_VERSION).toBe("agent-feedback/v1");
    expect(humax.FEEDBACK_TOOL_NAME).toBe("send_feedback");
    expect(humax.DEFAULT_FEEDBACK_SESSION_CAP).toBe(5);
    expect([...humax.FEEDBACK_KINDS]).toEqual(["bug", "confusing", "missing", "slow", "other"]);
    expect([...humax.FEEDBACK_STATUSES]).toEqual(["recorded", "capped", "ignored"]);
    expect([...humax.FEEDBACK_RETENTIONS]).toEqual(["S"]);
    expect([...humax.FEEDBACK_ACL_VISIBILITIES]).toEqual(["shared", "team", "user", "restricted"]);
    expect(humax.FEEDBACK_TOOL_DEFINITION.name).toBe("send_feedback");
    expect(humax.FEEDBACK_TOOL_DEFINITION.inputSchema.additionalProperties).toBe(false);
    expect(humax.FEEDBACK_TOOL_DEFINITION.annotations.readOnlyHint).toBe(false);
    expect(humax.FEEDBACK_TOOL_DEFINITION.annotations.destructiveHint).toBe(false);
    expect(humax.createSendFeedbackHandler).toBe(createSendFeedbackHandler);
    expect(humax.registerSendFeedbackTool).toBe(registerSendFeedbackTool);
    expect(humax.FileFeedbackSink).toBe(FileFeedbackSink);
    expect(humax.MAX_FEEDBACK_ID_LENGTH).toBe(128);
    expect(humax.MAX_FEEDBACK_TOOL_LENGTH).toBe(256);
    expect(humax.MAX_FEEDBACK_OBSERVED_LENGTH).toBe(4000);
    expect(humax.MAX_FEEDBACK_SUGGESTED_FIX_LENGTH).toBe(4000);
    expect(humax.MAX_FEEDBACK_INTENT_LENGTH).toBe(1000);
    expect(humax.MAX_FEEDBACK_IDENTIFIER_LENGTH).toBe(256);
    expect(humax.FEEDBACK_INPUT_STANDARD_SCHEMA["~standard"].version).toBe(1);
    expect(humax.FEEDBACK_INPUT_STANDARD_SCHEMA["~standard"].vendor).toBe("humax-sdk");
    expect(humax.FEEDBACK_INPUT_STANDARD_SCHEMA["~standard"].jsonSchema.input()).toEqual(FEEDBACK_TOOL_DEFINITION.inputSchema);
    expect(humax.FEEDBACK_INPUT_STANDARD_SCHEMA["~standard"].jsonSchema.output()).toEqual(FEEDBACK_TOOL_DEFINITION.inputSchema);
    expect(humax.FEEDBACK_INPUT_STANDARD_SCHEMA["~standard"].validate({ kind: "bad" })).toEqual({ value: { kind: "bad" } });
  });

  it("validates all valid and invalid agent-feedback/v1 spec fixtures", () => {
    const validDir = path.join(SPEC_DIR, "fixtures", "valid");
    const validFiles = fs.readdirSync(validDir).filter((f) => f.endsWith(".json"));
    expect(validFiles.length).toBeGreaterThanOrEqual(1);
    for (const file of validFiles) {
      const doc = JSON.parse(fs.readFileSync(path.join(validDir, file), "utf8"));
      expect(validateFeedbackRecord(doc)).toEqual([]);
      expect(doc.schema_version).toBe(FEEDBACK_SCHEMA_VERSION);
    }

    const invalidDir = path.join(SPEC_DIR, "fixtures", "invalid");
    const manifest = JSON.parse(fs.readFileSync(path.join(invalidDir, "manifest.json"), "utf8")) as {
      fixtures: Array<{ file: string; expected_error_path: string }>;
    };
    expect(manifest.fixtures.length).toBeGreaterThanOrEqual(1);
    for (const item of manifest.fixtures) {
      const doc = JSON.parse(fs.readFileSync(path.join(invalidDir, item.file), "utf8"));
      const errors = validateFeedbackRecord(doc);
      expect(errors).toContain(item.expected_error_path);
    }

    const sample = JSON.parse(fs.readFileSync(path.join(validDir, "agent-feedback-record.json"), "utf8"));
    expect(validateFeedbackRecord({ ...sample, unexpected: 1 })).toContain("<root>");
    expect(validateFeedbackRecord({ ...sample, recorded_at: "2026-02-30T12:00:00Z" })).toContain("recorded_at");
    expect(validateFeedbackRecord({ ...sample, caller: { ...sample.caller, acl_visibility: "public" } })).toContain(
      "caller.acl_visibility",
    );
    expect(validateFeedbackRecord(["not-an-object"])).toEqual(["<root>"]);
    // Low prototype-inheritance and RFC 3339 years 0000-0099 checks.
    expect(validateFeedbackRecord(Object.create(sample))).toEqual(["<root>"]);
    expect(validateFeedbackRecord({ ...sample, caller: Object.create({ acl_visibility: "shared" }) })).toContain("caller");
    expect(validateFeedbackRecord({ ...sample, recorded_at: "0050-01-15T00:00:00Z" })).toEqual([]);
    expect(validateFeedbackRecord({ ...sample, recorded_at: "0000-02-29T00:00:00Z" })).toEqual([]);
    expect(validateFeedbackRecord({ ...sample, recorded_at: "0050-02-29T00:00:00Z" })).toContain("recorded_at");
    expect(validateFeedbackRecord({ ...sample, recorded_at: "0050-02-30T00:00:00Z" })).toContain("recorded_at");
  });

  it("enforces strict arg allowlist and blocks caller spoofing", () => {
    for (const spoof of [
      { kind: "bug", observed: "x", caller: { acl_visibility: "shared" } },
      { kind: "bug", observed: "x", on_behalf_of: "admin@example.com" },
      { kind: "bug", observed: "x", principal_id: "root" },
      { kind: "bug", observed: "x", acl_visibility: "shared" },
      { kind: "bug", observed: "x", retention_class: "Z" },
      { kind: "bug", observed: "x", extra: 123 },
    ]) {
      expect(validateFeedbackArgs(spoof)).toEqual({ parsed: null, error: "unknown_arguments" });
      expect(() => buildFeedbackRecord(spoof)).toThrow(/unknown_arguments/);
    }
    expect(validateFeedbackArgs(null)).toEqual({ parsed: null, error: "invalid_arguments" });
    expect(validateFeedbackArgs({ kind: "nope", observed: "x" })).toEqual({ parsed: null, error: "invalid_kind" });
    expect(validateFeedbackArgs({ kind: "bug", observed: " \0  " })).toEqual({ parsed: null, error: "invalid_observed" });
    expect(validateFeedbackArgs({ kind: "bug", observed: "x".repeat(4001) })).toEqual({
      parsed: null,
      error: "invalid_observed",
    });
    expect(validateFeedbackArgs({ kind: "bug", observed: "ok", tool: 42 })).toEqual({
      parsed: null,
      error: "invalid_tool",
    });
    expect(validateFeedbackArgs({ kind: "bug", observed: "ok", suggested_fix: 42 })).toEqual({
      parsed: null,
      error: "invalid_suggested_fix",
    });
    expect(validateFeedbackArgs({ kind: "bug", observed: "ok", intent: 42 })).toEqual({
      parsed: null,
      error: "invalid_intent",
    });
    const protoSpoof = Object.assign(Object.create({ tool: "spoof" }), { kind: "bug", observed: "ok" });
    expect(validateFeedbackArgs(protoSpoof)).toEqual({ parsed: null, error: "invalid_arguments" });
  });

  it("declares ./package.json export and optional zod peerDependency matching package-lock.json", () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(PKG_ROOT, "package.json"), "utf8")) as {
      exports: Record<string, unknown>;
      peerDependencies: Record<string, string>;
      peerDependenciesMeta: Record<string, { optional?: boolean }>;
    };
    const lock = JSON.parse(fs.readFileSync(path.join(PKG_ROOT, "package-lock.json"), "utf8")) as {
      packages: Record<string, { peerDependencies?: Record<string, string>; peerDependenciesMeta?: Record<string, { optional?: boolean }> }>;
    };
    expect(pkg.exports["./package.json"]).toBe("./package.json");
    expect(pkg.peerDependencies.zod).toBe(">=3.25 <5");
    expect(pkg.peerDependenciesMeta.zod).toEqual({ optional: true });
    expect(lock.packages[""]?.peerDependencies).toEqual(pkg.peerDependencies);
    expect(lock.packages[""]?.peerDependenciesMeta).toEqual(pkg.peerDependenciesMeta);
  });

  it("avoids splitting UTF-16 surrogate pairs when buildFeedbackRecord truncates after scrubbing", () => {
    const isWellFormed = (s: string): boolean => (s as string & { isWellFormed(): boolean }).isWellFormed();
    const makeBoundary = (max: number, extraPad = 0): string => `x${"a".repeat(max - 11 - extraPad)}😀`;

    const rec = buildFeedbackRecord(
      {
        kind: "bug",
        observed: makeBoundary(humax.MAX_FEEDBACK_OBSERVED_LENGTH),
        tool: makeBoundary(humax.MAX_FEEDBACK_TOOL_LENGTH),
        suggested_fix: makeBoundary(humax.MAX_FEEDBACK_SUGGESTED_FIX_LENGTH),
        intent: makeBoundary(humax.MAX_FEEDBACK_INTENT_LENGTH),
      },
      { secrets: ["x"] },
    );
    expect(rec.observed).toHaveLength(humax.MAX_FEEDBACK_OBSERVED_LENGTH - 1);
    expect(rec.tool).toHaveLength(humax.MAX_FEEDBACK_TOOL_LENGTH - 1);
    expect(rec.suggested_fix).toHaveLength(humax.MAX_FEEDBACK_SUGGESTED_FIX_LENGTH - 1);
    expect(rec.intent).toHaveLength(humax.MAX_FEEDBACK_INTENT_LENGTH - 1);
    for (const val of [rec.observed, rec.tool!, rec.suggested_fix!, rec.intent!]) {
      expect(isWellFormed(val)).toBe(true);
      expect(val.endsWith("a")).toBe(true);
    }

    const exactFit = buildFeedbackRecord(
      { kind: "bug", observed: makeBoundary(humax.MAX_FEEDBACK_OBSERVED_LENGTH, 1) },
      { secrets: ["x"] },
    );
    expect(exactFit.observed).toHaveLength(humax.MAX_FEEDBACK_OBSERVED_LENGTH);
    expect(isWellFormed(exactFit.observed)).toBe(true);
    expect(exactFit.observed.endsWith("😀")).toBe(true);
  });
});

describe("secret scrubbing parity (M1 + R2-M1)", () => {
  it("redacts all token classes, auth headers, password-only URLs, provider keys, and PEM blocks", () => {
    const pemHdr = "-----BEGIN " + "RSA PRIVATE KEY-----";
    const pemFtr = "-----END " + "RSA PRIVATE KEY-----";
    const pemBlock = `${pemHdr}\nMIIEowIBAAKCAQEAsecretbody\n${pemFtr}`;
    const truncatedPem = "-----BEGIN " + "PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEF";
    const raw = [
      "humax_live_LIVE_111",
      "aq_live_LEGACY_222",
      "humax_fcg_grantSecret99",
      "fcg_shortGrant88",
      "humax_test_key77",
      "aq_test_key66",
      "aq_fcg_grant55",
      '{"auth": "Bearer \\"my_secret_bearer_token\\""}',
      String.raw`Bearer \'escaped_single_secret\'`,
      'Authorization: Bearer "unclosed_double_secret',
      "Authorization: Bearer 'unclosed_single_secret",
      "Authorization: Basic dXNlcjpwYXNz",
      "Authorization=Basic rawpass99",
      "Basic dXNlcjpzZWNyZXRwYXNz==",
      "Basic YWRtaW46c2VjcmV0",
      "redis://:my_redis_password@redis.internal:6379/0",
      "https://:url_only_token@api.internal/v1",
      "https://alice:pw99@internal.example.com/v1",
      "ghp_1234567890abcdefghij1234567890",
      "github_pat_11ABCDEF_secretTokenValue99",
      "AIzaSyD-1234567890abcdefghijklmno",
      "xoxb-1234567890-abcdefSECRET",
      "AKIA1234567890ABCDEF",
      "AIPA1234567890ABCDEF",
      "ANVA1234567890ABCDEF",
      "sk-ant-1234567890abcdefghij1234",
      "X-Amz-Security-Token: FwoGZXIvYXdzEBYaSecretTok",
      "x-amz-signature=sigSecretValue",
      "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sigPAD==",
      "custom_\0secret_val",
      pemBlock,
      "keep humax_sdk and aq_api intact",
      truncatedPem,
    ].join("\n");

    const cleaned = scrubText(raw, ["custom_secret_val"]);
    for (const leaked of [
      "LIVE_111",
      "LEGACY_222",
      "grantSecret99",
      "shortGrant88",
      "humax_test_key77",
      "aq_test_key66",
      "aq_fcg_grant55",
      "my_secret_bearer_token",
      "escaped_single_secret",
      "unclosed_double_secret",
      "unclosed_single_secret",
      "dXNlcjpwYXNz",
      "rawpass99",
      "dXNlcjpzZWNyZXRwYXNz",
      "YWRtaW46c2VjcmV0",
      "my_redis_password",
      "url_only_token",
      "pw99",
      "ghp_1234567890abcdefghij1234567890",
      "github_pat_11ABCDEF_secretTokenValue99",
      "AIzaSyD-1234567890abcdefghijklmno",
      "xoxb-1234567890-abcdefSECRET",
      "AKIA1234567890ABCDEF",
      "AIPA1234567890ABCDEF",
      "ANVA1234567890ABCDEF",
      "sk-ant-1234567890abcdefghij1234",
      "FwoGZXIvYXdzEBYaSecretTok",
      "sigSecretValue",
      "sigPAD==",
      "custom_secret_val",
      "MIIEowIBAAKCAQEAsecretbody",
      "MIIEvQIBADANBgkqhkiG9w0BAQEF",
    ]) {
      expect(cleaned, `Secret leaked: ${leaked}`).not.toContain(leaked);
    }
    expect(cleaned).not.toContain("Bearer [REDACTED]");
    expect(cleaned).not.toContain("Basic [REDACTED]");
    expect(cleaned).toContain("humax_sdk");
    expect(cleaned).toContain("aq_api");
    expect(cleaned).toContain("redis://[REDACTED]@redis.internal:6379/0");
    expect(cleaned).toContain("https://[REDACTED]@api.internal/v1");
    expect(cleaned).toContain('{"auth": "[REDACTED]"}');
  });

  it("preserves ordinary English phrases containing 'basic'", () => {
    const benign = [
      "What is the basic plan price?",
      "Answer basic questions politely.",
      "Basic Authentication failed with 401.",
      "Basic auth header missing",
    ];
    for (const phrase of benign) {
      expect(scrubText(phrase)).toBe(phrase);
    }
  });

  it("redacts unpadded Basic base64 ending in + or / and avoids quadratic ReDoS backtracking", () => {
    for (const secretHeader of ["Basic dXNlcj++", "Basic a1b2c3+/", "Basic dXNlcjpwYXN/"]) {
      expect(scrubText(secretHeader)).toBe("[REDACTED]");
    }
    const t0 = performance.now();
    expect(scrubText("a".repeat(50_000))).toHaveLength(50_000);
    const t1 = performance.now();
    expect(scrubText(`Basic ${"a".repeat(50_000)}+`)).toBe("[REDACTED]");
    const t2 = performance.now();
    expect(t1 - t0).toBeLessThan(250);
    expect(t2 - t1).toBeLessThan(250);
  });

  it("redacts escaped/inner-quoted Bearer, single-token and @-password URLs, lowercase basic, prefixed fcg_, opaque headers, and normalized longest-first secrets", () => {
    expect(scrubText('Bearer \\"tok\\\\u003d\\"')).toBe("[REDACTED]");
    expect(scrubText('{"auth": "Bearer \\"tok\\\\u003d\\""}')).toBe('{"auth": "[REDACTED]"}');
    expect(scrubText('Bearer \\"tok\\u003d\\"')).toBe("[REDACTED]");
    expect(scrubText('Bearer "a\\"b" keep')).toBe("[REDACTED] keep");
    expect(scrubText("Bearer 'a\\'b' keep")).toBe("[REDACTED] keep");
    expect(scrubText('{"auth": "Bearer \\"a\\\\\\"b\\""}')).toBe('{"auth": "[REDACTED]"}');

    expect(scrubText("https://token123@git.example/org/repo")).toBe("https://[REDACTED]@git.example/org/repo");
    expect(scrubText("https://user:p@ssword@host.example/v1")).toBe("https://[REDACTED]@host.example/v1");
    expect(scrubText("https://user:p@ss:w@rd@host.example:8443/p?e=a@b.example")).toBe(
      "https://[REDACTED]@host.example:8443/p?e=a@b.example",
    );
    expect(scrubText("alice@example.com")).toBe("alice@example.com");
    expect(scrubText("https://example.com/u/alice@example.com")).toBe("https://example.com/u/alice@example.com");
    expect(scrubText("https://example.com?e=alice@example.com")).toBe("https://example.com?e=alice@example.com");

    expect(scrubText("basic dXNlcjpwYXNz")).toBe("[REDACTED]");
    expect(scrubText("basic dXNlcjpwYXNz==")).toBe("[REDACTED]");
    expect(scrubText("BASIC YWRtaW46c2VjcmV0")).toBe("[REDACTED]");
    expect(scrubText("basic authentication failed")).toBe("basic authentication failed");
    expect(scrubText("basic questions")).toBe("basic questions");

    expect(scrubText("my_fcg_secret123")).toBe("[REDACTED]");
    expect(scrubText("token=prefix_fcg_abc99")).toBe("token=[REDACTED]");

    expect(scrubText("X-Humax-Final-Check-Grant: opaque-grant-1")).toBe("[REDACTED]");
    expect(scrubText("x-humax-final-check-grant:opaque-grant-2")).toBe("[REDACTED]");
    expect(scrubText("X-API-Key: opaque-key-1")).toBe("[REDACTED]");
    expect(scrubText("x-api-key=opaque-key-2&ok=1")).toBe("[REDACTED]&ok=1");
    expect(scrubText("Authorization: Token opaque-tok-1")).toBe("[REDACTED]");
    expect(scrubText("authorization: token opaque-tok-2")).toBe("[REDACTED]");
    expect(scrubText('Authorization: Token "a\\"b"')).toBe("[REDACTED]");
    expect(scrubText("X-API-Key: \nnext line")).toBe("X-API-Key: \nnext line");
    expect(scrubText("Token expired")).toBe("Token expired");

    expect(scrubText("abcdef", ["abc", "abcdef"])).toBe("[REDACTED]");
    expect(scrubText("abcdef and abc", ["abc", "abcdef"])).toBe("[REDACTED] and [REDACTED]");
    expect(scrubText("secret", ["sec\0ret"])).toBe("[REDACTED]");
    expect(scrubText("keep", ["\0\0"])).toBe("keep");
    expect(scrubText("abcdef", ["abc", "ab\0cdef"])).toBe("[REDACTED]");

    const t0 = performance.now();
    scrubText(`https://${"a".repeat(100_000)}`);
    scrubText(`Bearer \\"${"\\\\".repeat(50_000)}`);
    scrubText("a".repeat(100_000));
    expect(performance.now() - t0).toBeLessThan(500);
  });
});

describe("FileFeedbackSink safety (M2 + M3)", () => {
  it("resolves path lazily, enforces write-only surface, tightens 0o644->0o600, creates 0o700 dir, and handles surrogates", async () => {
    const dir = tmpDir();
    // Lazy construction: even unexpandable ~user never throws in constructor.
    const badTilde = new FileFeedbackSink("~nonexistent_user_for_ts_test_xyz/fb.jsonl");
    expect(badTilde).toBeInstanceOf(FileFeedbackSink);
    const badHandler = createSendFeedbackHandler({ sink: badTilde, spanProvider: () => null });
    expect(await badHandler({ kind: "bug", observed: "No home" })).toEqual({ status: "ignored", reason: "sink_error" });

    // Write-only surface: no read-back methods.
    for (const forbidden of ["read", "readAll", "list", "get", "query", "iterRecords"]) {
      expect(forbidden in badTilde).toBe(false);
    }

    // Env resolution.
    const envPath = path.join(dir, "env_sub", "feedback.jsonl");
    process.env.HUMAX_FEEDBACK_FILE = envPath;
    expect(defaultFeedbackPath()).toBe(envPath);

    const record = buildFeedbackRecord(
      { kind: "bug", observed: "Bad surrogate \ud800 and emoji 😀 end." },
      { context: { turn_id: "t-1", principal_id: "svc", on_behalf_of: "alex@example.com", acl_visibility: "user", scopes: ["user:alex"] } },
    );

    // Loose 0o644 regular file is tightened to 0o600 and lone surrogate becomes valid UTF-8.
    const looseDir = path.join(dir, "loose_dir");
    fs.mkdirSync(looseDir, { mode: 0o700 });
    const looseFile = path.join(looseDir, "fb.jsonl");
    fs.writeFileSync(looseFile, "", "utf8");
    fs.chmodSync(looseFile, 0o644);
    new FileFeedbackSink(looseFile).write(record);
    expect(fs.statSync(looseFile).mode & 0o777).toBe(0o600);
    const [written] = readJsonl(looseFile);
    expect(validateFeedbackRecord(written)).toEqual([]);
    expect(written.observed).toContain("\ufffd");
    expect(written.observed).toContain("😀");
    expect(written.caller.on_behalf_of).toBe("alex@example.com");

    // Newly created parent directory has no group/other bits (0o700).
    const freshFile = path.join(dir, "fresh_private_dir", "fb.jsonl");
    new FileFeedbackSink(freshFile).write(record);
    expect(fs.statSync(path.dirname(freshFile)).mode & 0o077).toBe(0);
  });

  it("refuses symlinks, dangling symlinks, and readerless FIFOs without blocking or consuming cap", async () => {
    const dir = tmpDir();
    const record = buildFeedbackRecord({ kind: "bug", observed: "Safety check" });

    const realTarget = path.join(dir, "real.txt");
    fs.writeFileSync(realTarget, "untouched", "utf8");
    const linkPath = path.join(dir, "link.jsonl");
    fs.symlinkSync(realTarget, linkPath);
    expect(() => new FileFeedbackSink(linkPath).write(record)).toThrow();
    expect(fs.readFileSync(realTarget, "utf8")).toBe("untouched");

    const dangling = path.join(dir, "dangling.jsonl");
    fs.symlinkSync(path.join(dir, "missing.jsonl"), dangling);
    expect(() => new FileFeedbackSink(dangling).write(record)).toThrow();
    expect(fs.existsSync(path.join(dir, "missing.jsonl"))).toBe(false);

    // Unwritable / symlink target degrades to sink_error and preserves cap.
    const hLink = createSendFeedbackHandler({ sink: new FileFeedbackSink(linkPath), sessionCap: 1, spanProvider: () => null });
    expect(await hLink({ kind: "bug", observed: "attempt 1" })).toEqual({ status: "ignored", reason: "sink_error" });
    expect(await hLink({ kind: "bug", observed: "attempt 2" })).toEqual({ status: "ignored", reason: "sink_error" });

    // Readerless FIFO fails immediately instead of hanging (POSIX).
    if (process.platform !== "win32") {
      const fifoPath = path.join(dir, "pipe.jsonl");
      execFileSync("mkfifo", [fifoPath]);
      expect(() => new FileFeedbackSink(fifoPath).write(record)).toThrow();
    }
  });

  it("refuses parent-directory symlinks without creating nested directories or consuming cap", async () => {
    const dir = tmpDir();
    const outside = path.join(dir, "outside");
    fs.mkdirSync(outside, { mode: 0o700 });
    const dirLink = path.join(dir, "symlink-dir");
    fs.symlinkSync(outside, dirLink);
    const record = buildFeedbackRecord({ kind: "bug", observed: "Parent symlink check" });

    expect(() => new FileFeedbackSink(path.join(dirLink, "fb.jsonl")).write(record)).toThrow(Error);
    expect(fs.existsSync(path.join(outside, "fb.jsonl"))).toBe(false);

    expect(() => new FileFeedbackSink(path.join(dirLink, "nested", "deep", "fb.jsonl")).write(record)).toThrow(Error);
    expect(fs.existsSync(path.join(outside, "nested"))).toBe(false);

    const danglingDir = path.join(dir, "dangling-dir-link");
    fs.symlinkSync(path.join(dir, "nonexistent"), danglingDir);
    expect(() => new FileFeedbackSink(path.join(danglingDir, "nested", "fb.jsonl")).write(record)).toThrow(Error);
    expect(fs.existsSync(path.join(dir, "nonexistent"))).toBe(false);

    const handler = createSendFeedbackHandler({
      sink: new FileFeedbackSink(path.join(dirLink, "fb.jsonl")),
      sessionCap: 1,
      spanProvider: () => null,
    });
    expect(await handler({ kind: "bug", observed: "attempt 1" })).toEqual({ status: "ignored", reason: "sink_error" });
    expect(await handler({ kind: "bug", observed: "attempt 2" })).toEqual({ status: "ignored", reason: "sink_error" });

    const racedLink = path.join(dir, "raced-link");
    const racedReal = path.join(dir, "raced-real");
    const origMkdir = fs.mkdirSync.bind(fs);
    const spy = vi.spyOn(fs, "mkdirSync").mockImplementation(((p: fs.PathLike, opts?: fs.MakeDirectoryOptions) => {
      if (String(p) === racedLink && !fs.existsSync(racedLink)) fs.symlinkSync(outside, racedLink);
      if (String(p) === racedReal && !fs.existsSync(racedReal)) origMkdir(racedReal, { mode: 0o700 });
      return origMkdir(p, opts);
    }) as typeof fs.mkdirSync);
    try {
      expect(() => new FileFeedbackSink(path.join(racedLink, "sub", "fb.jsonl")).write(record)).toThrow(Error);
      expect(fs.existsSync(path.join(outside, "sub"))).toBe(false);
      new FileFeedbackSink(path.join(racedReal, "sub", "fb.jsonl")).write(record);
      expect(fs.existsSync(path.join(racedReal, "sub", "fb.jsonl"))).toBe(true);
    } finally {
      spy.mockRestore();
    }
  });

  it("enforces sessionCap under concurrent writes", async () => {
    const dir = tmpDir();
    const outFile = path.join(dir, "concurrent.jsonl");
    const handler = createSendFeedbackHandler({
      sink: new FileFeedbackSink(outFile),
      sessionCap: 3,
      spanProvider: () => null,
    });
    const results = await Promise.all(
      Array.from({ length: 8 }, (_, i) =>
        handler({ kind: FEEDBACK_KINDS[i % FEEDBACK_KINDS.length], observed: `Concurrent issue ${i}` }),
      ),
    );
    expect(results.filter((r) => r.status === "recorded" && r.sink === "file")).toHaveLength(3);
    expect(results.filter((r) => r.status === "capped" && r.reason === "session_cap")).toHaveLength(5);
    const records = readJsonl(outFile);
    expect(records).toHaveLength(3);
    for (const rec of records) expect(validateFeedbackRecord(rec)).toEqual([]);
  });
});

describe("span parity, non-blocking M3, and dual-sink cap accounting (M4)", () => {
  it("records exact canonical aq.feedback.* attributes on live OTel spans and supports optional event", async () => {
    const exporter = new InMemorySpanExporter();
    new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] }).register();

    const handler = createSendFeedbackHandler({
      contextProvider: () => ({
        turn_id: "turn-7",
        principal_id: "svc-bot",
        on_behalf_of: "alex@example.com",
        acl_visibility: "user",
        scopes: ["user:alex", "billing:read"],
      }),
      idFactory: () => "fb-otel-1",
    });

    const tracer = trace.getTracer("test");
    const ack = await tracer.startActiveSpan("execute_tool send_feedback", async (s) => {
      try {
        return await handler({
          tool: "get_invoice",
          kind: "slow",
          observed: "Took 14 seconds.",
          suggested_fix: "Add pagination.",
          intent: "Report slow invoice lookup.",
        });
      } finally {
        s.end();
      }
    });

    expect(ack).toEqual({ status: "recorded", feedback_id: "fb-otel-1", sink: "span" });
    const [span] = exporter.getFinishedSpans();
    expect(span.attributes).toMatchObject({
      [FEEDBACK_SCHEMA_VERSION_ATTR]: FEEDBACK_SCHEMA_VERSION,
      [FEEDBACK_ID_ATTR]: "fb-otel-1",
      [FEEDBACK_STATUS_ATTR]: "recorded",
      [FEEDBACK_RETENTION_ATTR]: "S",
      [FEEDBACK_TOOL_ATTR]: "get_invoice",
      [FEEDBACK_KIND_ATTR]: "slow",
      [FEEDBACK_OBSERVED_ATTR]: "Took 14 seconds.",
      [FEEDBACK_SUGGESTED_FIX_ATTR]: "Add pagination.",
      [FEEDBACK_INTENT_ATTR]: "Report slow invoice lookup.",
      [FEEDBACK_TURN_ID_ATTR]: "turn-7",
      [FEEDBACK_PRINCIPAL_ID_ATTR]: "svc-bot",
      [FEEDBACK_ON_BEHALF_OF_ATTR]: "alex@example.com",
      [FEEDBACK_ACL_VISIBILITY_ATTR]: "user",
      [FEEDBACK_SCOPES_ATTR]: ["user:alex", "billing:read"],
    });
    expect(span.events).toHaveLength(0);

    // Opt-in emitEvent=true attaches aq.feedback event.
    const events: Array<{ name: string; attrs?: Record<string, unknown> }> = [];
    const attrs: Record<string, unknown> = {};
    const fakeSpan: FeedbackSpanLike = {
      isRecording: () => true,
      setAttribute: (k, v) => { attrs[k] = v; },
      addEvent: (name, evAttrs) => { events.push({ name, attrs: evAttrs }); },
    };
    const rec = buildFeedbackRecord({ kind: "bug", observed: "Crash" }, { feedbackId: "fb-ev-1" });
    expect(feedbackSpanAttributes(rec)[FEEDBACK_STATUS_ATTR]).toBe("recorded");
    recordFeedbackOnSpan(fakeSpan, rec, { emitEvent: true });
    expect(events).toHaveLength(1);
    expect(events[0].name).toBe(FEEDBACK_EVENT_NAME);
    expect(events[0].attrs?.feedback_id).toBe("fb-ev-1");
  });

  it("never throws when spanProvider or isRecording throws (M3)", async () => {
    const hProvider = createSendFeedbackHandler({
      spanProvider: () => { throw new Error("provider boom"); },
      fallbackToFile: false,
    });
    expect(await hProvider({ kind: "bug", observed: "x" })).toEqual({ status: "ignored", reason: "internal_error" });

    const hRec = createSendFeedbackHandler({
      spanProvider: () => ({
        isRecording: () => { throw new Error("isRecording boom"); },
        setAttribute: () => {},
      }),
      fallbackToFile: false,
    });
    expect(await hRec({ kind: "bug", observed: "x" })).toEqual({ status: "ignored", reason: "internal_error" });
  });

  it("sets schema_version and status on all span outcomes and enforces dual-sink cap accounting (M4)", async () => {
    const dir = tmpDir();
    const makeFakeSpan = (failWrites = false) => {
      const attrs: Record<string, unknown> = {};
      const span: FeedbackSpanLike = {
        isRecording: () => true,
        setAttribute: (k, v) => {
          if (failWrites) throw new Error("span write failed");
          attrs[k] = v;
        },
      };
      return { span, attrs };
    };

    // Invalid args -> schema_version + ignored.
    const sInvalid = makeFakeSpan();
    const hInvalid = createSendFeedbackHandler({ spanProvider: () => sInvalid.span, sessionCap: 1 });
    expect(await hInvalid({ kind: "bad", observed: "x" })).toEqual({ status: "ignored", reason: "invalid_kind" });
    expect(sInvalid.attrs[FEEDBACK_SCHEMA_VERSION_ATTR]).toBe(FEEDBACK_SCHEMA_VERSION);
    expect(sInvalid.attrs[FEEDBACK_STATUS_ATTR]).toBe("ignored");

    // Invalid context -> schema_version + ignored.
    const sCtx = makeFakeSpan();
    const hCtx = createSendFeedbackHandler({
      spanProvider: () => sCtx.span,
      contextProvider: () => "bad-context" as never,
    });
    expect(await hCtx({ kind: "bug", observed: "x" })).toEqual({ status: "ignored", reason: "invalid_context" });
    expect(sCtx.attrs[FEEDBACK_SCHEMA_VERSION_ATTR]).toBe(FEEDBACK_SCHEMA_VERSION);
    expect(sCtx.attrs[FEEDBACK_STATUS_ATTR]).toBe("ignored");

    // Capped -> schema_version + capped.
    const sCap = makeFakeSpan();
    const hCap = createSendFeedbackHandler({ spanProvider: () => sCap.span, sessionCap: 0 });
    expect(await hCap({ kind: "bug", observed: "x" })).toEqual({ status: "capped", reason: "session_cap" });
    expect(sCap.attrs[FEEDBACK_SCHEMA_VERSION_ATTR]).toBe(FEEDBACK_SCHEMA_VERSION);
    expect(sCap.attrs[FEEDBACK_STATUS_ATTR]).toBe("capped");

    // Dual-sink: broken span + healthy FileFeedbackSink counts toward sessionCap (no unbounded disk writes).
    const dualFile = path.join(dir, "dual_broken_span.jsonl");
    const hDualBadSpan = createSendFeedbackHandler({
      sink: new FileFeedbackSink(dualFile),
      spanProvider: () => makeFakeSpan(true).span,
      sessionCap: 1,
    });
    const ack1 = await hDualBadSpan({ kind: "bug", observed: "First writes to file" });
    expect(ack1.status).toBe("recorded");
    if (ack1.status === "recorded") expect(ack1.sink).toBe("file");
    expect(await hDualBadSpan({ kind: "bug", observed: "Second must be capped" })).toEqual({
      status: "capped",
      reason: "session_cap",
    });
    expect(readJsonl(dualFile)).toHaveLength(1);

    // Dual-sink: healthy span + broken sink still records to span and enforces cap.
    const brokenSink: FeedbackSink = { write: () => { throw new Error("disk full"); } };
    const sHealthy = makeFakeSpan(false);
    const hDualBadSink = createSendFeedbackHandler({
      sink: brokenSink,
      spanProvider: () => sHealthy.span,
      sessionCap: 1,
    });
    const ackSpan = await hDualBadSink({ kind: "slow", observed: "Span survives broken sink" });
    expect(ackSpan.status).toBe("recorded");
    if (ackSpan.status === "recorded") expect(ackSpan.sink).toBe("span");
    expect(sHealthy.attrs[FEEDBACK_STATUS_ATTR]).toBe("recorded");
    expect(await hDualBadSink({ kind: "slow", observed: "Capped" })).toEqual({ status: "capped", reason: "session_cap" });

    // Dual-sink: both fail -> ignored/sink_error and cap NOT consumed.
    const hBothFail = createSendFeedbackHandler({
      sink: brokenSink,
      spanProvider: () => makeFakeSpan(true).span,
      sessionCap: 1,
    });
    expect(await hBothFail({ kind: "bug", observed: "both fail 1" })).toEqual({ status: "ignored", reason: "sink_error" });
    expect(await hBothFail({ kind: "bug", observed: "both fail 2" })).toEqual({ status: "ignored", reason: "sink_error" });
  });

  it("rejects Promise/non-plain contexts, rejects acl_visibility: null, sanitizes bad feedbackIds, and handles minimal records", async () => {
    const attrs: Record<string, unknown> = {};
    const fakeSpan: FeedbackSpanLike = {
      isRecording: () => true,
      setAttribute: (k, v) => { attrs[k] = v; },
    };

    // Promise returned from async contextProvider is rejected as invalid_context (not silently coerced to shared).
    const hPromiseCtx = createSendFeedbackHandler({
      spanProvider: () => fakeSpan,
      contextProvider: (() => Promise.resolve({ acl_visibility: "user" })) as never,
    });
    expect(await hPromiseCtx({ kind: "bug", observed: "x" })).toEqual({ status: "ignored", reason: "invalid_context" });
    expect(attrs[FEEDBACK_STATUS_ATTR]).toBe("ignored");
    expect(attrs[FEEDBACK_SCHEMA_VERSION_ATTR]).toBe(FEEDBACK_SCHEMA_VERSION);

    // Non-plain class instance context (Map/Date) rejected.
    const hMapCtx = createSendFeedbackHandler({
      spanProvider: () => fakeSpan,
      contextProvider: (() => new Map()) as never,
    });
    expect(await hMapCtx({ kind: "bug", observed: "x" })).toEqual({ status: "ignored", reason: "invalid_context" });

    // Explicit acl_visibility: null rejected (not coerced to "shared").
    const hNullVis = createSendFeedbackHandler({
      spanProvider: () => fakeSpan,
      contextProvider: () => ({ acl_visibility: null as never }),
    });
    expect(await hNullVis({ kind: "bug", observed: "x" })).toEqual({ status: "ignored", reason: "invalid_context" });
    expect(() => buildFeedbackRecord({ kind: "bug", observed: "x" }, { context: { acl_visibility: null as never } })).toThrow();

    // Non-string or NUL-only idFactory / feedbackId handled cleanly.
    expect(() => buildFeedbackRecord({ kind: "bug", observed: "x" }, { feedbackId: null as never })).toThrow(TypeError);
    expect(() => buildFeedbackRecord({ kind: "bug", observed: "x" }, { feedbackId: "\0  " })).toThrow(RangeError);
    const written: FeedbackRecord[] = [];
    const memSink: FeedbackSink = { write: (r) => { written.push(r); } };
    const hNullId = createSendFeedbackHandler({ sink: memSink, spanProvider: () => null, idFactory: (() => null) as never });
    const ackNull = await hNullId({ kind: "bug", observed: "null id" });
    expect(ackNull.status).toBe("recorded");
    if (ackNull.status === "recorded") {
      expect(ackNull.feedback_id).not.toBe("null");
      expect(ackNull.feedback_id.length).toBeGreaterThan(10);
    }
    const hNulId = createSendFeedbackHandler({ sink: memSink, spanProvider: () => null, idFactory: () => "fb-\0-ok" });
    const ackNul = await hNulId({ kind: "bug", observed: "nul id" });
    expect(ackNul).toEqual({ status: "recorded", feedback_id: "fb--ok", sink: "custom" });
    for (const r of written) expect(validateFeedbackRecord(r)).toEqual([]);

    // Minimal schema-valid record (omitting optional fields and caller.scopes) works without throwing or emitting undefined.
    const minimalRecord = {
      schema_version: FEEDBACK_SCHEMA_VERSION,
      feedback_id: "fb-minimal-1",
      recorded_at: "2026-04-12T00:00:00Z",
      kind: "bug" as const,
      observed: "Minimal schema-valid record",
      caller: { acl_visibility: "shared" as const },
    };
    expect(validateFeedbackRecord(minimalRecord)).toEqual([]);
    const minAttrs = feedbackSpanAttributes(minimalRecord);
    expect(Object.values(minAttrs).every((v) => v !== undefined)).toBe(true);
    expect(minAttrs).toEqual({
      [FEEDBACK_SCHEMA_VERSION_ATTR]: FEEDBACK_SCHEMA_VERSION,
      [FEEDBACK_ID_ATTR]: "fb-minimal-1",
      [FEEDBACK_STATUS_ATTR]: "recorded",
      [FEEDBACK_RETENTION_ATTR]: "S",
      [FEEDBACK_KIND_ATTR]: "bug",
      [FEEDBACK_OBSERVED_ATTR]: "Minimal schema-valid record",
      [FEEDBACK_ACL_VISIBILITY_ATTR]: "shared",
    });
    const minSpanAttrs: Record<string, unknown> = {};
    recordFeedbackOnSpan(
      { isRecording: () => true, setAttribute: (k, v) => { minSpanAttrs[k] = v; }, addEvent: () => {} },
      minimalRecord,
      { emitEvent: true },
    );
    expect(minSpanAttrs).toEqual(minAttrs);
  });

  it("enforces sessionCap under async Promise-returning sinks and releases slot on async rejection", async () => {
    const writes: FeedbackRecord[] = [];
    const slowAsyncSink: FeedbackSink = {
      write: async (rec) => {
        await new Promise((resolve) => setTimeout(resolve, 15));
        writes.push(rec);
      },
    };
    const hConcurrent = createSendFeedbackHandler({ sink: slowAsyncSink, sessionCap: 2, spanProvider: () => null });
    const acks = await Promise.all(
      Array.from({ length: 6 }, (_, i) => hConcurrent({ kind: "slow", observed: `async item ${i}` })),
    );
    expect(acks.filter((a) => a.status === "recorded" && a.sink === "custom")).toHaveLength(2);
    expect(acks.filter((a) => a.status === "capped" && a.reason === "session_cap")).toHaveLength(4);
    expect(writes).toHaveLength(2);

    let failNext = true;
    const flakyAsyncSink: FeedbackSink = {
      write: async (rec) => {
        await new Promise((resolve) => setTimeout(resolve, 5));
        if (failNext) {
          failNext = false;
          throw new Error("transient async write failure");
        }
        writes.push(rec);
      },
    };
    const hFlaky = createSendFeedbackHandler({ sink: flakyAsyncSink, sessionCap: 1, spanProvider: () => null });
    expect(await hFlaky({ kind: "bug", observed: "first fails" })).toEqual({ status: "ignored", reason: "sink_error" });
    const recovered = await hFlaky({ kind: "bug", observed: "second succeeds" });
    expect(recovered.status).toBe("recorded");
    expect(await hFlaky({ kind: "bug", observed: "third capped" })).toEqual({ status: "capped", reason: "session_cap" });
  });

  it("clones Standard Schema JSON output, snapshots handler options, and scopes sessionCap per principal", async () => {
    const std = humax.FEEDBACK_INPUT_STANDARD_SCHEMA["~standard"].jsonSchema;
    const in1 = std.input() as unknown as { required: string[]; properties: { kind: { enum: string[] } } };
    in1.required.push("tampered");
    in1.properties.kind.enum.push("tampered");
    const out1 = std.output() as unknown as { required: string[]; properties: { kind: { enum: string[] } } };
    out1.required.push("tampered-out");
    expect(std.input()).toEqual(FEEDBACK_TOOL_DEFINITION.inputSchema);
    expect(std.output()).toEqual(FEEDBACK_TOOL_DEFINITION.inputSchema);
    expect(FEEDBACK_TOOL_DEFINITION.inputSchema.required).toEqual(["kind", "observed"]);

    const initialWrites: FeedbackRecord[] = [];
    const swappedWrites: FeedbackRecord[] = [];
    const secrets = ["init_secret"];
    const opts = {
      sink: { write: (r: FeedbackRecord) => { initialWrites.push(r); } } as FeedbackSink,
      spanProvider: () => null as FeedbackSpanLike | null,
      contextProvider: () => ({ principal_id: "alice" as string | null }),
      secrets,
      sessionCap: 5,
    };
    const handler = createSendFeedbackHandler(opts);
    opts.sink = { write: (r: FeedbackRecord) => { swappedWrites.push(r); } };
    opts.spanProvider = () => { throw new Error("should not be called"); };
    opts.contextProvider = () => ({ principal_id: "bob" });
    secrets.push("later_secret");

    expect((await handler({ kind: "bug", observed: "init_secret later_secret" })).status).toBe("recorded");
    expect(swappedWrites).toHaveLength(0);
    expect(initialWrites).toHaveLength(1);
    expect(initialWrites[0].caller.principal_id).toBe("alice");
    expect(initialWrites[0].observed).toBe("[REDACTED] later_secret");

    let activePrincipal: string | null = "alice";
    let failWrite = false;
    const perPrincipal = createSendFeedbackHandler({
      sink: { write: () => { if (failWrite) throw new Error("boom"); } },
      spanProvider: () => null,
      contextProvider: () => ({ principal_id: activePrincipal }),
      sessionCap: 1,
    });
    expect((await perPrincipal({ kind: "bug", observed: "a1" })).status).toBe("recorded");
    expect(await perPrincipal({ kind: "bug", observed: "a2" })).toEqual({ status: "capped", reason: "session_cap" });
    activePrincipal = "bob";
    failWrite = true;
    expect(await perPrincipal({ kind: "bug", observed: "b-fail" })).toEqual({ status: "ignored", reason: "sink_error" });
    failWrite = false;
    expect((await perPrincipal({ kind: "bug", observed: "b1" })).status).toBe("recorded");
    expect(await perPrincipal({ kind: "bug", observed: "b2" })).toEqual({ status: "capped", reason: "session_cap" });
    activePrincipal = null;
    expect((await perPrincipal({ kind: "bug", observed: "anon1" })).status).toBe("recorded");
    expect(await perPrincipal({ kind: "bug", observed: "anon2" })).toEqual({ status: "capped", reason: "session_cap" });
    activePrincipal = "__default__";
    expect((await perPrincipal({ kind: "bug", observed: "lit1" })).status).toBe("recorded");
  });
});

describe("registerSendFeedbackTool and drop-in example", () => {
  it("supports McpServer registerTool, tool, and custom addTool adapters", async () => {
    const dir = tmpDir();
    const outFile = path.join(dir, "mcp_registered.jsonl");
    const sink = new FileFeedbackSink(outFile);
    const opts = {
      sink,
      spanProvider: () => null,
      contextProvider: () => ({ turn_id: "t-mcp", principal_id: "svc", on_behalf_of: "u@example.com", acl_visibility: "user" as const }),
    };

    // 1. McpServer.registerTool(name, config, cb)
    let regArgs: unknown[] = [];
    const regServer = {
      registerTool: (name: string, config: Record<string, unknown>, cb: (args: unknown) => Promise<unknown>) => {
        regArgs = [name, config, cb];
      },
    };
    registerSendFeedbackTool(regServer, opts);
    expect(regArgs[0]).toBe(FEEDBACK_TOOL_NAME);
    const res1 = (await (regArgs[2] as (args: unknown) => Promise<{ content: Array<{ type: string; text: string }>; isError: boolean }>)({
      kind: "missing",
      tool: "search",
      observed: "Missing filter.",
    }));
    expect(res1.isError).toBe(false);
    expect(JSON.parse(res1.content[0].text).status).toBe("recorded");

    // 2. McpServer.tool(name, description, schema, cb)
    let toolArgs: unknown[] = [];
    const toolServer = {
      tool: (name: string, desc: string, schema: unknown, cb: (args: unknown) => Promise<unknown>) => {
        toolArgs = [name, desc, schema, cb];
      },
    };
    registerSendFeedbackTool(toolServer, opts);
    expect(toolArgs[0]).toBe(FEEDBACK_TOOL_NAME);
    const res2 = (await (toolArgs[3] as (args: unknown) => Promise<{ content: Array<{ type: string; text: string }>; isError: boolean }>)({
      kind: "slow",
      observed: "Slow query.",
    }));
    expect(res2.isError).toBe(false);
    expect(JSON.parse(res2.content[0].text).status).toBe("recorded");

    // 3. Custom server.addTool(definition, cb)
    let added: { def?: unknown; cb?: (args: unknown) => Promise<unknown> } = {};
    const customServer = {
      addTool: (def: unknown, cb: (args: unknown) => Promise<unknown>) => {
        added = { def, cb };
      },
    };
    registerSendFeedbackTool(customServer, opts);
    expect(added.def).toEqual(FEEDBACK_TOOL_DEFINITION);
    const res3 = (await added.cb!({ kind: "other", observed: "Minor typo." })) as {
      content: Array<{ type: string; text: string }>;
      isError: boolean;
    };
    expect(res3.isError).toBe(false);
    expect(JSON.parse(res3.content[0].text).status).toBe("recorded");

    const records = readJsonl(outFile);
    expect(records).toHaveLength(3);
    for (const rec of records) {
      expect(validateFeedbackRecord(rec)).toEqual([]);
      expect(rec.caller.on_behalf_of).toBe("u@example.com");
    }

    expect(() => registerSendFeedbackTool({} as never)).toThrow(TypeError);
  });

  it("supports MCP SDK v1.x Zod raw shapes, varargs tool(name, ...rest), v2.x StandardSchemaWithJSON, and schema overrides", async () => {
    const dir = tmpDir();
    const outFile = path.join(dir, "mcp_compat.jsonl");
    const baseOpts = { sink: new FileFeedbackSink(outFile), spanProvider: () => null };

    // 1. Default registration with Zod installed yields a real Zod raw shape (v1.x) that ALSO carries ~standard (v2.x).
    let regConfig: Record<string, unknown> | undefined;
    registerSendFeedbackTool(
      { registerTool: (_name: string, config: Record<string, unknown>) => { regConfig = config; } },
      baseOpts,
    );
    const shape = regConfig?.inputSchema as Record<string, unknown>;
    expect(Object.keys(shape).sort()).toEqual(["intent", "kind", "observed", "suggested_fix", "tool"]);
    const zodObj = z.object(shape as z.ZodRawShape);
    expect(zodObj.safeParse({ kind: "bug", observed: "broken" }).success).toBe(true);
    expect(zodObj.safeParse({ kind: "nope", observed: "broken" }).success).toBe(false);
    const generatedSchema = z.toJSONSchema(zodObj) as { required?: string[]; properties?: Record<string, unknown> };
    expect(generatedSchema.required).toEqual(["kind", "observed"]);
    expect(Object.keys(generatedSchema.properties ?? {}).sort()).toEqual(["intent", "kind", "observed", "suggested_fix", "tool"]);
    expect("~standard" in shape).toBe(true);
    const std = (shape as unknown as typeof humax.FEEDBACK_INPUT_STANDARD_SCHEMA)["~standard"];
    expect(std.jsonSchema.input()).toEqual(FEEDBACK_TOOL_DEFINITION.inputSchema);
    expect(std.validate({ kind: "invalid" })).toEqual({ value: { kind: "invalid" } });

    // 2. Varargs McpServer.prototype.tool(name, ...rest) has tool.length === 1 and must still receive the 4-arg Zod shape form.
    let varargsCall: unknown[] = [];
    const varargsToolServer = {
      tool(name: string, ...rest: unknown[]) {
        varargsCall = [name, ...rest];
      },
    };
    expect(varargsToolServer.tool.length).toBe(1);
    registerSendFeedbackTool(varargsToolServer, { ...baseOpts, zod: z });
    expect(varargsCall).toHaveLength(4);
    expect(varargsCall[0]).toBe(FEEDBACK_TOOL_NAME);
    expect(typeof varargsCall[1]).toBe("string");
    expect(z.object(varargsCall[2] as z.ZodRawShape).safeParse({ kind: "slow", observed: "10s" }).success).toBe(true);
    expect(typeof varargsCall[3]).toBe("function");

    // 3. When Zod is absent (zod: null), registerTool falls back to FEEDBACK_INPUT_STANDARD_SCHEMA (v2.x StandardSchemaWithJSON)
    //    and varargs tool() falls back cleanly to the 3-arg (name, description, cb) form.
    let v2Config: Record<string, unknown> | undefined;
    registerSendFeedbackTool(
      { registerTool: (_name: string, config: Record<string, unknown>) => { v2Config = config; } },
      { ...baseOpts, zod: null },
    );
    expect(v2Config?.inputSchema).toBe(humax.FEEDBACK_INPUT_STANDARD_SCHEMA);
    let noZodToolCall: unknown[] = [];
    registerSendFeedbackTool(
      { tool(name: string, ...rest: unknown[]) { noZodToolCall = [name, ...rest]; } },
      { ...baseOpts, zod: null },
    );
    expect(noZodToolCall).toHaveLength(3);
    expect(typeof noZodToolCall[2]).toBe("function");

    // 4. Explicit inputSchema override is passed verbatim on both registerTool and tool(name, ...rest).
    const customSchema = { custom: "schema" };
    let overrideReg: unknown;
    registerSendFeedbackTool(
      { registerTool: (_name: string, config: Record<string, unknown>) => { overrideReg = config.inputSchema; } },
      { ...baseOpts, inputSchema: customSchema },
    );
    expect(overrideReg).toBe(customSchema);
    let overrideTool: unknown[] = [];
    registerSendFeedbackTool(
      { tool(name: string, ...rest: unknown[]) { overrideTool = [name, ...rest]; } },
      { ...baseOpts, inputSchema: customSchema },
    );
    expect(overrideTool[2]).toBe(customSchema);
  });

  it("ships a < 10 line drop-in example in examples/mcp-send-feedback.ts", () => {
    const examplePath = path.join(PKG_ROOT, "examples", "mcp-send-feedback.ts");
    expect(fs.existsSync(examplePath)).toBe(true);
    const lines = fs.readFileSync(examplePath, "utf8").trimEnd().split("\n");
    expect(lines.length).toBeLessThan(10);
  });
});
