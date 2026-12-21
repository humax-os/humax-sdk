/**
 * Neutral `agent-feedback/v1` helpers, canonical `aq.feedback.*` span attributes,
 * write-only JSONL file sink, and drop-in MCP `send_feedback` registration.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";

import { trace, type AttributeValue } from "@opentelemetry/api";

import { isTracingDisabled } from "./config.js";

export const FEEDBACK_SCHEMA_VERSION = "agent-feedback/v1" as const;
export const FEEDBACK_TOOL_NAME = "send_feedback" as const;
export const FEEDBACK_KINDS = ["bug", "confusing", "missing", "slow", "other"] as const;
export const FEEDBACK_STATUSES = ["recorded", "capped", "ignored"] as const;
export const FEEDBACK_RETENTIONS = ["S"] as const;
export const FEEDBACK_ACL_VISIBILITIES = ["shared", "team", "user", "restricted"] as const;
export const DEFAULT_FEEDBACK_SESSION_CAP = 5;
export const FEEDBACK_FILE_ENV = "HUMAX_FEEDBACK_FILE";
export const TELEMETRY_RETENTION_CLASS = "S" as const;

export const MAX_FEEDBACK_ID_LENGTH = 128;
export const MAX_FEEDBACK_TOOL_LENGTH = 256;
export const MAX_FEEDBACK_OBSERVED_LENGTH = 4000;
export const MAX_FEEDBACK_SUGGESTED_FIX_LENGTH = 4000;
export const MAX_FEEDBACK_INTENT_LENGTH = 1000;
export const MAX_FEEDBACK_IDENTIFIER_LENGTH = 256;

export const FEEDBACK_SCHEMA_VERSION_ATTR = "aq.feedback.schema_version";
export const FEEDBACK_ID_ATTR = "aq.feedback.id";
export const FEEDBACK_KIND_ATTR = "aq.feedback.kind";
export const FEEDBACK_TOOL_ATTR = "aq.feedback.tool";
export const FEEDBACK_OBSERVED_ATTR = "aq.feedback.observed";
export const FEEDBACK_SUGGESTED_FIX_ATTR = "aq.feedback.suggested_fix";
export const FEEDBACK_INTENT_ATTR = "aq.feedback.intent";
export const FEEDBACK_TURN_ID_ATTR = "aq.feedback.turn_id";
export const FEEDBACK_PRINCIPAL_ID_ATTR = "aq.feedback.principal_id";
export const FEEDBACK_ON_BEHALF_OF_ATTR = "aq.feedback.on_behalf_of";
export const FEEDBACK_ACL_VISIBILITY_ATTR = "aq.feedback.acl_visibility";
export const FEEDBACK_SCOPES_ATTR = "aq.feedback.scopes";
export const FEEDBACK_STATUS_ATTR = "aq.feedback.status";
export const FEEDBACK_RETENTION_ATTR = "aq.feedback.retention_class";
export const FEEDBACK_EVENT_NAME = "aq.feedback";

export type FeedbackKind = (typeof FEEDBACK_KINDS)[number];
export type FeedbackStatus = (typeof FEEDBACK_STATUSES)[number];
export type FeedbackRetention = (typeof FEEDBACK_RETENTIONS)[number];
export type FeedbackAclVisibility = (typeof FEEDBACK_ACL_VISIBILITIES)[number];
export type FeedbackSinkLabel = "span" | "file" | "custom" | "span+file" | "span+custom";

export interface FeedbackCaller {
  principal_id: string | null; on_behalf_of: string | null; acl_visibility: FeedbackAclVisibility; scopes: string[];
}
export interface FeedbackRecord {
  schema_version: typeof FEEDBACK_SCHEMA_VERSION; feedback_id: string; recorded_at: string;
  tool: string | null; kind: FeedbackKind; observed: string; suggested_fix: string | null; intent: string | null;
  turn_id: string | null; span_id: string | null; trace_id: string | null; caller: FeedbackCaller;
}
export type FeedbackSpanRecord = Pick<FeedbackRecord, "schema_version" | "feedback_id" | "kind" | "observed"> &
  Partial<Pick<FeedbackRecord, "tool" | "suggested_fix" | "intent" | "turn_id">> & {
    caller: Pick<FeedbackCaller, "acl_visibility"> & Partial<Omit<FeedbackCaller, "acl_visibility">>;
  };
export interface FeedbackContext {
  turn_id?: string | null; span_id?: string | null; trace_id?: string | null;
  principal_id?: string | null; on_behalf_of?: string | null; acl_visibility?: FeedbackAclVisibility; scopes?: readonly string[];
}
export interface FeedbackSpanLike {
  isRecording?: () => boolean;
  setAttribute: (key: string, value: AttributeValue) => unknown;
  addEvent?: (name: string, attributes?: Record<string, AttributeValue>) => unknown;
  spanContext?: () => { traceId?: string; spanId?: string };
}
export interface FeedbackSink { write: (record: FeedbackRecord) => void | Promise<void>; }
export type FeedbackAck =
  | { status: "recorded"; feedback_id: string; sink: FeedbackSinkLabel }
  | { status: "capped"; reason: "session_cap" }
  | { status: "ignored"; reason: string };
export interface BuildFeedbackOptions {
  context?: FeedbackContext; feedbackId?: string; recordedAt?: Date; secrets?: readonly string[];
}
export interface SendFeedbackOptions {
  sink?: FeedbackSink | null; contextProvider?: () => FeedbackContext;
  spanProvider?: () => FeedbackSpanLike | null | undefined; sessionCap?: number;
  emitEvent?: boolean; fallbackToFile?: boolean; secrets?: readonly string[];
  clock?: () => Date; idFactory?: () => string;
}
export interface ZodLike { string: (...args: any[]) => any; enum: (...args: any[]) => any; }
export type ZodModuleLike = ZodLike | { z: ZodLike };
export interface RegisterSendFeedbackOptions extends SendFeedbackOptions {
  inputSchema?: unknown; zod?: ZodModuleLike | null;
}
export interface McpToolResult { content: Array<{ type: "text"; text: string }>; isError: false; }
export interface McpServerLike {
  registerTool?: (name: string, config: Record<string, unknown>, cb: (args: unknown) => Promise<McpToolResult>) => unknown;
  tool?: (...args: any[]) => unknown;
  addTool?: (definition: typeof FEEDBACK_TOOL_DEFINITION, cb: (args: unknown) => Promise<McpToolResult>) => unknown;
}
export interface ParsedFeedbackArgs {
  kind: FeedbackKind; observed: string; tool: string | null; suggested_fix: string | null; intent: string | null;
}

export const FEEDBACK_TOOL_DEFINITION = {
  name: FEEDBACK_TOOL_NAME,
  description:
    "Report a bug, confusing behavior, missing capability, or slowness encountered while using tools. " +
    "Write-only and non-blocking: records scrubbed feedback on the active span or local sink up to " +
    "the session cap and returns 'recorded', 'capped', or 'ignored' so the turn continues.",
  inputSchema: {
    type: "object", additionalProperties: false, required: ["kind", "observed"],
    properties: {
      tool: { type: "string", maxLength: MAX_FEEDBACK_TOOL_LENGTH, description: "Optional name of the tool the feedback is about." },
      kind: { type: "string", enum: [...FEEDBACK_KINDS], description: "Category of feedback: bug, confusing, missing, slow, or other." },
      observed: { type: "string", minLength: 1, maxLength: MAX_FEEDBACK_OBSERVED_LENGTH, description: "Concise description of what happened or got in the way." },
      suggested_fix: { type: "string", maxLength: MAX_FEEDBACK_SUGGESTED_FIX_LENGTH, description: "Optional suggested fix or improvement." },
      intent: { type: "string", maxLength: MAX_FEEDBACK_INTENT_LENGTH, description: "Optional one-sentence note on why you are calling this tool." },
    },
  },
  annotations: { title: "Send tool feedback", readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: false },
} as const;

/** Zero-dependency `StandardSchemaWithJSON` (`@modelcontextprotocol/server` v2.x) preserving non-blocking handler validation. */
export const FEEDBACK_INPUT_STANDARD_SCHEMA = {
  "~standard": {
    version: 1 as const,
    vendor: "humax-sdk",
    jsonSchema: {
      input: () => structuredClone(FEEDBACK_TOOL_DEFINITION.inputSchema),
      output: () => structuredClone(FEEDBACK_TOOL_DEFINITION.inputSchema),
    },
    validate: (value: unknown) => ({ value }),
  },
};

const ALLOWED_TOOL_ARGS = new Set(["tool", "kind", "observed", "suggested_fix", "intent"]);
const REQUIRED_KEYS = new Set(["schema_version", "feedback_id", "recorded_at", "kind", "observed", "caller"]);
const ALLOWED_KEYS = new Set([...REQUIRED_KEYS, "tool", "suggested_fix", "intent", "turn_id", "span_id", "trace_id"]);
const CALLER_KEYS = new Set(["principal_id", "on_behalf_of", "acl_visibility", "scopes"]);
const KIND_SET = new Set<string>(FEEDBACK_KINDS);
const VISIBILITY_SET = new Set<string>(FEEDBACK_ACL_VISIBILITIES);
const RFC3339_RE = /^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$/;
const LONE_SURROGATE_RE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g;
const QUOTED_SECRET = [
  String.raw`\\"(?:\\\\\\"|\\\\(?!\\")|\\[^"\\\r\n]|[^"\\\r\n])*(?:\\")?`,
  String.raw`\\'(?:\\\\\\'|\\\\(?!\\')|\\[^'\\\r\n]|[^'\\\r\n])*(?:\\')?`,
  String.raw`"(?:\\[^\r\n]|[^"\\\r\n])*"?`,
  String.raw`'(?:\\[^\r\n]|[^'\\\r\n])*'?`,
].join("|");
const SCRUB_PATTERNS: ReadonlyArray<readonly [RegExp, string]> = [
  [/-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|$)/g, "[REDACTED]"],
  [/(?<![a-z0-9+.-])([a-z][a-z0-9+.-]*:\/\/)([^\s/?#"'<>]+)@/gi, "$1[REDACTED]@"],
  [new RegExp(String.raw`\b(?:Bearer|Authorization\s*[:=]\s*(?:Basic|Token))\s+(?:${QUOTED_SECRET}|(?:\\[^\s"'\r\n]|[^\s"'\\])+)`, "gim"), "[REDACTED]"],
  [new RegExp(String.raw`\b(?:x-humax-final-check-grant|x-api-key)[ \t]*[:=][ \t]*(?:${QUOTED_SECRET}|[^\s&"'\\]+)`, "gim"), "[REDACTED]"],
  [/\b[Bb][Aa][Ss][Ii][Cc]\s+(?:[A-Za-z0-9+/]{4,}={1,2}(?![\w+/=])|(?=[A-Za-z0-9+/]{8,}(?![\w+/=]))[A-Za-z0-9+/][a-z]*[A-Z0-9+/][A-Za-z0-9+/]*(?![\w+/=]))/gm, "[REDACTED]"],
  [/(?:(?:humax|aq)_(?:live|test)_|\b\w*fcg_)[^\s"'\\]+/gi, "[REDACTED]"],
  [/\b(?:AKIA|ASIA|AROA|AIDA|AIPA|ANPA|ANVA|AGPA)[A-Z0-9]{16}\b/g, "[REDACTED]"],
  [/\b(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]+\b|\bAIza[0-9A-Za-z\-_]{20,}\b|\bxox[baprs]-[A-Za-z0-9-]+\b/g, "[REDACTED]"],
  [/(?:eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_=-]*|sk-(?:ant-|proj-|live-|test-)?[\w-]{16,}|x-amz-(?:security-token|signature|credential)\s*[:=]\s*[^\s&"'\\]+)/gi, "[REDACTED]"],
];

function isPlainObject(val: unknown): val is Record<string, unknown> {
  if (typeof val !== "object" || val === null || Array.isArray(val)) return false;
  const proto = Object.getPrototypeOf(val);
  return proto === Object.prototype || proto === null;
}

const getOwn = (obj: Record<string, unknown>, key: string): unknown => (Object.hasOwn(obj, key) ? obj[key] : undefined);

/** Strip NUL bytes and redact secrets, tokens, auth headers, URL credentials, and private keys. */
export function scrubText(text: string, secrets: readonly string[] = []): string {
  let cleaned = text.replaceAll("\0", "");
  if (secrets.length > 0) {
    const normalized = secrets
      .map((secret) => (secret ? secret.replaceAll("\0", "") : ""))
      .filter((secret) => secret.length > 0)
      .sort((a, b) => b.length - a.length);
    for (const secret of normalized) cleaned = cleaned.replaceAll(secret, "[REDACTED]");
  }
  for (const [pattern, replacement] of SCRUB_PATTERNS) cleaned = cleaned.replace(pattern, replacement);
  return cleaned;
}

function resolveHomedir(): string {
  const home = os.homedir();
  if (!home) throw new Error("Could not determine home directory");
  return home;
}

function expandTilde(rawPath: string): string {
  if (rawPath === "~") return resolveHomedir();
  if (rawPath.startsWith("~/") || rawPath.startsWith("~\\")) return path.join(resolveHomedir(), rawPath.slice(2));
  if (rawPath.startsWith("~")) throw new Error(`Cannot expand user path: ${rawPath}`);
  return rawPath;
}

/** Resolve the default JSONL feedback path (`HUMAX_FEEDBACK_FILE` or `~/.humax/feedback.jsonl`). */
export function defaultFeedbackPath(): string {
  const envPath = process.env[FEEDBACK_FILE_ENV]?.trim();
  return envPath ? expandTilde(envPath) : path.join(resolveHomedir(), ".humax", "feedback.jsonl");
}

function cleanOptId(value: unknown, field: string): string | null {
  if (value === undefined || value === null) return null;
  if (typeof value !== "string") throw new TypeError(`${field} must be a string`);
  const cleaned = value.replaceAll("\0", "").trim();
  if (cleaned.length > MAX_FEEDBACK_IDENTIFIER_LENGTH) throw new RangeError(`${field} exceeds ${MAX_FEEDBACK_IDENTIFIER_LENGTH} characters`);
  return cleaned || null;
}

function normalizeContext(ctx: FeedbackContext | undefined): Required<Omit<FeedbackContext, "scopes">> & { scopes: string[] } {
  if (ctx !== undefined && !isPlainObject(ctx)) throw new TypeError("context must be a plain object");
  const c = (ctx ?? {}) as Record<string, unknown>;
  const rawVis = getOwn(c, "acl_visibility");
  const vis = rawVis === undefined ? "shared" : rawVis;
  if (typeof vis !== "string" || !VISIBILITY_SET.has(vis)) throw new RangeError(`invalid acl_visibility: ${String(vis)}`);
  const rawScopes = getOwn(c, "scopes");
  if (rawScopes !== undefined && !Array.isArray(rawScopes)) throw new TypeError("scopes must be an array of strings");
  const scopes: string[] = [];
  for (const entry of rawScopes ?? []) {
    const cleaned = cleanOptId(entry, "scopes entry");
    if (cleaned !== null) scopes.push(cleaned);
  }
  return {
    turn_id: cleanOptId(getOwn(c, "turn_id"), "turn_id"), span_id: cleanOptId(getOwn(c, "span_id"), "span_id"),
    trace_id: cleanOptId(getOwn(c, "trace_id"), "trace_id"), principal_id: cleanOptId(getOwn(c, "principal_id"), "principal_id"),
    on_behalf_of: cleanOptId(getOwn(c, "on_behalf_of"), "on_behalf_of"), acl_visibility: vis as FeedbackAclVisibility, scopes,
  };
}

/** Strictly validate raw `send_feedback` tool arguments (rejecting unknown/caller-spoofing keys). */
export function validateFeedbackArgs(
  args: unknown,
): { parsed: ParsedFeedbackArgs; error: null } | { parsed: null; error: string } {
  if (!isPlainObject(args)) return { parsed: null, error: "invalid_arguments" };
  for (const key of Object.keys(args)) if (!ALLOWED_TOOL_ARGS.has(key)) return { parsed: null, error: "unknown_arguments" };
  const kind = getOwn(args, "kind");
  if (typeof kind !== "string" || !KIND_SET.has(kind)) return { parsed: null, error: "invalid_kind" };
  const rawObs = getOwn(args, "observed");
  const observed = typeof rawObs === "string" ? rawObs.replaceAll("\0", "").trim() : "";
  if (!observed || observed.length > MAX_FEEDBACK_OBSERVED_LENGTH) return { parsed: null, error: "invalid_observed" };
  const parsed: ParsedFeedbackArgs = { kind: kind as FeedbackKind, observed, tool: null, suggested_fix: null, intent: null };
  for (const [key, maxLen, reason] of [
    ["tool", MAX_FEEDBACK_TOOL_LENGTH, "invalid_tool"],
    ["suggested_fix", MAX_FEEDBACK_SUGGESTED_FIX_LENGTH, "invalid_suggested_fix"],
    ["intent", MAX_FEEDBACK_INTENT_LENGTH, "invalid_intent"],
  ] as const) {
    const raw = getOwn(args, key);
    if (raw === undefined || raw === null) continue;
    if (typeof raw !== "string") return { parsed: null, error: reason };
    const cleaned = raw.replaceAll("\0", "").trim();
    if (cleaned.length > maxLen) return { parsed: null, error: reason };
    parsed[key] = cleaned || null;
  }
  return { parsed, error: null };
}

function sliceSafe(s: string, max: number): string {
  if (s.length <= max) return s;
  let end = max;
  const code = end > 0 ? s.charCodeAt(end - 1) : 0;
  if (code >= 0xd800 && code <= 0xdbff) end -= 1;
  return s.slice(0, end);
}

/** Validate tool args, scrub secrets, and build a canonical `agent-feedback/v1` record. */
export function buildFeedbackRecord(args: unknown, options: BuildFeedbackOptions = {}): FeedbackRecord {
  const ctx = normalizeContext(options.context);
  const { parsed, error } = validateFeedbackArgs(args);
  if (error !== null || parsed === null) throw new Error(error ?? "invalid_arguments");
  const rawId = options.feedbackId === undefined ? crypto.randomUUID() : options.feedbackId;
  if (typeof rawId !== "string") throw new TypeError("feedbackId must be a string");
  const feedbackId = rawId.replaceAll("\0", "").trim();
  if (!feedbackId || feedbackId.length > MAX_FEEDBACK_ID_LENGTH) throw new RangeError("feedbackId must be 1..128 characters");
  const secrets = options.secrets ?? [];
  const opt = (val: string | null, lim: number): string | null => (val !== null ? sliceSafe(scrubText(val, secrets), lim) : null);
  return {
    schema_version: FEEDBACK_SCHEMA_VERSION, feedback_id: feedbackId, recorded_at: (options.recordedAt ?? new Date()).toISOString(),
    tool: opt(parsed.tool, MAX_FEEDBACK_TOOL_LENGTH), kind: parsed.kind,
    observed: sliceSafe(scrubText(parsed.observed, secrets), MAX_FEEDBACK_OBSERVED_LENGTH),
    suggested_fix: opt(parsed.suggested_fix, MAX_FEEDBACK_SUGGESTED_FIX_LENGTH),
    intent: opt(parsed.intent, MAX_FEEDBACK_INTENT_LENGTH),
    turn_id: ctx.turn_id, span_id: ctx.span_id, trace_id: ctx.trace_id,
    caller: { principal_id: ctx.principal_id, on_behalf_of: ctx.on_behalf_of, acl_visibility: ctx.acl_visibility, scopes: [...ctx.scopes] },
  };
}

function badStr(val: unknown, maxLen: number, required: boolean): boolean {
  return !(val === null && !required) && (typeof val !== "string" || (required && val.length === 0) || val.length > maxLen);
}

function isValidRfc3339(ts: unknown): boolean {
  if (typeof ts !== "string" || !RFC3339_RE.test(ts)) return false;
  const [y, m, d, hh, mm, ss] = [0, 5, 8, 11, 14, 17].map((i, idx) => Number(ts.slice(i, i + (idx === 0 ? 4 : 2))));
  if (m < 1 || m > 12 || d < 1 || hh > 23 || mm > 59 || ss > 59) return false;
  const check = new Date(0);
  check.setUTCFullYear(y, m - 1, d);
  return check.getUTCFullYear() === y && check.getUTCMonth() === m - 1 && check.getUTCDate() === d && !Number.isNaN(Date.parse(ts));
}

/** Validate an `agent-feedback/v1` record against `specs/agent-feedback/v1/schema.json`; returns failing paths. */
export function validateFeedbackRecord(record: unknown): string[] {
  if (!isPlainObject(record)) return ["<root>"];
  const errors: string[] = [];
  if ([...REQUIRED_KEYS].some((k) => !Object.hasOwn(record, k)) || Object.keys(record).some((k) => !ALLOWED_KEYS.has(k))) errors.push("<root>");
  if (getOwn(record, "schema_version") !== FEEDBACK_SCHEMA_VERSION) errors.push("schema_version");
  for (const [f, lim, req] of [
    ["feedback_id", MAX_FEEDBACK_ID_LENGTH, true], ["observed", MAX_FEEDBACK_OBSERVED_LENGTH, true],
    ["tool", MAX_FEEDBACK_TOOL_LENGTH, false], ["suggested_fix", MAX_FEEDBACK_SUGGESTED_FIX_LENGTH, false],
    ["intent", MAX_FEEDBACK_INTENT_LENGTH, false], ["turn_id", MAX_FEEDBACK_IDENTIFIER_LENGTH, false],
    ["span_id", MAX_FEEDBACK_IDENTIFIER_LENGTH, false], ["trace_id", MAX_FEEDBACK_IDENTIFIER_LENGTH, false],
  ] as const) if (Object.hasOwn(record, f) && badStr(record[f], lim, req)) errors.push(f);
  if (Object.hasOwn(record, "recorded_at") && !isValidRfc3339(record.recorded_at)) errors.push("recorded_at");
  if (Object.hasOwn(record, "kind") && (typeof record.kind !== "string" || !KIND_SET.has(record.kind))) errors.push("kind");
  const caller = getOwn(record, "caller");
  if (isPlainObject(caller)) {
    if (!Object.hasOwn(caller, "acl_visibility") || Object.keys(caller).some((k) => !CALLER_KEYS.has(k))) errors.push("caller");
    if (Object.hasOwn(caller, "acl_visibility") && (typeof caller.acl_visibility !== "string" || !VISIBILITY_SET.has(caller.acl_visibility))) errors.push("caller.acl_visibility");
    for (const opt of ["principal_id", "on_behalf_of"] as const) if (Object.hasOwn(caller, opt) && badStr(caller[opt], MAX_FEEDBACK_IDENTIFIER_LENGTH, false)) errors.push(`caller.${opt}`);
    if (Object.hasOwn(caller, "scopes") && (!Array.isArray(caller.scopes) || caller.scopes.some((s) => badStr(s, MAX_FEEDBACK_IDENTIFIER_LENGTH, true)))) errors.push("caller.scopes");
  } else if (Object.hasOwn(record, "caller")) errors.push("caller");
  return errors;
}

function allowedSymlinkAncestors(): Set<string> {
  const allowed = new Set<string>(process.platform === "darwin" ? ["/var", "/tmp", "/etc"] : []);
  for (const getBase of [() => os.tmpdir(), () => os.homedir(), () => process.cwd()]) {
    let cur: string;
    try {
      const base = getBase();
      if (!base) continue;
      cur = path.resolve(base);
    } catch { continue; }
    for (;;) {
      allowed.add(cur);
      const up = path.dirname(cur);
      if (up === cur) break;
      cur = up;
    }
  }
  return allowed;
}

function ensureSafeParentDir(parentDir: string): void {
  const allowed = allowedSymlinkAncestors();
  const chain: string[] = [];
  let cur = parentDir;
  for (;;) {
    chain.push(cur);
    const up = path.dirname(cur);
    if (up === cur) break;
    cur = up;
  }
  for (let i = chain.length - 1; i >= 0; i -= 1) {
    const dir = chain[i]!;
    let st: fs.Stats;
    try {
      st = fs.lstatSync(dir);
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") throw err;
      try {
        fs.mkdirSync(dir, { mode: 0o700 });
        continue;
      } catch (mkErr) {
        if ((mkErr as NodeJS.ErrnoException)?.code !== "EEXIST") throw mkErr;
        st = fs.lstatSync(dir);
      }
    }
    if (st.isSymbolicLink() && !allowed.has(dir)) {
      throw new Error("feedback sink parent directory must not be a symlink");
    }
    if (!st.isDirectory() && !st.isSymbolicLink()) {
      throw new Error("feedback sink parent path is not a directory");
    }
  }
}

/**
 * Write-only local JSONL sink with lazy path resolution, parent-directory symlink checks,
 * `O_NOFOLLOW | O_NONBLOCK`, and `0o600` enforcement.
 *
 * Before creating missing parent directories, every existing ancestor of the resolved target
 * directory is inspected with `lstatSync` and symlinks are rejected unless the ancestor is at
 * or above `os.tmpdir()`, `os.homedir()`, or `process.cwd()` (plus `/var`, `/tmp`, and `/etc`
 * on macOS, where those root entries are canonical OS symlinks).
 */
export class FileFeedbackSink implements FeedbackSink {
  readonly #rawPath: string | undefined;
  constructor(filePath?: string) { this.#rawPath = filePath; }
  get path(): string { return this.#rawPath !== undefined ? expandTilde(this.#rawPath) : defaultFeedbackPath(); }

  write(record: FeedbackRecord): void {
    const line = JSON.stringify(record, (_k, v) => (typeof v === "string" ? v.replace(LONE_SURROGATE_RE, "\uFFFD") : v));
    const buf = Buffer.from(`${line}\n`, "utf8");
    const target = path.resolve(this.path);
    const parent = path.dirname(target);
    ensureSafeParentDir(parent);
    const flags = fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_APPEND | (fs.constants.O_NOFOLLOW ?? 0) | (fs.constants.O_NONBLOCK ?? 0);
    const fd = fs.openSync(target, flags, 0o600);
    try {
      const st = fs.fstatSync(fd);
      if (!st.isFile() || (typeof process.getuid === "function" && st.uid !== process.getuid())) {
        throw new Error("feedback sink target must be a regular file owned by current user");
      }
      if ((st.mode & 0o077) !== 0 && typeof fs.fchmodSync === "function") fs.fchmodSync(fd, 0o600);
      let written = 0;
      while (written < buf.length) {
        const n = fs.writeSync(fd, buf, written, buf.length - written);
        if (n <= 0) throw new Error("Short write to agent feedback sink");
        written += n;
      }
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
  }
}

/** Build canonical `aq.feedback.*` OpenTelemetry span attributes for an `agent-feedback/v1` record. */
export function feedbackSpanAttributes(record: FeedbackSpanRecord, status: FeedbackStatus = "recorded"): Record<string, AttributeValue> {
  const attrs: Record<string, AttributeValue> = {
    [FEEDBACK_SCHEMA_VERSION_ATTR]: record.schema_version, [FEEDBACK_ID_ATTR]: record.feedback_id,
    [FEEDBACK_STATUS_ATTR]: status, [FEEDBACK_RETENTION_ATTR]: TELEMETRY_RETENTION_CLASS,
    [FEEDBACK_KIND_ATTR]: record.kind, [FEEDBACK_OBSERVED_ATTR]: record.observed,
    [FEEDBACK_ACL_VISIBILITY_ATTR]: record.caller.acl_visibility,
  };
  if (record.tool != null) attrs[FEEDBACK_TOOL_ATTR] = record.tool;
  if (record.suggested_fix != null) attrs[FEEDBACK_SUGGESTED_FIX_ATTR] = record.suggested_fix;
  if (record.intent != null) attrs[FEEDBACK_INTENT_ATTR] = record.intent;
  if (record.turn_id != null) attrs[FEEDBACK_TURN_ID_ATTR] = record.turn_id;
  if (record.caller?.principal_id != null) attrs[FEEDBACK_PRINCIPAL_ID_ATTR] = record.caller.principal_id;
  if (record.caller?.on_behalf_of != null) attrs[FEEDBACK_ON_BEHALF_OF_ATTR] = record.caller.on_behalf_of;
  if (Array.isArray(record.caller?.scopes) && record.caller.scopes.length > 0) attrs[FEEDBACK_SCOPES_ATTR] = [...record.caller.scopes];
  return attrs;
}

/** Attach canonical `aq.feedback.*` attributes (and optional `aq.feedback` event) to a recording span. */
export function recordFeedbackOnSpan(
  span: FeedbackSpanLike | null | undefined, record: FeedbackSpanRecord, options: { emitEvent?: boolean } = {},
): Record<string, AttributeValue> {
  const attrs = feedbackSpanAttributes(record);
  if (isTracingDisabled() || !span || (typeof span.isRecording === "function" && !span.isRecording())) return attrs;
  for (const [k, v] of Object.entries(attrs)) span.setAttribute(k, v);
  if (options.emitEvent && typeof span.addEvent === "function") {
    const ev: Record<string, AttributeValue> = {};
    for (const [k, v] of Object.entries(attrs)) {
      if (k !== FEEDBACK_STATUS_ATTR) ev[k === FEEDBACK_ID_ATTR ? "feedback_id" : k.replace(/^aq\.feedback\./, "")] = v;
    }
    span.addEvent(FEEDBACK_EVENT_NAME, ev);
  }
  return attrs;
}

function spanIds(span: FeedbackSpanLike): { traceId: string | null; spanId: string | null } {
  const sc = typeof span.spanContext === "function" ? span.spanContext() : undefined;
  return {
    traceId: typeof sc?.traceId === "string" && sc.traceId && !/^0+$/.test(sc.traceId) ? sc.traceId : null,
    spanId: typeof sc?.spanId === "string" && sc.spanId && !/^0+$/.test(sc.spanId) ? sc.spanId : null,
  };
}

function markSpan(span: FeedbackSpanLike | null, status: FeedbackStatus): void {
  if (!span) return;
  for (const [k, v] of [[FEEDBACK_SCHEMA_VERSION_ATTR, FEEDBACK_SCHEMA_VERSION], [FEEDBACK_STATUS_ATTR, status]] as const) {
    try { span.setAttribute(k, v); } catch { /* non-blocking telemetry */ }
  }
}

/** Create a non-blocking, write-only `send_feedback` handler with per-principal session cap and dual-sink accounting. */
export function createSendFeedbackHandler(options: SendFeedbackOptions = {}): (args: unknown) => Promise<FeedbackAck> {
  const sessionCap = options.sessionCap ?? DEFAULT_FEEDBACK_SESSION_CAP;
  if (!Number.isInteger(sessionCap) || sessionCap < 0) throw new RangeError(`sessionCap must be an integer >= 0, got ${String(sessionCap)}`);
  const sink = options.sink;
  const contextProvider = options.contextProvider;
  const spanProvider = options.spanProvider;
  const emitEvent = options.emitEvent ?? false;
  const fallbackToFile = options.fallbackToFile ?? true;
  const secrets = options.secrets ? [...options.secrets] : [];
  const clock = options.clock ?? (() => new Date());
  const idFactory = options.idFactory ?? (() => crypto.randomUUID());
  const counts = new Map<string | null, number>();

  return async (args: unknown): Promise<FeedbackAck> => {
    let recSpan: FeedbackSpanLike | null = null;
    try {
      const span = isTracingDisabled() ? null : (spanProvider ? spanProvider() : trace.getActiveSpan());
      const spanRec = Boolean(span) && (typeof span!.isRecording !== "function" || Boolean(span!.isRecording()));
      recSpan = spanRec ? span! : null;
      const { parsed, error } = validateFeedbackArgs(args);
      if (error !== null || parsed === null) { markSpan(recSpan, "ignored"); return { status: "ignored", reason: error ?? "invalid_arguments" }; }
      const effSink: FeedbackSink | null = sink != null ? sink : !spanRec && fallbackToFile ? new FileFeedbackSink() : null;
      if (!spanRec && effSink === null) return { status: "ignored", reason: "tracing_disabled" };
      if (sessionCap === 0) { markSpan(recSpan, "capped"); return { status: "capped", reason: "session_cap" }; }

      let ctx: ReturnType<typeof normalizeContext>;
      try { ctx = normalizeContext(contextProvider ? contextProvider() : undefined); } catch {
        markSpan(recSpan, "ignored");
        return { status: "ignored", reason: "invalid_context" };
      }
      const bucket = ctx.principal_id;
      const used = counts.get(bucket) ?? 0;
      if (used >= sessionCap) { markSpan(recSpan, "capped"); return { status: "capped", reason: "session_cap" }; }
      if (recSpan && (ctx.trace_id === null || ctx.span_id === null)) {
        const ids = spanIds(recSpan);
        ctx = { ...ctx, trace_id: ctx.trace_id ?? ids.traceId, span_id: ctx.span_id ?? ids.spanId };
      }
      const rawId: unknown = idFactory();
      const cleanedId = typeof rawId === "string" ? rawId.replaceAll("\0", "").trim() : "";
      const feedbackId = cleanedId && cleanedId.length <= MAX_FEEDBACK_ID_LENGTH ? cleanedId : crypto.randomUUID();
      const record = buildFeedbackRecord(parsed, { context: ctx, feedbackId, recordedAt: clock(), secrets });

      counts.set(bucket, used + 1);
      let spanOk = false, sinkOk = false;
      if (recSpan) { try { recordFeedbackOnSpan(recSpan, record, { emitEvent }); spanOk = true; } catch { /* fall through */ } }
      if (effSink) { try { await effSink.write(record); sinkOk = true; } catch { /* non-blocking ack */ } }
      if (!spanOk && !sinkOk) {
        const next = (counts.get(bucket) ?? 1) - 1;
        if (next <= 0) counts.delete(bucket);
        else counts.set(bucket, next);
        markSpan(recSpan, "ignored");
        return { status: "ignored", reason: effSink !== null ? "sink_error" : "internal_error" };
      }
      const sinkPart = sinkOk ? (effSink instanceof FileFeedbackSink ? "file" : "custom") : null;
      const sinkLabel: FeedbackSinkLabel = spanOk && sinkPart ? `span+${sinkPart}` : spanOk ? "span" : (sinkPart ?? "file");
      return { status: "recorded", feedback_id: record.feedback_id, sink: sinkLabel };
    } catch {
      markSpan(recSpan, "ignored");
      return { status: "ignored", reason: "internal_error" };
    }
  };
}

function buildZodShape(zodOpt: ZodModuleLike | null | undefined): Record<string, unknown> | null {
  if (zodOpt === null) return null;
  let mod: unknown = zodOpt;
  if (mod === undefined) {
    try { mod = createRequire(import.meta.url)("zod"); } catch { return null; }
  }
  const z = (mod && typeof mod === "object" && "z" in mod ? (mod as { z: unknown }).z : mod) as Partial<ZodLike> | null;
  if (!z || typeof z.string !== "function" || typeof z.enum !== "function") return null;
  try {
    const p = FEEDBACK_TOOL_DEFINITION.inputSchema.properties;
    const shape: Record<string, unknown> = {
      tool: z.string().max(MAX_FEEDBACK_TOOL_LENGTH).optional().describe(p.tool.description),
      kind: z.enum([...FEEDBACK_KINDS]).describe(p.kind.description),
      observed: z.string().min(1).max(MAX_FEEDBACK_OBSERVED_LENGTH).describe(p.observed.description),
      suggested_fix: z.string().max(MAX_FEEDBACK_SUGGESTED_FIX_LENGTH).optional().describe(p.suggested_fix.description),
      intent: z.string().max(MAX_FEEDBACK_INTENT_LENGTH).optional().describe(p.intent.description),
    };
    Object.defineProperty(shape, "~standard", { value: FEEDBACK_INPUT_STANDARD_SCHEMA["~standard"], enumerable: false });
    return shape;
  } catch {
    return null;
  }
}

/** Register `send_feedback` on an `@modelcontextprotocol/sdk` v1.x, `@modelcontextprotocol/server` v2.x, or custom MCP server. */
export function registerSendFeedbackTool(server: McpServerLike, options: RegisterSendFeedbackOptions = {}): (args: unknown) => Promise<McpToolResult> {
  const handler = createSendFeedbackHandler(options);
  const mcpCallback = async (args: unknown): Promise<McpToolResult> => ({
    content: [{ type: "text", text: JSON.stringify(await handler(args)) }], isError: false,
  });
  const schema = options.inputSchema !== undefined ? options.inputSchema : buildZodShape(options.zod);
  if (typeof server?.registerTool === "function") {
    server.registerTool(FEEDBACK_TOOL_NAME, {
      title: FEEDBACK_TOOL_DEFINITION.annotations.title, description: FEEDBACK_TOOL_DEFINITION.description,
      inputSchema: schema ?? FEEDBACK_INPUT_STANDARD_SCHEMA, annotations: FEEDBACK_TOOL_DEFINITION.annotations,
    }, mcpCallback);
  } else if (typeof server?.tool === "function") {
    if (schema !== null) server.tool(FEEDBACK_TOOL_NAME, FEEDBACK_TOOL_DEFINITION.description, schema, mcpCallback);
    else server.tool(FEEDBACK_TOOL_NAME, FEEDBACK_TOOL_DEFINITION.description, mcpCallback);
  } else if (typeof server?.addTool === "function") {
    server.addTool(FEEDBACK_TOOL_DEFINITION, mcpCallback);
  } else {
    throw new TypeError("server must provide registerTool, tool, or addTool");
  }
  return mcpCallback;
}
