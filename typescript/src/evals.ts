/**
 * Run a task over a dataset from AQ, score it with AQ scorers and upload the experiment.
 *
 * `Eval` runs your function on your machine, one call per dataset row (and
 * attempt). It sends the outputs to AQ. AQ scores them with the scorers you
 * saved in the app, the same code the app uses, so the numbers sit next to
 * experiments started in the app and compare with them. The experiment is
 * stored with source "sdk". AQ did not run the task, so its cost shows as
 * unknown.
 */
import { isSpanContextValid, trace, type Attributes, type Context, type Span } from "@opentelemetry/api";
import type { ReadableSpan, SpanProcessor } from "@opentelemetry/sdk-trace-base";

import { Client, pick } from "./client.js";
import { isTracingDisabled, resolveFinalCheckGrant } from "./config.js";
import { AQError, HumaxError, RegressionError } from "./errors.js";
import { checkFingerprint, checkPrompt, checkVersion, FINGERPRINT_PARTS, FINGERPRINT_VERSION, SHA256_HEX, sha256Text,
         SPAN_PREFIX, type Fingerprint, type FingerprintPart, type UploadFingerprint } from "./fingerprints.js";
import * as report from "./report.js";
import { safeString, span } from "./tracing.js";
import type { Comparison, ConnectedAgent, Dataset, Experiment, ReportedScore, Row, RowScope,
              UploadResult } from "./types.js";
import { SDK_VERSION } from "./version.js";

export interface RowFingerprintObservation {
  readonly rootSpanId: string;
  childSpans: number;
  sawAnyFp: boolean;
  hasV1: boolean;
  hasNonV1: boolean;
  readonly parts: Record<FingerprintPart, Set<string>>;
  readonly unreadable: Set<FingerprintPart>;
}

function makeObservation(rootSpanId: string): RowFingerprintObservation {
  return {
    rootSpanId,
    childSpans: 0,
    sawAnyFp: false,
    hasV1: false,
    hasNonV1: false,
    parts: { prompt: new Set(), output_schema: new Set(), model: new Set() },
    unreadable: new Set(),
  };
}

function recordAttributes(obs: RowFingerprintObservation, attrs: Attributes | undefined): void {
  obs.childSpans += 1;
  if (!attrs) return;
  const keys = Object.keys(attrs).filter((k) => k.startsWith(SPAN_PREFIX));
  if (!keys.length) return;
  obs.sawAnyFp = true;
  const version = attrs[`${SPAN_PREFIX}version`];
  const isV1 = version === FINGERPRINT_VERSION || version === String(FINGERPRINT_VERSION);
  if (isV1) {
    obs.hasV1 = true;
  } else {
    // Do not let an unversioned or non-v1 span borrow version 1 from another span.
    obs.hasNonV1 = true;
    return;
  }
  for (const part of FINGERPRINT_PARTS) {
    const key = `${SPAN_PREFIX}${part}`;
    if (!(key in attrs)) continue;
    const val = attrs[key];
    if (typeof val === "string" && SHA256_HEX.test(val)) obs.parts[part].add(val);
    else obs.unreadable.add(part);
  }
}

export class EvalFingerprintObserver implements SpanProcessor {
  private readonly byRoot = new Map<string, RowFingerprintObservation>();
  private readonly byTrace = new Map<string, Set<string>>();
  private readonly spanToRoot = new Map<string, string>();
  private readonly attached = new WeakSet<object>();

  ensureAttached(): boolean {
    if (isTracingDisabled()) return false;
    try {
      const global = trace.getTracerProvider() as unknown as { getDelegate?: () => unknown };
      const delegate = (typeof global.getDelegate === "function" ? global.getDelegate() : global) as {
        addSpanProcessor?: (p: SpanProcessor) => void;
        _activeSpanProcessor?: {
          addSpanProcessor?: (p: SpanProcessor) => void;
          _spanProcessors?: SpanProcessor[];
        };
      } | null;
      if (!delegate || typeof delegate !== "object") return false;
      if (this.attached.has(delegate)) return true;
      if (typeof delegate.addSpanProcessor === "function") {
        delegate.addSpanProcessor(this);
        this.attached.add(delegate);
        return true;
      }
      const activeProcessor = delegate._activeSpanProcessor;
      if (activeProcessor && typeof activeProcessor.addSpanProcessor === "function") {
        activeProcessor.addSpanProcessor(this);
        this.attached.add(delegate);
        return true;
      }
      const list = activeProcessor?._spanProcessors;
      if (Array.isArray(list)) {
        if (!list.includes(this)) list.push(this);
        this.attached.add(delegate);
        return true;
      }
      return false;
    } catch {
      return false;
    }
  }

  track(traceId: string, rootSpanId: string): RowFingerprintObservation {
    const obs = makeObservation(rootSpanId);
    this.byRoot.set(rootSpanId, obs);
    let roots = this.byTrace.get(traceId);
    if (!roots) {
      roots = new Set();
      this.byTrace.set(traceId, roots);
    }
    roots.add(rootSpanId);
    return obs;
  }

  untrack(traceId: string, rootSpanId: string): void {
    this.byRoot.delete(rootSpanId);
    const roots = this.byTrace.get(traceId);
    if (roots) {
      roots.delete(rootSpanId);
      if (!roots.size) this.byTrace.delete(traceId);
    }
    for (const [spanId, owner] of this.spanToRoot) {
      if (owner === rootSpanId) this.spanToRoot.delete(spanId);
    }
  }

  onStart(started: Span, parentContext: Context): void {
    if (!this.byRoot.size) return;
    try {
      const ctx = started.spanContext();
      if (!this.byTrace.has(ctx.traceId) || this.byRoot.has(ctx.spanId)) return;
      const parentSpanId = trace.getSpanContext(parentContext)?.spanId;
      if (!parentSpanId) return;
      const owner = this.byRoot.has(parentSpanId) ? parentSpanId : this.spanToRoot.get(parentSpanId);
      if (owner) this.spanToRoot.set(ctx.spanId, owner);
    } catch {
      // Never interfere with user tracing.
    }
  }

  onEnd(ended: ReadableSpan): void {
    if (!this.byRoot.size) return;
    try {
      const ctx = ended.spanContext();
      if (this.byRoot.has(ctx.spanId)) return;
      let owner = this.spanToRoot.get(ctx.spanId);
      if (!owner) {
        const parentSpanId = ended.parentSpanContext?.spanId
          ?? (ended as unknown as { parentSpanId?: string }).parentSpanId;
        if (parentSpanId) {
          if (this.byRoot.has(parentSpanId)) owner = parentSpanId;
        } else {
          const roots = this.byTrace.get(ctx.traceId);
          if (roots && roots.size === 1) owner = roots.values().next().value;
        }
      }
      if (!owner) return;
      const obs = this.byRoot.get(owner);
      if (obs) recordAttributes(obs, ended.attributes);
    } catch {
      // Never interfere with user tracing.
    }
  }

  async shutdown(): Promise<void> {}
  async forceFlush(): Promise<void> {}
}

const fpObserver = new EvalFingerprintObserver();

export function fingerprintSpanWarning(expected: Fingerprint, observations: RowFingerprintObservation[]): string | null {
  const traced = observations.filter((o) => o.childSpans > 0);
  if (!traced.length) return null;
  const expectedParts = FINGERPRINT_PARTS.filter((p) => expected[p] !== undefined);
  if (!expectedParts.length) return null;
  if (traced.every((o) => !o.sawAnyFp)) {
    return "Warning: spans from the task did not carry the fingerprint uploaded by Eval. " +
      "Pass humax.fingerprintAttributes(fp) to your production spans so Humax OS can compare this test with live requests.";
  }
  if (traced.some((o) => o.sawAnyFp && (!o.hasV1 || o.hasNonV1))) {
    return "Warning: spans from the task carried a fingerprint without version 1. " +
      "Make the span attributes with humax.fingerprintAttributes(fp).";
  }
  const differing: FingerprintPart[] = [];
  const missing: FingerprintPart[] = [];
  for (const part of expectedParts) {
    const hash = expected[part]!;
    const hasDiff = traced.some((o) => o.unreadable.has(part) || [...o.parts[part]].some((v) => v !== hash));
    const hasMissing = traced.some((o) => !o.parts[part].has(hash));
    if (hasDiff) differing.push(part);
    else if (hasMissing) missing.push(part);
  }
  if (differing.length) {
    return `Warning: spans from the task carried a different fingerprint (${differing.join(", ")}) ` +
      "than the fingerprint uploaded by Eval. Make sure production code and Eval use the same fingerprint.";
  }
  if (missing.length) {
    return `Warning: spans from the task did not carry all parts of the fingerprint uploaded by Eval ` +
      `(missing ${missing.join(", ")}). Make sure production code and Eval use the same fingerprint.`;
  }
  return null;
}

export const MAX_ERROR_CHARS = 300;
export const MAX_REASON_CHARS = 2000;
export const MAX_METADATA_CHARS = 16_384;
export const MAX_STOP_REASON_CHARS = 64;
export const ROW_SCOPES = ["all", "development", "held_out"] as const;

const REPORTED_KIND = "reported";

const MODEL_ID = /^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$/;
const PROMPT_HASH = /^[0-9a-f]{64}$/;
const MAX_ROW_COST = 1_000_000;
const DECIMAL_RE = /^([+-])?(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$/;
const USAGE_KEYS: ReadonlyArray<readonly [key: "tokens_in" | "tokens_out", names: readonly string[]]> = [
  ["tokens_in", ["tokensIn", "tokens_in", "inputTokens", "input_tokens", "promptTokens", "prompt_tokens"]],
  ["tokens_out", ["tokensOut", "tokens_out", "outputTokens", "output_tokens", "completionTokens", "completion_tokens"]],
];

/** Token usage reported on `TaskOutput`. Accepts camelCase and snake_case provider conventions. */
export interface TaskUsage {
  tokensIn?: number | null;
  tokensOut?: number | null;
  tokens_in?: number | null;
  tokens_out?: number | null;
  inputTokens?: number | null;
  outputTokens?: number | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  promptTokens?: number | null;
  completionTokens?: number | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  [key: string]: unknown;
}

export interface TaskOutputOptions {
  model?: string | null;
  usage?: TaskUsage | null;
  costUsd?: string | number | null;
  cost_usd?: string | number | null;
  promptSha256?: string | null;
  prompt_sha256?: string | null;
  metadata?: Record<string, unknown> | null;
  stopReason?: string | null;
  stop_reason?: string | null;
}

/**
 * Structured return value for an `Eval` task carrying model, token usage, cost, stop reason,
 * prompt hash, or answer diagnostics alongside the scored `output`.
 *
 * Returning a plain value (including a plain object) sends only `output`, never usage or metadata.
 */
export class TaskOutput<T = unknown> {
  readonly output: T;
  readonly model?: string | null;
  readonly usage?: TaskUsage | null;
  readonly costUsd?: string | number | null;
  readonly promptSha256?: string | null;
  readonly metadata?: Record<string, unknown> | null;
  readonly stopReason?: string | null;

  constructor(output: T, options: TaskOutputOptions = {}) {
    this.output = output;
    this.model = options.model;
    this.usage = options.usage;
    this.costUsd = options.costUsd !== undefined ? options.costUsd : options.cost_usd;
    this.promptSha256 = options.promptSha256 !== undefined ? options.promptSha256 : options.prompt_sha256;
    this.metadata = options.metadata;
    this.stopReason = options.stopReason !== undefined ? options.stopReason : options.stop_reason;
  }
}

/** Something with a `write`, such as `process.stdout`. */
export interface Output {
  write(text: string): unknown;
}

export type Task = (input: any) => unknown;

export interface NotApplicableOptions {
  costUsd?: string | number | null;
  cost_usd?: string | number | null;
  model?: string | null;
  usage?: TaskUsage | null;
}

/**
 * Thrown by a local scorer function when its check does not apply to a row.
 *
 * Humax OS stores the row as not applicable (no score, no verdict, no error),
 * leaving it out of the check's mean, pass rate, and comparison. Returning
 * `{ notApplicable: true, reason: "..." }` (or `{ not_applicable: true }`) does the same.
 */
export class NotApplicable extends Error {
  readonly costUsd?: string | number | null;
  readonly model?: string | null;
  readonly usage?: TaskUsage | null;

  constructor(reason = "", options: NotApplicableOptions = {}) {
    super(reason);
    this.name = "NotApplicable";
    this.costUsd = options.costUsd !== undefined ? options.costUsd : options.cost_usd;
    this.model = options.model;
    this.usage = options.usage;
  }
}

/** Arguments passed to a local scorer function for one dataset row. */
export interface LocalScorerContext {
  input: any;
  output: any;
  expected: any;
  metadata: Record<string, unknown>;
}

/** Structured object return value accepted from a local scorer function. */
export interface LocalScorerObject {
  score?: number | boolean | null;
  passed?: boolean | null;
  reason?: string | null;
  notApplicable?: boolean | null;
  not_applicable?: boolean | null;
  costUsd?: string | number | null;
  cost_usd?: string | number | null;
  model?: string | null;
  usage?: TaskUsage | null;
  [key: string]: unknown;
}

export type LocalScorerReturn = number | boolean | LocalScorerObject;

/**
 * A local scorer function running on your machine next to the task.
 * Receives `{ input, output, expected, metadata }` and returns a number in `[0, 1]`,
 * a boolean, or a structured `LocalScorerObject` (sync or async).
 */
export type LocalScorerFn = ((ctx: LocalScorerContext) => LocalScorerReturn | Promise<LocalScorerReturn>) & {
  humaxVersion?: string;
  humax_version?: string;
};

export class EvalResult {
  constructor(
    readonly experiment: Experiment,
    readonly compare: Comparison | null = null,
    readonly compareError: string | null = null,
    readonly link: string | null = null,
    readonly exitCode: number = report.OK,
    readonly reason: string | null = null,
    readonly errors: string[] = [],
    readonly purpose: string | null = null,
    readonly passRateHidden: boolean = false,
  ) {}

  get verdict(): string | null {
    return this.compare === null ? null : this.compare.verdict;
  }

  get regression(): boolean {
    return this.verdict === "regression";
  }
}

function validModel(value: unknown): value is string {
  return typeof value === "string" && MODEL_ID.test(value);
}

function costText(value: unknown): string | null {
  let raw: string;
  if (typeof value === "number") {
    if (!Number.isFinite(value) || value < 0 || value > MAX_ROW_COST) return null;
    raw = value === 0 ? "0" : String(value);
  } else if (typeof value === "string") {
    raw = value.trim();
  } else {
    return null;
  }
  const m = DECIMAL_RE.exec(raw);
  if (!m) return null;
  const sign = m[1];
  const intPart = m[2] ?? "";
  const fracPart = m[3] ?? m[4] ?? "";
  const exp = m[5] ? Number.parseInt(m[5], 10) : 0;
  if (!Number.isSafeInteger(exp)) return null;
  const digits = `${intPart}${fracPart}`;
  if (/^0+$/.test(digits)) return "0";
  if (sign === "-") return null;
  const point = intPart.length + exp;
  const firstNonZero = digits.search(/[1-9]/);
  const sigDigits = digits.slice(firstNonZero);
  const sigPoint = point - firstNonZero;
  if (sigPoint > 7 || sigPoint < -100) return null;
  if (sigPoint === 7 && !/^10*$/.test(sigDigits)) return null;
  let expanded: string;
  if (point <= 0) expanded = `0.${"0".repeat(-point)}${digits}`;
  else if (point >= digits.length) expanded = `${digits}${"0".repeat(point - digits.length)}`;
  else expanded = `${digits.slice(0, point)}.${digits.slice(point)}`;
  return expanded.replace(/^0+(?=\d)/, "");
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function sanitizeMetadataValue(value: unknown, seen: Set<unknown>): unknown {
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new RangeError("Non-finite number in metadata");
    return value;
  }
  if (typeof value === "bigint" || typeof value === "symbol" || typeof value === "function") {
    return String(value);
  }
  if (typeof value !== "object") return String(value);
  if (seen.has(value)) throw new TypeError("Circular reference in metadata");
  seen.add(value);
  try {
    if (Array.isArray(value)) {
      return value.map((item) => (item === undefined ? null : sanitizeMetadataValue(item, seen)));
    }
    if (isPlainObject(value)) {
      const out: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(value)) {
        if (v !== undefined) out[k] = sanitizeMetadataValue(v, seen);
      }
      return out;
    }
    return String(value);
  } finally {
    seen.delete(value);
  }
}

function isJudgeLabelsRun(started?: Experiment | null, exp?: Experiment | null): boolean {
  return report.isPassRateHidden(started) || report.isPassRateHidden(exp);
}

function scopeRows(rows: Row[], scope: RowScope): Row[] {
  if (scope === "all") return rows;
  return rows.filter((row) => row.split === scope && row.expected_status !== "rejected");
}

const NON_JSON = Symbol("non_json");

function toPlainJson(value: unknown, seen = new Set<unknown>()): unknown {
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number") return Number.isFinite(value) ? value : NON_JSON;
  if (typeof value !== "object" || seen.has(value)) return NON_JSON;
  seen.add(value);
  try {
    if (Array.isArray(value)) {
      const items: unknown[] = [];
      for (const item of value) {
        if (item === undefined) {
          items.push(null);
        } else {
          const converted = toPlainJson(item, seen);
          if (converted === NON_JSON) return NON_JSON;
          items.push(converted);
        }
      }
      return items;
    }
    const proto = Object.getPrototypeOf(value);
    if (proto !== Object.prototype && proto !== null) return NON_JSON;
    const out: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value)) {
      if (item === undefined) continue;
      const converted = toPlainJson(item, seen);
      if (converted === NON_JSON) return NON_JSON;
      Object.defineProperty(out, key, { value: converted, enumerable: true, writable: true, configurable: true });
    }
    return out;
  } finally {
    seen.delete(value);
  }
}

/** Outputs travel as JSON. Anything else is sent as its text, such as a class instance with its own toString. */
export function jsonable(value: unknown): unknown {
  if (value === undefined) return null;
  const converted = toPlainJson(value);
  if (converted !== NON_JSON) return converted;
  try {
    return String(value);
  } catch {
    try {
      return Object.prototype.toString.call(value);
    } catch {
      return "[object Object]";
    }
  }
}

function cloneValue<T>(value: T): T {
  if (value === null || typeof value !== "object") return value;
  if (!Array.isArray(value) && !isPlainObject(value)) return value;
  try {
    return structuredClone(value);
  } catch {
    try {
      return (Array.isArray(value) ? [...value] : { ...value }) as T;
    } catch {
      return value;
    }
  }
}

function assertPositiveInt(name: string, value: unknown, fix: string): void {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new HumaxError(`${name} must be a whole number of 1 or more.`, fix);
  }
}

function recordLeftOut(leftOut: Map<string, number>, what: string): void {
  leftOut.set(what, (leftOut.get(what) ?? 0) + 1);
}

function isInstance<T>(value: unknown, ctor: abstract new (...args: any[]) => T): value is T {
  try { return value instanceof ctor; } catch { return false; }
}

function readField(
  getter: () => unknown,
  leftOut: Map<string, number>,
  label: string,
  rethrow = false,
): { ok: true; value: unknown } | { ok: false } {
  try {
    return { ok: true, value: getter() };
  } catch (err) {
    if (rethrow) throw err;
    recordLeftOut(leftOut, label);
    return { ok: false };
  }
}

function errorText(err: unknown): string {
  if (isInstance(err, Error)) {
    let name = "Error";
    let message = "[unstringifiable]";
    try { name = safeString(err.name); } catch { name = "Error"; }
    try { message = safeString(err.message); } catch { message = "[unstringifiable]"; }
    return `${name}: ${message}`.slice(0, MAX_ERROR_CHARS);
  }
  return `Error: ${safeString(err)}`.slice(0, MAX_ERROR_CHARS);
}

function validScore(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function badReturn(value: unknown): ReportedScore {
  const shown = typeof value === "number" ? String(value).slice(0, 60)
    : value === null ? "null"
      : value === undefined ? "undefined"
        : Array.isArray(value) ? "an array" : `a ${typeof value}`;
  return { error: `The scorer returned ${shown}, not a number from 0 to 1, a boolean or an object with a score.` };
}

function reportScore(value: unknown): ReportedScore {
  if (typeof value === "boolean") return { score: value ? 1 : 0, passed: value };
  if (validScore(value)) return { score: value === 0 ? 0 : value };
  if (!isRecord(value)) return badReturn(value);
  const rawFlag = value.notApplicable !== undefined ? value.notApplicable : value.not_applicable;
  if (rawFlag !== undefined && rawFlag !== null && rawFlag !== false) {
    if (rawFlag !== true || value.score != null || value.passed != null || value.error != null) {
      return {
        error: "The scorer returned not_applicable with a score, a verdict or an error. Return " +
          "not_applicable as true alone, with a reason if you want.",
      };
    }
    const out: ReportedScore = { not_applicable: true };
    if (value.reason != null) out.reason = safeString(value.reason).slice(0, MAX_REASON_CHARS);
    return out;
  }
  const { score, passed } = value;
  const out: ReportedScore = typeof score === "boolean"
    ? { score: score ? 1 : 0, passed: score }
    : validScore(score)
      ? { score: score === 0 ? 0 : score }
      : badReturn(value);
  if (out.error !== undefined) return out;
  if (typeof passed === "boolean") out.passed = passed;
  if (value.reason != null) out.reason = safeString(value.reason).slice(0, MAX_REASON_CHARS);
  return out;
}

const REGEX_KEYWORDS = new Set([
  "return", "case", "throw", "in", "of", "instanceof", "typeof", "void", "delete", "new", "else", "do", "yield", "await",
]);

function skipString(src: string, start: number): number {
  const quote = src[start];
  for (let i = start + 1; i < src.length; i += 1) {
    if (src[i] === "\\") i += 1;
    else if (src[i] === quote) return i;
  }
  return src.length - 1;
}

function skipRegex(src: string, start: number): number {
  let inClass = false;
  for (let i = start + 1; i < src.length; i += 1) {
    const ch = src[i];
    if (ch === "\n" || ch === "\r") return -1;
    if (ch === "\\") { i += 1; continue; }
    if (ch === "[") inClass = true;
    else if (ch === "]") inClass = false;
    else if (ch === "/" && !inClass) return i;
  }
  return -1;
}

function scanTemplate(src: string, start: number): { out: string; end: number } {
  const exprs: string[] = [];
  let hasExpr = false;
  let hasEscape = false;
  for (let i = start + 1; i < src.length; i += 1) {
    const ch = src[i];
    if (ch === "\\") { hasEscape = true; i += 1; continue; }
    if (ch === "$" && src[i + 1] === "{") {
      hasExpr = true;
      const sub = sanitizeRange(src, i + 2, true);
      exprs.push(sub.out);
      i = sub.next;
    } else if (ch === "`") {
      if (!hasExpr) {
        return { out: !hasEscape && src.slice(start + 1, i) === "expected" ? '"expected"' : '""', end: i };
      }
      return { out: exprs.map((e) => `(${e})`).join(" "), end: i };
    }
  }
  return { out: hasExpr ? exprs.map((e) => `(${e})`).join(" ") : '""', end: src.length - 1 };
}

function sanitizeRange(src: string, start: number, stopOnCloseBrace: boolean): { out: string; next: number } {
  let out = "";
  let braceDepth = 0;
  let allowRegex = true;
  let afterDot = false;
  let lastWord = "";
  const parenAllowsRegex: boolean[] = [];
  for (let i = start; i < src.length; i += 1) {
    const ch = src[i];
    if (ch === "'" || ch === '"') {
      const end = skipString(src, i);
      out += src.slice(i + 1, end) === "expected" ? '"expected"' : '""';
      i = end; allowRegex = false; afterDot = false; lastWord = "";
    } else if (ch === "`") {
      const tpl = scanTemplate(src, i);
      out += tpl.out;
      i = tpl.end; allowRegex = false; afterDot = false; lastWord = "";
    } else if (ch === "/" && src[i + 1] === "/") {
      while (i < src.length && src[i] !== "\n" && src[i] !== "\r") i += 1;
      i -= 1;
    } else if (ch === "/" && src[i + 1] === "*") {
      const end = src.indexOf("*/", i + 2);
      i = end === -1 ? src.length : end + 1;
      out += " ";
    } else if (ch === "/" && allowRegex) {
      let end = skipRegex(src, i);
      if (end !== -1) {
        while (end + 1 < src.length && /[a-z]/i.test(src[end + 1])) end += 1;
        out += " /_/ ";
        i = end; allowRegex = false; afterDot = false; lastWord = "";
      } else {
        out += ch; allowRegex = true; afterDot = false; lastWord = "";
      }
    } else if (ch === "{") {
      braceDepth += 1; out += ch; allowRegex = true; afterDot = false; lastWord = "";
    } else if (ch === "}") {
      if (stopOnCloseBrace && braceDepth === 0) return { out, next: i };
      braceDepth = Math.max(0, braceDepth - 1); out += ch; allowRegex = true; afterDot = false; lastWord = "";
    } else if (ch === "(") {
      parenAllowsRegex.push(lastWord === "if" || lastWord === "while" || lastWord === "for" || lastWord === "with");
      out += ch; allowRegex = true; afterDot = false; lastWord = "";
    } else if (ch === ")") {
      out += ch; allowRegex = parenAllowsRegex.pop() ?? false; afterDot = false; lastWord = "";
    } else if (ch === "[") {
      out += ch; allowRegex = true; afterDot = false; lastWord = "";
    } else if (ch === "]") {
      out += ch; allowRegex = false; afterDot = false; lastWord = "";
    } else if ((ch === "+" || ch === "-") && src[i + 1] === ch) {
      out += ch + ch; i += 1; allowRegex = false; afterDot = false; lastWord = "";
    } else if (ch === ".") {
      out += ch; allowRegex = false; afterDot = true; lastWord = "";
    } else if (/\s/.test(ch)) {
      out += ch;
    } else if (/[A-Za-z_$]/.test(ch)) {
      let end = i + 1;
      while (end < src.length && /[A-Za-z0-9_$]/.test(src[end])) end += 1;
      const word = src.slice(i, end);
      out += word;
      allowRegex = !afterDot && REGEX_KEYWORDS.has(word);
      lastWord = afterDot ? "" : (word === "await" && lastWord === "for" ? "for" : word);
      afterDot = false;
      i = end - 1;
    } else if (/\d/.test(ch)) {
      let end = i + 1;
      while (end < src.length && /[\d\w_]/.test(src[end])) end += 1;
      out += src.slice(i, end);
      allowRegex = false; afterDot = false; lastWord = "";
      i = end - 1;
    } else {
      out += ch; allowRegex = true; afterDot = false; lastWord = "";
    }
  }
  return { out, next: src.length - 1 };
}

function scanBalanced(src: string, start: number, open: string, close: string): number {
  let depth = 0;
  for (let i = start; i < src.length; i += 1) {
    const ch = src[i];
    if (ch === "'" || ch === '"' || ch === "`") i = skipString(src, i);
    else if (ch === open) depth += 1;
    else if (ch === close && --depth === 0) return i;
  }
  return -1;
}

function splitTopLevel(src: string, sep = ","): string[] {
  const parts: string[] = [];
  let start = 0;
  let depth = 0;
  for (let i = 0; i < src.length; i += 1) {
    const ch = src[i];
    if (ch === "'" || ch === '"' || ch === "`") i = skipString(src, i);
    else if (ch === "(" || ch === "{" || ch === "[") depth += 1;
    else if (ch === ")" || ch === "}" || ch === "]") depth = Math.max(0, depth - 1);
    else if (depth === 0 && ch === sep) {
      parts.push(src.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(src.slice(start));
  return parts;
}

function destructuringHasExpected(pattern: string, body: string): boolean {
  const inner = pattern.slice(1, -1).trim();
  if (!inner) return false;
  for (const rawEntry of splitTopLevel(inner, ",")) {
    const entry = rawEntry.trim();
    if (!entry) continue;
    if (entry.startsWith("...")) {
      const restName = entry.slice(3).trim();
      if (/^[A-Za-z_$][\w$]*$/.test(restName) && bodyReadsExpected(body, restName, false)) return true;
      continue;
    }
    const keyPart = splitTopLevel(splitTopLevel(entry, "=")[0].trim(), ":")[0].trim();
    if (keyPart === "expected" || keyPart === '"expected"') return true;
    if (keyPart.startsWith("[") && keyPart.endsWith("]") && keyPart.slice(1, -1).trim() === '"expected"') return true;
  }
  return false;
}

function bodyReadsExpected(body: string, varName: string, isRest: boolean): boolean {
  const esc = varName.replace(/\$/g, "\\$");
  const target = isRest ? `${esc}\\s*\\[\\s*0\\s*\\]` : esc;
  if (new RegExp(`(?<![\\w$])${target}(?:\\s*\\?\\.|\\s*\\.)\\s*expected(?![\\w$])`).test(body)) return true;
  if (new RegExp(`(?<![\\w$])${target}(?:\\s*\\?\\.)?\\s*\\[\\s*["']expected["']\\s*\\]`).test(body)) return true;
  const assignRe = new RegExp(`=\\s*${target}(?![\\w$])`, "g");
  for (let match = assignRe.exec(body); match !== null; match = assignRe.exec(body)) {
    let end = match.index - 1;
    while (end >= 0 && /\s/.test(body[end])) end -= 1;
    if (end < 0 || body[end] !== "}") continue;
    let depth = 0;
    let start = -1;
    for (let i = end; i >= 0; i -= 1) {
      if (body[i] === "}") depth += 1;
      else if (body[i] === "{" && --depth === 0) { start = i; break; }
    }
    if (start >= 0 && destructuringHasExpected(body.slice(start, end + 1), body.slice(match.index))) return true;
  }
  return false;
}

/** Whether a local scorer function reads `expected` from its `LocalScorerContext` parameter (D-040). */
function scorerTakesExpected(fn: LocalScorerFn): boolean {
  let raw: string;
  try { raw = Function.prototype.toString.call(fn); } catch { return false; }
  if (!raw || /\{\s*\[native code\]\s*\}$/.test(raw)) return false;
  const header = sanitizeRange(raw, 0, false).out.trim().replace(/^async\s+/, "").replace(/^function\s*\*?\s*/, "");
  const openIdx = header.indexOf("(");
  const arrowIdx = header.indexOf("=>");
  let firstParam = "";
  let body = "";
  if (arrowIdx !== -1 && (openIdx === -1 || arrowIdx < openIdx)) {
    firstParam = header.slice(0, arrowIdx).trim();
    body = header.slice(arrowIdx + 2);
  } else if (openIdx !== -1) {
    const closeIdx = scanBalanced(header, openIdx, "(", ")");
    if (closeIdx === -1) return false;
    firstParam = splitTopLevel(header.slice(openIdx + 1, closeIdx), ",")[0].trim();
    body = header.slice(closeIdx + 1);
  } else {
    return false;
  }
  const param = splitTopLevel(firstParam, "=")[0].trim();
  if (!param) return false;
  if (param.startsWith("{") && param.endsWith("}")) return destructuringHasExpected(param, body);
  const idMatch = /^(\.\.\.)?([A-Za-z_$][\w$]*)$/.exec(param);
  return idMatch ? bodyReadsExpected(body, idMatch[2], Boolean(idMatch[1])) : false;
}

export interface Plan {
  dataset: Dataset;
  version: number;
  base: Experiment | null;
  agent: ConnectedAgent | null;
  scorers: { id: string; name: string; kind?: string }[];
  repeats: number;
}

/**
 * Everything a run needs from AQ before it starts: dataset, version, scorers, agent and the base.
 *
 * `agentHint` (the project from `init`) picks the agent only when it matches one. A named `agent` must exist.
 * With `compareTo`, the dataset version, the repeats and, when none are
 * named, the scorers come from the base experiment, so the two can pair.
 */
export async function resolvePlan(client: Client, dataset: string, options: {
  agent?: string | null; compareTo?: string | null; version?: number | null; repeats?: number | null;
  scorers: readonly string[]; agentHint?: string | null; hasLocalScorers?: boolean;
}): Promise<Plan> {
  if (options.version !== undefined && options.version !== null) {
    assertPositiveInt("datasetVersion", options.version, "Pass a dataset version of 1 or more, or leave it out.");
  }
  if (options.repeats !== undefined && options.repeats !== null) {
    assertPositiveInt("repeats", options.repeats, "Pass a positive whole number such as 1 or 3, or leave it out.");
  }
  const ds = await client.dataset(dataset);
  let agentRow: ConnectedAgent | null = options.agent ? await client.agent(options.agent) : null;
  if (agentRow === null && options.agentHint) {
    const hint = options.agentHint;
    agentRow = (await client.agents()).find((a) => a.name === hint || a.service_name === hint) ?? null;
  }
  const base = options.compareTo
    ? await client.findExperiment(options.compareTo, { datasetId: ds.id, agentId: agentRow?.id ?? null })
    : null;
  if (base !== null && agentRow === null && base.agent_id) {
    agentRow = (await client.agents()).find((a) => a.id === base.agent_id) ?? null;
  }
  const version = options.version ?? (base ? base.dataset_version : ds.current_version);
  let chosen: { id: string; name: string; kind?: string }[];
  if (options.scorers.length) {
    chosen = [];
    for (const s of options.scorers) chosen.push(await client.scorer(s));
  } else if (base !== null) {
    chosen = base.scorers.map((s) => ({
      id: s.id,
      name: s.name,
      ...(typeof s.kind === "string" ? { kind: s.kind } : {}),
    }));
  } else if (options.hasLocalScorers) {
    chosen = [];
  } else {
    throw new AQError("No scorer was named.", "Name at least one scorer, or compare to an experiment to reuse its scorers.");
  }
  return { dataset: ds, version, base, agent: agentRow, scorers: chosen,
           repeats: options.repeats ?? (base ? base.repeats : 1) };
}

export interface EvalOptions {
  /** Dataset name or ID in AQ. */
  dataset: string;
  /** Gets the row's input as saved in AQ and returns the output. May be async. */
  task: Task;
  /** Scorer names or IDs. Default with `compareTo`: the scorers of that experiment. */
  scorers?: string[];
  /**
   * Local scorer functions keyed by the name (or ID) of a saved scorer of kind
   * "Reported by your code" in Humax OS. Each function receives `{ input, output, expected, metadata }`
   * and returns a number in `[0, 1]`, a boolean, or a `LocalScorerObject` (sync or async).
   */
  localScorers?: Record<string, LocalScorerFn>;
  /** Name of the new experiment. */
  name?: string;
  /** Name or ID of the connected agent the run belongs to. Default: the agent whose name matches the `init` project. */
  agent?: string;
  /** Default: the version of the `compareTo` experiment, else the current version. */
  datasetVersion?: number;
  /** Which rows to run: `all` (default), `development` (Practice), or `held_out` (Final check). */
  rowScope?: RowScope;
  /** Final check grant token for `held_out` runs. Falls back to `HUMAX_FINAL_CHECK_GRANT` only when `rowScope` is `held_out`. */
  finalCheckGrant?: string | null;
  /** Model ID under test, such as `vertex_ai/gemini-3.8-flash`. */
  model?: string;
  /** An experiment ID, an exact experiment name, or `current`. */
  compareTo?: string;
  /** Default: the repeats of the `compareTo` experiment, else 1. */
  repeats?: number;
  /** How many task calls run at once. Default 4. */
  concurrency?: number;
  /** `regression` makes `run()` throw a RegressionError on a regression. */
  failOn?: "regression" | null;
  /** With `failOn`: rows with task errors that are still fine. Default 0. */
  allowErrors?: number;
  /** Caps what judge scorers may cost, in USD. Without it Humax OS uses its default. */
  budgetUsd?: string | number;
  /** The system prompt your task sends, the same text on every row. */
  systemPrompt?: string;
  /** The fingerprint returned by `humax.fingerprint(...)`. */
  fingerprint?: Fingerprint;
  /** A client, for tests or a second Humax OS instance. Default: one from `init`. */
  client?: Client;
  /** Where the progress lines go. Default: standard output. */
  out?: Output;
  /** Time between status checks while Humax OS scores. Default 3 seconds. */
  pollMs?: number;
  /** How long to wait for the scoring. Default one hour. */
  timeoutMs?: number;
  /** When it aborts while Humax OS scores, the experiment is cancelled in Humax OS. */
  signal?: AbortSignal;
  /** Cancel the experiment in Humax OS on Ctrl-C and SIGTERM while Humax OS scores. Default true when no `signal` is given. */
  stopOnSignals?: boolean;
}

/**
 * Run `task` on every row of `dataset`, score it in AQ and upload the experiment.
 *
 *     const result = await new Eval({ dataset: "weather", task: (row) => agent(row.prompt),
 *                                     scorers: ["States the true value"], compareTo: "current" }).run();
 *
 * A task that throws is stored as an error for that row. It is never a zero.
 */
interface ResolvedLocalScorer {
  id: string;
  name: string;
  decidesBy: string | null;
  fn: LocalScorerFn;
}

export class Eval {
  readonly options: EvalOptions;
  readonly #finalCheckGrant: string | null;
  private readonly validatedFingerprint: Fingerprint | null;
  private readonly localScorers: ReadonlyArray<readonly [name: string, fn: LocalScorerFn]>;

  constructor(options: EvalOptions) {
    const scope = options.rowScope ?? "all";
    if (!ROW_SCOPES.includes(scope)) {
      throw new HumaxError(
        `rowScope ${JSON.stringify(safeString(scope).slice(0, 40))} is not one of ${ROW_SCOPES.join(", ")}.`,
        'Use "held_out" for the Final check rows, "development" for the Practice rows, or leave it out.',
      );
    }
    this.#finalCheckGrant = resolveFinalCheckGrant(options.finalCheckGrant, { allowEnv: false });
    if (options.model !== undefined && !validModel(options.model)) {
      throw new HumaxError(
        `The model ${JSON.stringify(safeString(options.model).slice(0, 80))} is not a model ID.`,
        "Pass the model ID your task calls, such as vertex_ai/gemini-3.8-flash, or leave it out.",
      );
    }
    const failOn = options.failOn ?? null;
    if (failOn !== null && failOn !== "regression") {
      throw new AQError("failOn must be regression or empty.", "Use failOn: \"regression\".");
    }
    if (failOn && !options.compareTo) {
      throw new AQError("failOn needs compareTo.", "Name the experiment to compare with, or use compareTo: \"current\".");
    }
    if (options.systemPrompt !== undefined) {
      checkPrompt(options.systemPrompt);
    }
    this.validatedFingerprint = options.fingerprint !== undefined ? checkFingerprint(options.fingerprint) : null;
    if (this.validatedFingerprint !== null && options.systemPrompt !== undefined
        && this.validatedFingerprint.prompt !== undefined
        && this.validatedFingerprint.prompt !== sha256Text(options.systemPrompt)) {
      throw new AQError("The prompt part of the fingerprint is not the hash of systemPrompt.",
        "Make the fingerprint from the same prompt text you pass as systemPrompt.");
    }
    const localEntries: Array<readonly [string, LocalScorerFn]> = [];
    if (options.localScorers !== undefined) {
      if (!isPlainObject(options.localScorers)) {
        throw new HumaxError(
          "localScorers must be an object mapping scorer names to functions.",
          'Pass { "Scorer name": ({ output }) => ... }, or leave it out.',
        );
      }
      for (const [name, fn] of Object.entries(options.localScorers)) {
        if (!name.trim()) {
          throw new HumaxError(
            "A local scorer name is blank.",
            "Map each saved scorer name to a function that takes the output and returns a score.",
          );
        }
        if (typeof fn !== "function") {
          throw new HumaxError(
            `The local scorer ${name} is not a function.`,
            "Map each scorer name to a function that takes the output and returns a score.",
          );
        }
        localEntries.push([name, fn]);
      }
    }
    if (options.repeats !== undefined) {
      assertPositiveInt("repeats", options.repeats, "Pass a positive whole number such as 1 or 3, or leave it out.");
    }
    const rawConcurrency = options.concurrency === undefined ? 4 : options.concurrency;
    if (typeof rawConcurrency !== "number" || !Number.isFinite(rawConcurrency)) {
      throw new HumaxError(
        "concurrency must be a finite number.",
        "Pass a positive whole number such as 4, or leave it out.",
      );
    }
    this.localScorers = localEntries;
    const { finalCheckGrant: _omitGrant, ...rest } = options;
    this.options = {
      ...rest,
      scorers: [...(options.scorers ?? [])],
      ...(options.localScorers !== undefined ? { localScorers: Object.fromEntries(localEntries) } : {}),
      concurrency: Math.max(1, Math.trunc(rawConcurrency)),
    };
  }

  private reportLeftOut(leftOut: Map<string, number>): void {
    for (const [what, n] of [...leftOut.entries()].sort(([a], [b]) => a.localeCompare(b))) {
      this.say(`Left out ${what} on ${n} row${n !== 1 ? "s" : ""}. Humax OS shows it as unknown.`);
    }
  }

  private extractUsage(out: TaskOutput, leftOut: Map<string, number>, judge = false): Partial<UploadResult> {
    const fields: Partial<UploadResult> = {};
    const read = (getter: () => unknown, label: string) => readField(getter, leftOut, label, judge);
    const modelRes = read(() => out.model, "an unreadable model");
    if (modelRes.ok && modelRes.value !== undefined && modelRes.value !== null) {
      const model = modelRes.value;
      if (!validModel(model)) {
        recordLeftOut(leftOut, `the model ${JSON.stringify(safeString(model).slice(0, 80))}, which is not a model ID`);
      } else if (!judge && this.options.model !== undefined && model !== this.options.model) {
        recordLeftOut(leftOut, `the model ${model}, which is not the model of this run (${this.options.model})`);
      } else {
        fields.model = model;
      }
    }
    const usageRes = read(() => out.usage, "unreadable token usage");
    if (usageRes.ok && usageRes.value !== undefined && usageRes.value !== null && typeof usageRes.value === "object") {
      const usage = usageRes.value as Record<string, unknown>;
      for (const [key, names] of USAGE_KEYS) {
        let raw: unknown = undefined;
        for (const name of names) {
          const candidateRes = read(() => usage[name], `an unreadable token count (${name})`);
          if (!candidateRes.ok) continue;
          if (candidateRes.value !== undefined && candidateRes.value !== null) {
            raw = candidateRes.value;
            break;
          }
        }
        if (raw === undefined) continue;
        if (typeof raw === "number" && Number.isSafeInteger(raw) && raw >= 0) {
          fields[key] = raw;
        } else {
          recordLeftOut(leftOut, `a token count that is not a whole number from 0 up (${safeString(raw).slice(0, 40)})`);
        }
      }
    }
    if (!judge) {
      const hashRes = read(() => out.promptSha256, "an unreadable prompt hash");
      if (hashRes.ok && hashRes.value !== undefined && hashRes.value !== null) {
        const promptSha = hashRes.value;
        if (typeof promptSha === "string" && PROMPT_HASH.test(promptSha.toLowerCase())) {
          fields.prompt_sha256 = promptSha.toLowerCase();
        } else {
          recordLeftOut(leftOut, `a prompt hash that is not 64 lowercase hex characters (${safeString(promptSha).slice(0, 20)})`);
        }
      }
    }
    const costRes = read(() => out.costUsd, "an unreadable cost");
    if (costRes.ok && costRes.value !== undefined && costRes.value !== null) {
      const cost = costText(costRes.value);
      if (cost === null) {
        recordLeftOut(leftOut, `a cost that is not an amount in US dollars from 0 up (${safeString(costRes.value).slice(0, 40)})`);
      } else {
        fields.cost_usd = cost;
      }
    }
    return fields;
  }

  private async resolveLocal(
    client: Client,
    chosen: ReadonlyArray<{ id: string; name: string; kind?: string }>,
  ): Promise<{ scorerIds: string[]; local: ResolvedLocalScorer[] }> {
    const local: ResolvedLocalScorer[] = [];
    const localIds = new Set<string>();
    const saved = this.localScorers.length ? await client.scorers() : [];
    for (const [name, fn] of this.localScorers) {
      const sc = pick(saved, name, "scorer", "Open Scorers in Humax OS to see the names.");
      if (sc.kind !== REPORTED_KIND) {
        throw new HumaxError(
          `The scorer ${sc.name} is not of the kind Reported by your code, so Humax OS scores it itself.`,
          "Create a scorer of the kind Reported by your code in Humax OS with this name, or pass this one in scorers.",
        );
      }
      if (localIds.has(sc.id)) {
        throw new HumaxError(
          `The local scorer ${sc.name} was given more than once.`,
          "Pass one function per scorer in localScorers.",
        );
      }
      localIds.add(sc.id);
      local.push({ id: sc.id, name: sc.name, decidesBy: sc.decides_by ?? null, fn });
    }
    const missing = chosen.filter((s) => s.kind === REPORTED_KIND && !localIds.has(s.id)).map((s) => s.name);
    if (missing.length) {
      throw new HumaxError(
        `The scorer ${missing.join(", ")} takes the score your own code reports, and no function was given for it.`,
        "Pass the function in localScorers under that name, or leave the scorer out.",
      );
    }
    const ids = chosen.map((s) => s.id);
    const idSet = new Set(ids);
    for (const sc of local) {
      if (!idSet.has(sc.id)) ids.push(sc.id);
    }
    return { scorerIds: ids, local };
  }

  private async scoreLocal(
    fn: LocalScorerFn,
    ctx: LocalScorerContext,
    leftOut: Map<string, number>,
  ): Promise<ReportedScore> {
    let value: unknown;
    try {
      value = await fn(ctx);
    } catch (err) {
      if (isInstance(err, NotApplicable)) {
        const out: ReportedScore = { not_applicable: true };
        let message: unknown;
        let hasMessage = false;
        try {
          message = err.message;
          hasMessage = Boolean(message);
        } catch {
          hasMessage = false;
        }
        if (hasMessage) {
          const text = safeString(message);
          if (text) out.reason = text.slice(0, MAX_REASON_CHARS);
        }
        try {
          Object.assign(
            out,
            this.extractUsage(
              new TaskOutput(null, { model: err.model, usage: err.usage, costUsd: err.costUsd }),
              leftOut,
              true,
            ),
          );
        } catch (bad) {
          return { error: `Could not read the judge usage of NotApplicable: ${errorText(bad)}`.slice(0, MAX_ERROR_CHARS) };
        }
        return out;
      }
      return { error: errorText(err) };
    }
    try {
      const out = reportScore(value);
      if (isRecord(value)) {
        const costUsd = value.costUsd !== undefined ? value.costUsd : value.cost_usd;
        Object.assign(
          out,
          this.extractUsage(
            new TaskOutput(null, {
              model: value.model as string | null | undefined,
              usage: value.usage as TaskUsage | null | undefined,
              costUsd: costUsd as string | number | null | undefined,
            }),
            leftOut,
            true,
          ),
        );
      }
      return out;
    } catch (err) {
      return { error: `Could not read what the scorer returned: ${errorText(err)}`.slice(0, MAX_ERROR_CHARS) };
    }
  }

  private extractMetadata(value: unknown, leftOut: Map<string, number>): Partial<UploadResult> {
    if (!isPlainObject(value)) {
      recordLeftOut(leftOut, `metadata that is a ${Array.isArray(value) ? "array" : typeof value}, not an object`);
      return {};
    }
    let text: string;
    try {
      text = JSON.stringify(sanitizeMetadataValue(value, new Set()));
    } catch (err) {
      let kind = "Error";
      if (isInstance(err, Error)) {
        try { kind = safeString(err.name); } catch { kind = "Error"; }
      }
      recordLeftOut(leftOut, `metadata that is not JSON (${kind})`);
      return {};
    }
    if (text.length > MAX_METADATA_CHARS) {
      recordLeftOut(leftOut, `metadata longer than ${MAX_METADATA_CHARS.toLocaleString("en-US")} characters as JSON`);
      return {};
    }
    return { metadata: JSON.parse(text) as Record<string, unknown> };
  }

  private extractStopReason(value: unknown, leftOut: Map<string, number>): Partial<UploadResult> {
    if (typeof value !== "string") {
      recordLeftOut(leftOut, `non-string stop_reason (${typeof value})`);
      return {};
    }
    const cleaned = value.trim();
    if (!cleaned) {
      recordLeftOut(leftOut, "blank stop_reason");
      return {};
    }
    if (cleaned.length > MAX_STOP_REASON_CHARS) {
      recordLeftOut(leftOut, `stop_reason longer than ${MAX_STOP_REASON_CHARS} characters`);
      return {};
    }
    return { stop_reason: cleaned };
  }

  private uploadFingerprint(local: readonly ResolvedLocalScorer[]): UploadFingerprint | null {
    const checks: Record<string, string> = {};
    for (const sc of local) {
      const version = checkVersion(sc.fn);
      if (version === null) {
        this.say(
          `Left out the version of the check ${sc.name}: its code cannot be read. Set humaxVersion on ` +
            "the function to name its version. Until then a prompt fix cannot tell whether it changed.",
        );
      } else {
        checks[sc.id] = version;
      }
    }
    const fp: UploadFingerprint = {
      ...(this.validatedFingerprint ?? { version: FINGERPRINT_VERSION }),
      ...(Object.keys(checks).length ? { checks } : {}),
    };
    return FINGERPRINT_PARTS.some((p) => fp[p] !== undefined) || fp.checks !== undefined ? fp : null;
  }

  private say(text: string): void {
    (this.options.out ?? process.stdout).write(`${text}\n`);
  }

  private async runTask(
    row: Row,
    attempt: number,
    scope: RowScope,
    local: readonly ResolvedLocalScorer[],
    observeSpans: boolean,
    observations: RowFingerprintObservation[],
    leftOut: Map<string, number>,
  ): Promise<UploadResult> {
    const started = performance.now();
    const result: UploadResult = { row_id: row.id, attempt, latency_ms: 0 };
    try {
      let output = await span("aq.eval.task", { "aq.eval.row_id": row.id, "aq.eval.attempt": attempt },
        async (taskSpan) => {
          const ctx = taskSpan.spanContext();
          const tracking = observeSpans && isSpanContextValid(ctx);
          const obs = tracking ? fpObserver.track(ctx.traceId, ctx.spanId) : null;
          try {
            const value = await this.options.task(cloneValue(row.input));
            if (obs) observations.push(obs);
            return value;
          } finally {
            if (tracking) fpObserver.untrack(ctx.traceId, ctx.spanId);
          }
        });
      if (isInstance(output, TaskOutput)) {
        const taskOut = output;
        Object.assign(result, this.extractUsage(taskOut, leftOut));
        const metaRes = readField(() => taskOut.metadata, leftOut, "unreadable metadata");
        if (metaRes.ok && metaRes.value !== undefined && metaRes.value !== null) {
          Object.assign(result, this.extractMetadata(metaRes.value, leftOut));
        }
        const stopRes = readField(() => taskOut.stopReason, leftOut, "an unreadable stop_reason");
        if (stopRes.ok && stopRes.value !== undefined && stopRes.value !== null) {
          Object.assign(result, this.extractStopReason(stopRes.value, leftOut));
        }
        output = taskOut.output;
      }
      result.output = jsonable(output);
    } catch (err) {
      result.status = "error";
      result.error = errorText(err);
    }
    result.latency_ms = Math.trunc(performance.now() - started);
    if (local.length && result.status !== "error") {
      const rawMetadata = row.metadata ?? {};
      const scores: Record<string, ReportedScore> = {};
      for (const sc of local) {
        // On Final check rows, pass expected only to human-declared rule scorers (D-040).
        const isHeldOut = scope === "held_out" || row.split === "held_out";
        const hideExpected = isHeldOut && sc.decidesBy !== "rule";
        scores[sc.id] = await this.scoreLocal(sc.fn, {
          input: cloneValue(row.input),
          output: cloneValue(result.output),
          metadata: cloneValue(rawMetadata),
          expected: hideExpected ? undefined : cloneValue(row.expected),
        }, leftOut);
      }
      result.scores = scores;
    }
    return result;
  }

  private async runAll(
    work: [Row, number][],
    scope: RowScope,
    local: readonly ResolvedLocalScorer[],
    observeSpans: boolean,
    leftOut: Map<string, number>,
  ): Promise<{ results: UploadResult[]; observations: RowFingerprintObservation[] }> {
    const results: UploadResult[] = new Array(work.length);
    const observations: RowFingerprintObservation[] = [];
    let next = 0;
    const worker = async (): Promise<void> => {
      while (next < work.length) {
        const index = next++;
        const [row, attempt] = work[index];
        results[index] = await this.runTask(row, attempt, scope, local, observeSpans, observations, leftOut);
      }
    };
    const workers = Math.min(this.options.concurrency ?? 4, work.length);
    await Promise.all(Array.from({ length: workers }, worker));
    return { results, observations };
  }

  async run(): Promise<EvalResult> {
    const o = this.options;
    const client = o.client ?? new Client();
    const scope: RowScope = o.rowScope ?? "all";
    const grant = resolveFinalCheckGrant(this.#finalCheckGrant, { allowEnv: scope === "held_out" });
    const leftOut = new Map<string, number>();
    const plan = await resolvePlan(client, o.dataset, {
      agent: o.agent, compareTo: o.compareTo, version: o.datasetVersion, repeats: o.repeats,
      scorers: o.scorers ?? [], agentHint: client.config.project, hasLocalScorers: this.localScorers.length > 0,
    });
    const { dataset: ds, base, agent } = plan;
    const { scorerIds, local } = await this.resolveLocal(client, plan.scorers);
    const fp = this.uploadFingerprint(local);
    const page = grant !== null
      ? await client.rows(ds.id, plan.version, scope, { finalCheckGrant: grant })
      : await client.rows(ds.id, plan.version, scope);
    const rows = scopeRows(page, scope);
    if (!rows.length && scope === "held_out") {
      throw new HumaxError(`Version ${plan.version} of ${ds.name} has no Final check rows.`,
        "Mark Final check rows on the test set in Humax OS, then run its new version.");
    }
    if (!rows.length) {
      throw new AQError(`Version ${plan.version} of ${ds.name} has no rows.`, "Add rows to the dataset in AQ.");
    }
    const heldOutRows = scope === "held_out" ? rows : rows.filter((r) => r.split === "held_out");
    if (heldOutRows.length && local.length) {
      const needExpected = local
        .filter((sc) => sc.decidesBy === "rule" && scorerTakesExpected(sc.fn))
        .map((sc) => sc.name);
      if (needExpected.length && heldOutRows.every((r) => r.expected === undefined || r.expected === null)) {
        const names = needExpected.join(", ");
        throw new HumaxError(
          `Final check rows returned no confirmed expected answers for rule check(s): ${names}. ` +
            "Stopped before running the task to avoid silently scoring 0%.",
          "Confirm that the Final check grant includes expected answers (bar has an active reported " +
            "check with decides_by='rule') and that Final check rows have confirmed expected answers, " +
            "then mint a fresh Final check grant in Humax OS.",
        );
      }
    }
    const work: [Row, number][] = [];
    for (let attempt = 0; attempt < plan.repeats; attempt++) for (const row of rows) work.push([row, attempt]);
    const label = o.task.name || null;
    this.say(`Running ${label ?? "the task"} on ${rows.length} rows of ${ds.name} ` +
      `(version ${plan.version}), ${plan.repeats} attempt${plan.repeats !== 1 ? "s" : ""} each.`);
    const observeSpans = fp !== null && FINGERPRINT_PARTS.some((p) => fp[p] !== undefined) && fpObserver.ensureAttached();
    const { results, observations } = await this.runAll(work, scope, local, observeSpans, leftOut);
    if (fp !== null && observations.length) {
      const warning = fingerprintSpanWarning(fp, observations);
      if (warning) this.say(warning);
    }
    const failed = results.filter((r) => r.status === "error");
    this.reportLeftOut(leftOut);
    const stamp = new Date().toISOString().slice(0, 16).replace("T", " ");
    const body: Record<string, unknown> = {
      name: o.name || `SDK run on ${ds.name} ${stamp}`, dataset_id: ds.id, dataset_version: plan.version,
      agent_id: agent ? agent.id : null, scorer_ids: scorerIds, repeats: plan.repeats,
      results, task_label: label, sdk_version: SDK_VERSION,
      budget_usd: o.budgetUsd === undefined || o.budgetUsd === null ? null : String(o.budgetUsd),
      row_scope: scope,
    };
    if (o.model !== undefined) body.model = o.model;
    if (o.systemPrompt !== undefined) body.system_prompt = o.systemPrompt;
    if (fp !== null) body.fingerprint = fp;
    const started = grant !== null
      ? await client.upload(body, { finalCheckGrant: grant })
      : await client.upload(body);
    if ((o.systemPrompt !== undefined || fp !== null)
        && !(started.target as { fingerprint?: unknown } | undefined)?.fingerprint) {
      this.say("Humax OS did not store the system prompt or the fingerprint you sent. " +
        "Update Humax OS to a version that takes them.");
    }
    if (!isJudgeLabelsRun(started)) {
      this.say(`Uploaded ${results.length} results (${failed.length} task errors). AQ is scoring them.`);
    }
    const exp = await this.wait(client, started.id);
    return this.finish(client, exp, base, failed.map((r) => r.error ?? ""), started);
  }

  private async wait(client: Client, id: string): Promise<Experiment> {
    const o = this.options;
    const controller = new AbortController();
    const onAbort = (): void => controller.abort();
    o.signal?.addEventListener("abort", onAbort, { once: true });
    if (o.signal?.aborted) controller.abort();
    const listen = o.stopOnSignals ?? !o.signal;
    if (listen) {
      process.once("SIGINT", onAbort);
      process.once("SIGTERM", onAbort);
    }
    try {
      return await client.wait(id, { pollMs: o.pollMs, timeoutMs: o.timeoutMs, signal: controller.signal });
    } finally {
      o.signal?.removeEventListener("abort", onAbort);
      if (listen) {
        process.removeListener("SIGINT", onAbort);
        process.removeListener("SIGTERM", onAbort);
      }
    }
  }

  private async finish(client: Client, exp: Experiment, base: Experiment | null, errors: string[],
                       started?: Experiment | null): Promise<EvalResult> {
    if (isJudgeLabelsRun(started, exp)) {
      if (exp.status !== "completed") {
        const why = exp.stop_reason || "No reason was given.";
        throw new HumaxError(`The experiment ended as ${exp.status}. ${why}`);
      }
      const cleanExp = report.sanitizeHiddenExperiment(exp, started);
      const runId = cleanExp.id || started?.id;
      this.say(`Uploaded judge-labels run ${runId} for labelling (pass rate hidden under D-035).`);
      if (this.options.failOn !== undefined && this.options.failOn !== null) {
        throw new HumaxError(
          "This run was uploaded for labelling (pass rate hidden under D-035), " +
          "so it cannot be judged against a baseline or bar.",
        );
      }
      return new EvalResult(cleanExp, null, null, null, report.OK, null, errors, cleanExp.purpose ?? null, true);
    }
    for (const line of report.summaryLines(exp)) this.say(line);
    let cmp: Comparison | null = null;
    let cmpError: string | null = null;
    if (base !== null && exp.status === "completed") {
      try {
        cmp = await client.compare(base.id, exp.id);
        for (const line of report.compareLines(cmp)) this.say(line);
      } catch (err) {
        if (!(err instanceof AQError)) throw err;
        cmpError = err.message;
        this.say(`The comparison could not be made. ${err.message}`);
      }
    }
    const url = report.link(client.config, exp, base?.id);
    if (url) this.say(`Open the ${base ? "comparison" : "experiment"}: ${url}`);
    else this.say(`Experiment ID: ${exp.id}. It has no agent, so the app shows it only by its ID.`);
    const { code, reason } = report.outcome(exp, cmp, cmpError, {
      compareWanted: base !== null, failOn: this.options.failOn, allowErrors: this.options.allowErrors ?? 0,
    });
    const purpose = exp.purpose ?? started?.purpose ?? null;
    const result = new EvalResult(exp, cmp, cmpError, url, code, reason, errors, purpose, false);
    if (code === report.REGRESSION) throw new RegressionError(reason || "Regression.");
    if (code !== report.OK) throw new AQError(reason || "The run could not be judged.");
    return result;
  }
}
