/**
 * The fingerprint of what a task runs: one SHA-256 per part, so Humax OS can say which part differs.
 *
 *     const FP = humax.fingerprint({ prompt: SYSTEM_PROMPT, outputSchema: ReportSchema,
 *                                    model: "vertex_ai/gemini-3.8-flash",
 *                                    modelSettings: { temperature: 0.2, max_output_tokens: 8192 } });
 *     const FP_SPAN = humax.fingerprintAttributes(FP);   // once, at start-up
 *
 *     await humax.span("write report", FP_SPAN, async () => { ... });
 *     await new humax.Eval({ ..., systemPrompt: SYSTEM_PROMPT, fingerprint: FP }).run();
 *
 * Matches the Python SDK (`humax_sdk.fingerprints`) byte for byte.
 */
import { createHash } from "node:crypto";

import { AQError } from "./errors.js";

export const FINGERPRINT_VERSION = 1 as const;
export const FINGERPRINT_PARTS = ["prompt", "output_schema", "model"] as const;
export type FingerprintPart = (typeof FINGERPRINT_PARTS)[number];

export const SHA256_HEX = /^[0-9a-f]{64}$/;
/** The longest system prompt Humax OS stores. A longer one is refused, never cut. */
export const MAX_PROMPT_CHARS = 50_000;
/** Span attribute prefix read by Humax OS live match. */
export const SPAN_PREFIX = "aq.fingerprint.";

const FIELD_NAME = /^[A-Za-z0-9_]{1,32}$/;
const FIX = "Make the fingerprint with aq.fingerprint, and pass it to Eval as it is.";
const CHECKS_FIX = "Leave checks out. Spans and Eval inputs do not take hand-written checks.";
const SPAN_FIX = "Make the fingerprint with aq.fingerprint, and pass it to fingerprintAttributes as it is.";

export interface Fingerprint {
  version: 1;
  prompt?: string;
  output_schema?: string;
  model?: string;
}

export interface UploadFingerprint extends Fingerprint {
  checks?: Record<string, string>;
}

export interface FingerprintOptions {
  /** The system prompt your task sends, the same text on every row. */
  prompt?: string | null;
  /** The output schema your code sends to the model, as a JSON Schema object. */
  outputSchema?: unknown;
  /** Alias for `outputSchema`. */
  output_schema?: unknown;
  /** The model ID your task calls. */
  model?: string | null;
  /** Settings that change answers (temperature, top_p, max_output_tokens, seed, stop_sequences, etc.). */
  modelSettings?: Record<string, unknown> | null;
  /** Alias for `modelSettings`. */
  model_settings?: Record<string, unknown> | null;
}

export type FingerprintAttributes = Record<string, string | number>;

function codePointLength(text: string): number {
  let count = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      if (i + 1 >= text.length) return -1;
      const next = text.charCodeAt(i + 1);
      if (next < 0xdc00 || next > 0xdfff) return -1;
      i++;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return -1;
    }
    count++;
  }
  return count;
}

function hasLoneSurrogate(text: string): boolean {
  return codePointLength(text) === -1;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function assertWellFormed(text: string): void {
  if (hasLoneSurrogate(text)) {
    throw new AQError("The text holds a lone surrogate, which is not valid UTF-8.",
      "Pass text that can be written as UTF-8.");
  }
}

/** SHA-256 of UTF-8 text in 64 lowercase hex characters. Refuses lone surrogates. */
export function sha256Text(text: string): string {
  assertWellFormed(text);
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function serializeString(value: string): string {
  assertWellFormed(value);
  return JSON.stringify(value);
}

function serializeValue(value: unknown, seen: Set<unknown>): string {
  if (value === null) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new AQError("NaN and infinity have no JSON form.", "Leave them out of what you hash.");
    }
    // RFC 8785 defines number serialization as ECMAScript Number::toString (-0 becomes "0").
    return Object.is(value, -0) ? "0" : JSON.stringify(value);
  }
  if (typeof value === "string") return serializeString(value);
  if (typeof value === "bigint") {
    throw new AQError("A BigInt is too large to hash the same way in every language.",
      "Use numbers up to 9,007,199,254,740,992, or send it as text.");
  }
  if (Array.isArray(value)) {
    if (seen.has(value)) {
      throw new AQError("A circular array has no JSON form.",
        "Pass only text, numbers, true, false, null, arrays and plain objects.");
    }
    seen.add(value);
    const items: string[] = [];
    try {
      for (let i = 0; i < value.length; i++) {
        if (!(i in value)) {
          throw new AQError("A sparse array has no JSON form.",
            "Pass only text, numbers, true, false, null, arrays and plain objects.");
        }
        items.push(serializeValue(value[i], seen));
      }
    } finally {
      seen.delete(value);
    }
    return `[${items.join(",")}]`;
  }
  if (isPlainObject(value)) {
    if (seen.has(value)) {
      throw new AQError("A circular object has no JSON form.",
        "Pass only text, numbers, true, false, null, arrays and plain objects.");
    }
    seen.add(value);
    try {
      // RFC 8785 sorts object keys by UTF-16 code units (standard JS string `<` order).
      const keys = Object.keys(value).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      const entries = keys.map((k) => `${serializeString(k)}:${serializeValue(value[k], seen)}`);
      return `{${entries.join(",")}}`;
    } finally {
      seen.delete(value);
    }
  }
  const kind = value === undefined ? "undefined" : (value as object).constructor?.name || typeof value;
  throw new AQError(`A ${kind} has no JSON form.`,
    "Pass only text, numbers, true, false, null, arrays and plain objects.");
}

/** `value` as RFC 8785 JSON. Values with no single JSON form (NaN, BigInt, Set, undefined, lone surrogates) are refused. */
export function canonicalJson(value: unknown): string {
  return serializeValue(value, new Set<unknown>());
}

/**
 * The fingerprint parts of what you pass, for `new Eval({ fingerprint })` and `fingerprintAttributes(fp)`.
 * Pure: no network, no clock. Produces the exact same hashes as Python `humax_sdk.fingerprint`.
 */
export function fingerprint(options: FingerprintOptions = {}): Fingerprint {
  if (!isPlainObject(options)) {
    throw new AQError("fingerprint expects an options object.",
      "Pass { prompt, outputSchema, model, modelSettings }.");
  }
  const out: Fingerprint = { version: FINGERPRINT_VERSION };
  const prompt = options.prompt;
  if (prompt !== undefined && prompt !== null) {
    if (typeof prompt !== "string") {
      throw new AQError("The prompt is not text.", "Pass the system prompt your task sends, as text.");
    }
    out.prompt = sha256Text(prompt);
  }
  const rawSchema = options.outputSchema !== undefined ? options.outputSchema : options.output_schema;
  if (rawSchema !== undefined && rawSchema !== null) {
    let schema = rawSchema;
    if (typeof rawSchema === "object" && rawSchema !== null) {
      const candidate = rawSchema as { model_json_schema?: unknown; toJSONSchema?: unknown };
      if (typeof candidate.model_json_schema === "function") schema = candidate.model_json_schema();
      else if (typeof candidate.toJSONSchema === "function") schema = candidate.toJSONSchema();
    }
    out.output_schema = sha256Text(canonicalJson(schema));
  }
  const model = options.model;
  const settings = options.modelSettings !== undefined ? options.modelSettings : options.model_settings;
  if (settings !== undefined && settings !== null && (model === undefined || model === null)) {
    throw new AQError("modelSettings needs the model they are for.",
      'Pass model as well, such as model: "vertex_ai/gemini-3.8-flash".');
  }
  if (model !== undefined && model !== null) {
    if (typeof model !== "string" || !model.trim()) {
      throw new AQError("The model is not a model ID.", "Pass the model ID your task calls.");
    }
    if (settings !== undefined && settings !== null && !isPlainObject(settings)) {
      throw new AQError("modelSettings is not an object.", "Pass the settings your code sends as an object.");
    }
    out.model = sha256Text(canonicalJson({ model_id: model, settings: settings ?? {} }));
  }
  return out;
}

/**
 * Validate a fingerprint object as Humax OS checks it. `Eval` runs this before any task runs, and
 * `fingerprintAttributes` before making span attributes. No refusal shows a value or a non-field-like key.
 */
export function checkFingerprint(fp: unknown, fix?: string): Fingerprint {
  if (!isPlainObject(fp)) {
    throw new AQError("The fingerprint is not an object.", fix ?? FIX);
  }
  if ("checks" in fp) {
    throw new AQError("The fingerprint holds checks.", fix ?? CHECKS_FIX);
  }
  const allowed = new Set<string>(["version", ...FINGERPRINT_PARTS]);
  const unknown = Object.keys(fp).filter((k) => !allowed.has(k));
  if (unknown.length) {
    const key = unknown[0]!;
    const msg = FIELD_NAME.test(key)
      ? `The fingerprint has a part called '${key}', which Humax OS does not know.`
      : "The fingerprint has a part with a name Humax OS does not know.";
    throw new AQError(msg, fix ?? FIX);
  }
  if (typeof fp.version !== "number" || !Number.isInteger(fp.version) || fp.version !== FINGERPRINT_VERSION) {
    throw new AQError(`The fingerprint version is not ${FINGERPRINT_VERSION}.`, fix ?? FIX);
  }
  const out: Fingerprint = { version: FINGERPRINT_VERSION };
  for (const part of FINGERPRINT_PARTS) {
    if (part in fp) {
      const value = fp[part];
      if (typeof value !== "string" || !SHA256_HEX.test(value)) {
        throw new AQError(`The fingerprint part ${part} is not a SHA-256 in 64 lowercase hex characters.`, fix ?? FIX);
      }
      out[part] = value;
    }
  }
  return out;
}

/**
 * The span attributes of a fingerprint that `fingerprint` made, for the spans of live requests.
 *
 * Returns `aq.fingerprint.version` (the number 1) and one `aq.fingerprint.<part>` per part present.
 * Takes the object of hashes so the prompt text never reaches a span, and hashes nothing itself.
 */
export function fingerprintAttributes(fp: unknown): FingerprintAttributes {
  const checked = checkFingerprint(fp, SPAN_FIX);
  if (!FINGERPRINT_PARTS.some((part) => part in checked)) {
    throw new AQError("The fingerprint has no part, and a version alone says nothing about a request.",
      "Pass the prompt, the output schema or the model to aq.fingerprint.");
  }
  const attrs: FingerprintAttributes = { [`${SPAN_PREFIX}version`]: checked.version };
  for (const part of FINGERPRINT_PARTS) {
    const value = checked[part];
    if (value !== undefined) attrs[`${SPAN_PREFIX}${part}`] = value;
  }
  return attrs;
}

/**
 * Refuse a system prompt Humax OS would refuse, before any task runs: not text, blank, longer than
 * `MAX_PROMPT_CHARS`, or holding a NUL character or a lone surrogate.
 */
export function checkPrompt(text: unknown): void {
  const length = typeof text === "string" && text.length <= MAX_PROMPT_CHARS * 2 ? codePointLength(text) : -1;
  if (typeof text !== "string" || !text.trim() || length < 0 || length > MAX_PROMPT_CHARS || text.includes("\0")) {
    throw new AQError(`systemPrompt is not text of 1 to ${MAX_PROMPT_CHARS.toLocaleString("en-US")} characters that can be stored.`,
      "Pass the system prompt your task sends, as text without NUL characters, or leave it out.");
  }
}

const NATIVE_FN = /\{\s*\[native code\]\s*\}$/;

/**
 * The version hash of a local scorer function: its declared `humaxVersion` (or `humax_version`),
 * else the SHA-256 of its source text. Returns `null` when the source cannot be read (e.g. bound/native).
 */
export function checkVersion(
  fn: ((...args: any[]) => unknown) & { humaxVersion?: unknown; humax_version?: unknown },
): string | null {
  const declared = fn.humaxVersion !== undefined ? fn.humaxVersion : fn.humax_version;
  if (declared !== undefined && declared !== null) {
    if (typeof declared !== "string" || !declared.trim()) {
      throw new AQError("A scorer's humaxVersion is not text.", 'Set humaxVersion to text, such as "4".');
    }
    return sha256Text(declared);
  }
  try {
    const source = Function.prototype.toString.call(fn);
    if (!source || NATIVE_FN.test(source)) return null;
    return sha256Text(source);
  } catch {
    return null;
  }
}
