/**
 * Trace Claude calls made through the Anthropic SDK or over plain HTTP, plus tool runs.
 *
 * `wrapAnthropic(client)` wraps `messages` and `beta.messages` (`create`, `stream`,
 * `parse`). `modelCall` and `toolCall` trace plain HTTP Messages API calls and tool
 * runs with the same OpenTelemetry GenAI attributes.
 *
 * This module traces only. It applies no model or parameter overrides.
 */
import { context, createContextKey, SpanKind, SpanStatusCode, trace, type Attributes, type Context,
         type Exception, type Span, type SpanStatus } from "@opentelemetry/api";

import { isTracingDisabled } from "../config.js";
import { AQError } from "../errors.js";
import { fingerprintAttributes, type Fingerprint, type FingerprintAttributes } from "../fingerprints.js";

/** The parts of an Anthropic SDK `messages` (or `beta.messages`) resource this wrapper reads. */
export interface MessagesLike {
  create: (...args: any[]) => any;
  stream?: (...args: any[]) => any;
  parse?: (...args: any[]) => any;
}

/** The parts of an Anthropic SDK client this wrapper reads. */
export interface AnthropicLike {
  messages: MessagesLike;
  beta?: { messages?: MessagesLike };
  withOptions?: (...args: any[]) => any;
}

export interface WrapAnthropicOptions {
  /** Names the agent on every span. Defaults to `AQ_AGENT_NAME`, then to the Cloud Run service or job name. */
  agentName?: string;
  /** The task the agent serves (`aq.task_id`). */
  taskId?: string;
  /**
   * Runs on every text before it goes on a span, so your own redaction runs first.
   * Return the text to send, or null to leave it out. If it throws, the span carries no content at all.
   */
  redact?: (text: string) => string | null | undefined;
  /** Read from the client. Pass it only for a wrapper that hides the SDK client. */
  provider?: string;
  /** Read from the client. Pass it only for a wrapper that hides the SDK client. */
  region?: string;
  /** The fingerprint returned by `humax.fingerprint(...)`, written as `aq.fingerprint.*` on every model span. */
  fingerprint?: Fingerprint;
}

type Obj = Record<string, any>;
type Config = WrapAnthropicOptions & { fingerprintAttrs?: FingerprintAttributes };
type Redact = NonNullable<Config["redact"]>;

// The provider and the region field of each SDK client class. A class whose model provider the wrapper
// cannot tell from the class has no provider, so it does not count as the first-party client it extends.
const CLIENTS = new Map<string, [provider?: string, regionField?: string]>([
  ["Anthropic", ["anthropic"]],
  ["AnthropicVertex", ["gcp.vertex_ai", "region"]],
  ["AnthropicBedrock", ["aws.bedrock", "awsRegion"]],
  ["AnthropicBedrockMantle", ["aws.bedrock", "awsRegion"]],
  ["AnthropicAws", []],
  ["AnthropicGoogleCloud", []],
  ["AnthropicFoundry", []],
]);
// Content larger than this per attribute loses its earliest messages first, as the SDK's own spans do.
const MAX_CONTENT_CHARS = 750_000;
const MAX_CONTENT_BLOCKS = 10_000;
// The fields of a tool definition a span can carry in full: the recorded form keeps them, or they do not change
// what the model is offered.
const TOOL_FIELDS = new Set(["name", "description", "input_schema", "type", "cache_control", "eager_input_streaming"]);
// Where the Claude API ran a request (`usage.inference_geo`), such as `global` or `us`.
const GEO = /^[a-z]{2,16}$/;
// The content blocks a span carries. A request block of any other type is counted in `aq.content.not_recorded`.
const RECORDED_BLOCKS = new Set(["text", "tool_use", "server_tool_use", "tool_result"]);
const BLOCK_KIND = /^[a-z_]{1,40}$/;
const WRAPPED = Symbol.for("aq.sdk.anthropic.wrapped");
const WRAPPED_CONFIG = new WeakMap<object, { cfg: Config; snapshot: WrapAnthropicOptions }>();
const STREAM = createContextKey("aq-sdk-ts.anthropic.stream");

const isObj = (value: unknown): value is Obj => typeof value === "object" && value !== null;
const isIterable = (value: unknown): value is Iterable<unknown> =>
  value != null && typeof (value as Iterable<unknown>)[Symbol.iterator] === "function";
const get = (obj: unknown, key: string): any => (isObj(obj) ? obj[key] : undefined);
const count = (value: unknown): number | undefined =>
  (typeof value === "number" && Number.isInteger(value) && value >= 0 ? value : undefined);

function safeString(value: unknown): string {
  try {
    return String(value);
  } catch {
    try {
      return Object.prototype.toString.call(value);
    } catch {
      return "[unprintable]";
    }
  }
}

function json(value: unknown): string {
  try {
    return JSON.stringify(value) ?? "null";
  } catch {
    return safeString(value);
  }
}

/** Split `piece` on `\n`, dropping lines longer than `MAX_CONTENT_CHARS` without buffering them unboundedly. */
function feedLines(buf: string, drop: boolean, piece: string, onLine: (line: string) => void): [string, boolean] {
  let start = 0;
  for (let nl: number; (nl = piece.indexOf("\n", start)) >= 0; start = nl + 1) {
    const seg = piece.slice(start, nl);
    if (!drop && buf.length + seg.length <= MAX_CONTENT_CHARS) onLine(buf ? buf + seg : seg);
    buf = "";
    drop = false;
  }
  if (start < piece.length && !drop) {
    const tail = piece.slice(start);
    if (buf.length + tail.length > MAX_CONTENT_CHARS) return ["", true];
    buf += tail;
  }
  return [buf, drop];
}

/** GenAI token counts. Input tokens include cache reads and writes, as the GenAI convention and the SDK count them. */
function usageAttributes(usage: unknown): Attributes {
  if (usage == null) return {};
  const out: Attributes = {};
  const read = count(get(usage, "cache_read_input_tokens")) ?? 0;
  const write = count(get(usage, "cache_creation_input_tokens")) ?? 0;
  const tokensIn = count(get(usage, "input_tokens"));
  if (tokensIn !== undefined) {
    out["gen_ai.usage.input_tokens"] = tokensIn + read + write;
    out["gen_ai.usage.cache_read.input_tokens"] = read;
    out["gen_ai.usage.cache_creation.input_tokens"] = write;
  }
  const tokensOut = count(get(usage, "output_tokens"));
  if (tokensOut !== undefined) out["gen_ai.usage.output_tokens"] = tokensOut;
  const split = get(usage, "cache_creation");
  if (split != null) {
    // A one-hour cache write costs more than a five-minute one, so the price needs the split.
    out["aq.usage.cache_creation.ephemeral_1h_input_tokens"] = count(get(split, "ephemeral_1h_input_tokens")) ?? 0;
  }
  return out;
}

/** GenAI message parts of Anthropic content: text, tool calls and tool results. Other blocks are left out. */
function parts(content: unknown, redact: Redact): Obj[] {
  if (content == null) return [];
  if (typeof content === "string") {
    const text = redact(content);
    return text != null ? [{ type: "text", content: text }] : [];
  }
  if (!isIterable(content)) return [];
  const out: Obj[] = [];
  for (const block of content) {
    const kind = get(block, "type");
    if (kind === "text") {
      const text = redact(String(get(block, "text") || ""));
      if (text != null) out.push({ type: "text", content: text });
    } else if (kind === "tool_use" || kind === "server_tool_use") {
      const args = redact(json(get(block, "input")));
      out.push({ type: "tool_call", id: get(block, "id") ?? null, name: get(block, "name") ?? null,
                 ...(args != null ? { arguments: args } : {}) });
    } else if (kind === "tool_result") {
      const inner = get(block, "content");
      const text = typeof inner === "string" ? inner
        : isIterable(inner)
          ? [...inner].filter((b) => get(b, "type") === "text").map((b) => String(get(b, "text") || "")).join("")
          : "";
      const result = redact(text);
      out.push({ type: "tool_call_response", id: get(block, "tool_use_id") ?? null,
                 ...(result != null ? { response: result } : {}) });
    }
  }
  return out;
}

/** Drop the earliest messages until the JSON fits `MAX_CONTENT_CHARS`. The latest messages stay. */
function clip(items: Obj[]): [Obj[], boolean] {
  // Each item is measured once: its JSON, plus the two characters that separate or enclose it in the list.
  const sizes = items.map((item) => json(item).length + 2);
  let total = sizes.reduce((sum, size) => sum + size, 0);
  let first = 0;
  while (first < sizes.length && total > MAX_CONTENT_CHARS) total -= sizes[first++]!;
  return [items.slice(first), first > 0];
}

/** Plain custom tool definitions as JSON and their count, or undefined when all definitions cannot fit cleanly. */
function toolDefinitions(tools: unknown, clean: Redact): [string, number] | undefined {
  if (!Array.isArray(tools)) return undefined;
  const items: Obj[] = [];
  let text: string;
  try {
    for (const tool of tools) {
      if (!isObj(tool) || Array.isArray(tool)) return undefined;
      if (tool.type != null && tool.type !== "custom") return undefined;
      for (const [key, value] of Object.entries(tool)) {
        if (value != null && !TOOL_FIELDS.has(key)) return undefined;
      }
      const { name, input_schema: schema, description } = tool;
      if (typeof name !== "string" || !name || !isObj(schema) || Array.isArray(schema)) return undefined;
      const item: Obj = { type: "function", name };
      if (typeof description === "string" && description) item.description = description;
      item.parameters = schema;
      items.push(item);
    }
    text = JSON.stringify(items);
  } catch {
    return undefined;
  }
  if (!items.length || !text || text.length > MAX_CONTENT_CHARS) return undefined;
  // A throw in clean() is a redaction error, so contentAttributes catches it and writes no content at all.
  const redacted = clean(text);
  if (redacted == null) return undefined;
  try {
    const parsed = JSON.parse(redacted);
    if (!Array.isArray(parsed)) return undefined;
    const kept = parsed.filter((d) => isObj(d) && !Array.isArray(d) && isObj(d.parameters) && !Array.isArray(d.parameters))
      .map((d) => d.name);
    return kept.length === items.length && kept.every((n, i) => n === items[i]!.name)
      ? [redacted, items.length]
      : undefined;
  } catch {
    return undefined;
  }
}

/** Message and tool definition attributes in GenAI form after redaction. Nothing on a redaction error. */
function contentAttributes(redact: Redact | undefined,
                           content: { system?: unknown; messages?: unknown; output?: unknown; stop?: unknown;
                                      tools?: unknown }): Attributes {
  const clean = redact ?? ((text: string) => text);
  const out: Record<string, Obj[]> = {};
  let defined: [string, number] | undefined;
  try {
    if (content.system != null) {
      const items = parts(content.system, clean);
      if (items.length) out["gen_ai.system_instructions"] = items;
    }
    if (Array.isArray(content.messages)) {
      const items = content.messages
        .map((m) => ({ role: String(get(m, "role") || "user"), parts: parts(get(m, "content"), clean) }))
        .filter((m) => m.parts.length);
      if (items.length) out["gen_ai.input.messages"] = items;
    }
    if (content.output != null) {
      const items = parts(content.output, clean);
      if (items.length) {
        out["gen_ai.output.messages"] = [{ role: "assistant", parts: items,
                                           ...(content.stop ? { finish_reason: String(content.stop) } : {}) }];
      }
    }
    if (content.tools) defined = toolDefinitions(content.tools, clean);
  } catch {
    // The customer's redaction failed, so no content leaves the process.
    return { "aq.redaction.failed": true };
  }
  const attributes: Attributes = {};
  for (const [key, value] of Object.entries(out)) {
    const [kept, clipped] = clip(value);
    if (clipped) attributes["aq.content.truncated"] = true;
    if (kept.length) attributes[key] = json(kept);
  }
  if (defined) {
    attributes["gen_ai.tool.definitions"] = defined[0];
    attributes["aq.content.tools_recorded"] = defined[1];
  }
  return attributes;
}

/**
 * What the request held that its span does not carry. Kinds and counts only, never content.
 *
 * `tools` is the number of unrecorded tool definitions, `tool_choice` is 1 when one was sent, `thread` is 1 on
 * a thread continuation, `mcp_servers` is the server count, and `output_format` is 1 for a structured output format
 * (`output_config.format`, or `output_format`). Every other key is the type of a content block not carried in full.
 */
function notRecorded(params: Obj, toolsRecorded = false): Record<string, number> {
  const seen = new Map<string, number>();
  const add = (kind: unknown, n = 1): void => {
    const name = typeof kind === "string" && BLOCK_KIND.test(kind) ? kind : "other";
    seen.set(name, (seen.get(name) ?? 0) + n);
  };
  const blocks = (content: unknown): void => {
    if (content == null || typeof content === "string") return;
    for (const block of content as Iterable<unknown>) {
      const kind = get(block, "type");
      if (kind === "tool_result") {
        const inner = get(block, "content");
        for (const part of inner == null || typeof inner === "string" ? [] : inner) {
          if (get(part, "type") !== "text") add(get(part, "type"));
        }
      } else if (!RECORDED_BLOCKS.has(kind)) {
        add(kind);
      }
    }
  };
  try {
    const tools = params.tools;
    if (!toolsRecorded && (Array.isArray(tools) ? tools.length : tools)) add("tools", Array.isArray(tools) ? tools.length : 1);
    if (get(params.tool_choice, "type")) add("tool_choice");
    if (get(params.thread, "type") === "continue") add("thread");
    // A replay without the schema would grade free text against a structured answer.
    if (params.output_format || get(params.output_config, "format")) add("output_format");
    const servers = params.mcp_servers;
    if (Array.isArray(servers) ? servers.length : servers) add("mcp_servers", Array.isArray(servers) ? servers.length : 1);
    blocks(params.system || null);
    for (const message of params.messages || []) blocks(get(message, "content"));
  } catch {
    add("other"); // the request could not be read in full, so the span does not claim to hold all of it
  }
  return Object.fromEntries([...seen].sort(([a], [b]) => (a < b ? -1 : 1)));
}

function identityAttributes(cfg: { agentName?: string; taskId?: string }): Attributes {
  const out: Attributes = {};
  const env = process.env;
  const agent = cfg.agentName || env.AQ_AGENT_NAME || env.K_SERVICE || env.CLOUD_RUN_JOB;
  const runId = env.AQ_RUN_ID || env.CLOUD_RUN_EXECUTION;
  if (agent) out["gen_ai.agent.name"] = agent;
  if (runId) out["aq.run_id"] = runId;
  if (cfg.taskId) out["aq.task_id"] = cfg.taskId;
  return out;
}

function requestAttributes(cfg: Config, params: Obj): Attributes {
  const out: Attributes = { "gen_ai.operation.name": "chat" };
  if (cfg.provider) out["gen_ai.provider.name"] = cfg.provider;
  const geo = params.inference_geo;
  // The first-party API prices a pinned inference region apart.
  const region = cfg.provider === "anthropic" && typeof geo === "string" && geo ? geo : cfg.region;
  if (region) out["cloud.region"] = region;
  if (params.model) out["gen_ai.request.model"] = String(params.model);
  for (const key of ["max_tokens", "temperature", "top_p"]) {
    if (typeof params[key] === "number" && Number.isFinite(params[key])) out[`gen_ai.request.${key}`] = params[key];
  }
  Object.assign(out, identityAttributes(cfg));
  if (cfg.fingerprintAttrs) Object.assign(out, cfg.fingerprintAttrs);
  const recorded = contentAttributes(cfg.redact, {
    system: params.system, messages: params.messages, tools: params.tools,
  });
  Object.assign(out, recorded);
  const leftOut = notRecorded(params, "aq.content.tools_recorded" in recorded);
  // A replay would not send what the model was sent, so the Workbench refuses to replay this request.
  if (Object.keys(leftOut).length) out["aq.content.not_recorded"] = json(leftOut);
  return out;
}

function responseAttributes(cfg: Config, message: unknown): Attributes {
  if (message == null) return {};
  const out: Attributes = {};
  if (get(message, "model")) out["gen_ai.response.model"] = String(get(message, "model"));
  if (get(message, "id")) out["gen_ai.response.id"] = String(get(message, "id"));
  const stop = get(message, "stop_reason");
  if (stop) out["gen_ai.response.finish_reasons"] = [String(stop)];
  const usage = get(message, "usage");
  const geo = get(usage, "inference_geo");
  // Where the request ran, which the first-party price depends on.
  if (cfg.provider === "anthropic" && typeof geo === "string" && GEO.test(geo)) out["cloud.region"] = geo;
  Object.assign(out, usageAttributes(usage));
  Object.assign(out, contentAttributes(cfg.redact, { output: get(message, "content"), stop }));
  return out;
}

function recordException(span: Span, error: unknown, redact?: Redact): void {
  if (!redact) {
    span.recordException(isObj(error) ? error as Exception : String(error));
    return;
  }
  const typeName = error instanceof Error
    ? error.constructor?.name || "Error"
    : isObj(error)
      ? String((error as Obj).constructor?.name ?? "Object")
      : typeof error;
  const attrs: Attributes = { "exception.type": typeName };
  let rawMessage: string;
  let rawStack: string | undefined;
  try {
    rawMessage = error instanceof Error ? error.message : String(error);
    rawStack = error instanceof Error ? error.stack : undefined;
  } catch {
    span.addEvent("exception", attrs);
    return;
  }
  try {
    const message = redact(rawMessage);
    const stack = rawStack !== undefined ? redact(rawStack) : undefined;
    if (message != null) attrs["exception.message"] = message;
    if (stack != null) attrs["exception.stacktrace"] = stack;
  } catch {
    // The customer's redaction failed, so neither the message nor the stacktrace leaves the process.
    span.setAttribute("aq.redaction.failed", true);
  }
  span.addEvent("exception", attrs);
}

interface SpanFailure {
  hasError: boolean;
  error?: unknown;
  errorKind?: string;
}

/**
 * Status OK when Claude finished `answer`: it stopped with `end_turn` or `stop_sequence`.
 *
 * Humax OS reads status OK as delivered. Any other stop reason, such as a tool call or a token limit, leaves the
 * status as it is. So does a stream that ended before `message_stop`. A status that is already set stays.
 */
function setOk(span: Span, answer: unknown): void {
  // The OpenTelemetry API has no way to read a status, but the span of its SDK has one.
  const status = (span as Span & { status?: SpanStatus }).status;
  if (["end_turn", "stop_sequence"].includes(get(answer, "stop_reason")) && !get(answer, "_partial")
      && status?.code === SpanStatusCode.UNSET) {
    span.setStatus({ code: SpanStatusCode.OK });
  }
}

function endSpan(span: Span | undefined, attributes: () => Attributes, failure?: SpanFailure, redact?: Redact,
                 answer?: unknown): void {
  if (!span) return;
  try {
    span.setAttributes(attributes());
    if (failure) {
      if (failure.hasError) {
        const err = failure.error;
        recordException(span, err, redact);
        span.setStatus({
          code: SpanStatusCode.ERROR,
          message: isObj(err) ? String((err as Obj).constructor?.name ?? "Error") : typeof err,
        });
      } else {
        span.setStatus(
          failure.errorKind
            ? { code: SpanStatusCode.ERROR, message: failure.errorKind }
            : { code: SpanStatusCode.ERROR },
        );
      }
    } else {
      setOk(span, answer);
    }
  } catch {
    // The span ends without what could not be read.
  } finally {
    try {
      span.end();
    } catch {
      // Tracing never stops caller code or masks caller exceptions.
    }
  }
}

/** Set on the context while `messages.stream` runs, so the `create` call it makes uses the span of the stream. */
interface Mark {
  owner: Call;
  pending?: Call;
}

/** The span of one model call, from the request to the end of its response. */
class Call {
  private readonly span: Span | undefined;
  private readonly parent: Context;
  private done = false;

  constructor(private readonly cfg: Config, params: Obj) {
    const active = context.active();
    if (isTracingDisabled()) {
      this.parent = active;
      this.span = undefined;
      return;
    }
    const mark = active.getValue(STREAM) as Mark | undefined;
    // A model call made in a handler of a stream is a call of its own. Under the span of the stream
    // the Workbench would count no tokens for it, so it gets the parent of the stream.
    this.parent = mark && mark.owner.span && trace.getSpan(active) === mark.owner.span ? mark.owner.parent : active;
    try {
      this.span = trace.getTracer("aq-sdk-ts.anthropic").startSpan(params.model ? `chat ${params.model}` : "chat",
        { kind: SpanKind.CLIENT, attributes: requestAttributes(cfg, params) }, this.parent);
    } catch {
      this.span = undefined; // tracing never stops a model call
    }
  }

  /** Runs `fn` with our span as the current span, so the SDK's own span nests under it and is counted once. */
  current<T>(fn: () => T, mark?: Mark): T {
    if (!this.span) return fn();
    let ctx: Context;
    try {
      const base = trace.setSpan(context.active(), this.span);
      ctx = mark ? base.setValue(STREAM, mark) : base;
    } catch {
      return fn();
    }
    return context.with(ctx, fn);
  }

  finish(message: unknown): void {
    this.end(message);
  }

  fail(error: unknown, message?: unknown, errorKind?: string): void {
    this.end(message, { hasError: true, error, errorKind });
  }

  failKind(errorKind: string, message?: unknown): void {
    this.end(message, { hasError: false, errorKind });
  }

  /** End the span with its response attributes. A failure to read the response never reaches the caller. */
  private end(message: unknown, failure?: SpanFailure): void {
    if (this.done) return;
    this.done = true;
    endSpan(this.span, () => responseAttributes(this.cfg, message), failure, this.cfg.redact, message);
  }
}

/** The message a raw event stream builds: model, usage, text and tool calls. */
class Accumulator {
  // `_partial` goes when the stream reaches `message_stop`.
  private readonly message: Obj = { content: [], usage: {}, _partial: true };
  private readonly blocks = new Map<number, Obj>();
  private lastBlock: Obj | undefined;
  private nextIndex = 0;
  private chars = 0;

  private take(value: string): string {
    if (!value || this.chars >= MAX_CONTENT_CHARS) return "";
    const room = MAX_CONTENT_CHARS - this.chars;
    const kept = value.length > room ? value.slice(0, room) : value;
    this.chars += kept.length;
    return kept;
  }

  add(event: unknown): void {
    try {
      const kind = get(event, "type");
      if (kind === "message_start") {
        const start = get(event, "message");
        this.message.id = get(start, "id");
        this.message.model = get(start, "model");
        this.message.usage = { ...get(start, "usage") };
      } else if (kind === "content_block_start") {
        const key = count(get(event, "index")) ?? this.nextIndex;
        if (!this.blocks.has(key) && this.blocks.size >= MAX_CONTENT_BLOCKS) return;
        const block: Obj = { ...get(event, "content_block") };
        if (block.type === "text") block.text = this.take(String(block.text || ""));
        else if (block.type === "tool_use" || block.type === "server_tool_use") block._json = "";
        this.blocks.set(key, block);
        this.lastBlock = block;
        if (key >= this.nextIndex) this.nextIndex = key + 1;
      } else if (kind === "content_block_delta") {
        const rawIndex = get(event, "index");
        const index = count(rawIndex);
        const block = index !== undefined ? this.blocks.get(index) : (rawIndex == null ? this.lastBlock : undefined);
        if (!block) return;
        const delta = get(event, "delta");
        if (get(delta, "type") === "text_delta") {
          const piece = this.take(String(delta.text || ""));
          if (piece) block.text = String(block.text || "") + piece;
        } else if (get(delta, "type") === "input_json_delta") {
          const piece = this.take(String(delta.partial_json || ""));
          if (piece) block._json = String(block._json ?? "") + piece;
        }
      } else if (kind === "message_delta") {
        this.message.stop_reason = get(get(event, "delta"), "stop_reason");
        for (const [key, value] of Object.entries(get(event, "usage") ?? {})) {
          if (value != null) this.message.usage[key] = value;
        }
      } else if (kind === "message_stop") {
        delete this.message._partial;
      }
    } catch {
      // An event that cannot be read is left out of the span.
    }
  }

  result(): Obj {
    const content = [...this.blocks.entries()].sort(([a], [b]) => a - b).map(([, block]) => block);
    for (const block of content) {
      if (!("_json" in block)) continue;
      const text = block._json;
      delete block._json;
      try {
        block.input = text ? JSON.parse(text) : block.input;
      } catch {
        block.input = text;
      }
    }
    this.message.content = content;
    return this.message;
  }
}

/** End the span when the caller has read the stream. The stream object stays the same. */
function observe(stream: any, call: Call): void {
  const iterate = stream[Symbol.asyncIterator];
  const seen = new Accumulator();
  const signal = stream?.controller?.signal;
  let observed = false;
  const onAbort = (): void => {
    if (!observed) call.finish(undefined);
  };
  if (signal?.aborted) {
    call.finish(undefined);
    return;
  }
  if (signal && typeof signal.addEventListener === "function") {
    signal.addEventListener("abort", onAbort, { once: true });
  }
  stream[Symbol.asyncIterator] = function (this: unknown) {
    const source = iterate.call(this);
    if (observed) return source;
    observed = true;
    try { signal?.removeEventListener?.("abort", onAbort); } catch { /* ignore */ }
    const iterator = {
      async next(...args: unknown[]) {
        let result;
        try {
          result = await source.next(...args);
        } catch (error) {
          call.fail(error, seen.result());
          throw error;
        }
        if (result.done) call.finish(seen.result());
        else seen.add(result.value);
        return result;
      },
      async return(value?: unknown) {
        // The caller stopped reading early. That ends the span. It is not an error.
        try {
          return (await source.return?.(value)) ?? { done: true, value };
        } finally {
          call.finish(seen.result());
        }
      },
      async throw(error?: unknown) {
        call.fail(error, seen.result());
        if (source.throw) return source.throw(error);
        throw error;
      },
      [Symbol.asyncIterator]: () => iterator,
    };
    return iterator;
  };
}

/** The result of a call: a stream is observed, and any other result ends the span. */
function finished(result: any, call: Call, params: Obj): any {
  if (params.stream === true && typeof result?.[Symbol.asyncIterator] === "function") {
    try {
      observe(result, call);
    } catch {
      call.finish(undefined);
    }
  } else {
    call.finish(result);
  }
  return result;
}

/** Pass-through tap on `_responseProps().response.body` for streamed thread/toolRunner requests. */
function tapSseProps(props: any, call: Call, isSettled: () => boolean): void {
  const body = props?.response?.body;
  if (!body || typeof body.getReader !== "function") {
    if (!isSettled()) call.finish(undefined);
    return;
  }
  const signal = props?.controller?.signal;
  if (signal?.aborted) {
    if (!isSettled()) call.finish(undefined);
    return;
  }
  const desc = Object.getOwnPropertyDescriptor(props.response, "body");
  if (desc && !desc.configurable) {
    if (!isSettled()) call.finish(undefined);
    return;
  }
  let reader: any;
  try {
    reader = body.getReader();
  } catch {
    if (!isSettled()) call.finish(undefined);
    return;
  }
  const acc = new Accumulator(), decoder = new TextDecoder("utf-8");
  let text = "", textDrop = false, isErrEvent = false, sseError: unknown, installed = false, aborted = false, started = false;
  const detachAbort = (): void => {
    try { signal?.removeEventListener?.("abort", onAbort); } catch { /* ignore */ }
  };
  const onAbort = (): void => {
    if (!started) done();
  };
  const parseLine = (line: string): void => {
    if (line.startsWith("event:")) isErrEvent = line.slice(6).trim() === "error";
    else if (line.startsWith("data:")) {
      const raw = line.slice(5).trim();
      if (!raw || raw === "[DONE]") return;
      try {
        const parsed = JSON.parse(raw);
        if (isErrEvent || parsed?.type === "error") sseError = new Error(raw);
        else acc.add(parsed);
      } catch {
        if (isErrEvent) sseError = new Error(raw);
      }
      isErrEvent = false;
    }
  };
  const feed = (chunk?: unknown, flush = false): void => {
    try {
      let piece = "";
      if (typeof chunk === "string") piece = chunk;
      else if (chunk) piece = decoder.decode(chunk as Uint8Array, { stream: !flush });
      else if (flush) {
        try { piece = decoder.decode(); } catch { /* ignore trailing decoder failure */ }
      }
      if (piece) [text, textDrop] = feedLines(text, textDrop, piece, (line) => parseLine(line.replace(/\r$/, "")));
      if (flush) {
        if (!textDrop && text) parseLine(text.replace(/\r$/, ""));
        text = "";
        textDrop = false;
      }
    } catch {
      // Telemetry decoding errors must never break the caller's stream.
    }
  };
  const done = (err?: unknown): void => {
    detachAbort();
    if (aborted || isSettled()) return;
    feed(undefined, true);
    const isAbort = err instanceof Error && err.name === "AbortError";
    const failure = (!isAbort ? err : undefined) ?? sseError;
    if (failure) call.fail(failure, acc.result());
    else call.finish(acc.result());
  };
  const wrapped = new ReadableStream({
    async pull(ctrl) {
      if (!installed || aborted) return;
      if (!started) {
        started = true;
        detachAbort();
      }
      let step: any;
      try {
        step = await reader.read();
      } catch (err) {
        if (!aborted) { done(err); ctrl.error(err); }
        return;
      }
      if (step.done) { done(); ctrl.close(); return; }
      feed(step.value);
      ctrl.enqueue(step.value);
    },
    async cancel(reason) {
      if (!installed || aborted) return;
      try { await reader.cancel(reason); } finally { done(reason); }
    },
  }, { highWaterMark: 0 });
  try {
    Object.defineProperty(props.response, "body", { value: wrapped, configurable: true });
    installed = true;
  } catch {
    aborted = true;
    try { reader.releaseLock(); } catch { /* ignore lock release failure */ }
    if (!isSettled()) call.finish(undefined);
    return;
  }
  if (signal && typeof signal.addEventListener === "function") {
    try {
      if (signal.aborted) onAbort();
      else signal.addEventListener("abort", onAbort, { once: true });
    } catch { /* ignore */ }
  }
}

/**
 * The promise of a call, with the span ended when it settles. The SDK's promise reads the response
 * only when it is awaited, and has `withResponse` and `asResponse`. This keeps both.
 */
function later(
  promise: any,
  call: Call,
  params: Obj,
  isHandled?: () => boolean,
  raw?: { set: boolean; value: any },
): any {
  let settled: Promise<any> | undefined;
  const done = (): boolean => Boolean(settled) || Boolean(isHandled?.());
  const traced = (): Promise<any> => (settled ??= Promise.resolve(promise.then(
    (value: any) => {
      if (!isHandled?.()) finished(raw?.set ? raw.value : value, call, params);
      return value;
    },
    (error: unknown) => {
      if (!isHandled?.()) call.fail(error);
      throw error;
    })));
  return new Proxy(promise, {
    get(target, prop) {
      if (prop === "then") return (onDone?: any, onError?: any) => traced().then(onDone, onError);
      if (prop === "catch") return (onError?: any) => traced().catch(onError);
      if (prop === "finally") return (onEnd?: any) => traced().finally(onEnd);
      const value = Reflect.get(target, prop, target);
      if (typeof value !== "function" || prop === "constructor") return value;
      if (prop === "withResponse" || prop === "parse") return (...args: any[]) => traced().then(() => value.apply(target, args));
      if (prop === "_thenUnwrap") {
        return (transform: any, ...args: any[]) => {
          const slot = raw ?? { set: false, value: undefined };
          const wrapped = typeof transform === "function"
            ? function (this: unknown, data: any, ...rest: any[]) {
                if (!slot.set) {
                  slot.set = true;
                  slot.value = data;
                }
                return transform.call(this, data, ...rest);
              }
            : transform;
          let next: any;
          try {
            next = value.call(target, wrapped, ...args);
          } catch (error) {
            if (!done()) call.fail(error);
            throw error;
          }
          return later(next, call, params, done, slot);
        };
      }
      if (prop === "asResponse") {
        return (...args: any[]) => {
          const response = value.apply(target, args);
          // A raw response is not read here, so the span ends with the request only.
          Promise.resolve(response).then(() => {
            if (!done()) call.finish(undefined);
          }, (error: unknown) => {
            if (!done()) call.fail(error);
          });
          return response;
        };
      }
      if (prop === "_responseProps") {
        return (...args: any[]) => Promise.resolve(value.apply(target, args)).then(
          (props: any) => {
            if (!done() && params.stream === true) tapSseProps(props, call, done);
            return props;
          },
          (error: unknown) => {
            if (!done()) call.fail(error);
            throw error;
          },
        );
      }
      return value.bind(target);
    },
  });
}

/** The Anthropic SDK client class of `client`: its provider and its region, or undefined for another object. */
function kindOf(client: object): [provider?: string, region?: string] | undefined {
  for (let proto = Object.getPrototypeOf(client); proto; proto = Object.getPrototypeOf(proto)) {
    const kind = CLIENTS.get(proto.constructor?.name);
    if (!kind) continue;
    const region = kind[1] ? (client as Obj)[kind[1]] : undefined;
    return [kind[0], typeof region === "string" && region ? region : undefined];
  }
  return undefined;
}

/** The Anthropic SDK client in `obj` or in the fields of a wrapper around it, or undefined. */
function findClient(obj: unknown, depth = 3): object | undefined {
  const seen = new Set<unknown>();
  let level: unknown[] = [obj];
  for (let i = 0; i <= depth; i++) {
    const following: unknown[] = [];
    for (const item of level) {
      if (!isObj(item) || seen.has(item) || Array.isArray(item) || ArrayBuffer.isView(item)) continue;
      seen.add(item);
      try {
        if (kindOf(item)) return item;
        for (const value of Object.values(item)) following.push(value);
      } catch {
        continue;
      }
    }
    level = following;
  }
  return undefined;
}

/** Wrap `messages.create`, `messages.stream`, and `messages.parse` once with tracing. */
function wrapMessages(messages: any, cfg: Config): void {
  if (!messages || typeof messages.create !== "function" || messages[WRAPPED]) return;
  const create = messages.create;
  const stream = messages.stream;
  const parse = messages.parse;
  // Pairs with `STREAM` so synchronous `stream()`/`parse()` -> `create()` calls share a span without a ContextManager.
  let activeMark: Mark | undefined;

  messages.create = function (this: unknown, ...args: any[]) {
    if (isTracingDisabled()) return create.apply(this, args);
    const params: Obj = isObj(args[0]) ? args[0] : {};
    const ctxMark = context.active().getValue(STREAM) as Mark | undefined;
    const mark = ctxMark?.pending ? ctxMark : activeMark;
    const taken = mark?.pending;
    if (mark) mark.pending = undefined;
    const call = taken ?? new Call(cfg, params);
    let result;
    try {
      // A call made by `messages.stream` or `messages.parse` runs inside that outer span once.
      result = taken ? create.apply(this, args) : call.current(() => create.apply(this, args));
    } catch (error) {
      call.fail(error);
      throw error;
    }
    return typeof result?.then === "function" ? later(result, call, params) : finished(result, call, params);
  };

  const wrapHelper = (fn: (...args: any[]) => any, isStream: boolean) => function (this: unknown, ...args: any[]) {
    if (isTracingDisabled()) return fn.apply(this, args);
    const params: Obj = isObj(args[0]) ? args[0] : {};
    const call = new Call(cfg, params);
    const mark: Mark = { owner: call, pending: call };
    const prev = activeMark;
    activeMark = mark;
    let result;
    try {
      result = call.current(() => fn.apply(this, args), mark);
    } catch (error) {
      call.fail(error);
      mark.pending = undefined;
      throw error;
    } finally {
      activeMark = prev;
    }
    const unused = mark.pending;
    mark.pending = undefined;
    if (!unused) {
      // `create` reads the stream and ends the span. Before 0.134 the SDK left that stream unread and open when a
      // `connect` listener threw, so the end of the helper ends the span too. An `error` listener would hide
      // the caller's unhandled rejection.
      try {
        if (isStream && typeof result?.on === "function") result.on("end", () => call.finish(undefined));
      } catch { /* a stream object of the caller's own may refuse the event */ }
      return result;
    }
    const effective = isStream && params.stream !== true ? { ...params, stream: true } : params;
    return typeof result?.then === "function" ? later(result, unused, effective) : finished(result, unused, effective);
  };

  if (typeof stream === "function") messages.stream = wrapHelper(stream, true);
  if (typeof parse === "function") messages.parse = wrapHelper(parse, false);
  messages[WRAPPED] = true;
}

/**
 * Trace `client`'s model calls. Returns the same client.
 *
 * `client` is an `Anthropic`, `AnthropicVertex` or `AnthropicBedrock` client, or your own wrapper with a
 * `messages.create` function. `messages` and `beta.messages` (`create`, `stream`, `parse`) are wrapped, so type
 * checks and `withOptions` keep working. Wrapping twice does nothing.
 */
export function wrapAnthropic<T extends AnthropicLike>(client: T, options: WrapAnthropicOptions = {}): T {
  const messages: any = client?.messages;
  if (typeof messages?.create !== "function") {
    throw new AQError("wrapAnthropic needs an Anthropic SDK client, or a wrapper with a messages.create function.");
  }
  if (isTracingDisabled()) return client;
  const betaMessages: any = client?.beta?.messages;
  const betaNeedsWrap = betaMessages && typeof betaMessages.create === "function" && !betaMessages[WRAPPED];
  if (messages[WRAPPED]) {
    const saved = betaNeedsWrap ? WRAPPED_CONFIG.get(messages) : undefined;
    if (saved) {
      try {
        wrapMessages(betaMessages, saved.cfg);
      } catch {
        // A read-only beta.messages stays untouched without stopping the client.
      }
    }
    return client;
  }
  const snapshot: WrapAnthropicOptions = { ...options };
  if (isObj(snapshot.fingerprint)) {
    const proto = Object.getPrototypeOf(snapshot.fingerprint);
    if (proto === Object.prototype || proto === null) snapshot.fingerprint = { ...snapshot.fingerprint };
  }
  const fingerprintAttrs = snapshot.fingerprint !== undefined ? fingerprintAttributes(snapshot.fingerprint) : undefined;
  const found = findClient(client);
  const [provider, region] = (found && kindOf(found)) || [];
  const cfg: Config = {
    ...snapshot,
    provider: snapshot.provider || provider,
    region: snapshot.region || region,
    fingerprintAttrs,
  };
  wrapMessages(messages, cfg);
  WRAPPED_CONFIG.set(messages, { cfg, snapshot });
  if (betaNeedsWrap) {
    try {
      wrapMessages(betaMessages, cfg);
    } catch {
      // A read-only beta.messages stays untouched without stopping the client.
    }
  }

  const withOptions = client.withOptions;
  if (found === client && typeof withOptions === "function") {
    // A client made with withOptions keeps the wrapper and its settings.
    (client as AnthropicLike).withOptions = function (this: unknown, ...args: any[]) {
      return wrapAnthropic(withOptions.apply(this, args), snapshot);
    };
  }
  return client;
}

// ── Raw HTTP model calls and tool runs ────────────────────────────────────

export interface ModelCallOptions extends Omit<WrapAnthropicOptions, "provider"> {
  /** Model provider attribute. Defaults to `"anthropic"`, the Claude API. Pass `null` to omit it. */
  provider?: string | null;
}

export interface ToolCallOptions {
  /** The `id` of the model's `tool_use` block (`gen_ai.tool.call.id`). */
  callId?: string | null;
  /** Names the agent on the span. Defaults to `AQ_AGENT_NAME`, then to the Cloud Run service or job name. */
  agentName?: string;
  /** The task the agent serves (`aq.task_id`). */
  taskId?: string;
  /**
   * Runs on `arguments`, `result`, `error`, and exception details before they go on the span.
   * Return the text to send, or null to leave it out. If it throws, the span carries no content at all.
   */
  redact?: (text: string) => string | null | undefined;
}

const SSE_MISSING = Symbol("aq.sdk.sse.missing");
const SSE_PREFIXES = ["data:", "event:", "id:", "retry:", ":"];

function errorType(data: unknown): string | undefined {
  if (get(data, "type") !== "error") return undefined;
  const kind = get(get(data, "error"), "type");
  return typeof kind === "string" && BLOCK_KIND.test(kind) ? kind : "error";
}

function toUint8Array(raw: unknown): Uint8Array | undefined {
  if (raw instanceof Uint8Array) return raw;
  if (ArrayBuffer.isView(raw)) return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  return undefined;
}

function normalizeSseInput(raw: unknown): string | Uint8Array | undefined {
  return typeof raw === "string" ? raw : toUint8Array(raw);
}

function decodeSseLine(raw: unknown): string | undefined {
  let text: string;
  if (typeof raw === "string") text = raw;
  else {
    const view = toUint8Array(raw);
    if (!view) return undefined;
    text = new TextDecoder("utf-8").decode(view);
  }
  if (text.endsWith("\r\n")) return text.slice(0, -2);
  if (text.endsWith("\r") || text.endsWith("\n")) return text.slice(0, -1);
  return text;
}

function parseSseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return SSE_MISSING;
  }
}

function startsSseField(item: string | Uint8Array): boolean {
  if (typeof item === "string") return item === "" || SSE_PREFIXES.some((p) => item.startsWith(p));
  if (item.byteLength === 0) return true;
  const head = new TextDecoder("utf-8").decode(item.subarray(0, 8));
  return SSE_PREFIXES.some((p) => head.startsWith(p));
}

function isIncompleteDataLine(item: string | Uint8Array): boolean {
  const text = decodeSseLine(item);
  if (text === undefined || !text.startsWith("data:")) return false;
  const raw = text.slice(5);
  const stripped = (raw.startsWith(" ") ? raw.slice(1) : raw).trim();
  if (!stripped || stripped === "[DONE]") return false;
  return parseSseJson(stripped) === SSE_MISSING;
}

function isCompleteJsonDataLine(item: string | Uint8Array): boolean {
  const text = decodeSseLine(item);
  if (text === undefined || !text.startsWith("data:")) return false;
  const raw = text.slice(5);
  const stripped = (raw.startsWith(" ") ? raw.slice(1) : raw).trim();
  return Boolean(stripped) && stripped !== "[DONE]" && parseSseJson(stripped) !== SSE_MISSING;
}

function hasNewline(item: string | Uint8Array): boolean {
  if (typeof item === "string") return item.includes("\n") || item.includes("\r");
  return item.includes(10) || item.includes(13);
}

function isPromiseLike(value: unknown): value is PromiseLike<unknown> {
  return !!value && typeof (value as { then?: unknown }).then === "function";
}

function toolText(redact: Redact | undefined, key: string, value: unknown): Attributes {
  try {
    const raw = typeof value === "string" ? value : json(value);
    const text = redact ? redact(raw) : raw;
    if (text == null) return {};
    if (text.length > MAX_CONTENT_CHARS) {
      return { [key]: text.slice(0, MAX_CONTENT_CHARS), "aq.content.truncated": true };
    }
    return { [key]: text };
  } catch {
    return { "aq.redaction.failed": true };
  }
}

/** One Messages API call that the agent sends itself. `modelCall` creates one. */
export class ModelCall {
  readonly payload: Record<string, unknown>;
  private readonly internal: Call;
  private message: unknown = undefined;
  private events: Accumulator | null = null;
  private errorKind: string | undefined = undefined;
  private sseBuf = "";
  private sseBufDrop = false;
  private sseDecoder = new TextDecoder("utf-8");
  private sseLastCr = false;
  private sseDataLines: string[] = [];
  private sseDataChars = 0;
  private sseDataDrop = false;
  private sseEventName: string | undefined = undefined;
  private finished = false;

  constructor(cfg: Config, payload: Record<string, unknown>) {
    this.payload = payload;
    this.internal = new Call(cfg, payload);
  }

  /** Record the parsed JSON response of a non-streaming call. */
  response(message: unknown): void {
    try {
      this.sseBuf = "";
      this.sseBufDrop = false;
      this.sseDecoder = new TextDecoder("utf-8");
      this.sseLastCr = false;
      this.resetSseData();
      this.sseEventName = undefined;
      this.events = null;
      this.message = message;
      this.errorKind = errorType(message);
    } catch {
      // Tracing never stops a model call.
    }
  }

  /** Record one parsed `data:` event object of a streamed answer. `message_start` starts the answer again. */
  event(data: unknown): void {
    try {
      if (!this.events || get(data, "type") === "message_start") {
        this.events = new Accumulator();
        this.errorKind = undefined;
        this.message = undefined;
      }
      this.errorKind = errorType(data) ?? this.errorKind;
      this.events.add(data);
    } catch {
      // Tracing never stops a model call.
    }
  }

  private dispatchSseObject(event: Obj): void {
    if (this.sseEventName === "error" && errorType(event) === undefined) {
      const rawKind = get(event, "type") ?? get(get(event, "error"), "type");
      const kind = typeof rawKind === "string" && BLOCK_KIND.test(rawKind) ? rawKind : "error";
      this.event(event);
      if (this.errorKind === undefined) this.errorKind = kind;
    } else {
      this.event(event);
    }
    this.sseEventName = undefined;
  }

  private resetSseData(): void {
    this.sseDataLines = [];
    this.sseDataChars = 0;
    this.sseDataDrop = false;
  }

  private flushSseData(): void {
    const lines = this.sseDataLines;
    const dropped = this.sseDataDrop;
    this.resetSseData();
    if (dropped || !lines.length) return;
    const joined = lines.join("\n").trim();
    if (!joined || joined === "[DONE]") return;
    const parsed = parseSseJson(joined);
    if (parsed !== SSE_MISSING && isObj(parsed) && !Array.isArray(parsed)) {
      this.dispatchSseObject(parsed);
    }
  }

  private flushSse(): void {
    const tail = this.sseDecoder.decode();
    if (tail) {
      const normalized = tail.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
      [this.sseBuf, this.sseBufDrop] = feedLines(this.sseBuf, this.sseBufDrop, normalized, (line) => this.sseLine(line));
    }
    const rest = this.sseBuf;
    const dropped = this.sseBufDrop;
    this.sseBuf = "";
    this.sseBufDrop = false;
    this.sseLastCr = false;
    if (!dropped && rest) this.sseLine(rest);
    this.flushSseData();
    this.sseEventName = undefined;
  }

  /** Parse one SSE line (`string` or `Uint8Array`), ignoring comments, blanks, `[DONE]`, and invalid JSON. */
  sseLine(line: string | Uint8Array): void {
    try {
      const text = decodeSseLine(line);
      if (text === undefined || text.startsWith(":")) return;
      if (text.startsWith("event:")) {
        this.flushSseData();
        this.sseEventName = text.slice(6).trim() || undefined;
        return;
      }
      if (text.startsWith("data:")) {
        const raw = text.slice(5);
        const piece = raw.startsWith(" ") ? raw.slice(1) : raw;
        if (piece.length > MAX_CONTENT_CHARS) {
          this.resetSseData();
          this.sseDataDrop = true;
          return;
        }
        const stripped = piece.trim();
        if (stripped === "[DONE]") {
          this.resetSseData();
          this.sseEventName = undefined;
          return;
        }
        if (!stripped) return;
        const single = parseSseJson(stripped);
        if (single !== SSE_MISSING) {
          this.flushSseData();
          if (isObj(single) && !Array.isArray(single)) this.dispatchSseObject(single);
          return;
        }
        if (this.sseDataDrop) return;
        const added = piece.length + (this.sseDataLines.length ? 1 : 0);
        if (this.sseDataChars + added > MAX_CONTENT_CHARS) {
          this.resetSseData();
          this.sseDataDrop = true;
          return;
        }
        this.sseDataLines.push(piece);
        this.sseDataChars += added;
        return;
      }
      if (text === "") {
        this.flushSseData();
        this.sseEventName = undefined;
      }
    } catch {
      // Tracing never stops a model call.
    }
  }

  /** Feed a raw `string` or `Uint8Array` chunk from an SSE stream using an incremental line buffer. */
  sseChunk(chunk: string | Uint8Array): void {
    try {
      let text: string;
      if (typeof chunk === "string") {
        text = this.sseDecoder.decode() + chunk;
      } else {
        const view = toUint8Array(chunk);
        if (!view) return;
        text = this.sseDecoder.decode(view, { stream: true });
      }
      if (!text) return;
      if (this.sseLastCr && text.startsWith("\n")) {
        text = text.slice(1);
        if (!text) {
          this.sseLastCr = false;
          return;
        }
      }
      this.sseLastCr = text.endsWith("\r");
      const normalized = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
      [this.sseBuf, this.sseBufDrop] = feedLines(this.sseBuf, this.sseBufDrop, normalized, (line) => this.sseLine(line));
    } catch {
      // Tracing never stops a model call.
    }
  }

  private makeSseFeeder(): { push: (raw: unknown) => void; finish: () => void } {
    let inChunks = Boolean(this.sseBuf) || this.sseBufDrop;
    let inLines = false;
    let pending: string | Uint8Array | undefined;
    let sawBlank = false;
    let deferred: Array<string | Uint8Array> | undefined;
    let deferredSize = 0;
    const itemLen = (item: string | Uint8Array): number => (typeof item === "string" ? item.length : item.byteLength);
    const takeDeferred = (): Array<string | Uint8Array> => {
      const items = deferred ?? [];
      deferred = undefined;
      deferredSize = 0;
      return items;
    };
    const replayAsChunks = (): void => {
      inChunks = true;
      sawBlank = false;
      for (const entry of takeDeferred()) if (entry.length > 0) this.sseChunk(entry);
    };
    const flushDeferredAsLines = (): void => {
      inLines = true;
      for (const entry of takeDeferred()) this.sseLine(entry);
    };
    const queueLineItem = (item: string | Uint8Array): void => {
      if (!isIncompleteDataLine(item) && isCompleteJsonDataLine(item)) {
        this.sseLine(item);
        pending = undefined;
      } else {
        pending = item;
      }
    };
    const flushPendingLine = (): void => {
      this.sseLine(pending!);
      if (sawBlank) {
        this.sseLine("");
        sawBlank = false;
      }
    };
    return {
      push: (raw: unknown): void => {
        try {
          const item = normalizeSseInput(raw);
          if (item === undefined) return;
          if (inChunks) {
            this.sseChunk(item);
            return;
          }
          if (deferred !== undefined) {
            if (hasNewline(item) || (item.length > 0 && !startsSseField(item))) {
              replayAsChunks();
              if (item.length > 0) this.sseChunk(item);
              return;
            }
            if (item.length === 0) {
              deferred.push("");
              deferredSize += 1;
              if (deferredSize > MAX_CONTENT_CHARS) flushDeferredAsLines();
              return;
            }
            const len = itemLen(item);
            if (isCompleteJsonDataLine(item) || deferredSize + len > MAX_CONTENT_CHARS) {
              flushDeferredAsLines();
              queueLineItem(item);
              return;
            }
            deferred.push(item);
            deferredSize += len;
            return;
          }
          if (item.length === 0) {
            if (pending !== undefined || this.sseDataLines.length > 0 || this.sseEventName !== undefined || this.sseDataDrop) {
              sawBlank = true;
            }
            return;
          }
          if (hasNewline(item)) {
            if (pending !== undefined) {
              if (startsSseField(item) && !isIncompleteDataLine(pending)) {
                this.sseLine(pending);
                if (sawBlank) this.sseLine("");
              } else {
                this.sseChunk(pending);
              }
              pending = undefined;
              sawBlank = false;
            } else if (sawBlank) {
              if (startsSseField(item)) this.sseLine("");
              sawBlank = false;
            }
            inChunks = true;
            this.sseChunk(item);
          } else if (pending === undefined) {
            if (sawBlank) {
              if (startsSseField(item)) this.sseLine("");
              sawBlank = false;
            }
            queueLineItem(item);
          } else {
            const pendingField = startsSseField(pending) && pending.length > 0;
            const itemField = startsSseField(item);
            const pendingIncomplete = pendingField && isIncompleteDataLine(pending);
            if ((itemField && (inLines || !pendingIncomplete)) || !pendingField) {
              if (pendingField && itemField && !pendingIncomplete) inLines = true;
              flushPendingLine();
              queueLineItem(item);
            } else if (itemField) {
              const len = itemLen(pending) + itemLen(item) + (sawBlank ? 1 : 0);
              if (isCompleteJsonDataLine(item) || len > MAX_CONTENT_CHARS) {
                inLines = true;
                flushPendingLine();
                queueLineItem(item);
              } else {
                deferred = sawBlank ? [pending, "", item] : [pending, item];
                deferredSize = len;
                pending = undefined;
                sawBlank = false;
              }
            } else {
              sawBlank = false;
              inChunks = true;
              this.sseChunk(pending);
              pending = undefined;
              this.sseChunk(item);
            }
          }
        } catch {
          // Tracing never stops a model call.
        }
      },
      finish: (): void => {
        try {
          if (deferred !== undefined) {
            const dec = new TextDecoder("utf-8");
            let joined = "";
            for (const entry of deferred) {
              if (entry.length === 0) continue;
              joined += typeof entry === "string" ? entry : dec.decode(entry, { stream: true });
            }
            joined += dec.decode();
            if (isCompleteJsonDataLine(joined)) replayAsChunks();
            else flushDeferredAsLines();
          }
          if (pending !== undefined) this.sseLine(pending);
          if (sawBlank) this.sseLine("");
          if (inChunks) this.flushSse();
        } catch {
          // Tracing never stops a model call.
        }
      },
    };
  }

  /** Feed SSE lines, raw chunks, an iterable, an async iterable, or a `ReadableStream`. */
  feedSse(lines: string | Uint8Array | Iterable<string | Uint8Array>): void;
  feedSse(lines: AsyncIterable<string | Uint8Array> | ReadableStream<Uint8Array> | ReadableStream<string>
    | null | undefined): Promise<void>;
  feedSse(lines: string | Uint8Array | Iterable<string | Uint8Array> | AsyncIterable<string | Uint8Array>
    | ReadableStream<Uint8Array> | ReadableStream<string> | null | undefined): void | Promise<void>;
  feedSse(lines: string | Uint8Array | Iterable<string | Uint8Array> | AsyncIterable<string | Uint8Array>
    | ReadableStream<Uint8Array> | ReadableStream<string> | null | undefined): void | Promise<void> {
    if (lines == null) return Promise.resolve();
    const direct = normalizeSseInput(lines);
    if (direct !== undefined) {
      this.sseChunk(direct);
      this.flushSse();
      return;
    }
    if (typeof (lines as AsyncIterable<unknown>)[Symbol.asyncIterator] === "function") {
      return (async () => {
        const feeder = this.makeSseFeeder();
        try {
          for await (const item of lines as AsyncIterable<unknown>) feeder.push(item);
        } finally {
          feeder.finish();
        }
      })();
    }
    if (typeof (lines as ReadableStream<unknown>).getReader === "function") {
      return (async () => {
        const feeder = this.makeSseFeeder();
        const reader = (lines as ReadableStream<unknown>).getReader();
        try {
          while (true) {
            const step = await reader.read();
            if (step.done) break;
            feeder.push(step.value);
          }
        } finally {
          reader.releaseLock();
          feeder.finish();
        }
      })();
    }
    if (typeof (lines as Iterable<unknown>)[Symbol.iterator] === "function") {
      const feeder = this.makeSseFeeder();
      try {
        for (const item of lines as Iterable<unknown>) feeder.push(item);
      } finally {
        feeder.finish();
      }
    }
  }

  /** @internal */
  current<T>(fn: () => T): T {
    return this.internal.current(fn);
  }

  /** End the span. Passing `undefined` ends cleanly; passing an error records a failure. */
  end(error?: unknown): void {
    if (error !== undefined) {
      this.endWithError(error);
      return;
    }
    if (this.finished) return;
    this.finished = true;
    try {
      this.flushSse();
      const body = this.events ? this.events.result() : this.message;
      if (this.errorKind !== undefined) this.internal.failKind(this.errorKind, body);
      else this.internal.finish(body);
    } catch {
      // Tracing never stops a model call.
    }
  }

  /** @internal */
  endWithError(error: unknown): void {
    if (this.finished) return;
    this.finished = true;
    try {
      this.flushSse();
      const body = this.events ? this.events.result() : this.message;
      this.internal.fail(error, body, this.errorKind);
    } catch {
      // Tracing never stops a model call.
    }
  }
}

/** One tool run (`execute_tool <name>`). `toolCall` creates one. */
export class ToolCall {
  private readonly span: Span | undefined;
  private readonly redact: Redact | undefined;
  private resultValue: unknown = undefined;
  private errorText: string | undefined = undefined;
  private finished = false;

  constructor(name: string, args: unknown, options: ToolCallOptions = {}) {
    this.redact = options.redact;
    if (isTracingDisabled()) {
      this.span = undefined;
      return;
    }
    try {
      const toolName = String(name);
      const attrs: Attributes = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": toolName,
        ...identityAttributes(options),
        ...toolText(options.redact, "gen_ai.tool.call.arguments", args),
      };
      if (options.callId) attrs["gen_ai.tool.call.id"] = String(options.callId);
      this.span = trace.getTracer("aq-sdk-ts.anthropic").startSpan(`execute_tool ${toolName}`,
        { kind: SpanKind.INTERNAL, attributes: attrs });
    } catch {
      this.span = undefined;
    }
  }

  /** Record what the tool returned. Pass `error` (string or `{ error }`) to mark a returned failure. */
  result(value: unknown, errorOrOptions?: string | { error?: string | null } | null): void {
    this.resultValue = value;
    try {
      if (typeof errorOrOptions === "string") this.errorText = errorOrOptions;
      else if (isObj(errorOrOptions) && errorOrOptions.error != null) this.errorText = safeString(errorOrOptions.error);
      else this.errorText = undefined;
    } catch {
      this.errorText = undefined;
    }
  }

  /** @internal */
  current<T>(fn: () => T): T {
    if (!this.span) return fn();
    let ctx: Context;
    try {
      ctx = trace.setSpan(context.active(), this.span);
    } catch {
      return fn();
    }
    return context.with(ctx, fn);
  }

  /** End the span. Passing `undefined` ends cleanly; passing an error records a failure. */
  end(error?: unknown): void {
    if (error !== undefined) {
      this.endWithError(error);
      return;
    }
    this.finishSpan(false, undefined);
  }

  /** @internal */
  endWithError(error: unknown): void {
    this.finishSpan(true, error);
  }

  private finishSpan(hasThrown: boolean, thrownError: unknown): void {
    if (this.finished) return;
    this.finished = true;
    if (!this.span) return;
    try {
      const errorAttrs = this.errorText === undefined ? {} : toolText(this.redact, "error", this.errorText);
      const redactedError = this.errorText === undefined
        ? undefined
        : (typeof errorAttrs.error === "string" ? errorAttrs.error : "");
      const value = this.resultValue;
      const failure: SpanFailure | undefined = hasThrown
        ? { hasError: true, error: thrownError }
        : redactedError !== undefined
          ? { hasError: false, errorKind: redactedError }
          : undefined;
      endSpan(this.span, () => {
        const out: Attributes = value != null ? toolText(this.redact, "gen_ai.tool.call.result", value) : {};
        if (errorAttrs["aq.redaction.failed"]) out["aq.redaction.failed"] = true;
        return out;
      }, failure, this.redact);
    } catch {
      // Tracing never stops a tool run or masks caller errors.
    }
  }
}

function runWithCall<H extends { current: <R>(fn: () => R) => R; end: () => void; endWithError: (err: unknown) => void }, T>(
  handle: H,
  fn: (handle: H) => T,
): T {
  let out: T;
  try {
    out = handle.current(() => fn(handle));
  } catch (err) {
    handle.endWithError(err);
    throw err;
  }
  if (isPromiseLike(out)) {
    return Promise.resolve(out).then(
      (value) => {
        handle.end();
        return value;
      },
      (err: unknown) => {
        handle.endWithError(err);
        throw err;
      },
    ) as T;
  }
  handle.end();
  return out;
}

/**
 * Trace one Messages API call sent without the Anthropic SDK (for example over `fetch`).
 *
 * `provider` defaults to `"anthropic"`. Inside `fn`, call `call.response(json)` for buffered
 * JSON or `call.event(data)` / `call.sseLine(line)` / `call.feedSse(stream)` for SSE streams.
 */
export function modelCall<T>(payload: Record<string, unknown>, fn: (call: ModelCall) => T): T;
export function modelCall<T>(payload: Record<string, unknown>, options: ModelCallOptions, fn: (call: ModelCall) => T): T;
export function modelCall(payload: Record<string, unknown>, options?: ModelCallOptions): ModelCall;
export function modelCall<T>(
  payload: Record<string, unknown>,
  optionsOrFn?: ModelCallOptions | ((call: ModelCall) => T),
  maybeFn?: (call: ModelCall) => T,
): T | ModelCall {
  const fn = typeof optionsOrFn === "function" ? optionsOrFn : maybeFn;
  const options = typeof optionsOrFn === "function" ? {} : (optionsOrFn ?? {});
  const fingerprintAttrs = options.fingerprint !== undefined ? fingerprintAttributes(options.fingerprint) : undefined;
  const cfg: Config = {
    agentName: options.agentName,
    taskId: options.taskId,
    redact: options.redact,
    provider: options.provider === undefined ? "anthropic" : (options.provider || undefined),
    region: options.region,
    fingerprint: options.fingerprint,
    fingerprintAttrs,
  };
  const call = new ModelCall(cfg, payload);
  return fn ? runWithCall(call, fn) : call;
}

/**
 * Trace one tool execution (`execute_tool <name>`).
 *
 * Inside `fn`, call `tool.result(output)` (or `tool.result(output, error)` for a tool that returns
 * its own error). Open next to `modelCall`, not inside it, so steps sit side-by-side under the agent span.
 */
export function toolCall<T>(name: string, args: unknown, fn: (tool: ToolCall) => T): T;
export function toolCall<T>(name: string, args: unknown, options: ToolCallOptions, fn: (tool: ToolCall) => T): T;
export function toolCall(name: string, args: unknown, options?: ToolCallOptions): ToolCall;
export function toolCall<T>(
  name: string,
  args: unknown,
  optionsOrFn?: ToolCallOptions | ((tool: ToolCall) => T),
  maybeFn?: (tool: ToolCall) => T,
): T | ToolCall {
  const fn = typeof optionsOrFn === "function" ? optionsOrFn : maybeFn;
  const options = typeof optionsOrFn === "function" ? {} : (optionsOrFn ?? {});
  const tool = new ToolCall(name, args, options);
  return fn ? runWithCall(tool, fn) : tool;
}
