/**
 * Send spans to AQ over OpenTelemetry, and add your own spans.
 *
 * `setup` points an OTLP exporter at `<endpoint>/v1/otel/v1/traces` with the
 * API key. If your program already registered an OpenTelemetry tracer
 * provider, the exporter is added to it. Otherwise a new provider is
 * registered. Traces map to a connected agent by `service.name`, which is the
 * `project` you pass to `init`.
 */
import { AsyncLocalStorage } from "node:async_hooks";

import {
  INVALID_SPAN_CONTEXT, SpanStatusCode, trace, type Attributes, type AttributeValue, type Context, type Span,
  type Tracer,
} from "@opentelemetry/api";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { resourceFromAttributes } from "@opentelemetry/resources";
import {
  BatchSpanProcessor, type ReadableSpan, type SpanExporter, type SpanProcessor,
} from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

import { assertSafeEndpoint, ENV_ONLY_OWN_SPANS, envFlag, isTracingDisabled, type Config } from "./config.js";
import { AQError } from "./errors.js";

export const TRACES_PATH = "/v1/otel/v1/traces";
const TRACER_NAME = "aq-sdk-ts";
const NOOP_SPAN: Span = trace.wrapSpanContext(INVALID_SPAN_CONTEXT);
const NOOP_SPAN_PROCESSOR: SpanProcessor = {
  onStart() {},
  onEnd() {},
  forceFlush() { return Promise.resolve(); },
  shutdown() { return Promise.resolve(); },
};

/** The parts of an SDK tracer provider this module uses. */
interface FlushableProvider {
  forceFlush(): Promise<void>;
  addSpanProcessor?: (processor: SpanProcessor) => void;
  _activeSpanProcessor?: { _spanProcessors?: SpanProcessor[] };
}

/** The sends that have not finished. `forceFlush` does not wait for one that began before it. */
const sending = new Set<Promise<boolean>>();

/** Gets a text and returns the text to send, or null to leave it out. */
export type Redact = (text: string) => string | null | undefined;

const ERROR_TEXTS = ["exception.message", "exception.stacktrace"];
let redact: Redact | null = null; // Set by `init`. Read when spans leave, so it covers the spans that wait.

/** Pass the error texts of every span through `next` before the span leaves for Humax OS. Null sends them raw. */
export function setRedact(next: Redact | null | undefined): void {
  if (next != null && typeof next !== "function") {
    throw new AQError("redact must be a function from text to text or null.",
      "Pass redact: myFunction to init(), or leave it out.");
  }
  redact = next ?? null;
}

/** The tracer names of this SDK. A name with a dot after one of these is ours too. */
const OWN_SCOPES = [TRACER_NAME];
let onlyOwn: boolean | null = null; // Set by `init`. Null: the environment variable decides.

/** True sends only the spans that this SDK and its helpers make. False sends every span of the process. */
export function setOnlyOwnSpans(value: boolean): void {
  onlyOwn = value;
}

/** Whether `span` may go to Humax OS. With the option on, a span whose scope cannot be read may not. */
function maySend(span: ReadableSpan): boolean {
  if (!(onlyOwn ?? envFlag(ENV_ONLY_OWN_SPANS))) return true;
  try {
    const name: unknown = span.instrumentationScope.name;
    return typeof name === "string" && OWN_SCOPES.some((own) => `${name}.`.startsWith(`${own}.`));
  } catch {
    return false;
  }
}

/**
 * `span` with its ERROR status text and the message and stack trace of its exceptions through `mask`. A text for
 * which `mask` returns null is left out, and the status then names the type of the exception. When `mask` fails,
 * all of them are left out and `aq.redaction.failed` says so. The span itself stays as it is, because every
 * exporter of the tracer provider gets the same object.
 */
function redacted(span: ReadableSpan, mask: Redact): ReadableSpan {
  const text = span.status.code === SpanStatusCode.ERROR ? span.status.message : undefined;
  if (!text && !span.events.some((event) => ERROR_TEXTS.some((key) => key in (event.attributes ?? {})))) return span;

  const clean = (raw: unknown): string | null => {
    const out: unknown = mask(String(raw));
    if (out === null || out === undefined || typeof out === "string") return out ?? null;
    void Promise.resolve(out).catch(() => {}); // An async function that fails must not end the process.
    throw new TypeError("redact did not return text or null");
  };
  const rebuild = (through: (raw: unknown) => string | null): Pick<ReadableSpan, "events" | "status"> => {
    let kind: AttributeValue | undefined;
    const events = span.events.map((event) => {
      const attributes = { ...event.attributes };
      kind = attributes["exception.type"] ?? kind;
      for (const key of ERROR_TEXTS) {
        if (!(key in attributes)) continue;
        const value = through(attributes[key]);
        if (value === null) delete attributes[key];
        else attributes[key] = value;
      }
      return { ...event, attributes };
    });
    if (!text) return { events, status: span.status };
    const message = through(text) ?? (kind === undefined ? undefined : String(kind));
    return { events, status: { code: SpanStatusCode.ERROR, message } };
  };

  let changed: Pick<ReadableSpan, "events" | "status" | "attributes">;
  try {
    changed = { ...rebuild(clean), attributes: span.attributes };
  } catch {
    // The customer's function failed, so none of the texts leaves the process.
    changed = { ...rebuild(() => null), attributes: { ...span.attributes, "aq.redaction.failed": true } };
  }
  return {
    name: span.name,
    kind: span.kind,
    spanContext: () => span.spanContext(),
    parentSpanContext: span.parentSpanContext,
    startTime: span.startTime,
    endTime: span.endTime,
    links: span.links,
    duration: span.duration,
    ended: span.ended,
    resource: span.resource,
    instrumentationScope: span.instrumentationScope,
    droppedAttributesCount: span.droppedAttributesCount,
    droppedEventsCount: span.droppedEventsCount,
    droppedLinksCount: span.droppedLinksCount,
    ...changed,
  };
}

class KillSwitchSpanExporter implements SpanExporter {
  private readonly inner: SpanExporter;

  constructor(inner: SpanExporter) {
    this.inner = inner;
  }

  export(spans: ReadableSpan[], resultCallback: Parameters<SpanExporter["export"]>[1]): void {
    if (isTracingDisabled()) {
      resultCallback({ code: 0 });
      return;
    }
    let finished!: (sent: boolean) => void;
    const send = new Promise<boolean>((resolve) => { finished = resolve; });
    sending.add(send);
    void send.then(() => sending.delete(send));
    try {
      const clean = redact;
      this.inner.export(clean ? spans.map((span) => redacted(span, clean)) : spans, (result) => {
        finished(result.code === 0);
        resultCallback(result);
      });
    } catch (err) {
      finished(false);
      throw err;
    }
  }

  shutdown(): Promise<void> {
    return this.inner.shutdown();
  }

  forceFlush(): Promise<void> {
    if (isTracingDisabled()) return Promise.resolve();
    return this.inner.forceFlush ? this.inner.forceFlush() : Promise.resolve();
  }
}

class DelegatingSpanProcessor implements SpanProcessor {
  private inner: SpanProcessor | null;

  constructor(inner: SpanProcessor | null) {
    this.inner = inner;
  }

  onStart(started: Parameters<SpanProcessor["onStart"]>[0], parentContext: Context): void {
    if (isTracingDisabled()) return;
    this.inner?.onStart(started, parentContext);
  }

  onEnd(ended: ReadableSpan): void {
    if (isTracingDisabled() || !maySend(ended)) return;
    this.inner?.onEnd(ended);
  }

  forceFlush(): Promise<void> {
    if (isTracingDisabled()) return Promise.resolve();
    return this.inner ? this.inner.forceFlush() : Promise.resolve();
  }

  shutdown(): Promise<void> {
    const prev = this.inner;
    this.inner = null;
    return prev ? prev.shutdown() : Promise.resolve();
  }

  get active(): boolean {
    return this.inner !== null;
  }

  swap(next: SpanProcessor | null): SpanProcessor | null {
    const prev = this.inner;
    this.inner = next;
    return prev;
  }
}

let delegates = new WeakMap<FlushableProvider, DelegatingSpanProcessor>();
let provider: FlushableProvider | null = null;
let activeMarker: string | null = null;
let exitHook = false;

function shutdownQuietly(processor: SpanProcessor | null): void {
  if (!processor) return;
  try {
    void Promise.resolve(processor.shutdown()).catch(() => {});
  } catch {
    // Best-effort cleanup of a detached or replaced processor.
  }
}

/** A span processor that sends spans to AQ. Use it when you build your own tracer provider. */
export function spanProcessor(config: Config): SpanProcessor {
  const endpoint = typeof config.endpoint === "string" ? config.endpoint.replace(/\/+$/, "") : "";
  assertSafeEndpoint(endpoint);
  if (isTracingDisabled()) return NOOP_SPAN_PROCESSOR;
  const exporter = new KillSwitchSpanExporter(new OTLPTraceExporter({
    url: endpoint + TRACES_PATH,
    headers: { Authorization: `Bearer ${config.apiKey}` },
  }));
  return new DelegatingSpanProcessor(new BatchSpanProcessor(exporter));
}

function registered(): FlushableProvider | null {
  const global = trace.getTracerProvider() as unknown as { getDelegate?: () => unknown };
  const delegate = (typeof global.getDelegate === "function" ? global.getDelegate() : global) as FlushableProvider;
  return delegate && typeof delegate.forceFlush === "function" ? delegate : null;
}

function addTo(existing: FlushableProvider, processor: SpanProcessor): void {
  if (typeof existing.addSpanProcessor === "function") {
    existing.addSpanProcessor(processor);
    return;
  }
  const list = existing._activeSpanProcessor?._spanProcessors;
  if (Array.isArray(list)) {
    list.push(processor);
    return;
  }
  throw new AQError("Your program already set up an OpenTelemetry tracer provider, and the AQ exporter cannot be added to it.",
    "Add aq.spanProcessor(config) to the spanProcessors of your provider, and call init with traces: false.");
}

/**
 * Install or replace the exporter for `config`'s endpoint and key. Returns the provider that carries it.
 * Note: OpenTelemetry's global tracer provider keeps its initial `service.name` resource if `project` changes later.
 */
export function setup(config: Config): FlushableProvider | null {
  if (isTracingDisabled()) {
    const prev = provider ? delegates.get(provider)?.swap(null) ?? null : null;
    provider = null;
    activeMarker = null;
    shutdownQuietly(prev);
    return null;
  }
  const endpoint = typeof config.endpoint === "string" ? config.endpoint.replace(/\/+$/, "") : "";
  const marker = `${endpoint}\u0000${config.apiKey}`;
  const existing = registered();
  if (provider !== null && existing === provider && activeMarker === marker && delegates.get(provider)?.active) {
    return provider;
  }
  const next = spanProcessor(config);
  const detached: SpanProcessor[] = [];
  let target: FlushableProvider;
  if (existing) {
    let slot = delegates.get(existing);
    if (!slot) {
      slot = new DelegatingSpanProcessor(next);
      try {
        addTo(existing, slot);
      } catch (err) {
        shutdownQuietly(next);
        throw err;
      }
      delegates.set(existing, slot);
    } else {
      const prev = slot.swap(next);
      if (prev) detached.push(prev);
    }
    target = existing;
  } else {
    const slot = new DelegatingSpanProcessor(next);
    try {
      const created = new NodeTracerProvider({
        resource: resourceFromAttributes(config.project ? { "service.name": config.project } : {}),
        spanProcessors: [slot],
      });
      created.register();
      target = created as unknown as FlushableProvider;
    } catch (err) {
      shutdownQuietly(next);
      throw err;
    }
    delegates.set(target, slot);
  }
  if (provider !== null && provider !== target) {
    const old = delegates.get(provider)?.swap(null) ?? null;
    if (old) detached.push(old);
  }
  provider = target;
  activeMarker = marker;
  for (const p of detached) shutdownQuietly(p);
  if (!exitHook) {
    exitHook = true;
    process.once("beforeExit", () => {
      void flush();
    });
  }
  return provider;
}

/** Detach and shut down the active span processor. */
export async function shutdown(): Promise<void> {
  const prev = provider ? delegates.get(provider)?.swap(null) ?? null : null;
  provider = null;
  activeMarker = null;
  if (prev) await prev.shutdown();
}

/** Forget what `setup` installed. For tests. */
export function resetTracing(): void {
  const prev = provider ? delegates.get(provider)?.swap(null) ?? null : null;
  delegates = new WeakMap();
  sending.clear();
  redact = null;
  onlyOwn = null;
  provider = null;
  activeMarker = null;
  shutdownQuietly(prev);
}

async function sendWaiting(target: FlushableProvider): Promise<boolean> {
  const underWay = [...sending];
  try {
    await target.forceFlush();
    return (await Promise.all(underWay)).every(Boolean);
  } catch {
    return false;
  }
}

const DEFAULT_FLUSH_MS = 10_000;
const LONGEST_TIMER_MS = 2 ** 31 - 1;

/**
 * Send the spans that are still waiting, and wait for that no longer than `timeoutMs`. Await it before a short
 * script ends.
 *
 * True means that every one of them was sent. False means that some were not: the time ran out, and the send goes on
 * in the background, or Humax OS refused them or could not be reached. It never rejects.
 */
export async function flush(timeoutMs = DEFAULT_FLUSH_MS): Promise<boolean> {
  if (isTracingDisabled() || provider === null) return true;
  // `process.on("SIGTERM", humax.flush)` passes the name of the signal.
  const limit = typeof timeoutMs === "number" && !Number.isNaN(timeoutMs) ? timeoutMs : DEFAULT_FLUSH_MS;
  let timer: NodeJS.Timeout | undefined;
  const late = new Promise<boolean>((resolve) => {
    timer = setTimeout(() => resolve(false), Math.min(limit, LONGEST_TIMER_MS));
    timer.unref();
  });
  const sent = await Promise.race([sendWaiting(provider), late]);
  clearTimeout(timer);
  return sent;
}

function tracer(): Tracer {
  return trace.getTracer(TRACER_NAME);
}

export function safeString(value: unknown): string {
  try {
    return String(value);
  } catch {
    return "[unstringifiable]";
  }
}

function attribute(value: unknown): AttributeValue {
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") return value;
  if (value === null || value === undefined) return String(value);
  try {
    return typeof value === "object" ? JSON.stringify(value) ?? safeString(value) : safeString(value);
  } catch {
    return safeString(value);
  }
}

/** Turn any values into OpenTelemetry attributes. Values that are not text, numbers or booleans become text. */
export function toAttributes(values: Record<string, unknown> = {}): Attributes {
  const out: Attributes = {};
  if (!values || typeof values !== "object") return out;
  let keys: string[];
  try {
    keys = Object.keys(values);
  } catch {
    return out;
  }
  for (const key of keys) {
    try {
      out[key] = attribute(values[key]);
    } catch {
      out[key] = "[unstringifiable]";
    }
  }
  return out;
}

function failed(current: Span, err: unknown): void {
  let error: Error;
  try {
    error = err instanceof Error ? err : new Error(safeString(err));
  } catch {
    error = new Error("[unstringifiable]");
  }
  let message = "[unstringifiable]";
  try {
    message = safeString(error.message);
  } catch {
    // Keep fallback when reading error.message throws.
  }
  try {
    current.recordException(error);
  } catch {
    // Recording telemetry must never mask the caller's exception or skip setStatus.
  }
  try {
    current.setStatus({ code: SpanStatusCode.ERROR, message });
  } catch {
    // Recording telemetry must never mask the caller's exception.
  }
}

function endQuietly(current: Span): void {
  try {
    current.end();
  } catch {
    // Ending a span must never break caller code or mask caller exceptions.
  }
}

function isPromiseLike(value: unknown): value is PromiseLike<unknown> {
  return !!value && typeof (value as { then?: unknown }).then === "function";
}

/** Whether the block of an open span went wrong: it threw, ended with ERROR, recorded an exception, or holds such a span. */
interface Block {
  failed: boolean;
}

const blocks = new AsyncLocalStorage<Block>();

/** Status OK for a block that ended normally, unless it set a status, went wrong as above, or ended the span itself. */
function settle(current: Span, block: Block, ok: boolean): void {
  try {
    // The OpenTelemetry API has no way to read a status or the events, but the span of its SDK has both.
    const { status, events } = current as Span & Partial<ReadableSpan>;
    if (status?.code === SpanStatusCode.ERROR || events?.some((event) => event.name === "exception")) block.failed = true;
    if (ok && !block.failed && status?.code === SpanStatusCode.UNSET && current.isRecording()) {
      current.setStatus({ code: SpanStatusCode.OK });
    }
  } catch {
    // Recording telemetry must never break caller code.
  }
}

/** A result whose work runs after the span ends: a generator, an async iterator or a stream. */
function isLazy(value: unknown): boolean {
  try {
    return Object.prototype.toString.call(value) === "[object Generator]"
      || typeof (value as Partial<AsyncIterable<unknown>> | null | undefined)?.[Symbol.asyncIterator] === "function";
  } catch {
    return true;
  }
}

/**
 * A custom span around `fn`. `fn` may be sync or async. An error inside is
 * recorded on the span, which ends with status ERROR, and thrown again. A block
 * that ends normally ends with status OK, unless it set a status itself,
 * recorded an exception it handled, or holds a span of `span` or `traced` that
 * went wrong. Humax OS counts a request as delivered only when its trace status is OK.
 *
 *     await aq.span("lookup", { tier: "gold" }, async (s) => {
 *       s.setAttribute("rows", 12);
 *     });
 */
export function span<T>(name: string, attributes: Record<string, unknown> | null | undefined, fn: (span: Span) => T): T;
export function span<T>(name: string, fn: (span: Span) => T): T;
export function span<T>(name: string, attrsOrFn: Record<string, unknown> | null | undefined | ((span: Span) => T),
                        maybeFn?: (span: Span) => T): T {
  const fn = (typeof attrsOrFn === "function" ? attrsOrFn : maybeFn) as (span: Span) => T;
  if (isTracingDisabled()) return fn(NOOP_SPAN);
  const attrs = typeof attrsOrFn === "function" || attrsOrFn == null ? {} : attrsOrFn;
  const parent = blocks.getStore();
  const block: Block = { failed: false };
  const end = (current: Span): void => {
    if (block.failed && parent) parent.failed = true;
    endQuietly(current);
  };
  return blocks.run(block, () => tracer().startActiveSpan(name, { attributes: toAttributes(attrs) }, (current) => {
    let isAsync = false;
    try {
      const result = fn(current);
      if (isPromiseLike(result)) {
        const promise = Promise.resolve(result).then(
          (value) => {
            settle(current, block, true);
            end(current);
            return value;
          },
          (err: unknown) => {
            block.failed = true;
            try {
              failed(current, err);
            } finally {
              end(current);
            }
            throw err;
          },
        );
        isAsync = true;
        return promise as T;
      }
      settle(current, block, !isLazy(result));
      return result;
    } catch (err) {
      block.failed = true;
      failed(current, err);
      throw err;
    } finally {
      if (!isAsync) end(current);
    }
  }));
}

/**
 * Wrap a function, sync or async, in a span named after it.
 *
 *     const plan = aq.traced(async function plan(question: string) { ... });
 *     const search = aq.traced(searchIndex, { name: "search", attributes: { index: "faq" } });
 */
export function traced<A extends unknown[], R>(fn: (...args: A) => R,
                                                options: { name?: string; attributes?: Record<string, unknown> } = {}):
  (...args: A) => R {
  const label = options.name || fn.name || "function";
  const wrapper = function (this: unknown, ...args: A): R {
    return span(label, options.attributes ?? {}, () => fn.apply(this, args));
  };
  Object.defineProperty(wrapper, "name", { value: fn.name, configurable: true });
  Object.defineProperty(wrapper, "length", { value: fn.length, configurable: true });
  return wrapper;
}
