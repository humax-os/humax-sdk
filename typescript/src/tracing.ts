/**
 * Send spans to AQ over OpenTelemetry, and add your own spans.
 *
 * `setup` points an OTLP exporter at `<endpoint>/v1/otel/v1/traces` with the
 * API key. If your program already registered an OpenTelemetry tracer
 * provider, the exporter is added to it. Otherwise a new provider is
 * registered. Traces map to a connected agent by `service.name`, which is the
 * `project` you pass to `init`.
 */
import { SpanStatusCode, trace, type Attributes, type AttributeValue, type Context, type Span, type Tracer } from "@opentelemetry/api";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { resourceFromAttributes } from "@opentelemetry/resources";
import { BatchSpanProcessor, type ReadableSpan, type SpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

import { assertSafeEndpoint, type Config } from "./config.js";
import { AQError } from "./errors.js";

export const TRACES_PATH = "/v1/otel/v1/traces";
const TRACER_NAME = "aq-sdk-ts";

/** The parts of an SDK tracer provider this module uses. */
interface FlushableProvider {
  forceFlush(): Promise<void>;
  addSpanProcessor?: (processor: SpanProcessor) => void;
  _activeSpanProcessor?: { _spanProcessors?: SpanProcessor[] };
}

class DelegatingSpanProcessor implements SpanProcessor {
  private inner: SpanProcessor | null;

  constructor(inner: SpanProcessor | null) {
    this.inner = inner;
  }

  onStart(started: Parameters<SpanProcessor["onStart"]>[0], parentContext: Context): void {
    this.inner?.onStart(started, parentContext);
  }

  onEnd(ended: ReadableSpan): void {
    this.inner?.onEnd(ended);
  }

  forceFlush(): Promise<void> {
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
  const exporter = new OTLPTraceExporter({
    url: endpoint + TRACES_PATH,
    headers: { Authorization: `Bearer ${config.apiKey}` },
  });
  return new BatchSpanProcessor(exporter);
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
export function setup(config: Config): FlushableProvider {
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
  provider = null;
  activeMarker = null;
  shutdownQuietly(prev);
}

/** Send the spans that are still waiting. Await it before a short script ends. */
export async function flush(): Promise<boolean> {
  if (provider === null) return true;
  try {
    await provider.forceFlush();
    return true;
  } catch {
    return false;
  }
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

/**
 * A custom span around `fn`. `fn` may be sync or async. An error inside is
 * recorded on the span and thrown again.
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
  const attrs = typeof attrsOrFn === "function" || attrsOrFn == null ? {} : attrsOrFn;
  return tracer().startActiveSpan(name, { attributes: toAttributes(attrs) }, (current) => {
    let isAsync = false;
    try {
      const result = fn(current);
      if (isPromiseLike(result)) {
        const promise = Promise.resolve(result).then(
          (value) => {
            endQuietly(current);
            return value;
          },
          (err: unknown) => {
            try {
              failed(current, err);
            } finally {
              endQuietly(current);
            }
            throw err;
          },
        );
        isAsync = true;
        return promise as T;
      }
      return result;
    } catch (err) {
      failed(current, err);
      throw err;
    } finally {
      if (!isAsync) endQuietly(current);
    }
  });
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
