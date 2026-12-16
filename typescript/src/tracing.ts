/**
 * Send spans to AQ over OpenTelemetry, and add your own spans.
 *
 * `setup` points an OTLP exporter at `<endpoint>/v1/otel/v1/traces` with the
 * API key. If your program already registered an OpenTelemetry tracer
 * provider, the exporter is added to it. Otherwise a new provider is
 * registered. Traces map to a connected agent by `service.name`, which is the
 * `project` you pass to `init`.
 */
import { SpanStatusCode, trace, type Attributes, type AttributeValue, type Span, type Tracer } from "@opentelemetry/api";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import { resourceFromAttributes } from "@opentelemetry/resources";
import { BatchSpanProcessor, type SpanProcessor } from "@opentelemetry/sdk-trace-base";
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

const installed = new Set<string>();
let provider: FlushableProvider | null = null;
let exitHook = false;

/** A span processor that sends spans to AQ. Use it when you build your own tracer provider. */
export function spanProcessor(config: Config): SpanProcessor {
  assertSafeEndpoint(config.endpoint);
  const exporter = new OTLPTraceExporter({
    url: config.endpoint + TRACES_PATH,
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

/** Install the exporter once per endpoint and key. Returns the provider that carries it. */
export function setup(config: Config): FlushableProvider {
  const marker = `${config.endpoint}\u0000${config.apiKey}`;
  if (installed.has(marker) && provider !== null) return provider;
  const processor = spanProcessor(config);
  const existing = registered();
  if (existing) {
    addTo(existing, processor);
    provider = existing;
  } else {
    const created = new NodeTracerProvider({
      resource: resourceFromAttributes(config.project ? { "service.name": config.project } : {}),
      spanProcessors: [processor],
    });
    created.register();
    provider = created as unknown as FlushableProvider;
  }
  installed.add(marker);
  if (!exitHook) {
    exitHook = true;
    process.once("beforeExit", () => {
      void flush();
    });
  }
  return provider;
}

/** Forget what `setup` installed. For tests. */
export function resetTracing(): void {
  installed.clear();
  provider = null;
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

function attribute(value: unknown): AttributeValue {
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") return value;
  if (value === null || value === undefined) return String(value);
  try {
    return typeof value === "object" ? JSON.stringify(value) : String(value);
  } catch {
    return String(value);
  }
}

/** Turn any values into OpenTelemetry attributes. Values that are not text, numbers or booleans become text. */
export function toAttributes(values: Record<string, unknown> = {}): Attributes {
  const out: Attributes = {};
  for (const [key, value] of Object.entries(values)) out[key] = attribute(value);
  return out;
}

function failed(current: Span, err: unknown): void {
  const error = err instanceof Error ? err : new Error(String(err));
  current.recordException(error);
  current.setStatus({ code: SpanStatusCode.ERROR, message: error.message });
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
export function span<T>(name: string, attributes: Record<string, unknown>, fn: (span: Span) => T): T;
export function span<T>(name: string, fn: (span: Span) => T): T;
export function span<T>(name: string, attrsOrFn: Record<string, unknown> | ((span: Span) => T),
                        maybeFn?: (span: Span) => T): T {
  const fn = (typeof attrsOrFn === "function" ? attrsOrFn : maybeFn) as (span: Span) => T;
  const attrs = typeof attrsOrFn === "function" ? {} : attrsOrFn;
  return tracer().startActiveSpan(name, { attributes: toAttributes(attrs) }, (current) => {
    let result: T;
    try {
      result = fn(current);
    } catch (err) {
      failed(current, err);
      current.end();
      throw err;
    }
    if (isPromiseLike(result)) {
      return Promise.resolve(result).then(
        (value) => {
          current.end();
          return value;
        },
        (err: unknown) => {
          failed(current, err);
          current.end();
          throw err;
        },
      ) as T;
    }
    current.end();
    return result;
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
