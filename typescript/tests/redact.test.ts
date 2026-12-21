/** `init({ redact })` covers the error texts of every span the SDK sends, whatever library made it (#3995). */
import { context, propagation, SpanStatusCode, trace } from "@opentelemetry/api";
import { SimpleSpanProcessor, type ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { ProtobufTraceSerializer } from "@opentelemetry/otlp-transformer";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

type Exported = { spans: ReadableSpan[]; bytes: string[] };
const sent: Exported[] = [];

class Wire {
  readonly kept: Exported = { spans: [], bytes: [] };
  export(spans: ReadableSpan[], done: (result: { code: number }) => void): void {
    for (const span of spans) {
      this.kept.spans.push(span);
      this.kept.bytes.push(Buffer.from(ProtobufTraceSerializer.serializeRequest([span])!).toString("latin1"));
    }
    done({ code: 0 });
  }
  async shutdown(): Promise<void> {}
  async forceFlush(): Promise<void> {}
}

vi.mock("@opentelemetry/exporter-trace-otlp-proto", () => ({
  OTLPTraceExporter: class extends Wire {
    constructor() {
      super();
      sent.push(this.kept);
    }
  },
}));

const humax = await import("../src/index.js");
const tracing = await import("../src/tracing.js");

const EMAIL = "anna@example.test";
const ENDPOINT = "https://humax.example.com";
const mask = (text: string): string => text.replace(/\S+@example\.test/g, "[email]");

let customer: Exported;

class NotFound extends Error {
  override name = "NotFound";
}

function reset(): void {
  trace.disable();
  context.disable();
  propagation.disable();
  tracing.resetTracing();
  sent.length = 0;
}

beforeEach(() => {
  reset();
  const own = new Wire();
  customer = own.kept;
  new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(own)] }).register();
});

afterEach(() => {
  reset();
  humax.setConfig(null);
});

function init(options: Record<string, unknown> = {}): void {
  humax.init({ project: "p", apiKey: "humax_live_k", endpoint: ENDPOINT, ...options });
}

function find(from: Exported, name = "work"): { span: ReadableSpan; bytes: string } {
  const at = from.spans.map((s) => s.name).lastIndexOf(name);
  expect(at).toBeGreaterThanOrEqual(0);
  return { span: from.spans[at], bytes: from.bytes[at] };
}

function broken(): never {
  throw new NotFound(`no user ${EMAIL}`);
}

const attributes = { customer: EMAIL };
const KINDS: [string, () => unknown][] = [
  ["span", () => humax.span("work", attributes, broken)],
  ["async span", () => humax.span("work", attributes, async () => broken())],
  ["traced", () => humax.traced(broken, { name: "work", attributes })()],
  ["other library", () => trace.getTracer("fastmcp").startActiveSpan("work", { attributes }, (span) => {
    try {
      return broken();
    } catch (err) {
      span.recordException(err as Error);
      span.setStatus({ code: SpanStatusCode.ERROR, message: (err as Error).message });
      throw err;
    } finally {
      span.end();
    }
  })],
];

/** Runs `fail`, checks what holds in every case, and returns the span as it left the SDK. */
async function failedSpan(fail: () => unknown): Promise<{ span: ReadableSpan; bytes: string; event: Record<string, unknown> }> {
  const caught = await (async () => fail())().catch((err: unknown) => err);
  expect(caught).toBeInstanceOf(NotFound);
  expect((caught as Error).message).toBe(`no user ${EMAIL}`);
  expect(await humax.flush()).toBe(true);
  const { span, bytes } = find(sent.at(-1)!);
  expect(span.ended).toBe(true);
  expect(span.status.code).toBe(SpanStatusCode.ERROR);
  expect(span.attributes.customer).toBe(EMAIL);
  expect(span.events).toHaveLength(1);
  expect(span.events[0].name).toBe("exception");
  expect(span.events[0].attributes!["exception.type"]).toBe("NotFound");
  // A customer's own exporter on the same provider keeps the original.
  const original = find(customer).span;
  expect(original.status.message).toBe(`no user ${EMAIL}`);
  expect(original.events[0].attributes!["exception.message"]).toBe(`no user ${EMAIL}`);
  expect(original.attributes).toEqual(attributes);
  return { span, bytes, event: span.events[0].attributes! };
}

describe.each(KINDS)("redact on the error texts of: %s", (_kind, fail) => {
  it("sends the bytes of today when it is not set", async () => {
    init();
    const { bytes, span } = await failedSpan(fail);
    expect(bytes).toBe(find(customer).bytes);
    expect(span).toBe(find(customer).span);
  });

  it("sends the text it returns", async () => {
    init({ redact: mask });
    const { span, event } = await failedSpan(fail);
    expect(span.status.message).toBe("no user [email]");
    expect(event["exception.message"]).toBe("no user [email]");
    expect(event["exception.stacktrace"]).toContain("NotFound: no user [email]\n    at ");
    expect(event["exception.stacktrace"]).not.toContain(EMAIL);
    expect(span.attributes).toEqual(attributes);
  });

  it("sends the type only when it returns null", async () => {
    init({ redact: () => null });
    const { span, event } = await failedSpan(fail);
    expect(span.status.message).toBe("NotFound");
    expect(Object.keys(event)).toEqual(["exception.type"]);
    expect(span.attributes).toEqual(attributes);
  });

  it.each([
    ["throws", (text: string) => { throw new Error(`cannot mask ${text}`); }],
    ["returns a promise", async (text: string) => mask(text)],
  ])("sends the type only and says so when it %s", async (_how, redact) => {
    init({ redact });
    const { span, event } = await failedSpan(fail);
    expect(span.status.message).toBe("NotFound");
    expect(Object.keys(event)).toEqual(["exception.type"]);
    expect(span.attributes).toEqual({ ...attributes, "aq.redaction.failed": true });
  });
});

describe("redact", () => {
  it("leaves spans without an error text alone", async () => {
    const redact = vi.fn(() => "changed");
    init({ redact });
    humax.span("fine", { note: EMAIL }, (s) => { s.addEvent("progress", { note: EMAIL }); });
    expect(await humax.flush()).toBe(true);
    expect(redact).not.toHaveBeenCalled();
    expect(sent[0].bytes).toEqual(customer.bytes);
  });

  it("covers a handled error and a text without an exception, and keeps the rest of the span", async () => {
    init({ redact: mask });
    const tracer = trace.getTracer("fastmcp", "3.4.6");
    const first = tracer.startSpan("linked");
    first.end();
    const handled = tracer.startSpan("handled", { kind: 1, links: [{ context: first.spanContext(), attributes: { a: 1 } }] });
    handled.recordException(new NotFound(`first ${EMAIL}`));
    handled.addEvent("later", { note: EMAIL });
    handled.end();
    const text = tracer.startSpan("text only");
    text.setStatus({ code: SpanStatusCode.ERROR, message: `refused ${EMAIL}` });
    text.end();
    expect(await humax.flush()).toBe(true);
    expect(find(sent[0], "text only").span.status).toEqual({ code: SpanStatusCode.ERROR, message: "refused [email]" });
    const copy = find(sent[0], "handled").span;
    const whole = find(customer, "handled").span;
    expect(copy.events[0].attributes!["exception.message"]).toBe("first [email]");
    expect(copy.events[1]).toEqual(whole.events[1]);
    for (const key of ["name", "kind", "parentSpanContext", "startTime", "endTime", "duration", "ended", "status",
      "attributes", "links", "resource", "instrumentationScope", "droppedAttributesCount", "droppedEventsCount",
      "droppedLinksCount"] as const) {
      expect(copy[key]).toBe(whole[key]);
    }
    expect(copy.spanContext()).toBe(whole.spanContext());
    expect({ ...copy.events[0], attributes: null }).toEqual({ ...whole.events[0], attributes: null });
  });

  it("covers a processor on a provider the caller builds, whichever comes first", async () => {
    reset();
    const processor = humax.spanProcessor(humax.build("p", "humax_live_k", ENDPOINT));
    const provider = new NodeTracerProvider({ spanProcessors: [processor] });
    provider.register();
    init({ traces: false, redact: mask });
    expect(() => humax.span("work", broken)).toThrow(EMAIL);
    await provider.forceFlush();
    expect(find(sent[0]).span.status.message).toBe("no user [email]");
  });

  it("is what the last init says, and a failed init changes nothing", async () => {
    init({ redact: () => null });
    vi.spyOn(trace, "getTracerProvider").mockReturnValue({ forceFlush: async () => {} } as never);
    expect(() => init({ apiKey: "humax_live_2" })).toThrow(humax.AQError);
    vi.restoreAllMocks();
    sent.pop(); // The exporter that the failed init made.
    expect((await failedSpan(KINDS[0][1])).span.status.message).toBe("NotFound");
    init({ redact: mask });
    expect((await failedSpan(KINDS[0][1])).span.status.message).toBe("no user [email]");
    // A second module of the same service may call init too.
    init();
    expect((await failedSpan(KINDS[0][1])).span.status.message).toBe("no user [email]");
    init({ redact: null });
    expect((await failedSpan(KINDS[0][1])).span.status.message).toBe(`no user ${EMAIL}`);
  });

  it("must be a function", () => {
    expect(() => init({ redact: "[email]" })).toThrow(/redact/);
    expect(sent).toHaveLength(0);
  });
});
