import { context, propagation, SpanStatusCode, trace } from "@opentelemetry/api";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const made: { url?: string; headers?: Record<string, string> }[] = [];

vi.mock("@opentelemetry/exporter-trace-otlp-proto", () => ({
  OTLPTraceExporter: class {
    constructor(config: { url?: string; headers?: Record<string, string> }) {
      made.push(config);
    }
    export(_spans: unknown, done: (result: { code: number }) => void): void {
      done({ code: 0 });
    }
    async shutdown(): Promise<void> {}
    async forceFlush(): Promise<void> {}
  },
}));

const aq = await import("../src/index.js");
const tracing = await import("../src/tracing.js");

function reset(): void {
  trace.disable();
  context.disable();
  propagation.disable();
  tracing.resetTracing();
  made.length = 0;
}

function memory(): InMemorySpanExporter {
  const exporter = new InMemorySpanExporter();
  new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] }).register();
  return exporter;
}

beforeEach(reset);
afterEach(() => {
  reset();
  aq.setConfig(null);
});

describe("spans", () => {
  it("sets attributes and records errors", async () => {
    const exporter = memory();
    aq.span("lookup", { tier: "gold", count: 3, odd: { a: 1 } }, (s) => {
      s.setAttribute("extra", true);
    });
    expect(() => aq.span("broken", () => {
      throw new Error("boom");
    })).toThrow("boom");
    await expect(aq.span("broken async", async () => {
      throw new Error("later");
    })).rejects.toThrow("later");
    const [ok, bad, badAsync] = exporter.getFinishedSpans();
    expect(ok.name).toBe("lookup");
    expect(ok.attributes).toMatchObject({ tier: "gold", count: 3, odd: '{"a":1}', extra: true });
    expect(bad.status.code).toBe(SpanStatusCode.ERROR);
    expect(bad.events[0].name).toBe("exception");
    expect(badAsync.status.code).toBe(SpanStatusCode.ERROR);
  });

  it("nests spans inside async code", async () => {
    const exporter = memory();
    await aq.span("outer", async () => {
      await new Promise((r) => setTimeout(r, 1));
      aq.span("inner", () => 1);
    });
    const [inner, outer] = exporter.getFinishedSpans();
    expect(inner.parentSpanContext?.spanId).toBe(outer.spanContext().spanId);
  });

  it("wraps sync and async functions and keeps their names", async () => {
    const exporter = memory();
    const wrapped = aq.traced(function plain(x: number) {
      return x + 1;
    });
    const fetchIt = aq.traced(async (x: number) => x * 2, { name: "searching", attributes: { index: "faq" } });
    expect(wrapped(1)).toBe(2);
    expect(wrapped.name).toBe("plain");
    expect(await fetchIt(4)).toBe(8);
    const spans = exporter.getFinishedSpans();
    expect(spans.map((s) => s.name)).toEqual(["plain", "searching"]);
    expect(spans[1].attributes.index).toBe("faq");
  });
});

describe("init", () => {
  it("adds one exporter to the AQ endpoint with the key to an existing provider", () => {
    const exporter = memory();
    const provider = (trace.getTracerProvider() as any).getDelegate();
    const before = provider._activeSpanProcessor._spanProcessors.length;
    aq.init({ project: "my-agent", apiKey: "aq_live_k", endpoint: "https://aq.example/" });
    aq.init({ project: "my-agent", apiKey: "aq_live_k", endpoint: "https://aq.example/" });
    expect(made).toHaveLength(1);
    expect(made[0].url).toBe("https://aq.example/v1/otel/v1/traces");
    expect(made[0].headers).toEqual({ Authorization: "Bearer aq_live_k" });
    expect(provider._activeSpanProcessor._spanProcessors.length).toBe(before + 1);
    expect(exporter).toBeTruthy();
  });

  it("registers a provider named after the project when there is none", async () => {
    aq.init({ project: "my-agent", apiKey: "aq_live_k", endpoint: "https://aq.example" });
    const provider = (trace.getTracerProvider() as any).getDelegate();
    expect(provider).toBeInstanceOf(NodeTracerProvider);
    expect(provider._resource.attributes["service.name"]).toBe("my-agent");
    expect(await aq.flush()).toBe(true);
  });

  it("only sets the config when traces are off", () => {
    const config = aq.init({ project: "p", apiKey: "k", endpoint: "https://aq.example", traces: false });
    expect(config.endpoint).toBe("https://aq.example");
    expect(made).toHaveLength(0);
  });

  it("refuses to send the key over plain http", () => {
    expect(() => aq.init({ project: "p", apiKey: "k", endpoint: "http://aq.example" })).toThrow(/clear text/);
    expect(made).toHaveLength(0);
  });

  it("gives a processor for a provider you build yourself", () => {
    const processor = aq.spanProcessor(aq.build("p", "aq_live_k", "https://aq.example"));
    expect(processor).toBeTruthy();
    expect(made[0].url).toBe("https://aq.example/v1/otel/v1/traces");
  });

  it("refuses non-localhost http:// and embedded credentials in spanProcessor", () => {
    expect(() => aq.spanProcessor({
      project: null,
      apiKey: "k",
      endpoint: "http://remote.example.com",
      uiUrl: "http://remote.example.com",
    } as any)).toThrow(/clear text/);

    let caught: unknown;
    try {
      aq.spanProcessor({
        project: null,
        apiKey: "k",
        endpoint: "https://alice:secret@humax.example.com",
        uiUrl: "https://humax.example.com",
      } as any);
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(aq.HumaxError);
    expect(String(caught)).not.toContain("secret");
    expect(String(caught)).not.toContain("alice");
    expect(made).toHaveLength(0);
  });
});
