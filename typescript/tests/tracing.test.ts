import { context, propagation, SpanStatusCode, trace } from "@opentelemetry/api";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const made: { url?: string; headers?: Record<string, string> }[] = [];
const shutdownCalls: { url?: string; headers?: Record<string, string> }[] = [];
const exported: { url?: string; names: string[] }[] = [];

vi.mock("@opentelemetry/exporter-trace-otlp-proto", () => ({
  OTLPTraceExporter: class {
    private readonly cfg: { url?: string; headers?: Record<string, string> };
    constructor(config: { url?: string; headers?: Record<string, string> }) {
      this.cfg = config;
      made.push(config);
    }
    export(spans: Array<{ name: string }>, done: (result: { code: number }) => void): void {
      exported.push({ url: this.cfg.url, names: spans.map((s) => s.name) });
      done({ code: 0 });
    }
    async shutdown(): Promise<void> {
      shutdownCalls.push(this.cfg);
    }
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
  shutdownCalls.length = 0;
  exported.length = 0;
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

  it("handles unstringifiable attributes, throwing getters, and nullish attribute objects", () => {
    const exporter = memory();
    const cyclicNull = Object.create(null);
    cyclicNull.self = cyclicNull;
    expect(tracing.toAttributes({ bad: cyclicNull, ok: "yes" })).toEqual({ bad: "[unstringifiable]", ok: "yes" });

    const attrsWithGetter = {
      ok: 1,
      get boom(): string { throw new Error("getter exploded"); },
    };
    expect(aq.span("with-getter", attrsWithGetter, () => 42)).toBe(42);
    expect(aq.span("null-attrs", null as any, () => "a")).toBe("a");
    expect(aq.span("undef-attrs", undefined as any, () => "b")).toBe("b");

    const spans = exporter.getFinishedSpans();
    expect(spans.map((s) => s.name)).toEqual(["with-getter", "null-attrs", "undef-attrs"]);
    expect(spans[0].attributes).toEqual({ ok: 1, boom: "[unstringifiable]" });
  });

  it("preserves exact non-Error throws and always ends spans when telemetry throws", async () => {
    const exporter = memory();
    const nullErr = Object.create(null);
    let caughtSync: unknown;
    try {
      aq.span("sync-null", () => { throw nullErr; });
    } catch (err) {
      caughtSync = err;
    }
    expect(caughtSync).toBe(nullErr);

    const badToString = { toString() { throw new Error("no string"); } };
    let caughtBadStr: unknown;
    try {
      aq.span("sync-bad-str", () => { throw badToString; });
    } catch (err) {
      caughtBadStr = err;
    }
    expect(caughtBadStr).toBe(badToString);

    const asyncNullErr = Object.create(null);
    let caughtAsync: unknown;
    try {
      await aq.span("async-null", async () => { throw asyncNullErr; });
    } catch (err) {
      caughtAsync = err;
    }
    expect(caughtAsync).toBe(asyncNullErr);

    const spans = exporter.getFinishedSpans();
    expect(spans.map((s) => s.name)).toEqual(["sync-null", "sync-bad-str", "async-null"]);
    for (const s of spans) expect(s.status.code).toBe(SpanStatusCode.ERROR);

    const realTracer = trace.getTracer("aq-sdk-ts");
    const endCalls: string[] = [];
    vi.spyOn(trace, "getTracer").mockReturnValue({
      ...realTracer,
      startActiveSpan(name: string, options: any, fn: any) {
        return realTracer.startActiveSpan(name, options, (s) => {
          s.recordException = () => { throw new Error("record failed"); };
          const origEnd = s.end.bind(s);
          s.end = (...args: any[]) => {
            endCalls.push(name);
            return origEnd(...args);
          };
          return fn(s);
        });
      },
    } as any);

    const callerErr = new Error("caller failure");
    expect(() => aq.span("rec-sync", () => { throw callerErr; })).toThrow(callerErr);
    await expect(aq.span("rec-async", async () => { throw callerErr; })).rejects.toBe(callerErr);
    const badMsgErr = new Error("ignored");
    Object.defineProperty(badMsgErr, "message", { get() { throw new Error("msg getter boom"); } });
    expect(() => aq.span("rec-bad-msg", () => { throw badMsgErr; })).toThrow(badMsgErr);
    expect(endCalls).toEqual(["rec-sync", "rec-async", "rec-bad-msg"]);
    const recSpans = exporter.getFinishedSpans().filter((s) => s.name.startsWith("rec-"));
    expect(recSpans.map((s) => [s.name, s.status.code])).toEqual([
      ["rec-sync", SpanStatusCode.ERROR],
      ["rec-async", SpanStatusCode.ERROR],
      ["rec-bad-msg", SpanStatusCode.ERROR],
    ]);
    vi.restoreAllMocks();

    vi.spyOn(trace, "getTracer").mockReturnValue({
      ...realTracer,
      startActiveSpan(name: string, options: any, fn: any) {
        return realTracer.startActiveSpan(name, options, (s) => {
          s.end = () => { throw new Error("end failed"); };
          return fn(s);
        });
      },
    } as any);

    expect(aq.span("end-sync-ok", () => "ok")).toBe("ok");
    expect(await aq.span("end-async-ok", async () => "ok")).toBe("ok");
    expect(() => aq.span("end-sync-err", () => { throw callerErr; })).toThrow(callerErr);
    await expect(aq.span("end-async-err", async () => { throw callerErr; })).rejects.toBe(callerErr);
    vi.restoreAllMocks();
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

  it("replaces and shuts down the previous processor on re-init without duplicates", async () => {
    memory();
    const provider = (trace.getTracerProvider() as any).getDelegate();
    const before = provider._activeSpanProcessor._spanProcessors.length;

    aq.init({ project: "p", apiKey: "k1", endpoint: "https://one.example/" });
    tracing.setup({ project: "p", apiKey: "k1", endpoint: "https://one.example" } as any);
    expect(made).toHaveLength(1);
    expect(shutdownCalls).toHaveLength(0);

    aq.init({ project: "p", apiKey: "k2", endpoint: "https://two.example" });
    await new Promise((r) => setImmediate(r));
    expect(made).toHaveLength(2);
    expect(provider._activeSpanProcessor._spanProcessors.length).toBe(before + 1);
    expect(shutdownCalls).toHaveLength(1);
    expect(shutdownCalls[0].headers).toEqual({ Authorization: "Bearer k1" });

    aq.span("after-reinit", () => 1);
    await aq.flush();
    expect(exported.some((e) => e.url === "https://two.example/v1/otel/v1/traces" && e.names.includes("after-reinit"))).toBe(true);
    expect(exported.some((e) => e.url === "https://one.example/v1/otel/v1/traces")).toBe(false);
  });

  it("re-attaches and shuts down the old processor when the global provider changes", async () => {
    memory();
    aq.init({ project: "p", apiKey: "k1", endpoint: "https://one.example" });
    expect(made).toHaveLength(1);

    trace.disable();
    memory();
    aq.init({ project: "p", apiKey: "k1", endpoint: "https://one.example" });
    await new Promise((r) => setImmediate(r));
    expect(made).toHaveLength(2);
    expect(shutdownCalls).toHaveLength(1);
  });

  it("keeps existing config and active tracing intact when setup fails", async () => {
    memory();
    const first = aq.init({ project: "p", apiKey: "k1", endpoint: "https://one.example" });

    expect(() => tracing.setup({
      project: "p", apiKey: "k2", endpoint: "http://remote.example", uiUrl: "https://ok.example",
    } as any)).toThrow(/clear text/);
    expect(shutdownCalls).toHaveLength(0);

    vi.spyOn(trace, "getTracerProvider").mockReturnValue({
      forceFlush: async () => {},
    } as any);
    try {
      expect(() => aq.init({ project: "p", apiKey: "k2", endpoint: "https://two.example" })).toThrow(aq.AQError);
    } finally {
      vi.restoreAllMocks();
    }
    await new Promise((r) => setImmediate(r));
    expect(aq.getConfig()).toBe(first);
    expect(shutdownCalls.some((c) => c.headers?.Authorization === "Bearer k1")).toBe(false);
  });

  it("exports shutdown() to detach and shut down, and allows re-init without duplicates", async () => {
    memory();
    const provider = (trace.getTracerProvider() as any).getDelegate();
    const before = provider._activeSpanProcessor._spanProcessors.length;

    aq.init({ project: "p", apiKey: "k1", endpoint: "https://one.example" });
    await aq.shutdown();
    expect(shutdownCalls).toHaveLength(1);
    await aq.shutdown();
    expect(shutdownCalls).toHaveLength(1);
    expect(await aq.flush()).toBe(true);

    aq.init({ project: "p", apiKey: "k1", endpoint: "https://one.example" });
    expect(made).toHaveLength(2);
    expect(provider._activeSpanProcessor._spanProcessors.length).toBe(before + 1);
  });

  it("recreates the exporter on same-config re-init after direct provider.shutdown()", async () => {
    memory();
    const provider = (trace.getTracerProvider() as any).getDelegate();
    const before = provider._activeSpanProcessor._spanProcessors.length;

    aq.init({ project: "p", apiKey: "k1", endpoint: "https://one.example" });
    await provider.shutdown();
    expect(shutdownCalls).toHaveLength(1);

    aq.init({ project: "p", apiKey: "k1", endpoint: "https://one.example" });
    expect(made).toHaveLength(2);
    expect(provider._activeSpanProcessor._spanProcessors.length).toBe(before + 1);
    aq.span("after-provider-shutdown", () => "ok");
    await aq.flush();
    expect(exported.flatMap((e) => e.names)).toContain("after-provider-shutdown");
  });

  it("strips trailing slashes in spanProcessor and rejects query, fragment, and control chars", () => {
    aq.spanProcessor({
      project: null, apiKey: "k", endpoint: "https://aq.example///", uiUrl: "https://aq.example",
    } as any);
    expect(made[0].url).toBe("https://aq.example/v1/otel/v1/traces");

    for (const bad of ["https://aq.example?a=1", "https://aq.example#frag", "https://aq.example/\n"]) {
      expect(() => aq.spanProcessor({ project: null, apiKey: "k", endpoint: bad, uiUrl: "https://aq.example" } as any))
        .toThrow(aq.HumaxError);
    }
  });
});
