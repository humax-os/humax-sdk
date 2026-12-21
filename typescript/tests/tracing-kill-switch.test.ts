import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { context, propagation, trace } from "@opentelemetry/api";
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

const humax = await import("../src/index.js");
const tracing = await import("../src/tracing.js");
const { resetInstrument, AgentsProcessor, makeHandlerClass } = await import("../src/instrument/index.js");

function clearEnv(): void {
  delete process.env.HUMAX_TRACING_DISABLED;
  delete process.env.AQ_TRACING_DISABLED;
  delete process.env.HUMAX_FEEDBACK_FILE;
}

function reset(): void {
  clearEnv();
  trace.disable();
  context.disable();
  propagation.disable();
  tracing.resetTracing();
  resetInstrument();
  humax.setConfig(null);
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
afterEach(reset);

describe("tracing kill switch", () => {
  it("parses HUMAX_TRACING_DISABLED and AQ_TRACING_DISABLED with HUMAX precedence", () => {
    expect(humax.ENV_TRACING_DISABLED).toBe("HUMAX_TRACING_DISABLED");
    expect(humax.isTracingDisabled()).toBe(false);

    for (const raw of ["1", "true", "TRUE", "True", "yes", "YES", "on", " ON "]) {
      expect(humax.isTracingDisabled({ HUMAX_TRACING_DISABLED: raw })).toBe(true);
      expect(humax.isTracingDisabled({ AQ_TRACING_DISABLED: raw })).toBe(true);
    }
    for (const raw of ["", "   ", "0", "false", "FALSE", "no", "off", "2"]) {
      expect(humax.isTracingDisabled({ HUMAX_TRACING_DISABLED: raw })).toBe(false);
    }
    expect(humax.isTracingDisabled({ HUMAX_TRACING_DISABLED: "   ", AQ_TRACING_DISABLED: "true" })).toBe(true);
    expect(humax.isTracingDisabled({ HUMAX_TRACING_DISABLED: "0", AQ_TRACING_DISABLED: "1" })).toBe(false);
    expect(humax.isTracingDisabled({ HUMAX_TRACING_DISABLED: "false", AQ_TRACING_DISABLED: "true" })).toBe(false);
  });

  it("skips exporter, provider, timers, and network on init and spanProcessor when disabled", async () => {
    process.env.HUMAX_TRACING_DISABLED = "true";
    const cfg = humax.init({ project: "my-agent", apiKey: "humax_live_k", endpoint: "https://humax.example.com" });
    expect(cfg.project).toBe("my-agent");
    expect(humax.getConfig()).toBe(cfg);
    expect(made).toHaveLength(0);
    expect(tracing.setup(cfg)).toBeNull();
    expect(await humax.flush()).toBe(true);

    // spanProcessor still validates unsafe URLs, then returns a no-op processor without creating an exporter.
    expect(() => humax.spanProcessor({
      project: null, apiKey: "k", endpoint: "http://remote.example.com", uiUrl: "http://remote.example.com",
    } as any)).toThrow(/clear text/);
    const proc = humax.spanProcessor(cfg);
    await proc.forceFlush();
    await proc.shutdown();
    expect(made).toHaveLength(0);
  });

  it("stops exporting immediately when toggled dynamically after init", async () => {
    memory();
    const cfg = humax.init({ project: "p", apiKey: "k1", endpoint: "https://humax.example.com" });
    expect(made).toHaveLength(1);

    process.env.HUMAX_TRACING_DISABLED = "1";
    humax.span("dropped", () => 123);
    expect(await humax.flush()).toBe(true);
    expect(exported).toHaveLength(0);

    expect(tracing.setup(cfg)).toBeNull();
    await new Promise((r) => setImmediate(r));
    expect(shutdownCalls).toHaveLength(1);
    expect(made).toHaveLength(1);
  });

  it("skips span creation in span() and traced() while preserving sync/async results and errors", async () => {
    const exporter = memory();
    const add = humax.traced((a: number, b: number) => a + b, { name: "add" });
    const doubleAsync = humax.traced(async (n: number) => n * 2, { name: "double" });

    process.env.HUMAX_TRACING_DISABLED = "yes";

    let recording = true;
    const out = humax.span("manual", { tier: "gold" }, (s) => {
      recording = s.isRecording();
      s.setAttribute("rows", 5);
      return "ok";
    });
    expect(out).toBe("ok");
    expect(recording).toBe(false);
    expect(add(2, 3)).toBe(5);
    expect(await doubleAsync(4)).toBe(8);
    expect(() => humax.span("fail-sync", () => { throw new Error("sync boom"); })).toThrow("sync boom");
    await expect(humax.span("fail-async", async () => { throw new Error("async boom"); })).rejects.toThrow("async boom");
    expect(exporter.getFinishedSpans()).toHaveLength(0);

    delete process.env.HUMAX_TRACING_DISABLED;
    expect(add(2, 3)).toBe(5);
    expect(exporter.getFinishedSpans().map((s) => s.name)).toEqual(["add"]);
  });

  it("skips framework instrumentation and handler span creation when disabled", async () => {
    const exporter = memory();
    process.env.HUMAX_TRACING_DISABLED = "on";

    const addTraceProcessor = vi.fn();
    expect(await humax.instrument("openai-agents", { module: { addTraceProcessor } })).toBeNull();
    expect(addTraceProcessor).not.toHaveBeenCalled();

    const configureSpy = vi.fn();
    expect(await humax.instrument("langgraph", {
      module: { CallbackManager: { _configureSync: configureSpy } },
      tracersModule: { BaseTracer: class {} },
    })).toBeNull();
    expect(configureSpy).not.toHaveBeenCalled();

    await expect(humax.instrument("crewai" as any)).rejects.toThrow(/langgraph or openai-agents/);

    // Existing handlers/processors respect dynamic kill switch too.
    const proc = new AgentsProcessor();
    await proc.onTraceStart({ traceId: "t1", name: "root" });
    await proc.onSpanStart({ traceId: "t1", spanId: "s1", parentId: null, spanData: { type: "custom", name: "c1" } });
    await proc.onSpanEnd({ traceId: "t1", spanId: "s1", parentId: null, spanData: { type: "custom", name: "c1" } });
    await proc.onTraceEnd({ traceId: "t1", name: "root" });

    class FakeBase {}
    const Handler = makeHandlerClass(FakeBase);
    const h = new Handler();
    h.onRunCreate({ id: "r1", name: "Root", run_type: "chain" });
    h.onRunUpdate({ id: "r1", name: "Root", run_type: "chain" });

    expect(exporter.getFinishedSpans()).toHaveLength(0);
  });

  it("skips spans in wrapAnthropic, modelCall, and toolCall without altering calls", async () => {
    const exporter = memory();
    const createCalls: unknown[] = [];
    const makeClient = () => ({
      messages: {
        create: async (params: any) => {
          createCalls.push(params);
          return {
            id: "msg_1",
            model: params.model,
            stop_reason: "end_turn",
            content: [{ type: "text", text: "hello" }],
            usage: { input_tokens: 8, output_tokens: 3 },
          };
        },
      },
    });

    // 1. Disabled before wrapAnthropic -> client untouched, zero spans.
    process.env.HUMAX_TRACING_DISABLED = "1";
    const raw1 = makeClient();
    const origCreate = raw1.messages.create;
    const wrapped1 = humax.wrapAnthropic(raw1);
    expect(wrapped1).toBe(raw1);
    expect(wrapped1.messages.create).toBe(origCreate);
    const res1 = await wrapped1.messages.create({ model: "claude-sonnet-4-6", messages: [{ role: "user", content: "hi" }] });
    expect(res1.content[0].text).toBe("hello");

    // 2. Wrapped while enabled, then disabled dynamically -> zero spans.
    delete process.env.HUMAX_TRACING_DISABLED;
    const raw2 = makeClient();
    const wrapped2 = humax.wrapAnthropic(raw2);
    process.env.HUMAX_TRACING_DISABLED = "true";
    const res2 = await wrapped2.messages.create({ model: "claude-sonnet-4-6", messages: [{ role: "user", content: "hi2" }] });
    expect(res2.content[0].text).toBe("hello");

    // 3. modelCall and toolCall create zero spans and preserve payloads/return values.
    const payload = { model: "claude-sonnet-4-6", messages: [{ role: "user", content: "raw" }] };
    const modelOut = humax.modelCall(payload, (call) => {
      expect(call.payload).toBe(payload);
      call.response({ id: "m2", model: "claude-sonnet-4-6", content: [{ type: "text", text: "ok" }] });
      return "model-ok";
    });
    expect(modelOut).toBe("model-ok");

    const toolOut = humax.toolCall("lookup", { id: "42" }, (tool) => {
      tool.result("found");
      return "tool-ok";
    });
    expect(toolOut).toBe("tool-ok");
    expect(createCalls).toHaveLength(2);
    expect(exporter.getFinishedSpans()).toHaveLength(0);
  });

  it("skips span mutation in send_feedback when disabled", async () => {
    process.env.AQ_TRACING_DISABLED = "true";
    const setAttribute = vi.fn();
    const addEvent = vi.fn();
    const fakeSpan = { isRecording: () => true, setAttribute, addEvent };

    const rec = humax.buildFeedbackRecord({ kind: "bug", observed: "broken" }, { feedbackId: "fb-1" });
    humax.recordFeedbackOnSpan(fakeSpan, rec, { emitEvent: true });
    expect(setAttribute).not.toHaveBeenCalled();
    expect(addEvent).not.toHaveBeenCalled();

    const noFile = humax.createSendFeedbackHandler({
      spanProvider: () => { throw new Error("spanProvider must not be called"); },
      fallbackToFile: false,
    });
    expect(await noFile({ kind: "bug", observed: "broken" })).toEqual({ status: "ignored", reason: "tracing_disabled" });

    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "humax-fb-kill-"));
    try {
      const fbPath = path.join(dir, "feedback.jsonl");
      process.env.HUMAX_FEEDBACK_FILE = fbPath;
      const withFile = humax.createSendFeedbackHandler({ spanProvider: () => fakeSpan, fallbackToFile: true });
      const ack = await withFile({ kind: "slow", observed: "slow response" });
      expect(ack.status).toBe("recorded");
      if (ack.status === "recorded") expect(ack.sink).toBe("file");
      expect(setAttribute).not.toHaveBeenCalled();
      const lines = fs.readFileSync(fbPath, "utf8").trim().split("\n");
      expect(lines).toHaveLength(1);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("handles missing or non-string env safely without throwing", () => {
    expect(humax.isTracingDisabled(undefined)).toBe(false);
    expect(humax.isTracingDisabled({ HUMAX_TRACING_DISABLED: 1 as unknown as string })).toBe(false);
    expect(humax.isTracingDisabled({ HUMAX_TRACING_DISABLED: "on" })).toBe(true);
  });

  it("blocks buffered OTLP export on dynamic toggle, custom spanProcessor, and re-init shutdown", async () => {
    const cfg = humax.init({ project: "svc", apiKey: "humax_live_k", endpoint: "https://humax.example.com" });
    expect(made).toHaveLength(1);

    // Queue a span before toggling kill switch.
    humax.span("buffered-before-kill", () => "ok");
    process.env.HUMAX_TRACING_DISABLED = "true";

    // Re-calling init() shuts down the active exporter without exporting buffered spans.
    humax.init({ project: "svc", apiKey: "humax_live_k", endpoint: "https://humax.example.com" });
    await new Promise((r) => setTimeout(r, 10));
    expect(shutdownCalls).toHaveLength(1);
    expect(exported).toHaveLength(0);

    // Custom TracerProvider using spanProcessor(config) also stops exporting on dynamic toggle.
    delete process.env.HUMAX_TRACING_DISABLED;
    const customProc = humax.spanProcessor(cfg);
    const customProvider = new NodeTracerProvider({ spanProcessors: [customProc] });
    customProvider.getTracer("custom").startSpan("custom-buffered").end();
    process.env.HUMAX_TRACING_DISABLED = "true";
    await customProc.forceFlush();
    await customProc.shutdown();
    expect(exported).toHaveLength(0);
  });
});
