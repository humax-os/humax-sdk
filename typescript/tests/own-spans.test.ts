/**
 * `init({ onlyOwnSpans })`: which spans of the process go to Humax OS.
 *
 * "Own" is a span of this SDK and its helpers. "Other" is a span of any other library on the same tracer provider.
 * Another exporter on that provider gets every span in every row. The rows are those of the Python SDK, in
 * test_tracing_own_spans.py, plus rows 20 to 22.
 *
 * | Row | Input                                                            | Humax OS gets                              |
 * |-----|------------------------------------------------------------------|--------------------------------------------|
 * | 1   | option left out, variable not set                                | own and other                              |
 * | 2   | onlyOwnSpans: true                                               | own                                        |
 * | 3   | onlyOwnSpans: false, variable on                                 | own and other: the argument wins           |
 * | 4   | option left out, variable 1, true, yes or on, or the AQ_ name    | own                                        |
 * | 5   | option left out, variable blank, 0, false or another word        | own and other                              |
 * | 6   | true, scope is our name or a dotted child of it                  | the span                                   |
 * | 7   | true, scope only looks like ours, or is empty                    | nothing                                    |
 * | 8   | true, scope is missing, not text, or throws when read            | nothing, and the program sees no error     |
 * | 9   | init again with another value, same address and key              | what the new value says, each span once    |
 * | 10  | init again without the option                                    | what the earlier init said                 |
 * | 11  | init again with another value and another key                    | the old key gets nothing it was not to get |
 * | 12  | init again with another value, and init fails                    | own: true takes effect, false does not     |
 * | 13  | true, kill switch on, then off again                             | nothing, then own                          |
 * | 14  | true, flush, then shutdown                                       | the waiting own spans, then nothing        |
 * | 15  | true, own span inside an other span                              | the own span, trace ID and parent ID kept  |
 * | 16  | true, together with redact                                       | own, error texts through redact            |
 * | 17  | true, an Eval run                                                | own, and the run and its warnings the same |
 * | 18  | a value that is not true, false, null or undefined               | HumaxError, and nothing changes            |
 * | 19  | every tracer name in the source                                  | is one of ours                             |
 * | 20  | true, your own provider with spanProcessor(config)               | own                                        |
 * | 21  | true, toolRunner of a wrapped Anthropic client inside span()     | own, model calls without a parent, no tool |
 * | 22  | row 21 with openTelemetry: false, and toolCall in the tool       | own, every parent, the tool                |
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import Anthropic from "@anthropic-ai/sdk";
import { VERSION as ANTHROPIC_VERSION } from "@anthropic-ai/sdk/version";
import { context, propagation, trace, type Tracer } from "@opentelemetry/api";
import { SimpleSpanProcessor, type ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

class Wire {
  readonly spans: ReadableSpan[] = [];
  closed = false;
  export(spans: ReadableSpan[], done: (result: { code: number }) => void): void {
    this.spans.push(...spans);
    done({ code: 0 });
  }
  async shutdown(): Promise<void> { this.closed = true; }
  async forceFlush(): Promise<void> {}
  names(): string[] { return this.spans.map((s) => s.name).sort(); }
}

const made: Wire[] = [];
let refuse = false;
vi.mock("@opentelemetry/exporter-trace-otlp-proto", () => ({
  OTLPTraceExporter: class extends Wire {
    constructor() {
      super();
      if (refuse) throw new Error("no exporter");
      made.push(this);
    }
  },
}));

const humax = await import("../src/index.js");
const tracing = await import("../src/tracing.js");
const { FakeAQ, fakeClient, Sink } = await import("./fake.js");

const OWN = ["own"];
const OTHER = ["other", "own"];
const ENV = ["HUMAX_TRACING_DISABLED", "AQ_TRACING_DISABLED", "HUMAX_ONLY_OWN_SPANS", "AQ_ONLY_OWN_SPANS"];
let everything: Wire;

function reset(): void {
  for (const name of ENV) delete process.env[name];
  trace.disable();
  context.disable();
  propagation.disable();
  tracing.resetTracing();
  humax.setConfig(null);
  made.length = 0;
  refuse = false;
}

beforeEach(() => {
  reset();
  everything = new Wire();
  new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(everything)] }).register();
});
afterEach(reset);

function init(options: Record<string, unknown> = {}): ReturnType<typeof humax.init> {
  return humax.init({ project: "p", apiKey: "humax_live_k", endpoint: "https://humax.example.com", ...options });
}

const otherLibrary = (): Tracer => trace.getTracer("@google-cloud/bigquery", "8.1.0");

function makeBoth(): void {
  humax.span("own", () => {});
  otherLibrary().startSpan("other", { attributes: { table: "customers" } }).end();
}

/** One own and one other span. Returns the names that reached Humax OS because of them. */
async function work(): Promise<string[]> {
  const before = made.map((wire) => wire.spans.length);
  makeBoth();
  expect(await humax.flush()).toBe(true);
  return made.flatMap((wire, i) => wire.spans.slice(before[i]).map((s) => s.name)).sort();
}

describe("init({ onlyOwnSpans })", () => {
  it("row 1: without the option every span is sent, as today", async () => {
    init();
    expect(await work()).toEqual(OTHER);
    expect(everything.names()).toEqual(OTHER);
  });

  it("row 2: sends own spans, and other exporters still get everything", async () => {
    init({ onlyOwnSpans: true });
    expect(await work()).toEqual(OWN);
    expect(everything.names()).toEqual(OTHER);
  });

  it("row 3: the argument wins over the variable", async () => {
    process.env.HUMAX_ONLY_OWN_SPANS = "1";
    init({ onlyOwnSpans: false });
    expect(await work()).toEqual(OTHER);
  });

  it.each(["HUMAX_ONLY_OWN_SPANS", "AQ_ONLY_OWN_SPANS"].flatMap(
    (name) => ["1", "true", " TRUE ", "Yes", "on"].map((raw) => [name, raw]),
  ))("row 4: %s=%j turns it on", async (name, raw) => {
    process.env[name] = raw;
    init();
    expect(await work()).toEqual(OWN);
  });

  it.each(["", "  ", "0", "false", "off", "enabled"])("row 5: the variable %j leaves it off", async (raw) => {
    process.env.HUMAX_ONLY_OWN_SPANS = raw;
    init();
    expect(await work()).toEqual(OTHER);
  });

  it("row 5: the HUMAX_ name wins over the earlier one", async () => {
    process.env.AQ_ONLY_OWN_SPANS = "1";
    process.env.HUMAX_ONLY_OWN_SPANS = "0";
    init();
    expect(await work()).toEqual(OTHER);
  });

  it.each([
    ["aq-sdk-ts", true], ["aq-sdk-ts.anthropic", true], ["aq-sdk-ts.langgraph", true],
    ["aq-sdk-ts.openai-agents", true], ["aq-sdk-ts.later", true],
    ["aq-sdk-ts-other", false], ["aq-sdk-tsx.anthropic", false], ["my.aq-sdk-ts", false], ["aq-sdk", false],
    ["AQ-SDK-TS", false], ["aq-sdk-ts ", false], ["", false], ["com.anthropic.sdk", false],
  ])("rows 6 and 7: a span of scope %j is sent: %s", async (scope, sent) => {
    init({ onlyOwnSpans: true });
    trace.getTracer(scope).startSpan("work").end();
    expect(await humax.flush()).toBe(true);
    expect(made[0].names()).toEqual(sent ? ["work"] : []);
    expect(everything.names()).toEqual(["work"]);
  });

  it("row 6: the calls of modelCall and toolCall are sent", async () => {
    init({ onlyOwnSpans: true });
    const call = humax.modelCall({ model: "m", messages: [] });
    call.response({ model: "m", content: [], usage: { input_tokens: 1, output_tokens: 1 } });
    call.end();
    const tool = humax.toolCall("lookup", { id: 1 });
    tool.result("found");
    tool.end();
    expect(await humax.flush()).toBe(true);
    expect(made[0].names()).toEqual(["chat m", "execute_tool lookup"]);
  });

  it.each([
    ["no scope", {}], ["scope null", { instrumentationScope: null }],
    ["name undefined", { instrumentationScope: {} }], ["name not text", { instrumentationScope: { name: ["aq-sdk-ts"] } }],
    ["scope throws", { get instrumentationScope(): never { throw new Error("no scope"); } }],
  ])("row 8: a span whose scope cannot be read is not sent: %s", async (_, broken) => {
    const config = init({ onlyOwnSpans: true, traces: false });
    const processor = humax.spanProcessor(config);
    // The rest of what the batch processor reads.
    const ended = Object.create(broken, { spanContext: { value: () => ({ traceFlags: 1 }) }, resource: { value: {} } });
    expect(() => processor.onEnd(ended)).not.toThrow();
    await processor.forceFlush();
    expect(made[0].spans).toHaveLength(0);
    init({ onlyOwnSpans: false, traces: false });
    processor.onEnd(ended); // Without the option the scope is not looked at.
    await processor.forceFlush();
    expect(made[0].spans).toHaveLength(1);
  });

  it("row 9: another value takes effect with the same address and key", async () => {
    init();
    expect(await work()).toEqual(OTHER);
    init({ onlyOwnSpans: true });
    expect(await work()).toEqual(OWN);
    init({ onlyOwnSpans: true });
    expect(await work()).toEqual(OWN);
    init({ onlyOwnSpans: false });
    expect(await work()).toEqual(OTHER);
    expect(everything.spans).toHaveLength(8);
  });

  it("row 10: an init that does not name it keeps it", async () => {
    init({ onlyOwnSpans: true });
    for (const options of [{}, { onlyOwnSpans: null }, { apiKey: "humax_live_2" }]) {
      init(options);
      expect(await work()).toEqual(OWN);
    }
    process.env.HUMAX_ONLY_OWN_SPANS = "0";
    init();
    expect(await work()).toEqual(OWN);
  });

  it.each([[true, false], [false, true]])("row 11: a new key with a new value, %s to %s", async (before, after) => {
    init({ onlyOwnSpans: before });
    makeBoth(); // Still waiting when init is called again.
    init({ apiKey: "humax_live_2", onlyOwnSpans: after });
    await vi.waitFor(() => expect(made[0].closed).toBe(true));
    expect(made[0].names()).toEqual(before ? OWN : OTHER);
    expect(await work()).toEqual(after ? OWN : OTHER);
    expect(made[1].names()).toEqual(after ? OWN : OTHER);
  });

  it.each([[true, false], [false, true]])("row 12: an init that fails, %s to %s, leaves the narrower", async (before, after) => {
    init({ onlyOwnSpans: before });
    refuse = true;
    expect(() => init({ apiKey: "humax_live_2", onlyOwnSpans: after })).toThrow("no exporter");
    expect(await work()).toEqual(OWN);
  });

  it("row 13: the kill switch stops own spans too", async () => {
    init({ onlyOwnSpans: true });
    process.env.HUMAX_TRACING_DISABLED = "1";
    expect(await work()).toEqual([]);
    delete process.env.HUMAX_TRACING_DISABLED;
    expect(await work()).toEqual(OWN);
  });

  it("row 14: flush and shutdown send the waiting own spans", async () => {
    init({ onlyOwnSpans: true });
    expect(await work()).toEqual(OWN); // work() checks that flush() answers true.
    makeBoth();
    await humax.shutdown();
    expect(made[0].closed).toBe(true);
    expect(made[0].names()).toEqual(["own", "own"]);
    expect(await work()).toEqual([]);
  });

  it("row 15: own spans under a left-out parent stay one trace", async () => {
    init({ onlyOwnSpans: true });
    const ids = otherLibrary().startActiveSpan("GET /ask", (request) => {
      const inner = humax.span("first", () => otherLibrary().startActiveSpan("query", (query) => {
        humax.span("inside the query", () => {});
        query.end();
        return query.spanContext().spanId;
      }));
      humax.span("second", () => {});
      request.end();
      return { trace: request.spanContext().traceId, request: request.spanContext().spanId, inner };
    });
    expect(await humax.flush()).toBe(true);
    const sent = Object.fromEntries(made[0].spans.map((s) => [s.name, s]));
    expect(new Set(made[0].spans.map((s) => s.spanContext().traceId))).toEqual(new Set([ids.trace]));
    expect(Object.fromEntries(Object.entries(sent).map(([name, s]) => [name, s.parentSpanContext?.spanId]))).toEqual({
      first: ids.request, second: ids.request, "inside the query": ids.inner,
    });
  });

  it("row 16: redact still covers the own spans", async () => {
    init({ onlyOwnSpans: true, redact: () => "masked" });
    const fail = (): never => { throw new Error("anna@example.test"); };
    expect(() => humax.span("own", fail)).toThrow("anna@example.test");
    otherLibrary().startSpan("other").end();
    expect(await humax.flush()).toBe(true);
    expect(made[0].spans.map((s) => [s.name, s.status.message])).toEqual([["own", "masked"]]);
  });

  it("row 17: an Eval run is the same with the option on", async () => {
    const fp = humax.fingerprint({ prompt: "Answer briefly." });
    const run = async (onlyOwnSpans: boolean) => {
      const fake = new FakeAQ();
      fake.result.target = { kind: "sdk", fingerprint: fp };
      const client = fakeClient(fake);
      init({ onlyOwnSpans });
      const before = made[0].spans.length;
      const out = new Sink();
      const result = await new humax.Eval({
        dataset: "weather", scorers: ["States the value"], name: "run", fingerprint: fp, client, out, pollMs: 0,
        stopOnSignals: false,
        // The fingerprint sits on the other library's span, as a framework would carry it.
        task: (row) => humax.span("own", () => {
          otherLibrary().startSpan("other", { attributes: humax.fingerprintAttributes(fp) }).end();
          return `answer to ${row.prompt}`;
        }),
      }).run();
      expect(await humax.flush()).toBe(true);
      const uploads = fake.calls.filter(([, path]) => path === "/v1/experiments/upload").map(([, , body]) => body);
      expect(uploads).toHaveLength(1);
      expect(uploads[0].results).toHaveLength(3);
      for (const row of uploads[0].results) delete row.latency_ms;
      return { result: [result.exitCode, result.verdict, uploads, out.text],
               names: new Set(made[0].spans.slice(before).map((s) => s.name)) };
    };
    const all = await run(false);
    const own = await run(true);
    expect(own.result).toEqual(all.result);
    expect(all.result[3]).not.toContain("Warning");
    expect(all.names).toContain("other");
    expect(own.names).toEqual(new Set([...all.names].filter((name) => name !== "other")));
  });

  it.each(["true", "false", 1, 0, {}])("row 18: %j is refused", async (value) => {
    expect(() => init({ onlyOwnSpans: value, redact: () => "masked" })).toThrow(/onlyOwnSpans/);
    expect(made).toEqual([]);
    init();
    expect(await work()).toEqual(OTHER);
  });

  it("row 19: every tracer name in the source is one of ours", async () => {
    // A new tracer with another name would be left out without a word.
    const src = path.join(path.dirname(fileURLToPath(import.meta.url)), "../src");
    const files = fs.readdirSync(src, { recursive: true, encoding: "utf8" }).filter((name) => name.endsWith(".ts"));
    const calls = files.flatMap((name) => [...fs.readFileSync(path.join(src, name), "utf8")
      .matchAll(/\bgetTracer\(([^)]*)\)/g)].map((match) => match[1]));
    expect([...new Set(calls)].sort()).toEqual(
      ['"aq-sdk-ts.anthropic"', '"aq-sdk-ts.langgraph"', '"aq-sdk-ts.openai-agents"', "TRACER_NAME"]);
    init({ onlyOwnSpans: true });
    for (const name of calls) if (name !== "TRACER_NAME") trace.getTracer(JSON.parse(name)).startSpan(name).end();
    await humax.flush();
    expect(new Set(made[0].names())).toEqual(new Set(calls.filter((name) => name !== "TRACER_NAME")));
  });

  it("row 20: spanProcessor(config) on your own provider follows it", async () => {
    const config = init({ onlyOwnSpans: true, traces: false });
    const provider = new NodeTracerProvider({ spanProcessors: [humax.spanProcessor(config)] });
    provider.getTracer("aq-sdk-ts").startSpan("own").end();
    provider.getTracer("express").startSpan("other").end();
    await provider.forceFlush();
    expect(made[0].names()).toEqual(OWN);
  });

  // The Anthropic SDK makes its own spans from 0.134 on. These tests also run on older ones.
  const [major, minor] = ANTHROPIC_VERSION.split(".").map(Number);
  it.skipIf(major === 0 && minor < 134).each([
    ["row 21: the Anthropic SDK's toolRunner leaves a gap", false,
     [["agent", "none"], ["chat m", "left out"], ["chat m", "left out"]]],
    ["row 22: without the Anthropic SDK's own spans there is no gap", true,
     [["agent", "none"], ["chat m", "agent"], ["chat m", "agent"], ["execute_tool lookup", "agent"]]],
  ])("%s", async (_, closed, expected) => {
    init({ onlyOwnSpans: true });
    const answers = [{ stop_reason: "tool_use", content: [{ type: "tool_use", id: "t1", name: "lookup", input: {} }] },
                     { stop_reason: "end_turn", content: [{ type: "text", text: "18 C" }] }];
    const client = humax.wrapAnthropic(new Anthropic({
      apiKey: "not-a-real-key", maxRetries: 0, ...(closed ? { openTelemetry: false } : {}),
      fetch: async () => new Response(JSON.stringify({
        id: "msg_1", type: "message", role: "assistant", model: "m", stop_sequence: null,
        usage: { input_tokens: 1, output_tokens: 1 }, ...answers.shift(),
      }), { headers: { "content-type": "application/json" } }),
    }));
    const run = async (): Promise<string> => {
      if (closed) {
        const call = humax.toolCall("lookup", {});
        call.result("18");
        call.end();
      }
      return "18";
    };
    await humax.span("agent", async () => {
      await client.beta.messages.toolRunner({
        model: "m", max_tokens: 5, messages: [{ role: "user", content: "q" }],
        tools: [{ name: "lookup", description: "d", input_schema: { type: "object", properties: {} }, run, parse: (x) => x }],
      });
    });
    expect(answers).toEqual([]);
    expect(await humax.flush()).toBe(true);
    const names = new Map(made[0].spans.map((s) => [s.spanContext().spanId, s.name]));
    expect(made[0].spans.map((s) => [s.name, s.parentSpanContext ? names.get(s.parentSpanContext.spanId) ?? "left out" : "none"])
      .sort()).toEqual(expected);
    expect(new Set(made[0].spans.map((s) => s.spanContext().traceId)).size).toBe(1);
  });
});
