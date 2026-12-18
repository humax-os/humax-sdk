import { createHash } from "node:crypto";
import { context, propagation, trace } from "@opentelemetry/api";
import { InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterEach, describe, expect, it } from "vitest";

import { checkPrompt, MAX_PROMPT_CHARS } from "../src/fingerprints.js";
import * as aq from "../src/index.js";
import { FakeAQ, fakeClient, Sink } from "./fake.js";

// The published fingerprint test vectors shared with Python test_fingerprint.py.
const PROMPT = "You are a health coach.\nWrite the report in German: Größe, Gewicht, Schlaf.\n";
const PROMPT_SHA256 = "733046ebe0c3b019bc5bad7eec974a2ba370dd70e16c00637bf4285fda5a2cff";
const SCHEMA = {
  type: "object",
  required: ["sleep", "activity"],
  properties: { sleep: { type: "string" }, activity: { type: "number", minimum: 0.0 } },
};
const SCHEMA_TEXT =
  '{"properties":{"activity":{"minimum":0,"type":"number"},"sleep":{"type":"string"}},' +
  '"required":["sleep","activity"],"type":"object"}';
const SCHEMA_SHA256 = "2d4e7abc15622b87c72c339664b131ce2b5ec1642f7aa2c329903e38f1dcbcea";
const MODEL = "vertex_ai/gemini-3.8-flash";
const SETTINGS = { temperature: 0.2, top_p: 1.0, max_output_tokens: 8192, stop_sequences: ["END"] };
const MODEL_TEXT =
  '{"model_id":"vertex_ai/gemini-3.8-flash","settings":{"max_output_tokens":8192,' +
  '"stop_sequences":["END"],"temperature":0.2,"top_p":1}}';
const MODEL_SHA256 = "549e805aef7929e4b269f9af348a3e26eb9eeb3ff65eff3932900545ac3164cf";

const FP: aq.Fingerprint = {
  version: 1,
  prompt: PROMPT_SHA256,
  output_schema: SCHEMA_SHA256,
  model: MODEL_SHA256,
};
const EXPECTED_ATTRS = {
  "aq.fingerprint.version": 1,
  "aq.fingerprint.prompt": PROMPT_SHA256,
  "aq.fingerprint.output_schema": SCHEMA_SHA256,
  "aq.fingerprint.model": MODEL_SHA256,
};

// The exact 30 double bit patterns from Python test_fingerprint.py (RFC 8785).
const NUMBERS: [string, string][] = [
  ["0000000000000000", "0"], ["8000000000000000", "0"], ["0000000000000001", "5e-324"],
  ["8000000000000001", "-5e-324"], ["7fefffffffffffff", "1.7976931348623157e+308"],
  ["ffefffffffffffff", "-1.7976931348623157e+308"], ["4340000000000000", "9007199254740992"],
  ["c340000000000000", "-9007199254740992"], ["4430000000000000", "295147905179352830000"],
  ["44b52d02c7e14af5", "9.999999999999997e+22"], ["44b52d02c7e14af6", "1e+23"],
  ["44b52d02c7e14af7", "1.0000000000000001e+23"], ["444b1ae4d6e2ef4e", "999999999999999700000"],
  ["444b1ae4d6e2ef4f", "999999999999999900000"], ["444b1ae4d6e2ef50", "1e+21"],
  ["3eb0c6f7a0b5ed8c", "9.999999999999997e-7"], ["3eb0c6f7a0b5ed8d", "0.000001"],
  ["41b3de4355555553", "333333333.3333332"], ["41b3de4355555554", "333333333.33333325"],
  ["41b3de4355555555", "333333333.3333333"], ["41b3de4355555556", "333333333.3333334"],
  ["41b3de4355555557", "333333333.33333343"], ["becbf647612f3696", "-0.0000033333333333333333"],
  ["43143ff3c1cb0959", "1424953923781206.2"], ["3ff0000000000000", "1"], ["3fb999999999999a", "0.1"],
  ["3fc999999999999a", "0.2"], ["4415af1d78b58c40", "100000000000000000000"], ["3e7ad7f29abcaf48", "1e-7"],
  ["3eb0c6f7a0b5ed8e", "0.0000010000000000000002"],
];

function sha(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function doubleFromHex(hex: string): number {
  const bytes = Buffer.from(hex, "hex");
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat64(0, false);
}

function setupMemoryTracing(): InMemorySpanExporter {
  const exporter = new InMemorySpanExporter();
  new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] }).register();
  return exporter;
}

afterEach(() => {
  trace.disable();
  context.disable();
  propagation.disable();
  aq.setConfig(null);
});

describe("fingerprint and canonicalJson", () => {
  it("matches the published contract test vectors byte for byte", () => {
    expect(sha(SCHEMA_TEXT)).toBe(SCHEMA_SHA256);
    expect(sha(MODEL_TEXT)).toBe(MODEL_SHA256);
    expect(sha(PROMPT)).toBe(PROMPT_SHA256);
    expect(aq.canonicalJson(SCHEMA)).toBe(SCHEMA_TEXT);
    expect(aq.canonicalJson({ model_id: MODEL, settings: SETTINGS })).toBe(MODEL_TEXT);
    expect(aq.fingerprint({ prompt: PROMPT, outputSchema: SCHEMA, model: MODEL, modelSettings: SETTINGS })).toEqual(FP);
    // Snake-case option aliases produce the same hashes.
    expect(aq.fingerprint({ prompt: PROMPT, output_schema: SCHEMA, model: MODEL, model_settings: SETTINGS })).toEqual(FP);
  });

  it("hashes the prompt exactly as given with no trimming or newline changes", () => {
    expect(aq.fingerprint({ prompt: PROMPT }).prompt).toBe(PROMPT_SHA256);
    expect(aq.fingerprint({ prompt: PROMPT.trimEnd() }).prompt).not.toBe(PROMPT_SHA256);
    expect(aq.fingerprint({ prompt: PROMPT.replaceAll("\n", "\r\n") }).prompt).not.toBe(PROMPT_SHA256);
  });

  it.each(NUMBERS)("formats double %s as %s (RFC 8785)", (bits, expected) => {
    expect(aq.canonicalJson(doubleFromHex(bits))).toBe(expected);
  });

  it("is insensitive to key order, whitespace and integer/float spelling", () => {
    const a = aq.fingerprint({
      model: MODEL,
      modelSettings: { temperature: 0.2, top_p: 1.0, max_output_tokens: 8192, stop_sequences: ["END"] },
    });
    const b = aq.fingerprint({
      model: MODEL,
      modelSettings: { stop_sequences: ["END"], max_output_tokens: 8192.0, top_p: 1, temperature: 0.2 },
    });
    expect(a).toEqual(b);
    expect(a).toEqual({ version: 1, model: MODEL_SHA256 });
    expect(aq.fingerprint({ model: MODEL, modelSettings: { ...SETTINGS, temperature: 0.3 } }).model).not.toBe(MODEL_SHA256);
  });

  it("sorts keys by UTF-16 code units and keeps non-ASCII characters in strings", () => {
    expect(aq.canonicalJson({ "ﬁ": 1, "\u{1f600}": 2 })).toBe('{"\u{1f600}":2,"ﬁ":1}');
    expect(aq.canonicalJson({ a: 'line\nbreak "q" \\ é \u2028 \x1f' })).toBe(
      '{"a":"line\\nbreak \\"q\\" \\\\ é \u2028 \\u001f"}');
  });

  it.each<unknown>([
    Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY,
    BigInt("9007199254740993"), undefined, new Set([1, 2]), new Map([["a", 1]]),
    Buffer.from("bytes"), "lone \ud800 surrogate", "lone \udc00 surrogate",
  ])("refuses values with no single JSON form: %s", (bad) => {
    expect(() => aq.fingerprint({ outputSchema: { x: bad } })).toThrow(aq.AQError);
  });

  it("refuses circular objects and sparse arrays", () => {
    const cycle: Record<string, unknown> = {};
    cycle.self = cycle;
    expect(() => aq.canonicalJson(cycle)).toThrow(aq.AQError);
    const sparse = new Array(2);
    sparse[1] = 1;
    expect(() => aq.canonicalJson(sparse)).toThrow(aq.AQError);
  });

  it("makes only the requested parts and requires model for modelSettings", () => {
    expect(aq.fingerprint()).toEqual({ version: 1 });
    expect(Object.keys(aq.fingerprint({ outputSchema: SCHEMA })).sort()).toEqual(["output_schema", "version"]);
    expect(aq.fingerprint({ model: MODEL }).model).toBe(sha('{"model_id":"vertex_ai/gemini-3.8-flash","settings":{}}'));
    expect(() => aq.fingerprint({ modelSettings: SETTINGS })).toThrow(aq.AQError);
    expect(() => aq.fingerprint({ prompt: 42 as unknown as string })).toThrow(aq.AQError);
    expect(() => aq.fingerprint({ model: "   " })).toThrow(aq.AQError);
  });

  it("supports schema objects exposing toJSONSchema() or model_json_schema()", () => {
    expect(aq.fingerprint({ outputSchema: { toJSONSchema: () => SCHEMA } }).output_schema).toBe(SCHEMA_SHA256);
    expect(aq.fingerprint({ outputSchema: { model_json_schema: () => SCHEMA } }).output_schema).toBe(SCHEMA_SHA256);
  });
});

describe("fingerprintAttributes and spans", () => {
  it("returns the four span attributes with integer version 1", () => {
    const attrs = aq.fingerprintAttributes(FP);
    expect(attrs).toEqual(EXPECTED_ATTRS);
    expect(typeof attrs["aq.fingerprint.version"]).toBe("number");
    expect(aq.fingerprintAttributes(FP)).not.toBe(attrs);
    expect(aq.fingerprintAttributes(aq.fingerprint({ prompt: PROMPT }))).toEqual({
      "aq.fingerprint.version": 1,
      "aq.fingerprint.prompt": PROMPT_SHA256,
    });
  });

  it.each<unknown>([
    "733046eb", null, undefined, [["version", 1]],
    { version: 1 }, aq.fingerprint(),
    { ...FP, checks: { "5c000000-0000-0000-0000-000000000003": PROMPT_SHA256 } },
    { ...FP, prompts: PROMPT_SHA256 },
    { ...FP, [PROMPT]: PROMPT_SHA256 },
    { ...FP, "You are a health coach.": 1 },
    { ...FP, version: 2 },
    { ...FP, version: "1" },
    { ...FP, version: 1.5 },
    { ...FP, version: true },
    { prompt: PROMPT_SHA256 },
    { version: 1, prompt: PROMPT },
    { version: 1, prompt: PROMPT_SHA256.toUpperCase() },
    { version: 1, output_schema: SCHEMA_SHA256.slice(0, 63) },
    { version: 1, model: 5 },
  ])("refuses invalid fingerprints without leaking prompt text", (bad) => {
    try {
      aq.fingerprintAttributes(bad);
      expect.unreachable("should have thrown");
    } catch (err) {
      expect(err).toBeInstanceOf(aq.AQError);
      const text = String(err);
      expect(text).not.toContain("health coach");
      expect(text).not.toContain("Größe");
    }
  });

  it("writes aq.fingerprint.* onto span() and traced() spans", async () => {
    const exporter = setupMemoryTracing();
    const attrs = aq.fingerprintAttributes(FP);

    await aq.span("write report", attrs, async () => "ok");
    const wrapped = aq.traced(async function generate(q: string) {
      return q.toUpperCase();
    }, { name: "generate report", attributes: attrs });
    expect(await wrapped("hi")).toBe("HI");

    const spans = exporter.getFinishedSpans();
    expect(spans.map((s) => s.name)).toEqual(["write report", "generate report"]);
    for (const s of spans) {
      expect(s.attributes).toEqual(EXPECTED_ATTRS);
      expect(typeof s.attributes["aq.fingerprint.version"]).toBe("number");
    }
  });

  it("writes aq.fingerprint.* onto wrapAnthropic model spans and preserves across withOptions", async () => {
    const exporter = setupMemoryTracing();
    class Anthropic {
      messages = {
        create: async (_params?: unknown) => ({
          id: "msg_1",
          type: "message",
          role: "assistant",
          model: "claude-sonnet-5-5",
          stop_reason: "end_turn",
          content: [{ type: "text", text: "ok" }],
          usage: { input_tokens: 10, output_tokens: 5 },
        }),
      };
      withOptions() {
        return new Anthropic();
      }
    }

    const client = aq.wrapAnthropic(new Anthropic(), { fingerprint: FP });
    await client.messages.create({ model: "claude-sonnet-5-5", max_tokens: 64, messages: [] });
    const copied = client.withOptions();
    await copied.messages.create({ model: "claude-sonnet-5-5", max_tokens: 64, messages: [] });

    const spans = exporter.getFinishedSpans();
    expect(spans).toHaveLength(2);
    for (const s of spans) {
      const fpOnly = Object.fromEntries(
        Object.entries(s.attributes).filter(([k]) => k.startsWith("aq.fingerprint.")),
      );
      expect(fpOnly).toEqual(EXPECTED_ATTRS);
    }

    // Invalid fingerprint fails immediately at wrapAnthropic time.
    expect(() => aq.wrapAnthropic(new Anthropic(), { fingerprint: { version: 1 } })).toThrow(aq.AQError);
  });
});

describe("Eval fingerprint upload and span verification", () => {
  function runEval(aqFake: FakeAQ, options: Partial<aq.EvalOptions> = {}): [aq.Eval, Sink] {
    const out = new Sink();
    const ev = new aq.Eval({
      dataset: "weather",
      task: (x: any) => `answer for ${x.prompt}`,
      scorers: ["States the value"],
      client: fakeClient(aqFake),
      out,
      pollMs: 0,
      stopOnSignals: false,
      ...options,
    });
    return [ev, out];
  }

  it("uploads system_prompt and fingerprint when provided", async () => {
    const fake = new FakeAQ();
    fake.result.target = { kind: "sdk", fingerprint: FP };
    const [ev, out] = runEval(fake, { systemPrompt: PROMPT, fingerprint: FP });
    await ev.run();
    const body = fake.sent("POST", "/v1/experiments/upload");
    expect(body.system_prompt).toBe(PROMPT);
    expect(body.fingerprint).toEqual(FP);
    expect(out.text).not.toContain("did not store");
  });

  it("omits system_prompt and fingerprint when not given and warns if server drops them", async () => {
    const plain = new FakeAQ();
    await runEval(plain)[0].run();
    const plainBody = plain.sent("POST", "/v1/experiments/upload");
    expect("system_prompt" in plainBody).toBe(false);
    expect("fingerprint" in plainBody).toBe(false);

    const oldServer = new FakeAQ();
    const [ev, out] = runEval(oldServer, { systemPrompt: PROMPT, fingerprint: FP });
    await ev.run();
    expect(out.text).toContain("did not store");
  });

  it("refuses mismatched prompt or invalid fingerprint before running any task", () => {
    const fake = new FakeAQ();
    const ran: unknown[] = [];
    expect(() => runEval(fake, {
      task: (x) => { ran.push(x); return "ok"; },
      systemPrompt: PROMPT,
      fingerprint: aq.fingerprint({ prompt: PROMPT + " " }),
    })).toThrow(aq.AQError);
    expect(() => runEval(fake, { systemPrompt: "   " })).toThrow(aq.AQError);
    expect(() => runEval(fake, { systemPrompt: "bad \x00 prompt" })).toThrow(aq.AQError);
    expect(() => runEval(fake, { fingerprint: { version: 2, prompt: PROMPT_SHA256 } as any })).toThrow(aq.AQError);
    expect(ran).toEqual([]);
  });

  it("counts Unicode code points in checkPrompt while rejecting lone surrogates", () => {
    expect(() => checkPrompt("\u{1f600}".repeat(30_000))).not.toThrow();
    expect(() => checkPrompt("\u{1f600}".repeat(MAX_PROMPT_CHARS))).not.toThrow();
    expect(() => checkPrompt("\u{1f600}".repeat(MAX_PROMPT_CHARS + 1))).toThrow(aq.AQError);
    expect(() => checkPrompt("\u{1f600}".repeat(MAX_PROMPT_CHARS - 1) + "ab")).toThrow(aq.AQError);
    expect(() => checkPrompt("a".repeat(MAX_PROMPT_CHARS + 1))).toThrow(aq.AQError);
    expect(() => checkPrompt("lone \ud800 high")).toThrow(aq.AQError);
    expect(() => checkPrompt("lone \udc00 low")).toThrow(aq.AQError);
    expect(() => checkPrompt("\u{1f600}".repeat(30_000) + "\ud800")).toThrow(aq.AQError);
  });

  it("checks traced task spans against the uploaded fingerprint", async () => {
    setupMemoryTracing();
    const attrs = aq.fingerprintAttributes(FP);

    // Matching spans: no warning.
    const okFake = new FakeAQ();
    okFake.result.target = { kind: "sdk", fingerprint: FP };
    const [okEv, okOut] = runEval(okFake, {
      fingerprint: FP,
      task: async (x: any) => aq.span("write report", attrs, async () => `ok ${x.prompt}`),
    });
    await okEv.run();
    expect(okOut.text).not.toContain("Warning:");

    // Traced task spans missing fingerprint: warns once.
    const missingFake = new FakeAQ();
    missingFake.result.target = { kind: "sdk", fingerprint: FP };
    const [missingEv, missingOut] = runEval(missingFake, {
      fingerprint: FP,
      task: async (x: any) => aq.span("write report", {}, async () => `ok ${x.prompt}`),
    });
    await missingEv.run();
    expect(missingOut.text).toContain("Warning: spans from the task did not carry the fingerprint uploaded by Eval.");

    // Traced task spans with differing prompt hash: warns naming prompt.
    const wrongFp = aq.fingerprint({ prompt: PROMPT + "extra", outputSchema: SCHEMA, model: MODEL, modelSettings: SETTINGS });
    const diffFake = new FakeAQ();
    diffFake.result.target = { kind: "sdk", fingerprint: FP };
    const [diffEv, diffOut] = runEval(diffFake, {
      fingerprint: FP,
      task: async (x: any) => aq.span("write report", aq.fingerprintAttributes(wrongFp), async () => `ok ${x.prompt}`),
    });
    await diffEv.run();
    expect(diffOut.text).toContain("Warning: spans from the task carried a different fingerprint (prompt)");

    // Traced task spans missing one part: warns naming missing part.
    const partialFp = aq.fingerprint({ prompt: PROMPT });
    const partialFake = new FakeAQ();
    partialFake.result.target = { kind: "sdk", fingerprint: FP };
    const [partialEv, partialOut] = runEval(partialFake, {
      fingerprint: FP,
      task: async (x: any) => aq.span("write report", aq.fingerprintAttributes(partialFp), async () => `ok ${x.prompt}`),
    });
    await partialEv.run();
    expect(partialOut.text).toContain("missing output_schema, model");

    // Untraced task (no child spans): no warning.
    const untracedFake = new FakeAQ();
    untracedFake.result.target = { kind: "sdk", fingerprint: FP };
    const [untracedEv, untracedOut] = runEval(untracedFake, { fingerprint: FP });
    await untracedEv.run();
    expect(untracedOut.text).not.toContain("Warning:");
  });
});
