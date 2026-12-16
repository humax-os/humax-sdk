import { context, propagation, trace } from "@opentelemetry/api";
import { BasicTracerProvider, InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterEach, describe, expect, it } from "vitest";

import * as humax from "../src/index.js";
import { EvalFingerprintObserver, fingerprintSpanWarning } from "../src/evals.js";
import { FakeAQ, fakeClient, SC3, Sink } from "./fake.js";

const PROMPT = "You are a health coach.\nWrite the report in German: Größe, Gewicht, Schlaf.\n";
const PROMPT_SHA256 = "733046ebe0c3b019bc5bad7eec974a2ba370dd70e16c00637bf4285fda5a2cff";
const SCHEMA = {
  type: "object",
  required: ["sleep", "activity"],
  properties: { sleep: { type: "string" }, activity: { type: "number", minimum: 0.0 } },
};
const SCHEMA_SHA256 = "2d4e7abc15622b87c72c339664b131ce2b5ec1642f7aa2c329903e38f1dcbcea";
const MODEL = "vertex_ai/gemini-3.8-flash";
const SETTINGS = { temperature: 0.2, top_p: 1.0, max_output_tokens: 8192, stop_sequences: ["END"] };
const MODEL_SHA256 = "549e805aef7929e4b269f9af348a3e26eb9eeb3ff65eff3932900545ac3164cf";

const FP: humax.Fingerprint = {
  version: 1,
  prompt: PROMPT_SHA256,
  output_schema: SCHEMA_SHA256,
  model: MODEL_SHA256,
};

function setupNodeTracing(): InMemorySpanExporter {
  const exporter = new InMemorySpanExporter();
  new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] }).register();
  return exporter;
}

function runEval(
  task: humax.Task,
  options: Partial<humax.EvalOptions> = {},
): Promise<{ out: Sink; fake: FakeAQ }> {
  const fake = new FakeAQ();
  fake.result.target = { kind: "sdk", fingerprint: options.fingerprint ?? FP };
  fake.scorers.push({ id: SC3, name: "Intensity band", kind: "reported" });
  const out = new Sink();
  const ev = new humax.Eval({
    dataset: "weather",
    task,
    scorers: ["States the value"],
    fingerprint: FP,
    client: fakeClient(fake),
    out,
    pollMs: 0,
    stopOnSignals: false,
    ...options,
  });
  return ev.run().then(() => ({ out, fake }));
}

afterEach(() => {
  trace.disable();
  context.disable();
  propagation.disable();
  humax.setConfig(null);
});

describe("Eval own-span fingerprint consistency warnings", () => {
  it("emits no warning when child spans match the uploaded fingerprint (sync, async, and string version '1')", async () => {
    setupNodeTracing();
    const attrs = humax.fingerprintAttributes(FP);

    const { out: okOut } = await runEval(async (row) =>
      humax.span("write report", attrs, async () => `ok ${row.prompt}`),
    );
    expect(okOut.text).not.toContain("Warning:");

    const { out: strVerOut } = await runEval(async (row) =>
      humax.span("write report", { ...attrs, "aq.fingerprint.version": "1" }, async () => `ok ${row.prompt}`),
    );
    expect(strVerOut.text).not.toContain("Warning:");

    // Unfingerprinted sibling tool spans next to a matching fingerprinted model span do not trigger warnings.
    const { out: toolOut } = await runEval(async (row) => {
      await humax.span("tool lookup", { tool: "weather" }, async () => "rain");
      return humax.span("write report", attrs, async () => `ok ${row.prompt}`);
    });
    expect(toolOut.text).not.toContain("Warning:");
  });

  it("prevents cross-span version borrowing when an unversioned span sits next to a version-1 span", async () => {
    setupNodeTracing();
    const { out } = await runEval(async (row) => {
      await humax.span("unversioned prompt span", { "aq.fingerprint.prompt": PROMPT_SHA256 }, async () => {});
      return humax.span("v1 model span", {
        "aq.fingerprint.version": 1,
        "aq.fingerprint.output_schema": SCHEMA_SHA256,
        "aq.fingerprint.model": MODEL_SHA256,
      }, async () => `ok ${row.prompt}`);
    });
    expect(out.text).toContain(
      "Warning: spans from the task carried a fingerprint without version 1. " +
        "Make the span attributes with humax.fingerprintAttributes(fp).",
    );
  });

  it("warns once when traced task spans omit the fingerprint uploaded by Eval", async () => {
    setupNodeTracing();
    const { out } = await runEval(async (row) =>
      humax.span("write report", {}, async () => `ok ${row.prompt}`),
    );
    const warnings = out.text.split("\n").filter((l) => l.startsWith("Warning:"));
    expect(warnings).toEqual([
      "Warning: spans from the task did not carry the fingerprint uploaded by Eval. " +
        "Pass humax.fingerprintAttributes(fp) to your production spans so Humax OS can compare this test with live requests.",
    ]);
  });

  it("warns when traced task spans carry a fingerprint without version 1 (wrong, boolean, or missing version)", async () => {
    setupNodeTracing();
    for (const badAttrs of [
      { "aq.fingerprint.version": 2, "aq.fingerprint.prompt": PROMPT_SHA256 },
      { "aq.fingerprint.version": true, "aq.fingerprint.prompt": PROMPT_SHA256 },
      { "aq.fingerprint.prompt": PROMPT_SHA256 },
    ]) {
      const { out } = await runEval(async (row) =>
        humax.span("write report", badAttrs, async () => `ok ${row.prompt}`),
      );
      expect(out.text).toContain(
        "Warning: spans from the task carried a fingerprint without version 1. " +
          "Make the span attributes with humax.fingerprintAttributes(fp).",
      );
    }
  });

  it("warns naming differing or unreadable fingerprint parts", async () => {
    setupNodeTracing();
    const wrongFp = humax.fingerprint({
      prompt: PROMPT + "extra",
      outputSchema: SCHEMA,
      model: MODEL,
      modelSettings: SETTINGS,
    });
    const { out: diffOut } = await runEval(async (row) =>
      humax.span("write report", humax.fingerprintAttributes(wrongFp), async () => `ok ${row.prompt}`),
    );
    expect(diffOut.text).toContain(
      "Warning: spans from the task carried a different fingerprint (prompt) " +
        "than the fingerprint uploaded by Eval. Make sure production code and Eval use the same fingerprint.",
    );

    const { out: unreadableOut } = await runEval(async (row) =>
      humax.span("write report", {
        "aq.fingerprint.version": 1,
        "aq.fingerprint.prompt": PROMPT_SHA256,
        "aq.fingerprint.output_schema": "not-a-sha256",
        "aq.fingerprint.model": MODEL_SHA256,
      }, async () => `ok ${row.prompt}`),
    );
    expect(unreadableOut.text).toContain("Warning: spans from the task carried a different fingerprint (output_schema)");
  });

  it("warns naming missing fingerprint parts when spans only carry a subset", async () => {
    setupNodeTracing();
    const partialFp = humax.fingerprint({ prompt: PROMPT });
    const { out } = await runEval(async (row) =>
      humax.span("write report", humax.fingerprintAttributes(partialFp), async () => `ok ${row.prompt}`),
    );
    expect(out.text).toContain(
      "Warning: spans from the task did not carry all parts of the fingerprint uploaded by Eval " +
        "(missing output_schema, model). Make sure production code and Eval use the same fingerprint.",
    );
  });

  it("emits no warning for untraced tasks, localScorers-only runs, or when OTel tracing is disabled", async () => {
    // OTel tracing disabled (NoopTracerProvider): safe no-op, no warning.
    const { out: disabledOut } = await runEval((row) => `ok ${row.prompt}`);
    expect(disabledOut.text).not.toContain("Warning:");

    setupNodeTracing();
    // Untraced task with tracing enabled: no child spans, no warning.
    const { out: untracedOut } = await runEval((row) => `ok ${row.prompt}`);
    expect(untracedOut.text).not.toContain("Warning:");

    // Local-scorers-only run (fingerprint has only `checks`, no prompt/output_schema/model): no warning.
    const { out: checksOnlyOut } = await runEval(
      async (row) => humax.span("write report", {}, async () => `ok ${row.prompt}`),
      { fingerprint: undefined, scorers: [], localScorers: { "Intensity band": () => 1 } },
    );
    expect(checksOnlyOut.text).not.toContain("Warning:");
  });

  it("isolates concurrent rows cleanly even when Eval runs inside a shared parent trace (concurrency > 1)", async () => {
    setupNodeTracing();
    const attrs = humax.fingerprintAttributes(FP);
    const wrongFp = humax.fingerprint({ prompt: PROMPT + "bad", outputSchema: SCHEMA, model: MODEL, modelSettings: SETTINGS });

    // All concurrent rows share one outer traceId; only question 2 carries a mismatched prompt on a grandchild span.
    const { out } = await humax.span("outer ci job", {}, async () =>
      runEval(
        async (row) => {
          return humax.span("row wrapper", {}, async () => {
            await new Promise((r) => setTimeout(r, row.prompt === "question 2" ? 15 : 5));
            const spanAttrs = row.prompt === "question 2" ? humax.fingerprintAttributes(wrongFp) : attrs;
            return humax.span("model call", spanAttrs, async () => `ok ${row.prompt}`);
          });
        },
        { concurrency: 3 },
      ),
    );
    expect(out.text).toContain("Warning: spans from the task carried a different fingerprint (prompt)");

    // When all concurrent rows under a shared parent trace carry matching grandchild spans, no warning is emitted
    // even if a sibling span on the parent trace carries no fingerprint.
    const { out: cleanOut } = await humax.span("outer ci job", {}, async () => {
      const sibling = humax.span("unrelated sibling", {}, async () => {
        await new Promise((r) => setTimeout(r, 10));
      });
      const evalPromise = runEval(
        async (row) =>
          humax.span("row wrapper", {}, async () => {
            await new Promise((r) => setTimeout(r, 5));
            return humax.span("model call", attrs, async () => `ok ${row.prompt}`);
          }),
        { concurrency: 3 },
      );
      const [, res] = await Promise.all([sibling, evalPromise]);
      return res;
    });
    expect(cleanOut.text).not.toContain("Warning:");
  });

  it("attaches cleanly to BasicTracerProvider, v1 addSpanProcessor providers, and no-ops on incompatible providers", async () => {
    // BasicTracerProvider (OTel v2) with a lightweight sync context manager
    let currentCtx = context.active();
    context.setGlobalContextManager({
      active: () => currentCtx,
      with: <A extends unknown[], F extends (...args: A) => ReturnType<F>>(
        ctx: typeof currentCtx, fn: F, thisArg?: ThisParameterType<F>, ...args: A
      ) => {
        const prev = currentCtx;
        currentCtx = ctx;
        try { return fn.apply(thisArg, args); } finally { currentCtx = prev; }
      },
      bind: <T>(_ctx: typeof currentCtx, target: T) => target,
      enable() { return this; },
      disable() { return this; },
    });
    const basicExporter = new InMemorySpanExporter();
    const basicProvider = new BasicTracerProvider({ spanProcessors: [new SimpleSpanProcessor(basicExporter)] });
    trace.setGlobalTracerProvider(basicProvider);
    const { out: basicOut } = await runEval((row) =>
      humax.span("write report", {}, () => `ok ${row.prompt}`),
    );
    expect(basicOut.text).toContain("Warning: spans from the task did not carry the fingerprint uploaded by Eval.");

    trace.disable();

    // Custom v1-style provider exposing addSpanProcessor
    const added: unknown[] = [];
    const customProvider = {
      addSpanProcessor(p: unknown) { added.push(p); },
      getTracer() { return trace.getTracer("noop"); },
    };
    trace.setGlobalTracerProvider(customProvider as any);
    const observer = new EvalFingerprintObserver();
    expect(observer.ensureAttached()).toBe(true);
    expect(observer.ensureAttached()).toBe(true); // idempotent
    expect(added).toHaveLength(1);

    trace.disable();

    // Provider with _activeSpanProcessor.addSpanProcessor
    const activeAdded: unknown[] = [];
    trace.setGlobalTracerProvider({
      _activeSpanProcessor: { addSpanProcessor(p: unknown) { activeAdded.push(p); } },
      getTracer: () => trace.getTracer("noop"),
    } as any);
    expect(new EvalFingerprintObserver().ensureAttached()).toBe(true);
    expect(activeAdded).toHaveLength(1);

    trace.disable();

    // Provider with neither addSpanProcessor nor _activeSpanProcessor: safe no-op
    trace.setGlobalTracerProvider({ getTracer: () => trace.getTracer("noop") } as any);
    expect(new EvalFingerprintObserver().ensureAttached()).toBe(false);
  });

  it("handles synthetic spans without attributes and returns null when no observations are traced", () => {
    const observer = new EvalFingerprintObserver();
    const obs = observer.track("11111111111111111111111111111111", "aaaaaaaaaaaaaaaa");
    // Root span itself is ignored.
    observer.onEnd({
      spanContext: () => ({ traceId: "11111111111111111111111111111111", spanId: "aaaaaaaaaaaaaaaa", traceFlags: 1 }),
      attributes: undefined,
    } as any);
    expect(obs.childSpans).toBe(0);
    // Child span with undefined attributes is counted safely without throwing.
    observer.onEnd({
      spanContext: () => ({ traceId: "11111111111111111111111111111111", spanId: "bbbbbbbbbbbbbbbb", traceFlags: 1 }),
      parentSpanContext: { traceId: "11111111111111111111111111111111", spanId: "aaaaaaaaaaaaaaaa", traceFlags: 1 },
      attributes: undefined,
    } as any);
    observer.untrack("11111111111111111111111111111111", "aaaaaaaaaaaaaaaa");
    expect(obs.childSpans).toBe(1);
    expect(fingerprintSpanWarning(FP, [obs])).toContain("did not carry the fingerprint uploaded by Eval.");
    expect(fingerprintSpanWarning(FP, [])).toBeNull();
  });
});
