import { createHash } from "node:crypto";

import { afterEach, describe, expect, it } from "vitest";

import {
  Eval, fingerprint, HumaxError, NotApplicable, setConfig,
  type EvalOptions, type LocalScorerFn,
} from "../src/index.js";
import { BASE, experiment, FakeAQ, fakeClient, ROWS, SC1, SC3, Sink } from "./fake.js";

afterEach(() => setConfig(null));

function sha256(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function makeAq(): FakeAQ {
  const aq = new FakeAQ();
  aq.scorers.push({ id: SC3, name: "Intensity band", kind: "reported" });
  return aq;
}

function runLocal(
  aq: FakeAQ,
  localScorers: Record<string, LocalScorerFn>,
  options: Partial<EvalOptions> = {},
): Promise<{ result: Awaited<ReturnType<Eval["run"]>>; out: Sink }> {
  const out = new Sink();
  const ev = new Eval({
    dataset: "weather",
    task: (x: any) => `answer for ${x.prompt}`,
    scorers: ["States the value"],
    localScorers,
    client: fakeClient(aq),
    out,
    pollMs: 0,
    stopOnSignals: false,
    ...options,
  });
  return ev.run().then((result) => ({ result, out }));
}

function uploadedScores(aq: FakeAQ): Record<string, any> {
  const promptById = new Map(ROWS.map((r) => [r.id, r.input.prompt]));
  const body = aq.sent("POST", "/v1/experiments/upload");
  const out: Record<string, any> = {};
  for (const r of body.results) {
    out[promptById.get(r.row_id)!] = r.scores ?? null;
  }
  return out;
}

describe("Eval localScorers", () => {
  it("runs per row and uploads scores with combined scorer_ids", async () => {
    const aq = makeAq();
    const seen: Array<[string, unknown, string, Record<string, unknown>]> = [];
    const band: LocalScorerFn = ({ input, output, expected, metadata }) => {
      seen.push([input.prompt, output, expected.value, metadata]);
      return input.prompt === "question 1" ? { score: 1.0, reason: "in band" } : 0.25;
    };

    await runLocal(aq, { "Intensity band": band });
    const body = aq.sent("POST", "/v1/experiments/upload");
    expect(body.scorer_ids).toEqual([SC1, SC3]);
    expect(seen.sort((a, b) => a[0].localeCompare(b[0]))).toEqual([
      ["question 1", "answer for question 1", "answer 1", {}],
      ["question 2", "answer for question 2", "answer 2", {}],
      ["question 3", "answer for question 3", "answer 3", {}],
    ]);
    const got = uploadedScores(aq);
    expect(got["question 1"]).toEqual({ [SC3]: { score: 1, reason: "in band" } });
    expect(got["question 2"]).toEqual({ [SC3]: { score: 0.25 } });
  });

  it("maps booleans to score + passed and supports local-only runs without server scorers", async () => {
    const aq = makeAq();
    await runLocal(
      aq,
      { "Intensity band": ({ input }) => input.prompt !== "question 2" },
      { scorers: [] },
    );
    const got = uploadedScores(aq);
    expect(got["question 1"]).toEqual({ [SC3]: { score: 1, passed: true } });
    expect(got["question 2"]).toEqual({ [SC3]: { score: 0, passed: false } });
    expect(aq.sent("POST", "/v1/experiments/upload").scorer_ids).toEqual([SC3]);
  });

  it("supports async scorers, object scores with boolean score, explicit passed, and -0 normalization", async () => {
    const aq = makeAq();
    const band: LocalScorerFn = async ({ input, output }) => {
      if (input.prompt === "question 1") return { score: true, reason: "ok" };
      if (input.prompt === "question 2") return { score: 0.8, passed: false, reason: "below bar" };
      return output.endsWith("3") ? -0 : 1;
    };

    await runLocal(aq, { "Intensity band": band });
    const got = uploadedScores(aq);
    expect(got["question 1"]).toEqual({ [SC3]: { score: 1, passed: true, reason: "ok" } });
    expect(got["question 2"]).toEqual({ [SC3]: { score: 0.8, passed: false, reason: "below bar" } });
    expect(got["question 3"]).toEqual({ [SC3]: { score: 0 } });
    expect(Object.is(got["question 3"][SC3].score, 0)).toBe(true);
  });

  it("records thrown sync errors, async rejections, and invalid returns as scorer errors, never 0", async () => {
    const aq = makeAq();
    const band: LocalScorerFn = async ({ input }) => {
      if (input.prompt === "question 1") throw new RangeError("one_rm");
      if (input.prompt === "question 2") return 1.5;
      return "fine" as unknown as number;
    };

    await runLocal(aq, { "Intensity band": band });
    const got = uploadedScores(aq);
    expect(got["question 1"]).toEqual({ [SC3]: { error: "RangeError: one_rm" } });
    expect(got["question 2"][SC3].error).toContain("1.5");
    expect(got["question 2"][SC3]).not.toHaveProperty("score");
    expect(got["question 3"][SC3].error).toContain("string");
  });

  it.each([
    ["NaN", Number.NaN],
    ["Infinity", Number.POSITIVE_INFINITY],
    ["-Infinity", Number.NEGATIVE_INFINITY],
    ["negative", -0.01],
    ["undefined", undefined],
    ["null", null],
    ["array", [1]],
    ["empty object", {}],
  ])("rejects invalid scorer return (%s) as an error, never 0 or not_applicable", async (_label, badValue) => {
    const aq = makeAq();
    await runLocal(aq, { "Intensity band": () => badValue as any }, { scorers: [] });
    const got = uploadedScores(aq);
    for (const entry of Object.values(got)) {
      expect(entry[SC3]).toHaveProperty("error");
      expect(entry[SC3]).not.toHaveProperty("score");
      expect(entry[SC3]).not.toHaveProperty("not_applicable");
    }
  });

  it("does not run local scorers or send scores for rows where the task failed", async () => {
    const aq = makeAq();
    const calls: unknown[] = [];
    const task = (x: any) => {
      if (x.prompt === "question 2") throw new Error("boom");
      return "ok";
    };

    await runLocal(
      aq,
      { "Intensity band": (ctx) => { calls.push(ctx); return 1; } },
      { task },
    );
    const got = uploadedScores(aq);
    expect(got["question 2"]).toBeNull();
    expect(calls).toHaveLength(2);
  });

  it("validates localScorers inputs and saved reported scorers before running any task", async () => {
    const aq = makeAq();
    const ran: unknown[] = [];

    // Non-reported scorer
    await expect(
      runLocal(aq, { "States the value": () => 1 }, { task: (x) => { ran.push(x); return "ok"; } }),
    ).rejects.toThrow(/Reported by your code/);
    expect(ran).toEqual([]);

    // Unknown scorer
    await expect(runLocal(aq, { "No such scorer": () => 1 })).rejects.toThrow(HumaxError);

    // Non-function value in constructor
    expect(() => new Eval({
      dataset: "weather",
      task: () => "ok",
      localScorers: { "Intensity band": "not a function" as unknown as LocalScorerFn },
    })).toThrow(/function/);

    // Blank scorer name in constructor
    expect(() => new Eval({
      dataset: "weather",
      task: () => "ok",
      localScorers: { "   ": () => 1 },
    })).toThrow(HumaxError);

    // Non-object localScorers in constructor
    expect(() => new Eval({
      dataset: "weather",
      task: () => "ok",
      localScorers: [] as unknown as Record<string, LocalScorerFn>,
    })).toThrow(HumaxError);

    // Duplicate local scorer keys resolving to the same saved scorer
    await expect(
      runLocal(
        aq,
        { "Intensity band": () => 1, "intensity band": () => 0 },
        { scorers: [], task: (x) => { ran.push(x); return "ok"; } },
      ),
    ).rejects.toThrow(/more than once/);
    expect(ran).toEqual([]);
  });

  it("requires a local function when compareTo base or scorers includes a reported scorer", async () => {
    const aq = makeAq();
    aq.base = experiment(BASE, "Current version", {
      role: "current",
      source: "sdk",
      scorers: [
        { id: SC1, name: "States the value", kind: "contains" },
        { id: SC3, name: "Intensity band", kind: "reported" },
      ],
    });

    await expect(
      runLocal(aq, {}, { compareTo: "current", scorers: [] }),
    ).rejects.toThrow(/Intensity band.*localScorers/s);

    await expect(
      runLocal(aq, {}, { scorers: ["States the value", "Intensity band"] }),
    ).rejects.toThrow(/Intensity band.*localScorers/s);

    await runLocal(aq, { "Intensity band": () => 1 }, { compareTo: "current", scorers: [] });
    expect(aq.sent("POST", "/v1/experiments/upload").scorer_ids).toEqual([SC1, SC3]);
  });

  it("reads /v1/scorers only once for multiple local scorers", async () => {
    const aq = makeAq();
    aq.scorers.push({ id: "5c000000-0000-0000-0000-000000000004", name: "Fabricated metrics", kind: "reported" });
    await runLocal(aq, { "Intensity band": () => 1, "Fabricated metrics": () => 1 }, { scorers: [] });
    const scorerGets = aq.calls.filter(([m, p]) => m === "GET" && p === "/v1/scorers");
    expect(scorerGets).toHaveLength(1);
  });

  it("supports NotApplicable exception and not_applicable / notApplicable return objects", async () => {
    const aq = makeAq();
    const band: LocalScorerFn = ({ input }) => {
      if (input.prompt === "question 1") throw new NotApplicable("No workout fields on this row.");
      if (input.prompt === "question 2") return { not_applicable: true };
      return { notApplicable: false, score: 1.0 };
    };

    await runLocal(aq, { "Intensity band": band }, { scorers: [] });
    const got = uploadedScores(aq);
    expect(got["question 1"]).toEqual({ [SC3]: { not_applicable: true, reason: "No workout fields on this row." } });
    expect(got["question 2"]).toEqual({ [SC3]: { not_applicable: true } });
    expect(got["question 3"]).toEqual({ [SC3]: { score: 1 } });
  });

  it("rejects not_applicable combined with a score, passed, or error", async () => {
    const aq = makeAq();
    await runLocal(aq, { "Intensity band": () => ({ not_applicable: true, score: 1.0 }) }, { scorers: [] });
    const got = uploadedScores(aq);
    for (const entry of Object.values(got)) {
      expect(entry[SC3].error).toContain("not_applicable");
      expect(entry[SC3]).not.toHaveProperty("not_applicable");
    }
  });

  it("preserves judge cost, model, and usage on NotApplicable and isolates unreadable return/usage getters", async () => {
    const aq = makeAq();
    const judge: LocalScorerFn = ({ input }) => {
      if (input.prompt === "question 1") {
        throw new NotApplicable("No workout.", {
          costUsd: 0.002,
          model: "anthropic/claude-sonnet-5-5",
          usage: { inputTokens: 80, outputTokens: 12 },
        });
      }
      if (input.prompt === "question 2") {
        const broken: Record<string, unknown> = {};
        Object.defineProperty(broken, "score", {
          get() { throw new Error("boom"); },
        });
        return broken as any;
      }
      const brokenUsage: Record<string, unknown> = {};
      Object.defineProperty(brokenUsage, "prompt_tokens", {
        get() { throw new Error("usage boom"); },
      });
      throw new NotApplicable("No workout.", { usage: brokenUsage });
    };

    await runLocal(aq, { "Intensity band": judge }, { scorers: [] });
    const got = uploadedScores(aq);
    expect(got["question 1"]).toEqual({
      [SC3]: {
        not_applicable: true,
        reason: "No workout.",
        cost_usd: "0.002",
        model: "anthropic/claude-sonnet-5-5",
        tokens_in: 80,
        tokens_out: 12,
      },
    });
    expect(got["question 2"][SC3].error).toContain("Could not read what the scorer returned");
    expect(got["question 3"][SC3].error).toContain("Could not read the judge usage of NotApplicable");
  });

  it("uploads local judge cost, model, and token usage, warns on invalid values, and keeps cost on bad scores", async () => {
    const aq = makeAq();
    const judge: LocalScorerFn = ({ input }) => {
      if (input.prompt === "question 1") {
        return {
          score: 0.75,
          reason: "Rated 4 of 5.",
          cost_usd: 0.0123,
          model: "anthropic/claude-sonnet-5-5",
          usage: { prompt_tokens: 900, completion_tokens: 120 },
        };
      }
      if (input.prompt === "question 2") {
        return {
          score: 1.0,
          costUsd: "a lot",
          model: "claude sonnet",
          usage: { input_tokens: -1 },
        };
      }
      return { score: 4, cost_usd: 0.01 };
    };

    const { out } = await runLocal(
      aq,
      { "Intensity band": judge },
      { scorers: [], model: "vertex_ai/gemini-3.8-flash" },
    );
    const got = uploadedScores(aq);
    expect(got["question 1"][SC3]).toEqual({
      score: 0.75,
      reason: "Rated 4 of 5.",
      cost_usd: "0.0123",
      model: "anthropic/claude-sonnet-5-5",
      tokens_in: 900,
      tokens_out: 120,
    });
    expect(got["question 2"][SC3]).toEqual({ score: 1 });
    expect(out.text).toContain("Left out");
    expect(got["question 3"][SC3].error).toBeTruthy();
    expect(got["question 3"][SC3].cost_usd).toBe("0.01");
  });

  it("attaches check versions to upload fingerprint and respects humaxVersion", async () => {
    const aq = makeAq();
    const fn: LocalScorerFn = ({ output }) => Boolean(output);
    const fp = fingerprint({ prompt: "You are helpful." });
    const fpCopy = { ...fp };

    await runLocal(aq, { "Intensity band": fn }, { scorers: [], fingerprint: fp });
    const body = aq.sent("POST", "/v1/experiments/upload");
    expect(body.fingerprint).toEqual({
      ...fpCopy,
      checks: { [SC3]: sha256(fn.toString()) },
    });
    // Caller's fingerprint object is never mutated.
    expect(fp).toEqual(fpCopy);

    const aq2 = makeAq();
    const versioned: LocalScorerFn = Object.assign(({ output }: any) => Boolean(output), { humaxVersion: "v4" });
    await runLocal(aq2, { "Intensity band": versioned }, { scorers: [] });
    expect(aq2.sent("POST", "/v1/experiments/upload").fingerprint).toEqual({
      version: 1,
      checks: { [SC3]: sha256("v4") },
    });

    const aq3 = makeAq();
    const badVersioned: LocalScorerFn = Object.assign(() => true, { humaxVersion: "   " });
    await expect(runLocal(aq3, { "Intensity band": badVersioned }, { scorers: [] })).rejects.toThrow(/humaxVersion/);

    const aq4 = makeAq();
    const boundFn: LocalScorerFn = (({ output }: any) => Boolean(output)).bind(null);
    const { out } = await runLocal(aq4, { "Intensity band": boundFn }, { scorers: [] });
    expect(out.text).toContain("Left out the version of the check Intensity band");
    expect(aq4.sent("POST", "/v1/experiments/upload").fingerprint).toBeUndefined();
  });

  it("truncates long scorer reasons to 2000 chars and long thrown errors to 300 chars", async () => {
    const aq = makeAq();
    const band: LocalScorerFn = ({ input }) => {
      if (input.prompt === "question 1") return { score: 1, reason: "r".repeat(2500) };
      if (input.prompt === "question 2") throw new NotApplicable("n".repeat(2500));
      throw new Error("e".repeat(500));
    };
    await runLocal(aq, { "Intensity band": band }, { scorers: [] });
    const got = uploadedScores(aq);
    expect(got["question 1"][SC3].reason).toHaveLength(2000);
    expect(got["question 2"][SC3].reason).toHaveLength(2000);
    expect(got["question 3"][SC3].error).toHaveLength(300);
  });

  it("isolates mutable input, output, metadata, and expected across local scorers and uploaded results", async () => {
    const sc4 = "5c000000-0000-0000-0000-000000000004";
    const aq = makeAq();
    aq.scorers.push({ id: sc4, name: "Second check", kind: "reported" });
    const client = fakeClient(aq);
    client.rows = async () => [{
      id: ROWS[0].id,
      input: { prompt: "question 1", nested: { list: [1] } },
      expected: { value: "answer 1", items: ["ok"] },
      metadata: { group: "alpha", flags: { active: true } },
    }];
    const seenBySecond: Array<Record<string, unknown>> = [];

    await runLocal(
      aq,
      {
        "Intensity band": ({ input, output, metadata, expected }) => {
          input.nested.list.push(999);
          output.tags.push("tampered");
          (metadata.flags as { active: boolean }).active = false;
          expected.items.push("tampered");
          return 1;
        },
        "Second check": ({ input, output, metadata, expected }) => {
          seenBySecond.push({ input, output, metadata, expected });
          return 1;
        },
      },
      {
        client,
        scorers: [],
        task: () => ({ tags: ["clean"] }),
      },
    );

    expect(seenBySecond).toEqual([{
      input: { prompt: "question 1", nested: { list: [1] } },
      output: { tags: ["clean"] },
      metadata: { group: "alpha", flags: { active: true } },
      expected: { value: "answer 1", items: ["ok"] },
    }]);
    const uploaded = aq.sent("POST", "/v1/experiments/upload").results[0];
    expect(uploaded.output).toEqual({ tags: ["clean"] });
  });

  it("handles null-prototype scorer reasons and NotApplicable usage errors without crashing", async () => {
    const aq = makeAq();
    const brokenUsage: Record<string, unknown> = {};
    Object.defineProperty(brokenUsage, "input_tokens", {
      get() {
        throw Object.create(null);
      },
    });
    const band: LocalScorerFn = ({ input }) => {
      if (input.prompt === "question 1") return { score: 1, reason: Object.create(null) as unknown as string };
      if (input.prompt === "question 2") throw new NotApplicable("skip", { usage: brokenUsage });
      return 1;
    };

    await runLocal(aq, { "Intensity band": band }, { scorers: [] });
    const got = uploadedScores(aq);
    expect(got["question 1"][SC3].score).toBe(1);
    expect(typeof got["question 1"][SC3].reason).toBe("string");
    expect(got["question 2"][SC3].error).toContain("Could not read the judge usage of NotApplicable");
  });

  it("handles throwing getPrototypeOf Proxy and hostile NotApplicable.message without crashing Eval.run", async () => {
    const aq = makeAq();
    const throwingProto = new Proxy({}, {
      getPrototypeOf() { throw new Error("proto boom"); },
    });
    const throwingMsgNa = new NotApplicable("ok");
    Object.defineProperty(throwingMsgNa, "message", {
      get() { throw new Error("msg boom"); },
    });
    const nullProtoMsgNa = new NotApplicable("ok");
    Object.defineProperty(nullProtoMsgNa, "message", {
      value: Object.create(null),
    });
    const band: LocalScorerFn = ({ input }) => {
      if (input.prompt === "question 1") throw throwingProto;
      if (input.prompt === "question 2") throw throwingMsgNa;
      throw nullProtoMsgNa;
    };

    await runLocal(aq, { "Intensity band": band }, { scorers: [] });
    const got = uploadedScores(aq);
    expect(typeof got["question 1"][SC3].error).toBe("string");
    expect(got["question 2"][SC3]).toEqual({ not_applicable: true });
    expect(got["question 3"][SC3].not_applicable).toBe(true);
    expect(typeof got["question 3"][SC3].reason).toBe("string");
  });
});
