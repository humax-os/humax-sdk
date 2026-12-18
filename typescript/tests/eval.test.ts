import { afterEach, describe, expect, it } from "vitest";

import { jsonable, resolvePlan } from "../src/evals.js";
import { AQError, Client, Eval, getDataset, getScorer, listDatasets, listScorers, RegressionError, setConfig,
         type EvalOptions } from "../src/index.js";
import { AGENT, BASE, comparison, DS, experiment, FakeAQ, fakeClient, RESULT, ROWS, SC1, SCORING_PROBLEMS, Sink,
         testConfig, withScoringProblem } from "./fake.js";

afterEach(() => setConfig(null));

function make(aq: FakeAQ, options: Partial<EvalOptions> = {}): [Eval, Sink] {
  const out = new Sink();
  const ev = new Eval({
    dataset: "weather", task: (x: any) => `answer for ${x.prompt}`, scorers: ["States the value"],
    client: fakeClient(aq), out, pollMs: 0, stopOnSignals: false, ...options,
  });
  return [ev, out];
}

async function rejected(promise: Promise<unknown>): Promise<AQError> {
  try {
    await promise;
  } catch (err) {
    expect(err).toBeInstanceOf(AQError);
    return err as AQError;
  }
  throw new Error("nothing was thrown");
}

describe("Eval", () => {
  it("runs and labels only assigned Practice inputs when requested", async () => {
    const aq = new FakeAQ();
    const client = fakeClient(aq);
    const rows = ROWS.map((r, i) => ({...r, split: ["development", "held_out", null][i]}));
    const seen: string[] = [];
    client.rows = async (_dataset, _version, split) => {
      expect(split).toBe("development");
      return rows;
    };
    const [ev] = make(aq, { client, rowScope: "development", task: (input) => { seen.push(input.prompt); return "ok"; } });
    await ev.run();
    expect(seen).toEqual(["question 1"]);
    expect(aq.sent("POST", "/v1/experiments/upload").row_scope).toBe("development");
  });

  it("runs the task per row and uploads the outputs", async () => {
    const aq = new FakeAQ();
    const seen: any[] = [];
    function myTask(value: any) {
      seen.push(value);
      return { result: `answer for ${value.prompt}` };
    }
    const [ev, out] = make(aq, { task: myTask });
    const result = await ev.run();
    expect(aq.rowSplits).toEqual(["all"]);
    expect(seen.map((v) => v.prompt).sort()).toEqual(["question 1", "question 2", "question 3"]);
    const body = aq.sent("POST", "/v1/experiments/upload");
    expect([body.dataset_id, body.dataset_version, body.scorer_ids]).toEqual([DS, 3, [SC1]]);
    expect([body.agent_id, body.repeats, body.task_label]).toEqual([AGENT, 1, "myTask"]);
    expect(body.sdk_version).toMatch(/^ts-/);
    expect(new Set(body.results.map((r: any) => r.row_id))).toEqual(new Set(ROWS.map((r) => r.id)));
    const first = body.results.find((r: any) => r.row_id === ROWS[0].id);
    expect(first.output).toEqual({ result: "answer for question 1" });
    expect(first.attempt).toBe(0);
    expect(Number.isInteger(first.latency_ms)).toBe(true);
    expect("status" in first).toBe(false);
    expect(result.experiment.status).toBe("completed");
    expect(result.exitCode).toBe(0);
    expect(result.compare).toBeNull();
    expect(out.text).toContain(`Open the experiment: https://app.test/#/agents/${AGENT}/experiments/`);
    expect(aq.calls.some(([, p]) => p === "/v1/compare")).toBe(false);
  });

  it("sends a task that throws as an error, not a score", async () => {
    const aq = new FakeAQ();
    const flaky = (value: any) => {
      if (value.prompt === "question 2") throw new RangeError("model timed out");
      return "ok";
    };
    const [ev, out] = make(aq, { task: flaky });
    const result = await ev.run();
    const bad = aq.sent("POST", "/v1/experiments/upload").results.filter((r: any) => r.status === "error");
    expect(bad).toHaveLength(1);
    expect(bad[0].error).toBe("RangeError: model timed out");
    expect("output" in bad[0]).toBe(false);
    expect(result.errors).toEqual(["RangeError: model timed out"]);
    expect(out.text).toContain("1 task errors");
  });

  it("sends outputs that are not JSON as text", async () => {
    class Answer {
      toString() {
        return "framework answer";
      }
    }
    const aq = new FakeAQ();
    await make(aq, { task: () => new Answer() })[0].run();
    const outputs = new Set(aq.sent("POST", "/v1/experiments/upload").results.map((r: any) => r.output));
    expect(outputs).toEqual(new Set(["framework answer"]));
  });

  it("strips undefined fields from plain objects and handles null-prototype objects with NaN", async () => {
    const aq = new FakeAQ();
    await make(aq, { task: () => ({ answer: "42", citation: undefined }) })[0].run();
    const uploaded = aq.sent("POST", "/v1/experiments/upload").results.map((r: any) => r.output);
    expect(uploaded[0]).toEqual({ answer: "42" });
    expect(jsonable([1, undefined, { a: 2, b: undefined }])).toEqual([1, null, { a: 2 }]);

    const nullProtoNaN = Object.assign(Object.create(null), { x: Number.NaN });
    expect(() => jsonable(nullProtoNaN)).not.toThrow();
    expect(jsonable(nullProtoNaN)).toBe("[object Object]");
  });

  it("awaits async tasks", async () => {
    const aq = new FakeAQ();
    await make(aq, { task: async () => "async answer" })[0].run();
    const outputs = new Set(aq.sent("POST", "/v1/experiments/upload").results.map((r: any) => r.output));
    expect(outputs).toEqual(new Set(["async answer"]));
  });

  it("runs no more tasks at once than the concurrency", async () => {
    const aq = new FakeAQ();
    let running = 0;
    let most = 0;
    const task = async () => {
      running += 1;
      most = Math.max(most, running);
      await new Promise((r) => setTimeout(r, 5));
      running -= 1;
      return "a";
    };
    await make(aq, { task, concurrency: 2, repeats: 2 })[0].run();
    expect(most).toBe(2);
  });

  it.each([Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, "2" as unknown as number, null as unknown as number])(
    "rejects non-finite or non-number concurrency: %s",
    (concurrency) => {
      expect(() => new Eval({ dataset: "weather", task: (x) => x, concurrency })).toThrow(AQError);
    },
  );

  it.each([
    0,
    -1,
    1.5,
    Number.NaN,
    Number.POSITIVE_INFINITY,
    Number.NEGATIVE_INFINITY,
    Number.MAX_SAFE_INTEGER + 1,
    "2" as unknown as number,
    null as unknown as number,
  ])("rejects invalid repeats in constructor and resolvePlan: %s", async (repeats) => {
    expect(() => new Eval({ dataset: "weather", task: (x) => x, repeats })).toThrow(AQError);
    if (repeats !== null) {
      await expect(resolvePlan(fakeClient(new FakeAQ()), "weather", { scorers: ["Short"], repeats })).rejects.toThrow(AQError);
    }
  });

  it("rejects zero or negative datasetVersion in resolvePlan instead of falling back to latest", async () => {
    const client = fakeClient(new FakeAQ());
    for (const version of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      await expect(resolvePlan(client, "weather", { scorers: ["Short"], version })).rejects.toThrow(AQError);
    }
  });

  it("records unstringifiable and throwing-getter task errors without crashing the run", async () => {
    const aq = new FakeAQ();
    const throwingToString = {
      toString() {
        throw new Error("toString boom");
      },
    };
    const throwingGetter = new Error("hidden");
    Object.defineProperty(throwingGetter, "message", {
      get() {
        throw new Error("message boom");
      },
    });
    const [ev] = make(aq, {
      task: (value: any) => {
        if (value.prompt === "question 1") throw Object.create(null);
        if (value.prompt === "question 2") throw throwingToString;
        throw throwingGetter;
      },
    });
    const result = await ev.run();
    const uploaded = aq.sent("POST", "/v1/experiments/upload").results;
    expect(uploaded).toHaveLength(3);
    expect(uploaded.every((r: any) => r.status === "error" && typeof r.error === "string" && r.error.length > 0)).toBe(true);
    expect(result.errors).toHaveLength(3);
  });

  it("isolates mutable row inputs across repeats while preserving class instances and non-cloneable fields", async () => {
    const aq = new FakeAQ();
    const client = fakeClient(aq);
    const sourceRows = [
      { id: ROWS[0].id, input: { prompt: "q1", tags: ["a"], nested: { count: 0 } } },
    ];
    client.rows = async () => sourceRows;
    const observed: Array<{ tags: string[]; count: number }> = [];
    const [ev] = make(aq, {
      client,
      repeats: 2,
      concurrency: 1,
      task: (input: any) => {
        observed.push({ tags: [...input.tags], count: input.nested.count });
        input.tags.push("mutated");
        input.nested.count += 1;
        return "ok";
      },
    });
    await ev.run();
    expect(observed).toEqual([
      { tags: ["a"], count: 0 },
      { tags: ["a"], count: 0 },
    ]);
    expect(sourceRows[0].input).toEqual({ prompt: "q1", tags: ["a"], nested: { count: 0 } });

    class Box {
      constructor(readonly label: string) {}
    }
    const aq2 = new FakeAQ();
    const client2 = fakeClient(aq2);
    const helper = () => "hi";
    client2.rows = async () => [
      { id: ROWS[0].id, input: new Box("kept") },
      { id: ROWS[1].id, input: { label: "fn", fn: helper } },
    ];
    const seenKinds: string[] = [];
    const [ev2] = make(aq2, {
      client: client2,
      concurrency: 1,
      task: (input: any) => {
        if (input instanceof Box) {
          seenKinds.push(`box:${input.label}`);
        } else {
          input.extra = true;
          seenKinds.push(`fn:${input.fn()}`);
        }
        return "ok";
      },
    });
    await ev2.run();
    expect(seenKinds).toEqual(["box:kept", "fn:hi"]);
  });

  it("takes the version, repeats and scorers from the compare_to experiment", async () => {
    const aq = new FakeAQ();
    aq.base.dataset_version = 2;
    aq.base.repeats = 2;
    const [ev, out] = make(aq, { compareTo: "current", scorers: [] });
    await ev.run();
    const body = aq.sent("POST", "/v1/experiments/upload");
    expect([body.dataset_version, body.repeats, body.scorer_ids]).toEqual([2, 2, [SC1]]);
    expect(body.results).toHaveLength(6);
    expect(new Set(body.results.map((r: any) => r.attempt))).toEqual(new Set([0, 1]));
    expect(aq.calls.some(([m, p]) => m === "GET" && p === "/v1/compare")).toBe(true);
    expect(out.text).toContain(`/compare?base=${BASE}&candidate=`);
    expect(out.text).toContain('Compared with "Current version" on 3 matched rows');
  });

  it("throws a RegressionError naming the scorers with failOn", async () => {
    const aq = new FakeAQ();
    aq.compare = comparison("regression");
    const [ev, out] = make(aq, { compareTo: "current", failOn: "regression" });
    const err = await rejected(ev.run());
    expect(err).toBeInstanceOf(RegressionError);
    expect(err.message).toContain("States the value");
    expect(out.text).toContain("Regression");
    expect(out.text).toContain("worse on 5.");
  });

  it("returns the result with failOn when there is no regression", async () => {
    const result = await make(new FakeAQ(), { compareTo: "current", failOn: "regression" })[0].run();
    expect(result.verdict).toBe("no_clear_difference");
    expect(result.regression).toBe(false);
    expect(result.exitCode).toBe(0);
  });

  it("reports a regression without failOn and does not throw", async () => {
    const aq = new FakeAQ();
    aq.compare = comparison("regression");
    const result = await make(aq, { compareTo: "current" })[0].run();
    expect(result.regression).toBe(true);
    expect(result.exitCode).toBe(0);
  });

  it.each(["errors", "no_rows_matched", "not_completed"])("never passes failOn when it cannot judge: %s", async (kind) => {
    const aq = new FakeAQ();
    if (kind === "no_rows_matched") aq.compare = comparison("no_clear_difference", 0);
    if (kind === "not_completed") aq.result = experiment(RESULT, "x", { status: "failed", stop_reason: "Scoring failed." });
    if (kind === "errors") aq.result.summary!.target_errors = 3;
    const task = kind === "errors" ? () => { throw new Error("no"); } : () => "a";
    const err = await rejected(make(aq, { task, compareTo: "current", failOn: "regression" })[0].run());
    expect(err).not.toBeInstanceOf(RegressionError);
    expect(err.detail).toBeTruthy();
  });

  it("lets a few task errors through with allowErrors", async () => {
    const aq = new FakeAQ();
    Object.assign(aq.result.summary!, { ok: 2, target_errors: 1 });
    aq.result.summary!.scorers![0].scored = 2;
    const result = await make(aq, { compareTo: "current", failOn: "regression", allowErrors: 1 })[0].run();
    expect(result.exitCode).toBe(0);
  });

  it.each(SCORING_PROBLEMS)("does not pass a gate with unavailable scoring: %s", async (problem) => {
    const [ev] = make(withScoringProblem(problem), { compareTo: "current", failOn: "regression", allowErrors: 99 });
    const err = await rejected(ev.run());
    expect(err).not.toBeInstanceOf(RegressionError);
    expect(err.message.toLowerCase()).toMatch(/scor|judged/);
  });

  it("keeps pending scoring unjudged without a gate", async () => {
    const err = await rejected(make(withScoringProblem("pending"))[0].run());
    expect(err.message).toContain("Still waiting for: States the value");
  });

  it("prints an unknown API difference without throwing", async () => {
    const [ev, out] = make(withScoringProblem("unscored"), { compareTo: "current" });
    const result = await ev.run();
    expect(result.compare!.scorers[0].difference).toBeNull();
    expect(out.text).toContain("mean");
    expect(out.text).toContain("unknown to unknown (unknown)");
  });

  it("prints an omitted API difference as unknown without throwing", async () => {
    const [ev, out] = make(withScoringProblem("missing_difference"), { compareTo: "current" });
    const result = await ev.run();
    expect(result.compare!.scorers[0]).not.toHaveProperty("difference");
    expect(out.text).toContain("(unknown)");
  });

  it("explains setup mistakes plainly", async () => {
    const aq = new FakeAQ();
    expect(() => new Eval({ dataset: "weather", task: (x) => x, scorers: ["a"], failOn: "regression" }))
      .toThrow(/compareTo/);
    expect((await rejected(make(aq, { scorers: ["Nope"] })[0].run())).message).toContain("States the value");
    expect((await rejected(make(aq, { scorers: [] })[0].run())).message.toLowerCase()).toContain("scorer");
    expect((await rejected(make(aq, { agent: "ghost" })[0].run())).message).toContain("my-agent");
  });

  it("picks the agent from the init project when it matches", async () => {
    const aq = new FakeAQ();
    await make(aq)[0].run();
    expect(aq.sent("POST", "/v1/experiments/upload").agent_id).toBe(AGENT);
  });

  it("sends the budget as text", async () => {
    const aq = new FakeAQ();
    await make(aq, { budgetUsd: 2.5 })[0].run();
    expect(aq.sent("POST", "/v1/experiments/upload").budget_usd).toBe("2.5");
  });

  it("cancels the experiment in AQ when stopped while AQ scores", async () => {
    const aq = new FakeAQ();
    aq.statuses = ["running"];
    const stop = new AbortController();
    const [ev] = make(aq, { signal: stop.signal });
    const client = ev.options.client!;
    const original = client.experiment.bind(client);
    client.experiment = async (id: string) => {
      stop.abort();
      return original(id);
    };
    const err = await rejected(ev.run());
    expect(err.code).toBe("stopped");
    expect(aq.calls.some(([m, p]) => m === "POST" && p.endsWith("/cancel"))).toBe(true);
  });
});

describe("datasets and scorers", () => {
  it("reads what was set up in the app", async () => {
    const client = fakeClient(new FakeAQ());
    expect((await listDatasets(client)).map((d) => d.name)).toEqual(["weather"]);
    const ds = await getDataset("weather", undefined, client);
    expect(ds.version).toBe(3);
    expect(ds.rows).toHaveLength(3);
    expect(ds.rows[0].expected).toEqual({ value: "answer 1" });
    expect((await getDataset("weather", 1, client)).version).toBe(1);
    expect(new Set((await listScorers(client)).map((s) => s.name))).toEqual(new Set(["States the value", "Short"]));
    expect((await getScorer("Short", client)).kind).toBe("length");
  });

  it("passes explicit version 0 in getDataset instead of substituting current_version", async () => {
    const fake = new FakeAQ();
    const urls: string[] = [];
    const client = new Client({
      config: testConfig(),
      fetch: async (input: string, init: RequestInit) => {
        urls.push(input);
        return fake.fetch(input, init);
      },
      sleep: async () => {},
    });
    const v0 = await getDataset("weather", 0, client);
    expect(v0.version).toBe(0);
    expect(urls.find((u) => u.includes("/rows"))).toContain("version=0");
    expect((await getDataset("weather", null, client)).version).toBe(3);
  });

  it("rejects dataset and scorer helpers when unconfigured instead of throwing synchronously", async () => {
    const keys = ["HUMAX_API_KEY", "HUMAX_ENDPOINT", "AQ_API_KEY", "AQ_ENDPOINT"];
    const saved = Object.fromEntries(keys.map((k) => [k, process.env[k]]));
    for (const k of keys) delete process.env[k];
    setConfig(null);
    try {
      for (const invoke of [
        () => listDatasets(),
        () => listScorers(),
        () => getScorer("Short"),
        () => getDataset("weather"),
      ]) {
        let pending: Promise<unknown> | undefined;
        expect(() => { pending = invoke(); }).not.toThrow();
        await expect(pending).rejects.toBeInstanceOf(AQError);
      }
    } finally {
      for (const [k, v] of Object.entries(saved)) {
        if (v === undefined) delete process.env[k];
        else process.env[k] = v;
      }
    }
  });
});
