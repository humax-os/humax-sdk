import { inspect } from "node:util";

import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  Client, Eval, FINAL_CHECK_GRANT_HEADER, HumaxError, resolveFinalCheckGrant, setConfig,
  type EvalOptions,
} from "../src/index.js";
import { paging } from "../src/client.js";
import * as report from "../src/report.js";
import { BASE, DS, FakeAQ, fakeClient, ROWS, Sink } from "./fake.js";

const ENV = ["HUMAX_FINAL_CHECK_GRANT", "AQ_FINAL_CHECK_GRANT"];
let savedEnv: Record<string, string | undefined>;

beforeEach(() => {
  savedEnv = Object.fromEntries(ENV.map((k) => [k, process.env[k]]));
  for (const k of ENV) delete process.env[k];
});

afterEach(() => {
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  setConfig(null);
});

interface RecordedCall {
  method: string;
  path: string;
  grant: string | null;
}

function makeRecordingClient(aq: FakeAQ): { client: Client; recorded: RecordedCall[] } {
  const recorded: RecordedCall[] = [];
  const baseClient = fakeClient(aq);
  const client = new Client({
    config: baseClient.config,
    sleep: async () => {},
    fetch: async (input: string, init: RequestInit) => {
      const url = new URL(input);
      const headers = (init.headers ?? {}) as Record<string, string>;
      recorded.push({
        method: init.method ?? "GET",
        path: url.pathname,
        grant: headers[FINAL_CHECK_GRANT_HEADER] ?? null,
      });
      return aq.fetch(input, init);
    },
  });
  return { client, recorded };
}

function withHeldOutRow(aq: FakeAQ, fn: (rows: Array<Record<string, unknown>>) => void = () => {}): void {
  const originalFetch = aq.fetch;
  const rows = ROWS.map((r, i) => ({ ...r, split: i === 2 ? "held_out" : "development" }));
  fn(rows);
  (aq as { fetch: typeof aq.fetch }).fetch = async (input: string, init: RequestInit) => {
    const url = new URL(input);
    if ((init.method ?? "GET") === "GET" && url.pathname === `/v1/datasets/${DS}/rows`) {
      const offset = Number(url.searchParams.get("offset") ?? 0);
      const limit = Number(url.searchParams.get("limit") ?? 1000);
      aq.calls.push(["GET", url.pathname, null]);
      aq.rowsPages.push(offset);
      aq.rowSplits.push(url.searchParams.get("split"));
      return new Response(JSON.stringify(rows.slice(offset, offset + limit)), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return originalFetch(input, init);
  };
}

function makeEval(client: Client, options: Partial<EvalOptions> = {}): [Eval, Sink] {
  const out = new Sink();
  const ev = new Eval({
    dataset: "weather",
    task: () => "answer",
    scorers: ["States the value"],
    client,
    out,
    pollMs: 0,
    stopOnSignals: false,
    ...options,
  });
  return [ev, out];
}

describe("D-035 Final check grant and held_out rowScope", () => {
  it("attaches X-Humax-Final-Check-Grant only on rows and upload for held_out Eval", async () => {
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    const { client, recorded } = makeRecordingClient(aq);
    const grant = "fcg_live_explicit_secret_123";
    const [ev] = makeEval(client, { rowScope: "held_out", finalCheckGrant: grant });
    const result = await ev.run();

    expect(result.experiment.id).toBe(aq.result.id);
    const grantCalls = recorded.filter((c) => c.grant === grant).map((c) => [c.method, c.path]);
    expect(grantCalls).toEqual([
      ["GET", `/v1/datasets/${DS}/rows`],
      ["POST", "/v1/experiments/upload"],
    ]);
    const nonGrantCalls = recorded.filter((c) => c.grant === null).map((c) => [c.method, c.path]);
    expect(nonGrantCalls).toContainEqual(["GET", "/v1/datasets"]);
    expect(nonGrantCalls).toContainEqual(["GET", "/v1/scorers"]);
    expect(nonGrantCalls).toContainEqual(["GET", `/v1/experiments/${aq.result.id}`]);

    const uploadBody = aq.sent("POST", "/v1/experiments/upload");
    expect(uploadBody.row_scope).toBe("held_out");
    expect(uploadBody.results.map((r: { row_id: string }) => r.row_id)).toEqual([ROWS[2].id]);
    expect(JSON.stringify(uploadBody)).not.toContain(grant);
  });

  it("uses HUMAX_FINAL_CHECK_GRANT fallback on held_out rows (across pages) and held_out Eval", async () => {
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    const { client, recorded } = makeRecordingClient(aq);
    const envGrant = "fcg_env_secret_456";
    process.env.HUMAX_FINAL_CHECK_GRANT = envGrant;

    const oldPageSize = paging.size;
    paging.size = 2;
    try {
      const rows = await client.rows(DS, 3, "held_out");
      expect(rows).toHaveLength(3);
      expect(recorded).toEqual([
        { method: "GET", path: `/v1/datasets/${DS}/rows`, grant: envGrant },
        { method: "GET", path: `/v1/datasets/${DS}/rows`, grant: envGrant },
      ]);

      recorded.length = 0;
      const [ev] = makeEval(client, { rowScope: "held_out" });
      await ev.run();
      expect(recorded.filter((c) => c.grant === envGrant).map((c) => [c.method, c.path])).toEqual([
        ["GET", `/v1/datasets/${DS}/rows`],
        ["GET", `/v1/datasets/${DS}/rows`],
        ["POST", "/v1/experiments/upload"],
      ]);
    } finally {
      paging.size = oldPageSize;
    }
  });

  it("prefers explicit finalCheckGrant over HUMAX_FINAL_CHECK_GRANT and ignores AQ_FINAL_CHECK_GRANT", async () => {
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    const { client, recorded } = makeRecordingClient(aq);
    process.env.HUMAX_FINAL_CHECK_GRANT = "fcg_env_loses";

    const [ev] = makeEval(client, { rowScope: "held_out", finalCheckGrant: "fcg_arg_wins" });
    await ev.run();
    const sentGrants = new Set(recorded.map((c) => c.grant).filter(Boolean));
    expect(sentGrants).toEqual(new Set(["fcg_arg_wins"]));

    delete process.env.HUMAX_FINAL_CHECK_GRANT;
    process.env.AQ_FINAL_CHECK_GRANT = "fcg_legacy_ignored";
    recorded.length = 0;
    const [ev2] = makeEval(client, { rowScope: "held_out" });
    await ev2.run();
    expect(recorded.every((c) => c.grant === null)).toBe(true);
  });

  it.each(["development", "all"] as const)("does not attach env grant for rowScope %s", async (scope) => {
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    const { client, recorded } = makeRecordingClient(aq);
    process.env.HUMAX_FINAL_CHECK_GRANT = "fcg_env_must_stay_unused";

    const [ev] = makeEval(client, { rowScope: scope });
    await ev.run();
    expect(recorded.every((c) => c.grant === null)).toBe(true);
  });

  it.each([undefined, "development", "all"] as const)(
    "client.rows does not attach env grant unless split is held_out (%s)",
    async (split) => {
      const aq = new FakeAQ();
      const { client, recorded } = makeRecordingClient(aq);
      process.env.HUMAX_FINAL_CHECK_GRANT = "fcg_env_must_stay_unused";
      await client.rows(DS, 3, split);
      expect(recorded.every((c) => c.grant === null)).toBe(true);
    },
  );

  it("client.get, post, upload, and request support explicit grant header", async () => {
    const aq = new FakeAQ();
    const { client, recorded } = makeRecordingClient(aq);
    await client.get("/v1/datasets", {}, { finalCheckGrant: "fcg_get" });
    await client.post("/v1/experiments/upload", { row_scope: "held_out" }, { finalCheckGrant: "fcg_post" });
    await client.request("GET", "/v1/scorers", { finalCheckGrant: "fcg_req" });
    await client.upload({ row_scope: "development" }, { finalCheckGrant: "fcg_upload" });
    expect(recorded).toEqual([
      { method: "GET", path: "/v1/datasets", grant: "fcg_get" },
      { method: "POST", path: "/v1/experiments/upload", grant: "fcg_post" },
      { method: "GET", path: "/v1/scorers", grant: "fcg_req" },
      { method: "POST", path: "/v1/experiments/upload", grant: "fcg_upload" },
    ]);
  });

  it("client.upload uses env grant only when body.row_scope is held_out", async () => {
    const aq = new FakeAQ();
    const { client, recorded } = makeRecordingClient(aq);
    process.env.HUMAX_FINAL_CHECK_GRANT = "fcg_env_upload";
    await client.upload({ row_scope: "development" });
    await client.upload({ row_scope: "held_out" });
    expect(recorded).toEqual([
      { method: "POST", path: "/v1/experiments/upload", grant: null },
      { method: "POST", path: "/v1/experiments/upload", grant: "fcg_env_upload" },
    ]);
  });

  it("filters out rejected rows for held_out and stops before running task when no held_out rows exist", async () => {
    const aq = new FakeAQ();
    withHeldOutRow(aq, (rows) => {
      rows[1].split = "held_out";
      rows[2].split = "held_out";
      rows[2].expected_status = "rejected";
    });
    const { client } = makeRecordingClient(aq);
    const seen: string[] = [];
    const [ev] = makeEval(client, {
      rowScope: "held_out",
      task: (row) => {
        seen.push(row.prompt);
        return "ok";
      },
    });
    await ev.run();
    expect(seen).toEqual(["question 2"]);

    const aqEmpty = new FakeAQ();
    const { client: emptyClient } = makeRecordingClient(aqEmpty);
    const calls: unknown[] = [];
    const [evEmpty] = makeEval(emptyClient, {
      rowScope: "held_out",
      task: (row) => {
        calls.push(row);
        return "ok";
      },
    });
    await expect(evEmpty.run()).rejects.toThrow(/Final check/);
    expect(calls).toEqual([]);
  });

  it("rejects invalid rowScope and invalid finalCheckGrant in constructor without leaking secrets", () => {
    expect(() => new Eval({
      dataset: "weather",
      task: () => "x",
      rowScope: "final" as unknown as "all",
    })).toThrow(HumaxError);

    expect(() => resolveFinalCheckGrant(123 as unknown as string)).toThrow(HumaxError);

    const bad = "fcg_invalid\nline_secret";
    let caught: unknown;
    try {
      new Eval({ dataset: "weather", task: () => "x", finalCheckGrant: bad });
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(HumaxError);
    expect(String(caught)).not.toContain("fcg_invalid");
    expect(String(caught)).not.toContain("line_secret");
  });

  it("never leaks raw grant in inspect, String, JSON, or output", async () => {
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    const { client } = makeRecordingClient(aq);
    const secret = "fcg_top_secret_never_leak_xyz";
    const [ev, out] = makeEval(client, { rowScope: "held_out", finalCheckGrant: secret });
    const result = await ev.run();

    for (const text of [
      inspect(ev),
      String(ev),
      JSON.stringify(ev),
      JSON.stringify(ev.options),
      inspect(result),
      JSON.stringify(result),
      out.text,
    ]) {
      expect(text).not.toContain(secret);
    }
  });

  it.each([
    { purpose: "judge_labels", pass_rate_hidden: true },
    { purpose: "judge_labels" },
    { pass_rate_hidden: true },
  ])("hides pass rate, mean, and comparison for judge_labels runs (%j)", async (flags) => {
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    Object.assign(aq.result, flags);
    const { client } = makeRecordingClient(aq);
    const [ev, out] = makeEval(client, {
      compareTo: "current",
      rowScope: "held_out",
      finalCheckGrant: "fcg_labels",
    });
    const result = await ev.run();

    const runId = aq.result.id;
    const notice = `Uploaded judge-labels run ${runId} for labelling (pass rate hidden under D-035).`;
    const lines = out.text.trim().split("\n");
    expect(lines).toHaveLength(2);
    expect(lines[1]).toBe(notice);
    for (const forbidden of ["67%", "mean", "Compared with", "Open the comparison", "Open the experiment"]) {
      expect(out.text).not.toContain(forbidden);
    }
    expect(aq.calls.some(([, p]) => p === "/v1/compare")).toBe(false);
    expect(result.passRateHidden).toBe(true);
    expect(result.compare).toBeNull();
    expect(result.verdict).toBeNull();
    expect(result.regression).toBe(false);
    expect(result.link).toBeNull();
    expect(result.exitCode).toBe(0);
    expect(result.experiment.summary?.scorers?.[0].pass_rate).toBeNull();
    expect(result.experiment.summary?.scorers?.[0].mean).toBeNull();
    expect(report.summaryLines(aq.result)).toEqual([notice]);
  });

  it("refuses failOn regression gate for judge_labels runs", async () => {
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    Object.assign(aq.result, { purpose: "judge_labels", pass_rate_hidden: true });
    const { client } = makeRecordingClient(aq);
    const [ev] = makeEval(client, {
      compareTo: "current",
      failOn: "regression",
      rowScope: "held_out",
      finalCheckGrant: "fcg_labels",
    });
    await expect(ev.run()).rejects.toThrow(/labelling/);
    expect(aq.calls.some(([, p]) => p === "/v1/compare")).toBe(false);
  });

  it("keeps normal summary, comparison, and link for final_check purpose", async () => {
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    Object.assign(aq.result, { purpose: "final_check", pass_rate_hidden: false });
    const { client } = makeRecordingClient(aq);
    const [ev, out] = makeEval(client, {
      compareTo: "current",
      rowScope: "held_out",
      finalCheckGrant: "fcg_final",
    });
    const result = await ev.run();

    expect(out.text).toContain("pass rate 67%");
    expect(out.text).toContain('Compared with "Current version"');
    expect(out.text).toContain(`/compare?base=${BASE}&candidate=${aq.result.id}`);
    expect(result.purpose).toBe("final_check");
    expect(result.passRateHidden).toBe(false);
    expect(result.verdict).toBe("no_clear_difference");
    expect(result.exitCode).toBe(0);
  });
});

describe("D-040 Final check grant expected-answer handling for localScorers", () => {
  it("passes expected only to rule scorers on mixed-bar held_out runs", async () => {
    const ruleId = "5c000000-0000-0000-0000-000000000010";
    const modelId = "5c000000-0000-0000-0000-000000000011";
    const undeclaredId = "5c000000-0000-0000-0000-000000000012";
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    aq.scorers.push(
      { id: ruleId, name: "Rule check", kind: "reported", decides_by: "rule" },
      { id: modelId, name: "Model judge", kind: "reported", decides_by: "model" },
      { id: undeclaredId, name: "Undeclared check", kind: "reported", decides_by: null },
    );
    const { client } = makeRecordingClient(aq);
    const seen: Record<string, unknown[]> = { rule: [], model: [], undeclared: [] };

    const [ev] = makeEval(client, {
      task: () => "answer 3",
      scorers: [],
      localScorers: {
        "Rule check": ({ output, expected }) => {
          seen.rule.push(expected);
          return output === expected?.value;
        },
        "Model judge": ({ expected }) => {
          seen.model.push(expected);
          return true;
        },
        "Undeclared check": (ctx) => {
          seen.undeclared.push(ctx.expected);
          return true;
        },
      },
      rowScope: "held_out",
      finalCheckGrant: "fcg_mixed_bar",
    });
    await ev.run();

    expect(seen.rule).toEqual([{ value: "answer 3" }]);
    expect(seen.model).toEqual([undefined]);
    expect(seen.undeclared).toEqual([undefined]);
    const uploaded = aq.sent("POST", "/v1/experiments/upload");
    expect(uploaded.results[0].scores[ruleId]).toEqual({ score: 1, passed: true });
  });

  it("still passes expected to non-rule scorers on development and all rowScopes", async () => {
    const modelId = "5c000000-0000-0000-0000-000000000021";
    const undeclaredId = "5c000000-0000-0000-0000-000000000022";
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    aq.scorers.push(
      { id: modelId, name: "Model judge", kind: "reported", decides_by: "model" },
      { id: undeclaredId, name: "Undeclared check", kind: "reported", decides_by: null },
    );
    const { client } = makeRecordingClient(aq);
    const seenModel: unknown[] = [];
    const seenUndeclared: unknown[] = [];

    const [ev] = makeEval(client, {
      task: () => "ans",
      scorers: [],
      localScorers: {
        "Model judge": ({ expected }) => {
          seenModel.push(expected);
          return true;
        },
        "Undeclared check": ({ expected }) => {
          seenUndeclared.push(expected);
          return true;
        },
      },
      rowScope: "development",
    });
    await ev.run();

    expect(seenModel).toEqual([{ value: "answer 1" }, { value: "answer 2" }]);
    expect(seenUndeclared).toEqual([{ value: "answer 1" }, { value: "answer 2" }]);
  });

  it.each([
    ["destructured expected", ({ output, expected }: any) => output === expected],
    ["aliased expected", ({ output, expected: want }: any) => output === want],
    ["ctx.expected access", (ctx: any) => ctx.output === ctx.expected],
    ["ctx?.expected access", (ctx: any) => ctx.output === ctx?.expected],
    ["ctx['expected'] access", (ctx: any) => ctx.output === ctx["expected"]],
    ["const { expected } = ctx", (ctx: any) => { const { expected } = ctx; return ctx.output === expected; }],
    ["rest destructure reading expected", ({ output, ...rest }: any) => output === rest.expected],
    ["transpiled _a.expected access", function (_a: any) { const e = _a.expected; return _a.output === e; }],
    ["regex char class with double slash", (ctx: any) => !/[//]/.test(ctx.output) && ctx.output === ctx.expected],
    ["regex char class with slash star", (ctx: any) => { const r = /[/*]/; return !r.test(ctx.output) && ctx.output === ctx.expected; }],
    ["regex containing quote before expected", (ctx: any) => !/"/.test(ctx.output) && ctx.output === ctx.expected],
    ["backtick bracket access", (ctx: any) => ctx.output === ctx[`expected`]],
    ["computed backtick destructure key", ({ output, [`expected`]: want }: any) => output === want],
    ["computed quoted destructure key", ({ output, ["expected"]: want }: any) => output === want],
    ["brace inside default string in body destructure", (ctx: any) => { const { expected = "}" } = ctx; return expected === ctx.output; }],
    ["brace inside default object and string before expected", (ctx: any) => { const { a = { b: "}" }, expected } = ctx; return Boolean(a) && expected === ctx.output; }],
    ["template interpolation reading expected", (ctx: any) => `${ctx.expected}` === ctx.output],
    ["division before expected access", (ctx: any) => ctx.output.length / 2 > 0 && ctx.expected === ctx.output],
  ])("fails fast before running tasks when held_out rows have no expected for a rule scorer (%s)", async (_label, ruleFn) => {
    const ruleId = "5c000000-0000-0000-0000-000000000030";
    const aq = new FakeAQ();
    withHeldOutRow(aq, (rows) => {
      rows[2].expected = null;
      rows[2].expected_status = "none";
    });
    aq.scorers.push({ id: ruleId, name: "Clause rule", kind: "reported", decides_by: "rule" });
    const { client } = makeRecordingClient(aq);
    const taskCalls: unknown[] = [];
    const grantSecret = "fcg_secret_must_not_leak_fail_fast";

    const [ev] = makeEval(client, {
      task: (row) => {
        taskCalls.push(row);
        return "answer";
      },
      scorers: [],
      localScorers: { "Clause rule": ruleFn },
      rowScope: "held_out",
      finalCheckGrant: grantSecret,
    });

    let caught: unknown;
    try {
      await ev.run();
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(HumaxError);
    const msg = String(caught);
    expect(msg).toContain("Clause rule");
    expect(msg).toContain("0%");
    expect(msg).not.toContain(grantSecret);
    expect(taskCalls).toEqual([]);
    expect(aq.calls.some(([m, p]) => m === "POST" && p === "/v1/experiments/upload")).toBe(false);
  });

  it("also fails fast when held_out rows omit expected completely (undefined)", async () => {
    const ruleId = "5c000000-0000-0000-0000-000000000031";
    const aq = new FakeAQ();
    withHeldOutRow(aq, (rows) => {
      delete rows[2].expected;
      rows[2].expected_status = "none";
    });
    aq.scorers.push({ id: ruleId, name: "Clause rule", kind: "reported", decides_by: "rule" });
    const { client } = makeRecordingClient(aq);
    const [ev] = makeEval(client, {
      scorers: [],
      localScorers: { "Clause rule": ({ output, expected }) => output === expected },
      rowScope: "held_out",
      finalCheckGrant: "fcg_omitted_expected",
    });

    await expect(ev.run()).rejects.toThrow(/Clause rule.*0%/s);
  });

  it("still runs rule scorers that do not read expected when held_out rows have expected: null", async () => {
    const ruleId = "5c000000-0000-0000-0000-000000000040";
    const ruleNestedId = "5c000000-0000-0000-0000-000000000042";
    const ruleCtxId = "5c000000-0000-0000-0000-000000000043";
    const ruleRestId = "5c000000-0000-0000-0000-000000000044";
    const modelId = "5c000000-0000-0000-0000-000000000041";
    const aq = new FakeAQ();
    withHeldOutRow(aq, (rows) => {
      rows[2].expected = null;
      rows[2].expected_status = "none";
    });
    aq.scorers.push(
      { id: ruleId, name: "Format rule", kind: "reported", decides_by: "rule" },
      { id: ruleNestedId, name: "Metadata rule", kind: "reported", decides_by: "rule" },
      { id: ruleCtxId, name: "Ctx rule", kind: "reported", decides_by: "rule" },
      { id: ruleRestId, name: "Rest rule", kind: "reported", decides_by: "rule" },
      { id: modelId, name: "Model judge", kind: "reported", decides_by: "model" },
    );
    const { client } = makeRecordingClient(aq);
    const seenModel: unknown[] = [];

    const [ev] = makeEval(client, {
      task: () => "valid json",
      scorers: [],
      localScorers: {
        "Format rule": ({ input, output }) => Boolean(input && output),
        "Metadata rule": ({ output, metadata: { expected: _ignored } = {} }) => Boolean(output),
        "Ctx rule": (ctx) => Boolean(ctx.output),
        "Rest rule": ({ output, ...rest }) => Boolean(output && rest.input),
        "Model judge": ({ expected }) => {
          seenModel.push(expected);
          return true;
        },
      },
      rowScope: "held_out",
      finalCheckGrant: "fcg_no_expected_needed",
    });
    const result = await ev.run();

    expect(result.experiment.id).toBe(aq.result.id);
    expect(seenModel).toEqual([undefined]);
    const uploaded = aq.sent("POST", "/v1/experiments/upload");
    expect(uploaded.results[0].scores[ruleId]).toEqual({ score: 1, passed: true });
    expect(uploaded.results[0].scores[ruleNestedId]).toEqual({ score: 1, passed: true });
    expect(uploaded.results[0].scores[ruleCtxId]).toEqual({ score: 1, passed: true });
    expect(uploaded.results[0].scores[ruleRestId]).toEqual({ score: 1, passed: true });
  });

  it("hides pass rate cleanly on judge_labels runs using localScorers", async () => {
    const modelId = "5c000000-0000-0000-0000-000000000050";
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    aq.scorers.push({ id: modelId, name: "Model judge", kind: "reported", decides_by: "model" });
    Object.assign(aq.result, {
      purpose: "judge_labels",
      pass_rate_hidden: true,
      target: { kind: "sdk", fingerprint: { version: 1 } },
    });
    const { client } = makeRecordingClient(aq);
    const [ev, out] = makeEval(client, {
      scorers: [],
      localScorers: { "Model judge": () => true },
      compareTo: "current",
      rowScope: "held_out",
      finalCheckGrant: "fcg_labels_local",
    });
    const result = await ev.run();
    expect(result.passRateHidden).toBe(true);
    expect(out.text).toContain(`Uploaded judge-labels run ${aq.result.id} for labelling (pass rate hidden under D-035).`);
  });

  it("passes expected on held_out rows only to rule scorers under rowScope 'all' while keeping it on development rows", async () => {
    const ruleId = "5c000000-0000-0000-0000-000000000060";
    const modelId = "5c000000-0000-0000-0000-000000000061";
    const aq = new FakeAQ();
    withHeldOutRow(aq);
    aq.scorers.push(
      { id: ruleId, name: "Rule check", kind: "reported", decides_by: "rule" },
      { id: modelId, name: "Model judge", kind: "reported", decides_by: "model" },
    );
    const { client } = makeRecordingClient(aq);
    const seenRule: unknown[] = [];
    const seenModel: unknown[] = [];

    const [ev] = makeEval(client, {
      task: () => "answer",
      scorers: [],
      localScorers: {
        "Rule check": ({ expected }) => {
          seenRule.push(expected);
          return true;
        },
        "Model judge": ({ expected }) => {
          seenModel.push(expected);
          return true;
        },
      },
      rowScope: "all",
      finalCheckGrant: "fcg_all_mixed",
    });
    await ev.run();

    expect(seenRule).toEqual([{ value: "answer 1" }, { value: "answer 2" }, { value: "answer 3" }]);
    expect(seenModel).toEqual([{ value: "answer 1" }, { value: "answer 2" }, undefined]);
  });

  it("fails fast pre-run under rowScope 'all' when held_out rows lack expected for a rule scorer", async () => {
    const ruleId = "5c000000-0000-0000-0000-000000000062";
    const aq = new FakeAQ();
    withHeldOutRow(aq, (rows) => {
      rows[2].expected = null;
      rows[2].expected_status = "none";
    });
    aq.scorers.push({ id: ruleId, name: "Clause rule", kind: "reported", decides_by: "rule" });
    const { client } = makeRecordingClient(aq);
    const taskCalls: unknown[] = [];

    const [ev] = makeEval(client, {
      task: (row) => {
        taskCalls.push(row);
        return "answer";
      },
      scorers: [],
      localScorers: { "Clause rule": ({ output, expected }) => output === expected },
      rowScope: "all",
      finalCheckGrant: "fcg_all_missing",
    });

    await expect(ev.run()).rejects.toThrow(/Clause rule.*0%/s);
    expect(taskCalls).toEqual([]);
    expect(aq.calls.some(([m, p]) => m === "POST" && p === "/v1/experiments/upload")).toBe(false);
  });

  it.each([
    ["double-quoted string containing ctx.expected", (ctx: any) => Boolean(ctx.output) && "ctx.expected".length > 0],
    ["single-quoted string containing ctx.expected", (ctx: any) => Boolean(ctx.output) && 'ctx.expected'.length > 0],
    ["template literal text containing ctx.expected", (ctx: any) => Boolean(ctx.output) && `ctx.expected`.length > 0],
    ["regex literal containing ctx.expected", (ctx: any) => !/ctx.expected/.test(ctx.output)],
    ["regex after for await header containing ctx.expected", async (ctx: any) => { for await (const x of (ctx.a ?? [])) /ctx.expected/.test(x); return Boolean(ctx.output); }],
    ["escaped interpolation in template literal", (ctx: any) => Boolean(ctx.output) && `\${ctx.expected}`.length > 0],
    ["string containing destructuring of ctx", (ctx: any) => Boolean(ctx.output) && "const { expected } = ctx".length > 0],
  ])("does not false-positive when held_out rule scorer only mentions expected in a literal (%s)", async (_label, ruleFn) => {
    const ruleId = "5c000000-0000-0000-0000-000000000063";
    const aq = new FakeAQ();
    withHeldOutRow(aq, (rows) => {
      rows[2].expected = null;
      rows[2].expected_status = "none";
    });
    aq.scorers.push({ id: ruleId, name: "Literal rule", kind: "reported", decides_by: "rule" });
    const { client } = makeRecordingClient(aq);
    const [ev] = makeEval(client, {
      task: () => "answer",
      scorers: [],
      localScorers: { "Literal rule": ruleFn },
      rowScope: "held_out",
      finalCheckGrant: "fcg_literal_only",
    });
    const result = await ev.run();
    expect(result.experiment.id).toBe(aq.result.id);
  });
});
