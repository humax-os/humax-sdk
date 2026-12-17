import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { afterEach, describe, expect, it, vi } from "vitest";

import { summaryLines, compareLines } from "../src/report.js";
import { aqMain, main, PROG } from "../src/cli.js";
import { setConfig, type Client } from "../src/index.js";
import { AGENT, BASE, comparison, DS, experiment, FakeAQ, fakeClient, RESULT, SC1, SCORING_PROBLEMS, Sink,
         withScoringProblem } from "./fake.js";

afterEach(() => setConfig(null));

const BASE_ARGS = ["eval", "run", "--dataset", "weather", "--target", "my-agent", "--poll", "0", "--budget", "1"];

async function run(aq: FakeAQ, args: string[], client?: Client, handleSignals = false): Promise<[number, string, string]> {
  const out = new Sink();
  const err = new Sink();
  const code = await main([...BASE_ARGS, ...args], { out, err, client: client ?? fakeClient(aq), handleSignals });
  return [code, out.text, err.text];
}

describe("aq-js eval run", () => {
  it("exits 0 without a gate and prints the link", async () => {
    const aq = new FakeAQ();
    const [code, out, err] = await run(aq, ["--scorer", "States the value"]);
    expect([code, err]).toEqual([0, ""]);
    const body = aq.sent("POST", "/v1/experiments");
    expect(body.target).toEqual({ kind: "agentcore", agent_id: AGENT, overrides: {} });
    expect([body.dataset_id, body.dataset_version, body.scorer_ids]).toEqual([DS, 3, [SC1]]);
    expect(out).toContain("no overrides");
    expect(out).toContain(`#/agents/${AGENT}/experiments/`);
  });

  it("exits 0 and says pass when there is no regression", async () => {
    const aq = new FakeAQ();
    const [code, out] = await run(aq, ["--compare-to", "current", "--fail-on", "regression"]);
    expect(code).toBe(0);
    expect(out).toContain("Result: pass");
    const body = aq.sent("POST", "/v1/experiments");
    expect([body.scorer_ids, body.dataset_version]).toEqual([[SC1], 2]);
    expect(out).toContain(`/compare?base=${BASE}&candidate=`);
  });

  it.each(["all", "development", "held_out"])("sends the row scope %s", async (scope) => {
    const aq = new FakeAQ();
    aq.base.progress!.row_scope = "development";
    const [code] = await run(aq, ["--compare-to", "current", "--row-scope", scope]);
    expect(code).toBe(0);
    expect(aq.sent("POST", "/v1/experiments").row_scope).toBe(scope);
  });

  it("defaults the row scope to all", async () => {
    const aq = new FakeAQ();
    const [code] = await run(aq, ["--scorer", "Short"]);
    expect(code).toBe(0);
    expect(aq.sent("POST", "/v1/experiments").row_scope).toBe("all");
  });

  it.each([[["selected-development-row"]], [[]]])("refuses a baseline with pinned rows: %j", async (rowIds) => {
    const aq = new FakeAQ();
    Object.assign(aq.base.progress!, { row_scope: "development", row_ids: rowIds });
    const [code, , err] = await run(aq, ["--compare-to", "current", "--row-scope", "development"]);
    expect(code).toBe(2);
    expect(err).toContain("pinned row IDs");
    expect(err).toContain("No run was started");
    expect(aq.calls.some(([m]) => m === "POST")).toBe(false);
  });

  it("exits 1 on a regression and names the scorers", async () => {
    const aq = new FakeAQ();
    aq.compare = comparison("regression");
    const [code, out] = await run(aq, ["--compare-to", "current", "--fail-on", "regression", "--system-prompt", "No tools."]);
    expect(code).toBe(1);
    expect(out).toContain("Result: fail. Regression on States the value.");
    expect(aq.sent("POST", "/v1/experiments").target.overrides).toEqual({ system_prompt: "No tools." });
  });

  it("exits 0 on a regression without the gate", async () => {
    const aq = new FakeAQ();
    aq.compare = comparison("regression");
    const [code, out] = await run(aq, ["--compare-to", "current"]);
    expect(code).toBe(0);
    expect(out).toContain("Regression");
  });

  it("reads overrides from a file and a model", async () => {
    const aq = new FakeAQ();
    const dir = mkdtempSync(join(tmpdir(), "aq-js-"));
    const file = join(dir, "p.txt");
    writeFileSync(file, "Answer in one line.");
    await run(aq, ["--scorer", "Short", "--system-prompt-file", file, "--model-id", "eu.amazon.nova-pro-v1:0",
                   "--budget", "1.50", "--repeats", "2", "--name", "Try"]);
    const body = aq.sent("POST", "/v1/experiments");
    expect(body.target.overrides).toEqual({ system_prompt: "Answer in one line.", model_id: "eu.amazon.nova-pro-v1:0" });
    expect([body.budget_usd, body.repeats, body.name]).toEqual(["1.50", 2, "Try"]);
  });

  it.each(["failed", "no_rows", "task_errors"])("exits 3 when the run cannot be judged: %s", async (kind) => {
    const aq = new FakeAQ();
    if (kind === "failed") aq.result = experiment(RESULT, "r", { status: "failed", stop_reason: "Agent not reachable." });
    else if (kind === "no_rows") aq.compare = comparison("no_clear_difference", 0);
    else aq.result.summary!.target_errors = 2;
    const [code, out] = await run(aq, ["--compare-to", "current", "--fail-on", "regression"]);
    expect(code).toBe(3);
    expect(out).toContain("not judged");
  });

  it.each(SCORING_PROBLEMS)("exits 3 for unavailable scoring even when task errors are allowed: %s", async (problem) => {
    const [code, out, err] = await run(withScoringProblem(problem),
      ["--compare-to", "current", "--fail-on", "regression", "--allow-errors", "99"]);
    expect([code, err]).toEqual([3, ""]);
    expect(out).toContain("not judged");
    expect(out).not.toContain("Result: pass");
  });

  it("prints an unknown API difference and returns a structured unjudged JSON result", async () => {
    const [code, out, err] = await run(withScoringProblem("unscored"), ["--compare-to", "current"]);
    expect([code, err]).toEqual([0, ""]);
    expect(out).toContain("unknown to unknown (unknown)");
    const [gatedCode, json] = await run(withScoringProblem("unscored"),
      ["--compare-to", "current", "--fail-on", "regression", "--json"]);
    const data = JSON.parse(json);
    expect([gatedCode, data.exit_code]).toEqual([3, 3]);
    expect(data.reason).toContain("Scoring is incomplete");
    expect(data.compare.scorers[0].difference).toBeNull();
  });

  it("prints an omitted API difference as unknown and keeps the gated JSON result unjudged", async () => {
    const [code, out, err] = await run(withScoringProblem("missing_difference"), ["--compare-to", "current"]);
    expect([code, err]).toEqual([0, ""]);
    expect(out).toContain("(unknown)");
    const [gatedCode, json] = await run(withScoringProblem("missing_difference"),
      ["--compare-to", "current", "--fail-on", "regression", "--json"]);
    const data = JSON.parse(json);
    expect([gatedCode, data.exit_code]).toEqual([3, 3]);
    expect(data.reason).toContain("No scored rows could be paired");
    expect(data.compare.scorers[0]).not.toHaveProperty("difference");
  });

  it("exits 2 on usage and connection problems", async () => {
    const aq = new FakeAQ();
    let [code, , err] = await run(aq, ["--fail-on", "regression"]);
    expect(code).toBe(2);
    expect(err).toContain("--compare-to");
    [code, , err] = await run(aq, ["--compare-to", "current", "--scorer", "Nope"]);
    expect(code).toBe(2);
    expect(err).toContain("States the value");
    aq.errors.set("GET /v1/datasets", [401, { code: "invalid_api_key", message: "This API key is not valid.", fix: "Create a new key." }]);
    [code, , err] = await run(aq, ["--scorer", "Short"]);
    expect(code).toBe(2);
    expect(err).toContain("Create a new key.");
  });

  it("cannot run an agent that only sends traces", async () => {
    const aq = new FakeAQ();
    aq.agents[0].kind = "otlp";
    const [code, , err] = await run(aq, ["--scorer", "Short"]);
    expect(code).toBe(2);
    expect(err).toContain("only sends traces");
  });

  it("refuses an HTTP target before a run starts and explains the supported member alternative", async () => {
    const aq = new FakeAQ();
    aq.agents[0].kind = "http";
    const [code, , err] = await run(aq, ["--scorer", "Short"]);
    expect(code).toBe(2);
    expect(err).toContain("HTTP target costs cannot be measured or capped");
    expect(err).toContain("Use a member run in the app without a budget");
    expect(aq.calls.some(([method]) => method === "POST")).toBe(false);
  });

  it("prints one JSON result with the exit code and the verdict", async () => {
    const aq = new FakeAQ();
    aq.compare = comparison("regression");
    const [code, out, err] = await run(aq, ["--compare-to", "current", "--fail-on", "regression", "--json"]);
    const data = JSON.parse(out);
    expect([code, data.exit_code, data.verdict]).toEqual([1, 1, "regression"]);
    expect(data.link).toBeTruthy();
    expect(err).toContain("Starting");
  });

  it("needs its arguments and the budget", async () => {
    const out = new Sink();
    const err = new Sink();
    expect(await main(["eval", "run"], { out, err, handleSignals: false })).toBe(2);
    expect(err.text).toContain("--dataset");
    expect(await main(["eval", "run", "--dataset", "d", "--target", "t"], { out, err, handleSignals: false })).toBe(2);
    expect(err.text).toContain("--budget");
    expect(await main(["eval", "run", "--dataset", "d", "--target", "t", "--budget", "1", "--fail-on", "x"],
                      { out, err, handleSignals: false })).toBe(2);
    expect(await main(["eval", "run", "--dataset", "d", "--target", "t", "--budget", "1", "--repeats", "two"],
                      { out, err, handleSignals: false })).toBe(2);
    expect(await main(["nope"], { out, err, handleSignals: false })).toBe(2);
    expect(await main(["--version"], { out, err, handleSignals: false })).toBe(0);
    expect(out.text).toContain("@humax-os/sdk");
    expect(await main(["eval", "run", "--help"], { out, err, handleSignals: false })).toBe(0);
    expect(out.text).toContain("--compare-to");
  });

  it("uses words for one row and names the scorers in the failure", async () => {
    const aq = new FakeAQ();
    aq.compare = comparison("regression");
    Object.assign(aq.compare.scorers[0], { improved: 1, regressed: 1 });
    const [code, out] = await run(aq, ["--compare-to", "current", "--fail-on", "regression"]);
    expect(out).toContain("better on 1 row, worse on 1.");
    expect(out).toContain("Regression on States the value.");
    expect(code).toBe(1);
  });

  it("sends the budget to the server", async () => {
    const aq = new FakeAQ();
    await run(aq, ["--scorer", "Short"]);
    expect(aq.sent("POST", "/v1/experiments").budget_usd).toBe("1");
  });

  it("exits 2 on an unexpected error before the start and 3 after", async () => {
    const aq = new FakeAQ();
    let client = fakeClient(aq);
    vi.spyOn(client, "agent").mockRejectedValue(new RangeError("boom"));
    let [code, , err] = await run(aq, ["--scorer", "Short"], client);
    expect(code).toBe(2);
    expect(err).toContain("RangeError");
    client = fakeClient(aq);
    vi.spyOn(client, "wait").mockRejectedValue(new RangeError("boom"));
    [code, , err] = await run(aq, ["--scorer", "Short"], client);
    expect(code).toBe(3);
    expect(err).toContain("RangeError");
  });

  it("cancels the experiment and exits 3 on SIGTERM", async () => {
    const aq = new FakeAQ();
    const client = fakeClient(aq);
    const seen: string[] = [];
    vi.spyOn(client, "cancel").mockImplementation(async (id: string) => {
      seen.push(id);
      return experiment(id, "x", { status: "cancelled" });
    });
    vi.spyOn(client, "experiment").mockImplementation(async () => {
      process.emit("SIGTERM", "SIGTERM");
      return experiment(RESULT, "x", { status: "running", progress: {} });
    });
    const before = process.listenerCount("SIGTERM");
    const [code, out] = await run(aq, ["--scorer", "Short"], client, true);
    expect(code).toBe(3);
    expect(seen).toEqual([RESULT]);
    expect(out).toContain("cancelled");
    expect(process.listenerCount("SIGTERM")).toBe(before);
  });

  it("treats Ctrl-C the same way", async () => {
    const aq = new FakeAQ();
    aq.statuses = ["running"];
    const client = fakeClient(aq);
    vi.spyOn(client, "experiment").mockImplementation(async () => {
      process.emit("SIGINT", "SIGINT");
      return experiment(RESULT, "x", { status: "running", progress: {} });
    });
    const [code, out] = await run(aq, ["--scorer", "Short"], client, true);
    expect(code).toBe(3);
    expect(out).toContain("Stopped. The experiment was cancelled in AQ.");
    expect(aq.calls.some(([m, p]) => m === "POST" && p.endsWith("/cancel"))).toBe(true);
  });

  it("cancels in AQ on a timeout and exits 3", async () => {
    const aq = new FakeAQ();
    aq.statuses = ["running"];
    const [code, out] = await run(aq, ["--scorer", "Short", "--timeout", "0"]);
    expect(code).toBe(3);
    expect(out).toContain("cancelled in AQ");
    expect(aq.calls.some(([m, p]) => m === "POST" && p.endsWith("/cancel"))).toBe(true);
  });

  it.each([
    ["--timeout=Infinity"],
    ["--timeout=-Infinity"],
    ["--timeout=NaN"],
    ["--timeout=-1"],
    ["--timeout=1e306"],
    ["--poll=Infinity"],
    ["--poll=-Infinity"],
    ["--poll=NaN"],
    ["--poll=-1"],
    ["--poll=1e306"],
  ])("rejects invalid decimal wait flag %s with exit 2 before calling API", async (flag) => {
    const aq = new FakeAQ();
    const [code, , err] = await run(aq, ["--scorer", "Short", flag]);
    expect(code).toBe(2);
    expect(err).toContain("invalid float value");
    expect(aq.calls).toHaveLength(0);

    const out = new Sink();
    const gateErr = new Sink();
    const gateCode = await main(["gate", "--experiment", RESULT, flag], { out, err: gateErr, client: fakeClient(aq), handleSignals: false });
    expect(gateCode).toBe(2);
    expect(gateErr.text).toContain("invalid float value");
    expect(aq.calls).toHaveLength(0);
  });
});


it("discloses excluded external task cost in HTTP summaries", () => {
  const exp = experiment("http-check", "HTTP check", { target: { kind: "http", budget_scope: "http_judges" } });
  expect(summaryLines(exp).join(" ")).toContain("The HTTP agent's own cost is not included");
});

it("preserves a legacy HTTP task subtotal without claiming its exclusion", () => {
  const exp = experiment("legacy", "HTTP", { target: { kind: "http" }, actual_cost_usd: "0.25", cost_status: "partial" });
  const report = summaryLines(exp).join(" ");
  expect(report).toContain("reported model-token subtotals only");
  expect(report).not.toContain("own cost is not included");
  expect(exp.actual_cost_usd).toBe("0.25");
});

it("discloses a base-only HTTP judge-budget scope in comparison reports", () => {
  const cmp = comparison();
  cmp.base.target = { kind: "http", budget_scope: "http_judges" };
  expect(compareLines(cmp).join(" ")).toContain("Base HTTP check: The HTTP agent's own cost is not included");
});

describe("public package name, license, humax-js and deprecated aq-js CLI", () => {
  it("declares @humax-os/sdk, Apache-2.0 license, humax-js and deprecated aq-js bins", () => {
    const pkgDir = join(dirname(fileURLToPath(import.meta.url)), "..");
    const pkgPath = join(pkgDir, "package.json");
    const pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as {
      name: string;
      version: string;
      private?: boolean;
      license: string;
      files: string[];
      publishConfig?: { access?: string };
      homepage?: string;
      repository?: { url?: string };
      bugs?: { url?: string };
      bin: Record<string, string>;
    };
    expect(pkg.name).toBe("@humax-os/sdk");
    expect(pkg.version.startsWith("0.")).toBe(true);
    expect(pkg.private).toBeUndefined();
    expect(pkg.license).toBe("Apache-2.0");
    expect(pkg.publishConfig?.access).toBe("public");
    expect(pkg.files).toEqual(expect.arrayContaining(["dist", "README.md", "LICENSE", "NOTICE"]));
    expect(pkg.homepage).toBe("https://github.com/humax-os/humax-sdk");
    expect(pkg.repository?.url).toBe("https://github.com/humax-os/humax-sdk.git");
    expect(pkg.bugs?.url).toBe("https://github.com/humax-os/humax-sdk/issues");
    expect(readFileSync(join(pkgDir, "LICENSE"), "utf8")).toContain("Apache License");
    expect(readFileSync(join(pkgDir, "NOTICE"), "utf8")).toContain("Humax OS contributors");
    expect(pkg.bin).toEqual({
      "humax-js": "./dist/bin/humax-js.js",
      "aq-js": "./dist/bin/aq-js.js",
    });
    expect(PROG).toBe("humax-js");
  });

  it("aqMain emits deprecation warning to stderr while keeping stdout clean", async () => {
    const out = new Sink();
    const err = new Sink();
    const code = await aqMain(["--version"], { out, err, handleSignals: false });
    expect(code).toBe(0);
    expect(out.text.trim()).toMatch(/^@humax-os\/sdk /);
    expect(out.text).not.toContain("deprecated");
    expect(err.text).toContain("aq-js");
    expect(err.text).toContain("deprecated");
    expect(err.text).toContain("humax-js");
  });

  it("aqMain preserves pure JSON on stdout when --json is passed", async () => {
    const aq = new FakeAQ();
    const out = new Sink();
    const err = new Sink();
    const code = await aqMain([...BASE_ARGS, "--scorer", "States the value", "--json"], {
      out,
      err,
      client: fakeClient(aq),
      handleSignals: false,
    });
    expect(code).toBe(0);
    const parsed = JSON.parse(out.text) as { exit_code: number };
    expect(parsed.exit_code).toBe(0);
    expect(err.text).toContain("deprecated");
  });
});
