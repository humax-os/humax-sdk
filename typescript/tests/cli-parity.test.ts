import { existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, describe, expect, it, vi } from "vitest";

import { GATE_HELP, main, parseRunArgs, RUN_HELP } from "../src/cli.js";
import { HumaxError, setConfig, type Client } from "../src/index.js";
import type { DevelopmentCheck, SliceCompare } from "../src/types.js";
import { AGENT, comparison, DS, FakeAQ, fakeClient, RESULT, SC1, Sink } from "./fake.js";

afterEach(() => setConfig(null));

const TASK = "d0000000-0000-0000-0000-000000000001";
const BASE_ARGS = ["eval", "run", "--dataset", "weather", "--target", "my-agent", "--poll", "0", "--budget", "1"];

async function runEval(aq: FakeAQ, argv: string[], client?: Client): Promise<[number, string, string]> {
  const out = new Sink();
  const err = new Sink();
  const code = await main([...BASE_ARGS, ...argv], {
    out,
    err,
    client: client ?? fakeClient(aq),
    handleSignals: false,
  });
  return [code, out.text, err.text];
}

async function runRaw(aq: FakeAQ, argv: string[], client?: Client): Promise<[number, string, string]> {
  const out = new Sink();
  const err = new Sink();
  const code = await main(argv, {
    out,
    err,
    client: client ?? fakeClient(aq),
    handleSignals: false,
  });
  return [code, out.text, err.text];
}

function makeDevCheck(aq: FakeAQ, opts: { failures?: number; unknown?: number } = {}): DevelopmentCheck {
  const failures = opts.failures ?? 0;
  const unknown = opts.unknown ?? 0;
  const exp = aq.result;
  return {
    kind: "development_must_pass",
    release_acceptance: false,
    experiment_id: exp.id,
    dataset_id: exp.dataset_id,
    dataset_version_id: exp.dataset_version_id ?? "frozen-version-1",
    dataset_version: exp.dataset_version,
    repeats: exp.repeats,
    row_scope: "development",
    status: failures ? "failed" : unknown ? "unknown" : "passed",
    dataset_rows: 5,
    cases: 5,
    failures,
    unresolved: unknown,
    failed_rows: Array.from({ length: failures }, (_, i) => i + 1),
    unknown_rows: Array.from({ length: unknown }, (_, i) => 5 - unknown + 1 + i),
    bound: unknown ? null : 0.8,
    reason: null,
    scorers: [{
      scorer_id: exp.scorers[0].id,
      cases: 5,
      failures,
      unresolved: unknown,
      bound: unknown ? null : 0.8,
    }],
  };
}

function setupDevelopment(aq: FakeAQ, opts: { failures?: number; unknown?: number } = {}): FakeAQ {
  aq.result.dataset_version_id = "frozen-version-1";
  aq.result.progress = { finished: 3, total: 3, row_scope: "development" };
  aq.result.development_check = makeDevCheck(aq, opts);
  aq.statuses = ["completed"];
  return aq;
}

function makeSliceCompare(fiResult: "regression" | "no_clear_difference" = "regression"): SliceCompare {
  const scorer = (verdict: string, improved: number, regressed: number, unchanged: number) => ({
    scorer_id: SC1,
    name: "States the value",
    base_mean: 0.5,
    candidate_mean: 0.5,
    difference: (improved - regressed) / (improved + regressed + unchanged),
    improved,
    regressed,
    unchanged,
    excluded: 0,
    verdict,
    status: "compared",
    interval: { lower: null, upper: null, method: "bonferroni-clopper-pearson-discordance", alpha: 0.025 },
    alpha_improvement: 0.025,
    alpha_regression: 0.05,
  });
  return {
    dimensions: ["language"],
    missing_dimensions: [],
    tested: 2,
    comparisons: 2,
    alpha_improvement: 0.025,
    alpha_regression: 0.05,
    min_difference: null,
    discordance: 0.3,
    discordance_source: "default",
    slice_metadata_status: "valid",
    verdict: fiResult === "regression" ? "regression" : "improvement",
    slices: [
      {
        dimension: "language",
        value: "en",
        rows: 100,
        units: 100,
        clusters: null,
        min_difference: 0.185,
        result: "improvement",
        driven_by: [SC1],
        scorers: [scorer("improvement", 60, 0, 40)],
      },
      {
        dimension: "language",
        value: "fi",
        rows: 50,
        units: 50,
        clusters: null,
        min_difference: 0.256,
        result: fiResult,
        driven_by: fiResult === "regression" ? [SC1] : [],
        scorers: [
          fiResult === "regression"
            ? scorer("regression", 0, 25, 25)
            : scorer("no_clear_difference", 2, 3, 45),
        ],
      },
      {
        dimension: "language",
        value: "sv",
        rows: 8,
        units: 8,
        clusters: null,
        min_difference: null,
        result: "undetectable",
        driven_by: [],
        scorers: [],
      },
    ],
  };
}

function setupGainWithSlice(fiResult: "regression" | "no_clear_difference" = "regression"): FakeAQ {
  const aq = new FakeAQ();
  aq.compare.verdict = "improvement";
  aq.compare.decision = "adopt_candidate";
  aq.compare.driven_by = [SC1];
  aq.compare.scorers[0] = {
    ...aq.compare.scorers[0],
    improved: 60,
    regressed: 33,
    unchanged: 65,
    excluded: 0,
    verdict: "improvement",
  };
  aq.sliceCompare = makeSliceCompare(fiResult);
  return aq;
}

describe("CLI help and arg parsing parity", () => {
  it("documents all parity flags in RUN_HELP and GATE_HELP", () => {
    for (const flag of ["--development-must-pass", "--fail-on-slice", "--slice-min-difference", "--report-file"]) {
      expect(RUN_HELP).toContain(flag);
    }
    expect(GATE_HELP).toContain("--report-file");
  });

  it("parses repeatable --fail-on-slice and last-wins single flags", () => {
    const parsed = parseRunArgs([
      "--dataset", "d",
      "--target", "t",
      "--budget", "1",
      "--development-must-pass",
      "--fail-on", "regression",
      "--fail-on-slice", "language",
      "--fail-on-slice", "entity",
      "--slice-min-difference", "0.1",
      "--slice-min-difference", "0.25",
      "--report-file", "first.md",
      "--report-file", "final.md",
    ]);
    expect(parsed).not.toBe("help");
    if (parsed !== "help") {
      expect(parsed.developmentMustPass).toBe(true);
      expect(parsed.failOnSlice).toEqual(["language", "entity"]);
      expect(parsed.sliceMinDifference).toBe(0.25);
      expect(parsed.reportFile).toBe("final.md");
    }
  });
});

describe("--development-must-pass parity", () => {
  it.each(["no_clear_difference", "improvement"])(
    "blocks with exit 1 on failure even without --fail-on regression (verdict=%s)",
    async (verdict) => {
      const aq = setupDevelopment(new FakeAQ(), { failures: 2 });
      aq.compare.verdict = verdict;
      const dir = mkdtempSync(join(tmpdir(), "aq-dev-"));
      const reportPath = join(dir, "comment.md");
      const [code, out] = await runEval(aq, [
        "--compare-to", "current",
        "--development-must-pass",
        "--json",
        "--report-file", reportPath,
      ]);
      expect(code).toBe(1);
      const result = JSON.parse(out);
      expect(result.exit_code).toBe(1);
      expect(result.development_must_pass).toBe(true);
      expect(result.compare.verdict).toBe(verdict);
      expect(aq.sent("POST", "/v1/experiments").row_scope).toBe("development");
      expect(aq.experimentQueries.some(([p, params]) =>
        p === `/v1/experiments/${RESULT}` && params.some(([k, v]) => k === "development_must_pass" && v === "true"),
      )).toBe(true);
      const md = readFileSync(reportPath, "utf8");
      expect(md).toContain("Development check failed: 2 of 5 must-pass cases failed.");
      expect(md).toContain("Failed must-pass rows: 1, 2.");
      expect(md).toContain("Not release acceptance.");
    },
  );

  it("leaves comparison outcome intact when all development cases pass", async () => {
    const aq = setupDevelopment(new FakeAQ());
    const [code, out] = await runEval(aq, [
      "--compare-to", "current",
      "--fail-on", "regression",
      "--development-must-pass",
      "--row-scope", "development",
      "--json",
    ]);
    expect(code).toBe(0);
    expect(JSON.parse(out).verdict).toBe("no_clear_difference");

    const aqReg = setupDevelopment(new FakeAQ());
    aqReg.compare = comparison("regression");
    const [regCode, regOut] = await runEval(aqReg, [
      "--compare-to", "current",
      "--fail-on", "regression",
      "--development-must-pass",
    ]);
    expect(regCode).toBe(1);
    expect(regOut).toContain("Development must-pass condition passed: all 5 cases passed.");
    expect(regOut).toContain("Development check did not pass the other existing check controls.");
    expect(regOut).toContain("Result: fail. Regression on States the value.");
  });

  it("exits 3 on unknown development cases and writes unknown rows to report file", async () => {
    const aq = setupDevelopment(new FakeAQ(), { unknown: 1 });
    const dir = mkdtempSync(join(tmpdir(), "aq-dev-"));
    const reportPath = join(dir, "comment.md");
    const [code, out] = await runEval(aq, [
      "--scorer", "States the value",
      "--development-must-pass",
      "--report-file", reportPath,
    ]);
    expect(code).toBe(3);
    expect(out).toContain("not judged");
    const md = readFileSync(reportPath, "utf8");
    expect(md).toContain("Unknown must-pass rows: 5.");
    expect(md).toContain("could not be scored");
  });

  it("exits 3 on missing or conflicting development_check", async () => {
    const aq = setupDevelopment(new FakeAQ());
    delete aq.result.development_check;
    const [code, out] = await runEval(aq, ["--scorer", "States the value", "--development-must-pass", "--json"]);
    expect(code).toBe(3);
    expect(JSON.parse(out).reason).toContain("could not be verified");
  });

  it("stays unknown without echoing private error or redispatching when readback fails", async () => {
    const aq = setupDevelopment(new FakeAQ());
    const client = fakeClient(aq);
    vi.spyOn(client, "developmentCheck").mockRejectedValue(
      new HumaxError("private diagnostic", null, { code: "masking_unavailable" }),
    );
    const dir = mkdtempSync(join(tmpdir(), "aq-dev-"));
    const reportPath = join(dir, "comment.md");
    const [code, out, err] = await runEval(aq, [
      "--scorer", "States the value",
      "--development-must-pass",
      "--report-file", reportPath,
    ], client);
    expect(code).toBe(3);
    expect(out + err + readFileSync(reportPath, "utf8")).not.toContain("private diagnostic");
    expect(aq.calls.filter(([m, p]) => m === "POST" && p === "/v1/experiments")).toHaveLength(1);
  });

  it.each([
    [["--task", "some-task"]],
    [["--row-scope", "held_out"]],
    [["--row-scope", "all"]],
  ])("refuses incompatible flags before any API call: %j", async (extra) => {
    const aq = new FakeAQ();
    const dir = mkdtempSync(join(tmpdir(), "aq-dev-"));
    const reportPath = join(dir, "should-not-exist.md");
    const [code, , err] = await runEval(aq, [
      "--development-must-pass",
      "--report-file", reportPath,
      ...extra,
    ]);
    expect(code).toBe(2);
    expect(err).toContain("--development-must-pass");
    expect(aq.calls).toHaveLength(0);
    expect(existsSync(reportPath)).toBe(false);
  });
});

describe("--fail-on-slice and --slice-min-difference parity", () => {
  it("fails with exit 1 when a slice regresses despite overall improvement", async () => {
    const aq = setupGainWithSlice("regression");
    const dir = mkdtempSync(join(tmpdir(), "aq-slice-"));
    const reportPath = join(dir, "report.md");
    const [code, out, err] = await runEval(aq, [
      "--compare-to", "current",
      "--fail-on", "regression",
      "--fail-on-slice", "language",
      "--report-file", reportPath,
    ]);
    expect(code).toBe(1);
    expect(err).toBe("");
    expect(aq.compareQueries[0].filter(([k]) => k.startsWith("slice"))).toEqual([["slice", "language"]]);
    expect(out).toContain("Result: fail. Regression in slice language=fi on States the value.");
    const md = readFileSync(reportPath, "utf8");
    expect(md).toContain("Result: regression.");
    expect(md).toContain("Regression in slice language=fi on States the value.");
    for (const text of [out, md.replaceAll("\\", "")]) {
      expect(text).toContain("language=en: Improvement. N=100 rows.");
      expect(text).toContain("language=fi: Regression on States the value. N=50 rows.");
      expect(text).toContain("language=sv: Too small to tell, cannot show a clear difference. N=8 rows.");
    }
  });

  it("passes with exit 0 when no tested slice regresses", async () => {
    const aq = setupGainWithSlice("no_clear_difference");
    const [code, out] = await runEval(aq, [
      "--compare-to", "current",
      "--fail-on", "regression",
      "--fail-on-slice", "language",
    ]);
    expect(code).toBe(0);
    expect(out).toContain("language=fi: No clear difference. N=50 rows.");
    expect(out).toContain("Result: pass. No regression, and no regression in a tested slice.");
  });

  it("supports repeatable --fail-on-slice, trims and deduplicates dimensions", async () => {
    const aq = setupGainWithSlice("no_clear_difference");
    aq.sliceCompare!.dimensions = ["language", "entity"];
    aq.sliceCompare!.min_difference = 1;
    aq.sliceCompare!.slices.push({
      dimension: "entity",
      value: "person",
      rows: 40,
      result: "no_clear_difference",
      driven_by: [],
      scorers: [{
        scorer_id: SC1,
        name: "States the value",
        base_mean: 0.5,
        candidate_mean: 0.5,
        difference: 0,
        improved: 1,
        regressed: 1,
        unchanged: 38,
        verdict: "no_clear_difference",
        status: "compared",
      }],
    });
    const [code, out] = await runEval(aq, [
      "--compare-to", "current",
      "--fail-on", "regression",
      "--fail-on-slice", " language ",
      "--fail-on-slice", "entity",
      "--fail-on-slice", "language",
      "--slice-min-difference", "1",
      "--json",
    ]);
    expect(code).toBe(0);
    expect(aq.compareQueries[0].filter(([k]) => k.startsWith("slice"))).toEqual([
      ["slice", "language"],
      ["slice", "entity"],
      ["slice_min_difference", "1"],
    ]);
    expect(JSON.parse(out).slice_rule).toEqual({ dimensions: ["language", "entity"], min_difference: 1 });
  });

  it("passes --slice-min-difference and handles undetectable small slices", async () => {
    const aq = setupGainWithSlice("no_clear_difference");
    aq.sliceCompare!.slices[2].min_difference = 0.62;
    aq.sliceCompare!.min_difference = 0.2;
    const [code, out] = await runEval(aq, [
      "--compare-to", "current",
      "--fail-on", "regression",
      "--fail-on-slice", "language",
      "--slice-min-difference", "0.2",
    ]);
    expect(code).toBe(0);
    expect(aq.compareQueries[0].filter(([k]) => k.startsWith("slice"))).toEqual([
      ["slice", "language"],
      ["slice_min_difference", "0.2"],
    ]);
    expect(out).toContain("language=sv: Too small to tell, can only show a difference of about 0.62 or more. N=8 rows.");
    expect(out).toContain("Slices that cannot show a difference of 0.2 are too small to tell.");
  });

  it("includes slice_rule with null min_difference and places slices after task verdict", async () => {
    const aq = setupGainWithSlice("regression");
    aq.tasks = [{ id: TASK, name: "Answer questions", agent_id: AGENT, dataset_id: DS, bar: { version: 2 } }];
    aq.taskVerdict = {
      status: "meets",
      bar_version: 2,
      experiment_id: RESULT,
      thresholds: [{
        metric: "quality",
        value: 0.8,
        scorer_id: SC1,
        status: "meets",
        observed: 1,
        bound: 0.91,
        cases: 30,
      }],
      requirements: [],
    };
    const dir = mkdtempSync(join(tmpdir(), "aq-slice-"));
    const reportPath = join(dir, "task.md");
    const [code, out] = await runEval(aq, [
      "--compare-to", "current",
      "--fail-on", "regression",
      "--task", TASK,
      "--fail-on-slice", "language",
      "--report-file", reportPath,
      "--json",
    ]);
    expect(code).toBe(1);
    const data = JSON.parse(out);
    expect(data.exit_code).toBe(1);
    expect(data.slice_rule).toEqual({ dimensions: ["language"], min_difference: null });
    expect(data.compare.slice_compare).toEqual(aq.sliceCompare);
    const md = readFileSync(reportPath, "utf8").replaceAll("\\", "");
    const taskAt = md.indexOf("Task &quot;Answer questions&quot;");
    const slicesAt = md.indexOf("Slice rule: a regression in any slice");
    expect(taskAt).toBeGreaterThan(-1);
    expect(slicesAt).toBeGreaterThan(taskAt);
    expect(md.slice(slicesAt)).toContain("N=50 rows");
  });

  it("exits 3 on missing slice tags or absent slice_compare", async () => {
    const aq = setupGainWithSlice("no_clear_difference");
    aq.sliceCompare!.dimensions = ["language", "entity"];
    aq.sliceCompare!.missing_dimensions = ["entity"];
    let [code, out] = await runEval(aq, [
      "--compare-to", "current",
      "--fail-on", "regression",
      "--fail-on-slice", "language",
      "--fail-on-slice", "entity",
    ]);
    expect(code).toBe(3);
    expect(out).toContain("No compared row has a tag for entity, so the slice rule cannot be checked.");

    aq.sliceCompare = null;
    [code, out] = await runEval(aq, [
      "--compare-to", "current",
      "--fail-on", "regression",
      "--fail-on-slice", "language",
    ]);
    expect(code).toBe(3);
    expect(out).toContain("per-slice comparison could not be verified");
  });

  it.each([
    [["--compare-to", "current", "--fail-on-slice", "language"], "--fail-on-slice needs --fail-on regression"],
    [["--compare-to", "current", "--fail-on", "regression", "--slice-min-difference", "0.2"], "--slice-min-difference needs --fail-on-slice"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--slice-min-difference", "1.5"], "above 0 and at most 1"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--slice-min-difference", "0"], "above 0 and at most 1"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--slice-min-difference=-0.1"], "above 0 and at most 1"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--slice-min-difference", "-0.1"], "ambiguous"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--slice-min-difference", "NaN"], "invalid float value"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--slice-min-difference", "Infinity"], "above 0 and at most 1"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--slice-min-difference", "abc"], "invalid float value"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--slice-min-difference", ""], "invalid float value"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", " "], "--fail-on-slice needs"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--fail-on-slice", ""], "--fail-on-slice needs"],
    [["--compare-to", "current", "--fail-on", "regression", "--fail-on-slice", "language", "--slice-min-difference", "0.2", "--slice-min-difference", "2"], "above 0 and at most 1"],
  ])("rejects invalid slice options before any call: %j", async (argv, expected) => {
    const aq = new FakeAQ();
    const [code, , err] = await runEval(aq, argv);
    expect(code).toBe(2);
    expect(err.toLowerCase()).toContain(expected.toLowerCase());
    expect(aq.calls).toHaveLength(0);
  });
});

describe("--report-file behavior", () => {
  it("writes Markdown report even when evaluation fails or is unjudged and keeps exit code", async () => {
    const dir = mkdtempSync(join(tmpdir(), "aq-report-"));

    const aqReg = new FakeAQ();
    aqReg.compare = comparison("regression");
    const regFile = join(dir, "reg.md");
    const [regCode, regOut] = await runEval(aqReg, [
      "--compare-to", "current", "--fail-on", "regression", "--json", "--report-file", regFile,
    ]);
    expect(regCode).toBe(1);
    expect(JSON.parse(regOut).exit_code).toBe(1);
    expect(readFileSync(regFile, "utf8")).toContain("Result: regression.");

    const aqFail = new FakeAQ();
    aqFail.result.status = "failed";
    aqFail.result.stop_reason = "Agent unavailable.";
    const failFile = join(dir, "failed.md");
    const [failCode] = await runEval(aqFail, [
      "--compare-to", "current", "--fail-on", "regression", "--report-file", failFile,
    ]);
    expect(failCode).toBe(3);
    const failedMd = readFileSync(failFile, "utf8");
    expect(failedMd).toContain("Result: not judged.");
    expect(failedMd).toContain("Agent unavailable.");
    expect(failedMd).not.toContain("Result: pass");
  });

  it("exits 3 when report file cannot be written", async () => {
    const aq = new FakeAQ();
    const missing = join(tmpdir(), "no-such-dir-aq-sdk-ts-test", "report.md");
    const [code, , err] = await runEval(aq, ["--scorer", "States the value", "--report-file", missing]);
    expect(code).toBe(3);
    expect(err).toContain("The report could not be written:");
  });

  it("supports --report-file on humax-js gate for passing and below-bar verdicts", async () => {
    const dir = mkdtempSync(join(tmpdir(), "aq-gate-report-"));
    const aqPass = new FakeAQ();
    aqPass.tasks = [{
      id: TASK,
      name: "Release quality",
      agent_id: AGENT,
      dataset_id: DS,
      bar: { version: 3, thresholds: [{ metric: "quality", scorer_id: SC1, value: 0.8 }] },
    }];
    aqPass.taskVerdict = {
      status: "meets",
      bar_version: 3,
      experiment_id: RESULT,
      adoptable: true,
      adopt_waits_for: [],
      thresholds: [{
        metric: "quality",
        scorer_id: SC1,
        scorer: "States the value",
        value: 0.8,
        status: "meets",
        observed: 0.95,
        bound: 0.86,
        cases: 30,
      }],
      requirements: [{ code: "held_out_present", status: "meets" }],
    };
    const passFile = join(dir, "gate-pass.md");
    const [passCode] = await runRaw(aqPass, [
      "gate", "--experiment", RESULT, "--poll", "0", "--report-file", passFile,
    ]);
    expect(passCode).toBe(0);
    expect(readFileSync(passFile, "utf8")).toContain("Result: meets the task bar.");

    aqPass.taskVerdict.status = "below";
    aqPass.taskVerdict.adoptable = false;
    aqPass.taskVerdict.thresholds[0].status = "below";
    const belowFile = join(dir, "gate-below.md");
    const [belowCode] = await runRaw(aqPass, [
      "gate", "--agent", "my-agent", "--budget", "1.00", "--poll", "0", "--report-file", belowFile,
    ]);
    expect(belowCode).toBe(1);
    expect(readFileSync(belowFile, "utf8")).toContain("Result: below the task bar.");
  });
});
