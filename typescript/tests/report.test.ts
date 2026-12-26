import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

import { Config } from "../src/config.js";
import * as report from "../src/report.js";
import type { Comparison, DevelopmentCheck, Experiment, SliceCompare } from "../src/types.js";
import { AGENT, comparison, DS, experiment, RESULT, SC1 } from "./fake.js";

function devExperiment(over: Partial<Experiment> = {}): Experiment {
  return experiment(RESULT, "dev run", {
    dataset_version_id: "frozen-ver-1",
    progress: { finished: 3, total: 3, row_scope: "development" },
    ...over,
  });
}

function devCheck(exp: Experiment, opts: { failures?: number; unknown?: number } = {}): DevelopmentCheck {
  const failures = opts.failures ?? 0;
  const unknown = opts.unknown ?? 0;
  return {
    kind: "development_must_pass",
    release_acceptance: false,
    experiment_id: exp.id,
    dataset_id: exp.dataset_id,
    dataset_version_id: exp.dataset_version_id!,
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

function sliced(fiResult: "regression" | "no_clear_difference" = "regression"): SliceCompare {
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

describe("report development checks", () => {
  it("passes on valid passing development check and leaves statistical outcome intact", () => {
    const exp = devExperiment();
    const check = devCheck(exp);
    expect(report.developmentOutcome(exp, check)).toEqual({ code: report.OK, reason: null });
    expect(report.outcome(exp, null, null, {
      compareWanted: false,
      failOn: null,
      developmentWanted: true,
      developmentCheck: check,
    })).toEqual({ code: report.OK, reason: null });
  });

  it("blocks on failed must-pass rows even without failOn", () => {
    const exp = devExperiment();
    const check = devCheck(exp, { failures: 2 });
    const res = report.outcome(exp, comparison("improvement"), null, {
      compareWanted: true,
      failOn: null,
      developmentWanted: true,
      developmentCheck: check,
    });
    expect(res).toEqual({
      code: report.REGRESSION,
      reason: "Development check failed: 2 of 5 must-pass cases failed.",
    });
  });

  it("exits unjudged on unresolved cases", () => {
    const exp = devExperiment();
    const check = devCheck(exp, { unknown: 1 });
    expect(report.developmentOutcome(exp, check)).toEqual({
      code: report.UNJUDGED,
      reason: "Development check unknown: 1 of 5 must-pass cases could not be scored.",
    });
  });

  it.each([
    ["null check", () => null],
    ["missing version id", (c: DevelopmentCheck) => { c.dataset_version += 1; return c; }],
    ["wrong run id", (c: DevelopmentCheck) => { c.experiment_id = "other"; return c; }],
    ["boolean failures", (c: DevelopmentCheck) => { (c as Record<string, unknown>).failures = false; return c; }],
    ["string unknown_rows", (c: DevelopmentCheck) => { (c as Record<string, unknown>).unknown_rows = ["private"]; return c; }],
    ["release_acceptance true", (c: DevelopmentCheck) => { c.release_acceptance = true; return c; }],
    ["empty scorers", (c: DevelopmentCheck) => { c.scorers = []; return c; }],
    ["missing bound", (c: DevelopmentCheck) => { c.bound = null; return c; }],
    ["non-null reason", (c: DevelopmentCheck) => { c.reason = "extra"; return c; }],
    ["duplicate failed rows", (c: DevelopmentCheck) => {
      c.failures = 2; c.status = "failed"; c.failed_rows = [1, 1]; c.scorers[0].failures = 2; return c;
    }],
  ])("refuses unverified development check: %s", (_name, mutate) => {
    const exp = devExperiment();
    const check = mutate(devCheck(exp));
    expect(report.developmentOutcome(exp, check)).toEqual({
      code: report.UNJUDGED,
      reason: report.DEVELOPMENT_UNKNOWN,
    });
  });

  it("refuses combining development check with signed task gate", () => {
    const exp = devExperiment();
    const check = devCheck(exp);
    const res = report.outcome(exp, null, null, {
      compareWanted: false,
      failOn: null,
      taskWanted: true,
      developmentWanted: true,
      developmentCheck: check,
    });
    expect(res).toEqual({
      code: report.UNJUDGED,
      reason: "Development checks cannot establish signed task acceptance.",
    });
  });

  it("renders only approved projection in developmentLines and prSummary", () => {
    const exp = devExperiment({ name: "private secret name" });
    const cmp = comparison("regression");
    cmp.base.name = "private base name";
    (cmp as Record<string, unknown>).rows = [{ input: "private row input" }];
    const check = devCheck(exp, { failures: 1 });
    const text = report.prSummary({
      exit_code: report.REGRESSION,
      reason: "private diagnostic",
      experiment: exp,
      compare: cmp,
      development_must_pass: true,
      development_check: check,
    });
    expect(text).toContain("## Humax OS development check");
    expect(text).toContain("Development only. Not release acceptance.");
    expect(text).toContain("Failed must-pass rows: 1.");
    expect(text).toContain("Must-pass failure-rate upper bound: 0.8.");
    expect(text).toContain("Statistical result: Regression.");
    expect(text).not.toContain("private secret name");
    expect(text).not.toContain("private base name");
    expect(text).not.toContain("private row input");
    expect(text).not.toContain("private diagnostic");
  });

  it("notes when development check passes but other gate controls fail", () => {
    const exp = devExperiment();
    const check = devCheck(exp);
    const lines = report.developmentLines({
      exit_code: report.REGRESSION,
      experiment: exp,
      compare: comparison("regression"),
      development_must_pass: true,
      development_check: check,
    });
    expect(lines).toContain("Development must-pass condition passed: all 5 cases passed.");
    expect(lines).toContain("Development check did not pass the other existing check controls.");
  });
});

describe("report slice gate and rendering", () => {
  it("fails on a slice regression and reports slice details", () => {
    const cmp: Comparison = { ...comparison("improvement"), slice_compare: sliced("regression") };
    const res = report.sliceOutcome(cmp, ["language"]);
    expect(res).toEqual({
      code: report.REGRESSION,
      reason: "Regression in slice language=fi on States the value.",
    });
    const lines = report.sliceLines(cmp, ["language"]);
    expect(lines[0]).toBe("Slice rule: a regression in any slice of language fails the check.");
    expect(lines[1]).toContain("2 of 3 slices tested.");
    expect(lines.join("\n")).toContain("language=en: Improvement. N=100 rows.");
    expect(lines.join("\n")).toContain("language=fi: Regression on States the value. N=50 rows.");
    expect(lines.join("\n")).toContain("language=sv: Too small to tell, cannot show a clear difference. N=8 rows.");
  });

  it("passes when no tested slice regressed and reports undetectable min_difference", () => {
    const sc = sliced("no_clear_difference");
    sc.min_difference = 0.2;
    sc.slices[2].min_difference = 0.62;
    const cmp: Comparison = { ...comparison("improvement"), slice_compare: sc };
    expect(report.sliceOutcome(cmp, ["language"], 0.2)).toEqual({ code: report.OK, reason: null });
    const text = report.sliceLines(cmp, ["language"]).join("\n");
    expect(text).toContain("Slices that cannot show a difference of 0.2 are too small to tell.");
    expect(text).toContain("language=sv: Too small to tell, can only show a difference of about 0.62 or more. N=8 rows.");
  });

  it.each([
    ["missing slice_compare", (c: Comparison) => { c.slice_compare = null; }],
    ["wrong dimensions", (c: Comparison) => { c.slice_compare!.dimensions = ["entity"]; }],
    ["wrong min_difference", (c: Comparison) => { c.slice_compare!.min_difference = 0.3; }],
    ["empty slices", (c: Comparison) => { c.slice_compare!.slices = []; }],
    ["undetectable with scorers", (c: Comparison) => { c.slice_compare!.slices[2].scorers = [c.scorers[0]]; }],
    ["mismatched slice verdict", (c: Comparison) => { c.slice_compare!.slices[1].result = "no_clear_difference"; }],
    ["rows < 1", (c: Comparison) => { c.slice_compare!.slices[0].rows = 0; }],
  ])("returns unjudged on inconsistent slice_compare: %s", (_name, mutate) => {
    const cmp: Comparison = { ...comparison("improvement"), slice_compare: sliced("regression") };
    mutate(cmp);
    expect(report.sliceOutcome(cmp, ["language"])).toEqual({
      code: report.UNJUDGED,
      reason: report.SLICE_UNVERIFIED,
    });
  });

  it("returns unjudged when slice_metadata_status is not valid", () => {
    const cmp: Comparison = { ...comparison("improvement"), slice_compare: sliced("regression") };
    cmp.slice_compare!.slice_metadata_status = "unknown";
    expect(report.sliceOutcome(cmp, ["language"])).toEqual({
      code: report.UNJUDGED,
      reason: "Some compared rows have slice tags that are not valid, so the slice rule cannot be checked.",
    });
  });

  it("returns unjudged with missing_dimensions message", () => {
    const sc = sliced("no_clear_difference");
    sc.dimensions = ["language", "entity"];
    sc.missing_dimensions = ["entity"];
    const cmp: Comparison = { ...comparison("improvement"), slice_compare: sc };
    expect(report.sliceOutcome(cmp, ["language", "entity"])).toEqual({
      code: report.UNJUDGED,
      reason: "No compared row has a tag for entity, so the slice rule cannot be checked.",
    });
    expect(report.sliceLines(cmp, ["language", "entity"]).join("\n")).toContain("entity: no compared row has a tag.");
  });
});

describe("report prSummary, bounds, and link hygiene", () => {
  it("escapes markdown/HTML and drops invalid or credential-bearing links", () => {
    const exp = experiment("e", "<script>@someone</script>");
    const cmp = comparison();
    (cmp as Record<string, unknown>).rows = [{ input: "private question", candidate_output_text: "private response" }];
    for (const badLink of [
      "javascript:bad",
      "https://user:secret@ui.example.test",
      "https:///no-host",
      "https://ui.example.test:invalid",
      "https://[broken",
      "https://bad host.test",
      "https://bad\\host.test",
      "https://ui.example.test/?token=secret",
    ]) {
      const md = report.prSummary({ exit_code: report.OK, experiment: exp, compare: cmp, link: badLink });
      expect(md).not.toContain("<script>");
      expect(md).not.toContain("@someone");
      expect(md).not.toContain("private question");
      expect(md).not.toContain("Open evaluation");
    }
  });

  it("percent-encodes markdown link destination characters and preserves hash links", () => {
    const encoded = report.prSummary({
      exit_code: report.UNJUDGED,
      link: "https://ui.example.test/path) [bad](<x>)\\\n",
    });
    expect(encoded).toContain("[Open evaluation](https://ui.example.test/path%29%20[bad]%28%3Cx%3E%29%5C%0A)");

    const cfg = new Config({ project: null, apiKey: "k", endpoint: "https://api.test", uiUrl: "https://ui.test" });
    const normalUrl = report.link(cfg, experiment("cand", "cand"), "base");
    expect(normalUrl).toBe(`https://ui.test/#/agents/${AGENT}/compare?base=base&candidate=cand`);
    const md = report.prSummary({ exit_code: report.UNJUDGED, link: normalUrl });
    expect(md).toContain(`[Open evaluation](https://ui.test/#/agents/${AGENT}/compare?base=base&candidate=cand)`);
  });

  it("omits link when configured uiUrl carries query or fragment", () => {
    for (const suffix of ["?token=secret", "#token=secret"]) {
      const cfg = { project: null, apiKey: "k", endpoint: "https://api.test", uiUrl: `https://ui.test/${suffix}` } as Config;
      expect(report.link(cfg, experiment("cand", "cand"), "base")).toBeNull();
    }
  });

  it("renders paired-difference bounds and handles malformed bounds safely", () => {
    const cmp = comparison("improvement");
    cmp.scorers[0].unchanged = 41;
    cmp.scorers[0].excluded = 2;
    cmp.scorers[0].interval = {
      lower: -0.12,
      upper: 0.34,
      method: "bonferroni-clopper-pearson-discordance",
      alpha: 0.025,
    };
    cmp.scorers[0].alpha_regression = 0.05;
    const text = report.compareLines(cmp).join("\n");
    expect(text).toContain("41 same, 2 excluded.");
    expect(text).toContain("Paired-difference confidence bounds (candidate minus baseline): lower -0.12, upper +0.34");
    expect(text).toContain("lower one-sided alpha 0.025, upper one-sided alpha 0.05.");

    const malformed = comparison();
    malformed.scorers[0].interval = {
      lower: Number.NaN,
      upper: Number.POSITIVE_INFINITY,
      method: "PRIVATE_METHOD",
      alpha: 1,
    };
    malformed.scorers[0].alpha_regression = 0;
    const malText = report.compareLines(malformed).join("\n");
    expect(malText).toContain("lower unknown, upper unknown, method unknown, lower one-sided alpha unknown, upper one-sided alpha unknown.");
    expect(malText).not.toContain("PRIVATE_METHOD");
  });

  it("formats resource bounds in taskLines without rounding over/under bar", () => {
    const lines = report.taskLines({ name: "Fictional task", id: "t" }, {
      status: "meets",
      bar_version: 1,
      experiment_id: "e",
      thresholds: [
        {
          metric: "cost_per_correct_task_usd",
          value: 0.1,
          observed: 0.07,
          bound: 0.0904162470004,
          status: "meets",
          resource_bound: {
            eligible: true,
            cost_ceiling_usd: "0.2",
            cost_runs_before_ceiling: 0,
            cost_requests_before_ceiling: true,
            cost_scopes: ["model_tokens"],
          },
        },
        {
          metric: "cost_per_correct_task_usd",
          value: 0.1,
          observed: 0.1000004,
          bound: null,
          status: "below",
          cost_is_lower_bound: true,
        },
        {
          metric: "cost_per_correct_task_usd",
          value: 0.1,
          observed: 0.0999999,
          bound: null,
          status: "unknown",
          cost_is_lower_bound: true,
        },
      ],
    });
    expect(lines[1]).toBe("  Cost per fully correct task (USD): 0.070000 observed, upper bound 0.090417; bar: ≤ 0.1. meets.");
    expect(lines[2]).toContain("holds only if no question can cost more than 0.2");
    expect(lines[3]).toBe("  Cost per fully correct task (USD): 0.1000004 known lower bound; bar: ≤ 0.1. below.");
    expect(lines[4]).toBe("  Cost per fully correct task (USD): 0.099999 known lower bound; bar: ≤ 0.1. unknown.");
  });

  it("matches Python slice-rule-off golden PR summary fixture when present", () => {
    const monoFixture = new URL("../../aq-sdk/tests/fixtures/slice-rule-off.json", import.meta.url);
    const pubFixture = new URL("../../python/tests/fixtures/slice-rule-off.json", import.meta.url);
    const path = existsSync(monoFixture) ? monoFixture : existsSync(pubFixture) ? pubFixture : null;
    if (!path) return;
    const golden = JSON.parse(readFileSync(path, "utf8")) as {
      json: { out: string; report: string };
    };
    const payload = JSON.parse(golden.json.out) as report.ReportResult;
    expect(report.prSummary(payload)).toBe(golden.json.report);
  });

  it("escapes unknown cmp.verdict and avoids prototype lookup in prSummary", () => {
    const cmp = comparison("<script>x</script> @someone [a](https://evil.test)");
    const md = report.prSummary({ exit_code: report.OK, experiment: experiment("e", "clean"), compare: cmp });
    expect(md).not.toContain("<script>");
    expect(md).not.toContain("@someone");
    expect(md).not.toContain("[a](https://evil.test)");
    expect(md).toContain("&lt;script&gt;");
    expect(md).toContain("&\\#64;someone");

    const protoCmp = comparison("toString");
    const protoMd = report.prSummary({ exit_code: report.OK, experiment: experiment("e", "clean"), compare: protoCmp });
    expect(protoMd).toContain("Result: toString.");
    expect(protoMd).not.toContain("native code");
    expect(protoMd).not.toContain("function");
  });
});

describe("report gate correctness and hidden pass-rate guards", () => {
  it.each(["unknown_future_verdict", "toString", null, 123])("returns unjudged for unrecognized cmp.verdict: %j", (verdict) => {
    const exp = experiment(RESULT, "cand");
    const cmp = comparison("no_clear_difference");
    (cmp as Record<string, unknown>).verdict = verdict;
    const res = report.outcome(exp, cmp, null, { compareWanted: true, failOn: "regression" });
    expect(res.code).toBe(report.UNJUDGED);
  });

  it.each(["pending", { pending: true }, 123])("returns unjudged and stays safe to render for non-array adopt_waits_for: %j", (waiting) => {
    const exp = experiment(RESULT, "cand");
    const verdict = {
      status: "meets",
      bar_version: 1,
      experiment_id: RESULT,
      thresholds: [{ metric: "quality", status: "meets", value: 0.8 }],
      adopt_waits_for: waiting,
    } as unknown as Parameters<typeof report.taskOutcome>[1];
    expect(report.taskOutcome(exp, verdict).code).toBe(report.UNJUDGED);
    expect(() => report.taskLines({ id: "t", name: "Task" }, verdict)).not.toThrow();
    expect(() => report.junitXml({ exit_code: report.UNJUDGED, experiment: exp, task: { id: "t", name: "Task" }, task_verdict: verdict })).not.toThrow();
  });

  it("returns unjudged when a non-undetectable slice has only not_compared scorers", () => {
    const sc = sliced("no_clear_difference");
    sc.slices[1].scorers[0].status = "not_compared";
    const cmp: Comparison = { ...comparison("improvement"), slice_compare: sc };
    expect(report.sliceOutcome(cmp, ["language"])).toEqual({
      code: report.UNJUDGED,
      reason: report.SLICE_UNVERIFIED,
    });
  });

  it.each([
    ["candidate", { target_errors: Number.NaN }],
    ["candidate", { timeouts: Number.NaN }],
    ["candidate", { target_errors: "2", timeouts: 1 }],
    ["candidate", { target_errors: null }],
    ["candidate", { timeouts: undefined }],
    ["candidate", { target_errors: -1 }],
    ["candidate", { ok: 2, target_errors: 0, timeouts: 0 }],
    ["candidate", { ok: 2, target_errors: 2, timeouts: 0 }],
    ["candidate", { not_run: 1 }],
    ["candidate", { rows_not_run: 1 }],
    ["baseline", { target_errors: Number.NaN }],
    ["baseline", { target_errors: "2" }],
    ["baseline", { ok: 2, target_errors: 0, timeouts: 0 }],
  ] as const)("rejects invalid or inconsistent terminal counts on %s: %j", (side, patch) => {
    const exp = experiment(RESULT, "cand");
    const cmp = comparison("no_clear_difference");
    const target = side === "candidate" ? exp : cmp.base;
    Object.assign(target.summary!, patch);
    if ("ok" in patch && patch.ok === 2) target.summary!.scorers![0].scored = 2;
    const res = report.outcome(exp, cmp, null, { compareWanted: true, failOn: "regression", allowErrors: 100 });
    expect(res.code).toBe(report.UNJUDGED);
  });

  it("does not concatenate strings or print NaN for malformed task error counts in summaryLines", () => {
    const exp = experiment(RESULT, "cand");
    Object.assign(exp.summary!, { target_errors: "2", timeouts: 1 });
    const text = report.summaryLines(exp).join("\n");
    expect(text).not.toContain("21");
    expect(text).toContain("unknown task errors");

    Object.assign(exp.summary!, { target_errors: Number.NaN, timeouts: 0 });
    expect(report.summaryLines(exp).join("\n")).toContain("unknown task errors");
  });

  it("enforces D-035 hidden pass-rate guard in outcome, prSummary, and junitXml", () => {
    const exp = experiment(RESULT, "secret run", { purpose: "judge_labels", pass_rate_hidden: true });
    const cmp = comparison("improvement");

    expect(report.outcome(exp, null, null, { compareWanted: false, failOn: null })).toEqual({ code: report.OK, reason: null });
    expect(report.outcome({ ...exp, status: "failed", stop_reason: "boom" }, null, null, { compareWanted: false, failOn: null }).code)
      .toBe(report.UNJUDGED);
    for (const opts of [
      { compareWanted: false, failOn: "regression" },
      { compareWanted: true, failOn: null },
      { compareWanted: false, failOn: null, taskWanted: true },
      { compareWanted: false, failOn: null, developmentWanted: true },
      { compareWanted: false, failOn: null, sliceDimensions: ["language"] },
    ]) {
      const res = report.outcome(exp, cmp, null, opts);
      expect(res.code).toBe(report.UNJUDGED);
      expect(res.reason).toContain("judge-labels");
    }

    const md = report.prSummary({
      exit_code: report.UNJUDGED,
      experiment: exp,
      compare: cmp,
      development_must_pass: true,
      link: "https://app.test/#/agents/a/experiments/c",
      reason: "Pass rates are hidden for judge-labels runs, so this run cannot be used as a gate.",
    });
    expect(md).toContain(`Uploaded judge-labels run ${RESULT} for labelling`);
    expect(md).toContain("Result: not judged.");
    for (const forbidden of ["67%", "0.67", "0.90", "0.40", "Compared with", "Open evaluation", "development check"]) {
      expect(md).not.toContain(forbidden);
    }
    const resultFlagMd = report.prSummary({
      exit_code: report.OK,
      purpose: "judge_labels",
      experiment: experiment(RESULT, "plain"),
      compare: cmp,
    });
    expect(resultFlagMd).toContain("Evaluation completed.");
    expect(resultFlagMd).toContain(`Uploaded judge-labels run ${RESULT} for labelling`);
    expect(resultFlagMd).not.toContain("67%");
    expect(resultFlagMd).not.toContain("Compared with");

    const xml = report.junitXml({
      exit_code: report.UNJUDGED,
      experiment: exp,
      task: { id: "t", name: "Task" },
      task_verdict: {
        status: "meets",
        bar_version: 2,
        experiment_id: RESULT,
        thresholds: [{ metric: "quality", status: "meets", observed: 0.99, bound: 0.95, value: 0.8 }],
      },
      reason: "Pass rates are hidden for judge-labels runs.",
    });
    expect(xml).toContain('errors="1"');
    expect(xml).not.toContain("0.99");
    expect(xml).not.toContain("0.95");
  });
});

describe("report hardening (malformed inputs, escaping, and URL encoding)", () => {
  it("encodes agent_id, baseId, and candidate.id in report.link and rejects invalid inputs", () => {
    const cfg = new Config({ project: null, apiKey: "k", endpoint: "https://api.test", uiUrl: "https://ui.test" });
    const weirdExp = experiment("cand/1?a=1&b=2#frag", "cand", { agent_id: "ag/ent 1?x=2#top" });
    expect(report.link(cfg, weirdExp, "base/1&k=v#h")).toBe(
      "https://ui.test/#/agents/ag%2Fent%201%3Fx%3D2%23top/compare?base=base%2F1%26k%3Dv%23h&candidate=cand%2F1%3Fa%3D1%26b%3D2%23frag",
    );
    expect(report.link(cfg, weirdExp, null)).toBe(
      "https://ui.test/#/agents/ag%2Fent%201%3Fx%3D2%23top/experiments/cand%2F1%3Fa%3D1%26b%3D2%23frag",
    );
    expect(report.link(cfg, experiment("", "empty"), null)).toBeNull();
    expect(report.link(cfg, experiment("cand", "cand", { agent_id: 123 as unknown as string }), null)).toBeNull();
    expect(report.link(cfg, experiment(123 as unknown as string, "cand"), null)).toBeNull();
    expect(report.link(cfg, experiment("cand", "cand"), 123 as unknown as string)).toBeNull();
    expect(report.link(cfg, experiment("cand\uD800", "cand"), null)).toBeNull();
    expect(report.link(cfg, experiment("cand", "cand"), "base\uD800")).toBeNull();
    expect(report.link(null as unknown as Config, experiment("cand", "cand"), null)).toBeNull();
    expect(report.link(cfg, null as unknown as Experiment, null)).toBeNull();
    expect(report.link({ uiUrl: 42 } as unknown as Config, experiment("cand", "cand"), null)).toBeNull();
  });

  it.each([true, false, undefined])("says when a verdict is below only for too few questions, and still fails the gate: %s", (short) => {
    const field = short === undefined ? {} : { too_few_questions: short };
    const row = { metric: "quality", status: "below", value: 0.8, observed: 0.9, bound: 0.7, cases: 30, ...field };
    const verdict = {
      status: "below", bar_version: 2, experiment_id: RESULT, thresholds: [row], ...field,
      slices: [{ dimension: "language", value: "tr", cases: 10, status: "below", thresholds: [row], ...field }],
    };
    const words = short ? ", not enough questions" : "";
    expect(report.taskOutcome(experiment(RESULT, "cand"), verdict)).toEqual({ code: report.REGRESSION,
      reason: `The candidate is below the task's signed bar version 2${short ? ": not enough questions to confirm it" : ""}.` });
    const lines = report.taskLines({ id: "t", name: "Task" }, verdict).join("\n");
    expect(lines).toContain(`Task "Task" (t): below${words}. Signed bar version 2.`);
    expect(lines).toContain(`70.0% lower bound; bar: ≥ 80.0%. below${words}.`);
    expect(lines).toContain(`Required slice language=tr: below${words}, 10 cases.`);
    expect(report.prSummary({ exit_code: report.REGRESSION, task: { id: "t", name: "Task" }, task_verdict: verdict }))
      .toContain(`Result: below the task bar${words}.`);
  });

  it("ignores prototype keys in THRESHOLD_METRIC_NAMES", () => {
    const verdict = {
      status: "unknown",
      bar_version: 1,
      experiment_id: "e",
      thresholds: [
        { metric: "toString", status: "meets" },
        { metric: "constructor", status: "meets" },
        { metric: "valueOf", status: "meets" },
      ],
    };
    const lines = report.taskLines({ id: "t", name: "Task" }, verdict).join("\n");
    expect(lines).not.toContain("function");
    expect(lines).not.toContain("native code");
    const md = report.prSummary({
      exit_code: report.UNJUDGED,
      task: { id: "t", name: "Task" },
      task_verdict: verdict,
    });
    expect(md).not.toContain("function");
    expect(md).not.toContain("native code");
  });

  it("strips illegal XML 1.0 characters and lone surrogates while keeping whitespace and astral pairs", () => {
    const dirty = "ok\x00\x01\x08\t\n\x0B\x0C\r\x0E\x1F\uFFFE\uFFFFa\uD800b\uDC00c\uDC00\uD800\uD83D\uDE00<&>\"']]>end";
    const xml = report.junitXml({
      exit_code: report.UNJUDGED,
      task: { id: "t\x00id", name: dirty },
      reason: `why\x07${dirty}`,
      task_verdict: {
        status: "unknown",
        bar_version: 1,
        experiment_id: "e",
        thresholds: [{ metric: "quality", scorer: dirty, status: "unknown", reason: dirty }],
      },
    });
    expect(xml).not.toMatch(/[\x00-\x08\x0B\x0C\x0E-\x1F\uFFFE\uFFFF]/);
    expect(xml).not.toMatch(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/);
    expect(xml).toContain("ok\t\n\rabc\uD83D\uDE00&lt;&amp;&gt;&quot;&apos;]]&gt;end");
  });

  it("strips ANSI escape sequences and escapes CR and tilde in prSummary", () => {
    const ansi = "\x1b[31mred\x1b[0m \x1b]0;win\x07\x1b]8;;https://example.test\x1b\\link\x1b]8;;\x1b\\\x1bM ~~strike~~ a\r\nb\rc\nd";
    const md = report.prSummary({
      exit_code: report.OK,
      experiment: experiment("e", ansi),
      reason: "~~~fence~~~",
    });
    expect(md).not.toContain("\x1b");
    expect(md).not.toContain("\r");
    expect(md).toContain("red link \\~\\~strike\\~\\~ a b c d");
    expect(md).toContain("\\~\\~\\~fence\\~\\~\\~");
  });

  it("handles malformed items and non-finite numbers across rendering helpers without throwing", () => {
    const nullProto = Object.create(null);
    const badExp = {
      id: "e",
      name: nullProto,
      status: "completed",
      summary: {
        rows: Number.NaN,
        attempts: Number.POSITIVE_INFINITY,
        scorers: [
          null,
          42,
          { scorer_id: "s1", name: "S1", mean: "0.5", pass_rate: 1e308, errors: Number.NaN },
          { scorer_id: "s2", name: "S2", mean: Number.NaN, pass_rate: Number.POSITIVE_INFINITY },
          { scorer_id: "s3", name: "S3", mean: Number.NEGATIVE_INFINITY, pass_rate: Number.NEGATIVE_INFINITY },
        ],
      },
      target: { commit_sha: 999 },
      progress: "bad",
    } as unknown as Experiment;
    const sum = report.summaryLines(badExp).join("\n");
    expect(sum).not.toMatch(/NaN|Infinity/);
    expect(sum).toContain("mean unknown");
    expect(sum).toContain("? rows, ? attempts");
    expect(() => report.summaryLines({ ...badExp, summary: { scorers: "bad" } } as unknown as Experiment)).not.toThrow();
    expect(() => report.summaryLines(null as unknown as Experiment)).not.toThrow();

    const sanitized = report.sanitizeHiddenExperiment({
      id: "e",
      summary: { scorers: [null, { scorer_id: "s1", name: "S1", mean: 0.9, pass_rate: 0.8 }] },
    } as unknown as Experiment);
    expect(sanitized.summary?.scorers?.[1]).toMatchObject({ mean: null, pass_rate: null });

    const badCmp = {
      base: null,
      candidate: null,
      matched_rows: Number.NaN,
      verdict: nullProto,
      decision: 123,
      note: { nested: true },
      scorers: [
        null,
        {
          scorer_id: "s1",
          name: "S1",
          status: "compared",
          base_mean: "0.5",
          candidate_mean: Number.NaN,
          difference: Number.POSITIVE_INFINITY,
          improved: Number.NaN,
          regressed: Number.POSITIVE_INFINITY,
          unchanged: Number.NaN,
          excluded: Number.NEGATIVE_INFINITY,
          verdict: "no_clear_difference",
        },
      ],
    } as unknown as Comparison;
    const cmpText = report.compareLines(badCmp).join("\n");
    expect(cmpText).not.toMatch(/NaN|Infinity/);
    expect(cmpText).toContain("unknown to unknown (unknown)");
    expect(() => report.compareLines({ base: null, candidate: null, scorers: "bad" } as unknown as Comparison)).not.toThrow();
    expect(() => report.compareLines(null as unknown as Comparison)).not.toThrow();

    const badVerdict = {
      status: "unknown",
      bar_version: Number.NaN,
      experiment_id: "e",
      thresholds: [
        null,
        { metric: "quality", status: "unknown", observed: 1e308, bound: Number.NaN, value: Number.POSITIVE_INFINITY, cases: Number.NaN },
      ],
      requirements: [null, { code: "r1", status: "unknown" }],
      adopt_waits_for: [null, { name: "j1", stage: "triage" }],
      slices: [null, { dimension: "d", value: nullProto, status: "unknown", cases: Number.NaN }],
    };
    const taskText = report.taskLines({ id: "t", name: 123 as unknown as string }, badVerdict as never).join("\n");
    expect(taskText).not.toMatch(/NaN|Infinity/);
    expect(() => report.taskLines(null as never, { thresholds: "bad", requirements: "bad", slices: "bad" } as never)).not.toThrow();

    const badSliceCmp = {
      scorers: "bad",
      slice_compare: {
        dimensions: ["language"],
        missing_dimensions: "bad",
        discordance: 1e308,
        tested: Number.NaN,
        comparisons: Number.POSITIVE_INFINITY,
        slices: [null, { dimension: "language", value: "en", rows: Number.NaN, result: "improvement", scorers: "bad" }],
      },
    } as unknown as Comparison;
    const sliceText = report.sliceLines(badSliceCmp, ["language"]).join("\n");
    expect(sliceText).not.toMatch(/NaN|Infinity/);
    expect(sliceText).toContain("an unknown share");

    const md = report.prSummary({
      exit_code: report.OK,
      experiment: badExp,
      compare: badCmp,
      task: { id: "t", name: 123 as unknown as string },
      task_verdict: badVerdict as never,
      slice_rule: "bad" as never,
      reason: { not: "string" } as never,
    });
    expect(md).not.toMatch(/NaN|Infinity/);
    expect(md).not.toContain("Caller-declared commit:");

    const xml = report.junitXml({
      exit_code: report.UNJUDGED,
      task: { id: null as unknown as string, name: 123 as unknown as string },
      experiment: { id: "exp-id", name: "exp-name" } as Experiment,
      task_verdict: badVerdict as never,
      reason: { not: "string" } as never,
    });
    expect(xml).not.toMatch(/NaN|Infinity/);
    expect(xml).toContain('name="exp-name"');
  });

  it("fails closed in outcome helpers on malformed experiment or comparison entries", () => {
    const baseExp = () => experiment(RESULT, "cand");
    const baseCmp = () => comparison("no_clear_difference");
    const opts = { compareWanted: true, failOn: "regression" as const };

    expect(report.outcome(null as unknown as Experiment, null, null, { compareWanted: false, failOn: null }).code).toBe(report.UNJUDGED);
    expect(report.outcome({ ...baseExp(), scorers: null } as unknown as Experiment, baseCmp(), null, opts).code).toBe(report.UNJUDGED);
    expect(report.outcome({ ...baseExp(), scorers: [null] } as unknown as Experiment, baseCmp(), null, opts).code).toBe(report.UNJUDGED);
    expect(report.outcome({ ...baseExp(), summary: { ...baseExp().summary, scorers: "bad" } } as unknown as Experiment, baseCmp(), null, opts).code).toBe(report.UNJUDGED);
    expect(report.outcome({ ...baseExp(), summary: { ...baseExp().summary, scorers: [null] } } as unknown as Experiment, baseCmp(), null, opts).code).toBe(report.UNJUDGED);
    expect(report.outcome(baseExp(), "bad" as unknown as Comparison, null, opts).code).toBe(report.UNJUDGED);
    expect(report.outcome(baseExp(), { ...baseCmp(), scorers: null } as unknown as Comparison, null, opts).code).toBe(report.UNJUDGED);
    expect(report.outcome(baseExp(), { ...baseCmp(), scorers: [null] } as unknown as Comparison, null, opts).code).toBe(report.UNJUDGED);
    expect(report.outcome(baseExp(), { ...baseCmp(), base: null } as unknown as Comparison, null, opts).code).toBe(report.UNJUDGED);
    expect(report.outcome(baseExp(), { ...baseCmp(), base: { ...baseCmp().base, summary: { ...baseCmp().base.summary, scorers: [null] } } } as unknown as Comparison, null, opts).code).toBe(report.UNJUDGED);
    for (const badMean of ["0.5", Number.NaN, Number.POSITIVE_INFINITY]) {
      const cmp = baseCmp();
      (cmp.scorers[0] as Record<string, unknown>).base_mean = badMean;
      expect(report.outcome(baseExp(), cmp, null, opts).code).toBe(report.UNJUDGED);
    }

    const regCmp = comparison("regression");
    (regCmp as Record<string, unknown>).driven_by = "not-an-array";
    expect(report.outcome(baseExp(), regCmp, null, opts)).toEqual({
      code: report.REGRESSION,
      reason: "Regression on a scorer.",
    });

    const sliceCmp: Comparison = { ...comparison("improvement"), slice_compare: sliced("regression") };
    (sliceCmp as Record<string, unknown>).scorers = "bad";
    expect(report.sliceOutcome(sliceCmp, ["language"]).code).toBe(report.REGRESSION);
    expect(report.taskOutcome(null as unknown as Experiment, null).code).toBe(report.UNJUDGED);
    expect(report.developmentOutcome(null as unknown as Experiment, null).code).toBe(report.UNJUDGED);

    // Non-finite must_pass counters and non-stringifiable fields in taskLines, sliceLines, and outcome.
    const np = Object.create(null);
    const rendered = report.taskLines({ id: "t1", name: "Task" }, {
      status: np,
      bar_version: 1,
      slice_metadata_status: np,
      worst_slice: { dimension: np, value: np, status: np },
      adopt_waits_for: [{ name: np, reason: np }],
      thresholds: [{
        metric: "must_pass",
        category: np,
        scorer: np,
        failures: 0,
        cases: 5,
        bound: 0.1,
        unresolved: Number.POSITIVE_INFINITY,
        uncategorized_cases: "NaN",
        undeclared_category_cases: np,
        must_pass_status: np,
        paired_quality_status: np,
        status: np,
      }],
    } as any).join("\n");
    expect(rendered).not.toMatch(/NaN|Infinity/);
    expect(report.sliceLines(null, [np] as any)[0]).toContain("Slice rule:");

    for (const hidden of [false, true]) {
      const badExp = {
        ...baseExp(),
        status: np,
        stop_reason: np,
        ...(hidden ? { pass_rate_hidden: true } : {}),
      } as unknown as Experiment;
      const res = report.outcome(badExp, null, null, { compareWanted: false, failOn: null });
      expect(res.code).toBe(report.UNJUDGED);
      expect(res.reason).toContain("The experiment ended as");
    }
  });
});
