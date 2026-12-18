import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, describe, expect, it } from "vitest";

import { main, parseGateArgs, runGate } from "../src/cli.js";
import { setConfig } from "../src/index.js";
import { AGENT, DS, FakeAQ, fakeClient, RESULT, SC1, Sink } from "./fake.js";

afterEach(() => setConfig(null));

const TASK = "d0000000-0000-0000-0000-000000000099";

function setupGated(kind = "agentcore_runtime"): FakeAQ {
  const aq = new FakeAQ();
  aq.agents[0].kind = kind;
  if (kind === "http") aq.agents[0].http_pr_checks_enabled = true;
  aq.tasks = [{
    id: TASK, name: "Release quality", agent_id: AGENT, dataset_id: DS,
    bar: { version: 3, thresholds: [{ metric: "quality", scorer_id: SC1, value: 0.8 }] },
  }];
  aq.taskVerdict = {
    status: "meets", bar_version: 3, experiment_id: RESULT, adoptable: true, adopt_waits_for: [],
    thresholds: [{ metric: "quality", scorer_id: SC1, scorer: "States the value", value: 0.8,
                   status: "meets", observed: 0.95, bound: 0.86, cases: 30 }],
    requirements: [{ code: "held_out_present", status: "meets" }],
  };
  return aq;
}

async function runCli(aq: FakeAQ, args: string[]): Promise<[number, string, string]> {
  const out = new Sink();
  const err = new Sink();
  const code = await main(args, { out, err, client: fakeClient(aq), handleSignals: false });
  return [code, out.text, err.text];
}

describe("multi-cloud CLI parity & gate command", () => {
  it.each([
    ["agentcore_runtime", "agentcore", undefined],
    ["azure_foundry_agent", "azure_foundry_agent", "judges"],
    ["gcp_agent_engine", "gcp_agent_engine", "judges"],
    ["http", "http", "judges"],
  ])("gates %s against signed Task Bar and writes JUnit XML", async (agentKind, targetKind, scope) => {
    const aq = setupGated(agentKind);
    const dir = mkdtempSync(join(tmpdir(), "aq-gate-"));
    const junit = join(dir, "gate.xml");
    const [code, out, err] = await runCli(aq, [
      "gate", "--agent", "my-agent", "--budget", "2.00", "--max-requests", "15",
      "--poll", "0", "--junit", junit, "--json",
    ]);
    expect([code, err]).toEqual([0, expect.any(String)]);
    const data = JSON.parse(out);
    expect(data.exit_code).toBe(0);
    expect(data.task.id).toBe(TASK);
    const body = aq.sent("POST", "/v1/experiments");
    expect(body.target.kind).toBe(targetKind);
    expect(body.scorer_ids).toEqual([SC1]);
    if (scope) {
      expect(body.target.budget_scope).toBe(scope);
      expect(body.target.request_limit).toBe(15);
      expect(body.concurrency).toBe(1);
    }
    const xml = readFileSync(junit, "utf8");
    expect(xml).toContain('<?xml version="1.0" encoding="UTF-8"?>');
    expect(xml).toContain('tests="2" failures="0" errors="0"');
    expect(xml).toContain("quality · States the value");
  });

  it("supports --http-pr-check and Foundry/GCP in eval run", async () => {
    const httpAq = setupGated("http");
    let [code, out] = await runCli(httpAq, [
      "eval", "run", "--dataset", "weather", "--target", "my-agent", "--scorer", "States the value",
      "--budget", "1.00", "--http-pr-check", "--request-limit", "8", "--poll", "0", "--json",
    ]);
    expect(code).toBe(0);
    let sent = httpAq.sent("POST", "/v1/experiments");
    expect(sent.target.budget_scope).toBe("http_judges");
    expect(sent.target.request_limit).toBe(8);
    expect(sent.row_scope).toBe("development");
    expect(sent.concurrency).toBe(1);
    expect(JSON.parse(out).cost_note).toContain("HTTP agent");

    for (const kind of ["azure_foundry_agent", "gcp_agent_engine"]) {
      const cloudAq = setupGated(kind);
      [code] = await runCli(cloudAq, [
        "eval", "run", "--dataset", "weather", "--target", "my-agent", "--scorer", "States the value",
        "--budget", "1.50", "--max-requests", "12", "--poll", "0", "--json",
      ]);
      expect(code).toBe(0);
      sent = cloudAq.sent("POST", "/v1/experiments");
      expect(sent.target.kind).toBe(kind);
      expect(sent.target.budget_scope).toBe("judges");
      expect(sent.target.request_limit).toBe(12);
      expect(sent.concurrency).toBe(1);
    }
  });

  it("exits 1 on below-bar verdict and writes JUnit failure", async () => {
    const aq = setupGated("gcp_agent_engine");
    aq.taskVerdict!.status = "below";
    aq.taskVerdict!.adoptable = false;
    aq.taskVerdict!.thresholds[0].status = "below";
    const dir = mkdtempSync(join(tmpdir(), "aq-gate-"));
    const junit = join(dir, "fail.xml");
    const [code, out] = await runCli(aq, [
      "gate", "--agent", "my-agent", "--task", TASK, "--budget", "1.00", "--poll", "0", "--junit", junit,
    ]);
    expect(code).toBe(1);
    expect(out).toContain("Result: fail.");
    const xml = readFileSync(junit, "utf8");
    expect(xml).toContain('failures="1"');
    expect(xml).toContain('type="below_bar"');
  });

  it("exits 3 on judge validation hold and emits JUnit error", async () => {
    const aq = setupGated("azure_foundry_agent");
    aq.taskVerdict!.status = "unknown";
    aq.taskVerdict!.adoptable = false;
    aq.taskVerdict!.acceptance_reason = "judge_not_validated";
    aq.taskVerdict!.adopt_waits_for = [{ scorer_id: SC1, name: "States the value", stage: "triage" }];
    const dir = mkdtempSync(join(tmpdir(), "aq-gate-"));
    const junit = join(dir, "hold.xml");
    const [code, out] = await runCli(aq, [
      "gate", "--agent", "my-agent", "--task", TASK, "--budget", "1.00", "--poll", "0", "--junit", junit,
    ]);
    expect(code).toBe(3);
    expect(out).toContain("Judge validation");
    expect(out).toContain("triage");
    const xml = readFileSync(junit, "utf8");
    expect(xml).toContain('type="judge_validation_hold"');
    expect(xml).toContain('message="triage"');
  });

  it("exits 1 on below-bar verdict even when a judge is unvalidated", async () => {
    const aq = setupGated("azure_foundry_agent");
    aq.taskVerdict!.status = "below";
    aq.taskVerdict!.adoptable = false;
    aq.taskVerdict!.acceptance_reason = "judge_not_validated";
    aq.taskVerdict!.adopt_waits_for = [{ scorer_id: SC1, name: "States the value", stage: "triage" }];
    aq.taskVerdict!.thresholds[0].status = "below";
    const dir = mkdtempSync(join(tmpdir(), "aq-gate-"));
    const junit = join(dir, "below-hold.xml");
    const [code, out] = await runCli(aq, [
      "gate", "--agent", "my-agent", "--task", TASK, "--budget", "1.00", "--poll", "0", "--junit", junit,
    ]);
    expect(code).toBe(1);
    expect(out).toContain("Result: fail.");
    const xml = readFileSync(junit, "utf8");
    expect(xml).toContain('failures="1"');
    expect(xml).toContain('type="below_bar"');
  });

  it("inspects an existing experiment with --experiment without starting a new run", async () => {
    const aq = setupGated("agentcore_runtime");
    const [code, out] = await runCli(aq, ["gate", "--experiment", RESULT, "--poll", "0"]);
    expect(code).toBe(0);
    expect(out).toContain("Result: pass.");
    expect(aq.calls.some(([m]) => m === "POST")).toBe(false);
  });

  it("explains held_out_required for API-key runs and defaults row_scope to development", async () => {
    const aq = setupGated("agentcore_runtime");
    aq.taskVerdict!.status = "unknown";
    aq.taskVerdict!.adoptable = false;
    aq.taskVerdict!.acceptance_reason = "held_out_required";
    const [code, out] = await runCli(aq, ["gate", "--agent", "my-agent", "--task", TASK, "--budget", "1.00", "--poll", "0"]);
    expect(code).toBe(3);
    expect(aq.sent("POST", "/v1/experiments").row_scope).toBe("development");
    expect(out).toContain("Result: not judged. This run did not use Final check (held-out) rows.");
    expect(out).toContain("gate --experiment");
  });

  it("does not cancel an external experiment on timeout or abort when using gate --experiment", async () => {
    const aq = setupGated("agentcore_runtime");
    aq.statuses = ["running"];
    const [code, out] = await runCli(aq, ["gate", "--experiment", RESULT, "--timeout", "0", "--poll", "0"]);
    expect(code).toBe(3);
    expect(out).not.toContain("cancelled");
    expect(aq.calls.some(([m]) => m === "POST")).toBe(false);

    const stop = new AbortController();
    stop.abort();
    const outSink = new Sink();
    const errSink = new Sink();
    const args = parseGateArgs(["--experiment", RESULT, "--poll", "0"]);
    if (args === "help") throw new Error("unexpected help");
    const abortCode = await runGate(args, { out: outSink, err: errSink }, fakeClient(aq), {}, stop.signal);
    expect(abortCode).toBe(3);
    expect(outSink.text).toContain("Stopped waiting for the experiment.");
    expect(outSink.text).not.toContain("cancelled");
    expect(aq.calls.some(([m]) => m === "POST")).toBe(false);
  });

  it("enforces D-035 hidden pass-rate guards in eval run and gate", async () => {
    const dir = mkdtempSync(join(tmpdir(), "aq-d035-"));
    const reportFile = join(dir, "report.md");
    const junitFile = join(dir, "gate.xml");

    // eval run without gate flags (even with --compare-to) exits 0, skips /v1/compare, scrubs pass_rate/mean
    const aqNoGate = setupGated("agentcore_runtime");
    Object.assign(aqNoGate.result, { purpose: "judge_labels", pass_rate_hidden: true });
    const [okCode, okOut] = await runCli(aqNoGate, [
      "eval", "run", "--dataset", "weather", "--target", "my-agent", "--compare-to", "current",
      "--budget", "1", "--poll", "0", "--json", "--report-file", reportFile,
    ]);
    expect(okCode).toBe(0);
    const okData = JSON.parse(okOut);
    expect(okData.pass_rate_hidden).toBe(true);
    expect(okData.compare).toBeNull();
    expect(okData.verdict).toBeNull();
    expect(okData.link).toBeNull();
    expect(okData.experiment.summary.scorers[0].pass_rate).toBeNull();
    expect(okData.experiment.summary.scorers[0].mean).toBeNull();
    expect(aqNoGate.calls.some(([, p]) => p === "/v1/compare")).toBe(false);
    expect(readFileSync(reportFile, "utf8")).not.toContain("67%");

    // eval run with gate flags exits 3 and skips compare/verdict/developmentCheck
    for (const extra of [
      ["--compare-to", "current", "--fail-on", "regression"],
      ["--scorer", "States the value", "--task", TASK],
      ["--scorer", "States the value", "--development-must-pass"],
    ]) {
      const aq = setupGated("agentcore_runtime");
      Object.assign(aq.result, { purpose: "judge_labels" });
      const [code, out] = await runCli(aq, [
        "eval", "run", "--dataset", "weather", "--target", "my-agent", "--budget", "1", "--poll", "0", "--json", ...extra,
      ]);
      expect(code).toBe(3);
      const data = JSON.parse(out);
      expect(data.exit_code).toBe(3);
      expect(data.pass_rate_hidden).toBe(true);
      expect(data.experiment.summary.scorers[0].pass_rate).toBeNull();
      expect(aq.calls.some(([, p]) => p === "/v1/compare" || p.endsWith("/verdict"))).toBe(false);
      expect(aq.experimentQueries.some(([, q]) => q.some(([k]) => k === "development_must_pass"))).toBe(false);
    }

    // gate --experiment exits 3, skips /verdict, scrubs JSON/report/junit
    const aqGate = setupGated("agentcore_runtime");
    Object.assign(aqGate.result, { pass_rate_hidden: true });
    const [gateCode, gateOut] = await runCli(aqGate, [
      "gate", "--experiment", RESULT, "--poll", "0", "--json", "--report-file", reportFile, "--junit", junitFile,
    ]);
    expect(gateCode).toBe(3);
    const gateData = JSON.parse(gateOut);
    expect(gateData.pass_rate_hidden).toBe(true);
    expect(gateData.task_verdict).toBeNull();
    expect(gateData.link).toBeNull();
    expect(gateData.experiment.summary.scorers[0].pass_rate).toBeNull();
    expect(aqGate.calls.some(([, p]) => p.endsWith("/verdict"))).toBe(false);
    expect(readFileSync(reportFile, "utf8")).not.toContain("67%");
    expect(readFileSync(junitFile, "utf8")).toContain('errors="1"');
    expect(readFileSync(junitFile, "utf8")).not.toContain("0.95");
  });

  it("rejects invalid --experiment values with exit 2 before calling the API", async () => {
    const aq = setupGated("agentcore_runtime");
    for (const bad of ["", "   ", ".", "..", "../other", "a/b", "a\\b", "exp?x=1", "exp#frag", "exp%2F1", "exp\n1", "exp\x00"]) {
      const [code, , err] = await runCli(aq, ["gate", "--experiment", bad]);
      expect(code).toBe(2);
      expect(err).toContain("--experiment");
    }
    expect(aq.calls).toHaveLength(0);

    const parsed = parseGateArgs(["--experiment", "exp-1"]);
    expect(parsed !== "help" && parsed.experiment).toBe("exp-1");
  });

  it.each(["agentcore_runtime", "bedrock_agent", "azure_foundry_agent", "gcp_agent_engine"])(
    "rejects --http-pr-check on non-HTTP agent kind %s with exit 2 before starting a run",
    async (kind) => {
      const aq = setupGated(kind);
      const [code, , err] = await runCli(aq, [
        "gate", "--agent", "my-agent", "--budget", "1.00", "--http-pr-check", "--poll", "0",
      ]);
      expect(code).toBe(2);
      expect(err).toContain("HTTP PR checks are off for this connected agent");
      expect(aq.calls.some(([m]) => m === "POST")).toBe(false);
    },
  );

  it.each(["--repeats=0", "--repeats=-1", "--dataset-version=0", "--dataset-version=-1"])(
    "rejects invalid gate integer flag %s with exit 2 before calling API",
    async (flag) => {
      const aq = setupGated("agentcore_runtime");
      const [code, , err] = await runCli(aq, [
        "gate", "--agent", "my-agent", "--budget", "1.00", flag, "--poll", "0",
      ]);
      expect(code).toBe(2);
      expect(err).toContain(flag.split("=")[0]);
      expect(aq.calls).toHaveLength(0);
    },
  );

  it("handles malformed gate verdict entries and isolates report-file write failures", async () => {
    const dir = mkdtempSync(join(tmpdir(), "aq-gate-mal-"));
    const reportPath = join(dir, "report.md");
    const junitPath = join(dir, "gate.xml");
    const aq = setupGated("agentcore_runtime");
    aq.tasks[0].name = 123;
    aq.taskVerdict = {
      status: "meets",
      bar_version: 3,
      experiment_id: RESULT,
      thresholds: [null, { metric: "toString", status: "meets" }],
      requirements: [null],
      adopt_waits_for: [null],
      slices: [null],
    };
    const [code, out, err] = await runCli(aq, [
      "gate", "--experiment", RESULT, "--poll", "0", "--report-file", reportPath, "--junit", junitPath, "--json",
    ]);
    expect(code).toBe(3);
    expect(err).not.toContain("TypeError");
    expect(readFileSync(reportPath, "utf8")).not.toContain("native code");
    expect(readFileSync(junitPath, "utf8")).toContain("<testsuites");
    expect(JSON.parse(out).exit_code).toBe(3);

    const badReport = join(tmpdir(), "no-such-dir-aq-sdk-ts-gate-iso", "report.md");
    const junitIso = join(dir, "gate-iso.xml");
    const aqIso = setupGated("agentcore_runtime");
    const [isoCode, isoOut, isoErr] = await runCli(aqIso, [
      "gate", "--experiment", RESULT, "--poll", "0", "--report-file", badReport, "--junit", junitIso, "--json",
    ]);
    expect(isoCode).toBe(3);
    expect(isoErr).toContain("The report could not be written:");
    expect(readFileSync(junitIso, "utf8")).toContain("<testsuites");
    const isoPayload = JSON.parse(isoOut);
    expect(isoPayload.exit_code).toBe(3);
    expect(isoPayload.reason).toContain("could not be written");
  });
});
