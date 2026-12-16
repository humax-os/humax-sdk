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
});
