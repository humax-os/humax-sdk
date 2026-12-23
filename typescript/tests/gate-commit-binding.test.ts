/** Commit-bound verification for humax-js gate --experiment --commit. */
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, describe, expect, it } from "vitest";

import { GATE_HELP, main } from "../src/cli.js";
import { HumaxError, setConfig, VERSION } from "../src/index.js";
import * as report from "../src/report.js";
import type { Experiment, TaskVerdict } from "../src/types.js";
import { AGENT, DS, experiment, FakeAQ, fakeClient, RESULT, SC1, Sink } from "./fake.js";

afterEach(() => setConfig(null));

const TASK = "d0000000-0000-0000-0000-000000000099";
const SHA_A = "a".repeat(40);
const SHA_A_UPPER = "A".repeat(40);
const SHA_B = "b".repeat(40);
const SHA_64 = "c".repeat(64);
const SHA_64_UPPER = "C".repeat(64);

function setupCommitAQ(): FakeAQ {
  const aq = new FakeAQ();
  aq.tasks = [{
    id: TASK,
    name: "Release quality",
    agent_id: AGENT,
    dataset_id: DS,
    bar: { version: 3, thresholds: [{ metric: "quality", scorer_id: SC1, value: 0.8 }] },
  }];
  aq.result.target = { kind: "agentcore", agent_id: AGENT, commit_sha: SHA_A };
  aq.taskVerdict = {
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
  return aq;
}

async function runCli(aq: FakeAQ, args: string[]): Promise<[number, string, string]> {
  const out = new Sink();
  const err = new Sink();
  const code = await main(args, { out, err, client: fakeClient(aq), handleSignals: false });
  return [code, out.text, err.text];
}

describe("Client.taskVerdict commitSha support", () => {
  it("omits commit_sha when commitSha is not provided, undefined, or null", async () => {
    const aq = setupCommitAQ();
    const client = fakeClient(aq);

    await client.taskVerdict(RESULT, TASK);
    await client.taskVerdict(RESULT, TASK, {});
    await client.taskVerdict(RESULT, TASK, { commitSha: undefined });
    await client.taskVerdict(RESULT, TASK, { commitSha: null });

    expect(aq.verdictQueries).toEqual([
      [["task_id", TASK]],
      [["task_id", TASK]],
      [["task_id", TASK]],
      [["task_id", TASK]],
    ]);
  });

  it.each([SHA_A, SHA_A_UPPER, SHA_64, SHA_64_UPPER])(
    "forwards commit_sha query param when valid commitSha %s is provided",
    async (sha) => {
      const aq = setupCommitAQ();
      const client = fakeClient(aq);

      await client.taskVerdict(RESULT, TASK, { commitSha: sha });

      expect(aq.verdictQueries).toEqual([
        [["task_id", TASK], ["commit_sha", sha]],
      ]);
    },
  );

  it.each([
    "short",
    "",
    " ".repeat(40),
    "g".repeat(40),
    "a".repeat(39),
    "a".repeat(41),
    "a".repeat(63),
    "a".repeat(65),
    ` ${SHA_A}`,
    `${SHA_A} `,
    123 as unknown as string,
  ])("rejects malformed commitSha %j before making any HTTP call", async (bad) => {
    const aq = setupCommitAQ();
    const client = fakeClient(aq);

    await expect(client.taskVerdict(RESULT, TASK, { commitSha: bad })).rejects.toThrow(HumaxError);
    await expect(client.taskVerdict(RESULT, TASK, { commitSha: bad })).rejects.toThrow(/40 or 64/);
    expect(aq.calls).toHaveLength(0);
  });

  it("rejects non-object options passed to taskVerdict before calling API", async () => {
    const aq = setupCommitAQ();
    const client = fakeClient(aq);

    for (const bad of ["short", 123, ["a"]] as unknown[]) {
      await expect(
        client.taskVerdict(RESULT, TASK, bad as Parameters<typeof client.taskVerdict>[2]),
      ).rejects.toThrow(HumaxError);
    }
    expect(aq.calls).toHaveLength(0);
  });
});

describe("humax-js gate --experiment --commit", () => {
  it("keeps behavior unchanged when --commit is omitted, even without stored commit_sha", async () => {
    const aq = setupCommitAQ();
    delete (aq.result.target as Record<string, unknown>).commit_sha;

    const [code, out] = await runCli(aq, ["gate", "--experiment", RESULT, "--poll", "0"]);
    expect(code).toBe(report.OK);
    expect(out).toContain("Result: pass.");
    expect(aq.verdictQueries).toEqual([[["task_id", TASK]]]);
  });

  it.each([
    [SHA_A, SHA_A_UPPER],
    [SHA_A_UPPER, SHA_A],
    [SHA_64, SHA_64_UPPER],
  ])("passes case-insensitively and forwards commit_sha query when stored=%s passed=%s", async (stored, passed) => {
    const aq = setupCommitAQ();
    (aq.result.target as Record<string, unknown>).commit_sha = stored;

    const [code, out] = await runCli(aq, [
      "gate", "--experiment", RESULT, "--commit", passed, "--poll", "0",
    ]);
    expect(code).toBe(report.OK);
    expect(out).toContain("Result: pass.");
    expect(aq.verdictQueries).toEqual([[["task_id", TASK], ["commit_sha", passed]]]);
  });

  it("exits 1 when stored commit matches and server verdict is below bar", async () => {
    const aq = setupCommitAQ();
    aq.taskVerdict!.status = "below";
    aq.taskVerdict!.adoptable = false;
    aq.taskVerdict!.thresholds[0].status = "below";

    const [code, out] = await runCli(aq, [
      "gate", "--experiment", RESULT, "--commit", SHA_A_UPPER, "--poll", "0",
    ]);
    expect(code).toBe(report.REGRESSION);
    expect(out).toContain("Result: fail.");
    expect(aq.verdictQueries).toEqual([[["task_id", TASK], ["commit_sha", SHA_A_UPPER]]]);
  });

  it.each(["meets", "below"] as const)(
    "exits 3 with clear mismatch reason when stored commit differs (underlying status=%s)",
    async (underlyingStatus) => {
      const aq = setupCommitAQ();
      aq.taskVerdict!.status = underlyingStatus;
      if (underlyingStatus === "below") {
        aq.taskVerdict!.adoptable = false;
        aq.taskVerdict!.thresholds[0].status = "below";
      }
      const dir = mkdtempSync(join(tmpdir(), "aq-commit-mismatch-"));
      try {
        const md = join(dir, "report.md");
        const junit = join(dir, "gate.xml");
        const [code, out] = await runCli(aq, [
          "gate", "--experiment", RESULT, "--commit", SHA_B,
          "--poll", "0", "--json", "--report-file", md, "--junit", junit,
        ]);
        expect(code).toBe(report.UNJUDGED);
        const payload = JSON.parse(out);
        expect(payload.exit_code).toBe(report.UNJUDGED);
        expect(payload.reason).toContain(SHA_A);
        expect(payload.reason).toContain(SHA_B);
        expect(payload.reason).toContain("does not match");
        expect(aq.calls.some(([m, p]) => m === "GET" && p.endsWith("/verdict"))).toBe(false);
        expect(readFileSync(md, "utf8")).toContain("Result: not judged.");
        expect(readFileSync(md, "utf8")).toContain("does not match");
        const xml = readFileSync(junit, "utf8");
        expect(xml).toContain('errors="1"');
        expect(xml).toContain('failures="0"');

        // Also check plain text output
        const aqText = setupCommitAQ();
        const [textCode, textOut] = await runCli(aqText, [
          "gate", "--experiment", RESULT, "--commit", SHA_B, "--poll", "0",
        ]);
        expect(textCode).toBe(report.UNJUDGED);
        expect(textOut).toContain("Result: not judged.");
        expect(textOut).toContain(SHA_A);
        expect(textOut).toContain(SHA_B);
        expect(textOut).toContain("does not match");
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    },
  );

  it.each([undefined, null, "", "   "] as const)(
    "exits 3 with distinct unbound reason when stored commit_sha is %j (even if verdict status is below)",
    async (storedSha) => {
      const aq = setupCommitAQ();
      aq.taskVerdict!.status = "below";
      aq.taskVerdict!.adoptable = false;
      aq.taskVerdict!.thresholds[0].status = "below";
      if (storedSha === undefined) {
        delete (aq.result.target as Record<string, unknown>).commit_sha;
      } else {
        (aq.result.target as Record<string, unknown>).commit_sha = storedSha;
      }
      const dir = mkdtempSync(join(tmpdir(), "aq-commit-unbound-"));
      try {
        const md = join(dir, "unbound.md");
        const junit = join(dir, "unbound.xml");
        const [code, out] = await runCli(aq, [
          "gate", "--experiment", RESULT, "--commit", SHA_A,
          "--poll", "0", "--json", "--report-file", md, "--junit", junit,
        ]);
        expect(code).toBe(report.UNJUDGED);
        const payload = JSON.parse(out);
        expect(payload.exit_code).toBe(report.UNJUDGED);
        expect(payload.reason).toContain("no recorded commit SHA");
        expect(payload.reason).toContain(SHA_A);
        expect(payload.reason).not.toContain("does not match");
        expect(aq.calls.some(([m, p]) => m === "GET" && p.endsWith("/verdict"))).toBe(false);
        expect(readFileSync(md, "utf8")).toContain("Result: not judged.");
        expect(readFileSync(md, "utf8")).toContain("no recorded commit SHA");
        const xml = readFileSync(junit, "utf8");
        expect(xml).toContain('errors="1"');
        expect(xml).toContain('failures="0"');
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    },
  );

  it("exits 3 when target itself is absent on the experiment", async () => {
    const aq = setupCommitAQ();
    delete aq.result.target;

    const [code, out] = await runCli(aq, [
      "gate", "--experiment", RESULT, "--commit", SHA_A, "--poll", "0",
    ]);
    expect(code).toBe(report.UNJUDGED);
    expect(out).toContain("Result: not judged.");
    expect(out).toContain("no recorded commit SHA");
    expect(aq.calls.some(([m, p]) => m === "GET" && p.endsWith("/verdict"))).toBe(false);
  });

  it("re-checks settled experiment commit_sha after waiting", async () => {
    const aq = setupCommitAQ();
    const client = fakeClient(aq);
    let gets = 0;
    const origExperiment = client.experiment.bind(client);
    client.experiment = async (id, opts) => {
      gets += 1;
      const exp = await origExperiment(id, opts);
      if (gets === 1) {
        return { ...exp, status: "running", target: { kind: "agentcore", agent_id: AGENT, commit_sha: SHA_A } };
      }
      return { ...exp, status: "completed", target: { kind: "agentcore", agent_id: AGENT, commit_sha: SHA_B } };
    };

    const out = new Sink();
    const err = new Sink();
    const code = await main(
      ["gate", "--experiment", RESULT, "--commit", SHA_A, "--poll", "0", "--json"],
      { out, err, client, handleSignals: false },
    );
    expect(code).toBe(report.UNJUDGED);
    const payload = JSON.parse(out.text);
    expect(payload.exit_code).toBe(report.UNJUDGED);
    expect(payload.reason).toContain(SHA_B);
    expect(payload.reason).toContain("does not match");
    expect(aq.calls.some(([m, p]) => m === "GET" && p.endsWith("/verdict"))).toBe(false);
  });

  it.each(["not-a-sha", "abc123", "", "g".repeat(40), "a".repeat(39), "a".repeat(65)])(
    "rejects invalid --commit %j with exit 2 before calling API",
    async (bad) => {
      const aq = setupCommitAQ();
      const [code, , err] = await runCli(aq, ["gate", "--experiment", RESULT, "--commit", bad]);
      expect(code).toBe(report.USAGE);
      expect(err).toContain("40 or 64");
      expect(aq.calls).toHaveLength(0);
    },
  );

  it("exits 3 on server commit_mismatch or commit_unbound acceptance_reason even when status is below", async () => {
    for (const [reason, expectedText] of [
      ["commit_mismatch", "does not match"],
      ["commit_unbound", "no recorded commit SHA"],
    ] as const) {
      const aq = setupCommitAQ();
      aq.taskVerdict = {
        ...aq.taskVerdict!,
        status: "below",
        adoptable: false,
        acceptance_reason: reason,
        commit_sha: reason === "commit_mismatch" ? SHA_B : null,
        requested_commit_sha: SHA_A,
      };
      const [code, out] = await runCli(aq, [
        "gate", "--experiment", RESULT, "--commit", SHA_A, "--poll", "0", "--json",
      ]);
      expect(code).toBe(report.UNJUDGED);
      const payload = JSON.parse(out);
      expect(payload.exit_code).toBe(report.UNJUDGED);
      expect(payload.reason).toContain(expectedText);
    }
  });

  it("does not forward commit_sha query to /verdict when starting a new run with gate --agent --commit", async () => {
    const aq = setupCommitAQ();
    const [code] = await runCli(aq, [
      "gate", "--agent", "my-agent", "--budget", "1.00", "--commit", SHA_A, "--poll", "0",
    ]);
    expect(code).toBe(report.OK);
    expect(aq.sent("POST", "/v1/experiments").target.commit_sha).toBe(SHA_A);
    expect(aq.verdictQueries).toEqual([[["task_id", TASK]]]);
  });

  it("preserves hidden pass-rate scrubbing when commit verification fails", async () => {
    const aq = setupCommitAQ();
    Object.assign(aq.result, { pass_rate_hidden: true });

    const [code, out] = await runCli(aq, [
      "gate", "--experiment", RESULT, "--commit", SHA_B, "--poll", "0", "--json",
    ]);
    expect(code).toBe(report.UNJUDGED);
    const payload = JSON.parse(out);
    expect(payload.pass_rate_hidden).toBe(true);
    expect(payload.experiment.summary.scorers[0].pass_rate).toBeNull();
    expect(payload.experiment.summary.scorers[0].mean).toBeNull();
    expect(payload.reason).toContain("does not match");
    expect(aq.calls.some(([m, p]) => m === "GET" && p.endsWith("/verdict"))).toBe(false);
  });

  it("documents --commit verification behavior in GATE_HELP and bumps VERSION to 0.1.4", () => {
    expect(GATE_HELP).toContain("--commit");
    expect(GATE_HELP).toContain("exits 3");
    expect(VERSION).toBe("0.1.4");
  });
});

describe("report.taskOutcome server commit reasons", () => {
  it.each([
    ["commit_mismatch", "unknown", "does not match"],
    ["commit_mismatch", "below", "does not match"],
    ["commit_mismatch", "meets", "does not match"],
    ["commit_unbound", "unknown", "no recorded commit SHA"],
    ["commit_unbound", "below", "no recorded commit SHA"],
    ["commit_unbound", "meets", "no recorded commit SHA"],
  ] as const)(
    "treats acceptance_reason=%s with status=%s as UNJUDGED",
    (reason, status, expectedText) => {
      const exp: Experiment = experiment("exp-1", "test");
      const verdict: TaskVerdict = {
        experiment_id: "exp-1",
        bar_version: 1,
        status,
        adoptable: false,
        acceptance_reason: reason,
        commit_sha: reason === "commit_mismatch" ? SHA_A : null,
        requested_commit_sha: SHA_B,
        thresholds: [],
        requirements: [],
      };
      const outcome = report.taskOutcome(exp, verdict);
      expect(outcome.code).toBe(report.UNJUDGED);
      expect(outcome.reason).toContain(expectedText);
      expect(outcome.reason).toContain(SHA_B);
      if (reason === "commit_mismatch") {
        expect(outcome.reason).toContain(SHA_A);
      }
    },
  );

  it("falls back cleanly when server commit_sha or requested_commit_sha are omitted or blank", () => {
    const exp: Experiment = experiment("exp-1", "test");
    const mismatchFallback = report.taskOutcome(exp, {
      experiment_id: "exp-1",
      bar_version: 1,
      status: "below",
      acceptance_reason: "commit_mismatch",
      commit_sha: "   ",
      requested_commit_sha: null,
      thresholds: [],
    });
    expect(mismatchFallback).toEqual({
      code: report.UNJUDGED,
      reason: "The experiment's recorded commit SHA does not match the requested --commit.",
    });

    const unboundFallback = report.taskOutcome(exp, {
      experiment_id: "exp-1",
      bar_version: 1,
      status: "below",
      acceptance_reason: "commit_unbound",
      requested_commit_sha: "",
      thresholds: [],
    });
    expect(unboundFallback).toEqual({
      code: report.UNJUDGED,
      reason: "The experiment has no recorded commit SHA, so it cannot be verified against --commit.",
    });
  });
});
