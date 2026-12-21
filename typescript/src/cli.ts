/**
 * The `humax-js` command (`aq-js` is a deprecated alias). `humax-js eval run` starts an experiment in Humax OS the way the app does, waits and judges it.
 *
 *     humax-js eval run --dataset questions --target my-agent --compare-to current --fail-on regression --budget 2
 *
 * The target is a connected agent. Humax OS runs it with the prompt or model you
 * override, and scores it with the scorers saved in Humax OS. See `report.ts` for
 * the exit codes.
 */
import { closeSync, constants as fsConstants, fstatSync, openSync, readSync, statSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";

import { Client, COMMIT_SHA } from "./client.js";
import { build } from "./config.js";
import { AQError } from "./errors.js";
import { resolvePlan, type Output } from "./evals.js";
import { checkPrompt, MAX_PROMPT_CHARS } from "./fingerprints.js";
import * as report from "./report.js";
import { safeString } from "./tracing.js";
import type { AgentTask, Comparison, DevelopmentCheck, Experiment, TaskVerdict } from "./types.js";
import { VERSION } from "./version.js";

export const PROG = "humax-js";
const OUTPUT_ERROR_REASON = "One or more report outputs could not be written.";
const AGENT_TARGET_KINDS: Record<string, string> = {
  agentcore_runtime: "agentcore",
  bedrock_agent: "bedrock_agent",
  azure_foundry_agent: "azure_foundry_agent",
  gcp_agent_engine: "gcp_agent_engine",
  http: "http",
};
const JUDGE_BUDGET_KINDS = new Set(["azure_foundry_agent", "gcp_agent_engine"]);
const ROW_SCOPES = ["all", "development", "held_out"];
const BAD_EXPERIMENT_RE = /[/\\?#%\x00-\x1f\x7f]/;
const MAX_PROMPT_FILE_BYTES = MAX_PROMPT_CHARS * 4 + 1024;

export const RUN_HELP = `Usage: ${PROG} eval run --dataset NAME --target AGENT --budget USD [options]

Run a dataset against a connected agent and judge the result.
Needs HUMAX_API_KEY and HUMAX_ENDPOINT. The key needs the scopes datasets:read,
scorers:read, agents:read, experiments:read and experiments:write.

Options:
  --dataset NAME            Dataset name or ID. Needed.
  --target AGENT            Name of a connected agent. Needed.
  --budget USD              Most this run may spend, in USD (or judge-only budget for HTTP/Foundry/GCP). Needed.
  --http-pr-check           Opt-in HTTP check mode. Budget covers judges only. Requires owner-enabled HTTP agent.
  --request-limit N         Request limit for HTTP, Azure Foundry, and GCP Agent Engine runs (1 to 100). Default: 10.
  --max-requests N          Alias for --request-limit.
  --compare-to REF          Experiment ID, exact experiment name, or current.
  --task NAME               Task name or ID on the selected agent and dataset. Gate on its signed Task Bar.
  --development-must-pass   Fail on any frozen development must-pass failure. Unresolved cases exit 3. This is not release acceptance and cannot be combined with --task.
  --fail-on regression      Exit 1 when the comparison finds a regression.
  --fail-on-slice DIMENSION With --fail-on regression: also exit 1 when the comparison finds a regression in any slice of this slice dimension, such as language. Repeat for more. Slices too small to tell are listed, never a pass or a fail.
  --slice-min-difference D  With --fail-on-slice: the smallest slice difference worth catching, above 0 and at most 1. A slice that cannot show it is too small to tell. Default: any clear difference.
  --scorer NAME             Scorer name or ID. Repeat for more. Default: the scorers of the --compare-to experiment.
  --dataset-version N       Default: the version of the --compare-to experiment, else the latest.
  --row-scope SCOPE         all, development or held_out. Default: all (or development for HTTP checks).
  --repeats N               Default: the repeats of the --compare-to experiment, else 1.
  --concurrency N           Default: 4 (1 for judge-only runs).
  --name TEXT               Name of the new experiment.
  --system-prompt TEXT      Override the agent's system prompt for this run.
  --system-prompt-file PATH Read the system prompt override from a file.
  --model-id ID             Override the agent's model for this run.
  --agent-endpoint VALUE    AgentCore endpoint name or same-origin HTTP URL.
  --commit SHA              Full 40 or 64 character hex commit SHA declared by the caller.
  --report-file PATH        Write a Markdown evaluation summary for a pull request. Does not post it.
  --junit PATH              Write a JUnit XML report with per-threshold testcases.
  --allow-errors N          With --fail-on: rows with task errors that are still fine. Default: 0.
  --timeout SECONDS         Seconds to wait for the run. Default: 3600.
  --poll SECONDS            Seconds between status checks. Default: 3.
  --endpoint URL            Humax OS address. Default: HUMAX_ENDPOINT.
  --ui-url URL              Where people open the app, for the printed link. Default: HUMAX_UI_URL, then the address.
  --json                    Print one JSON result instead of text.
  -h, --help                Show this help.
`;

export const GATE_HELP = `Usage: ${PROG} gate --agent AGENT --budget USD [options]
       ${PROG} gate --experiment ID [options]

Check a candidate against a task's signed Task Bar.
Starting a run with an API key executes Practice rows only: it can block below-bar
changes (exit 1) but cannot pass the bar (exit 3, held_out_required).
Exits 0 only with --experiment on a member-run Final check that meets the signed bar
with no unresolved or judge-validation holds.

Options:
  --agent AGENT             Connected agent name or ID (alias: --target).
  --task NAME               Task name or ID. Auto-resolved when the agent has one matching task.
  --dataset NAME            Dataset name or ID. Defaults to the task's dataset.
  --experiment ID           Existing experiment ID to inspect instead of starting a new run.
  --budget USD              Budget in USD (required when starting a new run).
  --max-requests N          Request limit for HTTP, Azure Foundry, and GCP Agent Engine runs (1 to 100). Default: 10.
  --request-limit N         Alias for --max-requests.
  --http-pr-check           Explicitly use http_judges mode for an owner-opted-in HTTP agent.
  --scorer NAME             Scorer name or ID. Repeat for more. Default: the task bar's scorers.
  --dataset-version N       Dataset version. Default: latest.
  --row-scope SCOPE         all, development or held_out. Default: development (API keys can only run Practice rows).
  --repeats N               Attempts per row. Default: 1.
  --concurrency N           Concurrency for metered targets. Default: 4.
  --name TEXT               Name of the new experiment.
  --system-prompt TEXT      Override the agent's system prompt.
  --system-prompt-file PATH Read the system prompt override from a file.
  --model-id ID             Override the agent's model.
  --agent-endpoint VALUE    AgentCore endpoint name or same-origin HTTP URL.
  --commit SHA              Full 40 or 64 character hex commit SHA. With --experiment, verifies the experiment's stored commit SHA and exits 3 on mismatch or if absent.
  --report-file PATH        Write a Markdown summary for a pull request.
  --junit PATH              Write a JUnit XML report with per-threshold testcases.
  --timeout SECONDS         Seconds to wait for the run. Default: 3600.
  --poll SECONDS            Seconds between status checks. Default: 3.
  --endpoint URL            Humax OS address. Default: HUMAX_ENDPOINT.
  --ui-url URL              Where people open the app, for the printed link. Default: HUMAX_UI_URL, then the address.
  --json                    Print one JSON result instead of text.
  -h, --help                Show this help.
`;

export const HELP = `Usage: ${PROG} <command>

Run Humax OS evaluations from your terminal or CI.

Commands:
  eval run    Run a dataset against a connected agent and judge the result.
  gate        Check a candidate against a task's signed Task Bar (with optional JUnit XML).

Options:
  --version   Show the version.
  -h, --help  Show this help.

Run "${PROG} eval run --help" or "${PROG} gate --help" for options.
`;

export interface RunArgs {
  dataset: string;
  target: string;
  compareTo?: string;
  task?: string;
  developmentMustPass: boolean;
  failOn?: "regression";
  failOnSlice: string[];
  sliceMinDifference?: number;
  scorer: string[];
  datasetVersion?: number;
  rowScope?: string;
  repeats?: number;
  concurrency: number;
  budget: string;
  httpPrCheck: boolean;
  requestLimit: number;
  name?: string;
  systemPrompt?: string;
  systemPromptFile?: string;
  modelId?: string;
  agentEndpoint?: string;
  commit?: string;
  reportFile?: string;
  junit?: string;
  allowErrors: number;
  timeout: number;
  poll: number;
  endpoint?: string;
  uiUrl?: string;
  json: boolean;
}

export interface GateArgs {
  agent?: string;
  task?: string;
  dataset?: string;
  experiment?: string;
  budget?: string;
  httpPrCheck: boolean;
  requestLimit: number;
  scorer: string[];
  datasetVersion?: number;
  rowScope?: string;
  repeats: number;
  concurrency: number;
  name?: string;
  systemPrompt?: string;
  systemPromptFile?: string;
  modelId?: string;
  agentEndpoint?: string;
  commit?: string;
  reportFile?: string;
  junit?: string;
  timeout: number;
  poll: number;
  endpoint?: string;
  uiUrl?: string;
  json: boolean;
}

class UsageError extends Error {}

function isInstance<T extends abstract new (...args: any[]) => unknown>(
  value: unknown,
  ctor: T,
): value is InstanceType<T> {
  try { return value instanceof ctor; } catch { return false; }
}

function safeErrorField(err: unknown, key: "name" | "message", fallback: string): string {
  try {
    const value = (err as Record<string, unknown>)?.[key];
    return value === undefined ? fallback : safeString(value);
  } catch {
    return fallback;
  }
}

function integer(flag: string, value: string | undefined, min?: number): number | undefined {
  if (value === undefined) return undefined;
  const trimmed = value.trim();
  if (!/^-?\d+$/.test(trimmed)) throw new UsageError(`argument ${flag}: invalid int value: '${value}'`);
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed)) throw new UsageError(`argument ${flag}: invalid int value: '${value}'`);
  const n = parsed === 0 ? 0 : parsed;
  if (min !== undefined && n < min) throw new UsageError(`argument ${flag}: must be ${min} or more (got '${value}')`);
  return n;
}

function decimal(flag: string, value: string | undefined): number | undefined {
  if (value === undefined) return undefined;
  const n = Number(value);
  if (value.trim() === "" || !Number.isFinite(n) || n < 0) {
    throw new UsageError(`argument ${flag}: invalid float value: '${value}'`);
  }
  return n;
}

function seconds(flag: string, value: string | undefined, fallback: number): number {
  const n = decimal(flag, value) ?? fallback;
  if (!Number.isFinite(n * 1000)) throw new UsageError(`argument ${flag}: invalid float value: '${value}'`);
  return n;
}

function experimentId(value: string | undefined): string | undefined {
  if (value === undefined) return undefined;
  if (!value.trim() || value === "." || value === ".." || BAD_EXPERIMENT_RE.test(value)) {
    throw new UsageError("argument --experiment: must be a valid non-empty experiment ID without path or query characters.");
  }
  return value;
}

/** Read `eval run` options. Throws UsageError on a mistake, like a missing needed option. */
export function parseRunArgs(argv: string[]): RunArgs | "help" {
  const { values } = parseArgs({
    args: argv,
    strict: true,
    allowPositionals: false,
    options: {
      dataset: { type: "string" }, target: { type: "string" }, "compare-to": { type: "string" },
      task: { type: "string" }, "development-must-pass": { type: "boolean" },
      "fail-on": { type: "string" }, "fail-on-slice": { type: "string", multiple: true },
      "slice-min-difference": { type: "string" },
      scorer: { type: "string", multiple: true },
      "dataset-version": { type: "string" }, "row-scope": { type: "string" }, repeats: { type: "string" },
      concurrency: { type: "string" }, budget: { type: "string" },
      "http-pr-check": { type: "boolean" }, "request-limit": { type: "string" }, "max-requests": { type: "string" },
      name: { type: "string" },
      "system-prompt": { type: "string" }, "system-prompt-file": { type: "string" }, "model-id": { type: "string" },
      "agent-endpoint": { type: "string" }, commit: { type: "string" },
      "report-file": { type: "string" }, junit: { type: "string" },
      "allow-errors": { type: "string" }, timeout: { type: "string" }, poll: { type: "string" },
      endpoint: { type: "string" }, "ui-url": { type: "string" }, json: { type: "boolean" },
      help: { type: "boolean", short: "h" },
    },
  });
  if (values.help) return "help";
  const missing = (["dataset", "target", "budget"] as const).filter((k) => values[k] === undefined);
  if (missing.length) {
    throw new UsageError(`the following arguments are required: ${missing.map((k) => `--${k}`).join(", ")}`);
  }
  const failOn = values["fail-on"];
  if (failOn !== undefined && failOn !== "regression") {
    throw new UsageError(`argument --fail-on: invalid choice: '${failOn}' (choose from 'regression')`);
  }
  const rowScope = values["row-scope"];
  if (rowScope !== undefined && !ROW_SCOPES.includes(rowScope)) {
    throw new UsageError(`argument --row-scope: invalid choice: '${rowScope}' (choose from ${ROW_SCOPES.map((s) => `'${s}'`).join(", ")})`);
  }
  const rawLimit = values["request-limit"] ?? values["max-requests"];
  return {
    dataset: values.dataset!, target: values.target!, compareTo: values["compare-to"],
    task: values.task,
    developmentMustPass: values["development-must-pass"] ?? false,
    failOn: failOn as "regression" | undefined,
    failOnSlice: values["fail-on-slice"] ?? [],
    sliceMinDifference: decimal("--slice-min-difference", values["slice-min-difference"]),
    scorer: values.scorer ?? [],
    datasetVersion: integer("--dataset-version", values["dataset-version"], 1), rowScope,
    repeats: integer("--repeats", values.repeats, 1), concurrency: integer("--concurrency", values.concurrency) ?? 4,
    budget: values.budget!,
    httpPrCheck: values["http-pr-check"] ?? false,
    requestLimit: integer("--request-limit", rawLimit) ?? 10,
    name: values.name, systemPrompt: values["system-prompt"],
    systemPromptFile: values["system-prompt-file"], modelId: values["model-id"],
    agentEndpoint: values["agent-endpoint"], commit: values.commit,
    reportFile: values["report-file"], junit: values.junit,
    allowErrors: integer("--allow-errors", values["allow-errors"], 0) ?? 0,
    timeout: seconds("--timeout", values.timeout, 3600), poll: seconds("--poll", values.poll, 3),
    endpoint: values.endpoint, uiUrl: values["ui-url"], json: values.json ?? false,
  };
}

/** Read `gate` options. */
export function parseGateArgs(argv: string[]): GateArgs | "help" {
  const { values } = parseArgs({
    args: argv,
    strict: true,
    allowPositionals: false,
    options: {
      agent: { type: "string" }, target: { type: "string" }, task: { type: "string" },
      dataset: { type: "string" }, experiment: { type: "string" }, budget: { type: "string" },
      "http-pr-check": { type: "boolean" }, "request-limit": { type: "string" }, "max-requests": { type: "string" },
      scorer: { type: "string", multiple: true }, "dataset-version": { type: "string" },
      "row-scope": { type: "string" }, repeats: { type: "string" }, concurrency: { type: "string" },
      name: { type: "string" }, "system-prompt": { type: "string" }, "system-prompt-file": { type: "string" },
      "model-id": { type: "string" }, "agent-endpoint": { type: "string" }, commit: { type: "string" },
      "report-file": { type: "string" }, junit: { type: "string" }, timeout: { type: "string" }, poll: { type: "string" },
      endpoint: { type: "string" }, "ui-url": { type: "string" }, json: { type: "boolean" },
      help: { type: "boolean", short: "h" },
    },
  });
  if (values.help) return "help";
  const rowScope = values["row-scope"];
  if (rowScope !== undefined && !ROW_SCOPES.includes(rowScope)) {
    throw new UsageError(`argument --row-scope: invalid choice: '${rowScope}' (choose from ${ROW_SCOPES.map((s) => `'${s}'`).join(", ")})`);
  }
  const rawLimit = values["max-requests"] ?? values["request-limit"];
  return {
    agent: values.agent ?? values.target,
    task: values.task,
    dataset: values.dataset,
    experiment: experimentId(values.experiment),
    budget: values.budget,
    httpPrCheck: values["http-pr-check"] ?? false,
    requestLimit: integer("--max-requests", rawLimit) ?? 10,
    scorer: values.scorer ?? [],
    datasetVersion: integer("--dataset-version", values["dataset-version"], 1),
    rowScope,
    repeats: integer("--repeats", values.repeats, 1) ?? 1,
    concurrency: integer("--concurrency", values.concurrency) ?? 4,
    name: values.name,
    systemPrompt: values["system-prompt"],
    systemPromptFile: values["system-prompt-file"],
    modelId: values["model-id"],
    agentEndpoint: values["agent-endpoint"],
    commit: values.commit,
    reportFile: values["report-file"],
    junit: values.junit,
    timeout: seconds("--timeout", values.timeout, 3600),
    poll: seconds("--poll", values.poll, 3),
    endpoint: values.endpoint,
    uiUrl: values["ui-url"],
    json: values.json ?? false,
  };
}

function overridesOf(args: { systemPrompt?: string; systemPromptFile?: string; modelId?: string }): Record<string, string> {
  if (args.systemPrompt !== undefined && args.systemPromptFile !== undefined) {
    throw new AQError("Use --system-prompt or --system-prompt-file, not both.");
  }
  let prompt = args.systemPrompt;
  if (args.systemPromptFile !== undefined) {
    try {
      const st = statSync(args.systemPromptFile);
      if (!st.isFile()) {
        throw new AQError("The prompt file must be a regular file.", "Check the path.");
      }
      if (st.size > MAX_PROMPT_FILE_BYTES) {
        throw new AQError(
          `The prompt file is too large (${st.size.toLocaleString("en-US")} bytes; limit ${MAX_PROMPT_FILE_BYTES.toLocaleString("en-US")} bytes).`,
          `Use a system prompt of at most ${MAX_PROMPT_CHARS.toLocaleString("en-US")} characters.`,
        );
      }
      const fd = openSync(args.systemPromptFile, fsConstants.O_RDONLY | (fsConstants.O_NONBLOCK ?? 0));
      try {
        const fst = fstatSync(fd);
        if (!fst.isFile()) {
          throw new AQError("The prompt file must be a regular file.", "Check the path.");
        }
        const buf = Buffer.allocUnsafe(MAX_PROMPT_FILE_BYTES + 1);
        let total = 0;
        for (;;) {
          const n = readSync(fd, buf, total, buf.length - total, null);
          if (n <= 0) break;
          total += n;
          if (total > MAX_PROMPT_FILE_BYTES) {
            throw new AQError(
              `The prompt file is too large (more than ${MAX_PROMPT_FILE_BYTES.toLocaleString("en-US")} bytes).`,
              `Use a system prompt of at most ${MAX_PROMPT_CHARS.toLocaleString("en-US")} characters.`,
            );
          }
        }
        prompt = buf.subarray(0, total).toString("utf8");
      } finally {
        closeSync(fd);
      }
    } catch (err) {
      if (isInstance(err, AQError)) throw err;
      let code: unknown;
      try { code = isInstance(err, Error) ? (err as NodeJS.ErrnoException).code : undefined; } catch { code = undefined; }
      const why = code === "ENOENT" ? "No such file or directory" : safeErrorField(err, "message", "[unstringifiable]");
      throw new AQError(`The prompt file could not be read: ${why}.`, "Check the path.");
    }
    checkPrompt(prompt);
  }
  const out: Record<string, string> = {};
  if (prompt !== undefined) out.system_prompt = prompt;
  if (args.modelId) out.model_id = args.modelId;
  return out;
}

export interface Streams {
  out: Output;
  err: Output;
}

interface State {
  started?: boolean;
}

function line(stream: Output, text: string): void {
  stream.write(`${text}\n`);
}

function metadataConfirmed(
  args: { agentEndpoint?: string; commit?: string; requestLimit: number },
  response: Record<string, unknown>,
  expectedBudgetScope: string | null,
): boolean {
  const target = (response.target as Record<string, unknown> | undefined) ?? {};
  const endpointOk = args.agentEndpoint === undefined
    || (target.agent_endpoint === args.agentEndpoint.trim() && target.endpoint_overridden === true);
  const commitOk = args.commit === undefined || target.commit_sha === args.commit;
  const scopeOk = expectedBudgetScope === null
    || (target.budget_scope === expectedBudgetScope && target.request_limit === args.requestLimit);
  return endpointOk && commitOk && scopeOk;
}

function commitMismatchReason(exp: Experiment, requestedCommit: string): string | null {
  const target = exp.target;
  const rawSha = target && typeof target === "object" && !Array.isArray(target)
    ? (target as Record<string, unknown>).commit_sha
    : undefined;
  const storedSha = typeof rawSha === "string" && rawSha.trim() ? rawSha.trim() : null;
  if (storedSha === null) {
    return `Experiment ${exp.id} has no recorded commit SHA, so it cannot be verified against --commit ${requestedCommit}.`;
  }
  if (storedSha.toLowerCase() !== requestedCommit.toLowerCase()) {
    return `Experiment ${exp.id} ran on commit ${storedSha}, which does not match --commit ${requestedCommit}.`;
  }
  return null;
}

function taskBarScorerIds(task: AgentTask): string[] {
  const ids: string[] = [];
  for (const t of task.bar?.thresholds ?? []) {
    if (typeof t.scorer_id === "string" && t.scorer_id && !ids.includes(t.scorer_id)) {
      ids.push(t.scorer_id);
    }
  }
  return ids;
}

function writeOutputFile(path: string | undefined, content: string, what: string, hint: string): void {
  if (!path) return;
  try {
    writeFileSync(path, content, "utf8");
  } catch (err) {
    throw new AQError(`The ${what} could not be written: ${safeErrorField(err, "message", "[unstringifiable]")}.`, hint);
  }
}

function emitOutput(io: Streams, what: string, fn: () => void): boolean {
  try {
    fn();
    return true;
  } catch (err) {
    const msg = isInstance(err, Error) ? safeErrorField(err, "message", "[unstringifiable]") : safeString(err);
    line(io.err, `Error: ${isInstance(err, AQError) ? msg : `The ${what} could not be rendered: ${msg}.`}`);
    return false;
  }
}

function emitReportFiles(io: Streams, args: { reportFile?: string; junit?: string },
                         result: report.ReportResult, junit: Parameters<typeof report.junitXml>[0]): boolean {
  let ok = true;
  if (args.reportFile) {
    ok = emitOutput(io, "report", () => writeOutputFile(args.reportFile, report.prSummary(result), "report", "Check the report path.")) && ok;
  }
  if (args.junit) {
    ok = emitOutput(io, "JUnit report", () => writeOutputFile(args.junit, report.junitXml(junit), "JUnit report", "Check the --junit path.")) && ok;
  }
  return ok;
}

/** Run `eval run` with parsed options. Returns the exit code. */
export async function runEval(args: RunArgs, io: Streams, client: Client | null, state: State,
                              signal: AbortSignal): Promise<number> {
  const say = (text: string): void => line(args.json ? io.err : io.out, text);
  if (args.failOn && !args.compareTo) {
    throw new AQError("--fail-on needs --compare-to.", "Name the experiment to compare with, or use --compare-to current.");
  }
  if (args.task !== undefined && !args.task.trim()) {
    throw new AQError("--task needs a task name or ID.");
  }
  if (args.developmentMustPass && (args.task !== undefined || (args.rowScope !== undefined && args.rowScope !== "development"))) {
    throw new AQError("--development-must-pass requires development rows and cannot be combined with --task.");
  }
  const slices = [...new Set((args.failOnSlice ?? []).map((d) => d.trim()))];
  const difference = args.sliceMinDifference;
  if (slices.length && (!args.failOn || !slices.every(Boolean))) {
    throw new AQError(
      "--fail-on-slice needs --fail-on regression and a slice dimension name.",
      "Add --fail-on regression and name a dimension from the workspace's slice settings.",
    );
  }
  if (difference !== undefined && !slices.length) {
    throw new AQError("--slice-min-difference needs --fail-on-slice.");
  }
  if (difference !== undefined && (!Number.isFinite(difference) || difference <= 0 || difference > 1)) {
    throw new AQError("--slice-min-difference must be above 0 and at most 1.");
  }
  if (args.commit !== undefined && !COMMIT_SHA.test(args.commit)) {
    throw new AQError("--commit needs a full 40 or 64 character hexadecimal commit SHA.");
  }
  const overrides = overridesOf(args);
  const c = client ?? new Client({ config: build(null, null, args.endpoint, args.uiUrl) });
  const agent = await c.agent(args.target);
  const kind = AGENT_TARGET_KINDS[agent.kind];
  if (kind === undefined) {
    throw new AQError(`The agent ${agent.name} only sends traces, so AQ cannot run it.`,
      "Pick a connected agent that AQ can run, such as an AgentCore runtime.");
  }
  if (kind === "http" && !args.httpPrCheck) {
    throw new AQError("API-key CLI runs require a budget, but HTTP target costs cannot be measured or capped without --http-pr-check.",
      "Use a member run in the app without a budget, or pass --http-pr-check on an owner-enabled HTTP agent with --request-limit and --budget.");
  }
  if (args.httpPrCheck) {
    if (kind !== "http" || agent.http_pr_checks_enabled !== true) {
      throw new AQError("HTTP PR checks are off for this connected agent.", "Ask its owner or admin to opt in.");
    }
    if (args.requestLimit < 1 || args.requestLimit > 100) {
      throw new AQError("--request-limit must be from 1 to 100.");
    }
    if (args.rowScope !== undefined && args.rowScope !== "development") {
      throw new AQError("HTTP PR checks run development rows only.");
    }
  }
  const judgeScope: string | null = args.httpPrCheck ? "http_judges" : (JUDGE_BUDGET_KINDS.has(kind) ? "judges" : null);
  if (judgeScope === "judges" && (args.requestLimit < 1 || args.requestLimit > 100)) {
    throw new AQError("--request-limit must be from 1 to 100.");
  }
  if (args.agentEndpoint !== undefined && kind !== "agentcore" && kind !== "http") {
    throw new AQError("--agent-endpoint needs a connected AgentCore or HTTP agent.");
  }
  const plan = await resolvePlan(c, args.dataset, { agent: agent.id, compareTo: args.compareTo,
    version: args.datasetVersion, repeats: args.repeats, scorers: args.scorer });
  const { dataset: ds, base } = plan;
  const task = args.task ? await c.task(args.task, { agentId: agent.id, datasetId: ds.id }) : null;
  if (base !== null && base.progress?.row_ids !== undefined && base.progress?.row_ids !== null) {
    throw new AQError("The comparison baseline uses pinned row IDs, which this CLI cannot preserve.",
      "Use a run interface that supports the exact selected row IDs. No run was started.");
  }
  const rowScope = args.rowScope ?? (args.httpPrCheck || args.developmentMustPass ? "development" : "all");
  const targetBody: Record<string, unknown> = { kind, agent_id: agent.id, overrides };
  if (judgeScope !== null) {
    targetBody.budget_scope = judgeScope;
    targetBody.request_limit = args.requestLimit;
  }
  if (args.agentEndpoint !== undefined) targetBody.agent_endpoint = args.agentEndpoint;
  if (args.commit !== undefined) targetBody.commit_sha = args.commit;
  const body: Record<string, unknown> = {
    name: args.name || `CLI run on ${ds.name} (${agent.name})`, agent_id: agent.id,
    dataset_id: ds.id, dataset_version: plan.version, row_scope: rowScope,
    target: targetBody,
    scorer_ids: plan.scorers.map((s) => s.id), repeats: plan.repeats,
    concurrency: judgeScope !== null ? 1 : args.concurrency,
    budget_usd: args.budget,
  };
  if (judgeScope !== null) {
    say(judgeScope === "http_judges"
      ? "The HTTP agent's own cost is not included. --budget meters judge model calls only."
      : "The remote agent's own cost is not included. --budget meters judge model calls only.");
  }
  if (args.agentEndpoint !== undefined || args.commit !== undefined || judgeScope !== null) {
    const estimate = await c.estimate(body);
    if (!metadataConfirmed(args, estimate, judgeScope)) {
      throw new AQError("The API estimate did not confirm the requested target settings. No run was started.",
        "Use an API version that supports judge-only budgets and per-run target metadata.");
    }
  }
  const keys = Object.keys(overrides);
  say(`Starting ${agent.name} on ${ds.name} version ${plan.version} ` +
    `(${ds.row_count} rows in dataset, scope ${rowScope}, ` +
    `${plan.repeats} attempt${plan.repeats !== 1 ? "s" : ""} each` +
    `${keys.length ? `, ${keys.map((k) => k.replace(/_/g, " ")).join(" and ")} overridden` : ", no overrides"}).`);
  if (signal.aborted) throw new StopSignal();
  const started = await c.start(body);
  state.started = true;
  if (!metadataConfirmed(args, started as unknown as Record<string, unknown>, judgeScope)) {
    await c.cancelQuietly(started.id);
    throw new AQError("The started experiment did not confirm the requested target settings. Cancellation was requested.",
      "Inspect the retained experiment before starting another run.");
  }
  say(`Experiment ${started.id} is running in AQ.`);
  let code = report.UNJUDGED;
  let reason: string | null = null;
  let exp: Experiment = started;
  let cmp: Comparison | null = null;
  let cmpError: string | null = null;
  let taskVerdict: TaskVerdict | null = null;
  let taskError: string | null = null;
  let developmentCheck: DevelopmentCheck | null = null;
  try {
    exp = await c.wait(started.id, {
      pollMs: args.poll * 1000, timeoutMs: args.timeout * 1000, signal,
      onProgress: (e) => say(`  ${e.progress?.finished ?? 0} of ${e.progress?.total ?? "?"} calls done`),
    });
  } catch (err) {
    if (err instanceof AQError && err.code === "stopped") {
      say("Stopped. The experiment was cancelled in AQ.");
      return report.UNJUDGED;
    }
    if (!(err instanceof AQError) || err.code !== "wait_timeout") throw err;
    reason = err.message;
  }
  const hidden = report.isPassRateHidden(started) || report.isPassRateHidden(exp);
  if (hidden) exp = report.sanitizeHiddenExperiment(exp, started);
  if (["completed", "stopped_budget", "failed", "cancelled", "interrupted"].includes(exp.status)) {
    if (!hidden) {
      if (args.developmentMustPass) {
        try {
          developmentCheck = await c.developmentCheck(exp.id);
        } catch (err) {
          if (!(err instanceof AQError)) throw err;
        }
      }
      if (task !== null) {
        try {
          taskVerdict = await c.taskVerdict(exp.id, task.id);
        } catch (err) {
          if (!(err instanceof AQError)) throw err;
          taskError = err.message;
        }
      }
      if (base !== null && exp.status === "completed") {
        try {
          cmp = await c.compare(base.id, exp.id, slices.length ? { slices, sliceMinDifference: difference } : {});
        } catch (err) {
          if (!(err instanceof AQError)) throw err;
          cmpError = err.message;
        }
      }
    }
    ({ code, reason } = report.outcome(exp, cmp, cmpError, {
      compareWanted: !hidden && base !== null,
      failOn: args.failOn,
      allowErrors: args.allowErrors,
      taskWanted: task !== null,
      taskVerdict,
      taskError,
      developmentWanted: args.developmentMustPass,
      developmentCheck,
      sliceDimensions: slices.length ? slices : null,
      sliceMinDifference: difference ?? null,
    }));
  }
  const url = hidden ? null : report.link(c.config, exp, base?.id);
  const result: report.ReportResult = {
    exit_code: code, reason, verdict: cmp ? cmp.verdict : null, experiment: exp, compare: cmp, link: url,
    ...(hidden ? { pass_rate_hidden: true, ...(exp.purpose ? { purpose: exp.purpose } : {}) } : {}),
  };
  if (args.developmentMustPass) {
    result.development_must_pass = true;
    result.development_check = developmentCheck;
  }
  if (task !== null) {
    result.task = { id: task.id, name: task.name, agent_id: task.agent_id, dataset_id: task.dataset_id };
    result.task_verdict = taskVerdict;
  }
  if (slices.length) {
    result.slice_rule = { dimensions: slices, min_difference: difference ?? null };
  }
  if (kind === "http") {
    result.cost_note = "The HTTP agent's own cost is not included. The budget covers judge model calls only.";
  } else if (JUDGE_BUDGET_KINDS.has(kind)) {
    result.cost_note = "The remote agent's own cost is not included. The budget covers judge model calls only.";
  }
  let outputOk = emitReportFiles(io, args, result, {
    exit_code: code, reason, experiment: exp,
    task: task ? { id: task.id, name: task.name } : null,
    task_verdict: taskVerdict,
  });
  if (args.json) {
    const payload = !outputOk && code === report.OK
      ? { ...result, exit_code: report.UNJUDGED, reason: OUTPUT_ERROR_REASON }
      : result;
    outputOk = emitOutput(io, "JSON output", () => line(io.out, JSON.stringify(payload, null, 2))) && outputOk;
  } else {
    const emit = (what: string, fn: () => string[]): void => {
      outputOk = emitOutput(io, what, () => { for (const l of fn()) say(l); }) && outputOk;
    };
    emit("summary report", () => report.summaryLines(exp));
    if (!hidden) {
      if (cmp !== null) emit("comparison report", () => report.compareLines(cmp));
      else if (cmpError) say(`The comparison could not be made. ${cmpError}`);
      if (task !== null) emit("task report", () => report.taskLines(task, taskVerdict));
      if (slices.length) emit("slice report", () => report.sliceLines(cmp, slices));
      if (args.developmentMustPass) emit("development report", () => report.developmentLines(result));
    }
    if (url) say(`Open the ${base ? "comparison" : "experiment"}: ${url}`);
    if (reason && code !== report.OK) {
      say(`Result: ${code === report.REGRESSION ? "fail" : "not judged"}. ${reason}`);
    } else if (!outputOk && code === report.OK) {
      say(`Result: not judged. ${OUTPUT_ERROR_REASON}`);
    } else if (task !== null) {
      say(`Result: pass. The candidate meets the task's signed bar.${args.failOn ? " No regression." : ""}`);
    } else if (args.failOn) {
      say(`Result: pass. No regression${slices.length ? ", and no regression in a tested slice." : "."}`);
    }
  }
  return !outputOk && code === report.OK ? report.UNJUDGED : code;
}

/** Run `gate` with parsed options. Returns the exit code. */
export async function runGate(args: GateArgs, io: Streams, client: Client | null, state: State,
                              signal: AbortSignal): Promise<number> {
  const say = (text: string): void => line(args.json ? io.err : io.out, text);
  if (args.task !== undefined && !args.task.trim()) {
    throw new AQError("--task needs a task name or ID.");
  }
  if (args.commit !== undefined && !COMMIT_SHA.test(args.commit)) {
    throw new AQError("--commit needs a full 40 or 64 character hexadecimal commit SHA.");
  }
  const c = client ?? new Client({ config: build(null, null, args.endpoint, args.uiUrl) });

  let exp: Experiment;
  let initialExp: Experiment | null = null;
  let task: AgentTask;
  let kind: string | undefined;
  let reason: string | null = null;
  let commitBlockReason: string | null = null;

  if (args.experiment) {
    exp = await c.experiment(args.experiment);
    initialExp = exp;
    state.started = true;
    let agentId = exp.agent_id ?? undefined;
    if (args.agent) {
      const agent = await c.agent(args.agent);
      if (agentId && agent.id !== agentId) {
        throw new AQError("The experiment belongs to a different agent than --agent.");
      }
      agentId = agent.id;
    }
    if (!agentId) {
      throw new AQError("The experiment has no connected agent, so no task bar can gate it.");
    }
    let datasetId = exp.dataset_id;
    if (args.dataset) {
      const ds = await c.dataset(args.dataset);
      if (datasetId && ds.id !== datasetId) {
        throw new AQError("The experiment ran on a different dataset than --dataset.");
      }
      datasetId = ds.id;
    }
    task = await c.resolveTask(args.task, { agentId, datasetId });
    const expTarget = exp.target && typeof exp.target === "object" && !Array.isArray(exp.target)
      ? (exp.target as Record<string, unknown>)
      : null;
    kind = typeof expTarget?.kind === "string" ? expTarget.kind : undefined;
    if (args.commit !== undefined) {
      commitBlockReason = commitMismatchReason(exp, args.commit);
    }
    if (commitBlockReason === null) {
      try {
        exp = await c.wait(exp.id, {
          pollMs: args.poll * 1000, timeoutMs: args.timeout * 1000, signal,
          cancelOnInterrupt: false,
          onProgress: (e) => say(`  ${e.progress?.finished ?? 0} of ${e.progress?.total ?? "?"} calls done`),
        });
      } catch (err) {
        if (err instanceof AQError && err.code === "stopped") {
          say("Stopped waiting for the experiment.");
          return report.UNJUDGED;
        }
        if (!(err instanceof AQError) || err.code !== "wait_timeout") throw err;
        reason = err.message;
      }
      if (args.commit !== undefined) {
        commitBlockReason = commitMismatchReason(exp, args.commit);
      }
    }
    if (commitBlockReason !== null) {
      reason = commitBlockReason;
    }
  } else {
    if (!args.agent) {
      throw new AQError(`${PROG} gate needs --agent (or --experiment to inspect an existing run).`);
    }
    if (!args.budget) {
      throw new AQError(`${PROG} gate needs --budget when starting a new experiment.`);
    }
    const overrides = overridesOf(args);
    const agent = await c.agent(args.agent);
    kind = AGENT_TARGET_KINDS[agent.kind];
    if (kind === undefined) {
      throw new AQError(`The agent ${agent.name} only sends traces, so AQ cannot run it.`,
        "Pick a connected agent that AQ can run, or pass --experiment for an uploaded run.");
    }
    if (args.httpPrCheck && kind !== "http") {
      throw new AQError("HTTP PR checks are off for this connected agent.", "Ask its owner or admin to opt in.");
    }
    if (kind === "http" && agent.http_pr_checks_enabled !== true) {
      throw new AQError("HTTP PR checks are off for this connected agent.", "Ask its owner or admin to opt in.");
    }
    let judgeScope: string | null = null;
    if (kind === "http") {
      judgeScope = args.httpPrCheck ? "http_judges" : "judges";
      if (args.rowScope !== undefined && args.rowScope !== "development") {
        throw new AQError("HTTP PR checks run development rows only.");
      }
    } else if (JUDGE_BUDGET_KINDS.has(kind)) {
      judgeScope = "judges";
    }
    if (judgeScope !== null && (args.requestLimit < 1 || args.requestLimit > 100)) {
      throw new AQError("--max-requests must be from 1 to 100.");
    }
    if (args.agentEndpoint !== undefined && kind !== "agentcore" && kind !== "http") {
      throw new AQError("--agent-endpoint needs a connected AgentCore or HTTP agent.");
    }
    const dsFilter = args.dataset ? await c.dataset(args.dataset) : null;
    task = await c.resolveTask(args.task, { agentId: agent.id, datasetId: dsFilter?.id });
    const ds = dsFilter ?? await c.dataset(task.dataset_id);
    const scorerRefs = args.scorer.length ? args.scorer : taskBarScorerIds(task);
    const plan = await resolvePlan(c, ds.id, {
      agent: agent.id, version: args.datasetVersion, repeats: args.repeats, scorers: scorerRefs,
    });
    const rowScope = args.rowScope ?? "development";
    const targetBody: Record<string, unknown> = { kind, agent_id: agent.id, overrides };
    if (judgeScope !== null) {
      targetBody.budget_scope = judgeScope;
      targetBody.request_limit = args.requestLimit;
    }
    if (args.agentEndpoint !== undefined) targetBody.agent_endpoint = args.agentEndpoint;
    if (args.commit !== undefined) targetBody.commit_sha = args.commit;
    const body: Record<string, unknown> = {
      name: args.name || `Release gate on ${ds.name} (${agent.name})`,
      agent_id: agent.id, dataset_id: ds.id, dataset_version: plan.version, row_scope: rowScope,
      target: targetBody, scorer_ids: plan.scorers.map((s) => s.id), repeats: plan.repeats,
      concurrency: judgeScope !== null ? 1 : args.concurrency,
      budget_usd: args.budget,
    };
    if (judgeScope !== null) {
      say(`The ${kind === "http" ? "HTTP" : "remote"} agent's own cost is not included. --budget meters judge model calls only.`);
    }
    if (args.agentEndpoint !== undefined || args.commit !== undefined || judgeScope !== null) {
      const estimate = await c.estimate(body);
      if (!metadataConfirmed(args, estimate, judgeScope)) {
        throw new AQError("The API estimate did not confirm the requested target settings. No run was started.",
          "Use an API version that supports judge-only budgets and target metadata.");
      }
    }
    say(`Starting release gate for ${agent.name} on task "${task.name}" (${ds.name} v${plan.version}, scope ${rowScope}).`);
    if (signal.aborted) throw new StopSignal();
    const started = await c.start(body);
    state.started = true;
    if (!metadataConfirmed(args, started as unknown as Record<string, unknown>, judgeScope)) {
      await c.cancelQuietly(started.id);
      throw new AQError("The started experiment did not confirm the requested target settings. Cancellation was requested.",
        "Inspect the retained experiment before starting another run.");
    }
    say(`Experiment ${started.id} is running in AQ.`);
    say("Note: runs started with an API key execute Practice rows and can block below-bar changes, "
      + "but cannot pass a task bar. Pass gate --experiment with a member Final check run to pass the gate.");
    exp = started;
    initialExp = started;
    try {
      exp = await c.wait(started.id, {
        pollMs: args.poll * 1000, timeoutMs: args.timeout * 1000, signal,
        onProgress: (e) => say(`  ${e.progress?.finished ?? 0} of ${e.progress?.total ?? "?"} calls done`),
      });
    } catch (err) {
      if (err instanceof AQError && err.code === "stopped") {
        say("Stopped. The experiment was cancelled in AQ.");
        return report.UNJUDGED;
      }
      if (!(err instanceof AQError) || err.code !== "wait_timeout") throw err;
      reason = err.message;
    }
  }

  const hidden = report.isPassRateHidden(initialExp) || report.isPassRateHidden(exp);
  if (hidden) exp = report.sanitizeHiddenExperiment(exp, initialExp);
  let code = report.UNJUDGED;
  let taskVerdict: TaskVerdict | null = null;
  let taskError: string | null = null;
  if (commitBlockReason === null && ["completed", "stopped_budget", "failed", "cancelled", "interrupted"].includes(exp.status)) {
    if (!hidden) {
      try {
        taskVerdict = args.experiment && args.commit !== undefined
          ? await c.taskVerdict(exp.id, task.id, { commitSha: args.commit })
          : await c.taskVerdict(exp.id, task.id);
      } catch (err) {
        if (!(err instanceof AQError)) throw err;
        taskError = err.message;
      }
    }
    ({ code, reason } = report.outcome(exp, null, null, {
      compareWanted: false, failOn: null, taskWanted: true, taskVerdict, taskError,
    }));
  }

  const url = hidden ? null : report.link(c.config, exp, null);
  const result: report.ReportResult = {
    exit_code: code, reason, verdict: null, experiment: exp, compare: null, link: url,
    task: { id: task.id, name: task.name, agent_id: task.agent_id, dataset_id: task.dataset_id },
    task_verdict: taskVerdict,
    ...(hidden ? { pass_rate_hidden: true, ...(exp.purpose ? { purpose: exp.purpose } : {}) } : {}),
  };
  if (kind === "http") {
    result.cost_note = "The HTTP agent's own cost is not included. The budget covers judge model calls only.";
  } else if (kind && JUDGE_BUDGET_KINDS.has(kind)) {
    result.cost_note = "The remote agent's own cost is not included. The budget covers judge model calls only.";
  }
  let outputOk = emitReportFiles(io, args, result, {
    exit_code: code, reason, experiment: exp,
    task: { id: task.id, name: task.name },
    task_verdict: taskVerdict,
  });
  if (args.json) {
    const payload = !outputOk && code === report.OK
      ? { ...result, exit_code: report.UNJUDGED, reason: OUTPUT_ERROR_REASON }
      : result;
    outputOk = emitOutput(io, "JSON output", () => line(io.out, JSON.stringify(payload, null, 2))) && outputOk;
  } else {
    outputOk = emitOutput(io, "summary report", () => { for (const l of report.summaryLines(exp)) say(l); }) && outputOk;
    if (!hidden) outputOk = emitOutput(io, "task report", () => { for (const l of report.taskLines(task, taskVerdict)) say(l); }) && outputOk;
    if (url) say(`Open the experiment: ${url}`);
    if (reason && code !== report.OK) {
      say(`Result: ${code === report.REGRESSION ? "fail" : "not judged"}. ${reason}`);
    } else if (!outputOk && code === report.OK) {
      say(`Result: not judged. ${OUTPUT_ERROR_REASON}`);
    } else {
      say("Result: pass. The candidate meets the task's signed bar.");
    }
  }
  return !outputOk && code === report.OK ? report.UNJUDGED : code;
}

class StopSignal extends Error {}

export interface MainOptions {
  out?: Output;
  err?: Output;
  /** A client, for tests. Default: one built from the options and the environment. */
  client?: Client;
  /** Listen to SIGINT and SIGTERM and cancel the experiment on them. Default true. */
  handleSignals?: boolean;
}

/** The command line. Returns the exit code; the caller sets it on the process. */
export async function main(argv: string[], options: MainOptions = {}): Promise<number> {
  const out = options.out ?? process.stdout;
  const err = options.err ?? process.stderr;
  if (argv[0] === "--version") {
    line(out, `@humax-os/sdk ${VERSION}`);
    return report.OK;
  }
  if (!argv.length || argv[0] === "-h" || argv[0] === "--help") {
    line(argv.length ? out : err, HELP);
    return argv.length ? report.OK : report.USAGE;
  }
  const isGate = argv[0] === "gate";
  const isEvalRun = argv[0] === "eval" && argv[1] === "run";
  if (!isGate && !isEvalRun) {
    const words = argv[0] === "eval" ? `${argv[0]} ${argv[1] ?? ""}`.trim() : argv[0];
    line(err, `${HELP}\n${PROG}: error: unknown command: ${words}`);
    return report.USAGE;
  }
  let runArgs: RunArgs | null = null;
  let gateArgs: GateArgs | null = null;
  if (isGate) {
    try {
      const parsed = parseGateArgs(argv.slice(1));
      if (parsed === "help") {
        line(out, GATE_HELP);
        return report.OK;
      }
      gateArgs = parsed;
    } catch (e) {
      const msg = isInstance(e, Error) ? safeErrorField(e, "message", "[unstringifiable]") : safeString(e);
      line(err, `${GATE_HELP}\n${PROG} gate: error: ${msg}`);
      return report.USAGE;
    }
  } else {
    try {
      const parsed = parseRunArgs(argv.slice(2));
      if (parsed === "help") {
        line(out, RUN_HELP);
        return report.OK;
      }
      runArgs = parsed;
    } catch (e) {
      const msg = isInstance(e, Error) ? safeErrorField(e, "message", "[unstringifiable]") : safeString(e);
      line(err, `${RUN_HELP}\n${PROG} eval run: error: ${msg}`);
      return report.USAGE;
    }
  }
  const state: State = {};
  const controller = new AbortController();
  let stops = 0;
  const onSignal = (): void => {
    stops += 1;
    if (stops > 1) process.exit(state.started ? report.UNJUDGED : report.USAGE);
    controller.abort();
  };
  const listen = options.handleSignals ?? true;
  if (listen) {
    process.on("SIGINT", onSignal);
    process.on("SIGTERM", onSignal);
  }
  // Only a regression or below-bar verdict exits 1. A problem before the experiment starts is 2. After it starts, 3.
  try {
    if (gateArgs !== null) {
      return await runGate(gateArgs, { out, err }, options.client ?? null, state, controller.signal);
    }
    return await runEval(runArgs!, { out, err }, options.client ?? null, state, controller.signal);
  } catch (e) {
    if (isInstance(e, StopSignal)) {
      line(err, "Stopped.");
    } else if (isInstance(e, AQError)) {
      line(err, `Error: ${safeErrorField(e, "message", "[unstringifiable]")}`);
    } else {
      const isErr = isInstance(e, Error);
      const name = isErr ? safeErrorField(e, "name", "Error") : "Error";
      const message = isErr ? safeErrorField(e, "message", "[unstringifiable]") : safeString(e);
      line(err, `Error: ${PROG} stopped on an unexpected ${name}: ${message.slice(0, 200)}. Run it again. ` +
        "If it keeps happening, report it to the AQ team.");
    }
    return state.started ? report.UNJUDGED : report.USAGE;
  } finally {
    if (listen) {
      process.removeListener("SIGINT", onSignal);
      process.removeListener("SIGTERM", onSignal);
    }
  }
}

/** Deprecated `aq-js` entry point. Writes a deprecation warning to stderr, then delegates to `main`. */
export async function aqMain(argv: string[], options: MainOptions = {}): Promise<number> {
  const err = options.err ?? process.stderr;
  line(err, "Warning: 'aq-js' is deprecated; use 'humax-js' instead.");
  return main(argv, { ...options, err });
}
