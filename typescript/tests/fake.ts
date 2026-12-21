/* A fake AQ for the unit tests. It answers the SDK's routes from memory. It exists only here. */
import { Client, Config, setConfig } from "../src/index.js";
import type { Comparison, Experiment } from "../src/index.js";

export const DS = "d0000000-0000-0000-0000-000000000001";
export const AGENT = "a0000000-0000-0000-0000-000000000001";
export const SC1 = "5c000000-0000-0000-0000-000000000001";
export const SC2 = "5c000000-0000-0000-0000-000000000002";
export const SC3 = "5c000000-0000-0000-0000-000000000003";
export const BASE = "e0000000-0000-0000-0000-000000000001";
export const RESULT = "c0000000-0000-0000-0000-000000000009";
export const ROWS = [1, 2, 3].map((i) => ({
  id: `b000000${i}-0000-0000-0000-000000000000`, input: { prompt: `question ${i}` }, expected: { value: `answer ${i}` },
}));

export function experiment(id: string, name: string, over: Partial<Experiment> = {}): Experiment {
  return {
    id, name, agent_id: AGENT, dataset_id: DS, dataset_version: 2, repeats: 1, status: "completed", stop_reason: null,
    role: "candidate", source: "sdk", scorers: [{ id: SC1, name: "States the value", kind: "contains" }],
    progress: { finished: 3, total: 3 },
    summary: { rows: 3, attempts: 3, ok: 3, target_errors: 0, timeouts: 0,
               scorers: [{ scorer_id: SC1, name: "States the value", mean: 0.67, pass_rate: 0.67, scored: 3,
                           errors: 0, pending: 0 }] },
    ...over,
  };
}

export function comparison(verdict = "no_clear_difference", matched = 3, baseName = "Current version"): Comparison {
  return {
    base: experiment(BASE, baseName, { role: "current", source: "experiments" }), candidate: experiment("x", "x"),
    matched_rows: matched, verdict, note: null, driven_by: verdict !== "no_clear_difference" ? [SC1] : [],
    decision: verdict === "improvement" ? "adopt_candidate" : "keep_current",
    scorers: [{ scorer_id: SC1, name: "States the value", base_mean: 0.9, candidate_mean: 0.4, difference: -0.5,
                improved: 0, regressed: 5, verdict, status: "compared", note: null }],
  };
}

type Call = [method: string, path: string, body: any];

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

export class FakeAQ {
  calls: Call[] = [];
  dataset: Record<string, any> = { id: DS, name: "weather", current_version: 3, row_count: 3 };
  agents: Record<string, any>[] = [{ id: AGENT, name: "my-agent", service_name: "my-agent", kind: "agentcore_runtime" }];
  scorers: Record<string, any>[] = [
    { id: SC1, name: "States the value", kind: "contains" },
    { id: SC2, name: "Short", kind: "length" },
  ];
  tasks: Record<string, any>[] = [];
  taskVerdict: Record<string, any> | null = null;
  base = experiment(BASE, "Current version", { role: "current", source: "experiments" });
  statuses = ["running", "completed"];
  result = experiment(RESULT, "new run");
  compare = comparison();
  sliceCompare: Record<string, any> | null = null;
  compareQueries: [string, string][][] = [];
  verdictQueries: [string, string][][] = [];
  experimentQueries: [string, [string, string][]][] = [];
  errors = new Map<string, [number, unknown]>();
  rowsPages: number[] = [];
  rowSplits: (string | null)[] = [];

  /** Use as `fetch`. */
  readonly fetch = async (input: string, init: RequestInit): Promise<Response> => {
    const url = new URL(input);
    const path = url.pathname;
    const method = init.method ?? "GET";
    const body = typeof init.body === "string" ? JSON.parse(init.body) : null;
    this.calls.push([method, path, body]);
    const auth = (init.headers as Record<string, string>).Authorization;
    if (auth !== "Bearer aq_live_test_key") throw new Error(`wrong key: ${auth}`);
    const error = this.errors.get(`${method} ${path}`);
    if (error) return json(error[0], { detail: error[1] });
    if (method === "GET" && path === "/v1/datasets") return json(200, [this.dataset]);
    if (path === `/v1/datasets/${DS}/rows`) {
      const offset = Number(url.searchParams.get("offset") ?? 0);
      const limit = Number(url.searchParams.get("limit") ?? 1000);
      this.rowsPages.push(offset);
      this.rowSplits.push(url.searchParams.get("split"));
      return json(200, ROWS.slice(offset, offset + limit));
    }
    if (method === "GET" && path === "/v1/scorers") return json(200, this.scorers);
    if (method === "GET" && path === "/v1/connected-agents") return json(200, this.agents);
    if (method === "GET" && path === "/v1/agent-tasks") return json(200, this.tasks);
    if (method === "GET" && path === "/v1/experiments") return json(200, [this.base]);
    if (method === "GET" && path === `/v1/experiments/${BASE}`) return json(200, this.base);
    if (method === "GET" && path.endsWith("/verdict")) {
      this.verdictQueries.push([...url.searchParams.entries()]);
      return this.taskVerdict ? json(200, this.taskVerdict)
        : json(404, { detail: { code: "not_found", message: "No verdict.", fix: null } });
    }
    if (method === "GET" && path.startsWith("/v1/experiments/")) {
      this.experimentQueries.push([path, [...url.searchParams.entries()]]);
      const status = this.statuses.length > 1 ? this.statuses.shift()! : this.statuses[0];
      return json(200, status !== "completed" ? { ...this.result, status } : this.result);
    }
    if (method === "POST" && path === "/v1/experiments/estimate") {
      const t = body?.target ?? {};
      return json(200, {
        calls: 3, estimated_cost_usd: "0.05", cost_status: "estimated", note: "Estimate",
        target: { ...t, ...(t.agent_endpoint ? { endpoint_overridden: true } : {}) },
      });
    }
    if (method === "POST" && path === "/v1/experiments/upload") {
      return json(201, { ...this.result, status: "running" });
    }
    if (method === "POST" && path === "/v1/experiments") {
      const t = body?.target ?? {};
      const echoed = { ...t, ...(t.agent_endpoint ? { endpoint_overridden: true } : {}) };
      if (Object.keys(t).length) this.result = { ...this.result, target: echoed };
      return json(201, { ...this.result, status: "running", target: echoed });
    }
    if (method === "POST" && path.endsWith("/cancel")) return json(200, { ...this.result, status: "cancelled" });
    if (method === "GET" && path === "/v1/compare") {
      this.compareQueries.push([...url.searchParams.entries()]);
      if (url.searchParams.has("slice") && this.sliceCompare !== null) {
        return json(200, { ...this.compare, slice_compare: this.sliceCompare });
      }
      return json(200, this.compare);
    }
    return json(404, { detail: { code: "not_found", message: "No such route in the fake.", fix: null } });
  };

  sent(method: string, path: string): any {
    const call = this.calls.find(([m, p]) => m === method && p === path);
    if (!call) throw new Error(`no ${method} ${path}`);
    return call[2];
  }
}

export const SCORING_PROBLEMS = ["uncompared", "no_common_scorer", "missing_candidate_summary",
  "missing_baseline_summary", "candidate_errors", "baseline_errors", "pending", "unscored",
  "unknown_counts", "missing_requested_scorers", "no_paired_scores", "missing_base_mean",
  "missing_candidate_mean", "missing_difference"] as const;

/** API shapes where row IDs overlap but the requested scoring cannot support a CI gate. */
export function withScoringProblem(problem: typeof SCORING_PROBLEMS[number]): FakeAQ {
  const aq = new FakeAQ();
  const candidate = aq.result.summary!.scorers![0];
  const baseline = aq.compare.base.summary!.scorers![0];
  if (problem === "uncompared") aq.compare.scorers[0].status = "not_compared";
  if (problem === "no_common_scorer") aq.compare.scorers = [];
  if (problem === "missing_candidate_summary") aq.result.summary!.scorers = [];
  if (problem === "missing_baseline_summary") aq.compare.base.summary!.scorers = [];
  if (problem === "candidate_errors") Object.assign(candidate, { errors: 1, scored: 2 });
  if (problem === "baseline_errors") Object.assign(baseline, { errors: 1, scored: 2 });
  if (problem === "pending") Object.assign(candidate, { pending: 1, scored: 2 });
  if (problem === "unscored") {
    candidate.scored = 0;
    Object.assign(aq.compare.scorers[0], { difference: null, base_mean: null, candidate_mean: null });
  }
  if (problem === "unknown_counts") delete candidate.pending;
  if (problem === "missing_requested_scorers") aq.result.scorers = [];
  if (problem === "no_paired_scores") {
    // Both runs scored a row, but their successful rows differ, so the API has no scored pair.
    Object.assign(aq.result.summary!, { ok: 1, target_errors: 2 });
    Object.assign(aq.compare.base.summary!, { ok: 1, target_errors: 2 });
    candidate.scored = baseline.scored = 1;
    Object.assign(aq.compare.scorers[0], { difference: null, base_mean: null, candidate_mean: null,
      improved: 0, regressed: 0, unchanged: 0, excluded: 3 });
  }
  if (problem === "missing_base_mean") Reflect.deleteProperty(aq.compare.scorers[0], "base_mean");
  if (problem === "missing_candidate_mean") Reflect.deleteProperty(aq.compare.scorers[0], "candidate_mean");
  if (problem === "missing_difference") Reflect.deleteProperty(aq.compare.scorers[0], "difference");
  return aq;
}

export const testConfig = (): Config =>
  new Config({ project: "my-agent", apiKey: "aq_live_test_key", endpoint: "https://aq.test", uiUrl: "https://app.test" });

export function fakeClient(aq: FakeAQ): Client {
  const config = testConfig();
  setConfig(config);
  return new Client({ config, fetch: aq.fetch, sleep: async () => {} });
}

/** Collects what is written to it. */
export class Sink {
  text = "";
  write(chunk: string): boolean {
    this.text += chunk;
    return true;
  }
}
