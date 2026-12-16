/** A small client for the AQ routes the SDK and CLI use. Only a key with the right scopes works. */
import { Config, FINAL_CHECK_GRANT_HEADER, getConfig, resolveFinalCheckGrant } from "./config.js";
import { AQError } from "./errors.js";
import type {
  AgentTask, Comparison, ConnectedAgent, Dataset, DevelopmentCheck, Experiment, Row, RowScope, Scorer, TaskVerdict,
} from "./types.js";
import { VERSION } from "./version.js";

export const UUID = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/;
export const TERMINAL = new Set(["completed", "stopped_budget", "failed", "cancelled", "interrupted"]);
const RETRY_AFTER_CAP_S = 30;

/** How many rows one page of `GET /v1/datasets/{id}/rows` asks for. Tests may lower it. */
export const paging = { size: 1000 };

export type FetchLike = (input: string, init: RequestInit) => Promise<Response>;
export type Sleep = (ms: number, signal?: AbortSignal) => Promise<void>;

export function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve();
    const timer = setTimeout(done, ms);
    function done(): void {
      clearTimeout(timer);
      signal?.removeEventListener("abort", done);
      resolve();
    }
    signal?.addEventListener("abort", done, { once: true });
  });
}

export interface ClientOptions {
  /** Defaults to the settings from `init`, then the environment. */
  config?: Config;
  /** A `fetch` to use instead of the global one, for tests. */
  fetch?: FetchLike;
  /** How long one request may take. Default 60 seconds. */
  timeoutMs?: number;
  /** How the client waits between retries and polls, for tests. */
  sleep?: Sleep;
}

export interface WaitOptions {
  /** Time between status checks. Default 3 seconds. */
  pollMs?: number;
  /** How long to wait in all. Default one hour. On a timeout the experiment is cancelled in AQ unless `cancelOnInterrupt` is false. */
  timeoutMs?: number;
  /** Called when the number of finished calls changes. */
  onProgress?: (experiment: Experiment) => void;
  /** When it aborts, the experiment is cancelled in AQ unless `cancelOnInterrupt` is false, and the wait ends with an AQError with code `stopped`. */
  signal?: AbortSignal;
  /** Cancel the experiment in AQ when interrupted or timed out. Default true. */
  cancelOnInterrupt?: boolean;
}

type ParamPrimitive = string | number | boolean;
type Params = Record<string, ParamPrimitive | readonly ParamPrimitive[] | null | undefined>;

export interface CallOptions {
  headers?: Record<string, string>;
  finalCheckGrant?: string | null;
}

export interface RequestOptions extends CallOptions {
  params?: Params;
  body?: unknown;
  retryServerErrors?: boolean;
}

async function toError(resp: Response): Promise<AQError> {
  let message = `AQ answered ${resp.status}.`;
  let fix: string | null = null;
  let code: string | null = null;
  let detail: unknown;
  try {
    detail = ((await resp.json()) as { detail?: unknown } | null)?.detail;
  } catch {
    detail = undefined;
  }
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    const d = detail as { message?: string; fix?: string | null; code?: string | null };
    message = d.message || message;
    fix = d.fix ?? null;
    code = d.code ?? null;
  } else if (typeof detail === "string") {
    message = detail.slice(0, 300);
  } else if (Array.isArray(detail) && detail.length) {
    const first = (detail[0] && typeof detail[0] === "object" ? detail[0] : {}) as { loc?: unknown[]; msg?: string };
    const where = (first.loc ?? []).slice(1).map(String).join(".");
    message = `AQ did not accept the request. ${where}: ${first.msg ?? ""}`.trim();
    fix = "Check the values you pass.";
  }
  if (resp.status === 401 && fix === null) {
    fix = "Check the API key. It may be wrong, revoked or meant for another AQ address.";
  }
  return new AQError(message, fix, { status: resp.status, code });
}

export class Client {
  readonly config: Config;
  private readonly fetchImpl: FetchLike;
  private readonly timeoutMs: number;
  private readonly sleep: Sleep;

  constructor(options: ClientOptions = {}) {
    this.config = options.config ?? getConfig();
    this.fetchImpl = options.fetch ?? ((input, init) => fetch(input, init));
    this.timeoutMs = options.timeoutMs ?? 60_000;
    this.sleep = options.sleep ?? defaultSleep;
  }

  private url(path: string, params?: Params): string {
    const query = new URLSearchParams();
    for (const [key, value] of Object.entries(params ?? {})) {
      if (value === undefined || value === null) continue;
      if (Array.isArray(value)) {
        for (const item of value) {
          if (item !== undefined && item !== null) query.append(key, String(item));
        }
      } else {
        query.set(key, String(value));
      }
    }
    const qs = query.toString();
    return `${this.config.endpoint}${path}${qs ? `?${qs}` : ""}`;
  }

  /** One call. Rate limits wait and retry. A server error retries only for reads. */
  async request<T = any>(method: string, path: string, options: RequestOptions = {}): Promise<T> {
    let attempts = 0;
    const headers: Record<string, string> = {
      Authorization: `Bearer ${this.config.apiKey}`,
      "User-Agent": `aq-sdk-ts/${VERSION}`,
      Accept: "application/json",
      ...(options.headers ?? {}),
    };
    if (options.body !== undefined && !("Content-Type" in headers)) {
      headers["Content-Type"] = "application/json";
    }
    const grant = resolveFinalCheckGrant(options.finalCheckGrant, { allowEnv: false });
    if (grant !== null) {
      for (const k of Object.keys(headers)) {
        if (k.toLowerCase() === FINAL_CHECK_GRANT_HEADER.toLowerCase()) delete headers[k];
      }
      headers[FINAL_CHECK_GRANT_HEADER] = grant;
    }
    for (;;) {
      attempts += 1;
      let resp: Response;
      try {
        resp = await this.fetchImpl(this.url(path, options.params), {
          method,
          headers,
          body: options.body === undefined ? undefined : JSON.stringify(options.body),
          signal: AbortSignal.timeout(this.timeoutMs),
          redirect: "manual",
        });
      } catch (err) {
        if (err instanceof AQError) throw err;
        if (options.retryServerErrors && attempts < 3) {
          await this.sleep(attempts * 1000);
          continue;
        }
        const kind = err instanceof Error ? (err.name === "TypeError" ? "ConnectError" : err.name) : "Error";
        throw new AQError(`AQ could not be reached at ${this.config.endpoint}: ${kind}.`,
          "Check the address and your network, then run it again.");
      }
      if (resp.status === 429 && attempts <= 5) {
        let wait = Number.parseFloat(resp.headers.get("Retry-After") ?? "10");
        if (!Number.isFinite(wait)) wait = 10;
        await this.sleep(Math.min(Math.max(wait, 1), RETRY_AFTER_CAP_S) * 1000);
        continue;
      }
      if ([502, 503, 504].includes(resp.status) && options.retryServerErrors && attempts < 3) {
        await this.sleep(attempts * 1000);
        continue;
      }
      if (resp.status >= 300) throw await toError(resp);
      if (resp.status === 204) return undefined as T;
      try {
        return (await resp.json()) as T;
      } catch {
        throw new AQError(
          `AQ returned invalid JSON (HTTP ${resp.status}).`,
          "Check the AQ endpoint address and confirm it points to Humax OS.",
          { status: resp.status, code: "invalid_response" },
        );
      }
    }
  }

  get<T = any>(path: string, params: Params = {}, options: CallOptions = {}): Promise<T> {
    return this.request<T>("GET", path, { params, retryServerErrors: true, ...options });
  }

  post<T = any>(path: string, body: unknown, options: CallOptions = {}): Promise<T> {
    return this.request<T>("POST", path, { body, ...options });
  }

  put<T = any>(path: string, body: unknown, options: CallOptions = {}): Promise<T> {
    return this.request<T>("PUT", path, { body, ...options });
  }

  // ── Datasets, scorers, agents ────────────────────────────────────────

  datasets(): Promise<Dataset[]> {
    return this.get("/v1/datasets");
  }

  async dataset(nameOrId: string): Promise<Dataset> {
    return pick(await this.datasets(), nameOrId, "dataset", "Open Datasets in AQ to see the names.");
  }

  async rows(datasetId: string, version?: number | null, split?: RowScope,
             options: { finalCheckGrant?: string | null } = {}): Promise<Row[]> {
    const grant = resolveFinalCheckGrant(options.finalCheckGrant, { allowEnv: split === "held_out" });
    const callOptions: CallOptions = grant !== null ? { finalCheckGrant: grant } : {};
    const rows: Row[] = [];
    const size = paging.size;
    for (;;) {
      const page = await this.get<Row[]>(`/v1/datasets/${datasetId}/rows`,
        { version: version ?? undefined, split, limit: size, offset: rows.length }, callOptions);
      rows.push(...page);
      if (page.length < size) return rows;
    }
  }

  scorers(): Promise<Scorer[]> {
    return this.get("/v1/scorers");
  }

  async scorer(nameOrId: string): Promise<Scorer> {
    return pick(await this.scorers(), nameOrId, "scorer", "Open Scorers in AQ to see the names.");
  }

  agents(): Promise<ConnectedAgent[]> {
    return this.get("/v1/connected-agents");
  }

  async agent(name: string): Promise<ConnectedAgent> {
    const all = await this.agents();
    const found = all.filter((a) => [a.name, a.id, a.service_name].includes(name));
    if (found.length === 1) return found[0];
    if (found.length) {
      throw new AQError(`More than one connected agent is called ${name}.`, "Pass the agent ID instead.");
    }
    const names = all.map((a) => a.name).sort().join(", ") || "none";
    throw new AQError(`There is no connected agent called ${name}. Connected agents: ${names}.`,
      "Connect the agent in AQ first, or check the name.");
  }

  // ── Experiments ──────────────────────────────────────────────────────

  experiments(filters: Params = {}): Promise<Experiment[]> {
    return this.get("/v1/experiments", { limit: 200, ...filters });
  }

  experiment(experimentId: string): Promise<Experiment> {
    return this.get(`/v1/experiments/${experimentId}`);
  }

  /** Read frozen development must-pass observations. This is not release acceptance. */
  async developmentCheck(experimentId: string): Promise<DevelopmentCheck | null> {
    const exp = await this.get<Experiment>(`/v1/experiments/${experimentId}`, { development_must_pass: "true" });
    return exp.development_check ?? null;
  }

  /** The paired compare. `slices` adds the compare on each slice of these dimensions (`slice_compare`). */
  compare(
    base: string,
    candidate: string,
    options: { slices?: readonly string[]; sliceMinDifference?: number | null } = {},
  ): Promise<Comparison> {
    const slices = options.slices ?? [];
    if (!slices.length) return this.get("/v1/compare", { base, candidate });
    return this.get("/v1/compare", {
      base,
      candidate,
      slice: slices,
      slice_min_difference: options.sliceMinDifference ?? undefined,
    });
  }

  start(body: Record<string, unknown>): Promise<Experiment> {
    return this.post("/v1/experiments", body);
  }

  estimate(body: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.post("/v1/experiments/estimate", body);
  }

  tasks(agentId?: string): Promise<AgentTask[]> {
    return this.get("/v1/agent-tasks", { agent_id: agentId });
  }

  async task(nameOrId: string, where: { agentId: string; datasetId: string }): Promise<AgentTask> {
    const t = pick(await this.tasks(where.agentId), nameOrId, "task",
      "Open the agent's Overview in AQ to see its tasks.");
    if (t.agent_id !== where.agentId || t.dataset_id !== where.datasetId) {
      throw new AQError("The task does not evaluate the selected agent and dataset.",
        "Choose the task's agent and dataset. No run was started.");
    }
    if (!t.bar) {
      throw new AQError("This task has no signed bar.", "Have the owner sign a bar before running the task gate.");
    }
    return t;
  }

  async resolveTask(nameOrId: string | undefined, where: { agentId: string; datasetId?: string }): Promise<AgentTask> {
    let items = await this.tasks(where.agentId);
    if (where.datasetId) items = items.filter((t) => t.dataset_id === where.datasetId);
    let t: AgentTask;
    if (nameOrId) {
      t = pick(items, nameOrId, "task", "Open the agent's Overview in AQ to see its tasks.");
    } else if (items.length === 1) {
      t = items[0];
    } else if (!items.length) {
      throw new AQError(`This agent has no task configured${where.datasetId ? " for this dataset." : "."}`,
        "Create a task and sign its bar in AQ first.");
    } else {
      const names = items.map((i) => i.name || i.id).sort().join(", ");
      throw new AQError(`More than one task exists for this agent (${names}).`,
        "Pass --task with the task name or ID.");
    }
    if (t.agent_id !== where.agentId || (where.datasetId && t.dataset_id !== where.datasetId)) {
      throw new AQError("The task does not evaluate the selected agent and dataset.",
        "Choose the task's agent and dataset. No run was started.");
    }
    if (!t.bar) {
      throw new AQError("This task has no signed bar.", "Have the owner sign a bar before running the task gate.");
    }
    return t;
  }

  taskVerdict(experimentId: string, taskId: string): Promise<TaskVerdict> {
    return this.get(`/v1/experiments/${experimentId}/verdict`, { task_id: taskId });
  }

  upload(body: Record<string, unknown>, options: { finalCheckGrant?: string | null } = {}): Promise<Experiment> {
    const grant = resolveFinalCheckGrant(options.finalCheckGrant, { allowEnv: body.row_scope === "held_out" });
    return this.post("/v1/experiments/upload", body, grant !== null ? { finalCheckGrant: grant } : {});
  }

  cancel(experimentId: string): Promise<Experiment> {
    return this.post(`/v1/experiments/${experimentId}/cancel`, {});
  }

  /** An experiment by ID, by name, or `current` for the agent's current version. */
  async findExperiment(ref: string, where: { datasetId: string; agentId?: string | null }): Promise<Experiment> {
    if (UUID.test(ref)) {
      const exp = await this.experiment(ref);
      if (exp.dataset_id !== where.datasetId) {
        throw new AQError(`The experiment ${exp.name} ran on another dataset.`,
          "Pick an experiment that ran on the same dataset.");
      }
      return exp;
    }
    if (ref.toLowerCase() === "current") {
      const found = await this.experiments({ dataset_id: where.datasetId, agent_id: where.agentId ?? undefined,
                                             role: "current" });
      if (!found.length) {
        throw new AQError("This dataset has no current-version experiment for this agent.",
          "Run the agent as it is in AQ and mark it as the current version, or name another experiment.");
      }
      return found[0];
    }
    const found = (await this.experiments({ dataset_id: where.datasetId }))
      .filter((e) => e.name === ref && e.status === "completed");
    if (found.length > 1) {
      throw new AQError(`${found.length} completed experiments on this dataset are called ${ref}.`,
        "Use the experiment ID, or rename the duplicates in AQ.");
    }
    if (!found.length) {
      throw new AQError(`No completed experiment called ${ref} ran on this dataset.`,
        "Use an experiment ID, an exact experiment name, or current.");
    }
    return found[0];
  }

  async cancelQuietly(experimentId: string): Promise<void> {
    try {
      await this.cancel(experimentId);
    } catch (err) {
      if (!(err instanceof AQError)) throw err;
    }
  }

  /** Poll until the experiment ends. By default, a timeout or a stop on the caller's side cancels it in AQ. */
  async wait(experimentId: string, options: WaitOptions = {}): Promise<Experiment> {
    const pollMs = options.pollMs ?? 3000;
    const timeoutMs = options.timeoutMs ?? 3_600_000;
    const cancelOnInterrupt = options.cancelOnInterrupt ?? true;
    const deadline = performance.now() + timeoutMs;
    const stopped = async (): Promise<never> => {
      if (cancelOnInterrupt) await this.cancelQuietly(experimentId);
      throw new AQError(
        cancelOnInterrupt ? "Stopped. The experiment was cancelled in AQ." : "Stopped waiting for the experiment.",
        null,
        { code: "stopped" },
      );
    };
    let last: number | null = null;
    for (;;) {
      if (options.signal?.aborted) return stopped();
      const exp = await this.experiment(experimentId);
      if (TERMINAL.has(exp.status)) return exp;
      if (options.signal?.aborted) return stopped();
      const done = exp.progress?.finished ?? null;
      if (options.onProgress && done !== last) {
        options.onProgress(exp);
        last = done;
      }
      if (performance.now() >= deadline) {
        if (cancelOnInterrupt) await this.cancelQuietly(experimentId);
        const seconds = Math.floor(timeoutMs / 1000);
        throw new AQError(
          cancelOnInterrupt
            ? `The experiment did not finish within ${seconds} seconds, so it was cancelled in AQ.`
            : `The experiment did not finish within ${seconds} seconds.`,
          "Run it again with a longer timeout, or with fewer rows.",
          { code: "wait_timeout" },
        );
      }
      await this.sleep(pollMs, options.signal);
    }
  }
}

export function pick<T extends { id: string; name: string }>(items: T[], ref: string, what: string, hint: string): T {
  const exact = items.filter((i) => i.name === ref || i.id === ref);
  const loose = exact.length ? exact : items.filter((i) => i.name.toLowerCase() === ref.toLowerCase());
  if (loose.length === 1) return loose[0];
  if (loose.length > 1) throw new AQError(`More than one ${what} is called ${ref}.`, `Pass the ${what} ID instead.`);
  const names = items.map((i) => i.name).sort().join(", ") || "none";
  throw new AQError(`There is no ${what} called ${ref}. Found: ${names}.`, hint);
}
