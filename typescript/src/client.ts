/** A small client for the AQ routes the SDK and CLI use. Only a key with the right scopes works. */
import { assertSafeEndpoint, Config, FINAL_CHECK_GRANT_HEADER, getConfig, resolveFinalCheckGrant } from "./config.js";
import { AQError } from "./errors.js";
import type {
  AgentTask, Comparison, ConnectedAgent, Dataset, DevelopmentCheck, Experiment, Row, RowScope, Scorer, TaskVerdict,
} from "./types.js";
import { VERSION } from "./version.js";

export const UUID = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/;
export const TERMINAL = new Set(["completed", "stopped_budget", "failed", "cancelled", "interrupted"]);
const RETRY_AFTER_CAP_S = 30;
const MAX_TIMER_MS = 0x7fff_ffff;
const CONTROL_CHARS = /[\x00-\x1f\x7f]/;

function encodeSegment(value: string, name: string): string {
  if (typeof value !== "string" || value === "" || value === "." || value === ".." || CONTROL_CHARS.test(value)) {
    throw new AQError(`${name} must be a valid non-empty identifier.`, `Pass a valid ${name}.`);
  }
  return encodeURIComponent(value);
}

function setHeader(headers: Record<string, string>, name: string, value: string): void {
  const target = name.toLowerCase();
  for (const key of Object.keys(headers)) {
    if (key.toLowerCase() === target) delete headers[key];
  }
  headers[name] = value;
}

/** How many rows one page of `GET /v1/datasets/{id}/rows` asks for. Tests may lower it. */
export const paging = { size: 1000 };

export type FetchLike = (input: string, init: RequestInit) => Promise<Response>;
export type Sleep = (ms: number, signal?: AbortSignal) => Promise<void>;

export function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve();
    const timer = setTimeout(done, Math.min(Math.max(0, ms), MAX_TIMER_MS));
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
  signal?: AbortSignal;
  timeoutMs?: number;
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
    if (
      typeof path !== "string"
      || !path.startsWith("/")
      || path.startsWith("//")
      || path.startsWith("/\\")
      || CONTROL_CHARS.test(path)
    ) {
      throw new AQError("Request path must start with a single '/' and contain no control characters.",
        "Pass a relative API path such as '/v1/datasets'.");
    }
    const rawEndpoint = typeof this.config.endpoint === "string" ? this.config.endpoint.replace(/\/+$/, "") : "";
    assertSafeEndpoint(rawEndpoint);
    const base = new URL(rawEndpoint);
    const basePrefix = base.pathname === "/" ? "" : base.pathname.replace(/\/+$/, "");
    let resolved: URL;
    try {
      resolved = new URL(`${base.origin}${basePrefix}${path}`);
    } catch {
      throw new AQError("Request path could not be resolved against the Humax OS address.",
        "Pass a valid relative API path such as '/v1/datasets'.");
    }
    if (
      resolved.origin !== base.origin
      || (basePrefix && resolved.pathname !== basePrefix && !resolved.pathname.startsWith(`${basePrefix}/`))
    ) {
      throw new AQError("Request path escapes the configured Humax OS address.",
        "Pass a relative API path that stays within the configured endpoint.");
    }
    for (const [key, value] of Object.entries(params ?? {})) {
      if (value === undefined || value === null) continue;
      if (Array.isArray(value)) {
        for (const item of value) {
          if (item !== undefined && item !== null) resolved.searchParams.append(key, String(item));
        }
      } else {
        resolved.searchParams.append(key, String(value));
      }
    }
    return resolved.toString();
  }

  /** One call. Rate limits wait and retry. A server error retries only for reads. */
  async request<T = any>(method: string, path: string, options: RequestOptions = {}): Promise<T> {
    let attempts = 0;
    const headers: Record<string, string> = {};
    setHeader(headers, "Authorization", `Bearer ${this.config.apiKey}`);
    setHeader(headers, "User-Agent", `aq-sdk-ts/${VERSION}`);
    setHeader(headers, "Accept", "application/json");
    if (options.body !== undefined) {
      setHeader(headers, "Content-Type", "application/json");
    }
    for (const [name, value] of Object.entries(options.headers ?? {})) {
      setHeader(headers, name, value);
    }
    const grant = resolveFinalCheckGrant(options.finalCheckGrant, { allowEnv: false });
    if (grant !== null) {
      setHeader(headers, FINAL_CHECK_GRANT_HEADER, grant);
    }
    const callerSignal = options.signal;
    const reqTimeout = options.timeoutMs;
    if (reqTimeout !== undefined && (typeof reqTimeout !== "number" || !Number.isFinite(reqTimeout) || reqTimeout < 0)) {
      throw new AQError("timeoutMs must be a finite, non-negative number.", "Pass 0 or a positive number of milliseconds.");
    }
    const reqDeadline = reqTimeout !== undefined ? performance.now() + reqTimeout : null;
    const abortError = (): AQError => new AQError("The request was stopped.", null, { code: "stopped" });
    const timeoutError = (): AQError => new AQError(
      `AQ did not answer in time at ${this.config.endpoint}.`,
      "Check the address and your network, then run it again.",
      { code: "request_timeout" },
    );
    const retryWait = async (delayMs: number): Promise<void> => {
      if (callerSignal?.aborted) throw abortError();
      const left = reqDeadline === null ? delayMs : reqDeadline - performance.now();
      if (reqDeadline !== null && left <= 0) throw timeoutError();
      await this.sleep(Math.min(delayMs, left, MAX_TIMER_MS), callerSignal);
      if (callerSignal?.aborted) throw abortError();
      if (reqDeadline !== null && (performance.now() >= reqDeadline || (left <= delayMs && left <= MAX_TIMER_MS))) {
        throw timeoutError();
      }
    };
    for (;;) {
      attempts += 1;
      if (callerSignal?.aborted) throw abortError();
      const left = reqDeadline === null ? this.timeoutMs : Math.max(0, reqDeadline - performance.now());
      const boundedByDeadline = reqDeadline !== null && left <= this.timeoutMs && left <= MAX_TIMER_MS;
      const timerSignal = AbortSignal.timeout(Math.min(MAX_TIMER_MS, Math.ceil(Math.min(this.timeoutMs, left))));
      const signal = callerSignal ? AbortSignal.any([callerSignal, timerSignal]) : timerSignal;
      const checkAborted = (): void => {
        if (callerSignal?.aborted) throw abortError();
        if (timerSignal.aborted && reqDeadline !== null && (boundedByDeadline || performance.now() >= reqDeadline)) {
          throw timeoutError();
        }
      };
      let resp: Response;
      try {
        resp = await this.fetchImpl(this.url(path, options.params), {
          method,
          headers,
          body: options.body === undefined ? undefined : JSON.stringify(options.body),
          signal,
          redirect: "manual",
        });
      } catch (err) {
        if (err instanceof AQError) throw err;
        checkAborted();
        if (options.retryServerErrors && attempts < 3) {
          await retryWait(attempts * 1000);
          continue;
        }
        const kind = err instanceof Error ? (err.name === "TypeError" ? "ConnectError" : err.name) : "Error";
        throw new AQError(`AQ could not be reached at ${this.config.endpoint}: ${kind}.`,
          "Check the address and your network, then run it again.");
      }
      if (resp.status === 429 && attempts <= 5) {
        let wait = Number.parseFloat(resp.headers.get("Retry-After") ?? "10");
        if (!Number.isFinite(wait)) wait = 10;
        await retryWait(Math.min(Math.max(wait, 1), RETRY_AFTER_CAP_S) * 1000);
        continue;
      }
      if ([502, 503, 504].includes(resp.status) && options.retryServerErrors && attempts < 3) {
        await retryWait(attempts * 1000);
        continue;
      }
      if (resp.status >= 300) {
        const err = await toError(resp);
        checkAborted();
        throw err;
      }
      if (resp.status === 204) return undefined as T;
      try {
        return (await resp.json()) as T;
      } catch {
        checkAborted();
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
    const encodedId = encodeSegment(datasetId, "datasetId");
    const grant = resolveFinalCheckGrant(options.finalCheckGrant, { allowEnv: split === "held_out" });
    const callOptions: CallOptions = grant !== null ? { finalCheckGrant: grant } : {};
    const rows: Row[] = [];
    const size = paging.size;
    for (;;) {
      const page = await this.get<Row[]>(`/v1/datasets/${encodedId}/rows`,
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

  async experiment(experimentId: string, options: CallOptions = {}): Promise<Experiment> {
    return this.get(`/v1/experiments/${encodeSegment(experimentId, "experimentId")}`, {}, options);
  }

  /** Read frozen development must-pass observations. This is not release acceptance. */
  async developmentCheck(experimentId: string): Promise<DevelopmentCheck | null> {
    const exp = await this.get<Experiment>(`/v1/experiments/${encodeSegment(experimentId, "experimentId")}`, { development_must_pass: "true" });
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

  async taskVerdict(experimentId: string, taskId: string): Promise<TaskVerdict> {
    return this.get(`/v1/experiments/${encodeSegment(experimentId, "experimentId")}/verdict`, { task_id: taskId });
  }

  upload(body: Record<string, unknown>, options: { finalCheckGrant?: string | null } = {}): Promise<Experiment> {
    const grant = resolveFinalCheckGrant(options.finalCheckGrant, { allowEnv: body.row_scope === "held_out" });
    return this.post("/v1/experiments/upload", body, grant !== null ? { finalCheckGrant: grant } : {});
  }

  async cancel(experimentId: string): Promise<Experiment> {
    return this.post(`/v1/experiments/${encodeSegment(experimentId, "experimentId")}/cancel`, {});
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
    const pollMs = options.pollMs === undefined ? 3000 : options.pollMs;
    const timeoutMs = options.timeoutMs === undefined ? 3_600_000 : options.timeoutMs;
    if (typeof pollMs !== "number" || !Number.isFinite(pollMs) || pollMs < 0) {
      throw new AQError("pollMs must be a finite, non-negative number.", "Pass 0 or a positive number of milliseconds.");
    }
    if (typeof timeoutMs !== "number" || !Number.isFinite(timeoutMs) || timeoutMs < 0) {
      throw new AQError("timeoutMs must be a finite, non-negative number.", "Pass 0 or a positive number of milliseconds.");
    }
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
    const timedOut = async (): Promise<never> => {
      if (cancelOnInterrupt) await this.cancelQuietly(experimentId);
      const seconds = Math.floor(timeoutMs / 1000);
      throw new AQError(
        cancelOnInterrupt
          ? `The experiment did not finish within ${seconds} seconds, so it was cancelled in AQ.`
          : `The experiment did not finish within ${seconds} seconds.`,
        "Run it again with a longer timeout, or with fewer rows.",
        { code: "wait_timeout" },
      );
    };
    let last: number | null = null;
    for (;;) {
      if (options.signal?.aborted) return stopped();
      const remaining = Math.max(0, deadline - performance.now());
      let exp: Experiment;
      try {
        exp = await this.experiment(experimentId, { signal: options.signal, timeoutMs: remaining });
      } catch (err) {
        if (options.signal?.aborted) return stopped();
        if (err instanceof AQError && err.code === "request_timeout") return timedOut();
        throw err;
      }
      if (TERMINAL.has(exp.status)) return exp;
      if (options.signal?.aborted) return stopped();
      const done = exp.progress?.finished ?? null;
      if (options.onProgress && done !== last) {
        options.onProgress(exp);
        last = done;
      }
      if (performance.now() >= deadline) return timedOut();
      const sleepMs = Math.min(pollMs, MAX_TIMER_MS, Math.max(0, deadline - performance.now()));
      await this.sleep(sleepMs, options.signal);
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
