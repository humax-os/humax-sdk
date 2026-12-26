/**
 * Words and exit codes for a finished run. The CLI and `Eval` share them.
 *
 * Exit codes of `humax-js eval run`:
 *
 * - 0: the run is fine. With `--fail-on regression` it is not a regression.
 * - 1: the named task is below its bar, `--development-must-pass` failed, or the
 *   requested comparison gate found a regression (overall or, with `--fail-on-slice`, in a slice).
 * - 2: the command or the connection is wrong. Nothing was judged.
 * - 3: the run cannot be judged. It did not finish, it had task errors, or no
 *   rows could be compared. A run that cannot be judged never passes.
 */
import type { Config } from "./config.js";
import { safeErrorText } from "./errors.js";
import type {
  AgentTask, Comparison, DevelopmentCheck, Experiment, ScorerComparison,
  SliceCompare, SliceComparisonItem, TaskThreshold, TaskVerdict,
} from "./types.js";

export const OK = 0;
export const REGRESSION = 1;
export const USAGE = 2;
export const UNJUDGED = 3;

export const DEVELOPMENT_UNKNOWN = "Development check unknown: frozen must-pass evidence could not be verified.";
export const SLICE_RESULTS = ["improvement", "regression", "no_clear_difference", "undetectable"] as const;
export const SLICE_UNVERIFIED = "The per-slice comparison could not be verified. The slice rule cannot pass the gate.";

const VERDICT_WORDS: Record<string, string> = {
  improvement: "Improvement", regression: "Regression", no_clear_difference: "No clear difference",
};
const DECISION_WORDS: Record<string, string> = { adopt_candidate: "Adopt candidate", keep_current: "Keep current" };

function ownWord(table: Record<string, string>, key: unknown): string | undefined {
  return typeof key === "string" && Object.hasOwn(table, key) ? table[key] : undefined;
}

function finite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

const asRecord = (value: unknown): Record<string, unknown> => (plainObject(value) ? value : {});
const asArray = <T = unknown>(value: unknown): T[] => (Array.isArray(value) ? (value as T[]) : []);
const text = (value: unknown, fallback = "unknown"): string => (value === null || value === undefined ? fallback : safeErrorText(value));
const count = (value: unknown, fallback = "unknown"): string => { const n = finite(value); return n === null ? fallback : String(n); };
const formatPct = (value: unknown, digits: number): string | null => {
  const n = finite(value); const scaled = n === null ? null : finite(n * 100);
  return scaled === null ? null : `${scaled.toFixed(digits)}%`;
};

function formatG6(value: number, plus = false): string {
  const neg = Object.is(value, -0) || value < 0;
  const sign = neg ? "-" : plus ? "+" : "";
  if (value === 0) return `${sign}0`;
  const rounded = Number(Math.abs(value).toPrecision(6));
  const [mant, expStr] = rounded.toExponential(5).split("e");
  const exp = Number.parseInt(expStr, 10);
  if (exp >= -4 && exp < 6) return `${sign}${rounded}`;
  return `${sign}${mant.replace(/\.?0+$/, "")}e${exp >= 0 ? "+" : "-"}${String(Math.abs(exp)).padStart(2, "0")}`;
}

interface DecimalParts { neg: boolean; digits: string; point: number }

function parseDec(raw: string): DecimalParts {
  const m = /^([+-])?(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$/.exec(raw.trim());
  if (!m) return { neg: false, digits: "0", point: 1 };
  const intPart = m[2] ?? "";
  return { neg: m[1] === "-", digits: `${intPart}${m[3] ?? m[4] ?? ""}`, point: intPart.length + (m[5] ? Number.parseInt(m[5], 10) : 0) };
}

const decOf = (v: number): DecimalParts => parseDec(Object.is(v, -0) ? "0" : String(v));

function cmpDec(a: DecimalParts, b: DecimalParts): number {
  if (/^0+$/.test(a.digits) && /^0+$/.test(b.digits)) return 0;
  if (a.neg !== b.neg) return a.neg ? -1 : 1;
  const minRight = Math.min(a.point - a.digits.length, b.point - b.digits.length);
  const val = (d: DecimalParts) => BigInt(d.digits + "0".repeat((d.point - d.digits.length) - minRight)) * (d.neg ? -1n : 1n);
  const [va, vb] = [val(a), val(b)];
  return va < vb ? -1 : va > vb ? 1 : 0;
}

function exactDec(value: number | null | undefined): string {
  if (value === null || value === undefined) return "unknown";
  const { neg, digits, point } = decOf(value);
  const body = point <= 0 ? `0.${"0".repeat(-point)}${digits}`
    : point >= digits.length ? `${digits}${"0".repeat(point - digits.length)}`
    : `${digits.slice(0, point)}.${digits.slice(point)}`;
  const trimmed = body.replace(/^0+(?=\d)/, "");
  return `${neg && !/^0+(?:\.0+)?$/.test(trimmed) ? "-" : ""}${trimmed}`;
}

function costDec(value: number | null | undefined, up = true): string {
  if (value === null || value === undefined) return "unknown";
  const { neg, digits, point } = decOf(value);
  const shifted = point + 6;
  let whole = shifted <= 0 ? 0n : shifted >= digits.length
    ? BigInt(digits + "0".repeat(shifted - digits.length)) : BigInt(digits.slice(0, shifted));
  const rem = shifted <= 0 ? /[1-9]/.test(digits) : shifted < digits.length && /[1-9]/.test(digits.slice(shifted));
  if (rem && ((!neg && up) || (neg && !up))) whole += 1n;
  const s = whole.toString().padStart(7, "0");
  return `${neg && whole > 0n ? "-" : ""}${s.slice(0, -6)}.${s.slice(-6)}`;
}

function lowerDec(value: number, limit: number | null): string {
  const shown = costDec(value, false);
  if (limit === null || cmpDec(decOf(value), decOf(limit)) <= 0 || cmpDec(parseDec(shown), decOf(limit)) > 0) return shown;
  return exactDec(value);
}

function parseSafeHttpUrl(rawUrl: string): { hasQuery: boolean; hasFragment: boolean } | null {
  if (typeof rawUrl !== "string") return null;
  const m = /^(https?):\/\/([^/?#]*)([\s\S]*)$/i.exec(rawUrl);
  if (!m || !m[2] || m[2].includes("@") || /[\s\u0000-\u001f\\]/.test(m[2])) return null;
  try {
    const parsed = new URL(rawUrl);
    if ((parsed.protocol !== "http:" && parsed.protocol !== "https:") || !parsed.hostname) return null;
    if (parsed.username !== "" || parsed.password !== "") return null;
    const hashIdx = m[3].indexOf("#");
    const pathAndQuery = hashIdx === -1 ? m[3] : m[3].slice(0, hashIdx);
    return {
      hasQuery: pathAndQuery.includes("?") || parsed.search !== "",
      hasFragment: (hashIdx !== -1 && m[3].slice(hashIdx + 1).length > 0) || parsed.hash !== "",
    };
  } catch {
    return null;
  }
}

const URL_SAFE = new Set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-~:/?#[]@!$&'*,;=+%");
function quoteMarkdownUrl(rawUrl: string): string {
  const encoder = new TextEncoder();
  return [...rawUrl].map((ch) => URL_SAFE.has(ch) ? ch
    : [...encoder.encode(ch)].map((b) => `%${b.toString(16).toUpperCase().padStart(2, "0")}`).join("")).join("");
}

/** The comparison page in the Humax OS app, or the experiment page when there is no base. */
export function link(config: Config, candidate: Experiment, baseId: string | null | undefined): string | null {
  if (!plainObject(config) || !plainObject(candidate) || typeof config.uiUrl !== "string") return null;
  const info = parseSafeHttpUrl(config.uiUrl);
  if (!info || info.hasQuery || info.hasFragment) return null;
  const agent = typeof candidate.agent_id === "string" ? candidate.agent_id : "";
  const candId = typeof candidate.id === "string" ? candidate.id : "";
  if (!agent || !candId || (baseId != null && baseId !== "" && typeof baseId !== "string")) return null;
  try {
    const a = encodeURIComponent(agent), c = encodeURIComponent(candId);
    if (baseId) return `${config.uiUrl}/#/agents/${a}/compare?base=${encodeURIComponent(baseId)}&candidate=${c}`;
    return `${config.uiUrl}/#/agents/${a}/experiments/${c}`;
  } catch { return null; }
}

function rows(n: unknown): string {
  const v = finite(n);
  return v === null ? "unknown rows" : v === 1 ? `${v} row` : `${v} rows`;
}

function num(value: unknown): string {
  const n = finite(value); return n === null ? "unknown" : n.toFixed(2);
}

function signed(value: unknown): string {
  const n = finite(value); return n === null ? "unknown" : `${n >= 0 ? "+" : ""}${n.toFixed(2)}`;
}

function nonNegInt(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) >= 0;
}

export function isPassRateHidden(value: { purpose?: string | null; pass_rate_hidden?: boolean } | null | undefined): boolean {
  return plainObject(value) && (value.purpose === "judge_labels" || value.pass_rate_hidden === true);
}

/** Return a copy of a labelling run with pass rates, means, and development checks cleared. */
export function sanitizeHiddenExperiment(exp: Experiment, started?: Experiment | null): Experiment {
  const cleaned = (plainObject(exp) ? structuredClone(exp) : {}) as Experiment;
  if (plainObject(started) && typeof started.purpose === "string" && started.purpose && !cleaned.purpose) cleaned.purpose = started.purpose;
  cleaned.pass_rate_hidden = true;
  if (plainObject(cleaned.summary) && Array.isArray(cleaned.summary.scorers)) {
    for (const sc of cleaned.summary.scorers) { if (plainObject(sc)) { sc.pass_rate = null; sc.mean = null; } }
  }
  if ("development_check" in cleaned) cleaned.development_check = null;
  return cleaned;
}

function hiddenNotice(id: unknown): string {
  return `Uploaded judge-labels run ${text(id)} for labelling (pass rate hidden under D-035).`;
}

function taskErrors(exp: Experiment): number | null {
  const s = plainObject(exp) ? exp.summary : null;
  if (!plainObject(s) || !nonNegInt(s.target_errors) || !nonNegInt(s.timeouts)) return null;
  return s.target_errors + s.timeouts;
}

export function summaryLines(exp: Experiment): string[] {
  if (!plainObject(exp)) exp = {} as Experiment;
  if (isPassRateHidden(exp)) return [hiddenNotice(exp.id)];
  const s = asRecord(exp.summary);
  const errCount = nonNegInt(s.target_errors) && nonNegInt(s.timeouts) ? s.target_errors + s.timeouts : null;
  const lines = [`Experiment "${text(exp.name)}" ${text(exp.status)}. ${count(s.rows, "?")} rows, ` +
    `${count(s.attempts, "?")} attempts, ${errCount ?? "unknown"} task errors.`];
  const target = asRecord(exp.target);
  const ledger = asRecord(asRecord(exp.progress).http_check);
  const reqCount = Array.isArray(ledger.requests) ? ledger.requests.length : 0;
  if (target.kind === "http") {
    if (target.budget_scope === "http_judges" || target.budget_scope === "judges") {
      lines.push("The HTTP agent's own cost is not included. External task cost and billing remain unknown.");
      lines.push(`HTTP resource sends: ${reqCount} of ${count(target.request_limit)}. Budget covers judge model calls only.`);
    } else {
      lines.push("HTTP task costs cover reported model-token subtotals only, when available. Complete task cost, hosting and billing remain unknown.");
    }
  } else if (target.budget_scope === "judges") {
    lines.push("The remote agent's own cost is not included. External task cost and billing remain unknown.");
    lines.push(`Remote requests: ${reqCount} of ${count(target.request_limit)}. Budget covers judge model calls only.`);
  }
  for (const sc of asArray(s.scorers)) {
    if (!plainObject(sc)) continue;
    const ratePct = formatPct(sc.pass_rate, 0);
    const rate = ratePct === null ? "" : `, pass rate ${ratePct}`;
    const err = finite(sc.errors) ? `, ${sc.errors} scorer errors` : "";
    const na = finite(sc.not_applicable) ? `, ${sc.not_applicable} not applicable` : "";
    lines.push(`  ${text(sc.name)}: mean ${num(sc.mean)}${rate}${err}${na}`);
  }
  const planning = asRecord(asRecord(exp.progress).planning);
  if (typeof planning.text === "string" && planning.text) lines.push(planning.text);
  return lines;
}

const REPEAT_LABELS = { fixed: "Fixed", regressed: "Regressed", now_flaky: "Now flaky, read these", still_failing: "Still failing" } as const;
type RepeatKey = keyof typeof REPEAT_LABELS;
type RepeatRef = { row_id: string; scorer_id: string };
const REPEAT_KEYS = Object.keys(REPEAT_LABELS) as RepeatKey[];

function plainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The same ID forms as the Python SDK: braces, `urn:uuid:`, any hyphens, any case. Returns the canonical form. */
function refId(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const hex = value.replaceAll("urn:", "").replaceAll("uuid:", "").replace(/^[{}]+|[{}]+$/g, "").replaceAll("-", "");
  if (!/^[0-9a-fA-F]{32}$/.test(hex)) return null;
  const h = hex.toLowerCase();
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

/** Content-free display metadata, as `repeat_metadata` in the Python SDK. It cannot affect any gate or publish private text. */
function repeatMetadata(cmp: Comparison): { repeat_counts?: Record<RepeatKey, number>; repeat_changes?: Record<RepeatKey, RepeatRef[]> } {
  const counts = plainObject(cmp) ? cmp.repeat_counts : undefined;
  if (!plainObject(counts) || REPEAT_KEYS.some((k) => !Number.isSafeInteger(counts[k]) || (counts[k] as number) < 0)) return {};
  const safeCounts = Object.fromEntries(REPEAT_KEYS.map((k) => [k, counts[k] as number])) as Record<RepeatKey, number>;
  const safe = { repeat_counts: safeCounts };
  const lists = cmp.repeat_changes;
  if (!plainObject(lists)) return safe;
  const refs = {} as Record<RepeatKey, RepeatRef[]>;
  for (const key of REPEAT_KEYS) {
    const items = lists[key];
    if (!Array.isArray(items) || items.length !== safeCounts[key]) return safe;
    const projected: RepeatRef[] = [];
    const seen = new Set<string>();
    for (const item of items) {
      if (!plainObject(item)) return safe;
      const rowId = refId(item.row_id), scorerId = refId(item.scorer_id);
      if (rowId === null || scorerId === null || seen.has(`${rowId} ${scorerId}`)) return safe;
      seen.add(`${rowId} ${scorerId}`);
      projected.push({ row_id: rowId, scorer_id: scorerId });
    }
    refs[key] = projected;
  }
  return { ...safe, repeat_changes: refs };
}

export function repeatLines(cmp: Comparison): string[] {
  const value = repeatMetadata(cmp);
  const counts = value.repeat_counts;
  if (counts === undefined) return ["Repeat change lists unavailable for this report."];
  const lines = ["Question/check changes (display only; lists can overlap):"];
  for (const key of REPEAT_KEYS) {
    lines.push(`${REPEAT_LABELS[key]}: ${counts[key]}.`);
    for (const item of (value.repeat_changes?.[key] ?? []).slice(0, 10)) {
      lines.push(`  Question ${item.row_id} · check ${item.scorer_id}.`);
    }
    if (counts[key] > 10 && value.repeat_changes !== undefined) {
      lines.push("  First 10 shown; open the comparison for the full list.");
    }
  }
  if (value.repeat_changes === undefined) lines.push("Question details unavailable.");
  lines.push("One attempt cannot show flakiness. The check gate still uses the paired verdict.");
  return lines;
}

const BOUND_METHODS: Record<string, string> = {
  "bonferroni-clopper-pearson-discordance": "Paired-difference confidence bounds",
  "bootstrap-percentile-paired-difference": "Descriptive paired-difference bounds",
};

function boundsLine(sc: ScorerComparison): string {
  const interval = plainObject(sc.interval) ? sc.interval : {};
  let lower = finite(interval.lower), upper = finite(interval.upper);
  if (lower !== null && upper !== null && lower > upper) lower = upper = null;
  const method = typeof interval.method === "string" && Object.hasOwn(BOUND_METHODS, interval.method)
    ? interval.method : "unknown";
  const fmtBound = (v: number | null): string => (v === null ? "unknown" : formatG6(v, true));
  const fmtAlpha = (v: unknown): string => { const n = finite(v); return n !== null && n > 0 && n < 1 ? formatG6(n) : "unknown"; };
  return `  ${text(sc.name)}: ${ownWord(BOUND_METHODS, method) ?? "Paired-difference bounds"} (candidate minus baseline): `
    + `lower ${fmtBound(lower)}, upper ${fmtBound(upper)}, method ${method}, `
    + `lower one-sided alpha ${fmtAlpha(interval.alpha)}, upper one-sided alpha ${fmtAlpha(sc.alpha_regression)}.`;
}

export function compareLines(cmp: Comparison, options: { withRepeat?: boolean } = {}): string[] {
  if (!plainObject(cmp)) return ["Comparison unavailable."];
  const base = asRecord(cmp.base);
  const lines = [`Compared with "${text(base.name)}" on ${count(cmp.matched_rows)} matched rows: ` +
    `${ownWord(VERDICT_WORDS, cmp.verdict) ?? text(cmp.verdict)}. ${ownWord(DECISION_WORDS, cmp.decision) ?? text(cmp.decision)}.`];
  if (options.withRepeat ?? true) lines.push(...repeatLines(cmp));
  for (const side of ["base", "candidate"] as const) {
    const scope = asRecord(asRecord(cmp[side]).target).budget_scope;
    if (scope === "http_judges") {
      lines.push(`${side === "base" ? "Base" : "Candidate"} HTTP check: The HTTP agent's own cost is not included. ` +
        "Its budget covers judge model calls only. External task billing remains unknown.");
    } else if (scope === "judges") {
      lines.push(`${side === "base" ? "Base" : "Candidate"} judge-only check: The remote agent's own cost is not included. ` +
        "Its budget covers judge model calls only. External task billing remains unknown.");
    }
  }
  if (typeof cmp.note === "string" && cmp.note) lines.push(`  ${cmp.note}`);
  for (const sc of asArray<ScorerComparison>(cmp.scorers)) {
    if (!plainObject(sc)) continue;
    if (sc.status !== "compared") {
      lines.push(`  ${text(sc.name)}: not compared. ${text(sc.note, "")}`.trimEnd());
      continue;
    }
    lines.push(`  ${text(sc.name)}: ${num(sc.base_mean)} to ${num(sc.candidate_mean)} ` +
      `(${signed(sc.difference)}), better on ${rows(sc.improved)}, worse on ${count(sc.regressed)}. ` +
      `${ownWord(VERDICT_WORDS, sc.verdict) ?? text(sc.verdict)}.`);
    if ("unchanged" in sc && sc.unchanged !== undefined) {
      lines.push(`  ${text(sc.name)}: ${count(sc.unchanged)} same, ${count(sc.excluded ?? 0)} excluded.`);
    }
    lines.push(boundsLine(sc));
  }
  return lines;
}

export interface Outcome {
  code: number;
  reason: string | null;
}

/** `words` when the server says that only the number of questions keeps this result below, else nothing. */
const shortOfQuestions = (part: { status?: unknown; too_few_questions?: unknown }, words: string): string =>
  part.status === "below" && part.too_few_questions === true ? words : "";

/** Use the server's task verdict; never derive a second bar or confidence bound. */
export function taskOutcome(exp: Experiment, verdict: TaskVerdict | null | undefined, error?: string | null): Outcome {
  if (!plainObject(exp) || typeof exp.id !== "string" || !plainObject(verdict) || verdict.experiment_id !== exp.id
      || !Number.isSafeInteger(verdict.bar_version) || verdict.bar_version < 1
      || !["meets", "below", "unknown", "not_evaluable"].includes(verdict.status)) {
    return { code: UNJUDGED, reason: `The candidate's task verdict could not be verified. ${error ?? ""}`.trim() };
  }
  const acceptanceReason = verdict.acceptance_reason;
  if (acceptanceReason === "commit_mismatch") {
    const recorded = typeof verdict.commit_sha === "string" ? verdict.commit_sha.trim() : "";
    const requested = typeof verdict.requested_commit_sha === "string" ? verdict.requested_commit_sha.trim() : "";
    if (recorded && requested) {
      return { code: UNJUDGED, reason: `The experiment ran on commit ${recorded}, which does not match --commit ${requested}.` };
    }
    return { code: UNJUDGED, reason: "The experiment's recorded commit SHA does not match the requested --commit." };
  }
  if (acceptanceReason === "commit_unbound") {
    const requested = typeof verdict.requested_commit_sha === "string" ? verdict.requested_commit_sha.trim() : "";
    if (requested) {
      return { code: UNJUDGED, reason: `The experiment has no recorded commit SHA, so it cannot be verified against --commit ${requested}.` };
    }
    return { code: UNJUDGED, reason: "The experiment has no recorded commit SHA, so it cannot be verified against --commit." };
  }
  if (verdict.status === "below") {
    return { code: REGRESSION, reason: `The candidate is below the task's signed bar version ${verdict.bar_version}`
      + `${shortOfQuestions(verdict, ": not enough questions to confirm it")}.` };
  }
  const waiting = verdict.adopt_waits_for;
  if (waiting !== undefined && waiting !== null && !Array.isArray(waiting)) {
    return { code: UNJUDGED, reason: "Judge validation status could not be verified; the task verdict cannot pass the gate." };
  }
  if (Array.isArray(waiting) && waiting.length > 0) {
    return { code: UNJUDGED, reason: "Judge validation is pending or failed; the task verdict cannot pass the gate." };
  }
  if (verdict.acceptance_reason === "held_out_required") {
    return {
      code: UNJUDGED,
      reason: "This run did not use Final check (held-out) rows. An API key can run Practice rows to block a "
        + "failing change, but cannot pass a task bar for a run it starts. Run a Final check in Humax OS "
        + "and pass gate --experiment to gate on that run.",
    };
  }
  if (verdict.adoptable === false) {
    return { code: UNJUDGED, reason: "The candidate is not adoptable under the task's signed bar." };
  }
  const thresholds = verdict.thresholds;
  const requirements = verdict.requirements ?? [];
  const slices = verdict.slices ?? [];
  const worst = verdict.worst_slice;
  if (verdict.status !== "meets" || !Array.isArray(thresholds) || !thresholds.length
      || thresholds.some((t) => !plainObject(t) || t.status !== "meets"
        || (t.metric === "must_pass" && (t.failures !== 0 || t.must_pass_status !== "meets" || t.paired_quality_status !== "meets")))
      || !Array.isArray(requirements) || requirements.some((r) => !plainObject(r) || r.status !== "meets")
      || (verdict.slice_metadata_status ?? "valid") !== "valid"
      || !Array.isArray(slices) || slices.some((s) => !plainObject(s) || s.status !== "meets")
      || (worst !== undefined && worst !== null && (!plainObject(worst) || worst.status !== "meets"))
      || Boolean(verdict.acceptance_reason)) {
    return { code: UNJUDGED, reason: "The candidate's task acceptance is unresolved. Its task verdict cannot pass the gate." };
  }
  return { code: OK, reason: null };
}

function ceilingTiming(evidence: Record<string, unknown>): string {
  const requests = evidence.cost_requests_before_ceiling;
  if (!Number.isSafeInteger(evidence.cost_runs_before_ceiling)) return "";
  if (requests === true) return "; set after cost was already stored for this agent in its requests";
  if (requests === false) {
    return "; no saved test and no stored request of this agent had shown a cost when it was set "
      + "(Playground tries and removed tests or requests were not counted)";
  }
  return "; no saved test of this agent had shown a cost when it was set "
    + "(Playground tries, live requests and removed tests were not counted)";
}

function resourceObservation(t: TaskThreshold): [string, string[]] {
  const cost = t.metric !== "latency_p95_ms";
  const evidence = plainObject(t.resource_bound) ? t.resource_bound : {};
  const lower = cost && (t.cost_is_lower_bound === true || t.cost_status === "partial" || t.cost_status === "unknown");
  const observed = finite(t.observed), limit = finite(t.value);
  let shown = cost ? (lower && observed !== null ? lowerDec(observed, limit) : costDec(observed)) : exactDec(observed);
  shown += lower && observed !== null ? " known lower bound" : " observed";
  const bound = evidence.eligible === true ? finite(t.bound) : null;
  if (bound !== null) shown += `, upper bound ${cost ? costDec(bound) : exactDec(bound)}`;
  const notes: string[] = [];
  const ceiling = evidence.cost_ceiling_usd;
  if (cost && bound !== null && typeof ceiling === "string") {
    const scopes = Array.isArray(evidence.cost_scopes) ? evidence.cost_scopes : [];
    notes.push(
      `holds only if no question can cost more than ${ceiling}; a declared ceiling, not checked by Humax OS`
      + ceilingTiming(evidence)
      + (scopes.includes("model_tokens") ? "; cost is the model usage the agent itself reported, with cache tokens not priced" : ""),
    );
  }
  return [`${shown}; bar: ≤ ${exactDec(limit)}`, notes];
}

const THRESHOLD_METRIC_NAMES: Record<string, string> = {
  quality: "Quality", completion: "Completion", must_pass: "Must-pass cases",
  latency_p95_ms: "Latency p95 (ms)", cost_per_row_usd: "Historical cost per attempted row (USD)",
  cost_per_correct_task_usd: "Cost per fully correct task (USD)",
};

function taskMeasurementLines(v: Partial<TaskVerdict>): string[] {
  const lines: string[] = [];
  const pct = (value: unknown): string => formatPct(value, 1) ?? "unknown";
  for (const t of asArray<TaskThreshold>(v.thresholds)) {
    if (!plainObject(t)) continue;
    const baseName = ownWord(THRESHOLD_METRIC_NAMES, t.metric);
    if (!baseName) continue;
    const label = `${baseName}${t.category ? ` · ${safeErrorText(t.category)}` : ""}${t.scorer ? ` · ${safeErrorText(t.scorer)}` : ""}`;
    let observation: string;
    let notes: string[] = [];
    if (t.metric === "must_pass") {
      const unresolved = finite(t.unresolved);
      const uncat = finite(t.uncategorized_cases);
      const undecl = finite(t.undeclared_category_cases);
      observation = `${count(t.failures)} failures in ${count(t.cases)} cases, `
        + `failure rate up to ${pct(t.bound)}; bar: 0 failures`
        + (unresolved ? `; ${unresolved} unresolved` : "")
        + (uncat ? `; ${uncat} uncategorized must-pass cases` : "")
        + (undecl ? `; ${undecl} must-pass cases in undeclared categories` : "")
        + `; must-pass half: ${text(t.must_pass_status)}; paired answerable half: ${text(t.paired_quality_status)}`;
    } else if (t.metric === "quality" || t.metric === "completion") {
      observation = `${pct(t.observed)} of ${count(t.cases)} rows, ${pct(t.bound)} lower bound; bar: ≥ ${pct(t.value)}`;
    } else {
      [observation, notes] = resourceObservation(t);
    }
    lines.push(`  ${label}: ${observation}. ${text(t.status)}${shortOfQuestions(t, ", not enough questions")}.`);
    if (t.metric === "latency_p95_ms" || t.metric === "cost_per_row_usd" || t.metric === "cost_per_correct_task_usd") {
      for (const note of notes) lines.push(`    ${note}`);
    }
    if (t.reason) lines.push(`    ${safeErrorText(t.reason).replaceAll("_", " ")}`);
  }
  if (v.acceptance_reason) lines.push(`  Acceptance unresolved: ${safeErrorText(v.acceptance_reason).replaceAll("_", " ")}.`);
  for (const r of asArray(v.requirements)) {
    if (plainObject(r) && r.status !== "meets") lines.push(`  Acceptance requirement ${text(r.code)}: ${text(r.status)}.`);
  }
  for (const w of Array.isArray(v.adopt_waits_for) ? v.adopt_waits_for : []) {
    if (plainObject(w)) {
      lines.push(`  Judge validation hold (${text(w.name ?? w.scorer_name ?? w.scorer_id, "judge")}): `
        + `${text(w.reason ?? w.status ?? w.stage, "validation required")}.`);
    }
  }
  return lines;
}

export function taskLines(task: Pick<AgentTask, "id" | "name">, verdict: TaskVerdict | null | undefined): string[] {
  const t = asRecord(task), v = plainObject(verdict) ? verdict : ({} as Partial<TaskVerdict>);
  const lines = [
    `Task "${text(t.name)}" (${text(t.id)}): ${text(v.status)}${shortOfQuestions(v, ", not enough questions")}. `
      + `Signed bar version ${count(v.bar_version)}.`,
    ...taskMeasurementLines(v),
  ];
  if ("slice_metadata_status" in v && v.slice_metadata_status !== undefined) lines.push(`  Slice metadata: ${text(v.slice_metadata_status)}.`);
  if (plainObject(v.worst_slice)) {
    const w = v.worst_slice;
    lines.push(`  Worst required slice: ${text(w.dimension)}=${text(w.value)} (${text(w.status)}).`);
  }
  for (const s of asArray(v.slices)) {
    if (!plainObject(s) || s.status === "meets") continue;
    lines.push(`  Required slice ${text(s.dimension)}=${text(s.value)}: ${text(s.status)}${shortOfQuestions(s, ", not enough questions")}, ${count(s.cases)} cases.`);
    for (const line of taskMeasurementLines(s as Partial<TaskVerdict>)) lines.push(`  ${line}`);
    if (s.reason) lines.push(`    ${safeErrorText(s.reason).replaceAll("_", " ")}.`);
  }
  return lines;
}

const sliceName = (s: SliceComparisonItem): string => `${text(s.dimension)}=${text(s.value, "(no tag)")}`;

function sliceVerdict(scorers: unknown[]): string | null {
  if (scorers.some((sc) => !plainObject(sc) || typeof sc.verdict !== "string" || !Object.hasOwn(VERDICT_WORDS, sc.verdict))) return null;
  const verdicts = new Set((scorers as ScorerComparison[]).filter((sc) => sc.status === "compared").map((sc) => sc.verdict));
  if (!verdicts.size) return null;
  return verdicts.has("regression") ? "regression" : verdicts.has("improvement") ? "improvement" : "no_clear_difference";
}

function drivenByNames(names: Map<unknown, unknown>, drivenBy: unknown): string {
  return Array.isArray(drivenBy) && drivenBy.length
    ? drivenBy.map((id) => safeErrorText(names.get(id) ?? id)).join(", ") : "a scorer";
}

/**
 * The per-slice rule from the server's per-slice compare. Never derive a second bound.
 *
 * A regression in a slice the compare could test exits 1. A slice too small to tell is never a pass or a fail.
 * A missing, malformed or inconsistent result, or a dimension no compared row is tagged with, exits 3.
 */
export function sliceOutcome(cmp: Comparison | null | undefined, dimensions: readonly string[], minDifference: number | null = null): Outcome {
  const unverified: Outcome = { code: UNJUDGED, reason: SLICE_UNVERIFIED };
  const sc = plainObject(cmp) ? cmp.slice_compare : null;
  if (!plainObject(sc) || !Array.isArray(sc.dimensions) || sc.dimensions.length !== dimensions.length
      || sc.dimensions.some((d, i) => d !== dimensions[i]) || (sc.min_difference ?? null) !== (minDifference ?? null)) {
    return unverified;
  }
  const missing = "missing_dimensions" in sc ? sc.missing_dimensions : [];
  const slices = sc.slices;
  if (!Array.isArray(missing) || missing.some((d) => typeof d !== "string" || !dimensions.includes(d))
      || !Array.isArray(slices) || (!slices.length && missing.length !== dimensions.length)) {
    return unverified;
  }
  for (const s of slices) {
    const drivenBy = plainObject(s) && "driven_by" in s ? s.driven_by : [];
    if (!plainObject(s) || typeof s.dimension !== "string" || !dimensions.includes(s.dimension)
        || (missing as unknown[]).includes(s.dimension) || typeof s.result !== "string"
        || !(SLICE_RESULTS as readonly string[]).includes(s.result)
        || !Number.isSafeInteger(s.rows) || (s.rows as number) < 1 || !Array.isArray(s.scorers) || !Array.isArray(drivenBy)
        || (s.result === "undetectable") !== (s.scorers.length === 0)
        || (s.result !== "undetectable" && sliceVerdict(s.scorers) !== s.result)) {
      return unverified;
    }
  }
  const typedSlices = slices as SliceComparisonItem[];
  if (dimensions.some((d) => !(missing as unknown[]).includes(d) && !typedSlices.some((s) => s.dimension === d))) return unverified;
  if (missing.length) {
    return { code: UNJUDGED, reason: `No compared row has a tag for ${missing.join(", ")}, so the slice rule cannot be checked.` };
  }
  if (sc.slice_metadata_status !== "valid") {
    return { code: UNJUDGED, reason: "Some compared rows have slice tags that are not valid, so the slice rule cannot be checked." };
  }
  const regressed = typedSlices.filter((s) => s.result === "regression");
  if (regressed.length) {
    const names = new Map(asArray(cmp?.scorers).filter(plainObject).map((x) => [x.scorer_id, x.name]));
    const parts = regressed.map((s) => `${sliceName(s)} on ${drivenByNames(names, s.driven_by)}`);
    return { code: REGRESSION, reason: `Regression in slice ${parts.join(" and in slice ")}.` };
  }
  return { code: OK, reason: null };
}

/** Each slice with its result and N, from the server's per-slice compare. */
export function sliceLines(cmp: Comparison | null | undefined, dimensions: readonly string[]): string[] {
  const lines = [`Slice rule: a regression in any slice of ${asArray(dimensions).map((d) => text(d)).join(", ")} fails the check.`];
  const sc = plainObject(cmp) ? (cmp.slice_compare as SliceCompare | null | undefined) : null;
  const slices = plainObject(sc) ? sc.slices : null;
  if (!Array.isArray(slices)) return [...lines, "Slice results unavailable."];
  const fmt = (value: unknown): string => { const n = finite(value); return n === null ? "unknown" : formatG6(n); };
  lines.push(
    `${count(sc!.tested)} of ${slices.length} slices tested. An improvement in a slice needs each `
    + `scorer's evidence at ${fmt(sc!.alpha_improvement)} per side (the alpha split over `
    + `${count(sc!.comparisons)} comparisons: scorers times tested slices). `
    + `A regression needs ${fmt(sc!.alpha_regression)} per side.`,
  );
  const wanted = finite(sc!.min_difference);
  const share = formatPct(sc!.discordance, 0);
  const where = sc!.discordance_source === "last_compare" ? "as in the last compare of the current version" : "the default";
  lines.push(
    `Slices that cannot show ${wanted !== null ? `a difference of ${formatG6(wanted)}` : "a clear difference"} are too small to tell. `
    + `They are never a pass or a fail. The limits assume that the two versions disagree on `
    + `${share === null ? "an unknown share" : share} of rows, ${where}.`,
  );
  const names = new Map(asArray(cmp?.scorers).filter(plainObject).map((x) => [x.scorer_id, x.name]));
  for (const s of slices) {
    if (!plainObject(s)) continue;
    const item = s as SliceComparisonItem;
    const n = `N=${count(item.rows)} rows${finite(item.clusters) ? ` in ${item.clusters} clusters` : ""}`;
    let words: string;
    if (item.result === "undetectable") {
      const visible = finite(item.min_difference);
      words = visible === null ? "Too small to tell, cannot show a clear difference"
        : `Too small to tell, can only show a difference of about ${visible.toFixed(2)} or more`;
    } else if (item.result === "regression") {
      words = `Regression on ${drivenByNames(names, item.driven_by)}`;
    } else {
      words = ownWord(VERDICT_WORDS, item.result) ?? "unknown";
    }
    lines.push(`  ${sliceName(item)}: ${words}. ${n}.`);
    for (const x of asArray(item.scorers)) {
      if (plainObject(x) && x.status === "compared") {
        lines.push(`    ${text(x.name)}: better on ${rows(x.improved ?? 0)}, worse on ${count(x.regressed ?? 0)}, ${count(x.unchanged ?? 0)} same.`);
      }
    }
  }
  for (const d of asArray(sc!.missing_dimensions)) lines.push(`  ${text(d)}: no compared row has a tag.`);
  return lines;
}

/** Validate server observations. Never derive a second release bar or confidence bound. */
export function developmentOutcome(exp: Experiment, check: DevelopmentCheck | null | undefined): Outcome {
  const unverified: Outcome = { code: UNJUDGED, reason: DEVELOPMENT_UNKNOWN };
  if (!plainObject(exp) || typeof exp.id !== "string" || !plainObject(check) || check.kind !== "development_must_pass" || check.release_acceptance !== false
      || check.row_scope !== "development" || asRecord(exp.progress).row_scope !== "development" || check.experiment_id !== exp.id
      || (["dataset_id", "dataset_version_id", "dataset_version", "repeats"] as const).some(
        (k) => exp[k] === undefined || exp[k] === null || check[k] !== exp[k],
      )
      || !Number.isSafeInteger(check.dataset_version) || check.dataset_version < 1
      || !Number.isSafeInteger(check.repeats) || check.repeats < 1
      || (check.reason !== undefined && check.reason !== null)
      || !(["dataset_rows", "cases", "failures", "unresolved"] as const).every((k) => nonNegInt(check[k]))) {
    return unverified;
  }
  const { dataset_rows: dsRows, cases: n, failures: failed, unresolved: unknown } = check;
  if (!n || n > dsRows || failed > n || unknown > n) return unverified;
  for (const [key, count] of [["failed_rows", failed], ["unknown_rows", unknown]] as const) {
    const values = check[key];
    if (!Array.isArray(values) || values.length !== count
        || values.some((v) => !Number.isSafeInteger(v) || v <= 0 || v > dsRows) || new Set(values).size !== count) {
      return unverified;
    }
  }
  const expected = failed ? "failed" : unknown ? "unknown" : "passed";
  const specs = exp.scorers, obs = check.scorers;
  if (check.status !== expected || !Array.isArray(specs) || !specs.length || !Array.isArray(obs) || obs.length !== specs.length
      || specs.some((s) => !plainObject(s) || typeof s.id !== "string")) return unverified;
  const specIds = new Set(specs.map((s) => s.id));
  if (specIds.size !== specs.length || obs.some((s) => !plainObject(s) || typeof s.scorer_id !== "string"
      || !Number.isSafeInteger(s.cases) || s.cases !== n || !nonNegInt(s.failures) || s.failures > n
      || !nonNegInt(s.unresolved) || s.unresolved > n)) return unverified;
  const obsIds = new Set(obs.map((s) => s.scorer_id));
  if (obsIds.size !== obs.length || [...obsIds].some((id) => !specIds.has(id))) return unverified;
  const sum = (fn: (s: typeof obs[number]) => number) => obs.reduce((acc, s) => acc + fn(s), 0);
  if (failed < Math.max(...obs.map((s) => s.failures)) || failed > sum((s) => s.failures)
      || unknown < Math.max(...obs.map((s) => s.unresolved)) || unknown > sum((s) => s.unresolved)) return unverified;
  for (const observed of [check, ...obs]) {
    const bound = finite(observed.bound);
    if (observed.unresolved ? bound !== null : (bound === null || bound < 0 || bound > 1)) return unverified;
  }
  if (failed) return { code: REGRESSION, reason: `Development check failed: ${failed} of ${n} must-pass cases failed.` };
  if (unknown) return { code: UNJUDGED, reason: `Development check unknown: ${unknown} of ${n} must-pass cases could not be scored.` };
  return { code: OK, reason: null };
}

export interface ReportResult {
  exit_code: number;
  reason?: string | null;
  verdict?: string | null;
  experiment?: Experiment | null;
  compare?: Comparison | null;
  link?: string | null;
  task?: (Pick<AgentTask, "id" | "name"> & { agent_id?: string | null; dataset_id?: string | null }) | null;
  task_verdict?: TaskVerdict | null;
  development_must_pass?: boolean;
  development_check?: DevelopmentCheck | null;
  slice_rule?: { dimensions: string[]; min_difference: number | null } | null;
  cost_note?: string;
  purpose?: string | null;
  pass_rate_hidden?: boolean;
}

/** Fixed wording and numeric ordinals only. Never render case content or private labels. */
export function developmentLines(result: ReportResult): string[] {
  if (!plainObject(result)) result = { exit_code: UNJUDGED };
  const check = result.development_check;
  const { code: checked, reason } = developmentOutcome(asRecord(result.experiment) as Experiment, check);
  const lines = ["## Humax OS development check", "Development only. Not release acceptance."];
  if (checked !== OK) {
    lines.push(reason ?? DEVELOPMENT_UNKNOWN);
  } else {
    lines.push(`Development must-pass condition passed: all ${check!.cases} cases passed.`);
    if (result.exit_code !== OK) lines.push("Development check did not pass the other existing check controls.");
  }
  if (plainObject(check) && reason !== DEVELOPMENT_UNKNOWN) {
    for (const [key, label] of [["failed_rows", "Failed must-pass rows"], ["unknown_rows", "Unknown must-pass rows"]] as const) {
      const values = Array.isArray(check[key]) ? check[key] : [];
      lines.push(`${label}: ${values.length ? values.map(String).join(", ") : "none"}.`);
    }
    lines.push(`Row numbers refer to frozen dataset version ${check.dataset_version}.`);
    const bound = finite(check.bound);
    lines.push(`Must-pass failure-rate upper bound: ${bound !== null ? `${formatG6(bound)}.` : "unknown."}`);
  }
  const cmp = result.compare;
  const verdict = plainObject(cmp) ? ownWord(VERDICT_WORDS, cmp.verdict) ?? "unknown" : "unknown";
  lines.push(`Statistical result: ${verdict}.`);
  return lines;
}

const ANSI_RE = /\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]|\x1b/g;

function escapeMarkdown(value: unknown): string {
  const htmlEscaped = safeErrorText(value).replace(ANSI_RE, "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#x27;").replaceAll("@", "&#64;");
  return htmlEscaped.replace(/([\\`*_{}\[\]<>#|~])/g, "\\$1").replace(/\r\n|[\r\n]/g, " ");
}

/** Render only aggregate report fields. Never include row inputs, outputs, keys or target settings. */
export function prSummary(result: ReportResult): string {
  if (!plainObject(result)) return "## Humax OS evaluation\n\nResult: not judged.\n";
  if (isPassRateHidden(result) || isPassRateHidden(result.experiment)) {
    const lines = [
      "## Humax OS evaluation",
      result.exit_code === OK ? "Evaluation completed." : "Result: not judged.",
      escapeMarkdown(hiddenNotice(plainObject(result.experiment) ? result.experiment.id : null)),
    ];
    if (typeof result.reason === "string" && result.reason) lines.push(escapeMarkdown(result.reason));
    return `${lines.join("\n\n")}\n`;
  }
  if (result.development_must_pass === true) return `${developmentLines(result).join("\n\n")}\n`;
  const code = result.exit_code;
  const exp = plainObject(result.experiment) ? result.experiment : null;
  const cmp = plainObject(result.compare) ? result.compare : null;
  const task = plainObject(result.task) ? result.task : null;
  const lines = ["## Humax OS evaluation"];
  if (code === REGRESSION) {
    lines.push(plainObject(result.task_verdict) && result.task_verdict.status === "below"
      ? `Result: below the task bar${shortOfQuestions(result.task_verdict, ", not enough questions")}.` : "Result: regression.");
  } else if (code !== OK) {
    lines.push("Result: not judged.");
  } else if (task !== null) {
    lines.push("Result: meets the task bar.");
  } else if (cmp !== null) {
    const verdict = ownWord(VERDICT_WORDS, cmp.verdict) ?? escapeMarkdown(text(cmp.verdict));
    lines.push(`Result: ${verdict}.`);
  } else {
    lines.push("Evaluation completed; no comparison verdict.");
  }
  if (cmp) for (const l of repeatLines(cmp)) lines.push(escapeMarkdown(l));
  if (exp) {
    for (const l of summaryLines(exp)) lines.push(escapeMarkdown(l));
    const commit = asRecord(exp.target).commit_sha;
    if (typeof commit === "string" && commit) lines.push(`Caller-declared commit: ${escapeMarkdown(commit)}. Deployment identity is not attested.`);
  }
  if (cmp) for (const l of compareLines(cmp, { withRepeat: false })) lines.push(escapeMarkdown(l));
  if (task) for (const l of taskLines(task, result.task_verdict)) lines.push(escapeMarkdown(l));
  if (plainObject(result.slice_rule) && Array.isArray(result.slice_rule.dimensions)) {
    for (const l of sliceLines(cmp, result.slice_rule.dimensions)) lines.push(escapeMarkdown(l));
  }
  if (typeof result.reason === "string" && result.reason) lines.push(escapeMarkdown(result.reason));
  if (typeof result.link === "string") {
    const info = parseSafeHttpUrl(result.link);
    if (info && !info.hasQuery) lines.push(`[Open evaluation](${quoteMarkdownUrl(result.link)})`);
  }
  return `${lines.join("\n\n")}\n`;
}

const XML_ILLEGAL_RE = /[\x00-\x08\x0B\x0C\x0E-\x1F\uFFFE\uFFFF]|[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g;

function xmlEscape(value: unknown): string {
  return safeErrorText(value).replace(XML_ILLEGAL_RE, "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

/** Render a clean, valid JUnit XML report with per-threshold testcases for CI systems. */
export function junitXml(result: {
  exit_code: number;
  reason?: string | null;
  experiment?: Experiment | null;
  task?: (Pick<AgentTask, "id" | "name"> & { agent_id?: string | null; dataset_id?: string | null }) | null;
  task_verdict?: TaskVerdict | null;
  purpose?: string | null;
  pass_rate_hidden?: boolean;
}): string {
  if (!plainObject(result)) result = { exit_code: UNJUDGED };
  const task = plainObject(result.task) ? result.task : null;
  const verdict = plainObject(result.task_verdict) ? result.task_verdict : null;
  const exp = plainObject(result.experiment) ? result.experiment : null;
  const reason = typeof result.reason === "string" ? result.reason : null;
  const hidden = isPassRateHidden(result) || isPassRateHidden(exp);
  const taskName = typeof task?.name === "string" ? task.name : typeof exp?.name === "string" ? exp.name : "humax-gate";
  const barVer = finite(verdict?.bar_version);
  const suiteName = !hidden && barVer !== null ? `${taskName} (bar v${barVer})` : taskName;
  const classname = `humax.task.${typeof task?.id === "string" ? task.id : typeof exp?.id === "string" ? exp.id : "gate"}`;

  type Case = { name: string; kind?: "failure" | "error"; type?: string; message?: string };
  const cases: Case[] = [];

  if (!hidden) {
    for (const [idx, t] of asArray(verdict?.thresholds).entries()) {
      if (!plainObject(t)) continue;
      const parts = [typeof t.metric === "string" && t.metric ? t.metric : `threshold_${idx + 1}`];
      if (t.category) parts.push(safeErrorText(t.category));
      if (t.scorer) parts.push(safeErrorText(t.scorer));
      else if (t.scorer_id) parts.push(safeErrorText(t.scorer_id));
      const name = parts.join(" · ");
      const detail = `status=${text(t.status)}, observed=${count(t.observed)}, bound=${count(t.bound)}, bar=${count(t.value)}`
        + (t.reason ? `, reason=${safeErrorText(t.reason)}` : "");
      const mustPassFailed = t.metric === "must_pass"
        && (t.failures !== 0 || t.must_pass_status !== "meets" || t.paired_quality_status !== "meets");
      if (t.status === "meets" && !mustPassFailed) {
        cases.push({ name });
      } else if (t.status === "below") {
        cases.push({ name, kind: "failure", type: "below_bar", message: detail });
      } else {
        cases.push({ name, kind: "error", type: "unresolved", message: detail });
      }
    }

    for (const r of asArray(verdict?.requirements)) {
      if (!plainObject(r)) continue;
      const reqName = `requirement · ${text(r.code)}`;
      if (r.status === "meets") cases.push({ name: reqName });
      else cases.push({ name: reqName, kind: "error", type: "requirement_unmet", message: safeErrorText(r.issue ?? `status=${text(r.status)}`) });
    }

    for (const w of asArray(verdict?.adopt_waits_for)) {
      if (!plainObject(w)) continue;
      const label = safeErrorText(w.name ?? w.scorer_name ?? w.scorer_id ?? "judge");
      const why = safeErrorText(w.reason ?? w.status ?? w.stage ?? "judge validation required");
      cases.push({ name: `judge_validation · ${label}`, kind: "error", type: "judge_validation_hold", message: why });
    }

    if (verdict?.acceptance_reason) {
      cases.push({ name: "acceptance", kind: "error", type: "acceptance_unresolved", message: safeErrorText(verdict.acceptance_reason) });
    }

    for (const s of asArray(verdict?.slices)) {
      if (!plainObject(s) || s.status === "meets") continue;
      const sName = `slice · ${text(s.dimension)}=${safeErrorText(s.value ?? "unknown")}`;
      const kind = s.status === "below" ? "failure" : "error";
      cases.push({ name: sName, kind, type: `slice_${text(s.status)}`, message: safeErrorText(s.reason ?? `status=${text(s.status)}, cases=${count(s.cases)}`) });
    }
  }

  if (!cases.length) {
    if (result.exit_code === OK) cases.push({ name: "gate" });
    else if (result.exit_code === REGRESSION && !hidden) cases.push({ name: "gate", kind: "failure", type: "below_bar", message: reason ?? "Below bar." });
    else cases.push({ name: "gate", kind: "error", type: "unjudged", message: reason ?? "Gate could not be judged." });
  } else if (result.exit_code !== OK && cases.every((c) => !c.kind)) {
    const kind = result.exit_code === REGRESSION ? "failure" : "error";
    cases.push({ name: "gate", kind, type: "gate_failed", message: reason ?? "Gate failed." });
  }

  const failures = cases.filter((c) => c.kind === "failure").length;
  const errors = cases.filter((c) => c.kind === "error").length;
  const body = cases.map((c) => {
    const attrs = `classname="${xmlEscape(classname)}" name="${xmlEscape(c.name)}"`;
    if (!c.kind) return `      <testcase ${attrs} />`;
    const msg = xmlEscape(c.message ?? "");
    const typ = xmlEscape(c.type ?? c.kind);
    return `      <testcase ${attrs}>\n        <${c.kind} message="${msg}" type="${typ}">${msg}</${c.kind}>\n      </testcase>`;
  }).join("\n");

  return `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<testsuites name="humax-gate" tests="${cases.length}" failures="${failures}" errors="${errors}">\n` +
    `  <testsuite name="${xmlEscape(suiteName)}" tests="${cases.length}" failures="${failures}" errors="${errors}">\n` +
    `${body}\n` +
    `  </testsuite>\n` +
    `</testsuites>\n`;
}

/** The exit code and the reason. See the notes at the top for what each code means. */
export function outcome(exp: Experiment, cmp: Comparison | null, compareError: string | null,
                        options: {
                          compareWanted: boolean;
                          failOn: string | null | undefined;
                          allowErrors?: number;
                          taskWanted?: boolean;
                          taskVerdict?: TaskVerdict | null;
                          taskError?: string | null;
                          developmentWanted?: boolean;
                          developmentCheck?: DevelopmentCheck | null;
                          sliceDimensions?: readonly string[] | null;
                          sliceMinDifference?: number | null;
                        }): Outcome {
  if (!plainObject(exp)) {
    return { code: UNJUDGED, reason: "The experiment response could not be verified, so the run cannot be judged." };
  }
  if (isPassRateHidden(exp)) {
    if (exp.status !== "completed") {
      const why = exp.stop_reason ? safeErrorText(exp.stop_reason) : "No reason was given.";
      return { code: UNJUDGED, reason: `The experiment ended as ${text(exp.status)}. ${why}` };
    }
    if (options.failOn || options.compareWanted || options.taskWanted || options.developmentWanted
        || (options.sliceDimensions && options.sliceDimensions.length > 0)) {
      return { code: UNJUDGED, reason: "Pass rates are hidden for judge-labels runs, so this run cannot be used as a gate." };
    }
    return { code: OK, reason: null };
  }
  if (options.developmentWanted) {
    if (options.taskWanted) {
      return { code: UNJUDGED, reason: "Development checks cannot establish signed task acceptance." };
    }
    const devRes = developmentOutcome(exp, options.developmentCheck);
    if (devRes.code !== OK) return devRes;
  }
  if (exp.status !== "completed") {
    const why = exp.stop_reason ? safeErrorText(exp.stop_reason) : "No reason was given.";
    return { code: UNJUDGED, reason: `The experiment ended as ${text(exp.status)}. ${why}` };
  }
  if (options.taskWanted) {
    const taskRes = taskOutcome(exp, options.taskVerdict, options.taskError);
    if (taskRes.code !== OK) return taskRes;
  }
  const rawScorers = asRecord(exp.summary).scorers;
  if (rawScorers != null && (!Array.isArray(rawScorers) || rawScorers.some((sc) => !plainObject(sc)))) {
    return { code: UNJUDGED, reason: "Scoring is incomplete or unverified for the candidate." };
  }
  const pending = asArray<Record<string, unknown>>(rawScorers).filter((sc) => sc.pending).map((sc) => text(sc.name));
  if (pending.length) {
    return { code: UNJUDGED, reason: `Scoring is incomplete. Still waiting for: ${pending.join(", ")}.` };
  }
  if (!options.failOn) return { code: OK, reason: null };
  if (options.compareWanted && cmp === null) {
    return { code: UNJUDGED, reason: `The comparison could not be made. ${compareError ?? ""}`.trim() };
  }
  if (cmp !== null && (!plainObject(cmp) || !Array.isArray(cmp.scorers) || cmp.scorers.some((sc) => !plainObject(sc)))) {
    return { code: UNJUDGED, reason: "The comparison could not be verified, so the run cannot be judged." };
  }
  if (cmp !== null && cmp.matched_rows === 0) {
    return { code: UNJUDGED,
      reason: "No rows could be compared, so nothing was judged. Check that both runs scored the same rows." };
  }
  if (cmp !== null && !cmp.scorers.some((sc) => sc.status === "compared")) {
    return { code: UNJUDGED, reason: "No scorer could be compared, so nothing was judged." };
  }
  if (!Array.isArray(exp.scorers) || exp.scorers.some((sc) => !plainObject(sc) || typeof sc.id !== "string" || !sc.id)) {
    return { code: UNJUDGED,
      reason: "The experiment did not report its requested scorers, so the gate cannot be checked." };
  }
  const required = new Map(exp.scorers.map((sc) => [sc.id, text(sc.name, sc.id)]));
  if (!required.size) {
    return { code: UNJUDGED,
      reason: "The experiment did not report its requested scorers, so the gate cannot be checked." };
  }
  for (const side of cmp !== null ? [exp, cmp.base] : [exp]) {
    if (!plainObject(side)) return { code: UNJUDGED, reason: "The candidate or baseline has incomplete or unverified planned attempts." };
    const summary = plainObject(side.summary) ? side.summary : {};
    const sideRows = summary.rows;
    const repeats = side.repeats;
    const planned = Number.isSafeInteger(sideRows) && Number.isSafeInteger(repeats)
      ? (sideRows as number) * (repeats as number) : Number.NaN;
    const progress = plainObject(side.progress) ? side.progress : {};
    if (side.status !== "completed"
        || !Number.isSafeInteger(sideRows) || (sideRows as number) <= 0
        || !Number.isSafeInteger(repeats) || (repeats as number) <= 0
        || !Number.isSafeInteger(planned)
        || !Number.isSafeInteger(summary.attempts) || summary.attempts !== planned
        || !Number.isSafeInteger(summary.ok) || (summary.ok as number) <= 0 || (summary.ok as number) > planned
        || !nonNegInt(summary.target_errors) || !nonNegInt(summary.timeouts)
        || (summary.ok as number) + summary.target_errors + summary.timeouts !== planned
        || (["not_run", "rows_not_run"] as const).some(
          (key) => Object.hasOwn(summary, key) && (!Number.isSafeInteger(summary[key]) || summary[key] !== 0),
        )
        || (["total", "finished"] as const).some(
          (key) => Object.hasOwn(progress, key) && (!Number.isSafeInteger(progress[key]) || progress[key] !== planned),
        )) {
      return { code: UNJUDGED, reason: "The candidate or baseline has incomplete or unverified planned attempts." };
    }
    if (summary.scorers != null && (!Array.isArray(summary.scorers) || summary.scorers.some((sc) => !plainObject(sc)))) {
      return { code: UNJUDGED, reason: "Scoring is incomplete or unverified for the candidate or baseline." };
    }
    const scorerList = Array.isArray(summary.scorers) ? summary.scorers.filter(plainObject) : [];
    const summaries = new Map(scorerList.map((sc) => [sc.scorer_id, sc]));
    const missing = [...required].filter(([id]) => !summaries.has(id)).map(([, name]) => name);
    if (missing.length) {
      return { code: UNJUDGED, reason: `Scoring is incomplete. No result was reported for: ${missing.join(", ")}.` };
    }
    const incomplete = [...required].filter(([id]) => {
      const sc = summaries.get(id)!;
      return sc.errors !== 0 || sc.pending !== 0 || !Number.isSafeInteger(sc.scored) || sc.scored !== summary.ok;
    }).map(([, name]) => name);
    if (incomplete.length) {
      return { code: UNJUDGED, reason: `Scoring is incomplete or errored for: ${incomplete.join(", ")}.` };
    }
  }
  const allowed = options.allowErrors ?? 0;
  if (finite(allowed) === null || allowed < 0) return { code: UNJUDGED, reason: "The allowed error limit is not valid." };
  const errors = taskErrors(exp);
  if (errors === null) {
    return { code: UNJUDGED, reason: "The candidate or baseline has incomplete or unverified planned attempts." };
  }
  if (errors > allowed) {
    return { code: UNJUDGED, reason: `${errors} rows had task errors, and ${allowed} are allowed. ` +
      "Fix the task or raise the allowed errors." };
  }
  if (cmp !== null) {
    const compared = new Set(cmp.scorers.filter((sc) => sc.status === "compared").map((sc) => sc.scorer_id));
    const unavailable = [...required].filter(([id]) => !compared.has(id)).map(([, name]) => name);
    if (unavailable.length) {
      return { code: UNJUDGED, reason: `Requested scorers are not all comparable: ${unavailable.join(", ")}.` };
    }
    const unpaired = cmp.scorers.filter((sc) => required.has(sc.scorer_id) && sc.status === "compared"
      && (finite(sc.base_mean) === null || finite(sc.candidate_mean) === null || finite(sc.difference) === null)).map((sc) => text(sc.name));
    if (unpaired.length) {
      return { code: UNJUDGED, reason: `No scored rows could be paired for: ${unpaired.join(", ")}. ` +
        "Check that both runs scored the same rows." };
    }
  }
  if (cmp !== null) {
    if (typeof cmp.verdict !== "string" || !Object.hasOwn(VERDICT_WORDS, cmp.verdict)) {
      return { code: UNJUDGED, reason: "The comparison verdict is missing or unrecognized, so the run cannot be judged." };
    }
    if (cmp.verdict === "regression") {
      const byId = new Map(cmp.scorers.map((sc) => [sc.scorer_id, sc.name]));
      const names = asArray(cmp.driven_by).map((id) => safeErrorText(byId.get(id as string) ?? id)).join(", ") || "a scorer";
      return { code: REGRESSION, reason: `Regression on ${names}.` };
    }
  }
  if (options.sliceDimensions && options.sliceDimensions.length) {
    return sliceOutcome(cmp, options.sliceDimensions, options.sliceMinDifference ?? null);
  }
  return { code: OK, reason: null };
}
