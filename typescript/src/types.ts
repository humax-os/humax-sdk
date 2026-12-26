/* The shapes AQ answers with. Only the fields the SDK reads are named; AQ may send more. */

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

export type RowScope = "all" | "development" | "held_out";

export interface Dataset {
  id: string;
  name: string;
  current_version: number;
  row_count?: number;
  [key: string]: unknown;
}

export interface Row {
  id: string;
  input: any;
  expected?: any;
  metadata?: Record<string, unknown> | null;
  split?: string | null;
  expected_status?: string | null;
  [key: string]: unknown;
}

export interface DatasetWithRows extends Dataset {
  version: number;
  rows: Row[];
}

export interface Scorer {
  id: string;
  name: string;
  kind?: string;
  decides_by?: "rule" | "model" | string | null;
  [key: string]: unknown;
}

export interface ConnectedAgent {
  id: string;
  name: string;
  kind: string;
  service_name?: string | null;
  http_pr_checks_enabled?: boolean;
  [key: string]: unknown;
}

export interface TaskThreshold {
  metric: string;
  value?: number | null;
  scorer_id?: string | null;
  scorer?: string | null;
  category?: string | null;
  status: string;
  /** True for a row that is below only because the questions are too few. */
  too_few_questions?: boolean;
  observed?: number | null;
  bound?: number | null;
  cases?: number | null;
  failures?: number | null;
  unresolved?: number | null;
  uncategorized_cases?: number | null;
  undeclared_category_cases?: number | null;
  must_pass_status?: string | null;
  paired_quality_status?: string | null;
  resource_bound?: Record<string, unknown> | null;
  cost_is_lower_bound?: boolean;
  cost_status?: string | null;
  reason?: string | null;
  [key: string]: unknown;
}

export interface TaskRequirement {
  code?: string;
  status: string;
  issue?: string | null;
  [key: string]: unknown;
}

export interface JudgeWait {
  scorer_id?: string;
  name?: string;
  scorer_name?: string;
  reason?: string;
  status?: string;
  stage?: string;
  [key: string]: unknown;
}

export interface TaskVerdict {
  status: "meets" | "below" | "unknown" | "not_evaluable" | string;
  bar_version: number;
  experiment_id: string;
  /** True when too few questions are all that keeps the verdict below. */
  too_few_questions?: boolean;
  thresholds: TaskThreshold[];
  requirements?: TaskRequirement[];
  acceptance_reason?: string | null;
  commit_sha?: string | null;
  requested_commit_sha?: string | null;
  adoptable?: boolean;
  adopt_waits_for?: JudgeWait[];
  slice_metadata_status?: string;
  worst_slice?: { dimension?: string; value?: unknown; status?: string } | null;
  slices?: Array<{ dimension?: string; value?: unknown; status?: string; too_few_questions?: boolean; cases?: number; reason?: string; thresholds?: TaskThreshold[] }>;
  [key: string]: unknown;
}

export interface AgentTask {
  id: string;
  name: string;
  agent_id: string;
  dataset_id: string;
  bar?: { version?: number; thresholds?: Array<{ scorer_id?: string; [key: string]: unknown }>; [key: string]: unknown } | null;
  [key: string]: unknown;
}

export interface ScorerSummary {
  scorer_id: string;
  name: string;
  mean?: number | null;
  pass_rate?: number | null;
  scored?: number;
  errors?: number;
  pending?: number;
  not_applicable?: number;
  [key: string]: unknown;
}

export interface DevelopmentCheckScorer {
  scorer_id: string;
  cases: number;
  failures: number;
  unresolved: number;
  bound: number | null;
  [key: string]: unknown;
}

export interface DevelopmentCheck {
  kind: "development_must_pass" | string;
  release_acceptance: boolean;
  experiment_id: string;
  dataset_id: string;
  dataset_version_id: string;
  dataset_version: number;
  repeats: number;
  row_scope: string;
  status: "passed" | "failed" | "unknown" | string;
  dataset_rows: number;
  cases: number;
  failures: number;
  unresolved: number;
  failed_rows: number[];
  unknown_rows: number[];
  bound: number | null;
  reason?: string | null;
  scorers: DevelopmentCheckScorer[];
  [key: string]: unknown;
}

export interface ExperimentSummary {
  rows?: number;
  attempts?: number;
  ok?: number;
  target_errors?: number | null;
  timeouts?: number | null;
  scorers?: ScorerSummary[];
  [key: string]: unknown;
}

export interface Experiment {
  id: string;
  name: string;
  status: string;
  agent_id?: string | null;
  dataset_id: string;
  dataset_version_id?: string | null;
  dataset_version: number;
  repeats: number;
  stop_reason?: string | null;
  purpose?: string | null;
  pass_rate_hidden?: boolean;
  scorers: { id: string; name: string; [key: string]: unknown }[];
  progress?: { finished?: number | null; total?: number | null; row_ids?: string[] | null; [key: string]: unknown } | null;
  summary?: ExperimentSummary | null;
  development_check?: DevelopmentCheck | null;
  [key: string]: unknown;
}

export interface ComparisonInterval {
  lower?: number | null;
  upper?: number | null;
  method?: string | null;
  alpha?: number | null;
  [key: string]: unknown;
}

export interface ScorerComparison {
  scorer_id: string;
  name: string;
  status: string;
  base_mean: number | null;
  candidate_mean: number | null;
  difference: number | null;
  improved: number;
  regressed: number;
  unchanged?: number;
  excluded?: number;
  verdict: string;
  note?: string | null;
  interval?: ComparisonInterval | null;
  alpha_improvement?: number | null;
  alpha_regression?: number | null;
  [key: string]: unknown;
}

export interface SliceComparisonItem {
  dimension: string;
  value: unknown;
  rows: number;
  units?: number;
  clusters?: number | null;
  min_difference?: number | null;
  result: "improvement" | "regression" | "no_clear_difference" | "undetectable" | string;
  driven_by?: string[];
  scorers: ScorerComparison[];
  [key: string]: unknown;
}

export interface SliceCompare {
  dimensions: string[];
  missing_dimensions?: string[];
  tested?: number;
  comparisons?: number;
  alpha_improvement?: number | null;
  alpha_regression?: number | null;
  min_difference?: number | null;
  discordance?: number | null;
  discordance_source?: string;
  slice_metadata_status?: string;
  verdict?: string;
  slices: SliceComparisonItem[];
  [key: string]: unknown;
}

export interface Comparison {
  base: Experiment;
  candidate: Experiment;
  matched_rows: number;
  verdict: "improvement" | "regression" | "no_clear_difference" | string;
  decision: string;
  note?: string | null;
  driven_by?: string[] | null;
  scorers: ScorerComparison[];
  slice_compare?: SliceCompare | null;
  [key: string]: unknown;
}

/** Score reported by a local scorer function for one row, as sent to `POST /v1/experiments/upload`. */
export interface ReportedScore {
  score?: number;
  passed?: boolean;
  reason?: string;
  error?: string;
  not_applicable?: boolean;
  cost_usd?: string;
  model?: string;
  tokens_in?: number;
  tokens_out?: number;
}

/** One attempt of the task, as sent to `POST /v1/experiments/upload`. */
export interface UploadResult {
  row_id: string;
  attempt: number;
  output?: unknown;
  status?: "ok" | "error" | "timeout";
  error?: string;
  latency_ms: number;
  scores?: Record<string, ReportedScore>;
  model?: string;
  tokens_in?: number;
  tokens_out?: number;
  cost_usd?: string;
  prompt_sha256?: string;
  metadata?: Record<string, unknown>;
  stop_reason?: string;
}
