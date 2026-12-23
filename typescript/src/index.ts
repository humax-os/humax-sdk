/**
 * Humax OS TypeScript SDK: send traces, run evaluations from code, and read what you set up in the app.
 *
 *     import * as humax from "@humax-os/sdk";
 *
 *     humax.init({ project: "my-agent", apiKey: "humax_live_...", endpoint: "https://humax.example.com" });
 *     await new humax.Eval({ dataset: "questions", task: myAgent, scorers: ["Correct"], compareTo: "current" }).run();
 */
import { Client } from "./client.js";
import { build, Config, setConfig } from "./config.js";
import { HumaxError } from "./errors.js";
import { setOnlyOwnSpans, setRedact, setup, type Redact } from "./tracing.js";
import type { Dataset, DatasetWithRows, Scorer } from "./types.js";

export {
  Client, type CallOptions, type ClientOptions, type FetchLike, type RequestOptions, type Sleep,
  type TaskVerdictOptions, type WaitOptions,
} from "./client.js";
export {
  build, Config, ENV_FINAL_CHECK_GRANT, ENV_TRACING_DISABLED, FINAL_CHECK_GRANT_HEADER, getConfig,
  isTracingDisabled, resolveFinalCheckGrant, setConfig,
} from "./config.js";
export { AQError, HumaxError, RegressionError, type AQErrorOptions, type HumaxErrorOptions } from "./errors.js";
export {
  Eval, EvalResult, MAX_METADATA_CHARS, MAX_REASON_CHARS, MAX_STOP_REASON_CHARS, NotApplicable, ROW_SCOPES,
  TaskOutput,
  type EvalOptions, type LocalScorerContext, type LocalScorerFn, type LocalScorerObject, type LocalScorerReturn,
  type NotApplicableOptions, type Output, type Task, type TaskOutputOptions, type TaskUsage,
} from "./evals.js";
export {
  buildFeedbackRecord, createSendFeedbackHandler, DEFAULT_FEEDBACK_SESSION_CAP, defaultFeedbackPath,
  FEEDBACK_ACL_VISIBILITIES, FEEDBACK_ACL_VISIBILITY_ATTR, FEEDBACK_EVENT_NAME, FEEDBACK_FILE_ENV, FEEDBACK_ID_ATTR,
  FEEDBACK_INPUT_STANDARD_SCHEMA, FEEDBACK_INTENT_ATTR, FEEDBACK_KIND_ATTR, FEEDBACK_KINDS, FEEDBACK_OBSERVED_ATTR,
  FEEDBACK_ON_BEHALF_OF_ATTR, FEEDBACK_PRINCIPAL_ID_ATTR, FEEDBACK_RETENTION_ATTR, FEEDBACK_RETENTIONS,
  FEEDBACK_SCHEMA_VERSION, FEEDBACK_SCHEMA_VERSION_ATTR, FEEDBACK_SCOPES_ATTR, FEEDBACK_STATUS_ATTR, FEEDBACK_STATUSES,
  FEEDBACK_SUGGESTED_FIX_ATTR, FEEDBACK_TOOL_ATTR, FEEDBACK_TOOL_DEFINITION, FEEDBACK_TOOL_NAME, FEEDBACK_TURN_ID_ATTR,
  feedbackSpanAttributes, FileFeedbackSink, MAX_FEEDBACK_ID_LENGTH, MAX_FEEDBACK_IDENTIFIER_LENGTH,
  MAX_FEEDBACK_INTENT_LENGTH, MAX_FEEDBACK_OBSERVED_LENGTH, MAX_FEEDBACK_SUGGESTED_FIX_LENGTH, MAX_FEEDBACK_TOOL_LENGTH,
  recordFeedbackOnSpan, registerSendFeedbackTool, scrubText, TELEMETRY_RETENTION_CLASS, validateFeedbackArgs,
  validateFeedbackRecord,
  type BuildFeedbackOptions, type FeedbackAck, type FeedbackAclVisibility, type FeedbackCaller, type FeedbackContext,
  type FeedbackKind, type FeedbackRecord, type FeedbackRetention, type FeedbackSink, type FeedbackSinkLabel,
  type FeedbackSpanLike, type FeedbackSpanRecord, type FeedbackStatus, type McpServerLike, type McpToolResult,
  type ParsedFeedbackArgs, type RegisterSendFeedbackOptions, type SendFeedbackOptions, type ZodLike, type ZodModuleLike,
} from "./feedback.js";
export { canonicalJson, fingerprint, fingerprintAttributes, type Fingerprint, type FingerprintAttributes,
         type FingerprintOptions, type FingerprintPart, type UploadFingerprint } from "./fingerprints.js";
export {
  instrument, modelCall, toolCall, wrapAnthropic, ModelCall, ToolCall,
  type AnthropicLike, type Framework, type InstrumentOptions, type MessagesLike, type ModelCallOptions,
  type ToolCallOptions, type WrapAnthropicOptions,
} from "./instrument/index.js";
export { flush, shutdown, span, spanProcessor, traced } from "./tracing.js";
export type * from "./types.js";
export { VERSION } from "./version.js";

export interface InitOptions {
  /** The OpenTelemetry service name. Humax OS shows the traces on the connected agent with the same service name. */
  project?: string;
  /** Falls back to HUMAX_API_KEY (or legacy AQ_API_KEY). */
  apiKey?: string;
  /** Falls back to HUMAX_ENDPOINT (or legacy AQ_ENDPOINT). */
  endpoint?: string;
  /** Where people open the app. Falls back to HUMAX_UI_URL (or legacy AQ_UI_URL), then to the endpoint. */
  uiUrl?: string;
  /** Send OpenTelemetry spans to Humax OS. Default true. */
  traces?: boolean;
  /**
   * Gets every error text before it leaves for Humax OS: the status text, and the message and stack trace of each
   * exception, on the spans of this SDK and of every other instrumented library in the process. Return the text to
   * send, or null to leave the text out. It does not see span attributes, and `wrapAnthropic`, `modelCall` and
   * `toolCall` still take their own `redact`. A later `init` without it keeps the function, and null turns it off.
   */
  redact?: Redact | null;
  /**
   * True sends only the spans that this SDK and its helpers make. By default every OpenTelemetry span of the process
   * is sent, whatever library made it. Left out, a later `init` keeps what an earlier one said, and else
   * HUMAX_ONLY_OWN_SPANS decides. Other exporters on the same tracer provider still get every span.
   */
  onlyOwnSpans?: boolean | null;
}

/**
 * Set the project, key and address. Starts sending OpenTelemetry spans to Humax OS unless `traces` is false.
 * Note: OpenTelemetry's global tracer provider keeps its initial `service.name` resource if `project` changes later.
 */
export function init(options: InitOptions = {}): Config {
  const config = build(options.project, options.apiKey, options.endpoint, options.uiUrl);
  if (options.onlyOwnSpans != null && typeof options.onlyOwnSpans !== "boolean") {
    throw new HumaxError("onlyOwnSpans must be true or false.", "Pass onlyOwnSpans: true to init(), or leave it out.");
  }
  if (options.redact != null) setRedact(options.redact); // Before the first span can leave.
  if (options.onlyOwnSpans) setOnlyOwnSpans(true);
  if (options.traces ?? true) setup(config);
  if (options.redact === null) setRedact(null);
  if (options.onlyOwnSpans === false) setOnlyOwnSpans(false); // After setup, which can fail.
  setConfig(config);
  return config;
}

/** The datasets saved in Humax OS. */
export async function listDatasets(client?: Client): Promise<Dataset[]> {
  return (client ?? new Client()).datasets();
}

/**
 * A dataset by name or ID with its rows, at `version` or at its current version.
 * Each row has `id`, `input` and `expected`.
 */
export async function getDataset(name: string, version?: number | null, client?: Client):
  Promise<DatasetWithRows> {
  const c = client ?? new Client();
  const ds = await c.dataset(name);
  const number = version ?? ds.current_version;
  return { ...ds, version: number, rows: await c.rows(ds.id, number) };
}

/** The scorers saved in Humax OS. */
export async function listScorers(client?: Client): Promise<Scorer[]> {
  return (client ?? new Client()).scorers();
}

/** A scorer by name or ID. */
export async function getScorer(name: string, client?: Client): Promise<Scorer> {
  return (client ?? new Client()).scorer(name);
}
