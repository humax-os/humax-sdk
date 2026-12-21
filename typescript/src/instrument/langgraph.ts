/**
 * Turn LangGraph and LangChain.js runs into OpenTelemetry spans.
 *
 * LangGraph reports every graph, node, model call, tool call and retriever
 * call to LangChain callback handlers. This module builds a handler on
 * LangChain's own tracer base class, so each run becomes a span with the same
 * parent as in the graph. `instrument("langgraph")` registers it for every
 * run in the process; you can also pass it in `callbacks` yourself.
 */
import { context, SpanStatusCode, trace, type Attributes, type Span, type Tracer } from "@opentelemetry/api";

import { isTracingDisabled } from "../config.js";
import { agentAttributes, ioAttributes, kindAttributes, llmAttributes, safeJson, sessionAttributes, text,
         toolAttributes } from "./genai.js";

export const HANDLER_NAME = "aq_otel_tracer";
const SESSION_KEYS = ["thread_id", "session_id", "conversation_id"];

/** The parts of a LangChain run this handler reads. */
export interface LangChainRun {
  id: string;
  name: string;
  run_type: string;
  parent_run_id?: string;
  inputs?: Record<string, any>;
  outputs?: Record<string, any>;
  error?: string;
  extra?: Record<string, any>;
  start_time?: number;
  end_time?: number;
  tags?: string[];
}

function unwrap(value: Record<string, any> | undefined): unknown {
  if (!value) return undefined;
  const keys = Object.keys(value);
  if (keys.length === 1 && ["input", "output", "query"].includes(keys[0])) return value[keys[0]];
  return value;
}

function plain(value: unknown, seen = new Set<unknown>()): unknown {
  if (value && typeof value === "object" && seen.has(value)) return "[Circular]";
  if (value && typeof value === "object" && typeof (value as any).toJSON === "function" && (value as any).lc_serializable) {
    const m = value as Record<string, any>;
    const kind = typeof m.getType === "function" ? m.getType() : typeof m._getType === "function" ? m._getType() : undefined;
    if (kind) return { type: kind, content: m.content, tool_calls: m.tool_calls?.length ? m.tool_calls : undefined,
                       tool_call_id: m.tool_call_id };
  }
  if (Array.isArray(value)) {
    seen.add(value);
    try {
      return value.map((item) => plain(item, seen));
    } finally {
      seen.delete(value);
    }
  }
  if (value && typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype) {
    seen.add(value);
    try {
      return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, plain(v, seen)]));
    } finally {
      seen.delete(value);
    }
  }
  return value;
}

function model(run: LangChainRun): string | null {
  const params = run.extra?.invocation_params ?? {};
  const meta = run.extra?.metadata ?? {};
  return params.model ?? params.model_name ?? params.modelId ?? meta.ls_model_name ?? null;
}

function llmOutput(run: LangChainRun): { output: unknown; input: number | null; output_: number | null; total: number | null;
                                         model: string | null } {
  const result = run.outputs ?? {};
  const generations: any[] = (result.generations ?? []).flat();
  const messages = generations.map((g) => g?.message ?? { role: "assistant", content: g?.text ?? "" });
  const usage = generations.map((g) => g?.message?.usage_metadata).find(Boolean)
    ?? (() => {
      // An estimate is not measured provider usage. Leave counts unknown when only an estimate exists.
      const u = result.llmOutput?.tokenUsage;
      return u ? { input_tokens: u.promptTokens, output_tokens: u.completionTokens, total_tokens: u.totalTokens } : null;
    })();
  const responseModel = generations.map((g) => g?.message?.response_metadata?.model_name
    ?? g?.message?.response_metadata?.model).find(Boolean) ?? null;
  return { output: messages, input: usage?.input_tokens ?? null, output_: usage?.output_tokens ?? null,
           total: usage?.total_tokens ?? null, model: responseModel };
}

/** The attributes of a finished LangChain run. */
export function attributesOf(run: LangChainRun, root: boolean): Attributes {
  const meta = run.extra?.metadata ?? {};
  const session = sessionAttributes(SESSION_KEYS.map((k) => meta[k]).find((v) => v !== undefined && v !== null));
  const node = typeof meta.langgraph_node === "string" ? { "graph.node.id": meta.langgraph_node } : {};
  switch (run.run_type) {
    case "llm": {
      const out = llmOutput(run);
      const input = run.inputs?.messages ?? run.inputs?.prompts;
      return { ...llmAttributes({ model: model(run) ?? out.model, input, output: out.output, inputTokens: out.input,
                                  outputTokens: out.output_, totalTokens: out.total }),
               ...(out.model ? { "gen_ai.response.model": out.model } : {}), ...session, ...node };
    }
    case "tool": {
      const output = run.outputs?.output;
      const result = output && typeof output === "object" && "content" in output ? output.content : unwrap(run.outputs);
      const callId = output && typeof output === "object" ? output.tool_call_id : undefined;
      return { ...toolAttributes(run.name, unwrap(run.inputs), result, callId), ...session, ...node };
    }
    case "retriever":
      return { ...kindAttributes("RETRIEVER"), ...ioAttributes(unwrap(run.inputs), plain(run.outputs?.documents)),
               ...session, ...node };
    case "embedding":
      return { ...kindAttributes("EMBEDDING"), ...session, ...node };
    default: {
      const kind = root ? agentAttributes(run.name) : kindAttributes("CHAIN");
      return { ...kind, ...ioAttributes(plain(unwrap(run.inputs)), plain(unwrap(run.outputs))), ...session, ...node };
    }
  }
}

/** What the handler needs from LangChain: its tracer base class. */
export interface LangChainTracerBase {
  new (fields?: Record<string, unknown>): object;
}

/** Build the callback handler class on the LangChain tracer base class the app uses. */
export function makeHandlerClass(BaseTracer: LangChainTracerBase, tracer?: Tracer) {
  const Base = BaseTracer as unknown as new (fields?: Record<string, unknown>) => {
    getRunById?(id?: string): LangChainRun | undefined;
  };
  return class AQLangChainTracer extends Base {
    name = HANDLER_NAME;
    readonly spans = new Map<string, Span>();
    /** The root run of each open run, and the session found in each root's runs. */
    readonly roots = new Map<string, string>();
    readonly sessions = new Map<string, string>();
    readonly tracer: Tracer;

    constructor(fields: Record<string, unknown> = {}) {
      super({ _awaitHandler: true, ...fields });
      this.tracer = tracer ?? trace.getTracer("aq-sdk-ts.langgraph");
    }

    async persistRun(): Promise<void> {}

    onRunCreate(run: LangChainRun): void {
      if (isTracingDisabled()) return;
      const parent = run.parent_run_id ? this.spans.get(run.parent_run_id) : undefined;
      const ctx = parent ? trace.setSpan(context.active(), parent) : context.active();
      const span = this.tracer.startSpan(run.name || run.run_type, {
        startTime: run.start_time ? new Date(run.start_time) : undefined,
      }, ctx);
      this.spans.set(run.id, span);
      this.roots.set(run.id, (run.parent_run_id && this.roots.get(run.parent_run_id)) || run.id);
    }

    onRunUpdate(run: LangChainRun): void {
      const span = this.spans.get(run.id);
      if (!span) return;
      this.spans.delete(run.id);
      const root = this.roots.get(run.id) ?? run.id;
      this.roots.delete(run.id);
      try {
        try {
          const attributes = attributesOf(run, !run.parent_run_id);
          // LangGraph puts the thread ID on the runs inside the graph, not on the graph run itself.
          const session = attributes["session.id"] ?? this.sessions.get(root);
          if (typeof session === "string") {
            Object.assign(attributes, sessionAttributes(session));
            if (root !== run.id && this.spans.has(root)) this.sessions.set(root, session);
          }
          span.setAttributes(attributes);
          if (run.tags?.length) {
            const tags = safeJson(run.tags);
            if (tags !== undefined) span.setAttribute("tag.tags", tags);
          }
        } catch {
          // Still record error status and end the span when attribute extraction or setting fails.
        }
        try {
          if (run.error) {
            const errorText = text(run.error);
            span.setStatus({ code: SpanStatusCode.ERROR, message: errorText?.slice(0, 500) });
            span.setAttribute("error.message", errorText ?? "");
          }
        } catch {
          // Still end the span when recording error status fails.
        }
      } finally {
        if (root === run.id) this.sessions.delete(root);
        let endTime: Date | undefined;
        try { endTime = run.end_time ? new Date(run.end_time) : undefined; } catch { endTime = undefined; }
        try { span.end(endTime); } catch { /* ignore span end failure */ }
      }
    }
  };
}
