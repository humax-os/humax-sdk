/**
 * Turn the OpenAI Agents SDK's own trace events into OpenTelemetry spans.
 *
 * The Agents SDK has a tracing processor interface. This processor opens an
 * OpenTelemetry span for each agent trace and each agent span (agent, model
 * call, tool call, handoff, guardrail), with the same parent, and ends it
 * when the SDK ends it. Nothing in the SDK is patched.
 */
import { context, SpanStatusCode, trace, type Attributes, type Span, type Tracer } from "@opentelemetry/api";

import { isTracingDisabled } from "../config.js";
import { safeString, toAttributes } from "../tracing.js";
import { agentAttributes, ioAttributes, kindAttributes, llmAttributes, safeJson, sessionAttributes, text,
         toolAttributes } from "./genai.js";

/** The parts of an Agents SDK trace this processor reads. */
export interface AgentsTrace {
  traceId: string;
  name: string;
  groupId?: string | null;
  metadata?: Record<string, unknown>;
}

/** The parts of an Agents SDK span this processor reads. */
export interface AgentsSpan {
  traceId: string;
  spanId: string;
  parentId: string | null;
  spanData: { type: string; [key: string]: any };
  error?: { message: string; data?: Record<string, unknown> } | null;
  startedAt?: string | null;
  endedAt?: string | null;
}

function time(value: string | null | undefined): Date | undefined {
  if (!value) return undefined;
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? undefined : d;
}

function spanName(data: AgentsSpan["spanData"]): string {
  switch (data.type) {
    case "agent": return data.name || "agent";
    case "function": return data.name || "tool";
    case "generation": return data.model ? `chat ${data.model}` : "generation";
    case "response": return data._response?.model ? `chat ${data._response.model}` : "response";
    case "handoff": return `handoff to ${data.to_agent ?? "agent"}`;
    case "guardrail": return `guardrail ${data.name ?? ""}`.trim();
    case "custom": return data.name || "custom";
    case "mcp_tools": return `list tools ${data.server ?? ""}`.trim();
    case "task": return data.name || "task";
    case "turn": return `turn ${data.turn ?? ""}`.trim();
    default: return data.type;
  }
}

function modelSettings(config: Record<string, unknown> | undefined): Attributes {
  const settings: Record<string, string | number> = {};
  const attrs: Attributes = {};
  for (const key of ["temperature", "top_p", "max_tokens"] as const) {
    const value = config?.[key];
    if (typeof value === "number" && Number.isFinite(value)) {
      settings[key] = value;
      attrs[`gen_ai.request.${key}`] = value;
    }
  }
  const effort = config?.reasoning_effort;
  if (typeof effort === "string" && ["none", "minimal", "low", "medium", "high", "xhigh", "max"].includes(effort)) {
    settings.reasoning_effort = effort;
  }
  if (Object.keys(settings).length) attrs["llm.invocation_parameters"] = JSON.stringify(settings);
  return attrs;
}

/** The attributes of a finished Agents SDK span. */
export function attributesOf(data: AgentsSpan["spanData"]): Attributes {
  switch (data.type) {
    case "agent": {
      const tools = data.tools ? safeJson(data.tools) : undefined;
      const handoffs = data.handoffs ? safeJson(data.handoffs) : undefined;
      return { ...agentAttributes(data.name ?? "agent"),
               ...(tools !== undefined ? { "aq.agent.tools": tools } : {}),
               ...(handoffs !== undefined ? { "aq.agent.handoffs": handoffs } : {}) };
    }
    case "function":
      return toolAttributes(data.name ?? "tool", data.input, data.output);
    case "generation": {
      // Chat Completions stores the complete response in output, and some SDK versions omit spanData.usage.
      const completion = Array.isArray(data.output) ? data.output.find((item) => Array.isArray(item?.choices)) : undefined;
      const reported = data.usage;
      const hasReported = reported != null && typeof reported === "object"
        && (reported.input_tokens ?? reported.prompt_tokens ?? reported.output_tokens
            ?? reported.completion_tokens ?? reported.total_tokens) != null;
      const usage = hasReported ? reported : completion?.usage;
      return { ...llmAttributes({ model: data.model ?? completion?.model, input: data.input, output: data.output,
                                  responseId: completion?.id,
                                  inputTokens: usage?.input_tokens ?? usage?.prompt_tokens,
                                  outputTokens: usage?.output_tokens ?? usage?.completion_tokens,
                                  totalTokens: usage?.total_tokens }),
               ...modelSettings(data.model_config) };
    }
    case "response": {
      const r = data._response ?? {};
      const input = typeof r.instructions === "string"
        ? [{ role: "system", content: r.instructions }, ...(Array.isArray(data._input) ? data._input : [data._input])]
        : data._input;
      return { ...llmAttributes({ model: r.model, input, output: r.output, responseId: data.response_id ?? r.id,
                                  inputTokens: r.usage?.input_tokens, outputTokens: r.usage?.output_tokens,
                                  totalTokens: r.usage?.total_tokens }),
               ...modelSettings({ temperature: r.temperature, top_p: r.top_p, max_tokens: r.max_output_tokens,
                                  reasoning_effort: r.reasoning?.effort }) };
    }
    case "handoff":
      return { ...toolAttributes(`handoff to ${data.to_agent ?? "agent"}`, data.from_agent, data.to_agent),
               ...(data.to_agent ? { "graph.node.id": data.to_agent } : {}),
               ...(data.from_agent ? { "graph.node.parent_id": data.from_agent } : {}) };
    case "guardrail":
      return { ...kindAttributes("GUARDRAIL"), "guardrail.name": safeString(data.name ?? ""),
               "guardrail.triggered": Boolean(data.triggered) };
    case "mcp_tools":
      return { ...kindAttributes("TOOL"), "tool.name": "list tools", ...ioAttributes(data.server, data.result) };
    case "task":
    case "turn": {
      const usage = data.usage ?? {};
      return { ...kindAttributes("CHAIN"),
               ...(typeof usage.input_tokens === "number" ? { "gen_ai.usage.input_tokens": usage.input_tokens } : {}),
               ...(typeof usage.output_tokens === "number" ? { "gen_ai.usage.output_tokens": usage.output_tokens } : {}),
               ...(data.agent_name ? { "gen_ai.agent.name": data.agent_name } : {}) };
    }
    case "custom":
      return { ...kindAttributes("CHAIN"), ...ioAttributes(undefined, data.data) };
    default:
      return { ...kindAttributes("CHAIN"), ...ioAttributes(text(data.input), text(data.output)) };
  }
}

/** A tracing processor for the OpenAI Agents SDK that writes OpenTelemetry spans. */
export class AgentsProcessor {
  private readonly roots = new Map<string, Span>();
  private readonly spans = new Map<string, Span>();
  private readonly sessions = new Map<string, Attributes>();

  constructor(private readonly tracer: Tracer = trace.getTracer("aq-sdk-ts.openai-agents")) {}

  start(): void {}

  async onTraceStart(t: AgentsTrace): Promise<void> {
    if (isTracingDisabled()) return;
    try {
      const session = sessionAttributes(t.groupId);
      const metadata = Object.fromEntries(
        Object.entries(toAttributes(t.metadata)).map(([k, v]) => [`metadata.${k}`, v]),
      );
      const root = this.tracer.startSpan(t.name || "Agent workflow", {
        attributes: { ...kindAttributes("AGENT"), ...session, "aq.agents.trace_id": t.traceId, ...metadata },
      }, context.active());
      this.sessions.set(t.traceId, session);
      this.roots.set(t.traceId, root);
    } catch {
      // Telemetry errors must never reject the caller's trace or run.
    }
  }

  async onTraceEnd(t: AgentsTrace): Promise<void> {
    try {
      const root = this.roots.get(t.traceId);
      this.roots.delete(t.traceId);
      this.sessions.delete(t.traceId);
      root?.end();
    } catch {
      // Telemetry errors must never reject the caller's trace or run.
    }
  }

  async onSpanStart(s: AgentsSpan): Promise<void> {
    if (isTracingDisabled()) return;
    try {
      const parent = (s.parentId && this.spans.get(s.parentId)) || this.roots.get(s.traceId);
      const ctx = parent ? trace.setSpan(context.active(), parent) : context.active();
      const otel = this.tracer.startSpan(spanName(s.spanData), {
        startTime: time(s.startedAt), attributes: { ...(this.sessions.get(s.traceId) ?? {}) },
      }, ctx);
      this.spans.set(s.spanId, otel);
    } catch {
      // Telemetry errors must never break the caller's span or run.
    }
  }

  async onSpanEnd(s: AgentsSpan): Promise<void> {
    try {
      const otel = this.spans.get(s.spanId);
      if (!otel) return;
      this.spans.delete(s.spanId);
      try {
        try {
          otel.updateName(spanName(s.spanData));
          otel.setAttributes(attributesOf(s.spanData));
        } catch {
          // Still record error status and end the span when name or attribute extraction fails.
        }
        try {
          if (s.error) {
            const msg = safeString(s.error.message ?? "");
            otel.setStatus({ code: SpanStatusCode.ERROR, message: msg });
            otel.setAttribute("error.message", msg);
          }
        } catch {
          // Still end the span when recording error status fails.
        }
      } finally {
        let endTime: Date | undefined;
        try { endTime = time(s.endedAt); } catch { endTime = undefined; }
        try { otel.end(endTime); } catch { /* ignore span end failure */ }
      }
    } catch {
      // Telemetry errors must never stop downstream trace processors or runs.
    }
  }

  async shutdown(): Promise<void> {
    for (const span of this.spans.values()) {
      try { span.end(); } catch { /* ignore span end failure */ }
    }
    for (const span of this.roots.values()) {
      try { span.end(); } catch { /* ignore span end failure */ }
    }
    this.spans.clear();
    this.roots.clear();
    this.sessions.clear();
  }

  async forceFlush(): Promise<void> {}
}
