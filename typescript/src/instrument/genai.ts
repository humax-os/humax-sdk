/**
 * Span attributes AQ reads, in two vocabularies at once: the OpenTelemetry
 * GenAI conventions (`gen_ai.*`) and the OpenInference conventions
 * (`openinference.span.kind`, `input.value`, `llm.*`). Writing both keeps the
 * spans useful in AQ and in any other OpenTelemetry tool.
 */
import type { Attributes } from "@opentelemetry/api";

export type SpanKind = "AGENT" | "CHAIN" | "LLM" | "TOOL" | "RETRIEVER" | "GUARDRAIL" | "EMBEDDING";

const OPERATION: Partial<Record<SpanKind, string>> = {
  AGENT: "invoke_agent", LLM: "chat", TOOL: "execute_tool", RETRIEVER: "retrieve", EMBEDDING: "embeddings",
};

/** A message in the OpenTelemetry GenAI shape: a role and its parts. */
export interface GenAIMessage {
  role: string;
  parts: Record<string, unknown>[];
}

export function text(value: unknown): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

export function kindAttributes(kind: SpanKind): Attributes {
  const out: Attributes = { "openinference.span.kind": kind };
  const op = OPERATION[kind];
  if (op) out["gen_ai.operation.name"] = op;
  return out;
}

export function ioAttributes(input: unknown, output: unknown): Attributes {
  const out: Attributes = {};
  const i = text(input);
  const o = text(output);
  if (i !== undefined) out["input.value"] = i;
  if (o !== undefined) out["output.value"] = o;
  return out;
}

function partsOf(content: unknown): Record<string, unknown>[] {
  if (content === null || content === undefined) return [];
  if (typeof content === "string") return content ? [{ type: "text", content }] : [];
  if (!Array.isArray(content)) return [{ type: "text", content: text(content) }];
  const parts: Record<string, unknown>[] = [];
  for (const block of content) {
    if (typeof block === "string") parts.push({ type: "text", content: block });
    else if (block && typeof block === "object") {
      const b = block as Record<string, unknown>;
      if (typeof b.text === "string") parts.push({ type: "text", content: b.text });
      else if (typeof b.refusal === "string") parts.push({ type: "text", content: b.refusal });
    }
  }
  return parts;
}

const ROLES: Record<string, string> = { human: "user", ai: "assistant", system: "system", tool: "tool",
  developer: "system", function: "tool", generic: "user" };

/** A LangChain message object, or its serialized form, as a plain chat message. */
function fromLangChain(m: Record<string, any>): Record<string, any> | null {
  const kind = typeof m.getType === "function" ? m.getType()
    : typeof m._getType === "function" ? m._getType() : undefined;
  if (kind) {
    return { role: ROLES[kind] ?? kind, content: m.content, tool_calls: m.tool_calls, tool_call_id: m.tool_call_id };
  }
  if (m.lc === 1 && Array.isArray(m.id) && m.kwargs) {
    const cls = String(m.id[m.id.length - 1] ?? "");
    const role = cls.startsWith("Human") ? "user" : cls.startsWith("AI") ? "assistant"
      : cls.startsWith("System") ? "system" : cls.startsWith("Tool") ? "tool" : "user";
    return { role, content: m.kwargs.content, tool_calls: m.kwargs.tool_calls, tool_call_id: m.kwargs.tool_call_id };
  }
  return null;
}

/**
 * Chat messages in the shapes agent frameworks use, as GenAI messages:
 * chat-completion messages, response items, and LangChain messages.
 */
export function messages(value: unknown, defaultRole = "user"): GenAIMessage[] {
  if (value === null || value === undefined) return [];
  if (typeof value === "string") return [{ role: defaultRole, parts: partsOf(value) }];
  const items = Array.isArray(value) ? value : [value];
  const out: GenAIMessage[] = [];
  for (const raw of items) {
    if (Array.isArray(raw)) {
      out.push(...messages(raw, defaultRole));
      continue;
    }
    if (typeof raw === "string") {
      out.push({ role: defaultRole, parts: partsOf(raw) });
      continue;
    }
    if (!raw || typeof raw !== "object") continue;
    const item = fromLangChain(raw as Record<string, any>) ?? (raw as Record<string, any>);
    if (Array.isArray(item.choices)) {
      for (const choice of item.choices) out.push(...messages(choice?.message, defaultRole));
      continue;
    }
    if (item.type === "function_call") {
      out.push({ role: "assistant", parts: [{ type: "tool_call", id: item.call_id ?? item.callId ?? item.id, name: item.name,
                                               arguments: item.arguments }] });
      continue;
    }
    if (item.type === "function_call_result" || item.type === "function_call_output") {
      out.push({ role: "tool", parts: [{ type: "tool_call_response", id: item.call_id ?? item.callId ?? item.id,
                                         response: text(item.output) }] });
      continue;
    }
    if (item.type === "reasoning") continue;
    if (!("role" in item) && !("content" in item)) continue;
    const role = String(item.role ?? defaultRole);
    if (role === "tool" && item.tool_call_id) {
      out.push({ role: "tool", parts: [{ type: "tool_call_response", id: item.tool_call_id,
                                         response: partsOf(item.content).map((p) => p.content).join("") || text(item.content) }] });
      continue;
    }
    const parts = partsOf(item.content);
    if (typeof item.refusal === "string") parts.push({ type: "text", content: item.refusal });
    for (const call of Array.isArray(item.tool_calls) ? item.tool_calls : []) {
      const fn = call?.function;
      parts.push({ type: "tool_call", id: call?.id, name: fn?.name ?? call?.name,
                   arguments: fn?.arguments ?? call?.args ?? call?.arguments });
    }
    out.push({ role, parts });
  }
  return out;
}

export interface LLMCall {
  model?: string | null;
  input?: unknown;
  output?: unknown;
  inputTokens?: number | null;
  outputTokens?: number | null;
  totalTokens?: number | null;
  responseId?: string | null;
}

function count(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? Math.trunc(value) : null;
}

export function llmAttributes(call: LLMCall): Attributes {
  const out: Attributes = kindAttributes("LLM");
  if (call.model) {
    out["gen_ai.request.model"] = call.model;
    out["llm.model_name"] = call.model;
  }
  if (call.responseId) out["gen_ai.response.id"] = call.responseId;
  const inMessages = messages(call.input, "user");
  const outMessages = messages(call.output, "assistant");
  if (inMessages.length) {
    const system = inMessages.filter((m) => m.role === "system");
    const rest = inMessages.filter((m) => m.role !== "system");
    if (system.length) out["gen_ai.system_instructions"] = JSON.stringify(system.flatMap((m) => m.parts));
    out["gen_ai.input.messages"] = JSON.stringify(rest);
  }
  if (outMessages.length) out["gen_ai.output.messages"] = JSON.stringify(outMessages);
  Object.assign(out, ioAttributes(call.input, call.output));
  const input = count(call.inputTokens);
  const output = count(call.outputTokens);
  const total = count(call.totalTokens) ?? (input !== null && output !== null ? input + output : null);
  if (input !== null) {
    out["gen_ai.usage.input_tokens"] = input;
    out["llm.token_count.prompt"] = input;
  }
  if (output !== null) {
    out["gen_ai.usage.output_tokens"] = output;
    out["llm.token_count.completion"] = output;
  }
  if (total !== null) out["llm.token_count.total"] = total;
  return out;
}

export function toolAttributes(name: string, args: unknown, result: unknown, callId?: string | null): Attributes {
  const out: Attributes = { ...kindAttributes("TOOL"), "gen_ai.tool.name": name, "tool.name": name,
                            ...ioAttributes(args, result) };
  const a = text(args);
  const r = text(result);
  if (a !== undefined) out["gen_ai.tool.call.arguments"] = a;
  if (r !== undefined) out["gen_ai.tool.call.result"] = r;
  if (callId) out["gen_ai.tool.call.id"] = callId;
  return out;
}

export function agentAttributes(name: string): Attributes {
  return { ...kindAttributes("AGENT"), "gen_ai.agent.name": name, "graph.node.id": name };
}

export function sessionAttributes(sessionId: unknown): Attributes {
  if (sessionId === null || sessionId === undefined || sessionId === "") return {};
  const id = String(sessionId);
  return { "session.id": id, "gen_ai.conversation.id": id };
}
