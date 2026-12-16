import { context, propagation, trace } from "@opentelemetry/api";
import { InMemorySpanExporter, SimpleSpanProcessor, type ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";

import * as aq from "../src/index.js";
import { resetInstrument } from "../src/instrument/index.js";
import { attributesOf as agentsAttributes } from "../src/instrument/openaiAgents.js";
import { attributesOf as langgraphAttributes } from "../src/instrument/langgraph.js";

let exporter: InMemorySpanExporter;

beforeEach(() => {
  exporter = new InMemorySpanExporter();
  new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] }).register();
});

afterEach(() => {
  trace.disable();
  context.disable();
  propagation.disable();
  resetInstrument();
  vi.unstubAllGlobals();
});

function byName(spans: ReadableSpan[], name: string): ReadableSpan {
  const found = spans.find((s) => s.name === name);
  if (!found) throw new Error(`no span ${name} in ${spans.map((s) => s.name).join(", ")}`);
  return found;
}

function ancestors(spans: ReadableSpan[], span: ReadableSpan): ReadableSpan[] {
  const out: ReadableSpan[] = [];
  for (let p = parentOf(spans, span); p; p = parentOf(spans, p)) out.push(p);
  return out;
}

function parentOf(spans: ReadableSpan[], span: ReadableSpan): ReadableSpan | undefined {
  return spans.find((s) => s.spanContext().spanId === span.parentSpanContext?.spanId);
}

describe("instrument openai-agents", () => {
  it("initializes once when two callers instrument concurrently", async () => {
    const agents = await import("@openai/agents");
    const remote = vi.fn(async () => { throw new Error("Network is disabled in this test."); });
    vi.stubGlobal("fetch", remote);
    agents.setTraceProcessors([]);
    agents.setTracingDisabled(false);
    const [first, second] = await Promise.all([aq.instrument("openai-agents"), aq.instrument("openai-agents")]);
    expect(first).toBe(second);
    const model = { async getResponse() {
      return { usage: new agents.Usage({ requests: 1 }), responseId: "r1",
        output: [{ type: "message", role: "assistant", status: "completed",
                   content: [{ type: "output_text", text: "hello" }] }] };
    }, async *getStreamedResponse() { throw new Error("not used"); } };
    await agents.run(new agents.Agent({ name: "Synthetic", instructions: "Be brief.", model: model as any }), "hi");
    await agents.getGlobalTraceProvider().forceFlush();
    const spans = exporter.getFinishedSpans();
    expect(spans.filter((s) => !s.parentSpanContext)).toHaveLength(1);
    expect(spans.filter((s) => s.name === "Synthetic")).toHaveLength(1);
    expect(remote).not.toHaveBeenCalled();
  });

  it("can retry instrumentation after a failed initialization", async () => {
    await expect(aq.instrument("openai-agents", { module: {} })).rejects.toThrow(/no addTraceProcessor/);
    await expect(aq.instrument("openai-agents", { exclusive: true })).resolves.toBeTruthy();
  });

  it("refuses exclusive tracing when the SDK cannot replace its processors", async () => {
    const addTraceProcessor = vi.fn();
    await expect(aq.instrument("openai-agents", {
      module: { addTraceProcessor }, exclusive: true,
    })).rejects.toThrow(/setTraceProcessors/);
    expect(addTraceProcessor).not.toHaveBeenCalled();
  });

  it("retries a refused exclusive setup without leaving a processor registered", async () => {
    const addTraceProcessor = vi.fn();
    const agents = { addTraceProcessor, setTraceProcessors: undefined as unknown };
    await expect(aq.instrument("openai-agents", { module: agents, exclusive: true })).rejects.toThrow();
    const setTraceProcessors = vi.fn();
    agents.setTraceProcessors = setTraceProcessors;
    const processor = await aq.instrument("openai-agents", { module: agents, exclusive: true });
    expect(setTraceProcessors).toHaveBeenCalledExactlyOnceWith([processor]);
    expect(addTraceProcessor).not.toHaveBeenCalled();
  });

  it("keeps additive tracing available without the replacement API", async () => {
    const addTraceProcessor = vi.fn();
    const processor = await aq.instrument("openai-agents", { module: { addTraceProcessor } });
    expect(addTraceProcessor).toHaveBeenCalledExactlyOnceWith(processor);
  });

  it("does not report an earlier additive setup as exclusive", async () => {
    const agents = { addTraceProcessor: vi.fn(), setTraceProcessors: vi.fn() };
    const processor = await aq.instrument("openai-agents", { module: agents });
    await expect(aq.instrument("openai-agents", { module: agents, exclusive: true }))
      .rejects.toThrow(/already.*additive/);
    expect(agents.addTraceProcessor).toHaveBeenCalledExactlyOnceWith(processor);
    expect(agents.setTraceProcessors).not.toHaveBeenCalled();
  });

  it("rejects a concurrent exclusive request during additive initialization", async () => {
    const agents = { addTraceProcessor: vi.fn(), setTraceProcessors: vi.fn() };
    const additive = aq.instrument("openai-agents", { module: agents });
    await expect(aq.instrument("openai-agents", { module: agents, exclusive: true }))
      .rejects.toThrow(/already.*additive/);
    await additive;
    expect(agents.addTraceProcessor).toHaveBeenCalledTimes(1);
    expect(agents.setTraceProcessors).not.toHaveBeenCalled();
  });

  it("shares one exclusive setup between concurrent callers", async () => {
    const agents = { addTraceProcessor: vi.fn(), setTraceProcessors: vi.fn() };
    const [first, second] = await Promise.all([
      aq.instrument("openai-agents", { module: agents, exclusive: true }),
      aq.instrument("openai-agents", { module: agents, exclusive: true }),
    ]);
    expect(first).toBe(second);
    expect(agents.setTraceProcessors).toHaveBeenCalledExactlyOnceWith([first]);
    expect(agents.addTraceProcessor).not.toHaveBeenCalled();
  });

  it("keeps the requested mode when the caller mutates its options during initialization", async () => {
    const agents = { addTraceProcessor: vi.fn(), setTraceProcessors: vi.fn() };
    const options = { module: agents, exclusive: true };
    const pending = aq.instrument("openai-agents", options);
    options.exclusive = false;
    const processor = await pending;
    expect(agents.setTraceProcessors).toHaveBeenCalledExactlyOnceWith([processor]);
    expect(agents.addTraceProcessor).not.toHaveBeenCalled();
    await expect(aq.instrument("openai-agents", { module: agents, exclusive: true })).resolves.toBe(processor);
  });

  it("captures a real Chat Completions model's messages and usage without network calls", async () => {
    const agents = await import("@openai/agents");
    const remote = vi.fn(async () => { throw new Error("Network is disabled in this test."); });
    vi.stubGlobal("fetch", remote);
    await aq.instrument("openai-agents", { exclusive: true });
    agents.setTracingDisabled(false);
    const completion = { id: "chatcmpl_synthetic", object: "chat.completion", created: 1, model: "gpt-4.1-mini",
      choices: [{ index: 0, finish_reason: "stop", message: { role: "assistant", content: "hello" } }],
      usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } };
    const create = vi.fn(async () => completion);
    const client = { baseURL: "https://example.invalid", chat: { completions: { create } } };
    const model = new agents.OpenAIChatCompletionsModel(client as any, "gpt-4.1-mini");
    const agent = new agents.Agent({ name: "Synthetic", instructions: "Be brief.", model,
                                     modelSettings: { temperature: 0.2, topP: 1 } });
    const result = await agents.run(agent, "hi");
    await agents.getGlobalTraceProvider().forceFlush();
    expect(result.finalOutput).toBe("hello");
    expect(create).toHaveBeenCalledOnce();
    expect(remote).not.toHaveBeenCalled();
    const llm = exporter.getFinishedSpans().find((s) => s.attributes["openinference.span.kind"] === "LLM")!;
    expect(llm.attributes).toMatchObject({ "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 2,
      "llm.token_count.total": 12, "gen_ai.response.id": "chatcmpl_synthetic", "gen_ai.request.temperature": 0.2 });
    expect(JSON.parse(String(llm.attributes["gen_ai.output.messages"])))
      .toEqual([{ role: "assistant", parts: [{ type: "text", content: "hello" }] }]);
    expect(JSON.parse(String(llm.attributes["gen_ai.system_instructions"]))[0].content).toBe("Be brief.");
    expect(JSON.parse(String(llm.attributes["llm.invocation_parameters"]))).toEqual({ temperature: 0.2, top_p: 1 });
  });

  it("captures a real Responses model's known system instructions without network calls", async () => {
    const agents = await import("@openai/agents");
    const remote = vi.fn(async () => { throw new Error("Network is disabled in this test."); });
    vi.stubGlobal("fetch", remote);
    await aq.instrument("openai-agents", { exclusive: true });
    agents.setTracingDisabled(false);
    const response = { id: "resp_synthetic", object: "response", created_at: 1, status: "completed", error: null,
      incomplete_details: null, model: "gpt-4.1-mini", instructions: "Be brief.", max_output_tokens: 50,
      output: [{ id: "msg_synthetic", type: "message", status: "completed", role: "assistant",
                 content: [{ type: "output_text", text: "hello", annotations: [] }] }],
      usage: { input_tokens: 10, output_tokens: 2, total_tokens: 12,
               input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 0 } } };
    const create = vi.fn(async () => response);
    const model = new agents.OpenAIResponsesModel({ baseURL: "https://example.invalid", responses: { create } } as any,
                                                  "gpt-4.1-mini");
    const result = await agents.run(new agents.Agent({ name: "Synthetic", instructions: "Be brief.", model,
      modelSettings: { maxTokens: 50 } }), "hi");
    await agents.getGlobalTraceProvider().forceFlush();
    expect(result.finalOutput).toBe("hello");
    expect(create).toHaveBeenCalledOnce();
    expect(remote).not.toHaveBeenCalled();
    const llm = exporter.getFinishedSpans().find((s) => s.attributes["openinference.span.kind"] === "LLM")!;
    expect(JSON.parse(String(llm.attributes["gen_ai.system_instructions"])))
      .toEqual([{ type: "text", content: "Be brief." }]);
    expect(JSON.parse(String(llm.attributes["gen_ai.input.messages"])))
      .toEqual([{ role: "user", parts: [{ type: "text", content: "hi" }] }]);
    expect(llm.attributes["gen_ai.request.max_tokens"]).toBe(50);
    expect(agentsAttributes({ type: "response", _input: "hi", _response: { ...response, instructions: null } }))
      .not.toHaveProperty("gen_ai.system_instructions");
  });

  it("prefers reported usage including zero, keeps missing counts unknown and only records allowed settings", () => {
    const completion = { id: "c1", choices: [{ message: { role: "assistant", content: null,
      tool_calls: [{ id: "call1", type: "function", function: { name: "lookup", arguments: "{}" } }] } }],
      usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } };
    const base = { type: "generation", model: "gpt-x", output: [completion],
      model_config: { temperature: 0, top_p: 1, max_tokens: 50, reasoning_effort: "low",
                      api_key: "synthetic-secret", headers: { Authorization: "synthetic-secret" }, base_url: "private" } };
    const zero = agentsAttributes({ ...base, usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0 } });
    expect(zero).toMatchObject({ "gen_ai.usage.input_tokens": 0, "gen_ai.usage.output_tokens": 0, "llm.token_count.total": 0 });
    const partial = agentsAttributes({ ...base, usage: { input_tokens: 5 } });
    expect(partial["gen_ai.usage.input_tokens"]).toBe(5);
    expect(partial).not.toHaveProperty("gen_ai.usage.output_tokens");
    expect(partial).not.toHaveProperty("llm.token_count.total");
    expect(JSON.stringify(partial)).not.toContain("synthetic-secret");
    expect(JSON.parse(String(partial["llm.invocation_parameters"])))
      .toEqual({ temperature: 0, top_p: 1, max_tokens: 50, reasoning_effort: "low" });
    const unknown = agentsAttributes({ type: "generation", model: "gpt-x", output: [{ choices: completion.choices }] });
    expect(unknown).not.toHaveProperty("gen_ai.usage.input_tokens");
    expect(unknown).not.toHaveProperty("gen_ai.usage.output_tokens");
    const call = JSON.parse(String(unknown["gen_ai.output.messages"]))[0].parts[0];
    expect(call).toMatchObject({ type: "tool_call", id: "call1", name: "lookup", arguments: "{}" });
    const refused = agentsAttributes({ type: "generation", model: "gpt-x", output: [{
      choices: [{ message: { role: "assistant", content: null, refusal: "I cannot help with that." } }],
    }] });
    expect(JSON.parse(String(refused["gen_ai.output.messages"])))
      .toEqual([{ role: "assistant", parts: [{ type: "text", content: "I cannot help with that." }] }]);
  });

  it("turns an agent run with a tool call into nested spans", async () => {
    const agents = await import("@openai/agents");
    await aq.instrument("openai-agents", { exclusive: true });
    agents.setTracingDisabled(false);

    let turn = 0;
    const model = {
      async getResponse(request: any) {
        turn += 1;
        const span = agents.createGenerationSpan({ data: { model: "fake-model", input: [{ role: "user", content: "Weather in Paris?" }] } });
        span.start();
        const output = turn === 1
          ? [{ type: "function_call", callId: "call_1", name: "get_weather", arguments: '{"city":"Paris"}', status: "completed" }]
          : [{ type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text: "Sunny." }] }];
        span.spanData.output = output as any;
        span.spanData.usage = { input_tokens: 12, output_tokens: 4 };
        span.end();
        return { usage: new agents.Usage({ requests: 1, inputTokens: 12, outputTokens: 4, totalTokens: 16 }), output,
                 responseId: `resp_${turn}`, request };
      },
      async *getStreamedResponse() {
        throw new Error("not used");
      },
    };
    const getWeather = agents.tool({
      name: "get_weather", description: "Weather for a city.", parameters: z.object({ city: z.string() }),
      execute: async ({ city }: { city: string }) => `Sunny in ${city}`,
    });
    const agent = new agents.Agent({ name: "Weather agent", instructions: "Answer.", model: model as any,
                                     tools: [getWeather] });
    const result = await aq.span("aq.eval.task", () => agents.run(agent, "Weather in Paris?"));
    expect(result.finalOutput).toBe("Sunny.");
    await agents.getGlobalTraceProvider().forceFlush();

    const spans = exporter.getFinishedSpans();
    const agentSpan = byName(spans, "Weather agent");
    expect(agentSpan.attributes["openinference.span.kind"]).toBe("AGENT");
    expect(agentSpan.attributes["gen_ai.agent.name"]).toBe("Weather agent");
    const toolSpan = byName(spans, "get_weather");
    expect(toolSpan.attributes).toMatchObject({ "gen_ai.operation.name": "execute_tool", "tool.name": "get_weather",
                                                "output.value": "Sunny in Paris" });
    const llm = spans.find((s) => s.attributes["openinference.span.kind"] === "LLM")!;
    expect(llm.attributes).toMatchObject({ "gen_ai.request.model": "fake-model", "gen_ai.usage.input_tokens": 12,
                                           "gen_ai.usage.output_tokens": 4 });
    expect(JSON.parse(String(llm.attributes["gen_ai.input.messages"]))[0].parts[0].content).toBe("Weather in Paris?");
    expect(JSON.parse(String(llm.attributes["gen_ai.output.messages"]))[0].parts[0].id).toBe("call_1");
    // The workflow nests under the span that was active when it started, so an eval row holds its agent spans.
    const chain = ancestors(spans, toolSpan).map((s) => s.name);
    expect(chain).toContain("Weather agent");
    expect(chain).toContain("Agent workflow");
    expect(chain.at(-1)).toBe("aq.eval.task");
    expect(new Set(spans.map((s) => s.spanContext().traceId)).size).toBe(1);
  });

  it("maps response spans and handoffs", () => {
    const attrs = agentsAttributes({ type: "response", response_id: "r1", _input: "hi",
      _response: { model: "gpt-x", usage: { input_tokens: 3, output_tokens: 2, total_tokens: 5 },
                   output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "hello" }] },
                            { type: "function_call", call_id: "c1", name: "lookup", arguments: "{}" }] } });
    expect(attrs).toMatchObject({ "gen_ai.request.model": "gpt-x", "llm.token_count.total": 5, "gen_ai.response.id": "r1" });
    const out = JSON.parse(String(attrs["gen_ai.output.messages"]));
    expect(out[0]).toEqual({ role: "assistant", parts: [{ type: "text", content: "hello" }] });
    expect(out[1].parts[0]).toMatchObject({ type: "tool_call", name: "lookup", id: "c1" });
    const hand = agentsAttributes({ type: "handoff", from_agent: "Triage", to_agent: "Billing" });
    expect(hand).toMatchObject({ "graph.node.id": "Billing", "graph.node.parent_id": "Triage" });
  });

  it("refuses a framework it does not know", async () => {
    await expect(aq.instrument("crewai" as any)).rejects.toThrow(/langgraph or openai-agents/);
  });
});

describe("instrument langgraph", () => {
  it("keeps estimated tokens unknown and preserves measured zero", () => {
    const run = { id: "r1", name: "Synthetic", run_type: "llm", inputs: { prompts: ["hi"] },
      outputs: { generations: [[{ text: "hello" }]],
        llmOutput: { estimatedTokenUsage: { promptTokens: 10, completionTokens: 2, totalTokens: 12 } } } };
    const estimated = langgraphAttributes(run, true);
    expect(estimated).not.toHaveProperty("gen_ai.usage.input_tokens");
    expect(estimated).not.toHaveProperty("gen_ai.usage.output_tokens");
    expect(estimated).not.toHaveProperty("llm.token_count.total");
    const measured = langgraphAttributes({ ...run, outputs: { ...run.outputs,
      llmOutput: { ...run.outputs.llmOutput, tokenUsage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 } } } }, true);
    expect(measured).toMatchObject({ "gen_ai.usage.input_tokens": 0, "gen_ai.usage.output_tokens": 0, "llm.token_count.total": 0 });
  });

  it("turns a graph with a model and a tool into nested spans with the thread as session", async () => {
    const handler = await aq.instrument("langgraph");
    expect(await aq.instrument("langgraph")).toBe(handler);
    const { StateGraph, MessagesAnnotation, START, END } = await import("@langchain/langgraph");
    const { FakeListChatModel } = await import("@langchain/core/utils/testing");
    const { tool } = await import("@langchain/core/tools");
    const { HumanMessage } = await import("@langchain/core/messages");

    const lookup = tool(async ({ city }: { city: string }) => `Sunny in ${city}`,
      { name: "lookup_weather", description: "Weather.", schema: z.object({ city: z.string() }) });
    const llm = new FakeListChatModel({ responses: ["It is sunny."] });
    const graph = new StateGraph(MessagesAnnotation)
      .addNode("weather", async () => ({ messages: [new HumanMessage(await lookup.invoke({ city: "Paris" }))] }))
      .addNode("answer", async (state) => ({ messages: [await llm.invoke(state.messages)] }))
      .addEdge(START, "weather").addEdge("weather", "answer").addEdge("answer", END)
      .compile();

    const out = await graph.invoke({ messages: [new HumanMessage("Weather in Paris?")] },
                                   { configurable: { thread_id: "thread-7" } });
    expect(out.messages.at(-1)?.content).toBe("It is sunny.");

    const spans = exporter.getFinishedSpans();
    const root = spans.find((s) => !s.parentSpanContext)!;
    expect(root.attributes["openinference.span.kind"]).toBe("AGENT");
    expect(root.attributes["session.id"]).toBe("thread-7");
    const toolSpan = byName(spans, "lookup_weather");
    expect(toolSpan.attributes).toMatchObject({ "openinference.span.kind": "TOOL", "tool.name": "lookup_weather",
                                                "gen_ai.tool.call.result": "Sunny in Paris", "session.id": "thread-7" });
    const llmSpan = spans.find((s) => s.attributes["openinference.span.kind"] === "LLM")!;
    const input = JSON.parse(String(llmSpan.attributes["gen_ai.input.messages"]));
    expect(input[0]).toEqual({ role: "user", parts: [{ type: "text", content: "Weather in Paris?" }] });
    const output = JSON.parse(String(llmSpan.attributes["gen_ai.output.messages"]));
    expect(output[0].parts[0].content).toBe("It is sunny.");
    expect(llmSpan.attributes["graph.node.id"]).toBe("answer");
    // Every span belongs to the one trace of the graph run.
    expect(new Set(spans.map((s) => s.spanContext().traceId)).size).toBe(1);
  });
});
