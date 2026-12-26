import Anthropic from "@anthropic-ai/sdk";
import { zodOutputFormat } from "@anthropic-ai/sdk/helpers/zod";
import { VERSION as SDK_VERSION } from "@anthropic-ai/sdk/version";
import { context, propagation, SpanKind, SpanStatusCode, trace } from "@opentelemetry/api";
import { InMemorySpanExporter, SimpleSpanProcessor, type ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";

import * as aq from "../src/index.js";

// These tests also run on the oldest SDK the package accepts, which lacks two things the newest one has.
const [sdkMajor, sdkMinor] = SDK_VERSION.split(".").map(Number) as [number, number];
const sdkSince = (major: number, minor: number): boolean =>
  sdkMajor > major || (sdkMajor === major && sdkMinor >= minor);
const SDK_WRITES_SPANS = sdkSince(0, 134);
const SDK_HAS_THREADS = sdkSince(1, 4);

const MODEL = "claude-sonnet-4-6";
const SYSTEM = "You classify invoices.";
const QUESTION = "Taxi to the airport, 42 EUR";
// 100 new input tokens, 30 read from the cache and 10 written to it, of which 4 for one hour.
const USAGE = { input_tokens: 100, output_tokens: 20, cache_read_input_tokens: 30, cache_creation_input_tokens: 10,
                cache_creation: { ephemeral_1h_input_tokens: 4, ephemeral_5m_input_tokens: 6 } };
const PARAMS = { model: MODEL, max_tokens: 64, temperature: 0.2, system: SYSTEM,
                 messages: [{ role: "user" as const, content: QUESTION }] };

function message(usage: object = USAGE): Record<string, any> {
  return { id: "msg_1", type: "message", role: "assistant", model: MODEL, stop_reason: "end_turn",
           stop_sequence: null, content: [{ type: "text", text: "Category: travel" }], usage };
}

const EVENTS: Array<Record<string, any>> = [
  { type: "message_start",
    message: { ...message({ input_tokens: 100, output_tokens: 1, cache_read_input_tokens: 0,
                            cache_creation_input_tokens: 0 }), content: [], stop_reason: null } },
  { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Category: " } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "travel" } },
  { type: "content_block_stop", index: 0 },
  { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 12 } },
  { type: "message_stop" },
];

/** An SDK client that gets its answers from this file. Nothing goes to the network. */
function sdkClient(answer: { body?: object; status?: number } = {}, Client: typeof Anthropic = Anthropic): Anthropic {
  const fetch = async (_url: unknown, init?: { body?: unknown }): Promise<Response> => {
    if (JSON.parse(String(init?.body)).stream) {
      const text = EVENTS.map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join("");
      return new Response(text, { headers: { "content-type": "text/event-stream" } });
    }
    return new Response(JSON.stringify(answer.body ?? message()),
                        { status: answer.status ?? 200, headers: { "content-type": "application/json" } });
  };
  return new Client({ apiKey: "not-a-real-key", maxRetries: 0, fetch: fetch as any, openTelemetry: { traces: true } });
}

/** A client that is not from the SDK: `create` returns what `answer` returns. */
function fakeClient(answer: (params: any) => unknown) {
  return { messages: { create: (params: any): any => answer(params) } };
}

async function* events(list: Array<Record<string, any>>, failure?: Error) {
  yield* list;
  if (failure) throw failure;
}

let exporter: InMemorySpanExporter;

beforeEach(() => {
  exporter = new InMemorySpanExporter();
  new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] }).register();
});

afterEach(() => {
  trace.disable();
  context.disable();
  propagation.disable();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

/** The finished spans of the wrapper, without the spans the SDK writes itself. */
function ours(): ReadableSpan[] {
  return exporter.getFinishedSpans().filter((s) => s.instrumentationScope.name === "aq-sdk-ts.anthropic");
}

function sdkSpans(): ReadableSpan[] {
  return exporter.getFinishedSpans().filter((s) => s.instrumentationScope.name.startsWith("com.anthropic.sdk"));
}

function only(): ReadableSpan {
  const spans = ours();
  expect(spans).toHaveLength(1);
  return spans[0]!;
}

function content(span: ReadableSpan, key: string): unknown {
  return JSON.parse(String(span.attributes[key]));
}

const CONTENT_KEYS = ["gen_ai.system_instructions", "gen_ai.input.messages", "gen_ai.output.messages"];

describe("wrapAnthropic", () => {
  it("traces a plain call with the attributes of the Python wrapper", async () => {
    const client = aq.wrapAnthropic(sdkClient(), { agentName: "invoice-agent", taskId: "task-7" });
    const result = await client.messages.create(PARAMS);
    expect(result).toEqual(message());

    const span = only();
    expect(span.name).toBe(`chat ${MODEL}`);
    expect(span.kind).toBe(SpanKind.CLIENT);
    expect(span.status.code).toBe(SpanStatusCode.OK);
    expect(span.attributes).toMatchObject({
      "gen_ai.operation.name": "chat", "gen_ai.provider.name": "anthropic",
      "gen_ai.request.model": MODEL, "gen_ai.request.max_tokens": 64, "gen_ai.request.temperature": 0.2,
      "gen_ai.agent.name": "invoice-agent", "aq.task_id": "task-7",
      "gen_ai.response.model": MODEL, "gen_ai.response.id": "msg_1", "gen_ai.response.finish_reasons": ["end_turn"],
      // Input tokens include the cache reads and writes: 100 + 30 + 10.
      "gen_ai.usage.input_tokens": 140, "gen_ai.usage.output_tokens": 20,
      "gen_ai.usage.cache_read.input_tokens": 30, "gen_ai.usage.cache_creation.input_tokens": 10,
      "aq.usage.cache_creation.ephemeral_1h_input_tokens": 4,
    });
    expect(content(span, "gen_ai.system_instructions")).toEqual([{ type: "text", content: SYSTEM }]);
    expect(content(span, "gen_ai.input.messages")).toEqual(
      [{ role: "user", parts: [{ type: "text", content: QUESTION }] }]);
    expect(content(span, "gen_ai.output.messages")).toEqual(
      [{ role: "assistant", parts: [{ type: "text", content: "Category: travel" }], finish_reason: "end_turn" }]);
    // The wrapper traces only, and the whole request is on the span.
    const others = Object.keys(span.attributes).filter((key) => !key.startsWith("gen_ai.") && !key.startsWith("aq."));
    expect(others).toEqual([]);
    expect(Object.keys(span.attributes).filter((key) => key.startsWith("humax.override.") || key.startsWith("aq.override."))).toEqual([]);
    expect(span.attributes).not.toHaveProperty("aq.content.not_recorded");

    // The SDK's own span is under ours, so the Workbench counts the call once.
    expect(sdkSpans()).toHaveLength(SDK_WRITES_SPANS ? 1 : 0);
    for (const sdk of sdkSpans()) expect(sdk.parentSpanContext?.spanId).toBe(span.spanContext().spanId);
  });

  it("writes zero cache tokens for a call that used no cache, and where the request ran", async () => {
    const usage = { input_tokens: 7, output_tokens: 3, inference_geo: "eu" };
    await aq.wrapAnthropic(sdkClient({ body: message(usage) })).messages.create(PARAMS);
    const span = only();
    expect(span.attributes).toMatchObject({
      "gen_ai.usage.input_tokens": 7, "gen_ai.usage.output_tokens": 3,
      "gen_ai.usage.cache_read.input_tokens": 0, "gen_ai.usage.cache_creation.input_tokens": 0,
      "cloud.region": "eu",
    });
    expect(span.attributes).not.toHaveProperty("aq.usage.cache_creation.ephemeral_1h_input_tokens");
  });

  it("traces a streamed call when the caller has read the stream", async () => {
    const client = aq.wrapAnthropic(sdkClient());
    const stream = await client.messages.create({ ...PARAMS, stream: true });
    expect(ours()).toHaveLength(0);
    const seen: string[] = [];
    for await (const event of stream) seen.push(event.type);
    expect(seen).toEqual(EVENTS.map((event) => event.type));

    const span = only();
    expect(span.name).toBe(`chat ${MODEL}`);
    expect(span.status.code).toBe(SpanStatusCode.OK);
    expect(span.attributes).toMatchObject({
      "gen_ai.request.model": MODEL, "gen_ai.response.model": MODEL, "gen_ai.response.id": "msg_1",
      "gen_ai.response.finish_reasons": ["end_turn"],
      "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 12,
      "gen_ai.usage.cache_read.input_tokens": 0, "gen_ai.usage.cache_creation.input_tokens": 0,
    });
    expect(content(span, "gen_ai.output.messages")).toEqual(
      [{ role: "assistant", parts: [{ type: "text", content: "Category: travel" }], finish_reason: "end_turn" }]);
    expect(sdkSpans()).toHaveLength(SDK_WRITES_SPANS ? 1 : 0);
    for (const sdk of sdkSpans()) expect(sdk.parentSpanContext?.spanId).toBe(span.spanContext().spanId);
  });

  it("ends the span without an error when the caller stops reading a stream early", async () => {
    const stream = await aq.wrapAnthropic(sdkClient()).messages.create({ ...PARAMS, stream: true });
    for await (const event of stream) {
      if (event.type === "content_block_delta") break;
    }
    const span = only();
    expect(span.status.code).toBe(SpanStatusCode.UNSET);
    expect(span.attributes["gen_ai.response.id"]).toBe("msg_1");
    expect(content(span, "gen_ai.output.messages")).toEqual(
      [{ role: "assistant", parts: [{ type: "text", content: "Category: " }] }]);
  });

  it("builds the tool calls of a stream, and records a stream that fails", async () => {
    const boom = new Error("connection lost");
    const list = [
      EVENTS[0]!,
      { type: "content_block_start", index: 0, content_block: { type: "tool_use", id: "toolu_1", name: "lookup", input: {} } },
      { type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json: "{\"id\"" } },
      { type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json: ": 7}" } },
    ];
    const client = aq.wrapAnthropic(fakeClient(async () => events(list, boom)));
    const stream = await client.messages.create({ ...PARAMS, stream: true });
    const read = (async () => {
      for await (const event of stream) void event;
    })();
    await expect(read).rejects.toBe(boom);

    const span = only();
    expect(span.status).toEqual({ code: SpanStatusCode.ERROR, message: "Error" });
    expect(span.events.map((event) => event.name)).toEqual(["exception"]);
    expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(100);
    expect(content(span, "gen_ai.output.messages")).toEqual(
      [{ role: "assistant", parts: [{ type: "tool_call", id: "toolu_1", name: "lookup", arguments: "{\"id\":7}" }] }]);
  });

  it("traces messages.stream as one call", async () => {
    const client = aq.wrapAnthropic(sdkClient());
    const stream = client.messages.stream(PARAMS);
    const texts: string[] = [];
    stream.on("text", (text) => texts.push(text));
    const final = await stream.finalMessage();
    expect(texts.join("")).toBe("Category: travel");
    expect(final.content).toEqual([expect.objectContaining({ type: "text", text: "Category: travel" })]);

    const span = only();
    expect(span.attributes).toMatchObject({
      "gen_ai.response.id": "msg_1", "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 12,
    });
    expect(content(span, "gen_ai.input.messages")).toEqual(
      [{ role: "user", parts: [{ type: "text", content: QUESTION }] }]);
    expect(content(span, "gen_ai.output.messages")).toEqual(
      [{ role: "assistant", parts: [{ type: "text", content: "Category: travel" }], finish_reason: "end_turn" }]);
    expect(sdkSpans().length > 0).toBe(SDK_WRITES_SPANS);
    for (const sdk of sdkSpans()) expect(sdk.parentSpanContext?.spanId).toBe(span.spanContext().spanId);
  });

  it("does not put a model call made in a stream handler under the span of the stream", async () => {
    const client = aq.wrapAnthropic(sdkClient());
    const agent = trace.getTracer("test").startSpan("agent");
    await context.with(trace.setSpan(context.active(), agent), async () => {
      const stream = client.messages.stream(PARAMS);
      let inner: Promise<unknown> | undefined;
      stream.on("text", () => { inner ??= Promise.resolve(client.messages.create(PARAMS)); });
      await stream.finalMessage();
      await inner;
    });
    agent.end();
    const spans = ours();
    expect(spans).toHaveLength(2);
    // A model span under a model span would lose its tokens in the Workbench.
    for (const span of spans) expect(span.parentSpanContext?.spanId).toBe(agent.spanContext().spanId);
    expect(spans.map((span) => span.attributes["gen_ai.usage.output_tokens"]).sort()).toEqual([12, 20]);
  });

  it("records an error from the API and throws it again as it is", async () => {
    const body = { type: "error", error: { type: "not_found_error", message: "No such model." } };
    const client = aq.wrapAnthropic(sdkClient({ body, status: 404 }));
    const error = await client.messages.create(PARAMS).then(() => undefined, (e: unknown) => e);
    expect(error).toBeInstanceOf(Anthropic.NotFoundError);

    const span = only();
    expect(span.status).toEqual({ code: SpanStatusCode.ERROR, message: "NotFoundError" });
    expect(span.events.map((event) => event.name)).toEqual(["exception"]);
    expect(span.attributes["gen_ai.request.model"]).toBe(MODEL);
    expect(span.attributes).not.toHaveProperty("gen_ai.usage.input_tokens");
    expect(span.attributes).not.toHaveProperty("gen_ai.output.messages");
  });

  it("throws the same error object, from a promise and from the call itself", async () => {
    const boom = new TypeError("bad request");
    await expect(aq.wrapAnthropic(fakeClient(async () => { throw boom; })).messages.create(PARAMS)).rejects.toBe(boom);
    let thrown: unknown;
    try {
      aq.wrapAnthropic(fakeClient(() => { throw boom; })).messages.create(PARAMS);
    } catch (error) {
      thrown = error;
    }
    expect(thrown).toBe(boom);
    const spans = ours();
    expect(spans).toHaveLength(2);
    for (const span of spans) expect(span.status).toEqual({ code: SpanStatusCode.ERROR, message: "TypeError" });
  });

  it("runs the customer's redaction on every text", async () => {
    const redact = (text: string): string => text.replace(/\d+/g, "#");
    await aq.wrapAnthropic(sdkClient({ body: { ...message(), content: [{ type: "text", text: "Total 42" }] } }),
                           { redact }).messages.create(PARAMS);
    const span = only();
    expect(content(span, "gen_ai.input.messages")).toEqual(
      [{ role: "user", parts: [{ type: "text", content: "Taxi to the airport, # EUR" }] }]);
    expect(content(span, "gen_ai.output.messages")).toEqual(
      [{ role: "assistant", parts: [{ type: "text", content: "Total #" }], finish_reason: "end_turn" }]);
  });

  it("leaves content out when the redaction returns null", async () => {
    await aq.wrapAnthropic(sdkClient(), { redact: () => null }).messages.create(PARAMS);
    const span = only();
    for (const key of CONTENT_KEYS) expect(span.attributes).not.toHaveProperty(key);
    expect(span.attributes).not.toHaveProperty("aq.redaction.failed");
    expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(140);
  });

  it("writes no content at all when the redaction throws", async () => {
    const redact = (): string => { throw new Error("redaction is down"); };
    const result = await aq.wrapAnthropic(sdkClient(), { redact }).messages.create(PARAMS);
    expect(result.id).toBe("msg_1");
    const span = only();
    for (const key of CONTENT_KEYS) expect(span.attributes).not.toHaveProperty(key);
    expect(span.attributes["aq.redaction.failed"]).toBe(true);
    expect(span.attributes["gen_ai.usage.input_tokens"]).toBe(140);
  });

  it("counts what the request held that the span does not carry", async () => {
    const image = { type: "image", source: { type: "base64", media_type: "image/png", data: "AAAA" } };
    const document = { type: "document", source: { type: "text", media_type: "text/plain", data: "An invoice." } };
    const tool = { name: "lookup", description: "Look an invoice up.", input_schema: { type: "object" } };
    await aq.wrapAnthropic(sdkClient()).messages.create({
      ...PARAMS, tools: [tool, { ...tool, name: "save", strict: true }], tool_choice: { type: "auto" },
      messages: [
        { role: "user", content: [{ type: "text", text: "Read these." }, image, document] },
        { role: "assistant", content: [{ type: "tool_use", id: "toolu_1", name: "lookup", input: { id: 7 } }] },
        { role: "user", content: [{ type: "tool_result", tool_use_id: "toolu_1",
                                    content: [{ type: "text", text: "found" }, image] }] },
      ],
    } as any);
    const span = only();
    // Kinds in order of name, as the Python wrapper writes them.
    expect(span.attributes["aq.content.not_recorded"]).toBe("{\"document\":1,\"image\":2,\"tool_choice\":1,\"tools\":2}");
    expect(content(span, "gen_ai.input.messages")).toEqual([
      { role: "user", parts: [{ type: "text", content: "Read these." }] },
      { role: "assistant", parts: [{ type: "tool_call", id: "toolu_1", name: "lookup", arguments: "{\"id\":7}" }] },
      { role: "user", parts: [{ type: "tool_call_response", id: "toolu_1", response: "found" }] },
    ]);
  });

  it("says that messages.parse sent an output format, so a replay never drops the schema", async () => {
    const answer = { body: { ...message(), content: [{ type: "text", text: "{\"category\":\"travel\"}" }] } };
    const parsed = await aq.wrapAnthropic(sdkClient(answer)).messages.parse({
      ...PARAMS, output_config: { format: zodOutputFormat(z.object({ category: z.string() })) },
    });
    expect(parsed.parsed_output).toEqual({ category: "travel" });
    expect(only().attributes["aq.content.not_recorded"]).toBe("{\"output_format\":1}");
  });

  it("says that messages.create sent an output format, under either of its two names", async () => {
    const format = { type: "json_schema" as const, schema: { type: "object" } };
    const client = aq.wrapAnthropic(sdkClient());
    await client.messages.create({ ...PARAMS, output_config: { effort: "low", format } });
    expect(only().attributes["aq.content.not_recorded"]).toBe("{\"output_format\":1}");

    // The older name, which the beta API still takes. This SDK version has no type for it on `messages.create`.
    exporter.reset();
    await client.messages.create({ ...PARAMS, output_format: format } as any);
    expect(only().attributes["aq.content.not_recorded"]).toBe("{\"output_format\":1}");
  });

  it("does not take an effort alone for an output format", async () => {
    await aq.wrapAnthropic(sdkClient()).messages.create({ ...PARAMS, output_config: { effort: "low" } });
    expect(only().attributes).not.toHaveProperty("aq.content.not_recorded");
  });

  it("drops the earliest messages of a conversation that is too large", async () => {
    const big = "x".repeat(300_000);
    await aq.wrapAnthropic(sdkClient()).messages.create({ ...PARAMS, messages: [
      { role: "user", content: `${big}1` }, { role: "assistant", content: `${big}2` }, { role: "user", content: `${big}3` },
    ] });
    const span = only();
    expect(span.attributes["aq.content.truncated"]).toBe(true);
    const kept = content(span, "gen_ai.input.messages") as Array<{ role: string; parts: Array<{ content: string }> }>;
    expect(kept.map((m) => [m.role, m.parts[0]!.content.slice(-1)])).toEqual([["assistant", "2"], ["user", "3"]]);
  });

  it("keeps withResponse, asResponse and parse working", async () => {
    const client = aq.wrapAnthropic(sdkClient());
    const { data, response } = await client.messages.create(PARAMS).withResponse();
    expect(data.id).toBe("msg_1");
    expect(response.status).toBe(200);
    expect(only().attributes["gen_ai.usage.input_tokens"]).toBe(140);

    exporter.reset();
    const parsed = await client.messages.parse(PARAMS);
    expect(parsed.id).toBe("msg_1");
    expect(only().attributes["gen_ai.usage.input_tokens"]).toBe(140);

    // A raw response is not read by the wrapper, so its span holds the request only.
    exporter.reset();
    const raw = await client.messages.create(PARAMS).asResponse();
    expect(await raw.json()).toEqual(message());
    await vi.waitFor(() => expect(ours()).toHaveLength(1));
    const span = only();
    expect(span.attributes["gen_ai.request.model"]).toBe(MODEL);
    expect(span.attributes).not.toHaveProperty("gen_ai.response.id");
  });

  it("wraps a client once, and keeps the wrapper on a withOptions copy", async () => {
    const client = sdkClient();
    const wrapped = aq.wrapAnthropic(client, { agentName: "invoice-agent" });
    expect(wrapped).toBe(client);
    expect(wrapped).toBeInstanceOf(Anthropic);
    const create = wrapped.messages.create;
    expect(aq.wrapAnthropic(wrapped, { agentName: "other" }).messages.create).toBe(create);

    await wrapped.withOptions({ timeout: 5_000 }).messages.create(PARAMS);
    expect(only().attributes["gen_ai.agent.name"]).toBe("invoice-agent");
  });

  it("reads the provider from the client, and takes it from the options for a wrapper that hides it", async () => {
    const sdk = sdkClient();
    await aq.wrapAnthropic({ inner: { sdk }, messages: sdk.messages }).messages.create(PARAMS);
    expect(only().attributes["gen_ai.provider.name"]).toBe("anthropic");

    // The cloud clients are in other packages, so these stand in for them. The wrapper goes by the class name.
    class AnthropicVertex extends Anthropic { region = "europe-west1"; }
    class AnthropicGoogleCloud extends Anthropic {}
    exporter.reset();
    await aq.wrapAnthropic(sdkClient({}, AnthropicVertex)).messages.create(PARAMS);
    expect(only().attributes).toMatchObject({ "gen_ai.provider.name": "gcp.vertex_ai", "cloud.region": "europe-west1" });
    exporter.reset();
    await aq.wrapAnthropic(sdkClient({}, AnthropicGoogleCloud)).messages.create(PARAMS);
    expect(only().attributes).not.toHaveProperty("gen_ai.provider.name");

    exporter.reset();
    const hidden = fakeClient(async () => message());
    await aq.wrapAnthropic(hidden, { provider: "aws.bedrock", region: "eu-west-1" }).messages.create(PARAMS);
    expect(only().attributes).toMatchObject({ "gen_ai.provider.name": "aws.bedrock", "cloud.region": "eu-west-1" });

    exporter.reset();
    await aq.wrapAnthropic(fakeClient(async () => message())).messages.create({ ...PARAMS, model: undefined });
    expect(only().name).toBe("chat");
    expect(only().attributes).not.toHaveProperty("gen_ai.provider.name");

    expect(() => aq.wrapAnthropic({} as any)).toThrow(aq.AQError);
  });

  it("names the agent and the run from the environment", async () => {
    vi.stubEnv("AQ_AGENT_NAME", "env-agent");
    vi.stubEnv("AQ_RUN_ID", "run-9");
    await aq.wrapAnthropic(sdkClient()).messages.create(PARAMS);
    expect(only().attributes).toMatchObject({ "gen_ai.agent.name": "env-agent", "aq.run_id": "run-9" });
  });

  it("never stops a model call when tracing fails", async () => {
    vi.spyOn(trace, "getTracer").mockImplementation(() => { throw new Error("no tracer"); });
    const client = aq.wrapAnthropic(fakeClient(async (params) => (params.stream ? events(EVENTS) : message())));
    expect((await client.messages.create(PARAMS)).id).toBe("msg_1");
    const seen: string[] = [];
    for await (const event of await client.messages.create({ ...PARAMS, stream: true })) seen.push(event.type);
    expect(seen).toHaveLength(EVENTS.length);
    expect(ours()).toHaveLength(0);
  });

  it("traces client.beta.messages (create, stream, parse) and keeps it wrapped across withOptions", async () => {
    class AnthropicVertex extends Anthropic { region = "europe-west1"; }
    const vertex = aq.wrapAnthropic(sdkClient({}, AnthropicVertex));
    await vertex.beta.messages.create(PARAMS);
    expect(only().attributes["gen_ai.provider.name"]).toBe("gcp.vertex_ai");

    exporter.reset();
    const client = aq.wrapAnthropic(sdkClient({ body: { ...message(), content: [{ type: "text", text: "{\"category\":\"travel\"}" }] } }),
                                   { agentName: "beta-agent" });
    const derived = client.withOptions({ timeout: 5_000 });

    const msg = await derived.beta.messages.create(PARAMS);
    expect(msg.id).toBe("msg_1");
    expect(only().attributes["gen_ai.agent.name"]).toBe("beta-agent");
    expect(only().attributes["gen_ai.usage.output_tokens"]).toBe(20);

    exporter.reset();
    const stream = derived.beta.messages.stream(PARAMS);
    const final = await stream.finalMessage();
    expect(final.id).toBe("msg_1");
    expect(only().attributes["gen_ai.usage.output_tokens"]).toBe(12);
    for (const sdk of sdkSpans()) expect(sdk.parentSpanContext?.spanId).toBe(only().spanContext().spanId);

    exporter.reset();
    expect(aq.wrapAnthropic(derived).beta.messages.create).toBe(derived.beta.messages.create);
    const parsed = await derived.beta.messages.parse({
      ...PARAMS, output_format: zodOutputFormat(z.object({ category: z.string() })),
    });
    expect(parsed.parsed_output).toEqual({ category: "travel" });
    expect(only().attributes["aq.content.not_recorded"]).toBe("{\"output_format\":1}");
  });

  it("records plain custom tool definitions with gen_ai.tool.definitions and aq.content.tools_recorded", async () => {
    const tool = { name: "lookup_invoice", description: "Reads one invoice.",
                   input_schema: { type: "object" as const, properties: { id: { type: "string" } }, required: ["id"] } };
    const second = { name: "second_tool", input_schema: { type: "object" }, cache_control: { type: "ephemeral" } };
    const expectedDefs = [
      { type: "function", name: "lookup_invoice", description: "Reads one invoice.", parameters: tool.input_schema },
      { type: "function", name: "second_tool", parameters: { type: "object" } },
    ];

    const sentBodies: Array<Record<string, any>> = [];
    const client = aq.wrapAnthropic(new Anthropic({
      apiKey: "k", maxRetries: 0,
      fetch: (async (_url: unknown, init?: { body?: unknown }) => {
        sentBodies.push(JSON.parse(String(init?.body)));
        return new Response(JSON.stringify(message()), { headers: { "content-type": "application/json" } });
      }) as any,
    }));

    const originalTools = [{ ...tool }, { ...second }];
    await client.messages.create({ ...PARAMS, tools: originalTools as any });
    const span = only();
    expect(content(span, "gen_ai.tool.definitions")).toEqual(expectedDefs);
    expect(span.attributes["aq.content.tools_recorded"]).toBe(2);
    expect(span.attributes).not.toHaveProperty("aq.content.not_recorded");
    // R3: zero payload mutation of caller request or tools array.
    expect(sentBodies[0]!.tools).toEqual(originalTools);

    // Combined with tool_choice: definitions still recorded, only tool_choice goes to not_recorded.
    exporter.reset();
    await client.messages.create({ ...PARAMS, tools: [tool as any], tool_choice: { type: "any" } });
    expect(only().attributes["aq.content.tools_recorded"]).toBe(1);
    expect(only().attributes["aq.content.not_recorded"]).toBe("{\"tool_choice\":1}");
  });

  it("leaves tool definitions unrecorded in full when any definition cannot be carried or fails redaction", async () => {
    const tool = { name: "lookup_invoice", description: "Reads one invoice.",
                   input_schema: { type: "object", properties: { id: { type: "string" } } } };

    for (const tools of [
      [tool, { type: "web_search_20250305", name: "web_search" }],
      [tool, { ...tool, name: "extra_field_tool", input_examples: [{ id: "42" }] }],
      [{ ...tool, description: "x".repeat(750_000) }],
      [{ name: "no_schema" }],
    ]) {
      exporter.reset();
      await aq.wrapAnthropic(sdkClient()).messages.create({ ...PARAMS, tools: tools as any });
      const span = only();
      expect(span.attributes).not.toHaveProperty("gen_ai.tool.definitions");
      expect(span.attributes).not.toHaveProperty("aq.content.tools_recorded");
      expect(content(span, "aq.content.not_recorded")).toEqual({ tools: tools.length });
    }

    // Redaction: masking preserves recording; returning null, renaming tool, or invalid JSON suppresses it; throwing drops all content.
    exporter.reset();
    await aq.wrapAnthropic(sdkClient(), {
      redact: (text) => text.replace("Reads one invoice.", "[masked]"),
    }).messages.create({ ...PARAMS, tools: [tool as any] });
    expect(content(only(), "gen_ai.tool.definitions")).toEqual([
      { type: "function", name: "lookup_invoice", description: "[masked]", parameters: tool.input_schema },
    ]);
    expect(only().attributes["aq.content.tools_recorded"]).toBe(1);
    expect(only().attributes).not.toHaveProperty("aq.content.not_recorded");

    for (const redact of [
      (text: string) => (text.includes("parameters") ? null : text),
      (text: string) => text.replace("lookup_invoice", "renamed"),
      (text: string) => text.replace('"parameters":{', '"parameters":'),
    ]) {
      exporter.reset();
      await aq.wrapAnthropic(sdkClient(), { redact }).messages.create({ ...PARAMS, tools: [tool as any] });
      const span = only();
      expect(span.attributes).not.toHaveProperty("gen_ai.tool.definitions");
      expect(span.attributes).not.toHaveProperty("aq.content.tools_recorded");
      expect(content(span, "aq.content.not_recorded")).toEqual({ tools: 1 });
      expect(span.attributes).toHaveProperty("gen_ai.input.messages");
    }

    exporter.reset();
    await aq.wrapAnthropic(sdkClient(), {
      redact: (text) => { if (text.includes("parameters")) throw new Error("redactor down"); return text; },
    }).messages.create({ ...PARAMS, tools: [tool as any] });
    const failed = only();
    expect(failed.attributes["aq.redaction.failed"]).toBe(true);
    expect(content(failed, "aq.content.not_recorded")).toEqual({ tools: 1 });
    for (const key of ["gen_ai.system_instructions", "gen_ai.input.messages", "gen_ai.tool.definitions",
                       "aq.content.tools_recorded"]) {
      expect(failed.attributes).not.toHaveProperty(key);
    }

    // Non-JSON-serializable schema bails cleanly without calling redact on "[object Object]".
    exporter.reset();
    const redactSpy = vi.fn((text: string) => text);
    await aq.wrapAnthropic(fakeClient(async () => message()), { redact: redactSpy }).messages.create({
      ...PARAMS, tools: [{ name: "bad_schema", input_schema: { bad: 1n } }],
    } as any);
    const nonJson = only();
    expect(nonJson.attributes).not.toHaveProperty("gen_ai.tool.definitions");
    expect(content(nonJson, "aq.content.not_recorded")).toEqual({ tools: 1 });
    expect(redactSpy.mock.calls.flat().some((s) => s.includes("[object Object]"))).toBe(false);
  });

  it("marks mcp_servers and thread continuations in aq.content.not_recorded identically to Python without leaking or mutating", async () => {
    const sentBodies: Array<Record<string, any>> = [];
    const mcpServers = [{ type: "url", url: "https://example.com/private-mcp", name: "docs" }];
    const client = aq.wrapAnthropic(new Anthropic({
      apiKey: "k", maxRetries: 0,
      fetch: (async (_url: unknown, init?: { body?: unknown }) => {
        sentBodies.push(JSON.parse(String(init?.body)));
        return new Response(JSON.stringify(message()), { headers: { "content-type": "application/json" } });
      }) as any,
    }));

    await client.beta.messages.create({
      ...PARAMS,
      mcp_servers: mcpServers,
      thread: { type: "continue", message_id: "msg_prev" },
    } as any);
    const span = only();
    // Exact Python schema: sorted JSON object inside aq.content.not_recorded (RFC-019 / O2 parity).
    expect(span.attributes["aq.content.not_recorded"]).toBe("{\"mcp_servers\":1,\"thread\":1}");
    const exported = JSON.stringify(span.attributes);
    expect(exported).not.toContain("private-mcp");
    expect(exported).not.toContain("msg_prev");
    expect(sentBodies[0]!.mcp_servers).toEqual(mcpServers);
    expect(sentBodies[0]!.thread).toEqual({ type: "continue", message_id: "msg_prev" });

    // Empty mcp_servers array does not trigger marker.
    exporter.reset();
    await client.beta.messages.create({ ...PARAMS, mcp_servers: [] } as any);
    expect(only().attributes).not.toHaveProperty("aq.content.not_recorded");

    // Multi-turn BetaMessageThread emits thread continuation on turn 2.
    if (!SDK_HAS_THREADS) return;
    exporter.reset();
    const thread = client.beta.messages.thread(PARAMS);
    await thread.send({ role: "user", content: "First" });
    await thread.send({ role: "user", content: "Second" });
    const spans = ours();
    expect(spans).toHaveLength(2);
    expect(spans[0]!.attributes).not.toHaveProperty("aq.content.not_recorded");
    expect(spans[1]!.attributes["aq.content.not_recorded"]).toBe("{\"thread\":1}");
    expect(sentBodies.at(-1)!.thread).toEqual({ type: "continue", previous_message_id: "msg_1" });

    // Multi-turn BetaMessageThread.stream() and streaming toolRunner end every turn's span cleanly.
    exporter.reset();
    const sseBody = EVENTS.map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join("");
    const streamedBodies: Array<Record<string, any>> = [];
    const streamClient = aq.wrapAnthropic(new Anthropic({
      apiKey: "k", maxRetries: 0,
      fetch: (async (_url: unknown, init?: { body?: unknown }) => {
        streamedBodies.push(JSON.parse(String(init?.body)));
        return new Response(sseBody, { headers: { "content-type": "text/event-stream" } });
      }) as any,
    }));
    const sThread = streamClient.beta.messages.thread(PARAMS);
    const s1 = sThread.stream({ role: "user", content: "First stream" });
    await s1.finalMessage();
    const s2 = sThread.stream({ role: "user", content: "Second stream" });
    await s2.finalMessage();
    const sSpans = ours();
    expect(sSpans).toHaveLength(2);
    expect(sSpans[0]!.attributes["gen_ai.usage.output_tokens"]).toBe(12);
    expect(sSpans[1]!.attributes["gen_ai.usage.output_tokens"]).toBe(12);
    expect(sSpans[1]!.attributes["aq.content.not_recorded"]).toBe("{\"thread\":1}");
    expect(streamedBodies[1]!.thread).toEqual({ type: "continue", previous_message_id: "msg_1" });
    expect(content(sSpans[1]!, "gen_ai.output.messages")).toEqual([
      { role: "assistant", parts: [{ type: "text", content: "Category: travel" }], finish_reason: "end_turn" },
    ]);
  });

  it("snapshots wrapAnthropic options and fingerprint for withOptions clones", async () => {
    const fp = aq.fingerprint({ prompt: SYSTEM, model: MODEL });
    const expectedPromptHash = fp.prompt;
    const opts: aq.WrapAnthropicOptions = {
      agentName: "orig-agent",
      redact: (text) => text.replace(QUESTION, "[HIDDEN]"),
      fingerprint: fp,
    };
    const wrapped = aq.wrapAnthropic(sdkClient(), opts);
    opts.agentName = "mutated-agent";
    opts.redact = undefined;
    fp.prompt = "corrupted-hash";

    const derived = wrapped.withOptions({ timeout: 5_000 });
    await derived.messages.create(PARAMS);
    const span = only();
    expect(span.attributes["gen_ai.agent.name"]).toBe("orig-agent");
    expect(span.attributes["aq.fingerprint.prompt"]).toBe(expectedPromptHash);
    expect(JSON.stringify(span.attributes["gen_ai.input.messages"])).toContain("[HIDDEN]");
    expect(JSON.stringify(span.attributes["gen_ai.input.messages"])).not.toContain(QUESTION);

    exporter.reset();
    const opts2: aq.WrapAnthropicOptions = {
      agentName: "second-agent",
      fingerprint: aq.fingerprint({ model: MODEL }),
    };
    const wrapped2 = aq.wrapAnthropic(sdkClient(), opts2);
    opts2.fingerprint = { version: 2 } as any;
    await wrapped2.withOptions({ timeout: 5_000 }).messages.create(PARAMS);
    expect(only().attributes["gen_ai.agent.name"]).toBe("second-agent");
  });

  it("does not let AbortError shadow an earlier SSE error event in _responseProps", async () => {
    const encoder = new TextEncoder();
    const abortErr = new Error("caller aborted");
    abortErr.name = "AbortError";

    const streamClient = (withErrorEvent: boolean) => {
      const fake = fakeClient(() => {
        const p: any = Promise.resolve();
        p._responseProps = async () => ({
          response: new Response(new ReadableStream<Uint8Array>({
            start(ctrl) {
              if (withErrorEvent) {
                ctrl.enqueue(encoder.encode('event: error\ndata: {"type":"error","error":{"message":"overloaded"}}\n\n'));
              } else {
                ctrl.enqueue(encoder.encode('event: ping\ndata: {"type":"ping"}\n\n'));
              }
            },
          })),
        });
        return p;
      });
      return aq.wrapAnthropic(fake);
    };

    const propsErr = await streamClient(true).messages.create({ ...PARAMS, stream: true })._responseProps();
    const readerErr = propsErr.response.body.getReader();
    await readerErr.read();
    await readerErr.cancel(abortErr);
    const errSpan = only();
    expect(errSpan.status.code).toBe(SpanStatusCode.ERROR);
    expect(JSON.stringify(errSpan.events)).toContain("overloaded");

    exporter.reset();
    const propsClean = await streamClient(false).messages.create({ ...PARAMS, stream: true })._responseProps();
    const readerClean = propsClean.response.body.getReader();
    await readerClean.read();
    await readerClean.cancel(abortErr);
    expect(only().status.code).toBe(SpanStatusCode.UNSET);
  });

  it("finishes cleanly when _responseProps response.body is non-configurable or non-extensible", async () => {
    const encoder = new TextEncoder();
    const payload = rawSseText();
    const makeStream = () => new ReadableStream<Uint8Array>({
      start(ctrl) {
        ctrl.enqueue(encoder.encode(payload));
        ctrl.close();
      },
    });
    const runWithResponse = async (response: object) => {
      const wrapped = aq.wrapAnthropic(fakeClient(() => {
        const p: any = Promise.resolve();
        p._responseProps = async () => ({ response });
        return p;
      }));
      const props = await wrapped.messages.create({ ...PARAMS, stream: true })._responseProps();
      const reader = props.response.body.getReader();
      const chunks: Uint8Array[] = [];
      for (;;) {
        const step = await reader.read();
        if (step.done) break;
        chunks.push(step.value);
      }
      return new TextDecoder().decode(Buffer.concat(chunks));
    };

    const nonConfigurable: Record<string, unknown> = {};
    Object.defineProperty(nonConfigurable, "body", { value: makeStream(), configurable: false });
    expect(await runWithResponse(nonConfigurable)).toBe(payload);
    expect(only().status.code).toBe(SpanStatusCode.UNSET);

    exporter.reset();
    const nonExtensible = Object.preventExtensions(new Response(makeStream()));
    expect(await runWithResponse(nonExtensible)).toBe(payload);
    expect(only().status.code).toBe(SpanStatusCode.UNSET);
  });

  it("handles string and undecodable chunks in _responseProps without breaking the stream", async () => {
    const sse = rawSseText();
    const midpoint = Math.floor(sse.length / 2);
    const wrappedStr = aq.wrapAnthropic(fakeClient(() => {
      const p: any = Promise.resolve();
      p._responseProps = async () => ({
        response: {
          body: new ReadableStream<string>({
            start(ctrl) {
              ctrl.enqueue(sse.slice(0, midpoint));
              ctrl.enqueue(sse.slice(midpoint));
              ctrl.close();
            },
          }),
        },
      });
      return p;
    }));
    const propsStr = await wrappedStr.messages.create({ ...PARAMS, stream: true })._responseProps();
    const readerStr = propsStr.response.body.getReader();
    let collected = "";
    for (;;) {
      const step = await readerStr.read();
      if (step.done) break;
      collected += step.value;
    }
    expect(collected).toBe(sse);
    expect(only().status.code).toBe(SpanStatusCode.OK);
    expect(only().attributes["gen_ai.usage.output_tokens"]).toBe(12);

    exporter.reset();
    const weird = { unexpected: true };
    const wrappedWeird = aq.wrapAnthropic(fakeClient(() => {
      const p: any = Promise.resolve();
      p._responseProps = async () => ({
        response: {
          body: new ReadableStream<unknown>({
            start(ctrl) {
              ctrl.enqueue(weird);
              ctrl.close();
            },
          }),
        },
      });
      return p;
    }));
    const propsWeird = await wrappedWeird.messages.create({ ...PARAMS, stream: true })._responseProps();
    const readerWeird = propsWeird.response.body.getReader();
    const items: unknown[] = [];
    for (;;) {
      const step = await readerWeird.read();
      if (step.done) break;
      items.push(step.value);
    }
    expect(items).toEqual([weird]);
    expect(only().status.code).toBe(SpanStatusCode.UNSET);
  });

  it("traces messages.stream and messages.parse as a single ended span without a registered context manager", async () => {
    let started = 0;
    trace.disable();
    const localExporter = new InMemorySpanExporter();
    new NodeTracerProvider({
      spanProcessors: [
        {
          onStart(span) {
            if (span.instrumentationScope.name === "aq-sdk-ts.anthropic") started += 1;
          },
          onEnd() {},
          forceFlush: async () => {},
          shutdown: async () => {},
        },
        new SimpleSpanProcessor(localExporter),
      ],
    }).register();
    context.disable();
    const finished = () => localExporter.getFinishedSpans()
      .filter((s) => s.instrumentationScope.name === "aq-sdk-ts.anthropic");
    const client = aq.wrapAnthropic(sdkClient());

    await client.messages.stream(PARAMS).finalMessage();
    expect(started).toBe(1);
    expect(finished()).toHaveLength(1);
    expect(finished()[0]!.attributes["gen_ai.usage.output_tokens"]).toBe(12);

    started = 0;
    localExporter.reset();
    for await (const event of client.messages.stream(PARAMS)) void event;
    expect(started).toBe(1);
    expect(finished()).toHaveLength(1);
    expect(finished()[0]!.attributes["gen_ai.usage.output_tokens"]).toBe(12);

    started = 0;
    localExporter.reset();
    const parsed = await client.messages.parse(PARAMS);
    expect(parsed.id).toBe("msg_1");
    expect(started).toBe(1);
    expect(finished()).toHaveLength(1);
    expect(finished()[0]!.attributes["gen_ai.response.id"]).toBe("msg_1");
  });

  it("keeps a stream whose `on` refuses the end event", async () => {
    const own = { on: () => { throw new Error("unknown event"); } };
    const custom = { messages: {
      create: async (_params: any): Promise<any> => message(),
      stream(params: any): any { this.create(params).then(() => undefined); return own; },
    } };
    expect(aq.wrapAnthropic(custom).messages.stream(PARAMS)).toBe(own);
    await vi.waitFor(() => expect(ours()).toHaveLength(1));
  });

  it("ends the span when a stream connect listener throws or a stream is aborted before iteration", async () => {
    const client = aq.wrapAnthropic(sdkClient());

    const s1 = client.messages.stream(PARAMS);
    s1.on("connect", () => { throw new Error("connect boom"); });
    await expect(s1.finalMessage()).rejects.toThrow("connect boom");
    await vi.waitFor(() => expect(ours()).toHaveLength(1));

    if (SDK_HAS_THREADS) {
      exporter.reset();
      const thread = client.beta.messages.thread(PARAMS);
      const s2 = thread.stream({ role: "user", content: "hi" });
      s2.on("connect", () => { throw new Error("thread connect boom"); });
      await expect(s2.finalMessage()).rejects.toThrow("thread connect boom");
      await vi.waitFor(() => expect(ours()).toHaveLength(1));
    }

    exporter.reset();
    const raw = await client.messages.create({ ...PARAMS, stream: true });
    raw.controller.abort();
    expect(only().status.code).toBe(SpanStatusCode.UNSET);

    exporter.reset();
    const preAborted = new AbortController();
    preAborted.abort();
    const fakeAborted = aq.wrapAnthropic(fakeClient(async () => ({
      controller: preAborted,
      [Symbol.asyncIterator]: () => events(EVENTS),
    })));
    await fakeAborted.messages.create({ ...PARAMS, stream: true });
    expect(only().status.code).toBe(SpanStatusCode.UNSET);

    exporter.reset();
    const propsAc = new AbortController();
    const fakeProps = aq.wrapAnthropic(fakeClient(() => {
      const p: any = Promise.resolve();
      p._responseProps = async () => ({
        controller: propsAc,
        response: new Response(new ReadableStream({ start() {} })),
      });
      return p;
    }));
    await fakeProps.messages.create({ ...PARAMS, stream: true })._responseProps();
    propsAc.abort();
    expect(only().status.code).toBe(SpanStatusCode.UNSET);
  });

  it("ends the span when awaiting APIPromise parse or _thenUnwrap, or when a streamed body is missing", async () => {
    const client = aq.wrapAnthropic(sdkClient());

    const viaParse = await (client.messages.create(PARAMS) as any).parse();
    expect(viaParse.id).toBe("msg_1");
    expect(only().attributes["gen_ai.response.id"]).toBe("msg_1");

    exporter.reset();
    const viaUnwrap = await client.messages.create(PARAMS)._thenUnwrap((m) => m.id);
    expect(viaUnwrap).toBe("msg_1");
    expect(only().attributes["gen_ai.response.id"]).toBe("msg_1");

    exporter.reset();
    const viaChained = await client.messages.create(PARAMS)
      ._thenUnwrap((m) => m.id)
      ._thenUnwrap((id) => id.toUpperCase());
    expect(viaChained).toBe("MSG_1");
    expect(only().attributes["gen_ai.response.id"]).toBe("msg_1");

    exporter.reset();
    await expect(
      client.messages.create(PARAMS)._thenUnwrap(() => { throw new Error("unwrap boom"); }),
    ).rejects.toThrow("unwrap boom");
    expect(only().status.code).toBe(SpanStatusCode.ERROR);

    exporter.reset();
    const unwrappedStream = await client.messages.create({ ...PARAMS, stream: true })._thenUnwrap((s) => s);
    for await (const event of unwrappedStream) void event;
    expect(only().attributes["gen_ai.usage.output_tokens"]).toBe(12);

    exporter.reset();
    await expect(
      client.messages.create(PARAMS)._thenUnwrap(async () => { throw new Error("async unwrap boom"); }),
    ).rejects.toThrow("async unwrap boom");
    expect(only().status.code).toBe(SpanStatusCode.ERROR);

    exporter.reset();
    await expect(
      client.messages.create({ ...PARAMS, stream: true })._thenUnwrap(async () => { throw new Error("async stream boom"); }),
    ).rejects.toThrow("async stream boom");
    expect(only().status.code).toBe(SpanStatusCode.ERROR);

    exporter.reset();
    await expect(
      client.messages.create(PARAMS)._thenUnwrap((m) => m.id)._thenUnwrap(() => { throw new Error("chain boom"); }),
    ).rejects.toThrow("chain boom");
    expect(only().status.code).toBe(SpanStatusCode.ERROR);

    exporter.reset();
    await expect(
      client.messages.create({ ...PARAMS, stream: true })._thenUnwrap((s) => s)._thenUnwrap(() => { throw new Error("chain stream boom"); }),
    ).rejects.toThrow("chain stream boom");
    expect(only().status.code).toBe(SpanStatusCode.ERROR);

    exporter.reset();
    const nullBodyClient = aq.wrapAnthropic(new Anthropic({
      apiKey: "k", maxRetries: 0,
      fetch: (async () => new Response(null, { status: 200, headers: { "content-type": "text/event-stream" } })) as any,
    }));
    if (SDK_HAS_THREADS) {
      const nullThread = nullBodyClient.beta.messages.thread(PARAMS);
      await expect(nullThread.stream({ role: "user", content: "hi" }).finalMessage()).rejects.toThrow();
      await vi.waitFor(() => expect(ours()).toHaveLength(1));
    }

    exporter.reset();
    const noReader = aq.wrapAnthropic(fakeClient(() => {
      const p: any = Promise.resolve();
      p._responseProps = async () => ({ response: { body: {} } });
      return p;
    }));
    await noReader.messages.create({ ...PARAMS, stream: true })._responseProps();
    expect(only().status.code).toBe(SpanStatusCode.UNSET);
  });

  it("preserves original options and withOptions when beta.messages is attached later", async () => {
    const redact = (text: string) => text.replace(QUESTION, "[MASKED]");
    const custom: aq.AnthropicLike = { messages: { create: async () => message() } };
    aq.wrapAnthropic(custom, { agentName: "first-agent", redact });
    custom.beta = { messages: { create: async () => message() } };
    aq.wrapAnthropic(custom, { agentName: "second-agent" });

    await custom.beta.messages!.create(PARAMS);
    const customSpan = only();
    expect(customSpan.attributes["gen_ai.agent.name"]).toBe("first-agent");
    expect(JSON.stringify(customSpan.attributes["gen_ai.input.messages"])).toContain("[MASKED]");
    expect(JSON.stringify(customSpan.attributes["gen_ai.input.messages"])).not.toContain(QUESTION);

    exporter.reset();
    const sdk = aq.wrapAnthropic(sdkClient(), { agentName: "first-sdk", redact });
    const firstWithOptions = sdk.withOptions;
    (sdk.beta as any).messages = { create: async () => message() };
    aq.wrapAnthropic(sdk, { agentName: "second-sdk" });
    expect(sdk.withOptions).toBe(firstWithOptions);

    await sdk.beta.messages.create(PARAMS);
    const betaSpan = only();
    expect(betaSpan.attributes["gen_ai.agent.name"]).toBe("first-sdk");
    expect(JSON.stringify(betaSpan.attributes["gen_ai.input.messages"])).toContain("[MASKED]");

    exporter.reset();
    await sdk.withOptions({ timeout: 5_000 }).messages.create(PARAMS);
    expect(only().attributes["gen_ai.agent.name"]).toBe("first-sdk");
  });
});

function rawSseText(list: Array<Record<string, any>> = EVENTS): string {
  return list.map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join("");
}

describe("modelCall and toolCall", () => {
  it("traces a buffered modelCall identically to wrapAnthropic and defaults provider to anthropic", async () => {
    const tool = { name: "lookup_invoice", description: "Reads one invoice.",
                   input_schema: { type: "object" as const, properties: { id: { type: "string" } }, required: ["id"] } };
    const fp = aq.fingerprint({ prompt: SYSTEM, model: MODEL });
    const req = { ...PARAMS, tools: [tool] };

    await aq.wrapAnthropic(sdkClient(), { agentName: "invoice-agent", taskId: "task-7", fingerprint: fp })
      .messages.create(req);
    const out = await aq.modelCall(req, { agentName: "invoice-agent", taskId: "task-7", fingerprint: fp },
      async (call) => {
        expect(call.payload).toBe(req);
        const answer = message();
        call.response(answer);
        return answer;
      });
    expect(out).toEqual(message());

    const [byWrap, byHelper] = ours();
    expect(byHelper!.name).toBe(byWrap!.name);
    expect(byHelper!.kind).toBe(byWrap!.kind);
    expect(byHelper!.status).toEqual(byWrap!.status);
    expect(byHelper!.attributes).toEqual(byWrap!.attributes);

    // Passing provider: null omits gen_ai.provider.name.
    exporter.reset();
    await aq.modelCall(PARAMS, { provider: null }, (call) => {
      call.response(message());
    });
    expect(only().attributes).not.toHaveProperty("gen_ai.provider.name");
    expect(() => aq.modelCall(PARAMS, { fingerprint: { version: 1 } as any })).toThrow(aq.AQError);
  });

  it("traces streamed modelCall via event, sseLine, sseChunk, and feedSse including ReadableStream and retries", async () => {
    const toolEvents = [
      EVENTS[0]!,
      { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Café " } },
      { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "paid." } },
      { type: "content_block_stop", index: 0 },
      { type: "content_block_start", index: 1,
        content_block: { type: "tool_use", id: "toolu_2", name: "lookup_invoice", input: {} } },
      { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '{"id": ' } },
      { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '"43"}' } },
      { type: "content_block_stop", index: 1 },
      { type: "message_delta", delta: { stop_reason: "tool_use", stop_sequence: null }, usage: { output_tokens: 60 } },
      { type: "message_stop" },
    ];

    // 1. Direct event() with a retry restarting at message_start.
    await aq.modelCall({ ...PARAMS, stream: true }, async (call) => {
      for (const ev of EVENTS.slice(0, 4)) call.event(ev);
      for (const ev of toolEvents) call.event(ev);
    });

    // 2. Line-by-line sseLine() with CR/CRLF/LF, bytes, comments, blanks, [DONE], and invalid JSON.
    const encoder = new TextEncoder();
    await aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.sseLine(encoder.encode(": keep-alive\r\n"));
      call.sseLine("");
      call.sseLine("data: {bad json");
      call.sseLine("data: 123\r");
      for (const ev of toolEvents) {
        call.sseLine(`event: ${ev.type}\n`);
        call.sseLine(encoder.encode(`data:${JSON.stringify(ev)}\r\n`));
      }
      call.sseLine("data: [DONE]");
    });

    // 3. Chunked feedSse() splitting CR/LF and multi-byte UTF-8 ("é") across Uint8Array chunks.
    const rawCrlf = toolEvents.map((ev) => `event: ${ev.type}\r\ndata: ${JSON.stringify(ev)}\r\n\r\n`).join("")
      + "data: [DONE]\r\n";
    const bytes = encoder.encode(rawCrlf);
    const accentAt = bytes.indexOf(0xc3) + 1;
    const crAt = bytes.indexOf(13) + 1;
    const chunks = [bytes.subarray(0, crAt), bytes.subarray(crAt, accentAt), bytes.subarray(accentAt)];
    await aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.feedSse(chunks);
    });

    // 4. Async ReadableStream (fetch Response.body typed ReadableStream | null) + ReadableStream<string> + null/undefined.
    const resp = new Response(rawSseText(toolEvents), { headers: { "content-type": "text/event-stream" } });
    await aq.modelCall({ ...PARAMS, stream: true }, async (call) => {
      await call.feedSse(resp.body);
    });
    const textResp = new Response(rawSseText(toolEvents), { headers: { "content-type": "text/event-stream" } });
    await aq.modelCall({ ...PARAMS, stream: true }, async (call) => {
      await call.feedSse(textResp.body!.pipeThrough(new TextDecoderStream()));
    });

    // 5. Empty chunks mid-JSON before the first newline must not flush incomplete lines prematurely.
    await aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.feedSse([
        encoder.encode('data: {"type":"message_start","message":{"id":"msg_1","model":"claude-sonnet-4-6","usage":{"input_tokens":100,'),
        new Uint8Array(0),
        encoder.encode('"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}}\n\n'),
        encoder.encode('data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'),
        encoder.encode('data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Café paid."}}\n\n'),
        encoder.encode('data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_2","name":"lookup_invoice","input":{}}}\n\n'),
        encoder.encode('data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"id\\":\\"43\\"}"}}\n\n'),
        encoder.encode('data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":60}}\n\n'),
      ]);
      call.feedSse(null);
      call.feedSse(undefined);
    });

    const spans = ours();
    expect(spans).toHaveLength(6);
    for (const s of spans) {
      expect(s.status.code).toBe(SpanStatusCode.UNSET);
      expect(s.attributes["gen_ai.usage.input_tokens"]).toBe(100);
      expect(s.attributes["gen_ai.usage.output_tokens"]).toBe(60);
      expect(content(s, "gen_ai.output.messages")).toEqual([{
        role: "assistant",
        finish_reason: "tool_use",
        parts: [
          { type: "text", content: "Café paid." },
          { type: "tool_call", id: "toolu_2", name: "lookup_invoice", arguments: '{"id":"43"}' },
        ],
      }]);
    }
  });

  it("records API/SSE error objects without throwing and keeps arrived events when a block throws", async () => {
    const apiErr = { type: "error", error: { type: "overloaded_error", message: "Overloaded" } };
    aq.modelCall(PARAMS, (call) => {
      call.response(apiErr);
    });
    await aq.modelCall({ ...PARAMS, stream: true }, async (call) => {
      call.feedSse([`data: ${JSON.stringify(EVENTS[0])}\n\n`, `data: ${JSON.stringify(apiErr)}\n\n`]);
    });
    // Retry after an error event recovers.
    await aq.modelCall({ ...PARAMS, stream: true }, async (call) => {
      call.event(apiErr);
      for (const ev of EVENTS) call.event(ev);
    });

    const boom = new Error("socket cut");
    async function* brokenStream() {
      yield `data: ${JSON.stringify(EVENTS[0])}\n\n`;
      yield `data: ${JSON.stringify(EVENTS[1])}\n\n`;
      yield `data: ${JSON.stringify(EVENTS[2])}\n\n`;
      throw boom;
    }
    await expect(aq.modelCall({ ...PARAMS, stream: true }, async (call) => {
      await call.feedSse(brokenStream());
    })).rejects.toBe(boom);

    const [bufferedErr, sseErr, recovered, thrownErr] = ours();
    expect(bufferedErr!.status).toEqual({ code: SpanStatusCode.ERROR, message: "overloaded_error" });
    expect(bufferedErr!.events).toEqual([]);
    expect(sseErr!.status).toEqual({ code: SpanStatusCode.ERROR, message: "overloaded_error" });
    expect(sseErr!.attributes["gen_ai.usage.input_tokens"]).toBe(100);
    expect(recovered!.status.code).toBe(SpanStatusCode.OK);
    expect(recovered!.attributes["gen_ai.usage.output_tokens"]).toBe(12);
    expect(thrownErr!.status).toEqual({ code: SpanStatusCode.ERROR, message: "Error" });
    expect(thrownErr!.events.map((e) => e.name)).toEqual(["exception"]);
    expect(thrownErr!.attributes["gen_ai.usage.input_tokens"]).toBe(100);
    expect(content(thrownErr!, "gen_ai.output.messages")).toEqual([
      { role: "assistant", parts: [{ type: "text", content: "Category: " }] },
    ]);
  });

  it("traces toolCall with arguments, results, errors, redaction, truncation, and sibling nesting", async () => {
    const secret = "jane@example.com";
    const redact = (text: string): string => text.replaceAll(secret, "[email]");

    await aq.span("invoke_agent invoice-assistant", {
      "gen_ai.operation.name": "invoke_agent",
      "gen_ai.agent.name": "invoice-assistant",
    }, async () => {
      await aq.modelCall(PARAMS, { agentName: "invoice-assistant", taskId: "task-1" }, async (call) => {
        call.response(message());
      });
      await Promise.all([
        aq.toolCall("lookup_invoice", { id: "42", email: secret },
          { callId: "toolu_1", agentName: "invoice-agent", taskId: "task-1", redact }, async (tool) => {
            await new Promise((r) => setTimeout(r, 1));
            tool.result({ invoice: "42", owner: secret });
          }),
        aq.toolCall("lookup_invoice", "https://example.com/43", { callId: "toolu_2" }, async (tool) => {
          tool.result({ error: "not found" }, "KeyError: 43");
        }),
      ]);
      await aq.modelCall({ ...PARAMS, stream: true }, { agentName: "invoice-assistant" }, async (call) => {
        await call.feedSse(rawSseText().split("\n"));
      });
    });

    const all = exporter.getFinishedSpans();
    const agent = all.find((s) => s.name === "invoke_agent invoice-assistant")!;
    const steps = ours();
    expect(steps).toHaveLength(4);
    for (const step of steps) {
      expect(step.parentSpanContext?.spanId).toBe(agent.spanContext().spanId);
    }
    const chatSpans = steps.filter((s) => s.attributes["gen_ai.operation.name"] === "chat");
    const toolOk = steps.find((s) => s.attributes["gen_ai.tool.call.id"] === "toolu_1")!;
    const toolErr = steps.find((s) => s.attributes["gen_ai.tool.call.id"] === "toolu_2")!;
    expect(chatSpans.map((s) => s.name)).toEqual([`chat ${MODEL}`, `chat ${MODEL}`]);
    expect(toolOk.name).toBe("execute_tool lookup_invoice");
    expect(toolOk.kind).toBe(SpanKind.INTERNAL);
    expect(toolOk.status.code).toBe(SpanStatusCode.UNSET);
    expect(toolOk.attributes).toEqual({
      "gen_ai.operation.name": "execute_tool",
      "gen_ai.tool.name": "lookup_invoice",
      "gen_ai.tool.call.id": "toolu_1",
      "gen_ai.agent.name": "invoice-agent",
      "aq.task_id": "task-1",
      "gen_ai.tool.call.arguments": '{"id":"42","email":"[email]"}',
      "gen_ai.tool.call.result": '{"invoice":"42","owner":"[email]"}',
    });
    expect(toolErr.attributes["gen_ai.tool.call.arguments"]).toBe("https://example.com/43");
    expect(toolErr.status).toEqual({ code: SpanStatusCode.ERROR, message: "KeyError: 43" });
    expect(toolErr.events).toEqual([]);

    // Redaction failure, exception redaction, truncation, imperative handle, and tracer failure isolation.
    exporter.reset();
    await expect(aq.toolCall("lookup", { email: secret }, {
      redact: (text) => {
        if (text.includes(secret)) throw new Error("redaction down");
        return text;
      },
    }, async () => {
      throw new Error(`failed for ${secret}`);
    })).rejects.toThrow(`failed for ${secret}`);

    const longStr = "é".repeat(750_020);
    const manual = aq.toolCall("read_page", "url");
    manual.result(longStr, { error: "partial" });
    manual.end();

    const [failedTool, truncatedTool] = ours();
    expect(failedTool!.attributes["aq.redaction.failed"]).toBe(true);
    expect(JSON.stringify(failedTool!.attributes)).not.toContain(secret);
    expect(JSON.stringify(failedTool!.events)).not.toContain(secret);
    expect(failedTool!.attributes).not.toHaveProperty("gen_ai.tool.call.result");
    expect(truncatedTool!.attributes["aq.content.truncated"]).toBe(true);
    expect(String(truncatedTool!.attributes["gen_ai.tool.call.result"])).toHaveLength(750_000);
    expect(truncatedTool!.status).toEqual({ code: SpanStatusCode.ERROR, message: "partial" });

    // Tracing failure (getTracer or span.end throwing) never stops modelCall or toolCall or masks caller errors.
    vi.spyOn(trace, "getTracer").mockImplementation(() => { throw new Error("no tracer"); });
    const mRes = await aq.modelCall(PARAMS, async (call) => {
      call.response(message());
      return "ok-model";
    });
    const tRes = await aq.toolCall("ping", {}, async (tool) => {
      tool.result("pong");
      return "ok-tool";
    });
    expect([mRes, tRes]).toEqual(["ok-model", "ok-tool"]);
    vi.restoreAllMocks();

    // Even if span.end() explodes inside finally, toolCall & modelCall stay fail-open and preserve caller errors.
    const realTracer = trace.getTracer("aq-sdk-ts.anthropic");
    vi.spyOn(trace, "getTracer").mockImplementation(() => ({
      ...realTracer,
      startSpan(name: string, options?: any, ctx?: any) {
        const s = realTracer.startSpan(name, options, ctx);
        s.end = () => { throw new Error("span.end exploded"); };
        return s;
      },
    } as any));
    expect(await aq.toolCall("safe", {}, async (tool) => {
      tool.result("ok");
      return "tool-survived";
    })).toBe("tool-survived");
    await expect(aq.toolCall("failing", {}, async () => {
      throw new Error("caller tool error");
    })).rejects.toThrow("caller tool error");
    expect(await aq.modelCall(PARAMS, async (call) => {
      call.response(message());
      return "model-survived";
    })).toBe("model-survived");
    vi.restoreAllMocks();

    // end(undefined) completes cleanly (e.g. finally { call.end(err); }), whereas end(err) records ERROR.
    exporter.reset();
    const cleanModel = aq.modelCall(PARAMS);
    cleanModel.response(message());
    cleanModel.end(undefined);
    const cleanTool = aq.toolCall("ping", {});
    cleanTool.result("pong");
    cleanTool.end(undefined);
    const errTool = aq.toolCall("ping", {});
    errTool.end(new Error("explicit manual failure"));
    const [mClean, tClean, tErr] = ours();
    expect(mClean!.status.code).toBe(SpanStatusCode.OK);
    expect(tClean!.status.code).toBe(SpanStatusCode.UNSET);
    expect(tErr!.status).toEqual({ code: SpanStatusCode.ERROR, message: "Error" });
  });

  it("does not flush an incomplete data line split before an SSE prefix across newline-free chunks", () => {
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.feedSse([
        'data: {"type":"message_start","message":{"id"',
        ':"msg_1","model":"claude-sonnet-4-6"',
        ',"usage":{"input_tokens":100}}}\n\n',
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}\n\n',
      ]);
    });
    const first = only();
    expect(first.attributes["gen_ai.response.id"]).toBe("msg_1");
    expect(first.attributes["gen_ai.usage.input_tokens"]).toBe(100);
    expect(first.attributes["gen_ai.usage.output_tokens"]).toBe(7);

    exporter.reset();
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.event(EVENTS[0]!);
      call.event({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } });
      call.feedSse([
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"',
        'event: ok"',
        '}}',
      ]);
    });
    expect(content(only(), "gen_ai.output.messages")).toEqual([
      { role: "assistant", parts: [{ type: "text", content: "event: ok" }] },
    ]);

    exporter.reset();
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.feedSse([
        "event: message_start",
        `data: ${JSON.stringify(EVENTS[0])}`,
        "",
        "event: content_block_start",
        'data: {"type":"content_block_start","index":0,',
        'data: "content_block":{"type":"text","text":"hi"}}',
        "",
        "event: message_delta",
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":9}}',
        "",
      ]);
    });
    const multiLine = only();
    expect(content(multiLine, "gen_ai.output.messages")).toEqual([
      { role: "assistant", finish_reason: "end_turn", parts: [{ type: "text", content: "hi" }] },
    ]);
    expect(multiLine.attributes["gen_ai.usage.output_tokens"]).toBe(9);

    exporter.reset();
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.feedSse([
        "event: message_start",
        "data: {bad",
        "",
        "event: message_delta",
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}',
        "",
      ]);
    });
    expect(only().attributes["gen_ai.usage.output_tokens"]).toBe(7);

    exporter.reset();
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.feedSse([
        "data: {bad",
        "",
        "event: message_delta",
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":11}}',
        "",
      ]);
    });
    expect(only().attributes["gen_ai.usage.output_tokens"]).toBe(11);

    exporter.reset();
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.event(EVENTS[0]!);
      call.feedSse([
        'data: {"type":"message_delta",',
        'data: "delta":{"stop_reason":"end_turn"},',
        'data: "usage":{"output_tokens":13}}',
        "",
      ]);
    });
    expect(only().attributes["gen_ai.usage.output_tokens"]).toBe(13);

    exporter.reset();
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.event(EVENTS[0]!);
      call.event({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } });
      call.feedSse([
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"',
        'event: ok"}}',
      ]);
    });
    expect(content(only(), "gen_ai.output.messages")).toEqual([
      { role: "assistant", parts: [{ type: "text", content: "event: ok" }] },
    ]);
  });

  it("parses consecutive malformed SSE data lines in linear time and bounds streaming buffers", async () => {
    const origParse = JSON.parse;
    let parsedChars = 0;
    let maxParsed = 0;
    vi.spyOn(JSON, "parse").mockImplementation((text, reviver) => {
      const len = String(text).length;
      parsedChars += len;
      if (len > maxParsed) maxParsed = len;
      return origParse(text, reviver);
    });

    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      for (let i = 0; i < 500; i++) call.sseLine("data: {bad json");
      call.sseLine(`data: ${JSON.stringify(EVENTS[0])}`);
      call.sseLine('data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},');
      call.sseLine('data: "usage":{"output_tokens":9}}');
      call.sseLine("");
    });
    expect(parsedChars).toBeLessThan(20_000);
    expect(only().attributes["gen_ai.response.id"]).toBe("msg_1");
    expect(only().attributes["gen_ai.usage.output_tokens"]).toBe(9);
    vi.restoreAllMocks();

    exporter.reset();
    const big = "x".repeat(200_000);
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      for (let i = 0; i < 6; i++) call.sseLine(`data: {${big}`);
      const bufferedData = ((call as any).sseDataLines as string[]).reduce((n, s) => n + s.length, 0);
      expect(bufferedData).toBeLessThanOrEqual(750_000);
      call.sseLine(`data: ${JSON.stringify(EVENTS[0])}`);

      for (let i = 0; i < 6; i++) call.sseChunk(big);
      expect(((call as any).sseBuf as string).length).toBeLessThanOrEqual(750_000);
      call.sseChunk('\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":11}}\n');
    });
    expect(only().attributes["gen_ai.response.id"]).toBe("msg_1");
    expect(only().attributes["gen_ai.usage.output_tokens"]).toBe(11);

    exporter.reset();
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.event(EVENTS[0]!);
      call.event({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } });
      for (let i = 0; i < 6; i++) {
        call.event({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: big } });
      }
      expect(((call as any).events.result().content[0].text as string).length).toBeLessThanOrEqual(750_000);
    });
    expect(only().attributes["aq.content.truncated"]).toBe(true);

    exporter.reset();
    maxParsed = 0;
    vi.spyOn(JSON, "parse").mockImplementation((text, reviver) => {
      const len = String(text).length;
      if (len > maxParsed) maxParsed = len;
      return origParse(text, reviver);
    });
    const encoder = new TextEncoder();
    const wrapped = aq.wrapAnthropic(fakeClient(() => {
      const p: any = Promise.resolve();
      p._responseProps = async () => ({
        response: new Response(new ReadableStream<Uint8Array>({
          start(ctrl) {
            ctrl.enqueue(encoder.encode("data: "));
            for (let i = 0; i < 6; i++) ctrl.enqueue(encoder.encode(big));
            ctrl.enqueue(encoder.encode(`\ndata: ${JSON.stringify(EVENTS[0])}\n\n`));
            ctrl.close();
          },
        })),
      });
      return p;
    }));
    const props = await wrapped.messages.create({ ...PARAMS, stream: true })._responseProps();
    const reader = props.response.body.getReader();
    let totalBytes = 0;
    for (;;) {
      const step = await reader.read();
      if (step.done) break;
      totalBytes += step.value.byteLength;
    }
    expect(totalBytes).toBeGreaterThan(1_200_000);
    expect(maxParsed).toBeLessThanOrEqual(750_000);
    expect(only().attributes["gen_ai.response.id"]).toBe("msg_1");
  });

  it("routes interleaved content_block_delta events by index and compacts sparse indices", () => {
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.event(EVENTS[0]!);
      call.event({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } });
      call.event({ type: "content_block_start", index: 1, content_block: { type: "tool_use", id: "t1", name: "fn", input: {} } });
      call.event({ type: "content_block_start", index: 2, content_block: { type: "text", text: "" } });
      call.event({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Hello" } });
      call.event({ type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '{"k":' } });
      call.event({ type: "content_block_delta", index: 2, delta: { type: "text_delta", text: "World" } });
      call.event({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "!" } });
      call.event({ type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '"v"}' } });
    });
    expect(content(only(), "gen_ai.output.messages")).toEqual([{
      role: "assistant",
      parts: [
        { type: "text", content: "Hello!" },
        { type: "tool_call", id: "t1", name: "fn", arguments: '{"k":"v"}' },
        { type: "text", content: "World" },
      ],
    }]);

    exporter.reset();
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.event(EVENTS[0]!);
      call.event({ type: "content_block_start", index: 5, content_block: { type: "text", text: "five" } });
      call.event({ type: "content_block_start", index: 2, content_block: { type: "text", text: "two" } });
      call.event({ type: "content_block_start", index: 1_000_000, content_block: { type: "text", text: "big" } });
      call.event({ type: "content_block_delta", index: 5, delta: { type: "text_delta", text: "!" } });
      call.event({ type: "content_block_delta", index: 99, delta: { type: "text_delta", text: "ignored" } });
    });
    expect(content(only(), "gen_ai.output.messages")).toEqual([{
      role: "assistant",
      parts: [
        { type: "text", content: "two" },
        { type: "text", content: "five!" },
        { type: "text", content: "big" },
      ],
    }]);

    exporter.reset();
    aq.modelCall({ ...PARAMS, stream: true }, (call) => {
      call.event(EVENTS[0]!);
      call.event({ type: "content_block_start", content_block: { type: "text", text: "a" } });
      call.event({ type: "content_block_delta", delta: { type: "text_delta", text: "b" } });
    });
    expect(content(only(), "gen_ai.output.messages")).toEqual([{
      role: "assistant",
      parts: [{ type: "text", content: "ab" }],
    }]);
  });

  it("handles unstringifiable ToolCall.result errors and non-iterable message content without redaction failure", () => {
    const nullProto = Object.create(null);
    const throwingToString = { toString() { throw new TypeError("no string"); } };
    const throwingBoth = {
      [Symbol.toPrimitive]() { throw new TypeError("no prim"); },
      get [Symbol.toStringTag]() { throw new TypeError("no tag"); },
    };
    const throwingGetter = { get error(): string { throw new TypeError("no getter"); } };

    expect(() => aq.toolCall("t1", {}, (t) => t.result("ok", { error: nullProto }))).not.toThrow();
    expect(() => aq.toolCall("t2", {}, (t) => t.result("ok", { error: throwingToString as any }))).not.toThrow();
    expect(() => aq.toolCall("t3", {}, (t) => t.result("ok", { error: throwingBoth as any }))).not.toThrow();
    expect(() => aq.toolCall("t4", {}, (t) => t.result("ok", throwingGetter))).not.toThrow();

    const toolSpans = ours();
    expect(toolSpans).toHaveLength(4);
    expect(toolSpans[0]!.status.code).toBe(SpanStatusCode.ERROR);
    expect(toolSpans[1]!.status.code).toBe(SpanStatusCode.ERROR);
    expect(toolSpans[2]!.status.code).toBe(SpanStatusCode.ERROR);
    expect(toolSpans[3]!.status.code).toBe(SpanStatusCode.UNSET);

    exporter.reset();
    aq.modelCall({
      ...PARAMS,
      messages: [
        { role: "user", content: 42 },
        { role: "user", content: [{ type: "tool_result", tool_use_id: "tu_1", content: 42 }] },
        { role: "user", content: "ok" },
      ],
    }, (call) => call.response(message()));
    const span = only();
    expect(span.attributes).not.toHaveProperty("aq.redaction.failed");
    expect(content(span, "gen_ai.input.messages")).toEqual([
      { role: "user", parts: [{ type: "tool_call_response", id: "tu_1", response: "" }] },
      { role: "user", parts: [{ type: "text", content: "ok" }] },
    ]);
    expect(span.attributes["aq.content.not_recorded"]).toBe('{"other":1}');
  });
});

// Humax OS reads a request as delivered only when its span ends with status OK.
describe("the status of a model call", () => {
  const { UNSET, OK, ERROR } = SpanStatusCode;
  const TEXT = [{ type: "text", text: "Category: travel" }];
  const TOOL = [{ type: "tool_use", id: "toolu_1", name: "lookup", input: {} }];
  const endsWith = (stop: string) => EVENTS.map((event) =>
    (event.type === "message_delta" ? { ...event, delta: { stop_reason: stop, stop_sequence: null } } : event));

  it.each(["end_turn", "stop_sequence"])("is OK for an answer that stopped with %s", async (stop) => {
    const body = { ...message(), stop_reason: stop };
    await aq.wrapAnthropic(sdkClient({ body })).messages.create(PARAMS);
    aq.modelCall(PARAMS, (call) => call.response(body));
    expect(ours().map((span) => span.status)).toEqual([{ code: OK }, { code: OK }]);
  });

  it.each([
    ["tool_use", TOOL], ["tool_use", [...TEXT, ...TOOL]], ["pause_turn", TEXT], ["refusal", TEXT], ["max_tokens", TEXT],
    ["model_context_window_exceeded", TEXT], ["a_new_reason", TEXT], [null, TEXT],
  ])("stays unset for an answer that stopped with %s", async (stop, blocks) => {
    const body = { ...message(), stop_reason: stop, content: blocks };
    await aq.wrapAnthropic(sdkClient({ body })).messages.create(PARAMS);
    aq.modelCall(PARAMS, (call) => call.response(body));
    expect(ours().map((span) => span.status.code)).toEqual([UNSET, UNSET]);
  });

  /** An SDK client that streams `list`. After an event of type `until` the stream stays open until it is aborted. */
  const streaming = (list: typeof EVENTS, until?: string): Anthropic => {
    const fetch = async (_url: unknown, init: RequestInit) => new Response(new ReadableStream({
      start(ctrl) {
        for (const event of list) {
          ctrl.enqueue(new TextEncoder().encode(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`));
          if (event.type !== until) continue;
          init.signal!.addEventListener("abort", () => ctrl.error(new DOMException("Aborted", "AbortError")));
          return;
        }
        ctrl.close();
      },
    }), { headers: { "content-type": "text/event-stream" } });
    return aq.wrapAnthropic(new Anthropic({ apiKey: "not-a-real-key", maxRetries: 0, fetch: fetch as any }));
  };

  // Each form reads `list` to its end, or up to the first event of type `until`.
  type Read = (list: typeof EVENTS, until?: string) => Promise<void>;
  const forms: Array<[string, Read]> = [
    ["create", async (list, until) => {
      const stream = await streaming(list, until).messages.create({ ...PARAMS, stream: true });
      for await (const event of stream) if (event.type === until) break;
    }],
    ["the stream helper", async (list, until) => {
      const stream = streaming(list, until).messages.stream(PARAMS);
      // The helper reads in the background, and refuses an answer that is not whole.
      const read = async () => { for await (const event of stream) if (event.type === until) break; };
      await read().catch(() => undefined);
      await stream.done().catch(() => undefined);
    }],
    ["the response body", async (list, until) => {
      const lines = list.map((event) => `data: ${JSON.stringify(event)}\n\n`);
      const client = fakeClient(() => Object.assign(Promise.resolve(), {
        _responseProps: async () => ({ response: new Response(new ReadableStream({
          pull(ctrl) {
            const line = lines.shift();
            if (line) ctrl.enqueue(new TextEncoder().encode(line));
            else ctrl.close();
          },
        }, { highWaterMark: 0 })) }),
      }));
      const props = await aq.wrapAnthropic(client).messages.create({ ...PARAMS, stream: true })._responseProps();
      const reader = props.response.body.getReader();
      for (const event of list) {
        await reader.read();
        if (event.type === until) return reader.cancel();
      }
      await reader.read();
    }],
    ["modelCall", async (list, until) => {
      const end = list.findIndex((event) => event.type === until);
      aq.modelCall(PARAMS, (call) => list.slice(0, end < 0 ? undefined : end + 1).forEach((event) => call.event(event)));
    }],
  ];

  describe.each(forms)("of a stream read through %s", (_name, read) => {
    it("is OK when a finished answer arrived whole", async () => {
      await read(EVENTS);
      expect(only().status).toEqual({ code: OK });
    });

    it.each(["tool_use", "max_tokens"])("stays unset when the whole answer stopped with %s", async (stop) => {
      await read(endsWith(stop));
      expect(only().status.code).toBe(UNSET);
    });

    it.each(["message_start", "content_block_delta", "message_delta"])("stays unset when closed at %s", async (until) => {
      await read(EVENTS, until);
      expect(only().status.code).toBe(UNSET);
    });

    it("stays unset when the stream ends without message_stop", async () => {
      await read(EVENTS.slice(0, -1));
      expect(only().status.code).toBe(UNSET);
    });

    it("is an error when an error event follows the stop reason", async () => {
      const error = { type: "error", error: { type: "overloaded_error", message: "Overloaded" } };
      await read([...EVENTS.slice(0, -1), error]).catch(() => undefined);
      expect(only().status.code).toBe(ERROR);
    });
  });

  it("is an error when a stream breaks off after the stop reason", async () => {
    const boom = new Error("connection lost");
    const client = aq.wrapAnthropic(fakeClient(async () => events(EVENTS.slice(0, -1), boom)));
    const stream = await client.messages.create({ ...PARAMS, stream: true });
    await expect((async () => { for await (const event of stream) void event; })()).rejects.toBe(boom);
    expect(only().status).toEqual({ code: ERROR, message: "Error" });
  });

  it("keeps a status that is already set", () => {
    aq.modelCall(PARAMS, (call) => {
      trace.getActiveSpan()!.setStatus({ code: ERROR, message: "Refused by our own check" });
      call.response(message());
    });
    expect(only().status).toEqual({ code: ERROR, message: "Refused by our own check" });
  });

  it("stays unset when the answer cannot be read", () => {
    const body = { ...message(), get usage() { throw new Error("no usage"); } };
    aq.modelCall(PARAMS, (call) => call.response(body));
    expect(only().status.code).toBe(UNSET);
  });
});
