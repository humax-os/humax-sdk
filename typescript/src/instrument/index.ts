/**
 * `instrument("langgraph" | "openai-agents")`: send a framework's agent spans to AQ.
 *
 * Call `init` first, so the spans have somewhere to go. The framework stays
 * your own dependency. This SDK does not install it.
 */
import { isTracingDisabled } from "../config.js";
import { AQError } from "../errors.js";
import { makeHandlerClass, type LangChainTracerBase } from "./langgraph.js";
import { AgentsProcessor } from "./openaiAgents.js";

export type Framework = "langgraph" | "openai-agents";

export interface InstrumentOptions {
  /**
   * The framework module, when the SDK cannot import it itself (for example with a bundler).
   * For `openai-agents`: `import * as agents from "@openai/agents"`.
   * For `langgraph`: `import * as manager from "@langchain/core/callbacks/manager"`.
   */
  module?: unknown;
  /** For `langgraph`, with `module`: `import * as tracers from "@langchain/core/tracers/base"`. */
  tracersModule?: unknown;
  /** For `openai-agents`: replace the Agents SDK's other trace processors, so traces go only to OpenTelemetry. */
  exclusive?: boolean;
}

const done = new Map<Framework, { pending: Promise<unknown>; exclusive: boolean }>();

async function load(name: string, given: unknown): Promise<any> {
  if (given) return given;
  try {
    return await import(name);
  } catch {
    throw new AQError(`The module ${name} could not be imported.`,
      `Install it in your app (npm install ${name.split("/").slice(0, 2).join("/")}), or pass it as the module option.`);
  }
}

async function openaiAgents(options: InstrumentOptions): Promise<AgentsProcessor> {
  const agents = await load("@openai/agents", options.module);
  const add = agents.addTraceProcessor;
  const set = agents.setTraceProcessors;
  if (typeof add !== "function") {
    throw new AQError("This version of the OpenAI Agents SDK has no addTraceProcessor.",
      "Use @openai/agents 0.1 or newer.");
  }
  if (options.exclusive && typeof set !== "function") {
    throw new AQError("This version of the OpenAI Agents SDK has no setTraceProcessors, so exclusive tracing cannot be enabled.",
      "Upgrade @openai/agents or provide its complete module. Keep exclusive: true to require replacement of other trace processors.");
  }
  const processor = new AgentsProcessor();
  if (options.exclusive) set([processor]);
  else add(processor);
  return processor;
}

const PATCHED = Symbol.for("aq.sdk.langchain.configure");

async function langgraph(options: InstrumentOptions): Promise<object> {
  const manager = await load("@langchain/core/callbacks/manager", options.module);
  const tracers = await load("@langchain/core/tracers/base", options.tracersModule);
  const CallbackManager = manager.CallbackManager;
  if (typeof tracers.BaseTracer !== "function" || typeof CallbackManager?._configureSync !== "function") {
    throw new AQError("This version of @langchain/core cannot be instrumented.", "Use @langchain/core 0.3 or newer.");
  }
  const Handler = makeHandlerClass(tracers.BaseTracer as LangChainTracerBase);
  const handler = new Handler();
  // Every LangChain and LangGraph run builds its callbacks here. Add the handler to each, once.
  if (!CallbackManager[PATCHED]) {
    const original = CallbackManager._configureSync;
    CallbackManager._configureSync = function configureWithAQ(this: unknown, ...args: unknown[]) {
      const current = CallbackManager[PATCHED] as { name: string } | undefined;
      const made = original.apply(this, args)
        ?? (current ? original.call(this, [current], ...args.slice(1)) : undefined)
        ?? new CallbackManager();
      if (current && !made.handlers.some((h: { name: string }) => h.name === current.name)) {
        made.addHandler(current, true);
      }
      return made;
    };
  }
  CallbackManager[PATCHED] = handler;
  return handler;
}

/**
 * Send the spans of an agent framework to AQ through OpenTelemetry.
 *
 * - `openai-agents` adds a trace processor to the OpenAI Agents SDK. Returns the processor.
 * - `langgraph` adds a LangChain callback handler to every run, which
 *   covers LangGraph graphs, nodes, model calls and tools. Returns the handler,
 *   which you may also pass in `callbacks` when a run should be traced on its own.
 *
 * Calling it twice for the same framework does nothing the second time.
 * Exclusive tracing must be requested on the first call and requires the SDK's
 * processor replacement API. A later additive-to-exclusive request is refused.
 */
export async function instrument(framework: Framework, options: InstrumentOptions = {}): Promise<any> {
  if (framework !== "openai-agents" && framework !== "langgraph") {
    throw new AQError(`AQ cannot instrument ${String(framework)}.`, "Use langgraph or openai-agents.");
  }
  if (isTracingDisabled()) return null;
  options = { ...options };
  const known = done.get(framework);
  if (known) {
    if (framework === "openai-agents" && options.exclusive && !known.exclusive) {
      throw new AQError("The OpenAI Agents SDK is already initializing or initialized with additive tracing.",
        "Set exclusive: true on the first instrument call, before running the agent. Restart the process to change this setup.");
    }
    return known.pending;
  }
  const pending: Promise<unknown> = framework === "openai-agents" ? openaiAgents(options) : langgraph(options);
  done.set(framework, { pending, exclusive: Boolean(options.exclusive) });
  try {
    return await pending;
  } catch (err) {
    done.delete(framework);
    throw err;
  }
}

/** Forget what `instrument` did. For tests. */
export function resetInstrument(): void {
  done.clear();
}

export { AgentsProcessor } from "./openaiAgents.js";
export {
  ModelCall, ToolCall, modelCall, toolCall, wrapAnthropic,
  type AnthropicLike, type MessagesLike, type ModelCallOptions, type ToolCallOptions, type WrapAnthropicOptions,
} from "./anthropic.js";
export { makeHandlerClass } from "./langgraph.js";
