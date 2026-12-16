/**
 * Trace a LangGraph agent in Humax OS and evaluate it on a dataset from Humax OS.
 *
 *     export HUMAX_API_KEY=humax_live_...  HUMAX_ENDPOINT=https://humax.example.com
 *     npm run build
 *     npm exec -- tsc -p tsconfig.examples.json --noEmit false --allowImportingTsExtensions false --rootDir examples --outDir dist/examples
 *     node dist/examples/langgraph-eval.js
 *
 * The graph has a tool node and an answer node. It needs no model key, so
 * the example runs as it is. Swap the answer node for a chat model call to
 * evaluate a real agent. Set AQ_DATASET and AQ_SCORER to a dataset and a
 * scorer you saved in Humax OS.
 */
import * as aq from "@humax-os/sdk";
import { tool } from "@langchain/core/tools";
import { AIMessage, HumanMessage } from "@langchain/core/messages";
import { END, MessagesAnnotation, START, StateGraph } from "@langchain/langgraph";
import { z } from "zod";

aq.init({ project: "langgraph-weather" });
await aq.instrument("langgraph");

const TEMPERATURES: Record<string, number> = { Paris: 18, Oslo: 7, Cairo: 31 };

const lookup = tool(async ({ city }: { city: string }) => `${TEMPERATURES[city] ?? "unknown"} C`, {
  name: "lookup_temperature", description: "The temperature in a city.", schema: z.object({ city: z.string() }),
});

const graph = new StateGraph(MessagesAnnotation)
  .addNode("lookup", async (state) => {
    const question = String(state.messages.at(-1)?.content ?? "");
    const city = Object.keys(TEMPERATURES).find((c) => question.includes(c)) ?? "Paris";
    return { messages: [new AIMessage(`${city}: ${await lookup.invoke({ city })}`)] };
  })
  .addNode("answer", async (state) => ({ messages: [new AIMessage(`It is ${state.messages.at(-1)?.content}.`)] }))
  .addEdge(START, "lookup").addEdge("lookup", "answer").addEdge("answer", END)
  .compile();

async function weatherAgent(input: { prompt?: string } | string): Promise<string> {
  const prompt = typeof input === "string" ? input : input.prompt ?? JSON.stringify(input);
  const out = await graph.invoke({ messages: [new HumanMessage(prompt)] });
  return String(out.messages.at(-1)?.content);
}

const result = await new aq.Eval({
  dataset: process.env.AQ_DATASET ?? "reference-agent-weather",
  task: weatherAgent,
  scorers: [process.env.AQ_SCORER ?? "States the true value"],
}).run();
console.log(`Experiment ${result.experiment.id} is ${result.experiment.status}.`);
await aq.flush();
