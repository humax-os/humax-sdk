/**
 * Trace an OpenAI Agents SDK agent in Humax OS and fail on a regression against the current version.
 *
 *     export HUMAX_API_KEY=humax_live_...  HUMAX_ENDPOINT=https://humax.example.com  OPENAI_API_KEY=sk-...
 *     npm run build
 *     npm exec -- tsc -p tsconfig.examples.json --noEmit false --allowImportingTsExtensions false --rootDir examples --outDir dist/examples
 *     node dist/examples/openai-agents-eval.js
 *
 * Set AQ_DATASET to a dataset you saved in Humax OS. With compareTo "current", the
 * scorers, the dataset version and the repeats come from the experiment
 * marked as the current version in Humax OS. The script exits 1 on a regression
 * and 3 on any other failure, so a CI job fails either way.
 */
import * as aq from "@humax-os/sdk";
import { Agent, run, tool } from "@openai/agents";
import { z } from "zod";

aq.init({ project: "openai-agents-weather" });
await aq.instrument("openai-agents");

const lookup = tool({
  name: "lookup_temperature",
  description: "The temperature in a city, in Celsius.",
  parameters: z.object({ city: z.string() }),
  execute: async ({ city }) => ({ Paris: 18, Oslo: 7, Cairo: 31 } as Record<string, number>)[city] ?? "unknown",
});

const agent = new Agent({
  name: "Weather agent",
  instructions: "Answer with the temperature. Use the tool.",
  model: process.env.OPENAI_MODEL ?? "gpt-4.1-mini",
  tools: [lookup],
});

async function weatherAgent(input: { prompt?: string } | string): Promise<string> {
  const prompt = typeof input === "string" ? input : input.prompt ?? JSON.stringify(input);
  const result = await run(agent, prompt);
  return String(result.finalOutput ?? "");
}

try {
  await new aq.Eval({
    dataset: process.env.AQ_DATASET ?? "reference-agent-weather",
    task: weatherAgent,
    compareTo: "current",
    failOn: "regression",
  }).run();
} catch (err) {
  console.error(String(err instanceof Error ? err.message : err));
  process.exitCode = err instanceof aq.RegressionError ? 1 : 3;
} finally {
  await aq.flush();
}
