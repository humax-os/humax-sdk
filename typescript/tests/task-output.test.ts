import { afterEach, describe, expect, it } from "vitest";

import {
  Eval, HumaxError, MAX_METADATA_CHARS, MAX_STOP_REASON_CHARS, setConfig, TaskOutput,
  type EvalOptions, type UploadResult,
} from "../src/index.js";
import { FakeAQ, fakeClient, ROWS, Sink } from "./fake.js";

const GEMINI = "vertex_ai/gemini-3.8-flash";
const HASH = "c".repeat(64);

afterEach(() => setConfig(null));

async function runEval(
  task: EvalOptions["task"],
  extra: Partial<EvalOptions> = {},
): Promise<{ aq: FakeAQ; out: string; byPrompt: Record<string, UploadResult>; body: Record<string, any> }> {
  const aq = new FakeAQ();
  const out = new Sink();
  const ev = new Eval({
    dataset: "weather",
    task,
    scorers: ["States the value"],
    client: fakeClient(aq),
    out,
    pollMs: 0,
    stopOnSignals: false,
    ...extra,
  });
  await ev.run();
  const body = aq.sent("POST", "/v1/experiments/upload");
  const promptById = new Map(ROWS.map((r) => [r.id, r.input.prompt]));
  const byPrompt: Record<string, UploadResult> = {};
  for (const r of body.results as UploadResult[]) {
    byPrompt[promptById.get(r.row_id)!] = r;
  }
  return { aq, out: out.text, byPrompt, body };
}

describe("TaskOutput", () => {
  it("serializes output, model, usage, cost_usd, stop_reason, prompt_sha256, and metadata", async () => {
    const diag = { recovery_guard_drop: "rest day", strict_schema_ok: false, model_id: GEMINI };
    const { byPrompt, body, out } = await runEval(
      (row) => new TaskOutput(`answer for ${row.prompt}`, {
        model: GEMINI,
        usage: { input_tokens: 1200, output_tokens: 340 },
        costUsd: "0.0012",
        stopReason: "end_turn",
        promptSha256: HASH,
        metadata: diag,
      }),
      { model: GEMINI },
    );

    expect(body.model).toBe(GEMINI);
    const first = byPrompt["question 1"];
    expect(first.output).toBe("answer for question 1");
    expect(first.model).toBe(GEMINI);
    expect(first.tokens_in).toBe(1200);
    expect(first.tokens_out).toBe(340);
    expect(first.cost_usd).toBe("0.0012");
    expect(first.stop_reason).toBe("end_turn");
    expect(first.prompt_sha256).toBe(HASH);
    expect(first.metadata).toEqual(diag);
    expect(out).not.toContain("Left out");
  });

  it("accepts camelCase and snake_case option aliases and all token usage shapes", async () => {
    const { byPrompt, out } = await runEval((row) => {
      if (row.prompt === "question 1") {
        return new TaskOutput("a", {
          usage: { tokensIn: 50, tokensOut: 7 },
          cost_usd: 1e-7,
          stop_reason: "  length  ",
          prompt_sha256: HASH.toUpperCase(),
        });
      }
      if (row.prompt === "question 2") {
        return new TaskOutput("b", {
          usage: { prompt_tokens: 9, completion_tokens: 3 },
          costUsd: 0.0001,
        });
      }
      return new TaskOutput("c", {
        usage: { inputTokens: 15, outputTokens: 4 },
        stopReason: "x".repeat(MAX_STOP_REASON_CHARS),
      });
    });

    expect(byPrompt["question 1"]).toMatchObject({
      output: "a",
      tokens_in: 50,
      tokens_out: 7,
      cost_usd: "0.0000001",
      stop_reason: "length",
      prompt_sha256: HASH,
    });
    expect(byPrompt["question 2"]).toMatchObject({
      output: "b",
      tokens_in: 9,
      tokens_out: 3,
      cost_usd: "0.0001",
    });
    expect(byPrompt["question 2"]).not.toHaveProperty("stop_reason");
    expect(byPrompt["question 3"]).toMatchObject({
      output: "c",
      tokens_in: 15,
      tokens_out: 4,
      stop_reason: "x".repeat(MAX_STOP_REASON_CHARS),
    });
    expect(byPrompt["question 3"]).not.toHaveProperty("cost_usd");
    expect(out).not.toContain("Left out");
  });

  it("keeps plain return objects backwards-compatible without extracting TaskOutput fields", async () => {
    const { byPrompt, body } = await runEval((row) => {
      if (row.prompt === "question 1") {
        return { output: "x", usage: { input_tokens: 1 }, stop_reason: "length", metadata: { a: 1 } };
      }
      if (row.prompt === "question 2") {
        return new TaskOutput("plain-wrapped");
      }
      return "bare string";
    });

    expect(body).not.toHaveProperty("model");
    expect(byPrompt["question 1"].output).toEqual({
      output: "x",
      usage: { input_tokens: 1 },
      stop_reason: "length",
      metadata: { a: 1 },
    });
    for (const key of ["model", "tokens_in", "tokens_out", "cost_usd", "stop_reason", "prompt_sha256", "metadata"]) {
      expect(byPrompt["question 1"]).not.toHaveProperty(key);
      expect(byPrompt["question 2"]).not.toHaveProperty(key);
    }
    expect(byPrompt["question 2"].output).toBe("plain-wrapped");
    expect(byPrompt["question 3"].output).toBe("bare string");
  });

  it("leaves out invalid usage, model, cost, and prompt_sha256 with a warning while keeping the row", async () => {
    const { byPrompt, out } = await runEval(
      (row) => {
        if (row.prompt === "question 1") {
          return new TaskOutput("a", {
            usage: { input_tokens: -3, output_tokens: true as unknown as number },
            costUsd: "a lot",
            promptSha256: "not-a-hash",
          });
        }
        if (row.prompt === "question 2") {
          return new TaskOutput("b", {
            model: "gemini flash",
            costUsd: Number.NaN,
          });
        }
        return new TaskOutput("c", {
          model: "vertex_ai/example-other-model",
          costUsd: 0.5,
        });
      },
      { model: GEMINI },
    );

    expect(byPrompt["question 1"].output).toBe("a");
    for (const key of ["model", "tokens_in", "tokens_out", "cost_usd", "prompt_sha256"]) {
      expect(byPrompt["question 1"]).not.toHaveProperty(key);
    }
    expect(byPrompt["question 2"]).not.toHaveProperty("model");
    expect(byPrompt["question 2"]).not.toHaveProperty("cost_usd");
    expect(byPrompt["question 3"]).not.toHaveProperty("model");
    expect(byPrompt["question 3"].cost_usd).toBe("0.5");
    expect(out).toContain("Left out");
    expect(out).toContain("vertex_ai/example-other-model");
    expect(out).toContain("prompt hash");
  });

  it("leaves out invalid, blank, or oversized stop_reason with a warning", async () => {
    const { byPrompt, out } = await runEval((row) => {
      if (row.prompt === "question 1") {
        return new TaskOutput("a", { stopReason: 123 as unknown as string });
      }
      if (row.prompt === "question 2") {
        return new TaskOutput("b", { stopReason: "   " });
      }
      return new TaskOutput("c", { stopReason: "x".repeat(MAX_STOP_REASON_CHARS + 1) });
    });

    expect([byPrompt["question 1"].output, byPrompt["question 2"].output, byPrompt["question 3"].output])
      .toEqual(["a", "b", "c"]);
    for (const p of ["question 1", "question 2", "question 3"]) {
      expect(byPrompt[p]).not.toHaveProperty("stop_reason");
    }
    expect(out.match(/Left out/g)).toHaveLength(3);
    expect(out).toContain("stop_reason");
  });

  it("leaves out invalid or oversized metadata and stringifies non-plain values inside metadata", async () => {
    const when = new Date("2026-11-15T12:00:00.000Z");
    const { byPrompt, out } = await runEval((row) => {
      if (row.prompt === "question 1") {
        return new TaskOutput("a", { metadata: ["not", "an", "object"] as unknown as Record<string, unknown> });
      }
      if (row.prompt === "question 2") {
        return new TaskOutput("b", { metadata: { score: Number.NaN } });
      }
      return new TaskOutput("c", { metadata: { big: "x".repeat(MAX_METADATA_CHARS) } });
    });

    for (const p of ["question 1", "question 2", "question 3"]) {
      expect(byPrompt[p]).not.toHaveProperty("metadata");
    }
    expect(out.match(/Left out/g)).toHaveLength(3);
    expect(out).toContain("metadata");

    const { byPrompt: valid } = await runEval(() => new TaskOutput("a", {
      metadata: { strict_schema_ok: false, at: when },
    }));
    expect(valid["question 1"].metadata).toEqual({ strict_schema_ok: false, at: String(when) });
  });

  it("rejects an invalid model on EvalOptions in constructor", () => {
    expect(() => new Eval({
      dataset: "weather",
      task: () => "x",
      model: "not a valid model id",
    })).toThrow(HumaxError);
  });

  it("preserves zero tokens and zero cost and leaves out circular or over-limit values", async () => {
    const circular: Record<string, unknown> = { ok: true };
    circular.self = circular;
    const { byPrompt, out } = await runEval((row) => {
      if (row.prompt === "question 1") {
        return new TaskOutput("a", { usage: { tokensIn: 0, tokensOut: 0 }, costUsd: 0 });
      }
      if (row.prompt === "question 2") {
        return new TaskOutput("b", { costUsd: "1000000.0001", metadata: circular });
      }
      return new TaskOutput("c", { costUsd: -0.01 });
    });

    expect(byPrompt["question 1"]).toMatchObject({ tokens_in: 0, tokens_out: 0, cost_usd: "0" });
    expect(byPrompt["question 2"]).not.toHaveProperty("cost_usd");
    expect(byPrompt["question 2"]).not.toHaveProperty("metadata");
    expect(byPrompt["question 3"]).not.toHaveProperty("cost_usd");
    expect(out).toContain("Left out");
  });
});
