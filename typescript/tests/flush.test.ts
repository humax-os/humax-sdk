/**
 * `flush` stops at its timeout and says whether the spans arrived (#3995).
 * The real exporter sends to a real HTTP server on localhost that answers when the test lets it.
 */
import { spawn } from "node:child_process";
import { createServer, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";

import { context, propagation, trace } from "@opentelemetry/api";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import * as humax from "../src/index.js";
import * as tracing from "../src/tracing.js";

let server: Server;
let url: string;
let status: number;
let holding: boolean;
let held: ServerResponse[];
let received: string;

function reply(res: ServerResponse): void {
  res.writeHead(status, { "content-length": "0" }).end();
}

/** Answer the requests that wait, and the ones that follow. */
function answer(): void {
  holding = false;
  for (const res of held.splice(0)) reply(res);
}

async function timed(timeoutMs?: number): Promise<[boolean, number]> {
  const begin = performance.now();
  const sent = await humax.flush(timeoutMs);
  return [sent, performance.now() - begin];
}

function reset(): void {
  trace.disable();
  context.disable();
  propagation.disable();
  tracing.resetTracing();
}

function init(): void {
  humax.init({ project: "p", apiKey: "humax_live_k", endpoint: url });
}

beforeEach(async () => {
  reset();
  status = 200;
  holding = false;
  held = [];
  received = "";
  server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => {
      received += Buffer.concat(chunks).toString("latin1");
      if (holding) held.push(res);
      else reply(res);
    });
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterEach(async () => {
  answer();
  await humax.shutdown();
  reset();
  humax.setConfig(null);
  delete process.env.HUMAX_TRACING_DISABLED;
  server.closeAllConnections();
  await new Promise((r) => server.close(r));
});

describe("flush", () => {
  it("resolves true when all spans were sent in time", async () => {
    init();
    humax.span("work", () => 1);
    expect(await humax.flush()).toBe(true);
    expect(received).toContain("work");
    expect(await humax.flush(1_000)).toBe(true);
  });

  it("resolves false at the timeout while the send goes on, and a later call waits for that send", async () => {
    init();
    holding = true;
    humax.span("work", () => 1);
    const [sent, took] = await timed(200);
    expect(sent).toBe(false);
    expect(took).toBeGreaterThan(150);
    expect(took).toBeLessThan(1_000);
    // The span left the queue, but the server has not taken it yet.
    expect((await timed(100))[0]).toBe(false);
    const later = humax.flush(5_000);
    answer();
    expect(await later).toBe(true);
    expect(received).toContain("work");
  });

  it("resolves false when the server refuses the spans, also for a send that was already on its way", async () => {
    init();
    status = 401;
    humax.span("refused", () => 1);
    expect(await humax.flush()).toBe(false);
    holding = true;
    humax.span("refused later", () => 1);
    expect(await humax.flush(50)).toBe(false);
    const later = humax.flush(5_000);
    answer();
    expect(await later).toBe(false);
    // The refused spans are gone. The next flush speaks for its own spans only.
    status = 200;
    humax.span("next", () => 1);
    expect(await humax.flush()).toBe(true);
  });

  it("never rejects when a processor throws, rejects or does not answer", async () => {
    const outcomes: (() => Promise<void>)[] = [
      () => { throw new Error("processor threw"); },
      () => Promise.reject(new Error("processor rejected")),
      () => new Promise<void>(() => {}),
    ];
    for (const forceFlush of outcomes) {
      reset();
      new NodeTracerProvider({
        spanProcessors: [{ onStart() {}, onEnd() {}, shutdown: async () => {}, forceFlush }],
      }).register();
      init();
      const [sent, took] = await timed(100);
      expect(sent).toBe(false);
      expect(took).toBeLessThan(1_000);
    }
  });

  it("resolves true at once without a provider or with tracing disabled", async () => {
    expect((await timed())[0]).toBe(true);
    init();
    holding = true;
    humax.span("work", () => 1);
    process.env.HUMAX_TRACING_DISABLED = "1";
    const [sent, took] = await timed();
    expect(sent).toBe(true);
    expect(took).toBeLessThan(100);
  });

  it("gives calls at the same time their own timeout", async () => {
    init();
    holding = true;
    humax.span("work", () => 1);
    const short = timed(100);
    const middle = timed(400);
    const long = timed(10_000);
    const [[a, aTook], [b, bTook]] = await Promise.all([short, middle]);
    expect([a, b]).toEqual([false, false]);
    expect(aTook).toBeLessThan(350);
    expect(bTook).toBeGreaterThan(350);
    expect(bTook).toBeLessThan(1_000);
    answer();
    expect((await long)[0]).toBe(true);
  });

  it("keeps its default timeout as a signal handler, which gets the name of the signal", async () => {
    init();
    holding = true;
    humax.span("work", () => 1);
    const handler = humax.flush as (signal: unknown) => Promise<boolean>;
    const sent = handler("SIGTERM");
    setTimeout(answer, 100);
    expect(await sent).toBe(true);
  });

  it("accepts a timeout longer than a timer can hold", async () => {
    init();
    humax.span("work", () => 1);
    expect(await humax.flush(Number.POSITIVE_INFINITY)).toBe(true);
  });
});

/** Runs in its own process with the sources, which vite loads. Vitest brings vite. `before` runs before `init`. */
async function script(body: string, before = ""): Promise<{ out: string; ms: number }> {
  const code = `
    import { createServer } from "vite";
    const vite = await createServer({ server: { middlewareMode: true, hmr: false, ws: false }, appType: "custom",
                                      logLevel: "error", optimizeDeps: { noDiscovery: true } });
    const humax = await vite.ssrLoadModule("/src/index.ts");
    await vite.close();
    ${before}
    humax.init({ project: "p", apiKey: "humax_live_k", endpoint: ${JSON.stringify(url)} });
    ${body}`;
  const child = spawn(process.execPath, ["--input-type=module", "-e", code], { stdio: ["ignore", "pipe", "pipe"] });
  let out = "";
  let err = "";
  child.stdout.on("data", (d) => { out += d; });
  child.stderr.on("data", (d) => { err += d; });
  const begin = performance.now();
  const code_ = await new Promise((r) => child.on("close", r));
  expect(err).toBe("");
  expect(code_).toBe(0);
  return { out, ms: performance.now() - begin };
}

describe("flush in a short script", () => {
  it("delivers the spans at exit without a call to flush", async () => {
    await script("humax.span('short script', () => 1);");
    expect(received).toContain("short script");
  }, 20_000);

  it("does not hold the process open until the timeout", async () => {
    const { out, ms } = await script(
      "void humax.flush(60_000).then(() => console.log('waited')); console.log('done');",
      `const { ProxyTracerProvider, trace } = await import("@opentelemetry/api");
       const never = { forceFlush: () => new Promise(() => {}), addSpanProcessor() {} };
       trace.setGlobalTracerProvider(Object.assign(new ProxyTracerProvider().getDelegate(), never));`);
    expect(out.trim()).toBe("done");
    expect(ms).toBeLessThan(15_000);
  }, 20_000);
});
