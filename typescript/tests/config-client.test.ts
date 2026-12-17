import { inspect } from "node:util";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AQError, build, Client, Config, FINAL_CHECK_GRANT_HEADER, setConfig } from "../src/index.js";
import { paging } from "../src/client.js";
import { assertSafeEndpoint, assertSafeUiUrl } from "../src/config.js";
import { BASE, DS, FakeAQ, fakeClient, RESULT } from "./fake.js";

const ENV = [
  "HUMAX_API_KEY", "HUMAX_ENDPOINT", "HUMAX_UI_URL", "HUMAX_PROJECT",
  "AQ_API_KEY", "AQ_ENDPOINT", "AQ_UI_URL", "AQ_PROJECT",
];
let saved: Record<string, string | undefined>;

beforeEach(() => {
  saved = Object.fromEntries(ENV.map((k) => [k, process.env[k]]));
  for (const k of ENV) delete process.env[k];
});

afterEach(() => {
  for (const [k, v] of Object.entries(saved)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  setConfig(null);
});

function thrown(fn: () => unknown): AQError {
  try {
    fn();
  } catch (err) {
    expect(err).toBeInstanceOf(AQError);
    return err as AQError;
  }
  throw new Error("nothing was thrown");
}

async function rejected(promise: Promise<unknown>): Promise<AQError> {
  try {
    await promise;
  } catch (err) {
    expect(err).toBeInstanceOf(AQError);
    return err as AQError;
  }
  throw new Error("nothing was thrown");
}

describe("config", () => {
  it("takes settings from arguments, then HUMAX_* and legacy AQ_* environment", () => {
    process.env.HUMAX_API_KEY = "humax_live_env";
    process.env.HUMAX_ENDPOINT = "https://env.example/";
    process.env.HUMAX_UI_URL = "https://ui.example";
    let c = build("p");
    expect([c.apiKey, c.endpoint, c.uiUrl, c.project]).toEqual(["humax_live_env", "https://env.example", "https://ui.example", "p"]);
    c = build("p", "humax_live_arg", "http://localhost:8138");
    expect([c.apiKey, c.endpoint]).toEqual(["humax_live_arg", "http://localhost:8138"]);
  });

  it("falls back to legacy AQ_* env vars and prefers HUMAX_* when both are set", () => {
    process.env.AQ_API_KEY = "aq_live_legacy";
    process.env.AQ_ENDPOINT = "https://legacy.example/";
    process.env.AQ_UI_URL = "https://legacy-ui.example";
    process.env.AQ_PROJECT = "legacy-project";
    let c = build();
    expect([c.apiKey, c.endpoint, c.uiUrl, c.project]).toEqual([
      "aq_live_legacy", "https://legacy.example", "https://legacy-ui.example", "legacy-project",
    ]);

    process.env.HUMAX_API_KEY = "humax_live_primary";
    process.env.HUMAX_ENDPOINT = "https://humax.example/";
    c = build();
    expect([c.apiKey, c.endpoint]).toEqual(["humax_live_primary", "https://humax.example"]);
  });

  it("says what to set when the key or the address is missing", () => {
    expect(thrown(() => build("p", null, "https://x")).message).toContain("HUMAX_API_KEY");
    const err = thrown(() => build("p", "humax_live_k", "humax.example.com"));
    expect(err.message).toContain("HUMAX_ENDPOINT");
    expect(err.fix).toBeTruthy();
  });

  it("uses the address as the app address by default", () => {
    expect(build("p", "k", "https://aq.example").uiUrl).toBe("https://aq.example");
  });

  it("keeps both humax_live_ and aq_live_ keys out of logs and JSON", () => {
    for (const secret of ["humax_live_secretvalue", "aq_live_secretvalue"]) {
      const c = new Config({ project: "p", apiKey: secret, endpoint: "https://aq.test" });
      expect(inspect(c)).not.toContain(secret);
      expect(String(c)).not.toContain(secret);
      expect(JSON.stringify(c)).not.toContain(secret);
      expect(c.apiKey).toBe(secret);
    }
  });

  it.each([
    ["https://aq.example.com", true], ["http://localhost:8138", true], ["http://127.0.0.1:8138", true],
    ["http://[::1]:8138", true], ["http://aq.localhost", true], ["http://aq.example.com", false],
    ["http://127.0.0.1.evil.example.com", false],
  ])("allows plain http only for localhost: %s", (address, fine) => {
    if (fine) {
      expect(build("p", "k", address).endpoint).toBe(address);
    } else {
      const err = thrown(() => build("p", "k", address));
      expect(err.message).toContain("https");
      expect(err.fix).toBeTruthy();
    }
  });

  it("rejects cleartext non-localhost http:// in Config constructor and embedded credentials without echoing secrets", () => {
    const httpErr = thrown(() => new Config({ apiKey: "k", endpoint: "http://remote.example.com" }));
    expect(httpErr.message).toContain("https");

    for (const bad of ["https://alice:secret@humax.example.com", "https://alice@humax.example.com"]) {
      const buildErr = thrown(() => build("p", "k", bad));
      expect(buildErr.message).not.toContain("secret");
      expect(buildErr.message).not.toContain("alice");

      const ctorErr = thrown(() => new Config({ apiKey: "k", endpoint: bad }));
      expect(ctorErr.message).not.toContain("secret");
      expect(ctorErr.message).not.toContain("alice");
    }
  });

  it("accepts mixed-case schemes, strips trailing slashes, and rejects blank apiKey, control chars, query/fragment, and unsafe uiUrl", () => {
    const upper = new Config({ apiKey: "k", endpoint: "HTTPS://aq.example.com///", uiUrl: "https://ui.example.com//" });
    expect(upper.endpoint).toBe("HTTPS://aq.example.com");
    expect(upper.uiUrl).toBe("https://ui.example.com");
    expect(new Config({ apiKey: "k", endpoint: "HTTP://localhost:8138/" }).endpoint).toBe("HTTP://localhost:8138");
    expect(thrown(() => new Config({ apiKey: "k", endpoint: "HTTP://remote.example.com" })).message).toContain("https");
    expect(new Config({ apiKey: "k", endpoint: "https://aq.example.com/", uiUrl: "" }).uiUrl).toBe("https://aq.example.com");

    for (const blank of ["", "   ", "\t\n"]) {
      thrown(() => new Config({ apiKey: blank, endpoint: "https://aq.example.com" }));
      thrown(() => build("p", blank, "https://aq.example.com"));
    }

    for (const bad of [
      "https://aq.example.com?",
      "https://aq.example.com?a=1",
      "https://aq.example.com#",
      "https://aq.example.com#frag",
      "https://aq.example.com\r\n",
      "https://aq.example.com\t/x",
      "https://aq.example.com/\x00",
    ]) {
      thrown(() => assertSafeEndpoint(bad));
      thrown(() => new Config({ apiKey: "k", endpoint: bad }));
      thrown(() => build("p", "k", bad));
    }

    for (const badUi of [
      "javascript:alert(1)",
      "http://remote.example.com",
      "https://alice:secret@ui.example.com",
      "https://ui.example.com?",
      "https://ui.example.com?token=secret",
      "https://ui.example.com#",
      "https://ui.example.com#frag",
      "https://ui.example.com\n",
    ]) {
      const err = thrown(() => assertSafeUiUrl(badUi));
      expect(err.message).not.toContain("secret");
      expect(err.message).not.toContain("alice");
      thrown(() => new Config({ apiKey: "k", endpoint: "https://aq.example.com", uiUrl: badUi }));
      thrown(() => build("p", "k", "https://aq.example.com", badUi));
    }
  });
});

describe("client", () => {
  it("finds a dataset by name, ID or another case, and names the others on a miss", async () => {
    const client = fakeClient(new FakeAQ());
    expect((await client.dataset("weather")).id).toBe(DS);
    expect((await client.dataset(DS)).name).toBe("weather");
    expect((await client.dataset("WEATHER")).id).toBe(DS);
    const err = await rejected(client.dataset("nope"));
    expect(err.message).toContain("weather");
    expect(err.fix).toBeTruthy();
  });

  it("reads rows in pages", async () => {
    const aq = new FakeAQ();
    const old = paging.size;
    paging.size = 2;
    try {
      expect(await fakeClient(aq).rows(DS, 3)).toHaveLength(3);
    } finally {
      paging.size = old;
    }
    expect(aq.rowsPages).toEqual([0, 2]);
  });

  it("keeps the message, fix and code of an API error", async () => {
    const aq = new FakeAQ();
    aq.errors.set("GET /v1/scorers", [403, { code: "missing_scope", message: "No scorers:read.", fix: "Make a key with it." }]);
    const e = await rejected(fakeClient(aq).scorers());
    expect([e.status, e.code, e.detail, e.fix]).toEqual([403, "missing_scope", "No scorers:read.", "Make a key with it."]);
    expect(e.message).toBe("No scorers:read. Make a key with it.");
  });

  it("gives a plain 401 a fix", async () => {
    const aq = new FakeAQ();
    aq.errors.set("GET /v1/datasets", [401, "invalid api key"]);
    const e = await rejected(fakeClient(aq).datasets());
    expect(e.fix).toContain("key");
  });

  it("explains a validation error", async () => {
    const aq = new FakeAQ();
    aq.errors.set("GET /v1/datasets", [422, [{ loc: ["body", "repeats"], msg: "too big" }]]);
    const e = await rejected(fakeClient(aq).datasets());
    expect(e.detail).toBe("AQ did not accept the request. repeats: too big");
  });

  it("waits and retries on a rate limit, but does not retry a server error on a POST", async () => {
    const sleeps: number[] = [];
    const calls: string[] = [];
    const fetch = async (_url: string, init: RequestInit): Promise<Response> => {
      const method = init.method ?? "GET";
      calls.push(method);
      if (method === "GET" && calls.filter((m) => m === "GET").length === 1) {
        return new Response(JSON.stringify({ detail: "slow" }), { status: 429, headers: { "Retry-After": "7" } });
      }
      if (method === "POST") return new Response(JSON.stringify({ detail: "down" }), { status: 503 });
      return new Response("[]", { status: 200 });
    };
    const c = new Client({ config: new Config({ apiKey: "k", endpoint: "https://aq.test" }), fetch,
                           sleep: async (ms) => { sleeps.push(ms); } });
    expect(await c.datasets()).toEqual([]);
    expect(sleeps).toEqual([7000]);
    const e = await rejected(c.post("/v1/experiments", {}));
    expect(e.status).toBe(503);
    expect(calls.filter((m) => m === "POST")).toHaveLength(1);
  });

  it("says plainly when the server cannot be reached", async () => {
    const fetch = async (): Promise<Response> => {
      throw new TypeError("fetch failed");
    };
    const c = new Client({ config: new Config({ apiKey: "k", endpoint: "https://aq.test" }), fetch, sleep: async () => {} });
    const e = await rejected(c.datasets());
    expect(e.message).toContain("could not be reached");
    expect(e.fix).toBeTruthy();
  });

  it("finds an experiment by current, ID and name", async () => {
    const client = fakeClient(new FakeAQ());
    expect((await client.findExperiment("current", { datasetId: DS, agentId: "a" })).id).toBe(BASE);
    expect((await client.findExperiment(BASE, { datasetId: DS })).id).toBe(BASE);
    expect((await client.findExperiment("Current version", { datasetId: DS })).id).toBe(BASE);
    expect((await rejected(client.findExperiment("Missing", { datasetId: DS }))).fix).toBeTruthy();
  });

  it("refuses two completed experiments with the same name", async () => {
    const aq = new FakeAQ();
    const client = fakeClient(aq);
    vi.spyOn(client, "experiments").mockResolvedValue([aq.base, { ...aq.base, id: "e0000000-0000-0000-0000-000000000002" }]);
    const e = await rejected(client.findExperiment("Current version", { datasetId: DS }));
    expect(e.message).toContain("2 completed");
    expect(e.fix).toContain("ID");
  });

  it("polls until the experiment ends", async () => {
    const seen: unknown[] = [];
    const exp = await fakeClient(new FakeAQ()).wait(RESULT, { pollMs: 0, onProgress: (e) => seen.push(e) });
    expect(exp.status).toBe("completed");
    expect(seen.length).toBeGreaterThan(0);
  });

  it("cancels in AQ on a timeout and on a stop", async () => {
    const aq = new FakeAQ();
    aq.statuses = ["running"];
    const client = fakeClient(aq);
    const e = await rejected(client.wait(RESULT, { pollMs: 0, timeoutMs: 0 }));
    expect(e.code).toBe("wait_timeout");
    expect(e.message).toContain("cancelled");
    expect(aq.calls.filter(([m]) => m === "POST").map(([, p]) => p)).toEqual([`/v1/experiments/${RESULT}/cancel`]);

    const stop = new AbortController();
    stop.abort();
    const s = await rejected(client.wait(RESULT, { pollMs: 0, signal: stop.signal }));
    expect(s.code).toBe("stopped");
    expect(aq.calls.filter(([m]) => m === "POST")).toHaveLength(2);
  });

  it("does not cancel in AQ on timeout or stop when cancelOnInterrupt is false", async () => {
    const aq = new FakeAQ();
    aq.statuses = ["running"];
    const client = fakeClient(aq);
    const e = await rejected(client.wait(RESULT, { pollMs: 0, timeoutMs: 0, cancelOnInterrupt: false }));
    expect(e.code).toBe("wait_timeout");
    expect(e.message).not.toContain("cancelled");
    expect(aq.calls.filter(([m]) => m === "POST")).toHaveLength(0);

    const stop = new AbortController();
    stop.abort();
    const s = await rejected(client.wait(RESULT, { pollMs: 0, signal: stop.signal, cancelOnInterrupt: false }));
    expect(s.code).toBe("stopped");
    expect(s.message).toBe("Stopped waiting for the experiment.");
    expect(aq.calls.filter(([m]) => m === "POST")).toHaveLength(0);
  });

  it.each([
    { pollMs: Number.NaN },
    { pollMs: Number.POSITIVE_INFINITY },
    { pollMs: Number.NEGATIVE_INFINITY },
    { pollMs: -1 },
    { pollMs: "1" as unknown as number },
    { timeoutMs: Number.NaN },
    { timeoutMs: Number.POSITIVE_INFINITY },
    { timeoutMs: Number.NEGATIVE_INFINITY },
    { timeoutMs: -1 },
    { timeoutMs: "1" as unknown as number },
  ])("rejects invalid wait bounds: %j", async (opts) => {
    const aq = new FakeAQ();
    const client = fakeClient(aq);
    const err = await rejected(client.wait(RESULT, opts));
    expect(err.message).toMatch(/pollMs|timeoutMs/);
    expect(aq.calls).toHaveLength(0);
  });

  it("clamps wait sleep to remaining deadline and 32-bit timer max", async () => {
    const sleeps: number[] = [];
    const aq = new FakeAQ();
    aq.statuses = ["running", "completed"];
    const c = new Client({
      config: new Config({ apiKey: "aq_live_test_key", endpoint: "https://aq.test" }),
      fetch: aq.fetch,
      sleep: async (ms) => { sleeps.push(ms); },
    });
    await c.wait(RESULT, { pollMs: 1e12, timeoutMs: 500 });
    expect(sleeps).toHaveLength(1);
    expect(sleeps[0]).toBeLessThanOrEqual(500);
    expect(sleeps[0]).toBeGreaterThanOrEqual(0);

    sleeps.length = 0;
    aq.statuses = ["running", "completed"];
    await c.wait(RESULT, { pollMs: 1e12, timeoutMs: 1e12 });
    expect(sleeps).toEqual([0x7fff_ffff]);
  });

  it("aborts an in-flight experiment fetch promptly on signal without retrying", async () => {
    let getCalls = 0;
    let cancelCalls = 0;
    const fetch = async (url: string, init: RequestInit): Promise<Response> => {
      if (url.endsWith("/cancel")) {
        cancelCalls += 1;
        return new Response(JSON.stringify({ id: RESULT, status: "cancelled" }), { status: 200 });
      }
      getCalls += 1;
      return new Promise((_resolve, reject) => {
        init.signal?.addEventListener("abort", () => reject(init.signal?.reason ?? new Error("aborted")), { once: true });
      });
    };
    const c = new Client({ config: new Config({ apiKey: "k", endpoint: "https://aq.test" }), fetch, timeoutMs: 30_000 });
    const stop = new AbortController();
    setTimeout(() => stop.abort(), 20);
    const started = performance.now();
    const err = await rejected(c.wait(RESULT, { pollMs: 0, timeoutMs: 30_000, signal: stop.signal }));
    expect(err.code).toBe("stopped");
    expect(getCalls).toBe(1);
    expect(cancelCalls).toBe(1);
    expect(performance.now() - started).toBeLessThan(1000);
  });

  it("aborts an in-flight experiment fetch promptly when wait timeoutMs expires", async () => {
    let getCalls = 0;
    let cancelCalls = 0;
    const fetch = async (url: string, init: RequestInit): Promise<Response> => {
      if (url.endsWith("/cancel")) {
        cancelCalls += 1;
        return new Response(JSON.stringify({ id: RESULT, status: "cancelled" }), { status: 200 });
      }
      getCalls += 1;
      return new Promise((_resolve, reject) => {
        init.signal?.addEventListener("abort", () => reject(init.signal?.reason ?? new Error("aborted")), { once: true });
      });
    };
    const c = new Client({ config: new Config({ apiKey: "k", endpoint: "https://aq.test" }), fetch, timeoutMs: 30_000 });
    const started = performance.now();
    const err = await rejected(c.wait(RESULT, { pollMs: 0, timeoutMs: 30, cancelOnInterrupt: false }));
    expect(err.code).toBe("wait_timeout");
    expect(getCalls).toBe(1);
    expect(cancelCalls).toBe(0);
    expect(performance.now() - started).toBeLessThan(1000);
  });

  it("does not follow redirects and rejects 3xx with AQError", async () => {
    const inits: RequestInit[] = [];
    const fetch = async (_url: string, init: RequestInit): Promise<Response> => {
      inits.push(init);
      return new Response("", { status: 302, headers: { Location: "https://evil.example/leak" } });
    };
    const c = new Client({ config: new Config({ apiKey: "k", endpoint: "https://aq.test" }), fetch, sleep: async () => {} });
    const e = await rejected(c.datasets());
    expect(e.status).toBe(302);
    expect(inits).toHaveLength(1);
    expect(inits[0].redirect).toBe("manual");
  });

  it("handles 204 responses, rejects non-JSON 2xx with invalid_response, and bounds non-finite Retry-After", async () => {
    const sleeps: number[] = [];
    let mode: "html" | "empty204" | "infinity429" = "html";
    let count429 = 0;
    const fetch = async (): Promise<Response> => {
      if (mode === "html") {
        return new Response("<html>not json</html>", { status: 200, headers: { "Content-Type": "text/html" } });
      }
      if (mode === "empty204") {
        return new Response(null, { status: 204 });
      }
      count429 += 1;
      if (count429 === 1) {
        return new Response(JSON.stringify({ detail: "slow" }), { status: 429, headers: { "Retry-After": "Infinity" } });
      }
      return new Response("[]", { status: 200 });
    };
    const c = new Client({
      config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
      fetch,
      sleep: async (ms) => { sleeps.push(ms); },
    });

    const htmlErr = await rejected(c.datasets());
    expect(htmlErr.status).toBe(200);
    expect(htmlErr.code).toBe("invalid_response");

    mode = "empty204";
    expect(await c.post("/v1/empty", {})).toBeUndefined();

    mode = "infinity429";
    expect(await c.datasets()).toEqual([]);
    expect(sleeps).toEqual([10_000]);
  });

  it("sends the key and its own name on every call", async () => {
    let headers: Record<string, string> = {};
    const fetch = async (_url: string, init: RequestInit): Promise<Response> => {
      headers = init.headers as Record<string, string>;
      return new Response("[]");
    };
    await new Client({ config: new Config({ apiKey: "aq_live_x", endpoint: "https://aq.test" }), fetch }).scorers();
    expect(headers.Authorization).toBe("Bearer aq_live_x");
    expect(headers["User-Agent"]).toMatch(/^aq-sdk-ts\//);
  });

  it("classifies timeout and abort during response body read instead of invalid_response", async () => {
    let cancels = 0;
    const waitAbort = (sig: AbortSignal | null | undefined) => new Promise<never>((_resolve, reject) => {
      if (sig?.aborted) { reject(sig.reason ?? new Error("aborted")); return; }
      sig?.addEventListener("abort", () => reject(sig.reason ?? new Error("aborted")), { once: true });
    });
    const c = new Client({
      config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
      fetch: async (url: string, init: RequestInit): Promise<Response> => {
        if (url.endsWith("/cancel")) {
          cancels += 1;
          return new Response("{}", { status: 200 });
        }
        if (url.endsWith("/err-body")) {
          return { status: 500, headers: new Headers(), json: () => waitAbort(init.signal), text: () => waitAbort(init.signal) } as unknown as Response;
        }
        return { status: 200, headers: new Headers(), json: () => waitAbort(init.signal) } as unknown as Response;
      },
      sleep: async () => {},
    });

    const wtErr = await rejected(c.wait("exp-1", { timeoutMs: 25, pollMs: 100, cancelOnInterrupt: true }));
    expect(wtErr.code).toBe("wait_timeout");
    expect(cancels).toBe(1);

    const ac1 = new AbortController();
    const p1 = rejected(c.experiment("exp-1", { signal: ac1.signal }));
    ac1.abort();
    expect((await p1).code).toBe("stopped");

    const ac2 = new AbortController();
    const p2 = rejected(c.get("/err-body", {}, { signal: ac2.signal }));
    ac2.abort();
    expect((await p2).code).toBe("stopped");
  });

  it("encodes interpolated ID path segments and rejects empty, dot, or control-char IDs", async () => {
    const urls: string[] = [];
    const c = new Client({
      config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
      fetch: async (input: string) => {
        urls.push(input);
        return new Response(input.includes("/rows") ? "[]" : "{}", { status: 200 });
      },
      sleep: async () => {},
    });

    const weird = "../a/b?c=1#d";
    const enc = encodeURIComponent(weird);
    await c.rows(weird);
    await c.experiment(weird);
    await c.developmentCheck(weird);
    await c.taskVerdict(weird, "t-1");
    await c.cancel(weird);
    expect(urls).toEqual([
      `https://aq.test/v1/datasets/${enc}/rows?limit=1000&offset=0`,
      `https://aq.test/v1/experiments/${enc}`,
      `https://aq.test/v1/experiments/${enc}?development_must_pass=true`,
      `https://aq.test/v1/experiments/${enc}/verdict?task_id=t-1`,
      `https://aq.test/v1/experiments/${enc}/cancel`,
    ]);

    urls.length = 0;
    for (const bad of ["", ".", "..", "bad\nid", "bad\x00id", 123 as unknown as string]) {
      await rejected(c.rows(bad));
      await rejected(c.experiment(bad));
      await rejected(c.developmentCheck(bad));
      await rejected(c.taskVerdict(bad, "t-1"));
      await rejected(c.cancel(bad));
    }
    expect(urls).toHaveLength(0);
  });

  it("validates request paths, preserves endpoint base path, and merges query params", async () => {
    const urls: string[] = [];
    const c = new Client({
      config: new Config({ apiKey: "k", endpoint: "https://humax.example.com/demo/" }),
      fetch: async (input: string) => {
        urls.push(input);
        return new Response("[]", { status: 200 });
      },
      sleep: async () => {},
    });

    await c.get("/v1/datasets", { limit: 10 });
    await c.get("/v1/datasets?foo=1", { bar: "2", tag: ["a", "b"], skip: null, undef: undefined });
    expect(urls).toEqual([
      "https://humax.example.com/demo/v1/datasets?limit=10",
      "https://humax.example.com/demo/v1/datasets?foo=1&bar=2&tag=a&tag=b",
    ]);

    urls.length = 0;
    for (const bad of [
      "https://evil.example/x",
      "//evil.example/x",
      "/\\evil.example/x",
      "v1/datasets",
      "/v1/datasets\r\n",
      "/../admin",
      "/../demo-evil/x",
      "/..\\admin",
    ]) {
      await rejected(c.get(bad));
    }
    expect(urls).toHaveLength(0);

    const badClient = new Client({
      config: { project: null, apiKey: "k", endpoint: "http://evil.example", uiUrl: "https://ok.example" } as Config,
      fetch: async (input: string) => {
        urls.push(input);
        return new Response("[]", { status: 200 });
      },
      sleep: async () => {},
    });
    await rejected(badClient.get("/v1/datasets"));
    expect(urls).toHaveLength(0);
  });

  it("merges headers case-insensitively into a plain record", async () => {
    let seen: Record<string, string> = {};
    const c = new Client({
      config: new Config({ apiKey: "sdk-key", endpoint: "https://aq.test" }),
      fetch: async (_input: string, init: RequestInit) => {
        seen = init.headers as Record<string, string>;
        return new Response("{}", { status: 200 });
      },
    });

    await c.post("/v1/items", { ok: true }, {
      headers: {
        authorization: "Bearer override",
        "content-type": "application/merge-patch+json",
        "x-humax-final-check-grant": "old-grant",
        "X-Custom": "1",
        "x-custom": "2",
      },
      finalCheckGrant: "new-grant",
    });

    expect(Object.keys(seen).filter((k) => k.toLowerCase() === "authorization")).toEqual(["authorization"]);
    expect(seen.authorization).toBe("Bearer override");
    expect(Object.keys(seen).filter((k) => k.toLowerCase() === "content-type")).toEqual(["content-type"]);
    expect(seen["content-type"]).toBe("application/merge-patch+json");
    expect(Object.keys(seen).filter((k) => k.toLowerCase() === FINAL_CHECK_GRANT_HEADER.toLowerCase())).toEqual([FINAL_CHECK_GRANT_HEADER]);
    expect(seen[FINAL_CHECK_GRANT_HEADER]).toBe("new-grant");
    expect(Object.keys(seen).filter((k) => k.toLowerCase() === "x-custom")).toEqual(["x-custom"]);
    expect(seen["x-custom"]).toBe("2");
  });
});
