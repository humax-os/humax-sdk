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

  it("scrubs tokens, caps detail lengths, and handles non-stringifiable error fields and non-array loc", async () => {
    const tokens = [
      "humax_live_secret_token_val",
      "aq_live_secret_token_val",
      "Bearer synthetic_bearer_tok",
      "fcg_synthetic_grant_tok",
      ["sk", "synthetic1234567890abcdef"].join("-"),
    ];
    const aq = new FakeAQ();
    aq.errors.set("GET /v1/datasets", [400, {
      code: "bad_request",
      message: `Rejected ${tokens.join(" ")}`,
      fix: "Retry without humax_live_fix_secret or fcg_fix_secret",
    }]);
    const scrubbed = await rejected(fakeClient(aq).datasets());
    for (const tok of tokens) {
      expect(scrubbed.detail).not.toContain(tok);
      expect(scrubbed.message).not.toContain(tok);
    }
    expect(scrubbed.fix).not.toContain("humax_live_fix_secret");
    expect(scrubbed.fix).not.toContain("fcg_fix_secret");
    expect(scrubbed.detail).toContain("[REDACTED]");

    aq.errors.set("GET /v1/datasets", [400, "Leak aq_live_plain_secret"]);
    const plain = await rejected(fakeClient(aq).datasets());
    expect(plain.detail).not.toContain("aq_live_plain_secret");
    expect(plain.detail).toContain("[REDACTED]");

    aq.errors.set("GET /v1/datasets", [500, {
      message: "m".repeat(5000),
      fix: "f".repeat(5000),
      code: "c".repeat(500),
    }]);
    const capped = await rejected(fakeClient(aq).datasets());
    expect(capped.detail.length).toBeLessThanOrEqual(1000);
    expect((capped.fix ?? "").length).toBeLessThanOrEqual(1000);

    const boundaryToken = ["sk", "boundary1234567890abcdef"].join("-");
    aq.errors.set("GET /v1/datasets", [400, { message: "a".repeat(995) + boundaryToken }]);
    const boundary = await rejected(fakeClient(aq).datasets());
    expect(boundary.detail.length).toBeLessThanOrEqual(1000);
    expect(boundary.detail).not.toContain("sk-boundary");

    aq.errors.set("GET /v1/datasets", [400, {
      message: { toString: null },
      fix: { toString: null },
      code: { toString: null },
    }]);
    const badObj = await rejected(fakeClient(aq).datasets());
    expect(badObj.status).toBe(400);
    expect(typeof badObj.detail).toBe("string");
    expect(badObj.fix).toBeNull();
    expect(badObj.code).toBeNull();

    aq.errors.set("GET /v1/datasets", [422, [{ loc: "body.field", msg: { toString: null } }]]);
    const badLoc = await rejected(fakeClient(aq).datasets());
    expect(badLoc.status).toBe(422);
    expect(badLoc.detail).toContain("AQ did not accept the request.");

    aq.errors.set("GET /v1/datasets", [422, [{ loc: ["body", { toString: null }], msg: "bad Bearer tok_secret" }]]);
    const badLocItem = await rejected(fakeClient(aq).datasets());
    expect(badLocItem.status).toBe(422);
    expect(badLocItem.detail).not.toContain("tok_secret");

    const direct = new AQError({ toString: null } as unknown as string, { toString: null } as unknown as string);
    expect(typeof direct.message).toBe("string");
    expect(typeof direct.detail).toBe("string");
    expect(typeof direct.fix).toBe("string");
  });

  it("validates Client timeoutMs and clamps oversized timeouts to 32-bit timer max", async () => {
    const config = new Config({ apiKey: "k", endpoint: "https://aq.test" });
    for (const bad of [-1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, "5" as unknown as number]) {
      expect(thrown(() => new Client({ config, timeoutMs: bad })).message).toContain("timeoutMs");
    }

    const timeoutSpy = vi.spyOn(AbortSignal, "timeout");
    try {
      const c = new Client({
        config,
        timeoutMs: 1e15,
        fetch: async () => new Response("[]", { status: 200 }),
      });
      await c.datasets();
      expect(timeoutSpy).toHaveBeenCalledWith(0x7fff_ffff);
    } finally {
      timeoutSpy.mockRestore();
    }
  });

  it("fails immediately without retries on unserializable bodies, unstringifiable params, and invalid headers or apiKey", async () => {
    let calls = 0;
    const sleeps: number[] = [];
    const fetch = async (): Promise<Response> => {
      calls += 1;
      return new Response("{}", { status: 200 });
    };
    const sleep = async (ms: number): Promise<void> => { sleeps.push(ms); };
    const c = new Client({ config: new Config({ apiKey: "k", endpoint: "https://aq.test" }), fetch, sleep });

    const bigIntErr = await rejected(c.request("POST", "/v1/items", { body: { n: 1n }, retryServerErrors: true }));
    expect(bigIntErr.message).not.toContain("ConnectError");
    expect(bigIntErr.message).not.toContain("could not be reached");

    const circular: Record<string, unknown> = {};
    circular.self = circular;
    const circErr = await rejected(c.post("/v1/items", circular));
    expect(circErr.message).not.toContain("ConnectError");

    await expect(c.get("/v1/items", { bad: { toString: null } as unknown as string })).rejects.toThrow();

    const badKey = "k_secret\nX-Extra: 1";
    const badKeyClient = new Client({ config: new Config({ apiKey: badKey, endpoint: "https://aq.test" }), fetch, sleep });
    const keyErr = await rejected(badKeyClient.datasets());
    expect(keyErr.message).not.toContain("k_secret");
    expect(keyErr.message).not.toContain("ConnectError");

    const hdrValErr = await rejected(c.get("/v1/items", {}, { headers: { "X-Custom": "val_secret\r\n" } }));
    expect(hdrValErr.message).not.toContain("val_secret");

    await rejected(c.get("/v1/items", {}, { headers: { "Bad Header": "ok" } }));
    await rejected(c.get("/v1/items", {}, { headers: { "X-Null": "a\x00b" } }));

    expect(calls).toBe(0);
    expect(sleeps).toEqual([]);
  });

  it("cancels unconsumed response bodies before retrying 429 and 502/503/504 responses", async () => {
    const events: string[] = [];
    const makeStreamResp = (label: string, status: number, headers?: Record<string, string>): Response => {
      const stream = new ReadableStream({
        start(controller) { controller.enqueue(new TextEncoder().encode("retry")); },
        cancel() { events.push(`cancel:${label}`); },
      });
      return new Response(stream, { status, headers });
    };
    const rejectingCancelResp = {
      status: 503,
      headers: new Headers(),
      bodyUsed: false,
      body: {
        locked: false,
        cancel: async () => {
          events.push("cancel:503-reject");
          throw new Error("cancel failed");
        },
      },
    } as unknown as Response;

    const queue = [
      makeStreamResp("429", 429, { "Retry-After": "1" }),
      makeStreamResp("502", 502),
      new Response("[]", { status: 200 }),
    ];
    let idx = 0;
    const c = new Client({
      config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
      fetch: async () => queue[idx++] ?? new Response("[]", { status: 200 }),
      sleep: async () => { events.push("sleep"); },
    });
    expect(await c.datasets()).toEqual([]);
    expect(events).toEqual(["cancel:429", "sleep", "cancel:502", "sleep"]);

    events.length = 0;
    const queue2 = [rejectingCancelResp, makeStreamResp("504", 504), new Response("[]", { status: 200 })];
    idx = 0;
    const c2 = new Client({
      config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
      fetch: async () => queue2[idx++]!,
      sleep: async () => {},
    });
    expect(await c2.datasets()).toEqual([]);
    expect(events).toEqual(["cancel:503-reject", "cancel:504"]);

    events.length = 0;
    const lockedResp = makeStreamResp("locked", 429, { "Retry-After": "1" });
    lockedResp.body!.getReader();
    const usedResp = new Response("used", { status: 429, headers: { "Retry-After": "1" } });
    await usedResp.text();
    const usedCancelSpy = usedResp.body ? vi.spyOn(usedResp.body, "cancel") : null;
    const queue3 = [lockedResp, usedResp, new Response("[]", { status: 200 })];
    idx = 0;
    const c3 = new Client({
      config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
      fetch: async () => queue3[idx++]!,
      sleep: async () => {},
    });
    expect(await c3.datasets()).toEqual([]);
    expect(events).toEqual([]);
    if (usedCancelSpy) expect(usedCancelSpy).not.toHaveBeenCalled();
  });

  it("guards rows() against invalid page sizes, repeated full pages, non-array JSON, and huge pages", async () => {
    const old = paging.size;
    try {
      let calls = 0;
      const config = new Config({ apiKey: "k", endpoint: "https://aq.test" });
      const guarded = new Client({
        config,
        fetch: async () => {
          calls += 1;
          if (calls > 5) throw new Error("infinite loop detected");
          return new Response("[]", { status: 200 });
        },
        sleep: async () => {},
      });
      for (const badSize of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
        paging.size = badSize;
        await rejected(guarded.rows(DS));
      }
      expect(calls).toBe(0);

      paging.size = 2;
      calls = 0;
      const repeating = new Client({
        config,
        fetch: async () => {
          calls += 1;
          if (calls > 5) throw new Error("infinite loop detected");
          return new Response(JSON.stringify([{ id: "r1", input: 1 }, { id: "r2", input: 2 }]), { status: 200 });
        },
        sleep: async () => {},
      });
      const repErr = await rejected(repeating.rows(DS));
      expect(repErr.code).toBe("invalid_response");
      expect(calls).toBe(2);

      const nonArray = new Client({
        config,
        fetch: async () => new Response(JSON.stringify({ rows: [] }), { status: 200 }),
      });
      const arrErr = await rejected(nonArray.rows(DS));
      expect(arrErr.code).toBe("invalid_response");

      paging.size = 2;
      const noIdPages = [[{ input: 1 }, { input: 2 }], [{ input: 3 }]];
      let noIdIdx = 0;
      const noIdClient = new Client({
        config,
        fetch: async () => new Response(JSON.stringify(noIdPages[noIdIdx++] ?? []), { status: 200 }),
      });
      expect(await noIdClient.rows(DS)).toHaveLength(3);

      const bigCount = 200_000;
      const bigPage = Array.from({ length: bigCount }, (_, i) => ({ id: `r${i}`, input: i }));
      paging.size = bigCount + 1;
      const huge = new Client({
        config,
        fetch: async () => ({ status: 200, headers: new Headers(), json: async () => bigPage }) as unknown as Response,
      });
      const got = await huge.rows(DS);
      expect(got).toHaveLength(bigCount);
    } finally {
      paging.size = old;
    }
  });

  it("parses strict Retry-After seconds and HTTP-dates and returns undefined for 205", async () => {
    const fixedNow = Date.UTC(2026, 11, 17, 12, 0, 0);
    const nowSpy = vi.spyOn(Date, "now").mockReturnValue(fixedNow);
    try {
      const cases: Array<[string | null, number]> = [
        [new Date(fixedNow + 15_000).toUTCString(), 15_000],
        [new Date(fixedNow - 60_000).toUTCString(), 1_000],
        [new Date(fixedNow + 120_000).toUTCString(), 30_000],
        ["2.5", 2_500],
        ["0", 1_000],
        ["5abc", 10_000],
        ["-5", 10_000],
        ["1.2.3", 10_000],
        ["not-a-date", 10_000],
      ];
      for (const [header, expectedMs] of cases) {
        const sleeps: number[] = [];
        let first = true;
        const c = new Client({
          config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
          fetch: async () => {
            if (first) {
              first = false;
              const headers: Record<string, string> = header === null ? {} : { "Retry-After": header };
              return new Response("slow", { status: 429, headers });
            }
            return new Response("[]", { status: 200 });
          },
          sleep: async (ms) => { sleeps.push(ms); },
        });
        expect(await c.datasets()).toEqual([]);
        expect(sleeps, `Retry-After=${String(header)}`).toEqual([expectedMs]);
      }

      const c205 = new Client({
        config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
        fetch: async () => new Response(null, { status: 205 }),
      });
      expect(await c205.post("/v1/reset", {})).toBeUndefined();
    } finally {
      nowSpy.mockRestore();
    }
  });

  it("enforces ByteString/C1 headers, scrubs opaque secrets, stops repeated ID-less pages, and checks strict RFC 9110 dates", async () => {
    let calls = 0;
    const sleeps: number[] = [];
    const noFetch = async (): Promise<Response> => {
      calls += 1;
      return new Response("{}", { status: 200 });
    };
    const recordSleep = async (ms: number): Promise<void> => { sleeps.push(ms); };
    const baseClient = new Client({
      config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
      fetch: noFetch,
      sleep: recordSleep,
    });

    for (const badChar of ["\u0085", "\u009f", "\u0100", "\u2603"]) {
      const badKey = `opaque_secret_${badChar}_tail`;
      const badClient = new Client({
        config: new Config({ apiKey: badKey, endpoint: "https://aq.test" }),
        fetch: noFetch,
        sleep: recordSleep,
      });
      const keyErr = await rejected(badClient.datasets());
      expect(keyErr.code).toBe("invalid_api_key");
      expect(keyErr.message).not.toContain("opaque_secret_");
      expect(keyErr.message).not.toContain(badChar);

      const hdrVal = `hdr_secret_${badChar}_tail`;
      const hdrErr = await rejected(baseClient.get("/v1/items", {}, { headers: { "X-Custom": hdrVal } }));
      expect(hdrErr.message).not.toContain("hdr_secret_");
      expect(hdrErr.message).not.toContain(badChar);
    }
    expect(calls).toBe(0);
    expect(sleeps).toEqual([]);

    const opaqueKey = "opaqueKeyValue98765";
    const opaqueGrant = "opaqueGrantValue43210";
    const errorPayloads: unknown[] = [
      { detail: { message: `bad ${opaqueKey}`, fix: `drop ${opaqueGrant}`, code: `err_${opaqueKey}` } },
      { detail: `echo ${opaqueKey} and ${opaqueGrant}` },
      { detail: [{ loc: ["body", "token"], msg: `rejected ${opaqueKey} / ${opaqueGrant}` }] },
    ];
    for (const payload of errorPayloads) {
      const c = new Client({
        config: new Config({ apiKey: opaqueKey, endpoint: "https://aq.test" }),
        fetch: async () => new Response(JSON.stringify(payload), { status: 400 }),
      });
      const err = await rejected(c.get("/v1/datasets", {}, { finalCheckGrant: opaqueGrant }));
      const combined = `${err.message} ${err.detail} ${err.fix ?? ""} ${err.code ?? ""}`;
      expect(combined).not.toContain(opaqueKey);
      expect(combined).not.toContain(opaqueGrant);
      expect(combined).toContain("[REDACTED]");
    }

    const shortKeyClient = new Client({
      config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
      fetch: async () => new Response(JSON.stringify({ detail: "unknown key format" }), { status: 400 }),
    });
    const shortErr = await rejected(shortKeyClient.datasets());
    expect(shortErr.detail).toBe("unknown key format");

    const oldSize = paging.size;
    try {
      paging.size = 2;
      let repCalls = 0;
      const repNoId = new Client({
        config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
        fetch: async () => {
          repCalls += 1;
          if (repCalls > 5) throw new Error("infinite loop detected");
          return new Response(JSON.stringify([{ input: "a" }, { input: "b" }]), { status: 200 });
        },
      });
      const repErr = await rejected(repNoId.rows(DS));
      expect(repErr.code).toBe("invalid_response");
      expect(repCalls).toBe(2);

      let mixedCalls = 0;
      const mixedPages = [
        [{ input: "x" }, { input: "y" }],
        [{ id: "r1", input: "1" }, { id: "r2", input: "2" }],
        [{ input: "x" }, { input: "y" }],
        [],
      ];
      const mixedClient = new Client({
        config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
        fetch: async () => new Response(JSON.stringify(mixedPages[mixedCalls++] ?? []), { status: 200 }),
      });
      expect(await mixedClient.rows(DS)).toHaveLength(6);
    } finally {
      paging.size = oldSize;
    }

    const fixedNow = Date.UTC(2026, 11, 17, 12, 0, 0);
    const nowSpy = vi.spyOn(Date, "now").mockReturnValue(fixedNow);
    try {
      const dateCases: Array<[string, number]> = [
        ["Thu, 17 Dec 2026 12:00:12 GMT", 12_000],
        ["Thursday, 17-Dec-26 12:00:14 GMT", 14_000],
        ["Thu Dec 17 12:00:18 2026", 18_000],
        ["Thu Dec  6 12:00:18 2026", 1_000],
        ["Thu, 2026-12-17T12:00:15Z", 10_000],
        ["Thu, 17 Dec 2026 12:00:15 +0000", 10_000],
        ["Foo, 17 Dec 2026 12:00:15 GMT", 10_000],
        ["Thu Dec 17 12:00:15 2026 GMT", 10_000],
        ["December 17, 2026 12:00:15 GMT", 10_000],
        ["Mon 123", 10_000],
      ];
      for (const [header, expectedMs] of dateCases) {
        const waits: number[] = [];
        let first = true;
        const c = new Client({
          config: new Config({ apiKey: "k", endpoint: "https://aq.test" }),
          fetch: async () => {
            if (first) {
              first = false;
              return new Response("slow", { status: 429, headers: { "Retry-After": header } });
            }
            return new Response("[]", { status: 200 });
          },
          sleep: async (ms) => { waits.push(ms); },
        });
        expect(await c.datasets()).toEqual([]);
        expect(waits, `Retry-After=${header}`).toEqual([expectedMs]);
      }
    } finally {
      nowSpy.mockRestore();
    }
  });
});
