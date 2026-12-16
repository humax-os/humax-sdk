import { inspect } from "node:util";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AQError, build, Client, Config, setConfig } from "../src/index.js";
import { paging } from "../src/client.js";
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
});
