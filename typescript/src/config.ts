/** Where the SDK finds the Humax OS address and key: `init` arguments first, then the environment. */
import { HumaxError } from "./errors.js";

export const ENV_KEY = "HUMAX_API_KEY";
export const ENV_ENDPOINT = "HUMAX_ENDPOINT";
export const ENV_UI = "HUMAX_UI_URL";
export const ENV_PROJECT = "HUMAX_PROJECT";
export const ENV_FINAL_CHECK_GRANT = "HUMAX_FINAL_CHECK_GRANT";
export const ENV_TRACING_DISABLED = "HUMAX_TRACING_DISABLED";
export const ENV_ONLY_OWN_SPANS = "HUMAX_ONLY_OWN_SPANS";
export const FINAL_CHECK_GRANT_HEADER = "X-Humax-Final-Check-Grant";

/** Earlier AQ_* names still work; HUMAX_* wins when both are set. */
export const LEGACY_ENV: Record<string, string> = {
  [ENV_KEY]: "AQ_API_KEY",
  [ENV_ENDPOINT]: "AQ_ENDPOINT",
  [ENV_UI]: "AQ_UI_URL",
  [ENV_PROJECT]: "AQ_PROJECT",
  [ENV_TRACING_DISABLED]: "AQ_TRACING_DISABLED",
  [ENV_ONLY_OWN_SPANS]: "AQ_ONLY_OWN_SPANS",
};

const TRUTHY_ENV = new Set(["1", "true", "yes", "on"]);

/** Return true when `name`, or its earlier AQ_* name when `name` is blank, is set to a truthy value. */
export function envFlag(
  name: string,
  env: Record<string, string | undefined> | undefined = typeof process !== "undefined" ? process.env : undefined,
): boolean {
  if (!env) return false;
  let raw = env[name];
  if (typeof raw !== "string" || !raw.trim()) {
    raw = env[LEGACY_ENV[name]];
  }
  return typeof raw === "string" && TRUTHY_ENV.has(raw.trim().toLowerCase());
}

/** Return true when HUMAX_TRACING_DISABLED (or legacy AQ_TRACING_DISABLED) is set to a truthy value. */
export function isTracingDisabled(env?: Record<string, string | undefined>): boolean {
  return envFlag(ENV_TRACING_DISABLED, env);
}

function readEnv(name: string): string | undefined {
  return process.env[name] || process.env[LEGACY_ENV[name] ?? name] || undefined;
}

/** Resolve an explicit Final check grant, or fall back to HUMAX_FINAL_CHECK_GRANT only when allowed. */
export function resolveFinalCheckGrant(
  finalCheckGrant?: string | null,
  options: { allowEnv?: boolean } = {},
): string | null {
  if (finalCheckGrant !== undefined && finalCheckGrant !== null && typeof finalCheckGrant !== "string") {
    throw new HumaxError("finalCheckGrant must be a string.",
      "Pass the Final check grant token from Humax OS, or leave it unset.");
  }
  let raw: string | null = finalCheckGrant ?? null;
  if ((raw === null || !raw.trim()) && options.allowEnv) {
    raw = process.env[ENV_FINAL_CHECK_GRANT] ?? null;
  }
  if (raw === null) return null;
  const token = raw.trim();
  if (!token) return null;
  if (/[\r\n\0]/.test(token)) {
    throw new HumaxError("The Final check grant token is not valid.",
      "Copy the single-line Final check grant token from Humax OS.");
  }
  return token;
}

const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "::1"]);
const CONTROL_CHARS = /[\x00-\x1f\x7f]/;

/** The project, key and addresses. The key is kept out of logs, JSON and `console.log`. */
export class Config {
  readonly project: string | null;
  readonly endpoint: string;
  readonly uiUrl: string;
  readonly #apiKey: string;

  constructor(options: { project?: string | null; apiKey: string; endpoint: string; uiUrl?: string | null }) {
    if (typeof options.apiKey !== "string" || !options.apiKey.trim()) {
      throw new HumaxError("There is no Humax OS API key.", `Pass apiKey to init(), or set ${ENV_KEY}. ` +
        "Create a key in Humax OS under Settings, API keys.");
    }
    if (typeof options.endpoint !== "string" || CONTROL_CHARS.test(options.endpoint)) {
      assertSafeEndpoint(options.endpoint as string);
    }
    const endpoint = strip(options.endpoint);
    assertSafeEndpoint(endpoint);
    let uiUrl = endpoint;
    if (options.uiUrl !== undefined && options.uiUrl !== null && options.uiUrl !== "") {
      if (typeof options.uiUrl !== "string" || CONTROL_CHARS.test(options.uiUrl)) {
        assertSafeUiUrl(options.uiUrl as string);
      }
      const cleaned = strip(options.uiUrl);
      if (cleaned) {
        assertSafeUiUrl(cleaned);
        uiUrl = cleaned;
      }
    }
    this.project = options.project ?? null;
    this.#apiKey = options.apiKey;
    this.endpoint = endpoint;
    this.uiUrl = uiUrl;
  }

  get apiKey(): string {
    return this.#apiKey;
  }

  toJSON(): Record<string, unknown> {
    return { project: this.project, endpoint: this.endpoint, uiUrl: this.uiUrl };
  }

  toString(): string {
    return `Config(project=${this.project ?? "none"}, endpoint=${this.endpoint}, uiUrl=${this.uiUrl})`;
  }

  [Symbol.for("nodejs.util.inspect.custom")](): string {
    return this.toString();
  }
}

function strip(value: string): string {
  return value.trim().replace(/\/+$/, "");
}

function isLocal(hostname: string): boolean {
  const host = hostname.replace(/^\[|\]$/g, "").toLowerCase();
  return LOCAL_HOSTS.has(host) || host.endsWith(".localhost");
}

function assertSafeHttpUrl(address: string, what: string, bad: HumaxError, httpMessage: string): void {
  const label = what === "address" ? "endpoint URL" : "UI URL";
  if (typeof address !== "string" || CONTROL_CHARS.test(address) || !/^https?:\/\//i.test(address)) throw bad;
  if (/[?#]/.test(address)) {
    throw new HumaxError(`The Humax OS ${what} must not include a query string or fragment.`,
      `Remove the '?' or '#' part from the ${label}.`);
  }
  let parsed: URL;
  try {
    parsed = new URL(address);
  } catch {
    throw bad;
  }
  if ((parsed.protocol !== "http:" && parsed.protocol !== "https:") || !parsed.hostname) throw bad;
  if (parsed.search || parsed.hash) {
    throw new HumaxError(`The Humax OS ${what} must not include a query string or fragment.`,
      `Remove the '?' or '#' part from the ${label}.`);
  }
  if (parsed.username || parsed.password) {
    throw new HumaxError(`The Humax OS ${what} must not include a username or password.`,
      `Remove the credentials from the ${label}.`);
  }
  if (parsed.protocol === "http:" && !isLocal(parsed.hostname)) {
    throw new HumaxError(httpMessage, "Use the https:// address. Plain http:// is allowed only for localhost.");
  }
}

/** Validate that an endpoint is a safe http(s) URL without control chars, query/fragment, credentials, or remote cleartext http://. */
export function assertSafeEndpoint(address: string): void {
  assertSafeHttpUrl(
    address,
    "address",
    new HumaxError("There is no Humax OS address, or it does not start with http:// or https://.",
      `Pass endpoint to init(), or set ${ENV_ENDPOINT}, for example https://humax.example.com.`),
    "The Humax OS address uses http://, so the API key would travel in clear text.",
  );
}

/** Validate that a UI URL is a safe http(s) URL without control chars, query/fragment, credentials, or remote cleartext http://. */
export function assertSafeUiUrl(address: string): void {
  assertSafeHttpUrl(
    address,
    "UI URL",
    new HumaxError("The Humax OS UI URL must start with http:// or https://.",
      `Pass a valid uiUrl to init(), or set ${ENV_UI}, for example https://humax.example.com.`),
    "The Humax OS UI URL uses http://.",
  );
}

/** Build the settings from the arguments, then from HUMAX_* (falling back to AQ_*). */
export function build(project?: string | null, apiKey?: string | null, endpoint?: string | null,
                      uiUrl?: string | null): Config {
  const key = apiKey || readEnv(ENV_KEY);
  if (!key || !key.trim()) {
    throw new HumaxError("There is no Humax OS API key.", `Pass apiKey to init(), or set ${ENV_KEY}. ` +
      "Create a key in Humax OS under Settings, API keys.");
  }
  const rawAddress = endpoint || readEnv(ENV_ENDPOINT) || "";
  if (CONTROL_CHARS.test(rawAddress)) assertSafeEndpoint(rawAddress);
  const address = strip(rawAddress);
  assertSafeEndpoint(address);
  const rawUi = uiUrl || readEnv(ENV_UI) || "";
  if (CONTROL_CHARS.test(rawUi)) assertSafeUiUrl(rawUi);
  const ui = strip(rawUi) || address;
  assertSafeUiUrl(ui);
  return new Config({ project: project || readEnv(ENV_PROJECT) || null, apiKey: key, endpoint: address, uiUrl: ui });
}

let current: Config | null = null;

export function setConfig(config: Config | null): void {
  current = config;
}

/** The settings from `init`, or from the environment when `init` was not called. */
export function getConfig(): Config {
  return current ?? build();
}
