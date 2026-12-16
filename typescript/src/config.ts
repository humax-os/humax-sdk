/** Where the SDK finds the Humax OS address and key: `init` arguments first, then the environment. */
import { HumaxError } from "./errors.js";

export const ENV_KEY = "HUMAX_API_KEY";
export const ENV_ENDPOINT = "HUMAX_ENDPOINT";
export const ENV_UI = "HUMAX_UI_URL";
export const ENV_PROJECT = "HUMAX_PROJECT";
export const ENV_FINAL_CHECK_GRANT = "HUMAX_FINAL_CHECK_GRANT";
export const FINAL_CHECK_GRANT_HEADER = "X-Humax-Final-Check-Grant";

/** Earlier AQ_* names still work; HUMAX_* wins when both are set. */
export const LEGACY_ENV: Record<string, string> = {
  [ENV_KEY]: "AQ_API_KEY",
  [ENV_ENDPOINT]: "AQ_ENDPOINT",
  [ENV_UI]: "AQ_UI_URL",
  [ENV_PROJECT]: "AQ_PROJECT",
};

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

/** The project, key and addresses. The key is kept out of logs, JSON and `console.log`. */
export class Config {
  readonly project: string | null;
  readonly endpoint: string;
  readonly uiUrl: string;
  readonly #apiKey: string;

  constructor(options: { project?: string | null; apiKey: string; endpoint: string; uiUrl?: string | null }) {
    assertSafeEndpoint(options.endpoint);
    this.project = options.project ?? null;
    this.#apiKey = options.apiKey;
    this.endpoint = options.endpoint;
    this.uiUrl = options.uiUrl ?? options.endpoint;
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

/** Validate that an endpoint is a safe http(s) URL without embedded credentials or remote cleartext http://. */
export function assertSafeEndpoint(address: string): void {
  const badAddress = new HumaxError("There is no Humax OS address, or it does not start with http:// or https://.",
    `Pass endpoint to init(), or set ${ENV_ENDPOINT}, for example https://humax.example.com.`);
  if (!address.startsWith("http://") && !address.startsWith("https://")) throw badAddress;
  let parsed: URL;
  try {
    parsed = new URL(address);
  } catch {
    throw badAddress;
  }
  if (parsed.username || parsed.password) {
    throw new HumaxError("The Humax OS address must not include a username or password.",
      "Remove the credentials from the endpoint URL.");
  }
  if (parsed.protocol === "http:" && !isLocal(parsed.hostname)) {
    throw new HumaxError("The Humax OS address uses http://, so the API key would travel in clear text.",
      "Use the https:// address. Plain http:// is allowed only for localhost.");
  }
}

/** Build the settings from the arguments, then from HUMAX_* (falling back to AQ_*). */
export function build(project?: string | null, apiKey?: string | null, endpoint?: string | null,
                      uiUrl?: string | null): Config {
  const key = apiKey || readEnv(ENV_KEY);
  if (!key) {
    throw new HumaxError("There is no Humax OS API key.", `Pass apiKey to init(), or set ${ENV_KEY}. ` +
      "Create a key in Humax OS under Settings, API keys.");
  }
  const address = strip(endpoint || readEnv(ENV_ENDPOINT) || "");
  assertSafeEndpoint(address);
  const ui = strip(uiUrl || readEnv(ENV_UI) || address);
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
