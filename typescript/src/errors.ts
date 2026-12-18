/** Errors of the SDK. Every message says what happened, and most say what to do next. */

export interface HumaxErrorOptions {
  status?: number | null;
  code?: string | null;
}

export type AQErrorOptions = HumaxErrorOptions;

/** Convert an arbitrary value to text without throwing on non-stringifiable objects. */
export function safeErrorText(value: unknown): string {
  if (typeof value === "string") return value;
  try {
    return String(value);
  } catch {
    return "[unstringifiable]";
  }
}

/** A problem with a plain message and, when there is one, a fix. */
export class HumaxError extends Error {
  /** What happened. `error.message` holds the message and the fix together. */
  readonly detail: string;
  /** What to do about it, when there is something to do. */
  readonly fix: string | null;
  /** The HTTP status, when Humax OS answered with an error. */
  readonly status: number | null;
  /** A short machine code from Humax OS, such as `missing_scope`, or `wait_timeout` and `stopped` from the SDK. */
  readonly code: string | null;

  constructor(message: string, fix?: string | null, options: HumaxErrorOptions = {}) {
    const safeMessage = safeErrorText(message);
    const safeFix = fix === undefined || fix === null ? null : safeErrorText(fix);
    super(safeFix ? `${safeMessage} ${safeFix}` : safeMessage);
    this.name = "HumaxError";
    this.detail = safeMessage;
    this.fix = safeFix;
    this.status = options.status ?? null;
    this.code = options.code === undefined || options.code === null ? null : safeErrorText(options.code);
  }
}

/** Deprecated alias for `HumaxError`. `instanceof AQError` still catches every SDK error. */
export const AQError = HumaxError;
export type AQError = HumaxError;

/** The run is a regression and the caller asked to fail on one. */
export class RegressionError extends HumaxError {
  constructor(message: string, fix?: string | null, options: HumaxErrorOptions = {}) {
    super(message, fix, options);
    this.name = "RegressionError";
  }
}
