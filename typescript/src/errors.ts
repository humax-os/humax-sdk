/** Errors of the SDK. Every message says what happened, and most say what to do next. */

export interface HumaxErrorOptions {
  status?: number | null;
  code?: string | null;
}

export type AQErrorOptions = HumaxErrorOptions;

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
    super(fix ? `${message} ${fix}` : message);
    this.name = "HumaxError";
    this.detail = message;
    this.fix = fix ?? null;
    this.status = options.status ?? null;
    this.code = options.code ?? null;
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
