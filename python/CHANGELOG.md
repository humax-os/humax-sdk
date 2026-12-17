# Changelog

All notable changes to `humax-sdk` are recorded here.

## 0.1.1

- **Gate checks:** Return `UNJUDGED` (exit code 3) when a comparison verdict is missing or unrecognized, when `adopt_waits_for` is neither `None` nor a list (and guard iteration when formatting task lines and JUnit XML), or when a slice has no compared scorers. Undetectable slices with an empty scorer list remain unchanged.
- **Tracing re-initialization and shutdown:** Calling `init()` or `setup()` with a different endpoint or API key now replaces the previous exporter behind a single per-provider span processor and shuts the old processor down, instead of adding a second exporter. External replacement of the global tracer provider and direct `provider.shutdown()` calls are detected so a later `init()` creates a fresh exporter. Added `shutdown()`, and moved `set_config()` after `setup()` in `init()` so a failed `setup()` leaves the previous configuration intact.
- **URL path encoding:** Percent-encoded every interpolated ID path segment and rejected non-strings, empty strings, `.`, `..`, and ASCII control characters across `Client`, `Eval.rejudge`, and `Eval.judge_written`.
- **Optional overrides install hint:** Updated the missing-package hint for `model_call` and `tool_call` to suggest `pip install "humax-overrides>=0.1.1"`.

## 0.1.0

- Initial public release.
