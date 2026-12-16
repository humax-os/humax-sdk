"""The fingerprint of what a task runs: one SHA-256 per part, so Humax OS can say which part differs.

    fp = humax.fingerprint(prompt=SYSTEM_PROMPT, output_schema=Report, model="vertex_ai/gemini-3.8-flash",
                           model_settings={"temperature": 0.2, "max_output_tokens": 8192})
    humax.Eval(..., system_prompt=SYSTEM_PROMPT, fingerprint=fp).run()

    with humax.span("write report", **humax.fingerprint_attributes(fp)):   # production code, the same fp
        ...

The parts, version 1:

- ``prompt``: the SHA-256 of the system prompt's UTF-8 text, exactly as given: the text your task sends, the same
  on every row. The same rule as every other prompt hash in Humax OS, the ``prompt_sha256`` of an answer included.
- ``output_schema``: the SHA-256 of the schema as RFC 8785 JSON (keys sorted, no white space, numbers as
  JavaScript writes them), so any language makes the same text.
- ``model``: the same for ``{"model_id": model, "settings": model_settings}``.
- ``checks``: one per local scorer, added by ``Eval``: the SHA-256 of the scorer function's source, or of
  ``fn.humax_version`` when the function has one. The source does not show code the function calls, such as a
  judge prompt kept elsewhere. Give such a scorer a ``humax_version`` and change it with the judge prompt.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import re
from collections.abc import Callable, Mapping
from decimal import Decimal
from typing import Any

from .errors import HumaxError

VERSION = 1
PARTS = ("prompt", "output_schema", "model")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
# The largest whole number a double holds exactly. A larger one would read as another number in JavaScript.
MAX_WHOLE = 2 ** 53
# The longest system prompt Humax OS stores. A longer one is refused, never cut.
MAX_PROMPT_CHARS = 50_000
FIX = "Make the fingerprint with humax_sdk.fingerprint, and pass it to Eval as it is."
CHECKS_FIX = ("Leave checks out. Eval adds the version of each local scorer itself. Set humax_version on a scorer "
              "function to name its version.")
# An unknown part is named in an error only when its name looks like a field. Any other key, such as prompt text
# used as a key by mistake, stays out of the message and so out of logs.
FIELD_NAME = re.compile(r"[A-Za-z0-9_]{1,32}")
# The span attributes of the parts, as the live match check of Humax OS reads them.
SPAN_PREFIX = "aq.fingerprint."
SPAN_FIX = "Make the fingerprint with humax_sdk.fingerprint, and pass it to fingerprint_attributes as it is."


def sha256_text(text: str) -> str:
    try:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        raise HumaxError("The text holds a lone surrogate, which is not valid UTF-8.",
                         "Pass text that can be written as UTF-8.") from None


def _number(value: float) -> str:
    """The text JavaScript writes for a double (Number::toString), as RFC 8785 asks."""
    if value == 0:
        return "0"
    # float.__repr__, not repr: a float subclass such as np.float64 writes its own repr ("np.float64(0.2)").
    _, digits, exponent = Decimal(float.__repr__(abs(float(value)))).normalize().as_tuple()
    s = "".join(map(str, digits))
    k, n = len(s), len(s) + exponent
    sign = "-" if value < 0 else ""
    if k <= n <= 21:
        return sign + s + "0" * (n - k)
    if 0 < n <= 21:
        return sign + s[:n] + "." + s[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * -n + s
    e = n - 1
    return f"{sign}{s[0]}{'.' + s[1:] if k > 1 else ''}e{'+' if e >= 0 else '-'}{abs(e)}"


def _string(value: str) -> str:
    sha256_text(value)  # refuses a lone surrogate
    return json.dumps(value, ensure_ascii=False)


def canonical_json(value: Any) -> str:
    """``value`` as RFC 8785 JSON. A value with no single JSON text (NaN, a set, a key that is not text) is refused."""
    if value is None or isinstance(value, bool):
        return json.dumps(value)
    if isinstance(value, int):
        if abs(value) > MAX_WHOLE:
            raise HumaxError(f"The whole number {value} is too large to hash the same way in every language.",
                             f"Use numbers up to {MAX_WHOLE:,}, or send it as text.")
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HumaxError("NaN and infinity have no JSON form.", "Leave them out of what you hash.")
        return _number(value)
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical_json(v) for v in value) + "]"
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise HumaxError("A key that is not text has no JSON form.", "Use text keys only.")
        keys = sorted(value, key=lambda k: k.encode("utf-16-be", "surrogatepass"))
        return "{" + ",".join(_string(k) + ":" + canonical_json(value[k]) for k in keys) + "}"
    raise HumaxError(f"A {type(value).__name__} has no JSON form.",
                     "Pass only text, numbers, true, false, null, lists and dicts with text keys.")


def fingerprint(prompt: str | None = None, output_schema: Any = None, model: str | None = None,
                model_settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The fingerprint parts of what you pass, for ``Eval(fingerprint=...)``. Pure: no network, no clock.

    ``prompt`` is the system prompt your task sends, the same text on every row. ``output_schema`` is the schema your
    code sends to the model, as a dict, or a pydantic model (its ``model_json_schema()``). ``model_settings`` is what
    your code sends with the call and changes answers (temperature, top_p, max output tokens, seed, stop sequences,
    response type, thinking budget). Leave out what differs between places but not in answers: timeouts, retries,
    project, region and keys. A part you do not pass is unknown, and an unknown part never matches.
    """
    out: dict[str, Any] = {"version": VERSION}
    if prompt is not None:
        if not isinstance(prompt, str):
            raise HumaxError("The prompt is not text.", "Pass the system prompt your task sends, as text.")
        out["prompt"] = sha256_text(prompt)
    if output_schema is not None:
        to_schema = getattr(output_schema, "model_json_schema", None)
        out["output_schema"] = sha256_text(canonical_json(to_schema() if callable(to_schema) else output_schema))
    if model_settings is not None and model is None:
        raise HumaxError("model_settings needs the model they are for.", "Pass model as well, such as "
                         "model=\"vertex_ai/gemini-3.8-flash\".")
    if model is not None:
        if not isinstance(model, str) or not model.strip():
            raise HumaxError("The model is not a model ID.", "Pass the model ID your task calls.")
        if model_settings is not None and not isinstance(model_settings, Mapping):
            raise HumaxError("model_settings is not a dict.", "Pass the settings your code sends as a dict.")
        out["model"] = sha256_text(canonical_json({"model_id": model, "settings": dict(model_settings or {})}))
    return out


def check(fp: Any, fix: str | None = None) -> dict[str, Any]:
    """A fingerprint, checked as Humax OS checks it. ``Eval`` runs this before any task runs, and
    ``fingerprint_attributes`` before it makes span attributes. ``fix`` is the fix every refusal names, for a caller
    other than ``Eval``. No refusal shows a value, or a part name that does not look like a field."""
    if not isinstance(fp, Mapping):
        raise HumaxError("The fingerprint is not a dict.", fix or FIX)
    if "checks" in fp:
        raise HumaxError("The fingerprint holds checks.", fix or CHECKS_FIX)
    unknown = [k for k in fp if k not in ("version", *PARTS)]
    if unknown:
        shown = isinstance(unknown[0], str) and FIELD_NAME.fullmatch(unknown[0])
        raise HumaxError(f"The fingerprint has a part called {unknown[0]!r}, which Humax OS does not know." if shown
                         else "The fingerprint has a part with a name Humax OS does not know.", fix or FIX)
    if type(fp.get("version")) is not int or fp["version"] != VERSION:
        raise HumaxError(f"The fingerprint version is not {VERSION}.", fix or FIX)
    for part in PARTS:
        if part in fp and not (isinstance(fp[part], str) and SHA256_HEX.fullmatch(fp[part])):
            raise HumaxError(f"The fingerprint part {part} is not a SHA-256 in 64 lowercase hex characters.",
                             fix or FIX)
    return dict(fp)


def fingerprint_attributes(fp: Any) -> dict[str, str | int]:
    """The span attributes of a fingerprint that ``fingerprint`` made, for the spans of live requests.

        FP = humax.fingerprint(prompt=SYSTEM_PROMPT, output_schema=Report, model=MODEL, model_settings=SETTINGS)
        FP_SPAN = humax.fingerprint_attributes(FP)   # once, at start-up

        with humax.span("write report", **FP_SPAN):   # around the model call, which is traced with its answer
            ...

    Humax OS reads them from any span of a live request that it stores with its answer, and compares each part with
    a test run that sent the same fingerprint. ``humax.span`` records no answer itself: the model call inside it, or
    the request around it, must be traced. Send one fingerprint per request, the one of the call that makes the
    answer. This takes the dict of hashes, so the prompt text never reaches a span, and it hashes nothing itself.
    It checks the fingerprint as ``Eval`` does. Spans carry no ``checks``.
    """
    checked = check(fp, SPAN_FIX)
    if not any(part in checked for part in PARTS):
        raise HumaxError("The fingerprint has no part, and a version alone says nothing about a request.",
                         "Pass the prompt, the output schema or the model to humax_sdk.fingerprint.")
    return {SPAN_PREFIX + "version": checked["version"],
            **{SPAN_PREFIX + part: checked[part] for part in PARTS if part in checked}}


def check_prompt(text: Any) -> None:
    """Refuse a system prompt Humax OS would refuse, before any task runs: not text, blank, longer than
    ``MAX_PROMPT_CHARS``, or holding a NUL character or a lone surrogate, which cannot be stored or hashed."""
    if (not isinstance(text, str) or not text.strip() or len(text) > MAX_PROMPT_CHARS or "\x00" in text
            or not _utf8(text)):
        raise HumaxError(f"system_prompt is not text of 1 to {MAX_PROMPT_CHARS:,} characters that can be stored.",
                         "Pass the system prompt your task sends, as text without NUL characters, or leave it out.")


def _utf8(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _lambda_text(fn: Callable[..., Any]) -> str | None:
    """The exact source text of a lambda, not of its whole line.

    The lambda's code object gives the line and column of each instruction (Python 3.11 and later). The lambda is
    the smallest one in its file whose body holds them all. Two lambdas on one line get their own text, and an edit
    elsewhere on the line changes neither. None when the source or the positions cannot be read.
    """
    spans = [p for p in fn.__code__.co_positions()
             if None not in p and (p[0], p[2]) != (p[1], p[3])]  # the zero-width start of the code has no place
    if not spans:
        return None
    lines, _ = inspect.findsource(fn)
    source = "".join(lines)
    first, last = min((p[0], p[2]) for p in spans), max((p[1], p[3]) for p in spans)
    holding = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Lambda)
               and (node.body.lineno, node.body.col_offset) <= first
               and last <= (node.body.end_lineno, node.body.end_col_offset)]
    if not holding:
        return None
    # Bodies that hold the same span nest, so the lambda itself is the one whose body starts last.
    found = max(holding, key=lambda node: (node.body.lineno, node.body.col_offset))
    return ast.get_source_segment(source, found)


def check_version(fn: Callable[..., Any]) -> str | None:
    """The version of a local scorer: its declared ``humax_version``, else its source. None when neither can be read.

    The source of a function is its ``def`` block. The source of a lambda is the lambda's own text, not its line.
    """
    declared = getattr(fn, "humax_version", None)
    if declared is not None:
        if not isinstance(declared, str) or not declared.strip():
            raise HumaxError("A scorer's humax_version is not text.", "Set humax_version to text, such as \"4\".")
        return sha256_text(declared)
    try:
        if getattr(fn, "__name__", None) == "<lambda>":
            text = _lambda_text(fn)
            return None if text is None else sha256_text(text)
        return sha256_text(inspect.getsource(fn))
    except (OSError, TypeError, SyntaxError, AttributeError):
        return None
