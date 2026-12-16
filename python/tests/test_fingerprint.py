"""The fingerprint of what a task runs, and the system prompt sent with an upload.

The vectors match the published fingerprint contract. Their canonical texts were written by hand and checked with
JavaScript's JSON.stringify, so the hashes do not come from the code under test. The number texts are what
JavaScript prints for each double (RFC 8785).
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import io
import struct

import pytest

from humax_sdk import Eval, HumaxError, fingerprint
from humax_sdk.fingerprints import canonical_json

from conftest import SC1, SC3

PROMPT = "You are a health coach.\nWrite the report in German: Größe, Gewicht, Schlaf.\n"
PROMPT_SHA256 = "733046ebe0c3b019bc5bad7eec974a2ba370dd70e16c00637bf4285fda5a2cff"
SCHEMA = {"type": "object", "required": ["sleep", "activity"],
          "properties": {"sleep": {"type": "string"}, "activity": {"type": "number", "minimum": 0.0}}}
SCHEMA_TEXT = ('{"properties":{"activity":{"minimum":0,"type":"number"},"sleep":{"type":"string"}},'
               '"required":["sleep","activity"],"type":"object"}')
SCHEMA_SHA256 = "2d4e7abc15622b87c72c339664b131ce2b5ec1642f7aa2c329903e38f1dcbcea"
MODEL = "vertex_ai/gemini-3.8-flash"
SETTINGS = {"temperature": 0.2, "top_p": 1.0, "max_output_tokens": 8192, "stop_sequences": ["END"]}
MODEL_TEXT = ('{"model_id":"vertex_ai/gemini-3.8-flash","settings":{"max_output_tokens":8192,'
              '"stop_sequences":["END"],"temperature":0.2,"top_p":1}}')
MODEL_SHA256 = "549e805aef7929e4b269f9af348a3e26eb9eeb3ff65eff3932900545ac3164cf"

# The bits of a double, and the text JavaScript (and so RFC 8785) writes for it.
NUMBERS = [
    ("0000000000000000", "0"), ("8000000000000000", "0"), ("0000000000000001", "5e-324"),
    ("8000000000000001", "-5e-324"), ("7fefffffffffffff", "1.7976931348623157e+308"),
    ("ffefffffffffffff", "-1.7976931348623157e+308"), ("4340000000000000", "9007199254740992"),
    ("c340000000000000", "-9007199254740992"), ("4430000000000000", "295147905179352830000"),
    ("44b52d02c7e14af5", "9.999999999999997e+22"), ("44b52d02c7e14af6", "1e+23"),
    ("44b52d02c7e14af7", "1.0000000000000001e+23"), ("444b1ae4d6e2ef4e", "999999999999999700000"),
    ("444b1ae4d6e2ef4f", "999999999999999900000"), ("444b1ae4d6e2ef50", "1e+21"),
    ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"), ("3eb0c6f7a0b5ed8d", "0.000001"),
    ("41b3de4355555553", "333333333.3333332"), ("41b3de4355555554", "333333333.33333325"),
    ("41b3de4355555555", "333333333.3333333"), ("41b3de4355555556", "333333333.3333334"),
    ("41b3de4355555557", "333333333.33333343"), ("becbf647612f3696", "-0.0000033333333333333333"),
    ("43143ff3c1cb0959", "1424953923781206.2"), ("3ff0000000000000", "1"), ("3fb999999999999a", "0.1"),
    ("3fc999999999999a", "0.2"), ("4415af1d78b58c40", "100000000000000000000"), ("3e7ad7f29abcaf48", "1e-7"),
    ("3eb0c6f7a0b5ed8e", "0.0000010000000000000002"),
]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ── S1, S2: the helper and its canonical form ──────────────────────────────

def test_the_vectors_give_the_published_hashes():
    assert sha(SCHEMA_TEXT) == SCHEMA_SHA256 and sha(MODEL_TEXT) == MODEL_SHA256 and sha(PROMPT) == PROMPT_SHA256
    assert canonical_json(SCHEMA) == SCHEMA_TEXT
    assert canonical_json({"model_id": MODEL, "settings": SETTINGS}) == MODEL_TEXT
    assert fingerprint(prompt=PROMPT, output_schema=SCHEMA, model=MODEL, model_settings=SETTINGS) == {
        "version": 1, "prompt": PROMPT_SHA256, "output_schema": SCHEMA_SHA256, "model": MODEL_SHA256}


def test_the_prompt_is_hashed_exactly_as_given():
    # The same rule as system_prompt_sha256 everywhere in Humax OS: no trimming, no line ending change.
    assert fingerprint(prompt=PROMPT)["prompt"] == PROMPT_SHA256
    assert fingerprint(prompt=PROMPT.rstrip("\n"))["prompt"] != PROMPT_SHA256
    assert fingerprint(prompt=PROMPT.replace("\n", "\r\n"))["prompt"] != PROMPT_SHA256


@pytest.mark.parametrize("bits,text", NUMBERS)
def test_numbers_are_written_as_javascript_writes_them(bits, text):
    value = struct.unpack(">d", bytes.fromhex(bits))[0]
    assert canonical_json(value) == text


def test_key_order_whitespace_and_float_form_do_not_change_the_hash():
    a = fingerprint(model=MODEL, model_settings={"temperature": 0.2, "top_p": 1.0, "max_output_tokens": 8192,
                                                  "stop_sequences": ["END"]})
    b = fingerprint(model=MODEL, model_settings={"stop_sequences": ["END"], "max_output_tokens": 8192.0, "top_p": 1,
                                                  "temperature": 0.2})
    assert a == b == {"version": 1, "model": MODEL_SHA256}
    # A value that changes answers changes the hash.
    assert fingerprint(model=MODEL, model_settings={**SETTINGS, "temperature": 0.3})["model"] != MODEL_SHA256


def test_keys_sort_by_utf16_code_units_and_strings_keep_their_characters():
    # U+1F600 is two UTF-16 units starting 0xD83D, so it sorts before U+FB01 (0xFB01), unlike by code point.
    assert canonical_json({"ﬁ": 1, "\U0001f600": 2}) == '{"\U0001f600":2,"ﬁ":1}'
    assert canonical_json({"a": "line\nbreak \"q\" \\ é   \x1f"}) == (
        '{"a":"line\\nbreak \\"q\\" \\\\ é   \\u001f"}')


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 2 ** 53 + 1, -(2 ** 53) - 1, {1: "x"}, {"a": {1, 2}},
                                   b"bytes", "lone \ud800 surrogate"])
def test_values_with_no_single_json_text_are_refused(value):
    with pytest.raises(HumaxError):
        fingerprint(output_schema={"x": value})


def test_only_the_parts_given_are_made_and_settings_need_a_model():
    assert fingerprint() == {"version": 1}
    assert set(fingerprint(output_schema=SCHEMA)) == {"version", "output_schema"}
    assert fingerprint(model=MODEL)["model"] == sha('{"model_id":"vertex_ai/gemini-3.8-flash","settings":{}}')
    with pytest.raises(HumaxError, match="model"):
        fingerprint(model_settings=SETTINGS)
    with pytest.raises(HumaxError):
        fingerprint(prompt=b"bytes")


def test_a_pydantic_model_is_hashed_as_its_json_schema():
    class Report:
        @classmethod
        def model_json_schema(cls):
            return SCHEMA

    assert fingerprint(output_schema=Report)["output_schema"] == SCHEMA_SHA256


# ── S3 to S6: Eval sends the prompt and the fingerprint ────────────────────

def band(output, expected):
    return 1.0


def run(client, aq, *, local_scorers=None, stored: dict | None = None, **kw):
    out = io.StringIO()
    if stored is not None:
        aq.result["target"] = {"kind": "sdk", **stored}
    Eval("weather", lambda x: f"answer for {x['prompt']}", ["States the value"], local_scorers=local_scorers,
         client=client, out=out, poll_s=0, **kw).run()
    uploads = [b for m, p, b in aq.calls if (m, p) == ("POST", "/v1/experiments/upload")]
    return uploads[-1], out.getvalue()


def test_eval_sends_the_prompt_and_the_fingerprint_with_a_check_version_per_local_scorer(client, aq):
    fp = fingerprint(prompt=PROMPT, output_schema=SCHEMA, model=MODEL, model_settings=SETTINGS)
    body, said = run(client, aq, local_scorers={"Intensity band": band}, system_prompt=PROMPT, fingerprint=fp,
                     stored={"fingerprint": fp})
    assert body["system_prompt"] == PROMPT
    assert body["fingerprint"] == {**fp, "checks": {SC3: sha(inspect.getsource(band))}}
    assert "did not store" not in said


def test_without_them_the_upload_body_is_as_before(client, aq):
    body, _ = run(client, aq)
    assert "system_prompt" not in body and "fingerprint" not in body


def test_local_scorers_alone_send_their_check_versions(client, aq):
    body, _ = run(client, aq, local_scorers={"Intensity band": band}, stored={"fingerprint": {"version": 1}})
    assert set(body["fingerprint"]) == {"version", "checks"} and list(body["fingerprint"]["checks"]) == [SC3]
    assert "system_prompt" not in body


def test_a_prompt_part_that_is_not_the_hash_of_the_prompt_is_refused_before_any_task_runs(client, aq):
    ran = []
    with pytest.raises(HumaxError, match="prompt"):
        Eval("weather", lambda x: ran.append(x), ["States the value"], system_prompt=PROMPT,
             fingerprint=fingerprint(prompt=PROMPT + " "), client=client, out=io.StringIO(), poll_s=0).run()
    assert not ran and not [c for c in aq.calls if c[1] == "/v1/experiments/upload"]


@pytest.mark.parametrize("kw", [
    {"system_prompt": "   "}, {"system_prompt": "x" * 50_001}, {"system_prompt": 5},
    # The server refuses these two as well, so Eval refuses them before any paid task call.
    {"system_prompt": "nul \x00 here"}, {"system_prompt": "hi \ud800 there"},
    {"fingerprint": "abc"}, {"fingerprint": {"version": 2, "prompt": PROMPT_SHA256}},
    {"fingerprint": {"version": 1, "prompts": PROMPT_SHA256}}, {"fingerprint": {"version": 1, "prompt": "ABC"}},
])
def test_a_bad_prompt_or_fingerprint_is_refused_before_any_task_runs(client, aq, kw):
    ran = []
    with pytest.raises(HumaxError):
        Eval("weather", lambda x: ran.append(x), ["States the value"], client=client, out=io.StringIO(), poll_s=0,
             **kw).run()
    assert not ran


def test_a_change_to_the_scorer_function_changes_its_check_version(client, aq):
    def first(output):
        return 1.0

    def second(output):
        return 0.9

    a, _ = run(client, aq, local_scorers={"Intensity band": first})
    b, _ = run(client, aq, local_scorers={"Intensity band": second})
    assert a["fingerprint"]["checks"][SC3] != b["fingerprint"]["checks"][SC3]


def test_a_declared_version_replaces_the_source_and_unreadable_source_is_left_out_and_said(client, aq):
    def judge(output):
        return 1.0

    judge.humax_version = "sleep-judge 4"
    body, _ = run(client, aq, local_scorers={"Intensity band": judge})
    assert body["fingerprint"]["checks"] == {SC3: sha("sleep-judge 4")}
    # A partial has no source of its own, so its version is unknown, never a match.
    body, said = run(client, aq, local_scorers={"Intensity band": functools.partial(lambda output, k: 1.0, k=1)})
    assert "fingerprint" not in body
    assert "Intensity band" in said and "humax_version" in said


def test_a_lambda_version_is_its_own_text_not_its_whole_line(tmp_path):
    """Two lambdas on one line get their own versions, and an edit elsewhere on the line changes neither."""
    import importlib.util

    from humax_sdk.fingerprints import check_version

    def load(name: str, text: str):
        path = tmp_path / f"{name}.py"
        path.write_text(text)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    a = load("checks_a", 'CHECKS = {"band": lambda output: 1.0, "sections": lambda output: 0.5}\n'
                         'NEST = lambda x: (lambda y: y + x)\n'
                         'MULTI = (lambda output:\n         output.strip() == "ok")\n')
    b = load("checks_b", 'CHECKS = {"band": lambda output: 1.0, "sections": lambda output: 0.25}\n')
    assert check_version(a.CHECKS["band"]) == sha("lambda output: 1.0")
    assert check_version(a.CHECKS["band"]) != check_version(a.CHECKS["sections"])
    assert check_version(b.CHECKS["band"]) == check_version(a.CHECKS["band"])
    assert check_version(b.CHECKS["sections"]) == sha("lambda output: 0.25") != check_version(a.CHECKS["sections"])
    assert check_version(a.NEST) == sha("lambda x: (lambda y: y + x)")
    assert check_version(a.NEST(1)) == sha("lambda y: y + x")
    assert check_version(a.MULTI) == sha('lambda output:\n         output.strip() == "ok"')


def test_a_server_that_does_not_store_the_fingerprint_is_said_once(client, aq):
    _, said = run(client, aq, system_prompt=PROMPT, stored={})
    assert said.count("did not store") == 1


def test_a_check_version_given_by_hand_is_refused_because_eval_makes_it(client, aq):
    with pytest.raises(HumaxError, match="checks"):
        Eval("weather", lambda x: x, ["States the value"], fingerprint={"version": 1, "checks": {SC1: PROMPT_SHA256}},
             client=client, out=io.StringIO(), poll_s=0).run()


def test_a_float_subclass_such_as_numpy_float64_hashes_as_its_plain_float():
    """NumPy 2 writes np.float64(0.2) as 'np.float64(0.2)'. Settings read with NumPy or pandas hold such values."""
    class Float64(float):
        """Acts as np.float64 does here: its own repr, and abs() keeps the type."""
        def __repr__(self) -> str:
            return f"np.float64({float(self)!r})"

        def __abs__(self) -> "Float64":
            return Float64(float.__abs__(self))

    assert canonical_json(Float64(0.2)) == "0.2" and canonical_json(Float64(1e21)) == "1e+21"
    assert fingerprint(model=MODEL, model_settings={**SETTINGS, "temperature": Float64(0.2)}) == {
        "version": 1, "model": MODEL_SHA256}


def test_plain_values_have_their_json_text():
    assert canonical_json(3) == "3" and canonical_json(-0.0) == "0" and canonical_json(True) == "true"
    assert canonical_json(None) == "null" and canonical_json([1.5, "x", (2,)]) == '[1.5,"x",[2]]'
