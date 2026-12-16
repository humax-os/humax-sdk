"""The fingerprint on the spans of live requests: ``humax.fingerprint_attributes``.

One test per SDK case. The hashes are the published fingerprint vectors, so they
do not come from the code under test. The attribute names are written out here as the live match check reads them.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import warnings

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import humax_sdk
from humax_sdk import HumaxError, fingerprint, fingerprints

from test_fingerprint import MODEL, MODEL_SHA256, PROMPT, PROMPT_SHA256, SCHEMA, SCHEMA_SHA256, SETTINGS

VERSION, PROMPT_KEY, SCHEMA_KEY, MODEL_KEY = ("aq.fingerprint.version", "aq.fingerprint.prompt",
                                              "aq.fingerprint.output_schema", "aq.fingerprint.model")
FP = {"version": 1, "prompt": PROMPT_SHA256, "output_schema": SCHEMA_SHA256, "model": MODEL_SHA256}
ATTRIBUTES = {VERSION: 1, PROMPT_KEY: PROMPT_SHA256, SCHEMA_KEY: SCHEMA_SHA256, MODEL_KEY: MODEL_SHA256}


@pytest.fixture
def memory(monkeypatch):
    """A provider that keeps spans in memory, standing in for the global one."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    return exporter


def test_s1_the_vector_inputs_give_the_four_attributes_with_the_published_hashes(monkeypatch):
    fp = fingerprint(prompt=PROMPT, output_schema=SCHEMA, model=MODEL, model_settings=SETTINGS)
    assert fp == FP

    def no_hashing(*args, **kwargs):
        raise AssertionError("fingerprint_attributes hashes nothing: the hashes come from humax.fingerprint")

    monkeypatch.setattr(fingerprints, "sha256_text", no_hashing)
    monkeypatch.setattr(hashlib, "sha256", no_hashing)
    attributes = humax_sdk.fingerprint_attributes(fp)
    assert attributes == ATTRIBUTES
    # The number 1, as the check reads it. Not True, not 1.0.
    assert type(attributes[VERSION]) is int
    # A new dict each time, and the fingerprint is left as it was, so one FP serves Eval and the spans.
    assert fp == FP and humax_sdk.fingerprint_attributes(fp) is not attributes


def test_s2_only_the_parts_given_become_attributes_and_the_version_is_always_there():
    assert humax_sdk.fingerprint_attributes(fingerprint(prompt=PROMPT)) == {VERSION: 1, PROMPT_KEY: PROMPT_SHA256}
    assert humax_sdk.fingerprint_attributes(fingerprint(output_schema=SCHEMA)) == {VERSION: 1,
                                                                                   SCHEMA_KEY: SCHEMA_SHA256}
    assert humax_sdk.fingerprint_attributes(fingerprint(model=MODEL, model_settings=SETTINGS)) == {
        VERSION: 1, MODEL_KEY: MODEL_SHA256}
    assert set(humax_sdk.fingerprint_attributes(fingerprint(prompt=PROMPT, model=MODEL))) == {
        VERSION, PROMPT_KEY, MODEL_KEY}


# The sentences fingerprint_attributes refuses with, written out. The fix names this function, never Eval or scorers.
SPAN_FIX = " Make the fingerprint with humax_sdk.fingerprint, and pass it to fingerprint_attributes as it is."
NOT_A_DICT = "The fingerprint is not a dict." + SPAN_FIX
HOLDS_CHECKS = "The fingerprint holds checks." + SPAN_FIX
PROMPTS = "The fingerprint has a part called 'prompts', which Humax OS does not know." + SPAN_FIX
UNKNOWN_NAME = "The fingerprint has a part with a name Humax OS does not know." + SPAN_FIX
NOT_VERSION_1 = "The fingerprint version is not 1." + SPAN_FIX
NOT_A_HASH = "The fingerprint part {} is not a SHA-256 in 64 lowercase hex characters." + SPAN_FIX
NO_PART = ("The fingerprint has no part, and a version alone says nothing about a request. Pass the prompt, the "
           "output schema or the model to humax_sdk.fingerprint.")


REFUSED = [
    ("733046eb", NOT_A_DICT), (None, NOT_A_DICT), ([("version", 1)], NOT_A_DICT),
    # Spans carry no checks. Eval adds them to the upload only.
    ({**FP, "checks": {"5c000000-0000-0000-0000-000000000003": PROMPT_SHA256}}, HOLDS_CHECKS),
    # A short name that looks like a field is shown.
    ({**FP, "prompts": PROMPT_SHA256}, PROMPTS),
    # Any other name is not shown. A dict keyed by prompt text must not put that text into a log.
    ({**FP, PROMPT: PROMPT_SHA256}, UNKNOWN_NAME), ({**FP, "You are a health coach.": 1}, UNKNOWN_NAME),
    ({**FP, "Größe": 1}, UNKNOWN_NAME), ({**FP, "a" * 33: 1}, UNKNOWN_NAME), ({**FP, 5: 1}, UNKNOWN_NAME),
    ({**FP, "": 1}, UNKNOWN_NAME),
    # The prompt text is never taken: only its hash.
    ({"version": 1, "prompt": PROMPT}, NOT_A_HASH.format("prompt")),
    ({"version": 1, "prompt": PROMPT_SHA256.upper()}, NOT_A_HASH.format("prompt")),
    ({"version": 1, "output_schema": SCHEMA_SHA256[:63]}, NOT_A_HASH.format("output_schema")),
    ({"version": 1, "model": 5}, NOT_A_HASH.format("model")),
    ({**FP, "version": 2}, NOT_VERSION_1), ({**FP, "version": "1"}, NOT_VERSION_1),
    ({**FP, "version": 1.0}, NOT_VERSION_1), ({**FP, "version": True}, NOT_VERSION_1),
    ({"prompt": PROMPT_SHA256}, NOT_VERSION_1),
    # A version alone says nothing about the request.
    ({"version": 1}, NO_PART), (fingerprint(), NO_PART),
]


@pytest.mark.parametrize("fp,says", REFUSED, ids=[f"case{n}" for n in range(len(REFUSED))])
def test_s3_what_is_not_a_fingerprint_with_a_part_is_refused(fp, says):
    with pytest.raises(HumaxError) as refused:
        humax_sdk.fingerprint_attributes(fp)
    assert str(refused.value) == says
    assert not any(word in str(refused.value) for word in ("Eval", "scorer", "health coach", "Größe"))


def test_s3_eval_keeps_its_own_sentences_and_shows_no_part_name_that_is_not_field_like():
    """``Eval`` runs the same check. Its fixes still name Eval, and it shows no prompt text either."""
    eval_fix = " Make the fingerprint with humax_sdk.fingerprint, and pass it to Eval as it is."
    for fp, says in [
        ({**FP, PROMPT: PROMPT_SHA256}, "The fingerprint has a part with a name Humax OS does not know." + eval_fix),
        ({**FP, "prompts": 1}, "The fingerprint has a part called 'prompts', which Humax OS does not know." + eval_fix),
        ({**FP, "checks": {}}, "The fingerprint holds checks. Leave checks out. Eval adds the version of each local "
                               "scorer itself. Set humax_version on a scorer function to name its version."),
        ({**FP, "version": 2}, "The fingerprint version is not 1." + eval_fix),
    ]:
        with pytest.raises(HumaxError) as refused:
            fingerprints.check(fp)
        assert str(refused.value) == says


def test_s4_span_and_trace_put_the_attributes_on_the_span_as_the_check_reads_them(memory):
    attributes = humax_sdk.fingerprint_attributes(FP)
    with humax_sdk.span("activity report", **attributes):
        pass

    @humax_sdk.trace(name="write report", **attributes)
    def write(question):
        return question.upper()

    @humax_sdk.trace(**attributes)
    async def answer(question):
        return question.lower()

    assert write("How did I sleep?") == "HOW DID I SLEEP?" and asyncio.run(answer("Hi")) == "hi"
    # A span a framework opened: the attributes go on the current span.
    with otel_trace.get_tracer("a framework").start_as_current_span("chat"):
        otel_trace.get_current_span().set_attributes(attributes)

    spans = memory.get_finished_spans()
    assert [s.name.rsplit(".", 1)[-1] for s in spans] == ["activity report", "write report", "answer", "chat"]
    for s in spans:
        assert dict(s.attributes) == ATTRIBUTES, s.name
        assert type(s.attributes[VERSION]) is int
        # Hashes only: no prompt text on the span.
        assert not any(PROMPT in str(v) or "health coach" in str(v) for v in (s.name, *s.attributes.values()))
    # On the wire (OTLP, as the exporter of humax.init encodes it): the version is an integer, each hash is text.
    sent = [s for rs in encode_spans(spans).resource_spans for ss in rs.scope_spans for s in ss.spans]
    assert len(sent) == 4
    for s in sent:
        values = {kv.key: kv.value for kv in s.attributes}
        assert values[VERSION].WhichOneof("value") == "int_value" and values[VERSION].int_value == 1
        assert {k: (v.WhichOneof("value"), v.string_value) for k, v in values.items() if k != VERSION} == {
            k: ("string_value", h) for k, h in ATTRIBUTES.items() if k != VERSION}


def test_s5_the_function_has_its_public_name_and_its_earlier_module_name():
    assert humax_sdk.fingerprint_attributes is fingerprints.fingerprint_attributes
    assert "fingerprint_attributes" in humax_sdk.__all__
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert importlib.import_module("aq_sdk.fingerprints").fingerprint_attributes is (
            fingerprints.fingerprint_attributes)
        assert importlib.import_module("aq_sdk").fingerprint_attributes is fingerprints.fingerprint_attributes


def _run_eval(client, aq, task, fp):
    import io

    out = io.StringIO()
    aq.result["target"] = {"kind": "sdk", "fingerprint": fp}
    humax_sdk.Eval("weather", task, ["States the value"], fingerprint=fp, client=client, out=out, poll_s=0).run()
    return out.getvalue()


def test_s6_eval_checks_that_traced_task_spans_carry_the_uploaded_fingerprint(memory, client, aq):
    attrs = humax_sdk.fingerprint_attributes(FP)

    def matching(row):
        with humax_sdk.span("write report", **attrs):
            return f"ok {row['prompt']}"

    assert "Warning:" not in _run_eval(client, aq, matching, FP)

    def missing_fp(row):
        with humax_sdk.span("write report"):
            return f"ok {row['prompt']}"

    said = _run_eval(client, aq, missing_fp, FP)
    assert "Warning: spans from the task did not carry the fingerprint uploaded by Eval." in said

    wrong_fp = fingerprint(prompt=PROMPT + "extra", output_schema=SCHEMA, model=MODEL, model_settings=SETTINGS)

    def differing_prompt(row):
        with humax_sdk.span("write report", **humax_sdk.fingerprint_attributes(wrong_fp)):
            return f"ok {row['prompt']}"

    said = _run_eval(client, aq, differing_prompt, FP)
    assert "Warning: spans from the task carried a different fingerprint (prompt)" in said

    partial_fp = fingerprint(prompt=PROMPT)

    def partial_spans(row):
        with humax_sdk.span("write report", **humax_sdk.fingerprint_attributes(partial_fp)):
            return f"ok {row['prompt']}"

    said = _run_eval(client, aq, partial_spans, FP)
    assert "missing output_schema, model" in said

    def wrong_version(row):
        with humax_sdk.span("write report", **{"aq.fingerprint.version": 2, "aq.fingerprint.prompt": PROMPT_SHA256}):
            return f"ok {row['prompt']}"

    said = _run_eval(client, aq, wrong_version, FP)
    assert "without version 1" in said

    # Untraced task (produces no child spans): no warning.
    assert "Warning:" not in _run_eval(client, aq, lambda row: f"ok {row['prompt']}", FP)
