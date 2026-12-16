import hashlib

import pytest

from humax_overrides import (
    DESCRIBE_SPAN_ATTR,
    ENV_FLAG,
    MAX_SYSTEM_PROMPT_CHARS,
    MAX_TOKENS_LIMIT,
    OverrideError,
    Resolved,
    describe,
    overrides_enabled,
    reasoning_request_fields,
    record_span_attributes,
    resolve,
    respond,
)

ON = {ENV_FLAG: "true"}
OFF: dict[str, str] = {}
ALLOWED = ["eu.amazon.nova-lite-v1:0", "eu.amazon.nova-pro-v1:0", "m2"]
DEFAULTS = {"system_prompt": "default prompt", "model_id": "eu.amazon.nova-lite-v1:0", "allowed_models": ALLOWED}


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class FakeSpan:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value


@pytest.mark.parametrize("value,expected", [
    ("true", True), ("1", True), ("YES", True), (" on ", True),
    ("false", False), ("0", False), ("", False), ("production", False),
])
def test_overrides_enabled_reads_flag(value, expected):
    assert overrides_enabled({ENV_FLAG: value}) is expected
    assert overrides_enabled({}) is False


def test_no_overrides_uses_defaults():
    r = resolve({"prompt": "hi"}, env=ON, **DEFAULTS)
    assert r == Resolved("default prompt", "eu.amazon.nova-lite-v1:0")
    assert r.aq() == {
        "model_id": "eu.amazon.nova-lite-v1:0",
        "system_prompt_sha256": _sha("default prompt"),
        "overrides_applied": False,
        "max_tokens": None,
        "reasoning_effort": None,
    }


def test_empty_overrides_object_is_not_applied():
    assert resolve({"prompt": "hi", "aq_overrides": {}}, env=ON, **DEFAULTS).overrides_applied is False


def test_system_prompt_override_applies_when_enabled():
    r = resolve({"aq_overrides": {"system_prompt": "new prompt"}}, env=ON, **DEFAULTS)
    assert r.system_prompt == "new prompt"
    assert r.model_id == DEFAULTS["model_id"]
    assert r.overrides_applied is True
    assert r.aq()["system_prompt_sha256"] == _sha("new prompt")


def test_model_override_applies_when_enabled():
    r = resolve({"aq_overrides": {"model_id": "eu.amazon.nova-pro-v1:0"}}, env=ON, **DEFAULTS)
    assert r.model_id == "eu.amazon.nova-pro-v1:0"
    assert r.system_prompt == "default prompt"
    assert r.overrides_applied is True


def test_overrides_ignored_without_flag():
    payload = {"aq_overrides": {"system_prompt": "x", "model_id": "y"}}
    r = resolve(payload, env=OFF, **DEFAULTS)
    assert (r.system_prompt, r.model_id) == ("default prompt", "eu.amazon.nova-lite-v1:0")
    assert r.overrides_applied is False
    assert r.aq()["overrides_ignored"]
    assert r.span_attributes()["humax.override.ignored"] is True


@pytest.mark.parametrize("bad", [
    "not an object",
    {"system_prompt": ""},
    {"system_prompt": 3},
    {"model_id": "   "},
])
def test_malformed_overrides_raise(bad):
    with pytest.raises(OverrideError):
        resolve({"aq_overrides": bad}, env=ON, **DEFAULTS)


def test_model_outside_allow_list_raises():
    with pytest.raises(OverrideError, match="not allowed"):
        resolve({"aq_overrides": {"model_id": "other"}}, env=ON, **DEFAULTS)
    r = resolve({"aq_overrides": {"model_id": "eu.amazon.nova-pro-v1:0"}}, env=ON, **DEFAULTS)
    assert r.model_id == "eu.amazon.nova-pro-v1:0"


def test_allowed_models_is_required():
    with pytest.raises(TypeError):
        resolve({"prompt": "hi"}, system_prompt="p", model_id="m", env=ON)


def test_empty_allow_list_refuses_every_model_override():
    with pytest.raises(OverrideError, match="not allowed"):
        resolve({"aq_overrides": {"model_id": "eu.amazon.nova-pro-v1:0"}}, env=ON,
                system_prompt="p", model_id="m", allowed_models=[])


@pytest.mark.parametrize("bad_key", ["system_promt", "model", "temperature", "top_p", "maxTokens"])
def test_unknown_override_key_is_refused(bad_key):
    with pytest.raises(OverrideError, match="Unknown aq_overrides key"):
        resolve({"aq_overrides": {bad_key: "x"}}, env=ON, **DEFAULTS)
    with pytest.raises(OverrideError, match=bad_key):
        resolve({"aq_overrides": {"system_prompt": "ok", bad_key: "x"}}, env=ON, **DEFAULTS)


def test_system_prompt_length_is_capped():
    resolve({"aq_overrides": {"system_prompt": "x" * MAX_SYSTEM_PROMPT_CHARS}}, env=ON, **DEFAULTS)
    with pytest.raises(OverrideError, match="longer than"):
        resolve({"aq_overrides": {"system_prompt": "x" * (MAX_SYSTEM_PROMPT_CHARS + 1)}}, env=ON, **DEFAULTS)
    with pytest.raises(OverrideError, match="longer than 10"):
        resolve({"aq_overrides": {"system_prompt": "x" * 11}}, env=ON, max_system_prompt_chars=10, **DEFAULTS)


def test_non_mapping_payload_uses_defaults():
    assert resolve("plain text", env=ON, **DEFAULTS).overrides_applied is False


def test_unknown_keys_ignored_when_overrides_disabled():
    r = resolve({"aq_overrides": {"system_promt": "x"}}, env=OFF, **DEFAULTS)
    assert r.overrides_applied is False and r.overrides_ignored is True


def test_record_span_attributes_sets_contract_keys():
    span = FakeSpan()
    r = resolve({"aq_overrides": {"model_id": "m2"}}, env=ON, **DEFAULTS)
    attrs = record_span_attributes(r, span)
    assert span.attributes == attrs
    assert attrs["humax.override.model_id"] == "m2"
    assert attrs["humax.override.system_prompt_sha256"] == _sha("default prompt")
    assert attrs["humax.override.applied"] is True


def test_record_span_attributes_without_span_does_not_fail():
    attrs = record_span_attributes(Resolved("p", "m"))
    assert attrs["humax.override.model_id"] == "m"


def test_respond_wraps_result_with_aq():
    r = Resolved("p", "m", overrides_applied=True)
    assert respond("answer", r) == {"result": "answer", "aq": r.aq()}


def test_describe_reports_prompt_model_and_allowed_models():
    out = describe({"aq_describe": True}, env=ON, **DEFAULTS)
    d = out["aq"]["describe"]
    assert d["system_prompt"] == "default prompt" and d["system_prompt_sha256"] == _sha("default prompt")
    assert d["model_id"] == "eu.amazon.nova-lite-v1:0"
    assert d["allowed_models"] == sorted(ALLOWED) and d["contract_version"] == 8
    assert d["supported_keys"] == ["max_tokens", "model_id", "reasoning_effort", "system_prompt"]
    assert "result" not in out


def test_describe_adds_the_default_model_to_the_allowed_list():
    out = describe({"aq_describe": True}, env=ON, system_prompt="p", model_id="own", allowed_models=["m2"])
    assert out["aq"]["describe"]["allowed_models"] == ["m2", "own"]


def test_describe_keeps_the_prompt_private_in_production():
    out = describe({"aq_describe": True}, env=OFF, **DEFAULTS)
    assert out["aq"]["describe"] is None
    assert ENV_FLAG in out["aq"]["describe_ignored"]
    assert "default prompt" not in str(out)


@pytest.mark.parametrize("payload", [{"prompt": "q"}, {"aq_describe": "yes"}, {"aq_describe": 1}, "text", None])
def test_describe_ignores_other_requests(payload):
    assert describe(payload, env=ON, **DEFAULTS) is None


def test_describe_marks_active_recording_otel_span(monkeypatch):
    import sys
    import types

    class RecordingSpan(FakeSpan):
        def __init__(self, recording: bool = True):
            super().__init__()
            self._recording = recording

        def is_recording(self) -> bool:
            return self._recording

    active = RecordingSpan(recording=True)
    trace_mod = types.ModuleType("opentelemetry.trace")
    trace_mod.get_current_span = lambda: active
    otel_mod = types.ModuleType("opentelemetry")
    otel_mod.trace = trace_mod
    monkeypatch.setitem(sys.modules, "opentelemetry", otel_mod)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", trace_mod)

    # Non-describe request never stamps the span.
    assert describe({"prompt": "hi"}, env=ON, **DEFAULTS) is None
    assert DESCRIBE_SPAN_ATTR not in active.attributes

    # Describe stamps even when AQ_NON_PRODUCTION is off (still a describe probe).
    assert describe({"aq_describe": True}, env=OFF, **DEFAULTS)["aq"]["describe"] is None
    assert active.attributes == {DESCRIBE_SPAN_ATTR: True}

    # Describe stamps when AQ_NON_PRODUCTION is on.
    active.attributes.clear()
    assert describe({"aq_describe": True}, env=ON, **DEFAULTS)["aq"]["describe"] is not None
    assert active.attributes == {DESCRIBE_SPAN_ATTR: True}

    # Non-recording span is left untouched.
    inactive = RecordingSpan(recording=False)
    trace_mod.get_current_span = lambda: inactive
    assert describe({"aq_describe": True}, env=ON, **DEFAULTS)["aq"]["describe"] is not None
    assert inactive.attributes == {}


def test_describe_works_when_opentelemetry_is_missing(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def block_otel(name, *args, **kwargs):
        if name == "opentelemetry" or name.startswith("opentelemetry."):
            raise ImportError("no otel")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_otel)
    out = describe({"aq_describe": True}, env=ON, **DEFAULTS)
    assert out["aq"]["describe"]["model_id"] == "eu.amazon.nova-lite-v1:0"


# ── Contract version 3: max_tokens and reasoning_effort ────────────────────

NOVA2 = "eu.amazon.nova-2-lite-v1:0"
SONNET_46 = "eu.anthropic.claude-sonnet-4-6"
SONNET_45 = "eu.anthropic.claude-sonnet-4-5-20250929-v1:0"
V3 = {"system_prompt": "default prompt", "model_id": "eu.amazon.nova-lite-v1:0",
      "allowed_models": ["eu.amazon.nova-lite-v1:0", NOVA2, SONNET_46, SONNET_45]}


def test_max_tokens_override_applies_and_is_echoed():
    r = resolve({"aq_overrides": {"max_tokens": 2048}}, env=ON, max_tokens=1024, **V3)
    assert r.max_tokens == 2048 and r.overrides_applied is True
    assert r.aq()["max_tokens"] == 2048 and r.aq()["reasoning_effort"] is None
    assert r.bedrock_model_kwargs() == {"model_id": "eu.amazon.nova-lite-v1:0", "max_tokens": 2048}
    assert r.span_attributes()["humax.override.max_tokens"] == 2048


def test_the_agents_own_settings_are_echoed_without_overrides():
    r = resolve({"prompt": "q"}, env=ON, max_tokens=1024, temperature=0.2, **V3)
    assert r.aq()["max_tokens"] == 1024 and r.overrides_applied is False
    assert r.bedrock_model_kwargs() == {"model_id": "eu.amazon.nova-lite-v1:0", "max_tokens": 1024,
                                        "temperature": 0.2}


@pytest.mark.parametrize("bad", [0, -1, MAX_TOKENS_LIMIT + 1, 1.5, "100", True])
def test_bad_max_tokens_is_refused(bad):
    with pytest.raises(OverrideError, match="max_tokens must be a whole number"):
        resolve({"aq_overrides": {"max_tokens": bad}}, env=ON, **V3)


@pytest.mark.parametrize("bad", ["max", "LOW", "", 1])
def test_bad_reasoning_effort_is_refused(bad):
    with pytest.raises(OverrideError, match="low, medium or high"):
        resolve({"aq_overrides": {"model_id": NOVA2, "reasoning_effort": bad}}, env=ON, **V3)


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_nova_2_gets_its_reasoning_config(effort):
    r = resolve({"aq_overrides": {"model_id": NOVA2, "reasoning_effort": effort}}, env=ON, **V3)
    assert r.aq()["reasoning_effort"] == effort and r.aq()["model_id"] == NOVA2
    assert r.bedrock_model_kwargs() == {"model_id": NOVA2, "additional_request_fields": {
        "reasoningConfig": {"type": "enabled", "maxReasoningEffort": effort}}}
    assert r.span_attributes()["humax.override.reasoning_effort"] == effort


def test_nova_2_low_keeps_the_agents_temperature_and_max_tokens():
    r = resolve({"aq_overrides": {"model_id": NOVA2, "reasoning_effort": "low"}}, env=ON,
                max_tokens=1024, temperature=0.2, **V3)
    assert r.bedrock_model_kwargs()["temperature"] == 0.2 and r.bedrock_model_kwargs()["max_tokens"] == 1024


@pytest.mark.parametrize("settings,named", [
    ({"temperature": 0.2}, "temperature"), ({"top_p": 0.9}, "top_p"), ({"max_tokens": 1024}, "max_tokens"),
])
def test_nova_2_high_refuses_settings_bedrock_rejects(settings, named):
    with pytest.raises(OverrideError, match=f"Bedrock rejects {named} with high reasoning effort"):
        resolve({"aq_overrides": {"model_id": NOVA2, "reasoning_effort": "high"}}, env=ON, **settings, **V3)
    with pytest.raises(OverrideError, match="max_tokens with high"):
        resolve({"aq_overrides": {"model_id": NOVA2, "reasoning_effort": "high", "max_tokens": 5000}}, env=ON, **V3)


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_newer_claude_gets_adaptive_thinking_with_effort(effort):
    r = resolve({"aq_overrides": {"model_id": SONNET_46, "reasoning_effort": effort}}, env=ON, max_tokens=4096, **V3)
    assert r.bedrock_model_kwargs()["additional_request_fields"] == {
        "thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}


@pytest.mark.parametrize("effort,budget", [("low", 1024), ("medium", 4096), ("high", 16384)])
def test_older_claude_gets_a_thinking_budget_below_max_tokens(effort, budget):
    r = resolve({"aq_overrides": {"model_id": SONNET_45, "reasoning_effort": effort, "max_tokens": 20000}},
                env=ON, **V3)
    assert r.bedrock_model_kwargs()["additional_request_fields"] == {
        "thinking": {"type": "enabled", "budget_tokens": budget}}
    with pytest.raises(OverrideError, match=f"max_tokens of at least {budget + 1}"):
        resolve({"aq_overrides": {"model_id": SONNET_45, "reasoning_effort": effort, "max_tokens": budget}},
                env=ON, **V3)


@pytest.mark.parametrize("model", [SONNET_46, SONNET_45])
@pytest.mark.parametrize("settings,named", [({"temperature": 0.2}, "temperature"), ({"top_p": 0.9}, "top_p")])
def test_claude_thinking_is_never_sent_with_temperature_or_top_p(model, settings, named):
    with pytest.raises(OverrideError, match=f"Bedrock rejects {named} while thinking is on"):
        resolve({"aq_overrides": {"model_id": model, "reasoning_effort": "low", "max_tokens": 20000}},
                env=ON, **settings, **V3)


def test_a_model_without_reasoning_refuses_reasoning_effort():
    with pytest.raises(OverrideError, match="eu.amazon.nova-lite-v1:0 does not support reasoning_effort"):
        resolve({"aq_overrides": {"reasoning_effort": "low"}}, env=ON, **V3)


def test_reasoning_is_checked_against_the_overridden_model():
    with pytest.raises(OverrideError, match="does not support"):
        reasoning_request_fields("eu.amazon.nova-pro-v1:0", "low", max_tokens=None)
    assert reasoning_request_fields("global.amazon.nova-2-lite-v1:0", "low", max_tokens=None)


def test_new_keys_are_ignored_without_the_flag():
    r = resolve({"aq_overrides": {"max_tokens": 9, "reasoning_effort": "high"}}, env=OFF, max_tokens=1024, **V3)
    assert r.overrides_ignored is True and r.max_tokens == 1024 and r.reasoning_effort is None
    assert "additional_request_fields" not in r.bedrock_model_kwargs()


def test_a_request_from_an_older_workbench_still_works():
    r = resolve({"aq_overrides": {"system_prompt": "new"}}, env=ON, max_tokens=1024, temperature=0.2, **V3)
    assert r.aq()["system_prompt_sha256"] == _sha("new") and r.aq()["max_tokens"] == 1024
    assert r.bedrock_model_kwargs() == {"model_id": "eu.amazon.nova-lite-v1:0", "max_tokens": 1024,
                                        "temperature": 0.2}


def test_respond_reports_claimed_actions_only_when_given():
    r = resolve({"prompt": "x"}, env={}, system_prompt="p", model_id="m", allowed_models=[])
    assert "claimed_actions" not in respond("a", r)["aq"]
    aq = respond("a", r, claimed_actions=("send_email",), unavailable_tools=[])["aq"]
    assert aq["claimed_actions"] == ["send_email"] and aq["unavailable_tools"] == []
    assert respond("a", r, claimed_actions=[])["aq"]["claimed_actions"] == []
