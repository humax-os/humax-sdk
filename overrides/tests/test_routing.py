"""Cheap-first routing (contract version 7): the key and its echo. No Strands needed.

The Strands reference helper is tested in test_routing_strands.py.
"""
import pytest

from humax_overrides import ENV_FLAG, CallReceipts, OverrideError, RoutedAnswer, Routing, describe, resolve, respond

ON = {ENV_FLAG: "true"}
LITE, PRO, MICRO = "eu.amazon.nova-lite-v1:0", "eu.amazon.nova-pro-v1:0", "eu.amazon.nova-micro-v1:0"
ALLOWED = [LITE, PRO, MICRO]
BASE = {"system_prompt": "p", "model_id": LITE, "allowed_models": ALLOWED, "max_tokens": 512,
        "accept_checks": ["confidence", "cites_station"]}
SETTING = {"cheap_model_id": MICRO, "strong_model_id": PRO, "accept": {"kind": "confidence", "threshold": 0.7}}


def test_routing_key_sets_both_models_and_the_accept_check():
    r = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
    assert r.routing == Routing(MICRO, PRO, "confidence", 0.7) and r.overrides_applied and r.routing_applied
    assert r.aq()["routing"] == {**SETTING, "overrides_applied": True}
    assert r.routed_settings(MICRO).bedrock_model_kwargs() == {"model_id": MICRO, "max_tokens": 512}
    assert '"cheap_model_id":"' + MICRO in r.span_attributes()["humax.override.routing"]


def test_the_agents_own_routing_is_reported_and_can_be_changed_in_part():
    own = Routing(MICRO, LITE, "confidence", 0.5)
    plain = resolve({"prompt": "q"}, env=ON, **BASE, routing=own)
    assert plain.routing == own and plain.aq()["routing"]["overrides_applied"] is False
    r = resolve({"aq_overrides": {"routing": {"strong_model_id": PRO}}}, env=ON, **BASE, routing=own)
    assert r.routing == Routing(MICRO, PRO, "confidence", 0.5)


@pytest.mark.parametrize("routing,message", [
    ({**SETTING, "cheap_model_id": "us.anthropic.claude-opus"}, "not allowed"),
    ({**SETTING, "strong_model_id": MICRO}, "two different models"),
    ({**SETTING, "accept": {"kind": "vibes", "threshold": 0.7}}, "Unknown accept check vibes"),
    ({**SETTING, "accept": {"kind": "confidence", "threshold": 1.5}}, "from 0 to 1"),
    ({**SETTING, "accept": {"kind": "confidence", "threshold": True}}, "from 0 to 1"),
    ({**SETTING, "accept": {"kind": "confidence"}}, "kind and threshold"),
    ({**SETTING, "temperature": 0}, "Unknown key temperature"),
    ({"cheap_model_id": MICRO}, "needs accept, strong_model_id"),
    ([], "must be an object"),
])
def test_bad_routing_is_refused(routing, message):
    with pytest.raises(OverrideError, match=message):
        resolve({"aq_overrides": {"routing": routing}}, env=ON, **BASE)


def test_routing_cannot_be_mixed_with_a_model_change_and_needs_accept_checks():
    with pytest.raises(OverrideError, match="sets the models itself"):
        resolve({"aq_overrides": {"routing": SETTING, "model_id": PRO}}, env=ON, **BASE)
    with pytest.raises(OverrideError, match="no cheap-first routing"):
        resolve({"aq_overrides": {"routing": SETTING}}, env=ON, system_prompt="p", model_id=LITE,
                allowed_models=ALLOWED)
    with pytest.raises(ValueError, match="accept_checks"):
        resolve({}, env=ON, system_prompt="p", model_id=LITE, allowed_models=ALLOWED,
                routing=Routing(MICRO, PRO, "confidence", 0.5))


def test_production_ignores_routing_and_says_so():
    r = resolve({"aq_overrides": {"routing": SETTING}}, env={}, **BASE)
    assert r.overrides_ignored and r.routing is None and not r.overrides_applied


def test_describe_lists_the_accept_checks_only_for_an_agent_that_routes():
    plain = describe({"aq_describe": True}, env=ON, system_prompt="p", model_id=LITE, allowed_models=ALLOWED)
    assert "routing" not in plain["aq"]["describe"]["supported_keys"] and "routing" not in plain["aq"]["describe"]
    d = describe({"aq_describe": True}, env=ON, system_prompt="p", model_id=LITE, allowed_models=[LITE],
                 accept_checks=["confidence"], routing=Routing(MICRO, PRO, "confidence", 0.5))["aq"]["describe"]
    assert "routing" in d["supported_keys"] and d["routing"]["accept_checks"] == ["confidence"]
    assert d["routing"]["default"]["strong_model_id"] == PRO and {MICRO, PRO} <= set(d["allowed_models"])


def test_respond_reports_how_the_answer_was_routed():
    r = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, **BASE)
    out = respond("a", r, calls=CallReceipts(), routed=RoutedAnswer(True, 0.2, PRO))
    assert out["aq"]["routing"] == {**SETTING, "overrides_applied": True, "escalated": True, "accept_score": 0.2,
                                    "answered_by": PRO}


def test_routed_settings_redetects_provider_when_auto_and_preserves_pinned_provider():
    from humax_overrides.langgraph import init_chat_model_kwargs

    openai_default = "openai:gpt-4.1-mini"
    openai_cheap = "openai:gpt-4.1-nano"
    bedrock_strong = "bedrock_converse:eu.amazon.nova-pro-v1:0"
    bare_bedrock = "eu.amazon.nova-lite-v1:0"
    other_model = "anthropic:claude-sonnet-4-6"
    allowed = [openai_default, openai_cheap, bedrock_strong, bare_bedrock, other_model]
    cross_setting = {
        "cheap_model_id": openai_cheap,
        "strong_model_id": bedrock_strong,
        "accept": {"kind": "confidence", "threshold": 0.7},
    }

    # provider="auto" preserves auto-detection across resolve(), replace(), overrides_ignored, and routed_settings().
    auto_plain = resolve({}, env=ON, system_prompt="p", model_id=openai_default, allowed_models=allowed,
                         provider="auto", accept_checks=["confidence"],
                         routing=Routing(openai_cheap, bedrock_strong, "confidence", 0.7))
    auto_overridden = resolve({"aq_overrides": {"routing": cross_setting}}, env=ON, system_prompt="p",
                              model_id=openai_default, allowed_models=allowed, provider="auto",
                              accept_checks=["confidence"])
    auto_ignored = resolve({"aq_overrides": {"routing": cross_setting}}, env={}, system_prompt="p",
                           model_id=openai_default, allowed_models=allowed, provider="auto",
                           accept_checks=["confidence"],
                           routing=Routing(openai_cheap, bedrock_strong, "confidence", 0.7))

    for resolved in (auto_plain, auto_overridden, auto_ignored):
        assert resolved.provider == "openai"
        assert resolved.routed_settings(openai_cheap).provider == "openai"
        assert resolved.routed_settings(bedrock_strong).provider == "bedrock"
        assert resolved.routed_settings(bare_bedrock).provider == "bedrock"
        assert init_chat_model_kwargs(resolved.routed_settings(bare_bedrock))["model_provider"] == "bedrock_converse"
        assert resolved.routed_settings(other_model).provider == "other"
        # Chaining routed_settings still re-detects provider when originally resolved with provider="auto".
        assert resolved.routed_settings(bedrock_strong).routed_settings(openai_cheap).provider == "openai"
        assert "_auto_provider" not in repr(resolved)

    # Pinned provider="openai" or provider="bedrock" stays pinned on routed_settings().
    pinned_openai = resolve({"aq_overrides": {"routing": {
        "cheap_model_id": "my-cheap-deployment", "strong_model_id": "my-strong-deployment",
        "accept": {"kind": "confidence", "threshold": 0.7},
    }}}, env=ON, system_prompt="p", model_id="my-default-deployment",
        allowed_models=["my-default-deployment", "my-cheap-deployment", "my-strong-deployment"],
        provider="openai", accept_checks=["confidence"])
    assert pinned_openai.provider == "openai"
    assert pinned_openai.routed_settings("my-strong-deployment").provider == "openai"
    assert pinned_openai.routed_settings("my-cheap-deployment").provider == "openai"

    pinned_bedrock = resolve({"aq_overrides": {"routing": SETTING}}, env=ON, provider="bedrock", **BASE)
    assert pinned_bedrock.provider == "bedrock"
    assert pinned_bedrock.routed_settings("gpt-4.1-mini").provider == "bedrock"

