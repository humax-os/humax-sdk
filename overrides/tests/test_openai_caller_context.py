"""Trusted host context through the OpenAI adapter, without an SDK or provider."""
import json
from types import SimpleNamespace

import pytest

from humax_overrides import OverrideError, respond
from humax_overrides.openai_agents import describe_agent, resolve_for_agent

ON = {"AQ_NON_PRODUCTION": "true"}
CALLER = "private-approved-caller"
SELECTOR = {"version": 1, "identity_ref": "test-entity-a"}
ALLOWED = {CALLER: {"test-entity-a": "private-principal-a", "test-entity-b": "private-principal-b"}}
NORMAL = {"private_permissions": ("ordinary",)}


def agent(effort=None):
    return SimpleNamespace(instructions="default prompt", model="gpt-5-mini",
        model_settings=SimpleNamespace(max_tokens=800, temperature=None, top_p=None,
                                       reasoning=SimpleNamespace(effort=effort) if effort else None))


def request(identity_ref="test-entity-a"):
    return {"prompt": "same fictional question", "aq_overrides": {
        "caller_context": {**SELECTOR, "identity_ref": identity_ref}}}


def configured(payload, seed=None, **changes):
    options = {"env": ON, "authenticated_caller": CALLER, "normal_context": NORMAL,
               "allowed_contexts": ALLOWED, "context_resolver": lambda principal: {"private_policy": principal}}
    return resolve_for_agent(payload, seed or agent(), allowed_models=[], **(options | changes))


def forbidden(_):
    pytest.fail("The host context resolver must not run")


def test_two_approved_identities_reach_the_hosts_normal_authorization_path():
    policies = {
        "private-principal-a": {"legal_employer": "private-employer-a", "country": "AA",
            "agency": "private-agency-a", "groups": ("private-group-a",), "entities": ("entity-a",)},
        "private-principal-b": {"legal_employer": "private-employer-b", "country": "BB",
            "agency": "private-agency-b", "groups": ("private-group-b",), "entities": ("entity-b",)},
    }
    calls = []

    def normal_resolver(principal):
        calls.append(principal)
        return policies[principal]

    def read_record(context, entity):
        if entity not in context["entities"]:
            raise PermissionError("Entity policy denied the record")
        return f"record for {entity}"

    a = configured(request(), context_resolver=normal_resolver)
    b = configured(request("test-entity-b"), context_resolver=normal_resolver)
    assert a.effective_context is policies["private-principal-a"]
    assert b.effective_context is policies["private-principal-b"]
    assert read_record(a.effective_context, "entity-a") == "record for entity-a"
    assert read_record(b.effective_context, "entity-b") == "record for entity-b"
    with pytest.raises(PermissionError):
        read_record(a.effective_context, "entity-b")
    with pytest.raises(PermissionError):
        read_record(b.effective_context, "entity-a")
    assert calls == ["private-principal-a", "private-principal-b"]
    assert a.aq()["caller_context"] == {**SELECTOR, "status": "resolved"}
    assert a.overrides_applied is False


@pytest.mark.parametrize("changes", [
    {"authenticated_caller": None}, {"authenticated_caller": ""},
    {"authenticated_caller": "unapproved-caller"}, {"allowed_contexts": {}},
    {"context_resolver": None},
])
def test_flag_alone_cannot_authorize_a_context_through_the_adapter(changes):
    with pytest.raises(OverrideError, match="not authorized"):
        configured(request(), **({"context_resolver": forbidden} | changes))


def test_unapproved_reference_is_rejected_before_host_resolution():
    with pytest.raises(OverrideError, match="not authorized"):
        configured(request("unapproved-reference"), context_resolver=forbidden)


def test_payload_claims_cannot_supply_the_trusted_host_configuration():
    payload = request()
    payload.update(authenticated_caller=CALLER, normal_context={"permissions": ["admin"]},
                   allowed_contexts=ALLOWED)
    with pytest.raises(OverrideError, match="not authorized"):
        resolve_for_agent(payload, agent(), allowed_models=[], env=ON)
    with pytest.raises(OverrideError, match="not authorized"):
        configured(payload, authenticated_caller="unapproved-caller", context_resolver=forbidden)
    payload["aq_overrides"]["caller_context"]["groups"] = ["admin"]
    with pytest.raises(OverrideError, match="caller_context needs"):
        configured(payload, context_resolver=forbidden)


def test_disabled_override_preserves_ordinary_context_without_resolution_or_identity_echo():
    resolved = configured(request(), env={}, context_resolver=forbidden)
    assert resolved.effective_context is NORMAL
    assert resolved.overrides_ignored and not resolved.overrides_applied
    assert resolved.aq()["caller_context"] == {"status": "ignored", "reason": "non_production_disabled"}
    public = json.dumps(respond("answer", resolved)) + json.dumps(resolved.span_attributes()) + repr(resolved)
    assert "private" not in public and "test-entity" not in public


def test_describe_advertises_only_configured_capability_without_private_mapping():
    plain = describe_agent({"aq_describe": True}, agent(), allowed_models=[], env=ON)
    configured = describe_agent({"aq_describe": True}, agent(), allowed_models=[], env=ON,
                               allowed_contexts=ALLOWED, context_resolver=forbidden)
    assert "caller_context" not in plain["aq"]["describe"]["supported_keys"]
    assert "caller_context" in configured["aq"]["describe"]["supported_keys"]
    assert configured["aq"]["describe"]["contract_version"] == 8
    public = json.dumps(configured)
    assert "private" not in public and "test-entity" not in public
    disabled = describe_agent({"aq_describe": True}, agent(), allowed_models=[], env={},
                              allowed_contexts=ALLOWED, context_resolver=forbidden)
    assert disabled["aq"]["describe"] is None
    assert "supported_keys" not in json.dumps(disabled) and "private" not in json.dumps(disabled)


def test_describe_without_a_request_still_returns_none_without_reading_the_agent():
    assert describe_agent({"prompt": "question"}, object(), allowed_models=[], env=ON,
                          allowed_contexts=ALLOWED, context_resolver=forbidden) is None


def test_existing_defaults_and_inherited_reasoning_remain_compatible():
    seed = agent("high")
    resolved = resolve_for_agent({"prompt": "question"}, seed, allowed_models=[], env=ON)
    assert resolved.effective_context is None and resolved.caller_context_status is None
    assert resolved.system_prompt == seed.instructions and resolved.model_id == seed.model
    assert resolved.max_tokens == 800 and resolved.reasoning_effort == "high"
    assert not resolved.overrides_applied and not resolved.overrides_ignored
    assert seed.model_settings.reasoning.effort == "high"


def test_inherited_reasoning_preserves_context_and_keeps_private_policy_out_of_model_fields():
    seed = agent("high")
    policy = {"private_permissions": ["private-group"]}
    resolved = configured(request(), seed, context_resolver=lambda _: policy)
    assert resolved.effective_context is policy and resolved.reasoning_effort == "high"
    assert resolved.system_prompt == seed.instructions and resolved.model_id == seed.model
    assert resolved.max_tokens == seed.model_settings.max_tokens == 800
    public = json.dumps(respond("answer", resolved)) + json.dumps(resolved.span_attributes()) + repr(resolved)
    assert "private" not in public
    assert resolved.aq()["caller_context"] == {**SELECTOR, "status": "resolved"}
    assert resolved.span_attributes()["aq.caller_context.identity_ref"] == SELECTOR["identity_ref"]


def test_async_host_resolver_cannot_receive_a_resolution_receipt():
    async def pending(_):
        return NORMAL

    with pytest.raises(OverrideError, match="synchronously"):
        configured(request(), context_resolver=pending)


def test_host_resolver_denial_stays_sanitized_through_the_adapter():
    def denied(_):
        raise PermissionError("private caller and permissions")

    with pytest.raises(OverrideError) as exc:
        configured(request(), context_resolver=denied)
    assert "private" not in str(exc.value)


def test_contexts_stay_per_call_and_ordinary_calls_keep_the_original_context_object():
    policies, calls = {}, []

    def normal_resolver(principal):
        calls.append(principal)
        return policies.setdefault(principal, object())

    a = configured(request(), context_resolver=normal_resolver)
    ordinary = configured({"prompt": "question"}, context_resolver=normal_resolver)
    b = configured(request("test-entity-b"), context_resolver=normal_resolver)
    disabled = configured(request(), env={}, context_resolver=normal_resolver)
    assert ordinary.effective_context is disabled.effective_context is NORMAL
    assert a.effective_context is policies["private-principal-a"]
    assert b.effective_context is policies["private-principal-b"]
    assert a.effective_context is not b.effective_context
    assert calls == ["private-principal-a", "private-principal-b"]
