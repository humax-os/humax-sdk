"""Fictional identities, offline policy resolution, no authentication or provider calls."""
import json

import pytest

from humax_overrides import OverrideError, describe, resolve, respond

DEFAULTS = {"system_prompt": "prompt", "model_id": "model", "allowed_models": ["model", "candidate"]}
SELECTOR = {"version": 1, "identity_ref": "test-entity-a"}
ON = {"AQ_NON_PRODUCTION": "true"}
NORMAL = {"permissions": ("ordinary",)}
ALLOWED = {"approved-test-caller": {"test-entity-a": "principal-a", "test-entity-b": "principal-b"}}


def request(selector=SELECTOR, **other):
    return {"aq_overrides": {"caller_context": selector, **other}}


def configured(payload, **changes):
    options = {"env": ON, "authenticated_caller": "approved-test-caller", "normal_context": NORMAL,
               "allowed_contexts": ALLOWED, "context_resolver": lambda principal: {"policy": principal}}
    return resolve(payload, **DEFAULTS, **(options | changes))


def test_two_approved_identities_use_normal_policy_resolution_and_stay_per_call():
    calls = []
    policies = {"principal-a": {"policy": "fictional entity A"}, "principal-b": {"policy": "fictional entity B"}}

    def normal_resolver(principal):
        calls.append(principal)
        return policies[principal]

    a = configured(request(), context_resolver=normal_resolver)
    b = configured(request({"version": 1, "identity_ref": "test-entity-b"}), context_resolver=normal_resolver)
    ordinary = configured({"prompt": "same question"}, context_resolver=normal_resolver)
    assert a.effective_context is policies["principal-a"]
    assert b.effective_context is policies["principal-b"]
    assert ordinary.effective_context is NORMAL
    assert calls == ["principal-a", "principal-b"]
    assert NORMAL == {"permissions": ("ordinary",)}
    assert a.aq()["caller_context"] == {**SELECTOR, "status": "resolved"}
    # Resolving an identity is separate from applying model controls or proving retrieval access.
    assert a.overrides_applied is False


@pytest.mark.parametrize("changes", [
    {"authenticated_caller": None}, {"authenticated_caller": "unauthorized"},
    {"allowed_contexts": {}}, {"allowed_contexts": None}, {"context_resolver": None},
])
def test_flag_alone_cannot_authorize_a_test_context(changes):
    with pytest.raises(OverrideError):
        configured(request(), **changes)


def test_payload_cannot_supply_authenticated_caller_or_permissions():
    payload = request()
    payload.update(authenticated_caller="approved-test-caller", normal_context={"admin": True})
    with pytest.raises(OverrideError):
        configured(payload, authenticated_caller="unauthorized")
    with pytest.raises(OverrideError):
        configured(request({**SELECTOR, "groups": ["admin"]}))


@pytest.mark.parametrize("selector", [None, {}, "test-entity-a", {"version": True, "identity_ref": "test-entity-a"},
    {"version": 2, "identity_ref": "test-entity-a"}, {"version": 1, "identity_ref": "unapproved"},
    {"version": 1, "identity_ref": "personal@example.invalid"}, {"version": 1, "identity_ref": "x" * 65}])
def test_invalid_or_unapproved_selector_never_calls_resolver(selector):
    def forbidden(_):
        pytest.fail("Resolver must not run for a denied selector")
    with pytest.raises(OverrideError):
        configured(request(selector), context_resolver=forbidden)


def test_disabled_malformed_selector_keeps_ordinary_context_and_omits_identity():
    def forbidden(_):
        pytest.fail("Disabled override must not resolve a test identity")
    r = configured(request({"groups": ["private-group"], "identity_ref": "private-ref"}),
                   env={}, context_resolver=forbidden)
    assert r.effective_context is NORMAL
    assert r.aq()["caller_context"] == {"status": "ignored", "reason": "non_production_disabled"}
    assert r.span_attributes()["aq.caller_context.status"] == "ignored"
    assert "private" not in json.dumps(r.aq()) + json.dumps(r.span_attributes()) + repr(r)


@pytest.mark.parametrize("failure", [None, PermissionError("private authorization detail")])
def test_resolver_denial_is_sanitized_and_does_not_claim_resolution(failure):
    def denied(_):
        if isinstance(failure, Exception):
            raise failure
        return failure
    with pytest.raises(OverrideError) as exc:
        configured(request(), context_resolver=denied)
    assert "private" not in str(exc.value) and "principal" not in str(exc.value)


def test_private_context_and_authenticated_caller_never_enter_receipts_or_repr():
    private = {"groups": ["private-group"], "identity": "private-identity"}
    r = configured(request(model_id="candidate"), context_resolver=lambda _: private)
    assert r.effective_context is private and r.model_id == "candidate"
    public = json.dumps(respond("answer", r)) + json.dumps(r.span_attributes()) + repr(r)
    assert "private" not in public and "approved-test-caller" not in public and "principal-a" not in public
    assert r.span_attributes()["aq.caller_context.identity_ref"] == SELECTOR["identity_ref"]


def test_describe_advertises_only_configured_context_capability_without_mapping():
    plain = describe({"aq_describe": True}, env=ON, **DEFAULTS)
    configured = describe({"aq_describe": True}, env=ON, allowed_contexts=ALLOWED,
                          context_resolver=lambda _: NORMAL, **DEFAULTS)
    assert "caller_context" not in plain["aq"]["describe"]["supported_keys"]
    assert "caller_context" in configured["aq"]["describe"]["supported_keys"]
    public = json.dumps(configured)
    assert "test-entity-a" not in public and "principal-a" not in public


def test_async_resolver_is_refused_instead_of_receipting_an_unresolved_coroutine():
    async def pending(_):
        return NORMAL
    with pytest.raises(OverrideError, match="synchronously"):
        configured(request(), context_resolver=pending)


def test_invalid_model_control_is_refused_before_resolving_context():
    def forbidden(_):
        pytest.fail("Invalid model configuration must fail before context resolution")
    with pytest.raises(OverrideError):
        configured(request(model_id="unapproved-model"), context_resolver=forbidden)


def test_empty_trusted_caller_or_unmapped_principal_cannot_use_a_context():
    with pytest.raises(OverrideError):
        configured(request(), authenticated_caller="", allowed_contexts={"": {SELECTOR["identity_ref"]: "principal-a"}})
    with pytest.raises(OverrideError):
        configured(request(), allowed_contexts={"approved-test-caller": {SELECTOR["identity_ref"]: None}})


def test_configured_describe_disabled_keeps_capability_and_mapping_private():
    response = describe({"aq_describe": True}, env={}, allowed_contexts=ALLOWED,
                        context_resolver=lambda _: NORMAL, **DEFAULTS)
    assert response["aq"]["describe"] is None and response["aq"]["describe_ignored"]
    assert "supported_keys" not in json.dumps(response)
    assert "test-entity" not in json.dumps(response)
