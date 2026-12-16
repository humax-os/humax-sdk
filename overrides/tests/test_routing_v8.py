"""Routing contract version 8: the mode, the step-down setting, its echo and the guard. No Strands needed.

Each test named ``test_case_*`` is one row of the case table in the change that added version 8.
"""
import json

import pytest

from humax_overrides import (
    CONTRACT_VERSION, ENV_FLAG, CallReceipts, OverrideError, RoutedAnswer, Routing, StepdownDecision, describe,
    resolve, respond, stepdown_allowed,
)

ON = {ENV_FLAG: "true"}
LITE, PRO, MICRO = "eu.amazon.nova-lite-v1:0", "eu.amazon.nova-pro-v1:0", "eu.amazon.nova-micro-v1:0"
ALLOWED = [LITE, PRO, MICRO]
CHECKS = ["confidence", "cites_station"]
BASE = {"system_prompt": "p", "model_id": LITE, "allowed_models": ALLOWED, "max_tokens": 512, "accept_checks": CHECKS}
BOTH = {**BASE, "routing_modes": ["cheap_first", "strong_first_stepdown"]}
V7 = {"cheap_model_id": MICRO, "strong_model_id": PRO, "accept": {"kind": "confidence", "threshold": 0.7}}
STEP = {"mode": "strong_first_stepdown", "cheap_model_id": MICRO, "strong_model_id": PRO,
        "stepdown": {"min_turn": 2, "max_prefix_tokens": 32000}, "pin_strong": False}
SHA = "148de9c5a7a44d19e56cd9ae1a554bf67847afb0c58f6e12fa29ac7ddfca9940"


def routed(payload_routing, *, env=ON, **options):
    return resolve({"aq_overrides": {"routing": payload_routing}}, env=env, **{**BASE, **options})


def described(env=ON, **options):
    options = {k: v for k, v in {**BASE, **options}.items() if k != "max_tokens"}
    return describe({"aq_describe": True}, env=env, **options)["aq"]["describe"]


def stepdown(min_turn=2, max_prefix_tokens=100, pin_strong=False):
    return Routing(MICRO, PRO, mode="strong_first_stepdown", min_turn=min_turn, max_prefix_tokens=max_prefix_tokens,
                   pin_strong=pin_strong)


class Span:
    def __init__(self):
        self.attributes = {}

    def set_attribute(self, key, value):
        self.attributes[key] = value


# ── The case table ────────────────────────────────────────────────────────

def test_case_1_a_v7_payload_without_mode_is_unchanged():
    """The Routing, the echo, the span attribute and respond's output are the v7 values, written out by hand."""
    r = routed(V7)
    assert r.routing == Routing(MICRO, PRO, "confidence", 0.7) and r.routing.mode is None
    assert r.aq() == {"model_id": LITE, "system_prompt_sha256": SHA, "overrides_applied": True, "max_tokens": 512,
                      "reasoning_effort": None, "routing": {**V7, "overrides_applied": True}}
    assert json.loads(r.span_attributes()["humax.override.routing"]) == V7
    calls = CallReceipts()
    calls.record("agent", MICRO, tokens_in=50, tokens_out=9, routing_step="cheap", escalated=False)
    calls.record("agent", PRO, tokens_in=60, tokens_out=12, routing_step="strong", escalated=True)
    out = respond("a", r, calls=calls, routed=RoutedAnswer(True, 0.2, PRO))
    assert out["aq"]["routing"] == {**V7, "overrides_applied": True, "escalated": True, "accept_score": 0.2,
                                    "answered_by": PRO}
    assert [c["routing_step"] for c in out["aq"]["calls"]] == ["cheap", "strong"]
    assert described()["routing"]["modes"] == ["cheap_first"]


def test_case_2_cheap_first_named_echoes_its_mode_and_no_stepdown_turn():
    r = routed({**V7, "mode": "cheap_first"})
    assert r.routing == Routing(MICRO, PRO, "confidence", 0.7, mode="cheap_first")
    assert r.aq()["routing"] == {**V7, "routing_mode": "cheap_first", "pin_strong": False, "overrides_applied": True}
    out = respond("a", r, routed=RoutedAnswer(False, 0.9, MICRO, "cheap_first"))
    assert out["aq"]["routing"] == {**V7, "routing_mode": "cheap_first", "pin_strong": False, "stepdown_turn": None,
                                    "overrides_applied": True, "escalated": False, "accept_score": 0.9,
                                    "answered_by": MICRO}


def test_case_3_a_step_down_setting_is_echoed_with_the_answer_and_receipts():
    r = routed(STEP, **BOTH)
    assert r.routing == stepdown(max_prefix_tokens=32000) and r.routing_applied
    setting = {k: v for k, v in STEP.items() if k != "mode"}
    assert r.aq()["routing"] == {**setting, "routing_mode": "strong_first_stepdown", "overrides_applied": True}
    assert "accept" not in r.aq()["routing"]
    spans, calls = [Span() for _ in range(3)], CallReceipts()
    for index, (model, step, extra) in enumerate([(PRO, "strong_prefix", {"stepdown_reason": "min_turn"}),
                                                  (PRO, "strong_prefix", {"stepdown_reason": "min_turn"}),
                                                  (MICRO, "cheap_stepdown", {"stepdown_turn": 2})]):
        calls.record("agent", model, tokens_in=100, tokens_out=10, span=spans[index], routing_step=step,
                     routing_mode="strong_first_stepdown", **extra)
    out = respond("a", r, calls=calls, routed=RoutedAnswer(False, None, MICRO, "strong_first_stepdown",
                                                           stepdown_turn=2))
    assert out["aq"]["routing"] == {**setting, "routing_mode": "strong_first_stepdown", "overrides_applied": True,
                                    "escalated": False, "accept_score": None, "answered_by": MICRO,
                                    "stepdown_turn": 2}
    assert spans[0].attributes["aq.call.routing_step"] == "strong_prefix"
    assert spans[0].attributes["aq.call.stepdown_reason"] == "min_turn"
    assert "aq.call.stepdown_turn" not in spans[0].attributes
    assert {k: spans[2].attributes[k] for k in ("aq.call.routing_mode", "aq.call.stepdown_turn")} == {
        "aq.call.routing_mode": "strong_first_stepdown", "aq.call.stepdown_turn": 2}


def test_case_4_a_pinned_step_down_stays_strong_on_every_call():
    r = routed({**STEP, "pin_strong": True}, **BOTH)
    assert r.routing.pin_strong is True and r.aq()["routing"]["pin_strong"] is True
    steps = [stepdown_allowed(i, 10, r.routing).routing_step for i in range(4)]
    assert steps == ["strong_pinned"] * 4
    out = respond("a", r, routed=RoutedAnswer(False, None, PRO, "strong_first_stepdown", pin_strong=True))
    assert out["aq"]["routing"]["stepdown_turn"] is None and out["aq"]["routing"]["answered_by"] == PRO
    # An answer that leaves pin_strong out keeps the setting's value in the echo.
    out = respond("a", r, routed=RoutedAnswer(False, None, PRO, "strong_first_stepdown"))
    assert out["aq"]["routing"]["pin_strong"] is True


def test_case_5_an_agent_that_did_not_list_step_down_refuses_it():
    with pytest.raises(OverrideError, match="does not run strong_first_stepdown routing. It runs cheap_first"):
        routed(STEP)
    only = {**BASE, "accept_checks": None, "routing_modes": ["strong_first_stepdown"]}
    with pytest.raises(OverrideError, match="does not run cheap_first routing. It runs strong_first_stepdown"):
        routed(V7, **only)


def test_case_6_production_ignores_a_v8_setting_like_a_v7_one():
    for setting in (V7, STEP, {**STEP, "pin_strong": True}, {"mode": "nonsense"}):
        r = routed(setting, env={}, **BOTH)
        assert r.overrides_ignored and r.routing is None and not r.overrides_applied and not r.routing_applied
        assert r.aq()["overrides_ignored"] == f"{ENV_FLAG} is not set on this deployment"
    assert described(env={}, **BOTH) is None


def test_case_6b_the_agents_own_routing_still_runs_without_the_flag():
    """The README warns about this: a default Routing is the agent's own code and runs in production too."""
    own = stepdown()
    r = routed(STEP, env={}, **BOTH, routing=own)
    assert r.overrides_ignored and r.routing == own


def test_case_7_describe_lists_the_modes_the_agent_runs():
    def routing(**options):
        d = describe({"aq_describe": True}, env=ON, system_prompt="p", model_id=LITE, allowed_models=ALLOWED,
                     **options)["aq"]["describe"]
        return d["contract_version"], "routing" in d["supported_keys"], d.get("routing")

    assert routing() == (CONTRACT_VERSION, False, None) and CONTRACT_VERSION == 8
    assert routing(accept_checks=["confidence"]) == (8, True, {"modes": ["cheap_first"],
                                                               "accept_checks": ["confidence"], "default": None})
    assert routing(accept_checks=["confidence"], routing_modes=["strong_first_stepdown", "cheap_first"])[2][
        "modes"] == ["cheap_first", "strong_first_stepdown"]
    both = routing(accept_checks=["confidence"], routing_modes=["cheap_first", "strong_first_stepdown"],
                   routing=stepdown())
    assert both == (8, True, {"modes": ["cheap_first", "strong_first_stepdown"], "accept_checks": ["confidence"],
                              "default": stepdown().aq()})
    assert routing(routing_modes=["strong_first_stepdown"], routing=stepdown()) == (
        8, True, {"modes": ["strong_first_stepdown"], "accept_checks": [], "default": stepdown().aq()})
    assert routing(accept_checks=["confidence"], routing_modes=["strong_first_stepdown"]) == (
        8, True, {"modes": ["strong_first_stepdown"], "accept_checks": ["confidence"], "default": None})


# ── One test per validation rule ──────────────────────────────────────────

@pytest.mark.parametrize("setting,message", [
    ({**V7, "mode": "cheapest"}, "mode must be cheap_first or strong_first_stepdown"),
    ({**STEP, "accept": V7["accept"]}, "accept does not go with mode strong_first_stepdown"),
    ({**V7, "mode": "cheap_first", "stepdown": STEP["stepdown"]}, "stepdown does not go with mode cheap_first"),
    ({**V7, "pin_strong": False}, "pin_strong does not go with mode cheap_first"),
    ({"mode": "cheap_first", "cheap_model_id": MICRO, "strong_model_id": PRO}, "needs accept:"),
    ({k: v for k, v in STEP.items() if k != "stepdown"}, "needs stepdown:"),
    ({**STEP, "stepdown": [2, 32000]}, "stepdown must be an object"),
    ({**STEP, "stepdown": {"min_turn": 2, "max_prefix_tokens": 32000, "strong_to_cheap_price_ratio": 5.0}},
     "Unknown key strong_to_cheap_price_ratio in aq_overrides.routing.stepdown"),
    ({**STEP, "stepdown": {"max_prefix_tokens": 32000}}, "min_turn must be a whole number of 0 or more"),
    ({**STEP, "stepdown": {"min_turn": -1, "max_prefix_tokens": 32000}}, "min_turn must be a whole number"),
    ({**STEP, "stepdown": {"min_turn": True, "max_prefix_tokens": 32000}}, "min_turn must be a whole number"),
    ({**STEP, "stepdown": {"min_turn": 2.0, "max_prefix_tokens": 32000}}, "min_turn must be a whole number"),
    ({**STEP, "stepdown": {"min_turn": 2, "max_prefix_tokens": 0}}, "max_prefix_tokens must be a whole number of 1"),
    ({**STEP, "stepdown": {"min_turn": 2, "max_prefix_tokens": True}}, "max_prefix_tokens must be a whole number"),
    ({**STEP, "pin_strong": "true"}, "pin_strong must be true or false"),
    ({**STEP, "pin_strong": 1}, "pin_strong must be true or false"),
    ({**STEP, "strong_model_id": MICRO}, "two different models"),
    ({**STEP, "cheap_model_id": "us.anthropic.claude-opus"}, "not allowed"),
])
def test_a_bad_v8_setting_is_refused(setting, message):
    with pytest.raises(OverrideError, match=message):
        routed(setting, **BOTH)


def test_a_request_without_mode_is_cheap_first_even_when_the_agents_own_routing_steps_down():
    own = stepdown()
    with pytest.raises(OverrideError, match="needs accept, cheap_model_id: this agent has no cheap_first routing"):
        routed({"strong_model_id": PRO}, **BOTH, routing=own)
    changed = routed({"mode": "strong_first_stepdown", "strong_model_id": LITE}, **BOTH, routing=own)
    assert changed.routing == Routing(MICRO, LITE, mode="strong_first_stepdown", min_turn=2, max_prefix_tokens=100)


@pytest.mark.parametrize("options,message", [
    ({"routing_modes": ["cheap_first", "fastest"]}, "routing_modes must name"),
    ({"routing_modes": [], "accept_checks": None}, "routing_modes must name"),
    ({"routing_modes": ["cheap_first"], "accept_checks": None}, "cheap_first routing needs accept_checks"),
    ({"routing": Routing(MICRO, PRO, mode="strong_first_stepdown", min_turn=1, max_prefix_tokens=1)},
     "own routing is strong_first_stepdown. List it in routing_modes"),
])
def test_a_bad_routing_declaration_is_the_agents_bug(options, message):
    with pytest.raises(ValueError, match=message):
        resolve({}, env=ON, **{**BASE, **options})


@pytest.mark.parametrize("fields", [
    {"mode": "strong_first_stepdown", "min_turn": 1},
    {"mode": "strong_first_stepdown", "min_turn": 1, "max_prefix_tokens": 1, "accept_kind": "confidence"},
    {"mode": "strong_first_stepdown", "min_turn": -1, "max_prefix_tokens": 1},
    {"mode": "cheap_first", "accept_kind": "confidence", "threshold": 0.5, "pin_strong": True},
    {"accept_kind": "confidence"},
    {"mode": "fastest", "accept_kind": "confidence", "threshold": 0.5},
])
def test_a_bad_own_routing_is_refused_when_it_is_built(fields):
    with pytest.raises(ValueError):
        Routing(MICRO, PRO, **fields)


# ── The guard ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("index,tokens,routing,decision,step", [
    (5, 10, stepdown(pin_strong=True), StepdownDecision(False, "pin_strong"), "strong_pinned"),
    (0, None, stepdown(pin_strong=True, min_turn=0), StepdownDecision(False, "pin_strong"), "strong_pinned"),
    (1, 10, stepdown(min_turn=2), StepdownDecision(False, "min_turn"), "strong_prefix"),
    (0, None, stepdown(min_turn=0), StepdownDecision(True, None), "cheap_stepdown"),
    (2, None, stepdown(min_turn=2), StepdownDecision(False, "unknown_tokens"), "strong_prefix"),
    (2, True, stepdown(min_turn=2), StepdownDecision(False, "unknown_tokens"), "strong_prefix"),
    (2, -1, stepdown(min_turn=2), StepdownDecision(False, "unknown_tokens"), "strong_prefix"),
    (2, 101, stepdown(min_turn=2, max_prefix_tokens=100), StepdownDecision(False, "max_prefix_tokens"),
     "strong_prefix"),
    (2, 100, stepdown(min_turn=2, max_prefix_tokens=100), StepdownDecision(True, None), "cheap_stepdown"),
    (7, 0, stepdown(min_turn=2), StepdownDecision(True, None), "cheap_stepdown"),
])
def test_the_guard_decides_and_says_why(index, tokens, routing, decision, step):
    got = stepdown_allowed(index, tokens, routing)
    assert got == decision and got.routing_step == step


def test_the_guard_needs_a_step_down_routing_and_a_call_index():
    with pytest.raises(ValueError, match="needs a strong_first_stepdown routing"):
        stepdown_allowed(2, 10, Routing(MICRO, PRO, "confidence", 0.5))
    for index in (-1, True, 1.0):
        with pytest.raises(ValueError, match="index must be a whole number"):
            stepdown_allowed(index, 10, stepdown())
