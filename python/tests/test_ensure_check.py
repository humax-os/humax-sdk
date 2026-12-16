from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest

from humax_sdk import Client, HumaxError
from humax_sdk.config import Config


def _client(handler) -> Client:
    return Client(Config(None, "k", "https://aq.test", "https://aq.test"),
                  transport=httpx.MockTransport(handler), sleep=lambda _: None)


def test_creates_reported_check_when_missing():
    calls: list[tuple[str, str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        calls.append((req.method, req.url.path, body))
        if req.method == "GET" and req.url.path == "/v1/scorers":
            return httpx.Response(200, json=[])
        if req.method == "POST" and req.url.path == "/v1/scorers":
            return httpx.Response(201, json={"id": "sc-new", **body})
        raise AssertionError(f"unexpected {req.method} {req.url.path}")

    c = _client(handler)
    created = c.ensure_check("  Intensity band  ", decides_by="rule", threshold=0.75,
                             description="  Load sits in the 1RM band.  ")
    assert created["id"] == "sc-new"
    assert created["kind"] == "reported"
    assert created["decides_by"] == "rule"
    assert calls == [
        ("GET", "/v1/scorers", None),
        ("POST", "/v1/scorers", {
            "name": "Intensity band",
            "kind": "reported",
            "config": {"description": "Load sits in the 1RM band."},
            "threshold": 0.75,
            "decides_by": "rule",
        }),
    ]


def test_creates_reported_check_with_minimal_arguments():
    calls: list[tuple[str, str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        calls.append((req.method, req.url.path, body))
        if req.method == "GET":
            return httpx.Response(200, json=[])
        return httpx.Response(201, json={"id": "sc-1", **body, "threshold": None})

    c = _client(handler)
    created = c.ensure_check("HZ quality", decides_by="model")
    assert created["id"] == "sc-1"
    assert calls == [
        ("GET", "/v1/scorers", None),
        ("POST", "/v1/scorers", {
            "name": "HZ quality",
            "kind": "reported",
            "config": {},
            "decides_by": "model",
        }),
    ]


def test_refuses_existing_check_with_another_kind():
    calls: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        return httpx.Response(200, json=[{
            "id": "sc-judge",
            "name": "HZ quality",
            "kind": "checklist_judge",
            "config": {"checks": ["Accurate"]},
            "threshold": 0.8,
            "decides_by": None,
        }])

    c = _client(handler)
    with pytest.raises(HumaxError) as err:
        c.ensure_check("HZ quality", decides_by="model")
    assert err.value.code == "wrong_check_kind"
    assert "checklist_judge" in str(err.value)
    assert err.value.fix
    assert calls == [("GET", "/v1/scorers")]


def test_sets_decides_by_on_existing_reported_check_without_one_and_keeps_other_settings():
    calls: list[tuple[str, str, Any]] = []
    existing = {
        "id": "sc-existing",
        "name": "HZ quality",
        "kind": "reported",
        "config": {"description": "Owner edited this in the app.", "note": "keep"},
        "threshold": 0.85,
        "agreement_targets": {"min_rows": 20, "failures_caught": 0.8, "passes_passed": 0.8},
        "decides_by": None,
    }

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        calls.append((req.method, req.url.path, body))
        if req.method == "GET":
            return httpx.Response(200, json=[existing])
        if req.method == "PUT" and req.url.path == "/v1/scorers/sc-existing":
            return httpx.Response(200, json={**existing, **body})
        raise AssertionError(f"unexpected {req.method} {req.url.path}")

    c = _client(handler)
    updated = c.ensure_check("HZ quality", decides_by="model", threshold=0.5, description="Do not overwrite")
    assert updated["decides_by"] == "model"
    assert updated["threshold"] == 0.85
    assert updated["config"] == {"description": "Owner edited this in the app.", "note": "keep"}
    assert calls == [
        ("GET", "/v1/scorers", None),
        ("PUT", "/v1/scorers/sc-existing", {
            "name": "HZ quality",
            "kind": "reported",
            "config": {"description": "Owner edited this in the app.", "note": "keep"},
            "threshold": 0.85,
            "decides_by": "model",
        }),
    ]


def test_leaves_existing_decides_by_alone_even_when_caller_passes_other_value():
    calls: list[tuple[str, str]] = []
    existing = {
        "id": "sc-chosen",
        "name": "HZ quality",
        "kind": "reported",
        "config": {"description": "Set in app"},
        "threshold": 0.8,
        "decides_by": "model",
    }

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        return httpx.Response(200, json=[existing])

    c = _client(handler)
    result = c.ensure_check("HZ quality", decides_by="rule", threshold=0.5, description="New")
    assert result == existing
    assert calls == [("GET", "/v1/scorers")]


def test_case_insensitive_match_preserves_saved_name_and_refuses_ambiguous():
    calls: list[tuple[str, str, Any]] = []
    existing = {
        "id": "sc-case",
        "name": "Intensity Band",
        "kind": "reported",
        "config": {},
        "threshold": None,
        "decides_by": None,
    }

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        calls.append((req.method, req.url.path, body))
        if req.method == "GET":
            return httpx.Response(200, json=[existing])
        return httpx.Response(200, json={**existing, **body})

    c = _client(handler)
    updated = c.ensure_check("intensity band", decides_by="rule")
    assert updated["name"] == "Intensity Band"
    assert calls[1][2]["name"] == "Intensity Band"

    def ambiguous_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[
            {"id": "sc-1", "name": "Check A", "kind": "reported", "config": {}, "threshold": None, "decides_by": None},
            {"id": "sc-2", "name": "check a", "kind": "reported", "config": {}, "threshold": None, "decides_by": None},
        ])

    with pytest.raises(HumaxError) as err:
        _client(ambiguous_handler).ensure_check("CHECK A", decides_by="rule")
    assert "More than one" in str(err.value)


def test_concurrent_create_409_re_reads_and_reconciles():
    state = {"gets": 0}
    created_concurrently = {
        "id": "sc-race",
        "name": "Race check",
        "kind": "reported",
        "config": {"description": "From peer"},
        "threshold": 0.9,
        "decides_by": None,
    }

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            state["gets"] += 1
            return httpx.Response(200, json=[] if state["gets"] == 1 else [created_concurrently])
        if req.method == "POST":
            return httpx.Response(409, json={"detail": {"code": "name_taken", "message": "Name taken."}})
        if req.method == "PUT":
            body = json.loads(req.content)
            return httpx.Response(200, json={**created_concurrently, **body})
        raise AssertionError(req.method)

    c = _client(handler)
    res = c.ensure_check("Race check", decides_by="rule")
    assert res["id"] == "sc-race" and res["decides_by"] == "rule"


@pytest.mark.parametrize("kwargs", [
    {"name": "", "decides_by": "rule"},
    {"name": "   ", "decides_by": "rule"},
    {"name": "ok", "decides_by": "llm"},
    {"name": "ok", "decides_by": None},
    {"name": "ok", "decides_by": "rule", "threshold": -0.1},
    {"name": "ok", "decides_by": "rule", "threshold": 1.1},
    {"name": "ok", "decides_by": "rule", "threshold": math.nan},
    {"name": "ok", "decides_by": "rule", "threshold": True},
    {"name": "ok", "decides_by": "rule", "description": "x" * 2001},
    {"name": "ok", "decides_by": "rule", "description": 123},
])
def test_invalid_arguments_fail_before_calling_server(kwargs):
    def handler(req: httpx.Request) -> httpx.Response:
        raise AssertionError("server should not be called for invalid arguments")

    c = _client(handler)
    with pytest.raises(HumaxError) as err:
        c.ensure_check(**kwargs)
    assert err.value.fix


# ── With an API key under checks:report ───────────────────────────────────

def _refuse(code: str, message: str = "Refused.") -> httpx.Response:
    return httpx.Response(403, json={"detail": {"code": code, "message": message, "fix": "Set it on the page."}})


class _KeyServer:
    """Humax OS as an API key with checks:report sees it.

    Rule is refused on create, and on the key's own check that does not say yet. Any other change to a check the
    key did not create is refused as a change it may not make.
    """

    def __init__(self, saved: list[dict[str, Any]], *, own: frozenset = frozenset(), after_put=None,
                 race=None) -> None:
        self.saved, self.calls, self.own, self.after_put, self.race = saved, [], own, after_put, race

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        self.calls.append((req.method, req.url.path, body))
        if req.method == "GET":
            return httpx.Response(200, json=self.saved)
        if req.method == "POST":
            if body.get("decides_by") == "rule":
                return _refuse("sdk_rule_needs_member", "Only a person can say that plain code decides a check.")
            if self.race is not None:
                self.saved = [self.race]
                return httpx.Response(409, json={"detail": {"code": "name_taken", "message": "Taken.", "fix": "x"}})
            return httpx.Response(201, json={"id": "sc-new", "threshold": None, **body})
        check_id = req.url.path.rsplit("/", 1)[1]
        if self.after_put:
            self.saved = self.after_put
            return _refuse("sdk_check_change_refused", "An API key can only change a check it created.")
        if check_id not in self.own:
            return _refuse("sdk_check_change_refused", "An API key can only change a check it created.")
        if body.get("decides_by") == "rule":
            return _refuse("sdk_rule_needs_member", "Only a person can say that plain code decides a check.")
        return httpx.Response(200, json={**next(s for s in self.saved if s["id"] == check_id), **body})


def _reported(**over: Any) -> dict[str, Any]:
    return {"id": "sc-1", "name": "HZ grounding", "kind": "reported", "config": {}, "threshold": 1.0,
            "decides_by": None, **over}


def test_with_a_key_a_rule_check_is_created_without_it_and_a_warning_says_where_to_set_it():
    server = _KeyServer([])
    with pytest.warns(UserWarning, match="Set Rule on the check's page") as caught:
        made = _client(server).ensure_check("HZ grounding", decides_by="rule", threshold=1.0)
    assert [(m, b and b.get("decides_by")) for m, _, b in server.calls] == [
        ("GET", None), ("POST", "rule"), ("POST", None)]
    assert made["id"] == "sc-new" and made["decides_by"] is None and made["threshold"] == 1.0
    # One warning, pointing at the caller's line.
    assert len(caught) == 1 and caught[0].filename == __file__


def test_with_a_key_rule_on_its_own_check_is_left_as_it_is_with_a_warning():
    server = _KeyServer([_reported()], own=frozenset({"sc-1"}))
    with pytest.warns(UserWarning, match="Set Rule on the check's page") as caught:
        got = _client(server).ensure_check("HZ grounding", decides_by="rule")
    assert got == _reported() and [m for m, _, _ in server.calls] == ["GET", "PUT"]
    assert caught[0].filename == __file__


@pytest.mark.parametrize("decides_by", ["rule", "model"])
def test_with_a_key_a_check_it_did_not_create_stops_with_the_reason(decides_by):
    server = _KeyServer([_reported()])
    with pytest.raises(HumaxError) as err:
        _client(server).ensure_check("HZ grounding", decides_by=decides_by)
    assert err.value.code == "sdk_check_change_refused" and "created" in err.value.message


def test_with_a_key_its_own_check_is_set_as_asked(recwarn):
    server = _KeyServer([_reported()], own=frozenset({"sc-1"}))
    got = _client(server).ensure_check("HZ grounding", decides_by="model")
    assert got["decides_by"] == "model" and not recwarn.list


def test_a_refusal_because_someone_set_it_meanwhile_returns_it_as_it_is_now(recwarn):
    server = _KeyServer([_reported()], after_put=[_reported(decides_by="model")])
    got = _client(server).ensure_check("HZ grounding", decides_by="model")
    assert got["decides_by"] == "model" and not recwarn.list


def test_with_a_key_a_rule_check_another_run_created_at_the_same_moment_warns_once():
    server = _KeyServer([], race=_reported())
    with pytest.warns(UserWarning) as caught:
        got = _client(server).ensure_check("HZ grounding", decides_by="rule")
    assert got["id"] == "sc-1" and len(caught) == 1
    assert [m for m, _, _ in server.calls] == ["GET", "POST", "POST", "GET"]


def test_with_a_key_a_model_check_is_created_as_asked_without_a_warning(recwarn):
    server = _KeyServer([])
    made = _client(server).ensure_check("HZ quality", decides_by="model")
    assert made["decides_by"] == "model" and not recwarn.list


def test_a_retry_that_fails_says_why_it_was_sent_without_decides_by(recwarn):
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else None
        if req.method == "GET":
            return httpx.Response(200, json=[])
        if body.get("decides_by") == "rule":
            return _refuse("sdk_rule_needs_member", "Only a person can say that plain code decides a check.")
        return httpx.Response(422, json={"detail": "bad threshold"})

    with pytest.raises(HumaxError) as err:
        _client(handler).ensure_check("HZ grounding", decides_by="rule")
    assert "an API key cannot say rule" in err.value.message and not recwarn.list


def test_other_refusals_still_stop():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json=[])
        return _refuse("missing_scope")

    with pytest.raises(HumaxError) as err:
        _client(handler).ensure_check("HZ quality", decides_by="model")
    assert err.value.code == "missing_scope"


# ── fill_decides_by=False leaves an existing check alone ──────────────────

@pytest.mark.parametrize("race", [False, True])
def test_without_filling_an_existing_check_is_returned_unchanged(race, recwarn):
    # race: the check is created by someone else between the lookup and the create.
    server = _KeyServer([] if race else [_reported()], own=frozenset({"sc-1"}), race=_reported() if race else None)
    got = _client(server).ensure_check("HZ grounding", decides_by="model", fill_decides_by=False)
    assert got == _reported() and "PUT" not in [m for m, _, _ in server.calls] and not recwarn.list


def test_without_filling_a_missing_check_is_still_created_with_what_decides_it():
    server = _KeyServer([])
    made = _client(server).ensure_check("HZ quality", decides_by="model", fill_decides_by=False)
    assert made["decides_by"] == "model"


def test_without_filling_another_kind_is_still_refused():
    server = _KeyServer([_reported(kind="checklist_judge")])
    with pytest.raises(HumaxError) as err:
        _client(server).ensure_check("HZ grounding", decides_by="model", fill_decides_by=False)
    assert err.value.code == "wrong_check_kind"


def test_without_filling_a_rule_check_someone_created_meanwhile_is_returned_without_a_warning(recwarn):
    # With a key: rule is refused, the retry finds a check a person just created and left unsaid on purpose.
    server = _KeyServer([], race=_reported())
    got = _client(server).ensure_check("HZ grounding", decides_by="rule", fill_decides_by=False)
    assert got == _reported() and not recwarn.list
    assert [m for m, _, _ in server.calls] == ["GET", "POST", "POST", "GET"]


@pytest.mark.parametrize("fill", [True, False])
def test_a_check_of_another_kind_created_meanwhile_on_the_rule_path_is_refused(fill):
    server = _KeyServer([], race=_reported(kind="checklist_judge"))
    with pytest.raises(HumaxError) as err:
        _client(server).ensure_check("HZ grounding", decides_by="rule", fill_decides_by=fill)
    assert err.value.code == "wrong_check_kind"


def test_without_filling_an_existing_unsaid_check_gets_no_rule_warning_or_write(recwarn):
    server = _KeyServer([_reported()], own=frozenset({"sc-1"}))
    got = _client(server).ensure_check("HZ grounding", decides_by="rule", fill_decides_by=False)
    assert got == _reported() and [m for m, _, _ in server.calls] == ["GET"] and not recwarn.list


@pytest.mark.parametrize("value", ["false", 0, None])
def test_fill_decides_by_must_be_a_bool(value):
    server = _KeyServer([_reported()])
    with pytest.raises(HumaxError):
        _client(server).ensure_check("HZ grounding", decides_by="model", fill_decides_by=value)  # type: ignore[arg-type]
    assert server.calls == []
