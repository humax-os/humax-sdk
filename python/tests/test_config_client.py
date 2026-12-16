from __future__ import annotations

import hashlib
import json

import httpx
import pytest

from humax_sdk import HumaxError, Client, build
from humax_sdk.config import Config

from conftest import DS


ENV_NAMES = ("HUMAX_API_KEY", "HUMAX_ENDPOINT", "HUMAX_UI_URL", "HUMAX_PROJECT",
             "AQ_API_KEY", "AQ_ENDPOINT", "AQ_UI_URL", "AQ_PROJECT")


@pytest.fixture
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_settings_come_from_arguments_then_environment(clean_env):
    clean_env.setenv("HUMAX_API_KEY", "aq_live_env")
    clean_env.setenv("HUMAX_ENDPOINT", "https://env.example/")
    clean_env.setenv("HUMAX_UI_URL", "https://ui.example")
    clean_env.setenv("HUMAX_PROJECT", "from-env")
    c = build()
    assert (c.api_key, c.endpoint, c.ui_url, c.project) == ("aq_live_env", "https://env.example", "https://ui.example", "from-env")
    c = build("p", "aq_live_arg", "http://localhost:8138")
    assert (c.api_key, c.endpoint, c.project) == ("aq_live_arg", "http://localhost:8138", "p")


def test_the_earlier_aq_names_still_work(clean_env):
    clean_env.setenv("AQ_API_KEY", "aq_live_old")
    clean_env.setenv("AQ_ENDPOINT", "https://old.example/")
    clean_env.setenv("AQ_UI_URL", "https://old-ui.example")
    clean_env.setenv("AQ_PROJECT", "old-project")
    c = build()
    assert (c.api_key, c.endpoint, c.ui_url, c.project) == ("aq_live_old", "https://old.example", "https://old-ui.example", "old-project")


def test_the_humax_names_win_over_the_aq_names(clean_env):
    for old, new in (("AQ_API_KEY", "HUMAX_API_KEY"), ("AQ_ENDPOINT", "HUMAX_ENDPOINT"), ("AQ_UI_URL", "HUMAX_UI_URL")):
        clean_env.setenv(old, "https://old.example" if old != "AQ_API_KEY" else "aq_live_old")
        clean_env.setenv(new, "https://new.example" if new != "HUMAX_API_KEY" else "aq_live_new")
    c = build("p")
    assert (c.api_key, c.endpoint, c.ui_url) == ("aq_live_new", "https://new.example", "https://new.example")


def test_missing_key_or_address_says_what_to_set(clean_env):
    with pytest.raises(HumaxError) as err:
        build("p", None, "https://x")
    assert "HUMAX_API_KEY" in str(err.value) and "Humax OS" in str(err.value) and "AQ " not in str(err.value)
    with pytest.raises(HumaxError) as err:
        build("p", "aq_live_k", "humax.example.com")
    assert "HUMAX_ENDPOINT" in str(err.value) and err.value.fix


def test_ui_url_defaults_to_the_address(clean_env):
    assert build("p", "k", "https://aq.example").ui_url == "https://aq.example"


def test_dataset_lookup_by_name_id_and_a_helpful_miss(client):
    assert client.dataset("weather")["id"] == DS
    assert client.dataset(DS)["name"] == "weather"
    assert client.dataset("WEATHER")["id"] == DS
    with pytest.raises(HumaxError) as err:
        client.dataset("nope")
    assert "weather" in str(err.value) and err.value.fix


def test_rows_are_read_in_pages(client, aq, monkeypatch):
    import humax_sdk.client as module
    monkeypatch.setattr(module, "PAGE", 2)
    assert len(client.rows(DS, 3)) == 3
    assert aq.rows_pages == [0, 2]


def test_api_errors_keep_message_fix_and_code(client, aq):
    aq.errors[("GET", "/v1/scorers")] = (403, {"code": "missing_scope", "message": "No scorers:read.", "fix": "Make a key with it."})
    with pytest.raises(HumaxError) as err:
        client.scorers()
    e = err.value
    assert (e.status, e.code, e.message, e.fix) == (403, "missing_scope", "No scorers:read.", "Make a key with it.")
    assert str(e) == "No scorers:read. Make a key with it."


def test_a_plain_401_gets_a_fix(client, aq):
    aq.errors[("GET", "/v1/datasets")] = (401, "invalid api key")
    with pytest.raises(HumaxError) as err:
        client.datasets()
    assert err.value.fix and "key" in err.value.fix


def test_rate_limits_wait_and_retry_but_a_server_error_is_not_retried_on_post():
    sleeps, calls = [], []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.method)
        if req.method == "GET" and calls.count("GET") == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, json={"detail": "slow"})
        if req.method == "POST":
            return httpx.Response(503, json={"detail": "down"})
        return httpx.Response(200, json=[])

    c = Client(Config(None, "k", "https://aq.test", "https://aq.test"), transport=httpx.MockTransport(handler),
               sleep=sleeps.append)
    assert c.datasets() == [] and sleeps == [7.0]
    with pytest.raises(HumaxError) as err:
        c.post("/v1/experiments", {})
    assert err.value.status == 503 and calls.count("POST") == 1


def test_an_unreachable_server_is_a_plain_error():
    def handler(req):
        raise httpx.ConnectError("refused")

    c = Client(Config(None, "k", "https://aq.test", "https://aq.test"), transport=httpx.MockTransport(handler), sleep=lambda s: None)
    with pytest.raises(HumaxError) as err:
        c.datasets()
    assert "could not be reached" in str(err.value) and err.value.fix


def test_an_edited_outcome_posts_the_draft_and_the_sent_text_and_reads_the_delta():
    calls = []
    body = {"trace_id": "tr-1", "label": "edited", "decided_by": "Sales desk", "draft": "Price: 100", "sent": "Price: 90"}
    stored = {**body, "id": "o-1", "delta": "@@ -1 +1 @@\n-Price: 100\n+Price: 90"}

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path, dict(req.url.params), json.loads(req.content) if req.content else None))
        return httpx.Response(201, json=stored) if req.method == "POST" else httpx.Response(200, json=[stored])

    c = Client(Config(None, "k", "https://aq.test", "https://aq.test"), transport=httpx.MockTransport(handler), sleep=lambda s: None)
    assert c.outcome(body)["delta"] == stored["delta"]
    assert c.outcomes(label="edited") == [stored]
    assert calls == [("POST", "/v1/outcome-labels", {}, body),
                     ("GET", "/v1/outcome-labels", {"limit": "200", "label": "edited"}, None)]


def test_find_experiment_by_current_id_and_name(client, aq):
    from conftest import BASE
    assert client.find_experiment("current", dataset_id=DS, agent_id="a")["id"] == BASE
    assert client.find_experiment(BASE, dataset_id=DS, agent_id=None)["id"] == BASE
    assert client.find_experiment("Current version", dataset_id=DS, agent_id=None)["id"] == BASE
    with pytest.raises(HumaxError) as err:
        client.find_experiment("Missing", dataset_id=DS, agent_id=None)
    assert err.value.fix


def test_wait_polls_until_the_experiment_ends(client, aq):
    seen = []
    exp = client.wait("c0000000-0000-0000-0000-000000000009", poll_s=0, on_progress=seen.append)
    assert exp["status"] == "completed" and seen


def test_the_key_is_not_in_the_repr():
    c = Config(project="p", api_key="aq_live_secretvalue", endpoint="https://aq.test", ui_url="https://aq.test")
    assert "aq_live_secretvalue" not in repr(c) and "aq_live_secretvalue" not in str(c)


@pytest.mark.parametrize("address,fine", [
    ("https://aq.example.com", True), ("http://localhost:8138", True), ("http://127.0.0.1:8138", True),
    ("http://[::1]:8138", True), ("http://aq.localhost", True), ("http://aq.example.com", False),
    ("http://127.0.0.1.evil.example.com", False),
])
def test_plain_http_is_only_for_localhost(address, fine):
    if fine:
        assert build("p", "k", address).endpoint == address
    else:
        with pytest.raises(HumaxError) as err:
            build("p", "k", address)
        assert "https" in str(err.value) and err.value.fix


def test_two_completed_experiments_with_the_same_name_are_refused(client, aq):
    aq.base_list = None
    original = client.experiments
    client.experiments = lambda **f: [aq.base, {**aq.base, "id": "e0000000-0000-0000-0000-000000000002"}]
    with pytest.raises(HumaxError) as err:
        client.find_experiment("Current version", dataset_id=DS, agent_id=None)
    assert "2 completed" in str(err.value) and "ID" in err.value.fix
    client.experiments = original


def test_a_timeout_cancels_and_a_stop_cancels(client, aq):
    aq.statuses = ["running"]
    with pytest.raises(HumaxError) as err:
        client.wait("c0000000-0000-0000-0000-000000000009", poll_s=0, timeout_s=0)
    assert err.value.code == "wait_timeout" and "cancelled" in str(err.value)
    assert [p for m, p, _ in aq.calls if m == "POST"] == ["/v1/experiments/c0000000-0000-0000-0000-000000000009/cancel"]


def _configuration_bundle(prompt="First prompt\n", *, label="dev", revision=1):
    content = {"schema_version": 1, "prompt": prompt, "parameters": {"max_tokens": 128}}
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return {"id": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "resource_id": "c0000000-0000-0000-0000-000000000001",
            "agent_id": "a0000000-0000-0000-0000-000000000001",
            "canonical_content": canonical, "content": content, "label": label, "label_revision": revision}


def test_configuration_resolves_each_label_read_without_applying_or_caching():
    agent_id = "a0000000-0000-0000-0000-000000000001"
    calls = []
    bundles = [_configuration_bundle("İlk prompt\n"), _configuration_bundle(None, revision=2)]

    def handler(req):
        calls.append(req)
        return httpx.Response(200, json=bundles[len(calls) - 1])

    c = Client(Config(None, "test-key", "https://aq.test", "https://aq.test"),
               transport=httpx.MockTransport(handler))
    try:
        first = c.configuration(agent_id, "dev")
        assert first == bundles[0]
        assert c.configuration(agent_id, "dev") == bundles[1]
        assert first == bundles[0]
    finally:
        c.close()
    assert len(calls) == 2
    assert all(req.method == "GET" and req.url.path ==
               f"/v1/connected-agents/{agent_id}/configuration-label" for req in calls)
    assert all(dict(req.url.params) == {"label": "dev"} for req in calls)
    assert all(req.headers["Authorization"] == "Bearer test-key" and not req.content for req in calls)


@pytest.mark.parametrize("agent_id,label", [
    ("agent-name", "dev"), ("../agents", "dev"), (None, "dev"),
    ("a0000000-0000-0000-0000-000000000001\n", "dev"),
    ("a0000000-0000-0000-0000-000000000001", "../prod"),
    ("a0000000-0000-0000-0000-000000000001", "production"),
    ("a0000000-0000-0000-0000-000000000001", None),
])
def test_configuration_rejects_invalid_path_arguments_before_request(agent_id, label):
    calls = []
    c = Client(Config(None, "test-key", "https://aq.test", "https://aq.test"),
               transport=httpx.MockTransport(lambda req: calls.append(req)))
    try:
        with pytest.raises(HumaxError) as err:
            c.configuration(agent_id, label)
        assert err.value.fix
        assert calls == []
    finally:
        c.close()


@pytest.mark.parametrize("status,code", [(403, "missing_scope"), (404, "not_found")])
def test_configuration_preserves_access_and_missing_label_refusals(status, code):
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(status, json={"detail": {"code": code, "message": "Lookup refused.",
                                                       "fix": "Check access and the label in AQ."}})

    c = Client(Config(None, "test-key", "https://aq.test", "https://aq.test"),
               transport=httpx.MockTransport(handler), sleep=lambda _: None)
    try:
        with pytest.raises(HumaxError) as err:
            c.configuration("a0000000-0000-0000-0000-000000000001", "staging")
        assert (err.value.status, err.value.code) == (status, code)
        assert len(calls) == 1
    finally:
        c.close()


@pytest.mark.parametrize("changed", [
    {"id": "f" * 64},
    {"agent_id": "a0000000-0000-0000-0000-000000000002"},
    {"label": "staging"}, {"label_revision": True}, {"label_revision": 0},
    {"resource_id": "not-a-uuid"},
    {"canonical_content": '{"prompt":"private prompt"}'},
    {"content": {"prompt": "private prompt"}},
    {"content": {"prompt": float("nan")}},
])
def test_configuration_refuses_mismatched_identity_without_exposing_content(changed):
    bundle = {**_configuration_bundle(), **changed}
    # JSON transport cannot encode NaN; use a decoded-response stub for that case.
    c = Client(Config(None, "test-key", "https://aq.test", "https://aq.test"))
    c.get = lambda *args, **kwargs: bundle
    try:
        with pytest.raises(HumaxError) as err:
            c.configuration("a0000000-0000-0000-0000-000000000001", "dev")
        assert err.value.code == "invalid_configuration"
        assert "private prompt" not in str(err.value)
    finally:
        c.close()


@pytest.mark.parametrize("response", [None, [], {}, {"content": {}}])
def test_configuration_refuses_incomplete_responses(response):
    c = Client(Config(None, "test-key", "https://aq.test", "https://aq.test"),
               transport=httpx.MockTransport(lambda _: httpx.Response(200, content=json.dumps(response))))
    try:
        with pytest.raises(HumaxError) as err:
            c.configuration("a0000000-0000-0000-0000-000000000001")
        assert err.value.code == "invalid_configuration"
    finally:
        c.close()


def test_configuration_refuses_invalid_json_without_exposing_response():
    c = Client(Config(None, "test-key", "https://aq.test", "https://aq.test"),
               transport=httpx.MockTransport(lambda _: httpx.Response(200, content="private response")))
    try:
        with pytest.raises(HumaxError) as err:
            c.configuration("a0000000-0000-0000-0000-000000000001")
        assert err.value.code == "invalid_configuration"
        assert "private response" not in str(err.value)
    finally:
        c.close()


def _skill_configuration_bundle(skills):
    bundle = _configuration_bundle()
    bundle["content"]["skills"] = skills
    canonical = json.dumps(bundle["content"], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return {**bundle, "canonical_content": canonical, "id": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


@pytest.mark.parametrize("skills", [None, [], [{"runtime_ref": "synthetic-runtime", "sha256": "a" * 64}]])
def test_configuration_reads_exact_declared_skills_without_applying_them(skills):
    bundle = _skill_configuration_bundle(skills)
    calls = []
    def handler(req):
        calls.append(req)
        return httpx.Response(200, json=bundle)
    c = Client(Config(None, "test-key", "https://aq.test", "https://aq.test"), transport=httpx.MockTransport(handler))
    try:
        assert c.configuration(bundle["agent_id"], "dev") == bundle
    finally:
        c.close()
    assert len(calls) == 1 and calls[0].method == "GET" and not calls[0].content


@pytest.mark.parametrize("mode", ["changed_skills", "wrong_hash", "noncanonical", "foreign_agent"])
def test_configuration_refuses_tampered_or_foreign_skill_bundle_without_exposing_refs(mode):
    bundle = _skill_configuration_bundle([{"runtime_ref": "synthetic-private-runtime", "sha256": "a" * 64}])
    if mode == "changed_skills":
        bundle["content"]["skills"][0]["sha256"] = "b" * 64
    elif mode == "wrong_hash":
        bundle["id"] = "b" * 64
    elif mode == "noncanonical":
        bundle["canonical_content"] = json.dumps(bundle["content"], indent=2)
        bundle["id"] = hashlib.sha256(bundle["canonical_content"].encode("utf-8")).hexdigest()
    else:
        bundle["agent_id"] = "a0000000-0000-0000-0000-000000000002"
    c = Client(Config(None, "test-key", "https://aq.test", "https://aq.test"),
               transport=httpx.MockTransport(lambda _: httpx.Response(200, json=bundle)))
    try:
        with pytest.raises(HumaxError) as exc:
            c.configuration("a0000000-0000-0000-0000-000000000001", "dev")
        assert exc.value.code == "invalid_configuration" and "synthetic-private-runtime" not in str(exc.value)
    finally:
        c.close()
