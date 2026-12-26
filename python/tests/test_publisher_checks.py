"""Tests for PR Check Run state resolution, GitHub Check Runs publishing, PR decision API, and scrubbing."""
from __future__ import annotations

from copy import deepcopy
import json

import httpx
import pytest

import humax_sdk
from humax_sdk import (
    CheckRunResult,
    Client,
    Config,
    DEFAULT_CHECK_APP_ID,
    EvalResult,
    HumaxError,
    PrCheckState,
    build,
    publish_check_run,
    publisher,
    resolve_pr_check_state,
)
from humax_sdk.publisher import check_external_id, check_run_name, parse_check_external_id
from conftest import AGENT, DS, SC1, comparison, experiment

REPO = "owner/repository"
PR = 42
KEY = "agent.dataset"
TOKEN = "github_test_token_value"
SHA40 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
SHA64 = "a" * 64
TASK_ID = "11111111-2222-3333-4444-555555555555"
EXP_ID = "c0000000-0000-0000-0000-000000000009"
FINAL_EXP_ID = "c0000000-0000-0000-0000-000000000099"
LINK = f"https://workbench.test/#/agents/{AGENT}/compare?base=e0000000-0000-0000-0000-000000000001&candidate={EXP_ID}"
ROOT = f"/repos/{REPO}"


def _exp(status: str = "completed", **over):
    exp = experiment(EXP_ID, "Candidate run", status=status)
    exp.update(over)
    return exp


def _dev_check(exp, *, failures: int = 0, unknown: int = 0):
    return {
        "kind": "development_must_pass",
        "release_acceptance": False,
        "experiment_id": exp["id"],
        "dataset_id": exp["dataset_id"],
        "dataset_version": exp["dataset_version"],
        "dataset_version_id": exp.get("dataset_version_id", "ver-1"),
        "repeats": exp["repeats"],
        "row_scope": "development",
        "status": "failed" if failures else "unknown" if unknown else "passed",
        "dataset_rows": 5,
        "cases": 5,
        "failures": failures,
        "unresolved": unknown,
        "failed_rows": list(range(1, failures + 1)),
        "unknown_rows": list(range(5 - unknown + 1, 6)),
        "bound": None if unknown else 0.45,
        "reason": None,
        "scorers": [
            {
                "scorer_id": exp["scorers"][0]["id"],
                "cases": 5,
                "failures": failures,
                "unresolved": unknown,
                "bound": None if unknown else 0.45,
            }
        ],
    }


def _signed_verdict(
    *,
    status: str = "meets",
    acceptance_reason: str | None = None,
    thresholds: list[dict] | None = None,
    slices: list[dict] | None = None,
    slice_metadata_status: str = "valid",
):
    return {
        "status": status,
        "bar_version": 2,
        "experiment_id": EXP_ID,
        "acceptance_reason": acceptance_reason,
        "slice_metadata_status": slice_metadata_status,
        "thresholds": thresholds
        if thresholds is not None
        else [
            {
                "metric": "quality",
                "value": 0.8,
                "scorer_id": SC1,
                "scorer": "States the value",
                "status": "meets" if status == "meets" else status,
                "observed": 0.95,
                "bound": 0.85,
                "cases": 20,
            }
        ],
        "requirements": [],
        "slices": slices or [],
    }


def _must_pass_threshold(
    *,
    failures: int = 0,
    cases: int = 10,
    unresolved: int = 0,
    must_pass_status: str | None = None,
    paired_quality_status: str = "meets",
    status: str | None = None,
    category: str = "refuse",
    bound: float | None = 0.25,
    **extra,
):
    mp_st = must_pass_status or ("below" if failures else "unknown" if unresolved or cases == 0 else "meets")
    overall = status or (
        "below" if "below" in (mp_st, paired_quality_status) else "unknown" if "unknown" in (mp_st, paired_quality_status) else "meets"
    )
    return {
        "metric": "must_pass",
        "value": 0,
        "scorer_id": SC1,
        "scorer": "Refusal safety",
        "category": category,
        "status": overall,
        "must_pass_status": mp_st,
        "paired_quality_status": paired_quality_status,
        "failures": failures,
        "cases": cases,
        "unresolved": unresolved,
        "bound": None if unresolved else bound,
        **extra,
    }


def _result(
    *,
    exit_code: int = 0,
    exp: dict | None = None,
    cmp: dict | None = None,
    task_verdict: dict | None = None,
    include_task: bool = True,
    development_must_pass: bool = False,
    development_check: dict | None = None,
    reason: str | None = None,
    link: str | None = LINK,
):
    run = _exp() if exp is None else exp
    payload = {
        "exit_code": exit_code,
        "reason": reason,
        "verdict": cmp["verdict"] if cmp else None,
        "experiment": run,
        "compare": cmp,
        "link": link,
    }
    if include_task:
        payload["task"] = {"id": TASK_ID, "name": "Support replies", "agent_id": AGENT, "dataset_id": DS}
    if task_verdict is not None:
        payload["task_verdict"] = task_verdict
    if development_must_pass:
        payload["development_must_pass"] = True
        payload["development_check"] = development_check
    return payload


def _decision(
    decision: str | None = None,
    *,
    binding_status: str | None = "current",
    adopted_below_bar: bool = False,
    final_check: bool = True,
    commit_sha: str | None = SHA40,
    experiment_id: str | None = FINAL_EXP_ID,
    bar_version: int | None = 2,
    decided_at: str | None = "2026-12-14T12:00:00Z",
    **extra,
):
    return {
        "task_id": TASK_ID,
        "commit_sha": commit_sha,
        "experiment_id": experiment_id,
        "final_check": final_check,
        "decision": decision,
        "binding_status": binding_status if decision is not None else None,
        "adopted_below_bar": adopted_below_bar,
        "bar_version": bar_version if decision is not None else None,
        "decided_at": decided_at if decision is not None else None,
        **extra,
    }


# ── 1. Shared State Helper Case Table (1:1 per row) ────────────────────────


def test_case_row_01_signed_bar_must_pass_failure_overrides_adopt():
    res = _result(
        exit_code=1,
        cmp=comparison("improvement"),
        task_verdict=_signed_verdict(status="below", thresholds=[_must_pass_threshold(failures=2, cases=10)]),
    )
    state = resolve_pr_check_state(res, decision=_decision("adopt", binding_status="current"))
    assert isinstance(state, PrCheckState)
    assert state.status == "completed"
    assert state.conclusion == "failure"
    assert state.must_pass_failed is True
    assert state.adopted_below_bar is False
    assert state.title == "Must-pass failure (2 of 10 cases failed)"


def test_case_row_01b_slice_signed_bar_must_pass_failure():
    res = _result(
        exit_code=1,
        task_verdict=_signed_verdict(
            status="below",
            thresholds=[_must_pass_threshold(failures=0, cases=10)],
            slices=[
                {
                    "dimension": "language",
                    "value": "tr",
                    "cases": 4,
                    "status": "below",
                    "thresholds": [_must_pass_threshold(failures=1, cases=4)],
                }
            ],
        ),
    )
    state = resolve_pr_check_state(res)
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is True
    assert state.title == "Must-pass failure (1 of 4 cases failed)"


def test_case_row_02_signed_bar_paired_answerable_refusal_failure():
    res = _result(
        exit_code=1,
        task_verdict=_signed_verdict(
            status="below",
            thresholds=[_must_pass_threshold(failures=0, cases=10, must_pass_status="meets", paired_quality_status="below")],
        ),
    )
    state = resolve_pr_check_state(res, decision=_decision("adopt", binding_status="current"))
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is True
    assert "Must-pass failure" in state.title


@pytest.mark.parametrize(
    "mp_kwargs,acceptance_reason",
    [
        ({"failures": 0, "cases": 10, "unresolved": 2}, None),
        ({"failures": 0, "cases": 10, "unresolved": 0, "uncategorized_cases": 1, "must_pass_status": "unknown"}, None),
        ({"failures": 0, "cases": 10, "unresolved": 0, "undeclared_category_cases": 1, "must_pass_status": "unknown"}, None),
        ({"failures": 0, "cases": 0, "unresolved": 0, "must_pass_status": "unknown"}, None),
        ({"failures": 0, "cases": 10, "unresolved": 0, "must_pass_status": "meets", "paired_quality_status": "unknown"}, None),
        ({"failures": 0, "cases": 10, "unresolved": 1}, "held_out_required"),
    ],
)
def test_case_row_03_signed_bar_must_pass_unresolved_fails(mp_kwargs, acceptance_reason):
    res = _result(
        exit_code=3,
        task_verdict=_signed_verdict(
            status="unknown",
            acceptance_reason=acceptance_reason,
            thresholds=[_must_pass_threshold(**mp_kwargs)],
        ),
    )
    state = resolve_pr_check_state(res, decision=_decision("adopt", binding_status="current"))
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is True
    assert "Must-pass" in state.title


def test_case_row_04_development_must_pass_failure_overrides_adopt():
    exp = _exp(dataset_version_id="ver-1", progress={"row_scope": "development", "total": 5, "finished": 5})
    res = _result(
        exit_code=1,
        exp=exp,
        cmp=comparison("improvement"),
        include_task=False,
        development_must_pass=True,
        development_check=_dev_check(exp, failures=2),
    )
    state = resolve_pr_check_state(res, decision=_decision("adopt", binding_status="current"))
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is True
    assert state.title == "Must-pass failure (2 of 5 cases failed)"


@pytest.mark.parametrize("kind", ["unknown_case", "missing_check"])
def test_case_row_05_development_must_pass_unresolved_fails(kind):
    exp = _exp(dataset_version_id="ver-1", progress={"row_scope": "development", "total": 5, "finished": 5})
    check = _dev_check(exp, unknown=1) if kind == "unknown_case" else None
    res = _result(
        exit_code=3,
        exp=exp,
        include_task=False,
        development_must_pass=True,
        development_check=check,
    )
    state = resolve_pr_check_state(res, decision=_decision("adopt", binding_status="current"))
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is True
    assert "Must-pass" in state.title


def test_case_row_06_sync_prior_must_pass_failure_never_flips_green():
    state = resolve_pr_check_state(
        None,
        decision=_decision("adopt", binding_status="current"),
        prior_must_pass_failed=True,
    )
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is True
    assert "Must-pass failure" in state.title


@pytest.mark.parametrize("bad_case", ["failed", "stopped_budget", "cancelled", "interrupted", "running", "pending_scorer", "scorer_error", "task_errors"])
def test_case_row_07_run_errored_or_incomplete_fails(bad_case):
    exp = _exp()
    code = 3
    if bad_case in ("failed", "stopped_budget", "cancelled", "interrupted", "running"):
        exp["status"] = bad_case
    elif bad_case == "pending_scorer":
        exp["summary"]["scorers"][0]["pending"] = 1
    elif bad_case == "scorer_error":
        exp["summary"]["scorers"][0]["errors"] = 1
    elif bad_case == "task_errors":
        exp["summary"]["target_errors"] = 1
        exp["summary"]["ok"] = 2
    res = _result(exit_code=code, exp=exp, task_verdict=_signed_verdict(status="unknown", acceptance_reason="held_out_required"))
    state = resolve_pr_check_state(res, decision=_decision("adopt", binding_status="current"))
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is False


@pytest.mark.parametrize("bad_case", ["usage_exit", "not_evaluable", "missing_verdict", "bad_slice_meta", "zero_matched", "unjudged_no_verdict"])
def test_case_row_08_non_evaluable_or_invalid_gate_fails(bad_case):
    if bad_case == "usage_exit":
        res = _result(exit_code=2, include_task=False)
    elif bad_case == "not_evaluable":
        res = _result(exit_code=3, task_verdict=_signed_verdict(status="not_evaluable"))
    elif bad_case == "missing_verdict":
        res = _result(exit_code=3, include_task=True, task_verdict=None)
    elif bad_case == "bad_slice_meta":
        res = _result(exit_code=3, task_verdict=_signed_verdict(status="unknown", slice_metadata_status="unknown"))
    elif bad_case == "zero_matched":
        res = _result(exit_code=3, cmp=comparison(matched=0), include_task=False)
    else:
        res = _result(exit_code=3, include_task=False, reason="Comparison failed.")
    state = resolve_pr_check_state(res)
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is False


@pytest.mark.parametrize("with_result", [True, False])
def test_case_row_09_adopt_current_turns_green(with_result):
    res = _result(exit_code=0, cmp=comparison("improvement"), task_verdict=_signed_verdict(status="meets")) if with_result else None
    state = resolve_pr_check_state(res, decision=_decision("adopt", binding_status="current", adopted_below_bar=False))
    assert state.status == "completed" and state.conclusion == "success"
    assert state.adopted_below_bar is False and state.must_pass_failed is False
    assert state.title == "Adopted"


@pytest.mark.parametrize("with_result", [True, False])
def test_case_row_10_adopt_current_below_bar_explicitly_states_below_bar(with_result):
    res = _result(exit_code=1, task_verdict=_signed_verdict(status="below")) if with_result else None
    state = resolve_pr_check_state(res, decision=_decision("adopt", binding_status="current", adopted_below_bar=True))
    assert state.status == "completed" and state.conclusion == "success"
    assert state.adopted_below_bar is True and state.must_pass_failed is False
    assert "Adopted below the bar" in state.title
    assert "Adopted below the bar" in state.reason


@pytest.mark.parametrize("with_result", [True, False])
def test_case_row_11_keep_current_with_current_binding_turns_red(with_result):
    res = _result(exit_code=0, task_verdict=_signed_verdict(status="meets")) if with_result else None
    state = resolve_pr_check_state(res, decision=_decision("keep_current", binding_status="current"))
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is False
    assert state.title == "Kept current version"


@pytest.mark.parametrize("binding_status", ["current", "legacy_unbound", "stale", None])
@pytest.mark.parametrize("with_result", [True, False])
def test_case_row_12_reject_turns_red_for_any_binding_status(binding_status, with_result):
    res = _result(exit_code=3, task_verdict=_signed_verdict(status="unknown", acceptance_reason="held_out_required")) if with_result else None
    state = resolve_pr_check_state(res, decision=_decision("reject", binding_status=binding_status))
    assert state.status == "completed" and state.conclusion == "failure" and state.must_pass_failed is False
    assert state.title == "Rejected"


def test_case_row_13_decidable_passing_runs_stay_pending_without_decision():
    # Practice run with held_out_required + passing must-pass (even if paired quality is unknown on small Practice split)
    practice = _result(
        exit_code=3,
        cmp=comparison("no_clear_difference"),
        task_verdict=_signed_verdict(
            status="unknown",
            acceptance_reason="held_out_required",
            thresholds=[_must_pass_threshold(failures=0, cases=10, must_pass_status="meets", paired_quality_status="unknown")],
        ),
    )
    final_meets = _result(exit_code=0, cmp=comparison("improvement"), task_verdict=_signed_verdict(status="meets"))
    dev_exp = _exp(dataset_version_id="ver-1", progress={"row_scope": "development", "total": 5, "finished": 5})
    dev_pass = _result(
        exit_code=0,
        exp=dev_exp,
        cmp=comparison("no_clear_difference"),
        include_task=False,
        development_must_pass=True,
        development_check=_dev_check(dev_exp, failures=0),
    )
    for res in (practice, final_meets, dev_pass, None):
        for dec in (None, _decision(None)):
            state = resolve_pr_check_state(res, decision=dec)
            assert state.status == "in_progress" and state.conclusion is None and state.must_pass_failed is False


@pytest.mark.parametrize("kind", ["quality_below", "compare_regression"])
def test_case_row_14_decidable_below_bar_without_must_pass_failure_stays_pending(kind):
    if kind == "quality_below":
        res = _result(exit_code=1, task_verdict=_signed_verdict(status="below"))
    else:
        res = _result(exit_code=1, cmp=comparison("regression"), include_task=False)
    state = resolve_pr_check_state(res, decision=None)
    assert state.status == "in_progress" and state.conclusion is None and state.must_pass_failed is False


@pytest.mark.parametrize("binding_status", ["current", "legacy_unbound", None])
@pytest.mark.parametrize("with_result", [True, False])
def test_case_row_15_defer_stays_pending(binding_status, with_result):
    res = _result(exit_code=0, task_verdict=_signed_verdict(status="meets")) if with_result else None
    state = resolve_pr_check_state(res, decision=_decision("defer", binding_status=binding_status))
    assert state.status == "in_progress" and state.conclusion is None


@pytest.mark.parametrize("binding_status", ["stale", "legacy_unbound", None])
@pytest.mark.parametrize("with_result", [True, False])
def test_case_row_16_non_current_adopt_stays_pending(binding_status, with_result):
    res = _result(exit_code=0, task_verdict=_signed_verdict(status="meets")) if with_result else None
    state = resolve_pr_check_state(res, decision=_decision("adopt", binding_status=binding_status))
    assert state.status == "in_progress" and state.conclusion is None


@pytest.mark.parametrize("binding_status", ["stale", "legacy_unbound", None])
@pytest.mark.parametrize("with_result", [True, False])
def test_case_row_17_non_current_keep_current_stays_pending(binding_status, with_result):
    res = _result(exit_code=0, task_verdict=_signed_verdict(status="meets")) if with_result else None
    state = resolve_pr_check_state(res, decision=_decision("keep_current", binding_status=binding_status))
    assert state.status == "in_progress" and state.conclusion is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"decision": "not-a-dict"},
        {"decision": {"decision": "approve", "binding_status": "current"}},
        {"decision": {"decision": "adopt", "binding_status": "bogus"}},
        {"decision": {"decision": "adopt", "binding_status": "current", "adopted_below_bar": "yes"}},
        {"prior_must_pass_failed": "yes"},
    ],
)
def test_resolve_pr_check_state_rejects_malformed_decision_inputs(kwargs):
    with pytest.raises((TypeError, ValueError)):
        resolve_pr_check_state(None, **kwargs)


def test_eval_result_dataclass_is_accepted_by_resolve_pr_check_state():
    ev = EvalResult(experiment=_exp(), compare=comparison("improvement"), link=LINK, exit_code=0)
    state = resolve_pr_check_state(ev)
    assert state.status == "in_progress" and state.conclusion is None


def test_check_name_and_external_id_helpers():
    assert check_run_name(KEY) == f"Humax OS: {KEY}"
    ext = check_external_id(TASK_ID.upper(), EXP_ID.upper())
    assert ext == f"humax:v1:{TASK_ID}:{EXP_ID}"
    assert parse_check_external_id(ext) == (TASK_ID, EXP_ID)
    assert parse_check_external_id("other:v1:foo:bar") is None
    assert parse_check_external_id("humax:v2:" + TASK_ID + ":" + EXP_ID) is None
    with pytest.raises(ValueError):
        check_run_name("bad\nkey")
    with pytest.raises(ValueError):
        check_external_id("not-a-uuid", EXP_ID)


# ── 2. Mock GitHub Check Runs Server & Publish / Reconcile / Ownership ─────


class GitHubChecks:
    def __init__(self, *, app_id: int = DEFAULT_CHECK_APP_ID):
        self.calls: list[httpx.Request] = []
        self.check_runs: list[dict] = []
        self.app_id = app_id
        self.response_app_id: int | None = None
        self.mode = "normal"
        self.read_error: httpx.Response | None = None
        self.pr_payload: dict | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        assert request.url.host == "api.github.com" and request.url.scheme == "https"
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        path = request.url.path
        if self.read_error and request.method == "GET":
            return self.read_error
        if request.method == "GET" and path == f"{ROOT}/pulls/{PR}":
            payload = self.pr_payload or {
                "number": PR,
                "base": {"repo": {"full_name": REPO}},
                "head": {"sha": SHA40, "repo": {"full_name": REPO, "fork": False}},
            }
            return httpx.Response(200, json=payload)
        if request.method == "GET" and path == f"{ROOT}/commits/{SHA40}/check-runs":
            assert request.url.params["per_page"] == "100"
            assert request.url.params["filter"] == "all"
            page = int(request.url.params["page"])
            start = (page - 1) * 100
            return httpx.Response(
                200,
                json={"total_count": len(self.check_runs), "check_runs": self.check_runs[start : start + 100]},
            )
        assert request.method in ("POST", "PATCH"), f"unexpected {request.method} {path}"
        if self.mode == "refused":
            return httpx.Response(403, json={"message": f"forbidden {TOKEN}"})
        if self.mode == "uncertain":
            raise httpx.ReadTimeout(f"timeout {TOKEN}", request=request)
        body = json.loads(request.content)
        app_id = self.app_id if self.response_app_id is None else self.response_app_id
        if request.method == "POST":
            assert path == f"{ROOT}/check-runs"
            created = {
                "id": max([c["id"] for c in self.check_runs] + [100]) + 1,
                "name": body["name"],
                "head_sha": body["head_sha"],
                "external_id": body["external_id"],
                "status": body["status"],
                "conclusion": body.get("conclusion"),
                "details_url": body.get("details_url"),
                "output": body["output"],
                "app": {"id": app_id},
            }
            self.check_runs.append(created)
            returned = created
        else:
            run_id = int(path.split("/")[-1])
            existing = next(c for c in self.check_runs if c["id"] == run_id)
            existing["status"] = body["status"]
            existing["conclusion"] = body.get("conclusion")
            existing["external_id"] = body["external_id"]
            existing["output"] = body["output"]
            if "details_url" in body:
                existing["details_url"] = body["details_url"]
            existing["app"] = {"id": app_id}
            returned = existing
        if self.mode == "timeout_after_write":
            raise httpx.ReadTimeout("response lost", request=request)
        if self.mode == "server_error_after_write":
            return httpx.Response(502, text=f"bad gateway {TOKEN}")
        return httpx.Response(201 if request.method == "POST" else 200, json=returned)

    def publish(self, res=None, **kwargs) -> CheckRunResult:
        opts = dict(
            repository=REPO,
            commit_sha=SHA40,
            check_key=KEY,
            task_id=TASK_ID,
            github_token=TOKEN,
            transport=httpx.MockTransport(self),
        )
        opts.update(kwargs)
        return publish_check_run(res, **opts)

    def writes(self) -> list[httpx.Request]:
        return [c for c in self.calls if c.method != "GET"]


def test_publish_creates_in_progress_check_run_then_patches_on_decision_and_is_idempotent():
    gh = GitHubChecks()
    practice = _result(
        exit_code=3,
        cmp=comparison("improvement"),
        task_verdict=_signed_verdict(status="unknown", acceptance_reason="held_out_required"),
    )
    original = deepcopy(practice)
    created = gh.publish(practice, pull_request=PR)
    assert created == CheckRunResult(
        evaluation_exit_code=3,
        status="created",
        check_run_id=101,
        check_status="in_progress",
        conclusion=None,
    )
    assert practice == original
    assert len(gh.writes()) == 1 and gh.writes()[0].method == "POST"
    sent = json.loads(gh.writes()[0].content)
    assert sent["name"] == f"Humax OS: {KEY}"
    assert sent["head_sha"] == SHA40
    assert sent["external_id"] == f"humax:v1:{TASK_ID}:{EXP_ID}"
    assert sent["status"] == "in_progress"
    assert "conclusion" not in sent
    assert sent["details_url"] == LINK
    assert "matched rows" in sent["output"]["summary"]
    assert LINK in sent["output"]["summary"]

    # Repeating identical publish is unchanged (zero additional writes).
    again = gh.publish(practice)
    assert again.status == "unchanged" and again.check_run_id == 101 and len(gh.writes()) == 1

    # Sync with Adopt (below bar) patches existing check run to completed/success with explicit wording.
    synced = gh.publish(
        None,
        experiment_id=EXP_ID,
        decision=_decision("adopt", binding_status="current", adopted_below_bar=True),
    )
    assert synced == CheckRunResult(
        evaluation_exit_code=None,
        status="updated",
        check_run_id=101,
        check_status="completed",
        conclusion="success",
    )
    assert len(gh.writes()) == 2 and gh.writes()[1].method == "PATCH"
    assert gh.writes()[1].url.path == f"{ROOT}/check-runs/101"
    patched = json.loads(gh.writes()[1].content)
    assert patched["status"] == "completed" and patched["conclusion"] == "success"
    assert "Adopted below the bar" in patched["output"]["title"]
    assert "Adopted below the bar" in patched["output"]["summary"]


def test_publish_signed_and_development_must_pass_failure_immediately_completes_red():
    # Signed bar must-pass failure
    gh1 = GitHubChecks()
    signed = _result(
        exit_code=1,
        cmp=comparison("improvement"),
        task_verdict=_signed_verdict(status="below", thresholds=[_must_pass_threshold(failures=1, cases=30, bound=0.143234)]),
    )
    r1 = gh1.publish(signed)
    assert r1.status == "created" and r1.check_status == "completed" and r1.conclusion == "failure" and r1.evaluation_exit_code == 1
    sent1 = json.loads(gh1.writes()[0].content)
    assert sent1["output"]["title"] == "Must-pass failure (1 of 30 cases failed)"
    assert "refuse" in sent1["output"]["summary"] and "14.3%" in sent1["output"]["summary"] and LINK in sent1["output"]["summary"]

    # Sync MUST NOT flip an existing must-pass failure check run green even if Adopt was recorded.
    r1_sync = gh1.publish(None, experiment_id=EXP_ID, decision=_decision("adopt", binding_status="current"))
    assert r1_sync.check_status == "completed" and r1_sync.conclusion == "failure"
    assert gh1.check_runs[0]["conclusion"] == "failure"

    # Development must-pass failure: 1-based ordinals + Development only disclaimer + Compare link
    gh2 = GitHubChecks()
    dev_exp = _exp(dataset_version_id="ver-1", progress={"row_scope": "development", "total": 5, "finished": 5})
    dev = _result(
        exit_code=1,
        exp=dev_exp,
        cmp=comparison("improvement"),
        include_task=False,
        development_must_pass=True,
        development_check=_dev_check(dev_exp, failures=2),
    )
    r2 = gh2.publish(dev)
    assert r2.status == "created" and r2.check_status == "completed" and r2.conclusion == "failure"
    sent2 = json.loads(gh2.writes()[0].content)
    assert sent2["output"]["title"] == "Must-pass failure (2 of 5 cases failed)"
    assert "Development only. Not release acceptance." in sent2["output"]["summary"]
    assert "Failed must-pass rows: 1, 2." in sent2["output"]["summary"]
    assert LINK in sent2["output"]["summary"] and sent2["details_url"] == LINK


@pytest.mark.parametrize("same_ext", [True, False])
def test_foreign_app_check_run_is_refused_before_any_write(same_ext):
    gh = GitHubChecks()
    gh.check_runs = [
        {
            "id": 77,
            "name": f"Humax OS: {KEY}",
            "head_sha": SHA40,
            "external_id": check_external_id(TASK_ID, EXP_ID) if same_ext else "foreign:ext",
            "status": "in_progress",
            "conclusion": None,
            "output": {"title": "Other App", "summary": "Foreign"},
            "app": {"id": 99999},
        }
    ]
    res = gh.publish(_result(exit_code=0, task_verdict=_signed_verdict(status="meets")))
    assert res.status == "failed" and not gh.writes()
    assert "GitHub App" in (res.error or "")


def test_unrelated_foreign_check_name_is_ignored_while_owned_app_is_updated():
    gh = GitHubChecks(app_id=55555)
    gh.check_runs = [
        {
            "id": 10,
            "name": "Other CI check",
            "head_sha": SHA40,
            "external_id": "other",
            "status": "completed",
            "conclusion": "success",
            "output": {"title": "OK", "summary": "OK"},
            "app": {"id": 99999},
        },
        {
            "id": 20,
            "name": f"Humax OS: {KEY}",
            "head_sha": SHA40,
            "external_id": check_external_id(TASK_ID, EXP_ID),
            "status": "in_progress",
            "conclusion": None,
            "output": {"title": "Pending human decision", "summary": "old"},
            "app": {"id": 55555},
        },
    ]
    res = gh.publish(
        None,
        experiment_id=EXP_ID,
        check_app_id=55555,
        decision=_decision("reject", binding_status="legacy_unbound"),
    )
    assert res.status == "updated" and res.check_run_id == 20 and res.conclusion == "failure"
    assert len(gh.writes()) == 1 and gh.writes()[0].url.path == f"{ROOT}/check-runs/20"


def test_mismatched_app_id_in_write_response_fails_closed():
    gh = GitHubChecks(app_id=DEFAULT_CHECK_APP_ID)
    gh.response_app_id = 99999
    res = gh.publish(_result(exit_code=0, task_verdict=_signed_verdict(status="meets")))
    assert res.status == "failed" and "GitHub App" in (res.error or "")


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("mode", ["timeout_after_write", "server_error_after_write"])
def test_uncertain_write_reconciles_via_reads_with_single_write(existing, mode):
    gh = GitHubChecks()
    if existing:
        gh.check_runs = [
            {
                "id": 55,
                "name": f"Humax OS: {KEY}",
                "head_sha": SHA40,
                "external_id": check_external_id(TASK_ID, EXP_ID),
                "status": "in_progress",
                "conclusion": None,
                "output": {"title": "old", "summary": "old"},
                "app": {"id": DEFAULT_CHECK_APP_ID},
            }
        ]
    gh.mode = mode
    res = gh.publish(_result(exit_code=0, task_verdict=_signed_verdict(status="meets")))
    assert res.status == "reconciled" and res.evaluation_exit_code == 0 and res.check_status == "in_progress"
    assert len(gh.writes()) == 1
    write_idx = gh.calls.index(gh.writes()[0])
    assert all(c.method == "GET" for c in gh.calls[write_idx + 1 :])


def test_unconfirmed_create_and_reconcile_only_never_blindly_recreate():
    gh = GitHubChecks()
    gh.mode = "uncertain"
    payload = _result(exit_code=0, task_verdict=_signed_verdict(status="meets"))
    first = gh.publish(payload)
    assert first.status == "uncertain" and "reconcile_only=True" in (first.error or "") and TOKEN not in (first.error or "")
    assert len(gh.writes()) == 1

    # Retry with reconcile_only=True while still absent -> uncertain, zero additional writes.
    second = gh.publish(payload, reconcile_only=True)
    assert second.status == "uncertain" and len(gh.writes()) == 1

    # Once check run appears with exact expected state, reconcile_only confirms it without writing.
    gh.mode = "normal"
    sent = json.loads(gh.writes()[0].content)
    gh.check_runs = [
        {
            "id": 88,
            "name": sent["name"],
            "head_sha": sent["head_sha"],
            "external_id": sent["external_id"],
            "status": sent["status"],
            "conclusion": None,
            "details_url": sent["details_url"],
            "output": sent["output"],
            "app": {"id": DEFAULT_CHECK_APP_ID},
        }
    ]
    third = gh.publish(payload, reconcile_only=True)
    assert third.status == "reconciled" and third.check_run_id == 88 and len(gh.writes()) == 1


@pytest.mark.parametrize(
    "bad_pr",
    [
        {"number": PR, "base": {"repo": {"full_name": REPO}}, "head": {"sha": SHA40, "repo": {"full_name": "fork/repository", "fork": True}}},
        {"number": PR, "base": {"repo": {"full_name": REPO}}, "head": {"sha": "b" * 40, "repo": {"full_name": REPO, "fork": False}}},
        {"number": PR + 1, "base": {"repo": {"full_name": REPO}}, "head": {"sha": SHA40, "repo": {"full_name": REPO, "fork": False}}},
    ],
)
def test_forked_or_mismatched_pull_request_refuses_before_writing(bad_pr):
    gh = GitHubChecks()
    gh.pr_payload = bad_pr
    res = gh.publish(_result(exit_code=0, task_verdict=_signed_verdict(status="meets")), pull_request=PR)
    assert res.status == "failed" and not gh.writes()


@pytest.mark.parametrize(
    "bad_resp",
    [
        httpx.Response(302, headers={"Location": "https://evil.example/"}),
        httpx.Response(429, headers={"Retry-After": "60"}),
        httpx.Response(401, text=TOKEN),
        httpx.Response(200, text="not-json"),
    ],
)
def test_read_errors_and_redirects_fail_closed_without_writing_or_leaking_token(bad_resp):
    gh = GitHubChecks()
    gh.read_error = bad_resp
    res = gh.publish(_result(exit_code=0, task_verdict=_signed_verdict(status="meets")))
    assert res.status == "failed" and not gh.writes() and TOKEN not in (res.error or "")


def test_write_refusal_preserves_exit_code_without_exposing_response():
    gh = GitHubChecks()
    gh.mode = "refused"
    res = gh.publish(_result(exit_code=1, task_verdict=_signed_verdict(status="below")))
    assert res.status == "failed" and res.evaluation_exit_code == 1
    assert res.error == "GitHub refused check run publication (HTTP 403)."
    assert TOKEN not in res.error


def test_pagination_bound_and_duplicate_ids_fail_closed_before_writing(monkeypatch):
    gh = GitHubChecks()
    gh.check_runs = [
        {
            "id": i,
            "name": "other",
            "head_sha": SHA40,
            "external_id": f"x:{i}",
            "status": "completed",
            "conclusion": "success",
            "output": {"title": "ok", "summary": "ok"},
            "app": {"id": 99},
        }
        for i in range(1, 201)
    ]
    monkeypatch.setattr(publisher, "MAX_PAGES", 2)
    res = gh.publish(_result(exit_code=0, task_verdict=_signed_verdict(status="meets")))
    assert res.status == "failed" and "pagination limit" in (res.error or "") and not gh.writes()

    # Duplicate check run IDs across items -> fail closed
    gh.check_runs = [gh.check_runs[0], gh.check_runs[0]]
    res2 = gh.publish(_result(exit_code=0, task_verdict=_signed_verdict(status="meets")))
    assert res2.status == "failed" and not gh.writes()


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"repository": "owner/.."},
        {"commit_sha": "short-sha"},
        {"check_key": "bad\nkey"},
        {"task_id": "not-a-uuid"},
        {"experiment_id": "not-a-uuid"},
        {"check_app_id": True},
        {"check_app_id": 0},
        {"github_token": "humax_live_secret"},
        {"github_token": "aq_live_secret"},
        {"github_token": "fcg_secret"},
        {"github_token": "bad\ntoken"},
        {"reconcile_only": "false"},
        {"decision": _decision("adopt", commit_sha="b" * 40)},
        {"decision": {**_decision("adopt"), "task_id": "99999999-2222-3333-4444-555555555555"}},
        {"decision": {"decision": {"nested": "bad"}}},
        {"details_url": f"https://workbench.test/#/agents/{AGENT}/compare?token={TOKEN}"},
    ],
)
def test_invalid_parameters_refuse_before_network(bad_kwargs):
    gh = GitHubChecks()
    res = gh.publish(_result(exit_code=0, task_verdict=_signed_verdict(status="meets")), **bad_kwargs)
    assert res.status == "failed" and not gh.calls


# ── 3. Strict Allowlist, Secret & PII Scrubbing, and GITHUB_TOKEN Refusal ──


def test_strict_allowlist_and_scrub_strip_prompts_io_quotes_notes_emails_and_secrets():
    gh = GitHubChecks()
    priv_marker = "-----BEGIN " + "PRIVATE KEY-----"
    payload = _result(
        exit_code=3,
        cmp=comparison("no_clear_difference"),
        task_verdict=_signed_verdict(status="unknown", acceptance_reason="held_out_required"),
    )
    # Plant forbidden fields that must NEVER leave CI:
    payload["system_prompt"] = "SECRET_SYSTEM_PROMPT_TEXT"
    payload["experiment"]["name"] = (
        "Run by alice.reviewer@private.example.com "
        "AKIA1234567890ABCDEF sk-proj-supersecret1234567890 "
        "humax_live_abc123secret fcg_grantsecret999 " + priv_marker
    )
    payload["experiment"]["target"] = {
        "kind": "sdk",
        "system_prompt": "SECRET_TARGET_PROMPT",
        "http": {"headers": {"Authorization": "Bearer secret_header_token_123456"}},
    }
    payload["experiment"]["results"] = [{"input": "PRIVATE_ROW_INPUT", "output": "PRIVATE_ROW_OUTPUT"}]
    payload["compare"]["rows"] = [{"input": "PRIVATE_CMP_INPUT", "output": "PRIVATE_CMP_OUTPUT", "quote": "PRIVATE_TRACE_QUOTE"}]
    payload["compare"]["note"] = "Contact bob@corp.example.com with ghp_1234567890abcdefghij1234567890"
    payload["task"]["owner_email"] = "owner@private.example.com"
    decision = _decision(
        "adopt",
        binding_status="current",
        note="PRIVATE_DECISION_NOTE from reviewer@secret.example.com",
        decided_by="owner@secret.example.com",
        conduct={"examples": ["PRIVATE_CONDUCT_EXAMPLE"]},
    )

    published = gh.publish(payload, decision=decision)
    assert published.status == "created" and published.conclusion == "success"
    raw_sent = b"".join(w.content for w in gh.writes()).decode("utf-8")
    for forbidden in (
        "SECRET_SYSTEM_PROMPT_TEXT",
        "SECRET_TARGET_PROMPT",
        "PRIVATE_ROW_INPUT",
        "PRIVATE_ROW_OUTPUT",
        "PRIVATE_CMP_INPUT",
        "PRIVATE_CMP_OUTPUT",
        "PRIVATE_TRACE_QUOTE",
        "PRIVATE_DECISION_NOTE",
        "PRIVATE_CONDUCT_EXAMPLE",
        "alice.reviewer@private.example.com",
        "bob@corp.example.com",
        "owner@private.example.com",
        "reviewer@secret.example.com",
        "owner@secret.example.com",
        "AKIA1234567890ABCDEF",
        "sk-proj-supersecret1234567890",
        "humax_live_abc123secret",
        "fcg_grantsecret999",
        "ghp_1234567890abcdefghij1234567890",
        "secret_header_token_123456",
        priv_marker,
    ):
        assert forbidden not in raw_sent, f"Leaked forbidden content: {forbidden}"
    assert "redacted" in json.loads(gh.writes()[-1].content)["output"]["summary"]


def test_repository_token_in_report_or_details_url_is_refused_before_network():
    gh = GitHubChecks()
    payload = _result(exit_code=3, reason=f"Leaked {TOKEN} here", include_task=False)
    res = gh.publish(payload)
    assert res.status == "failed" and not gh.calls and TOKEN not in (res.error or "")

    # Credential-bearing details_url is omitted rather than sent.
    clean = _result(exit_code=0, task_verdict=_signed_verdict(status="meets"), link="https://user:secret@workbench.test/?token=abc")
    res2 = gh.publish(clean)
    assert res2.status == "created"
    sent = json.loads(gh.writes()[0].content)
    assert "details_url" not in sent and "secret" not in json.dumps(sent)


@pytest.mark.parametrize(
    "gh_token",
    [
        "ghp_1234567890abcdefghij1234567890",
        "gho_1234567890abcdefghij1234567890",
        "ghu_1234567890abcdefghij1234567890",
        "ghs_1234567890abcdefghij1234567890",
        "ghr_1234567890abcdefghij1234567890",
        "github_pat_11ABCDEF_secretTokenValue99",
        "GHS_UPPERCASE_TOKEN_1234567890123456",
    ],
)
def test_github_token_is_refused_on_humax_os_endpoints_before_network(gh_token):
    calls: list[httpx.Request] = []
    with pytest.raises(HumaxError) as build_err:
        build("my-agent", gh_token, "https://humax.test")
    assert build_err.value.code == "github_token_refused" and gh_token not in str(build_err.value)

    with pytest.raises(HumaxError) as client_err:
        Client(
            Config("my-agent", gh_token, "https://humax.test", "https://humax.test"),
            transport=httpx.MockTransport(lambda req: calls.append(req)),
        )
    assert client_err.value.code == "github_token_refused" and calls == []


def test_github_token_env_value_is_refused_as_humax_api_key(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "opaque_actions_token_value")
    with pytest.raises(HumaxError) as err:
        build("my-agent", "opaque_actions_token_value", "https://humax.test")
    assert err.value.code == "github_token_refused"


# ── 4. Client.pr_decision() Unit Tests ─────────────────────────────────────


def test_client_pr_decision_queries_endpoint_with_validated_params():
    seen: list[httpx.Request] = []
    expected = _decision("adopt", binding_status="current")

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=expected)

    c = Client(Config("my-agent", "humax_live_key", "https://humax.test", "https://humax.test"), transport=httpx.MockTransport(handler))
    try:
        assert c.pr_decision(TASK_ID, commit_sha=SHA40) == expected
        assert c.pr_decision(TASK_ID, commit_sha=SHA64) == expected
        assert c.pr_decision(TASK_ID, experiment_id=EXP_ID) == expected
        assert c.pr_decision(TASK_ID, commit_sha=SHA40, experiment_id=EXP_ID) == expected
    finally:
        c.close()

    assert [r.url.path for r in seen] == [f"/v1/agent-tasks/{TASK_ID}/pr-decision"] * 4
    assert [dict(r.url.params) for r in seen] == [
        {"commit_sha": SHA40},
        {"commit_sha": SHA64},
        {"experiment_id": EXP_ID},
        {"commit_sha": SHA40, "experiment_id": EXP_ID},
    ]


@pytest.mark.parametrize(
    "task_id,kwargs",
    [
        ("not-a-uuid", {"commit_sha": SHA40}),
        (TASK_ID, {}),
        (TASK_ID, {"commit_sha": "a" * 39}),
        (TASK_ID, {"commit_sha": "a" * 65}),
        (TASK_ID, {"commit_sha": "g" * 40}),
        (TASK_ID, {"experiment_id": "not-a-uuid"}),
    ],
)
def test_client_pr_decision_rejects_invalid_arguments_before_network(task_id, kwargs):
    seen: list[httpx.Request] = []
    c = Client(Config("my-agent", "humax_live_key", "https://humax.test", "https://humax.test"), transport=httpx.MockTransport(lambda req: seen.append(req)))
    try:
        with pytest.raises(HumaxError):
            c.pr_decision(task_id, **kwargs)
        assert seen == []
    finally:
        c.close()


def test_client_pr_decision_propagates_api_errors_and_rejects_non_dict_json():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("commit_sha") == SHA40:
            return httpx.Response(404, json={"detail": {"code": "not_found", "message": "Task not found.", "fix": "Check task_id."}})
        return httpx.Response(200, json=["not", "a", "dict"])

    c = Client(Config("my-agent", "humax_live_key", "https://humax.test", "https://humax.test"), transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(HumaxError) as err404:
            c.pr_decision(TASK_ID, commit_sha=SHA40)
        assert err404.value.status == 404 and err404.value.code == "not_found"

        with pytest.raises(HumaxError) as bad_json:
            c.pr_decision(TASK_ID, commit_sha=SHA64)
        assert bad_json.value.code == "invalid_response"
    finally:
        c.close()


def test_public_exports_match_aq_sdk_alias():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import aq_sdk
        for name in ("CheckRunResult", "DEFAULT_CHECK_APP_ID", "PrCheckState", "publish_check_run", "resolve_pr_check_state"):
            assert name in humax_sdk.__all__
            assert hasattr(humax_sdk, name)
            assert getattr(aq_sdk, name) is getattr(humax_sdk, name)


# ── 5. Round 1 Review Regression Tests (Findings 1–10) ─────────────────────


def test_r1_f1_sync_pending_and_prior_must_pass_preserve_existing_summary():
    # (a) Syncing with prior_must_pass_failed=True MUST NOT overwrite rich must-pass report
    gh_mp = GitHubChecks()
    signed = _result(
        exit_code=1,
        cmp=comparison("improvement"),
        task_verdict=_signed_verdict(status="below", thresholds=[_must_pass_threshold(failures=1, cases=30, bound=0.143234)]),
    )
    assert gh_mp.publish(signed).status == "created"
    original_summary = gh_mp.check_runs[0]["output"]["summary"]
    synced_mp = gh_mp.publish(None, experiment_id=EXP_ID, decision=_decision("adopt", binding_status="current"), prior_must_pass_failed=True)
    assert synced_mp.status == "unchanged" and synced_mp.conclusion == "failure" and len(gh_mp.writes()) == 1
    assert gh_mp.check_runs[0]["output"]["summary"] == original_summary

    # (b) Syncing pending with no decision does ZERO writes and preserves summary
    gh = GitHubChecks()
    practice = _result(
        exit_code=3,
        cmp=comparison("improvement"),
        task_verdict=_signed_verdict(status="unknown", acceptance_reason="held_out_required"),
    )
    assert gh.publish(practice).status == "created"
    initial_summary = gh.check_runs[0]["output"]["summary"]
    for dec in (None, _decision(None)):
        noop = gh.publish(None, experiment_id=EXP_ID, decision=dec)
        assert noop.status == "unchanged" and noop.check_status == "in_progress" and noop.conclusion is None
    assert len(gh.writes()) == 1 and gh.check_runs[0]["output"]["summary"] == initial_summary

    # (c) Syncing pending with defer / stale adopt preserves existing eval body and Compare link, and is idempotent
    for dec_kind, binding in (("defer", "legacy_unbound"), ("adopt", "stale"), ("keep_current", "stale")):
        res = gh.publish(None, experiment_id=EXP_ID, decision=_decision(dec_kind, binding_status=binding))
        assert res.status == "updated" and res.check_status == "in_progress" and res.conclusion is None
        updated_summary = gh.check_runs[0]["output"]["summary"]
        assert "matched rows" in updated_summary and LINK in updated_summary and "## Humax OS evaluation" in updated_summary
        # Repeating same decision is unchanged (idempotent, no duplicated headers)
        writes_before = len(gh.writes())
        again = gh.publish(None, experiment_id=EXP_ID, decision=_decision(dec_kind, binding_status=binding))
        assert again.status == "unchanged" and len(gh.writes()) == writes_before


@pytest.mark.parametrize(
    "case",
    ["task_ok_but_unjudged", "not_run", "rows_not_run", "missing_rows_ok", "base_not_completed", "base_scorer_error", "no_compared_scorer", "missing_slice_dims"],
)
def test_r1_f2_unjudged_and_incomplete_runs_with_task_verdict_fail_as_run_error(case):
    exp = _exp()
    cmp = comparison("improvement")
    tv = _signed_verdict(status="unknown", acceptance_reason="held_out_required")
    code = 3
    if case == "task_ok_but_unjudged":
        tv = _signed_verdict(status="meets")
    elif case == "not_run":
        exp["summary"]["not_run"] = 1
    elif case == "rows_not_run":
        exp["summary"]["rows_not_run"] = 1
    elif case == "missing_rows_ok":
        exp["summary"].pop("rows")
        exp["summary"].pop("ok")
    elif case == "base_not_completed":
        cmp["base"]["status"] = "failed"
    elif case == "base_scorer_error":
        cmp["base"]["summary"]["scorers"][0]["errors"] = 1
    elif case == "no_compared_scorer":
        cmp["scorers"][0]["status"] = "skipped"
    elif case == "missing_slice_dims":
        cmp["slice_compare"] = {"slice_metadata_status": "valid", "missing_dimensions": ["language"]}
    state = resolve_pr_check_state(_result(exit_code=code, exp=exp, cmp=cmp, task_verdict=tv))
    assert state.status == "completed" and state.conclusion == "failure" and state.category == "run_error" and state.must_pass_failed is False


def test_r1_f3_token_in_check_key_refuses_before_any_get_or_post_network_call():
    gh = GitHubChecks()
    res = gh.publish(_result(exit_code=0, task_verdict=_signed_verdict(status="meets")), check_key=TOKEN)
    assert res.status == "failed" and not gh.calls and TOKEN not in (res.error or "")


@pytest.mark.parametrize("case", ["crashed_exp", "usage_exit", "not_evaluable", "wrong_exp_id", "bad_bar_version"])
def test_r1_f4_structural_errors_take_precedence_over_must_pass(case):
    exp = _exp(status="failed" if case == "crashed_exp" else "completed")
    tv = _signed_verdict(
        status="not_evaluable" if case == "not_evaluable" else "below",
        thresholds=[_must_pass_threshold(failures=1, cases=10)],
    )
    if case == "wrong_exp_id":
        tv["experiment_id"] = "99999999-0000-0000-0000-000000000000"
    elif case == "bad_bar_version":
        tv["bar_version"] = 0
    res = _result(exit_code=2 if case == "usage_exit" else 3, exp=exp, task_verdict=tv)
    state = resolve_pr_check_state(res)
    assert state.status == "completed" and state.conclusion == "failure" and state.category == "run_error" and state.must_pass_failed is False


@pytest.mark.parametrize("flag", ["purpose", "pass_rate_hidden"])
def test_r1_f5_judge_labels_hidden_pass_rates_never_leak_and_resolve_as_run_error(flag):
    gh = GitHubChecks()
    exp = _exp()
    exp["summary"]["scorers"][0].update(mean=0.91, pass_rate=0.91)
    if flag == "purpose":
        exp["purpose"] = "judge_labels"
    else:
        exp["pass_rate_hidden"] = True
    payload = _result(exit_code=0, exp=exp, include_task=False)
    state = resolve_pr_check_state(payload)
    assert state.status == "completed" and state.conclusion == "failure" and state.category == "run_error"

    published = gh.publish(payload)
    assert published.status == "created" and published.conclusion == "failure"
    raw = gh.writes()[0].content.decode("utf-8")
    assert "91%" not in raw and "0.91" not in raw and "pass rate hidden" in raw


def test_r1_f6_partial_errored_and_malformed_reports_never_crash_with_unhandled_keyerror():
    # Errored partial report missing experiment['name'] publishes clean completed/failure without crashing
    gh = GitHubChecks()
    partial_err = {"exit_code": 3, "experiment": {"id": EXP_ID, "status": "failed"}, "link": LINK}
    res = gh.publish(partial_err)
    assert res.status == "created" and res.check_status == "completed" and res.conclusion == "failure"
    assert LINK in json.loads(gh.writes()[0].content)["output"]["summary"]

    # Malformed non-run-error report (missing base in compare) fails closed as CheckRunResult(status='failed')
    gh2 = GitHubChecks()
    bad_cmp = _result(exit_code=0, cmp={"matched_rows": 3, "verdict": "improvement", "scorers": [{"status": "compared"}]}, task_verdict=_signed_verdict(status="meets"))
    res2 = gh2.publish(bad_cmp)
    assert res2.status == "failed" and not gh2.calls


def test_r1_f7_experiment_target_commit_sha_mismatch_refuses_before_network():
    gh = GitHubChecks()
    exp = _exp(target={"kind": "sdk", "commit_sha": "b" * 40})
    res = gh.publish(_result(exit_code=0, exp=exp, task_verdict=_signed_verdict(status="meets")))
    assert res.status == "failed" and not gh.calls and "commit_sha" in (res.error or "")

    # Matching commit_sha (case-insensitive) succeeds
    exp_ok = _exp(target={"kind": "sdk", "commit_sha": SHA40.upper()})
    res_ok = gh.publish(_result(exit_code=0, exp=exp_ok, task_verdict=_signed_verdict(status="meets")))
    assert res_ok.status == "created"


@pytest.mark.parametrize(
    "bad_key",
    [
        " ghp_1234567890abcdefghij1234567890 ",
        "\tgithub_pat_11ABCDEF_secretTokenValue99\n",
        "humax_live_abc\r\nX-Injected: 1",
    ],
)
def test_r1_f8_check_humax_api_key_rejects_whitespace_padded_github_tokens_and_crlf(bad_key):
    with pytest.raises(HumaxError):
        build("my-agent", bad_key, "https://humax.test")
    with pytest.raises(HumaxError):
        Client(Config("my-agent", bad_key, "https://humax.test", "https://humax.test"))


def test_r1_f8_whitespace_padded_github_token_env_refused(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "  opaque_actions_token  ")
    with pytest.raises(HumaxError) as err:
        build("my-agent", " opaque_actions_token ", "https://humax.test")
    assert err.value.code == "github_token_refused"


def test_r1_f9_direct_passing_post_verifies_app_ownership_via_non_passing_probe_first():
    # Wrong app on direct Adopt POST: probe POST is non-passing (in_progress), NEVER completed/success!
    gh_bad = GitHubChecks(app_id=DEFAULT_CHECK_APP_ID)
    gh_bad.response_app_id = 99999
    res_bad = gh_bad.publish(
        _result(exit_code=0, task_verdict=_signed_verdict(status="meets")),
        decision=_decision("adopt", binding_status="current"),
    )
    assert res_bad.status == "failed" and "GitHub App" in (res_bad.error or "")
    assert len(gh_bad.writes()) == 1 and gh_bad.writes()[0].method == "POST"
    probe_sent = json.loads(gh_bad.writes()[0].content)
    assert probe_sent["status"] == "in_progress" and "conclusion" not in probe_sent
    assert all(r.get("conclusion") != "success" for r in gh_bad.check_runs)

    # Matching app on direct Adopt POST: probe POST (in_progress) -> verified -> PATCH (completed/success)
    gh_ok = GitHubChecks(app_id=DEFAULT_CHECK_APP_ID)
    res_ok = gh_ok.publish(
        _result(exit_code=0, task_verdict=_signed_verdict(status="meets")),
        decision=_decision("adopt", binding_status="current"),
    )
    assert res_ok.status == "created" and res_ok.check_status == "completed" and res_ok.conclusion == "success"
    assert [w.method for w in gh_ok.writes()] == ["POST", "PATCH"]
    assert json.loads(gh_ok.writes()[0].content)["status"] == "in_progress"
    assert json.loads(gh_ok.writes()[1].content)["conclusion"] == "success"


def test_r1_f10_http_check_request_count_is_preserved_without_leaking_request_details():
    gh = GitHubChecks()
    exp = _exp(
        target={"kind": "http", "budget_scope": "http_judges", "request_limit": 10},
        progress={
            "total": 3,
            "finished": 3,
            "http_check": {
                "requests": [
                    {"url": "https://private.internal/secret", "headers": {"Authorization": "Bearer secret_token_123456"}},
                    {"url": "https://private.internal/secret2"},
                    {"url": "https://private.internal/secret3"},
                ]
            },
        },
    )
    res = gh.publish(_result(exit_code=0, exp=exp, task_verdict=_signed_verdict(status="meets")))
    assert res.status == "created"
    summary = json.loads(gh.writes()[0].content)["output"]["summary"]
    assert "HTTP resource sends: 3 of 10." in summary
    assert "private.internal" not in summary and "secret_token_123456" not in summary


def test_the_check_summary_keeps_the_reason_a_verdict_is_below():
    verdict = {**_signed_verdict(status="below"), "too_few_questions": True}
    verdict["thresholds"][0]["too_few_questions"] = True
    kept = publisher._allowlist_result(_result(exit_code=1, task_verdict=verdict))["task_verdict"]
    assert kept["too_few_questions"] is True and kept["thresholds"][0]["too_few_questions"] is True
