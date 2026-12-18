"""Hardening tests for report formatting, gating, XML/Markdown escaping, and links."""
from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import SC1, comparison, experiment
from humax_sdk import publisher, report
from humax_sdk.config import Config
from humax_sdk.errors import HumaxError

RESULT = "c0000000-0000-0000-0000-000000000009"


class _Unstringifiable:
    def __str__(self) -> str:
        raise RuntimeError("cannot format")


def _cfg(ui_url: str = "https://ui.test") -> Config:
    return Config(project=None, api_key="k", endpoint="https://api.test", ui_url=ui_url)


def _valid_task_verdict(exp_id: str = RESULT, **over: Any) -> dict[str, Any]:
    verdict: dict[str, Any] = {
        "status": "meets",
        "bar_version": 1,
        "experiment_id": exp_id,
        "thresholds": [
            {
                "metric": "quality",
                "status": "meets",
                "observed": 0.9,
                "bound": 0.85,
                "value": 0.8,
                "cases": 10,
            }
        ],
        "requirements": [],
        "slices": [],
    }
    verdict.update(over)
    return verdict


def _valid_slice_compare(result: str = "regression") -> dict[str, Any]:
    return {
        "dimensions": ["language"],
        "missing_dimensions": [],
        "tested": 1,
        "comparisons": 1,
        "alpha_improvement": 0.025,
        "alpha_regression": 0.05,
        "min_difference": None,
        "discordance": 0.3,
        "discordance_source": "default",
        "slice_metadata_status": "valid",
        "verdict": result,
        "slices": [
            {
                "dimension": "language",
                "value": "en",
                "rows": 20,
                "result": result,
                "driven_by": [SC1] if result == "regression" else [],
                "scorers": [
                    {
                        "scorer_id": SC1,
                        "name": "Quality",
                        "status": "compared",
                        "verdict": result,
                        "improved": 0,
                        "regressed": 10 if result == "regression" else 0,
                        "unchanged": 10,
                    }
                ],
            }
        ],
    }


def _replay_run(verdict: str = "improvement", **over: Any) -> dict[str, Any]:
    run: dict[str, Any] = {
        "id": "rep-1",
        "agent_id": "agent-1",
        "status": "completed",
        "verdict": verdict,
        "sample_size": 10,
        "summary": {
            "paired_n": 10,
            "total_traces": 10,
            "baseline_pass_rate": 0.8,
            "candidate_pass_rate": 0.9,
            "baseline_wilson": [0.5, 0.95],
            "candidate_wilson": [0.6, 0.99],
            "diff_estimate": 0.1,
            "diff_ci_low": -0.05,
            "diff_ci_high": 0.25,
            "mcnemar_mid_p": 0.5,
            "diverged_count": 0,
            "gray_zone_verified_count": 0,
        },
    }
    run.update(over)
    return run


# ── Link percent-encoding and input guards ───────────────────────────────────


def test_link_percent_encodes_identifiers() -> None:
    cfg = _cfg()
    exp = experiment("cand/1?a=1&b=2#frag", "cand", agent_id="ag/ent 1?x=2#top")
    assert report.link(cfg, exp, "base/1&k=v#h") == (
        "https://ui.test/#/agents/ag%2Fent%201%3Fx%3D2%23top/compare"
        "?base=base%2F1%26k%3Dv%23h&candidate=cand%2F1%3Fa%3D1%26b%3D2%23frag"
    )
    assert report.link(cfg, exp, None) == (
        "https://ui.test/#/agents/ag%2Fent%201%3Fx%3D2%23top/experiments"
        "/cand%2F1%3Fa%3D1%26b%3D2%23frag"
    )
    assert report.link(cfg, exp, "") == (
        "https://ui.test/#/agents/ag%2Fent%201%3Fx%3D2%23top/experiments"
        "/cand%2F1%3Fa%3D1%26b%3D2%23frag"
    )
    special = experiment("id'()!%20*", "cand", agent_id="a'b(c)")
    url = report.link(cfg, special, "x/y%z")
    assert url == (
        "https://ui.test/#/agents/a%27b%28c%29/compare"
        "?base=x%2Fy%25z&candidate=id%27%28%29%21%2520%2A"
    )


@pytest.mark.parametrize(
    "config,candidate,base_id",
    [
        (None, experiment("cand", "cand"), None),
        (SimpleNamespace(ui_url=123), experiment("cand", "cand"), None),
        (_cfg("javascript:void(0)"), experiment("cand", "cand"), None),
        (_cfg("https://ui.test/?"), experiment("cand", "cand"), None),
        (_cfg("https://ui.test/#"), experiment("cand", "cand"), None),
        (_cfg("https://bad host.test"), experiment("cand", "cand"), None),
        (_cfg("https://ui.test:bad"), experiment("cand", "cand"), None),
        (_cfg(), None, None),
        (_cfg(), "not-a-dict", None),
        (_cfg(), experiment("", "empty"), None),
        (_cfg(), {"agent_id": "a1"}, None),
        (_cfg(), experiment("cand", "cand", agent_id=""), None),
        (_cfg(), experiment("cand", "cand", agent_id=123), None),
        (_cfg(), experiment(123, "cand"), None),  # type: ignore[arg-type]
        (_cfg(), experiment("cand", "cand"), 123),
        (_cfg(), experiment("cand", "cand"), True),
        (_cfg(), experiment("cand\ud800", "cand"), None),
        (_cfg(), experiment("cand", "cand", agent_id="ag\udc00"), None),
        (_cfg(), experiment("cand", "cand"), "base\ud800"),
    ],
)
def test_link_returns_none_for_invalid_or_surrogate_inputs(
    config: Any, candidate: Any, base_id: Any
) -> None:
    assert report.link(config, candidate, base_id) is None


# ── XML 1.0 sanitization ─────────────────────────────────────────────────────


def test_xml_safe_strips_illegal_chars_and_surrogates_and_keeps_valid_unicode() -> None:
    dirty = "ok\x00\x01\x08\t\n\x0b\x0c\r\x0e\x1f\ufffe\uffffa\ud800b\udc00c\U0001f600"
    cleaned = report._xml_safe(dirty)
    assert cleaned == "ok\t\n\rabc\U0001f600"
    assert report._xml_safe(None) == ""
    assert report._xml_safe(_Unstringifiable()) == "[unstringifiable]"
    assert "[redacted]" in report._xml_safe("Bearer " + "x" * 20)
    assert len(report._xml_safe("a" * 600, limit=50)) == 50


def test_junit_xml_sanitizes_and_escapes_all_fields() -> None:
    dirty = "ok\x00\x01\x08\t\n\x0b\x0c\r\x0e\x1f\ufffe\uffffa\ud800b\udc00c\U0001f600<&>\"']]>end"
    xml = report.junit_xml(
        {
            "exit_code": report.UNJUDGED,
            "task": {"id": "t\x00\ud800id", "name": dirty},
            "reason": f"why\x07{dirty}",
            "task_verdict": {
                "status": "unknown",
                "bar_version": 1,
                "experiment_id": "e",
                "thresholds": [{"metric": "quality", "scorer": dirty, "status": "unknown", "reason": dirty}],
                "requirements": [{"code": "r\x001", "status": "unknown", "issue": dirty}],
                "adopt_waits_for": [{"name": "j\ud8001", "reason": dirty}],
                "slices": [{"dimension": "d\x00", "value": "v\uffff", "status": "unknown", "reason": dirty}],
            },
        }
    )
    assert xml.startswith('<?xml version="1.0" encoding="UTF-8"?>')
    assert not any(ch in xml for ch in "\x00\x01\x08\x0b\x0c\x0e\x1f\ufffe\uffff\ud800\udc00")
    assert "ok\t\n\rabc\U0001f600&lt;&amp;&gt;&quot;&apos;]]&gt;end" in xml
    encoded = xml.encode("utf-8")
    root = ET.fromstring(encoded)
    assert root.tag == "testsuites"


def test_render_junit_and_pr_replay_junit_xml_produce_valid_xml() -> None:
    raw_xml = report._render_junit(
        "root\x00\ud800",
        "suite\x07&'\"",
        "cls\ufffe<>",
        [("case\x00\U0001f600", "failure", "type\x1f'", "msg\udc00<&>\"'")],
    )
    assert "&apos;" in raw_xml and "&quot;" in raw_xml
    root = ET.fromstring(raw_xml.encode("utf-8"))
    assert root.attrib["name"] == "root"

    run = _replay_run(
        "error",
        agent_id="ag\x00\ud8001",
        status="failed",
        summary={
            "reason": "bad\x00\uffff<&>\"'\ud800reason",
            "diverged_tools": "not-a-list",
            "new_failure_clusters": [
                None,
                {
                    "title": "cl\x00\udc00\U0001f600",
                    "failure_class": "fc\x07",
                    "trace_ids": "not-a-list",
                    "citations": [{"trace_id": "tr\x001", "quote": "q\x00\ufffe"}],
                },
            ],
        },
    )
    replay_xml = report.pr_replay_junit_xml(run, include_quotes=True)
    assert not any(ch in replay_xml for ch in "\x00\x07\ufffe\uffff\ud800\udc00")
    parsed = ET.fromstring(replay_xml.encode("utf-8"))
    assert parsed.tag == "testsuites"
    assert "n,o,t,-,a" not in replay_xml


# ── Markdown escaping ────────────────────────────────────────────────────────


def test_markdown_strips_ansi_escapes_tilde_and_normalizes_newlines() -> None:
    ansi = (
        "\x1b[31mred\x1b[0m "
        "\x1b]0;win\x07"
        "\x1b]8;;https://example.test\x1b\\link\x1b]8;;\x1b\\"
        "\x1bM \x1b~~strike~~ a\r\nb\rc\nd"
    )
    escaped = report._markdown(ansi)
    assert "\x1b" not in escaped
    assert "\r" not in escaped
    assert "\n" not in escaped
    assert escaped == "red link \\~\\~strike\\~\\~ a b c d"

    # Existing escaping preserved.
    assert report._markdown("a|b`c`") == "a\\|b\\`c\\`"
    assert report._markdown(_Unstringifiable()) == "\\[unstringifiable\\]"
    assert report._markdown(None) == "None"

    # _md_safe strips ANSI before truncating and escapes tilde.
    safe = report._md_safe("\x1b[31m" + "hello ~~world~~" + "\x1b[0m", limit=120)
    assert "\x1b" not in safe and "\\~\\~world\\~\\~" in safe
    assert report._md_safe(_Unstringifiable()) == "\\[unstringifiable\\]"

    # pr_summary integration.
    md = report.pr_summary(
        {
            "exit_code": report.OK,
            "experiment": experiment("e", ansi),
            "reason": "~~~fence~~~",
        }
    )
    assert "\x1b" not in md and "\r" not in md
    assert "red link \\~\\~strike\\~\\~ a b c d" in md
    assert "\\~\\~\\~fence\\~\\~\\~" in md


def test_markdown_ansi_stripping_is_linear_on_unterminated_sequences() -> None:
    payload = "\x1b]" * 5000 + "\x1b[123;" * 5000
    start = time.monotonic()
    out = report._markdown(payload)
    elapsed = time.monotonic() - start
    assert "\x1b" not in out
    assert elapsed < 1.0


# ── Malformed rendering inputs ───────────────────────────────────────────────


def test_summary_lines_handles_malformed_fields_and_non_finite_numbers() -> None:
    bad_exp: dict[str, Any] = {
        "id": _Unstringifiable(),
        "name": _Unstringifiable(),
        "status": "completed",
        "summary": {
            "rows": float("nan"),
            "attempts": float("inf"),
            "target_errors": "2",
            "timeouts": 1,
            "scorers": [
                None,
                42,
                {"scorer_id": "s1", "name": "S1", "mean": "0.5", "pass_rate": 1e308, "errors": float("nan")},
                {"scorer_id": "s2", "name": _Unstringifiable(), "mean": float("nan"), "pass_rate": float("inf")},
                {"scorer_id": "s3", "name": "S3", "mean": True, "pass_rate": -math.inf, "not_applicable": float("inf")},
            ],
        },
        "target": {"kind": "http", "budget_scope": "http_judges", "request_limit": "bad", "commit_sha": 999},
        "progress": "bad",
    }
    text = "\n".join(report.summary_lines(bad_exp))
    assert "nan" not in text.lower() and "inf" not in text.lower()
    assert "mean unknown" in text
    assert "? rows, ? attempts, unknown task errors." in text
    assert "21" not in text
    assert "0 of unknown" in text
    assert report.summary_lines({"id": "e", "summary": {"scorers": "bad"}})
    assert report.summary_lines(None)  # type: ignore[arg-type]


def test_compare_lines_handles_malformed_fields_and_non_finite_numbers() -> None:
    bad_cmp: dict[str, Any] = {
        "base": None,
        "candidate": None,
        "matched_rows": float("nan"),
        "verdict": ["unhashable"],
        "decision": 123,
        "note": {"nested": True},
        "scorers": [
            None,
            {
                "scorer_id": "s1",
                "name": _Unstringifiable(),
                "status": "compared",
                "base_mean": "0.5",
                "candidate_mean": float("nan"),
                "difference": float("inf"),
                "improved": float("nan"),
                "regressed": float("inf"),
                "unchanged": float("nan"),
                "excluded": -math.inf,
                "verdict": {"unhashable": True},
            },
        ],
    }
    text = "\n".join(report.compare_lines(bad_cmp))
    assert "nan" not in text.lower() and "inf" not in text.lower()
    assert "unknown to unknown (unknown)" in text
    assert "unknown rows" in text
    assert report.compare_lines({"base": None, "candidate": None, "scorers": "bad"})
    assert report.compare_lines({})
    assert report.compare_lines(None) == ["Comparison unavailable."]  # type: ignore[arg-type]


def test_task_lines_handles_malformed_fields_and_must_pass_counters() -> None:
    u = _Unstringifiable()
    verdict: dict[str, Any] = {
        "status": u,
        "bar_version": float("nan"),
        "experiment_id": "e",
        "slice_metadata_status": u,
        "acceptance_reason": 123,
        "worst_slice": {"dimension": u, "value": u, "status": u},
        "thresholds": [
            None,
            {"metric": ["unhashable"], "status": "unknown"},
            {
                "metric": "quality",
                "status": "unknown",
                "observed": 1e308,
                "bound": float("nan"),
                "value": float("inf"),
                "cases": float("nan"),
                "reason": 42,
            },
            {
                "metric": "cost_per_row_usd",
                "status": "unknown",
                "observed": 1e308,
                "value": 0.1,
                "bound": 1e308,
                "cost_is_lower_bound": True,
                "resource_bound": {"eligible": True, "cost_ceiling_usd": "0.2", "cost_scopes": "model_tokens"},
            },
            {
                "metric": "must_pass",
                "category": u,
                "scorer": u,
                "failures": "bad",
                "cases": float("nan"),
                "bound": 1e308,
                "unresolved": float("inf"),
                "uncategorized_cases": "NaN",
                "undeclared_category_cases": u,
                "must_pass_status": u,
                "paired_quality_status": u,
                "status": u,
            },
        ],
        "requirements": [None, {"code": u, "status": "unknown"}],
        "adopt_waits_for": [None, {"name": u, "reason": u}],
        "slices": [None, {"dimension": "d", "value": u, "status": "unknown", "cases": float("nan"), "reason": u}],
    }
    text = "\n".join(report.task_lines({"id": "t1", "name": u}, verdict))
    assert "nan" not in text.lower() and "inf" not in text.lower()
    assert "model usage the agent itself reported" not in text
    assert report.task_lines(None, {"thresholds": "bad", "requirements": "bad", "slices": "bad"})  # type: ignore[arg-type]


def test_slice_lines_and_development_lines_and_pr_summary_handle_malformed_inputs() -> None:
    bad_slice_cmp: dict[str, Any] = {
        "scorers": "bad",
        "slice_compare": {
            "dimensions": ["language"],
            "missing_dimensions": "language",
            "discordance": 1e308,
            "tested": float("nan"),
            "comparisons": float("inf"),
            "slices": [
                None,
                {
                    "dimension": "language",
                    "value": "en",
                    "rows": float("nan"),
                    "clusters": float("inf"),
                    "result": "regression",
                    "driven_by": "not-a-list",
                    "scorers": "bad",
                },
            ],
        },
    }
    slice_text = "\n".join(report.slice_lines(bad_slice_cmp, ["language"]))
    assert "nan" not in slice_text.lower() and "inf" not in slice_text.lower()
    assert "an unknown share" in slice_text
    assert "l: no compared row" not in slice_text
    assert report.slice_lines(None, [_Unstringifiable()])[0].startswith("Slice rule:")  # type: ignore[list-item]
    assert report.slice_lines(None, "language")[0].startswith("Slice rule:")  # type: ignore[arg-type]

    for bad_missing in (b"lang", {"lang": 1}, 42):
        out = "\n".join(
            report.slice_lines({"slice_compare": {"missing_dimensions": bad_missing, "slices": []}}, ["lang"])
        )
        assert "no compared row" not in out

    assert report.development_lines(None)  # type: ignore[arg-type]
    assert report.development_lines({"compare": "bad"})
    assert report.development_lines({"compare": {"verdict": ["unhashable"]}})

    assert report.pr_summary(None) == "## Humax OS evaluation\n\nResult: not judged.\n"  # type: ignore[arg-type]
    md = report.pr_summary(
        {
            "exit_code": report.OK,
            "experiment": {"id": "e", "name": "ok", "status": "completed", "target": {"commit_sha": 999}},
            "compare": {"base": None, "verdict": ["unhashable"], "scorers": "bad"},
            "task": {"id": "t", "name": 123},
            "task_verdict": "bad",
            "slice_rule": "bad",
            "reason": {"not": "string"},
            "link": "https://ui.test/\ud800",
        }
    )
    assert "Caller-declared commit:" not in md
    assert "Open evaluation" not in md
    assert "Result: Improvement." in report.pr_summary({"exit_code": report.OK, "compare": {"verdict": "improvement"}})

    replay_md = report.pr_replay_summary(
        _replay_run(
            "improvement",
            summary={
                "baseline_pass_rate": 1e308,
                "baseline_wilson": [1e308, 1e308],
                "candidate_pass_rate": 0.5,
                "candidate_wilson": [0.2, 1e308],
                "diff_estimate": 1e308,
                "diff_ci_low": -1e308,
                "diff_ci_high": 1e308,
                "diverged_tools": "not-a-list",
                "new_failure_clusters": "not-a-list",
            },
        )
    )
    assert "inf%" not in replay_md.lower() and "inf pp" not in replay_md.lower()
    assert report.pr_replay_link(None, _replay_run()) is None  # type: ignore[arg-type]
    assert report.pr_replay_link(_cfg(), None) is None  # type: ignore[arg-type]
    assert report.pr_replay_comment_marker(_Unstringifiable())  # type: ignore[arg-type]
    assert report.pr_replay_lines(None)  # type: ignore[arg-type]

    assert ET.fromstring(report.junit_xml(None).encode("utf-8")).attrib["errors"] == "1"  # type: ignore[arg-type]
    bad_xml = report.junit_xml(
        {
            "exit_code": report.UNJUDGED,
            "task": {"id": None, "name": 123},
            "experiment": {"id": "exp-id", "name": "exp-name"},
            "task_verdict": {
                "status": "meets",
                "bar_version": float("nan"),
                "thresholds": [
                    None,
                    {
                        "metric": "must_pass",
                        "status": "meets",
                        "failures": False,
                        "must_pass_status": "meets",
                        "paired_quality_status": "meets",
                        "observed": float("nan"),
                    },
                ],
                "requirements": "bad",
                "adopt_waits_for": "bad",
                "slices": "bad",
            },
            "reason": {"not": "string"},
        }
    )
    assert "nan" not in bad_xml.lower() and "inf" not in bad_xml.lower()
    assert 'name="exp-name"' in bad_xml
    assert ET.fromstring(bad_xml.encode("utf-8")).attrib["errors"] == "1"


# ── Fail-closed gating semantics ─────────────────────────────────────────────


def test_outcome_fails_closed_on_malformed_entries_and_preserves_regression() -> None:
    def base_exp() -> dict[str, Any]:
        return experiment(RESULT, "cand")

    def base_cmp() -> dict[str, Any]:
        return comparison("no_clear_difference")

    assert report.outcome(None, None, None, compare_wanted=False, fail_on=None)[0] == report.UNJUDGED  # type: ignore[arg-type]

    unstr_exp = {**base_exp(), "status": _Unstringifiable(), "stop_reason": _Unstringifiable()}
    assert report.outcome(unstr_exp, None, None, compare_wanted=False, fail_on=None)[0] == report.UNJUDGED

    bad_cases: list[tuple[dict[str, Any], Any]] = [
        ({**base_exp(), "scorers": None}, base_cmp()),
        ({**base_exp(), "scorers": [None]}, base_cmp()),
        ({**base_exp(), "scorers": [{"id": "", "name": "x"}]}, base_cmp()),
        ({**base_exp(), "scorers": [{"id": 123, "name": "x"}]}, base_cmp()),
        ({**base_exp(), "summary": {**base_exp()["summary"], "scorers": "bad"}}, base_cmp()),
        ({**base_exp(), "summary": {**base_exp()["summary"], "scorers": [None]}}, base_cmp()),
        (base_exp(), "bad"),
        (base_exp(), {**base_cmp(), "scorers": None}),
        (base_exp(), {**base_cmp(), "scorers": [None]}),
        (base_exp(), {**base_cmp(), "base": None}),
        (
            base_exp(),
            {**base_cmp(), "base": {**base_cmp()["base"], "summary": {**base_cmp()["base"]["summary"], "scorers": [None]}}},
        ),
    ]
    for exp_item, cmp_item in bad_cases:
        assert report.outcome(exp_item, cmp_item, None, compare_wanted=True, fail_on="regression")[0] == report.UNJUDGED

    for field in ("errors", "pending"):
        e = deepcopy(base_exp())
        e["summary"]["scorers"][0][field] = False
        assert report.outcome(e, base_cmp(), None, compare_wanted=True, fail_on="regression")[0] == report.UNJUDGED

    for bad_mean in ("0.5", float("nan"), float("inf"), True, None):
        c = deepcopy(base_cmp())
        c["scorers"][0]["base_mean"] = bad_mean
        assert report.outcome(base_exp(), c, None, compare_wanted=True, fail_on="regression")[0] == report.UNJUDGED

    # Regression verdict must stay REGRESSION even with malformed driven_by.
    reg_cmp = comparison("regression")
    reg_cmp["driven_by"] = "not-a-list"
    assert report.outcome(base_exp(), reg_cmp, None, compare_wanted=True, fail_on="regression") == (
        report.REGRESSION,
        "Regression on a scorer.",
    )
    reg_cmp2 = comparison("regression")
    reg_cmp2["driven_by"] = [{"unhashable": True}, _Unstringifiable()]
    assert report.outcome(base_exp(), reg_cmp2, None, compare_wanted=True, fail_on="regression")[0] == report.REGRESSION


def test_task_development_and_slice_outcomes_fail_closed() -> None:
    exp = experiment(RESULT, "cand")
    assert report.task_outcome(None, None)[0] == report.UNJUDGED  # type: ignore[arg-type]
    assert report.task_outcome({"id": None}, _valid_task_verdict(exp_id=None))[0] == report.UNJUDGED  # type: ignore[arg-type]
    assert report.task_outcome(exp, _valid_task_verdict(adopt_waits_for=[None]))[0] == report.UNJUDGED
    assert report.task_outcome(exp, _valid_task_verdict(thresholds=[None]))[0] == report.UNJUDGED
    assert report.task_outcome(exp, _valid_task_verdict(requirements=[None]))[0] == report.UNJUDGED
    assert report.task_outcome(exp, _valid_task_verdict(slices=[None]))[0] == report.UNJUDGED

    for bad_failures in (False, 0.0, float("nan"), "0", None):
        verdict = _valid_task_verdict(
            thresholds=[
                {
                    "metric": "must_pass",
                    "status": "meets",
                    "failures": bad_failures,
                    "must_pass_status": "meets",
                    "paired_quality_status": "meets",
                }
            ]
        )
        assert report.task_outcome(exp, verdict)[0] == report.UNJUDGED

    for extra in ({"cases": float("nan")}, {"cases": 0}, {"unresolved": float("inf")}, {"uncategorized_cases": "0"}):
        verdict = _valid_task_verdict(
            thresholds=[
                {
                    "metric": "must_pass",
                    "status": "meets",
                    "failures": 0,
                    "must_pass_status": "meets",
                    "paired_quality_status": "meets",
                    **extra,
                }
            ]
        )
        assert report.task_outcome(exp, verdict)[0] == report.UNJUDGED

    assert report.development_outcome(None, None)[0] == report.UNJUDGED  # type: ignore[arg-type]
    assert report.development_outcome({**exp, "progress": "bad"}, {"kind": "development_must_pass"})[0] == report.UNJUDGED

    # Unhashable scorer_id in development_check must fail closed without TypeError.
    dev_exp = {**exp, "dataset_version_id": "v2", "progress": {"row_scope": "development"}}
    dev_check = {
        "kind": "development_must_pass",
        "release_acceptance": False,
        "row_scope": "development",
        "experiment_id": RESULT,
        "dataset_id": dev_exp["dataset_id"],
        "dataset_version_id": "v2",
        "dataset_version": 2,
        "repeats": 1,
        "reason": None,
        "status": "passed",
        "dataset_rows": 3,
        "cases": 3,
        "failures": 0,
        "unresolved": 0,
        "failed_rows": [],
        "unknown_rows": [],
        "bound": 0.5,
        "scorers": [{"scorer_id": {"bad": True}, "cases": 3, "failures": 0, "unresolved": 0, "bound": 0.5}],
    }
    assert report.development_outcome(dev_exp, dev_check)[0] == report.UNJUDGED

    # Slice outcome preserves REGRESSION even with malformed cmp.scorers or driven_by items.
    slice_cmp: dict[str, Any] = {**comparison("improvement"), "scorers": "bad", "slice_compare": _valid_slice_compare("regression")}
    assert report.slice_outcome(slice_cmp, ["language"])[0] == report.REGRESSION
    slice_cmp2: dict[str, Any] = {**comparison("improvement"), "scorers": 123, "slice_compare": _valid_slice_compare("regression")}
    assert report.slice_outcome(slice_cmp2, ["language"])[0] == report.REGRESSION
    slice_cmp3 = deepcopy(slice_cmp)
    slice_cmp3["slice_compare"]["slices"][0]["driven_by"] = [{"unhashable": True}]
    assert report.slice_outcome(slice_cmp3, ["language"])[0] == report.REGRESSION

    for bad_missing in ("language", b"language", {"language": 1}):
        bad = deepcopy(slice_cmp)
        bad["slice_compare"]["missing_dimensions"] = bad_missing
        assert report.slice_outcome(bad, ["language"])[0] == report.UNJUDGED
    assert report.slice_outcome(slice_cmp, "language")[0] == report.UNJUDGED  # type: ignore[arg-type]


# ── allow_errors validation ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad_allow",
    [-1, -100, True, False, 1.5, 0.0, float("nan"), float("inf"), float("-inf"), "0", None],
)
def test_outcome_rejects_invalid_allow_errors_with_humax_error(bad_allow: Any) -> None:
    exp = experiment(RESULT, "cand")
    with pytest.raises(HumaxError) as exc_info:
        report.outcome(exp, None, None, compare_wanted=False, fail_on=None, allow_errors=bad_allow)
    assert exc_info.value.fix


# ── Raw ui_url, PR replay, primitive subclasses, bool exit_code, publisher ───


@pytest.mark.parametrize(
    "bad_ui_url",
    [
        "https://ui.test\n",
        "https://ui.test\t",
        "\thttps://ui.test",
        " https://ui.test",
        "https://ui.test/\x7f",
        "https://ui.test/path\r\nmore",
        "https://ui\x00.test",
        "https://ui.test/\ud800",
        "https://ui.test/\\path",
    ],
)
def test_link_rejects_raw_control_whitespace_and_surrogate_ui_url(bad_ui_url: str) -> None:
    assert report.link(_cfg(bad_ui_url), experiment("cand", "cand"), None) is None


def test_pr_replay_headline_handles_unhashable_verdict() -> None:
    run = {"status": "completed", "verdict": ["bad"], "summary": {}}
    headline = report._pr_replay_headline(run, escape_md=True)
    assert "Replay failed closed" in headline


def test_pr_replay_summary_handles_huge_diverged_count_without_overflow() -> None:
    run = _replay_run(
        "inconclusive_diverged",
        summary={"diverged_count": 10**400, "total_traces": 1, "paired_n": 0},
    )
    md = report.pr_replay_summary(run)
    assert "inf%" not in md.lower()
    assert f"{10**400} / 1" in md


def test_pr_replay_outcome_and_lines_handle_unstringifiable_and_non_finite() -> None:
    u = _Unstringifiable()
    code_err, msg_err = report.pr_replay_outcome(
        {"status": "failed", "verdict": "error", "summary": {"reason": u}}
    )
    assert code_err == report.USAGE and "[unstringifiable]" in (msg_err or "")

    code_st, msg_st = report.pr_replay_outcome(
        {"status": u, "verdict": "improvement", "summary": {}}
    )
    assert code_st == report.USAGE and "[unstringifiable]" in (msg_st or "")

    lines = report.pr_replay_lines(
        {
            "status": "completed",
            "verdict": "improvement",
            "sample_size": float("nan"),
            "summary": {
                "paired_n": float("nan"),
                "total_traces": float("inf"),
                "diverged_count": float("-inf"),
                "gray_zone_verified_count": "bad",
            },
        },
        base_url=u,  # type: ignore[arg-type]
    )
    joined = "\n".join(lines)
    assert "nan" not in joined.lower() and "inf" not in joined.lower()
    assert "Sample: unknown/unknown, diverged unknown, gray-zone unknown" in joined
    assert "Monitor: [unstringifiable]" in joined


def test_str_subclasses_are_normalized_without_calling_overrides() -> None:
    class _SelfStr(str):
        def __str__(self) -> str:
            return self

        def replace(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("replace must not run on subclass")

        def split(self, *args: Any, **kwargs: Any) -> list[str]:
            raise AssertionError("split must not run on subclass")

        def __getitem__(self, key: Any) -> str:
            raise AssertionError("__getitem__ must not run on subclass")

        def strip(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("strip must not run on subclass")

        def encode(self, *args: Any, **kwargs: Any) -> bytes:
            raise AssertionError("encode must not run on subclass")

    assert type(report._safe_str(_SelfStr("plain"))) is str
    assert report._markdown(_SelfStr("a~~b\nc")) == "a\\~\\~b c"
    assert report._md_safe(_SelfStr("a~~b\nc")) == "a\\~\\~b c"
    assert report._xml_safe(_SelfStr("a\x00b")) == "ab"
    assert report._safe_http_url(_SelfStr(" https://ui.test/ok ")) == "https://ui.test/ok"
    url = report.link(
        _cfg(_SelfStr("https://ui.test")),
        {"id": _SelfStr("c/1"), "agent_id": _SelfStr("a/1")},
        _SelfStr("b/1"),
    )
    assert type(url) is str
    assert url == "https://ui.test/#/agents/a%2F1/compare?base=b%2F1&candidate=c%2F1"
    md = report.pr_summary({"exit_code": report.OK, "link": _SelfStr("https://ui.test/ok")})
    assert "[Open evaluation](https://ui.test/ok)" in md


def test_finite_rejects_int_and_float_subclasses() -> None:
    class _WeirdInt(int):
        def __repr__(self) -> str:
            raise AssertionError("__repr__ must not run on subclass")

        def __mul__(self, other: Any) -> Any:
            raise AssertionError("__mul__ must not run on subclass")

        def __format__(self, spec: str) -> str:
            raise AssertionError("__format__ must not run on subclass")

    class _WeirdFloat(float):
        def __repr__(self) -> str:
            raise AssertionError("__repr__ must not run on subclass")

        def __mul__(self, other: Any) -> Any:
            raise AssertionError("__mul__ must not run on subclass")

        def __format__(self, spec: str) -> str:
            raise AssertionError("__format__ must not run on subclass")

    assert report._finite(_WeirdInt(1)) is None
    assert report._finite(_WeirdFloat(0.5)) is None
    assert report._num(_WeirdFloat(0.5)) == "unknown"
    assert report._fmt_pct(_WeirdFloat(0.5), 0) is None
    assert report._exact(_WeirdInt(10)) == "unknown"


@pytest.mark.parametrize("bool_code", [False, True])
def test_bool_exit_code_fails_closed_in_pr_summary_junit_and_development_lines(bool_code: bool) -> None:
    md = report.pr_summary({"exit_code": bool_code, "task": {"id": "t", "name": "Task"}})
    assert "Result: not judged." in md
    assert "meets the task bar" not in md and "regression" not in md

    xml = report.junit_xml({"exit_code": bool_code})
    root = ET.fromstring(xml.encode("utf-8"))
    assert root.attrib["errors"] == "1" and root.attrib["failures"] == "0"
    assert root.find(".//error[@type='unjudged']") is not None

    xml_passing_case = report.junit_xml(
        {
            "exit_code": bool_code,
            "task_verdict": _valid_task_verdict(),
        }
    )
    root2 = ET.fromstring(xml_passing_case.encode("utf-8"))
    assert root2.attrib["errors"] == "1" and root2.attrib["failures"] == "0"
    assert root2.find(".//error[@type='gate_failed']") is not None

    dev_exp = {**experiment(RESULT, "cand"), "dataset_version_id": "v2", "progress": {"row_scope": "development"}}
    dev_check = {
        "kind": "development_must_pass",
        "release_acceptance": False,
        "row_scope": "development",
        "experiment_id": RESULT,
        "dataset_id": dev_exp["dataset_id"],
        "dataset_version_id": "v2",
        "dataset_version": 2,
        "repeats": 1,
        "reason": None,
        "status": "passed",
        "dataset_rows": 3,
        "cases": 3,
        "failures": 0,
        "unresolved": 0,
        "failed_rows": [],
        "unknown_rows": [],
        "bound": 0.5,
        "scorers": [{"scorer_id": SC1, "cases": 3, "failures": 0, "unresolved": 0, "bound": 0.5}],
    }
    dev_lines = report.development_lines(
        {"exit_code": bool_code, "experiment": dev_exp, "development_check": dev_check}
    )
    assert any("did not pass the other existing check controls" in line for line in dev_lines)


def test_publisher_render_check_summary_compare_base_guard() -> None:
    passing_state = publisher.PrCheckState("completed", "success", "Passed", "Meets bar.", "keep_current")
    run_error_state = publisher.PrCheckState("completed", "failure", "Error", "Failed.", "run_error")

    with pytest.raises(publisher._Failure):
        publisher._render_check_summary(passing_state, {"exit_code": 0, "compare": {"base": None}}, None, None)

    assert publisher._render_check_summary(passing_state, {"exit_code": 0, "compare": {}}, None, None)
    assert publisher._render_check_summary(passing_state, {"exit_code": 0, "compare": "not-a-mapping"}, None, None)
    assert publisher._render_check_summary(run_error_state, {"exit_code": 3, "compare": {"verdict": "improvement"}}, None, None)
