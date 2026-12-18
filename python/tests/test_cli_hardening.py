"""Hardening tests for humax CLI report isolation, flag checks, error safety, and prompt loading."""
from __future__ import annotations

import io
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import httpx
import pytest

from humax_sdk import Client, HumaxError, cli, report
from humax_sdk.config import Config
from humax_sdk.fingerprints import MAX_PROMPT_CHARS

from conftest import AGENT, DS, SC1, comparison

TASK = "d0000000-0000-0000-0000-000000000099"
REPLAY_ID = "f0000000-0000-0000-0000-000000000099"
MAX_PROMPT_FILE_BYTES = MAX_PROMPT_CHARS * 4 + 1024
BASE_EVAL_ARGV = ["eval", "run", "--dataset", "weather", "--target", "my-agent", "--poll", "0", "--budget", "1"]


def _cli(client: Client, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(list(argv), out=out, err=err, client=client)
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def gated_aq(aq):
    aq.tasks = [{
        "id": TASK, "name": "Release quality", "agent_id": AGENT, "dataset_id": DS,
        "bar": {"version": 3, "thresholds": [{"metric": "quality", "scorer_id": SC1, "value": 0.8}]},
    }]
    aq.task_verdict = {
        "status": "meets", "bar_version": 3, "experiment_id": aq.result["id"],
        "adoptable": True, "adopt_waits_for": [],
        "thresholds": [{"metric": "quality", "scorer_id": SC1, "scorer": "States the value",
                        "value": 0.8, "status": "meets", "observed": 0.95, "bound": 0.86, "cases": 30}],
        "requirements": [{"code": "held_out_present", "status": "meets"}],
    }
    return aq


def _replay_client(verdict: str = "improvement", status: str = "completed") -> tuple[Client, list[tuple[str, str]]]:
    calls: list[tuple[str, str]] = []
    run_payload: dict[str, Any] = {
        "id": REPLAY_ID, "agent_id": AGENT, "sample_size": 5, "verdict": verdict, "status": status,
        "summary": {"verdict": verdict, "reason": "ok", "paired_n": 5, "total_traces": 5, "diverged_count": 0},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        if (req.method, req.url.path) == ("POST", "/v1/experiments/pr-replay"):
            return httpx.Response(201, json=run_payload)
        return httpx.Response(404, json={"detail": {"code": "not_found", "message": "not found"}})

    cfg = Config(project="support-bot", api_key="humax_live_test_key", endpoint="https://api.test", ui_url="https://app.test")
    return Client(cfg, transport=httpx.MockTransport(handler), sleep=lambda _: None), calls


class _ThrowingStrError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("str failed")


class _UnstringifiableError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("str failed")

    def __repr__(self) -> str:
        raise RuntimeError("repr failed")


class _UnstringifiableValue:
    def __str__(self) -> str:
        raise RuntimeError("str failed")

    def __repr__(self) -> str:
        raise RuntimeError("repr failed")


class _ThrowingBool:
    def __bool__(self) -> bool:
        raise RuntimeError("bool failed")


class _ThrowingNameMeta(type):
    @property
    def __name__(cls) -> str:
        raise RuntimeError("name failed")


class _ThrowingNameError(Exception, metaclass=_ThrowingNameMeta):
    pass


class _ThrowingHumaxError(HumaxError):
    def __str__(self) -> str:
        raise RuntimeError("humax str failed")


class _ThrowingMessageHumaxError(HumaxError):
    @property
    def message(self) -> str:  # type: ignore[override]
        raise RuntimeError("message getter failed")

    @message.setter
    def message(self, value: str) -> None:
        pass


# ── Report output isolation and exit-code alignment ─────────────────────────


def test_eval_isolates_report_write_failure_and_aligns_json_exit_code(client, aq, tmp_path):
    bad_report = tmp_path / "missing-dir" / "report.md"
    junit_path = tmp_path / "junit.xml"
    code, out, err = _cli(
        client, *BASE_EVAL_ARGV, "--scorer", "States the value",
        "--report-file", str(bad_report), "--junit", str(junit_path), "--json",
    )
    assert code == report.UNJUDGED
    assert "The report could not be written:" in err
    assert ET.fromstring(junit_path.read_text(encoding="utf-8")).tag == "testsuites"
    payload = json.loads(out)
    assert payload["exit_code"] == report.UNJUDGED
    assert "could not be written" in (payload["reason"] or "")


def test_eval_preserves_regression_exit_code_when_report_write_fails(client, aq, tmp_path):
    aq.compare = comparison("regression")
    bad_report = tmp_path / "missing-dir" / "report.md"
    junit_path = tmp_path / "junit.xml"
    code, out, err = _cli(
        client, *BASE_EVAL_ARGV, "--compare-to", "current", "--fail-on", "regression",
        "--report-file", str(bad_report), "--junit", str(junit_path), "--json",
    )
    assert code == report.REGRESSION
    assert "The report could not be written:" in err
    assert ET.fromstring(junit_path.read_text(encoding="utf-8")).attrib["failures"] == "1"
    assert json.loads(out)["exit_code"] == report.REGRESSION


def test_eval_isolates_report_render_exception_and_keeps_later_outputs(client, aq, tmp_path, monkeypatch):
    report_path = tmp_path / "report.md"
    junit_path = tmp_path / "junit.xml"
    monkeypatch.setattr(report, "pr_summary", lambda _res: (_ for _ in ()).throw(_UnstringifiableError("x")))
    code, out, err = _cli(
        client, *BASE_EVAL_ARGV, "--scorer", "States the value",
        "--report-file", str(report_path), "--junit", str(junit_path), "--json",
    )
    assert code == report.UNJUDGED
    assert not report_path.exists()
    assert "could not be rendered:" in err and "[unstringifiable]" in err
    assert ET.fromstring(junit_path.read_text(encoding="utf-8")).tag == "testsuites"
    assert json.loads(out)["exit_code"] == report.UNJUDGED


def test_eval_text_mode_reports_not_judged_when_report_fails_on_ok_run(client, aq, tmp_path):
    bad_report = tmp_path / "missing-dir" / "report.md"
    code, out, err = _cli(
        client, *BASE_EVAL_ARGV, "--compare-to", "current", "--fail-on", "regression",
        "--report-file", str(bad_report),
    )
    assert code == report.UNJUDGED
    assert "The report could not be written:" in err
    assert "Result: not judged." in out and "Result: pass" not in out


def test_eval_report_render_does_not_swallow_keyboard_interrupt_or_system_exit(client, aq, tmp_path, monkeypatch):
    for exc_type in (KeyboardInterrupt, SystemExit):
        monkeypatch.setattr(report, "pr_summary", lambda _res, t=exc_type: (_ for _ in ()).throw(t()))
        args = cli.parser().parse_args([*BASE_EVAL_ARGV, "--scorer", "States the value", "--report-file", str(tmp_path / "r.md")])
        with pytest.raises(exc_type):
            cli.run_eval(args, io.StringIO(), io.StringIO(), client=client)


def test_eval_json_serialization_failure_fails_closed(client, aq, monkeypatch):
    def _bad_dumps(*_a: Any, **_k: Any) -> str:
        raise TypeError("not serializable")

    monkeypatch.setattr(cli, "json", SimpleNamespace(dumps=_bad_dumps, loads=json.loads))
    code, _, err = _cli(client, *BASE_EVAL_ARGV, "--scorer", "States the value", "--json")
    assert code == report.UNJUDGED
    assert "JSON output" in err and "not serializable" in err


def test_eval_compare_error_does_not_shadow_stderr_during_report_failure(client, aq, tmp_path, monkeypatch):
    monkeypatch.setattr(client, "compare", lambda *_a, **_k: (_ for _ in ()).throw(_ThrowingHumaxError("cmp failed")))
    bad_report = tmp_path / "missing-dir" / "report.md"
    code, out, err = _cli(
        client, *BASE_EVAL_ARGV, "--compare-to", "current", "--fail-on", "regression",
        "--report-file", str(bad_report), "--json",
    )
    assert code == report.UNJUDGED
    assert "The report could not be written:" in err
    assert json.loads(out)["exit_code"] == report.UNJUDGED


def test_gate_isolates_report_failures_and_preserves_below_bar_exit_code(client, gated_aq, tmp_path, monkeypatch):
    bad_report = tmp_path / "missing-dir" / "report.md"
    junit_path = tmp_path / "gate.xml"
    code, out, err = _cli(
        client, "gate", "--experiment", gated_aq.result["id"], "--poll", "0",
        "--report-file", str(bad_report), "--junit", str(junit_path), "--json",
    )
    assert code == report.UNJUDGED
    assert "The report could not be written:" in err
    assert ET.fromstring(junit_path.read_text(encoding="utf-8")).tag == "testsuites"
    payload = json.loads(out)
    assert payload["exit_code"] == report.UNJUDGED
    assert "could not be written" in (payload["reason"] or "")

    # Text mode must not claim pass when a report fails to write.
    code_txt, out_txt, err_txt = _cli(
        client, "gate", "--experiment", gated_aq.result["id"], "--poll", "0",
        "--report-file", str(bad_report),
    )
    assert code_txt == report.UNJUDGED
    assert "The report could not be written:" in err_txt
    assert "Result: not judged." in out_txt and "Result: pass" not in out_txt

    # Below-bar verdict stays exit 1 when rendering raises.
    gated_aq.task_verdict.update(status="below", adoptable=False)
    gated_aq.task_verdict["thresholds"][0].update(status="below", observed=0.5, bound=0.41)
    monkeypatch.setattr(report, "pr_summary", lambda _res: (_ for _ in ()).throw(TypeError("bad field")))
    junit_fail = tmp_path / "gate-fail.xml"
    code_fail, out_fail, err_fail = _cli(
        client, "gate", "--experiment", gated_aq.result["id"], "--poll", "0",
        "--report-file", str(tmp_path / "r.md"), "--junit", str(junit_fail), "--json",
    )
    assert code_fail == report.REGRESSION
    assert "could not be rendered:" in err_fail
    assert ET.fromstring(junit_fail.read_text(encoding="utf-8")).attrib["failures"] == "1"
    assert json.loads(out_fail)["exit_code"] == report.REGRESSION


def test_replay_isolates_render_and_write_failures_and_preserves_nonzero_codes(tmp_path, monkeypatch):
    junit_path = tmp_path / "replay.xml"
    c_ok, _ = _replay_client("improvement", "completed")
    monkeypatch.setattr(report, "pr_replay_summary", lambda *_a, **_k: (_ for _ in ()).throw(KeyError("missing")))
    try:
        code, out, err = _cli(
            c_ok, "replay", "--agent", AGENT,
            "--report-file", str(tmp_path / "replay.md"), "--junit", str(junit_path), "--json",
        )
    finally:
        c_ok.close()
    assert code == report.UNJUDGED
    assert "could not be rendered:" in err
    assert ET.fromstring(junit_path.read_text(encoding="utf-8")).tag == "testsuites"
    payload = json.loads(out)
    assert payload["exit_code"] == report.UNJUDGED
    assert "could not be written" in (payload["reason"] or "")

    monkeypatch.undo()
    bad_report = tmp_path / "missing-dir" / "replay.md"
    for verdict, status, expected in (("regression", "completed", report.REGRESSION), ("error", "failed", report.USAGE)):
        c_nz, _ = _replay_client(verdict, status)
        junit_nz = tmp_path / f"replay-{verdict}.xml"
        try:
            nz_code, nz_out, nz_err = _cli(
                c_nz, "replay", "--agent", AGENT,
                "--report-file", str(bad_report), "--junit", str(junit_nz), "--json",
            )
        finally:
            c_nz.close()
        assert nz_code == expected
        assert "The report could not be written:" in nz_err
        assert ET.fromstring(junit_nz.read_text(encoding="utf-8")).tag == "testsuites"
        assert json.loads(nz_out)["exit_code"] == expected

    # Text mode replay isolates line rendering errors and avoids printing pass.
    c_txt, _ = _replay_client("improvement", "completed")
    monkeypatch.setattr(report, "pr_replay_lines", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("line error")))
    try:
        txt_code, txt_out, txt_err = _cli(c_txt, "replay", "--agent", AGENT)
    finally:
        c_txt.close()
    assert txt_code == report.UNJUDGED
    assert "could not be rendered:" in txt_err
    assert "Result: error." in txt_out and "Result: pass" not in txt_out


# ── Integer CLI flag validation ─────────────────────────────────────────────


@pytest.mark.parametrize("flag,value", [
    ("--repeats", "0"),
    ("--repeats", "-1"),
    ("--dataset-version", "0"),
    ("--dataset-version", "-2"),
    ("--allow-errors", "-1"),
])
def test_eval_rejects_out_of_range_integer_flags_before_api(client, aq, flag, value):
    code, _, err = _cli(client, *BASE_EVAL_ARGV, "--scorer", "Short", flag, value)
    assert code == report.USAGE
    assert flag in err
    assert aq.calls == []


@pytest.mark.parametrize("flag,value", [
    ("--repeats", "two"),
    ("--repeats", "1.5"),
    ("--dataset-version", "abc"),
    ("--allow-errors", "nope"),
])
def test_eval_rejects_non_integer_flags_in_parser(flag, value):
    with pytest.raises(SystemExit) as exc:
        cli.parser().parse_args([*BASE_EVAL_ARGV, "--scorer", "Short", flag, value])
    assert exc.value.code == report.USAGE


@pytest.mark.parametrize("attr,value,flag", [
    ("repeats", 0, "--repeats"),
    ("repeats", -3, "--repeats"),
    ("repeats", True, "--repeats"),
    ("repeats", False, "--repeats"),
    ("repeats", 1.5, "--repeats"),
    ("dataset_version", 0, "--dataset-version"),
    ("dataset_version", -1, "--dataset-version"),
    ("dataset_version", True, "--dataset-version"),
    ("allow_errors", -1, "--allow-errors"),
    ("allow_errors", False, "--allow-errors"),
    ("allow_errors", None, "--allow-errors"),
    ("allow_errors", "0", "--allow-errors"),
])
def test_run_eval_direct_raises_humax_error_with_fix_for_invalid_ints(client, aq, attr, value, flag):
    args = cli.parser().parse_args([*BASE_EVAL_ARGV, "--scorer", "Short"])
    setattr(args, attr, value)
    with pytest.raises(HumaxError) as exc:
        cli.run_eval(args, io.StringIO(), io.StringIO(), client=client)
    assert flag in exc.value.message
    assert exc.value.fix
    assert aq.calls == []


def test_eval_allows_zero_allow_errors(client, aq):
    code, _, _ = _cli(client, *BASE_EVAL_ARGV, "--scorer", "Short", "--allow-errors", "0")
    assert code == report.OK


@pytest.mark.parametrize("flag,value", [
    ("--repeats", "0"),
    ("--repeats", "-1"),
    ("--dataset-version", "0"),
    ("--dataset-version", "-2"),
])
def test_gate_rejects_out_of_range_integer_flags_before_api(client, gated_aq, flag, value):
    for base in (["gate", "--agent", "my-agent", "--budget", "1"], ["gate", "--experiment", gated_aq.result["id"]]):
        code, _, err = _cli(client, *base, "--poll", "0", flag, value)
        assert code == report.USAGE
        assert flag in err
        assert gated_aq.calls == []


@pytest.mark.parametrize("attr,value,flag", [
    ("repeats", 0, "--repeats"),
    ("repeats", True, "--repeats"),
    ("dataset_version", 0, "--dataset-version"),
    ("dataset_version", -1, "--dataset-version"),
])
def test_run_gate_direct_raises_humax_error_with_fix_for_invalid_ints(client, gated_aq, attr, value, flag):
    args = cli.parser().parse_args(["gate", "--agent", "my-agent", "--budget", "1", "--poll", "0"])
    setattr(args, attr, value)
    with pytest.raises(HumaxError) as exc:
        cli.run_gate(args, io.StringIO(), io.StringIO(), client=client)
    assert flag in exc.value.message
    assert exc.value.fix
    assert gated_aq.calls == []


# ── Safe exception formatting ───────────────────────────────────────────────


@pytest.mark.parametrize("make_exc", [
    lambda: _ThrowingStrError("hidden"),
    lambda: _UnstringifiableError("hidden"),
    lambda: _ThrowingNameError("hidden"),
    lambda: _ThrowingHumaxError("plain message", "Check config."),
    lambda: _ThrowingMessageHumaxError("ignored", "Check config."),
    lambda: HumaxError("plain message", _UnstringifiableValue()),  # type: ignore[arg-type]
    lambda: HumaxError("plain message", _ThrowingBool()),  # type: ignore[arg-type]
])
def test_main_handles_unstringifiable_exceptions_without_crashing(client, aq, monkeypatch, make_exc):
    monkeypatch.setattr(client, "agent", lambda _name: (_ for _ in ()).throw(make_exc()))
    code, _, err = _cli(client, *BASE_EVAL_ARGV, "--scorer", "Short")
    assert code == report.USAGE
    assert "Error:" in err


def test_main_handles_unstringifiable_wait_timeout_and_task_verdict_errors(client, gated_aq, monkeypatch):
    timeout_exc = _ThrowingHumaxError("timed out", code="wait_timeout")
    monkeypatch.setattr(client, "wait", lambda *_a, **_k: (_ for _ in ()).throw(timeout_exc))
    code, out, _ = _cli(client, "gate", "--experiment", gated_aq.result["id"], "--poll", "0")
    assert code == report.UNJUDGED
    assert "timed out" in out

    monkeypatch.undo()
    verdict_exc = _ThrowingHumaxError("verdict unavailable")
    monkeypatch.setattr(client, "task_verdict", lambda *_a, **_k: (_ for _ in ()).throw(verdict_exc))
    code2, out2, _ = _cli(client, "gate", "--experiment", gated_aq.result["id"], "--poll", "0")
    assert code2 == report.UNJUDGED
    assert "verdict unavailable" in out2


# ── Reject --http-pr-check on non-HTTP agents in gate ───────────────────────


@pytest.mark.parametrize("agent_kind", ["agentcore_runtime", "bedrock_agent", "azure_foundry_agent", "gcp_agent_engine"])
def test_gate_rejects_http_pr_check_on_non_http_agents_before_start(client, gated_aq, agent_kind):
    gated_aq.agents[0]["kind"] = agent_kind
    gated_aq.agents[0]["http_pr_checks_enabled"] = True
    code, _, err = _cli(client, "gate", "--agent", "my-agent", "--budget", "1", "--http-pr-check", "--poll", "0")
    assert code == report.USAGE
    assert "HTTP PR checks are off for this connected agent" in err
    assert not any(m == "POST" for m, _, _ in gated_aq.calls)

    args = cli.parser().parse_args(["gate", "--agent", "my-agent", "--budget", "1", "--http-pr-check", "--poll", "0"])
    with pytest.raises(HumaxError) as exc:
        cli.run_gate(args, io.StringIO(), io.StringIO(), client=client)
    assert exc.value.fix


@pytest.mark.parametrize("target_kind", ["agentcore", "bedrock_agent", "azure_foundry_agent", "gcp_agent_engine", None])
def test_gate_rejects_http_pr_check_on_non_http_experiment(client, gated_aq, monkeypatch, target_kind):
    if target_kind is not None:
        gated_aq.result["target"] = {"kind": target_kind}
    else:
        gated_aq.result.pop("target", None)
    monkeypatch.setattr(client, "wait", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("wait should not run")))
    code, _, err = _cli(client, "gate", "--experiment", gated_aq.result["id"], "--http-pr-check", "--poll", "0")
    assert code == report.USAGE
    assert "HTTP PR checks are off for this connected agent" in err


def test_gate_rejects_http_pr_check_when_experiment_has_non_http_agent_flag(client, gated_aq):
    gated_aq.result["target"] = {"kind": "http"}
    gated_aq.agents[0]["kind"] = "agentcore_runtime"
    code, _, err = _cli(
        client, "gate", "--experiment", gated_aq.result["id"], "--agent", "my-agent", "--http-pr-check", "--poll", "0",
    )
    assert code == report.USAGE
    assert "HTTP PR checks are off for this connected agent" in err


def test_gate_allows_http_pr_check_on_http_experiment_and_opted_in_http_agent(client, gated_aq):
    gated_aq.result["target"] = {"kind": "http"}
    code, _, err = _cli(client, "gate", "--experiment", gated_aq.result["id"], "--http-pr-check", "--poll", "0")
    assert code == report.OK, err

    gated_aq.agents[0].update(kind="http", http_pr_checks_enabled=True)
    code2, _, err2 = _cli(client, "gate", "--agent", "my-agent", "--budget", "1", "--http-pr-check", "--poll", "0")
    assert code2 == report.OK, err2
    assert gated_aq.sent("POST", "/v1/experiments")["target"]["budget_scope"] == "http_judges"


# ── Bounded and validated --system-prompt-file reading ──────────────────────


def _parse_prompt_args(path: str | None) -> Any:
    argv = [*BASE_EVAL_ARGV, "--scorer", "Short"]
    if path is not None:
        argv += ["--system-prompt-file", path]
    return cli.parser().parse_args(argv)


def test_prompt_file_accepts_valid_utf8(tmp_path):
    p = tmp_path / "prompt.txt"
    text = "Answer clearly. こんにちは"
    p.write_text(text, encoding="utf-8")
    assert cli._overrides(_parse_prompt_args(str(p))) == {"system_prompt": text}


def test_prompt_file_rejects_oversized_file(client, aq, tmp_path):
    p = tmp_path / "huge.txt"
    with p.open("wb") as handle:
        handle.truncate(MAX_PROMPT_FILE_BYTES + 1)
    with pytest.raises(HumaxError, match="too large") as exc:
        cli._overrides(_parse_prompt_args(str(p)))
    assert exc.value.fix

    code, _, err = _cli(client, *BASE_EVAL_ARGV, "--scorer", "Short", "--system-prompt-file", str(p))
    assert code == report.USAGE and "too large" in err and aq.calls == []


def test_prompt_file_bounds_reads_when_fstat_reports_zero_size(tmp_path, monkeypatch):
    p = tmp_path / "growing.txt"
    p.write_bytes(b"a" * (MAX_PROMPT_FILE_BYTES + 8192))
    real_fstat = os.fstat
    real_read = os.read
    bytes_read = 0

    def zero_size_fstat(fd: int):
        st = real_fstat(fd)
        return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime))

    def counting_read(fd: int, n: int) -> bytes:
        nonlocal bytes_read
        chunk = real_read(fd, n)
        bytes_read += len(chunk)
        return chunk

    monkeypatch.setattr(os, "fstat", zero_size_fstat)
    monkeypatch.setattr(os, "read", counting_read)
    with pytest.raises(HumaxError, match="too large") as exc:
        cli._overrides(_parse_prompt_args(str(p)))
    assert exc.value.fix
    assert bytes_read <= MAX_PROMPT_FILE_BYTES + 1


def test_prompt_file_rejects_invalid_utf8(tmp_path):
    p = tmp_path / "bad.bin"
    p.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(HumaxError, match="UTF-8") as exc:
        cli._overrides(_parse_prompt_args(str(p)))
    assert exc.value.fix


def test_prompt_file_rejects_directory_device_and_fifo(tmp_path):
    fifo = tmp_path / "prompt.fifo"
    os.mkfifo(fifo)
    targets: list[Path] = [tmp_path, fifo]
    dev_zero = Path("/dev/zero")
    if dev_zero.exists() and not stat.S_ISREG(dev_zero.stat().st_mode):
        targets.append(dev_zero)
    for target in targets:
        with pytest.raises(HumaxError, match="regular file") as exc:
            cli._overrides(_parse_prompt_args(str(target)))
        assert exc.value.fix


@pytest.mark.parametrize("content", [
    "a" * (MAX_PROMPT_CHARS + 1),
    "",
    "   \n\t  ",
    "Be helpful.\x00",
])
def test_prompt_file_validates_decoded_text_with_check_prompt(tmp_path, content):
    p = tmp_path / "invalid.txt"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(HumaxError) as exc:
        cli._overrides(_parse_prompt_args(str(p)))
    assert exc.value.fix


def test_prompt_file_rejects_empty_path_and_embedded_nul():
    for bad in ("", "bad\x00path"):
        with pytest.raises(HumaxError) as exc:
            cli._overrides(_parse_prompt_args(bad))
        assert exc.value.fix


def test_load_mock_tools_handles_oserror_without_strerror(monkeypatch, tmp_path):
    class _NoStrerrorOS(OSError):
        def __init__(self) -> None:
            super().__init__("disk unavailable")
            self.strerror = None

    class _ThrowingStrerrorOS(OSError):
        @property
        def strerror(self) -> str:  # type: ignore[override]
            raise RuntimeError("strerror failed")

    p = tmp_path / "mocks.json"
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_k: (_ for _ in ()).throw(_NoStrerrorOS()))
    with pytest.raises(HumaxError, match="disk unavailable"):
        cli._load_mock_tools(str(p))

    monkeypatch.setattr(Path, "read_text", lambda *_a, **_k: (_ for _ in ()).throw(_ThrowingStrerrorOS()))
    with pytest.raises(HumaxError, match="could not be read"):
        cli._load_mock_tools(str(p))
