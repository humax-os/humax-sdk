"""Hardening tests for feedback and knowledge_flag sinks, scrubbing, and descriptor isolation."""
from __future__ import annotations

import inspect
import json
import os
import stat
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from humax_sdk import feedback, knowledge_flag
from humax_sdk.feedback import (
    FeedbackContext,
    FileFeedbackSink,
    build_feedback_record,
    register_send_feedback_tool,
    scrub_text,
    send_feedback_handler,
)
from humax_sdk.knowledge_flag import (
    FlagCaps,
    JsonlFileFlagSink,
    KnowledgeFlagTool,
    TurnContext,
    build_flag_record,
    handle_mcp_request,
)


def _var_alias_if_macos(path: Path) -> Path | None:
    if sys.platform != "darwin":
        return None
    raw = os.fspath(path)
    if raw.startswith("/private/var/"):
        return Path(raw.removeprefix("/private"))
    if raw.startswith("/var/"):
        return path
    return None


def test_file_feedback_sink_rejects_symlink_parents_and_races(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    dir_link = tmp_path / "symlink_dir"
    dir_link.symlink_to(outside)
    record = build_feedback_record({"kind": "bug", "observed": "parent check"})

    with pytest.raises(OSError):
        FileFeedbackSink(dir_link / "fb.jsonl").write(record)
    assert not (outside / "fb.jsonl").exists()

    with pytest.raises(OSError):
        FileFeedbackSink(dir_link / "nested" / "deep" / "fb.jsonl").write(record)
    assert not (outside / "nested").exists()

    dangling_dir = tmp_path / "dangling_dir"
    dangling_target = tmp_path / "nonexistent_target"
    dangling_dir.symlink_to(dangling_target)
    with pytest.raises(OSError):
        FileFeedbackSink(dangling_dir / "nested" / "fb.jsonl").write(record)
    assert not dangling_target.exists()

    regular_parent = tmp_path / "not_a_dir"
    regular_parent.write_text("file", encoding="utf-8")
    with pytest.raises(OSError):
        FileFeedbackSink(regular_parent / "fb.jsonl").write(record)

    file_target = tmp_path / "leaf_target.txt"
    file_target.write_text("keep", encoding="utf-8")
    leaf_link = tmp_path / "leaf_link.jsonl"
    leaf_link.symlink_to(file_target)
    with pytest.raises(OSError):
        FileFeedbackSink(leaf_link).write(record)
    assert file_target.read_text(encoding="utf-8") == "keep"

    # Allowlisted ancestor symlink resolving to a non-directory is still rejected.
    bad_home = tmp_path / "home_file_link"
    bad_home.symlink_to(regular_parent)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: bad_home))
    with pytest.raises(OSError):
        FileFeedbackSink(bad_home / "fb.jsonl").write(record)
    monkeypatch.undo()

    # Handler reports sink_error without consuming session_cap.
    handler = send_feedback_handler(
        sink=FileFeedbackSink(dir_link / "fb.jsonl"), session_cap=1, span_provider=lambda: None
    )
    assert handler({"kind": "bug", "observed": "first"}) == {"status": "ignored", "reason": "sink_error"}
    assert handler({"kind": "bug", "observed": "second"}) == {"status": "ignored", "reason": "sink_error"}

    # Concurrent mkdir race: symlink creation is rejected; real directory creation succeeds.
    raced_link = tmp_path / "raced_link"
    raced_real = tmp_path / "raced_real"
    real_mkdir = os.mkdir

    def raced_mkdir(path: str | bytes | os.PathLike[Any], mode: int = 0o777, *args: Any, **kwargs: Any) -> None:
        text = os.fsdecode(path)
        if text == os.fspath(raced_link) and not os.path.lexists(raced_link):
            raced_link.symlink_to(outside)
        if text == os.fspath(raced_real) and not os.path.lexists(raced_real):
            real_mkdir(raced_real, 0o700)
        real_mkdir(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", raced_mkdir)
    with pytest.raises(OSError):
        FileFeedbackSink(raced_link / "sub" / "fb.jsonl").write(record)
    assert not (outside / "sub").exists()
    FileFeedbackSink(raced_real / "sub" / "fb.jsonl").write(record)
    assert (raced_real / "sub" / "fb.jsonl").is_file()
    monkeypatch.undo()

    # Valid normal nested path under tmp_path succeeds with 0o700 directories.
    valid_path = tmp_path / "valid_a" / "valid_b" / "fb.jsonl"
    FileFeedbackSink(valid_path).write(record)
    assert valid_path.is_file()
    assert stat.S_IMODE(valid_path.parent.stat().st_mode) & 0o077 == 0
    assert stat.S_IMODE(valid_path.stat().st_mode) == 0o600

    # Relative path succeeds.
    monkeypatch.chdir(tmp_path)
    FileFeedbackSink("rel_dir/fb.jsonl").write(record)
    assert (tmp_path / "rel_dir" / "fb.jsonl").is_file()

    # macOS canonical /var -> /private/var ancestor symlink is permitted.
    alias = _var_alias_if_macos(tmp_path)
    if alias is not None:
        var_file = alias / "macos_var_ok" / "fb.jsonl"
        FileFeedbackSink(var_file).write(record)
        assert var_file.is_file()


def test_knowledge_flag_sink_rejects_symlinks_and_tightens_mode(tmp_path: Path) -> None:
    ctx = TurnContext(agent_id="agent-1", session_id="sess-1")
    record = build_flag_record({"kind": "missing", "observed": "gap"}, context=ctx)

    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(outside)

    with pytest.raises(OSError):
        JsonlFileFlagSink(dir_link / "flags.jsonl").write(record)
    assert not (outside / "flags.jsonl").exists()

    with pytest.raises(OSError):
        JsonlFileFlagSink(dir_link / "nested" / "deep" / "flags.jsonl").write(record)
    assert not (outside / "nested").exists()

    real_target = tmp_path / "real.txt"
    real_target.write_text("untouched", encoding="utf-8")
    leaf_link = tmp_path / "leaf.jsonl"
    leaf_link.symlink_to(real_target)
    with pytest.raises(OSError):
        JsonlFileFlagSink(leaf_link).write(record)
    assert real_target.read_text(encoding="utf-8") == "untouched"

    dangling_leaf = tmp_path / "dangling.jsonl"
    dangling_leaf.symlink_to(tmp_path / "missing.jsonl")
    with pytest.raises(OSError):
        JsonlFileFlagSink(dangling_leaf).write(record)
    assert not (tmp_path / "missing.jsonl").exists()

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.jsonl"
        os.mkfifo(fifo)
        with pytest.raises(OSError):
            JsonlFileFlagSink(fifo).write(record)

    tool = KnowledgeFlagTool(JsonlFileFlagSink(dir_link / "flags.jsonl"), caps=FlagCaps(per_session=1))
    assert tool.call({"kind": "missing", "observed": "a"}, context=ctx) == {"status": "ignored", "reason": "sink_error"}
    assert tool.call({"kind": "missing", "observed": "b"}, context=ctx) == {"status": "ignored", "reason": "sink_error"}

    loose = tmp_path / "loose" / "flags.jsonl"
    loose.parent.mkdir(mode=0o700)
    loose.write_text("", encoding="utf-8")
    os.chmod(loose, 0o644)
    JsonlFileFlagSink(loose).write(record)
    assert stat.S_IMODE(loose.stat().st_mode) == 0o600

    valid = tmp_path / "fresh" / "sub" / "flags.jsonl"
    JsonlFileFlagSink(valid).write(record)
    assert valid.is_file()
    assert stat.S_IMODE(valid.parent.stat().st_mode) & 0o077 == 0
    assert stat.S_IMODE(valid.stat().st_mode) == 0o600

    alias = _var_alias_if_macos(tmp_path)
    if alias is not None:
        var_file = alias / "macos_flag_ok" / "flags.jsonl"
        JsonlFileFlagSink(var_file).write(record)
        assert var_file.is_file()

    assert knowledge_flag._ensure_safe_parent_dir is feedback._ensure_safe_parent_dir


def test_scrub_text_extended_patterns_and_parity() -> None:
    sig = inspect.signature(scrub_text)
    assert list(sig.parameters) == ["text", "secrets"]
    assert sig.parameters["secrets"].default == ()

    cases = (
        (r'Bearer \"tok\\u003d\"', "[REDACTED]"),
        (r'{"auth": "Bearer \"tok\\u003d\""}', '{"auth": "[REDACTED]"}'),
        (r'Bearer \"tok\u003d\"', "[REDACTED]"),
        (r'Bearer "a\"b" keep', "[REDACTED] keep"),
        (r"Bearer 'a\'b' keep", "[REDACTED] keep"),
        (r'{"auth": "Bearer \"a\\\"b\""}', '{"auth": "[REDACTED]"}'),
        (r"Bearer \'a\\\'b\' keep", "[REDACTED] keep"),
        ("https://token123@git.example/org/repo", "https://[REDACTED]@git.example/org/repo"),
        ("https://user:p@ssword@host.example/v1", "https://[REDACTED]@host.example/v1"),
        (
            "https://user:p@ss:w@rd@host.example:8443/p?e=a@b.example",
            "https://[REDACTED]@host.example:8443/p?e=a@b.example",
        ),
        ("alice@example.com", "alice@example.com"),
        ("https://example.com/u/alice@example.com", "https://example.com/u/alice@example.com"),
        ("https://example.com?e=alice@example.com", "https://example.com?e=alice@example.com"),
        ("https://example.com#alice@example.com", "https://example.com#alice@example.com"),
        ("basic dXNlcjpwYXNz", "[REDACTED]"),
        ("basic dXNlcjpwYXNz==", "[REDACTED]"),
        ("BASIC YWRtaW46c2VjcmV0", "[REDACTED]"),
        ("Basic dXNlcj++", "[REDACTED]"),
        ("Basic a1b2c3+/", "[REDACTED]"),
        ("Basic dXNlcjpwYXN/", "[REDACTED]"),
        ("basic authentication failed", "basic authentication failed"),
        ("basic questions", "basic questions"),
        ("Basic Authentication failed with 401.", "Basic Authentication failed with 401."),
        ("my_fcg_secret123", "[REDACTED]"),
        ("token=prefix_fcg_abc99", "token=[REDACTED]"),
        ("X-Humax-Final-Check-Grant: opaque-grant-1", "[REDACTED]"),
        ("x-humax-final-check-grant:opaque-grant-2", "[REDACTED]"),
        ("X-API-Key: opaque-key-1", "[REDACTED]"),
        ("x-api-key=opaque-key-2&ok=1", "[REDACTED]&ok=1"),
        ("Authorization: Token opaque-tok-1", "[REDACTED]"),
        ("authorization: token opaque-tok-2", "[REDACTED]"),
        (r'Authorization: Token "a\"b"', "[REDACTED]"),
        ("X-API-Key: \nnext line", "X-API-Key: \nnext line"),
        ("Token expired", "Token expired"),
    )
    for raw, expected in cases:
        assert scrub_text(raw) == expected, raw


def test_scrub_text_explicit_secrets_normalization_and_immutability() -> None:
    assert scrub_text("abcdef", ["abc", "abcdef"]) == "[REDACTED]"
    assert scrub_text("abcdef and abc", ["abc", "abcdef"]) == "[REDACTED] and [REDACTED]"
    assert scrub_text("secret", ["sec\x00ret"]) == "[REDACTED]"
    assert scrub_text("keep", ["\x00\x00", ""]) == "keep"
    assert scrub_text("abcdef", ["abc", "ab\x00cdef"]) == "[REDACTED]"
    assert scrub_text("sec\x00ret", ["s\x00ecret"]) == "[REDACTED]"
    assert scrub_text("dup dup", ["dup", "dup"]) == "[REDACTED] [REDACTED]"

    caller_secrets = ["abc", "ab\x00cdef", "\x00"]
    snapshot = list(caller_secrets)
    assert scrub_text("abcdef", caller_secrets) == "[REDACTED]"
    assert caller_secrets == snapshot


def test_scrub_text_linear_time_sanity() -> None:
    t0 = time.perf_counter()
    assert len(scrub_text("a" * 100_000)) == 100_000
    assert scrub_text(f"Basic {'a' * 50_000}+") == "[REDACTED]"
    assert scrub_text("https://" + "a" * 100_000) == "https://" + "a" * 100_000
    assert scrub_text(r'Bearer \"' + "\\\\" * 50_000) == "[REDACTED]"
    assert scrub_text("eyJ" * 20_000) == "eyJ" * 20_000
    assert scrub_text("_eyJ" * 20_000) == "_eyJ" * 20_000
    assert scrub_text("fcg_" * 20_000) == "[REDACTED]"
    assert time.perf_counter() - t0 < 1.5


def test_feedback_handler_snapshots_secrets_and_documents_per_handler_cap() -> None:
    records: list[dict[str, Any]] = []

    class MemSink:
        def write(self, record: dict[str, Any]) -> None:
            records.append(record)

    secrets = ["init_secret"]
    handler = send_feedback_handler(sink=MemSink(), span_provider=lambda: None, secrets=secrets, session_cap=5)
    secrets.append("later_secret")
    secrets.remove("init_secret")

    ack = handler({"kind": "bug", "observed": "init_secret later_secret"})
    assert ack["status"] == "recorded"
    assert records[0]["observed"] == "[REDACTED] later_secret"

    active_principal = ["alice"]
    capped_handler = send_feedback_handler(
        sink=MemSink(),
        span_provider=lambda: None,
        context_provider=lambda: FeedbackContext(principal_id=active_principal[0]),
        session_cap=1,
    )
    assert capped_handler({"kind": "bug", "observed": "one"})["status"] == "recorded"
    active_principal[0] = "bob"
    assert capped_handler({"kind": "bug", "observed": "two"}) == {"status": "capped", "reason": "session_cap"}

    doc = (send_feedback_handler.__doc__ or "").lower()
    assert "session_cap" in doc and "per handler" in doc


def test_tool_descriptor_isolation_and_json_serialization(tmp_path: Path) -> None:
    for mod in (feedback, knowledge_flag):
        first = mod.TOOL_DESCRIPTOR
        assert type(first) is dict
        assert "TOOL_DESCRIPTOR" in dir(mod)
        assert json.loads(json.dumps(first)) == first
        first["extra"] = 1
        first["inputSchema"]["properties"]["mut"] = 1
        first["inputSchema"]["required"].append("mut")

        second = mod.TOOL_DESCRIPTOR
        assert second is not first
        assert "extra" not in second
        assert "mut" not in second["inputSchema"]["properties"]
        assert "mut" not in second["inputSchema"]["required"]

        via_fn_a = mod.tool_descriptor()
        via_fn_b = mod.tool_descriptor()
        assert via_fn_a == second and via_fn_a is not via_fn_b
        via_fn_a["inputSchema"]["properties"]["fn_mut"] = True
        assert "fn_mut" not in mod.tool_descriptor()["inputSchema"]["properties"]

        with pytest.raises(AttributeError):
            getattr(mod, "NO_SUCH_DESCRIPTOR_ATTR")

    from humax_sdk.feedback import TOOL_DESCRIPTOR as fb_desc_1
    from humax_sdk.feedback import TOOL_DESCRIPTOR as fb_desc_2
    from humax_sdk.knowledge_flag import TOOL_DESCRIPTOR as kf_desc_1
    from humax_sdk.knowledge_flag import TOOL_DESCRIPTOR as kf_desc_2

    fb_desc_1["inputSchema"]["properties"]["imp"] = 1
    assert "imp" not in fb_desc_2["inputSchema"]["properties"]
    kf_desc_1["inputSchema"]["properties"]["imp"] = 1
    assert "imp" not in kf_desc_2["inputSchema"]["properties"]

    # Handler descriptors and registered descriptors are isolated.
    h1 = send_feedback_handler(span_provider=lambda: None, fallback_to_file=False)
    h2 = send_feedback_handler(span_provider=lambda: None, fallback_to_file=False)
    h1.descriptor["inputSchema"]["properties"]["h1"] = 1  # type: ignore[attr-defined]
    assert "h1" not in h2.descriptor["inputSchema"]["properties"]  # type: ignore[attr-defined]
    assert "h1" not in feedback.TOOL_DESCRIPTOR["inputSchema"]["properties"]

    captured: list[dict[str, Any]] = []

    class RegServer:
        def register_tool(self, desc: dict[str, Any], fn: Any) -> None:
            desc["inputSchema"]["properties"]["reg"] = 1
            captured.append(desc)

    register_send_feedback_tool(RegServer(), span_provider=lambda: None, fallback_to_file=False)
    assert "reg" not in feedback.TOOL_DESCRIPTOR["inputSchema"]["properties"]

    class AddServer:
        def add_tool(self, desc: dict[str, Any], fn: Any) -> None:
            desc["inputSchema"]["properties"]["add"] = 1

    register_send_feedback_tool(AddServer(), span_provider=lambda: None, fallback_to_file=False)
    assert "add" not in feedback.TOOL_DESCRIPTOR["inputSchema"]["properties"]

    # KnowledgeFlagTool class/instance descriptors and tools/list results are isolated.
    cls_desc = KnowledgeFlagTool.descriptor
    cls_desc["inputSchema"]["properties"]["cls"] = 1
    assert "cls" not in KnowledgeFlagTool.descriptor["inputSchema"]["properties"]

    tool1 = KnowledgeFlagTool(JsonlFileFlagSink(tmp_path / "k1.jsonl"))
    tool2 = KnowledgeFlagTool(JsonlFileFlagSink(tmp_path / "k2.jsonl"))
    tool1.descriptor["inputSchema"]["properties"]["t1"] = 1
    assert "t1" not in tool2.descriptor["inputSchema"]["properties"]
    assert "t1" not in tool1.descriptor["inputSchema"]["properties"]

    ctx = TurnContext(agent_id="a1", session_id="s1")
    resp = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, tool=tool1, context=ctx)
    resp["result"]["tools"][0]["inputSchema"]["properties"]["rpc"] = 1
    resp2 = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, tool=tool1, context=ctx)
    assert "rpc" not in resp2["result"]["tools"][0]["inputSchema"]["properties"]
