"""Contract and governance guardrails for coding-agent setup prompt and skills."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from humax_sdk import mcp

SDK_ROOT = Path(__file__).resolve().parents[1]
ASSETS_ROOT = SDK_ROOT if SDK_ROOT.name == "aq-sdk" else SDK_ROOT.parent

PROMPT_PATH = ASSETS_ROOT / "PROMPT.md"
CLAUDE_SKILL_PATH = ASSETS_ROOT / "skills/humax-connect/SKILL.md"
CURSOR_RULE_PATH = ASSETS_ROOT / "skills/humax-connect/humax-connect.mdc"

ALL_SETUP_FILES: tuple[tuple[str, Path], ...] = (
    ("PROMPT.md", PROMPT_PATH),
    ("skills/humax-connect/SKILL.md", CLAUDE_SKILL_PATH),
    ("skills/humax-connect/humax-connect.mdc", CURSOR_RULE_PATH),
)

_SECRET_LITERAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("humax_live_ literal", re.compile(r"\bhumax_live_", re.IGNORECASE)),
    ("aq_live_ literal", re.compile(r"\baq_live_", re.IGNORECASE)),
    ("private key block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY")),
)

_INTERNAL_REF_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal issue number", re.compile(r"(?<!&)#\d{2,5}\b")),
    ("internal apps/api path", re.compile(r"apps/api/")),
    ("internal apps/web-ui path", re.compile(r"apps/web-ui/")),
    ("internal monorepo doc path", re.compile(r"docs/(?:api|workbench|guide|research|engagements)/")),
    ("internal aq_api module", re.compile(r"\baq_api\.")),
    ("internal PRD section", re.compile(r"PRD §")),
    ("internal research note", re.compile(r"\bresearch \d+\b")),
)

# Routes known to be refused for scoped API keys (must never appear in coding-agent instructions).
_DISALLOWED_API_KEY_ROUTE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("/v1/traces", re.compile(r"(?<!/otel)/v1/traces\b")),
    ("/final-check", re.compile(r"/final-check\b")),
    ("/bar/sign", re.compile(r"/bar/sign\b")),
    ("/decision", re.compile(r"/decision\b")),
    ("/api-keys", re.compile(r"/api-keys\b")),
    ("/retention", re.compile(r"/retention\b")),
)


def _parse_frontmatter(text: str) -> tuple[dict[str, str | bool], str]:
    """Parse simple single-level YAML frontmatter using only the standard library."""
    lines = text.splitlines()
    assert lines and lines[0].strip() == "---", "Missing opening YAML frontmatter delimiter '---'."
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    assert end_idx is not None, "Missing closing YAML frontmatter delimiter '---'."
    fields: dict[str, str | bool] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert ":" in line, f"Invalid frontmatter line: {line!r}"
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if val.lower() == "true":
            fields[key] = True
        elif val.lower() == "false":
            fields[key] = False
        else:
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            fields[key] = val
    body = "\n".join(lines[end_idx + 1 :])
    return fields, body


def _extract_json_blocks(text: str) -> list[dict]:
    blocks: list[dict] = []
    for match in re.finditer(r"```json\s*\n(.*?)```", text, flags=re.DOTALL):
        blocks.append(json.loads(match.group(1)))
    return blocks


@pytest.mark.parametrize(("label", "path"), ALL_SETUP_FILES)
def test_setup_files_exist_and_are_non_empty(label: str, path: Path) -> None:
    assert path.is_file(), f"Missing coding-agent setup asset: {label} ({path})"
    text = path.read_text(encoding="utf-8")
    assert len(text.strip()) > 200, f"Setup asset looks unexpectedly short: {label}"


def test_claude_skill_has_valid_agent_skills_frontmatter() -> None:
    text = CLAUDE_SKILL_PATH.read_text(encoding="utf-8")
    frontmatter, body = _parse_frontmatter(text)
    assert frontmatter.get("name") == "humax-connect"
    assert re.fullmatch(r"[a-z0-9-]+", str(frontmatter["name"]))
    description = frontmatter.get("description")
    assert isinstance(description, str) and len(description.strip()) >= 30
    assert "humax mcp" in description.lower() or "humax os" in description.lower()
    assert body.strip()


def test_cursor_rule_has_valid_mdc_frontmatter() -> None:
    text = CURSOR_RULE_PATH.read_text(encoding="utf-8")
    frontmatter, body = _parse_frontmatter(text)
    description = frontmatter.get("description")
    assert isinstance(description, str) and len(description.strip()) >= 30
    assert frontmatter.get("alwaysApply") is False
    assert body.strip()


@pytest.mark.parametrize(("label", "path"), ALL_SETUP_FILES)
def test_setup_files_cover_otlp_instrumentation_without_hardcoded_secrets(label: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "/v1/otel/v1/traces" in text, f"{label} must specify /v1/otel/v1/traces"
    assert "OpenTelemetry" in text, f"{label} must cover OpenTelemetry instrumentation"
    assert "OpenInference" in text, f"{label} must cover OpenInference instrumentation"
    assert "HUMAX_API_KEY" in text, f"{label} must source credentials from HUMAX_API_KEY"
    assert "HUMAX_ENDPOINT" in text, f"{label} must source endpoint from HUMAX_ENDPOINT"
    assert "Authorization" in text and "Bearer" in text, f"{label} must document Bearer auth header"
    assert "service.name" in text, f"{label} must explain service.name mapping"
    # Self-hosted wheel install with extras (Low 3).
    assert "humax-sdk[langgraph] @ https://" in text, (
        f"{label} must show self-hosted wheel install syntax with extras"
    )
    # Complete TypeScript ESM namespace import + instrumentation (Medium 3).
    assert 'import * as humax from "@humax-os/sdk"' in text, (
        f"{label} must show ESM namespace import for @humax-os/sdk"
    )
    assert 'humax.instrument("langgraph")' in text or "wrapAnthropic" in text, (
        f"{label} must show TypeScript instrumentation so init() emits spans"
    )
    assert "wrapAnthropic" in text and "modelCall" in text and "toolCall" in text, (
        f"{label} must name TypeScript client/manual span helpers"
    )
    # LiteLLM uses its own otel callback env vars without humax.init (Low 1).
    assert "LITELLM_OTEL_V2=true" in text, f"{label} must cover LiteLLM otel callback env vars"
    assert re.search(
        r"LiteLLM[\s\S]{0,350}(?:instead of(?: calling)?|without(?: calling)?|do not call)\s+`?humax\.init",
        text,
    ), f"{label} must clarify LiteLLM uses its own otel callback instead of calling humax.init()"


@pytest.mark.parametrize(("label", "path"), ALL_SETUP_FILES)
def test_setup_files_verify_first_trace_with_allowlisted_reads_only(label: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "humax doctor" in text, f"{label} must instruct checking connectivity/traces with humax doctor"
    assert "/v1/connected-agents" in text, f"{label} must check arrival via GET /v1/connected-agents"
    assert "last_trace_at" in text and "first_trace_at" in text, (
        f"{label} must check first_trace_at and last_trace_at on the matching connected agent"
    )
    assert "list_agents" in text and "doctor_preflight" in text, (
        f"{label} must name the humax mcp read tools for confirming trace arrival"
    )
    # Browser-only checks skipping under a scoped API key are expected (Low 2).
    assert re.search(r"skip", text, re.IGNORECASE) and re.search(r"browser", text, re.IGNORECASE), (
        f"{label} must note browser-only humax doctor checks reporting skip are expected for scoped API keys"
    )
    # Ordering check: MCP config step must come before the trace arrival step that calls MCP tools (Medium 4).
    mcp_step = re.search(r"^## Step 2:.*mcp", text, flags=re.IGNORECASE | re.MULTILINE)
    verify_step = re.search(r"^## Step 3:.*trace", text, flags=re.IGNORECASE | re.MULTILINE)
    assert mcp_step is not None and verify_step is not None and mcp_step.start() < verify_step.start(), (
        f"{label} must configure humax mcp (Step 2) before calling MCP tools to confirm first trace (Step 3)"
    )
    for route_label, pattern in _DISALLOWED_API_KEY_ROUTE_PATTERNS:
        assert not pattern.search(text), f"{label} must not reference non-allowlisted route {route_label!r}"


def test_mcp_configs_use_env_expansion_and_prefer_read_only() -> None:
    prompt_text = PROMPT_PATH.read_text(encoding="utf-8")
    skill_text = CLAUDE_SKILL_PATH.read_text(encoding="utf-8")
    cursor_text = CURSOR_RULE_PATH.read_text(encoding="utf-8")

    for label, text in (("PROMPT.md", prompt_text), ("SKILL.md", skill_text)):
        assert "${HUMAX_API_KEY}" in text, f"{label} must show Claude Code env expansion"
        assert "${env:HUMAX_API_KEY}" in text, f"{label} must show Cursor env expansion"
        assert "--read-only" in text, f"{label} must prefer --read-only by default"
        blocks = _extract_json_blocks(text)
        assert len(blocks) >= 2, f"{label} must provide valid JSON configs for Claude Code and Cursor"
        for cfg in blocks:
            server = cfg["mcpServers"]["humax-os"]
            assert server["command"] == "humax"
            assert server["args"][:2] == ["mcp", "--read-only"]
            assert server["env"]["HUMAX_API_KEY"] in ("${HUMAX_API_KEY}", "${env:HUMAX_API_KEY}")

    assert "${env:HUMAX_API_KEY}" in cursor_text
    assert "--read-only" in cursor_text
    cursor_blocks = _extract_json_blocks(cursor_text)
    assert len(cursor_blocks) >= 1, "Cursor rule must provide a valid JSON config block"
    server = cursor_blocks[0]["mcpServers"]["humax-os"]
    assert server["command"] == "humax"
    assert server["args"][:2] == ["mcp", "--read-only"]
    assert server["env"]["HUMAX_API_KEY"] == "${env:HUMAX_API_KEY}"

    # All three files must state the Practice row reservation behavior (Low 4) and never falsely claim
    # humax mcp defaults to --read-only when invoked without the flag.
    for label, text in (("PROMPT.md", prompt_text), ("SKILL.md", skill_text), ("humax-connect.mdc", cursor_text)):
        assert "list_dataset_rows" in text and "compare_experiments" in text, (
            f"{label} must document list_dataset_rows and compare_experiments Practice reservation"
        )
        assert re.search(r"reserve\w*.*development", text, re.IGNORECASE), (
            f"{label} must note that reading Practice rows reserves them for development even with --read-only"
        )
        assert not re.search(r"`?humax mcp`?\s+defaults?\s+to\s+`?--read-only", text, re.IGNORECASE), (
            f"{label} must not claim humax mcp CLI defaults to --read-only (flag is opt-in)"
        )


@pytest.mark.parametrize(("label", "path"), ALL_SETUP_FILES)
def test_setup_files_reference_only_valid_mcp_tools_and_never_forbidden_ones(label: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    backtick_tokens = set(re.findall(r"`([a-z][a-z0-9_]+)`", text))

    # Never mention any forbidden human-only governance tool name as a backtick tool identifier.
    forbidden_hits = sorted(backtick_tokens & set(mcp.FORBIDDEN_HUMAN_ONLY_TOOLS))
    assert not forbidden_hits, f"{label} mentions forbidden governance tool identifier(s): {forbidden_hits}"

    # Every read-only MCP tool in humax_sdk.mcp should be accurate when referenced;
    # PROMPT.md must document the full read-only tool set from humax_sdk.mcp.
    read_only_tools = {spec.name for spec in mcp.TOOLS if spec.read_only}
    all_mcp_tools = set(mcp.TOOL_BY_NAME)
    if label == "PROMPT.md":
        missing_ro = sorted(read_only_tools - backtick_tokens)
        assert not missing_ro, f"PROMPT.md is missing read-only MCP tool(s): {missing_ro}"
        missing_all = sorted(all_mcp_tools - backtick_tokens)
        assert not missing_all, f"PROMPT.md is missing MCP tool(s): {missing_all}"

    # Any snake_case identifier looking like a tool verb must be an actual MCP tool or known SDK/API field.
    tool_verb_prefix = re.compile(
        r"^(list|get|compare|doctor|estimate|run|cancel|ensure|send|sign|adopt|accept|confirm|submit|adjudicate|delete|create|record|mark)_"
    )
    known_non_tools = {
        "ensure_check",
        "list_datasets",
        "list_scorers",
        "get_dataset",
        "get_scorer",
        "get_configuration",
        "run_experiment",
        "get_tracer_provider",
    }
    suspicious = sorted(
        tok
        for tok in backtick_tokens
        if tool_verb_prefix.match(tok) and tok not in all_mcp_tools and tok not in known_non_tools
    )
    assert not suspicious, f"{label} references unknown tool-like identifier(s): {suspicious}"


@pytest.mark.parametrize(("label", "path"), ALL_SETUP_FILES)
def test_setup_files_explicitly_state_human_only_governance_boundaries(label: str, path: Path) -> None:
    lower = path.read_text(encoding="utf-8").lower()
    required_boundaries = (
        ("quality bar / Task Bar", r"sign\w* a quality bar|task bar"),
        ("accept check / judge / rule", r"accept\w* (?:or validate\w* )?a check|decides_by"),
        ("record a decision", r"record\w* a (?:release )?decision"),
        ("edit or create a dataset", r"edit\w* or creat\w* a dataset|creat\w* or edit\w* a dataset|edit\w*/creat\w* a dataset"),
        ("Final check answers", r"final check"),
        ("deploy to production", r"deploy\w* to production"),
    )
    for topic, pattern in required_boundaries:
        assert re.search(pattern, lower), f"{label} must explicitly state the boundary for {topic}"


@pytest.mark.parametrize(("label", "path"), ALL_SETUP_FILES)
def test_setup_files_have_no_hardcoded_secrets_or_internal_references(label: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    violations: list[str] = []
    for name, pattern in _SECRET_LITERAL_PATTERNS + _INTERNAL_REF_PATTERNS:
        for match in pattern.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            violations.append(f"{label}:{line_no} ({name}): {match.group(0)!r}")
    assert not violations, "Hygiene/secret violations found:\n" + "\n".join(violations)
