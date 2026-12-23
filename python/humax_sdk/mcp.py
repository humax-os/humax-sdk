"""Thin local stdio MCP server for Humax OS over ``SDK_ROUTES`` only.

    humax mcp --url https://humax.example.com --api-key "$HUMAX_API_KEY"
    humax mcp --read-only
    python -m humax_sdk.mcp

Uses only the Python standard library for JSON-RPC 2.0 over newline-delimited
JSON on stdin/stdout (no external MCP runtime dependency) and dispatches every
authenticated call through ``humax_sdk.client.Client`` against routes allowed
for scoped API keys.

Structural governance boundary: human-only governance actions (signing bars,
confirming expected answers, recording decisions, adopting versions, submitting
human review labels, deleting agents, changing retention, or minting keys) are
never exposed as MCP tools and remain structurally refused by the Humax OS API
for API keys.

Logs and diagnostics go exclusively to stderr, never stdout, and never print
API keys, bearer tokens, or embedded URL credentials.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, TextIO
from urllib.parse import urlsplit
import warnings

import httpx
from opentelemetry import trace as otel_trace
from opentelemetry.trace import Status, StatusCode

from . import __version__, doctor, tracing
from .client import Client, UUID
from .config import build, tracing_disabled
from .errors import HumaxError
from .feedback import (
    DEFAULT_SESSION_CAP as DEFAULT_FEEDBACK_SESSION_CAP, FEEDBACK_EVENT_NAME as FEEDBACK_EVENT_NAME, FEEDBACK_ID_ATTR as FEEDBACK_ID_ATTR,
    FEEDBACK_KIND_ATTR as FEEDBACK_KIND_ATTR, FEEDBACK_OBSERVED_ATTR as FEEDBACK_OBSERVED_ATTR, FEEDBACK_RETENTION_ATTR as FEEDBACK_RETENTION_ATTR,
    FEEDBACK_STATUS_ATTR as FEEDBACK_STATUS_ATTR, FEEDBACK_SUGGESTED_FIX_ATTR as FEEDBACK_SUGGESTED_FIX_ATTR, FEEDBACK_TOOL_ATTR as FEEDBACK_TOOL_ATTR,
    FeedbackSink, FileFeedbackSink, MAX_INTENT_LENGTH, MAX_OBSERVED_LENGTH as MAX_FEEDBACK_OBSERVED_LENGTH,
    MAX_SUGGESTED_FIX_LENGTH as MAX_FEEDBACK_SUGGESTED_FIX_LENGTH, MAX_TOOL_LENGTH as MAX_FEEDBACK_TOOL_LENGTH,
    TELEMETRY_RETENTION_CLASS, VALID_KINDS as FEEDBACK_KINDS, scrub_text as _scrub_text, send_feedback_handler,
)

OK, USAGE = 0, 2

JSONRPC_VERSION = "2.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

AGENT_TARGET_KINDS: dict[str, str] = {
    "agentcore_runtime": "agentcore",
    "bedrock_agent": "bedrock_agent",
    "azure_foundry_agent": "azure_foundry_agent",
    "gcp_agent_engine": "gcp_agent_engine",
    "http": "http",
}
ALLOWED_TARGET_KINDS = frozenset(AGENT_TARGET_KINDS.values())
JUDGE_BUDGET_KINDS = frozenset({"azure_foundry_agent", "gcp_agent_engine"})
BUDGET_SCOPES = frozenset({"combined", "judges", "http_judges"})
ROW_SCOPES = frozenset({"development"})
EXPERIMENT_ROLES = frozenset({"current", "candidate"})
EXPERIMENT_SOURCES = frozenset({"playground", "experiments", "sdk"})
CONFIG_LABELS = frozenset({"dev", "staging", "prod"})
ISSUE_STATUSES = ("open", "confirmed", "fixing", "resolved", "reopened", "dismissed")
ISSUE_KINDS = ("cluster", "pattern", "investigation", "cost_cause", "check_health", "alert", "trend", "red_team")

_SAFE_PATH_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_COMMIT_SHA = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
_CONFIG_VERSION = re.compile(r"^[0-9a-f]{64}$")

INTENT_DESCRIPTION = "why you are calling this tool, in one sentence"
TOOL_INTENT_ATTR = "aq.tool.intent"
TOOL_INTENT_RETENTION_ATTR = "aq.tool.intent.retention_class"
_UNSET = object()

# Human-only governance tools that must NEVER be exposed by humax mcp.
FORBIDDEN_HUMAN_ONLY_TOOLS = frozenset({
    "sign_bar",
    "adopt",
    "accept",
    "confirm_expected",
    "submit_label",
    "adjudicate",
    "delete_agent",
    "change_retention",
    "create_api_key",
    "record_decision",
    "set_experiment_role",
    "sign_off",
    "mark_final_check",
    "accept_proposal",
    "refuse_proposal",
    "change_issue_status",
})

SERVER_INSTRUCTIONS = (
    "Humax OS local MCP server backed strictly by scoped SDK API routes. "
    "Use read tools to inspect agents, datasets, checks, tasks, experiments, verdicts, and comparisons, "
    "and bounded run tools to estimate or start budgeted candidate runs. "
    "Read, tune, estimate, and run on assigned Practice rows only. Read questions stay in Practice. "
    "Reserve Final check rows for an independent human check. "
    "Read the issue queue, and propose an alert, a tracked pattern, a discovery budget or an investigation. "
    "A proposal changes nothing until a signed-in person accepts it in Humax OS. "
    "Human-only governance actions (signing quality bars, confirming expected answers, adjudicating labels, "
    "and adopting changes) always require a signed-in person in Humax OS."
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    title: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool
    sdk_routes: tuple[tuple[str, str], ...]
    handler_name: str

    def as_mcp_tool(self) -> dict[str, Any]:
        # These reads reserve the Practice rows they disclose, even in inspection mode.
        reads_without_reserving = self.read_only and self.name not in {"list_dataset_rows", "compare_experiments"}
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "title": self.title,
                "readOnlyHint": reads_without_reserving,
                "destructiveHint": False,
                "idempotentHint": reads_without_reserving,
                "openWorldHint": False,
            },
        }


def _propose_tool(name: str, title: str, what: str, properties: dict[str, Any], required: tuple[str, ...]) -> ToolSpec:
    """A tool that only stores a request. A signed-in person accepts or refuses it in Humax OS."""
    return ToolSpec(
        name=name,
        title=title,
        description=f"{what} Nothing changes until a signed-in person accepts the proposal in Humax OS. It ends after 14 days "
                    "(POST /v1/agent-proposals).",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Connected agent ID."},
                **properties,
                "reason": {
                    "type": "string",
                    "maxLength": 300,
                    "description": "Why, in one or two short sentences of plain text. The person who decides reads it.",
                },
            },
            "required": ["agent_id", *required],
            "additionalProperties": False,
        },
        read_only=False,
        sdk_routes=(("POST", "/v1/agent-proposals"),),
        handler_name=f"_tool_{name}",
    )


def _with_intent(spec: ToolSpec) -> ToolSpec:
    props = dict(spec.input_schema.get("properties") or {})
    props["intent"] = {"type": "string", "description": INTENT_DESCRIPTION}
    return ToolSpec(
        name=spec.name,
        title=spec.title,
        description=spec.description,
        input_schema={**spec.input_schema, "properties": props},
        read_only=spec.read_only,
        sdk_routes=spec.sdk_routes,
        handler_name=spec.handler_name,
    )


_BASE_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="list_agents",
        title="List connected agents",
        description="List connected agents visible to the API key in Humax OS (GET /v1/connected-agents).",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        read_only=True,
        sdk_routes=(("GET", "/v1/connected-agents"),),
        handler_name="_tool_list_agents",
    ),
    ToolSpec(
        name="list_tasks",
        title="List agent tasks",
        description="List configured evaluation tasks and their signed bar summaries (GET /v1/agent-tasks).",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Optional connected agent ID to filter tasks."},
            },
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/agent-tasks"),),
        handler_name="_tool_list_tasks",
    ),
    ToolSpec(
        name="list_datasets",
        title="List datasets",
        description="List test sets (datasets) saved in Humax OS (GET /v1/datasets).",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        read_only=True,
        sdk_routes=(("GET", "/v1/datasets"),),
        handler_name="_tool_list_datasets",
    ),
    ToolSpec(
        name="list_dataset_rows",
        title="List dataset rows",
        description="Read a page of assigned Practice questions. Read questions stay reserved for development.",
        input_schema={
            "type": "object",
            "properties": {
                "dataset_id": {"type": "string", "description": "Dataset ID."},
                "version": {"type": "integer", "minimum": 1, "description": "Optional dataset version number."},
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "default": 50,
                    "description": "Maximum number of rows to return (1 to 200, default 50).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Pagination offset (default 0).",
                },
            },
            "required": ["dataset_id"],
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/datasets/{dataset_id}/rows"),),
        handler_name="_tool_list_dataset_rows",
    ),
    ToolSpec(
        name="list_checks",
        title="List checks",
        description="List saved checks (scorers) in Humax OS (GET /v1/scorers).",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        read_only=True,
        sdk_routes=(("GET", "/v1/scorers"),),
        handler_name="_tool_list_checks",
    ),
    ToolSpec(
        name="list_experiments",
        title="List experiments",
        description="List recent test runs (experiments) in Humax OS (GET /v1/experiments).",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Optional connected agent ID filter."},
                "dataset_id": {"type": "string", "description": "Optional dataset ID filter."},
                "role": {"type": "string", "enum": ["current", "candidate"], "description": "Optional experiment role."},
                "source": {
                    "type": "string",
                    "enum": ["playground", "experiments", "sdk"],
                    "description": "Optional experiment source.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "default": 20,
                    "description": "Maximum number of experiments to return (1 to 200, default 20).",
                },
            },
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/experiments"),),
        handler_name="_tool_list_experiments",
    ),
    ToolSpec(
        name="get_experiment",
        title="Get experiment",
        description="Inspect one experiment's status, progress, scores, and summary (GET /v1/experiments/{experiment_id}).",
        input_schema={
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string", "description": "Experiment ID."},
                "include_development_check": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include frozen development must-pass observations when available.",
                },
            },
            "required": ["experiment_id"],
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/experiments/{experiment_id}"),),
        handler_name="_tool_get_experiment",
    ),
    ToolSpec(
        name="get_verdict",
        title="Get task bar verdict",
        description="Read the server's verdict for an experiment against a task's signed Task Bar (GET /v1/experiments/{experiment_id}/verdict).",
        input_schema={
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string", "description": "Experiment ID."},
                "task_id": {"type": "string", "description": "Task ID with a signed bar."},
            },
            "required": ["experiment_id", "task_id"],
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/experiments/{experiment_id}/verdict"),),
        handler_name="_tool_get_verdict",
    ),
    ToolSpec(
        name="compare_experiments",
        title="Compare two experiments",
        description="Run a paired statistical comparison between a base and candidate experiment (GET /v1/compare).",
        input_schema={
            "type": "object",
            "properties": {
                "base": {"type": "string", "description": "Base experiment ID."},
                "candidate": {"type": "string", "description": "Candidate experiment ID."},
                "slices": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional slice dimensions to compare.",
                },
                "slice_min_difference": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                    "description": "Optional smallest slice difference worth detecting (requires slices).",
                },
            },
            "required": ["base", "candidate"],
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/compare"),),
        handler_name="_tool_compare_experiments",
    ),
    ToolSpec(
        name="get_configuration_label",
        title="Get configuration label",
        description="Fetch and hash-verify the saved configuration bundle at an agent environment label (GET /v1/connected-agents/{agent_id}/configuration-label).",
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Connected agent UUID."},
                "label": {
                    "type": "string",
                    "enum": ["dev", "staging", "prod"],
                    "default": "prod",
                    "description": "Environment label (dev, staging, or prod). Default: prod.",
                },
            },
            "required": ["agent_id"],
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/connected-agents/{agent_id}/configuration-label"),),
        handler_name="_tool_get_configuration_label",
    ),
    ToolSpec(
        name="list_issues",
        title="List issues",
        description=(
            "List one agent's problems that Humax OS found, the most severe first, with the facts behind each severity "
            "(GET /v1/agent-issues)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Connected agent ID."},
                "status": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(ISSUE_STATUSES)},
                    "description": "Only issues with one of these statuses. Every status when omitted.",
                },
                "kind": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(ISSUE_KINDS)},
                    "description": "Only issues that one of these sources found. Every source when omitted.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "default": 50,
                    "description": "Maximum number of issues to return (1 to 500, default 50).",
                },
            },
            "required": ["agent_id"],
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/agent-issues"),),
        handler_name="_tool_list_issues",
    ),
    ToolSpec(
        name="get_issue",
        title="Get issue",
        description=(
            "Read one issue with the IDs of its requests and the changes linked as its fix "
            "(GET /v1/agent-issues/{issue_id})."
        ),
        input_schema={
            "type": "object",
            "properties": {"issue_id": {"type": "string", "description": "Issue ID from list_issues."}},
            "required": ["issue_id"],
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/agent-issues/{issue_id}"),),
        handler_name="_tool_get_issue",
    ),
    ToolSpec(
        name="doctor_preflight",
        title="Doctor preflight check",
        description="Run strictly read-only Humax OS connectivity, readiness, auth, and connected-agent preflight checks (never exposes secrets).",
        input_schema={
            "type": "object",
            "properties": {
                "timeout": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "maximum": 60,
                    "default": 10,
                    "description": "Per-request timeout in seconds (default 10).",
                },
            },
            "additionalProperties": False,
        },
        read_only=True,
        sdk_routes=(("GET", "/v1/connected-agents"),),
        handler_name="_tool_doctor_preflight",
    ),
    ToolSpec(
        name="estimate_experiment",
        title="Estimate experiment cost",
        description=(
            "Estimate calls, cost, and statistical planning for a connected-agent experiment before running it "
            "(POST /v1/experiments/estimate). Reports can_start=false with code='judge_not_validated' when an "
            "override-driven change run waits for unvalidated bar judges."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Connected agent ID."},
                "dataset_id": {"type": "string", "description": "Dataset ID."},
                "target_kind": {
                    "type": "string",
                    "enum": ["agentcore", "bedrock_agent", "azure_foundry_agent", "gcp_agent_engine", "http"],
                    "description": "Optional connected target kind. Resolved automatically from the connected agent when omitted.",
                },
                "scorer_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 10,
                    "description": "Optional list of scorer IDs (up to 10).",
                },
                "dataset_version": {"type": "integer", "minimum": 1, "description": "Optional dataset version number."},
                "row_scope": {
                    "type": "string",
                    "enum": ["development"], "default": "development",
                    "description": "Use assigned Practice rows only.",
                },
                "repeats": {"type": "integer", "minimum": 1, "maximum": 5, "default": 1, "description": "Attempts per row (1 to 5)."},
                "budget_usd": {
                    "oneOf": [{"type": "string"}, {"type": "number"}],
                    "description": "Optional USD budget to check against the estimate.",
                },
                "budget_scope": {
                    "type": "string",
                    "enum": ["combined", "judges", "http_judges"],
                    "description": "Budget scope: 'combined' for metered AWS targets, or 'judges' / 'http_judges' for Foundry, Vertex, and HTTP targets.",
                },
                "request_limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Request limit (1 to 100) for judge-only budget scopes (Foundry, Vertex, HTTP).",
                },
                "agent_endpoint": {"type": "string", "description": "Optional AgentCore endpoint name or same-origin HTTP URL."},
                "commit_sha": {"type": "string", "description": "Optional 40 or 64 character hex commit SHA."},
                "config_version": {"type": "string", "description": "Optional 64 character lowercase hex configuration bundle ID."},
                "overrides": {
                    "type": "object",
                    "properties": {
                        "system_prompt": {"type": "string"},
                        "model_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                    "description": "Optional target overrides (system_prompt, model_id).",
                },
            },
            "required": ["agent_id", "dataset_id"],
            "additionalProperties": False,
        },
        read_only=False,
        sdk_routes=(("GET", "/v1/connected-agents"), ("POST", "/v1/experiments/estimate")),
        handler_name="_tool_estimate_experiment",
    ),
    ToolSpec(
        name="run_experiment",
        title="Run bounded experiment",
        description=(
            "Start a budgeted candidate experiment against a connected agent (POST /v1/experiments). "
            "Requires an explicit budget_usd (clamped by the server's SDK ceiling); supports budget_scope='judges' "
            "and request_limit for Azure Foundry, GCP Agent Engine, and HTTP targets. "
            "Override-driven runs wait for every judge on any covering live task's signed bar to be validated "
            "(409 judge_not_validated); non-override runs remain allowed."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "Connected agent ID."},
                "dataset_id": {"type": "string", "description": "Dataset ID."},
                "budget_usd": {
                    "oneOf": [{"type": "string"}, {"type": "number"}],
                    "description": "Required USD budget cap (for example '2.50'). Clamped to server SDK ceiling.",
                },
                "name": {"type": "string", "minLength": 1, "maxLength": 200, "description": "Optional experiment name."},
                "target_kind": {
                    "type": "string",
                    "enum": ["agentcore", "bedrock_agent", "azure_foundry_agent", "gcp_agent_engine", "http"],
                    "description": "Optional connected target kind. Resolved automatically from the connected agent when omitted.",
                },
                "scorer_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 10,
                    "description": "Optional list of scorer IDs (up to 10).",
                },
                "dataset_version": {"type": "integer", "minimum": 1, "description": "Optional dataset version number."},
                "row_scope": {
                    "type": "string",
                    "enum": ["development"], "default": "development",
                    "description": "Use assigned Practice rows only.",
                },
                "repeats": {"type": "integer", "minimum": 1, "maximum": 5, "default": 1, "description": "Attempts per row (1 to 5)."},
                "concurrency": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 16,
                    "default": 4,
                    "description": "Concurrency for metered targets (forced to 1 for judge-only budget scopes).",
                },
                "budget_scope": {
                    "type": "string",
                    "enum": ["combined", "judges", "http_judges"],
                    "description": "Budget scope: 'combined' for metered AWS targets, or 'judges' / 'http_judges' for Foundry, Vertex, and HTTP targets.",
                },
                "request_limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Request limit (1 to 100) for judge-only budget scopes (Foundry, Vertex, HTTP).",
                },
                "agent_endpoint": {"type": "string", "description": "Optional AgentCore endpoint name or same-origin HTTP URL."},
                "commit_sha": {"type": "string", "description": "Optional 40 or 64 character hex commit SHA."},
                "config_version": {"type": "string", "description": "Optional 64 character lowercase hex configuration bundle ID."},
                "overrides": {
                    "type": "object",
                    "properties": {
                        "system_prompt": {"type": "string"},
                        "model_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                    "description": "Optional target overrides (system_prompt, model_id).",
                },
            },
            "required": ["agent_id", "dataset_id", "budget_usd"],
            "additionalProperties": False,
        },
        read_only=False,
        sdk_routes=(("GET", "/v1/connected-agents"), ("POST", "/v1/experiments")),
        handler_name="_tool_run_experiment",
    ),
    ToolSpec(
        name="cancel_experiment",
        title="Cancel experiment",
        description="Cancel an active SDK-started experiment (POST /v1/experiments/{experiment_id}/cancel).",
        input_schema={
            "type": "object",
            "properties": {
                "experiment_id": {"type": "string", "description": "Experiment ID to cancel."},
            },
            "required": ["experiment_id"],
            "additionalProperties": False,
        },
        read_only=False,
        sdk_routes=(("POST", "/v1/experiments/{experiment_id}/cancel"),),
        handler_name="_tool_cancel_experiment",
    ),
    ToolSpec(
        name="ensure_reported_check",
        title="Ensure reported check",
        description=(
            "Create or reconcile a check of kind 'reported' (GET /v1/scorers, POST /v1/scorers, PUT /v1/scorers/{scorer_id}). "
            "API keys can only create reported checks and can never set decides_by='rule' (a person sets Rule in Humax OS)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 200, "description": "Check name."},
                "decides_by": {
                    "type": "string",
                    "enum": ["model", "rule"],
                    "default": "model",
                    "description": "Whether a model or rule decides the check (API keys may only set 'model'; 'rule' is left to a person).",
                },
                "threshold": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Optional pass mark between 0 and 1.",
                },
                "description": {
                    "type": "string",
                    "maxLength": 2000,
                    "description": "Optional description of what your code checks.",
                },
                "fill_decides_by": {
                    "type": "boolean",
                    "default": True,
                    "description": "When false, return an existing reported check unchanged even if decides_by is unset.",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        read_only=False,
        sdk_routes=(
            ("GET", "/v1/scorers"),
            ("POST", "/v1/scorers"),
            ("PUT", "/v1/scorers/{scorer_id}"),
        ),
        handler_name="_tool_ensure_reported_check",
    ),
    _propose_tool(
        "propose_alert", "Propose an alert", "Propose an alert rule for one agent. A person adds a webhook later, if they want one.",
        {
            "name": {"type": "string", "minLength": 1, "maxLength": 120, "description": "A short name for the alert."},
            "metric": {
                "type": "string",
                "enum": ["error_rate", "latency_p95_ms", "cost_per_day_usd", "score_mean", "provider_quota", "throttle_rate"],
                "description": "What the alert measures.",
            },
            "threshold": {"type": "number", "description": "The value that fires the alert. Shares are 0 to 1, for example 0.05."},
            "comparison": {
                "type": "string",
                "enum": ["above", "below"],
                "description": "Which side of the threshold fires. The usual side of the metric when omitted.",
            },
            "window_minutes": {"type": "integer", "minimum": 5, "maximum": 1440, "default": 60, "description": "How far back it looks."},
            "min_traces": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10000,
                "default": 5,
                "description": "The fewest requests in the window that can fire it.",
            },
            "cooldown_minutes": {"type": "integer", "minimum": 5, "maximum": 10080, "default": 60, "description": "The shortest time between two messages."},
            "scorer_id": {"type": "string", "description": "The check to watch, for a score metric."},
            "tool_name": {"type": "string", "maxLength": 120, "description": "Provider quota only: the tool to count."},
            "warn_share": {"type": "number", "description": "Provider quota only: the share of the limit that sends a warning."},
            "reset_day": {
                "type": "integer",
                "minimum": 1,
                "maximum": 28,
                "description": "Provider quota only: the day of the month the provider resets the plan.",
            },
        },
        ("name", "metric", "threshold"),
    ),
    _propose_tool(
        "propose_pattern", "Propose tracking a pattern", "Propose to track a pattern that Humax OS found, so it is counted every day.",
        {"pattern_id": {
            "type": "string",
            "description": "The source.id of an issue from list_issues whose source.kind is 'pattern' or 'investigation'.",
        }},
        ("pattern_id",),
    ),
    _propose_tool(
        "propose_discovery_budget", "Propose a discovery budget",
        "Propose the most that failure discovery and the trace investigator may spend on one agent in a month.",
        {"monthly_budget_usd": {
            "oneOf": [{"type": "string"}, {"type": "number"}],
            "description": "US dollars for each month, for example '25.00'. '0' stops the spending.",
        }},
        ("monthly_budget_usd",),
    ),
    _propose_tool(
        "propose_investigation", "Propose an investigation",
        "Propose one question about an agent's requests and test results for a model to answer. It costs money, and it starts only when a person accepts.",
        {
            "title": {"type": "string", "minLength": 1, "maxLength": 120, "description": "A short title."},
            "question": {"type": "string", "minLength": 3, "maxLength": 1000, "description": "The question to answer."},
            "budget_usd": {
                "oneOf": [{"type": "string"}, {"type": "number"}],
                "description": "The most it may cost in US dollars, for example '2.00'. The person sees this amount.",
            },
            "window_days": {"type": "integer", "minimum": 1, "maximum": 30, "default": 7, "description": "How many days of requests it reads."},
            "sources": {
                "type": "array",
                "items": {"type": "string", "enum": ["requests", "tests"]},
                "minItems": 1,
                "maxItems": 2,
                "description": "What it reads. Both when omitted.",
            },
        },
        ("title", "question", "budget_usd"),
    ),
    ToolSpec(
        name="send_feedback",
        title="Send tool feedback",
        description=(
            "Report a bug, confusing behavior, missing capability, or slowness encountered while using Humax OS tools. "
            "Write-only and non-blocking: records scrubbed feedback on the call's recording span (or local JSONL file "
            "sink when tracing is disabled) up to the session cap and returns 'recorded', 'capped', or 'ignored'."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "tool": {
                    "type": "string",
                    "maxLength": MAX_FEEDBACK_TOOL_LENGTH,
                    "description": "Optional name of the tool the feedback is about.",
                },
                "kind": {
                    "type": "string",
                    "enum": list(FEEDBACK_KINDS),
                    "description": "Category of feedback: bug, confusing, missing, slow, or other.",
                },
                "observed": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_FEEDBACK_OBSERVED_LENGTH,
                    "description": "Concise description of what happened or got in the way.",
                },
                "suggested_fix": {
                    "type": "string",
                    "maxLength": MAX_FEEDBACK_SUGGESTED_FIX_LENGTH,
                    "description": "Optional suggested fix or improvement.",
                },
            },
            "required": ["kind", "observed"],
            "additionalProperties": False,
        },
        read_only=False,
        sdk_routes=(),
        handler_name="_tool_send_feedback",
    ),
)

TOOLS: tuple[ToolSpec, ...] = tuple(_with_intent(spec) for spec in _BASE_TOOLS)

TOOL_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in TOOLS}


def _resolve_url(explicit: str | None) -> str | None:
    for candidate in (
        explicit,
        os.environ.get("HUMAX_ENDPOINT"),
        os.environ.get("AQ_ENDPOINT"),
        os.environ.get("HUMAX_API_URL"),
        os.environ.get("AQ_API_URL"),
    ):
        if candidate and candidate.strip():
            return candidate.strip().rstrip("/")
    return None


def _resolve_api_key(explicit: str | None) -> str | None:
    for candidate in (
        explicit,
        os.environ.get("HUMAX_API_KEY"),
        os.environ.get("AQ_API_KEY"),
    ):
        if candidate and candidate.strip():
            return candidate.strip()
    return None


def _resolve_trace_service(explicit: str | None) -> str | None:
    for candidate in (explicit, os.environ.get("HUMAX_MCP_TRACE_SERVICE")):
        if candidate and candidate.strip():
            return candidate.strip()
    return None


def _extract_url_secrets(url: str | None) -> list[str]:
    if not url:
        return []
    parts = urlsplit(url)
    out: list[str] = []
    if parts.username and parts.password:
        out.append(f"{parts.username}:{parts.password}")
    if parts.password:
        out.append(parts.password)
    return out


def _scrub_value(value: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return _scrub_text(value, secrets)
    if isinstance(value, list):
        return [_scrub_value(item, secrets) for item in value]
    if isinstance(value, tuple):
        return [_scrub_value(item, secrets) for item in value]
    if isinstance(value, dict):
        return {
            (_scrub_text(k, secrets) if isinstance(k, str) else k): _scrub_value(v, secrets)
            for k, v in value.items()
        }
    return value


def _require_path_id(arguments: dict[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise HumaxError(f"{key} is required and must be a non-empty string.", f"Pass a valid {key}.")
    cleaned = value.strip()
    if ".." in cleaned or not _SAFE_PATH_ID.fullmatch(cleaned):
        raise HumaxError(f"{key} contains invalid characters.", f"Pass a valid Humax OS ID for {key}.")
    return cleaned


def _optional_path_id(arguments: dict[str, Any], key: str) -> str | None:
    if key not in arguments or arguments[key] is None:
        return None
    return _require_path_id(arguments, key)


def _optional_int(arguments: dict[str, Any], key: str, *, minimum: int, maximum: int | None = None,
                  default: int | None = None) -> int | None:
    if key not in arguments or arguments[key] is None:
        return default
    value = arguments[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise HumaxError(f"{key} must be an integer.", f"Pass an integer for {key}.")
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        raise HumaxError(f"{key} must be {bounds}.", f"Pass a value {bounds} for {key}.")
    return value


def _optional_bool(arguments: dict[str, Any], key: str, *, default: bool = False) -> bool:
    if key not in arguments or arguments[key] is None:
        return default
    value = arguments[key]
    if not isinstance(value, bool):
        raise HumaxError(f"{key} must be a boolean.", f"Pass true or false for {key}.")
    return value


def _optional_enum(arguments: dict[str, Any], key: str, allowed: frozenset[str],
                   *, default: str | None = None) -> str | None:
    if key not in arguments or arguments[key] is None:
        return default
    value = arguments[key]
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise HumaxError(f"{key} must be one of: {choices}.", f"Pass a valid value for {key}.")
    return value


def _optional_string_list(arguments: dict[str, Any], key: str, *, max_items: int | None = None,
                          safe_ids: bool = False) -> list[str]:
    if key not in arguments or arguments[key] is None:
        return []
    value = arguments[key]
    if not isinstance(value, list):
        raise HumaxError(f"{key} must be a list of strings.", f"Pass a JSON array of strings for {key}.")
    if max_items is not None and len(value) > max_items:
        raise HumaxError(f"{key} accepts at most {max_items} items.", f"Pass at most {max_items} items in {key}.")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise HumaxError(f"Every item in {key} must be a non-empty string.", f"Check the values in {key}.")
        cleaned = item.strip()
        if safe_ids and (".." in cleaned or not _SAFE_PATH_ID.fullmatch(cleaned)):
            raise HumaxError(f"An item in {key} contains invalid characters.", f"Pass valid IDs in {key}.")
        out.append(cleaned)
    return out


def _parse_budget_usd(raw: Any, *, required: bool) -> str | None:
    if raw is None:
        if required:
            raise HumaxError(
                "budget_usd is required to start an experiment.",
                "Pass a positive USD budget such as '2.50'. The server clamps it to its SDK budget ceiling.",
            )
        return None
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        raise HumaxError("budget_usd must be a positive number or decimal string.", "Pass a value such as '2.50'.")
    text = raw.strip() if isinstance(raw, str) else str(raw)
    if not text:
        raise HumaxError("budget_usd cannot be empty.", "Pass a positive USD budget such as '2.50'.")
    try:
        dec = Decimal(text)
    except InvalidOperation:
        raise HumaxError("budget_usd must be a valid decimal amount.", "Pass a positive USD budget such as '2.50'.") from None
    if not dec.is_finite() or dec <= 0:
        raise HumaxError("budget_usd must be greater than 0.", "Pass a positive USD budget such as '2.50'.")
    return format(dec, "f")


def _parse_overrides(raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise HumaxError("overrides must be an object with optional system_prompt and model_id.", "Pass a JSON object.")
    unknown = set(raw) - {"system_prompt", "model_id"}
    if unknown:
        names = ", ".join(sorted(unknown))
        raise HumaxError(f"Unsupported override field(s): {names}.", "Only system_prompt and model_id are allowed.")
    out: dict[str, str] = {}
    for key in ("system_prompt", "model_id"):
        if key in raw and raw[key] is not None:
            val = raw[key]
            if not isinstance(val, str):
                raise HumaxError(f"overrides.{key} must be a string.", f"Pass text for overrides.{key}.")
            out[key] = val
    return out


class MCPServer:
    """Thin local stdio MCP server backed exclusively by ``humax_sdk.Client`` and ``SDK_ROUTES``."""

    def __init__(
        self,
        *,
        url: str | None = None,
        api_key: str | None = None,
        read_only: bool = False,
        timeout: float = 60.0,
        feedback_session_cap: int = DEFAULT_FEEDBACK_SESSION_CAP,
        feedback_file: str | Path | None = None,
        feedback_sink: FeedbackSink | None | object = _UNSET,
        trace_service: str | None = None,
        client: Client | None = None,
        transport: httpx.BaseTransport | None = None,
        err: TextIO | None = None,
    ) -> None:
        if isinstance(feedback_session_cap, bool) or not isinstance(feedback_session_cap, int) or feedback_session_cap < 0:
            raise ValueError(f"feedback_session_cap must be an integer >= 0, got {feedback_session_cap!r}")
        self.url = _resolve_url(url) if client is None else client.config.endpoint
        self._api_key = _resolve_api_key(api_key) if client is None else client.config.api_key
        self.read_only = bool(read_only)
        self.timeout = float(timeout)
        self.feedback_session_cap = feedback_session_cap
        self._feedback_sink: FeedbackSink | None = (
            FileFeedbackSink(feedback_file) if feedback_sink is _UNSET else feedback_sink  # type: ignore[assignment]
        )
        self.trace_service = _resolve_trace_service(trace_service)
        self._tracing_enabled = False
        self._client = client
        self._owns_client = client is None
        self._transport = transport
        self._err = err or sys.stderr

        secrets: list[str] = []
        if self._api_key:
            secrets.append(self._api_key)
        if grant := os.environ.get("HUMAX_FINAL_CHECK_GRANT", "").strip():
            secrets.append(grant)
        secrets.extend(_extract_url_secrets(self.url))
        self._secrets: tuple[str, ...] = tuple(dict.fromkeys(s for s in secrets if s))
        self._feedback_handler = send_feedback_handler(
            fallback_sink=self._feedback_sink, session_cap=self.feedback_session_cap,
            span_provider=lambda: otel_trace.get_current_span(), emit_event=True, secrets=self._secrets,
        )
        if self.trace_service and self.url and self._api_key and not tracing_disabled():
            tracing.setup(build(self.trace_service, self._api_key, self.url, None))
            self._tracing_enabled = True

    def close(self) -> None:
        if self._tracing_enabled:
            try:
                tracing.flush()
            except Exception:  # noqa: BLE001 - best-effort flush on shutdown
                pass
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def _log_err(self, message: str) -> None:
        print(_scrub_text(message, self._secrets), file=self._err, flush=True)

    def _get_client(self) -> Client:
        if self._client is not None:
            return self._client
        cfg = build(None, self._api_key, self.url, None)
        self._client = Client(cfg, transport=self._transport, timeout_s=self.timeout)
        return self._client

    def exposed_tools(self) -> tuple[ToolSpec, ...]:
        if self.read_only:
            return tuple(spec for spec in TOOLS if spec.read_only)
        return TOOLS

    # ── Tool handlers (strictly backed by SDK_ROUTES) ────────────────────

    def _tool_list_agents(self, args: dict[str, Any]) -> Any:
        return self._get_client().agents()

    def _tool_list_tasks(self, args: dict[str, Any]) -> Any:
        agent_id = _optional_path_id(args, "agent_id")
        return self._get_client().tasks(agent_id=agent_id)

    def _tool_list_datasets(self, args: dict[str, Any]) -> Any:
        return self._get_client().datasets()

    def _tool_list_dataset_rows(self, args: dict[str, Any]) -> Any:
        dataset_id = _require_path_id(args, "dataset_id")
        version = _optional_int(args, "version", minimum=1)
        limit = _optional_int(args, "limit", minimum=1, maximum=200, default=50)
        offset = _optional_int(args, "offset", minimum=0, default=0)
        rows = self._get_client().get(
            f"/v1/datasets/{dataset_id}/rows",
            split="development",
            version=version,
            limit=limit,
            offset=offset,
        )

        # Older hosts can ignore a query parameter. Never hand an unverified row to the coding agent.
        if not isinstance(rows, list) or any(not isinstance(row, dict) or row.get("split") != "development" for row in rows):
            raise HumaxError("The server returned a row outside Practice.", "Use a host with Practice-only SDK access.")
        return rows

    def _tool_list_checks(self, args: dict[str, Any]) -> Any:
        return self._get_client().scorers()

    def _tool_list_experiments(self, args: dict[str, Any]) -> Any:
        agent_id = _optional_path_id(args, "agent_id")
        dataset_id = _optional_path_id(args, "dataset_id")
        role = _optional_enum(args, "role", EXPERIMENT_ROLES)
        source = _optional_enum(args, "source", EXPERIMENT_SOURCES)
        limit = _optional_int(args, "limit", minimum=1, maximum=200, default=20)
        return self._get_client().get(
            "/v1/experiments",
            agent_id=agent_id,
            dataset_id=dataset_id,
            role=role,
            source=source,
            limit=limit,
        )

    def _tool_get_experiment(self, args: dict[str, Any]) -> Any:
        experiment_id = _require_path_id(args, "experiment_id")
        include_dev = _optional_bool(args, "include_development_check", default=False)
        if include_dev:
            return self._get_client().get(f"/v1/experiments/{experiment_id}", development_must_pass="true")
        return self._get_client().experiment(experiment_id)

    def _tool_get_verdict(self, args: dict[str, Any]) -> Any:
        experiment_id = _require_path_id(args, "experiment_id")
        task_id = _require_path_id(args, "task_id")
        return self._get_client().task_verdict(experiment_id, task_id)

    def _tool_compare_experiments(self, args: dict[str, Any]) -> Any:
        base = _require_path_id(args, "base")
        candidate = _require_path_id(args, "candidate")
        slices = _optional_string_list(args, "slices")
        diff_raw = args.get("slice_min_difference")
        slice_min_difference: float | None = None
        if diff_raw is not None:
            if isinstance(diff_raw, bool) or not isinstance(diff_raw, (int, float)) or not math.isfinite(diff_raw):
                raise HumaxError("slice_min_difference must be a finite number above 0 and at most 1.")
            if not (0.0 < float(diff_raw) <= 1.0):
                raise HumaxError("slice_min_difference must be above 0 and at most 1.")
            if not slices:
                raise HumaxError("slice_min_difference requires slices.", "Pass one or more slice dimension names.")
            slice_min_difference = float(diff_raw)
        return self._get_client().compare(
            base,
            candidate,
            slices=slices,
            slice_min_difference=slice_min_difference,
        )

    def _tool_get_configuration_label(self, args: dict[str, Any]) -> Any:
        agent_id = args.get("agent_id")
        if not isinstance(agent_id, str) or not UUID.fullmatch(agent_id.strip()):
            raise HumaxError(
                "A configuration lookup needs a connected agent UUID.",
                "Pass the agent ID shown in Humax OS, not its name or endpoint.",
            )
        label = _optional_enum(args, "label", CONFIG_LABELS, default="prod") or "prod"
        return self._get_client().configuration(agent_id.strip(), label)

    def _tool_list_issues(self, args: dict[str, Any]) -> Any:
        agent_id = _require_path_id(args, "agent_id")
        picked = {key: _optional_string_list(args, key) for key in ("status", "kind")}
        for key, allowed in (("status", ISSUE_STATUSES), ("kind", ISSUE_KINDS)):
            if unknown := set(picked[key]) - set(allowed):
                raise HumaxError(f"Unknown {key}: {', '.join(sorted(unknown))}.", f"Use one of: {', '.join(allowed)}.")
        limit = _optional_int(args, "limit", minimum=1, maximum=500, default=50)
        return self._get_client().get("/v1/agent-issues", agent_id=agent_id, limit=limit, **{k: v or None for k, v in picked.items()})

    def _tool_get_issue(self, args: dict[str, Any]) -> Any:
        issue_id = _require_path_id(args, "issue_id")
        return self._get_client().get(f"/v1/agent-issues/{issue_id}")

    def _propose(self, kind: str, args: dict[str, Any], **checked: Any) -> Any:
        """Store one proposal. The server checks every value and changes nothing else."""
        spec = TOOL_BY_NAME[f"propose_{kind}"]
        for key in spec.input_schema["required"]:
            if args.get(key) is None or args[key] == "":
                raise HumaxError(f"{key} is required.", f"Pass {key}. See this tool's inputSchema.")
        sent = {key: value for key, value in args.items() if value is not None}
        return self._get_client().post("/v1/agent-proposals", {**sent, **checked, "kind": kind, "agent_id": _require_path_id(args, "agent_id")})

    def _tool_propose_alert(self, args: dict[str, Any]) -> Any:
        return self._propose("alert", args)

    def _tool_propose_pattern(self, args: dict[str, Any]) -> Any:
        return self._propose("pattern", args)

    def _tool_propose_discovery_budget(self, args: dict[str, Any]) -> Any:
        return self._propose("discovery_budget", args)

    def _tool_propose_investigation(self, args: dict[str, Any]) -> Any:
        budget = _parse_budget_usd(args.get("budget_usd"), required=False)
        return self._propose("investigation", args, **({} if budget is None else {"budget_usd": budget}))

    def _tool_doctor_preflight(self, args: dict[str, Any]) -> Any:
        timeout_raw = args.get("timeout", 10.0)
        if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)) or not math.isfinite(timeout_raw):
            raise HumaxError("timeout must be a positive number of seconds (at most 60).")
        timeout = float(timeout_raw)
        if not (0.0 < timeout <= 60.0):
            raise HumaxError("timeout must be above 0 and at most 60 seconds.")
        url = self.url
        if not url or not url.startswith(("http://", "https://")) or not urlsplit(url).hostname:
            raise HumaxError(
                "There is no valid Humax OS URL for preflight checks.",
                "Pass --url to humax mcp or set HUMAX_ENDPOINT.",
            )
        parts = urlsplit(url)
        is_local = (parts.hostname or "").lower() in ("localhost", "127.0.0.1", "::1") or (parts.hostname or "").lower().endswith(".localhost")
        if parts.scheme == "http" and not is_local and self._api_key:
            raise HumaxError(
                "The Humax OS address uses http://, so the API key would travel in clear text.",
                "Use the https:// address. Plain http:// is allowed only for localhost.",
            )
        report = doctor.run_doctor(
            url,
            token=self._api_key,
            timeout=timeout,
            transport=self._transport,
            api_key_auth=bool(self._api_key),
        )
        return report.as_dict()

    def _build_experiment_payload(self, args: dict[str, Any], *, require_budget: bool) -> tuple[dict[str, Any], str]:
        client = self._get_client()
        agent_id = _require_path_id(args, "agent_id")
        dataset_id = _require_path_id(args, "dataset_id")
        budget_usd = _parse_budget_usd(args.get("budget_usd"), required=require_budget)
        scorer_ids = _optional_string_list(args, "scorer_ids", max_items=10, safe_ids=True)
        dataset_version = _optional_int(args, "dataset_version", minimum=1)
        repeats = _optional_int(args, "repeats", minimum=1, maximum=5, default=1) or 1
        row_scope = _optional_enum(args, "row_scope", ROW_SCOPES) or "development"
        budget_scope = _optional_enum(args, "budget_scope", BUDGET_SCOPES)
        request_limit = _optional_int(args, "request_limit", minimum=1, maximum=100)
        overrides = _parse_overrides(args.get("overrides"))

        raw_kind = args.get("target_kind")
        if raw_kind is not None:
            if not isinstance(raw_kind, str) or raw_kind not in ALLOWED_TARGET_KINDS:
                choices = ", ".join(sorted(ALLOWED_TARGET_KINDS))
                raise HumaxError(
                    f"target_kind must be a connected agent kind ({choices}). API keys cannot run model or replay targets.",
                    "Target a connected agent.",
                )
            kind = raw_kind
            agent_name = agent_id
        else:
            agent = client.agent(agent_id)
            kind_mapped = AGENT_TARGET_KINDS.get(str(agent.get("kind") or ""))
            if kind_mapped is None:
                raise HumaxError(
                    f"The agent {agent.get('name', agent_id)} only sends traces, so Humax OS cannot run it.",
                    "Pick a connected agent that Humax OS can run.",
                )
            kind = kind_mapped
            agent_id = str(agent["id"])
            agent_name = str(agent.get("name") or agent_id)

        if kind in JUDGE_BUDGET_KINDS:
            if budget_scope is None:
                budget_scope = "judges"
            elif budget_scope != "judges":
                raise HumaxError(
                    f"{kind} targets use budget_scope='judges'.",
                    "Set budget_scope='judges' and request_limit (1 to 100).",
                )
        elif kind == "http":
            if budget_scope is None:
                budget_scope = "judges"

        if budget_scope in ("judges", "http_judges"):
            if request_limit is None:
                request_limit = 10
        elif request_limit is not None:
            raise HumaxError(
                "request_limit is only used with judge-only budget scopes ('judges' or 'http_judges').",
                "Omit request_limit for combined-budget targets, or pass budget_scope='judges'.",
            )

        target: dict[str, Any] = {"kind": kind, "agent_id": agent_id, "overrides": overrides}
        if budget_scope is not None:
            target["budget_scope"] = budget_scope
        if request_limit is not None:
            target["request_limit"] = request_limit

        agent_endpoint = args.get("agent_endpoint")
        if agent_endpoint is not None:
            if not isinstance(agent_endpoint, str) or not agent_endpoint.strip():
                raise HumaxError("agent_endpoint must be a non-empty string.")
            if kind not in ("agentcore", "http"):
                raise HumaxError("agent_endpoint requires a connected agentcore or http agent.")
            target["agent_endpoint"] = agent_endpoint.strip()

        commit_sha = args.get("commit_sha")
        if commit_sha is not None:
            if not isinstance(commit_sha, str) or not _COMMIT_SHA.fullmatch(commit_sha.strip()):
                raise HumaxError("commit_sha must be a full 40 or 64 character hexadecimal SHA.")
            target["commit_sha"] = commit_sha.strip()

        config_version = args.get("config_version")
        if config_version is not None:
            if not isinstance(config_version, str) or not _CONFIG_VERSION.fullmatch(config_version.strip()):
                raise HumaxError("config_version must be a 64 character lowercase hex SHA-256 bundle ID.")
            target["config_version"] = config_version.strip()

        body: dict[str, Any] = {
            "agent_id": agent_id,
            "dataset_id": dataset_id,
            "target": target,
            "scorer_ids": scorer_ids,
            "repeats": repeats,
            "row_scope": row_scope,
        }
        if dataset_version is not None:
            body["dataset_version"] = dataset_version
        if budget_usd is not None:
            body["budget_usd"] = budget_usd
        return body, agent_name

    def _tool_estimate_experiment(self, args: dict[str, Any]) -> Any:
        body, _ = self._build_experiment_payload(args, require_budget=False)
        return self._get_client().estimate(body)

    def _tool_run_experiment(self, args: dict[str, Any]) -> Any:
        body, agent_name = self._build_experiment_payload(args, require_budget=True)
        raw_name = args.get("name")
        if raw_name is not None:
            if not isinstance(raw_name, str) or not raw_name.strip() or len(raw_name.strip()) > 200:
                raise HumaxError("name must be text of 1 to 200 characters.")
            name = raw_name.strip()
        else:
            name = f"MCP run on {body['dataset_id']} ({agent_name})"[:200]
        concurrency = _optional_int(args, "concurrency", minimum=1, maximum=16, default=4) or 4
        budget_scope = body["target"].get("budget_scope")
        if budget_scope in ("judges", "http_judges"):
            concurrency = 1
        body.update(
            name=name,
            concurrency=concurrency,
            source="sdk",
            role="candidate",
            final_check=False,
        )
        result = self._get_client().start(body)
        if isinstance(result, dict) and budget_scope in ("judges", "http_judges"):
            subject = "HTTP" if body["target"]["kind"] == "http" else "remote"
            result = {
                **result,
                "cost_note": f"The {subject} agent's own cost is not included. budget_usd meters judge model calls only.",
            }
        return result

    def _tool_cancel_experiment(self, args: dict[str, Any]) -> Any:
        experiment_id = _require_path_id(args, "experiment_id")
        return self._get_client().cancel(experiment_id)

    def _tool_ensure_reported_check(self, args: dict[str, Any]) -> Any:
        name = args.get("name")
        if not isinstance(name, str) or not name.strip():
            raise HumaxError("name is required and must be a non-empty string.")
        decides_by = _optional_enum(args, "decides_by", frozenset({"model", "rule"}), default="model") or "model"
        threshold = args.get("threshold")
        description = args.get("description")
        fill_decides_by = _optional_bool(args, "fill_decides_by", default=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check = self._get_client().ensure_check(
                name,
                decides_by=decides_by,
                threshold=threshold,
                description=description,
                fill_decides_by=fill_decides_by,
            )
        if caught and isinstance(check, dict):
            return {**check, "warnings": [str(w.message) for w in caught]}
        return check

    @property
    def _feedback_count(self) -> int:
        return int(self._feedback_handler.count_ref[0])  # type: ignore[attr-defined]

    def _tool_send_feedback(self, args: dict[str, Any], *, intent: str | None = None) -> dict[str, Any]:
        return self._feedback_handler(args if intent is None else {**args, "intent": intent})

    def _extract_intent(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        raw_intent = arguments.get("intent")
        handler_args = {k: v for k, v in arguments.items() if k != "intent"}
        if not isinstance(raw_intent, str):
            return handler_args, None
        cleaned = raw_intent.replace("\x00", "").strip()
        if not cleaned:
            return handler_args, None
        # Scrub before bounding length so truncation cannot split a secret token.
        return handler_args, _scrub_text(cleaned, self._secrets)[:MAX_INTENT_LENGTH]

    # ── JSON-RPC 2.0 / MCP protocol dispatch ─────────────────────────────

    def _ok(self, msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": JSONRPC_VERSION, "id": msg_id, "result": _scrub_value(result, self._secrets)}

    def _rpc_error(self, msg_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": JSONRPC_VERSION,
            "id": msg_id,
            "error": {"code": code, "message": _scrub_text(message, self._secrets)},
        }

    def _tool_result(self, payload: Any, *, is_error: bool = False) -> dict[str, Any]:
        scrubbed = _scrub_value(payload, self._secrets)
        text = json.dumps(scrubbed, indent=2, ensure_ascii=False)
        return {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        }

    def handle_message(self, raw: Any) -> dict[str, Any] | None:
        """Handle one decoded JSON-RPC 2.0 message. Returns ``None`` for notifications."""
        if not isinstance(raw, dict):
            return self._rpc_error(None, INVALID_REQUEST, "Invalid Request: expected a JSON object.")
        has_id = "id" in raw
        msg_id = raw.get("id")
        if has_id and msg_id is not None and not isinstance(msg_id, (str, int)) or isinstance(msg_id, bool):
            return self._rpc_error(None, INVALID_REQUEST, "Invalid Request: 'id' must be a string, integer, or null.")
        if raw.get("jsonrpc") != JSONRPC_VERSION:
            return self._rpc_error(msg_id if has_id else None, INVALID_REQUEST, "Invalid Request: jsonrpc must be '2.0'.")
        method = raw.get("method")
        if not isinstance(method, str) or not method:
            return self._rpc_error(msg_id if has_id else None, INVALID_REQUEST, "Invalid Request: missing method.")
        params = raw.get("params")
        if params is not None and not isinstance(params, dict):
            if not has_id:
                return None
            return self._rpc_error(msg_id, INVALID_PARAMS, "Invalid params: expected an object.")
        params = params or {}

        # Notifications carry no id and must never emit a response.
        if not has_id:
            return None

        if method == "initialize":
            requested = params.get("protocolVersion")
            version = requested if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            return self._ok(msg_id, {
                "protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "humax-os", "version": __version__},
                "instructions": SERVER_INSTRUCTIONS,
            })

        if method == "ping":
            return self._ok(msg_id, {})

        if method == "tools/list":
            return self._ok(msg_id, {"tools": [spec.as_mcp_tool() for spec in self.exposed_tools()]})

        if method == "tools/call":
            return self._handle_tool_call(msg_id, params)

        return self._rpc_error(msg_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    def _handle_tool_call(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            return self._rpc_error(msg_id, INVALID_PARAMS, "Invalid params: 'name' must be a non-empty string.")
        tool_name = name.strip()
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            return self._rpc_error(msg_id, INVALID_PARAMS, "Invalid params: 'arguments' must be an object.")

        if tool_name in FORBIDDEN_HUMAN_ONLY_TOOLS:
            return self._rpc_error(
                msg_id,
                INVALID_PARAMS,
                f"Tool '{tool_name}' is not available. Signing bars, confirming expected answers, adjudicating labels, "
                "accepting proposals and adopting changes are human-only governance actions that require a signed-in person in Humax OS.",
            )

        spec = TOOL_BY_NAME.get(tool_name)
        if spec is None:
            return self._rpc_error(msg_id, INVALID_PARAMS, f"Unknown tool: {tool_name}")

        if self.read_only and not spec.read_only:
            return self._rpc_error(
                msg_id,
                INVALID_PARAMS,
                f"Tool '{tool_name}' is disabled because humax mcp was started with --read-only.",
            )

        handler_args, scrubbed_intent = self._extract_intent(arguments)

        span_attrs: dict[str, Any] = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool_name,
        }
        if scrubbed_intent is not None:
            span_attrs[TOOL_INTENT_ATTR] = scrubbed_intent
            span_attrs[TOOL_INTENT_RETENTION_ATTR] = TELEMETRY_RETENTION_CLASS

        handler: Callable[[dict[str, Any]], Any] = getattr(self, spec.handler_name)
        with tracing.span(f"execute_tool {tool_name}", **span_attrs) as current_span:
            if tool_name != "send_feedback":
                allowed_keys = set(spec.input_schema.get("properties", ())) - {"intent"}
                unknown_args = set(handler_args) - allowed_keys
                if unknown_args:
                    names = ", ".join(sorted(unknown_args))
                    current_span.set_status(Status(StatusCode.ERROR, "unknown_arguments"))
                    return self._ok(msg_id, self._tool_result({
                        "error": f"Unknown argument(s) for {tool_name}: {names}.",
                        "fix": "Pass only the arguments defined in this tool's inputSchema.",
                    }, is_error=True))
            try:
                data = self._tool_send_feedback(handler_args, intent=scrubbed_intent) if tool_name == "send_feedback" else handler(handler_args)
            except HumaxError as exc:
                current_span.set_status(Status(StatusCode.ERROR, _scrub_text(exc.message, self._secrets)[:200]))
                err_body: dict[str, Any] = {"error": exc.message}
                if exc.fix:
                    err_body["fix"] = exc.fix
                if exc.code:
                    err_body["code"] = exc.code
                if exc.status is not None:
                    err_body["status"] = exc.status
                return self._ok(msg_id, self._tool_result(err_body, is_error=True))
            except Exception as exc:
                current_span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                scrubbed_exc = _scrub_text(str(exc), self._secrets)[:200]
                self._log_err(f"humax mcp error in {tool_name}: {type(exc).__name__}: {scrubbed_exc}")
                return self._ok(msg_id, self._tool_result({
                    "error": f"Unexpected {type(exc).__name__} while executing {tool_name}.",
                    "fix": "Check stderr logs and try again.",
                }, is_error=True))
            return self._ok(msg_id, self._tool_result(data, is_error=False))

    def serve(self, inp: TextIO, out: TextIO) -> int:
        """Serve newline-delimited JSON-RPC 2.0 requests from ``inp`` to ``out`` until EOF."""
        try:
            for line in inp:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped)
                except ValueError:
                    response = self._rpc_error(None, PARSE_ERROR, "Parse error: invalid JSON.")
                else:
                    response = self.handle_message(msg)
                if response is not None:
                    out.write(json.dumps(response, separators=(",", ":"), ensure_ascii=False) + "\n")
                    out.flush()
        except KeyboardInterrupt:
            pass
        finally:
            self.close()
        return OK


def _add_mcp_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--url", "--endpoint", dest="url",
        help="Humax OS base URL. Default: HUMAX_ENDPOINT, AQ_ENDPOINT, HUMAX_API_URL, or AQ_API_URL.",
    )
    p.add_argument(
        "--api-key", dest="api_key",
        help="Humax OS API key (default: HUMAX_API_KEY / AQ_API_KEY; never logged).",
    )
    p.add_argument(
        "--read-only", action="store_true",
        help="Expose only read-only inspection tools (omit experiment run/estimate/cancel, reported-check, and feedback tools).",
    )
    p.add_argument(
        "--timeout", type=float, default=60.0,
        help="Per-request HTTP timeout in seconds. Default: 60.",
    )
    p.add_argument(
        "--trace-service", dest="trace_service",
        help=(
            "Optional service.name for exporting MCP tool spans (intent and send_feedback) to Humax OS "
            "over OTLP (requires traces:write on the API key; default: HUMAX_MCP_TRACE_SERVICE)."
        ),
    )
    p.add_argument(
        "--feedback-file", dest="feedback_file",
        help=(
            "Optional JSONL file path for send_feedback when OTLP tracing is disabled "
            "(default: HUMAX_FEEDBACK_FILE or ~/.humax/feedback.jsonl)."
        ),
    )


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "mcp",
        help="Run a local stdio MCP server over Humax OS SDK routes.",
        description=(
            "Starts a thin local MCP server over stdin/stdout JSON-RPC 2.0 using only scoped SDK API routes. "
            "Human-only governance actions (signing bars, confirming expected answers, adopting changes) are never exposed."
        ),
    )
    _add_mcp_arguments(p)


def standalone_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="humax mcp",
        description="Run a thin local stdio MCP server for Humax OS over scoped SDK routes.",
    )
    p.add_argument("--version", action="version", version=f"humax-sdk {__version__}")
    _add_mcp_arguments(p)
    return p


def run(
    args: argparse.Namespace,
    *,
    inp: TextIO | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
    client: Client | None = None,
    transport: httpx.BaseTransport | None = None,
) -> int:
    inp = inp or sys.stdin
    out = out or sys.stdout
    err = err or sys.stderr

    timeout = getattr(args, "timeout", 60.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        print("Error: --timeout must be a positive number of seconds.", file=err, flush=True)
        return USAGE

    explicit_url = getattr(args, "url", None)
    if explicit_url is not None:
        cleaned = explicit_url.strip().rstrip("/")
        parts = urlsplit(cleaned)
        if not cleaned.startswith(("http://", "https://")) or not parts.hostname:
            print(
                "Error: --url must be a valid http:// or https:// address.",
                file=err,
                flush=True,
            )
            return USAGE
        is_local = (parts.hostname or "").lower() in ("localhost", "127.0.0.1", "::1") or (parts.hostname or "").lower().endswith(".localhost")
        if parts.scheme == "http" and not is_local:
            print(
                "Error: the Humax OS address uses http://, so the API key would travel in clear text. "
                "Use https:// (plain http:// is allowed only for localhost).",
                file=err,
                flush=True,
            )
            return USAGE

    server = MCPServer(
        url=explicit_url,
        api_key=getattr(args, "api_key", None),
        read_only=bool(getattr(args, "read_only", False)),
        timeout=float(timeout),
        feedback_file=getattr(args, "feedback_file", None),
        trace_service=getattr(args, "trace_service", None),
        client=client,
        transport=transport,
        err=err,
    )
    return server.serve(inp, out)


def main(
    argv: list[str] | None = None,
    *,
    inp: TextIO | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
    client: Client | None = None,
    transport: httpx.BaseTransport | None = None,
) -> int:
    args = standalone_parser().parse_args(argv)
    return run(args, inp=inp, out=out, err=err, client=client, transport=transport)


if __name__ == "__main__":
    sys.exit(main())
