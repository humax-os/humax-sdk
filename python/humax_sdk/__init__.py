"""Humax OS Python SDK: send traces, run evaluations from code, and read what you set up in the app.

    import humax_sdk as humax

    humax.init(project="my-agent", api_key="humax_live_...", endpoint="https://humax.example.com")
    humax.instrument("langgraph")   # or "openai-agents": the framework's spans go to Humax OS too
    humax.Eval(dataset="questions", task=my_agent, scorers=["Correct"], compare_to="current").run()
"""
from __future__ import annotations

__version__ = "0.1.4"

from .calls import model_call, tool_call  # noqa: E402
from .client import Client  # noqa: E402
from .config import Config, ENV_TRACING_DISABLED, build, get_config, set_config, tracing_disabled  # noqa: E402, F401
from .errors import AQError, HumaxError, RegressionError  # noqa: E402
from .eval_exports import (  # noqa: E402
    convert_arize_phoenix_export, convert_arize_phoenix_file, convert_braintrust_export, convert_braintrust_file,
    convert_langsmith_export, convert_langsmith_file, extract_reported_checks, results_v1_to_upload_payload,
)
from .evals import Eval, EvalResult, NotApplicable, TaskOutput  # noqa: E402
from .feedback import (FeedbackContext, FeedbackRecord, FeedbackSink, FileFeedbackSink, build_feedback_record, feedback_span_attributes, record_feedback_on_span, register_send_feedback_tool, send_feedback_handler, validate_feedback_record)  # noqa: E402
from .fingerprints import fingerprint, fingerprint_attributes  # noqa: E402
from .integrations import instrument, instrumented, uninstrument  # noqa: E402
from .knowledge_flag import (  # noqa: E402
    FlagCaps, FlagSink, JsonlFileFlagSink, KnowledgeFlagTool, TurnContext, build_flag_record, validate_flag_record,
)
from .promptfoo import convert_promptfoo_file, convert_promptfoo_results  # noqa: E402
from .publisher import (  # noqa: E402
    CheckRunResult, DEFAULT_CHECK_APP_ID, PrCheckState, PublicationResult,
    publish_check_run, publish_pr_comment, resolve_pr_check_state,
)
from .tracing import (  # noqa: E402
    KEEP_REDACT, Redact, flush, set_only_own_spans, set_redact, setup, shutdown, span, trace,
)

__all__ = [
    "AQError", "HumaxError", "Client", "Config", "ENV_TRACING_DISABLED", "Eval", "EvalResult", "RegressionError", "__version__",
    "FeedbackContext", "FeedbackRecord", "FeedbackSink", "FileFeedbackSink", "build_feedback_record", "feedback_span_attributes", "record_feedback_on_span", "register_send_feedback_tool", "send_feedback_handler", "validate_feedback_record",
    "FlagCaps", "FlagSink", "JsonlFileFlagSink", "KnowledgeFlagTool", "TurnContext", "build_flag_record",
    "convert_arize_phoenix_export", "convert_arize_phoenix_file",
    "convert_braintrust_export", "convert_braintrust_file",
    "convert_langsmith_export", "convert_langsmith_file",
    "convert_promptfoo_file", "convert_promptfoo_results", "extract_reported_checks", "fingerprint",
    "fingerprint_attributes", "flush", "get_dataset",
    "get_scorer", "get_configuration", "init", "instrument", "instrumented", "list_datasets", "list_scorers",
    "CheckRunResult", "DEFAULT_CHECK_APP_ID", "PrCheckState", "PublicationResult",
    "model_call", "publish_check_run", "publish_pr_comment", "resolve_pr_check_state", "results_v1_to_upload_payload", "shutdown", "span", "NotApplicable", "TaskOutput", "tool_call", "trace", "tracing_disabled", "uninstrument",
    "validate_flag_record",
]


def init(project: str, api_key: str | None = None, endpoint: str | None = None, *, ui_url: str | None = None,
         traces: bool = True, redact: Redact | None = KEEP_REDACT, only_own_spans: bool | None = None) -> Config:
    """Set the project, key and address. Starts sending OpenTelemetry spans to Humax OS unless ``traces`` is False.

    ``project`` is the OpenTelemetry service name. Humax OS shows the traces on the connected agent with the same service name.
    The key falls back to HUMAX_API_KEY, the address to HUMAX_ENDPOINT, and ``ui_url`` (where people open the app)
    to HUMAX_UI_URL and then to the address. The earlier AQ_API_KEY, AQ_ENDPOINT and AQ_UI_URL still work.

    ``redact`` gets every error text before it leaves for Humax OS: the status text, and the message and stack trace
    of each exception, on the spans of this SDK and of every other instrumented library in the process. It returns the
    text to send, or None to leave the text out. It runs on a background thread. It does not see span attributes, and
    ``wrap``, ``model_call`` and ``tool_call`` still take their own ``redact``. A later ``init`` without ``redact`` keeps it,
    and ``redact=None`` turns it off.

    By default every OpenTelemetry span of the process is sent, whatever library made it. ``only_own_spans=True`` sends
    only the spans that humax_sdk and humax_overrides make. That leaves out the framework spans of ``instrument`` too,
    because OpenInference makes them. Left out, a later ``init`` keeps what an earlier one said, and else
    HUMAX_ONLY_OWN_SPANS decides. Other exporters on the same tracer provider still get every span.
    """
    config = build(project, api_key, endpoint, ui_url)
    if only_own_spans is not None and not isinstance(only_own_spans, bool):
        raise HumaxError("only_own_spans must be True, False or None.",
                         "Pass only_own_spans=True to init(), or leave it out.")
    if redact is not None and redact is not KEEP_REDACT:
        set_redact(redact)  # Before the first span can leave.
    if only_own_spans:
        set_only_own_spans(True)
    if traces:
        setup(config)
    if redact is None:
        set_redact(None)  # After setup() sent what the previous exporter still held under the previous function.
    if only_own_spans is False:
        set_only_own_spans(False)  # After setup(), so the previous exporter gets no span it was not to get.
    set_config(config)
    return config


def list_datasets() -> list[dict]:
    """The datasets saved in Humax OS."""
    return _client().datasets()


def get_dataset(name: str, version: int | None = None) -> dict:
    """A dataset by name or ID with its rows, at ``version`` or at its current version.

    Returns the dataset record plus ``rows``, each row with ``id``, ``input`` and ``expected``.
    """
    if version is not None and (isinstance(version, bool) or not isinstance(version, int) or version < 1):
        raise HumaxError("version must be a whole number of 1 or more.",
                         "Pass a dataset version of 1 or more, or leave it out.")
    c = _client()
    ds = c.dataset(name)
    number = version if version is not None else ds["current_version"]
    return {**ds, "version": number, "rows": c.rows(ds["id"], number)}


def get_configuration(agent_id: str, label: str = "prod") -> dict:
    """Fetch and verify the immutable bundle currently named by an agent label. No cache or apply."""
    return _client().configuration(agent_id, label)


def list_scorers() -> list[dict]:
    """The scorers saved in Humax OS."""
    return _client().scorers()


def get_scorer(name: str) -> dict:
    """A scorer by name or ID."""
    return _client().scorer(name)


def _client() -> Client:
    return Client()
