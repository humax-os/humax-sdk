"""Drop-in send_feedback registration for any Python MCP server."""
from humax_sdk.feedback import FeedbackContext, FileFeedbackSink, register_send_feedback_tool

tools: dict = {}
register_send_feedback_tool(
    tools,
    sink=FileFeedbackSink(),
    context_provider=lambda: FeedbackContext(turn_id="turn-1", principal_id="svc-bot", on_behalf_of="alex@example.com", acl_visibility="user"),
)
