"""The earlier name of ``humax_sdk.mcp``. ``python -m aq_sdk.mcp`` still runs the MCP server."""
import sys

from humax_sdk import mcp as _module

if __name__ == "__main__":
    sys.exit(_module.main())
sys.modules[__name__] = _module
