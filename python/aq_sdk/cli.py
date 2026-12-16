"""The earlier name of ``humax_sdk.cli``. ``python -m aq_sdk.cli`` still runs the CLI."""
import sys

from humax_sdk import cli as _module

if __name__ == "__main__":
    sys.exit(_module.aq_main())
sys.modules[__name__] = _module
