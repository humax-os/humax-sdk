"""The earlier name of ``humax_sdk.calls``."""
import sys

from humax_sdk import calls as _module

sys.modules[__name__] = _module
