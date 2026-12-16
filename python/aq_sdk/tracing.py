"""The earlier name of ``humax_sdk.tracing``."""
import sys

from humax_sdk import tracing as _module

sys.modules[__name__] = _module
