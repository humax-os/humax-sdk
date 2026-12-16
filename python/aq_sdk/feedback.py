"""The earlier name of ``humax_sdk.feedback``."""
import sys

from humax_sdk import feedback as _module

sys.modules[__name__] = _module
