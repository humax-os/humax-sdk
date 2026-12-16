"""The earlier name of ``humax_sdk.report``."""
import sys

from humax_sdk import report as _module

sys.modules[__name__] = _module
