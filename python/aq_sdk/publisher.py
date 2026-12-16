"""The earlier name of ``humax_sdk.publisher``."""
import sys

from humax_sdk import publisher as _module

sys.modules[__name__] = _module
