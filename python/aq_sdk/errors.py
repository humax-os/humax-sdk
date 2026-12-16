"""The earlier name of ``humax_sdk.errors``."""
import sys

from humax_sdk import errors as _module

sys.modules[__name__] = _module
