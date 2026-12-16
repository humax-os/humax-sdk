"""The earlier name of ``humax_sdk.doctor``."""
import sys

from humax_sdk import doctor as _module

sys.modules[__name__] = _module
