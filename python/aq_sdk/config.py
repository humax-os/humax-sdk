"""The earlier name of ``humax_sdk.config``."""
import sys

from humax_sdk import config as _module

sys.modules[__name__] = _module
