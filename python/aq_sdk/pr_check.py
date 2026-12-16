"""The earlier name of ``humax_sdk.pr_check``."""
import sys

from humax_sdk import pr_check as _module

sys.modules[__name__] = _module
