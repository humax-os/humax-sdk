"""The earlier name of ``humax_sdk.evidence``."""
import sys

from humax_sdk import evidence as _module

sys.modules[__name__] = _module
