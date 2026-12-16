"""The earlier name of ``humax_sdk.evals``."""
import sys

from humax_sdk import evals as _module

sys.modules[__name__] = _module
