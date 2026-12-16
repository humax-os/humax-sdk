"""The earlier name of ``humax_sdk.eval_exports``."""
import sys

from humax_sdk import eval_exports as _module

sys.modules[__name__] = _module
