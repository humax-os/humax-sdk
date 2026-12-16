"""The earlier name of ``humax_sdk.promptfoo``."""
import sys

from humax_sdk import promptfoo as _module

sys.modules[__name__] = _module
