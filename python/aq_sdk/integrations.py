"""The earlier name of ``humax_sdk.integrations``."""
import sys

from humax_sdk import integrations as _module

sys.modules[__name__] = _module
