"""The earlier name of ``humax_sdk.client``."""
import sys

from humax_sdk import client as _module

sys.modules[__name__] = _module
