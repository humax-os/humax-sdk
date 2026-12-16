"""The earlier name of ``humax_sdk.fingerprints``."""
import sys

from humax_sdk import fingerprints as _module

sys.modules[__name__] = _module
