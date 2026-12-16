"""The earlier name of ``humax_overrides.fail_open``."""
import sys

from humax_overrides import fail_open as _module

sys.modules[__name__] = _module
