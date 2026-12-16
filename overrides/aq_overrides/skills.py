"""The earlier name of ``humax_overrides.skills``."""
import sys

from humax_overrides import skills as _module

sys.modules[__name__] = _module
