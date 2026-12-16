"""The earlier name of ``humax_overrides.strands``."""
import sys

from humax_overrides import strands as _module

sys.modules[__name__] = _module
