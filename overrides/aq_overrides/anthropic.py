"""The earlier name of ``humax_overrides.anthropic``."""
import sys

from humax_overrides import anthropic as _module

sys.modules[__name__] = _module
