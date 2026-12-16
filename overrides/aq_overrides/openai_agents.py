"""The earlier name of ``humax_overrides.openai_agents``."""
import sys

from humax_overrides import openai_agents as _module

sys.modules[__name__] = _module
