"""The earlier name of ``humax_overrides``. It loads ``humax_overrides`` and warns once.

Change ``import aq_overrides`` to ``import humax_overrides``. Everything else stays the same.
Submodules such as ``aq_overrides.anthropic`` are the ``humax_overrides`` modules themselves.
"""
from __future__ import annotations

import warnings

import humax_overrides as _humax_overrides
from humax_overrides import *  # noqa: F401,F403
from humax_overrides import __all__  # noqa: F401

warnings.warn(
    "`aq_overrides` is deprecated; import `humax_overrides` instead. "
    "The name aq_overrides will be removed in a later version.",
    DeprecationWarning,
    stacklevel=2,
)


def __getattr__(name: str):
    return getattr(_humax_overrides, name)
