"""The earlier name of ``humax_sdk``. It loads ``humax_sdk`` and warns once.

Change ``import aq_sdk`` to ``import humax_sdk``. Everything else stays the same.
Submodules such as ``aq_sdk.client`` are the ``humax_sdk`` modules themselves.
"""
from __future__ import annotations

import warnings

import humax_sdk as _humax_sdk
from humax_sdk import *  # noqa: F401,F403
from humax_sdk import __all__, __version__  # noqa: F401

warnings.warn("aq_sdk is now humax_sdk. Change 'import aq_sdk' to 'import humax_sdk'. "
              "The name aq_sdk will be removed in a later version.", DeprecationWarning, stacklevel=2)


def __getattr__(name: str):
    return getattr(_humax_sdk, name)
