"""Errors of the SDK. Every message says what happened, and most say what to do next."""
from __future__ import annotations


from typing import Any


def safe_error_text(value: Any) -> str:
    """Convert an arbitrary value to text without raising when ``__str__`` fails."""
    if type(value) is str:
        return value
    try:
        text = str(value)
        return text if type(text) is str else str.__str__(text)
    except Exception:  # noqa: BLE001 - error formatting must never raise
        return "[unstringifiable]"


class HumaxError(Exception):
    """A problem with a plain message and, when there is one, a fix."""

    def __init__(self, message: str, fix: str | None = None, *, status: int | None = None,
                 code: str | None = None) -> None:
        safe_message = safe_error_text(message)
        safe_fix = None if fix is None else safe_error_text(fix)
        super().__init__(safe_message)
        self.message = safe_message
        self.fix = safe_fix
        self.status = status
        self.code = None if code is None else safe_error_text(code)

    def __str__(self) -> str:
        msg = safe_error_text(self.message)
        fix = "" if self.fix is None else safe_error_text(self.fix)
        return f"{msg} {fix}" if fix else msg


class RegressionError(HumaxError):
    """The run is a regression and the caller asked to fail on one."""


# The earlier name. ``except AQError`` still catches every SDK error.
AQError = HumaxError
