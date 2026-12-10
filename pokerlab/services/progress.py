"""Cooperative cancellation shared by the long-running services."""

from collections.abc import Callable

Report = Callable[[float, str], bool]
"""``report(fraction, message)`` returns False when the work should stop."""


class CancelledError(Exception):
    """Raised by a service that stopped because its report returned False."""


def check(report: Report | None, fraction: float, message: str) -> None:
    """Report progress; raise CancelledError if the caller asked to stop."""
    if report is not None and not report(fraction, message):
        raise CancelledError(message)
