"""Small, explicit number formatters.

Reports mix counts, percentages, money, and durations. Centralising the formatting
keeps units consistent between the CLI, the HTML pages, and the benchmark output.
"""

from __future__ import annotations


def integer(value: float | int) -> str:
    return f"{round(value):,}"


def decimal(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def money(value: float) -> str:
    if abs(value) >= 100:
        return f"${value:,.0f}"
    return f"${value:,.2f}"


def hours(value: float) -> str:
    return f"{value:,.1f} h"


def duration(hours_value: float) -> str:
    """Human-friendly duration: minutes under an hour, hours under two days, days beyond."""

    if hours_value < 1:
        return f"{hours_value * 60:.0f} min"
    if hours_value < 48:
        return f"{hours_value:.1f} h"
    return f"{hours_value / 24:.1f} d"


def ratio(value: float) -> str:
    return f"{value:.2f}x"
