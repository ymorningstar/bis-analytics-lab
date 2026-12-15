from __future__ import annotations

from bislab import format as fmt


def test_integer_and_decimal() -> None:
    assert fmt.integer(1234.6) == "1,235"
    assert fmt.integer(0) == "0"
    assert fmt.decimal(1234.567, 2) == "1,234.57"


def test_percent_money_ratio() -> None:
    assert fmt.pct(0.1234) == "12.3%"
    assert fmt.pct(1.0, 0) == "100%"
    assert fmt.money(12_000) == "$12,000"
    assert fmt.money(2.5) == "$2.50"
    assert fmt.ratio(1.234) == "1.23x"


def test_durations_switch_units() -> None:
    assert fmt.duration(0.5) == "30 min"
    assert fmt.duration(1.5) == "1.5 h"
    assert fmt.duration(72) == "3.0 d"
    assert fmt.hours(12.34) == "12.3 h"
