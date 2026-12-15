from __future__ import annotations

import pandas as pd
import pytest

from bislab.cases import process


def _log() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["A", "A", "A", "B", "B"],
            "activity": ["order_received", "pick", "payment", "order_received", "pick"],
            "timestamp": [
                "2026-01-01 08:00:00",
                "2026-01-01 10:00:00",
                "2026-01-01 15:00:00",
                "2026-01-02 09:00:00",
                "2026-01-02 09:30:00",
            ],
            "order_value_usd": [100.0, 100.0, 100.0, 50.0, 50.0],
            "channel": ["web", "web", "web", "phone", "phone"],
        }
    )


def test_build_cases_orders_events() -> None:
    shuffled = _log().iloc[[3, 1, 0, 4, 2]].reset_index(drop=True)
    cases = process.build_cases(shuffled)
    assert [case.order_id for case in cases] == ["A", "B"]
    first, second = cases
    assert first.activities == ("order_received", "pick", "payment")
    assert first.hours == (0.0, 2.0, 7.0)
    assert first.cycle_hours == 7.0
    assert second.cycle_hours == 0.5


def test_build_cases_requires_columns() -> None:
    with pytest.raises(ValueError):
        process.build_cases(_log().drop(columns=["timestamp"]))


def test_activity_waits_hand_computed() -> None:
    cases = process.build_cases(_log())
    waits = process.activity_waits(cases)
    assert waits["order_received"] == pytest.approx([2.0, 0.5])
    assert waits["pick"] == pytest.approx([5.0])
    assert "payment" not in waits


def test_generate_is_deterministic_and_complete() -> None:
    first = process.generate(6)
    second = process.generate(6)
    pd.testing.assert_frame_equal(first, second)
    assert set(first.columns) == {
        "order_id",
        "activity",
        "timestamp",
        "order_value_usd",
        "channel",
    }
    assert first["order_id"].nunique() == process.ORDERS
    assert first["activity"].isin(process.LABELS).all()
    parsed = pd.to_datetime(first["timestamp"])
    assert parsed.notna().all()
    assert first.groupby("order_id").size().min() >= 7


def test_run_reports_expected_structure() -> None:
    result = process.run(7)
    assert result.slug == "process"
    assert result.rows > process.ORDERS * 7
    values = {metric.label: metric.value for metric in result.metrics}
    assert values["Bottleneck"] == "Credit check"
    assert values["Orders"] == "2,500"
    assert result.tables and result.chart is not None
    assert len(result.method_notes) >= 3
    assert len(result.assumptions) >= 3
