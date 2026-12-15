from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bislab.cases import demand


def _fixture(days: int = 40) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    units = np.zeros((days, len(demand.STORES)))
    for store in range(len(demand.STORES)):
        units[:, store] = np.arange(1, days + 1) + store * 100
    promos = np.zeros((days, len(demand.STORES)))
    promos[33, 0] = 1.0
    return dates, units, promos


def test_generate_shape_and_flags() -> None:
    frame = demand.generate(4)
    assert len(frame) == demand.DAYS * len(demand.STORES)
    assert frame["date"].nunique() == demand.DAYS
    assert frame["units"].min() >= 1
    assert set(frame["promo"].unique()) <= {0, 1}
    assert 0.0 < frame["promo"].mean() < 0.15


def test_generate_is_deterministic() -> None:
    pd.testing.assert_frame_equal(demand.generate(2), demand.generate(2))
    assert not demand.generate(2).equals(demand.generate(3))


def test_feature_row_uses_only_origin_history() -> None:
    dates, units, promos = _fixture()
    row = demand.feature_row(units, promos, dates, 0, origin=30, horizon=3)
    assert row["lag_1"] == 30
    assert row["lag_7"] == 24
    assert row["lag_14"] == 17
    assert row["lag_28"] == 3
    assert row["roll_7"] == pytest.approx(np.mean([24, 25, 26, 27, 28, 29, 30]))
    assert row["roll_28"] == pytest.approx(np.mean(np.arange(3, 31)))
    assert row["promo"] == 1.0  # day 33 is a promo for store 0
    assert row["dow"] == (dates[30] + pd.Timedelta(days=3)).day_of_week
    assert row["horizon"] == 3


def test_feature_row_rejects_short_history() -> None:
    dates, units, promos = _fixture()
    with pytest.raises(ValueError):
        demand.feature_row(units, promos, dates, 0, origin=10, horizon=1)


def test_design_matrix_matches_feature_row() -> None:
    dates, units, promos = _fixture()
    origins = np.array([30, 31, 32])
    design = demand.design_matrix(units, promos, dates, 0, origins, horizon=5)
    for index, origin in enumerate(origins):
        expected = demand.feature_row(units, promos, dates, 0, int(origin), 5)
        for column in demand.FEATURES:
            assert design.loc[index, column] == pytest.approx(expected[column])


def test_seasonal_naive_stays_before_origin() -> None:
    _, units, _ = _fixture(60)
    for horizon in range(1, demand.HORIZON + 1):
        forecast = demand.seasonal_naive(units, 0, 40, horizon)
        offset = 7 + ((horizon - 1) % 7)
        assert forecast == units[40 - offset, 0]
        assert 40 - offset < 40


def test_wape_and_mape_hand_computed() -> None:
    actual = np.array([10.0, 10.0, 20.0])
    predicted = np.array([8.0, 12.0, 20.0])
    assert demand.wape(actual, predicted) == pytest.approx(4 / 40)
    assert demand.mape(actual, predicted) == pytest.approx((0.2 + 0.2 + 0.0) / 3)
    with pytest.raises(ValueError):
        demand.wape(np.zeros(3), predicted)
    with pytest.raises(ValueError):
        demand.mape(np.array([0.0, 1.0]), np.array([1.0, 1.0]))


def test_wide_rejects_duplicate_rows() -> None:
    frame = demand.generate(2)
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        demand._wide(duplicated)


def test_wide_rejects_incomplete_grid() -> None:
    frame = demand.generate(2).iloc[:-1]
    with pytest.raises(ValueError, match="incomplete"):
        demand._wide(frame)


def test_supervised_frame_targets_follow_origins() -> None:
    dates, units, promos = _fixture(days=80)
    supervised = demand.build_supervised(units, promos, dates)
    assert set(demand.FEATURES) <= set(supervised.columns)
    assert supervised["horizon"].between(1, demand.HORIZON).all()
    assert (supervised["target_index"] <= len(dates) - 1).all()
    assert len(supervised) == len(demand.STORES) * sum(
        len(dates) - horizon - 28 for horizon in range(1, demand.HORIZON + 1)
    )
