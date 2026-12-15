from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bislab.cases import attribution


def test_generate_is_deterministic_and_consistent() -> None:
    first = attribution.generate(9)
    second = attribution.generate(9)
    pd.testing.assert_frame_equal(first, second)
    assert set(first.columns) == {"journey_id", "path", "touches", "converted", "revenue_usd"}
    assert first["touches"].between(1, 9).all()
    assert (first.loc[~first["converted"], "revenue_usd"] == 0).all()
    assert (first.loc[first["converted"], "revenue_usd"] > 0).all()
    assert first["path"].str.split(" > ").str.len().eq(first["touches"]).all()


def test_sequences_reject_unknown_channels() -> None:
    frame = pd.DataFrame(
        {
            "journey_id": [1],
            "path": ["search > billboard"],
            "touches": [2],
            "converted": [True],
            "revenue_usd": [10.0],
        }
    )
    with pytest.raises(ValueError):
        attribution._sequences(frame)


def test_markov_hand_built_removal_effects() -> None:
    sequences = [["email"], ["email"], ["social"], ["social"]]
    conversions = [True, True, False, False]
    model = attribution.fit_markov(sequences, conversions)
    assert model.base_conversion == pytest.approx(0.5)
    effects = model.removal_effects()
    assert effects["email"] == pytest.approx(1.0)
    assert effects["social"] == pytest.approx(0.0)
    assert effects["search"] == pytest.approx(0.0)


def test_markov_chain_matches_empirical_conversion() -> None:
    frame = attribution.generate(7)
    sequences = attribution._sequences(frame)
    conversions = [bool(value) for value in frame["converted"]]
    model = attribution.fit_markov(sequences, conversions)
    assert model.base_conversion == pytest.approx(np.mean(conversions), abs=0.02)


def test_click_attribution_totals_and_modes() -> None:
    sequences = [["search", "email"], ["search"]]
    revenues = [100.0, 50.0]
    last = attribution._click_revenue(sequences, revenues, "last")
    first = attribution._click_revenue(sequences, revenues, "first")
    linear = attribution._click_revenue(sequences, revenues, "linear")
    assert last["email"] == 100.0
    assert last["search"] == 50.0
    assert first["search"] == 150.0
    assert linear["search"] == 100.0
    assert linear["email"] == 50.0
    assert sum(last.values()) == sum(first.values()) == sum(linear.values()) == 150.0
    with pytest.raises(ValueError):
        attribution._click_revenue(sequences, revenues, "time-decay")


def test_position_based_attribution() -> None:
    attributed = attribution._click_revenue(
        [["search"], ["search", "email"], ["search", "email", "direct"]],
        [10.0, 20.0, 30.0],
        "position",
    )
    # single touch: all 10; two touches: 10/10; three touches: 12/6/12
    assert attributed["search"] == pytest.approx(10.0 + 10.0 + 30.0 * 0.4)
    assert attributed["email"] == pytest.approx(10.0 + 30.0 * 0.2)
    assert attributed["direct"] == pytest.approx(30.0 * 0.4)


def test_shares_sum_to_one() -> None:
    revenue = {channel: float(index + 1) for index, channel in enumerate(attribution.CHANNELS)}
    shares = attribution._shares(revenue)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert attribution._shares(dict.fromkeys(attribution.CHANNELS, 0.0)) == dict.fromkeys(
        attribution.CHANNELS, 0.0
    )


def test_fit_markov_validates_lengths() -> None:
    with pytest.raises(ValueError):
        attribution.fit_markov([["search"]], [True, False])


def test_validate_frame_rejects_inconsistent_revenue() -> None:
    frame = attribution.generate(1).head(3).copy()
    frame.loc[frame.index[0], "converted"] = True
    frame.loc[frame.index[0], "revenue_usd"] = 0.0
    with pytest.raises(ValueError):
        attribution.validate_frame(frame)
    frame.loc[frame.index[0], "converted"] = False
    frame.loc[frame.index[0], "revenue_usd"] = 5.0
    with pytest.raises(ValueError):
        attribution.validate_frame(frame)


def test_conversion_probability_requires_absorbing_states() -> None:
    matrix = np.zeros((2, 2))
    with pytest.raises(ValueError):
        attribution._conversion_probability(matrix, ("(start)", "search"))
