from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bislab.cases import support


def test_erlang_c_single_server_equals_load() -> None:
    for load in (0.2, 0.5, 0.9):
        assert support.erlang_c(1, load) == pytest.approx(load)


def test_erlang_c_edge_cases() -> None:
    assert support.erlang_c(3, 0.0) == 0.0
    assert support.erlang_c(3, 3.0) == 1.0
    assert support.erlang_c(3, 5.0) == 1.0
    with pytest.raises(ValueError):
        support.erlang_c(0, 1.0)
    with pytest.raises(ValueError):
        support.erlang_c(2, -0.1)


def test_erlang_c_is_monotone_in_load() -> None:
    loads = [0.5, 1.0, 2.0, 3.0, 3.9]
    values = [support.erlang_c(4, load) for load in loads]
    assert values == sorted(values)
    assert values[-1] > 0.9


def test_wait_formula_matches_mm1_textbook() -> None:
    # M/M/1 with lambda = 0.5 per hour and mean service 1 hour: Wq = rho/(1-rho) hours
    wait = support.erlang_c_wait_minutes(1, 0.5, 60.0)
    assert wait == pytest.approx(60.0)


def test_simulate_queue_fifo_with_one_agent() -> None:
    arrivals = np.array([0.0, 0.0, 0.0])
    service = np.array([60.0, 1.0, 1.0])
    result = support.simulate_queue(arrivals, service, agents=1)
    np.testing.assert_allclose(result.waits * 60.0, [0.0, 60.0, 61.0])
    assert result.mean_wait == pytest.approx(121 / 3)
    assert result.sla_share == pytest.approx(1 / 3)


def test_simulate_queue_parallel_agents_have_no_wait() -> None:
    arrivals = np.array([0.0, 0.0, 0.0])
    service = np.array([30.0, 30.0, 30.0])
    result = support.simulate_queue(arrivals, service, agents=3)
    assert result.mean_wait == 0.0
    assert result.sla_share == 1.0


def test_simulate_queue_validates_inputs() -> None:
    with pytest.raises(ValueError):
        support.simulate_queue(np.array([0.0]), np.array([1.0]), agents=0)
    with pytest.raises(ValueError):
        support.simulate_queue(np.array([0.0, 1.0]), np.array([1.0]), agents=1)


def test_minimum_agents_meets_target_and_is_minimal() -> None:
    agents = support.minimum_agents(22.0, 12.5, 5.0)
    wait = support.erlang_c_wait_minutes(agents, 22.0, 12.5)
    assert wait <= 5.0
    if agents > 1:
        assert support.erlang_c_wait_minutes(agents - 1, 22.0, 12.5) > 5.0


def test_generate_is_deterministic() -> None:
    first = support.generate(5)
    second = support.generate(5)
    pd.testing.assert_frame_equal(first, second)
    assert set(first.columns) == {"ticket_id", "day", "opened_at", "priority", "handle_minutes"}
    assert first["priority"].isin(support.PRIORITIES).all()
    assert first["handle_minutes"].between(1.0, 120.0).all()
    assert first["opened_at"].str.slice(11, 13).astype(int).between(8, 19).all()


def test_generate_changes_with_seed() -> None:
    assert not support.generate(1).equals(support.generate(2))
