from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bislab.cases import basket


def test_generate_is_deterministic_and_has_expected_columns() -> None:
    first = basket.generate(11)
    second = basket.generate(11)
    pd.testing.assert_frame_equal(first, second)
    assert set(first.columns) == {"basket_id", "item", "item_name", "category", "price_usd"}
    assert first["item"].nunique() == len(basket.CATALOG)
    assert (first.groupby("basket_id").size() >= 2).all()


def test_generate_changes_with_seed() -> None:
    first = basket.generate(1)
    second = basket.generate(2)
    assert not first.equals(second)


def test_frequent_itemsets_counts_a_tiny_log() -> None:
    transactions = [
        frozenset({"bread", "butter"}),
        frozenset({"bread", "butter"}),
        frozenset({"bread"}),
        frozenset({"milk"}),
    ]
    itemsets = basket.frequent_itemsets(transactions, min_count=2, max_size=2)
    assert itemsets[frozenset({"bread"})] == 3
    assert itemsets[frozenset({"butter"})] == 2
    assert itemsets[frozenset({"bread", "butter"})] == 2
    assert frozenset({"milk"}) not in itemsets
    assert all(len(itemset) <= 2 for itemset in itemsets)


def test_frequent_itemsets_rejects_bad_support() -> None:
    with pytest.raises(ValueError):
        basket.frequent_itemsets([frozenset({"a"})], min_count=0)


def test_frequent_itemsets_handles_empty_input() -> None:
    assert basket.frequent_itemsets([], min_count=1) == {}


def test_association_rules_hand_computed() -> None:
    transactions = [
        frozenset({"bread", "butter"}),
        frozenset({"bread", "butter"}),
        frozenset({"bread"}),
        frozenset({"butter"}),
    ]
    itemsets = basket.frequent_itemsets(transactions, min_count=2)
    rules = basket.association_rules(itemsets, len(transactions), min_confidence=0.0)
    bread_to_butter = next(
        rule
        for rule in rules
        if rule.antecedent == ("bread",) and rule.consequent == ("butter",)
    )
    assert bread_to_butter.support == pytest.approx(0.5)
    assert bread_to_butter.confidence == pytest.approx(2 / 3)
    assert bread_to_butter.lift == pytest.approx((2 / 3) / 0.75)
    assert rules == sorted(rules, key=lambda rule: (rule.lift, rule.support), reverse=True)


def test_planted_pairs_are_recovered() -> None:
    frame = basket.generate(7)
    transactions = basket._transactions(frame)
    itemsets = basket.frequent_itemsets(transactions, min_count=60)
    for left, right, _ in basket.PLANTED:
        assert frozenset({left, right}) in itemsets


def test_rule_title_uses_display_names() -> None:
    rule = basket.Rule(
        antecedent=("bread",),
        consequent=("butter",),
        support=0.2,
        confidence=0.5,
        lift=2.0,
        count=100,
        antecedent_count=200,
    )
    assert rule.title == "Bread -> Butter"


def test_run_reports_threshold_sensitivity() -> None:
    result = basket.run(7)
    titles = [table.title for table in result.tables]
    assert "Support-threshold sensitivity" in titles
    sensitivity = next(t for t in result.tables if t.title == "Support-threshold sensitivity")
    assert len(sensitivity.rows) == 5
    # raising the support floor can never add itemsets
    counts = [int(row[1].replace(",", "")) for row in sensitivity.rows]
    assert counts == sorted(counts, reverse=True)


def test_transactions_reject_missing_columns() -> None:
    frame = pd.DataFrame({"basket_id": [1, 1]})
    with pytest.raises(ValueError):
        basket._transactions(frame)


def test_dataset_prices_match_catalog() -> None:
    frame = basket.generate(3)
    expected = frame["item"].map(basket.PRICE).to_numpy()
    np.testing.assert_allclose(frame["price_usd"].to_numpy(), expected)
