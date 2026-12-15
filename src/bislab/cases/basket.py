"""Case 1: grocery basket affinity with a real Apriori implementation.

The generator plants six cross-category pairs and several staple clusters. The
analysis then has to rediscover them from transaction data alone -- no planted
label is passed to the miner.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from ..format import decimal, integer, money, pct, ratio
from .base import CaseResult, Chart, Metric, Series, Table

BASKETS = 4000
MIN_SUPPORT = 0.015
MAX_SIZE = 3
MIN_CONFIDENCE = 0.25

# (slug, display name, category, price, base sampling weight)
CATALOG: tuple[tuple[str, str, str, float, float], ...] = (
    ("bread", "Bread", "bakery", 2.50, 6.5),
    ("butter", "Butter", "dairy", 4.20, 3.0),
    ("pasta", "Pasta", "pantry", 1.80, 4.4),
    ("pasta_sauce", "Pasta sauce", "pantry", 3.40, 3.2),
    ("coffee", "Coffee", "beverages", 8.90, 4.0),
    ("sugar", "Sugar", "pantry", 1.60, 3.4),
    ("shampoo", "Shampoo", "personal_care", 5.50, 2.7),
    ("conditioner", "Conditioner", "personal_care", 5.20, 2.2),
    ("chips", "Chips", "snacks", 2.20, 4.8),
    ("salsa", "Salsa", "snacks", 3.10, 1.9),
    ("tea", "Tea", "beverages", 4.80, 4.2),
    ("honey", "Honey", "pantry", 6.40, 1.6),
    ("milk", "Milk", "dairy", 1.90, 7.2),
    ("eggs", "Eggs", "dairy", 3.60, 5.8),
    ("rice", "Rice", "pantry", 2.80, 4.6),
    ("chicken", "Chicken", "meat", 7.50, 3.4),
    ("yogurt", "Yogurt", "dairy", 2.40, 4.0),
    ("cheese", "Cheese", "dairy", 6.10, 3.1),
    ("tomato", "Tomato", "produce", 1.20, 4.7),
    ("onion", "Onion", "produce", 0.90, 4.4),
    ("apples", "Apples", "produce", 3.30, 3.3),
    ("bananas", "Bananas", "produce", 1.70, 4.1),
    ("olive_oil", "Olive oil", "pantry", 9.20, 2.1),
    ("flour", "Flour", "pantry", 2.10, 2.0),
    ("detergent", "Detergent", "household", 7.80, 2.6),
    ("toothpaste", "Toothpaste", "personal_care", 3.90, 2.4),
    ("razors", "Razors", "personal_care", 6.70, 1.3),
    ("cereal", "Cereal", "breakfast", 5.10, 3.6),
    ("juice", "Juice", "beverages", 4.50, 3.9),
    ("chocolate", "Chocolate", "snacks", 2.60, 4.3),
)

DISPLAY = {row[0]: row[1] for row in CATALOG}
CATEGORY = {row[0]: row[2] for row in CATALOG}
PRICE = {row[0]: row[3] for row in CATALOG}

# directed planted affinities: if left is in the basket, right is added with probability p
PLANTED: tuple[tuple[str, str, float], ...] = (
    ("bread", "butter", 0.58),
    ("pasta", "pasta_sauce", 0.62),
    ("coffee", "sugar", 0.55),
    ("shampoo", "conditioner", 0.60),
    ("chips", "salsa", 0.52),
    ("tea", "honey", 0.48),
)

# staple clusters unrelated to the pairs above -- these keep lift honest
CLUSTERS: tuple[tuple[tuple[tuple[str, float], ...], float], ...] = (
    ((("milk", 0.90), ("eggs", 0.80), ("bread", 0.70)), 0.34),
    ((("chicken", 0.90), ("tomato", 0.70), ("onion", 0.65), ("rice", 0.60)), 0.22),
    ((("bananas", 0.85), ("apples", 0.60), ("yogurt", 0.65)), 0.20),
)


@dataclass(frozen=True)
class Rule:
    antecedent: tuple[str, ...]
    consequent: tuple[str, ...]
    support: float
    confidence: float
    lift: float
    count: int
    antecedent_count: int

    @property
    def title(self) -> str:
        left = " + ".join(DISPLAY[item] for item in self.antecedent)
        right = " + ".join(DISPLAY[item] for item in self.consequent)
        return f"{left} -> {right}"


def generate(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    items = [row[0] for row in CATALOG]
    weights = np.array([row[4] for row in CATALOG], dtype=float)
    weights = weights / weights.sum()
    basket_ids: list[int] = []
    item_ids: list[str] = []
    for basket_id in range(BASKETS):
        size = int(np.clip(rng.poisson(6.0) + 2, 2, 16))
        chosen = [str(item) for item in rng.choice(items, size=size, replace=False, p=weights)]
        chosen_set = set(chosen)
        for left, right, probability in PLANTED:
            if left in chosen_set and right not in chosen_set and rng.random() < probability:
                chosen_set.add(right)
        for cluster, probability in CLUSTERS:
            if rng.random() < probability:
                for item, item_probability in cluster:
                    if rng.random() < item_probability:
                        chosen_set.add(item)
        for item in chosen_set:
            basket_ids.append(basket_id)
            item_ids.append(item)
    frame = pd.DataFrame({"basket_id": basket_ids, "item": item_ids})
    frame["item_name"] = frame["item"].map(DISPLAY)
    frame["category"] = frame["item"].map(CATEGORY)
    frame["price_usd"] = frame["item"].map(PRICE)
    return frame.sort_values(["basket_id", "item"], ignore_index=True)


def _transactions(frame: pd.DataFrame) -> list[frozenset[str]]:
    missing = {"basket_id", "item"} - set(frame.columns)
    if missing:
        raise ValueError(f"basket data is missing columns: {sorted(missing)}")
    baskets: dict[int, set[str]] = {}
    for basket_id, item in zip(frame["basket_id"], frame["item"], strict=True):
        baskets.setdefault(int(basket_id), set()).add(str(item))
    return [frozenset(items) for _, items in sorted(baskets.items())]


def frequent_itemsets(
    transactions: list[frozenset[str]], min_count: int, max_size: int = 3
) -> dict[frozenset[str], int]:
    """Apriori with candidate pruning and vectorised support counting.

    Support is counted against a boolean basket x item matrix, so each candidate is a
    column-wise AND and a sum rather than a Python loop over forty thousand baskets.
    """

    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    items = sorted({item for basket in transactions for item in basket})
    if not items:
        return {}
    position = {item: index for index, item in enumerate(items)}
    presence = np.zeros((len(transactions), len(items)), dtype=bool)
    for row, basket in enumerate(transactions):
        presence[row, [position[item] for item in basket]] = True
    single_counts = presence.sum(axis=0)
    frequent: dict[frozenset[str], int] = {}
    previous: set[frozenset[int]] = set()
    for index, item in enumerate(items):
        count = int(single_counts[index])
        if count >= min_count:
            frequent[frozenset([item])] = count
            previous.add(frozenset([index]))
    k = 2
    while previous and k <= max_size:
        ordered = sorted(previous, key=lambda fs: tuple(sorted(fs)))
        candidates: set[frozenset[int]] = set()
        for index, left in enumerate(ordered):
            for right in ordered[index + 1 :]:
                union = left | right
                if len(union) != k:
                    continue
                if all(frozenset(sub) in previous for sub in combinations(sorted(union), k - 1)):
                    candidates.add(union)
        next_level: set[frozenset[int]] = set()
        for candidate in candidates:
            indices = sorted(candidate)
            count = int(presence[:, indices].all(axis=1).sum())
            if count >= min_count:
                frequent[frozenset(items[index] for index in candidate)] = count
                next_level.add(candidate)
        previous = next_level
        k += 1
    return frequent


def association_rules(
    itemsets: dict[frozenset[str], int],
    basket_count: int,
    min_confidence: float = MIN_CONFIDENCE,
) -> list[Rule]:
    rules: list[Rule] = []
    for itemset, count in itemsets.items():
        if len(itemset) < 2:
            continue
        support = count / basket_count
        for size in range(1, len(itemset)):
            for combo in combinations(sorted(itemset), size):
                antecedent = frozenset(combo)
                consequent = itemset - antecedent
                antecedent_count = itemsets.get(antecedent)
                consequent_count = itemsets.get(consequent)
                if not antecedent_count or not consequent_count:
                    continue
                confidence = count / antecedent_count
                if confidence < min_confidence:
                    continue
                lift = confidence / (consequent_count / basket_count)
                rules.append(
                    Rule(
                        antecedent=tuple(sorted(antecedent)),
                        consequent=tuple(sorted(consequent)),
                        support=support,
                        confidence=confidence,
                        lift=lift,
                        count=count,
                        antecedent_count=antecedent_count,
                    )
                )
    return sorted(rules, key=lambda rule: (rule.lift, rule.support), reverse=True)


def run(seed: int) -> CaseResult:
    started = time.perf_counter()
    frame = generate(seed)
    transactions = _transactions(frame)
    if not transactions:
        raise ValueError("no baskets to analyse")
    basket_count = len(transactions)
    min_count = max(1, int(np.ceil(MIN_SUPPORT * basket_count)))
    itemsets = frequent_itemsets(transactions, min_count, MAX_SIZE)
    rules = association_rules(itemsets, basket_count)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    sizes = [len(basket) for basket in transactions]
    average_size = sum(sizes) / len(sizes)
    top_rules = rules[:8]
    leader = rules[0] if rules else None

    def ceiling(rule: Rule) -> float:
        missing = max(0, rule.antecedent_count - rule.count)
        return missing * sum(PRICE[item] for item in rule.consequent)

    eligible = [rule for rule in rules if rule.confidence >= 0.5] or rules
    opportunities = sorted(eligible, key=ceiling, reverse=True)[:6]
    biggest = opportunities[0] if opportunities else None

    table_rows = tuple(
        (
            " + ".join(DISPLAY[item] for item in rule.antecedent),
            " + ".join(DISPLAY[item] for item in rule.consequent),
            pct(rule.support),
            pct(rule.confidence),
            ratio(rule.lift),
            integer(rule.count),
            money(ceiling(rule)),
        )
        for rule in top_rules
    )
    opportunity_rows = tuple(
        (
            " + ".join(DISPLAY[item] for item in rule.antecedent),
            " + ".join(DISPLAY[item] for item in rule.consequent),
            pct(rule.confidence),
            ratio(rule.lift),
            integer(rule.antecedent_count - rule.count),
            money(ceiling(rule)),
        )
        for rule in opportunities
    )
    sensitivity_rows = tuple(
        (
            pct(threshold),
            integer(sum(1 for count in itemsets.values() if count / basket_count >= threshold)),
            integer(sum(1 for rule in rules if rule.support >= threshold)),
            ratio(max((rule.lift for rule in rules if rule.support >= threshold), default=0.0))
            if any(rule.support >= threshold for rule in rules)
            else "n/a",
        )
        for threshold in (0.015, 0.02, 0.025, 0.03, 0.04)
    )
    paired = {
        frozenset(pair[:2])
        for pair in PLANTED
    }
    recovered = sum(1 for itemset in paired if itemset in itemsets)

    metrics = (
        Metric("Baskets", integer(basket_count), "one shopping trip each"),
        Metric("SKUs", str(len(CATALOG)), "single store, fixed prices"),
        Metric("Average basket", decimal(average_size, 1) + " items", "generated transaction"),
        Metric("Frequent itemsets", integer(len(itemsets)), f"support >= {pct(MIN_SUPPORT)}"),
        Metric("Rules kept", integer(len(rules)), f"confidence >= {pct(MIN_CONFIDENCE)}"),
        Metric(
            "Strongest lift",
            ratio(leader.lift) if leader else "n/a",
            leader.title if leader else "no rule passed",
        ),
        Metric(
            "Largest ceiling",
            money(ceiling(biggest)) if biggest else "n/a",
            biggest.title if biggest else "no rule passed",
        ),
    )

    chart = Chart(
        title="Largest revenue ceilings among the discovered rules",
        caption="Ceiling = baskets holding the antecedent without the consequent, times the "
        "consequent's price. It is what adoption would be worth at full price, not a forecast.",
        categories=tuple(rule.title for rule in opportunities),
        series=(
            Series("Revenue ceiling", tuple(round(ceiling(rule), 2) for rule in opportunities)),
        ),
        unit="$",
    )

    headline = (
        f"The miner recovered {recovered} of {len(PLANTED)} planted cross-category pairs. "
        f"Lift peaks on rare combinations ({leader.title}, {ratio(leader.lift)}), while the "
        f"largest actionable ceiling belongs to {biggest.title} at {money(ceiling(biggest))}."
        if leader and biggest
        else "No association rule cleared the support and confidence thresholds."
    )

    return CaseResult(
        slug="basket",
        title="Which products actually move together?",
        question="Given four thousand grocery baskets, which item combinations beat chance, "
        "and what is the revenue ceiling if a retailer acted on the strongest one?",
        headline=headline,
        metrics=metrics,
        tables=(
            Table(
                title="Strongest rules by lift",
                columns=(
                    "Antecedent",
                    "Consequent",
                    "Support",
                    "Confidence",
                    "Lift",
                    "Baskets with both",
                    "Revenue ceiling",
                ),
                rows=table_rows,
                note="Sorted by lift, which rewards rare consequents: a strong but uncommon "
                "rule can outrank a common one. Revenue ceiling = baskets containing the "
                "antecedent but not the consequent, times the consequent's price.",
            ),
            Table(
                title="Largest adoption ceilings",
                columns=(
                    "Antecedent",
                    "Consequent",
                    "Confidence",
                    "Lift",
                    "Baskets missing it",
                    "Revenue ceiling",
                ),
                rows=opportunity_rows,
                note="Rules below 50% confidence are excluded from this view. Ranking by "
                "ceiling favours frequent antecedents and valuable consequents; it is still "
                "an upper bound, not an adoption forecast.",
            ),
            Table(
                title="Support-threshold sensitivity",
                columns=("Minimum support", "Frequent itemsets", "Rules", "Best lift"),
                rows=sensitivity_rows,
                note="The lattice was mined at the lowest threshold shown; higher thresholds "
                "reuse the same counts. Lowering the floor would require re-mining and would "
                "surface many more spurious rules.",
            ),
            Table(
                title="Planted affinity check",
                columns=("Planted pair", "Frequent itemset recovered?"),
                rows=tuple(
                    (
                        " + ".join(DISPLAY[item] for item in sorted(pair)),
                        "yes" if pair in itemsets else "no",
                    )
                    for pair in sorted(paired, key=lambda fs: tuple(sorted(fs)))
                ),
                note="The generator plants these pairs; the miner never sees the list.",
            ),
        ),
        chart=chart,
        method_notes=(
            "Apriori enumerates candidate itemsets level by level and keeps those above "
            f"{pct(MIN_SUPPORT)} support. Candidate generation at size k joins frequent size "
            "k-1 sets and prunes any candidate whose subsets are not all frequent.",
            "Support is baskets containing the itemset divided by all baskets. Confidence is "
            "support(antecedent and consequent) divided by support(antecedent). Lift divides "
            "confidence by the consequent's own support.",
            "Rules are emitted for every non-empty antecedent/consequent split of a frequent "
            "itemset of size two or three, then filtered to confidence of at least "
            f"{pct(MIN_CONFIDENCE)} and sorted by lift.",
            "The opportunity table is a second, deliberately different ranking: rules below "
            "50% confidence are dropped, then the surviving rules are sorted by addressable "
            "revenue rather than lift. High lift answers 'is this surprising?'; the ceiling "
            "answers 'is this worth acting on?'.",
            f"The check on the right confirms {recovered}/{len(PLANTED)} planted pairs survive "
            "the support floor, which is the minimum evidence the method itself requires.",
        ),
        assumptions=(
            "Prices are fixed and the store has no promotions or stock-outs; a real basket "
            "analysis should segment by week and by promotion state.",
            "Lift is an association measure, not a causal effect. The revenue ceiling is an "
            "upper bound assuming every qualifying basket adopts the consequent at full price.",
            "Support thresholds are a judgement call: lower thresholds surface rare but "
            "valuable affinities and also many spurious ones.",
            "One basket equals one purchase occasion; household identity is not modelled.",
        ),
        rows=len(frame),
        seed=seed,
        elapsed_ms=elapsed_ms,
    )
