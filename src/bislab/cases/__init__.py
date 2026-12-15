"""Registry of the five case studies, in report order."""

from __future__ import annotations

from . import attribution, basket, demand, process, support
from .base import CaseResult, CaseSpec

CASES: tuple[CaseSpec, ...] = (
    CaseSpec(
        slug="basket",
        title="Grocery basket affinity",
        question="Which products actually move together?",
        summary="Apriori itemsets and association rules on 4,000 synthetic grocery baskets.",
        run=basket.run,
        generate=basket.generate,
        dataset="One row per basket item: basket_id, item, category, price_usd.",
    ),
    CaseSpec(
        slug="support",
        title="Support queue staffing",
        question="How many agents does the queue actually need?",
        summary="Erlang C staffing plus a discrete-event FIFO queue on 30 days of tickets.",
        run=support.run,
        generate=support.generate,
        dataset="One row per ticket: ticket_id, opened_at, priority, handle_minutes.",
    ),
    CaseSpec(
        slug="attribution",
        title="Multi-touch attribution",
        question="Who deserves credit for a conversion?",
        summary=(
            "Last-click, first-click, linear, and Markov removal-effect attribution "
            "on 6,000 journeys."
        ),
        run=attribution.run,
        generate=attribution.generate,
        dataset="One row per journey: journey_id, path, touches, converted, revenue_usd.",
    ),
    CaseSpec(
        slug="demand",
        title="Demand forecasting backtest",
        question="Can a forecast beat the same weekday last week?",
        summary="Rolling-origin HistGradientBoosting backtest against a seasonal-naive baseline.",
        run=demand.run,
        generate=demand.generate,
        dataset="One row per store-day: date, store, store_code, units, promo.",
    ),
    CaseSpec(
        slug="process",
        title="Order-to-cash process mining",
        question="Where does an order actually get stuck?",
        summary="Cycle time, waits, rework, variants, and conformance from a raw event log.",
        run=process.run,
        generate=process.generate,
        dataset="One row per event: order_id, activity, timestamp, order_value_usd, channel.",
    ),
)

CASE_MAP = {spec.slug: spec for spec in CASES}
SLUGS = tuple(spec.slug for spec in CASES)


def get_case(slug: str) -> CaseSpec:
    try:
        return CASE_MAP[slug]
    except KeyError as exc:
        raise ValueError(f"unknown case '{slug}'; choose from {', '.join(SLUGS)}") from exc


def run_case(slug: str, seed: int) -> CaseResult:
    return get_case(slug).run(seed)
