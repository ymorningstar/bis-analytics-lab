"""Case 5: order-to-cash process mining.

The generator produces an event log, not a summary. Everything below is reconstructed
from (order, activity, timestamp) rows: cycle times, waits, rework, variants, and
conformance to the happy path.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

from ..format import duration, integer, pct
from .base import CaseResult, Chart, Metric, Series, Table

ORDERS = 2500
DAYS = 90
HAPPY_PATH = (
    "order_received",
    "credit_check",
    "pick",
    "pack",
    "ship",
    "invoice",
    "payment",
    "close",
)
ACTIVITIES = (
    ("order_received", "Order received"),
    ("credit_check", "Credit check"),
    ("pick", "Pick"),
    ("pack", "Pack"),
    ("ship", "Ship"),
    ("invoice", "Invoice"),
    ("invoice_correction", "Invoice correction"),
    ("payment", "Payment"),
    ("close", "Close"),
)
LABELS = dict(ACTIVITIES)


@dataclass(frozen=True)
class CaseTrace:
    order_id: str
    activities: tuple[str, ...]
    hours: tuple[float, ...]

    @property
    def cycle_hours(self) -> float:
        return self.hours[-1] - self.hours[0]


def generate(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    start = pd.Timestamp("2026-01-05 08:00:00")
    for order_number in range(ORDERS):
        order_id = f"SO-{order_number:05d}"
        value = float(np.round(np.exp(rng.normal(7.2, 0.8)), 2))
        channel = str(rng.choice(["web", "phone", "field"], p=np.array([0.62, 0.28, 0.10])))
        express = bool(rng.random() < 0.08)
        review_probability = 0.55 if value > 2500 else 0.10
        review = bool(not express and rng.random() < review_probability)
        correction = bool(rng.random() < 0.10)

        def gap(median_hours: float, sigma: float) -> float:
            return float(np.exp(rng.normal(np.log(median_hours), sigma)))

        activities = ["order_received"]
        offsets = [0.0]
        clock = 0.0
        if express:
            clock += gap(1.0, 0.4)
        else:
            clock += gap(0.6, 0.3)
            activities.append("credit_check")
            offsets.append(clock)
            if review:
                clock += gap(30.0, 0.55)
                activities.append("credit_check")
                offsets.append(clock)
            clock += gap(1.2, 0.4)
        activities.append("pick")
        offsets.append(clock)
        clock += gap(1.6, 0.45)
        activities.append("pack")
        offsets.append(clock)
        clock += gap(1.1, 0.40)
        activities.append("ship")
        offsets.append(clock)
        clock += gap(0.6, 0.35)
        activities.append("invoice")
        offsets.append(clock)
        if correction:
            clock += gap(10.0, 0.5)
            activities.append("invoice_correction")
            offsets.append(clock)
            clock += gap(1.5, 0.4)
            activities.append("invoice")
            offsets.append(clock)
        clock += gap(4.0, 0.6)
        activities.append("payment")
        offsets.append(clock)
        clock += gap(0.8, 0.35)
        activities.append("close")
        offsets.append(clock)

        opened = start + pd.Timedelta(days=float(rng.uniform(0, DAYS)))
        for activity, offset in zip(activities, offsets, strict=True):
            rows.append(
                {
                    "order_id": order_id,
                    "activity": activity,
                    "timestamp": (opened + pd.Timedelta(hours=offset)).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "order_value_usd": value,
                    "channel": channel,
                }
            )
    return pd.DataFrame.from_records(rows)


def build_cases(frame: pd.DataFrame) -> list[CaseTrace]:
    required = {"order_id", "activity", "timestamp"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"event log is missing columns: {sorted(missing)}")
    cases: list[CaseTrace] = []
    ordered = frame.assign(_ts=pd.to_datetime(frame["timestamp"])).sort_values(
        ["order_id", "_ts"], kind="stable"
    )
    for order_id, group in ordered.groupby("order_id", sort=False):
        activities = tuple(str(value) for value in group["activity"])
        seconds = group["_ts"].to_numpy(dtype="datetime64[s]").astype(np.int64)
        hours = tuple(float(value) / 3600.0 for value in (seconds - seconds[0]))
        if any(right < left for left, right in pairwise(hours)):
            raise ValueError(f"non-monotonic timestamps for order {order_id}")
        cases.append(CaseTrace(order_id=str(order_id), activities=activities, hours=hours))
    return cases


def activity_waits(cases: list[CaseTrace]) -> dict[str, list[float]]:
    waits: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        for index in range(len(case.activities) - 1):
            waits[case.activities[index]].append(case.hours[index + 1] - case.hours[index])
    return waits


def run(seed: int) -> CaseResult:
    started = time.perf_counter()
    frame = generate(seed)
    cases = build_cases(frame)
    if not cases:
        raise ValueError("empty event log")
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    cycles = np.array([case.cycle_hours for case in cases])
    median_cycle = float(np.median(cycles))
    p90_cycle = float(np.percentile(cycles, 90))

    waits = activity_waits(cases)
    wait_table = sorted(
        (
            (activity, float(np.mean(values)), len(values), sum(values))
            for activity, values in waits.items()
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    bottleneck_activity, bottleneck_wait = wait_table[0][0], wait_table[0][1]
    total_wait_hours = sum(item[3] for item in wait_table)

    rework = 0
    variants: Counter[tuple[str, ...]] = Counter()
    happy = 0
    for case in cases:
        counts = Counter(case.activities)
        if any(count > 1 for count in counts.values()):
            rework += 1
        variants[case.activities] += 1
        if case.activities == HAPPY_PATH:
            happy += 1
    rework_rate = rework / len(cases)
    conformance = happy / len(cases)

    variant_rows = []
    happy_median = float(
        np.median([case.cycle_hours for case in cases if case.activities == HAPPY_PATH])
    ) if happy else 0.0
    for variant, count in variants.most_common(6):
        median = float(
            np.median([case.cycle_hours for case in cases if case.activities == variant])
        )
        variant_rows.append(
            (
                " → ".join(LABELS.get(activity, activity) for activity in variant),
                integer(count),
                pct(count / len(cases)),
                duration(median),
                f"{((median / happy_median - 1) * 100):+.0f}%" if happy_median else "—",
            )
        )

    wait_rows = tuple(
        (
            LABELS.get(activity, activity),
            integer(count),
            duration(mean_wait),
            pct(share / total_wait_hours),
            "bottleneck" if activity == bottleneck_activity else "",
        )
        for activity, mean_wait, count, share in wait_table
        if activity in LABELS
    )

    throughput = len(cases) / DAYS
    metrics = (
        Metric("Orders", integer(len(cases)), f"{throughput:.1f} completed per day"),
        Metric("Median cycle", duration(median_cycle), "order received to close"),
        Metric("P90 cycle", duration(p90_cycle), "nine in ten finish faster"),
        Metric("Bottleneck", LABELS[bottleneck_activity], f"mean wait {duration(bottleneck_wait)}"),
        Metric("Rework rate", pct(rework_rate), "orders with a repeated activity"),
        Metric("Variants", str(len(variants)), "distinct activity sequences"),
        Metric("Happy-path", pct(conformance), "exact standard sequence"),
    )

    chart = Chart(
        title="Average wait after each activity",
        caption="Wait is time from one event to the next within the same order. It mixes "
        "queue time and handling time; the event log does not distinguish them.",
        categories=tuple(LABELS.get(activity, activity) for activity, _, _, _ in wait_table),
        series=(Series("Mean wait (h)", tuple(round(mean, 2) for _, mean, _, _ in wait_table)),),
        unit="h",
    )

    headline = (
        f"{LABELS[bottleneck_activity]} is the bottleneck with a mean wait of "
        f"{duration(bottleneck_wait)} per occurrence; {pct(rework_rate)} of orders loop, "
        f"{pct(conformance)} follow the exact happy path, and the median order closes in "
        f"{duration(median_cycle)}."
    )

    return CaseResult(
        slug="process",
        title="Where does an order actually get stuck?",
        question="Twenty thousand event-log rows from order-to-cash: which step consumes "
        "the wait, how often does work loop back, and how many process variants exist?",
        headline=headline,
        metrics=metrics,
        tables=(
            Table(
                title="Wait by activity",
                columns=("Activity", "Occurrences", "Mean wait", "Share of all wait", "Flag"),
                rows=wait_rows,
                note="Share of all wait sums to 100% across activities. The final activity "
                "has no outgoing wait and is absent from this table.",
            ),
            Table(
                title="Most common variants",
                columns=("Variant", "Orders", "Share", "Median cycle", "vs happy path"),
                rows=tuple(variant_rows),
                note=f"Happy-path median cycle is {duration(happy_median)}. The arrow shows "
                "the sequence of activities, including repeated ones.",
            ),
        ),
        chart=chart,
        method_notes=(
            "The event log is sorted per order by timestamp and every trace is validated "
            "for monotonic time. Cycle time is the gap between the first and last event; "
            "waits are the gaps between consecutive events.",
            "An activity's mean wait averages every occurrence of that activity across all "
            "orders. This is deliberately per occurrence rather than per order: an activity "
            "that appears twice in a review loop should not have its delay halved by orders "
            "that skip it.",
            "Rework is any order where an activity repeats. Variants are the distinct "
            "activity tuples; the happy path is the exact standard sequence with a single "
            "credit check and no corrections.",
            "Conformance compares against that single sequence. Note that this is strict: "
            "an order that is correct but expedited counts as a non-conforming variant, "
            "because conformance here means 'followed the modelled path', not 'was valid'.",
        ),
        assumptions=(
            "Every event timestamp is treated as the start of that activity, so the gap "
            "after an event contains that activity's own handling time and the queue in "
            "front of the next one.",
            "The generator plants a credit-review queue on higher-value orders and a small "
            "invoice-correction loop. Real logs also contain cancellations, partial "
            "shipments, and system retries, which are not modelled.",
            "The event log has no resource or cost information, so the analysis can rank "
            "wait but cannot attribute it to a person or team.",
            "Throughput divides completed orders by calendar days, not working days; the "
            "factory calendar would change the number slightly.",
        ),
        rows=len(frame),
        seed=seed,
        elapsed_ms=elapsed_ms,
    )
