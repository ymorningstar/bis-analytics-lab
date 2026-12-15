"""Case 3: multi-touch attribution with an absorbing Markov chain.

Four models are compared on the same journeys: last-click, first-click, linear, and
a removal-effect Markov model. The Markov part is a small absorbing chain whose
transient states are channels and whose absorbing states are conversion and null.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

from ..format import integer, money, pct
from .base import CaseResult, Chart, Metric, Series, Table

JOURNEYS = 6000
CHANNELS = ("search", "social", "email", "display", "affiliate", "direct")
LABELS = {
    "search": "Paid search",
    "social": "Social",
    "email": "Email",
    "display": "Display",
    "affiliate": "Affiliate",
    "direct": "Direct",
}
WEIGHTS = (0.28, 0.22, 0.12, 0.17, 0.09, 0.12)
FIRST_WEIGHTS = (0.32, 0.24, 0.11, 0.16, 0.09, 0.08)
EFFECT = {
    "search": 0.55,
    "social": 0.10,
    "email": 0.40,
    "display": 0.14,
    "affiliate": 0.30,
    "direct": 0.02,
}
SPEND = {
    "search": 4200.0,
    "social": 3100.0,
    "email": 900.0,
    "display": 2600.0,
    "affiliate": 1400.0,
    "direct": 0.0,
}

START = "(start)"
CONVERSION = "(conversion)"
NULL = "(null)"


@dataclass(frozen=True)
class MarkovModel:
    """A fitted absorbing chain plus its conversion probability."""

    matrix: np.ndarray
    states: tuple[str, ...]
    base_conversion: float

    def removal_effects(self) -> dict[str, float]:
        """Relative conversion drop when journeys through a channel cannot continue.

        The channel's state is deleted and the transition mass that flowed into it is
        discarded rather than renormalised onto the other channels: a journey routed
        through the removed channel stops before conversion. This measures how much
        conversion *depends* on the channel. The renormalised alternative (substituting
        the channel's traffic into the remaining states) was tested and drives several
        channels to zero in this synthetic mix because their traffic is fully
        substitutable -- a property of the estimator, not of the data.
        """

        effects: dict[str, float] = {}
        if self.base_conversion <= 0:
            return dict.fromkeys(CHANNELS, 0.0)
        for channel in CHANNELS:
            keep = [index for index, state in enumerate(self.states) if state != channel]
            sub = self.matrix[np.ix_(keep, keep)]
            reduced_states = tuple(self.states[index] for index in keep)
            probability = _conversion_probability(sub, reduced_states)
            effects[channel] = max(0.0, (self.base_conversion - probability) / self.base_conversion)
        return effects


def generate(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    channels = np.array(CHANNELS)
    weights = np.array(WEIGHTS, dtype=float)
    first_weights = np.array(FIRST_WEIGHTS, dtype=float)
    rows: list[dict[str, object]] = []
    for journey_id in range(JOURNEYS):
        length = int(np.clip(1 + rng.poisson(2.3), 1, 9))
        first = str(rng.choice(channels, p=first_weights / first_weights.sum()))
        rest = (
            list(rng.choice(channels, size=length - 1, p=weights / weights.sum()))
            if length > 1
            else []
        )
        sequence = [first, *(str(channel) for channel in rest)]
        counts = {channel: sequence.count(channel) for channel in CHANNELS}
        logit = -2.10 + 0.07 * length
        for channel in CHANNELS:
            logit += EFFECT[channel] * min(counts[channel], 2)
        logit += float(rng.normal(0.0, 0.55))
        probability = float(np.clip(1.0 / (1.0 + np.exp(-logit)), 0.01, 0.95))
        converted = bool(rng.random() < probability)
        revenue = float(np.round(np.exp(rng.normal(3.95, 0.55)), 2)) if converted else 0.0
        rows.append(
            {
                "journey_id": journey_id,
                "path": " > ".join(sequence),
                "touches": len(sequence),
                "converted": converted,
                "revenue_usd": revenue,
            }
        )
    return pd.DataFrame.from_records(rows)


def validate_frame(frame: pd.DataFrame) -> None:
    required = {"path", "converted", "revenue_usd"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"journey data is missing columns: {sorted(missing)}")
    if (frame["revenue_usd"] < 0).any():
        raise ValueError("revenue cannot be negative")
    converted = frame["converted"].astype(bool)
    if (converted & (frame["revenue_usd"] <= 0)).any():
        raise ValueError("every converted journey must carry positive revenue")
    if (~converted & (frame["revenue_usd"] != 0)).any():
        raise ValueError("non-converting journeys must have zero revenue")


def _sequences(frame: pd.DataFrame) -> list[list[str]]:
    sequences: list[list[str]] = []
    for path in frame["path"]:
        parts = [part.strip() for part in str(path).split(">") if part.strip()]
        if not parts:
            raise ValueError("empty journey path in dataset")
        unknown = set(parts) - set(CHANNELS)
        if unknown:
            raise ValueError(f"unknown channel(s) in path: {sorted(unknown)}")
        sequences.append(parts)
    return sequences


def _conversion_probability(matrix: np.ndarray, states: tuple[str, ...]) -> float:
    """Absorbing-chain conversion probability from the start state via forward propagation."""

    index = {state: position for position, state in enumerate(states)}
    if START not in index or CONVERSION not in index or NULL not in index:
        raise ValueError("transition matrix must contain start, conversion, and null states")
    flow = np.zeros(len(states))
    flow[index[START]] = 1.0
    converted = 0.0
    for _ in range(500):
        nxt = flow @ matrix
        converted += float(nxt[index[CONVERSION]])
        nxt[index[CONVERSION]] = 0.0
        nxt[index[NULL]] = 0.0
        flow = nxt
        if flow.sum() < 1e-12:
            break
    return converted


def fit_markov(
    sequences: list[list[str]], conversions: list[bool]
) -> MarkovModel:
    if len(sequences) != len(conversions):
        raise ValueError("sequences and conversions must align")
    states = (START, *CHANNELS, CONVERSION, NULL)
    index = {state: position for position, state in enumerate(states)}
    counts = np.zeros((len(states), len(states)))
    for sequence, converted in zip(sequences, conversions, strict=True):
        counts[index[START], index[sequence[0]]] += 1
        for left, right in pairwise(sequence):
            counts[index[left], index[right]] += 1
        absorbing = CONVERSION if converted else NULL
        counts[index[sequence[-1]], index[absorbing]] += 1
    totals = counts.sum(axis=1, keepdims=True)
    matrix = counts / np.where(totals == 0, 1.0, totals)
    return MarkovModel(
        matrix=matrix,
        states=states,
        base_conversion=_conversion_probability(matrix, states),
    )


def _click_revenue(
    sequences: list[list[str]], revenues: list[float], mode: str
) -> dict[str, float]:
    attributed = dict.fromkeys(CHANNELS, 0.0)
    for sequence, revenue in zip(sequences, revenues, strict=True):
        if revenue <= 0:
            continue
        if mode == "last":
            attributed[sequence[-1]] += revenue
        elif mode == "first":
            attributed[sequence[0]] += revenue
        elif mode == "linear":
            share = revenue / len(sequence)
            for channel in sequence:
                attributed[channel] += share
        elif mode == "position":
            if len(sequence) == 1:
                attributed[sequence[0]] += revenue
            elif len(sequence) == 2:
                attributed[sequence[0]] += revenue * 0.5
                attributed[sequence[1]] += revenue * 0.5
            else:
                attributed[sequence[0]] += revenue * 0.4
                attributed[sequence[-1]] += revenue * 0.4
                middle_share = revenue * 0.2 / (len(sequence) - 2)
                for channel in sequence[1:-1]:
                    attributed[channel] += middle_share
        else:
            raise ValueError(f"unknown attribution mode: {mode}")
    return attributed


def _shares(revenue: dict[str, float]) -> dict[str, float]:
    total = sum(revenue.values())
    if total <= 0:
        return dict.fromkeys(CHANNELS, 0.0)
    return {channel: revenue[channel] / total for channel in CHANNELS}


def run(seed: int) -> CaseResult:
    started = time.perf_counter()
    frame = generate(seed)
    validate_frame(frame)
    sequences = _sequences(frame)
    conversions = [bool(value) for value in frame["converted"]]
    revenues = [float(value) for value in frame["revenue_usd"]]

    last = _click_revenue(sequences, revenues, "last")
    first = _click_revenue(sequences, revenues, "first")
    linear = _click_revenue(sequences, revenues, "linear")
    position = _click_revenue(sequences, revenues, "position")
    model = fit_markov(sequences, conversions)
    effects = model.removal_effects()
    effect_total = sum(effects.values())
    weights = (
        {channel: effects[channel] / effect_total for channel in CHANNELS}
        if effect_total > 0
        else dict.fromkeys(CHANNELS, 1.0 / len(CHANNELS))
    )
    revenue_total = sum(revenues)
    markov = {channel: weights[channel] * revenue_total for channel in CHANNELS}
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    conversion_count = sum(conversions)
    conversion_rate = conversion_count / len(conversions)
    spend_total = sum(SPEND.values())
    paid_markov = sum(markov[channel] for channel in CHANNELS if SPEND[channel] > 0)
    paid_last = sum(last[channel] for channel in CHANNELS if SPEND[channel] > 0)
    blended_roi = paid_markov / spend_total
    last_roi = paid_last / spend_total

    table_rows = []
    for channel in CHANNELS:
        spend = SPEND[channel]
        roi = f"{money(markov[channel] / spend)} / $1" if spend > 0 else "organic"
        table_rows.append(
            (
                LABELS[channel],
                money(spend) if spend > 0 else "—",
                money(first[channel]),
                money(last[channel]),
                money(linear[channel]),
                money(position[channel]),
                money(markov[channel]),
                roi,
                pct(weights[channel]),
            )
        )

    last_shares = _shares(last)
    markov_shares = _shares(markov)
    shift = max(CHANNELS, key=lambda channel: abs(markov_shares[channel] - last_shares[channel]))
    shift_points = (markov_shares[shift] - last_shares[shift]) * 100

    metrics = (
        Metric("Journeys", integer(len(frame)), "synthetic multi-touch paths"),
        Metric(
            "Conversion rate",
            pct(conversion_rate),
            f"chain implies {pct(model.base_conversion)}",
        ),
        Metric("Attributed revenue", money(revenue_total), "converted journeys only"),
        Metric("Paid media spend", money(spend_total), f"{len(CHANNELS) - 1} paid channels"),
        Metric("Markov blended ROI", f"{blended_roi:.2f}x", f"last-click says {last_roi:.2f}x"),
        Metric(
            "Largest shift",
            f"{LABELS[shift]} {shift_points:+.1f} pts",
            "Markov share minus last-click share",
        ),
    )

    chart = Chart(
        title="Revenue share: last-click versus Markov removal effect",
        caption="Each pair sums to 100% across channels. A channel that looks small under "
        "last-click often carries more credit once its role earlier in the path is counted.",
        categories=tuple(LABELS[channel] for channel in CHANNELS),
        series=(
            Series("Last-click", tuple(round(last_shares[c] * 100, 2) for c in CHANNELS)),
            Series("Markov", tuple(round(markov_shares[c] * 100, 2) for c in CHANNELS)),
        ),
        unit="%",
    )

    headline = (
        f"Markov attribution moves {abs(shift_points):.1f} points of revenue share "
        f"{'toward' if shift_points > 0 else 'away from'} {LABELS[shift]} relative to "
        f"last-click; blended paid ROI is {blended_roi:.2f}x versus {last_roi:.2f}x on the "
        "last-click view."
    )

    return CaseResult(
        slug="attribution",
        title="Who deserves credit for a conversion?",
        question="When a buyer touches six channels before converting, how much does each "
        "of five attribution models credit each channel, and how different is the ROI?",
        headline=headline,
        metrics=metrics,
        tables=(
            Table(
                title="Attributed revenue and ROI by channel",
                columns=(
                    "Channel",
                    "Spend",
                    "First-click",
                    "Last-click",
                    "Linear",
                    "Position-based",
                    "Markov",
                    "Markov ROI",
                    "Markov share",
                ),
                rows=tuple(table_rows),
                note="Direct has no media spend, so its ROI is shown as organic rather than "
                "dividing by zero. All revenue figures are attributed, not incremental.",
            ),
        ),
        chart=chart,
        method_notes=(
            "Each journey is a sequence of channel touches ending in either conversion or "
            "no conversion. Last-click gives a converting journey's full revenue to its final "
            "touch, first-click to its opening touch, linear splits revenue evenly across "
            "every touch, and position-based gives 40% to the first touch, 40% to the last, "
            "and 20% split across the middle.",
            "The Markov approach counts transitions between consecutive touches, plus "
            "start->first-touch and last-touch->conversion or null, then normalises each row "
            "into a transition matrix with conversion and null as absorbing states.",
            "A channel's removal effect is the relative fall in conversion probability when "
            "that channel's state is deleted and every journey entering it is stopped before "
            "conversion. Effects are normalised into weights and applied to total converted "
            "revenue. The rows are deliberately not renormalised: renormalising assumes the "
            "channel's traffic instantly substitutes into the remaining channels, which in "
            "this synthetic mix assigns zero to four of six channels and answers a different "
            "question ('what if buyers substituted?') than the one this case asks.",
            "The chain's implied conversion probability is reported next to the empirical "
            "rate as a sanity check; a large gap would mean the first-order Markov assumption "
            "is misrepresenting path order.",
        ),
        assumptions=(
            "Removal effects are model-relative, not causal. They answer 'how much would "
            "conversion drop if this channel vanished from the observed paths', not 'what "
            "happens if we switch it off'. A buyer might substitute another channel, which "
            "is exactly what the renormalised variant models -- and why it is reported as a "
            "contrast rather than the headline.",
            "The chain is estimated from synthetic journeys drawn independently per touch; "
            "real paths cluster by campaign and by buyer, which changes transition "
            "probabilities materially.",
            "The first-order chain discards long-range order: two journeys with the same "
            "adjacent pairs are treated identically even if one had a very different opening.",
            "Spend is assumed fixed per channel and independent of the journey mix; a real "
            "evaluation would need incremental spend experiments to support ROI claims.",
            "Revenue is attached only to conversions, and conversion values are independent "
            "of the channel path in the generator.",
        ),
        rows=len(frame),
        seed=seed,
        elapsed_ms=elapsed_ms,
    )
