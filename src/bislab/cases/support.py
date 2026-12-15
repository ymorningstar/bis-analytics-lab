"""Case 2: support-desk staffing with Erlang C cross-checked by simulation.

The queue is simulated as a real discrete-event system (non-stationary arrivals,
lognormal handling times, FIFO, identical agents). Erlang C is used for the staffing
decision and validated against a stationary M/M/c simulation so the formula is not
taken on faith.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..format import decimal, integer, pct
from .base import CaseResult, Chart, Metric, Series, Table

DAYS = 30
STAFF = 5
SLA_MINUTES = 20.0
TARGET_MEAN_WAIT_MINUTES = 5.0
HOURS = tuple(range(8, 20))
PROFILE_RAW = (0.55, 0.85, 1.15, 1.35, 1.10, 0.80, 0.95, 1.25, 1.40, 1.15, 0.85, 0.55)
PROFILE = tuple(value / (sum(PROFILE_RAW) / len(PROFILE_RAW)) for value in PROFILE_RAW)
DAILY_VOLUME = 190
PRIORITIES = ("urgent", "high", "normal")
PRIORITY_MIX = (0.12, 0.23, 0.65)
# (median minutes, log-sigma)
PRIORITY_SERVICE = {
    "urgent": (7.0, 0.50),
    "high": (10.0, 0.55),
    "normal": (14.0, 0.55),
}


@dataclass(frozen=True)
class QueueResult:
    waits: np.ndarray
    mean_wait: float
    median_wait: float
    p90_wait: float
    sla_share: float


def erlang_c(agents: int, load: float) -> float:
    """Erlang C probability of waiting for ``agents`` servers offered ``load`` erlangs."""

    if agents < 1:
        raise ValueError("agents must be at least 1")
    if load < 0:
        raise ValueError("offered load cannot be negative")
    if load == 0:
        return 0.0
    if load >= agents:
        return 1.0
    erlang_b = 1.0
    for k in range(1, agents + 1):
        erlang_b = load * erlang_b / (k + load * erlang_b)
    return agents * erlang_b / (agents - load * (1.0 - erlang_b))


def erlang_c_wait_minutes(
    agents: int, arrivals_per_hour: float, mean_service_minutes: float
) -> float:
    """Mean queue wait in minutes for M/M/c (Erlang C divided by unused service rate)."""

    if arrivals_per_hour <= 0:
        return 0.0
    mean_service_hours = mean_service_minutes / 60.0
    load = arrivals_per_hour * mean_service_hours
    probability = erlang_c(agents, load)
    spare_capacity = agents / mean_service_hours - arrivals_per_hour
    if spare_capacity <= 0:
        return float("inf")
    return probability / spare_capacity * 60.0


def simulate_queue(
    arrivals: np.ndarray, service_minutes: np.ndarray, agents: int
) -> QueueResult:
    """FIFO multi-server queue via an agent-availability heap."""

    if agents < 1:
        raise ValueError("agents must be at least 1")
    if len(arrivals) != len(service_minutes):
        raise ValueError("arrivals and service times must align")
    order = np.argsort(arrivals, kind="stable")
    free_at = [0.0] * agents
    waits = np.zeros(len(arrivals))
    for position in order:
        arrival = float(arrivals[position])
        start = max(arrival, heapq.heappop(free_at))
        heapq.heappush(free_at, start + float(service_minutes[position]) / 60.0)
        waits[position] = start - arrival
    wait_minutes = waits * 60.0
    return QueueResult(
        waits=waits,
        mean_wait=float(wait_minutes.mean()),
        median_wait=float(np.median(wait_minutes)),
        p90_wait=float(np.percentile(wait_minutes, 90)),
        sla_share=float((wait_minutes <= SLA_MINUTES).mean()),
    )


def minimum_agents(
    arrivals_per_hour: float, mean_service_minutes: float, target_wait_minutes: float
) -> int:
    for agents in range(1, 40):
        wait = erlang_c_wait_minutes(agents, arrivals_per_hour, mean_service_minutes)
        if wait <= target_wait_minutes:
            return agents
    raise RuntimeError("no staffing level under 40 agents met the target")


def generate(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    ticket_id = 0
    for day in range(DAYS):
        volume = int(max(40, rng.poisson(DAILY_VOLUME)))
        per_hour = rng.multinomial(volume, np.array(PROFILE) / sum(PROFILE))
        for hour, count in zip(HOURS, per_hour, strict=True):
            for _ in range(int(count)):
                priorities = np.array(PRIORITIES)
                priority = str(rng.choice(priorities, p=np.array(PRIORITY_MIX)))
                median, sigma = PRIORITY_SERVICE[priority]
                median_hours = median / 60.0
                mu = np.log(median_hours) - sigma**2 / 2.0
                service_minutes = float(np.clip(np.exp(rng.normal(mu, sigma)) * 60.0, 1.0, 120.0))
                minute = int(rng.integers(0, 60))
                second = int(rng.integers(0, 60))
                rows.append(
                    {
                        "ticket_id": f"T{ticket_id:05d}",
                        "day": day + 1,
                        "opened_at": f"2026-03-{day + 1:02d} {hour:02d}:{minute:02d}:{second:02d}",
                        "priority": priority,
                        "handle_minutes": round(service_minutes, 2),
                    }
                )
                ticket_id += 1
    return pd.DataFrame.from_records(rows)


def _stationary_check(
    agents: int,
    arrivals_per_hour: float,
    exponential_mean_minutes: float,
    lognormal_mean_minutes: float,
    seed: int,
) -> tuple[float, float]:
    """M/M/c and M/G/c simulations at the peak-hour rate, used as an Erlang C check."""

    rng = np.random.default_rng(seed)
    hours = 3000
    inter_arrivals = rng.exponential(
        1.0 / arrivals_per_hour, size=hours * int(arrivals_per_hour * 1.2)
    )
    arrivals = np.cumsum(inter_arrivals)
    arrivals = arrivals[arrivals <= hours][1:]
    exponential_service = rng.exponential(exponential_mean_minutes, size=len(arrivals))
    mmc = simulate_queue(arrivals, exponential_service, agents)
    sigma = 0.50
    mu = np.log(lognormal_mean_minutes / 60.0) - sigma**2 / 2.0
    lognormal_service = np.clip(
        np.exp(rng.normal(mu, sigma, size=len(arrivals))) * 60.0, 1.0, 150.0
    )
    mgc = simulate_queue(arrivals, lognormal_service, agents)
    return mmc.mean_wait, mgc.mean_wait


def run(seed: int) -> CaseResult:
    started = time.perf_counter()
    frame = generate(seed)
    hours = frame["opened_at"].str.slice(11, 13).astype(int)
    day = frame["day"].astype(int)
    opened = (day - 1) * 24.0 + hours + frame["opened_at"].str.slice(14, 16).astype(float) / 60.0
    arrivals = opened.to_numpy(dtype=float)
    service_minutes = frame["handle_minutes"].to_numpy(dtype=float)
    queue = simulate_queue(arrivals, service_minutes, STAFF)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    mean_service = float(service_minutes.mean())
    peak_hour = HOURS[int(np.argmax(PROFILE))]
    peak_rate = float(len(frame) / DAYS * max(PROFILE) / len(HOURS))
    required_peak = minimum_agents(peak_rate, mean_service, TARGET_MEAN_WAIT_MINUTES)
    peak_wait_formula = erlang_c_wait_minutes(STAFF, peak_rate, mean_service)

    check_seed = seed + 101
    mmc_wait, mgc_wait = _stationary_check(
        STAFF, peak_rate, mean_service, mean_service, check_seed
    )

    frame_by_hour = frame.assign(wait_minutes=np.round(queue.waits * 60.0, 2))
    by_hour = (
        frame_by_hour.groupby(hours.rename("hour"))
        .agg(
            tickets=("ticket_id", "count"),
            mean_wait=("wait_minutes", "mean"),
            p90_wait=("wait_minutes", lambda values: float(np.percentile(values, 90))),
            within_sla=("wait_minutes", lambda values: float((values <= SLA_MINUTES).mean())),
        )
        .reset_index()
    )
    service_by_priority = (
        frame.groupby("priority")["handle_minutes"].agg(["count", "mean"]).reset_index()
    )

    peak_row = by_hour[by_hour["hour"] == peak_hour]
    transient_peak = float(peak_row["mean_wait"].iloc[0]) if not peak_row.empty else 0.0
    hourly_rows = tuple(
        (
            f"{int(row.hour):02d}:00",
            integer(row.tickets),
            f"{row.mean_wait:.1f} min",
            f"{row.p90_wait:.1f} min",
            pct(row.within_sla),
        )
        for row in by_hour.itertuples(index=False)
    )
    priority_rows = tuple(
        (
            str(row.priority).title(),
            integer(row.count),
            f"{float(row.mean):.1f} min",
            pct(float(row.count) / len(frame)),
        )
        for row in service_by_priority.itertuples(index=False)
    )

    metrics = (
        Metric(
            "Tickets / 30 days",
            integer(len(frame)),
            f"{decimal(len(frame) / DAYS, 1)} per day",
        ),
        Metric("Staff per shift", str(STAFF), f"08:00-20:00, {len(HOURS)} hours"),
        Metric("Within 20 minutes", pct(queue.sla_share), "simulated FIFO queue"),
        Metric("Median wait", f"{queue.median_wait:.1f} min", f"mean {queue.mean_wait:.1f} min"),
        Metric("P90 wait", f"{queue.p90_wait:.1f} min", "one in ten waits longer"),
        Metric(
            "Peak-hour staffing",
            f"{required_peak} agents",
            f"for a {decimal(TARGET_MEAN_WAIT_MINUTES, 0)}-minute mean wait",
        ),
    )

    chart = Chart(
        title="Average wait by hour of day",
        caption="Arrivals follow the designed profile, so the build-up before lunch and in "
        "the late afternoon is visible in both the mean and the 90th percentile.",
        categories=tuple(f"{int(row.hour):02d}:00" for row in by_hour.itertuples(index=False)),
        series=(
            Series("Mean wait (min)", tuple(round(float(v), 2) for v in by_hour["mean_wait"])),
            Series("P90 wait (min)", tuple(round(float(v), 2) for v in by_hour["p90_wait"])),
        ),
        unit="min",
    )

    headline = (
        f"{pct(queue.sla_share)} of tickets get a first response within "
        f"{SLA_MINUTES:.0f} minutes with {STAFF} agents; the peak hour needs "
        f"{required_peak} agents to hold a {TARGET_MEAN_WAIT_MINUTES:.0f}-minute mean wait. "
        f"Erlang C's steady-state peak wait is {peak_wait_formula:.1f} minutes versus "
        f"{transient_peak:.1f} minutes actually observed at {peak_hour:02d}:00 - the daily "
        "peak is too short-lived to reach equilibrium."
    )

    agent_hours_now = STAFF * len(HOURS) * DAYS
    agent_hours_needed = required_peak * len(HOURS) * DAYS
    annual_delta = (agent_hours_needed - agent_hours_now) / DAYS * 365
    annual_metric = Metric(
        "Annualised agent-hours", f"{annual_delta:+,.0f} h", "peak-hour staffing gap"
    )

    return CaseResult(
        slug="support",
        title="How many agents does the queue actually need?",
        question="A twelve-hour support desk receives tickets on a strong daily rhythm. What "
        "is the real wait distribution, and how far is the current shift from the staffing "
        "the peak hour requires?",
        headline=headline,
        metrics=(*metrics, annual_metric),
        tables=(
            Table(
                title="Wait by hour",
                columns=("Hour", "Tickets", "Mean wait", "P90 wait", "Within SLA"),
                rows=hourly_rows,
                note=f"SLA is a first response within {SLA_MINUTES:.0f} minutes. Waits are "
                "measured on every ticket, including those still open after 20:00.",
            ),
            Table(
                title="Handling time by priority",
                columns=("Priority", "Tickets", "Mean handling", "Share"),
                rows=priority_rows,
                note="Handling times are lognormal with a priority-specific median; the queue "
                "itself is FIFO, so priority does not jump the line.",
            ),
            Table(
                title="Steady state versus a real peak",
                columns=("Method", "Agents", "Mean wait"),
                rows=(
                    ("Erlang C formula at peak load", str(STAFF), f"{peak_wait_formula:.1f} min"),
                    ("Stationary simulation, exponential", str(STAFF), f"{mmc_wait:.1f} min"),
                    ("Stationary simulation, lognormal", str(STAFF), f"{mgc_wait:.1f} min"),
                    (
                        f"30-day simulation at {peak_hour:02d}:00",
                        str(STAFF),
                        f"{transient_peak:.1f} min",
                    ),
                ),
                note="The two stationary exponential rows should agree; lognormal service is "
                "expected to differ. The 30-day row is lower because one busy hour is a "
                "transient, not an equilibrium, so Erlang C is conservative for a short peak.",
            ),
        ),
        chart=chart,
        method_notes=(
            "Offered load is arrivals per hour multiplied by mean handling time in hours, "
            "expressed in erlangs. Erlang C turns that load and an agent count into the "
            "probability an arriving ticket has to wait; dividing by spare capacity "
            "(agents x service rate - arrival rate) gives the mean wait.",
            "The production simulation releases consecutive tickets in arrival order and "
            "starts each one with the first free agent. Waiting time is start minus arrival; "
            "handling samples are drawn per ticket from priority-specific lognormal "
            "distributions.",
            "The staffing search tries agent counts upward from one and returns the first "
            "whose Erlang C mean wait meets the target at the busiest hour. The annualised "
            "figure multiplies the agent gap by the 12-hour shift and 365 days.",
            f"Validation: a stationary M/M/c simulation of {STAFF} agents at the peak rate "
            f"produces a mean wait of {mmc_wait:.1f} minutes against the formula's "
            f"{peak_wait_formula:.1f}. The thirty-day simulation shows only "
            f"{transient_peak:.1f} minutes in the same clock hour because the desk never "
            "holds peak load long enough to reach steady state; Erlang C therefore leans "
            "conservative for a short daily peak, which is the right bias for an SLA decision.",
        ),
        assumptions=(
            "Agents are identical and pool the queue; specialists or skill-based routing "
            "would require a different model.",
            "Tickets are served FIFO regardless of priority. A real desk would use priority "
            "queues, which changes waits for urgent tickets but not the aggregate load "
            "arithmetic.",
            "Arrivals are Poisson within each hour and handling times independent of the "
            "agent and the queue length. Abandonment, breaks, and shift handovers are ignored.",
            "The annualised agent-hour gap extrapolates the peak-hour requirement across "
            "365 days; a real roster would schedule more agents only around the peaks.",
        ),
        rows=len(frame),
        seed=seed,
        elapsed_ms=elapsed_ms,
    )
