"""Case 4: rolling-origin demand backtest.

A direct multi-horizon gradient-boosting model competes with a rolling seasonal-naive
baseline. Both only see data available at the forecast origin; the 28-day window is
never used to build its own features.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..format import integer, pct
from .base import CaseResult, Chart, Metric, Series, Table

DAYS = 730
START = "2025-01-01"
HORIZON = 28
FOLDS = 3
STORES = (
    ("cairo", "Cairo", 150.0, 0.10),
    ("alexandria", "Alexandria", 100.0, 0.04),
    ("giza", "Giza", 72.0, -0.02),
)
WEEKLY = (0.95, 0.92, 0.96, 1.00, 1.08, 1.18, 1.10)  # Monday .. Sunday
PROMO_RATE = 0.06
PROMO_LIFT = 1.55
FEATURES = (
    "store_code",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll_7",
    "roll_28",
    "dow",
    "doy_sin",
    "doy_cos",
    "month",
    "horizon",
    "promo",
)


def generate(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=DAYS, freq="D")
    rows: list[dict[str, object]] = []
    for store_code, (slug, _label, base, slope) in enumerate(STORES):
        promo_previous = False
        for index, date in enumerate(dates):
            promo = bool(rng.random() < PROMO_RATE)
            trend = 1.0 + slope * index / 365.0
            annual = 1.0 + 0.10 * np.sin(2.0 * np.pi * (date.day_of_year - 90) / 365.0)
            factor = base * trend * annual * WEEKLY[date.day_of_week]
            if promo:
                factor *= PROMO_LIFT
            if promo_previous:
                factor *= 0.93
            factor *= float(np.exp(rng.normal(0.0, 0.16)))
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "store": slug,
                    "store_code": store_code,
                    "units": max(1, round(factor)),
                    "promo": int(promo),
                }
            )
            promo_previous = promo
    return pd.DataFrame.from_records(rows)


def _wide(frame: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    if frame.duplicated(subset=["date", "store_code"]).any():
        raise ValueError("duplicate store-day rows in the dataset")
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    expected = len(dates) * len(STORES)
    if len(frame) != expected:
        raise ValueError(
            f"incomplete store-day grid: expected {expected} rows, found {len(frame)}"
        )
    lookup = {date.strftime("%Y-%m-%d"): index for index, date in enumerate(dates)}
    units = np.zeros((len(dates), len(STORES)))
    promos = np.zeros((len(dates), len(STORES)))
    for row in frame.itertuples(index=False):
        day = lookup[str(row.date)]
        store = int(row.store_code)
        units[day, store] = float(row.units)
        promos[day, store] = float(row.promo)
    return dates, units, promos


def feature_row(
    units: np.ndarray,
    promos: np.ndarray,
    dates: pd.DatetimeIndex,
    store_code: int,
    origin: int,
    horizon: int,
    promo: float | None = None,
) -> dict[str, float]:
    """Features known at the end of ``origin`` for a target ``horizon`` days later."""

    if origin < 28:
        raise ValueError("origin must leave 28 days of lag history")
    target_date = dates[origin] + pd.Timedelta(days=horizon)
    series = units[:, store_code]
    return {
        "store_code": float(store_code),
        "lag_1": float(series[origin - 1]),
        "lag_7": float(series[origin - 7]),
        "lag_14": float(series[origin - 14]),
        "lag_28": float(series[origin - 28]),
        "roll_7": float(series[origin - 7 : origin].mean()),
        "roll_28": float(series[origin - 28 : origin].mean()),
        "dow": float(target_date.day_of_week),
        "doy_sin": float(np.sin(2.0 * np.pi * target_date.day_of_year / 365.0)),
        "doy_cos": float(np.cos(2.0 * np.pi * target_date.day_of_year / 365.0)),
        "month": float(target_date.month),
        "horizon": float(horizon),
        "promo": float(promos[origin + horizon, store_code] if promo is None else promo),
    }


def design_matrix(
    units: np.ndarray,
    promos: np.ndarray,
    dates: pd.DatetimeIndex,
    store_code: int,
    origins: np.ndarray,
    horizon: int,
) -> pd.DataFrame:
    """Vectorised features for many origins at one horizon (the hot path)."""

    series = units[:, store_code]
    targets = origins + horizon
    target_dates = dates.take(origins) + pd.Timedelta(days=horizon)
    cumsum = np.concatenate(([0.0], np.cumsum(series)))
    doy = target_dates.day_of_year.to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "store_code": np.full(origins.size, float(store_code)),
            "lag_1": series[origins - 1],
            "lag_7": series[origins - 7],
            "lag_14": series[origins - 14],
            "lag_28": series[origins - 28],
            "roll_7": (cumsum[origins] - cumsum[origins - 7]) / 7.0,
            "roll_28": (cumsum[origins] - cumsum[origins - 28]) / 28.0,
            "dow": target_dates.day_of_week.to_numpy(dtype=float),
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.0),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.0),
            "month": target_dates.month.to_numpy(dtype=float),
            "horizon": np.full(origins.size, float(horizon)),
            "promo": promos[targets, store_code],
        }
    )


def build_supervised(
    units: np.ndarray, promos: np.ndarray, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    days = len(dates)
    for store_code in range(len(STORES)):
        for horizon in range(1, HORIZON + 1):
            origins = np.arange(28, days - horizon)
            design = design_matrix(units, promos, dates, store_code, origins, horizon)
            design["target_index"] = (origins + horizon).astype(float)
            design["y"] = units[origins + horizon, store_code]
            frames.append(design)
    return pd.concat(frames, ignore_index=True)


def seasonal_naive(units: np.ndarray, store_code: int, origin: int, horizon: int) -> float:
    """Last observed value for the target weekday, strictly before the origin."""

    offset = 7 + ((horizon - 1) % 7)
    return float(units[origin - offset, store_code])


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = float(np.abs(actual).sum())
    if denominator <= 0:
        raise ValueError("WAPE is undefined for an all-zero target")
    return float(np.abs(actual - predicted).sum() / denominator)


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    if (actual == 0).any():
        raise ValueError("MAPE is undefined when the target contains zeros")
    return float(np.abs((actual - predicted) / actual).mean())


def _model(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
    )


def _window_rows(
    units: np.ndarray, promos: np.ndarray, dates: pd.DatetimeIndex, origin: int
) -> pd.DataFrame:
    frames = [
        design_matrix(
            units, promos, dates, store_code, np.array([origin]), horizon
        )
        for store_code in range(len(STORES))
        for horizon in range(1, HORIZON + 1)
    ]
    return pd.concat(frames, ignore_index=True)


def _window_actuals(units: np.ndarray, origin: int) -> np.ndarray:
    return np.array(
        [
            float(units[origin + horizon, store_code])
            for store_code in range(len(STORES))
            for horizon in range(1, HORIZON + 1)
        ]
    )


def _window_baseline(units: np.ndarray, origin: int) -> np.ndarray:
    return np.array(
        [
            seasonal_naive(units, store_code, origin, horizon)
            for store_code in range(len(STORES))
            for horizon in range(1, HORIZON + 1)
        ]
    )


def run(seed: int) -> CaseResult:
    started = time.perf_counter()
    frame = generate(seed)
    dates, units, promos = _wide(frame)
    supervised = build_supervised(units, promos, dates)
    days = len(dates)
    fold_origins = [days - HORIZON * (FOLDS - fold) - 1 for fold in range(FOLDS)]

    actual_pool: list[float] = []
    forecast_pool: list[float] = []
    baseline_pool: list[float] = []
    store_actual: list[list[float]] = [[] for _ in STORES]
    store_forecast: list[list[float]] = [[] for _ in STORES]
    fold_rows: list[tuple[str, ...]] = []
    last_actual: np.ndarray | None = None
    last_forecast: np.ndarray | None = None

    for origin in fold_origins:
        train = supervised[supervised["target_index"] < origin]
        if train.empty:
            raise RuntimeError("no training rows before the first backtest fold")
        model = _model(seed)
        model.fit(train[list(FEATURES)], train["y"])
        window = _window_rows(units, promos, dates, origin)
        forecast = model.predict(window[list(FEATURES)])
        actuals = _window_actuals(units, origin)
        baseline = _window_baseline(units, origin)
        actual_pool.extend(actuals.tolist())
        forecast_pool.extend(float(value) for value in forecast)
        baseline_pool.extend(baseline.tolist())
        for store_code in range(len(STORES)):
            start = store_code * HORIZON
            stop = start + HORIZON
            store_actual[store_code].extend(actuals[start:stop].tolist())
            store_forecast[store_code].extend(float(v) for v in forecast[start:stop])
        fold_rows.append(
            (
                f"Day {origin + 1}-{origin + HORIZON}",
                f"{wape(actuals, np.asarray(forecast)):.3f}",
                f"{wape(actuals, baseline):.3f}",
                f"{(wape(actuals, baseline) - wape(actuals, np.asarray(forecast))) * 100:+.1f} pts",
            )
        )
        if origin == fold_origins[-1]:
            last_actual = actuals
            last_forecast = np.asarray(forecast, dtype=float)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    actual_all = np.array(actual_pool)
    predicted_all = np.array(forecast_pool)
    baseline_all = np.array(baseline_pool)
    model_wape = wape(actual_all, predicted_all)
    baseline_wape = wape(actual_all, baseline_all)
    improvement = (baseline_wape - model_wape) / baseline_wape

    baseline_store: list[list[float]] = [[] for _ in STORES]
    for origin in fold_origins:
        baseline = _window_baseline(units, origin)
        for store_code in range(len(STORES)):
            start = store_code * HORIZON
            baseline_store[store_code].extend(baseline[start : start + HORIZON].tolist())
    per_store_rows = tuple(
        (
            label,
            integer(len(store_actual[code])),
            f"{wape(np.array(store_actual[code]), np.array(store_forecast[code])):.3f}",
            f"{wape(np.array(store_actual[code]), np.array(baseline_store[code])):.3f}",
        )
        for code, (_, label, _, _) in enumerate(STORES)
    )

    model = _model(seed)
    model.fit(supervised[list(FEATURES)], supervised["y"])
    last_day = days - 1
    final_rows = [
        feature_row(units, promos, dates, store_code, last_day, horizon, promo=0.0)
        for store_code in range(len(STORES))
        for horizon in range(1, HORIZON + 1)
    ]
    final_forecast = np.asarray(
        model.predict(pd.DataFrame.from_records(final_rows)[list(FEATURES)]), dtype=float
    )
    forward_total = float(final_forecast.sum())
    store_forecast_rows_list: list[tuple[str, str, str, str]] = []
    for code, (_, label, _, _) in enumerate(STORES):
        forecasted = float(final_forecast[code * HORIZON : (code + 1) * HORIZON].sum())
        actual = float(units[-HORIZON:, code].sum())
        change = f"{(forecasted / max(1.0, actual) - 1) * 100:+.1f}%"
        store_forecast_rows_list.append((label, integer(forecasted), integer(actual), change))
    store_forecast_rows = tuple(store_forecast_rows_list)

    def daily_totals(values: np.ndarray | None) -> np.ndarray:
        if values is None or len(values) != len(STORES) * HORIZON:
            return np.zeros(HORIZON)
        return np.array(
            [
                sum(float(values[code * HORIZON + horizon]) for code in range(len(STORES)))
                for horizon in range(HORIZON)
            ]
        )

    chart_actual = daily_totals(last_actual)
    chart_forecast = daily_totals(last_forecast)
    chart = Chart(
        title="Last backtest fold: daily units, actual versus forecast",
        caption="Forecasts are direct 28-day predictions made from one origin; the model "
        "never sees the actual values inside the window when producing them.",
        categories=tuple(f"D+{h}" for h in range(1, HORIZON + 1)),
        series=(
            Series("Forecast", tuple(round(float(v), 1) for v in chart_forecast)),
            Series("Actual", tuple(round(float(v), 1) for v in chart_actual)),
        ),
        unit="units",
        kind="lines",
    )

    metrics = (
        Metric("Days x stores", integer(days * len(STORES)), f"{days} days, {len(STORES)} stores"),
        Metric("Model WAPE", f"{model_wape:.3f}", f"MAPE {mape(actual_all, predicted_all):.3f}"),
        Metric("Baseline WAPE", f"{baseline_wape:.3f}", "rolling seasonal naive"),
        Metric("Improvement", pct(improvement), "relative WAPE reduction"),
        Metric("Backtest folds", str(len(fold_origins)), f"{HORIZON}-day horizons"),
        Metric("Next 28-day total", integer(forward_total), "promos assumed absent"),
    )

    headline = (
        f"The gradient-boosting model cuts WAPE from {baseline_wape:.3f} to {model_wape:.3f} "
        f"({pct(improvement)} lower) across {len(fold_origins)} rolling origins, and forecasts "
        f"{integer(forward_total)} units for the next 28 days across three stores."
    )

    return CaseResult(
        slug="demand",
        title="Can a forecast beat the same weekday last week?",
        question="Two years of daily store sales with seasonality and promotions: does a "
        "learned model beat a seasonal-naive baseline out of sample, and by how much?",
        headline=headline,
        metrics=metrics,
        tables=(
            Table(
                title="Per-fold backtest",
                columns=("Forecast window", "Model WAPE", "Baseline WAPE", "Gap"),
                rows=tuple(fold_rows),
                note="Each fold trains only on targets strictly before its origin, then "
                "forecasts 28 days ahead.",
            ),
            Table(
                title="Per-store WAPE",
                columns=("Store", "Predictions", "Model WAPE", "Baseline WAPE"),
                rows=per_store_rows,
                note="Pooled across all folds. The seasonal-naive baseline reuses the last "
                "observed same weekday before the origin.",
            ),
            Table(
                title="Forward 28-day forecast",
                columns=("Store", "Forecast units", "Last 28 days", "Change"),
                rows=store_forecast_rows,
                note="Future promotions are unknown, so every future day is assumed to be a "
                "non-promo day.",
            ),
        ),
        chart=chart,
        method_notes=(
            "The supervised frame is direct multi-horizon: one row per store, origin, and "
            "forecast horizon. Features only use data at or before the origin, plus the "
            "target day's weekday, month, day-of-year and promo flag, all of which are known "
            "in advance in this synthetic setting.",
            "Candidates include four lags (1, 7, 14, 28 days), two rolling means, calendar "
            "encodings, store identity, and the horizon itself. Including horizon lets one "
            "model learn that distant days are harder rather than pretending all horizons "
            "have the same error profile.",
            "The baseline is a rolling seasonal naive: for horizon h it uses the last "
            "observed value for that weekday before the origin. Using actual values inside "
            "the forecast window would be leakage, so it deliberately does not.",
            "Folds use origins near the end of the series with 28-day windows; training "
            "rows must have target dates strictly before the fold origin. Metrics pool all "
            "folds and stores before dividing summed absolute error by summed actual units "
            "(WAPE), which is less brittle than MAPE when small counts appear.",
        ),
        assumptions=(
            "Promotions lift demand by a fixed multiplicative factor with a one-day "
            "post-promotion dip; real promotion response is rarely that clean.",
            "The future promo calendar is assumed empty. A production model would take the "
            "known promotional calendar as an input.",
            "Three stores are modelled with one pooled model and a store identifier; a "
            "larger estate would likely justify per-store or hierarchical models.",
            "The generator's noise is multiplicative and homoscedastic in logs, which is "
            "friendlier to gradient boosting than real intermittent demand.",
        ),
        rows=len(frame),
        seed=seed,
        elapsed_ms=elapsed_ms,
    )
