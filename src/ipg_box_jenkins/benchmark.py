"""Monthly-origin expanding-window forecast test with two simple baselines."""

from __future__ import annotations

import logging
import warnings
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ipg_box_jenkins.config import (
    LAST_OBSERVATION,
    MONTHS_PER_YEAR,
    SEASONAL_NAIVE,
    SERIES_IDS,
    BenchmarkConfig,
)

MONTH_START = "MS"  # pandas frequency alias of FRED monthly dates

ForecastModels = Callable[[pd.Series, int], dict[str, pd.Series]]
"""Takes a history and a number of months; returns one forecast per model name."""

# API notices between libraries; they say nothing about a fit.
LIBRARY_NOTICES = (DeprecationWarning, FutureWarning)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BenchmarkResult:
    """Scores of one benchmark run.

    Attributes:
        metrics: One row per series, model, origin and horizon (``abs_error`` in index points).
        summary: Mean absolute error per series, model and horizon.
        warning_counts: Number of model warnings by warning category name.
    """

    metrics: pd.DataFrame
    summary: pd.DataFrame
    warning_counts: dict[str, int]


def build_forecast_index(history: pd.Series, steps: int) -> pd.DatetimeIndex:
    """Return the month starts that follow a history.

    Args:
        history: Monthly series.
        steps: Number of months to forecast.

    Returns:
        ``steps`` consecutive month starts.
    """
    first = history.index[-1] + pd.offsets.MonthBegin(1)
    return pd.date_range(first, periods=steps, freq=MONTH_START)


def forecast_seasonal_naive(history: pd.Series, steps: int) -> pd.Series:
    """Repeat the last twelve observed months.

    Args:
        history: Monthly series.
        steps: Number of months to forecast.

    Returns:
        Forecast indexed by month start.
    """
    values = np.resize(history.iloc[-MONTHS_PER_YEAR:].to_numpy(), steps)
    return pd.Series(values, index=build_forecast_index(history, steps))


def forecast_last_observation(history: pd.Series, steps: int) -> pd.Series:
    """Hold the last observed level.

    Args:
        history: Monthly series.
        steps: Number of months to forecast.

    Returns:
        Forecast indexed by month start.
    """
    index = build_forecast_index(history, steps)
    return pd.Series(float(history.iloc[-1]), index=index)


def forecast_baselines(history: pd.Series, steps: int) -> dict[str, pd.Series]:
    """Run both baselines.

    Args:
        history: Monthly series.
        steps: Number of months to forecast.

    Returns:
        Forecast per baseline name.
    """
    return {
        SEASONAL_NAIVE: forecast_seasonal_naive(history, steps),
        LAST_OBSERVATION: forecast_last_observation(history, steps),
    }


def build_origins(config: BenchmarkConfig) -> pd.DatetimeIndex:
    """Return the monthly forecast origins.

    Args:
        config: Benchmark settings.

    Returns:
        One month start per origin.
    """
    return pd.date_range(config.first_origin, config.last_origin, freq=MONTH_START)


def split_at_origin(
    series: pd.Series, origin: pd.Timestamp, steps: int
) -> tuple[pd.Series, pd.Series]:
    """Split a series into the history through an origin and the months that follow.

    Args:
        series: Monthly series.
        origin: Last month of the history.
        steps: Number of months to keep after the origin.

    Returns:
        History and future.
    """
    history = series.loc[:origin].dropna()
    future = series.loc[origin + pd.offsets.MonthBegin(1) :].iloc[:steps]
    return history, future


def score_forecasts(
    forecasts: Mapping[str, pd.Series], future: pd.Series, horizons_months: tuple[int, ...]
) -> list[dict[str, object]]:
    """Return the absolute error of every forecast at every horizon.

    Args:
        forecasts: Forecast per model name.
        future: Observed months after the origin.
        horizons_months: Horizons to score (months ahead).

    Returns:
        One record per model and horizon.
    """
    records: list[dict[str, object]] = []
    for model, forecast in forecasts.items():
        errors = (forecast.reindex(future.index) - future).abs()
        for horizon in horizons_months:
            records.append(
                {
                    "model": model,
                    "horizon": horizon,
                    "abs_error": float(errors.iloc[horizon - 1]),
                    "target_month": int(future.index[horizon - 1].month),
                }
            )
    return records


def run_benchmark(
    series_by_short: Mapping[str, pd.Series],
    get_forecaster: Callable[[str], ForecastModels],
    config: BenchmarkConfig,
) -> BenchmarkResult:
    """Score every model and both baselines at every monthly origin.

    Each origin refits the models on the observations through that month only.

    Args:
        series_by_short: Series per short label (``SA``, ``NSA``).
        get_forecaster: Returns the model forecaster for a short label.
        config: Benchmark settings.

    Returns:
        Per-origin errors, their means, and the model warning counts.
    """
    steps = max(config.horizons_months)
    origins = build_origins(config)
    rows: list[dict[str, object]] = []
    warning_counts: Counter[str] = Counter()
    for short, series in series_by_short.items():
        forecast_models = get_forecaster(short)
        for number, origin in enumerate(origins):
            history, future = split_at_origin(series, origin, steps)
            if len(history) < config.min_history_months or len(future) < steps:
                continue
            if number % config.progress_every_origins == 0:
                logger.info(
                    "  %s origin %s (%d/%d)", short, f"{origin:%Y-%m}", number + 1, len(origins)
                )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for notice in LIBRARY_NOTICES:
                    warnings.simplefilter("ignore", notice)
                forecasts = forecast_models(history, steps) | forecast_baselines(history, steps)
            warning_counts.update(warning.category.__name__ for warning in caught)
            labels = {"series": SERIES_IDS[short], "series_short": short, "origin": origin}
            records = score_forecasts(forecasts, future, config.horizons_months)
            rows.extend(labels | record for record in records)
    metrics = pd.DataFrame(rows)
    return BenchmarkResult(metrics, summarize_mae(metrics), dict(sorted(warning_counts.items())))


def summarize_mae(metrics: pd.DataFrame) -> pd.DataFrame:
    """Average the absolute errors over the origins.

    Args:
        metrics: Per-origin errors from ``run_benchmark``.

    Returns:
        ``MAE`` (index points) and ``n_origins`` per series, model and horizon.
    """
    keys = ["series", "series_short", "model", "horizon"]
    return metrics.groupby(keys, as_index=False).agg(
        MAE=("abs_error", "mean"), n_origins=("origin", "nunique")
    )


def get_mae(summary: pd.DataFrame, short: str, model: str, horizon: int) -> float:
    """Look up one mean absolute error.

    Args:
        summary: Output of ``summarize_mae``.
        short: Series label (``SA`` or ``NSA``).
        model: Model name.
        horizon: Horizon (months ahead).

    Returns:
        Mean absolute error (index points).
    """
    chosen = summary[
        (summary["series_short"] == short)
        & (summary["model"] == model)
        & (summary["horizon"] == horizon)
    ]
    return float(chosen["MAE"].iloc[0])


def count_target_months(metrics: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Count the origins whose target falls in each calendar month.

    Args:
        metrics: Per-origin errors from ``run_benchmark``.
        horizon: Horizon (months ahead).

    Returns:
        One row per series label, one column per calendar month.
    """
    at_horizon = metrics[metrics["horizon"] == horizon]
    grouped = at_horizon.groupby(["series_short", "target_month"])["origin"].nunique()
    return grouped.unstack(fill_value=0)
