"""Run the article: diagnostic, identification, forecast test, figures and metric files."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf

from ipg_box_jenkins import identification, models, plotting, reporting
from ipg_box_jenkins.benchmark import BenchmarkResult, ForecastModels, get_mae, run_benchmark
from ipg_box_jenkins.config import (
    LAST_OBSERVATION,
    SEASONAL_NAIVE,
    SERIES_IDS,
    SERIES_TITLES,
    SNAPSHOT_DATE,
    RunConfig,
)

FILE_PREFIX = "classical"
ARIMA = "ARIMA_111"
SARIMAX = "SARIMAX_111x111"
IDENTIFIED = "BJ_identified"
NONSEASONAL = "BJ_nonseasonal"
MODEL_LABELS = {  # model name -> article column, in article order
    ARIMA: "ARIMA",
    SARIMAX: "SARIMAX",
    IDENTIFIED: "BJ identified",
    NONSEASONAL: "BJ nonseasonal",
    SEASONAL_NAIVE: "Seasonal naïve",
    LAST_OBSERVATION: "Last obs.",
}
# ARIMA and BJ nonseasonal share the order (1,1,1); the line charts draw one of them.
LINE_LABELS = {name: label for name, label in MODEL_LABELS.items() if name != NONSEASONAL}
METRICS_SUBDIR = "shared_benchmark"  # metric files and figures
ACF_LIMITS = (-1.05, 1.1)  # autocorrelation range with room for the markers
LAG_BAR_FIGSIZE = (6, 4)  # inches

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrozenSpecs:
    """Specifications chosen before the first forecast origin.

    Attributes:
        identified: Best AIC when seasonal terms are allowed.
        nonseasonal: Best AIC without seasonal terms.
    """

    identified: identification.SearchResult
    nonseasonal: identification.SearchResult


def freeze_specs(series: pd.Series, config: RunConfig) -> FrozenSpecs:
    """Run both AIC searches on the identification sample.

    Args:
        series: Monthly series.
        config: Run settings.

    Returns:
        Frozen specifications.
    """
    sample = series.loc[: config.identification.sample_end]
    return FrozenSpecs(
        identified=identification.search_aic(sample, config.identification, seasonal=True),
        nonseasonal=identification.search_aic(sample, config.identification, seasonal=False),
    )


def log_identification(lag12: Mapping[str, float], specs: Mapping[str, FrozenSpecs]) -> None:
    """Log the lag-12 autocorrelations and the AIC picks.

    Args:
        lag12: Lag-12 autocorrelation of first differences per short label.
        specs: Frozen specifications per short label.
    """
    logger.info("== Lag-12 autocorrelation of first differences ==")
    for short, value in lag12.items():
        logger.info("%s: %.2f", SERIES_TITLES[short], value)
    logger.info("== AIC grid through the identification sample ==")
    for short, frozen in specs.items():
        seasonal, plain = frozen.identified, frozen.nonseasonal
        logger.info(
            "%s: %s AIC %.0f | nonseasonal %s AIC %.0f | difference %.1f",
            short,
            seasonal.best,
            seasonal.best_aic,
            plain.best,
            plain.best_aic,
            plain.best_aic - seasonal.best_aic,
        )


def plot_lag12_bars(lag12: Mapping[str, float], path: Path, show: bool) -> Path:
    """Plot the lag-12 autocorrelation of both series.

    Args:
        lag12: Lag-12 autocorrelation of first differences per short label.
        path: Output PNG path.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    fig, ax = plt.subplots(figsize=LAG_BAR_FIGSIZE)
    ax.bar(list(lag12), list(lag12.values()), color=plotting.BAR_COLORS[: len(lag12)])
    plotting.draw_zero_line(ax)
    ax.set_ylabel("ACF at lag 12")
    ax.set_title("Annual-lag autocorrelation of first differences")
    return plotting.save_figure(fig, path, show)


def plot_difference_acf(
    series_by_short: Mapping[str, pd.Series], lags_months: int, path: Path, show: bool
) -> Path:
    """Plot the autocorrelation function of the first differences of both series.

    Args:
        series_by_short: Series per short label.
        lags_months: Largest lag drawn (months).
        path: Output PNG path.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    fig, axes = plt.subplots(1, len(series_by_short), figsize=plotting.PANEL_FIGSIZE)
    for ax, (short, series) in zip(axes, series_by_short.items(), strict=True):
        plot_acf(
            series.diff().dropna(),
            ax=ax,
            lags=lags_months,
            color="black",
            vlines_kwargs={"colors": "black"},
            title=f"ACF of first differences, {SERIES_IDS[short]} ({short})",
        )
        ax.set_xlabel("Lag (months)")
        ax.set_ylim(*ACF_LIMITS)
        for band in ax.collections[1:]:  # collection 0 holds the stems, the rest the bands
            band.set_color(plotting.ZERO_LINE_COLOR)
    return plotting.save_figure(fig, path, show)


def build_forecaster(specs: FrozenSpecs, config: RunConfig) -> ForecastModels:
    """Return the function that runs the four models on a history.

    Args:
        specs: Frozen specifications of the series.
        config: Run settings.

    Returns:
        Forecaster for ``run_benchmark``.
    """
    frozen = {
        SARIMAX: models.build_fixed_sarimax(config.model),
        IDENTIFIED: specs.identified.best,
        NONSEASONAL: specs.nonseasonal.best,
    }

    def forecast_models(history: pd.Series, steps: int) -> dict[str, pd.Series]:
        forecasts = {ARIMA: models.forecast_arima(history, steps, config.model)}
        for name, spec in frozen.items():
            forecasts[name] = models.forecast_specification(history, steps, spec)
        return forecasts

    return forecast_models


def measure_gain(
    result: BenchmarkResult, short: str, better: str, base: str, horizon: int
) -> float:
    """Return how much lower one model's error is than another's.

    Args:
        result: Benchmark scores.
        short: Series label.
        better: Model whose error is subtracted.
        base: Reference model.
        horizon: Horizon (months ahead).

    Returns:
        MAE difference (index points); positive when ``better`` wins.
    """
    return get_mae(result.summary, short, base, horizon) - get_mae(
        result.summary, short, better, horizon
    )


def log_gains(result: BenchmarkResult, horizon: int) -> None:
    """Log the value of seasonal terms at one horizon.

    Args:
        result: Benchmark scores.
        horizon: Horizon (months ahead).
    """
    logger.info("== MAE gain from seasonal terms at %d months (index points) ==", horizon)
    for short in SERIES_IDS:
        logger.info(
            "%s: SARIMAX vs ARIMA %.2f | BJ identified vs BJ nonseasonal %.2f",
            short,
            measure_gain(result, short, SARIMAX, ARIMA, horizon),
            measure_gain(result, short, IDENTIFIED, NONSEASONAL, horizon),
        )


def build_highlights(
    lag12: Mapping[str, float],
    specs: Mapping[str, FrozenSpecs],
    result: BenchmarkResult,
    config: RunConfig,
) -> dict[str, object]:
    """Collect the article's headline numbers.

    Args:
        lag12: Lag-12 autocorrelation of first differences per short label.
        specs: Frozen specifications per short label.
        result: Benchmark scores.
        config: Run settings.

    Returns:
        JSON-serialisable mapping.
    """
    horizons = config.benchmark.horizons_months
    longest = max(horizons)
    return {
        "snapshot": SNAPSHOT_DATE,
        "n_origins": int(result.metrics["origin"].nunique()),
        "lag12_acf_diff": {SERIES_IDS[short]: round(value, 4) for short, value in lag12.items()},
        "aic": {
            SERIES_IDS[short]: {
                "identified": str(frozen.identified.best),
                "identified_aic": round(frozen.identified.best_aic, 2),
                "nonseasonal": str(frozen.nonseasonal.best),
                "nonseasonal_aic": round(frozen.nonseasonal.best_aic, 2),
            }
            for short, frozen in specs.items()
        },
        "mae": {
            short: {
                model: {h: round(get_mae(result.summary, short, model, h), 4) for h in horizons}
                for model in MODEL_LABELS
            }
            for short in SERIES_IDS
        },
        "longest_horizon_gain": {
            short: {
                "sarimax_vs_arima": round(measure_gain(result, short, SARIMAX, ARIMA, longest), 4),
                "identified_vs_nonseasonal": round(
                    measure_gain(result, short, IDENTIFIED, NONSEASONAL, longest), 4
                ),
            }
            for short in SERIES_IDS
        },
    }


def run_article(series_by_short: Mapping[str, pd.Series], config: RunConfig) -> None:
    """Reproduce the article's numbers, metric files and figures.

    Args:
        series_by_short: Series per short label.
        config: Run settings.
    """
    show = config.output.show
    metrics_dir = config.output.figures_dir / METRICS_SUBDIR
    longest = max(config.benchmark.horizons_months)

    lag12 = {
        short: identification.measure_annual_autocorrelation(series)
        for short, series in series_by_short.items()
    }
    specs = {short: freeze_specs(series, config) for short, series in series_by_short.items()}
    log_identification(lag12, specs)

    result = run_benchmark(
        series_by_short, lambda short: build_forecaster(specs[short], config), config.benchmark
    )
    reporting.log_mae_tables(result, MODEL_LABELS)
    log_gains(result, longest)
    reporting.write_benchmark_files(result, metrics_dir, FILE_PREFIX)
    for short, frozen in specs.items():
        path = metrics_dir / f"aic_grid_{short}.csv"
        frozen.identified.grid.to_csv(path, index=False, float_format=reporting.CSV_FLOAT_FORMAT)
        logger.info("Saved: %s", reporting.format_path(path))
    highlights = build_highlights(lag12, specs, result, config)
    reporting.write_json(highlights, metrics_dir / "publish_highlights.json")

    figures = [
        plot_lag12_bars(lag12, metrics_dir / "acf_lag12_sa_vs_nsa.png", show),
        plot_difference_acf(
            series_by_short,
            config.identification.acf_plot_lags_months,
            metrics_dir / "acf_diff_sa_vs_nsa.png",
            show,
        ),
        plotting.plot_mae_bars(
            result.summary,
            longest,
            MODEL_LABELS,
            metrics_dir / f"{FILE_PREFIX}_mae_{longest}m.png",
            show,
        ),
    ]
    for short in SERIES_IDS:
        path = metrics_dir / f"{FILE_PREFIX}_mae_{short}.png"
        figures.append(plotting.plot_mae_by_horizon(result.summary, short, LINE_LABELS, path, show))
    for path in figures:
        logger.info("Saved: %s", reporting.format_path(path))
