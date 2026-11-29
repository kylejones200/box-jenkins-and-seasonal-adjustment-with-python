"""Tests for the baselines, origins, scoring and averaging."""

import numpy as np
import pandas as pd
import pytest

from ipg_box_jenkins import benchmark
from ipg_box_jenkins.config import SNAPSHOT_PATH, BenchmarkConfig
from ipg_box_jenkins.data import load_snapshot


def build_series(n_months: int) -> pd.Series:
    index = pd.date_range("2000-01-01", periods=n_months, freq="MS")
    return pd.Series(np.arange(n_months, dtype=float), index=index)


def test_seasonal_naive_repeats_last_year() -> None:
    forecast = benchmark.forecast_seasonal_naive(build_series(24), 14)
    assert forecast.tolist() == [*range(12, 24), 12, 13]
    assert forecast.index[0] == pd.Timestamp("2002-01-01")


def test_last_observation_holds_level_and_meets_seasonal_naive_at_12() -> None:
    history = build_series(30)
    last = benchmark.forecast_last_observation(history, 12)
    assert set(last) == {29.0}
    assert last.iloc[-1] == benchmark.forecast_seasonal_naive(history, 12).iloc[-1]


def test_origins_are_every_month() -> None:
    origins = benchmark.build_origins(BenchmarkConfig())
    assert len(origins) == 115  # article: 115 origins, 2016-01 through 2025-07
    assert origins[0] == pd.Timestamp("2016-01-01")
    assert origins[-1] == pd.Timestamp("2025-07-01")


def test_split_uses_only_months_through_the_origin() -> None:
    series = build_series(40)
    origin = series.index[20]
    history, future = benchmark.split_at_origin(series, origin, 12)
    assert history.index[-1] == origin
    assert future.index[0] == series.index[21]
    assert len(future) == 12


def test_score_reads_the_error_at_each_horizon() -> None:
    future = build_series(12)
    records = benchmark.score_forecasts({"zero": future * 0}, future, (1, 3, 12))
    assert [record["abs_error"] for record in records] == [0.0, 2.0, 11.0]
    assert [record["target_month"] for record in records] == [1, 3, 12]


def test_baseline_mae_matches_article_over_all_origins() -> None:
    result = benchmark.run_benchmark(
        load_snapshot(SNAPSHOT_PATH), lambda short: lambda history, steps: {}, BenchmarkConfig()
    )
    expected = {  # article tables: seasonal naive, last observation
        ("SA", 1): (2.82, 2.01),
        ("SA", 3): (2.75, 2.20),
        ("SA", 6): (2.80, 2.39),
        ("SA", 12): (2.76, 2.76),
        ("NSA", 1): (2.83, 8.06),
        ("NSA", 3): (2.75, 15.67),
        ("NSA", 6): (2.79, 10.99),
        ("NSA", 12): (2.74, 2.74),
    }
    for (short, horizon), (naive, last) in expected.items():
        mae = benchmark.get_mae(result.summary, short, "seasonal_naive", horizon)
        assert mae == pytest.approx(naive, abs=0.005)
        mae = benchmark.get_mae(result.summary, short, "last_observation", horizon)
        assert mae == pytest.approx(last, abs=0.005)
    counts = benchmark.count_target_months(result.metrics, 3)
    assert counts.shape == (2, 12)  # every calendar month is a target
    assert counts.to_numpy().sum() == 2 * 115


def test_model_warnings_are_counted() -> None:
    import warnings

    def warn(history, steps):
        warnings.warn("not converged", UserWarning, stacklevel=1)
        return {}

    config = BenchmarkConfig(last_origin="2016-03-01")
    result = benchmark.run_benchmark(load_snapshot(SNAPSHOT_PATH), lambda short: warn, config)
    assert result.warning_counts == {"UserWarning": 6}  # 2 series x 3 origins
