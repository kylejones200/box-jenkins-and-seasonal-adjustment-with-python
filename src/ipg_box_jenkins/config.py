"""Run settings.

Each frozen dataclass groups the settings of one part of the run. The defaults are
the article's values, so running the CLI without flags reproduces the article.
Every field is overridable from the command line (see ``ipg_box_jenkins.options``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/ipg_box_jenkins/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run

MONTHS_PER_YEAR = 12  # calendar constant; also the seasonal period of a monthly series

# Fixed FRED snapshot committed with the repository.
SNAPSHOT_PATH = REPO_ROOT / "data" / "snapshots" / "ipg2211_SA_NSA_2026-11-29.csv"
SNAPSHOT_SHA256 = "7b33dfaf5379f14400b8fe54905f2781f2f4cdbd359b49757c5da3e214b02976"
SNAPSHOT_DATE = "2026-11-29"  # day the two FRED series were downloaded

DATE_COLUMN = "observation_date"
SERIES_IDS = {"SA": "IPG2211S", "NSA": "IPG2211N"}  # short label -> FRED series (CSV column)
SERIES_TITLES = {
    "SA": "IPG2211S (seasonally adjusted)",
    "NSA": "IPG2211N (not seasonally adjusted)",
}
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

SEASONAL_NAIVE = "seasonal_naive"  # baseline: repeat the last 12 months
LAST_OBSERVATION = "last_observation"  # baseline: hold the last level


@dataclass(frozen=True)
class DataConfig:
    """Where the two index series come from.

    Attributes:
        snapshot_path: CSV with ``observation_date``, ``IPG2211S`` and ``IPG2211N``.
        live_start: First month kept from a live FRED download (ISO date).
    """

    snapshot_path: Path = SNAPSHOT_PATH
    live_start: str = "1985-01-01"


@dataclass(frozen=True)
class BenchmarkConfig:
    """Expanding-window forecast test shared by the four articles of the series.

    Attributes:
        first_origin: First forecast origin, the last month used in its fit (ISO date).
        last_origin: Last forecast origin (ISO date).
        horizons_months: Horizons scored at every origin (months ahead).
        min_history_months: Shortest history an origin may be fitted on (months).
        progress_every_origins: Log one progress line per this many origins (origins).
    """

    first_origin: str = "2016-01-01"
    last_origin: str = "2025-07-01"
    horizons_months: tuple[int, ...] = (1, 3, 6, 12)
    min_history_months: int = 60
    progress_every_origins: int = 24


@dataclass(frozen=True)
class OutputConfig:
    """Where results are written.

    Attributes:
        figures_dir: Directory for figures and metric files.
        show: Display each figure after saving it.
    """

    figures_dir: Path = REPO_ROOT / "figures"
    show: bool = False


@dataclass(frozen=True)
class IdentificationConfig:
    """Lag-12 diagnostic and AIC grid search.

    Attributes:
        sample_end: Last month used for identification (ISO date).
        p_values: Candidate non-seasonal AR orders.
        d_values: Candidate non-seasonal differencing orders.
        q_values: Candidate non-seasonal MA orders.
        seasonal_p_values: Candidate seasonal AR orders.
        seasonal_d_values: Candidate seasonal differencing orders.
        seasonal_q_values: Candidate seasonal MA orders.
        seasonal_period_months: Seasonal period (months).
        acf_plot_lags_months: Lags drawn in the ACF figure (months).
    """

    sample_end: str = "2015-12-01"
    p_values: tuple[int, ...] = (0, 1)
    d_values: tuple[int, ...] = (1,)
    q_values: tuple[int, ...] = (0, 1)
    seasonal_p_values: tuple[int, ...] = (0, 1)
    seasonal_d_values: tuple[int, ...] = (0, 1)
    seasonal_q_values: tuple[int, ...] = (0, 1)
    seasonal_period_months: int = MONTHS_PER_YEAR
    acf_plot_lags_months: int = 36


@dataclass(frozen=True)
class ModelConfig:
    """Fixed-order models of the forecast test.

    Attributes:
        arima_order: Non-seasonal ``(p, d, q)`` of ARIMA and SARIMAX.
        sarimax_seasonal_order: Seasonal ``(P, D, Q)`` of SARIMAX.
        seasonal_period_months: Seasonal period of SARIMAX (months).
    """

    arima_order: tuple[int, ...] = (1, 1, 1)
    sarimax_seasonal_order: tuple[int, ...] = (1, 1, 1)
    seasonal_period_months: int = MONTHS_PER_YEAR


@dataclass(frozen=True)
class RunConfig:
    """All settings of one run.

    Attributes:
        data: Input series.
        benchmark: Forecast test.
        identification: Diagnostic and AIC grid.
        model: Fixed-order models.
        output: Output location.
    """

    data: DataConfig = field(default_factory=DataConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    identification: IdentificationConfig = field(default_factory=IdentificationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
