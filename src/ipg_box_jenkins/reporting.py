"""Write metric files and log result tables."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from ipg_box_jenkins.benchmark import BenchmarkResult, count_target_months
from ipg_box_jenkins.config import REPO_ROOT, SERIES_TITLES

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
CSV_FLOAT_FORMAT = "%.6f"  # index points; the snapshot itself has four decimals
TABLE_FLOAT_FORMAT = "{:.2f}".format  # the article's tables have two decimals
COVERAGE_HORIZON_MONTHS = 3  # horizon whose target-month coverage the article discusses

logger = logging.getLogger(__name__)


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    root = logging.getLogger()
    root.setLevel(logging.INFO)  # basicConfig is a no-op once root has handlers
    root.addHandler(file_handler)
    return file_handler


def format_path(path: Path) -> str:
    """Return a path relative to the repository root when it lies inside it.

    Args:
        path: Path to show.

    Returns:
        POSIX path text; only the file name for paths outside the repository.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return resolved.name


def log_series(series_by_short: Mapping[str, pd.Series], source: str) -> None:
    """Log the span of each series.

    Args:
        series_by_short: Series per short label.
        source: Where the data came from.
    """
    logger.info("Data: %s", source)
    for short, series in series_by_short.items():
        logger.info(
            "%s: %s to %s, %d months",
            SERIES_TITLES[short],
            f"{series.index[0]:%Y-%m}",
            f"{series.index[-1]:%Y-%m}",
            len(series),
        )


def log_mae_tables(result: BenchmarkResult, labels: Mapping[str, str]) -> None:
    """Log one table of mean absolute errors per series.

    Args:
        result: Benchmark scores.
        labels: Column label per model name, in column order.
    """
    logger.info("== Forecast test: %d monthly origins ==", result.metrics["origin"].nunique())
    for short, title in SERIES_TITLES.items():
        subset = result.summary[result.summary["series_short"] == short]
        table = subset.pivot(index="horizon", columns="model", values="MAE")[list(labels)]
        table = table.rename(columns=labels).rename_axis(columns=None)
        logger.info("MAE, %s (index points)", title)
        logger.info("%s", table.to_string(float_format=TABLE_FLOAT_FORMAT))
    for category, count in result.warning_counts.items():
        logger.info("Model warnings during the test: %s x %d", category, count)


def write_benchmark_files(result: BenchmarkResult, directory: Path, prefix: str) -> None:
    """Write per-origin errors, their means and the target-month coverage.

    Args:
        result: Benchmark scores.
        directory: Output directory, created when missing.
        prefix: File name prefix of the model family.
    """
    directory.mkdir(parents=True, exist_ok=True)
    coverage = count_target_months(result.metrics, COVERAGE_HORIZON_MONTHS)
    paths = {
        f"{prefix}_retrospective_metrics.csv": result.metrics,
        f"{prefix}_mae_summary.csv": result.summary,
        f"horizon{COVERAGE_HORIZON_MONTHS}_target_month_counts.csv": coverage.reset_index(),
    }
    for name, frame in paths.items():
        frame.to_csv(directory / name, index=False, float_format=CSV_FLOAT_FORMAT)
        logger.info("Saved: %s", format_path(directory / name))


def write_json(payload: Mapping[str, object], path: Path) -> None:
    """Write a JSON file with stable formatting.

    Args:
        payload: JSON-serialisable mapping.
        path: Output path; parent directories are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved: %s", format_path(path))
