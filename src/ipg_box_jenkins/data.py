"""Load the two FRED industrial production series."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from ipg_box_jenkins.config import (
    DATE_COLUMN,
    FRED_CSV_URL,
    SERIES_IDS,
    SNAPSHOT_SHA256,
    DataConfig,
)

MONTH_START = "MS"  # pandas frequency alias of FRED monthly dates


def compute_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        Lower-case hex digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_snapshot(path: Path, expected_sha256: str = SNAPSHOT_SHA256) -> dict[str, pd.Series]:
    """Load the committed FRED snapshot after checking its SHA-256.

    Args:
        path: Snapshot CSV.
        expected_sha256: Digest the file must have.

    Returns:
        Short label (``SA``, ``NSA``) to monthly index series.

    Raises:
        ValueError: If the file does not have the expected digest.
    """
    digest = compute_sha256(path)
    if digest != expected_sha256:
        raise ValueError(f"{path.name}: SHA-256 {digest} does not match {expected_sha256}")
    frame = pd.read_csv(path, parse_dates=[DATE_COLUMN], index_col=DATE_COLUMN)
    return split_series(frame)


def fetch_live(config: DataConfig) -> dict[str, pd.Series]:
    """Download the current FRED vintage of both series.

    Args:
        config: Data settings.

    Returns:
        Short label (``SA``, ``NSA``) to monthly index series.
    """
    columns = [
        pd.read_csv(
            FRED_CSV_URL.format(series_id=series_id),
            parse_dates=[DATE_COLUMN],
            index_col=DATE_COLUMN,
        )[series_id]
        for series_id in SERIES_IDS.values()
    ]
    return split_series(pd.concat(columns, axis=1).loc[config.live_start :].dropna())


def split_series(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Split a two-column frame into one monthly float series per label.

    Args:
        frame: Frame indexed by month start with one column per FRED series.

    Returns:
        Short label (``SA``, ``NSA``) to monthly index series.
    """
    monthly = frame.asfreq(MONTH_START)
    return {short: monthly[series_id].astype(float) for short, series_id in SERIES_IDS.items()}
