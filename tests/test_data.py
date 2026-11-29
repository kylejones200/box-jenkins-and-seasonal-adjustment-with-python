"""Tests for snapshot loading and the live loader."""

import pandas as pd
import pytest

from ipg_box_jenkins import data
from ipg_box_jenkins.config import SNAPSHOT_PATH, SNAPSHOT_SHA256, DataConfig


def test_snapshot_checksum_and_span() -> None:
    assert data.compute_sha256(SNAPSHOT_PATH) == SNAPSHOT_SHA256
    series = data.load_snapshot(SNAPSHOT_PATH)
    assert list(series) == ["SA", "NSA"]
    for values in series.values():
        # 1985-01 through 2026-10 is 41 years and 10 months.
        assert len(values) == 502
        assert values.notna().all()
        assert values.index[0] == pd.Timestamp("1985-01-01")
        assert values.index[-1] == pd.Timestamp("2026-10-01")
    # First row of the FRED snapshot.
    assert series["SA"].iloc[0] == 56.2093
    assert series["NSA"].iloc[0] == 60.0145


def test_changed_snapshot_is_rejected(tmp_path) -> None:
    changed = tmp_path / "snapshot.csv"
    changed.write_bytes(SNAPSHOT_PATH.read_bytes() + b"2026-11-01,1.0,1.0\n")
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_snapshot(changed)


def test_fetch_live_merges_both_series(monkeypatch) -> None:
    def read_csv(url, **kwargs):
        series_id = url.rsplit("=", 1)[1]
        index = pd.date_range("1984-11-01", periods=5, freq="MS", name="observation_date")
        return pd.DataFrame({series_id: [1.0, 2.0, 3.0, 4.0, 5.0]}, index=index)

    monkeypatch.setattr(data.pd, "read_csv", read_csv)
    series = data.fetch_live(DataConfig())
    assert series["SA"].tolist() == [3.0, 4.0, 5.0]
    assert series["NSA"].index[0] == pd.Timestamp("1985-01-01")
