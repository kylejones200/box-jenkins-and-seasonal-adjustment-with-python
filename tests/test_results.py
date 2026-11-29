"""Check the committed CLI results against the article and against fresh fits."""

import json
import re

import pandas as pd
import pytest
from article_tables import ARTICLE, REPO_ROOT, read_article_tables

from ipg_box_jenkins import cli
from ipg_box_jenkins.config import RunConfig
from ipg_box_jenkins.run import FILE_PREFIX, MODEL_LABELS

METRICS_DIR = REPO_ROOT / "figures" / "shared_benchmark"
KEYS = ["series_short", "model", "horizon"]
ROUNDING = 0.00501  # the article prints two decimals
ARTICLE_FIGURES = (
    "shared_benchmark/acf_lag12_sa_vs_nsa.png",
    "shared_benchmark/acf_diff_sa_vs_nsa.png",
    "shared_benchmark/classical_mae_SA.png",
    "shared_benchmark/classical_mae_NSA.png",
    "shared_benchmark/classical_mae_12m.png",
)
SHORT_RUN_FLAGS: tuple[str, ...] = ()
FIT_TOLERANCE = 0.02  # index points; numerical optimizers differ slightly by platform


def read_committed(name: str) -> pd.DataFrame:
    return pd.read_csv(METRICS_DIR / f"{FILE_PREFIX}_{name}.csv")


def test_committed_mae_matches_every_article_table_cell() -> None:
    mae = read_committed("mae_summary").set_index(KEYS)["MAE"]
    tables = read_article_tables()
    horizons = RunConfig().benchmark.horizons_months
    checked = 0
    for short in ("SA", "NSA"):
        assert tuple(tables[short]) == horizons
        for horizon, row in tables[short].items():
            assert len(row) == len(MODEL_LABELS)
            for model, value in zip(MODEL_LABELS, row, strict=True):
                assert mae[short, model, horizon] == pytest.approx(value, abs=ROUNDING)
                checked += 1
    assert checked == 2 * len(horizons) * len(MODEL_LABELS)


def test_every_row_averages_115_origins() -> None:
    assert (read_committed("mae_summary")["n_origins"] == 115).all()


def test_article_images_and_links_exist() -> None:
    targets = re.findall(r"\]\((?!https?://)([^)]+)\)", ARTICLE.read_text(encoding="utf-8"))
    assert targets
    for target in targets:
        assert (REPO_ROOT / target).exists(), target


def test_short_cli_run_matches_committed_metrics(tmp_path, monkeypatch) -> None:
    run_dir = tmp_path / "figures"
    cli.main(
        [
            *SHORT_RUN_FLAGS,
            "--benchmark-last-origin",
            "2016-02-01",
            "--output-figures-dir",
            str(run_dir),
            "--output-log",
            str(tmp_path / "output.log"),
        ]
    )
    fresh = pd.read_csv(run_dir / "shared_benchmark" / f"{FILE_PREFIX}_retrospective_metrics.csv")
    keys = [*KEYS, "origin"]
    committed = read_committed("retrospective_metrics").set_index(keys)["abs_error"]
    fresh_errors = fresh.set_index(keys)["abs_error"]
    assert len(fresh_errors) == 2 * 2 * 4 * len(MODEL_LABELS)
    difference = (fresh_errors - committed.loc[fresh_errors.index]).abs()
    assert difference.max() < FIT_TOLERANCE
    assert "MAE" in (tmp_path / "output.log").read_text(encoding="utf-8")
    for figure in ARTICLE_FIGURES:
        assert (run_dir / figure).stat().st_size > 0


@pytest.mark.slow
def test_full_cli_run_matches_committed_summary(tmp_path) -> None:
    run_dir = tmp_path / "figures"
    log = tmp_path / "output.log"
    cli.main(["--output-figures-dir", str(run_dir), "--output-log", str(log)])
    fresh = pd.read_csv(run_dir / "shared_benchmark" / f"{FILE_PREFIX}_mae_summary.csv")
    difference = fresh.set_index(KEYS)["MAE"] - read_committed("mae_summary").set_index(KEYS)["MAE"]
    assert difference.abs().max() < FIT_TOLERANCE


def read_highlights() -> dict:
    return json.loads((METRICS_DIR / "publish_highlights.json").read_text(encoding="utf-8"))


def test_headline_numbers() -> None:
    highlights = read_highlights()
    assert highlights["lag12_acf_diff"]["IPG2211S"] == pytest.approx(-0.09, abs=ROUNDING)
    assert highlights["lag12_acf_diff"]["IPG2211N"] == pytest.approx(0.91, abs=ROUNDING)
    gains = highlights["longest_horizon_gain"]
    # Article and series handoff: 12-month gains.
    assert gains["SA"]["identified_vs_nonseasonal"] == pytest.approx(0.30, abs=ROUNDING)
    assert gains["NSA"]["identified_vs_nonseasonal"] == pytest.approx(4.32, abs=ROUNDING)
    assert gains["SA"]["sarimax_vs_arima"] == pytest.approx(0.31, abs=ROUNDING)
    assert gains["NSA"]["sarimax_vs_arima"] == pytest.approx(4.31, abs=ROUNDING)
    for series_id in ("IPG2211S", "IPG2211N"):
        assert highlights["aic"][series_id]["identified"] == "(1,1,1)(0,1,1)[12]"
