"""Tests for the lag-12 diagnostic and the AIC grid."""

import pytest

from ipg_box_jenkins import identification, models
from ipg_box_jenkins.config import SNAPSHOT_PATH, IdentificationConfig, ModelConfig
from ipg_box_jenkins.data import load_snapshot
from ipg_box_jenkins.identification import Specification

SERIES = load_snapshot(SNAPSHOT_PATH)
CONFIG = IdentificationConfig()


def test_annual_autocorrelation_matches_article() -> None:
    # Article: -0.09 (SA) and 0.91 (NSA).
    assert identification.measure_annual_autocorrelation(SERIES["SA"]) == pytest.approx(
        -0.09, abs=0.005
    )
    assert identification.measure_annual_autocorrelation(SERIES["NSA"]) == pytest.approx(
        0.91, abs=0.005
    )


def test_grid_size() -> None:
    assert len(identification.list_candidates(CONFIG, seasonal=False)) == 4
    assert len(identification.list_candidates(CONFIG, seasonal=True)) == 4 * 8


def test_specification_text() -> None:
    assert str(Specification((1, 1, 1))) == "(1,1,1)"
    assert str(Specification((1, 1, 1), (0, 1, 1, 12))) == "(1,1,1)(0,1,1)[12]"
    assert str(models.build_fixed_sarimax(ModelConfig())) == "(1,1,1)(1,1,1)[12]"


# Article: best AIC 1285 / 1412 with seasonal terms, 1334 / 2270 without.
@pytest.mark.parametrize(
    ("short", "seasonal_aic", "plain_aic"), [("SA", 1285, 1334), ("NSA", 1412, 2270)]
)
def test_aic_grid_matches_article(short: str, seasonal_aic: float, plain_aic: float) -> None:
    sample = SERIES[short].loc[: CONFIG.sample_end]
    assert len(sample) == 372  # 1985-01 through 2015-12
    plain = identification.search_aic(sample, CONFIG, seasonal=False)
    assert str(plain.best) == "(1,1,1)"
    assert plain.best_aic == pytest.approx(plain_aic, abs=0.51)
    seasonal = identification.search_aic(sample, CONFIG, seasonal=True)
    assert str(seasonal.best) == "(1,1,1)(0,1,1)[12]"
    assert seasonal.best_aic == pytest.approx(seasonal_aic, abs=0.51)
    assert len(seasonal.grid) == 32


def test_forecasts_follow_the_origin() -> None:
    history = SERIES["NSA"].loc[:"2016-01-01"]
    forecast = models.forecast_specification(history, 12, Specification((0, 1, 1), (0, 1, 1, 12)))
    assert len(forecast) == 12
    assert f"{forecast.index[0]:%Y-%m}" == "2016-02"
    assert models.forecast_arima(history, 3, ModelConfig()).notna().all()
