"""Forecast models of the test: fixed-order ARIMA and SARIMAX, and frozen specifications."""

from __future__ import annotations

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from ipg_box_jenkins.config import ModelConfig
from ipg_box_jenkins.identification import Specification, fit_specification


def forecast_arima(history: pd.Series, steps: int, config: ModelConfig) -> pd.Series:
    """Forecast with the fixed non-seasonal ARIMA.

    Args:
        history: Monthly series through the origin.
        steps: Number of months to forecast.
        config: Model settings.

    Returns:
        Forecast indexed by month start.
    """
    return ARIMA(history, order=config.arima_order).fit().forecast(steps)


def forecast_specification(history: pd.Series, steps: int, spec: Specification) -> pd.Series:
    """Forecast with a SARIMAX specification.

    Args:
        history: Monthly series through the origin.
        steps: Number of months to forecast.
        spec: Model orders.

    Returns:
        Forecast indexed by month start.
    """
    return fit_specification(history, spec).forecast(steps)


def build_fixed_sarimax(config: ModelConfig) -> Specification:
    """Return the fixed seasonal specification.

    Args:
        config: Model settings.

    Returns:
        Model orders.
    """
    seasonal_order = (*config.sarimax_seasonal_order, config.seasonal_period_months)
    return Specification(config.arima_order, seasonal_order)
