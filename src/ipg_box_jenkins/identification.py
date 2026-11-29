"""Box-Jenkins identification: lag-12 autocorrelation and an AIC grid."""

from __future__ import annotations

import itertools
import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf

from ipg_box_jenkins.config import MONTHS_PER_YEAR, IdentificationConfig

NO_SEASONAL_ORDER = (0, 0, 0, 0)  # statsmodels (P, D, Q, period) without a seasonal part

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Specification:
    """SARIMAX orders.

    Attributes:
        order: Non-seasonal ``(p, d, q)``.
        seasonal_order: Seasonal ``(P, D, Q, period)``.
    """

    order: tuple[int, ...]
    seasonal_order: tuple[int, ...] = NO_SEASONAL_ORDER

    def __str__(self) -> str:
        """Return the specification as printed in the article."""
        base = format_orders(self.order)
        if self.seasonal_order == NO_SEASONAL_ORDER:
            return base
        *seasonal, period = self.seasonal_order
        return f"{base}{format_orders(seasonal)}[{period}]"


@dataclass(frozen=True)
class SearchResult:
    """Outcome of one AIC grid search.

    Attributes:
        best: Specification with the lowest AIC.
        best_aic: Its AIC.
        grid: AIC of every candidate that could be fitted.
    """

    best: Specification
    best_aic: float
    grid: pd.DataFrame


def format_orders(orders: tuple[int, ...] | list[int]) -> str:
    """Return orders as ``(1,1,1)``.

    Args:
        orders: Model orders.

    Returns:
        Text without spaces.
    """
    return f"({','.join(map(str, orders))})"


def measure_annual_autocorrelation(series: pd.Series) -> float:
    """Return the lag-12 autocorrelation of the first differences.

    Args:
        series: Monthly series.

    Returns:
        Autocorrelation at lag 12 (unitless).
    """
    values = acf(series.diff().dropna(), nlags=MONTHS_PER_YEAR, fft=True)
    return float(values[MONTHS_PER_YEAR])


def list_candidates(config: IdentificationConfig, seasonal: bool) -> list[Specification]:
    """List the grid's specifications.

    Args:
        config: Identification settings.
        seasonal: Include seasonal terms.

    Returns:
        Candidates in search order.
    """
    orders = itertools.product(config.p_values, config.d_values, config.q_values)
    if not seasonal:
        return [Specification(order) for order in orders]
    seasonal_orders = list(
        itertools.product(
            config.seasonal_p_values,
            config.seasonal_d_values,
            config.seasonal_q_values,
            (config.seasonal_period_months,),
        )
    )
    return [Specification(order, extra) for order in orders for extra in seasonal_orders]


def fit_specification(series: pd.Series, spec: Specification) -> sm.tsa.statespace.SARIMAX:
    """Fit a SARIMAX specification without stationarity or invertibility constraints.

    Args:
        series: Monthly series.
        spec: Model orders.

    Returns:
        statsmodels results object.
    """
    model = sm.tsa.SARIMAX(
        series,
        order=spec.order,
        seasonal_order=spec.seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def search_aic(series: pd.Series, config: IdentificationConfig, seasonal: bool) -> SearchResult:
    """Fit every candidate and keep the one with the lowest AIC.

    Args:
        series: Monthly series through the end of the identification sample.
        config: Identification settings.
        seasonal: Include seasonal terms.

    Returns:
        Best specification and the full grid.
    """
    rows: list[tuple[Specification, float]] = []
    for spec in list_candidates(config, seasonal):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # starting-value notices of rejected candidates
                rows.append((spec, float(fit_specification(series, spec).aic)))
        except (ValueError, np.linalg.LinAlgError) as error:
            logger.info("Skipped %s: %s", spec, error)
    best, best_aic = min(rows, key=lambda row: row[1])
    grid = pd.DataFrame(
        [(format_orders(s.order), format_orders(s.seasonal_order), aic) for s, aic in rows],
        columns=["order", "seasonal_order", "aic"],
    )
    return SearchResult(best, best_aic, grid)
