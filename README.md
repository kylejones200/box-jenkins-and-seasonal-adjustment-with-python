# Box-Jenkins and Seasonal Adjustment with Python

Companion code for the Medium post
[Box-Jenkins and Seasonal Adjustment with Python](https://medium.com/@kyle-t-jones/box-jenkins-and-seasonal-adjustment-with-python-9f5495f88fa9)
(published 2026-11-29).

- Notebook: [`box_jenkins_fred_power.ipynb`](box_jenkins_fred_power.ipynb)
- Metrics and figures: [`figures/shared_benchmark/`](figures/shared_benchmark/)
- Article text: [`article.md`](article.md)

The post applies three classical methods to FRED's electric power production index, seasonally
adjusted (SA) and not (NSA): the lag-12 autocorrelation of first differences, an AIC grid on data
through 2015-12, and a forecast test of the frozen picks against fixed ARIMA and SARIMAX models and
two simple baselines.

## Quick start

```bash
uv sync
uv run python -m ipg_box_jenkins
```

The run uses the committed FRED snapshot (no network), logs every number to `output.log`, and writes
the figures and metric files under `figures/`. The full run takes 3 to 15 minutes, depending on the machine. Every setting is a flag named
`--<section>-<field>`; `--help` lists them with the article's defaults. A short run:

```bash
uv run python -m ipg_box_jenkins --benchmark-last-origin 2016-06-01 \
  --output-figures-dir live/short --output-log live/short.log
```

`--live` downloads the current FRED vintage instead of the snapshot and writes to the git-ignored
`live/` directory. FRED revises history, so live numbers differ from the article.

Tests and lint:

```bash
uv run pytest -q              # offline
uv run pytest -q -m slow      # also re-runs the full CLI and compares it with the committed metrics
uv run ruff check . && uv run ruff format --check .
```

The notebook runs in the same environment: `uv run --with jupyterlab jupyter lab`. It runs the
same protocol and draws its figures into `figures/shared_benchmark/`; the CLI redraws the committed
ones.

## Article section to code

| Article section | Function |
|---|---|
| Same benchmark | `data.load_snapshot`, `benchmark.run_benchmark`, `benchmark.forecast_seasonal_naive`, `benchmark.forecast_last_observation` |
| 1. Diagnostic: lag-12 autocorrelation | `identification.measure_annual_autocorrelation`, `run.plot_lag12_bars`, `run.plot_difference_acf` |
| 2. Identification: AIC grid through 2015-12 | `identification.list_candidates`, `identification.search_aic`, `run.freeze_specs` |
| 3. Forecast test | `models.forecast_arima`, `models.build_fixed_sarimax`, `models.forecast_specification`, `run.measure_gain` |
| Figures | `plotting.plot_mae_by_horizon`, `plotting.plot_mae_bars` |

## Results

From `uv run python -m ipg_box_jenkins` (full log: [`output.log`](output.log)).

| Series | Lag-12 ACF of first differences | Best AIC, seasonal allowed | AIC | Best nonseasonal | AIC | ΔAIC |
|---|---:|---|---:|---|---:|---:|
| SA | −0.09 | (1,1,1)(0,1,1)[12] | 1285.5 | (1,1,1) | 1333.9 | 48.4 |
| NSA | 0.91 | (1,1,1)(0,1,1)[12] | 1411.9 | (1,1,1) | 2270.4 | 858.5 |

MAE, seasonally adjusted (`IPG2211S`):

| Horizon | ARIMA | SARIMAX | BJ identified | BJ nonseasonal | Seasonal naïve | Last obs. |
|---|---:|---:|---:|---:|---:|---:|
| 1m | 1.76 | 1.77 | 1.78 | 1.76 | 2.82 | 2.01 |
| 3m | 1.81 | 1.76 | 1.77 | 1.81 | 2.75 | 2.20 |
| 6m | 1.99 | 1.86 | 1.85 | 1.99 | 2.80 | 2.39 |
| 12m | 2.43 | 2.12 | 2.13 | 2.43 | 2.76 | 2.76 |

MAE, not seasonally adjusted (`IPG2211N`):

| Horizon | ARIMA | SARIMAX | BJ identified | BJ nonseasonal | Seasonal naïve | Last obs. |
|---|---:|---:|---:|---:|---:|---:|
| 1m | 6.78 | 2.12 | 2.12 | 6.78 | 2.83 | 8.06 |
| 3m | 17.45 | 2.19 | 2.19 | 17.46 | 2.75 | 15.67 |
| 6m | 12.30 | 2.28 | 2.28 | 12.30 | 2.79 | 10.99 |
| 12m | 6.67 | 2.36 | 2.36 | 6.68 | 2.74 | 2.74 |

12-month MAE gain from seasonal terms: SARIMAX over ARIMA 0.31 (SA) and 4.31 (NSA); BJ identified
over BJ nonseasonal 0.30 (SA) and 4.32 (NSA). Every MAE cell equals the post's at two decimals.

| File in `figures/shared_benchmark/` | Content |
|---|---|
| `classical_mae_summary.csv` | MAE by series, model and horizon |
| `classical_retrospective_metrics.csv` | absolute error at every origin |
| `aic_grid_SA.csv`, `aic_grid_NSA.csv` | AIC of every candidate |
| `horizon3_target_month_counts.csv` | origins per target calendar month at 3 months |
| `publish_highlights.json` | headline numbers |
| `*.png` | the post's figures, redrawn in the repository style |

## Data

`data/snapshots/ipg2211_SA_NSA_2026-11-29.csv` holds two monthly FRED series, 1985-01 through
2026-10 (502 months), downloaded 2026-11-29. `data/snapshots/SHA256SUMS` records the checksums and
the loader verifies the CSV before using it.

| Series | Adjustment | Source |
|---|---|---|
| `IPG2211S` | Seasonally adjusted | https://fred.stlouisfed.org/series/IPG2211S |
| `IPG2211N` | Not seasonally adjusted | https://fred.stlouisfed.org/series/IPG2211N |

Both are Industrial Production: Electric Power Generation, Transmission, and Distribution
(NAICS = 2211), from the Board of Governors of the Federal Reserve System, retrieved from FRED,
Federal Reserve Bank of St. Louis.

## Forecast test

- 115 monthly origins, 2016-01 through 2025-07; each fit sees only the months through its origin.
- Absolute error at 1, 3, 6 and 12 months ahead, averaged over the origins (MAE, index points).
- Baselines: seasonal naïve (repeat the last 12 months) and last observation. At 12 months the two
  are the same forecast.
- All fits use the one snapshot vintage, not the vintages published at each origin.

## Layout

```
article.md          the post
box_jenkins_fred_power.ipynb
                    the notebook
src/ipg_box_jenkins/
                    config, data, benchmark, models, plotting, reporting, run, cli
tests/              offline tests
data/snapshots/     FRED snapshot and checksums
figures/            written by the CLI
output.log          log of the committed run
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Verify results
independently before any production or operational use.

## License

MIT, see [LICENSE](LICENSE).
