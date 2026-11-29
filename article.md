# Box-Jenkins and Seasonal Adjustment with Python

*What model does identification pick after you remove the annual cycle?*

This post shows three classical methods using FRED’s electric power index: a **lag-12 autocorrelation** diagnostic, a **fixed ARIMA vs SARIMAX** forecast test, and a **Box–Jenkins AIC** identification surprise.

A small AIC grid on data through **2015-12** then selects the **same** seasonal specification for both targets: **SARIMAX(1,1,1)(0,1,1)[12]**. Freezing those picks and scoring monthly expanding-window forecasts shows the payoff: at 12 months the identified seasonal model beats its nonseasonal twin by **0.30** index points on the adjusted series and by **4.32** on the unadjusted one.

Identification can hand you a seasonal form either way. The ACF and the MAE say whether that form is earning its keep.

![ACF at lag 12](figures/shared_benchmark/acf_lag12_sa_vs_nsa.png)

## Same benchmark

Both series are **Industrial Production: Electric Power Generation, Transmission, and Distribution (NAICS = 2211)**.

| Series | Adjustment | FRED page |
|---|---|---|
| `IPG2211S` | Seasonally adjusted | https://fred.stlouisfed.org/series/IPG2211S |
| `IPG2211N` | Not seasonally adjusted | https://fred.stlouisfed.org/series/IPG2211N |

Snapshot **2026-11-29**. Identification uses only **1985-01 → 2015-12**. Forecasts use **115 monthly origins** from **2016-01** through **2025-07**, horizons **1 / 3 / 6 / 12**, November 2026 vintage. Baselines: **seasonal naïve** and **last observation**.

Notebook: [`box_jenkins_fred_power.ipynb`](box_jenkins_fred_power.ipynb). Metrics: [`figures/shared_benchmark/`](figures/shared_benchmark/).

## 1. Diagnostic — lag-12 autocorrelation

| Series | ACF(12) of Δy |
|---|---:|
| SA (`IPG2211S`) | **−0.09** |
| NSA (`IPG2211N`) | **0.91** |

![ACF of differences](figures/shared_benchmark/acf_diff_sa_vs_nsa.png)

NSA’s annual spike is the reason a seasonal ARIMA block exists. SA’s lag-12 correlation is near zero. If you skip this plot and jump to an automatic seasonal search, you can still get a seasonal winner on the adjusted series — as the next section shows.

## 2. Identification — AIC grid through 2015-12

Tiny reproducible grid: `p,q ∈ {0,1}`, `d = 1`, and when seasonality is allowed `P,Q ∈ {0,1}`, `D ∈ {0,1}`, period 12.

| Series | Best AIC (allow seasonal) | AIC | Best nonseasonal | AIC | ΔAIC |
|---|---|---:|---|---:|---:|
| SA | (1,1,1)×(0,1,1)[12] | 1285 | (1,1,1) | 1334 | 48 |
| NSA | (1,1,1)×(0,1,1)[12] | 1412 | (1,1,1) | 2270 | 858 |

Same seasonal winner. Very different AIC gaps. Specs are **frozen** before the first forecast origin.

## 3. Forecast test — fixed ARIMA skeleton and frozen BJ picks

Compare:

- **ARIMA(1,1,1)** — no seasonal terms  
- **SARIMAX(1,1,1)(1,1,1)[12]** — fixed seasonal block (the ARIMA-post comparison)  
- **BJ identified** — frozen AIC pick `(1,1,1)(0,1,1)[12]`  
- **BJ nonseasonal** — frozen `(1,1,1)`  
- **Seasonal naïve** / **last observation**

### Seasonally adjusted (`IPG2211S`)

| Horizon | ARIMA | SARIMAX | BJ identified | BJ nonseasonal | Seasonal naïve | Last obs. |
|---|---:|---:|---:|---:|---:|---:|
| 1m | **1.76** | 1.77 | 1.78 | 1.76 | 2.82 | 2.01 |
| 3m | 1.81 | **1.76** | 1.77 | 1.81 | 2.75 | 2.20 |
| 6m | 1.99 | 1.86 | **1.85** | 1.99 | 2.80 | 2.39 |
| 12m | 2.43 | **2.12** | 2.13 | 2.43 | 2.76 | 2.76 |

At 12 months, adding a seasonal block to ARIMA(1,1,1) improves MAE by about **0.31** points. The BJ-identified seasonal pick beats its nonseasonal twin by **0.30**. Last observation beats seasonal naïve at short horizons; both parametric seasonal forms still clear last observation.

### Not seasonally adjusted (`IPG2211N`)

| Horizon | ARIMA | SARIMAX | BJ identified | BJ nonseasonal | Seasonal naïve | Last obs. |
|---|---:|---:|---:|---:|---:|---:|
| 1m | 6.78 | **2.12** | 2.12 | 6.78 | 2.83 | 8.06 |
| 3m | 17.45 | **2.19** | 2.19 | 17.46 | 2.75 | 15.67 |
| 6m | 12.30 | **2.28** | 2.28 | 12.30 | 2.79 | 10.99 |
| 12m | 6.67 | **2.36** | 2.36 | 6.68 | 2.74 | 2.74 |

Without seasonality, errors explode. The fixed SARIMAX block and the BJ-identified seasonal pick land almost on top of each other. Versus nonseasonal ARIMA, the 12-month MAE gain is about **4.3** points. Seasonal naïve is close; last observation is unusable until horizon 12, where it coincides with seasonal naïve’s twelfth step.

![Classical MAE SA](figures/shared_benchmark/classical_mae_SA.png)

![Classical MAE NSA](figures/shared_benchmark/classical_mae_NSA.png)

![12-month classical MAE](figures/shared_benchmark/classical_mae_12m.png)

## So what?

Seasonal adjustment changes whether that seasonal structure is worth carrying into the forecast.
