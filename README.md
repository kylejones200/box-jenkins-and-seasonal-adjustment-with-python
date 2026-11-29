# Box-Jenkins and Seasonal Adjustment with Python

Companion code for [Box-Jenkins and Seasonal Adjustment with Python](https://medium.com/@kyle-t-jones/box-jenkins-and-seasonal-adjustment-with-python-9f5495f88fa9) (2026-11-29).

Identifies and compares ARIMA models on FRED's electric power production index, seasonally adjusted (IPG2211S) and not adjusted (IPG2211N).

- Notebook: [box_jenkins_fred_power.ipynb](box_jenkins_fred_power.ipynb)
- Article text: [article.md](article.md)
- Metrics and figures: [figures/shared_benchmark/](figures/shared_benchmark/)
- Data: [data/snapshots/](data/snapshots/)

## Data

`data/snapshots/ipg2211_SA_NSA_2026-11-29.csv` holds 502 monthly observations, 1985-01 to 2026-10, from FRED series [IPG2211S](https://fred.stlouisfed.org/series/IPG2211S) and [IPG2211N](https://fred.stlouisfed.org/series/IPG2211N).

SHA-256: `7b33dfaf5379f14400b8fe54905f2781f2f4cdbd359b49757c5da3e214b02976`

## Protocol

Orders are chosen by AIC on 1985-01 to 2015-12. Forecasts start from 115 monthly origins, 2016-01 to 2025-07, and are scored by mean absolute error at 1, 3, 6 and 12 months.

## License

MIT
