# Solar Power Generation Forecasting and Seasonal Analysis in India

Forecasting India's daily solar generation with **ARIMA**, **SARIMA** and **LSTM**, compared fairly on one chronological test period, with an interactive **Streamlit** dashboard.

**Live app:** https://solar-power-forecasting-india.streamlit.app/

## What this project does

- Cleans and explores India's daily solar generation (Aug 2017 – Oct 2022).
- Separates installed-capacity growth from operating quality using the capacity utilisation factor (CUF).
- Fits ARIMA (daily), SARIMA (monthly, s = 12) and LSTM (raw `Total` and CUF variants).
- Scores every model on the same chronological test period, including a naive baseline.
- Serves everything in a dashboard: dataset, EDA, each model, comparison, future forecast and a gallery of all graphs.

## Dataset

| | |
|---|---|
| Source | POSOCO reported solar generation, from *Historical and modelled renewable energy production for India* (Zenodo) |
| Link | https://zenodo.org/records/7824872 (DOI 10.5281/zenodo.7824872) |
| Licence | CC-BY 4.0 |
| Frequency | Daily, 1,918 rows, 2017-08-01 to 2022-10-31, no missing days |
| Target | `Total` (million units per day, MU/day) |
| Companion | Installed solar capacity (MW) from `tabulated-installed-by-date.csv`, interpolated daily |

`CUF = Total × 1000 / 24 / Capacity_MW`. Two mistyped dates in the raw capacity file are corrected in `src/preprocessing.py`.

## Method

- **Split:** chronological 70 / 15 / 15 (train / validation / test), never shuffled. Test period: 2022-01-17 to 2022-10-31.
- **ARIMA(1,1,3) with drift** on daily `Total`, order chosen by AIC and checked on validation.
- **SARIMA(0,1,1)×(1,1,0,12)** on monthly mean generation. Daily data has a yearly cycle (s = 365), which is too heavy for SARIMA, and no real weekly cycle.
- **LSTM** with MinMax scaling fitted on training data only, in two variants: raw `Total` and CUF.
- **Evaluation:** MAE, RMSE, MAPE; daily one-step-ahead, 7/15/30-day horizons, and a monthly like-for-like comparison.

## Findings

On this single test year, ARIMA gave the lowest daily one-step MAE (about 11.1 MU/day) and the LSTM variants did not beat it. See the **Compare** page or `outputs/metrics/` for the full tables. One test year does not prove one method is always better.

## Project structure

```text
├── app.py                        # Streamlit dashboard
├── requirements.txt              # runtime dependencies (used for deployment)
├── requirements-dev.txt          # full environment for running the scripts
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml               # light theme
├── dataset/
│   ├── raw/                      # POSOCO solar CSV, installed-capacity CSV
│   └── processed/                # solar_daily_clean.csv
├── src/
│   ├── preprocessing.py          # cleaning, capacity merge, CUF
│   ├── eda.py                    # exploratory graphs
│   ├── stationarity.py           # ADF tests
│   ├── arima_model.py
│   ├── sarima_model.py
│   ├── lstm_model.py             # LSTM on raw Total
│   ├── lstm_cuf_model.py         # LSTM on CUF
│   ├── model_comparison.py       # daily and horizon comparison
│   ├── monthly_fair_comparison.py
│   ├── evaluation.py             # shared split and metrics
│   ├── project_paths.py          # shared paths
│   ├── inspect_data.py           # dataset inspection helper
│   └── test_setup.py             # environment check
├── models/                       # saved ARIMA, SARIMA and LSTM models, scalers, configs
└── outputs/
    ├── graphs/                   # all figures (shown on the Gallery page)
    ├── metrics/                  # metrics CSV / JSON
    └── predictions/              # test and future predictions
```

## Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
streamlit run app.py
```

The dashboard itself only needs `requirements.txt`. The full set is for rerunning the scripts.

## Reproduce the results

Run from the project root, in this order:

```powershell
python src/preprocessing.py
python src/eda.py
python src/stationarity.py
python src/arima_model.py
python src/sarima_model.py
python src/lstm_model.py
python src/lstm_cuf_model.py
python src/model_comparison.py
python src/monthly_fair_comparison.py
```

`evaluation.py` and `project_paths.py` are shared helpers and are not run directly.

## Limitations

- Univariate models: no weather inputs, so sudden cloudy spells are not predictable.
- About 5 years of data; the monthly SARIMA has only about 63 points and its intervals are narrow.
- LSTM recursive forecasts drift downward over long horizons, and a network cannot extrapolate beyond the value range it saw in training.
- Reported (not modelled) values, and 2017 and 2022 are partial years.

## Credits

Data: POSOCO via Zenodo record 7824872, CC-BY 4.0.
