import os, json, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import load_model

ROOT = os.environ.get("PROJECT_ROOT", ".")
P = lambda *a: os.path.join(ROOT, *a)
for d in ("outputs/metrics", "outputs/predictions", "outputs/graphs"):
    os.makedirs(P(d), exist_ok=True)

def metrics(a, p):
    a, p = np.asarray(a, float).ravel(), np.asarray(p, float).ravel()
    return {"MAE": round(float(np.mean(np.abs(a - p))), 3),
            "RMSE": round(float(np.sqrt(np.mean((a - p) ** 2))), 3),
            "MAPE": round(float(np.mean(np.abs((a - p) / a)) * 100), 3)}

# ---------- 1. Data and settings ----------
raw = pd.read_csv(P("dataset/processed/solar_daily_clean.csv"), index_col=0, parse_dates=True).asfreq("D")
y = raw["Total"].astype(float)
N = len(y); test_start = N - 288                      # same test start as every other phase (2022-01-17)
ORDER = (1, 1, 3)                                     # ARIMA order chosen in Phase 5 (with drift)
LOOKBACK = json.load(open(P("models/lstm_config.json")))["lookback"]
months = pd.date_range("2022-02-01", "2022-10-01", freq="MS")   # 9 full months inside the test period
print("Months compared:", months[0].date(), "->", months[-1].date(), "(", len(months), ")")

# ---------- 2. ARIMA: fit on train+val only, then roll forward with real data ----------
trval = y.iloc[:test_start]
arima = ARIMA(trval, order=ORDER, trend="t").fit()
chk = arima.append(y.iloc[test_start:], refit=False).get_prediction(start=test_start).predicted_mean
print("Sanity check, ARIMA daily one-step MAE: %.3f (Phase 5 reported 11.145)" % np.mean(np.abs(y.iloc[test_start:] - chk)))

# ---------- 3. LSTM: saved model + scaler (scaler was fitted on training data only) ----------
lstm = load_model(P("models/lstm_model.keras"))
scaler = joblib.load(P("models/scaler.pkl"))
a = scaler.transform(y.values.reshape(-1, 1)).ravel()

def lstm_month(first_pos, n_days):
    w = a[first_pos - LOOKBACK:first_pos].copy()      # only real data before the month starts
    out = []
    for _ in range(n_days):
        p = lstm.predict(w[None, :, None], verbose=0)[0, 0]
        out.append(p); w = np.append(w[1:], p)
    return scaler.inverse_transform(np.array(out).reshape(-1, 1)).ravel()

# ---------- 3b. Optional: LSTM trained on CUF (run lstm_cuf_model.py first) ----------
HAS_CUF = os.path.exists(P("models/lstm_cuf_model.keras"))
if HAS_CUF:
    lstm_c = load_model(P("models/lstm_cuf_model.keras")); scaler_c = joblib.load(P("models/scaler_cuf.pkl"))
    a_c = scaler_c.transform(raw["CUF"].values.reshape(-1, 1)).ravel()
    cap = raw["Capacity_MW"].values
    def lstm_cuf_month(first_pos, n_days):
        w = a_c[first_pos - LOOKBACK:first_pos].copy(); out = []
        for _ in range(n_days):
            p = lstm_c.predict(w[None, :, None], verbose=0)[0, 0]; out.append(p); w = np.append(w[1:], p)
        c = scaler_c.inverse_transform(np.array(out).reshape(-1, 1)).ravel()
        return c * cap[first_pos:first_pos + n_days] * 24 / 1000      # CUF x MW x 24h / 1000 = MU
else:
    print("LSTM (CUF) not found - run src/lstm_cuf_model.py to include it.")

# ---------- 4. Forecast every month using data only up to the previous month-end ----------
sar = pd.read_csv(P("outputs/predictions/sarima_test_predictions.csv"), index_col=0, parse_dates=True)
monthly_y = y.resample("MS").mean()
rows = []
for M in months:
    n = M.days_in_month
    pos = y.index.get_loc(M)
    known = y.iloc[:pos]                              # data up to previous month-end
    r = arima.append(known.iloc[len(trval):], refit=False)
    f_arima = np.asarray(r.forecast(n))
    f_lstm = lstm_month(pos, n)
    actual = y.iloc[pos:pos + n]
    row = {"month": M, "actual": actual.mean(), "ARIMA": f_arima.mean(), "LSTM": f_lstm.mean(),
           "Naive (last month mean)": monthly_y.shift(1).loc[M],
           "SARIMA one-step": sar.loc[M, "sarima_one_step"]}
    if HAS_CUF: row["LSTM (CUF)"] = lstm_cuf_month(pos, n).mean()
    rows.append(row)
    print(M.strftime("%Y-%m"), "done")
res = pd.DataFrame(rows).set_index("month")
res.to_csv(P("outputs/predictions/monthly_fair_predictions.csv"))

# ---------- 5. Metrics (all rows now use the same information) ----------
models = ["ARIMA", "LSTM"] + (["LSTM (CUF)"] if HAS_CUF else []) + ["SARIMA one-step", "Naive (last month mean)"]
table = pd.DataFrame({m: metrics(res["actual"], res[m]) for m in models}).T
table.to_csv(P("outputs/metrics/comparison_monthly_fair.csv"))
print("\nFAIR MONTHLY COMPARISON (monthly mean MU/day, Feb-Oct 2022):\n", table)
print("\nBest model by MAE:", table["MAE"].idxmin(), "| MAE", table["MAE"].min())

# ---------- 6. Graphs ----------
plt.figure(figsize=(11, 4.8)); plt.plot(res["actual"], "k-o", label="Actual")
for m in models: plt.plot(res[m], "--", marker=".", label=m)
plt.title("Monthly mean generation: each model forecasts the month from data up to the previous month-end")
plt.ylabel("MU/day"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(P("outputs/graphs/23_monthly_fair_comparison.png"), dpi=150); plt.close()
table["MAE"].plot.bar(figsize=(7, 4), color=plt.cm.tab10(range(len(table))))
plt.title("Monthly MAE, like-for-like"); plt.ylabel("MU/day"); plt.xticks(rotation=20); plt.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(P("outputs/graphs/24_monthly_fair_mae.png"), dpi=150); plt.close()
print("Saved graphs 23-24, comparison_monthly_fair.csv, monthly_fair_predictions.csv")
