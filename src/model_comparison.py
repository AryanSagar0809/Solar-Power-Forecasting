import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("PROJECT_ROOT", ".")
P = lambda *a: os.path.join(ROOT, *a)
for d in ("outputs/metrics", "outputs/graphs"):
    os.makedirs(P(d), exist_ok=True)

def metrics(a, p):
    a, p = np.asarray(a, float).ravel(), np.asarray(p, float).ravel()
    return {"MAE": round(float(np.mean(np.abs(a - p))), 3),
            "RMSE": round(float(np.sqrt(np.mean((a - p) ** 2))), 3),
            "MAPE": round(float(np.mean(np.abs((a - p) / a)) * 100), 3)}

# ---------- 1. Load saved predictions ----------
y = pd.read_csv(P("dataset/processed/solar_daily_clean.csv"), index_col=0, parse_dates=True)["Total"]
lstm = pd.read_csv(P("outputs/predictions/lstm_test_predictions.csv"), index_col=0, parse_dates=True)
arima = pd.read_csv(P("outputs/predictions/arima_test_predictions.csv"), index_col=0, parse_dates=True)
print("ARIMA csv columns:", list(arima.columns))
print("LSTM  csv columns:", list(lstm.columns))

# pick the ARIMA one-step column (prefers a name containing 'one', skips interval columns)
cands = [c for c in arima.columns if "actual" not in c.lower() and not any(k in c.lower() for k in ("lower", "upper", "ci"))]
arima_col = next((c for c in cands if "one" in c.lower()), cands[0])
print("Using ARIMA column:", arima_col)

idx = lstm.index.intersection(arima.index)
cuf_p = P("outputs/predictions/lstm_cuf_test_predictions.csv")
HAS_CUF = os.path.exists(cuf_p)
if HAS_CUF:
    cuf_df = pd.read_csv(cuf_p, index_col=0, parse_dates=True)
    idx = idx.intersection(cuf_df.index)
actual = y.loc[idx]
pred = {"ARIMA": arima.loc[idx, arima_col], "LSTM": lstm.loc[idx, "lstm_one_step"]}
if HAS_CUF:
    pred["LSTM (CUF)"] = cuf_df.loc[idx, "lstm_cuf_one_step"]
pred["Naive (yesterday)"] = y.shift(1).loc[idx]
print("Common test period:", idx[0].date(), "->", idx[-1].date(), "| days:", len(idx))

# ---------- 2. Daily one-step comparison (ARIMA, LSTM, naive) ----------
daily = pd.DataFrame({k: metrics(actual, v) for k, v in pred.items()}).T
daily.to_csv(P("outputs/metrics/comparison_daily_one_step.csv"))
print("\nDAILY one-step-ahead (same test days):\n", daily)

# ---------- 3. Multi-day horizons (from the saved Phase 5 and Phase 7 metrics) ----------
# ARIMA values are copied from arima_metrics.json as reported in Phase 5; LSTM values are read from file.
arima_h = {"7d": {"MAE": 14.74, "RMSE": 19.66, "MAPE": 6.22},
           "15d": {"MAE": 17.67, "RMSE": 22.96, "MAPE": 7.46},
           "30d": {"MAE": 20.33, "RMSE": 27.05, "MAPE": 8.68}}
lj = json.load(open(P("outputs/metrics/lstm_metrics.json")))
lstm_h = {"7d": lj["horizon_7d"], "15d": lj["horizon_15d"], "30d": lj["horizon_30d"]}
rows = []
cj_path = P("outputs/metrics/lstm_cuf_metrics.json")
cuf_h = None
if os.path.exists(cj_path):
    cj = json.load(open(cj_path)); cuf_h = {"7d": cj["horizon_7d"], "15d": cj["horizon_15d"], "30d": cj["horizon_30d"]}
for h in ("7d", "15d", "30d"):
    rows.append({"horizon": h, "model": "ARIMA", **arima_h[h]})
    rows.append({"horizon": h, "model": "LSTM", **lstm_h[h]})
    if cuf_h: rows.append({"horizon": h, "model": "LSTM (CUF)", **cuf_h[h]})
hz = pd.DataFrame(rows)
hz.to_csv(P("outputs/metrics/comparison_horizons.csv"), index=False)
print("\nHORIZONS (recursive, rolling origins):\n", hz.to_string(index=False))

# ---------- 5. Graphs ----------
G = lambda f: P("outputs/graphs", f)
plt.figure(figsize=(12, 4.8)); plt.plot(actual, color="k", lw=1.2, label="Actual")
plt.plot(pred["ARIMA"], label="ARIMA", alpha=.85); plt.plot(pred["LSTM"], label="LSTM", alpha=.85)
if HAS_CUF: plt.plot(pred["LSTM (CUF)"], label="LSTM (CUF)", alpha=.85)
plt.title("Actual vs predicted, one-step-ahead (test period)"); plt.ylabel("MU/day"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(G("20_combined_actual_vs_pred.png"), dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a_, met in zip(ax, ("MAE", "RMSE")):
    daily[met].plot.bar(ax=a_, color=plt.cm.tab10(range(len(daily)))); a_.set_title(f"{met} (daily, one-step)")
    a_.set_xticklabels(daily.index, rotation=20); a_.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(G("21_model_performance_bar.png"), dpi=150); plt.close()

hz.pivot(index="horizon", columns="model", values="MAE").loc[["7d", "15d", "30d"]].plot.bar(figsize=(7, 4))
plt.title("MAE by forecast horizon (recursive)"); plt.ylabel("MU/day"); plt.xticks(rotation=0); plt.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(G("22_horizon_mae.png"), dpi=150); plt.close()


# ---------- 6. Verdict from the numbers ----------
best_d = daily.drop("Naive (yesterday)")["MAE"].idxmin()
print("\nBest daily one-step model by MAE:", best_d, "| naive MAE:", daily.loc["Naive (yesterday)", "MAE"])
for h in ("7d", "15d", "30d"):
    s = hz[hz.horizon == h].set_index("model")["MAE"]
    print(f"Best {h} horizon by MAE: {s.idxmin()} ({s.min()})")
print('Monthly comparison incl. SARIMA: run src/monthly_fair_comparison.py (like-for-like).')
print("Saved graphs 20-22 and comparison CSVs in outputs/")
