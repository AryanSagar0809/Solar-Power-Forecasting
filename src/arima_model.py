import warnings; warnings.filterwarnings("ignore")
import itertools, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from evaluation import load_series, split, metrics
from project_paths import MODELS_DIR, OUTPUTS_DIR

s = load_series()
for output_dir in (OUTPUTS_DIR / "metrics", OUTPUTS_DIR / "predictions",
                   OUTPUTS_DIR / "graphs", MODELS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
train, val, test = split(s)
print("train", len(train), train.index[0].date(), train.index[-1].date())
print("val  ", len(val),   val.index[0].date(),   val.index[-1].date())
print("test ", len(test),  test.index[0].date(),  test.index[-1].date())

# ---- 1. Order selection: d=1 (ADF), p,q from a small grid, AIC on train; check on validation ----
rows = []
for p, q, trend in itertools.product(range(0, 4), range(0, 4), ["n", "t"]):
    try:
        r = ARIMA(train, order=(p, 1, q), trend=trend).fit()
        rv = r.append(val, refit=False)                       # fixed params, one-step-ahead on validation
        pv = rv.get_prediction(start=val.index[0]).predicted_mean
        rows.append({"p": p, "q": q, "trend": trend, "AIC": r.aic, "val_MAE": metrics(val, pv)["MAE"]})
    except Exception as e:
        pass
grid = pd.DataFrame(rows).sort_values("AIC")
print("\nTop 8 by AIC:\n", grid.head(8).round(3).to_string(index=False))
best = grid.iloc[0]
order, trend = (int(best.p), 1, int(best.q)), best.trend
print("\nChosen:", order, "trend =", trend)
grid.to_csv(OUTPUTS_DIR / "metrics" / "arima_grid.csv", index=False)

# ---- 2. Final fit on train+val, evaluate on test ----
trval = pd.concat([train, val])
res = ARIMA(trval, order=order, trend=trend).fit()
print(res.summary().tables[1])

# (a) rolling one-step-ahead on test (params fixed, history updated with real data)
r_test = res.append(test, refit=False)
pred1 = r_test.get_prediction(start=test.index[0]).predicted_mean
m1 = metrics(test, pred1)
# naive baseline: yesterday's value
naive = s.shift(1).loc[test.index]
mn = metrics(test, naive)

# (b) multi-step horizons 7/15/30 from rolling origins every 7 days
def horizon_eval(h, step=7):
    errs_a, errs_p = [], []
    for t in range(0, len(test) - h + 1, step):
        r = res if t == 0 else res.append(test.iloc[:t], refit=False)
        f = r.forecast(h)
        errs_a += list(test.iloc[t:t + h].values); errs_p += list(f.values)
    return metrics(errs_a, errs_p)
mh = {h: horizon_eval(h) for h in (7, 15, 30)}

out = {"order": order, "trend": trend, "one_step": m1, "naive_one_step": mn,
       "horizon_7": mh[7], "horizon_15": mh[15], "horizon_30": mh[30]}
print("\nONE-STEP  ARIMA:", {k: round(v, 3) for k, v in m1.items()})
print("ONE-STEP  naive:", {k: round(v, 3) for k, v in mn.items()})
for h in (7, 15, 30): print(f"{h:>2}-day horizon:", {k: round(v, 3) for k, v in mh[h].items()})
with (OUTPUTS_DIR / "metrics" / "arima_metrics.json").open("w") as f:
    json.dump(out, f, indent=2, default=str)

# ---- 3. Residual check ----
resid = r_test.resid.loc[test.index]
lb = acorr_ljungbox(res.resid.iloc[1:], lags=[10, 30], return_df=True)
print("\nLjung-Box on fit residuals (p<0.05 = leftover autocorrelation):\n", lb.round(4))

# ---- 4. Save predictions, model, graphs ----
pd.DataFrame({"actual": test, "arima_one_step": pred1}).to_csv(
    OUTPUTS_DIR / "predictions" / "arima_test_predictions.csv")
with (MODELS_DIR / "arima_config.json").open("w") as f:
    json.dump({"order": order, "trend": trend}, f)

G = OUTPUTS_DIR / "graphs"
plt.figure(figsize=(12, 4.5)); plt.plot(test, label="Actual"); plt.plot(pred1, label="ARIMA one-step", alpha=.8)
plt.title(f"ARIMA{order} - actual vs predicted (test, one-step-ahead)"); plt.ylabel("MU/day"); plt.legend()
plt.tight_layout(); plt.savefig(G / "11_arima_actual_vs_pred.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(resid); ax[0].axhline(0, color="k", lw=.5); ax[0].set_title("Residuals (test)")
ax[1].hist(resid, bins=30); ax[1].set_title("Residual distribution")
plt.tight_layout(); plt.savefig(G / "12_arima_residuals.png", dpi=150); plt.close()

f30 = res.get_forecast(30); ci = f30.conf_int()
plt.figure(figsize=(12, 4.5)); plt.plot(trval.iloc[-90:], label="History")
plt.plot(test.iloc[:30], label="Actual (next 30 days)")
plt.plot(f30.predicted_mean, "--", label="ARIMA 30-day forecast")
plt.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=.2, label="95% interval")
plt.legend(); plt.title("ARIMA 30-day forecast from the end of train+val"); plt.ylabel("MU/day")
plt.tight_layout(); plt.savefig(G / "13_arima_forecast_30d.png", dpi=150); plt.close()
res.save(MODELS_DIR / "arima.pkl", remove_data=True)   # last, because remove_data strips the data
print("\nsaved graphs, predictions, models/arima.pkl")
