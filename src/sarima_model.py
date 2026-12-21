import warnings; warnings.filterwarnings("ignore")
import itertools, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from evaluation import load_series, split, metrics, to_monthly
from project_paths import MODELS_DIR, OUTPUTS_DIR

S = 12                                   # yearly cycle in MONTHLY data
m = to_monthly(load_series())
for output_dir in (OUTPUTS_DIR / "metrics", OUTPUTS_DIR / "predictions",
                   OUTPUTS_DIR / "graphs", MODELS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
train, val, test = split(m)
print("monthly points:", len(m), m.index[0].date(), "->", m.index[-1].date())
print("train", len(train), "| val", len(val), "| test", len(test), test.index[0].date(), "->", test.index[-1].date())
print("ADF monthly raw p=%.3f | d=1 p=%.3f | D=1 p=%.3f | d=1,D=1 p=%.3f" % (
    adfuller(m)[1], adfuller(m.diff().dropna())[1], adfuller(m.diff(S).dropna())[1],
    adfuller(m.diff().diff(S).dropna())[1]))

# ---- 1. Parameter selection (small grid because only %d training months) ----
rows = []
for p, q, P, Q, d, D in itertools.product([0, 1, 2], [0, 1, 2], [0, 1], [0, 1], [1], [0, 1]):
    try:
        r = SARIMAX(train, order=(p, d, q), seasonal_order=(P, D, Q, S),
                    trend="t" if D == 0 else "n").fit(disp=False)
        pv = r.append(val, refit=False).get_prediction(start=val.index[0]).predicted_mean
        rows.append({"p": p, "d": d, "q": q, "P": P, "D": D, "Q": Q, "AIC": r.aic, "val_MAE": metrics(val, pv)["MAE"]})
    except Exception:
        pass
grid = pd.DataFrame(rows).sort_values("AIC")
print("\nTop 8 by AIC:\n", grid.head(8).round(2).to_string(index=False))
grid.to_csv(OUTPUTS_DIR / "metrics" / "sarima_grid.csv", index=False)
b = grid.iloc[0]
order, sorder = (int(b.p), int(b.d), int(b.q)), (int(b.P), int(b.D), int(b.Q), S)
trend = "t" if sorder[1] == 0 else "n"
print("\nChosen: SARIMA%s x %s trend=%s" % (order, sorder, trend))

# ---- 2. Final fit on train+val, evaluate on test ----
trval = pd.concat([train, val])
res = SARIMAX(trval, order=order, seasonal_order=sorder, trend=trend).fit(disp=False)
print(res.summary().tables[1])

pred1 = res.append(test, refit=False).get_prediction(start=test.index[0]).predicted_mean   # one-step-ahead
fc = res.get_forecast(len(test))                                                           # multi-step, all 10 months at once
predH, ci = fc.predicted_mean, fc.conf_int()
naive1 = m.shift(1).loc[test.index]                  # last month
snaive = m.shift(S).loc[test.index]                  # same month last year (ignores growth)
def mm(p): return {k: round(v, 3) for k, v in metrics(test, p).items()}
out = {"order": order, "seasonal_order": sorder, "n_train_val_months": len(trval),
       "one_step": mm(pred1), "multi_step_from_Dec2021": mm(predH),
       "naive_last_month": mm(naive1), "seasonal_naive": mm(snaive)}
for k, v in out.items(): print(k, v)
with (OUTPUTS_DIR / "metrics" / "sarima_metrics.json").open("w") as f:
    json.dump(out, f, indent=2, default=str)

lb = acorr_ljungbox(res.resid.iloc[S + 1:], lags=[6], return_df=True)
print("\nLjung-Box lag 6 p-value: %.3f (p<0.05 = leftover autocorrelation)" % lb["lb_pvalue"].iloc[0])

# ---- 3. Save predictions + graphs + model ----
pd.DataFrame({"actual": test, "sarima_one_step": pred1, "sarima_multi_step": predH,
              "lower95": ci.iloc[:, 0], "upper95": ci.iloc[:, 1]}).to_csv(
    OUTPUTS_DIR / "predictions" / "sarima_test_predictions.csv")
G = OUTPUTS_DIR / "graphs"
plt.figure(figsize=(11, 4.5)); plt.plot(trval.iloc[-24:], label="Train/val (last 24 months)")
plt.plot(test, "o-", label="Actual (test)"); plt.plot(pred1, "s--", label="SARIMA one-step"); plt.plot(predH, "^--", label="SARIMA multi-step")
plt.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=.15)
plt.title(f"SARIMA{order}x{sorder} - monthly mean generation (test)"); plt.ylabel("MU/day"); plt.legend()
plt.tight_layout(); plt.savefig(G / "14_sarima_actual_vs_pred.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(res.resid.iloc[S + 1:]); ax[0].axhline(0, color="k", lw=.5); ax[0].set_title("Residuals (train+val)")
ax[1].hist(res.resid.iloc[S + 1:], bins=12); ax[1].set_title("Residual distribution")
plt.tight_layout(); plt.savefig(G / "15_sarima_residuals.png", dpi=150); plt.close()

# future seasonal forecast: refit on ALL 63 months, forecast next 12 months
full = SARIMAX(m, order=order, seasonal_order=sorder, trend=trend).fit(disp=False)
ff = full.get_forecast(12); fci = ff.conf_int()
plt.figure(figsize=(11, 4.5)); plt.plot(m, label="History")
plt.plot(ff.predicted_mean, "--o", label="12-month forecast"); plt.fill_between(fci.index, fci.iloc[:, 0], fci.iloc[:, 1], alpha=.2, label="95% interval")
plt.title("SARIMA seasonal forecast, Nov 2022 - Oct 2023 (monthly mean MU/day)"); plt.legend(); plt.ylabel("MU/day")
plt.tight_layout(); plt.savefig(G / "16_sarima_seasonal_forecast.png", dpi=150); plt.close()
ff.predicted_mean.rename("sarima_forecast").to_csv(
    OUTPUTS_DIR / "predictions" / "sarima_future_12m.csv")
with (MODELS_DIR / "sarima_config.json").open("w") as f:
    json.dump({"order": order, "seasonal_order": sorder, "trend": trend}, f)
full.save(MODELS_DIR / "sarima.pkl", remove_data=True)
print("saved.")
