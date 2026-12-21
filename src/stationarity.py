import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from statsmodels.tsa.stattools import adfuller, kpss
from project_paths import OUTPUTS_DIR, PROCESSED_SOLAR

df = pd.read_csv(PROCESSED_SOLAR, index_col="Date", parse_dates=True).asfreq("D")
series = {
    "Total (raw)":            df["Total"],
    "Total diff d=1":         df["Total"].diff(),
    "Total diff d=2":         df["Total"].diff().diff(),
    "Total seasonal D=7":     df["Total"].diff(7),
    "Total seasonal D=365":   df["Total"].diff(365),
    "CUF (raw)":              df["CUF"],
    "CUF diff d=1":           df["CUF"].diff(),
    "CUF seasonal D=365":     df["CUF"].diff(365),
}
rows = []
for name, s in series.items():
    s = s.dropna()
    stat, p, lags, n, crit, _ = adfuller(s, autolag="AIC")
    rows.append({"series": name, "ADF_stat": round(stat, 3), "p_value": round(p, 4),
                 "lags_used": lags, "n_obs": n, "stationary(p<0.05)": p < 0.05})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
metrics_dir = OUTPUTS_DIR / "metrics"
metrics_dir.mkdir(parents=True, exist_ok=True)
res.to_csv(metrics_dir / "adf_results.csv", index=False)
