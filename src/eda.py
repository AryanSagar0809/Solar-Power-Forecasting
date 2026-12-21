import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from project_paths import OUTPUTS_DIR, PROCESSED_SOLAR

df = pd.read_csv(PROCESSED_SOLAR, index_col="Date", parse_dates=True).asfreq("D")
G = OUTPUTS_DIR / "graphs"
G.mkdir(parents=True, exist_ok=True)
sns.set_style("whitegrid")
def save(name):
    plt.tight_layout(); plt.savefig(G / name, dpi=150); plt.close(); print("saved", name)

# 1. generation over time
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(df["Total"], lw=.8); ax[0].set_ylabel("Total (MU/day)"); ax[0].set_title("Daily solar generation in India")
ax[1].plot(df["CUF"], lw=.8, color="darkorange"); ax[1].set_ylabel("CUF"); ax[1].set_title("Capacity-normalised (CUF)")
save("01_generation_over_time.png")

# 2. monthly average (CUF removes the capacity-growth effect)
m = df.groupby("Month")[["Total", "CUF"]].mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
m["Total"].plot.bar(ax=ax[0], color="steelblue", title="Average Total by month (mixed with growth)")
m["CUF"].plot.bar(ax=ax[1], color="darkorange", title="Average CUF by month (seasonal effect)")
save("02_monthly_average.png")

# 3. yearly (2017 = Aug-Dec, 2022 = Jan-Oct only)
y = df.groupby("Year")["Total"].agg(["mean", "count"])
ax = y["mean"].plot.bar(figsize=(7, 4), color="seagreen", title="Mean daily generation by year (2017 and 2022 partial)")
ax.set_ylabel("MU/day"); save("03_yearly_generation.png")

# 4. seasonal (Indian seasons)
season = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer", 5: "Summer",
          6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Post-monsoon", 11: "Post-monsoon"}
df["Season"] = df["Month"].map(season)
order = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
plt.figure(figsize=(7, 4)); sns.boxplot(data=df, x="Season", y="CUF", order=order)
plt.title("CUF by season"); save("04_seasonal_generation.png")

# 5. distribution
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df["Total"], kde=True, ax=ax[0]); sns.histplot(df["CUF"], kde=True, ax=ax[1], color="darkorange")
save("05_distribution.png")

# 6. rolling mean / std
plt.figure(figsize=(12, 4)); plt.plot(df["Total"], alpha=.4, label="Daily")
plt.plot(df["Total"].rolling(30).mean(), label="30-day mean"); plt.plot(df["Total"].rolling(30).std(), label="30-day std")
plt.legend(); plt.title("Rolling mean and std"); save("06_rolling_stats.png")

# 7. trend (365-day rolling mean + linear fit)
x = np.arange(len(df)); k, b = np.polyfit(x, df["Total"], 1)
plt.figure(figsize=(12, 4)); plt.plot(df["Total"], alpha=.4)
plt.plot(df["Total"].rolling(365, center=True).mean(), color="red", label="365-day mean")
plt.plot(df.index, k * x + b, "--", color="black", label=f"linear trend ({k*365:.0f} MU/day per year)")
plt.legend(); plt.title("Trend"); save("07_trend.png"); print("Trend: +%.1f MU/day per year" % (k * 365))

# 8. decomposition (yearly period on Total)
dec = seasonal_decompose(df["Total"], model="additive", period=365)
dec.plot().set_size_inches(12, 8); save("08_decomposition.png")

# 9/10. ACF and PACF: raw and first-differenced
for name, s in [("Total", df["Total"]), ("Total_diff1", df["Total"].diff().dropna())]:
    plot_acf(s, lags=60, title=f"ACF - {name}"); save(f"09_acf_{name}.png")
    plot_pacf(s, lags=40, method="ywm", title=f"PACF - {name}"); save(f"10_pacf_{name}.png")

# extra: weekly pattern check (needed to choose seasonal period s)
detr = df["CUF"] - df["CUF"].rolling(7, center=True).mean()
print("\nMean CUF deviation by day of week (0=Mon):\n", detr.groupby(df.index.dayofweek).mean().round(4))
print("\nCorrelation Total vs Month-of-year profile / CUF by season:\n", df.groupby("Season")["CUF"].mean().reindex(order).round(3))
print("\nMonthly mean CUF:\n", m["CUF"].round(3).to_string())
