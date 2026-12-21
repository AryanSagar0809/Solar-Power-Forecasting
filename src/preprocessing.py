import pandas as pd
import numpy as np
from project_paths import RAW_CAPACITY, RAW_SOLAR, PROCESSED_SOLAR

# ---- 1. Solar generation (daily, MU = million units = GWh) ----
df = pd.read_csv(RAW_SOLAR)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").drop_duplicates("Date").set_index("Date")
df = df.asfreq("D")                       # enforce daily frequency (no gaps found, so nothing is invented)
print("Rows:", len(df), "| range:", df.index.min().date(), "->", df.index.max().date())
print("Missing values after asfreq:", int(df.isna().sum().sum()))

# ---- 2. Installed solar capacity (MW), cleaned ----
cap = pd.read_csv(RAW_CAPACITY)
cap = cap.rename(columns={cap.columns[0]: "Date"})[["Date", "Solar"]].dropna(how="all")
cap["Date"] = pd.to_datetime(cap["Date"], format="%d-%b-%y")
# the source file has 2 mistyped years (Aug-18 and the last Oct-21 are out of order): add 1 year if date goes backwards
fix = cap["Date"] < cap["Date"].cummax().shift(1)
print("Capacity dates fixed:", cap.loc[fix, "Date"].dt.strftime("%d-%b-%y").tolist())
cap.loc[fix, "Date"] += pd.DateOffset(years=1)
cap = cap.sort_values("Date").set_index("Date")["Solar"]
assert cap.index.is_monotonic_increasing and cap.index.is_unique

# daily capacity by time-interpolation between the reported month-end values
daily_idx = df.index
cap_daily = (cap.reindex(cap.index.union(daily_idx)).interpolate("time").reindex(daily_idx))
df["Capacity_MW"] = cap_daily

# ---- 3. Capacity-normalised target (average MW produced / installed MW) ----
# 1 MU = 1 GWh = 1000 MWh -> average MW over the day = MU * 1000 / 24
df["CUF"] = (df["Total"] * 1000 / 24) / df["Capacity_MW"]

# ---- 4. Calendar features (for EDA only) ----
df["Year"], df["Month"], df["DayOfWeek"] = df.index.year, df.index.month, df.index.dayofweek

print("\nCUF summary (should be roughly 0.1 - 0.3):")
print(df["CUF"].describe().round(3))
PROCESSED_SOLAR.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(PROCESSED_SOLAR)
print("\nSaved ->", PROCESSED_SOLAR, df.shape)
print(df.head(3)); print(df.tail(3))
