import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from project_paths import PROCESSED_SOLAR

TARGET = "Total"

def load_series():
    df = pd.read_csv(PROCESSED_SOLAR, index_col="Date", parse_dates=True).asfreq("D")
    return df[TARGET].astype(float)

def to_monthly(s):
    return s.resample("MS").mean()

def split(s, train=0.70, val=0.15):
    """Chronological split. No shuffling."""
    n = len(s); a = int(n * train); b = int(n * (train + val))
    return s.iloc[:a], s.iloc[a:b], s.iloc[b:]

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAPE_%": float(np.mean(np.abs((y - p) / y)) * 100)}
