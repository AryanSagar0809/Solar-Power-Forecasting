import os, json, random, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

# ---------- 0. Setup ----------
ROOT = os.environ.get("PROJECT_ROOT", ".")
P = lambda *a: os.path.join(ROOT, *a)
SEED, LOOKBACK, EPOCHS, BATCH = 42, 30, 100, 32
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
for d in ("outputs/metrics", "outputs/predictions", "outputs/graphs", "models"):
    os.makedirs(P(d), exist_ok=True)

def metrics(a, p):
    a, p = np.asarray(a, float).ravel(), np.asarray(p, float).ravel()
    return {"MAE": round(float(np.mean(np.abs(a - p))), 3),
            "RMSE": round(float(np.sqrt(np.mean((a - p) ** 2))), 3),
            "MAPE": round(float(np.mean(np.abs((a - p) / a)) * 100), 3)}

# ---------- 1. Data: the model learns CUF; results are converted back to MU/day ----------
df = pd.read_csv(P("dataset/processed/solar_daily_clean.csv"), index_col=0, parse_dates=True)
y, cuf, cap = df["Total"].astype(float), df["CUF"].astype(float), df["Capacity_MW"].astype(float)
to_mu = lambda c, capacity: np.asarray(c) * np.asarray(capacity) * 24 / 1000      # CUF x MW x 24h / 1000 = MU
print("Max |Total - CUF*Capacity*24/1000| =", float(np.abs(y - to_mu(cuf, cap)).max()), "(should be ~0)")
N = len(y); n_val = n_test = 288; n_tr = N - n_val - n_test
print("days:", N, "| train", n_tr, "| val", n_val, "| test", n_test)
print("CUF train max %.3f | test max %.3f (no growth trend, so no extrapolation problem)" % (cuf.iloc[:n_tr].max(), cuf.iloc[n_tr + n_val:].max()))

# ---------- 2. Scale CUF using TRAINING data only ----------
scaler = MinMaxScaler().fit(cuf.iloc[:n_tr].values.reshape(-1, 1))
a = scaler.transform(cuf.values.reshape(-1, 1)).ravel()

def make_xy(start, end):
    X = np.array([a[i - LOOKBACK:i] for i in range(start, end)])[:, :, None]
    return X, a[start:end]
X_tr, y_tr = make_xy(LOOKBACK, n_tr)
X_val, y_val = make_xy(n_tr, n_tr + n_val)
X_te, _ = make_xy(n_tr + n_val, N)
print("X_train", X_tr.shape, "X_val", X_val.shape, "X_test", X_te.shape)

# ---------- 3. Model (same architecture as Phase 7, so only the target changes) ----------
model = Sequential([Input(shape=(LOOKBACK, 1)), LSTM(64), Dropout(0.2), Dense(32, activation="relu"), Dense(1)])
model.compile(optimizer="adam", loss="mse")
es = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
hist = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH,
                 callbacks=[es], verbose=2, shuffle=False)
print("best epoch:", int(np.argmin(hist.history["val_loss"])) + 1, "of", len(hist.history["loss"]))

inv = lambda v: scaler.inverse_transform(np.asarray(v).reshape(-1, 1)).ravel()

# ---------- 4. One-step test predictions, converted to MU/day ----------
t0 = n_tr + n_val
cap_te = cap.iloc[t0:].values
pred1 = to_mu(inv(model.predict(X_te, verbose=0).ravel()), cap_te)
actual = y.iloc[t0:].values
naive = y.shift(1).iloc[t0:].values

# ---------- 5. Recursive horizons (7/15/30 days), rolling origins ----------
def recursive_eval(h):
    origins = list(range(t0, N - h + 1))
    W = np.array([a[t - LOOKBACK:t] for t in origins])
    steps = []
    for _ in range(h):
        p = model.predict(W[:, :, None], verbose=0).ravel()
        steps.append(p); W = np.concatenate([W[:, 1:], p[:, None]], axis=1)
    cuf_pred = inv(np.array(steps).T).reshape(len(origins), h)
    cap_h = np.array([cap.values[t:t + h] for t in origins])
    A = np.array([y.values[t:t + h] for t in origins])
    return metrics(A, to_mu(cuf_pred, cap_h))

out = {"target": "CUF (converted to MU/day)", "lookback": LOOKBACK, "epochs_run": len(hist.history["loss"]),
       "one_step": metrics(actual, pred1), "naive_yesterday": metrics(actual, naive),
       "horizon_7d": recursive_eval(7), "horizon_15d": recursive_eval(15), "horizon_30d": recursive_eval(30)}
for k, v in out.items(): print(k, v)
json.dump(out, open(P("outputs/metrics/lstm_cuf_metrics.json"), "w"), indent=2)
test_idx = y.index[t0:]
pd.DataFrame({"actual": actual, "lstm_cuf_one_step": pred1}, index=test_idx).to_csv(P("outputs/predictions/lstm_cuf_test_predictions.csv"))

# ---------- 6. Graphs ----------
G = lambda f: P("outputs/graphs", f)
plt.figure(figsize=(9, 4)); plt.plot(hist.history["loss"], label="Training loss"); plt.plot(hist.history["val_loss"], label="Validation loss")
plt.title("LSTM (CUF) training and validation loss"); plt.xlabel("Epoch"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(G("25_lstm_cuf_loss.png"), dpi=150); plt.close()
plt.figure(figsize=(11, 4.5)); plt.plot(test_idx, actual, label="Actual"); plt.plot(test_idx, pred1, label="LSTM (CUF) one-step")
plt.title("LSTM trained on CUF: actual vs predicted (test period)"); plt.ylabel("MU/day"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(G("26_lstm_cuf_actual_vs_pred.png"), dpi=150); plt.close()

# ---------- 7. Future 30 days: capacity is ASSUMED constant at its last value ----------
w = a[-LOOKBACK:].copy(); fut = []
for _ in range(30):
    p = model.predict(w[None, :, None], verbose=0)[0, 0]; fut.append(p); w = np.append(w[1:], p)
fdates = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=30, freq="D")
fut_mu = to_mu(inv(fut), cap.iloc[-1])
pd.Series(fut_mu, index=fdates, name="lstm_cuf_forecast").to_csv(P("outputs/predictions/lstm_cuf_future_30d.csv"))
plt.figure(figsize=(11, 4.5)); plt.plot(y.iloc[-90:], label="Last 90 days"); plt.plot(fdates, fut_mu, "--o", ms=3, label="LSTM (CUF) 30-day forecast")
plt.title("LSTM (CUF) 30-day forecast (capacity held at last known value)"); plt.ylabel("MU/day"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(G("27_lstm_cuf_forecast_30d.png"), dpi=150); plt.close()

# ---------- 8. Save ----------
model.save(P("models/lstm_cuf_model.keras"))
joblib.dump(scaler, P("models/scaler_cuf.pkl"))
json.dump({"lookback": LOOKBACK, "n_train": n_tr, "target": "CUF"}, open(P("models/lstm_cuf_config.json"), "w"))
print("saved: models/lstm_cuf_model.keras, scaler_cuf.pkl, graphs 25-27, metrics, predictions")
