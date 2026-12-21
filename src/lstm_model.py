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
SEED, LOOKBACK, EPOCHS, BATCH = 42, 30, 100, 32
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
for d in ("outputs/metrics", "outputs/predictions", "outputs/graphs", "models"):
    os.makedirs(d, exist_ok=True)

def metrics(a, p):
    a, p = np.asarray(a, float).ravel(), np.asarray(p, float).ravel()
    return {"MAE": round(float(np.mean(np.abs(a - p))), 3),
            "RMSE": round(float(np.sqrt(np.mean((a - p) ** 2))), 3),
            "MAPE": round(float(np.mean(np.abs((a - p) / a)) * 100), 3)}

# ---------- 1. Data + same chronological split as ARIMA (1342 / 288 / 288 days) ----------
y = pd.read_csv("dataset/processed/solar_daily_clean.csv", index_col=0, parse_dates=True)["Total"]
N = len(y); n_val = n_test = 288; n_tr = N - n_val - n_test
print("days:", N, "| train", n_tr, "| val", n_val, "| test", n_test)
print("test period:", y.index[n_tr + n_val].date(), "->", y.index[-1].date())

# ---------- 2. Scale: fit ONLY on training data (no leakage) ----------
scaler = MinMaxScaler()
scaler.fit(y.iloc[:n_tr].values.reshape(-1, 1))
a = scaler.transform(y.values.reshape(-1, 1)).ravel()   # val/test can go outside 0-1 (growth trend)

# ---------- 3. Sliding windows: X=(samples, LOOKBACK, 1), target = next day ----------
def make_xy(start, end):
    X = np.array([a[i - LOOKBACK:i] for i in range(start, end)])[:, :, None]
    return X, a[start:end]
X_tr, y_tr = make_xy(LOOKBACK, n_tr)
X_val, y_val = make_xy(n_tr, n_tr + n_val)
X_te, y_te = make_xy(n_tr + n_val, N)
print("X_train", X_tr.shape, "X_val", X_val.shape, "X_test", X_te.shape)

# ---------- 4. Model ----------
model = Sequential([
    Input(shape=(LOOKBACK, 1)),
    LSTM(64),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1),
])
model.compile(optimizer="adam", loss="mse")
model.summary()
es = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
hist = model.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                 epochs=EPOCHS, batch_size=BATCH, callbacks=[es], verbose=2, shuffle=False)
print("best epoch:", int(np.argmin(hist.history["val_loss"])) + 1, "of", len(hist.history["loss"]))

# ---------- 5. One-step-ahead test predictions (real past 30 days each time) ----------
inv = lambda v: scaler.inverse_transform(np.asarray(v).reshape(-1, 1)).ravel()
pred1 = inv(model.predict(X_te, verbose=0).ravel())
actual = y.iloc[n_tr + n_val:].values
test_idx = y.index[n_tr + n_val:]
naive = y.shift(1).iloc[n_tr + n_val:].values

# ---------- 6. Multi-step (recursive) at 7/15/30 days, rolling origins over the test period ----------
def recursive_eval(h):
    origins = list(range(n_tr + n_val, N - h + 1))
    W = np.array([a[t - LOOKBACK:t] for t in origins])
    preds = []
    for _ in range(h):
        p = model.predict(W[:, :, None], verbose=0).ravel()
        preds.append(p)
        W = np.concatenate([W[:, 1:], p[:, None]], axis=1)
    P = inv(np.array(preds).T)                       # (origins*h) flattened
    A = np.array([y.values[t:t + h] for t in origins]).ravel()
    return metrics(A, P)

out = {"lookback": LOOKBACK, "epochs_run": len(hist.history["loss"]),
       "one_step": metrics(actual, pred1), "naive_yesterday": metrics(actual, naive),
       "horizon_7d": recursive_eval(7), "horizon_15d": recursive_eval(15), "horizon_30d": recursive_eval(30)}
for k, v in out.items(): print(k, v)
json.dump(out, open("outputs/metrics/lstm_metrics.json", "w"), indent=2)

pd.DataFrame({"actual": actual, "lstm_one_step": pred1}, index=test_idx).to_csv("outputs/predictions/lstm_test_predictions.csv")

# ---------- 7. Graphs ----------
G = "outputs/graphs/"
plt.figure(figsize=(9, 4)); plt.plot(hist.history["loss"], label="Training loss"); plt.plot(hist.history["val_loss"], label="Validation loss")
plt.title("LSTM training and validation loss (MSE, scaled)"); plt.xlabel("Epoch"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(G + "17_lstm_loss.png", dpi=150); plt.close()

plt.figure(figsize=(11, 4.5)); plt.plot(test_idx, actual, label="Actual"); plt.plot(test_idx, pred1, label="LSTM one-step")
plt.title("LSTM: actual vs predicted (test period)"); plt.ylabel("MU/day"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(G + "18_lstm_actual_vs_pred.png", dpi=150); plt.close()

# ---------- 8. Future 30-day forecast (recursive from last 30 real days) ----------
w = a[-LOOKBACK:].copy(); fut = []
for _ in range(30):
    p = model.predict(w[None, :, None], verbose=0)[0, 0]
    fut.append(p); w = np.append(w[1:], p)
fut = inv(fut)
fdates = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=30, freq="D")
pd.Series(fut, index=fdates, name="lstm_forecast").to_csv("outputs/predictions/lstm_future_30d.csv")
plt.figure(figsize=(11, 4.5)); plt.plot(y.iloc[-90:], label="Last 90 days"); plt.plot(fdates, fut, "--o", ms=3, label="LSTM 30-day forecast")
plt.title("LSTM 30-day future forecast (recursive)"); plt.ylabel("MU/day"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(G + "19_lstm_forecast_30d.png", dpi=150); plt.close()

# ---------- 9. Save model + scaler ----------
model.save("models/lstm_model.keras")
joblib.dump(scaler, "models/scaler.pkl")
json.dump({"lookback": LOOKBACK, "n_train": n_tr}, open("models/lstm_config.json", "w"))
print("saved: models/lstm_model.keras, models/scaler.pkl, graphs 17-19, metrics, predictions")
