# =============================================================
# 04_lstm_model.py — LSTM Time Series Forecasting
# Smart City Traffic Forecasting Project
# =============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import os
import math
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TF info logs
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

os.makedirs("outputs/plots",  exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ── Config ────────────────────────────────────────────────────
SEQ_LEN    = 24     # use last 24 hours to predict next hour
BATCH_SIZE = 64
EPOCHS     = 50
LR         = 0.001

# ── Helper: Create Sequences ──────────────────────────────────
def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X), np.array(y)

# ── Helper: Metrics ───────────────────────────────────────────
def get_metrics(actual, predicted):
    mae  = mean_absolute_error(actual, predicted)
    rmse = math.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-9))) * 100
    return mae, rmse, mape

# ── Helper: Build LSTM Model ──────────────────────────────────
def build_lstm(seq_len):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(seq_len, 1)),
        BatchNormalization(),
        Dropout(0.2),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=LR), loss="mse", metrics=["mae"])
    return model

# ── 1. Load Data ──────────────────────────────────────────────
train_df = pd.read_csv("data/train.csv", parse_dates=["DateTime"])
val_df   = pd.read_csv("data/val.csv",   parse_dates=["DateTime"])
test_df  = pd.read_csv("data/test.csv",  parse_dates=["DateTime"])

print("=" * 60)
print("LSTM MODEL — Per Junction")
print("=" * 60)

all_results = {}

for junc_id in sorted(train_df["Junction"].unique()):
    print(f"\n{'─'*50}")
    print(f"  Junction {junc_id}")
    print(f"{'─'*50}")

    # Extract & resample to hourly
    tr = train_df[train_df["Junction"] == junc_id].set_index("DateTime")["Vehicles"].resample("h").mean().ffill()
    va = val_df[val_df["Junction"] == junc_id].set_index("DateTime")["Vehicles"].resample("h").mean().ffill()
    te = test_df[test_df["Junction"] == junc_id].set_index("DateTime")["Vehicles"].resample("h").mean().ffill()

    # Scale
    scaler_j = MinMaxScaler()
    tr_scaled = scaler_j.fit_transform(tr.values.reshape(-1, 1)).flatten()
    va_scaled = scaler_j.transform(va.values.reshape(-1, 1)).flatten()
    te_scaled = scaler_j.transform(te.values.reshape(-1, 1)).flatten()

    joblib.dump(scaler_j, f"outputs/models/lstm_scaler_junction_{junc_id}.pkl")

    # Create sequences
    X_train, y_train = create_sequences(tr_scaled, SEQ_LEN)
    X_val,   y_val   = create_sequences(va_scaled, SEQ_LEN)
    X_test,  y_test  = create_sequences(te_scaled, SEQ_LEN)

    # Reshape for LSTM [samples, timesteps, features]
    X_train = X_train.reshape(-1, SEQ_LEN, 1)
    X_val   = X_val.reshape(-1, SEQ_LEN, 1)
    X_test  = X_test.reshape(-1, SEQ_LEN, 1)

    print(f"  X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")

    # Build model
    model = build_lstm(SEQ_LEN)
    if junc_id == 1:
        model.summary()

    # Callbacks
    checkpoint_path = f"outputs/models/lstm_junction_{junc_id}.keras"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, verbose=1),
        ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True, verbose=0)
    ]

    # Train
    print(f"  Training LSTM for Junction {junc_id}...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # ── Training Loss Curve
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history.history["loss"],     label="Train Loss", color="steelblue")
    ax.plot(history.history["val_loss"], label="Val Loss",   color="tomato")
    ax.set_title(f"LSTM Training Loss — Junction {junc_id}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"outputs/plots/lstm_loss_junction_{junc_id}.png", bbox_inches="tight")
    plt.show()

    # Predict on test set
    y_pred_scaled = model.predict(X_test, verbose=0).flatten()
    y_pred = scaler_j.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_actual = scaler_j.inverse_transform(y_test.reshape(-1, 1)).flatten()

    y_pred   = np.maximum(y_pred, 0)
    mae, rmse, mape = get_metrics(y_actual, y_pred)

    print(f"  MAE : {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAPE: {mape:.2f}%")

    all_results[junc_id] = {"mae": mae, "rmse": rmse, "mape": mape}

    # ── Forecast vs Actual Plot
    test_dates = te.index[SEQ_LEN:]
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(test_dates, y_actual, label="Actual",   color="steelblue", linewidth=1.5)
    ax.plot(test_dates, y_pred,   label="Forecast", color="tomato",    linewidth=1.5, linestyle="--")
    ax.set_title(f"LSTM Forecast vs Actual — Junction {junc_id}\n"
                 f"MAE={mae:.2f}  RMSE={rmse:.2f}  MAPE={mape:.2f}%",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("DateTime")
    ax.set_ylabel("Vehicle Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"outputs/plots/lstm_forecast_junction_{junc_id}.png", bbox_inches="tight")
    plt.show()
    print(f"  Plot saved → outputs/plots/lstm_forecast_junction_{junc_id}.png")

# ── 2. Summary ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("LSTM RESULTS SUMMARY")
print("=" * 60)
summary = pd.DataFrame({
    "Junction": list(all_results.keys()),
    "MAE":      [all_results[j]["mae"]  for j in all_results],
    "RMSE":     [all_results[j]["rmse"] for j in all_results],
    "MAPE (%)": [all_results[j]["mape"] for j in all_results],
})
print(summary.to_string(index=False))
summary.to_csv("outputs/lstm_results.csv", index=False)
print("\n✅ LSTM complete! Results saved to outputs/lstm_results.csv")
