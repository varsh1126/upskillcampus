# =============================================================
# 03_arima_model.py — SARIMA Forecasting per Junction
# Smart City Traffic Forecasting Project
# =============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
import joblib
import os
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math

warnings.filterwarnings("ignore")
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

# ── Helper: ADF Stationarity Test ────────────────────────────
def adf_test(series, junction_id):
    result = adfuller(series.dropna())
    print(f"  Junction {junction_id} — ADF Stat: {result[0]:.4f} | p-value: {result[1]:.4f}", end="")
    print(" ✅ Stationary" if result[1] < 0.05 else " ⚠️  Non-Stationary (differencing needed)")
    return result[1] < 0.05

# ── Helper: Metrics ───────────────────────────────────────────
def get_metrics(actual, predicted):
    mae  = mean_absolute_error(actual, predicted)
    rmse = math.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-9))) * 100
    return mae, rmse, mape

# ── 1. Load Data ──────────────────────────────────────────────
train = pd.read_csv("data/train.csv", parse_dates=["DateTime"])
test  = pd.read_csv("data/test.csv",  parse_dates=["DateTime"])

print("=" * 60)
print("SARIMA MODEL — Per Junction")
print("=" * 60)

all_results = {}

for junc_id in sorted(train["Junction"].unique()):
    print(f"\n{'─'*50}")
    print(f"  Processing Junction {junc_id}")
    print(f"{'─'*50}")

    # Extract hourly series for this junction
    tr = train[train["Junction"] == junc_id].set_index("DateTime")["Vehicles"].resample("h").mean().ffill()
    te = test[test["Junction"] == junc_id].set_index("DateTime")["Vehicles"].resample("h").mean().ffill()

    print(f"  Train length: {len(tr)} | Test length: {len(te)}")

    # Stationarity check
    is_stationary = adf_test(tr, junc_id)
    d = 0 if is_stationary else 1

    # ── SARIMA with seasonal period = 24 (hourly data, daily seasonality)
    # Order: (p, d, q)(P, D, Q, s)
    # Using simple but effective (1,d,1)(1,1,1,24)
    print(f"  Fitting SARIMA(1,{d},1)(1,1,1,24) ...")
    try:
        model = SARIMAX(
            tr,
            order=(1, d, 1),
            seasonal_order=(1, 1, 1, 24),
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        fit = model.fit(disp=False)
        print(f"  AIC: {fit.aic:.2f} | BIC: {fit.bic:.2f}")
    except Exception as e:
        print(f"  SARIMA failed ({e}), falling back to ARIMA(2,{d},2)...")
        from statsmodels.tsa.arima.model import ARIMA
        model = ARIMA(tr, order=(2, d, 2))
        fit   = model.fit()

    # Forecast
    n_forecast = len(te)
    forecast   = fit.forecast(steps=n_forecast)
    forecast   = np.maximum(forecast.values, 0)  # no negative vehicle counts

    actual = te.values[:n_forecast]
    mae, rmse, mape = get_metrics(actual, forecast)

    print(f"  MAE : {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAPE: {mape:.2f}%")

    all_results[junc_id] = {
        "model": fit,
        "forecast": forecast,
        "actual": actual,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "test_index": te.index[:n_forecast]
    }

    # Save model
    joblib.dump(fit, f"outputs/models/sarima_junction_{junc_id}.pkl")
    print(f"  Model saved → outputs/models/sarima_junction_{junc_id}.pkl")

    # ── Plot Forecast vs Actual
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(te.index[:n_forecast], actual,   label="Actual",   color="steelblue", linewidth=1.5)
    ax.plot(te.index[:n_forecast], forecast, label="Forecast", color="tomato",    linewidth=1.5, linestyle="--")
    ax.set_title(f"SARIMA Forecast vs Actual — Junction {junc_id}\n"
                 f"MAE={mae:.2f}  RMSE={rmse:.2f}  MAPE={mape:.2f}%",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("DateTime")
    ax.set_ylabel("Vehicle Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"outputs/plots/sarima_junction_{junc_id}.png", bbox_inches="tight")
    plt.show()
    print(f"  Plot saved → outputs/plots/sarima_junction_{junc_id}.png")

# ── 2. Summary Table ─────────────────────────────────────────
print("\n" + "=" * 60)
print("SARIMA RESULTS SUMMARY")
print("=" * 60)
summary = pd.DataFrame({
    "Junction": list(all_results.keys()),
    "MAE":  [all_results[j]["mae"]  for j in all_results],
    "RMSE": [all_results[j]["rmse"] for j in all_results],
    "MAPE (%)": [all_results[j]["mape"] for j in all_results],
})
print(summary.to_string(index=False))
summary.to_csv("outputs/sarima_results.csv", index=False)
print("\n✅ SARIMA complete! Results saved to outputs/sarima_results.csv")
