# =============================================================
# 02_preprocessing.py — Data Preprocessing & Feature Engineering
# Smart City Traffic Forecasting Project
# =============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

os.makedirs("outputs/models", exist_ok=True)

# ── 1. Load Feature-Enriched Data ────────────────────────────
df = pd.read_csv("data/traffic_features.csv", parse_dates=["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)

print("=" * 60)
print("PREPROCESSING")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"Date range: {df['DateTime'].min()} → {df['DateTime'].max()}")
print(f"Junctions: {sorted(df['Junction'].unique())}")

# ── 2. Check & Handle Missing Values ─────────────────────────
print(f"\nMissing values before:\n{df.isnull().sum()}")

# Fill missing vehicle counts with forward fill then backward fill
df["Vehicles"] = df["Vehicles"].ffill().bfill()
print(f"\nMissing values after:\n{df.isnull().sum()}")

# ── 3. Holiday / Special Occasion Flag ───────────────────────
# Known Indian public holidays (common dates) — extend as needed
holidays = [
    "01-01",  # New Year's Day
    "01-14",  # Makar Sankranti / Pongal
    "01-26",  # Republic Day
    "03-08",  # Holi (approx)
    "04-14",  # Ambedkar Jayanti
    "04-21",  # Good Friday (approx)
    "05-01",  # Labour Day
    "06-21",  # Eid (approx)
    "08-15",  # Independence Day
    "09-07",  # Ganesh Chaturthi (approx)
    "10-02",  # Gandhi Jayanti
    "10-24",  # Dussehra (approx)
    "11-01",  # Diwali Day 1 (approx)
    "11-02",  # Diwali Day 2 (approx)
    "11-12",  # Guru Nanak Jayanti (approx)
    "12-25",  # Christmas
]

df["MonthDay"] = df["DateTime"].dt.strftime("%m-%d")
df["IsHoliday"] = df["MonthDay"].isin(holidays).astype(int)
df.drop(columns=["MonthDay"], inplace=True)

holiday_traffic = df.groupby("IsHoliday")["Vehicles"].mean()
print(f"\nAverage vehicles — Regular: {holiday_traffic[0]:.1f} | Holiday: {holiday_traffic[1]:.1f}")

# ── 4. Add Lag & Rolling Features ────────────────────────────
# For each junction separately to avoid data leakage between junctions
processed_junctions = []

for junc_id in sorted(df["Junction"].unique()):
    jdf = df[df["Junction"] == junc_id].copy().sort_values("DateTime")

    # Lag features (1hr, 2hr, 24hr ago)
    jdf["Lag_1"]  = jdf["Vehicles"].shift(1)
    jdf["Lag_2"]  = jdf["Vehicles"].shift(2)
    jdf["Lag_24"] = jdf["Vehicles"].shift(24)

    # Rolling statistics (last 3 hours, last 24 hours)
    jdf["RollMean_3"]  = jdf["Vehicles"].shift(1).rolling(window=3).mean()
    jdf["RollMean_24"] = jdf["Vehicles"].shift(1).rolling(window=24).mean()
    jdf["RollStd_3"]   = jdf["Vehicles"].shift(1).rolling(window=3).std()

    # Drop rows with NaN introduced by lag/rolling
    jdf.dropna(inplace=True)
    processed_junctions.append(jdf)

df_processed = pd.concat(processed_junctions).sort_values(["DateTime", "Junction"]).reset_index(drop=True)

print(f"\nShape after lag/rolling features: {df_processed.shape}")
print(f"Columns: {list(df_processed.columns)}")

# ── 5. Encode Cyclical Features ───────────────────────────────
# Hour, DayOfWeek, Month are cyclical — encode with sin/cos
for col, max_val in [("Hour", 24), ("DayOfWeek", 7), ("Month", 12)]:
    df_processed[f"{col}_sin"] = np.sin(2 * np.pi * df_processed[col] / max_val)
    df_processed[f"{col}_cos"] = np.cos(2 * np.pi * df_processed[col] / max_val)

print("\nCyclical encoding done for Hour, DayOfWeek, Month.")

# ── 6. Train / Validation / Test Split (70 / 15 / 15) ─────────
df_processed = df_processed.sort_values("DateTime").reset_index(drop=True)
n = len(df_processed)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)

train = df_processed.iloc[:train_end].copy()
val   = df_processed.iloc[train_end:val_end].copy()
test  = df_processed.iloc[val_end:].copy()

print(f"\nTrain size : {len(train):,} rows ({train['DateTime'].min().date()} → {train['DateTime'].max().date()})")
print(f"Val size   : {len(val):,} rows ({val['DateTime'].min().date()} → {val['DateTime'].max().date()})")
print(f"Test size  : {len(test):,} rows ({test['DateTime'].min().date()} → {test['DateTime'].max().date()})")

# ── 7. Scale Vehicle Counts ───────────────────────────────────
scaler = MinMaxScaler(feature_range=(0, 1))
train["Vehicles_scaled"] = scaler.fit_transform(train[["Vehicles"]])
val["Vehicles_scaled"]   = scaler.transform(val[["Vehicles"]])
test["Vehicles_scaled"]  = scaler.transform(test[["Vehicles"]])

joblib.dump(scaler, "outputs/models/scaler.pkl")
print("\nScaler fitted and saved to outputs/models/scaler.pkl")

# ── 8. Save Processed Splits ─────────────────────────────────
train.to_csv("data/train.csv", index=False)
val.to_csv("data/val.csv",     index=False)
test.to_csv("data/test.csv",   index=False)
df_processed.to_csv("data/processed.csv", index=False)

print("\n✅ Preprocessing Complete!")
print("   data/train.csv, data/val.csv, data/test.csv saved.")
