# =============================================================
# 01_eda.py — Exploratory Data Analysis
# Smart City Traffic Forecasting Project
# =============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── Setup ────────────────────────────────────────────────────
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

sns.set_theme(style="darkgrid")
plt.rcParams["figure.dpi"] = 120

# ── 1. Load Data ─────────────────────────────────────────────
# NOTE: DateTime format in this dataset is DD-MM-YYYY HH:MM
df = pd.read_csv("data/traffic.csv")
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape          : {df.shape}")
print(f"Columns        : {list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nBasic Statistics:\n{df.describe()}")

# ── 2. Parse DateTime ─────────────────────────────────────────
df["DateTime"] = pd.to_datetime(df["DateTime"], dayfirst=True)
df = df.sort_values("DateTime").reset_index(drop=True)

# ── 3. Feature Extraction ─────────────────────────────────────
df["Year"]       = df["DateTime"].dt.year
df["Month"]      = df["DateTime"].dt.month
df["Day"]        = df["DateTime"].dt.day
df["Hour"]       = df["DateTime"].dt.hour
df["DayOfWeek"]  = df["DateTime"].dt.dayofweek   # 0=Mon … 6=Sun
df["WeekOfYear"] = df["DateTime"].dt.isocalendar().week.astype(int)
df["IsWeekend"]  = df["DayOfWeek"].isin([5, 6]).astype(int)

print("\n\nAfter feature extraction:")
print(df.head())

# ── 4. Vehicle Count Distribution per Junction ────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("Vehicle Count Distribution per Junction", fontsize=16, fontweight="bold")

for i, ax in enumerate(axes.flatten(), start=1):
    data = df[df["Junction"] == i]["Vehicles"]
    ax.hist(data, bins=40, color=sns.color_palette("tab10")[i - 1], edgecolor="white", alpha=0.85)
    ax.set_title(f"Junction {i}", fontsize=13)
    ax.set_xlabel("Vehicle Count")
    ax.set_ylabel("Frequency")
    stats_text = f"Mean: {data.mean():.1f}\nStd: {data.std():.1f}\nMax: {data.max()}"
    ax.text(0.98, 0.95, stats_text, transform=ax.transAxes,
            fontsize=9, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.6))

plt.tight_layout()
plt.savefig("outputs/plots/01_distribution_per_junction.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/01_distribution_per_junction.png")

# ── 5. Traffic Over Time (All Junctions) ─────────────────────
fig, ax = plt.subplots(figsize=(16, 5))
colors = sns.color_palette("tab10", 4)
for i in range(1, 5):
    subset = df[df["Junction"] == i]
    ax.plot(subset["DateTime"], subset["Vehicles"],
            label=f"Junction {i}", alpha=0.7, linewidth=0.8, color=colors[i - 1])
ax.set_title("Traffic Volume Over Time — All Junctions", fontsize=15, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Vehicle Count")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/plots/02_traffic_over_time.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/02_traffic_over_time.png")

# ── 6. Average Hourly Traffic per Junction ───────────────────
hourly = df.groupby(["Junction", "Hour"])["Vehicles"].mean().reset_index()

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("Average Hourly Traffic Pattern per Junction", fontsize=16, fontweight="bold")

for i, ax in enumerate(axes.flatten(), start=1):
    data = hourly[hourly["Junction"] == i]
    ax.plot(data["Hour"], data["Vehicles"], marker="o",
            color=sns.color_palette("tab10")[i - 1], linewidth=2, markersize=5)
    ax.fill_between(data["Hour"], data["Vehicles"], alpha=0.2,
                    color=sns.color_palette("tab10")[i - 1])
    ax.set_title(f"Junction {i}", fontsize=13)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Avg Vehicles")
    ax.set_xticks(range(0, 24))

plt.tight_layout()
plt.savefig("outputs/plots/03_hourly_pattern.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/03_hourly_pattern.png")

# ── 7. Weekday vs Weekend Comparison ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Weekday vs Weekend Traffic Comparison", fontsize=15, fontweight="bold")

day_avg = df.groupby(["Junction", "IsWeekend"])["Vehicles"].mean().reset_index()
day_avg["Type"] = day_avg["IsWeekend"].map({0: "Weekday", 1: "Weekend"})

sns.barplot(data=day_avg, x="Junction", y="Vehicles", hue="Type",
            palette=["steelblue", "tomato"], ax=axes[0])
axes[0].set_title("Average Traffic: Weekday vs Weekend")
axes[0].set_xlabel("Junction")
axes[0].set_ylabel("Avg Vehicle Count")

dow_avg = df.groupby("DayOfWeek")["Vehicles"].mean()
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
bar_colors = ["steelblue"] * 5 + ["tomato"] * 2
axes[1].bar(days, dow_avg.values, color=bar_colors, edgecolor="white")
axes[1].set_title("Average Traffic by Day of Week")
axes[1].set_xlabel("Day")
axes[1].set_ylabel("Avg Vehicle Count")

plt.tight_layout()
plt.savefig("outputs/plots/04_weekday_vs_weekend.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/04_weekday_vs_weekend.png")

# ── 8. Monthly Traffic Trend ──────────────────────────────────
monthly = df.groupby(["Year", "Month", "Junction"])["Vehicles"].mean().reset_index()
monthly["Period"] = pd.to_datetime(monthly[["Year", "Month"]].assign(DAY=1))

fig, ax = plt.subplots(figsize=(15, 5))
for i in range(1, 5):
    data = monthly[monthly["Junction"] == i]
    ax.plot(data["Period"], data["Vehicles"], marker="o",
            label=f"Junction {i}", linewidth=2)
ax.set_title("Monthly Average Traffic per Junction", fontsize=15, fontweight="bold")
ax.set_xlabel("Month")
ax.set_ylabel("Avg Vehicle Count")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/plots/05_monthly_trend.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/05_monthly_trend.png")

# ── 9. Correlation Heatmap ────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
corr_cols = ["Vehicles", "Hour", "DayOfWeek", "Month", "IsWeekend", "WeekOfYear"]
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, square=True)
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/plots/06_correlation_heatmap.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/06_correlation_heatmap.png")

# ── 10. Boxplot: Traffic by Hour ──────────────────────────────
fig, ax = plt.subplots(figsize=(16, 5))
sns.boxplot(data=df, x="Hour", y="Vehicles", hue="Hour", palette="coolwarm", legend=False, ax=ax)
ax.set_title("Traffic Distribution by Hour of Day (All Junctions)", fontsize=14, fontweight="bold")
ax.set_xlabel("Hour")
ax.set_ylabel("Vehicle Count")
plt.tight_layout()
plt.savefig("outputs/plots/07_boxplot_by_hour.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/07_boxplot_by_hour.png")

print("\n✅ EDA Complete! All plots saved to outputs/plots/")
df.to_csv("data/traffic_features.csv", index=False)
print("✅ Feature-enriched dataset saved to data/traffic_features.csv")
