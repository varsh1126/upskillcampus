# =============================================================
# 06_visualizations.py — Final Visualizations (Separate Figures)
# Smart City Traffic Forecasting Project
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os

os.makedirs("outputs/plots", exist_ok=True)
sns.set_theme(style="darkgrid")
plt.rcParams["figure.dpi"] = 120

# ── 1. Load Data ──────────────────────────────────────────────
# Use processed.csv (from 02_preprocessing.py) since it includes IsHoliday
data_path = "data/processed.csv" if os.path.exists("data/processed.csv") else "data/traffic_features.csv"
df = pd.read_csv(data_path, parse_dates=["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)
print(f"Loaded: {data_path}")

JUNCTION_COLORS = {1: "#2196F3", 2: "#FF5722", 3: "#4CAF50", 4: "#9C27B0"}


# ── A. Traffic Volume Over Time ──────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
for junc_id in range(1, 5):
    subset = df[df["Junction"] == junc_id]
    ax.plot(subset["DateTime"], subset["Vehicles"],
            label=f"Junction {junc_id}", alpha=0.75, linewidth=0.9,
            color=JUNCTION_COLORS[junc_id])
ax.set_title("A. Traffic Volume Over Time", fontsize=14, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Vehicle Count")
ax.legend(ncol=4, loc="upper right")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
plt.tight_layout()
plt.savefig("outputs/plots/11A_traffic_over_time.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/11A_traffic_over_time.png")


# ── B. Average Hourly Pattern ────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
hourly = df.groupby(["Junction", "Hour"])["Vehicles"].mean().reset_index()
for junc_id in range(1, 5):
    data = hourly[hourly["Junction"] == junc_id]
    ax.plot(data["Hour"], data["Vehicles"], marker="o", markersize=4,
            label=f"Junction {junc_id}", color=JUNCTION_COLORS[junc_id], linewidth=2)
ax.set_title("B. Average Hourly Traffic Pattern", fontsize=14, fontweight="bold")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Avg Vehicles")
ax.set_xticks(range(0, 24, 2))
ax.legend()
plt.tight_layout()
plt.savefig("outputs/plots/11B_avg_hourly_pattern.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/11B_avg_hourly_pattern.png")


# ── C. Average Traffic by Day of Week ────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
dow  = df.groupby("DayOfWeek")["Vehicles"].mean()
bar_colors = [JUNCTION_COLORS[1]] * 5 + ["#FF5722"] * 2
ax.bar(days, dow.values, color=bar_colors, edgecolor="white")
ax.set_title("C. Average Traffic by Day of Week", fontsize=14, fontweight="bold")
ax.set_xlabel("Day")
ax.set_ylabel("Avg Vehicles")
plt.tight_layout()
plt.savefig("outputs/plots/11C_avg_by_day_of_week.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/11C_avg_by_day_of_week.png")


# ── D. Monthly Average Traffic ───────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
monthly = df.groupby([df["DateTime"].dt.to_period("M"), "Junction"])["Vehicles"].mean().reset_index()
monthly["DateTime"] = monthly["DateTime"].dt.to_timestamp()
for junc_id in range(1, 5):
    data = monthly[monthly["Junction"] == junc_id]
    ax.plot(data["DateTime"], data["Vehicles"],
            marker="o", markersize=4, label=f"Junction {junc_id}",
            color=JUNCTION_COLORS[junc_id], linewidth=2)
ax.set_title("D. Monthly Average Traffic", fontsize=14, fontweight="bold")
ax.set_xlabel("Month")
ax.set_ylabel("Avg Vehicles")
ax.legend()
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
plt.tight_layout()
plt.savefig("outputs/plots/11D_monthly_avg_traffic.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/11D_monthly_avg_traffic.png")


# ── E. Vehicle Count Distribution (Violin) per Junction ──────
fig, ax = plt.subplots(figsize=(8, 5))
sns.violinplot(data=df, x="Junction", y="Vehicles", hue="Junction",
               palette=list(JUNCTION_COLORS.values()), legend=False, ax=ax, inner="box")
ax.set_title("E. Vehicle Count Distribution per Junction", fontsize=14, fontweight="bold")
ax.set_xlabel("Junction")
ax.set_ylabel("Vehicle Count")
plt.tight_layout()
plt.savefig("outputs/plots/11E_distribution_violin.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/11E_distribution_violin.png")


# ── F. Correlation Heatmap ────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
cols = ["Vehicles", "Hour", "DayOfWeek", "Month", "IsWeekend"]
if "IsHoliday" in df.columns:
    cols.append("IsHoliday")
corr = df[cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, square=True)
ax.set_title("F. Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/plots/11F_correlation_heatmap.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/11F_correlation_heatmap.png")


# ── G. Avg Traffic Heatmap — Hour vs Day of Week ─────────────
fig, ax = plt.subplots(figsize=(12, 8))
pivot = df.pivot_table(values="Vehicles", index="Hour", columns="DayOfWeek", aggfunc="mean")
pivot.columns = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
sns.heatmap(pivot, cmap="YlOrRd", ax=ax, linewidths=0.3, annot=False, cbar=True)
ax.set_title("G. Avg Traffic Heatmap - Hour vs Day of Week (All Junctions)",
              fontsize=14, fontweight="bold")
ax.set_xlabel("Day of Week")
ax.set_ylabel("Hour of Day")
plt.tight_layout()
plt.savefig("outputs/plots/11G_heatmap_hour_vs_day.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/11G_heatmap_hour_vs_day.png")


# ── 2. Peak Traffic Analysis ─────────────────────────────────
print("\n" + "=" * 50)
print("PEAK TRAFFIC ANALYSIS")
print("=" * 50)

for junc_id in range(1, 5):
    jdf = df[df["Junction"] == junc_id]
    peak_hour = jdf.groupby("Hour")["Vehicles"].mean().idxmax()
    peak_day  = jdf.groupby("DayOfWeek")["Vehicles"].mean().idxmax()
    peak_day_name = ["Monday", "Tuesday", "Wednesday", "Thursday",
                     "Friday", "Saturday", "Sunday"][peak_day]
    max_count = jdf["Vehicles"].max()
    print(f"  Junction {junc_id}: Peak Hour={peak_hour:02d}:00 | "
          f"Peak Day={peak_day_name} | Max Count={max_count}")


# ── 3. Holiday vs Non-Holiday — Separate Figure per Junction ─
if "IsHoliday" in df.columns:
    for junc_id in range(1, 5):
        fig, ax = plt.subplots(figsize=(6, 5))
        data = df[df["Junction"] == junc_id]
        sns.boxplot(data=data, x="IsHoliday", y="Vehicles",
                    hue="IsHoliday", palette=["steelblue", "tomato"],
                    legend=False, ax=ax)
        ax.set_title(f"Holiday vs Non-Holiday Traffic - Junction {junc_id}",
                      fontsize=13, fontweight="bold")
        ax.set_xlabel("")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Non-Holiday", "Holiday"])
        ax.set_ylabel("Vehicle Count")
        plt.tight_layout()
        plt.savefig(f"outputs/plots/12_holiday_junction_{junc_id}.png", bbox_inches="tight")
        plt.show()
        print(f"Saved: outputs/plots/12_holiday_junction_{junc_id}.png")

print("\nAll visualizations complete!")
print("Check outputs/plots/ for all saved figures (11A-11G, 12_holiday_junction_1-4).")