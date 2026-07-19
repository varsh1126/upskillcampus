# =============================================================
# 05_evaluation.py — Model Evaluation & Comparison
# Smart City Traffic Forecasting Project
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs/plots", exist_ok=True)
sns.set_theme(style="darkgrid")

# ── 1. Load Results ───────────────────────────────────────────
sarima_df = pd.read_csv("outputs/sarima_results.csv")
lstm_df   = pd.read_csv("outputs/lstm_results.csv")

sarima_df["Model"] = "SARIMA"
lstm_df["Model"]   = "LSTM"

results = pd.concat([sarima_df, lstm_df], ignore_index=True)
results.columns = [c.replace(" ", "_") for c in results.columns]

print("=" * 60)
print("MODEL COMPARISON REPORT")
print("=" * 60)
print(results.to_string(index=False))

# ── 2. Best Model per Junction ────────────────────────────────
print("\n" + "=" * 60)
print("BEST MODEL PER JUNCTION (by RMSE)")
print("=" * 60)
best = results.loc[results.groupby("Junction")["RMSE"].idxmin()]
print(best[["Junction", "Model", "MAE", "RMSE", "MAPE_(%)"]].to_string(index=False))

# ── 3. Side-by-Side Metric Comparison ────────────────────────
metrics = ["MAE", "RMSE", "MAPE_(%)"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("SARIMA vs LSTM — Metric Comparison per Junction", fontsize=15, fontweight="bold")

for ax, metric in zip(axes, metrics):
    pivoted = results.pivot(index="Junction", columns="Model", values=metric)
    pivoted.plot(kind="bar", ax=ax, color=["steelblue", "tomato"], edgecolor="white", width=0.6)
    ax.set_title(metric.replace("_", " "), fontsize=12)
    ax.set_xlabel("Junction")
    ax.set_ylabel(metric.replace("_", " "))
    ax.legend(title="Model")
    ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig("outputs/plots/08_model_comparison.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/08_model_comparison.png")

# ── 4. Radar Chart: Per-Junction Model Performance ────────────
from matplotlib.patches import FancyArrowPatch
import matplotlib.patches as mpatches

categories = [f"J{j}" for j in sorted(results["Junction"].unique())]
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig, axes = plt.subplots(1, 2, figsize=(14, 6), subplot_kw=dict(polar=True))
fig.suptitle("RMSE Radar Chart — SARIMA vs LSTM", fontsize=14, fontweight="bold")

for ax, model_name, color in zip(axes, ["SARIMA", "LSTM"], ["steelblue", "tomato"]):
    values = results[results["Model"] == model_name].sort_values("Junction")["RMSE"].tolist()
    values += values[:1]
    ax.plot(angles, values, color=color, linewidth=2, linestyle="solid")
    ax.fill(angles, values, color=color, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_title(model_name, size=13, color=color, pad=15)

plt.tight_layout()
plt.savefig("outputs/plots/09_radar_chart.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/09_radar_chart.png")

# ── 5. Summary Table Heatmap ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
fig.suptitle("Error Metrics Heatmap", fontsize=14, fontweight="bold")

for ax, model_name in zip(axes, ["SARIMA", "LSTM"]):
    subset = results[results["Model"] == model_name].set_index("Junction")[["MAE", "RMSE", "MAPE_(%)"]]
    sns.heatmap(subset, annot=True, fmt=".2f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar=True)
    ax.set_title(model_name, fontsize=12)

plt.tight_layout()
plt.savefig("outputs/plots/10_metrics_heatmap.png", bbox_inches="tight")
plt.show()
print("Saved: outputs/plots/10_metrics_heatmap.png")

# ── 6. Final Recommendation ───────────────────────────────────
print("\n" + "=" * 60)
print("📋 FINAL RECOMMENDATION")
print("=" * 60)
avg_sarima = sarima_df["RMSE"].mean()
avg_lstm   = lstm_df["RMSE"].mean()
winner     = "LSTM" if avg_lstm < avg_sarima else "SARIMA"

print(f"  Average RMSE — SARIMA: {avg_sarima:.2f} | LSTM: {avg_lstm:.2f}")
print(f"  🏆 Recommended Model : {winner}")
print(f"\n  Reasoning:")
if winner == "LSTM":
    print("  → LSTM captures non-linear temporal patterns better.")
    print("  → Suitable for complex multi-junction city traffic.")
    print("  → Benefits from large hourly historical data.")
else:
    print("  → SARIMA handles seasonality and trend well.")
    print("  → More interpretable and computationally lighter.")
    print("  → Works well when data follows clear seasonal cycles.")

results.to_csv("outputs/full_comparison.csv", index=False)
print("\n✅ Evaluation complete! Full comparison saved to outputs/full_comparison.csv")
