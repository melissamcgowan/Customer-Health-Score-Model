"""
03_visualize.py

Generates a portfolio-ready dashboard image summarizing the health
score model -- the kind of thing you'd screenshot for a resume,
LinkedIn post, or interview leave-behind.

Run: python3 03_visualize.py
Output: health_dashboard.png
"""

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

df = pd.read_csv("scored_customers.csv")

band_order = ["Critical", "At Risk", "Neutral", "Healthy"]
band_colors = {"Critical": "#D64545", "At Risk": "#E8A33D",
               "Neutral": "#8FA6C2", "Healthy": "#3E8E5A"}

fig = plt.figure(figsize=(14, 9))
fig.suptitle("Customer Health Score Dashboard", fontsize=18, fontweight="bold", y=0.98)
gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)

# --- 1. Health band distribution ---
ax1 = fig.add_subplot(gs[0, 0])
counts = df["health_band"].value_counts().reindex(band_order)
bars = ax1.bar(counts.index, counts.values, color=[band_colors[b] for b in band_order])
ax1.set_title("Accounts by Health Band", fontsize=13, fontweight="bold")
ax1.set_ylabel("Number of accounts")
for bar, val in zip(bars, counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 8, str(val), ha="center", fontsize=10)

# --- 2. Model validation: churn rate by health band ---
ax2 = fig.add_subplot(gs[0, 1])
churn_by_band = df.groupby("health_band")["churned"].mean().reindex(band_order)
bars2 = ax2.bar(churn_by_band.index, churn_by_band.values * 100,
                 color=[band_colors[b] for b in band_order])
ax2.set_title("Actual Churn Rate by Health Band\n(validates the score against real outcomes)",
              fontsize=13, fontweight="bold")
ax2.set_ylabel("Actual churn rate (%)")
for bar, val in zip(bars2, churn_by_band.values):
    ax2.text(bar.get_x() + bar.get_width()/2, val*100 + 1, f"{val:.1%}", ha="center", fontsize=10)

# --- 3. ARR at risk ---
ax3 = fig.add_subplot(gs[1, 0])
arr_by_band = df.groupby("health_band")["arr"].sum().reindex(band_order) / 1000
bars3 = ax3.bar(arr_by_band.index, arr_by_band.values, color=[band_colors[b] for b in band_order])
ax3.set_title("ARR ($K) by Health Band", fontsize=13, fontweight="bold")
ax3.set_ylabel("Total ARR ($K)")
for bar, val in zip(bars3, arr_by_band.values):
    ax3.text(bar.get_x() + bar.get_width()/2, val + max(arr_by_band)*0.02,
              f"${val:,.0f}K", ha="center", fontsize=9)

# --- 4. Health score vs churn probability scatter ---
ax4 = fig.add_subplot(gs[1, 1])
colors = df["health_band"].map(band_colors)
ax4.scatter(df["health_score"], df["churn_probability"] * 100,
            c=colors, alpha=0.5, s=25, edgecolors="none")
ax4.set_title("Health Score vs. Model Churn Probability", fontsize=13, fontweight="bold")
ax4.set_xlabel("Health Score (0-100)")
ax4.set_ylabel("Predicted churn probability (%)")

handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=band_colors[b],
                       markersize=9, label=b) for b in band_order]
ax4.legend(handles=handles, loc="upper right", fontsize=9, frameon=False)

plt.savefig("health_dashboard.png", dpi=150, bbox_inches="tight", facecolor="white")
print("Saved health_dashboard.png")
