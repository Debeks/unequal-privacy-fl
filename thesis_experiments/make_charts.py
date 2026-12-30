import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

summary = pd.read_csv("./results/institution_partition_summary.csv")
results = pd.read_csv("./results/centralized_baseline_results.csv")

# --- Chart 1: institutional heterogeneity (size + phishing rate) ---
fig, ax1 = plt.subplots(figsize=(8.5, 5))
colors = ["#2C4A73"] * len(summary)
bars = ax1.bar(summary["institution"], summary["n_samples"], color=colors, alpha=0.85)
ax1.set_ylabel("Number of samples (institution size)", color="#2C4A73", fontsize=10)
ax1.tick_params(axis="y", labelcolor="#2C4A73")
ax1.set_xticklabels(summary["institution"], rotation=30, ha="right", fontsize=8.5)

ax2 = ax1.twinx()
ax2.plot(summary["institution"], summary["phishing_rate"], color="#B5751B",
         marker="o", linewidth=2, markersize=7)
ax2.set_ylabel("Local phishing rate", color="#B5751B", fontsize=10)
ax2.tick_params(axis="y", labelcolor="#B5751B")
ax2.set_ylim(0, 1)

plt.title("Simulated Non-IID Institutional Partition\n(Size and Label Heterogeneity)",
          fontsize=12, fontweight="bold", color="#14213D")
fig.tight_layout()
plt.savefig("./results/chart1_institution_partition.png", dpi=200, facecolor="white")
plt.close()

# --- Chart 2: centralized baseline model comparison ---
fig, ax = plt.subplots(figsize=(8, 5))
metrics = ["accuracy", "precision", "recall", "f1"]
x = range(len(results))
width = 0.2
palette = ["#2C4A73", "#B5751B", "#2E7D32", "#6A1B9A"]

for i, m in enumerate(metrics):
    ax.bar([p + i * width for p in x], results[m], width=width, label=m.capitalize(), color=palette[i])

ax.set_xticks([p + width * 1.5 for p in x])
ax.set_xticklabels(results["model"], fontsize=10)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score", fontsize=10)
ax.set_title("Centralized Baseline Model Comparison\n(Phase 2 \u2014 Upper-Bound, No Privacy Constraint)",
             fontsize=12, fontweight="bold", color="#14213D")
ax.legend(loc="lower right", fontsize=8.5, ncol=2)
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()
plt.savefig("./results/chart2_model_comparison.png", dpi=200, facecolor="white")
plt.close()

print("saved charts")
