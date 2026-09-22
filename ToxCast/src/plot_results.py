import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# SETTINGS
# ==========================================

INPUT_FILE = "results/assay_auc.csv"

MIN_SAMPLES = 100

# ==========================================
# LOAD RESULTS
# ==========================================

df = pd.read_csv(INPUT_FILE)

df = df[
    df["samples"] >= MIN_SAMPLES
].copy()

df = df[
    df["roc_auc"].notna()
].copy()

print("Assays used:", len(df))

# ==========================================
# 1. ROC-AUC DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

plt.hist(
    df["roc_auc"],
    bins=20,
    edgecolor="black"
)

plt.xlabel("ROC-AUC")
plt.ylabel("Number of Assays")
plt.title(
    "Distribution of ROC-AUC Across ToxCast Assays"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "results/auc_distribution.png",
    dpi=300
)

plt.close()

print(
    "Saved: results/auc_distribution.png"
)


# ==========================================
# 2. TOP 10 ASSAYS
# ==========================================

top10 = df.sort_values(
    "roc_auc",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top10["assay_name"],
    top10["roc_auc"]
)

plt.xlabel("ROC-AUC")

plt.ylabel("Assay")

plt.title(
    "Top 10 ToxCast Assays by ROC-AUC"
)

plt.xlim(0, 1)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "results/top10_assays.png",
    dpi=300
)

plt.close()

print(
    "Saved: results/top10_assays.png"
)


# ==========================================
# 3. BOTTOM 10 ASSAYS
# ==========================================

bottom10 = df.sort_values(
    "roc_auc",
    ascending=True
).head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    bottom10["assay_name"],
    bottom10["roc_auc"]
)

plt.xlabel("ROC-AUC")

plt.ylabel("Assay")

plt.title(
    "Bottom 10 ToxCast Assays by ROC-AUC"
)

plt.xlim(0, 1)

plt.tight_layout()

plt.savefig(
    "results/bottom10_assays.png",
    dpi=300
)

plt.close()

print(
    "Saved: results/bottom10_assays.png"
)


# ==========================================
# 4. AUC VS NUMBER OF SAMPLES
# ==========================================

plt.figure(figsize=(10, 6))

plt.scatter(
    df["samples"],
    df["roc_auc"],
    alpha=0.6
)

plt.xlabel("Number of Test Samples")

plt.ylabel("ROC-AUC")

plt.title(
    "ROC-AUC vs Number of Test Samples"
)

plt.ylim(0, 1)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "results/auc_vs_samples.png",
    dpi=300
)

plt.close()

print(
    "Saved: results/auc_vs_samples.png"
)


# ==========================================
# SUMMARY
# ==========================================

print("\n========================================")
print("       VISUALIZATION COMPLETE")
print("========================================")

print(
    "\nAverage ROC-AUC:",
    f"{df['roc_auc'].mean():.4f}"
)

print(
    "Median ROC-AUC:",
    f"{df['roc_auc'].median():.4f}"
)

print(
    "\nGenerated files:"
)

print(
    "results/auc_distribution.png"
)

print(
    "results/top10_assays.png"
)

print(
    "results/bottom10_assays.png"
)

print(
    "results/auc_vs_samples.png"
)