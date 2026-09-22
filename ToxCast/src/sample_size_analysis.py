"""Measure observed, non-causal assay AUC/sample-size associations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path("results")
MIN_SAMPLES = 100


def main():
    csv_path = RESULTS / "auc_sample_size_analysis.csv"
    figure_path = RESULTS / "auc_vs_sample_size_all_models.png"
    if csv_path.exists() or figure_path.exists():
        raise FileExistsError("Refusing to overwrite existing sample-size analysis outputs")

    frame = pd.read_csv(RESULTS / "final_assay_analysis.csv")
    subset = frame[frame.samples >= MIN_SAMPLES].dropna(subset=["gcn_auc", "gine_auc", "weighted_gine_auc"])
    models = (("Baseline GCN", "gcn_auc"), ("Improved GINE", "gine_auc"), ("Weighted GINE", "weighted_gine_auc"))
    rows = []
    for name, column in models:
        rows.append(
            {
                "model": name,
                "minimum_test_samples": MIN_SAMPLES,
                "valid_assay_count": len(subset),
                "pearson_correlation": subset.samples.corr(subset[column], method="pearson"),
                "spearman_correlation": subset.samples.corr(subset[column], method="spearman"),
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    plt.figure(figsize=(10, 6))
    for name, column in models:
        plt.scatter(subset.samples, subset[column], alpha=0.45, label=name)
        slope, intercept = np.polyfit(subset.samples, subset[column], 1)
        x_values = np.array([subset.samples.min(), subset.samples.max()])
        plt.plot(x_values, slope * x_values + intercept, linewidth=1.5)
    plt.xlabel("Observed test samples")
    plt.ylabel("Assay ROC-AUC")
    plt.ylim(0, 1)
    plt.title("Observed Association Between Sample Size and Assay ROC-AUC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path, dpi=300)
    plt.close()

    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("These are observed associations only and do not establish causation.")
    print(f"Created: {csv_path}")
    print(f"Created: {figure_path}")


if __name__ == "__main__":
    main()
