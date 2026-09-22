"""Create final, three-model assay analysis from the existing comparison CSVs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path("results")
NUM_ASSAYS = 617
MIN_SAMPLES = 100


def require_new(paths):
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing result files: " + ", ".join(existing))


def load_analysis_frame():
    baseline_gine = pd.read_csv(RESULTS / "assay_comparison.csv")
    gine_weighted = pd.read_csv(RESULTS / "weighted_assay_comparison.csv")
    metadata = ["assay_index", "assay_name", "samples", "positive", "negative"]
    if len(baseline_gine) != NUM_ASSAYS or len(gine_weighted) != NUM_ASSAYS:
        raise ValueError("Comparison CSVs must both contain 617 assays")
    if not baseline_gine[metadata].equals(gine_weighted[metadata]):
        raise ValueError("Comparison CSV assay metadata do not match")
    if not np.allclose(baseline_gine.improved_roc_auc, gine_weighted.gine_roc_auc, equal_nan=True):
        raise ValueError("GINE AUCs do not match across the existing comparison CSVs")
    return pd.DataFrame(
        {
            "assay_index": baseline_gine.assay_index,
            "assay_name": baseline_gine.assay_name,
            "samples": baseline_gine.samples,
            "positive": baseline_gine.positive,
            "negative": baseline_gine.negative,
            "gcn_auc": baseline_gine.baseline_roc_auc,
            "gine_auc": baseline_gine.improved_roc_auc,
            "weighted_gine_auc": gine_weighted.weighted_gine_roc_auc,
            "gine_minus_gcn_auc": baseline_gine.delta_auc,
            "weighted_gine_minus_gine_auc": gine_weighted.delta_auc,
            "weighted_gine_minus_gcn_auc": gine_weighted.weighted_gine_roc_auc - baseline_gine.baseline_roc_auc,
        }
    )


def save_rank_plot(frame, value_column, title, output_path):
    plt.figure(figsize=(10, 6))
    plt.barh(frame.assay_name, frame[value_column])
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("ROC-AUC difference")
    plt.ylabel("Assay")
    plt.title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_plots(frame, paths):
    valid = frame.dropna(subset=["gcn_auc", "gine_auc", "weighted_gine_auc"])
    labels = [("gcn_auc", "GCN"), ("gine_auc", "GINE"), ("weighted_gine_auc", "Weighted GINE")]

    plt.figure(figsize=(10, 6))
    for column, label in labels:
        plt.hist(valid[column], bins=25, alpha=0.45, label=label)
    plt.xlabel("Assay ROC-AUC")
    plt.ylabel("Number of assays")
    plt.title("Three-Model Assay ROC-AUC Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths["distribution"], dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    for column, label in labels:
        plt.scatter(valid.samples, valid[column], alpha=0.45, label=label)
    plt.xlabel("Observed test samples")
    plt.ylabel("Assay ROC-AUC")
    plt.ylim(0, 1)
    plt.title("Assay ROC-AUC vs Observed Test Samples")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths["vs_samples"], dpi=300)
    plt.close()

    plt.figure(figsize=(9, 6))
    plt.boxplot([valid.gcn_auc, valid.gine_auc, valid.weighted_gine_auc], tick_labels=["GCN", "GINE", "Weighted GINE"])
    plt.ylabel("Assay ROC-AUC")
    plt.ylim(0, 1)
    plt.title("Per-Assay ROC-AUC Across Models")
    plt.tight_layout()
    plt.savefig(paths["comparison"], dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.hist(valid.gine_minus_gcn_auc, bins=30, alpha=0.55, label="GINE − GCN")
    plt.hist(valid.weighted_gine_minus_gine_auc, bins=30, alpha=0.55, label="Weighted GINE − GINE")
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("Assay ROC-AUC difference")
    plt.ylabel("Number of assays")
    plt.title("Assay-Level ROC-AUC Changes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(paths["improvements"], dpi=300)
    plt.close()


def main():
    outputs = {
        "analysis": RESULTS / "final_assay_analysis.csv",
        "distribution": RESULTS / "final_auc_distribution.png",
        "vs_samples": RESULTS / "final_auc_vs_samples.png",
        "comparison": RESULTS / "final_model_auc_comparison.png",
        "improvements": RESULTS / "final_improvement_distribution.png",
        "gine_improvements": RESULTS / "top_gine_improvements.csv",
        "weighted_improvements": RESULTS / "top_weighted_improvements.csv",
        "gine_declines": RESULTS / "top_gine_declines.csv",
        "weighted_declines": RESULTS / "top_weighted_declines.csv",
        "gine_improvement_plot": RESULTS / "top_gine_improvements.png",
        "weighted_improvement_plot": RESULTS / "top_weighted_improvements.png",
        "gine_decline_plot": RESULTS / "top_gine_declines.png",
        "weighted_decline_plot": RESULTS / "top_weighted_declines.png",
    }
    require_new(outputs.values())
    frame = load_analysis_frame()
    frame.to_csv(outputs["analysis"], index=False)
    save_plots(frame, outputs)

    high_sample = frame[(frame.samples >= MIN_SAMPLES)].dropna(subset=["gcn_auc", "gine_auc", "weighted_gine_auc"])
    rankings = (
        ("gine_improvements", "gine_improvement_plot", "gine_minus_gcn_auc", "Top 10 GINE Improvements over GCN", high_sample.nlargest(10, "gine_minus_gcn_auc")),
        ("weighted_improvements", "weighted_improvement_plot", "weighted_gine_minus_gine_auc", "Top 10 Weighted GINE Improvements over GINE", high_sample.nlargest(10, "weighted_gine_minus_gine_auc")),
        ("gine_declines", "gine_decline_plot", "gine_minus_gcn_auc", "Top 10 GINE Declines relative to GCN", high_sample.nsmallest(10, "gine_minus_gcn_auc")),
        ("weighted_declines", "weighted_decline_plot", "weighted_gine_minus_gine_auc", "Top 10 Weighted GINE Declines relative to GINE", high_sample.nsmallest(10, "weighted_gine_minus_gine_auc")),
    )
    for csv_key, plot_key, delta_column, title, ranking in rankings:
        ranking.to_csv(outputs[csv_key], index=False)
        save_rank_plot(ranking, delta_column, title, outputs[plot_key])

    print(f"All valid assays: {len(frame.dropna(subset=['gcn_auc', 'gine_auc', 'weighted_gine_auc']))}")
    print(f"Valid assays with >= {MIN_SAMPLES} samples: {len(high_sample)}")
    for path in outputs.values():
        print(f"Created: {path}")


if __name__ == "__main__":
    main()
