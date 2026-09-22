"""Compare baseline and improved per-assay ROC-AUC on matched test graphs."""

from pathlib import Path

import matplotlib

# This script writes images only; avoid a GUI backend on desktop/headless hosts.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from improved_model import ToxCastGINE
from model import ToxCastGCN


DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
BASELINE_CHECKPOINT = Path("models/best_model.pth")
IMPROVED_CHECKPOINT = Path("models/best_improved_model.pth")
BATCH_SIZE = 32
NUM_TASKS = 617


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def validate_matched_test_sets(baseline_graphs, improved_graphs):
    if len(baseline_graphs) != len(improved_graphs):
        raise ValueError("Baseline and improved test graph counts differ")
    if len(baseline_graphs) != 1287:
        raise ValueError(f"Expected 1287 test graphs, found {len(baseline_graphs)}")
    for index, (baseline, improved) in enumerate(zip(baseline_graphs, improved_graphs)):
        if not torch.equal(baseline.edge_index, improved.edge_index):
            raise ValueError(f"Test graph {index}: molecular topology differs")
        if not torch.equal(baseline.y, improved.y):
            raise ValueError(f"Test graph {index}: labels differ")
        if not torch.equal(baseline.mask, improved.mask):
            raise ValueError(f"Test graph {index}: masks differ")


def predict(model, graphs, device):
    model = model.to(device)
    model.eval()
    predictions, targets, masks = [], [], []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=BATCH_SIZE, shuffle=False):
            batch = batch.to(device)
            logits = model(batch)
            if logits.shape != batch.y.shape:
                raise ValueError(f"Model output shape {tuple(logits.shape)} does not match targets")
            predictions.append(torch.sigmoid(logits).cpu())
            targets.append(batch.y.cpu())
            masks.append(batch.mask.cpu())
    return (
        torch.cat(predictions, dim=0).numpy(),
        torch.cat(targets, dim=0).numpy(),
        torch.cat(masks, dim=0).numpy(),
    )


def assay_auc(targets, predictions, valid):
    assay_targets = targets[valid]
    if len(np.unique(assay_targets)) < 2:
        return np.nan
    return roc_auc_score(assay_targets, predictions[valid])


def print_summary(results, label, minimum_samples=None):
    subset = results[results["delta_auc"].notna()].copy()
    if minimum_samples is not None:
        subset = subset[subset["samples"] >= minimum_samples]
    improved = int((subset["delta_auc"] > 0).sum())
    declined = int((subset["delta_auc"] < 0).sum())
    unchanged = int((subset["delta_auc"] == 0).sum())
    print(f"\n{label}")
    print(f"Assays with valid ROC-AUC: {len(subset)}")
    print(f"Improved: {improved}")
    print(f"Declined: {declined}")
    print(f"Unchanged: {unchanged}")
    print(f"Mean AUC change: {subset['delta_auc'].mean():.4f}")
    print(f"Median AUC change: {subset['delta_auc'].median():.4f}")


def save_plots(results):
    valid = results[results["delta_auc"].notna()].copy()

    plt.figure(figsize=(10, 6))
    plt.hist(valid["delta_auc"], bins=30, edgecolor="black")
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("Improved ROC-AUC − Baseline ROC-AUC")
    plt.ylabel("Number of assays")
    plt.title("Distribution of Per-Assay ROC-AUC Changes")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "auc_improvement_distribution.png", dpi=300)
    plt.close()

    for filename, title, dataframe in (
        (
            "top_improved_assays.png",
            "Top 10 Improved ToxCast Assays",
            valid[valid["delta_auc"] > 0].nlargest(10, "delta_auc"),
        ),
        (
            "top_declined_assays.png",
            "Top 10 Declined ToxCast Assays",
            valid[valid["delta_auc"] < 0].nsmallest(10, "delta_auc"),
        ),
    ):
        plt.figure(figsize=(10, 6))
        plt.barh(dataframe["assay_name"], dataframe["delta_auc"])
        plt.axvline(0, color="black", linewidth=1)
        plt.xlabel("ROC-AUC change")
        plt.ylabel("Assay")
        plt.title(title)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / filename, dpi=300)
        plt.close()


def main():
    if not BASELINE_CHECKPOINT.is_file():
        raise FileNotFoundError(f"Baseline checkpoint not found: {BASELINE_CHECKPOINT}")
    if not IMPROVED_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Improved checkpoint not found: {IMPROVED_CHECKPOINT}. "
            "Run src/train_improved.py before comparing models."
        )

    baseline_graphs = torch.load(DATA_DIR / "test_graphs.pt", weights_only=False)
    improved_graphs = torch.load(DATA_DIR / "test_graphs_improved.pt", weights_only=False)
    validate_matched_test_sets(baseline_graphs, improved_graphs)

    assay_names = list(pd.read_csv(DATA_DIR / "toxcast_data.csv").drop(columns=["smiles"]).columns)
    if len(assay_names) != NUM_TASKS:
        raise ValueError("Expected exactly 617 assay names")

    device = choose_device()
    baseline_model = ToxCastGCN(input_features=6, hidden_features=128, output_features=NUM_TASKS)
    baseline_model.load_state_dict(torch.load(BASELINE_CHECKPOINT, map_location=device, weights_only=True))
    improved_model = ToxCastGINE(input_features=19, edge_features=14, hidden_features=128, output_features=NUM_TASKS)
    improved_model.load_state_dict(torch.load(IMPROVED_CHECKPOINT, map_location=device, weights_only=True))

    baseline_predictions, targets, masks = predict(baseline_model, baseline_graphs, device)
    improved_predictions, improved_targets, improved_masks = predict(improved_model, improved_graphs, device)
    if not np.array_equal(targets, improved_targets) or not np.array_equal(masks, improved_masks):
        raise ValueError("Prediction inputs do not share identical labels and masks")

    rows = []
    for assay_index, assay_name in enumerate(assay_names):
        valid = masks[:, assay_index].astype(bool)
        assay_targets = targets[valid, assay_index]
        baseline_auc = assay_auc(targets[:, assay_index], baseline_predictions[:, assay_index], valid)
        improved_auc = assay_auc(targets[:, assay_index], improved_predictions[:, assay_index], valid)
        rows.append(
            {
                "assay_index": assay_index,
                "assay_name": assay_name,
                "baseline_roc_auc": baseline_auc,
                "improved_roc_auc": improved_auc,
                "samples": len(assay_targets),
                "positive": int(np.sum(assay_targets == 1)),
                "negative": int(np.sum(assay_targets == 0)),
                "delta_auc": improved_auc - baseline_auc if not np.isnan(baseline_auc) else np.nan,
            }
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "assay_comparison.csv", index=False)
    save_plots(results)
    print(f"Device: {device}")
    print_summary(results, "All assays")
    print_summary(results, "Assays with at least 100 test samples", minimum_samples=100)
    print(f"\nSaved: {RESULTS_DIR / 'assay_comparison.csv'}")
    print(f"Saved: {RESULTS_DIR / 'auc_improvement_distribution.png'}")
    print(f"Saved: {RESULTS_DIR / 'top_improved_assays.png'}")
    print(f"Saved: {RESULTS_DIR / 'top_declined_assays.png'}")


if __name__ == "__main__":
    main()
