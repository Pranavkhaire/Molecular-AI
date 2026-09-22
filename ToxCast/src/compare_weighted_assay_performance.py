"""Compare standard and weighted GINE checkpoints on identical test inputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from improved_model import ToxCastGINE


DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
GINE_CHECKPOINT = Path("models/best_improved_model.pth")
WEIGHTED_CHECKPOINT = Path("models/best_improved_weighted_model.pth")
BATCH_SIZE = 32
NUM_TASKS = 617
NODE_FEATURE_DIM = 19
EDGE_FEATURE_DIM = 14


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def predict(model, graphs, device):
    model = model.to(device)
    model.eval()
    all_predictions, all_targets, all_masks = [], [], []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=BATCH_SIZE, shuffle=False):
            batch = batch.to(device)
            logits = model(batch)
            if logits.shape != batch.y.shape:
                raise ValueError(f"Output/target mismatch: {tuple(logits.shape)} vs {tuple(batch.y.shape)}")
            all_predictions.append(torch.sigmoid(logits).cpu())
            all_targets.append(batch.y.cpu())
            all_masks.append(batch.mask.cpu())
    return (
        torch.cat(all_predictions, dim=0).numpy(),
        torch.cat(all_targets, dim=0).numpy(),
        torch.cat(all_masks, dim=0).numpy(),
    )


def auc_for_assay(targets, predictions, valid):
    assay_targets = targets[valid]
    if len(np.unique(assay_targets)) < 2:
        return np.nan
    return roc_auc_score(assay_targets, predictions[valid])


def report_summary(results, label, minimum_samples=None):
    subset = results[results["delta_auc"].notna()].copy()
    if minimum_samples is not None:
        subset = subset[subset["samples"] >= minimum_samples]
    print(f"\n{label}")
    print(f"Valid assays: {len(subset)}")
    print(f"Improved: {int((subset['delta_auc'] > 0).sum())}")
    print(f"Declined: {int((subset['delta_auc'] < 0).sum())}")
    print(f"Unchanged: {int((subset['delta_auc'] == 0).sum())}")
    print(f"Mean delta AUC: {subset['delta_auc'].mean():.4f}")
    print(f"Median delta AUC: {subset['delta_auc'].median():.4f}")


def save_plots(results):
    valid = results[results["delta_auc"].notna()].copy()

    plt.figure(figsize=(10, 6))
    plt.hist(valid["delta_auc"], bins=30, edgecolor="black")
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("Weighted GINE ROC-AUC − GINE ROC-AUC")
    plt.ylabel("Number of assays")
    plt.title("Distribution of Per-Assay ROC-AUC Changes")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "weighted_auc_improvement_distribution.png", dpi=300)
    plt.close()

    charts = (
        (
            "weighted_top_improved_assays.png",
            "Top 10 Assays Improved by Weighted GINE",
            valid[valid["delta_auc"] > 0].nlargest(10, "delta_auc"),
        ),
        (
            "weighted_top_declined_assays.png",
            "Top 10 Assays Declined by Weighted GINE",
            valid[valid["delta_auc"] < 0].nsmallest(10, "delta_auc"),
        ),
    )
    for filename, title, subset in charts:
        plt.figure(figsize=(10, 6))
        plt.barh(subset["assay_name"], subset["delta_auc"])
        plt.axvline(0, color="black", linewidth=1)
        plt.xlabel("ROC-AUC change")
        plt.ylabel("Assay")
        plt.title(title)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / filename, dpi=300)
        plt.close()


def main():
    for checkpoint in (GINE_CHECKPOINT, WEIGHTED_CHECKPOINT):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    test_graphs = torch.load(DATA_DIR / "test_graphs_improved.pt", weights_only=False)
    if len(test_graphs) != 1287:
        raise ValueError("Improved test split size does not match the baseline")
    assay_names = list(pd.read_csv(DATA_DIR / "toxcast_data.csv").drop(columns=["smiles"]).columns)
    if len(assay_names) != NUM_TASKS:
        raise ValueError("Expected exactly 617 assay names")

    device = choose_device()
    gine = ToxCastGINE(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, 128, NUM_TASKS)
    weighted_gine = ToxCastGINE(NODE_FEATURE_DIM, EDGE_FEATURE_DIM, 128, NUM_TASKS)
    gine.load_state_dict(torch.load(GINE_CHECKPOINT, map_location=device, weights_only=True))
    weighted_gine.load_state_dict(torch.load(WEIGHTED_CHECKPOINT, map_location=device, weights_only=True))

    gine_predictions, targets, masks = predict(gine, test_graphs, device)
    weighted_predictions, weighted_targets, weighted_masks = predict(weighted_gine, test_graphs, device)
    if not np.array_equal(targets, weighted_targets) or not np.array_equal(masks, weighted_masks):
        raise ValueError("The two evaluations do not share identical test labels and masks")

    rows = []
    for assay_index, assay_name in enumerate(assay_names):
        valid = masks[:, assay_index].astype(bool)
        assay_targets = targets[valid, assay_index]
        gine_auc = auc_for_assay(targets[:, assay_index], gine_predictions[:, assay_index], valid)
        weighted_auc = auc_for_assay(targets[:, assay_index], weighted_predictions[:, assay_index], valid)
        rows.append(
            {
                "assay_index": assay_index,
                "assay_name": assay_name,
                "gine_roc_auc": gine_auc,
                "weighted_gine_roc_auc": weighted_auc,
                "samples": len(assay_targets),
                "positive": int(np.sum(assay_targets == 1)),
                "negative": int(np.sum(assay_targets == 0)),
                "delta_auc": weighted_auc - gine_auc if not np.isnan(gine_auc) else np.nan,
            }
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "weighted_assay_comparison.csv", index=False)
    save_plots(results)
    print(f"Device: {device}")
    report_summary(results, "All valid assays")
    report_summary(results, "Assays with >=100 test samples", minimum_samples=100)
    print(f"\nSaved: {RESULTS_DIR / 'weighted_assay_comparison.csv'}")
    print(f"Saved: {RESULTS_DIR / 'weighted_auc_improvement_distribution.png'}")
    print(f"Saved: {RESULTS_DIR / 'weighted_top_improved_assays.png'}")
    print(f"Saved: {RESULTS_DIR / 'weighted_top_declined_assays.png'}")


if __name__ == "__main__":
    main()
