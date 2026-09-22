"""Read-only final comparison of the baseline, GINE, and weighted GINE models."""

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
from model import ToxCastGCN


DATA_DIR = Path("data")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
BATCH_SIZE = 32
NUM_TASKS = 617
TEST_MOLECULES = 1287


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def validate_matched_test_sets(baseline_graphs, improved_graphs):
    if len(baseline_graphs) != len(improved_graphs) or len(baseline_graphs) != TEST_MOLECULES:
        raise ValueError("Test graph counts are not the expected matched 1,287 graphs")
    for index, (baseline, improved) in enumerate(zip(baseline_graphs, improved_graphs)):
        if not torch.equal(baseline.edge_index, improved.edge_index):
            raise ValueError(f"Test graph {index}: topology differs")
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
                raise ValueError(f"Output/target mismatch: {tuple(logits.shape)} vs {tuple(batch.y.shape)}")
            if not torch.isfinite(logits).all():
                raise ValueError("Model produced non-finite logits")
            predictions.append(torch.sigmoid(logits).cpu())
            targets.append(batch.y.cpu())
            masks.append(batch.mask.cpu())
    return (
        torch.cat(predictions, dim=0).numpy(),
        torch.cat(targets, dim=0).numpy(),
        torch.cat(masks, dim=0).numpy(),
    )


def calculate_metrics(predictions, targets, masks, parameter_count):
    epsilon = 1e-7
    clipped = np.clip(predictions, epsilon, 1 - epsilon)
    loss_matrix = -(targets * np.log(clipped) + (1 - targets) * np.log(1 - clipped))
    test_loss = loss_matrix[masks].mean()

    try:
        global_auc = roc_auc_score(targets[masks], predictions[masks])
    except ValueError:
        global_auc = float("nan")

    assay_aucs = []
    for assay in range(NUM_TASKS):
        valid = masks[:, assay].astype(bool)
        assay_targets = targets[valid, assay]
        if len(np.unique(assay_targets)) < 2:
            continue
        assay_aucs.append(roc_auc_score(assay_targets, predictions[valid, assay]))

    return {
        "test_loss": test_loss,
        "global_roc_auc": global_auc,
        "macro_roc_auc": float(np.mean(assay_aucs)),
        "valid_assay_count": len(assay_aucs),
        "test_molecule_count": len(predictions),
        "trainable_parameters": parameter_count,
    }


def load_assay_results():
    baseline_gine = pd.read_csv(RESULTS_DIR / "assay_comparison.csv")
    gine_weighted = pd.read_csv(RESULTS_DIR / "weighted_assay_comparison.csv")
    if len(baseline_gine) != NUM_TASKS or len(gine_weighted) != NUM_TASKS:
        raise ValueError("Assay comparison files must each contain 617 assays")

    shared = ["assay_index", "assay_name", "samples", "positive", "negative"]
    if not baseline_gine[shared].equals(gine_weighted[shared]):
        raise ValueError("Existing comparison CSVs do not share assay metadata")
    if not np.allclose(
        baseline_gine["improved_roc_auc"].to_numpy(),
        gine_weighted["gine_roc_auc"].to_numpy(),
        equal_nan=True,
    ):
        raise ValueError("The GINE ROC-AUC values differ between comparison CSVs")

    return pd.DataFrame(
        {
            **{column: baseline_gine[column] for column in shared},
            "baseline_roc_auc": baseline_gine["baseline_roc_auc"],
            "gine_roc_auc": baseline_gine["improved_roc_auc"],
            "weighted_gine_roc_auc": gine_weighted["weighted_gine_roc_auc"],
            "gine_vs_baseline_delta": baseline_gine["delta_auc"],
            "weighted_vs_gine_delta": gine_weighted["delta_auc"],
        }
    )


def assay_summary(assays, minimum_samples=None):
    subset = assays.copy()
    if minimum_samples is not None:
        subset = subset[subset["samples"] >= minimum_samples]
    subset = subset.dropna(subset=["baseline_roc_auc", "gine_roc_auc", "weighted_gine_roc_auc"])
    return {
        "valid_assay_count": len(subset),
        "baseline_mean_auc": subset["baseline_roc_auc"].mean(),
        "baseline_median_auc": subset["baseline_roc_auc"].median(),
        "gine_mean_auc": subset["gine_roc_auc"].mean(),
        "gine_median_auc": subset["gine_roc_auc"].median(),
        "weighted_mean_auc": subset["weighted_gine_roc_auc"].mean(),
        "weighted_median_auc": subset["weighted_gine_roc_auc"].median(),
        "gine_improved": int((subset["gine_vs_baseline_delta"] > 0).sum()),
        "gine_declined": int((subset["gine_vs_baseline_delta"] < 0).sum()),
        "weighted_improved": int((subset["weighted_vs_gine_delta"] > 0).sum()),
        "weighted_declined": int((subset["weighted_vs_gine_delta"] < 0).sum()),
    }


def print_assay_summary(title, summary):
    print(f"\n{title}")
    print(f"Valid assay count: {summary['valid_assay_count']}")
    print(f"Baseline GCN mean/median assay AUC: {summary['baseline_mean_auc']:.4f} / {summary['baseline_median_auc']:.4f}")
    print(f"Improved GINE mean/median assay AUC: {summary['gine_mean_auc']:.4f} / {summary['gine_median_auc']:.4f}")
    print(f"Weighted GINE mean/median assay AUC: {summary['weighted_mean_auc']:.4f} / {summary['weighted_median_auc']:.4f}")
    print(f"GINE vs baseline — improved: {summary['gine_improved']}, declined: {summary['gine_declined']}")
    print(f"Weighted GINE vs GINE — improved: {summary['weighted_improved']}, declined: {summary['weighted_declined']}")


def save_visualizations(metrics):
    labels = metrics["model"].tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(x, metrics["test_loss"], color=["#6c757d", "#4c78a8", "#f58518"])
    axes[0].set_title("Masked test loss")
    axes[0].set_ylabel("Lower is better")
    axes[1].bar(x, metrics["global_roc_auc"], color=["#6c757d", "#4c78a8", "#f58518"])
    axes[1].set_title("Global ROC-AUC")
    axes[1].set_ylim(0, 1)
    axes[2].bar(x, metrics["macro_roc_auc"], color=["#6c757d", "#4c78a8", "#f58518"])
    axes[2].set_title("Macro ROC-AUC")
    axes[2].set_ylim(0, 1)
    for axis in axes:
        axis.set_xticks(x, labels, rotation=15, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "final_model_metrics.png", dpi=300)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    for _, row in metrics.iterrows():
        axis.plot(["Global ROC-AUC", "Macro ROC-AUC"], [row["global_roc_auc"], row["macro_roc_auc"]], marker="o", label=row["model"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("ROC-AUC")
    axis.set_title("Global vs Macro ROC-AUC")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "global_vs_macro_comparison.png", dpi=300)
    plt.close(fig)


def main():
    checkpoint_paths = {
        "Baseline GCN": MODELS_DIR / "best_model.pth",
        "Improved GINE": MODELS_DIR / "best_improved_model.pth",
        "Weighted GINE": MODELS_DIR / "best_improved_weighted_model.pth",
    }
    for path in checkpoint_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

    baseline_graphs = torch.load(DATA_DIR / "test_graphs.pt", weights_only=False)
    improved_graphs = torch.load(DATA_DIR / "test_graphs_improved.pt", weights_only=False)
    validate_matched_test_sets(baseline_graphs, improved_graphs)

    device = choose_device()
    baseline = ToxCastGCN(input_features=6, hidden_features=128, output_features=NUM_TASKS)
    gine = ToxCastGINE(input_features=19, edge_features=14, hidden_features=128, output_features=NUM_TASKS)
    weighted_gine = ToxCastGINE(input_features=19, edge_features=14, hidden_features=128, output_features=NUM_TASKS)
    baseline.load_state_dict(torch.load(checkpoint_paths["Baseline GCN"], map_location=device, weights_only=True))
    gine.load_state_dict(torch.load(checkpoint_paths["Improved GINE"], map_location=device, weights_only=True))
    weighted_gine.load_state_dict(torch.load(checkpoint_paths["Weighted GINE"], map_location=device, weights_only=True))

    baseline_predictions, targets, masks = predict(baseline, baseline_graphs, device)
    gine_predictions, gine_targets, gine_masks = predict(gine, improved_graphs, device)
    weighted_predictions, weighted_targets, weighted_masks = predict(weighted_gine, improved_graphs, device)
    if not (
        np.array_equal(targets, gine_targets)
        and np.array_equal(targets, weighted_targets)
        and np.array_equal(masks, gine_masks)
        and np.array_equal(masks, weighted_masks)
    ):
        raise ValueError("The three evaluations do not share identical labels and masks")

    models_and_predictions = (
        ("Baseline GCN", baseline, baseline_predictions),
        ("Improved GINE", gine, gine_predictions),
        ("Weighted GINE", weighted_gine, weighted_predictions),
    )
    rows = []
    for name, model, predictions in models_and_predictions:
        metrics = calculate_metrics(
            predictions,
            targets,
            masks,
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        )
        rows.append({"model": name, **metrics})
    metric_frame = pd.DataFrame(rows)
    if not (metric_frame["test_molecule_count"] == TEST_MOLECULES).all():
        raise ValueError("Unexpected test molecule count")

    assay_results = load_assay_results()
    all_assays = assay_summary(assay_results)
    high_sample_assays = assay_summary(assay_results, minimum_samples=100)

    baseline_metrics = metric_frame.loc[metric_frame["model"] == "Baseline GCN"].iloc[0]
    gine_metrics = metric_frame.loc[metric_frame["model"] == "Improved GINE"].iloc[0]
    weighted_metrics = metric_frame.loc[metric_frame["model"] == "Weighted GINE"].iloc[0]

    RESULTS_DIR.mkdir(exist_ok=True)
    metric_frame.to_csv(RESULTS_DIR / "final_model_comparison.csv", index=False)
    save_visualizations(metric_frame)

    print(f"Device: {device}")
    print("\n## MODEL COMPARISON")
    for _, row in metric_frame.iterrows():
        print(
            f"{row['model']}: Test Loss {row['test_loss']:.4f} | "
            f"Global ROC-AUC {row['global_roc_auc']:.4f} | Macro ROC-AUC {row['macro_roc_auc']:.4f} | "
            f"Valid assays {int(row['valid_assay_count'])} | Test molecules {int(row['test_molecule_count'])} | "
            f"Trainable parameters {int(row['trainable_parameters']):,}"
        )

    print("\n## TRADE-OFF ANALYSIS")
    print(
        "GINE vs GCN: "
        f"Global ROC-AUC delta {gine_metrics['global_roc_auc'] - baseline_metrics['global_roc_auc']:+.4f} | "
        f"Macro ROC-AUC delta {gine_metrics['macro_roc_auc'] - baseline_metrics['macro_roc_auc']:+.4f} | "
        f"Test-loss delta {gine_metrics['test_loss'] - baseline_metrics['test_loss']:+.4f}"
    )
    print(
        "Weighted GINE vs GINE: "
        f"Global ROC-AUC delta {weighted_metrics['global_roc_auc'] - gine_metrics['global_roc_auc']:+.4f} | "
        f"Macro ROC-AUC delta {weighted_metrics['macro_roc_auc'] - gine_metrics['macro_roc_auc']:+.4f} | "
        f"Test-loss delta {weighted_metrics['test_loss'] - gine_metrics['test_loss']:+.4f}"
    )
    print("Global ROC-AUC aggregates rankings across observed labels; macro ROC-AUC gives each valid assay equal weight.")
    print("Weighted training changes that balance, so the models express a trade-off rather than a universal winner.")

    print_assay_summary("All valid assays", all_assays)
    print_assay_summary("Assays with >=100 test samples", high_sample_assays)
    print(f"\nCreated: {RESULTS_DIR / 'final_model_comparison.csv'}")
    print(f"Created: {RESULTS_DIR / 'final_model_metrics.png'}")
    print(f"Created: {RESULTS_DIR / 'global_vs_macro_comparison.png'}")


if __name__ == "__main__":
    main()
