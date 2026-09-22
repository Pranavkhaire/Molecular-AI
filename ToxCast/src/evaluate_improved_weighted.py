"""Evaluate the weighted GINE checkpoint with the unchanged test methodology."""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from improved_model import ToxCastGINE


BATCH_SIZE = 32
NUM_TASKS = 617
NODE_FEATURE_DIM = 19
EDGE_FEATURE_DIM = 14
CHECKPOINT_PATH = Path("models/best_improved_weighted_model.pth")


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    device = choose_device()
    test_graphs = torch.load("data/test_graphs_improved.pt", weights_only=False)
    if len(test_graphs) != 1287:
        raise ValueError("Improved test split size does not match the baseline")
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Weighted checkpoint not found: {CHECKPOINT_PATH}")

    model = ToxCastGINE(
        input_features=NODE_FEATURE_DIM,
        edge_features=EDGE_FEATURE_DIM,
        hidden_features=128,
        output_features=NUM_TASKS,
    )
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    all_predictions, all_targets, all_masks = [], [], []
    with torch.no_grad():
        for batch in DataLoader(test_graphs, batch_size=BATCH_SIZE, shuffle=False):
            batch = batch.to(device)
            output = model(batch)
            if output.shape != batch.y.shape:
                raise ValueError(f"Output/target mismatch: {tuple(output.shape)} vs {tuple(batch.y.shape)}")
            if not torch.isfinite(output).all():
                raise ValueError("Model output contains non-finite values")
            all_predictions.append(torch.sigmoid(output).cpu())
            all_targets.append(batch.y.cpu())
            all_masks.append(batch.mask.cpu())

    predictions = torch.cat(all_predictions, dim=0).numpy()
    targets = torch.cat(all_targets, dim=0).numpy()
    masks = torch.cat(all_masks, dim=0).numpy()
    if predictions.shape != (len(test_graphs), NUM_TASKS):
        raise ValueError(f"Unexpected prediction shape {predictions.shape}")

    # Exactly the unweighted, masked test-loss methodology of evaluate_improved.py.
    epsilon = 1e-7
    clipped_predictions = np.clip(predictions, epsilon, 1 - epsilon)
    loss_matrix = -(targets * np.log(clipped_predictions) + (1 - targets) * np.log(1 - clipped_predictions))
    test_loss = loss_matrix[masks].mean()

    try:
        global_auc = roc_auc_score(targets[masks], predictions[masks])
    except ValueError:
        global_auc = float("nan")

    assay_auc_scores = []
    for assay in range(NUM_TASKS):
        assay_mask = masks[:, assay].astype(bool)
        assay_targets = targets[assay_mask, assay]
        assay_predictions = predictions[assay_mask, assay]
        if len(np.unique(assay_targets)) < 2:
            continue
        try:
            assay_auc_scores.append(roc_auc_score(assay_targets, assay_predictions))
        except ValueError:
            continue
    macro_auc = np.mean(assay_auc_scores)

    print(f"Device: {device}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Global ROC-AUC: {global_auc:.4f}")
    print(f"Macro ROC-AUC: {macro_auc:.4f}")
    print(f"Assays evaluated: {len(assay_auc_scores)}")
    print(f"Test molecules: {len(test_graphs)}")


if __name__ == "__main__":
    main()
