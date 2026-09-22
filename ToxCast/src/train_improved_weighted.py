"""Train a separately checkpointed, imbalance-aware ToxCast GINE experiment."""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from improved_model import ToxCastGINE


BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
NUM_TASKS = 617
NODE_FEATURE_DIM = 19
EDGE_FEATURE_DIM = 14
MAX_POS_WEIGHT = 100.0
CHECKPOINT_PATH = Path("models/best_improved_weighted_model.pth")


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def validate_graph_dataset(graphs, name):
    if not graphs:
        raise ValueError(f"{name} dataset is empty")
    for index, graph in enumerate(graphs):
        if graph.x.ndim != 2 or graph.x.size(1) != NODE_FEATURE_DIM:
            raise ValueError(f"{name}[{index}]: unexpected node-feature shape")
        if graph.edge_attr.ndim != 2 or graph.edge_attr.size(1) != EDGE_FEATURE_DIM:
            raise ValueError(f"{name}[{index}]: unexpected edge-feature shape")
        if graph.edge_index.ndim != 2 or graph.edge_index.size(0) != 2:
            raise ValueError(f"{name}[{index}]: invalid edge_index shape")
        if graph.edge_index.size(1) != graph.edge_attr.size(0):
            raise ValueError(f"{name}[{index}]: edge_attr is not aligned to edge_index")
        if graph.y.shape != (1, NUM_TASKS) or graph.mask.shape != (1, NUM_TASKS):
            raise ValueError(f"{name}[{index}]: unexpected target or mask shape")
        if graph.mask.dtype != torch.bool:
            raise TypeError(f"{name}[{index}]: mask must be boolean")
        if not torch.isfinite(graph.x).all() or not torch.isfinite(graph.edge_attr).all():
            raise ValueError(f"{name}[{index}]: non-finite molecular features")
        if not torch.isfinite(graph.y).all():
            raise ValueError(f"{name}[{index}]: non-finite filled labels")


def calculate_pos_weights(train_graphs):
    """Calculate class weights from masked TRAINING labels only.

    For a valid assay, `negative / positive` makes the aggregate positive and
    negative contributions equal under BCEWithLogitsLoss. Extremely rare assays
    are capped to keep gradients practical. Single-class assays receive 1.0,
    which is safe and means no unsupported reweighting is applied.
    """
    targets = torch.cat([graph.y for graph in train_graphs], dim=0)
    masks = torch.cat([graph.mask for graph in train_graphs], dim=0)
    if targets.shape != (len(train_graphs), NUM_TASKS) or masks.shape != targets.shape:
        raise ValueError("Training labels or masks have unexpected shapes")

    positive_counts = ((targets == 1) & masks).sum(dim=0)
    negative_counts = ((targets == 0) & masks).sum(dim=0)
    valid_weight_mask = (positive_counts > 0) & (negative_counts > 0)

    raw_weights = torch.ones(NUM_TASKS, dtype=torch.float)
    raw_weights[valid_weight_mask] = (
        negative_counts[valid_weight_mask].float() / positive_counts[valid_weight_mask].float()
    )
    effective_weights = raw_weights.clamp(max=MAX_POS_WEIGHT)
    if not torch.isfinite(effective_weights).all() or (effective_weights <= 0).any():
        raise ValueError("Calculated positive weights are not finite and positive")
    return positive_counts, negative_counts, raw_weights, effective_weights, valid_weight_mask


def print_weight_report(positive_counts, negative_counts, raw_weights, effective_weights, valid_weight_mask):
    # Complete lists make the training-only weighting calculation auditable.
    print(f"Number of assays: {NUM_TASKS}")
    print(f"Positive counts (training only): {positive_counts.tolist()}")
    print(f"Negative counts (training only): {negative_counts.tolist()}")
    print(f"Raw positive weights (negative / positive): {raw_weights.tolist()}")
    print(f"Calculated positive weights (capped at {MAX_POS_WEIGHT:g}): {effective_weights.tolist()}")
    print(f"Assays receiving valid class weights: {int(valid_weight_mask.sum())}")
    print(f"Zero-positive assays: {int((positive_counts == 0).sum())}")
    print(f"Zero-negative assays: {int((negative_counts == 0).sum())}")


def validate_model_and_loss(model, weighted_criterion, train_graphs, device):
    """Perform a no-update batch forward/loss check before any training epoch."""
    batch = next(iter(DataLoader(train_graphs[:BATCH_SIZE], batch_size=BATCH_SIZE, shuffle=False))).to(device)
    model.eval()
    with torch.no_grad():
        output = model(batch)
        if output.shape != batch.y.shape:
            raise ValueError(f"Output/target mismatch: {tuple(output.shape)} vs {tuple(batch.y.shape)}")
        if not torch.isfinite(output).all():
            raise ValueError("Model output contains non-finite values")
        loss_matrix = weighted_criterion(output, batch.y)
        masked_loss = loss_matrix[batch.mask]
        if masked_loss.numel() == 0 or not torch.isfinite(masked_loss).all():
            raise ValueError("Weighted masked loss is empty or non-finite")
    print(f"Pre-training shape check: x={tuple(batch.x.shape)}, edge_attr={tuple(batch.edge_attr.shape)}")
    print(f"Pre-training output shape: {tuple(output.shape)}")
    print(f"Pre-training weighted masked loss is finite: {float(masked_loss.mean()):.6f}")


def main(validate_only=False):
    device = choose_device()
    print(f"Using device: {device}")

    train_graphs = torch.load("data/train_graphs_improved.pt", weights_only=False)
    val_graphs = torch.load("data/val_graphs_improved.pt", weights_only=False)
    test_graphs = torch.load("data/test_graphs_improved.pt", weights_only=False)
    if (len(train_graphs), len(val_graphs), len(test_graphs)) != (6005, 1287, 1287):
        raise ValueError("Improved split sizes do not match the baseline split")
    validate_graph_dataset(train_graphs, "train")
    validate_graph_dataset(val_graphs, "validation")
    validate_graph_dataset(test_graphs, "test")

    positive_counts, negative_counts, raw_weights, pos_weights, valid_weight_mask = calculate_pos_weights(train_graphs)
    print_weight_report(positive_counts, negative_counts, raw_weights, pos_weights, valid_weight_mask)

    model = ToxCastGINE(
        input_features=NODE_FEATURE_DIM,
        edge_features=EDGE_FEATURE_DIM,
        hidden_features=128,
        output_features=NUM_TASKS,
    ).to(device)
    weighted_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights.to(device), reduction="none")
    # Keep validation selection on the baseline's unweighted masked BCE scale.
    validation_criterion = nn.BCEWithLogitsLoss(reduction="none")
    validate_model_and_loss(model, weighted_criterion, train_graphs, device)

    if validate_only:
        print("Validation-only mode passed; no optimizer step or checkpoint was created.")
        return

    train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    def train_one_epoch():
        model.train()
        total_loss = 0.0
        total_valid = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            if output.shape != batch.y.shape:
                raise ValueError(f"Output/target mismatch: {tuple(output.shape)} vs {tuple(batch.y.shape)}")
            masked_loss = weighted_criterion(output, batch.y)[batch.mask]
            if masked_loss.numel() == 0:
                continue
            loss = masked_loss.mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite weighted training loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * masked_loss.numel()
            total_valid += masked_loss.numel()
        if total_valid == 0:
            raise ValueError("Training split contains no valid labels")
        return total_loss / total_valid

    def validate():
        model.eval()
        total_loss = 0.0
        total_valid = 0
        all_predictions, all_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                output = model(batch)
                if output.shape != batch.y.shape:
                    raise ValueError(f"Output/target mismatch: {tuple(output.shape)} vs {tuple(batch.y.shape)}")
                masked_loss = validation_criterion(output, batch.y)[batch.mask]
                if masked_loss.numel() == 0:
                    continue
                total_loss += masked_loss.sum().item()
                total_valid += masked_loss.numel()
                all_predictions.append(torch.sigmoid(output)[batch.mask].cpu())
                all_targets.append(batch.y[batch.mask].cpu())
        if total_valid == 0:
            raise ValueError("Validation split contains no valid labels")
        try:
            auc = roc_auc_score(torch.cat(all_targets).numpy(), torch.cat(all_predictions).numpy())
        except ValueError:
            auc = float("nan")
        return total_loss / total_valid, auc

    best_val_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch()
        val_loss, val_auc = validate()
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | Weighted Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val ROC-AUC: {val_auc:.4f}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"   Best weighted model saved to {CHECKPOINT_PATH}")
    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true", help="Run all checks without training or saving a checkpoint.")
    arguments = parser.parse_args()
    main(validate_only=arguments.validate_only)
