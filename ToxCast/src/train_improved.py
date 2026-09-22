"""Train the separate edge-aware experiment with baseline-equivalent methodology."""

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
CHECKPOINT_PATH = Path("models/best_improved_model.pth")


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
        if graph.edge_index.size(1) != graph.edge_attr.size(0):
            raise ValueError(f"{name}[{index}]: edge_attr is not aligned to edge_index")
        if graph.y.shape != (1, NUM_TASKS) or graph.mask.shape != (1, NUM_TASKS):
            raise ValueError(f"{name}[{index}]: unexpected target or mask shape")
        if graph.mask.dtype != torch.bool:
            raise TypeError(f"{name}[{index}]: mask must be boolean")


def main():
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

    train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE, shuffle=False)

    model = ToxCastGINE(
        input_features=NODE_FEATURE_DIM,
        edge_features=EDGE_FEATURE_DIM,
        hidden_features=128,
        output_features=NUM_TASKS,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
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
            loss_matrix = criterion(output, batch.y)
            masked_loss = loss_matrix[batch.mask]
            if masked_loss.numel() == 0:
                continue
            loss = masked_loss.mean()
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
        all_predictions = []
        all_targets = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                output = model(batch)
                if output.shape != batch.y.shape:
                    raise ValueError(f"Output/target mismatch: {tuple(output.shape)} vs {tuple(batch.y.shape)}")
                loss_matrix = criterion(output, batch.y)
                masked_loss = loss_matrix[batch.mask]
                if masked_loss.numel() == 0:
                    continue
                total_loss += masked_loss.sum().item()
                total_valid += masked_loss.numel()
                all_predictions.append(torch.sigmoid(output)[batch.mask].cpu())
                all_targets.append(batch.y[batch.mask].cpu())
        if total_valid == 0:
            raise ValueError("Validation split contains no valid labels")
        predictions = torch.cat(all_predictions).numpy()
        targets = torch.cat(all_targets).numpy()
        try:
            auc = roc_auc_score(targets, predictions)
        except ValueError:
            auc = float("nan")
        return total_loss / total_valid, auc

    best_val_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch()
        val_loss, val_auc = validate()
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val ROC-AUC: {val_auc:.4f}"
        )
        # Same selection criterion as the baseline: minimum masked validation loss.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"   Best improved model saved to {CHECKPOINT_PATH}")

    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()
