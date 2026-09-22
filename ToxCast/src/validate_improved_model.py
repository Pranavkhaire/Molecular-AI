"""Validate improved dataset batching and GINE output shapes without training."""

from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from improved_model import ToxCastGINE


DATA_DIR = Path("data")
NODE_FEATURE_DIM = 19
EDGE_FEATURE_DIM = 14
NUM_TASKS = 617
BATCH_SIZE = 32


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def validate_graph(graph, label):
    if graph.x.ndim != 2 or graph.x.size(1) != NODE_FEATURE_DIM:
        raise ValueError(f"{label}: invalid x shape {tuple(graph.x.shape)}")
    if graph.edge_attr.ndim != 2 or graph.edge_attr.size(1) != EDGE_FEATURE_DIM:
        raise ValueError(f"{label}: invalid edge_attr shape {tuple(graph.edge_attr.shape)}")
    if graph.edge_index.size(1) != graph.edge_attr.size(0):
        raise ValueError(f"{label}: edge_index and edge_attr are misaligned")
    if graph.y.shape != (1, NUM_TASKS) or graph.mask.shape != (1, NUM_TASKS):
        raise ValueError(f"{label}: invalid y or mask shape")
    if graph.mask.dtype != torch.bool:
        raise TypeError(f"{label}: mask must be bool")


def main():
    train_graphs = torch.load(DATA_DIR / "train_graphs_improved.pt", weights_only=False)
    val_graphs = torch.load(DATA_DIR / "val_graphs_improved.pt", weights_only=False)
    test_graphs = torch.load(DATA_DIR / "test_graphs_improved.pt", weights_only=False)
    if (len(train_graphs), len(val_graphs), len(test_graphs)) != (6005, 1287, 1287):
        raise ValueError("Improved split counts do not match the baseline")

    for name, graphs in (("train", train_graphs), ("val", val_graphs), ("test", test_graphs)):
        validate_graph(graphs[0], f"{name}[0]")

    device = choose_device()
    model = ToxCastGINE().to(device)
    model.eval()

    batch = next(iter(DataLoader(train_graphs[:BATCH_SIZE], batch_size=BATCH_SIZE, shuffle=False))).to(device)
    with torch.no_grad():
        output = model(batch)
    if output.shape != (BATCH_SIZE, NUM_TASKS):
        raise ValueError(f"Unexpected batch output shape {tuple(output.shape)}")
    if not torch.isfinite(output).all():
        raise ValueError("Model output contains non-finite values")

    bondless_graph = next(graph for graph in train_graphs + val_graphs + test_graphs if graph.num_edges == 0)
    bondless_batch = next(iter(DataLoader([bondless_graph], batch_size=1))).to(device)
    with torch.no_grad():
        bondless_output = model(bondless_batch)
    if bondless_output.shape != (1, NUM_TASKS) or not torch.isfinite(bondless_output).all():
        raise ValueError("Bondless-graph forward pass failed")

    print(f"Device: {device}")
    print(f"Batched x shape: {tuple(batch.x.shape)}")
    print(f"Batched edge_attr shape: {tuple(batch.edge_attr.shape)}")
    print(f"Batched y/mask shape: {tuple(batch.y.shape)}")
    print(f"Model output shape: {tuple(output.shape)}")
    print("Improved dataset and GINE shape validation passed.")


if __name__ == "__main__":
    main()
