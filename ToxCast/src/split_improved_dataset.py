"""Create improved splits with the exact index procedure used by the baseline."""

from pathlib import Path

import torch
from sklearn.model_selection import train_test_split


DATA_DIR = Path("data")
IMPROVED_DATASET = DATA_DIR / "toxcast_graphs_improved.pt"
SPLIT_PATHS = {
    "train": DATA_DIR / "train_graphs_improved.pt",
    "val": DATA_DIR / "val_graphs_improved.pt",
    "test": DATA_DIR / "test_graphs_improved.pt",
}
BASELINE_SPLIT_PATHS = {
    "train": DATA_DIR / "train_graphs.pt",
    "val": DATA_DIR / "val_graphs.pt",
    "test": DATA_DIR / "test_graphs.pt",
}
EXPECTED_COUNTS = {"train": 6005, "val": 1287, "test": 1287}


def baseline_indices(num_graphs):
    """This is intentionally identical to src/split_dataset.py."""
    indices = list(range(num_graphs))
    train_indices, temp_indices = train_test_split(indices, test_size=0.30, random_state=42)
    val_indices, test_indices = train_test_split(temp_indices, test_size=0.50, random_state=42)
    return {"train": train_indices, "val": val_indices, "test": test_indices}


def validate_split_membership(graphs, split_indices):
    combined = []
    for split_name, indices in split_indices.items():
        if len(indices) != EXPECTED_COUNTS[split_name]:
            raise ValueError(f"{split_name}: unexpected count {len(indices)}")
        combined.extend(indices)

    if len(combined) != len(set(combined)) or set(combined) != set(range(len(graphs))):
        raise ValueError("Split indices are not a disjoint partition of the dataset")


def validate_against_baseline(improved_splits):
    """Check labels/masks/topology against the existing baseline split artifacts."""
    for split_name, improved_graphs in improved_splits.items():
        baseline_graphs = torch.load(BASELINE_SPLIT_PATHS[split_name], weights_only=False)
        if len(improved_graphs) != len(baseline_graphs):
            raise ValueError(f"{split_name}: count differs from baseline")
        for index, (improved, baseline) in enumerate(zip(improved_graphs, baseline_graphs)):
            if not torch.equal(improved.edge_index, baseline.edge_index):
                raise ValueError(f"{split_name} graph {index}: topology differs from baseline")
            if not torch.equal(improved.y, baseline.y) or not torch.equal(improved.mask, baseline.mask):
                raise ValueError(f"{split_name} graph {index}: labels or mask differ from baseline")


def main():
    graphs = torch.load(IMPROVED_DATASET, weights_only=False)
    if len(graphs) != 8579:
        raise ValueError(f"Expected 8579 improved graphs, found {len(graphs)}")

    split_indices = baseline_indices(len(graphs))
    validate_split_membership(graphs, split_indices)
    improved_splits = {
        split_name: [graphs[index] for index in indices]
        for split_name, indices in split_indices.items()
    }
    validate_against_baseline(improved_splits)

    for split_name, split_graphs in improved_splits.items():
        torch.save(split_graphs, SPLIT_PATHS[split_name])
        print(f"Saved {len(split_graphs)} {split_name} graphs to {SPLIT_PATHS[split_name]}")


if __name__ == "__main__":
    main()
