"""Find test molecules with the largest GINE/weighted-GINE prediction gaps."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from improved_model import ToxCastGINE


DATA_DIR = Path("data")
MODELS_DIR = Path("models")
RESULTS = Path("results")
BATCH_SIZE = 32
NUM_TASKS = 617


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def collect_predictions(model, graphs, device):
    model = model.to(device).eval()
    values = []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=BATCH_SIZE, shuffle=False):
            batch = batch.to(device)
            logits = model(batch)
            if logits.shape != batch.y.shape:
                raise ValueError("Model output does not match [batch, 617] labels")
            values.append(torch.sigmoid(logits).cpu())
    return torch.cat(values, dim=0).numpy()


def main():
    output_path = RESULTS / "model_disagreement_examples.csv"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing result file: {output_path}")
    test_graphs = torch.load(DATA_DIR / "test_graphs_improved.pt", weights_only=False)
    if len(test_graphs) != 1287:
        raise ValueError("Expected 1,287 improved test graphs")
    if not all(hasattr(graph, "source_row") for graph in test_graphs):
        raise ValueError("Improved graphs do not retain source-row identifiers")

    checkpoint_paths = [MODELS_DIR / "best_improved_model.pth", MODELS_DIR / "best_improved_weighted_model.pth"]
    if not all(path.is_file() for path in checkpoint_paths):
        raise FileNotFoundError("Required GINE checkpoint is missing")
    device = choose_device()
    gine = ToxCastGINE(19, 14, 128, NUM_TASKS)
    weighted = ToxCastGINE(19, 14, 128, NUM_TASKS)
    gine.load_state_dict(torch.load(checkpoint_paths[0], map_location=device, weights_only=True))
    weighted.load_state_dict(torch.load(checkpoint_paths[1], map_location=device, weights_only=True))
    gine_predictions = collect_predictions(gine, test_graphs, device)
    weighted_predictions = collect_predictions(weighted, test_graphs, device)

    assay_names = pd.read_csv(DATA_DIR / "toxcast_data.csv").drop(columns=["smiles"]).columns.tolist()
    source_data = pd.read_csv(DATA_DIR / "toxcast_data.csv", usecols=["smiles"])
    differences = np.abs(weighted_predictions - gine_predictions)
    selected_indices = np.argsort(differences.max(axis=1))[::-1][:20]
    rows = []
    for test_index in selected_indices:
        graph = test_graphs[int(test_index)]
        assay_index = int(differences[test_index].argmax())
        source_row = int(graph.source_row.item())
        observed = bool(graph.mask[0, assay_index])
        rows.append(
            {
                "test_dataset_index": int(test_index),
                "source_row": source_row,
                "smiles": source_data.iloc[source_row].smiles,
                "num_atoms": graph.num_nodes,
                "num_undirected_bonds": graph.num_edges // 2,
                "max_absolute_prediction_difference": float(differences[test_index, assay_index]),
                "assay_index": assay_index,
                "assay_name": assay_names[assay_index],
                "gine_prediction": float(gine_predictions[test_index, assay_index]),
                "weighted_gine_prediction": float(weighted_predictions[test_index, assay_index]),
                "label_observed": observed,
                "true_label": float(graph.y[0, assay_index]) if observed else np.nan,
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Device: {device}")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()
