"""Explain a few single-assay GINE predictions without changing the trained model."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import Draw
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig
from torch_geometric.loader import DataLoader

from improved_model import ToxCastGINE


DATA_DIR = Path("data")
RESULTS_DIR = Path("results/explainability")
CHECKPOINT = Path("models/best_improved_model.pth")
NUM_TASKS = 617
MAX_EXAMPLES = 3


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class SingleAssayGINE(nn.Module):
    """Expose one fixed assay logit while retaining the unchanged trained GINE."""

    def __init__(self, model, assay_index):
        super().__init__()
        self.model = model
        self.assay_index = assay_index

    def forward(self, x, edge_index, edge_attr):
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)
        return self.model(graph)[:, self.assay_index : self.assay_index + 1]


def collect_probabilities(model, graphs, device):
    model = model.to(device).eval()
    probabilities = []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=32, shuffle=False):
            batch = batch.to(device)
            probabilities.append(torch.sigmoid(model(batch)).cpu())
    return torch.cat(probabilities, dim=0)


def choose_examples(probabilities, graphs):
    candidates = []
    for index, graph in enumerate(graphs):
        observed = graph.mask[0]
        confidence = torch.abs(probabilities[index] - 0.5)
        confidence[~observed] = -1
        assay_index = int(confidence.argmax())
        candidates.append((float(confidence[assay_index]), index, assay_index))
    return sorted(candidates, reverse=True)[:MAX_EXAMPLES]


def draw_explanation(mol, atom_scores, edge_index, edge_scores, output_path):
    atom_scores = np.asarray(atom_scores, dtype=float)
    atom_scale = atom_scores.max() if atom_scores.max() > 0 else 1.0
    atom_colors = {index: (1.0, 1.0 - score / atom_scale, 1.0 - score / atom_scale) for index, score in enumerate(atom_scores)}
    bond_values = {}
    for directed_edge, score in enumerate(edge_scores):
        source, target = int(edge_index[0, directed_edge]), int(edge_index[1, directed_edge])
        bond = mol.GetBondBetweenAtoms(source, target)
        if bond is not None:
            bond_values.setdefault(bond.GetIdx(), []).append(float(score))
    bond_scores = {bond_index: float(np.mean(scores)) for bond_index, scores in bond_values.items()}
    bond_scale = max(bond_scores.values(), default=1.0)
    bond_colors = {
        bond_index: (1.0, 1.0 - score / bond_scale, 1.0 - score / bond_scale)
        for bond_index, score in bond_scores.items()
    }
    image = Draw.MolToImage(
        mol,
        size=(700, 500),
        highlightAtoms=list(atom_colors),
        highlightAtomColors=atom_colors,
        highlightBonds=list(bond_colors),
        highlightBondColors=bond_colors,
    )
    image.save(str(output_path))


def main():
    manifest_path = RESULTS_DIR / "explanation_manifest.csv"
    if RESULTS_DIR.exists() and any(RESULTS_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing explainability artifacts in {RESULTS_DIR}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = choose_device()
    graphs = torch.load(DATA_DIR / "test_graphs_improved.pt", weights_only=False)
    smiles_frame = pd.read_csv(DATA_DIR / "toxcast_data.csv", usecols=["smiles"])
    assay_names = pd.read_csv(DATA_DIR / "toxcast_data.csv").drop(columns=["smiles"]).columns.tolist()
    model = ToxCastGINE(19, 14, 128, NUM_TASKS)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    model = model.to(device).eval()
    probabilities = collect_probabilities(model, graphs, device)

    manifest = []
    for _, test_index, assay_index in choose_examples(probabilities, graphs):
        graph = graphs[test_index]
        source_row = int(graph.source_row.item())
        assay_name = assay_names[assay_index]
        safe_assay = "".join(character if character.isalnum() else "_" for character in assay_name)[:60]
        stem = f"test_{test_index:04d}_assay_{assay_index:03d}_{safe_assay}"
        wrapper = SingleAssayGINE(model, assay_index).to(device).eval()
        explainer = Explainer(
            model=wrapper,
            algorithm=GNNExplainer(epochs=100, lr=0.01),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config=ModelConfig(mode="binary_classification", task_level="graph", return_type="raw"),
        )
        try:
            explanation = explainer(
                x=graph.x.to(device),
                edge_index=graph.edge_index.to(device),
                edge_attr=graph.edge_attr.to(device),
            )
            atom_scores = explanation.node_mask.detach().abs().mean(dim=1).cpu().numpy()
            edge_scores = explanation.edge_mask.detach().abs().cpu().numpy()
            if not np.isfinite(atom_scores).all() or not np.isfinite(edge_scores).all():
                raise ValueError("Explainer returned non-finite masks")
            atom_path = RESULTS_DIR / f"{stem}_atoms.csv"
            edge_path = RESULTS_DIR / f"{stem}_edges.csv"
            image_path = RESULTS_DIR / f"{stem}.png"
            mol = Chem.MolFromSmiles(smiles_frame.iloc[source_row].smiles)
            if mol is None:
                raise ValueError("RDKit could not parse the selected SMILES")
            pd.DataFrame(
                {
                    "atom_index": list(range(graph.num_nodes)),
                    "atom_symbol": [atom.GetSymbol() for atom in mol.GetAtoms()],
                    "importance": atom_scores,
                }
            ).to_csv(atom_path, index=False)
            pd.DataFrame(
                {
                    "edge_index": list(range(graph.num_edges)),
                    "source_atom": graph.edge_index[0].tolist(),
                    "target_atom": graph.edge_index[1].tolist(),
                    "importance": edge_scores,
                }
            ).to_csv(edge_path, index=False)
            draw_explanation(mol, atom_scores, graph.edge_index, edge_scores, image_path)
            manifest.append({"test_dataset_index": test_index, "source_row": source_row, "assay_index": assay_index, "assay_name": assay_name, "prediction": float(probabilities[test_index, assay_index]), "true_label": float(graph.y[0, assay_index]), "status": "generated", "atom_csv": atom_path.name, "edge_csv": edge_path.name, "image": image_path.name, "error": ""})
        except Exception as error:
            manifest.append({"test_dataset_index": test_index, "source_row": source_row, "assay_index": assay_index, "assay_name": assay_name, "prediction": float(probabilities[test_index, assay_index]), "true_label": float(graph.y[0, assay_index]), "status": "failed", "atom_csv": "", "edge_csv": "", "image": "", "error": f"{type(error).__name__}: {error}"})
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    print(f"Device: {device}")
    print(pd.DataFrame(manifest)[["test_dataset_index", "assay_index", "status", "error"]].to_string(index=False))
    print(f"Created: {manifest_path}")


if __name__ == "__main__":
    main()
