
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool
from rdkit import Chem


# ============================================================
# 1. PROJECT PATHS AND DEVICE
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "best_gat_esol.pth"
NORMALIZATION_PATH = ROOT_DIR / "models" / "normalization.json"

DEVICE = torch.device("cpu")


# ============================================================
# 2. GAT MODEL ARCHITECTURE
# Must match the trained Colab checkpoint
# ============================================================

class ESOLGAT(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = GATConv(
            in_channels=5,
            out_channels=16,
            heads=4,
            concat=True
        )

        self.conv2 = GATConv(
            in_channels=64,
            out_channels=16,
            heads=4,
            concat=True
        )

        self.conv3 = GATConv(
            in_channels=64,
            out_channels=64,
            heads=1,
            concat=True
        )

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(64)

        # IMPORTANT:
        # These names match the saved checkpoint:
        # head.0.weight, head.0.bias
        # head.3.weight, head.3.bias
        self.head = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x, edge_index, batch):

        # Graph attention layer 1
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = torch.relu(x)

        # Graph attention layer 2
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = torch.relu(x)

        # Graph attention layer 3
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = torch.relu(x)

        # Convert atom-level features into a molecule representation
        x = global_mean_pool(x, batch)

        # Predict molecular solubility
        x = self.head(x)

        return x.view(-1)


# ============================================================
# 3. LOAD NORMALIZATION VALUES
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

if not NORMALIZATION_PATH.exists():
    raise FileNotFoundError(
        f"Normalization file not found: {NORMALIZATION_PATH}"
    )

with open(
    NORMALIZATION_PATH,
    "r",
    encoding="utf-8"
) as file:
    normalization = json.load(file)

FEATURE_MEAN = torch.tensor(
    normalization["mean"],
    dtype=torch.float32
)

FEATURE_STD = torch.tensor(
    normalization["std"],
    dtype=torch.float32
)


# ============================================================
# 4. CONVERT SMILES INTO A MOLECULAR GRAPH
# ============================================================

def smiles_to_graph(smiles: str) -> Data:
    """
    Convert a valid SMILES string into a PyTorch Geometric graph.

    Node features:
    1. Atomic number
    2. Atom degree
    3. Formal charge
    4. Total number of hydrogen atoms
    5. Aromatic indicator

    Edges:
    - Each chemical bond is represented in both directions.
    """

    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError(
            "SMILES must be a non-empty string."
        )

    smiles = smiles.strip()

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(
            f"Invalid SMILES string: {smiles}"
        )

    atom_features = []

    for atom in mol.GetAtoms():

        features = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetTotalNumHs(),
            int(atom.GetIsAromatic())
        ]

        atom_features.append(features)

    x = torch.tensor(
        atom_features,
        dtype=torch.float32
    )

    # Apply the training normalization
    x = (
        x - FEATURE_MEAN
    ) / (
        FEATURE_STD + 1e-8
    )

    edges = []

    for bond in mol.GetBonds():

        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()

        # Undirected chemical bond represented both ways
        edges.append([start, end])
        edges.append([end, start])

    if len(edges) > 0:

        edge_index = torch.tensor(
            edges,
            dtype=torch.long
        ).t().contiguous()

    else:

        # Handle molecules with a single atom and no bonds
        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

    # One molecule in this graph
    batch = torch.zeros(
        x.size(0),
        dtype=torch.long
    )

    return Data(
        x=x,
        edge_index=edge_index,
        batch=batch
    )


# ============================================================
# 5. LOAD TRAINED MODEL
# ============================================================

def load_model():

    model = ESOLGAT().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    # Support a direct state_dict or a wrapped checkpoint
    if (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(
        checkpoint,
        strict=True
    )

    model.eval()

    return model


model = load_model()


# ============================================================
# 6. PREDICT SOLUBILITY
# ============================================================

def predict_solubility(smiles: str) -> float:
    """
    Predict aqueous solubility as logS (mol/L).

    This is a model estimate, not a laboratory measurement.
    """

    graph = smiles_to_graph(smiles).to(DEVICE)

    model.eval()

    with torch.no_grad():

        prediction = model(
            graph.x,
            graph.edge_index,
            graph.batch
        )

    return float(prediction.item())


# ============================================================
# 7. OPTIONAL: CONVERT LOGS TO MOL/L
# ============================================================

def predict_solubility_mol_l(smiles: str) -> float:
    """
    Convert predicted logS into mol/L:
    solubility = 10 ** logS
    """

    log_s = predict_solubility(smiles)

    return 10 ** log_s


# ============================================================
# 8. TEST THE MODEL
# ============================================================

if __name__ == "__main__":

    test_smiles = "CCCC=C"

    try:

        log_s = predict_solubility(test_smiles)
        mol_l = predict_solubility_mol_l(test_smiles)

        print("\nESOL GAT Prediction")
        print("-" * 35)

        print("SMILES:", test_smiles)

        print(
            f"Predicted logS: {log_s:.6f}"
        )

        print(
            f"Estimated solubility: {mol_l:.6f} mol/L"
        )

    except Exception as error:

        print("Prediction failed:")
        print(error)