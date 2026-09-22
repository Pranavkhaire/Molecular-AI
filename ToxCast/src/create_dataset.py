import pandas as pd
import torch

from rdkit import Chem
from torch_geometric.data import Data


def smiles_to_graph(smiles, labels):

    # ==================================
    # Convert SMILES to RDKit molecule
    # ==================================

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    # ==================================
    # Node features
    # ==================================

    node_features = []

    for atom in mol.GetAtoms():

        features = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            int(atom.GetIsAromatic()),
            atom.GetTotalNumHs(),
            int(atom.IsInRing())
        ]

        node_features.append(features)

    x = torch.tensor(
        node_features,
        dtype=torch.float
    )

    # ==================================
    # Edges
    # ==================================

    edge_list = []

    for bond in mol.GetBonds():

        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()

        # Molecular bonds are undirected,
        # so store both directions.
        edge_list.append([start, end])
        edge_list.append([end, start])

    # Handle molecules with no bonds
    if len(edge_list) > 0:

        edge_index = torch.tensor(
            edge_list,
            dtype=torch.long
        ).t().contiguous()

    else:

        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

    # ==================================
    # Labels
    # ==================================

    labels = torch.tensor(
        labels,
        dtype=torch.float
    )

    # ==================================
    # Mask
    # ==================================

    # True  -> toxicity value exists
    # False -> toxicity value is missing

    mask = ~torch.isnan(labels)

    # Replace NaN with 0 so the tensor
    # can be used during training.
    #
    # The mask will prevent these
    # artificial zeros from affecting loss.

    labels = torch.nan_to_num(
        labels,
        nan=0.0
    )

    # ==================================
    # IMPORTANT SHAPE FIX
    # ==================================

    # Before:
    #
    # labels = [617]
    # mask   = [617]
    #
    # After:
    #
    # labels = [1, 617]
    # mask   = [1, 617]
    #
    # When PyTorch Geometric batches
    # 32 graphs:
    #
    # [1, 617] × 32
    #
    # becomes:
    #
    # [32, 617]

    labels = labels.unsqueeze(0)
    mask = mask.unsqueeze(0)

    # ==================================
    # Create PyTorch Geometric graph
    # ==================================

    graph = Data(
        x=x,
        edge_index=edge_index,
        y=labels,
        mask=mask
    )

    return graph


# ==================================
# LOAD TOXCAST DATASET
# ==================================

print("Loading ToxCast dataset...")

df = pd.read_csv(
    "data/toxcast_data.csv"
)

print(
    "Total molecules:",
    len(df)
)

print(
    "Total columns:",
    len(df.columns)
)


# ==================================
# SEPARATE SMILES AND TARGETS
# ==================================

smiles_list = df["smiles"]

target_df = df.drop(
    columns=["smiles"]
)

print(
    "Number of toxicity targets:",
    len(target_df.columns)
)


# ==================================
# CONVERT MOLECULES TO GRAPHS
# ==================================

graphs = []

invalid_smiles = 0

print("\nConverting molecules to graphs...")


for i in range(len(df)):

    smiles = smiles_list.iloc[i]

    labels = target_df.iloc[i].values.astype(float)

    graph = smiles_to_graph(
        smiles,
        labels
    )

    if graph is not None:

        graphs.append(graph)

    else:

        invalid_smiles += 1

    # Progress
    if (i + 1) % 500 == 0:

        print(
            f"Processed {i + 1}/{len(df)}"
        )


# ==================================
# DATASET RESULTS
# ==================================

print("\n================================")
print("       DATASET CREATED")
print("================================")

print(
    "Total graphs:",
    len(graphs)
)

print(
    "Invalid SMILES:",
    invalid_smiles
)


# ==================================
# INSPECT FIRST GRAPH
# ==================================

graph = graphs[0]

print("\nFirst graph:")
print(graph)

print(
    "Nodes:",
    graph.num_nodes
)

print(
    "Edges:",
    graph.num_edges
)

print(
    "Node features:",
    graph.num_node_features
)

print(
    "Target shape:",
    graph.y.shape
)

print(
    "Mask shape:",
    graph.mask.shape
)

print(
    "Valid labels:",
    graph.mask.sum().item()
)


# ==================================
# SAVE GRAPHS
# ==================================

torch.save(
    graphs,
    "data/toxcast_graphs.pt"
)

print("\nSaved to:")
print("data/toxcast_graphs.pt")