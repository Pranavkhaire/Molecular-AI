import pandas as pd
import torch

from rdkit import Chem
from torch_geometric.data import Data


# -----------------------------------
# Load dataset
# -----------------------------------

df = pd.read_csv("data/toxcast_data.csv")


# -----------------------------------
# Get first molecule
# -----------------------------------

smiles = df["smiles"].iloc[0]

print("SMILES:")
print(smiles)


# -----------------------------------
# Convert SMILES to molecule
# -----------------------------------

mol = Chem.MolFromSmiles(smiles)

if mol is None:
    print("Invalid SMILES")
    exit()


# -----------------------------------
# Create node features
# -----------------------------------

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


# -----------------------------------
# Create edges
# -----------------------------------

edge_list = []

for bond in mol.GetBonds():

    start = bond.GetBeginAtomIdx()
    end = bond.GetEndAtomIdx()

    # Add both directions
    edge_list.append([start, end])
    edge_list.append([end, start])


edge_index = torch.tensor(
    edge_list,
    dtype=torch.long
).t().contiguous()


# -----------------------------------
# Get toxicity labels
# -----------------------------------

labels = df.iloc[0, 1:].values.astype(float)

# Replace missing labels temporarily
labels = torch.tensor(
    labels,
    dtype=torch.float
)

# Replace NaN with 0 for this TEST ONLY
labels = torch.nan_to_num(
    labels,
    nan=0.0
)


# -----------------------------------
# Create PyTorch Geometric graph
# -----------------------------------

graph = Data(
    x=x,
    edge_index=edge_index,
    y=labels
)


# -----------------------------------
# Display graph
# -----------------------------------

print("\n================================")
print("       MOLECULAR GRAPH")
print("================================")

print("\nNode feature matrix (x):")
print(graph.x)

print("\nEdge index:")
print(graph.edge_index)

print("\nLabels:")
print(graph.y)

print("\nGraph summary:")
print(graph)

print("\nNumber of nodes:", graph.num_nodes)
print("Number of edges:", graph.num_edges)
print("Number of node features:", graph.num_node_features)
print("Number of labels:", graph.y.shape[0])