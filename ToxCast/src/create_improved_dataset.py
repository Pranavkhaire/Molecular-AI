"""Create an edge-aware ToxCast graph dataset without touching baseline artifacts."""

from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Data


DATA_PATH = Path("data/toxcast_data.csv")
OUTPUT_PATH = Path("data/toxcast_graphs_improved.pt")
NUM_TASKS = 617

HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    Chem.rdchem.HybridizationType.UNSPECIFIED,
)
CHIRAL_TAGS = (
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
)
BOND_STEREOS = (
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
)

# Six scaled baseline-like descriptors, mass and valence, hybridization (including
# an "other" bucket), and chirality (including an "other" bucket).
NODE_FEATURE_DIM = 19
# Five bond-type buckets, conjugation/ring flags, and seven stereo buckets.
EDGE_FEATURE_DIM = 14


def one_hot_with_other(value, known_values):
    """Return one-hot values with a final bucket for unsupported enum values."""
    result = [0.0] * (len(known_values) + 1)
    try:
        result[known_values.index(value)] = 1.0
    except ValueError:
        result[-1] = 1.0
    return result


def atom_features(atom):
    """Return finite, scale-compatible, chemically meaningful atom features."""
    features = [
        atom.GetAtomicNum() / 100.0,
        atom.GetDegree() / 8.0,
        atom.GetFormalCharge() / 5.0,
        float(atom.GetIsAromatic()),
        atom.GetTotalNumHs() / 4.0,
        float(atom.IsInRing()),
        atom.GetMass() / 250.0,
        atom.GetTotalValence() / 8.0,
    ]
    features.extend(one_hot_with_other(atom.GetHybridization(), HYBRIDIZATIONS))
    features.extend(one_hot_with_other(atom.GetChiralTag(), CHIRAL_TAGS))
    assert len(features) == NODE_FEATURE_DIM
    return features


def bond_features(bond):
    """Return edge features, duplicated unchanged for both bond directions."""
    bond_type = bond.GetBondType()
    known_bond_types = (
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    )
    features = one_hot_with_other(bond_type, known_bond_types)
    features.extend([float(bond.GetIsConjugated()), float(bond.IsInRing())])
    features.extend(one_hot_with_other(bond.GetStereo(), BOND_STEREOS))
    assert len(features) == EDGE_FEATURE_DIM
    return features


def smiles_to_graph(smiles, labels, source_row):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    x = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float)

    edge_list = []
    edge_features = []
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = bond_features(bond)
        edge_list.extend(([start, end], [end, start]))
        edge_features.extend((features, features))

    if edge_list:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float)

    y = torch.tensor(labels, dtype=torch.float)
    mask = ~torch.isnan(y)
    y = torch.nan_to_num(y, nan=0.0).unsqueeze(0)
    mask = mask.unsqueeze(0)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        mask=mask,
        source_row=torch.tensor([source_row], dtype=torch.long),
    )


def validate_graphs(graphs):
    if len(graphs) != 8579:
        raise ValueError(f"Expected 8579 valid graphs, found {len(graphs)}")

    source_rows = []
    for index, graph in enumerate(graphs):
        if graph.x.ndim != 2 or graph.x.size(1) != NODE_FEATURE_DIM:
            raise ValueError(f"Graph {index}: invalid x shape {tuple(graph.x.shape)}")
        if graph.edge_index.shape != (2, graph.edge_attr.size(0)):
            raise ValueError(f"Graph {index}: edge_index and edge_attr are misaligned")
        if graph.edge_attr.ndim != 2 or graph.edge_attr.size(1) != EDGE_FEATURE_DIM:
            raise ValueError(f"Graph {index}: invalid edge_attr shape {tuple(graph.edge_attr.shape)}")
        if graph.y.shape != (1, NUM_TASKS) or graph.mask.shape != (1, NUM_TASKS):
            raise ValueError(f"Graph {index}: invalid label or mask shape")
        if graph.mask.dtype != torch.bool:
            raise TypeError(f"Graph {index}: mask must be boolean")
        if not torch.isfinite(graph.x).all() or not torch.isfinite(graph.edge_attr).all():
            raise ValueError(f"Graph {index}: non-finite molecular features")
        if not torch.isfinite(graph.y).all():
            raise ValueError(f"Graph {index}: non-finite filled labels")
        source_rows.append(int(graph.source_row.item()))

    if len(source_rows) != len(set(source_rows)):
        raise ValueError("Source rows are not unique")


def main():
    dataframe = pd.read_csv(DATA_PATH)
    if dataframe.columns[0] != "smiles" or len(dataframe.columns) - 1 != NUM_TASKS:
        raise ValueError("Expected one smiles column and exactly 617 target columns")

    target_frame = dataframe.drop(columns=["smiles"])
    graphs = []
    invalid_smiles = 0

    for source_row, smiles in enumerate(dataframe["smiles"]):
        labels = target_frame.iloc[source_row].values.astype(float)
        graph = smiles_to_graph(smiles, labels, source_row)
        if graph is None:
            invalid_smiles += 1
        else:
            graphs.append(graph)

    validate_graphs(graphs)
    if invalid_smiles != 18:
        raise ValueError(f"Expected 18 invalid SMILES, found {invalid_smiles}")

    torch.save(graphs, OUTPUT_PATH)
    print(f"Saved {len(graphs)} improved graphs to {OUTPUT_PATH}")
    print(f"Invalid SMILES: {invalid_smiles}")
    print(f"Node feature dimension: {NODE_FEATURE_DIM}")
    print(f"Edge feature dimension: {EDGE_FEATURE_DIM}")


if __name__ == "__main__":
    main()
