import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool
from rdkit import Chem

# 1. Rebuild Vocabulary Safely
try:
    df_vocab = pd.read_csv('IC50_bind.tsv', sep='\t')
    unique_amino_acids = set("".join(df_vocab['target_seq'].dropna().unique()))
except FileNotFoundError:
    unique_amino_acids = set('ACDEFGHIKLMNPQRSTVWY')

aa_to_int = {aa: i+1 for i, aa in enumerate(sorted(unique_amino_acids))}
aa_to_int['PAD'] = 0
MAX_SEQ_LEN = 1000

# 2. Helper Functions
def encode_sequence(seq):
    encoded = [aa_to_int.get(aa, 0) for aa in seq[:MAX_SEQ_LEN]]
    padded = encoded + [0] * (MAX_SEQ_LEN - len(encoded))
    return torch.tensor(padded, dtype=torch.long)

def get_atom_features(atom):
    return [
        atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(),
        atom.GetNumRadicalElectrons(), int(atom.GetIsAromatic()),
        atom.GetTotalNumHs(), atom.GetValence(Chem.ValenceType.IMPLICIT), int(atom.IsInRing())
    ]

def get_bond_features(bond):
    return [int(bond.GetBondTypeAsDouble()), int(bond.GetIsAromatic())]

def smiles_to_graph(smiles, affinity=0):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return None
    x = torch.tensor([get_atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float)
    edge_indices, edge_attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices += [[i, j], [j, i]]
        bond_feat = get_bond_features(bond)
        edge_attrs += [bond_feat, bond_feat]
    if len(edge_indices) > 0:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([[affinity]], dtype=torch.float))

# 3. Architecture
class GATPredictor(nn.Module):
    def __init__(self, node_in_dim=8, gnn_hidden=64, vocab_size=len(aa_to_int)+1, cnn_hidden=64):
        super(GATPredictor, self).__init__()
        self.gat1 = GATConv(node_in_dim, gnn_hidden, heads=2, concat=True)
        self.gat2 = GATConv(gnn_hidden * 2, gnn_hidden, heads=2, concat=True)
        self.gat3 = GATConv(gnn_hidden * 2, gnn_hidden * 2, heads=1, concat=False)
        
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=32, padding_idx=0)
        self.conv1d_1 = nn.Conv1d(in_channels=32, out_channels=cnn_hidden, kernel_size=8)
        self.conv1d_2 = nn.Conv1d(in_channels=cnn_hidden, out_channels=cnn_hidden * 2, kernel_size=8)
        
        self.fc1 = nn.Linear(gnn_hidden * 2 + cnn_hidden * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)
        
    def forward(self, x, edge_index, batch_idx, target_seq):
        drug = F.elu(self.gat1(x, edge_index))
        drug = F.elu(self.gat2(drug, edge_index))
        drug = F.elu(self.gat3(drug, edge_index))
        drug = global_mean_pool(drug, batch_idx)
        
        seq = target_seq.view(drug.size(0), -1)
        protein = self.embedding(seq).permute(0, 2, 1)
        protein = F.relu(self.conv1d_1(protein))
        protein = nn.MaxPool1d(kernel_size=2)(protein)
        protein = F.relu(self.conv1d_2(protein))
        protein = nn.AdaptiveMaxPool1d(1)(protein).squeeze(2)
        
        concat_features = torch.cat((drug, protein), dim=1)
        pred = F.relu(self.fc1(concat_features))
        pred = F.relu(self.fc2(pred))
        return self.out(pred)

# 4. The Core Function Your Friend Will Call
def generate_profile(smiles, target_seq):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights = {
        'IC50': 'gat_dta_model_ic50.pth',
        'Kd': 'gat_dta_model_kd.pth',
        'Ki': 'gat_dta_model_ki.pth',
        'EC50': 'gat_dta_model_ec50.pth'
    }
    
    graph_data = smiles_to_graph(smiles)
    if graph_data is None: return "Error parsing SMILES."
    
    encoded_seq = encode_sequence(target_seq).unsqueeze(0).to(device) 
    x = graph_data.x.to(device)
    edge_index = graph_data.edge_index.to(device)
    batch = torch.zeros(x.size(0), dtype=torch.long).to(device)
    
    results = {}
    model_inf = GATPredictor().to(device)
    
    for name, weight_path in weights.items():
        try:
            model_inf.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
            model_inf.eval()
            with torch.no_grad():
                pred = model_inf(x, edge_index, batch, encoded_seq)
                results[name] = f"{pred.item():.4f}"
        except FileNotFoundError:
            results[name] = "N/A"
            
    # Format exactly how you requested
    return f"--- Predicted Affinity Profile (-log10 M) ---\nIC50: {results['IC50']}   Kd: {results['Kd']}   Ki: {results['Ki']}   EC50: {results['EC50']}"