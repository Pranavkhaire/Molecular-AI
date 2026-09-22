import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

# Add project root to sys.path to allow importing src modules
ROOT_DIR = Path(__file__).parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.create_improved_dataset import smiles_to_graph
from src.improved_model import ToxCastGINE

NUM_TASKS = 617
CHECKPOINT_PATH = ROOT_DIR / "models" / "best_improved_model.pth"
DATA_PATH = ROOT_DIR / "data" / "toxcast_data.csv"

@st.cache_resource
def load_model():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    model = ToxCastGINE(
        input_features=19,
        edge_features=14,
        hidden_features=128,
        output_features=NUM_TASKS,
        dropout=0.1,
    )
    
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {CHECKPOINT_PATH}")
        
    state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device

@st.cache_data
def get_assay_names():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, nrows=0)
    return df.columns[1:].tolist()

def predict_smiles(smiles, model, device):
    """Run inference for a single SMILES string."""
    # Dummy labels and source_row for inference graph construction
    dummy_labels = np.full(NUM_TASKS, np.nan)
    
    # Reuse the exact graph construction logic used during training
    graph = smiles_to_graph(smiles, dummy_labels, source_row=0)
    if graph is None:
        raise ValueError(f"Could not construct graph from SMILES: {smiles}")
        
    graph = graph.to(device)
    
    # Assign batch index 0 to all nodes for a single graph
    graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=device)
    
    with torch.no_grad():
        logits = model(graph)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        
    return probs
