import os
import sys
from pathlib import Path
import importlib.util
import math
import re
import numpy as np
import torch
from torch_geometric.data import Data, Batch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    # Temporarily add the module's parent directory to sys.path to allow its internal imports
    parent_dir = str(Path(file_path).parent)
    grandparent_dir = str(Path(file_path).parent.parent)
    
    sys.path.insert(0, parent_dir)
    sys.path.insert(0, grandparent_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(parent_dir)
        sys.path.remove(grandparent_dir)
    return module

class ToxCastAdapter:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.backends.mps.is_available() and not torch.cuda.is_available():
            self.device = torch.device("mps")
            
        # Dynamically load ToxCast inference
        inference_path = PROJECT_ROOT / "ToxCast" / "app" / "inference.py"
        self.inference_mod = load_module_from_path("toxcast_inference", str(inference_path))
        self.model, self.model_device = self.inference_mod.load_model()
        self.assay_names = self.inference_mod.get_assay_names()

    def predict(self, smiles):
        probs = self.inference_mod.predict_smiles(smiles, self.model, self.model_device)
        
        # Sort and return top results
        results = []
        for name, prob in zip(self.assay_names, probs):
            results.append({"Assay": name, "Probability": float(prob)})
            
        # Sort by probability descending
        results.sort(key=lambda x: x["Probability"], reverse=True)
        return results

class DelaneyAdapter:
    def __init__(self):
        # Dynamically load Delaney predictor
        predictor_path = PROJECT_ROOT / "Delaney" / "src" / "predictor.py"
        self.predictor_mod = load_module_from_path("delaney_predictor", str(predictor_path))
        
    def predict(self, smiles):
        log_s = self.predictor_mod.predict_solubility(smiles)
        mol_l = self.predictor_mod.predict_solubility_mol_l(smiles)
        
        return {
            "logS": log_s,
            "solubility_mol_L": mol_l
        }

class BindingDBAdapter:
    def __init__(self, property_name):
        self.property_name = property_name # EC50, IC50, Kd, Ki
        
        # Dynamically load BindingDB engine
        engine_path = PROJECT_ROOT / "Drugs to send" / "dta_engine.py"
        # Temporarily change cwd because dta_engine.py might look for 'IC50_bind.tsv' in current dir
        original_cwd = os.getcwd()
        os.chdir(str(PROJECT_ROOT / "Drugs to send"))
        try:
            self.engine_mod = load_module_from_path("bindingdb_engine", str(engine_path))
        finally:
            os.chdir(original_cwd)

    def parse_profile(self, profile_str: str):
        if "Error" in profile_str:
            raise ValueError(profile_str)
            
        pattern = r"IC50:\s*([^\s]+)\s+Kd:\s*([^\s]+)\s+Ki:\s*([^\s]+)\s+EC50:\s*([^\s]+)"
        match = re.search(pattern, profile_str)
        
        if not match:
            raise ValueError(f"Could not parse engine output: {profile_str}")
            
        def safe_float(val):
            try:
                return float(val)
            except ValueError:
                return None
                
        scores = {
            "IC50": safe_float(match.group(1)),
            "Kd": safe_float(match.group(2)),
            "Ki": safe_float(match.group(3)),
            "EC50": safe_float(match.group(4))
        }
        
        enriched_results = {}
        for key, p_val in scores.items():
            if p_val is None:
                enriched_results[key] = {"p_score": None, "concentration": None, "unit": "N/A", "affinity_tier": "N/A"}
                continue
                
            conc_molar = math.pow(10, -p_val)
            if conc_molar < 1e-6:
                conc = conc_molar * 1e9
                unit = "nM"
            elif conc_molar < 1e-3:
                conc = conc_molar * 1e6
                unit = "µM"
            else:
                conc = conc_molar * 1e3
                unit = "mM"
                
            if conc_molar < 100e-9:
                tier = "High Affinity"
            elif conc_molar < 10e-6:
                tier = "Moderate"
            else:
                tier = "Weak"
                
            enriched_results[key] = {
                "p_score": round(p_val, 4),
                "concentration": round(conc, 2),
                "unit": unit,
                "affinity_tier": tier
            }
        return enriched_results

    def predict(self, smiles, target_seq):
        if not target_seq or not target_seq.strip():
            raise ValueError("Target sequence is required for BindingDB predictions.")
            
        # Run inference for all endpoints (the original code computes all 4 if weights exist)
        original_cwd = os.getcwd()
        os.chdir(str(PROJECT_ROOT / "Drugs to send"))
        try:
            raw_output = self.engine_mod.generate_profile(smiles, target_seq)
        finally:
            os.chdir(original_cwd)
            
        parsed_results = self.parse_profile(raw_output)
        
        # Return only the requested property
        if self.property_name not in parsed_results:
            raise ValueError(f"Property {self.property_name} not available in model output.")
            
        return parsed_results[self.property_name]

# QM9 requires manual reconstruction of node features based on torch_geometric.datasets.QM9
class QM9Adapter:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        training_code_path = PROJECT_ROOT / "QM9" / "01_QM9_GCN_Training_Code.txt"
        
        # Read the training code and extract MolecularGCN class definition using regex or just exec
        with open(training_code_path, "r", encoding="utf-8") as f:
            code = f.read()
            
        # Extract MolecularGCN class
        class_match = re.search(r"class MolecularGCN\(nn\.Module\):.*?(?=\n# ==========================|$)", code, re.DOTALL)
        if not class_match:
            raise RuntimeError("Could not find MolecularGCN class in QM9 training code.")
            
        class_code = class_match.group(0)
        
        # We need imports for the class
        imports = "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom torch_geometric.nn import GCNConv, global_mean_pool\n"
        
        # Execute the class definition
        exec_globals = {}
        exec(imports + class_code, exec_globals)
        MolecularGCN = exec_globals["MolecularGCN"]
        
        # Instantiate model (QM9 has 11 node features, HIDDEN_CHANNELS is 64 in the training code)
        self.model = MolecularGCN(input_features=11, hidden_channels=64).to(self.device)
        
        # Load weights
        weight_path = PROJECT_ROOT / "QM9" / "qm9_gcn_dipole_model.pth"
        if not weight_path.exists():
            raise FileNotFoundError(f"QM9 checkpoint not found at {weight_path}")
            
        state_dict = torch.load(weight_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def _smiles_to_qm9_graph(self, smiles):
        """
        Reconstruct the 11-dimensional node features from PyTorch Geometric's QM9 dataset:
        types = {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4}
        x1 = one_hot(torch.tensor(type_idx), num_classes=5)
        x2 = torch.tensor([atomic_number, aromatic, sp, sp2, sp3, num_hs])
        x = torch.cat([x1, x2], dim=-1)
        """
        from rdkit import Chem
        from rdkit.Chem.rdchem import HybridizationType
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {smiles}")
            
        # Add hydrogens, as QM9 dataset molecules have explicit hydrogens
        mol = Chem.AddHs(mol)
            
        types = {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4}
        
        N = mol.GetNumAtoms()
        type_idx = []
        atomic_number = []
        aromatic = []
        sp = []
        sp2 = []
        sp3 = []
        num_hs = []
        
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym not in types:
                # QM9 is restricted to C, H, N, O, F
                raise ValueError(f"QM9 model only supports atoms: H, C, N, O, F. Found: {sym}")
                
            type_idx.append(types[sym])
            atomic_number.append(atom.GetAtomicNum())
            aromatic.append(1.0 if atom.GetIsAromatic() else 0.0)
            
            hybridization = atom.GetHybridization()
            sp.append(1.0 if hybridization == HybridizationType.SP else 0.0)
            sp2.append(1.0 if hybridization == HybridizationType.SP2 else 0.0)
            sp3.append(1.0 if hybridization == HybridizationType.SP3 else 0.0)
            
        z = torch.tensor(atomic_number, dtype=torch.long)
        
        rows, cols = [], []
        for bond in mol.GetBonds():
            start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            rows += [start, end]
            cols += [end, start]
            
        if len(rows) > 0:
            edge_index = torch.tensor([rows, cols], dtype=torch.long)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            
        # Compute num_hs equivalent
        row, col = edge_index
        hs = (z == 1).to(torch.float)
        
        # Equivalent to scatter(hs[row], col, dim_size=N, reduce='sum')
        num_hs_list = [0.0] * N
        for r, c in zip(row.tolist(), col.tolist()):
            num_hs_list[c] += hs[r].item()
            
        num_hs = num_hs_list
        
        x1 = torch.nn.functional.one_hot(torch.tensor(type_idx), num_classes=5).float()
        x2 = torch.tensor([atomic_number, aromatic, sp, sp2, sp3, num_hs], dtype=torch.float).t().contiguous()
        x = torch.cat([x1, x2], dim=-1)
        
        # Batch index for a single molecule
        batch = torch.zeros(x.size(0), dtype=torch.long)
        
        return Data(x=x, edge_index=edge_index, batch=batch, z=z)

    def predict(self, smiles):
        graph = self._smiles_to_qm9_graph(smiles).to(self.device)
        
        with torch.no_grad():
            graph_batch = Batch.from_data_list([graph]).to(self.device)
            prediction = self.model(graph_batch).view(-1)[0].item()
            
        return {
            "Dipole Moment": prediction,
            "Unit": "Debye"
        }
