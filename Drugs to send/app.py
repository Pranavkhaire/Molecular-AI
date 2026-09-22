import re
import math
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os

from rdkit import Chem
from rdkit.Chem import AllChem

# Import the inference engine as a black box
from dta_engine import generate_profile

app = FastAPI(title="Drug-Target Affinity (DTA) API")

# Setup CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    smiles: str
    target_seq: str

class MoleculeRequest(BaseModel):
    smiles: str

def parse_profile(profile_str: str):
    """
    Parses the string output from dta_engine.generate_profile
    Expected format: 
    --- Predicted Affinity Profile (-log10 M) ---
    IC50: 3.4887   Kd: 2.2785   Ki: 4.5627   EC50: 3.8472
    """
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
    
    # Calculate concentrations from pX (-log10 M)
    enriched_results = {}
    for key, p_val in scores.items():
        if p_val is None:
            enriched_results[key] = {"p_score": None, "concentration": None, "unit": "N/A", "affinity_tier": "N/A"}
            continue
            
        # concentration in M
        conc_molar = math.pow(10, -p_val)
        
        # Convert to appropriate unit
        if conc_molar < 1e-6:
            conc = conc_molar * 1e9
            unit = "nM"
        elif conc_molar < 1e-3:
            conc = conc_molar * 1e6
            unit = "µM"
        else:
            conc = conc_molar * 1e3
            unit = "mM"
            
        # Determine tier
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

def generate_3d_molblock(smiles: str) -> str:
    """Generate a 3D MolBlock from SMILES using RDKit."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.AddHs(mol)
        # Attempt to generate 3D coordinates
        res = AllChem.EmbedMolecule(mol, randomSeed=42)
        if res == -1:
            # Fallback if standard embedding fails
            AllChem.Compute2DCoords(mol)
        else:
            AllChem.UFFOptimizeMolecule(mol)
        return Chem.MolToMolBlock(mol)
    except Exception as e:
        print(f"3D generation error: {e}")
        return None

@app.post("/api/predict")
def predict_affinity(req: PredictRequest):
    try:
        raw_output = generate_profile(req.smiles, req.target_seq)
        results = parse_profile(raw_output)
        
        # Also generate 3D mol block for frontend convenience
        mol_block = generate_3d_molblock(req.smiles)
        
        return {
            "status": "success", 
            "predictions": results,
            "mol3d": mol_block
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/mol3d")
def get_mol3d(req: MoleculeRequest):
    mol_block = generate_3d_molblock(req.smiles)
    if not mol_block:
        raise HTTPException(status_code=400, detail="Could not generate 3D coordinates for SMILES")
    return {"mol3d": mol_block}

@app.get("/api/health")
def health_check():
    return {"status": "ok"}

# Optional: Serve built frontend if it exists
if os.path.isdir("frontend/dist"):
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)