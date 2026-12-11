import sys
from pathlib import Path

# Add project root to path so we can import integrated_app modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.schemas import (
    MoleculeAnalyzeRequest,
    MoleculeAnalyzeResponse,
    PredictionRequest,
    PredictionResponse,
    MoleculeCombineRequest,
    MoleculeCombineResponse,
    AttachableAtomsRequest,
    AttachableAtomsResponse,
    LinkerInfo,
    MultiMoleculeCombineRequest,
    MultiMoleculeCombineResponse
)
from backend.services.molecule import analyze_molecule
from backend.services.combiner import (
    combine_molecules,
    find_possible_combinations,
    LINKER_LIBRARY,
    get_attachable_atoms
)
from integrated_app.registry import get_adapter
from rdkit import Chem
from typing import List

app = FastAPI(title="Molecular AI Platform API")

# Configure CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to the frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
def health_check():
    return {"status": "ok", "message": "Molecular AI Backend is running."}

@app.get("/api/molecule/linkers", response_model=List[LinkerInfo])
def get_linkers():
    return LINKER_LIBRARY

@app.post("/api/molecule/attachable-atoms", response_model=AttachableAtomsResponse)
def fetch_attachable_atoms(req: AttachableAtomsRequest):
    try:
        mol = Chem.MolFromSmiles(req.smiles.strip())
        if mol is None:
            raise HTTPException(status_code=400, detail=f"Invalid SMILES string: '{req.smiles}'")
        atoms = get_attachable_atoms(mol)
        return AttachableAtomsResponse(smiles=req.smiles, atoms=atoms)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/molecule/combine", response_model=MoleculeCombineResponse)
def combine(req: MoleculeCombineRequest):
    try:
        result = combine_molecules(
            smiles_a=req.smiles_a,
            smiles_b=req.smiles_b,
            strategy=req.strategy or "auto",
            linker_type=req.linker_type or "direct",
            atom_idx_a=req.atom_idx_a,
            atom_idx_b=req.atom_idx_b,
            custom_linker=req.custom_linker
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Molecular combination failed: {str(e)}")

@app.post("/api/molecule/combine-multi", response_model=MultiMoleculeCombineResponse)
def combine_multi(req: MultiMoleculeCombineRequest):
    try:
        result = find_possible_combinations(
            smiles_list=req.smiles_list,
            strategy=req.strategy or "auto",
            linker_type=req.linker_type or "direct",
            only_real_life=True if req.only_real_life is None else req.only_real_life,
            max_options=req.max_options or 8,
            custom_linker=req.custom_linker,
            selected_option_smiles=req.selected_option_smiles
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multi-molecule combination failed: {str(e)}")

@app.post("/api/molecule/analyze", response_model=MoleculeAnalyzeResponse)
def analyze(req: MoleculeAnalyzeRequest):
    try:
        result = analyze_molecule(req.smiles)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/api/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    try:
        adapter = get_adapter(req.property)
        if req.property.startswith("BindingDB"):
            result = adapter.predict(req.smiles, req.target_seq)
        else:
            result = adapter.predict(req.smiles)
            
        return PredictionResponse(property=req.property, result=result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)

