
from pathlib import Path
import math

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rdkit import Chem
from rdkit.Chem import AllChem

from src.predictor import predict_solubility


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="ESOL GAT Solubility API",
    description=(
        "Predict aqueous solubility using a trained GAT model "
        "and generate 3D molecular structures using RDKit."
    ),
    version="1.2.0",
)


# =========================================================
# CORS CONFIGURATION
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# REQUEST MODEL
# =========================================================

class MoleculeRequest(BaseModel):
    smiles: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Molecule represented as a SMILES string",
    )


# =========================================================
# HELPER: VALIDATE SMILES
# =========================================================

def parse_smiles(smiles: str):
    """
    Validate the input SMILES and return an RDKit molecule.
    """

    smiles = smiles.strip()

    if not smiles:
        raise ValueError("Please enter a SMILES string.")

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(
            "Invalid SMILES string. Please check your input."
        )

    canonical_smiles = Chem.MolToSmiles(mol)

    return smiles, canonical_smiles, mol


# =========================================================
# HELPER: SOLUBILITY INTERPRETATION
# =========================================================

def interpret_solubility(log_s: float):
    """
    These are interface labels only.
    They are not experimentally validated categories.
    """

    if log_s >= 0:
        return "Higher predicted solubility"

    elif log_s >= -2:
        return "Moderate predicted solubility"

    elif log_s >= -4:
        return "Lower predicted solubility"

    else:
        return "Very low predicted solubility"


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "message": "ESOL GAT API is running",
    }


# =========================================================
# PREDICTION ENDPOINT
# =========================================================

@app.post("/api/predict")
def predict(request: MoleculeRequest):

    try:
        smiles, canonical_smiles, mol = parse_smiles(
            request.smiles
        )

        # -------------------------------------------------
        # GAT MODEL PREDICTION
        # -------------------------------------------------

        log_s = float(
            predict_solubility(smiles)
        )

        # Prevent invalid numerical output.
        if not math.isfinite(log_s):
            raise ValueError(
                "The model returned a non-finite prediction."
            )

        # -------------------------------------------------
        # CONVERT LOG SOLUBILITY TO MOL/L
        # -------------------------------------------------

        # logS = log10(solubility in mol/L)
        solubility = 10 ** log_s

        # -------------------------------------------------
        # INTERPRETATION
        # -------------------------------------------------

        category = interpret_solubility(log_s)

        # -------------------------------------------------
        # RESPONSE
        # IMPORTANT:
        # Return BOTH logS and predicted_logS.
        # This supports frontend code using either name.
        # -------------------------------------------------

        return {
            "success": True,

            "smiles": smiles,
            "canonical_smiles": canonical_smiles,

            "logS": log_s,
            "predicted_logS": log_s,

            "estimated_solubility_mol_L": solubility,
            "unit": "mol/L",

            "category": category,

            "note": (
                "This is a model estimate, not a laboratory "
                "measurement. The category is an interface "
                "label, not a validated scientific threshold."
            ),
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        print("Prediction error:", repr(error))

        raise HTTPException(
            status_code=500,
            detail=(
                "Prediction failed. Check the backend "
                "terminal for details."
            ),
        )


# =========================================================
# 3D MOLECULAR STRUCTURE ENDPOINT
# =========================================================

@app.post("/api/structure")
def generate_structure(request: MoleculeRequest):

    try:
        smiles, canonical_smiles, mol = parse_smiles(
            request.smiles
        )

        # -------------------------------------------------
        # ADD HYDROGENS
        # -------------------------------------------------

        mol_3d = Chem.AddHs(mol)

        # -------------------------------------------------
        # GENERATE 3D COORDINATES
        # -------------------------------------------------

        params = AllChem.ETKDGv3()
        params.randomSeed = 42

        result = AllChem.EmbedMolecule(
            mol_3d,
            params,
        )

        if result != 0:
            raise ValueError(
                "RDKit could not generate a 3D structure "
                "for this molecule."
            )

        # -------------------------------------------------
        # GEOMETRY OPTIMIZATION
        # -------------------------------------------------

        optimization_status = "not_available"

        if AllChem.MMFFHasAllMoleculeParams(mol_3d):

            status = AllChem.MMFFOptimizeMolecule(
                mol_3d,
                maxIters=200,
            )

            optimization_status = (
                "converged"
                if status == 0
                else "not_converged"
            )

        elif AllChem.UFFHasAllMoleculeParams(mol_3d):

            status = AllChem.UFFOptimizeMolecule(
                mol_3d,
                maxIters=200,
            )

            optimization_status = (
                "converged"
                if status == 0
                else "not_converged"
            )

        # -------------------------------------------------
        # CONVERT TO MOL BLOCK
        # -------------------------------------------------

        mol_block = Chem.MolToMolBlock(mol_3d)

        if not mol_block:
            raise ValueError(
                "Could not convert the molecule "
                "to a MOL block."
            )

        # -------------------------------------------------
        # RESPONSE
        # Return multiple compatible structure field names.
        # -------------------------------------------------

        return {
            "success": True,

            "smiles": smiles,
            "canonical_smiles": canonical_smiles,

            "format": "mol",

            "mol_block": mol_block,
            "molBlock": mol_block,
            "sdf": mol_block,

            "optimization": optimization_status,

            "message": (
                "3D structure generated successfully"
            ),
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        print("3D structure error:", repr(error))

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not generate the 3D molecular "
                "structure. Check the backend terminal."
            ),
        )


# =========================================================
# SERVE FRONTEND
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FRONTEND_DIR = PROJECT_ROOT / "frontend"

if FRONTEND_DIR.exists():

    app.mount(
        "/",
        StaticFiles(
            directory=FRONTEND_DIR,
            html=True,
        ),
        name="frontend",
    )