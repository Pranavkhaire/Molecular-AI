
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predictor import (
    predict_solubility,
    predict_solubility_mol_l,
)

app = FastAPI(
    title="ESOL GAT Solubility API",
    description="Predict aqueous solubility from molecular SMILES.",
    version="1.0.0",
)

# Allow requests from your local HTML frontend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this before public deployment.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    smiles: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Molecule represented as a SMILES string",
    )


class PredictionResponse(BaseModel):
    smiles: str
    predicted_logS: float
    estimated_solubility_mol_L: float
    unit: str
    note: str


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "message": "ESOL GAT API is running",
    }


@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        smiles = request.smiles.strip()

        if not smiles:
            raise ValueError("Please enter a SMILES string.")

        log_s = predict_solubility(smiles)
        mol_l = predict_solubility_mol_l(smiles)

        return PredictionResponse(
            smiles=smiles,
            predicted_logS=log_s,
            estimated_solubility_mol_L=mol_l,
            unit="mol/L",
            note=(
                "This is a model estimate, "
                "not a laboratory measurement."
            ),
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the backend terminal.",
        )


# Serve the HTML frontend from the same FastAPI server.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

if FRONTEND_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=FRONTEND_DIR, html=True),
        name="frontend",
    )