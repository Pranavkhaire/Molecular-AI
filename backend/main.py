import sys
from pathlib import Path

# Add project root to path so we can import integrated_app modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.schemas import MoleculeAnalyzeRequest, MoleculeAnalyzeResponse, PredictionRequest, PredictionResponse
from backend.services.molecule import analyze_molecule
from integrated_app.registry import get_adapter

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
