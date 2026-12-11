# 10 - Backend and API

This document details the FastAPI backend, which acts as the crucial bridge between the web interface and the heavy PyTorch AI models.

---

## 1. Technical Stack
- **Framework:** FastAPI (Python 3.13)
- **Server:** Uvicorn (ASGI)
- **Validation:** Pydantic
- **Entry Point:** `backend/main.py`

## 2. API Endpoints

The backend exposes three distinct RESTful endpoints.

### Endpoint 1: Health Check
| Attribute | Detail |
|-----------|--------|
| **Endpoint** | `GET /api/health` |
| **Input** | None |
| **Output** | `{"status": "ok", "message": "Molecular AI Backend is running."}` |
| **Purpose** | Used by the frontend or infrastructure monitors to verify the API is alive. |

### Endpoint 2: Molecule Analysis
| Attribute | Detail |
|-----------|--------|
| **Endpoint** | `POST /api/molecule/analyze` |
| **Input (JSON)** | `{"smiles": "CCO"}` |
| **Output (JSON)** | `{"smiles": "CCO", "name": "Ethanol", "molecular_weight": 46.07, "logp": -0.001, "sdf_block": "...3d coords..."}` |
| **Processing** | Passes the SMILES to `backend/services/molecule.py`. RDKit validates the SMILES and generates the 3D SDF coordinates. PubChem is queried to find the common chemical name. |
| **Purpose** | To rapidly validate user input and provide the frontend with the 3D coordinates necessary to draw the molecule. |

### Endpoint 3: AI Prediction
| Attribute | Detail |
|-----------|--------|
| **Endpoint** | `POST /api/predict` |
| **Input (JSON)** | `{"smiles": "CCO", "property": "ToxCast", "target_seq": null}` |
| **Output (JSON)** | `{"property": "ToxCast", "result": [{"Assay": "TOX21...", "Probability": 0.95}, ...]}` |
| **Processing** | Uses the `get_adapter` function from `integrated_app/registry.py` to route the SMILES string to the correct PyTorch wrapper (e.g., `ToxCastAdapter`). The adapter performs the graph construction, runs PyTorch inference, and returns the raw output. |
| **Purpose** | The core engine of the platform. Executes the machine learning models on demand. |

## 3. Data Validation and Error Handling
FastAPI uses Pydantic schemas (defined in `backend/schemas.py`) to enforce strict typing.
- If the frontend sends `{ "smiles": 123 }`, FastAPI will automatically reject it with a `422 Unprocessable Entity` before the RDKit engine ever runs.
- If RDKit detects an impossible chemical (e.g., a Carbon atom with 6 bonds), the `analyze_molecule` function raises a `ValueError`. `main.py` catches this and returns a clean `400 Bad Request` to the frontend with the error detail, preventing a complete server crash.

## 4. CORS Configuration
Because the React frontend runs on a different port (usually 5173) than the backend (8000), Cross-Origin Resource Sharing (CORS) is explicitly enabled in `main.py` using `CORSMiddleware` (`allow_origins=["*"]`), ensuring the browser does not block the API requests.
