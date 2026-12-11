# 03 - System Architecture

This document describes the complete system architecture of the Molecular AI Platform. It illustrates how data flows from the user's browser, through the backend validation layers, into the PyTorch models, and back to the frontend.

---

## 1. High-Level Architecture Diagram

```mermaid
graph TD
    User([User]) -->|Inputs SMILES String| React[React Frontend]
    
    subgraph Frontend Ecosystem
        React -->|SMILES Validation| UI[UI Components]
        UI -->|Axios POST /api/molecule/analyze| API_Call[API Client]
    end
    
    API_Call -->|HTTP Request| FastAPI[FastAPI Backend]
    
    subgraph Backend Ecosystem
        FastAPI --> Routing[API Router]
        Routing --> MoleculeService[backend/services/molecule.py]
        MoleculeService --> RDKit[RDKit Engine]
        RDKit --> PubChem[PubChem API Lookup]
    end
    
    subgraph AI Engine (integrated_app/adapters.py)
        Routing --> ModelRegistry[Registry & Adapters]
        ModelRegistry --> ToxCast[ToxCast GINE]
        ModelRegistry --> Delaney[Delaney GAT]
        ModelRegistry --> QM9[QM9 GCN]
        ModelRegistry --> BindingDB[BindingDB GAT+CNN]
    end
    
    RDKit -->|Graph Nodes & Edges| ModelRegistry
    ToxCast -->|Tensor Output| PostProcess[Result Serialization]
    PostProcess -->|JSON Response| React
    React -->|Render Visuals| Recharts[Recharts & 3Dmol.js]
```

---

## 2. Component Explanations & Data Flow

### Step 1: User Input & Frontend
The system entry point is the React application (`frontend/src/App.tsx`). The user provides a SMILES string (e.g., `CC(=O)Oc1ccccc1C(=O)O` for Aspirin). For Drug-Target Affinity (BindingDB), the user must also provide a target protein sequence (Amino Acids). 
- **Action:** The frontend performs basic string validation and sends a JSON payload to the FastAPI server.

### Step 2: Backend Orchestration (`backend/main.py`)
The FastAPI application receives the request on designated endpoints (e.g., `/api/molecule/analyze` or `/api/predict`).
- **Action:** It relies on Pydantic schemas (`backend/schemas.py`) to strictly validate the incoming data types before processing.

### Step 3: Cheminformatics Processing (`backend/services/molecule.py`)
Before AI prediction can occur, the text string must be converted into physical chemistry rules.
- **RDKit:** The SMILES string is parsed into an RDKit `Mol` object. RDKit calculates standard metadata (Molecular Weight, LogP, Rotatable Bonds).
- **PubChem Lookup:** A REST call is made to the NIH PubChem database to find the common name of the molecule (e.g., translating `C1=CC=CC=C1` into "Benzene").
- **3D Generation:** RDKit generates a 3D coordinate block (SDF) using algorithms like MMFF (Merck Molecular Force Field) so the frontend can draw it later.

### Step 4: Graph Neural Network Routing (`integrated_app/registry.py` & `adapters.py`)
Because the project contains multiple independently trained models, it uses a **Registry and Adapter Pattern**.
- **The Registry:** Determines which PyTorch model to load based on the user's selection (ToxCast, QM9, etc.).
- **The Adapters:** Act as a bridge. For example, the `QM9Adapter` takes the SMILES string, manually reconstructs the specific 11-dimensional node features required by the PyTorch Geometric QM9 dataset, and prepares a PyTorch `Data` object (Graph).

### Step 5: Model Inference (PyTorch)
The PyTorch `Data` object (containing `x` for node features and `edge_index` for bonds) is passed into the trained GNN weights (`.pth` files).
- **Message Passing:** The neural network executes forward propagation.
- **Output:** The model outputs a raw Tensor. For ToxCast, this is a tensor of 617 logits. For QM9, this is a single float value (Dipole Moment).

### Step 6: Post-Processing & Frontend Delivery
The Adapter takes the raw PyTorch Tensor, applies activation functions if necessary (like Sigmoid for probabilities), and converts it into standard Python dictionaries/lists.
- **Delivery:** FastAPI serializes this into a JSON HTTP Response.
- **Visualization:** The React frontend receives the JSON. `3dmol.js` interprets the SDF block to render the rotating molecule, and Recharts parses the prediction arrays to build interactive bar charts and grids.
