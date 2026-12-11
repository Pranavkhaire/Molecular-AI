# 12 - Project File Structure

This document maps out the complete, verified file structure of the Molecular AI project repository. It categorizes the codebase into its logical boundaries and explains the purpose of the most critical files.

---

## 1. Complete Project Tree

```text
Molecular-AI/
├── backend/
│   ├── main.py
│   ├── schemas.py
│   └── services/
│       └── molecule.py
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   └── src/
│       ├── App.tsx
│       ├── api.ts
│       └── components/
│           ├── MoleculeViewer3D.tsx
│           ├── ToxCastDashboard.tsx
│           └── ... (UI components)
├── integrated_app/
│   ├── app.py
│   ├── adapters.py
│   └── registry.py
├── ToxCast/
│   ├── README.md
│   ├── models/
│   │   └── best_improved_model.pth
│   ├── data/
│   │   ├── toxcast_data.csv
│   │   └── train_graphs_improved.pt
│   ├── results/
│   │   ├── final_model_comparison.csv
│   │   └── ... (plots & metrics)
│   └── src/
│       ├── model.py
│       ├── improved_model.py
│       └── train_improved_weighted.py
├── QM9/
│   ├── qm9_metrics.csv
│   ├── qm9_gcn_dipole_model.pth
│   └── 01_QM9_GCN_Training_Code.txt
├── Delaney/
│   ├── README.md
│   ├── models/
│   │   └── best_gat_esol.pth
│   └── src/
│       └── predictor.py
└── Drugs to send/ (BindingDB)
    ├── README.md
    ├── app.py
    ├── dta_engine.py
    ├── IC50_bind.tsv
    └── gat_dta_model_ic50.pth (and kd, ki, ec50 .pth files)
```

---

## 2. Core File Explanations

### The Backend (`/backend/`)
- **`backend/main.py`**: The main entry point for the FastAPI server. It defines the REST API routes (`/api/molecule/analyze` and `/api/predict`), configures CORS, and handles HTTP exceptions.
- **`backend/schemas.py`**: Contains Pydantic models that validate the incoming JSON data from the React frontend to ensure no malformed data crashes the AI models.
- **`backend/services/molecule.py`**: Houses the RDKit logic for calculating raw chemical properties (like molecular weight, LogP) and generating the 3D SDF blocks used by the frontend visualization.

### The Application Integrator (`/integrated_app/`)
- **`integrated_app/app.py`**: A secondary, Python-native Streamlit dashboard used for rapid prototyping of the AI models before the React frontend was built.
- **`integrated_app/registry.py`**: A dictionary-based registry that maps human-readable dropdown selections (e.g., "QM9 — Dipole Moment") to their corresponding adapter classes.
- **`integrated_app/adapters.py`**: A critical file. It contains wrapper classes (e.g., `QM9Adapter`, `BindingDBAdapter`) that dynamically load the independent model files from their respective directories, handle dataset-specific graph generation rules, and execute PyTorch inference.

### The Models (`/ToxCast/`, `/QM9/`, etc.)
- **`ToxCast/src/improved_model.py`**: Defines the `ToxCastGINE` PyTorch neural network class.
- **`ToxCast/src/train_improved_weighted.py`**: The training loop script that reads `toxcast_graphs.pt`, calculates loss weights for the highly imbalanced toxicity classes, executes backpropagation, and saves the `.pth` weights.
- **`Drugs to send/dta_engine.py`**: The core PyTorch engine for the BindingDB model. It defines the Graph Attention Network (GAT) for drugs, the 1D-CNN for proteins, and handles the text tokenization vocabulary logic.
- **`*.pth` files**: PyTorch state dictionaries. These are the saved mathematical weights of the neural networks after they have finished training.

### The Frontend (`/frontend/`)
- **`frontend/src/App.tsx`**: The main React layout. It manages the global state (current SMILES string, selected model, prediction results).
- **`frontend/src/api.ts`**: Contains the Axios fetch logic to communicate with `backend/main.py`.
- **`frontend/src/components/MoleculeViewer3D.tsx`**: A wrapper component around `3dmol.js` that takes an SDF block string and renders the interactive 3D chemical structure on an HTML canvas.
