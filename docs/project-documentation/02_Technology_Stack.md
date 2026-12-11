# 02 - Technology Stack

This document details the complete technology stack used in the Molecular AI Platform. All technologies listed below have been verified against the project's source code, `package.json`, and `requirements.txt` files.

---

## 1. Frontend (User Interface)

| Technology | What it is | Why it is used | Where it is used |
|------------|------------|----------------|------------------|
| **React (v19)** | A JavaScript library for building user interfaces. | Allows for building a dynamic, reactive, single-page application (SPA) where the user doesn't need to reload the page to see predictions. | `frontend/src/` (Core UI logic) |
| **TypeScript** | A strongly typed programming language that builds on JavaScript. | Catches errors during development and ensures that the API responses match expected data structures. | Throughout the `frontend/` codebase. |
| **Vite** | A modern, lightning-fast frontend build tool. | Replaces older tools like Webpack or Create-React-App to provide instant server start and hot module replacement. | `frontend/vite.config.ts` and build scripts. |
| **3Dmol.js** | A WebGL-based library for molecular visualization. | Crucial for rendering interactive, 3D spatial representations (ball-and-stick models) of the chemicals. | `MoleculeViewer3D.tsx` component. |
| **Recharts** | A composable charting library built on React components. | Used to build visual dashboards, such as the probability distribution of toxicity assays. | `ToxCastDashboard.tsx` component. |
| **Lucide React** | An open-source icon library. | Provides clean, modern SVG icons for the user interface. | Imported across various UI components. |
| **Axios** | A promise-based HTTP client for the browser. | Used to send HTTP POST/GET requests to the FastAPI backend. | `frontend/src/api.ts` |

---

## 2. Backend (API & Processing)

| Technology | What it is | Why it is used | Where it is used |
|------------|------------|----------------|------------------|
| **Python 3.13** | A high-level, interpreted programming language. | It is the absolute industry standard for Artificial Intelligence, data science, and cheminformatics. | Throughout `backend/`, `integrated_app/`, and all model folders. |
| **FastAPI** | A modern, high-performance web framework for building APIs with Python. | Exceptionally fast, provides automatic data validation via Pydantic, and handles asynchronous requests perfectly. | `backend/main.py` |
| **Uvicorn** | An ASGI (Asynchronous Server Gateway Interface) web server implementation. | Used to serve the FastAPI application and handle concurrent HTTP requests from the React frontend. | Server startup commands. |
| **Streamlit** | An open-source app framework for Machine Learning and Data Science. | Used to build a rapid, alternative Python-native user interface for testing the integrated models before writing the React frontend. | `integrated_app/app.py` |

---

## 3. Machine Learning & Cheminformatics

| Technology | What it is | Why it is used | Where it is used |
|------------|------------|----------------|------------------|
| **RDKit** | A collection of cheminformatics and machine learning software. | Translates SMILES text strings into actual chemical objects. Extracts atomic numbers, hybridizations, bond types, and calculates 2D/3D coordinates to feed into the AI. | `backend/services/molecule.py` and dataset creation scripts. |
| **PyTorch** | An open-source machine learning framework developed by Meta. | Provides the core tensor operations, loss functions, and neural network layers used to train the models. | All files in `src/` directories across `ToxCast`, `QM9`, etc. |
| **PyTorch Geometric (PyG)** | A library for deep learning on irregularly structured data (Graphs). | Molecules are not flat images or text; they are mathematical graphs. PyG provides the specific neural network layers (`GCNConv`, `GINEConv`) needed to process atoms and bonds. | Model architecture files (e.g., `improved_model.py`). |
| **NumPy & Pandas** | Fundamental packages for scientific computing and data manipulation in Python. | Used heavily in the backend and training scripts to manipulate CSV datasets, calculate metrics, and process PyTorch tensors. | Throughout model evaluation and `adapters.py`. |
| **Scikit-learn** | A machine learning library for Python. | Used for calculating advanced evaluation metrics, specifically the `roc_auc_score` for the imbalanced ToxCast dataset. | `ToxCast/src/train_improved.py` |

---

## 4. Data & Formats

- **SMILES (Simplified Molecular-Input Line-Entry System):** The primary input text format used to describe the 2D structure of molecules.
- **PT Files (`.pt` / `.pth`):** PyTorch serialization format. Used to save both the generated graph datasets (e.g., `train_graphs.pt`) and the trained neural network weight checkpoints (e.g., `gat_dta_model_ic50.pth`).
- **CSV / TSV:** Used for raw dataset storage (e.g., `toxcast_data.csv`, `IC50_bind.tsv`).
- **SDF Blocks:** 3D structural data formats generated by the backend and passed to the frontend to render the visual 3D model.

---

## 5. Development Ecosystem

- **Virtual Environments (`venv`):** Python's standard tool for creating isolated environments to prevent dependency conflicts (especially critical for complex libraries like RDKit and PyTorch).
- **npm (Node Package Manager):** Used to manage and install all dependencies for the React frontend.
- **oxlint:** A linter configured in the frontend (`.oxlintrc.json`) to enforce JavaScript/TypeScript code quality.
