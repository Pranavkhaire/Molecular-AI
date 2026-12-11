# Molecular AI Platform: Detailed Project Overview

This document provides a deep dive into the technology stack, architecture, and scientific models used in the Molecular AI project. You can use this as a comprehensive guide to explain your project from top to bottom.

---

## 1. Executive Summary
The **Molecular AI Platform** is a full-stack, AI-driven application that replaces slow, expensive physical chemistry laboratory experiments with instantaneous neural network predictions. 

By inputting a text-based chemical structure (SMILES), the platform constructs a mathematical Graph representation of the molecule and feeds it into **Graph Neural Networks (GNNs)** to predict its solubility, toxicity, quantum properties, and binding affinity to proteins.

---

## 2. Technology Stack (What We Used)

The project is built on a modern, decoupled architecture featuring a highly interactive web frontend and a mathematically heavy Python AI backend.

### Frontend (User Interface)
- **React (v19) & TypeScript:** The core framework for building the interactive web UI, ensuring type safety and robust component architecture.
- **Vite:** A lightning-fast build tool used to serve and bundle the React application.
- **3Dmol.js:** An advanced WebGL-based library used to render the 3D atomic structures and ball-and-stick models of the chemicals directly in the browser.
- **Recharts:** Used to render beautiful charts and graphs (e.g., showing the probabilities of different toxicity assays).
- **Axios:** For making asynchronous HTTP requests to the backend API.

### Backend (API & Processing)
- **Python (v3.13):** The core programming language for the backend and AI models.
- **FastAPI:** A high-performance web framework used to create the REST API endpoints that the frontend talks to.
- **Uvicorn:** The ASGI server that runs the FastAPI application.
- **RDKit:** An open-source cheminformatics software. It is responsible for parsing SMILES strings, calculating chemical descriptors (like molecular weight or LogP), and extracting the exact 2D/3D atom and bond configurations to build graphs.

### Artificial Intelligence & Machine Learning
- **PyTorch:** The foundational Deep Learning framework used to construct and train all neural networks.
- **PyTorch Geometric (PyG):** A specialized library built on top of PyTorch designed specifically for Deep Learning on Graphs (like molecules).
- **Pandas / NumPy:** For data manipulation and processing inside the model adapters.

### Alternative / Prototype UI
- **Streamlit:** We also have a Streamlit app (`integrated_app/app.py`) which serves as a rapid-prototyping Python-native dashboard.

---

## 3. How the Architecture Works (Data Flow)

Here is the exact step-by-step pipeline of how data flows from the user to the AI and back:

1. **User Input:** The user types a SMILES string (e.g., `Cn1c(=O)c2c(ncn2C)n(C)c1=O` for Caffeine) into the React frontend.
2. **Metadata Fetching:** 
   - The React app sends the SMILES to the FastAPI `/api/molecule/analyze` endpoint.
   - The backend uses **RDKit** to validate the molecule, calculates its chemical properties (like rotatable bonds, hydrogen bond donors, exact mass), and generates a 3D structural block (SDF).
   - It also calls the **PubChem API** to fetch the common name of the drug.
3. **Graph Construction:** When the user hits "Predict", the backend runs the molecule through RDKit again. It treats every atom as a **Node** (with features like atomic number, charge, hybridization) and every bond as an **Edge** (with features like bond type, aromaticity).
4. **Neural Network Inference:** 
   - The constructed Graph is passed into the specific PyTorch Geometric model (GCN, GAT, or GINE) loaded in the `adapters.py` registry.
   - The model performs "Message Passing", where atoms share information with their neighbors to understand the 3D shape and chemistry of the whole molecule.
5. **Results Display:** The PyTorch model outputs a raw tensor, which the backend formats into JSON and sends back to the React frontend. React then visualizes this using Recharts and metric cards.

---

## 4. Deep Dive into the AI Models & Accuracies

We trained four specialized neural networks for different chemical tasks:

### A. Toxicity Prediction (ToxCast)
- **The Task:** Predicting whether a molecule will cause adverse biological reactions across 617 different toxicological assays.
- **The Model:** **Improved GINE** (Graph Isomorphism Network with Edge features).
- **Architecture Details:** GINE is particularly powerful because it incorporates *edge features* (bond types) into its message passing, which is crucial for chemistry. It takes 19 node features and 14 edge features.
- **Accuracy:** **83.1% ROC-AUC** (Global). This means the model is highly capable (83% of the time) of distinguishing between toxic and non-toxic interactions.

### B. Quantum Chemistry (QM9)
- **The Task:** Predicting the Dipole Moment (electrical charge distribution) of a molecule.
- **The Model:** **GCN** (Graph Convolutional Network).
- **Architecture Details:** Uses an 11-dimensional node feature representation.
- **Accuracy:** Achieved an **R² Score of 64%** with a Mean Absolute Error (MAE) of **0.65 Debye**.

### C. Aqueous Solubility (Delaney / ESOL)
- **The Task:** Predicting LogS (how well a drug dissolves in water), which is a critical factor in whether a human body can absorb a pill.
- **The Model:** **GAT** (Graph Attention Network).
- **Architecture Details:** GAT uses "Attention mechanisms" to assign different weights to different neighboring atoms. This allows the AI to learn that certain functional groups (like OH groups) are far more important for water solubility than others.

### D. Drug-Target Interaction (BindingDB)
- **The Task:** Predicting the binding affinity (how strongly they stick together) between a drug molecule and a target protein (like a virus receptor).
- **The Model:** **Hybrid GAT + 1D-CNN**.
- **Architecture Details:** 
  - The drug's graph is processed by a **Graph Attention Network (GAT)**.
  - The protein's amino acid sequence (which is a long string of letters) is processed by a **1D Convolutional Neural Network (CNN)**.
  - The two resulting embeddings are concatenated (merged) and passed through dense linear layers to output the final binding affinity score (p-score).
