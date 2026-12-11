# 04 - Methodology and Workflow

This document details the exact methodology implemented in this project to convert raw molecular strings into deep learning predictions.

---

## 1. Complete Workflow Diagram

```mermaid
graph TD
    A[Raw Input: SMILES] --> B[SMILES Parsing & Validation]
    B --> C[Molecular Graph Creation]
    
    subgraph Feature Extraction
        C --> D[Node Features: Atoms]
        C --> E[Edge Features: Bonds]
    end
    
    D --> F[PyTorch Geometric Data Object]
    E --> F
    
    F --> G[Dataset Splitting: Train/Val/Test]
    G --> H[Graph Neural Network Training]
    
    subgraph Optimization
        H --> I[Forward Pass]
        I --> J[Loss Calculation]
        J --> K[Backpropagation & Adam Optimizer]
    end
    
    K --> L[Model Evaluation]
    L --> M[Prediction Inference]
    M --> N[Results Visualization]
```

---

## 2. Stage-by-Stage Methodology

### Stage 1: Molecular Input (SMILES)
- **Input:** A SMILES string (e.g., `CCO` for Ethanol).
- **Why it is required:** Computers cannot process 2D chemical drawings directly. SMILES is the universal 1D text standard for cheminformatics, representing structure in a highly compressed format.

### Stage 2: Molecule Parsing & Graph Creation
- **Processing:** RDKit (`Chem.MolFromSmiles`) takes the SMILES string and parses it into a valid chemical object. It verifies valency rules (e.g., ensuring Carbon does not have 5 bonds).
- **Graph Conversion:** The molecule is converted into a mathematical graph. 
  - **Nodes** = Atoms (Carbon, Oxygen, etc.).
  - **Edges** = Chemical Bonds (Single, double, etc.).

### Stage 3: Feature Extraction
- **Node Features (e.g., 19 dimensions for ToxCast):** We extract physical properties of each atom. This includes its atomic number, its electrical charge, its hybridization state (sp, sp2, sp3), and whether it is part of an aromatic ring.
- **Edge Features (e.g., 14 dimensions for ToxCast):** We extract physical properties of each bond. This includes bond type (single, double, triple, aromatic) and conjugation.
- **Why it is required:** The Graph Neural Network needs mathematical vectors, not text. These vectors provide the physical context for the AI to "learn" chemistry.

### Stage 4: Dataset Preparation & Splitting
- **Processing:** Raw CSV datasets (like `toxcast_data.csv`) are converted into massive lists of PyTorch `Data` objects. 
- **Train/Validation/Test Split:** The datasets are split (typically 80/10/10) to ensure the AI does not simply memorize the training data. For molecules, a purely random split is used here, though "scaffold splits" are often used in advanced cheminformatics (as noted in Delaney `esol_scaffold_split_indices_v2.csv`).

### Stage 5: Model Selection & Training
- **Model:** A specialized architecture is selected (GCN for QM9, GINE for ToxCast, GAT for Delaney).
- **Forward Pass:** Message passing occurs. Information from neighboring atoms is aggregated to update the feature vector of each atom.
- **Loss Function:** The difference between the model's prediction and the actual laboratory value is calculated. 
  - *ToxCast (Binary Classification):* Uses `BCEWithLogitsLoss`.
  - *QM9 (Regression):* Uses `MSELoss` (Mean Squared Error).
- **Optimization:** The Adam optimizer is used to perform backpropagation, updating the network weights to minimize the loss over multiple epochs.

### Stage 6: Prediction & Visualization
- **Input:** Unseen molecules (from the React frontend).
- **Processing:** Passed through the exact same feature extraction and trained model weights.
- **Output:** The model outputs a raw tensor. For classification, a Sigmoid activation converts it to a probability (0% to 100%).
- **Visualization:** The results are passed via REST API to the React frontend, where `Recharts` and `3dmol.js` provide the final user interpretation.
