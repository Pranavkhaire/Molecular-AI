# 11 - End-to-End Project Flow

This document maps out the specific, step-by-step technical execution flow of the project, detailing exactly what happens in the code from the moment a user interacts with the UI to the moment the final prediction is rendered.

---

## 1. The Global Application Flow

The core architecture follows a standard React → FastAPI → PyTorch pipeline, but the complexity lies in the graph construction.

```text
[User] -> (Types SMILES: `CC(=O)Oc1ccccc1C(=O)O`)
   ↓
[Frontend: App.tsx / api.ts] -> (Validates input, sends POST request)
   ↓
[Backend: main.py] -> (Receives request at `/api/predict`)
   ↓
[Backend: adapters.py] -> (Routes request based on selected dataset)
   ↓
[RDKit: molecule.py] -> (Parses SMILES, validates chemical legality)
   ↓
[PyG Graph Construction] -> (Converts RDKit Mol to PyTorch `Data` object)
   ↓
[Trained Model Weights] -> (Passes `Data` object through GCN/GAT/GINE layers)
   ↓
[Adapter Output] -> (Translates raw tensor logits into human-readable floats)
   ↓
[Backend: main.py] -> (Returns JSON to frontend)
   ↓
[Frontend: Dashboard.tsx] -> (Renders charts and 3D mol representation)
```

---

## 2. Dataset-Specific Prediction Flows

Because this project integrates multiple independent models, the exact mathematical flow inside the "PyG Graph Construction" and "Trained Model Weights" steps varies drastically depending on the chosen dataset.

### A. ToxCast Flow (Toxicity)
1. **Input:** SMILES string.
2. **Graph Construction:** RDKit extracts 19 features per atom (atomic number, charge, hybridization) and 14 features per bond (bond type, aromaticity, conjugation). 
3. **Model:** The graph is passed to `ToxCastGINE` (Graph Isomorphism Network with Edge features). 
4. **Processing:** The network runs 3 layers of message passing, updating atom features using the bond features that connect them. It then applies a `global_mean_pool` to collapse the graph into a 128-dimensional vector.
5. **Output:** A final linear layer outputs a vector of size `[1, 617]`. The backend applies a Sigmoid function to convert these logits into probabilities (0 to 1) for all 617 EPA assays.

### B. QM9 Flow (Quantum Dipole Moment)
1. **Input:** SMILES string.
2. **Graph Construction:** The `QM9Adapter` explicitly strictly reconstructs the 11-dimensional node feature array expected by the PyTorch Geometric QM9 dataset (which includes a one-hot encoding of {H, C, N, O, F} and orbital data).
3. **Model:** The graph is passed to a Graph Convolutional Network (`MolecularGCN`).
4. **Processing:** Message passing occurs over the nodes. Unlike GINE, edge features (bond types) are largely ignored by the standard GCN architecture.
5. **Output:** A single floating-point number representing the Dipole Moment in Debye units.

### C. BindingDB Flow (Drug-Target Affinity)
1. **Input:** SMILES string (Drug) + Amino Acid Sequence (Target Protein).
2. **Drug Processing:** The SMILES string is converted into a graph and passed through a Graph Attention Network (GAT) to produce a "drug embedding".
3. **Target Processing:** The amino acid sequence is tokenized based on a vocabulary dictionary generated from `IC50_bind.tsv`. It is then passed through a 1-Dimensional Convolutional Neural Network (1D-CNN) to produce a "protein embedding".
4. **Fusion & Output:** The drug embedding and protein embedding are concatenated together. This merged vector passes through dense fully-connected layers to output the binding affinity p-scores (pIC50, pKd, pKi, pEC50).
