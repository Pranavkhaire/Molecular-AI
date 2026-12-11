# 01 - Project Overview

## 1. Project Title
Molecular AI Platform: Deep Graph Neural Networks for Multi-Property Drug Discovery

## 2. Problem Statement
The traditional drug discovery and development pipeline is exceedingly slow, costly, and failure-prone. Synthesizing novel chemical compounds and physically testing them in a laboratory for properties like aqueous solubility, biological toxicity, quantum electrical distribution, and protein binding affinity takes months per chemical. There is a critical need for computational methods capable of instantaneously predicting these complex properties directly from a molecule's raw chemical structure to accelerate early-stage drug screening.

## 3. Motivation
If pharmaceutical companies can computationally filter out chemicals that are highly toxic, insoluble, or non-binding before they are ever synthesized, billions of dollars and years of research can be saved. Graph Neural Networks (GNNs) offer a mathematically natural way to process chemicals, treating atoms as nodes and bonds as edges, allowing Artificial Intelligence to learn fundamental rules of chemistry without manual feature engineering.

## 4. Domain
Computational Chemistry, Cheminformatics, and Deep Learning (Artificial Intelligence).

## 5. Objectives & Main Goals
- To construct a unified, full-stack web application capable of multi-task molecular property prediction.
- To train and deploy specialized Graph Neural Networks (GCN, GINE, GAT, and Hybrid GAT+CNN) optimized for distinct chemical tasks.
- To validate the AI models against real-world, high-throughput screening data (e.g., EPA ToxCast).
- To provide an interactive, intuitive frontend that bridges the gap between complex AI operations and human researchers, complete with 3D molecular visualization.

## 6. Target Users & Real-World Application
- **Target Users:** Pharmacologists, computational chemists, and biology researchers.
- **Real-World Application:** High-throughput virtual screening (HTVS). Researchers can upload lists of thousands of theoretical drug candidates, and the system instantly flags those that are predicted to be toxic or insoluble, allowing scientists to focus their physical lab resources exclusively on the most promising compounds.

## 7. System Input and Output
- **What the system accepts (Input):** 
  - A SMILES string (Simplified Molecular-Input Line-Entry System), which is a text-based representation of a 2D chemical structure (e.g., `CC(=O)Oc1ccccc1C(=O)O` for Aspirin).
  - For binding affinity, it also accepts an Amino Acid target sequence (e.g., `METGLY...`).
- **What the system produces (Output):** 
  - 3D spatial coordinate blocks (SDF).
  - Chemical metadata (molecular weight, hydrogen bond donors, exact mass).
  - Machine learning predictions (probabilities of toxicity, LogS solubility scores, Debye dipole moments, and pIC50 binding affinity scores).
- **What the system DOES NOT predict:** 
  - It does not generate or design new molecules from scratch (it is a predictive model, not a generative model). 
  - It does not predict in-vivo human clinical trial outcomes (it predicts in-vitro assay interactions and physics-based properties).

## 8. Major Features & Components
1. **React Web UI:** A dynamic dashboard built with Vite and React 19, featuring `3dmol.js` for interactive 3D chemical rendering.
2. **FastAPI Backend:** A high-speed API layer that validates SMILES and orchestrates predictions.
3. **Cheminformatics Engine:** Powered by RDKit, it instantly transforms 2D text into 3D mathematical graphs representing atomic features and bonds.
4. **PyTorch AI Engine:** A registry of pre-trained GNN models loaded dynamically based on the requested property.

## 9. High-Level Workflow
1. User enters a SMILES string on the frontend.
2. The frontend sends the string to the FastAPI backend.
3. RDKit validates the chemical and constructs a mathematical graph (nodes = atoms, edges = bonds).
4. The graph is fed into the corresponding PyTorch Geometric neural network.
5. The neural network predicts the property.
6. The backend formats the prediction into JSON and sends it to the frontend for visualization.

## 10. Key Technologies
- **Frontend:** React, TypeScript, Vite, Tailwind CSS (assumed/standard), Recharts, 3dmol.js
- **Backend:** Python 3.13, FastAPI, Uvicorn
- **AI/ML:** PyTorch, PyTorch Geometric, RDKit, Pandas, Scikit-learn
- **Prototyping:** Streamlit

## 11. Key Datasets & Models
- **ToxCast:** EPA Toxicity dataset (617 assays). Uses an **Improved GINE** model to predict biological toxicity.
- **Delaney (ESOL):** Aqueous solubility dataset. Uses a **Graph Attention Network (GAT)** to predict LogS.
- **QM9:** Quantum chemistry dataset. Uses a **Graph Convolutional Network (GCN)** to predict the Dipole Moment.
- **BindingDB:** Drug-Target Interaction dataset. Uses a **Hybrid GAT + 1D-CNN** to predict binding affinities (IC50, Kd, Ki, EC50).

## 12. Main Results
- **ToxCast:** Achieved a global ROC-AUC of 83.16%, demonstrating strong capability in identifying toxic interactions despite heavy class imbalance.
- **QM9:** Achieved an R² Score of 64% and an MAE of 0.65 Debye for dipole moment predictions.
- (BindingDB and Delaney models are functionally integrated and utilize state-of-the-art attention architectures, though explicit raw metric logs are not found in the current repository tree).

## 13. Project Scope
The scope is strictly limited to the predictive modeling of chemical and biological properties based on 2D topological graph structures derived from SMILES. It currently does not encompass 3D molecular dynamics simulations, protein folding (like AlphaFold), or de novo drug generation.
