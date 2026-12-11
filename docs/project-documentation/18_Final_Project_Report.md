# 18 - Final Project Report

## 1. Title
**Molecular AI Platform: A Multi-Task Deep Graph Neural Network Approach for Chemical Property and Toxicity Prediction**

## 2. Abstract
The traditional drug discovery pipeline requires extensive laboratory synthesis and high-throughput physical screening, demanding immense time and financial resources. This project presents a unified computational chemistry platform that leverages Graph Neural Networks (GNNs) to instantaneously predict critical pharmacological properties—including aqueous solubility, quantum electrical distribution, in-vitro biological toxicity, and drug-target binding affinity—directly from 2D molecular representations (SMILES). By integrating multiple independent models (GCN, GINE, GAT, and CNN architectures) optimized for specific datasets (QM9, Delaney, ToxCast, and BindingDB) via a decoupled FastAPI backend and interactive React frontend, this system serves as a highly scalable virtual screening tool.

## 3. Introduction & Problem Statement
Early-stage drug discovery is characterized by a high attrition rate, where over 90% of theoretical compounds fail in clinical trials due to unforeseen toxicity or poor pharmacokinetics (such as low solubility). Synthesizing and physically assaying a single compound can cost thousands of dollars. The problem is clear: researchers need a rapid, highly accurate computational method to filter out unviable compounds *before* entering the laboratory.

## 4. Motivation & Objectives
The motivation of this project is to democratize and accelerate pharmaceutical research by providing an intuitive AI dashboard. The primary objectives are:
1. To process raw SMILES strings into mathematically valid molecular graphs.
2. To train robust PyTorch-based neural networks capable of handling severe class imbalances (e.g., ToxCast toxicity).
3. To unify distinct predictive models under a single API architecture, making the computational tools accessible via a modern web interface.

## 5. Existing System vs. Proposed System
- **Existing Systems:** Often rely on rigid, hand-crafted chemical fingerprints (like ECFP or MACCS keys) fed into traditional machine learning algorithms (Random Forests, SVMs). They often lack interactive visual interfaces and struggle to capture complex 3D molecular topology.
- **Proposed System:** Utilizes deep Graph Neural Networks (GNNs), where the AI dynamically learns its own spatial feature representations via message passing along atomic bonds. It packages these state-of-the-art models within a full-stack, RESTful application with 3D structural visualization.

## 6. System Architecture & Methodology
The system architecture follows a distinct client-server-model pattern:
1. **Client (React):** Handles user input (SMILES) and displays real-time 3D models using `3dmol.js` alongside analytical dashboards (`Recharts`).
2. **Server (FastAPI):** Validates the input via Pydantic, queries PubChem for metadata, and uses RDKit to parse the chemical structure.
3. **AI Adapter Registry:** Routes the parsed molecule to the appropriate, dynamically-loaded PyTorch model based on the user's requested prediction task.
4. **Prediction Inference:** The specific GNN executes a forward pass on the molecular graph and returns the prediction tensor.

## 7. Technology Stack
- **Frontend:** React 19, TypeScript, Vite, Axios, Recharts, 3dmol.js.
- **Backend:** Python 3.13, FastAPI, Uvicorn, RDKit.
- **Machine Learning:** PyTorch, PyTorch Geometric, Scikit-learn, Pandas.

## 8. Datasets & GNN Architectures
1. **ToxCast:** EPA dataset covering 617 assays. Utilizes a **GINE (Graph Isomorphism Network with Edge features)** to capture critical bond-type information.
2. **QM9:** Quantum chemistry dataset. Utilizes a **GCN (Graph Convolutional Network)** for regression on the dipole moment.
3. **Delaney (ESOL):** Aqueous solubility dataset. Utilizes a **GAT (Graph Attention Network)** to focus heavily on water-binding functional groups.
4. **BindingDB:** Drug-Target dataset. Utilizes a **Hybrid Architecture** combining a GAT (for the 2D drug graph) and a 1D-CNN (for the 1D protein amino acid sequence).

## 9. Evaluation Metrics and Results
- **ToxCast Performance:** Evaluated using ROC-AUC due to the extreme class imbalance (most chemicals are safe, few are toxic). The improved GINE model achieved a global **ROC-AUC of 83.16%**. A weighted-loss variant was also trained but resulted in a lower global score (72.8%) due to over-prediction of minority toxic classes.
- **QM9 Performance:** Evaluated using regression metrics. The GCN model achieved a Mean Absolute Error (**MAE) of 0.65 Debye** and an **R² score of 64%**.

## 10. Limitations and Future Scope
- **Current Limitations:** The system currently relies exclusively on 2D topological graphs generated from SMILES strings. It does not ingest explicit 3D conformational dynamics, which are critical for extremely precise quantum chemistry predictions.
- **Future Scope:** Integrating 3D Graph Neural Networks (like SchNet or DimeNet) to process xyz spatial coordinates directly. Additionally, incorporating generative AI (like diffusion models) to not just *predict* properties, but actually *suggest* structural modifications to fix toxicity issues.

## 11. Conclusion
The Molecular AI Platform successfully demonstrates the immense utility of Graph Neural Networks in computational chemistry. By achieving high ROC-AUC scores on complex, multi-task datasets like ToxCast and integrating the inference pipelines into a robust, decoupled FastAPI and React stack, this project offers a highly viable prototype for real-world high-throughput virtual screening in drug discovery.
