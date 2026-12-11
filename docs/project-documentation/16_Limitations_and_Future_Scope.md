# 16 - Limitations and Future Scope

This document separates the actual current limitations of the system from potential future features that could be implemented.

---

## 1. Actual Current Limitations

- **2D Topological Restriction:** The system relies entirely on 2D mathematical graphs generated from SMILES strings. It does not ingest explicit 3D atomic coordinates (XYZ files). While RDKit is used to generate a 3D SDF block for *visualization* on the frontend, the actual PyTorch Neural Networks do not use this 3D data. This limits accuracy for highly complex quantum properties that depend on how a molecule folds in 3D space.
- **Hardware Bottlenecks:** The BindingDB model (Drug-Target Affinity) is exceptionally massive. It requires significant CPU/GPU RAM to load the vocabulary and the Hybrid CNN+GAT weights. Running the inference on a basic laptop CPU may take a few seconds per prediction.
- **ToxCast Dataset Imbalance:** 95% of chemicals in ToxCast are non-toxic. The model struggles slightly with predicting the minority toxic classes perfectly. While the `Weighted GINE` attempted to fix this, it caused too many false positives. The current `Improved GINE` is a compromise, but it is not infallible.
- **Explainability Integration:** While a highly advanced GNNExplainer script (`explain_gine.py`) exists in the backend to highlight toxic atoms in a molecule, this data is not yet piped into the React frontend.

## 2. Future Scope (Improvements)

- **3D Graph Neural Networks:** Implement advanced architectures like **SchNet** or **DimeNet**. These networks process explicit 3D distances between atoms, vastly improving predictions for quantum chemistry tasks like Dipole Moment (QM9).
- **Generative AI for Drug Design:** The current system is purely predictive (it scores an existing molecule). A future scope would integrate a Generative Diffusion Model or VAE. If the ToxCast model predicts a drug is toxic, the generative model could automatically suggest a chemical modification to remove the toxicity while retaining the drug's efficacy.
- **Full Explainability Dashboard:** The React frontend could be upgraded to display the `GNNExplainer` outputs. When a drug is flagged as toxic, the 3D viewer could highlight the exact Carbon ring responsible for the toxicity in glowing red.
- **Cloud Deployment (MLOps):** Wrap the FastAPI backend in a Docker container, host it on AWS or Google Cloud Run, and use TorchServe to manage the heavy `.pth` weights in a highly scalable production environment.
