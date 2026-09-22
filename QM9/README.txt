QM9 GCN Molecular Property Prediction Project

Target: QM9 target index 0 = Dipole Moment

This package contains:
1. Complete QM9 GCN training/model code
2. Interactive Gradio application code
3. Trained model weights, if uploaded
4. Test predictions and metrics, if uploaded
5. Training/validation loss graph, if uploaded
6. Actual-vs-predicted graph, if uploaded

Model:
- 3 GCNConv layers
- Hidden size 64
- Global mean pooling
- Linear 64 -> 32 -> 1
- MSELoss
- Adam, learning rate 0.001
- 50 epochs
- Batch size 128
- Seed 42

Representation:
- Atoms are nodes
- Bonds are edges
- PyTorch Geometric QM9 graphs
- No SMILES, RDKit, rdmol, or fingerprints
