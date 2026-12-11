# 06 - GNN Models

This project implements four specialized neural network architectures. They are not combined into a single mega-model; rather, they are independent PyTorch models optimized for their specific chemical datasets.

---

## 1. GCN (Graph Convolutional Network) - Used for QM9
- **Model Name:** `MolecularGCN`
- **Concept:** A GCN works exactly like a convolutional neural network (CNN) used in image recognition, but applied to graphs. It aggregates information from neighboring atoms ("Message Passing"). If an oxygen atom is connected to a carbon atom, the GCN updates the oxygen's mathematical vector by adding a weighted version of the carbon's vector.
- **Architecture:** 
  - Input Features: 11 (Atomic properties).
  - Hidden Dimensions: 64.
  - Readout Layer: `global_mean_pool` (averages all atom vectors into one molecule vector).
- **Why it is used here:** QM9 consists of extremely small molecules where basic atomic neighbor aggregation is sufficient to estimate the dipole moment.

## 2. GINE (Graph Isomorphism Network with Edge Features) - Used for ToxCast
- **Model Name:** `ToxCastGINE`
- **Concept:** A standard GCN ignores the types of bonds (Edge Features) connecting the atoms. However, in toxicology, the difference between a single bond and a double bond can turn a safe chemical into a lethal poison. GINE explicitly injects bond data (14 features) into the message passing step.
- **Architecture:**
  - Input Node Features: 19.
  - Input Edge Features: 14.
  - Hidden Dimensions: 128.
  - Layers: 3 `GINEConv` layers.
  - Output Dimensions: 617 (One for each ToxCast assay).
- **Hyperparameters:** ReLU activations, LayerNorm, Dropout (p=0.1), and Residual (skip) connections around each convolutional layer to prevent vanishing gradients.

## 3. GAT (Graph Attention Network) - Used for Delaney/Solubility
- **Concept:** GAT introduces an "Attention Mechanism." Instead of treating all neighboring atoms equally, GAT learns to pay more "attention" to specific atoms. For example, when predicting water solubility, the model learns to assign massive mathematical weight to Hydroxyl (-OH) groups, because it knows they form hydrogen bonds with water.
- **Why it is used here:** Solubility is heavily dictated by highly specific, localized functional groups, making Attention mechanisms ideal.

## 4. Hybrid GAT + 1D-CNN - Used for BindingDB (Drug-Target Affinity)
- **Concept:** This is a multi-modal model. We need to compare a 2D molecule against a 1D protein sequence.
- **Architecture:**
  1. **Drug Pathway:** Uses a GAT (Graph Attention Network) to process the SMILES graph and extract a 128-dimensional embedding.
  2. **Protein Pathway:** Uses a 1D Convolutional Neural Network (1D-CNN) to read the amino acid text sequence. 1D-CNNs slide a "window" across the text to find repeating patterns (motifs) in the protein, outputting a 128-dimensional embedding.
  3. **Fusion:** The drug vector and protein vector are concatenated (joined together) into a 256-dimensional vector and passed through dense, fully-connected Linear layers to predict the final binding affinity (`IC50`).
