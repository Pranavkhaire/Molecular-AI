# Comprehensive Dataset Analysis

This project integrates four of the most critical datasets in computational chemistry and drug discovery. Below is a detailed breakdown of each dataset, what it is used for, the neural network architecture trained on it, and its performance metrics.

---

## 1. ToxCast (Toxicity Prediction)
**The Dataset:** 
Created by the US Environmental Protection Agency (EPA), ToxCast is a massive high-throughput screening dataset. It contains data on thousands of chemicals tested across **617 different biological assays** (e.g., testing if a chemical disrupts endocrine receptors, damages liver cells, or causes genetic mutations).

**The Objective:**
To predict the probability of a chemical triggering a toxic response across all 617 assays simultaneously. Because the data is highly imbalanced (most chemicals are safe, very few are toxic), we evaluate it using ROC-AUC rather than standard accuracy.

**Model & Accuracy:**
- **Architecture:** Improved GINE (Graph Isomorphism Network with Edge features). It uses 19 atom features and 14 bond features over 3 hidden layers with residual connections.
- **Accuracy:** **83.16% ROC-AUC**. This is a highly robust score, meaning the AI is capable of correctly distinguishing between a toxic and non-toxic interaction 83% of the time.

---

## 2. QM9 (Quantum Chemistry)
**The Dataset:**
QM9 is a gold-standard dataset in computational chemistry containing ~134,000 stable, small organic molecules made of Carbon, Hydrogen, Oxygen, Nitrogen, and Fluorine. It maps out highly complex quantum mechanical properties that normally take supercomputers hours to calculate per molecule (using a method called DFT).

**The Objective:**
To predict the **Dipole Moment** of a molecule (Target Index 0). The dipole moment tells us how electrical charge is distributed across a molecule, which dictates how it interacts with electric fields and other molecules (like water).

**Model & Accuracy:**
- **Architecture:** GCN (Graph Convolutional Network) utilizing an 11-dimensional node feature representation (including atomic number, hybridization, and aromaticity).
- **Accuracy:** **0.65 MAE** (Mean Absolute Error) and **64% R² Score**. The model successfully captures 64% of the variance in quantum electrical properties across all 134,000 molecules with an average error of only 0.65 Debye.

---

## 3. Delaney / ESOL (Aqueous Solubility)
**The Dataset:**
Also known as the ESOL dataset (Estimated SOLubility), this was created by John Delaney. It contains the structures and experimentally measured water solubility values (measured in LogS) for over a thousand compounds.

**The Objective:**
To predict the **LogS** value of a molecule, which tells us how well it dissolves in water. This is arguably the most important property in early drug discovery, because if a pill cannot dissolve in the human stomach/bloodstream, it cannot cure a disease!

**Model & Architecture:**
- **Architecture:** GAT (Graph Attention Network).
- **Why GAT?** Attention mechanisms allow the AI to "focus" on specific parts of a molecule. For example, the AI learns to pay massive attention to "Hydroxyl (OH)" groups because it knows those make a chemical highly water-soluble, while ignoring long chains of carbon.

---

## 4. BindingDB (Drug-Target Interaction)
**The Dataset:**
BindingDB is a massive public, web-accessible database of measured binding affinities, focusing chiefly on the interactions of proteins considered to be drug-targets with small, drug-like molecules. 

**The Objective:**
To predict **Drug-Target Affinity (DTA)**. If a virus or disease receptor is a "lock", the drug is the "key". We want to know exactly how tightly the key fits into the lock. The model predicts scores for four metrics: **IC50, Kd, Ki, and EC50**.

**Model & Architecture:**
- **Architecture:** A Hybrid PyTorch Model (GAT + 1D-CNN).
- **How it works:** This is the most complex model in the platform. 
  1. The drug molecule (the key) is processed as a mathematical graph using a **Graph Attention Network (GAT)**.
  2. The target protein (the lock) is simply a long string of Amino Acids (like `METGLY...`). This is processed using a **1-Dimensional Convolutional Neural Network (CNN)** (the same math used in image recognition, but applied to text).
  3. The AI merges the drug's graph-fingerprint with the protein's CNN-fingerprint and passes them through dense linear layers to output a final binding affinity score (p-score).
