# 05 - Datasets and Data Processing

This document outlines the four distinct datasets used in this project, explaining their biological/chemical context and how they are processed for machine learning.

---

## 1. ToxCast (EPA Toxicity Forecaster)

- **Purpose:** To predict in-vitro biological toxicity.
- **Number of Samples:** ~8,500 molecules.
- **Target Variables:** 617 distinct biological targets (assays).
- **What is an Assay?** An assay is a specific biological test. For example, the EPA will drop a chemical onto a petri dish containing human liver cells to see if the cells die. If they do, that is a "Positive (1)" for that specific assay. Another assay might test if the chemical binds to estrogen receptors.
- **Why there are 617 targets:** Toxicity is not a single concept. A drug can be perfectly safe for the liver but cause genetic mutations. Therefore, the dataset predicts 617 different mechanisms of toxicity simultaneously (Multi-task learning).
- **Missing Labels & Masking:** The EPA did not test every chemical against every single assay. The dataset has many missing values (`NaN`). The code handles this by creating a boolean `mask` tensor. During training, the loss function *only* calculates error on assays where the `mask` is `True`, completely ignoring untested assays.

## 2. QM9 (Quantum Chemistry)

- **Purpose:** To predict highly complex quantum mechanical properties.
- **Number of Samples:** ~134,000 small organic molecules.
- **Target Variables:** The project focuses on predicting the **Dipole Moment** (Target index 0).
- **Dataset-Specific Properties:** All molecules in this dataset are very small (up to 9 heavy atoms of C, O, N, F). The molecules also contain explicit Hydrogen atoms in their graphs, which must be carefully reconstructed in the backend via `RDKit`'s `AddHs()` function before making predictions.
- **Prediction Task:** Regression (predicting a continuous floating-point number, measured in Debye units).

## 3. Delaney / ESOL (Aqueous Solubility)

- **Purpose:** To predict how well a chemical dissolves in water.
- **Number of Samples:** ~1,128 compounds.
- **Target Variables:** LogS (Logarithm of the aqueous solubility in mol/L).
- **Dataset-Specific Problem:** If a drug cannot dissolve in the stomach or bloodstream, it cannot reach the target protein. Solubility prediction is arguably the most critical early filter in pharmacokinetics (ADME).
- **Prediction Task:** Regression.

## 4. BindingDB (Drug-Target Affinity)

- **Purpose:** To predict how tightly a drug (the key) binds to a target protein (the lock).
- **Target Variables:** Binding affinities measured in `IC50`, `Kd`, `Ki`, and `EC50`.
  - *IC50:* Half maximal inhibitory concentration (how much drug is needed to inhibit a biological process by 50%). Lower = Better/Tighter fit.
- **Molecular Representation:** This dataset requires TWO inputs. 
  1. The Drug: Represented as a standard SMILES string and converted to a graph.
  2. The Target Protein: Represented as a 1D string of amino acids (e.g., `METGLY...`).
- **Data Processing (Vocab):** The amino acid string is tokenized using a vocabulary built from the massive `IC50_bind.tsv` database. This converts letters into integers so the 1D-CNN can process the protein.

---

## 5. Universal Preprocessing Steps

Across all datasets, the following preprocessing steps are executed:
1. **SMILES Validation:** RDKit attempts to parse the string. If it fails (invalid chemistry), the molecule is dropped.
2. **Feature Extraction:** Atomic numbers, charges, and hybridizations are extracted.
3. **Tensor Conversion:** Lists of features are converted into `torch.Tensor` objects, which are highly optimized matrices used by PyTorch for GPU acceleration.
