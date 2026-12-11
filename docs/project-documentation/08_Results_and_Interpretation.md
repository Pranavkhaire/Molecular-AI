# 08 - Results and Interpretation

This document details the final verified results of the trained models and explains how to interpret the model outputs.

---

## 1. Verified Model Performance

| Dataset | Model Architecture | Metric | Score | Status |
|---------|--------------------|--------|-------|--------|
| **ToxCast** | Improved GINE | Global ROC-AUC | **83.16%** (0.831) | Deployed in App |
| **ToxCast** | Baseline GCN | Global ROC-AUC | 82.66% (0.826) | Deprecated |
| **ToxCast** | Weighted GINE | Global ROC-AUC | 72.80% (0.728) | Deprecated |
| **QM9** | GCN | MAE | **0.65 Debye** | Deployed in App |
| **QM9** | GCN | R² Score | **64.00%** | Deployed in App |

*(Note: Delaney GAT and BindingDB GAT+CNN models are fully integrated and actively perform inference in the application, but absolute raw test set logs were not generated/persisted in the repository).*

---

## 2. Interpretation of ToxCast Results

**"Does the model predict general toxicity?"**
No. A chemical is rarely just "toxic." It is toxic *in a specific biological way*. The ToxCast model outputs 617 independent probabilities. 

**Understanding Positive vs Negative Labels:**
- If the model predicts `0.95` for Assay 503 (Estrogen Receptor binding), it means there is a 95% probability this drug will bind to estrogen receptors and disrupt human hormones.
- If it predicts `0.01` for Assay 12 (Liver cell death), it is 99% sure it will not kill liver cells.
- A single molecule can (and often does) have wildly different results across assays.

**Why the "Weighted GINE" Failed:**
By forcing the neural network to prioritize rare toxins 100x more than safe chemicals (via `BCEWithLogitsLoss pos_weight`), the model became overly paranoid. It began flagging harmless chemicals as toxic (False Positives). This plummeted the global ROC-AUC from 83% to 72%. Thus, the standard "Improved GINE" was selected for final deployment.

---

## 3. Interpretation of QM9 Results
The QM9 model predicts the Dipole Moment, measured in Debye.
- The MAE of 0.65 means that if the true dipole moment of a molecule is 2.00 Debye, our AI is likely to guess somewhere between 1.35 and 2.65 Debye. 
- Considering that calculating this number precisely requires solving massive Schrödinger wave equations on supercomputers for hours, the fact that our GCN predicts it in milliseconds with 64% variance capture is a tremendous achievement for rapid virtual screening.
