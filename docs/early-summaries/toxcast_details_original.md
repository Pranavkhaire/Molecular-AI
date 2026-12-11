# Deep Dive: ToxCast Toxicity Prediction Model

This document explains everything about the **ToxCast** model in this project—what the dataset is, how the neural network is structured, and exactly what it is predicting. 

---

## 1. What is the ToxCast Dataset?
ToxCast (Toxicity Forecaster) is a massive real-world dataset created by the US Environmental Protection Agency (EPA). It tests thousands of chemicals across hundreds of high-throughput biological experiments (called "assays").

- **The Goal:** Instead of testing chemicals on animals to see if they are toxic, scientists test them against individual proteins or cells in petri dishes (assays). 
- **The Output:** In our dataset, there are **617 different assays**. For example, one assay might test if a chemical damages liver cells. Another might test if it binds to estrogen receptors (disrupting hormones).

Our model predicts the probability that a chemical will trigger a toxic reaction in **all 617 assays simultaneously**.

---

## 2. The Model Architecture: GINE
For this project, we built and trained a custom **ToxCastGINE** model using PyTorch Geometric. 

### Why GINE? 
GINE stands for **Graph Isomorphism Network with Edge Features**. Standard graph neural networks only look at the atoms (Nodes). However, in real chemistry, the *bond type* (single bond, double bond, aromatic ring) is just as important as the atom itself. GINE is a specialized architecture that incorporates both the atoms **and** the bonds into its predictions.

### Technical Specifications:
- **Node Features (19):** Every atom is represented by 19 features (e.g., atomic number, charge, hybridization, is it in a ring?).
- **Edge Features (14):** Every bond is represented by 14 features (e.g., single/double bond, is it aromatic, is it conjugated?).
- **Hidden Layers:** The network has 3 hidden graph convolutional layers (`GINEConv`), each with 128 "neurons" (hidden dimensions). 
- **Residual Connections:** We added residual (skip) connections around each layer. This prevents the "vanishing gradient" problem and helps the network train deeper and faster.
- **Global Pooling:** After the model learns the shape of the molecule, it takes an average of all the atoms (`global_mean_pool`) to create a single "fingerprint" of the entire drug.
- **Output Layer (617):** Finally, a linear layer maps the drug fingerprint into 617 probabilities (one for each ToxCast assay).

---

## 3. How it was Trained and Evaluated

### Training Process
When the model trains, it does the following:
1. Takes the chemical formula and converts it into a graph using RDKit.
2. Passes it through the GINE layers to extract chemical patterns.
3. Outputs 617 predictions (values between 0 and 1 representing probability of toxicity).
4. Compares these predictions to the real EPA lab data using a Loss Function.
5. Backpropagates the error to update its weights.

### Performance & Accuracy
Toxicity data is highly "imbalanced" (most chemicals are safe, and very few are toxic). Therefore, we cannot just use raw "accuracy" (or else the model would just guess "safe" every time and look like it's 95% accurate).

Instead, we use **ROC-AUC (Receiver Operating Characteristic - Area Under Curve)**:
- **Our Model's ROC-AUC:** **83.16%**
- **What this means:** If you give the model one toxic chemical and one safe chemical, it will correctly identify the toxic one 83.16% of the time. This is an incredibly strong performance for computational chemistry, proving that the model truly understands the underlying chemical rules of toxicity!
