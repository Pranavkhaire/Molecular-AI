# Deep Dive: ToxCast Toxicity Prediction Model

This document explains everything about the **ToxCast** model in this project—what the dataset is, how the neural network is structured, and exactly what it is predicting. 

---

## 1. What is the ToxCast Dataset?
ToxCast (Toxicity Forecaster) is a massive real-world dataset created by the US Environmental Protection Agency (EPA). It tests thousands of chemicals across hundreds of high-throughput biological experiments (called "assays").

- **The Goal:** Instead of testing chemicals on animals to see if they are toxic, scientists test them against individual proteins or cells in petri dishes (assays). 
- **The Output:** In our dataset, there are **617 different assays**. For example, one assay might test if a chemical damages liver cells. Another might test if it binds to estrogen receptors (disrupting hormones).

Our model predicts the probability that a chemical will trigger a toxic reaction in **all 617 assays simultaneously**.

---

## 2. The Three Models We Trained

During the development of this project, we actually trained **three** different versions of the AI to see which approach worked best. Here is the story behind each one:

### Model 1: The Baseline GCN (ROC-AUC: 82.6%)
- **What it is:** A standard Graph Convolutional Network (GCN). 
- **How it works:** It only looks at the **Atoms** (Nodes) in the molecule. It completely ignores the types of bonds (whether it's a single bond, double bond, etc.).
- **Why we built it:** We built this first just to get a "baseline score" to compare our future, more complex models against.

### Model 2: The Improved GINE (ROC-AUC: 83.1%) 🏆 *The Winner*
- **What it is:** A Graph Isomorphism Network with Edge Features (GINE).
- **How it works:** Unlike the Baseline model, GINE looks at both the **Atoms AND the Bonds**. Since the difference between a single bond and a double bond changes everything in chemistry, this model is much smarter. It uses 19 features for every atom and 14 features for every bond.
- **Why we built it:** To prove that adding chemical bond information (Edge Features) makes the AI significantly more accurate at predicting toxicity.

### Model 3: The Weighted GINE (ROC-AUC: 72.8%)
- **What it is:** The exact same architecture as Model 2, but trained with a custom "Weighted" Loss Function.
- **How it works:** In the real world, 95% of chemicals are safe and 5% are toxic. This is called an *imbalanced dataset*. The Weighted model was mathematically forced to pay 100x more attention to the rare toxic examples. 
- **Why we built it:** We wanted a model that was hyper-sensitive to toxins so it wouldn't miss any dangerous chemicals. However, while it became very good at spotting rare toxins, it became too aggressive and started accidentally labeling safe chemicals as toxic, which caused the overall accuracy score (ROC-AUC) to drop.

*(Because the Improved GINE (Model 2) had the best balanced performance, that is the one deployed in the final web application!)*

---

## 3. Deep Dive into the GINE Architecture
For the winning model, here is the technical breakdown:
- **Node Features (19):** Every atom is represented by 19 features (e.g., atomic number, charge, hybridization, is it in a ring?).
- **Edge Features (14):** Every bond is represented by 14 features (e.g., single/double bond, is it aromatic, is it conjugated?).
- **Hidden Layers:** The network has 3 hidden graph convolutional layers (`GINEConv`), each with 128 "neurons". 
- **Residual Connections:** We added skip connections around each layer. This prevents the "vanishing gradient" problem and helps the network train deeper.
- **Global Pooling:** After the model learns the shape of the molecule, it takes an average of all the atoms (`global_mean_pool`) to create a single "fingerprint" of the entire drug.
- **Output Layer (617):** Finally, a linear layer maps the drug fingerprint into 617 probabilities (one for each ToxCast assay).
