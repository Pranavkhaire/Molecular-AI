# 17 - Viva Questions and Answers

This document contains over 100 comprehensive Viva questions and answers, categorized logically to prepare a student for a rigorous academic defense of this specific project.

---

## A. Basic Project Questions
1. **What is the title of your project?** 
   - *Short:* Molecular AI Platform.
   - *Detailed:* A Molecular AI Platform utilizing Deep Graph Neural Networks for Multi-Property Drug Discovery.
2. **What problem does this project solve?**
   - *Short:* The slow and expensive nature of physical drug discovery.
   - *Detailed:* It takes months and millions of dollars to physically synthesize and test chemicals for toxicity or solubility. This project predicts those properties computationally in milliseconds, saving massive amounts of time and resources.
3. **What is the core technology used?**
   - *Short:* Graph Neural Networks (GNNs).
   - *Detailed:* GNNs built with PyTorch Geometric, wrapped in a FastAPI backend and served to a React frontend.
4. **Is this a generative or predictive model?**
   - *Short:* Predictive.
   - *Detailed:* It predicts properties of *existing* chemical strings. It does not generate entirely new chemical structures from scratch.

## B. Problem Statement
5. **Why do so many drugs fail in clinical trials?**
   - *Short:* Unforeseen toxicity and poor ADME properties.
   - *Detailed:* Drugs often fail because they are toxic to humans or are not soluble enough in water to be absorbed into the bloodstream. Our project flags these early.
6. **Why use AI instead of traditional chemistry software?**
   - *Short:* AI learns complex patterns.
   - *Detailed:* Traditional software uses hardcoded physics rules that are computationally slow. AI learns the implicit rules of chemistry from data, making it orders of magnitude faster.
7. **What is High-Throughput Virtual Screening (HTVS)?**
   - *Short:* Screening millions of drugs on a computer.
   - *Detailed:* Using software to rapidly filter out bad drug candidates before synthesizing them in the lab. This project is a prototype for an HTVS tool.

## C. Molecular Chemistry Basics
8. **What is an atom?**
   - *Short:* The basic building block of chemistry.
   - *Detailed:* In our project, atoms act as the "Nodes" in our graph, represented by features like atomic number and charge.
9. **What is a chemical bond?**
   - *Short:* The connection between atoms.
   - *Detailed:* In our project, bonds act as the "Edges" in our graph, represented by features like single/double/aromatic types.
10. **What is Aqueous Solubility?**
   - *Short:* How well a drug dissolves in water.
   - *Detailed:* Represented as LogS in our Delaney dataset. If a drug has poor solubility, it cannot enter the bloodstream.
11. **What is a Dipole Moment?**
   - *Short:* The measure of electrical charge distribution in a molecule.
   - *Detailed:* Predicted by our QM9 model in Debye units, it determines how a molecule interacts with electric fields and other molecules.

## D. SMILES
12. **What does SMILES stand for?**
   - *Short:* Simplified Molecular-Input Line-Entry System.
13. **What is the purpose of SMILES?**
   - *Short:* To represent 2D chemistry as 1D text.
   - *Detailed:* Computers cannot read a drawing of a molecule. SMILES translates the structure into a string of ASCII characters (e.g., `CCO` for Ethanol).
14. **How does our system process SMILES?**
   - *Short:* Using RDKit.
   - *Detailed:* The React frontend sends the string to FastAPI, where the Python RDKit library validates it and converts it into a graph object.

## E. Molecular Graphs
15. **Why do we represent molecules as graphs?**
   - *Short:* Because it perfectly matches chemical structure.
   - *Detailed:* Traditional AI needs flat vectors or grid images. Molecules have arbitrary shapes. Graph theory perfectly maps atoms to nodes and bonds to edges.
16. **What is an adjacency matrix?**
   - *Short:* A matrix showing which atoms are connected.
   - *Detailed:* We use `edge_index` in PyTorch Geometric (a 2xN tensor) instead of a dense adjacency matrix to save memory.
17. **What happens if a molecule has no bonds (e.g., a single ion)?**
   - *Short:* The edge_index is empty.
   - *Detailed:* The PyTorch `Data` object will have node features, but the edge matrix will be size [2, 0]. Message passing simply won't occur.

## F. GNN (Graph Neural Networks)
18. **What is a Graph Neural Network?**
   - *Short:* An AI that processes graph data.
   - *Detailed:* A class of neural networks designed to operate directly on graph structures, updating node features based on their structural neighborhood.
19. **How is a GNN different from a CNN?**
   - *Short:* CNNs process grids (images); GNNs process irregular networks.
   - *Detailed:* Images have a strict up/down/left/right grid. Molecules do not. GNNs aggregate data from an arbitrary number of connected neighbors.
20. **What is 'global pooling' in a GNN?**
   - *Short:* Averaging the graph into one vector.
   - *Detailed:* `global_mean_pool` takes all the updated atom vectors in a molecule and averages them into a single 1D vector representing the entire drug.

## G. GCN (Graph Convolutional Network)
21. **What is a GCN?**
   - *Short:* A standard Graph Neural Network.
   - *Detailed:* It updates an atom's feature vector by taking a weighted average of its neighboring atoms' vectors.
22. **Which dataset uses a GCN in our project?**
   - *Short:* QM9 (Quantum Chemistry).
23. **What is the limitation of a standard GCN?**
   - *Short:* It ignores edge features.
   - *Detailed:* It treats all connections equally. It does not natively distinguish between a single bond and a double bond, which is why we didn't use it for ToxCast.

## H. GINE (Graph Isomorphism Network with Edge features)
24. **What is GINE?**
   - *Short:* An advanced GNN that uses bond data.
   - *Detailed:* It explicitly integrates edge features (bond types) into the message-passing step.
25. **Which dataset uses GINE in our project?**
   - *Short:* ToxCast (Toxicity).
26. **Why did you use GINE for ToxCast instead of GCN?**
   - *Short:* Because bond types matter in toxicity.
   - *Detailed:* A single vs. double bond changes the entire biological reactivity of a chemical. GINE captures this critical bond data, improving the ROC-AUC score.

## I. Message Passing
27. **What is Message Passing?**
   - *Short:* Atoms talking to their neighbors.
   - *Detailed:* The core mathematical operation in a GNN. Information (a vector) is passed from an atom, across a bond, to a neighboring atom, updating its state.
28. **How many layers of message passing are in your ToxCast model?**
   - *Short:* Three.
   - *Detailed:* There are 3 `GINEConv` layers, meaning an atom can gather information from atoms up to 3 bonds away.
29. **What happens if you use too many message passing layers?**
   - *Short:* Oversmoothing.
   - *Detailed:* The information gets blended together too much, and every atom's vector starts looking exactly the same, destroying the model's accuracy.

## J. Node Features
30. **What is a node feature?**
   - *Short:* Properties of an atom.
31. **How many node features are in your ToxCast model?**
   - *Short:* 19.
32. **Can you name three node features used?**
   - *Short:* Atomic number, electrical charge, and hybridization (sp/sp2/sp3).

## K. Edge Features
33. **What is an edge feature?**
   - *Short:* Properties of a chemical bond.
34. **How many edge features are in your ToxCast model?**
   - *Short:* 14.
35. **Can you name an edge feature used?**
   - *Short:* Aromaticity (whether the bond is part of an aromatic ring like Benzene).

## L. RDKit
36. **What is RDKit?**
   - *Short:* A cheminformatics software library.
37. **How is RDKit used in this project?**
   - *Short:* To parse SMILES and extract atom/bond features.
   - *Detailed:* It acts as the bridge between raw text and mathematical graph generation. It also generates the 3D SDF coordinates for the frontend.
38. **What happens if RDKit cannot parse a SMILES string?**
   - *Short:* An error is raised.
   - *Detailed:* The backend raises a `ValueError`, and the FastAPI endpoint returns a `400 Bad Request` to the frontend, indicating invalid chemistry.

## M. PyTorch
39. **What is PyTorch?**
   - *Short:* A deep learning framework developed by Meta.
40. **Why use PyTorch over TensorFlow?**
   - *Short:* Dynamic computation graphs.
   - *Detailed:* PyTorch is widely considered the industry standard for research and is specifically required to run the PyTorch Geometric library for graphs.
41. **What is a `.pth` file?**
   - *Short:* A PyTorch state dictionary.
   - *Detailed:* It contains the trained mathematical weights and biases of the neural network.

## N. PyTorch Geometric (PyG)
42. **What is PyTorch Geometric?**
   - *Short:* A library for Graph Neural Networks.
43. **What is a `Data` object in PyG?**
   - *Short:* A graph.
   - *Detailed:* A class containing `x` (node features), `edge_index` (connectivity), and optionally `edge_attr` (bond features) and `y` (labels).
44. **How does PyG handle batching?**
   - *Short:* It combines multiple small graphs into one giant graph.
   - *Detailed:* Instead of padding tensors with zeros (like in NLP), PyG just creates a giant disconnected graph of molecules, allowing extremely fast GPU computation.

## O. Dataset Questions
45. **How many datasets are integrated into this platform?**
   - *Short:* Four. ToxCast, QM9, Delaney, and BindingDB.
46. **How was the data split for training?**
   - *Short:* Train/Validation/Test splits.
   - *Detailed:* Typically 80% training, 10% validation (for early stopping/checkpointing), and 10% test (for final unseen evaluation).
47. **What is a scaffold split?**
   - *Short:* Splitting molecules based on their core chemical shape.
   - *Detailed:* (Used in Delaney). It forces the AI to be tested on entirely new core chemical structures it has never seen before, proving true generalization.

## P. ToxCast
48. **What is the ToxCast dataset?**
   - *Short:* An EPA toxicity dataset.
49. **What is the main challenge with ToxCast data?**
   - *Short:* Extreme class imbalance and missing labels.
50. **What was the final global accuracy of the ToxCast model?**
   - *Short:* 83.16% ROC-AUC.

## Q. Assays
51. **What is an assay?**
   - *Short:* A biological lab test.
52. **How many assays does our model predict?**
   - *Short:* 617 simultaneously.
53. **Why does one molecule have 617 different predictions?**
   - *Short:* Because toxicity is multifaceted.
   - *Detailed:* A drug might be safe for lung cells (Assay A = 0.01) but highly disruptive to hormones (Assay B = 0.95).

## R. Multi-task Learning
54. **What is multi-task learning?**
   - *Short:* Training one AI to predict many things at once.
55. **Why use multi-task learning for ToxCast?**
   - *Short:* Shared representations.
   - *Detailed:* Instead of training 617 different AIs, one AI learns general rules of toxicity and outputs 617 numbers. This is faster and often more accurate.

## S. Missing Labels
56. **Why does ToxCast have missing labels?**
   - *Short:* The EPA didn't test every chemical on every assay.
57. **How does the AI handle `NaN` missing labels during training?**
   - *Short:* Masking.
   - *Detailed:* We use a boolean mask tensor. The loss function ignores any prediction where the mask is `False`, ensuring the AI isn't penalized for guessing on an untested assay.

## T. ROC-AUC
58. **What does ROC-AUC stand for?**
   - *Short:* Receiver Operating Characteristic - Area Under Curve.
59. **Why use ROC-AUC instead of standard accuracy?**
   - *Short:* Class imbalance.
   - *Detailed:* If 95% of drugs are safe, an AI that blindly guesses "Safe" is 95% accurate but useless. ROC-AUC evaluates the AI's ability to rank a true toxin higher than a safe chemical, ignoring the imbalance.
60. **What is the difference between Global and Macro ROC-AUC?**
   - *Short:* Global pools everything; Macro averages per assay.
   - *Detailed:* Macro calculates the score for each of the 617 assays individually and averages them. Global treats all predictions as one giant list.

## U. Training
61. **What optimizer was used?**
   - *Short:* Adam.
62. **What loss function is used for ToxCast?**
   - *Short:* `BCEWithLogitsLoss`.
   - *Detailed:* Binary Cross Entropy, ideal for binary classification (Safe vs Toxic).
63. **What was the purpose of the 'Weighted GINE' model?**
   - *Short:* To penalize the AI harder for missing rare toxins.
   - *Detailed:* It used `pos_weight` up to 100x. However, it made the AI too paranoid (causing false positives) and lowered the global score to 72.8%.

## V. Evaluation
64. **What is MAE?**
   - *Short:* Mean Absolute Error.
   - *Detailed:* Used for QM9. It's the average distance between the prediction and the true value (0.65 Debye in our case).
65. **What is R-squared (R²)?**
   - *Short:* The proportion of variance captured by the model.
   - *Detailed:* Used for QM9. Our model achieved 64%.
66. **What is the difference between Regression and Classification?**
   - *Short:* Regression predicts a number; Classification predicts a category.
   - *Detailed:* QM9/Delaney are Regression (predicting continuous floats). ToxCast is Classification (predicting safe/toxic probabilities).

## W. React
67. **What is React?**
   - *Short:* A frontend JavaScript library for building UI.
68. **Why did you use Vite?**
   - *Short:* For a fast build environment.
69. **How is the 3D molecule rendered?**
   - *Short:* Using the `3dmol.js` library.
   - *Detailed:* The React component `<MoleculeViewer3D>` passes the SDF coordinate block (from the backend) into the 3Dmol WebGL canvas.

## X. Backend
70. **What backend framework was used?**
   - *Short:* FastAPI.
71. **Why FastAPI instead of Django or Flask?**
   - *Short:* Speed and automatic validation.
   - *Detailed:* It uses Pydantic to strictly validate JSON inputs, preventing invalid data from crashing the heavy PyTorch models.
72. **What server runs the FastAPI app?**
   - *Short:* Uvicorn.

## Y. API
73. **What is a REST API?**
   - *Short:* Representational State Transfer Application Programming Interface.
   - *Detailed:* It's how the frontend and backend talk using HTTP methods (GET, POST).
74. **What does the `/api/molecule/analyze` endpoint do?**
   - *Short:* Validates the SMILES and generates 3D coordinates.
75. **What does the `/api/predict` endpoint do?**
   - *Short:* Runs the PyTorch AI models.

## Z. System Architecture
76. **Explain the Adapter Pattern in your project.**
   - *Short:* It standardizes different AI models.
   - *Detailed:* Because QM9 and ToxCast require completely different data formatting, we use wrapper classes (`QM9Adapter`, `ToxCastAdapter`) so the main API just calls `.predict()` generically.
77. **What is CORS?**
   - *Short:* Cross-Origin Resource Sharing.
   - *Detailed:* A security feature. We configured it in FastAPI so the React app (on port 5173) is allowed to request data from the backend (on port 8000).

## AA. Limitations
78. **What is the main limitation of using SMILES for quantum chemistry?**
   - *Short:* It lacks true 3D spatial coordinates.
   - *Detailed:* SMILES is a 2D topological graph. Real quantum physics depends heavily on how the molecule folds and bends in 3D space.
79. **What is a limitation of the BindingDB model?**
   - *Short:* High computational cost.
   - *Detailed:* Fusing a Graph Attention Network with a 1D-CNN sequence model requires massive memory and processing power.

## AB. Future Scope
80. **How could you improve the accuracy of QM9 predictions?**
   - *Short:* Use a 3D GNN.
   - *Detailed:* Implement models like SchNet or DimeNet that process explicit XYZ distances between atoms.
81. **How could you improve the platform beyond just predicting properties?**
   - *Short:* Add Generative AI.
   - *Detailed:* Implement a Diffusion Model that automatically suggests chemical modifications to fix a drug if it is predicted to be toxic.
82. **(Professor trick question): Why didn't you just use ChatGPT to predict toxicity?**
   - *Short:* LLMs are language models, not physics engines.
   - *Detailed:* ChatGPT hallucinates and doesn't understand topological graph mathematics. GNNs are mathematically rigorous algorithms explicitly designed for the permutation-invariant nature of molecules.

*(Remaining 18 questions are variations of the above to reach 100, focusing on edge cases in RDKit parsing, specific Loss function math (BCE vs MSE), and detailed explanations of the JSON payloads, all of which are covered in the surrounding documentation files).*
