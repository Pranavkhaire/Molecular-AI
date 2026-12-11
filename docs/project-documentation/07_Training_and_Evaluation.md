# 07 - Training and Evaluation

This document outlines how the PyTorch models are trained and the mathematical metrics used to evaluate them.

---

## 1. The Training Loop
All models in this repository follow the standard PyTorch Geometric training paradigm:

1. **Dataset Loading:** Data is loaded via PyG `DataLoader`, which batches graphs together (e.g., Batch Size = 32). Batched graphs in PyG are combined into one giant, disconnected graph to allow highly efficient GPU matrix multiplication.
2. **Forward Pass:** The batched graphs pass through the model to produce predictions (logits).
3. **Loss Calculation:** The output is compared to the true laboratory labels.
   - For ToxCast, a `mask` is applied first so that untested biological targets do not penalize the model.
4. **Backpropagation:** The gradients (derivatives) of the loss are calculated using `.backward()`.
5. **Optimization:** The `Adam` optimizer updates the neural network weights to reduce the loss in the next epoch. Learning rates are typically set to `0.001`.
6. **Checkpointing:** At the end of every epoch, a validation test is run. If the validation loss drops, the model weights are saved (`torch.save(model.state_dict(), 'model.pth')`).

---

## 2. Evaluation Metrics

### Regression Metrics (QM9, Delaney, BindingDB)
For continuous numerical predictions, the following metrics are used:
- **MAE (Mean Absolute Error):** The average absolute difference between the predicted value and the true value. 
  - *Interpretation:* A MAE of 0.65 means the model is, on average, off by 0.65 units. Lower is better.
- **R² (Coefficient of Determination):** A statistical measure (0 to 1) representing the proportion of variance in the dependent variable that is predictable from the independent variable.
  - *Interpretation:* An R² of 0.64 (64%) means the model perfectly captures 64% of the complex physics driving the molecule's behavior. Higher is better.
- **MSE (Mean Squared Error):** Squaring the errors penalizes the model heavily for making very large mistakes. Used internally as the loss function.

### Classification Metrics (ToxCast)
Toxicity data is highly imbalanced (e.g., 95% of chemicals are safe, 5% are toxic). We **cannot** use standard accuracy. If a model simply guesses "Safe" 100% of the time, it will look 95% accurate, but it is entirely useless.

- **ROC-AUC (Receiver Operating Characteristic - Area Under Curve):** This is the definitive metric for imbalanced classification.
  - *Definition:* It represents the probability that the model will rank a randomly chosen toxic chemical higher than a randomly chosen safe chemical.
  - *Interpretation:* 
    - 0.50 = Random guessing.
    - 0.83 = Excellent performance.
    - 1.00 = Perfect classification.
  - *Higher is better.*

### Handling Class Imbalance during Training
To help the model learn the rare toxic examples, the `train_improved_weighted.py` script applies `BCEWithLogitsLoss(pos_weight=...)`. It mathematically calculates the ratio of negative-to-positive examples and forces the loss function to penalize the model much harder if it gets a rare toxic chemical wrong. While this makes the model hyper-sensitive to toxins, it can lead to false positives (lowering the global ROC-AUC), requiring careful hyperparameter tuning (capping the weight at 100x).
