# 14 - Testing and Validation

This document outlines the testing and validation strategies implemented in the Molecular AI project to ensure reliability.

---

## 1. Automated Unit Tests

*Note: Based on the verified repository tree, there are no dedicated automated test suites (e.g., PyTest or Jest) currently implemented for the React frontend or FastAPI backend. Validation is handled primarily through hardcoded error checking and dataset scripts.*

## 2. Dataset and Model Validation

While unit tests are sparse, rigorous scientific validation is implemented in the data pipelines:

- **Train/Val/Test Splits:** In the ToxCast model pipeline (`ToxCast/src/split_improved_dataset.py`), the dataset is explicitly strictly partitioned. The models are trained on `train_graphs`, evaluated on `val_graphs` during training (to save the best checkpoint), and finally evaluated on completely unseen `test_graphs`. This prevents the model from simply memorizing data.
- **Mask Validation:** `train_improved_weighted.py` includes robust mathematical validation functions (`validate_graph_dataset`, `validate_model_and_loss`) that run before training. If an assay has 0 positive labels or non-finite molecular features, the script throws a `ValueError` rather than silently failing during training.

## 3. API Error Handling

The application relies on defensive programming at the API boundary to validate user input:

- **Invalid SMILES:** If a user types random letters (`"hello world"`), RDKit will fail to parse it. `molecule.py` catches this and raises a `ValueError("Invalid SMILES string")`. FastAPI catches this and returns a `400 Bad Request` to the frontend, which displays a friendly error to the user rather than crashing the server.
- **Missing Inputs:** The Pydantic schemas in `schemas.py` enforce strict typing. If the frontend forgets to send a `smiles` string, the request is immediately rejected with a `422 Unprocessable Entity`.
- **Model Load Failures:** If a `.pth` weight file is deleted or missing, the adapters (`adapters.py`) raise a `FileNotFoundError`, caught by the `/api/predict` endpoint, resulting in a `500 Internal Server Error`.

## 4. Suggested Future Tests

Since automated testing is currently a limitation, the following should be implemented in future iterations:
- **PyTest Backend Suite:** Mock the RDKit and PyTorch objects to test the FastAPI `/api/predict` endpoint without needing to load massive 600MB `.pth` files into memory.
- **Jest/Cypress Frontend Suite:** Ensure the `ToxCastDashboard` correctly renders the top 10 danger bars when given a mock JSON array of 617 probabilities.
