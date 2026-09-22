import torch
import numpy as np

from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score

from model import ToxCastGCN


# ==========================================
# SETTINGS
# ==========================================

BATCH_SIZE = 32

print("================================")
print("       TOXCAST GNN EVALUATION")
print("================================")


# ==========================================
# DEVICE
# ==========================================

if torch.backends.mps.is_available():

    device = torch.device("mps")

    print("\nUsing Apple Silicon GPU (MPS)")

elif torch.cuda.is_available():

    device = torch.device("cuda")

    print("\nUsing NVIDIA GPU (CUDA)")

else:

    device = torch.device("cpu")

    print("\nUsing CPU")


# ==========================================
# LOAD TEST DATA
# ==========================================

print("\nLoading test dataset...")

test_graphs = torch.load(
    "data/test_graphs.pt",
    weights_only=False
)

print(
    "Test graphs:",
    len(test_graphs)
)


test_loader = DataLoader(
    test_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# CREATE MODEL
# ==========================================

model = ToxCastGCN(
    input_features=6,
    hidden_features=128,
    output_features=617
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model.load_state_dict(
    torch.load(
        "models/best_model.pth",
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)

model.eval()

print("\nBest model loaded successfully!")


# ==========================================
# STORE PREDICTIONS
# ==========================================

all_predictions = []
all_targets = []
all_masks = []


# ==========================================
# TEST
# ==========================================

print("\nRunning test evaluation...")


with torch.no_grad():

    for batch in test_loader:

        batch = batch.to(device)

        # GNN prediction
        output = model(batch)

        # Convert logits to probabilities
        probabilities = torch.sigmoid(output)

        all_predictions.append(
            probabilities.cpu()
        )

        all_targets.append(
            batch.y.cpu()
        )

        all_masks.append(
            batch.mask.cpu()
        )


# ==========================================
# COMBINE RESULTS
# ==========================================

predictions = torch.cat(
    all_predictions,
    dim=0
).numpy()

targets = torch.cat(
    all_targets,
    dim=0
).numpy()

masks = torch.cat(
    all_masks,
    dim=0
).numpy()


print("\nPrediction shape:")
print(predictions.shape)

print("Target shape:")
print(targets.shape)

print("Mask shape:")
print(masks.shape)


# ==========================================
# MASKED TEST LOSS
# ==========================================

# Binary cross entropy manually
# because missing labels must be ignored.

epsilon = 1e-7

predictions_clipped = np.clip(
    predictions,
    epsilon,
    1 - epsilon
)

loss_matrix = -(
    targets * np.log(predictions_clipped)
    +
    (1 - targets)
    * np.log(1 - predictions_clipped)
)

valid_loss = loss_matrix[masks]

test_loss = valid_loss.mean()


# ==========================================
# GLOBAL ROC-AUC
# ==========================================

valid_targets = targets[masks]
valid_predictions = predictions[masks]

try:

    global_auc = roc_auc_score(
        valid_targets,
        valid_predictions
    )

except ValueError:

    global_auc = float("nan")


# ==========================================
# PER-ASSAY ROC-AUC
# ==========================================

assay_auc_scores = []

for assay in range(617):

    assay_mask = masks[:, assay].astype(bool)

    assay_targets = targets[
        assay_mask,
        assay
    ]

    assay_predictions = predictions[
        assay_mask,
        assay
    ]

    # ROC-AUC requires both classes
    if len(np.unique(assay_targets)) < 2:

        continue

    try:

        auc = roc_auc_score(
            assay_targets,
            assay_predictions
        )

        assay_auc_scores.append(auc)

    except ValueError:

        continue


# Average performance across assays

macro_auc = np.mean(
    assay_auc_scores
)


# ==========================================
# RESULTS
# ==========================================

print("\n================================")
print("       FINAL TEST RESULTS")
print("================================")

print(
    f"\nTest Loss: {test_loss:.4f}"
)

print(
    f"Global ROC-AUC: {global_auc:.4f}"
)

print(
    f"Macro ROC-AUC: {macro_auc:.4f}"
)

print(
    "\nAssays evaluated:",
    len(assay_auc_scores),
)

print(
    "\nTest molecules:",
    len(test_graphs)
)

print("\n================================")
print("       EVALUATION COMPLETE")
print("================================")