import torch
import numpy as np
import pandas as pd

from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score

from model import ToxCastGCN


# ==========================================
# SETTINGS
# ==========================================

BATCH_SIZE = 32

print("========================================")
print("        TOXCAST ASSAY ANALYSIS")
print("========================================")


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

print("\nLoading test graphs...")

test_graphs = torch.load(
    "data/test_graphs.pt",
    weights_only=False
)

print(
    "Test molecules:",
    len(test_graphs)
)


test_loader = DataLoader(
    test_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# LOAD ASSAY NAMES
# ==========================================

print("\nLoading assay names...")

df = pd.read_csv(
    "data/toxcast_data.csv"
)

assay_names = list(
    df.drop(columns=["smiles"]).columns
)

print(
    "Total assays:",
    len(assay_names)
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
# COLLECT PREDICTIONS
# ==========================================

all_predictions = []
all_targets = []
all_masks = []


print("\nGenerating predictions...")


with torch.no_grad():

    for batch in test_loader:

        batch = batch.to(device)

        output = model(batch)

        # Convert logits → probabilities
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


# ==========================================
# CALCULATE AUC FOR EACH ASSAY
# ==========================================

results = []


for assay_index in range(len(assay_names)):

    name = assay_names[assay_index]

    # Valid values for this assay
    valid = masks[:, assay_index].astype(bool)

    assay_targets = targets[
        valid,
        assay_index
    ]

    assay_predictions = predictions[
        valid,
        assay_index
    ]

    # Number of available labels
    number_of_samples = len(
        assay_targets
    )

    # Number of positive samples
    positive_samples = int(
        np.sum(assay_targets == 1)
    )

    # Number of negative samples
    negative_samples = int(
        np.sum(assay_targets == 0)
    )

    # ROC-AUC requires both classes
    if len(np.unique(assay_targets)) < 2:

        auc = np.nan

    else:

        try:

            auc = roc_auc_score(
                assay_targets,
                assay_predictions
            )

        except ValueError:

            auc = np.nan

    results.append({

        "assay_index": assay_index,

        "assay_name": name,

        "samples": number_of_samples,

        "positive": positive_samples,

        "negative": negative_samples,

        "roc_auc": auc
    })


# ==========================================
# CREATE DATAFRAME
# ==========================================

results_df = pd.DataFrame(
    results
)


# ==========================================
# REMOVE INVALID AUC
# ==========================================

# ==========================================
# FILTER LOW-SAMPLE ASSAYS
# ==========================================

MIN_SAMPLES = 100

valid_results = results_df[
    (results_df["roc_auc"].notna()) &
    (results_df["samples"] >= MIN_SAMPLES)
].copy()

print(
    f"\nConsidering only assays with at least "
    f"{MIN_SAMPLES} test samples."
)


# ==========================================
# SORT BY AUC
# ==========================================

results_sorted = valid_results.sort_values(
    by="roc_auc",
    ascending=False
)


# ==========================================
# SAVE RESULTS
# ==========================================

results_sorted.to_csv(
    "results/assay_auc.csv",
    index=False
)


# ==========================================
# SUMMARY
# ==========================================

print("\n========================================")
print("          ASSAY ANALYSIS")
print("========================================")

print(
    "\nAssays with valid ROC-AUC:",
    len(valid_results)
)

print(
    "Average ROC-AUC:",
    f"{valid_results['roc_auc'].mean():.4f}"
)

print(
    "Median ROC-AUC:",
    f"{valid_results['roc_auc'].median():.4f}"
)


# ==========================================
# TOP 10
# ==========================================

print("\n========================================")
print("             TOP 10 ASSAYS")
print("========================================")

print(
    results_sorted[
        [
            "assay_name",
            "samples",
            "positive",
            "negative",
            "roc_auc"
        ]
    ].head(10).to_string(index=False)
)


# ==========================================
# BOTTOM 10
# ==========================================

print("\n========================================")
print("            BOTTOM 10 ASSAYS")
print("========================================")

print(
    results_sorted[
        [
            "assay_name",
            "samples",
            "positive",
            "negative",
            "roc_auc"
        ]
    ].tail(10).sort_values(
        "roc_auc"
    ).to_string(index=False)
)


# ==========================================
# FINISHED
# ==========================================

print("\n========================================")
print("       ANALYSIS COMPLETE")
print("========================================")

print(
    "\nSaved results to:"
)

print(
    "results/assay_auc.csv"
)