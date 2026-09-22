import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score

from model import ToxCastGCN


# ==========================================
# SETTINGS
# ==========================================

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001

print("================================")
print("       TOXCAST GNN TRAINING")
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
# LOAD DATA
# ==========================================

print("\nLoading datasets...")

train_graphs = torch.load(
    "data/train_graphs.pt",
    weights_only=False
)

val_graphs = torch.load(
    "data/val_graphs.pt",
    weights_only=False
)

test_graphs = torch.load(
    "data/test_graphs.pt",
    weights_only=False
)

print("Training graphs:", len(train_graphs))
print("Validation graphs:", len(val_graphs))
print("Test graphs:", len(test_graphs))


# ==========================================
# DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_graphs,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# MODEL
# ==========================================

model = ToxCastGCN(
    input_features=6,
    hidden_features=128,
    output_features=617
)

model = model.to(device)

print("\nModel:")
print(model)


# ==========================================
# LOSS + OPTIMIZER
# ==========================================

criterion = nn.BCEWithLogitsLoss(
    reduction="none"
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# TRAIN FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = 0
    total_valid = 0

    for batch in train_loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        # Forward pass
        output = model(batch)

        # Calculate loss for every target
        loss_matrix = criterion(
            output,
            batch.y
        )

        # Only use labels that actually exist
        mask = batch.mask

        masked_loss = loss_matrix[mask]

        # Skip batch if no valid labels
        if masked_loss.numel() == 0:
            continue

        loss = masked_loss.mean()

        # Backpropagation
        loss.backward()

        optimizer.step()

        total_loss += loss.item() * masked_loss.numel()
        total_valid += masked_loss.numel()

    return total_loss / total_valid


# ==========================================
# VALIDATION FUNCTION
# ==========================================

def validate():

    model.eval()

    total_loss = 0
    total_valid = 0

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for batch in val_loader:

            batch = batch.to(device)

            output = model(batch)

            loss_matrix = criterion(
                output,
                batch.y
            )

            mask = batch.mask

            masked_loss = loss_matrix[mask]

            if masked_loss.numel() == 0:
                continue

            total_loss += (
                masked_loss.sum().item()
            )

            total_valid += (
                masked_loss.numel()
            )

            # Convert logits to probabilities
            predictions = torch.sigmoid(output)

            all_predictions.append(
                predictions[mask].detach().cpu()
            )

            all_targets.append(
                batch.y[mask].detach().cpu()
            )

    average_loss = total_loss / total_valid

    predictions = torch.cat(
        all_predictions
    ).numpy()

    targets = torch.cat(
        all_targets
    ).numpy()

    # ROC-AUC
    try:

        auc = roc_auc_score(
            targets,
            predictions
        )

    except ValueError:

        auc = float("nan")

    return average_loss, auc


# ==========================================
# TRAINING LOOP
# ==========================================

best_val_loss = float("inf")


print("\n================================")
print("          START TRAINING")
print("================================")


for epoch in range(1, EPOCHS + 1):

    train_loss = train_one_epoch()

    val_loss, val_auc = validate()

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val ROC-AUC: {val_auc:.4f}"
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "models/best_model.pth"
        )

        print("   ✓ Best model saved!")


print("\n================================")
print("       TRAINING COMPLETE")
print("================================")

print(
    "\nBest validation loss:",
    best_val_loss
)

print(
    "\nModel saved at:"
)

print(
    "models/best_model.pth"
)