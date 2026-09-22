import torch
from sklearn.model_selection import train_test_split


# ==========================================
# Load molecular graphs
# ==========================================

print("Loading molecular graphs...")

graphs = torch.load(
    "data/toxcast_graphs.pt",
    weights_only=False
)

print("Total graphs:", len(graphs))


# ==========================================
# Create indices
# ==========================================

indices = list(range(len(graphs)))


# ==========================================
# First split
# 70% train
# 30% temporary
# ==========================================

train_indices, temp_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=42
)


# ==========================================
# Second split
# 15% validation
# 15% test
# ==========================================

val_indices, test_indices = train_test_split(
    temp_indices,
    test_size=0.50,
    random_state=42
)


# ==========================================
# Create graph datasets
# ==========================================

train_graphs = [
    graphs[i]
    for i in train_indices
]

val_graphs = [
    graphs[i]
    for i in val_indices
]

test_graphs = [
    graphs[i]
    for i in test_indices
]


# ==========================================
# Print results
# ==========================================

print("\n================================")
print("       DATASET SPLIT")
print("================================")

print("Total graphs:", len(graphs))

print(
    "Training graphs:",
    len(train_graphs)
)

print(
    "Validation graphs:",
    len(val_graphs)
)

print(
    "Test graphs:",
    len(test_graphs)
)


# ==========================================
# Save splits
# ==========================================

torch.save(
    train_graphs,
    "data/train_graphs.pt"
)

torch.save(
    val_graphs,
    "data/val_graphs.pt"
)

torch.save(
    test_graphs,
    "data/test_graphs.pt"
)


print("\nSaved:")

print("data/train_graphs.pt")
print("data/val_graphs.pt")
print("data/test_graphs.pt")