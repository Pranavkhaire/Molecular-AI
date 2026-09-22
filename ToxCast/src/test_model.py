import torch
from torch_geometric.loader import DataLoader

from model import ToxCastGCN


print("================================")
print("       GNN MODEL TEST")
print("================================")


# Load training graphs
graphs = torch.load(
    "data/train_graphs.pt",
    weights_only=False
)

print("\nTraining graphs:", len(graphs))


# Take only 32 graphs for this test
loader = DataLoader(
    graphs[:32],
    batch_size=32,
    shuffle=False
)


# Get one batch
batch = next(iter(loader))

print("\nBatch:")
print(batch)

print("\nInput node features:")
print(batch.x.shape)

print("\nInput edges:")
print(batch.edge_index.shape)

print("\nTarget labels:")
print(batch.y.shape)


# Create model
model = ToxCastGCN()

print("\nModel created successfully!")


# Run forward pass
output = model(batch)

print("\nModel output:")
print(output.shape)

print("\n================================")
print("       TEST COMPLETE")
print("================================")