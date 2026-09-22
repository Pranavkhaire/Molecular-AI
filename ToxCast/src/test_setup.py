import torch
import torch_geometric
import rdkit
import pandas
import sklearn

print("================================")
print("   ToxCast GNN Setup Test")
print("================================")

print("PyTorch:", torch.__version__)
print("PyTorch Geometric:", torch_geometric.__version__)
print("RDKit:", rdkit.__version__)
print("Pandas:", pandas.__version__)
print("Scikit-learn:", sklearn.__version__)

print()

print("MPS available:", torch.backends.mps.is_available())

print()
print("Everything is installed!")