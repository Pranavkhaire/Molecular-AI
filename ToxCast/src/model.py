import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool


class ToxCastGCN(nn.Module):

    def __init__(
        self,
        input_features=6,
        hidden_features=128,
        output_features=617
    ):

        super().__init__()

        # -----------------------------
        # GCN layers
        # -----------------------------

        self.conv1 = GCNConv(
            input_features,
            hidden_features
        )

        self.conv2 = GCNConv(
            hidden_features,
            hidden_features
        )

        self.conv3 = GCNConv(
            hidden_features,
            hidden_features
        )

        # -----------------------------
        # Final prediction layer
        # -----------------------------

        self.fc = nn.Linear(
            hidden_features,
            output_features
        )

    def forward(self, data):

        # Node features
        x = data.x

        # Molecular connections
        edge_index = data.edge_index

        # Which molecule each node belongs to
        batch = data.batch

        # -----------------------------
        # GCN Layer 1
        # -----------------------------

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        # -----------------------------
        # GCN Layer 2
        # -----------------------------

        x = self.conv2(
            x,
            edge_index
        )

        x = F.relu(x)

        # -----------------------------
        # GCN Layer 3
        # -----------------------------

        x = self.conv3(
            x,
            edge_index
        )

        x = F.relu(x)

        # -----------------------------
        # Convert node representations
        # into one molecule representation
        # -----------------------------

        x = global_mean_pool(
            x,
            batch
        )

        # -----------------------------
        # Predict 617 toxicity tasks
        # -----------------------------

        x = self.fc(x)

        return x