"""Edge-aware molecular GNN for the separate improved ToxCast experiment."""

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool


class ToxCastGINE(nn.Module):
    def __init__(
        self,
        input_features=19,
        edge_features=14,
        hidden_features=128,
        output_features=617,
        dropout=0.1,
    ):
        super().__init__()
        self.node_encoder = nn.Linear(input_features, hidden_features)
        self.convs = nn.ModuleList(
            [
                GINEConv(
                    nn.Sequential(
                        nn.Linear(hidden_features, hidden_features),
                        nn.ReLU(),
                        nn.Linear(hidden_features, hidden_features),
                    ),
                    edge_dim=edge_features,
                )
                for _ in range(3)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_features) for _ in range(3)])
        self.dropout = dropout
        self.fc = nn.Linear(hidden_features, output_features)

    def forward(self, data):
        x = F.relu(self.node_encoder(data.x))
        for conv, norm in zip(self.convs, self.norms):
            residual = x
            x = conv(x, data.edge_index, data.edge_attr)
            x = F.relu(norm(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + residual
        return self.fc(global_mean_pool(x, data.batch))
