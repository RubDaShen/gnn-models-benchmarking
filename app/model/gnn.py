from __future__ import annotations

import torch
from torch.nn import BatchNorm1d, Linear, functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, global_mean_pool

from app.config.config import Config


class GNN(torch.nn.Module):
    """Two convolutions, batch norm, mean pooling, linear head.

    Identical for the three architectures; only the convolution operator changes.
    """

    def __init__(self, conv_type: str, in_dim: int, cfg: Config):
        super().__init__()
        self.dropout = cfg.dropout
        hidden = cfg.hidden
        if conv_type == "GCN":
            self.conv1, self.conv2 = GCNConv(in_dim, hidden), GCNConv(hidden, hidden)
        elif conv_type == "GraphSAGE":
            self.conv1, self.conv2 = SAGEConv(in_dim, hidden), SAGEConv(hidden, hidden)
        elif conv_type == "GAT":
            per_head = hidden // cfg.gat_heads
            self.conv1 = GATConv(in_dim, per_head, heads=cfg.gat_heads, concat=True)
            self.conv2 = GATConv(hidden, per_head, heads=cfg.gat_heads, concat=True)
        else:
            raise ValueError(f"unknown convolution: {conv_type}")
        self.bn1 = BatchNorm1d(hidden)
        self.bn2 = BatchNorm1d(hidden)
        self.head = Linear(hidden, 1)

    def forward(self, x, edge_index, batch):
        h = F.relu(self.bn1(self.conv1(x, edge_index)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.bn2(self.conv2(h, edge_index)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(global_mean_pool(h, batch))
