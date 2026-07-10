from __future__ import annotations

import torch
from torch import nn

from .conv import aggregate_sum


class SimpleGraphBackbone(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int = 3, dropout: float = 0.0):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.input = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.activation(self.input(x))
        for layer in self.layers:
            msg = aggregate_sum(h, edge_index, h.size(0))
            h = self.activation(layer(h + msg))
            h = self.dropout(h)
        return h


class ParameterMatchedBase(nn.Module):
    def __init__(self, hidden_dim: int, extra_dim: int):
        super().__init__()
        self.neutral = nn.Sequential(
            nn.Linear(hidden_dim, max(hidden_dim, extra_dim)),
            nn.ReLU(),
            nn.Linear(max(hidden_dim, extra_dim), hidden_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.neutral(h)


def count_parameters(module: nn.Module) -> int:
    return sum(param.numel() for param in module.parameters() if param.requires_grad)
