from __future__ import annotations

from typing import Mapping

import torch
from torch import nn

from .conv import aggregate_sum


class CCFeatAdapter(nn.Module):
    def __init__(self, cc_dim: int, hidden_dim: int):
        super().__init__()
        self.cc_dim = int(cc_dim)
        self.hidden_dim = int(hidden_dim)
        self.project = nn.Linear(cc_dim, hidden_dim) if cc_dim > 0 else None
        self.gate = nn.Linear(hidden_dim, hidden_dim) if cc_dim > 0 else None

    def forward(self, h: torch.Tensor, ccfeat: torch.Tensor | None) -> torch.Tensor:
        if self.project is None or ccfeat is None or ccfeat.numel() == 0:
            return h
        z = self.project(ccfeat.to(device=h.device, dtype=h.dtype))
        gate = torch.sigmoid(self.gate(h))
        return h + gate * z


class HopStratifiedAdapter(nn.Module):
    def __init__(self, hidden_dim: int, path_radius_K: int, share_hop_weights: bool = True):
        super().__init__()
        if path_radius_K < 1:
            raise ValueError("path_radius_K must be positive")
        self.hidden_dim = int(hidden_dim)
        self.path_radius_K = int(path_radius_K)
        self.share_hop_weights = bool(share_hop_weights)
        if share_hop_weights:
            self.message = nn.Linear(hidden_dim, hidden_dim)
        else:
            self.messages = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(path_radius_K))
        self.hop_embedding = nn.Embedding(path_radius_K, hidden_dim)
        self.gates = nn.Parameter(torch.zeros(path_radius_K))

    def forward(self, h: torch.Tensor, hop_edge_index: Mapping[int, torch.Tensor] | None) -> torch.Tensor:
        if not hop_edge_index:
            return h
        out = h.new_zeros(h.shape)
        num_nodes = h.size(0)
        for hop in range(1, self.path_radius_K + 1):
            edges = hop_edge_index.get(hop)
            msg = aggregate_sum(h, edges.to(h.device) if edges is not None else None, num_nodes)
            if self.share_hop_weights:
                msg = self.message(msg)
            else:
                msg = self.messages[hop - 1](msg)
            msg = msg + self.hop_embedding.weight[hop - 1].view(1, -1)
            out = out + torch.sigmoid(self.gates[hop - 1]) * msg
        return h + out


class FullCEMAdapter(nn.Module):
    def __init__(self, hidden_dim: int, path_radius_K: int, cc_dim: int, share_hop_weights: bool = True):
        super().__init__()
        self.path_adapter = HopStratifiedAdapter(hidden_dim, path_radius_K, share_hop_weights=share_hop_weights)
        self.cc_adapter = CCFeatAdapter(cc_dim, hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        hop_edge_index: Mapping[int, torch.Tensor] | None,
        ccfeat: torch.Tensor | None,
    ) -> torch.Tensor:
        h = self.path_adapter(h, hop_edge_index)
        return self.cc_adapter(h, ccfeat)
