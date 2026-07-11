from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import nn

from .conv import aggregate_sum


def _gate_logit(value: float) -> float:
    value = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return math.log(value / (1.0 - value))


def aggregate_mean(x: torch.Tensor, edge_index: torch.Tensor | None, num_nodes: int) -> torch.Tensor:
    if edge_index is None or edge_index.numel() == 0:
        return x.new_zeros((num_nodes, x.size(-1)))
    summed = aggregate_sum(x, edge_index, num_nodes)
    dst = edge_index[1].long().to(x.device)
    deg = x.new_zeros((num_nodes, 1))
    deg.index_add_(0, dst, x.new_ones((dst.numel(), 1)))
    return summed / deg.clamp_min(1.0)


def destination_support_mask(
    edge_index: torch.Tensor | None,
    num_nodes: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    mask = torch.zeros((int(num_nodes), 1), device=device, dtype=dtype)
    if edge_index is None:
        return mask
    if not isinstance(edge_index, torch.Tensor):
        raise TypeError("edge_index must be a torch.Tensor or None")
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError(f"edge_index must have shape [2, num_edges], got {tuple(edge_index.shape)}")
    if edge_index.numel() == 0:
        return mask
    dst = edge_index[1].long().to(device)
    mask[dst] = 1.0
    return mask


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


class NormalizedHopStratifiedAdapter(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        path_radius_K: int,
        *,
        start_hop: int = 2,
        aggregation: str = "mean",
        channel_norm: str = "layernorm",
        gate_init: float = 0.1,
        share_hop_weights: bool = True,
    ):
        super().__init__()
        if path_radius_K < 1:
            raise ValueError("path_radius_K must be positive")
        if start_hop < 1:
            raise ValueError("start_hop must be positive")
        if aggregation not in {"mean", "sum"}:
            raise ValueError("aggregation must be mean or sum")
        if channel_norm not in {"layernorm", "none"}:
            raise ValueError("channel_norm must be layernorm or none")
        self.hidden_dim = int(hidden_dim)
        self.path_radius_K = int(path_radius_K)
        self.start_hop = int(start_hop)
        self.aggregation = aggregation
        self.channel_norm = channel_norm
        self.share_hop_weights = bool(share_hop_weights)
        hop_count = max(0, self.path_radius_K - self.start_hop + 1)
        if share_hop_weights:
            self.message = nn.Linear(hidden_dim, hidden_dim)
        else:
            self.messages = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(hop_count))
        self.hop_embedding = nn.Embedding(max(1, hop_count), hidden_dim)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(hop_count)) if channel_norm == "layernorm" else None
        self.gates = nn.Parameter(torch.full((hop_count,), _gate_logit(gate_init)))

    def forward(self, h: torch.Tensor, hop_edge_index: Mapping[int, torch.Tensor] | None) -> torch.Tensor:
        if not hop_edge_index or self.gates.numel() == 0:
            return h
        out = h.new_zeros(h.shape)
        num_nodes = h.size(0)
        for idx, hop in enumerate(range(self.start_hop, self.path_radius_K + 1)):
            edges = hop_edge_index.get(hop)
            edges = edges.to(h.device) if edges is not None else None
            support_mask = destination_support_mask(edges, num_nodes, device=h.device, dtype=h.dtype)
            if bool(torch.count_nonzero(support_mask).item() == 0):
                continue
            if self.aggregation == "mean":
                msg = aggregate_mean(h, edges, num_nodes)
            else:
                msg = aggregate_sum(h, edges, num_nodes)
            if self.share_hop_weights:
                msg = self.message(msg)
            else:
                msg = self.messages[idx](msg)
            msg = msg + self.hop_embedding.weight[idx].view(1, -1)
            if self.norms is not None:
                msg = self.norms[idx](msg)
            msg = torch.sigmoid(self.gates[idx]) * msg
            out = out + msg * support_mask
        return h + out


class NormalizedCCFeatAdapter(nn.Module):
    def __init__(self, cc_dim: int, hidden_dim: int, *, channel_norm: str = "layernorm", gate_init: float = 0.1):
        super().__init__()
        if channel_norm not in {"layernorm", "none"}:
            raise ValueError("channel_norm must be layernorm or none")
        self.cc_dim = int(cc_dim)
        self.hidden_dim = int(hidden_dim)
        self.project = nn.Linear(cc_dim, hidden_dim) if cc_dim > 0 else None
        self.norm = nn.LayerNorm(hidden_dim) if cc_dim > 0 and channel_norm == "layernorm" else None
        self.gate = nn.Parameter(torch.tensor(_gate_logit(gate_init))) if cc_dim > 0 else None

    def forward(self, h: torch.Tensor, ccfeat: torch.Tensor | None) -> torch.Tensor:
        if self.project is None or self.gate is None or ccfeat is None or ccfeat.numel() == 0:
            return h
        z = self.project(ccfeat.to(device=h.device, dtype=h.dtype))
        if self.norm is not None:
            z = self.norm(z)
        return h + torch.sigmoid(self.gate) * z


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
