from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F


def aggregate_sum(x: torch.Tensor, edge_index: Optional[torch.Tensor], num_nodes: int) -> torch.Tensor:
    if edge_index is None or edge_index.numel() == 0:
        return x.new_zeros((num_nodes, x.size(-1)))
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")

    src, dst = edge_index[0].long(), edge_index[1].long()
    out = x.new_zeros((num_nodes, x.size(-1)))
    out.index_add_(0, dst, x[src])
    return out


class CSGNNConv(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        k: int,
        use_cp: bool = True,
        use_cc: bool = True,
        stratified_cp: bool = True,
        preserve_original_edges: bool = True,
    ):
        super().__init__()
        if k < 1:
            raise ValueError("k must be positive")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.k = k
        self.use_cp = use_cp
        self.use_cc = use_cc
        self.stratified_cp = stratified_cp
        self.preserve_original_edges = preserve_original_edges

        self.self_lin = nn.Linear(in_dim, out_dim)
        self.original_lin = nn.Linear(in_dim, out_dim)

        if use_cp:
            cp_in_dim = in_dim * k if stratified_cp else in_dim
            self.cp_lin = nn.Linear(cp_in_dim, out_dim)
        else:
            self.cp_lin = None

        self.cc_lin = nn.Linear(in_dim, out_dim) if use_cc else None

        update_terms = 1
        if preserve_original_edges:
            update_terms += 1
        if use_cp:
            update_terms += 1
        if use_cc:
            update_terms += 1
        self.update = nn.Sequential(
            nn.Linear(out_dim * update_terms, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def reset_parameters(self) -> None:
        self.self_lin.reset_parameters()
        self.original_lin.reset_parameters()
        if self.cp_lin is not None:
            self.cp_lin.reset_parameters()
        if self.cc_lin is not None:
            self.cc_lin.reset_parameters()
        for layer in self.update:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def _path_support(
        self,
        x: torch.Tensor,
        cp_edges_by_hop: Optional[Dict[int, torch.Tensor]],
        num_nodes: int,
    ) -> torch.Tensor:
        if not cp_edges_by_hop:
            if self.stratified_cp:
                return x.new_zeros((num_nodes, x.size(-1) * self.k))
            return x.new_zeros((num_nodes, x.size(-1)))

        if self.stratified_cp:
            strata = [
                aggregate_sum(x, cp_edges_by_hop.get(hop), num_nodes)
                for hop in range(1, self.k + 1)
            ]
            return torch.cat(strata, dim=-1)

        union_edges = [
            edges for hop, edges in cp_edges_by_hop.items()
            if 1 <= int(hop) <= self.k and edges is not None and edges.numel() > 0
        ]
        if not union_edges:
            return x.new_zeros((num_nodes, x.size(-1)))
        return aggregate_sum(x, torch.cat(union_edges, dim=1), num_nodes)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        cp_edges_by_hop: Optional[Dict[int, torch.Tensor]] = None,
        cc_membership: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        terms = [self.self_lin(x)]

        if self.preserve_original_edges:
            original_msg = aggregate_sum(x, edge_index, num_nodes)
            terms.append(self.original_lin(original_msg))

        if self.use_cp:
            path_msg = self._path_support(x, cp_edges_by_hop, num_nodes)
            terms.append(self.cp_lin(path_msg))

        if self.use_cc:
            cycle_msg = aggregate_sum(x, cc_membership, num_nodes)
            terms.append(self.cc_lin(cycle_msg))

        return self.update(torch.cat(terms, dim=-1))


def global_add_pool(x: torch.Tensor, batch: Optional[torch.Tensor]) -> torch.Tensor:
    if batch is None:
        return x.sum(dim=0, keepdim=True)
    batch = batch.long()
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
    out = x.new_zeros((num_graphs, x.size(-1)))
    out.index_add_(0, batch, x)
    return out
