from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .neural_batch_v4 import CSGNNBatchV4, validate_csgnn_batch_v4
from .neural_identity_v1 import (
    CSGNNNeuralArchitectureSpecV1,
    make_neural_architecture_spec_v1,
    model_identity_hash,
)
from .structural_compiler_v4 import make_semantic_spec_v4


MAINLINE_VARIANTS = (
    "base_gine",
    "hop_gine_geodesic",
    "cc_witness_gine",
    "full_csgnn_geodesic_cc",
    "parameter_matched_base_gine",
)


def _mlp(widths: tuple[int, ...], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for idx, (left, right) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(left, right))
        if idx < len(widths) - 2:
            layers.append(nn.GELU())
            if float(dropout) > 0.0:
                layers.append(nn.Dropout(float(dropout)))
    return nn.Sequential(*layers)


def _index_add_sum(values: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = values.new_zeros((int(dim_size), values.size(-1)))
    if values.numel() == 0:
        return out
    out.index_add_(0, index.long().to(values.device), values)
    return out


def _support_mask(index: torch.Tensor, dim_size: int, *, like: torch.Tensor) -> torch.Tensor:
    mask = like.new_zeros((int(dim_size), 1))
    if index.numel():
        mask[index.long().to(like.device)] = 1.0
    return mask


class GINEBaseBlockV1(nn.Module):
    def __init__(self, hidden_dim: int, *, dropout: float = 0.0, residual: bool = True):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.residual = bool(residual)
        self.gine_mlp = _mlp((self.hidden_dim, 2 * self.hidden_dim, self.hidden_dim), dropout=dropout)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.last_original_edges_consumed_count = 0

    def forward(self, h: torch.Tensor, original_edge_index: torch.Tensor, original_edge_hidden: torch.Tensor) -> torch.Tensor:
        if original_edge_index.dim() != 2 or original_edge_index.size(0) != 2:
            raise ValueError("original_edge_index must have shape [2,E]")
        if original_edge_hidden.dim() != 2 or original_edge_hidden.size(1) != self.hidden_dim:
            raise ValueError("original_edge_hidden must have shape [E,H]")
        if original_edge_hidden.size(0) != original_edge_index.size(1):
            raise ValueError("original edge hidden count must match original_edge_index")
        src, dst = original_edge_index.long().to(h.device)
        self.last_original_edges_consumed_count = int(original_edge_index.size(1))
        messages = torch.relu(h[src] + original_edge_hidden.to(device=h.device, dtype=h.dtype)) if src.numel() else h.new_zeros((0, h.size(1)))
        aggregated = _index_add_sum(messages, dst, h.size(0))
        edge_state = self.gine_mlp(aggregated)
        edge_state = self.dropout(edge_state)
        return self.norm(h + edge_state) if self.residual else self.norm(edge_state)


class GeodesicHopAdapterV1(nn.Module):
    def __init__(self, hidden_dim: int, K: int, *, gate_init: float = 0.1, dropout: float = 0.0):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.K = int(K)
        if self.K < 2:
            raise ValueError("K must be at least 2")
        self.hop_levels = tuple(range(2, self.K + 1))
        self.projections = nn.ModuleDict({
            str(level): _mlp((self.hidden_dim, 2 * self.hidden_dim, self.hidden_dim), dropout=dropout)
            for level in self.hop_levels
        })
        self.norms = nn.ModuleDict({str(level): nn.LayerNorm(self.hidden_dim) for level in self.hop_levels})
        self.gates = nn.ParameterDict({
            str(level): nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))
            for level in self.hop_levels
        })
        self.last_delta_by_level: dict[int, torch.Tensor] = {}
        self.last_support_by_level: dict[int, torch.Tensor] = {}

    def forward(self, h: torch.Tensor, hop_edge_index_by_level: dict[int, torch.Tensor]) -> torch.Tensor:
        out = h.new_zeros(h.shape)
        self.last_delta_by_level = {}
        self.last_support_by_level = {}
        for level in self.hop_levels:
            if level not in hop_edge_index_by_level:
                raise ValueError(f"missing hop level {level}")
            if level == 1:
                raise ValueError("hop 1 branch is forbidden")
            edges = hop_edge_index_by_level[level].long().to(h.device)
            if edges.dim() != 2 or edges.size(0) != 2:
                raise ValueError(f"hop level {level} must have shape [2,E]")
            raw = _index_add_sum(h[edges[0]] if edges.numel() else h.new_zeros((0, h.size(1))), edges[1] if edges.numel() else edges.new_zeros((0,)), h.size(0))
            projected = self.projections[str(level)](raw)
            normalized = self.norms[str(level)](projected)
            mask = _support_mask(edges[1], h.size(0), like=h) if edges.numel() else h.new_zeros((h.size(0), 1))
            delta = mask * self.gates[str(level)].to(device=h.device, dtype=h.dtype) * normalized
            self.last_delta_by_level[level] = delta
            self.last_support_by_level[level] = mask
            out = out + delta
        return out

    def forward_local_surrogate(self, h: torch.Tensor) -> torch.Tensor:
        out = h.new_zeros(h.shape)
        self.last_delta_by_level = {}
        self.last_support_by_level = {}
        mask = h.new_ones((h.size(0), 1))
        for level in self.hop_levels:
            projected = self.projections[str(level)](h)
            normalized = self.norms[str(level)](projected)
            delta = mask * self.gates[str(level)].to(device=h.device, dtype=h.dtype) * normalized
            self.last_delta_by_level[level] = delta
            self.last_support_by_level[level] = mask
            out = out + delta
        return out


class CycleWitnessAdapterV1(nn.Module):
    def __init__(self, hidden_dim: int, R: int, *, gate_init: float = 0.1, dropout: float = 0.0):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.length_min = 3
        self.length_max = int(R)
        if self.length_max < self.length_min:
            raise ValueError("R must be at least 3")
        self.node_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.edge_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.length_embedding = nn.Embedding(self.length_max - self.length_min + 1, self.hidden_dim)
        self.token_mlp = _mlp((3 * self.hidden_dim, 2 * self.hidden_dim, self.hidden_dim), dropout=dropout)
        self.incidence_mlp = _mlp((self.hidden_dim, 2 * self.hidden_dim, self.hidden_dim), dropout=dropout)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))
        self.last_cycle_tokens: torch.Tensor | None = None
        self.last_delta: torch.Tensor | None = None
        self.last_support_mask: torch.Tensor | None = None
        self.last_undirected_edge_hidden: torch.Tensor | None = None
        self.last_mapping_multiplicity: torch.Tensor | None = None

    def undirected_edge_hidden(self, batch: CSGNNBatchV4) -> torch.Tensor:
        num_edges = int(batch.undirected_edge_pairs.size(1))
        ptr = batch.undirected_edge_original_directed_ptr.long().to(batch.original_edge_hidden.device)
        indices = batch.undirected_edge_original_directed_indices.long().to(batch.original_edge_hidden.device)
        if ptr.numel() != num_edges + 1:
            raise ValueError("undirected edge mapping pointer mismatch")
        hidden = batch.original_edge_hidden
        out = hidden.new_zeros((num_edges, hidden.size(1)))
        multiplicity = torch.empty((num_edges,), dtype=torch.long, device=hidden.device)
        for edge_id in range(num_edges):
            left = int(ptr[edge_id].item())
            right = int(ptr[edge_id + 1].item())
            if right <= left:
                raise ValueError("empty undirected-to-directed edge mapping")
            mapped = indices[left:right]
            if mapped.numel() == 0 or int(mapped.min().item()) < 0 or int(mapped.max().item()) >= int(hidden.size(0)):
                raise ValueError("invalid original directed edge mapping")
            out[edge_id] = hidden[mapped].mean(dim=0)
            multiplicity[edge_id] = int(mapped.numel())
        self.last_undirected_edge_hidden = out
        self.last_mapping_multiplicity = multiplicity
        return out

    def _cycle_ids_from_ptr(self, ptr: torch.Tensor) -> torch.Tensor:
        lengths = ptr[1:] - ptr[:-1]
        return torch.repeat_interleave(torch.arange(lengths.numel(), device=ptr.device, dtype=torch.long), lengths)

    def forward(self, h: torch.Tensor, batch: CSGNNBatchV4) -> torch.Tensor:
        num_cycles = int(batch.cycle_lengths.numel())
        if num_cycles == 0:
            self.last_cycle_tokens = h.new_zeros((0, h.size(1)))
            self.last_delta = h.new_zeros(h.shape)
            self.last_support_mask = h.new_zeros((h.size(0), 1))
            self.last_undirected_edge_hidden = h.new_zeros((int(batch.undirected_edge_pairs.size(1)), h.size(1)))
            self.last_mapping_multiplicity = torch.empty((int(batch.undirected_edge_pairs.size(1)),), dtype=torch.long, device=h.device)
            return self.last_delta
        if batch.cycle_lengths.min().item() < self.length_min or batch.cycle_lengths.max().item() > self.length_max:
            raise ValueError("cycle length outside model range")
        cycle_ids = self._cycle_ids_from_ptr(batch.cycle_node_ptr.to(h.device))
        if int(cycle_ids.numel()) != int(batch.cycle_nodes_flat.numel()):
            raise ValueError("cycle pointer mismatch")
        node_terms = self.node_projection(h[batch.cycle_nodes_flat.long().to(h.device)])
        node_sum = _index_add_sum(node_terms, cycle_ids, num_cycles)
        undirected_hidden = self.undirected_edge_hidden(batch).to(device=h.device, dtype=h.dtype)
        edge_ids = batch.cycle_edge_undirected_ids.long().to(h.device)
        if edge_ids.numel() != cycle_ids.numel():
            raise ValueError("cycle edge reference count mismatch")
        edge_terms = self.edge_projection(undirected_hidden[edge_ids])
        edge_sum = _index_add_sum(edge_terms, cycle_ids, num_cycles)
        length_index = batch.cycle_lengths.long().to(h.device) - self.length_min
        length_state = self.length_embedding(length_index)
        token = self.token_mlp(torch.cat((node_sum, edge_sum, length_state), dim=1))
        incidence = batch.cycle_incidence_index.long().to(h.device)
        if incidence.numel() == 0:
            raw = h.new_zeros(h.shape)
            support = h.new_zeros((h.size(0), 1))
        else:
            raw = _index_add_sum(token[incidence[1]], incidence[0], h.size(0))
            support = _support_mask(incidence[0], h.size(0), like=h)
        projected = self.incidence_mlp(raw)
        normalized = self.norm(projected)
        delta = support * self.gate.to(device=h.device, dtype=h.dtype) * normalized
        self.last_cycle_tokens = token
        self.last_delta = delta
        self.last_support_mask = support
        return delta

    def forward_local_surrogate(self, h: torch.Tensor) -> torch.Tensor:
        node_sum = self.node_projection(h)
        edge_sum = self.edge_projection(h)
        length_state = self.length_embedding.weight.mean(dim=0).view(1, -1).expand(h.size(0), -1)
        token = self.token_mlp(torch.cat((node_sum, edge_sum, length_state), dim=1))
        projected = self.incidence_mlp(token)
        normalized = self.norm(projected)
        delta = self.gate.to(device=h.device, dtype=h.dtype) * normalized
        self.last_cycle_tokens = token
        self.last_delta = delta
        self.last_support_mask = h.new_ones((h.size(0), 1))
        self.last_undirected_edge_hidden = h.new_zeros((0, h.size(1)))
        self.last_mapping_multiplicity = torch.empty((0,), dtype=torch.long, device=h.device)
        return delta


class CapacityMatchedLocalAdapterV1(nn.Module):
    def __init__(self, hidden_dim: int, K: int, R: int, *, path_gate_init: float = 0.1, cycle_gate_init: float = 0.1, dropout: float = 0.0):
        super().__init__()
        self.path_adapter = GeodesicHopAdapterV1(hidden_dim, K, gate_init=path_gate_init, dropout=dropout)
        self.cycle_adapter = CycleWitnessAdapterV1(hidden_dim, R, gate_init=cycle_gate_init, dropout=dropout)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.path_adapter.forward_local_surrogate(h), self.cycle_adapter.forward_local_surrogate(h)


class CSGNNLayerV1(nn.Module):
    def __init__(self, spec: CSGNNNeuralArchitectureSpecV1):
        super().__init__()
        self.spec = spec
        self.base = GINEBaseBlockV1(spec.hidden_dim, dropout=spec.dropout, residual=spec.base_residual)
        self.path_adapter = GeodesicHopAdapterV1(spec.hidden_dim, spec.path_hop_end, gate_init=spec.path_gate_init, dropout=spec.dropout) if spec.path_enabled and spec.variant != "parameter_matched_base_gine" else None
        self.cycle_adapter = CycleWitnessAdapterV1(spec.hidden_dim, spec.cycle_length_max, gate_init=spec.cycle_gate_init, dropout=spec.dropout) if spec.cycle_enabled and spec.variant != "parameter_matched_base_gine" else None
        self.capacity_adapter = CapacityMatchedLocalAdapterV1(spec.hidden_dim, spec.path_hop_end, spec.cycle_length_max, path_gate_init=spec.path_gate_init, cycle_gate_init=spec.cycle_gate_init, dropout=spec.dropout) if spec.variant == "parameter_matched_base_gine" else None
        self.last_path_delta: torch.Tensor | None = None
        self.last_cycle_delta: torch.Tensor | None = None

    def forward(self, h: torch.Tensor, batch: CSGNNBatchV4) -> torch.Tensor:
        base_next = self.base(h, batch.original_edge_index, batch.original_edge_hidden)
        path_delta = h.new_zeros(h.shape)
        cycle_delta = h.new_zeros(h.shape)
        if self.capacity_adapter is not None:
            path_delta, cycle_delta = self.capacity_adapter(h)
        else:
            if self.path_adapter is not None:
                path_delta = self.path_adapter(h, batch.hop_edge_index_by_level)
            if self.cycle_adapter is not None:
                cycle_delta = self.cycle_adapter(h, batch)
        self.last_path_delta = path_delta
        self.last_cycle_delta = cycle_delta
        return base_next + path_delta + cycle_delta


@dataclass(frozen=True)
class CSGNNCoreOutputV1:
    node_embeddings: torch.Tensor
    graph_embeddings: torch.Tensor
    diagnostics: dict[str, Any]


class CSGNNCoreV1(nn.Module):
    def __init__(self, spec: CSGNNNeuralArchitectureSpecV1):
        super().__init__()
        if spec.variant not in MAINLINE_VARIANTS:
            raise ValueError(f"unsupported CSGNN variant: {spec.variant}")
        if spec.readout not in {"sum", "mean"}:
            raise ValueError("readout must be sum or mean")
        self.spec = spec
        self.layers = nn.ModuleList(CSGNNLayerV1(spec) for _ in range(spec.num_layers))
        self.architecture_identity_hash = model_identity_hash(spec)

    @classmethod
    def from_profile(
        cls,
        *,
        variant: str,
        hidden_dim: int = 16,
        num_layers: int = 2,
        K: int = 3,
        R: int = 6,
        dropout: float = 0.0,
        readout: str = "sum",
    ) -> "CSGNNCoreV1":
        return cls(make_neural_architecture_spec_v1(variant=variant, hidden_dim=hidden_dim, num_layers=num_layers, K=K, R=R, dropout=dropout, readout=readout))

    def _validate_batch_for_forward(self, batch: CSGNNBatchV4) -> None:
        validate_csgnn_batch_v4(batch, hidden_dim=self.spec.hidden_dim, K=self.spec.path_hop_end, R=self.spec.cycle_length_max)
        if self.spec.variant != "base_gine":
            expected = make_semantic_spec_v4(self.spec.path_hop_end, self.spec.cycle_length_max)
            if not batch.semantic_spec_sha256_by_graph or any(digest != expected.semantic_spec_sha256() for digest in batch.semantic_spec_sha256_by_graph):
                raise ValueError("structural semantic spec sha256 mismatch")
            if any(pid != expected.preprocessing_id() for pid in batch.preprocessing_id_by_graph):
                raise ValueError("preprocessing ID mismatch")

    def forward(self, batch: CSGNNBatchV4, *, return_diagnostics: bool = True) -> CSGNNCoreOutputV1:
        self._validate_batch_for_forward(batch)
        h0 = batch.node_hidden
        h = h0
        path_deltas: list[torch.Tensor] = []
        cycle_deltas: list[torch.Tensor] = []
        for layer in self.layers:
            h = layer(h, batch)
            path_deltas.append(layer.last_path_delta if layer.last_path_delta is not None else h0.new_zeros(h0.shape))
            cycle_deltas.append(layer.last_cycle_delta if layer.last_cycle_delta is not None else h0.new_zeros(h0.shape))
        graph_embeddings = global_pool(h, batch.graph_batch, batch.num_graphs, mode=self.spec.readout)
        diagnostics: dict[str, Any] = {}
        if return_diagnostics:
            path_delta = torch.stack(path_deltas).sum(dim=0) if path_deltas else h0.new_zeros(h0.shape)
            cycle_delta = torch.stack(cycle_deltas).sum(dim=0) if cycle_deltas else h0.new_zeros(h0.shape)
            path_support: dict[int, torch.Tensor] = {}
            path_norm: dict[int, float] = {}
            cycle_support = h0.new_zeros((h0.size(0), 1))
            edge_multiplicity = torch.empty((0,), dtype=torch.long, device=h0.device)
            for layer in self.layers:
                adapter = layer.path_adapter or (layer.capacity_adapter.path_adapter if layer.capacity_adapter is not None else None)
                if adapter is not None:
                    for level, mask in adapter.last_support_by_level.items():
                        path_support[level] = mask
                    for level, delta in adapter.last_delta_by_level.items():
                        path_norm[level] = float(delta.norm().detach().cpu().item())
                cycle_adapter = layer.cycle_adapter or (layer.capacity_adapter.cycle_adapter if layer.capacity_adapter is not None else None)
                if cycle_adapter is not None:
                    cycle_support = cycle_adapter.last_support_mask if cycle_adapter.last_support_mask is not None else cycle_support
                    edge_multiplicity = cycle_adapter.last_mapping_multiplicity if cycle_adapter.last_mapping_multiplicity is not None else edge_multiplicity
            diagnostics = {
                "path_delta": path_delta,
                "cycle_delta": cycle_delta,
                "path_support_mask_by_level": path_support,
                "cycle_support_mask": cycle_support,
                "path_delta_norm_by_level": path_norm,
                "cycle_delta_norm": float(cycle_delta.norm().detach().cpu().item()),
                "num_cycle_tokens": int(batch.cycle_lengths.numel()),
                "num_cycle_incidences": int(batch.cycle_incidence_index.size(1)),
                "undirected_edge_mapping_multiplicity": edge_multiplicity.detach().cpu().tolist(),
                "original_directed_edge_count": int(batch.original_edge_index.size(1)),
                "original_edges_consumed_count": int(sum(layer.base.last_original_edges_consumed_count for layer in self.layers)),
                "variant": self.spec.variant,
                "architecture_identity_hash": self.architecture_identity_hash,
                "structural_semantic_spec_sha256": tuple(batch.semantic_spec_sha256_by_graph),
            }
        return CSGNNCoreOutputV1(node_embeddings=h, graph_embeddings=graph_embeddings, diagnostics=diagnostics)


def global_pool(h: torch.Tensor, graph_batch: torch.Tensor, num_graphs: int, *, mode: str = "sum") -> torch.Tensor:
    out = h.new_zeros((int(num_graphs), h.size(1)))
    out.index_add_(0, graph_batch.long().to(h.device), h)
    if mode == "mean":
        counts = h.new_zeros((int(num_graphs), 1))
        counts.index_add_(0, graph_batch.long().to(h.device), h.new_ones((h.size(0), 1)))
        out = out / counts.clamp_min(1.0)
    elif mode != "sum":
        raise ValueError("readout must be sum or mean")
    return out


def build_csgnn_core_v1(
    variant: str,
    *,
    hidden_dim: int = 16,
    num_layers: int = 2,
    K: int = 3,
    R: int = 6,
    dropout: float = 0.0,
    readout: str = "sum",
) -> CSGNNCoreV1:
    return CSGNNCoreV1.from_profile(variant=variant, hidden_dim=hidden_dim, num_layers=num_layers, K=K, R=R, dropout=dropout, readout=readout)


def set_structural_gates_(model: CSGNNCoreV1, value: float) -> None:
    for layer in model.layers:
        adapters = []
        if layer.path_adapter is not None:
            adapters.append(layer.path_adapter)
        if layer.capacity_adapter is not None:
            adapters.append(layer.capacity_adapter.path_adapter)
        for adapter in adapters:
            for gate in adapter.gates.values():
                gate.data.fill_(float(value))
        cycle_adapters = []
        if layer.cycle_adapter is not None:
            cycle_adapters.append(layer.cycle_adapter)
        if layer.capacity_adapter is not None:
            cycle_adapters.append(layer.capacity_adapter.cycle_adapter)
        for adapter in cycle_adapters:
            adapter.gate.data.fill_(float(value))


def copy_base_weights_(target: CSGNNCoreV1, source: CSGNNCoreV1) -> None:
    for target_layer, source_layer in zip(target.layers, source.layers):
        target_layer.base.load_state_dict(source_layer.base.state_dict())


def copy_path_weights_(target: CSGNNCoreV1, source: CSGNNCoreV1) -> None:
    for target_layer, source_layer in zip(target.layers, source.layers):
        if target_layer.path_adapter is not None and source_layer.path_adapter is not None:
            target_layer.path_adapter.load_state_dict(source_layer.path_adapter.state_dict())


def copy_cycle_weights_(target: CSGNNCoreV1, source: CSGNNCoreV1) -> None:
    for target_layer, source_layer in zip(target.layers, source.layers):
        if target_layer.cycle_adapter is not None and source_layer.cycle_adapter is not None:
            target_layer.cycle_adapter.load_state_dict(source_layer.cycle_adapter.state_dict())


def parameter_count_report(model: nn.Module) -> dict[str, int]:
    groups = {
        "base_trainable_parameters": 0,
        "path_trainable_parameters": 0,
        "cycle_trainable_parameters": 0,
        "readout_trainable_parameters": 0,
        "other_trainable_parameters": 0,
    }
    total = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        count = int(param.numel())
        total += count
        if ".base." in name:
            groups["base_trainable_parameters"] += count
        elif ".path_adapter." in name or ".capacity_adapter.path_adapter." in name:
            groups["path_trainable_parameters"] += count
        elif ".cycle_adapter." in name or ".capacity_adapter.cycle_adapter." in name:
            groups["cycle_trainable_parameters"] += count
        else:
            groups["other_trainable_parameters"] += count
    return {"total_trainable_parameters": total, **groups}


def parameter_activity_report(model: nn.Module) -> dict[str, Any]:
    active_names: list[str] = []
    inactive_names: list[str] = []
    active_count = 0
    inactive_count = 0
    checked = False
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        grad = param.grad
        if grad is None:
            inactive_names.append(name)
            inactive_count += int(param.numel())
            continue
        checked = True
        finite_nonzero = torch.isfinite(grad).all().item() and bool(torch.count_nonzero(grad).item() > 0)
        if finite_nonzero:
            active_names.append(name)
            active_count += int(param.numel())
        else:
            inactive_names.append(name)
            inactive_count += int(param.numel())
    if not checked:
        status = "not_checked"
    elif active_count > 0 and inactive_count == 0:
        status = "all_active"
    elif active_count > 0:
        status = "partially_active"
    else:
        status = "none_active"
    return {
        "active_parameter_count": active_count,
        "inactive_parameter_count": inactive_count,
        "active_parameter_names": active_names,
        "inactive_parameter_names": inactive_names,
        "activity_status": status,
    }
