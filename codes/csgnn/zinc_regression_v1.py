from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .neural_batch_v4 import CSGNNBatchV4, CSGNNGraphInputV4, collate_csgnn_graph_inputs_v4, csgnn_batch_device_v4, move_csgnn_batch_v4
from .neural_csgnn_v1 import CSGNNCoreV1, RUNTIME_BACKEND_IDENTITY_V2, build_csgnn_core_v1
from .zinc_neural_adapter_v2 import ZINCEdgeCategoricalEncoderV2, ZINCNodeCategoricalEncoderV2


@dataclass(frozen=True)
class ZINCRegressionBatchV1:
    node_categorical: torch.Tensor
    edge_categorical: torch.Tensor
    node_ptr: torch.Tensor
    directed_edge_ptr: torch.Tensor
    csgnn_batch: CSGNNBatchV4
    targets: torch.Tensor
    graph_identities: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ZINCRegressionOutputV1:
    prediction: torch.Tensor
    graph_embedding: torch.Tensor
    diagnostics: dict[str, Any]


def _replace_batch_hidden(batch: CSGNNBatchV4, node_hidden: torch.Tensor, edge_hidden: torch.Tensor) -> CSGNNBatchV4:
    if csgnn_batch_device_v4(batch) != node_hidden.device or edge_hidden.device != node_hidden.device:
        raise ValueError("mixed-device encoded inputs and runtime batch")
    return replace(batch, node_hidden=node_hidden, original_edge_hidden=edge_hidden)


def move_zinc_regression_batch_v1(batch: ZINCRegressionBatchV1, device: torch.device | str) -> ZINCRegressionBatchV1:
    """The single, explicit device-transfer boundary for a complete runtime batch."""
    return replace(
        batch,
        node_categorical=batch.node_categorical.to(device),
        edge_categorical=batch.edge_categorical.to(device),
        node_ptr=batch.node_ptr.to(device),
        directed_edge_ptr=batch.directed_edge_ptr.to(device),
        csgnn_batch=move_csgnn_batch_v4(batch.csgnn_batch, device),
        targets=batch.targets.to(device),
    )


def node_induced_cycle_counts_by_length_v1(
    batch: CSGNNBatchV4,
    lengths: Sequence[int],
) -> torch.Tensor:
    ordered_lengths = tuple(int(length) for length in lengths)
    if not ordered_lengths or len(set(ordered_lengths)) != len(ordered_lengths):
        raise ValueError("static cycle lengths must be nonempty and unique")
    counts = torch.zeros(
        (int(batch.node_hidden.size(0)), len(ordered_lengths)),
        dtype=batch.node_hidden.dtype,
        device=batch.node_hidden.device,
    )
    if batch.cycle_incidence_cycle_ids.numel() == 0:
        return counts
    incidence_lengths = batch.cycle_lengths.index_select(0, batch.cycle_incidence_cycle_ids)
    for column, length in enumerate(ordered_lengths):
        nodes = batch.cycle_incidence_node_ids[incidence_lengths == length]
        if nodes.numel():
            counts[:, column] = torch.bincount(
                nodes,
                minlength=int(batch.node_hidden.size(0)),
            ).to(dtype=batch.node_hidden.dtype)
    return counts


class StaticCycleCountInputV1(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        cycle_lengths: Sequence[int],
        *,
        mlp_hidden_dim: int,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.cycle_lengths = tuple(int(length) for length in cycle_lengths)
        self.mlp_hidden_dim = int(mlp_hidden_dim)
        if self.mlp_hidden_dim <= 0:
            raise ValueError("static cycle MLP hidden dimension must be positive")
        self.cycle_mlp = nn.Sequential(
            nn.Linear(len(self.cycle_lengths), self.mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(self.mlp_hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )
        self.input_fusion = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
        )
        self.last_cycle_counts: torch.Tensor | None = None
        self.last_static_embedding: torch.Tensor | None = None

    def forward(self, node_hidden: torch.Tensor, batch: CSGNNBatchV4) -> torch.Tensor:
        counts = node_induced_cycle_counts_by_length_v1(batch, self.cycle_lengths)
        static_embedding = self.cycle_mlp(counts)
        fused = node_hidden + self.input_fusion(torch.cat((node_hidden, static_embedding), dim=1))
        self.last_cycle_counts = counts
        self.last_static_embedding = static_embedding
        return fused


class ZINCCSGNNRegressorV1(nn.Module):
    def __init__(
        self,
        *,
        schema: Mapping[str, Any],
        variant: str,
        hidden_dim: int = 64,
        num_layers: int = 4,
        K: int = 4,
        R: int = 6,
        dropout: float = 0.0,
        readout: str = "sum",
        encoder_seed: int = 0,
        core_variant: str | None = None,
        static_cycle_lengths: Sequence[int] | None = None,
        static_cycle_mlp_hidden_dim: int | None = None,
    ):
        super().__init__()
        self.variant = variant
        self.core_variant = variant if core_variant is None else core_variant
        self.hidden_dim = int(hidden_dim)
        self.node_encoder = ZINCNodeCategoricalEncoderV2(schema, hidden_dim=hidden_dim, seed=encoder_seed)
        self.edge_encoder = ZINCEdgeCategoricalEncoderV2(schema, hidden_dim=hidden_dim, seed=encoder_seed + 104729)
        if static_cycle_lengths is None:
            if static_cycle_mlp_hidden_dim is not None:
                raise ValueError("static cycle MLP width requires static cycle lengths")
            self.static_cycle_input = None
        else:
            if static_cycle_mlp_hidden_dim is None:
                raise ValueError("static cycle lengths require an MLP hidden dimension")
            self.static_cycle_input = StaticCycleCountInputV1(
                hidden_dim,
                static_cycle_lengths,
                mlp_hidden_dim=static_cycle_mlp_hidden_dim,
            )
        self.core = build_csgnn_core_v1(
            self.core_variant,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            K=K,
            R=R,
            dropout=dropout,
            readout=readout,
        )
        self.regression_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.model_profile = {
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "K": int(K),
            "R": int(R),
            "dropout": float(dropout),
            "readout": readout,
            "prediction_head": [int(hidden_dim), int(hidden_dim), 1],
            "lstm": False,
            "shared_prediction_head": True,
            "runtime_backend_identity": dict(RUNTIME_BACKEND_IDENTITY_V2),
        }
        if self.static_cycle_input is not None:
            self.model_profile["static_cycle_input"] = {
                "cycle_lengths": list(self.static_cycle_input.cycle_lengths),
                "mlp_shape": [
                    len(self.static_cycle_input.cycle_lengths),
                    self.static_cycle_input.mlp_hidden_dim,
                    int(hidden_dim),
                ],
                "fusion_shape": [2 * int(hidden_dim), int(hidden_dim)],
                "injection": "once_before_first_backbone_layer",
                "dynamic_cycle_channel": False,
            }

    def forward(self, batch: ZINCRegressionBatchV1, *, return_diagnostics: bool | None = None, diagnostic_level: str = "none") -> ZINCRegressionOutputV1:
        device = next(self.parameters()).device
        tensor_devices = {batch.node_categorical.device, batch.edge_categorical.device, batch.node_ptr.device, batch.directed_edge_ptr.device, batch.targets.device, csgnn_batch_device_v4(batch.csgnn_batch)}
        if tensor_devices != {device}:
            raise ValueError("move the complete ZINC runtime batch once before forward")
        node_hidden = self.node_encoder(batch.node_categorical)
        edge_hidden = self.edge_encoder(batch.edge_categorical)
        if self.static_cycle_input is not None:
            node_hidden = self.static_cycle_input(node_hidden, batch.csgnn_batch)
        csgnn_batch = _replace_batch_hidden(batch.csgnn_batch, node_hidden, edge_hidden)
        core_out = self.core(csgnn_batch, return_diagnostics=return_diagnostics, diagnostic_level=diagnostic_level)
        prediction = self.regression_head(core_out.graph_embeddings).reshape(-1)
        if prediction.shape != (int(batch.targets.numel()),):
            raise ValueError("prediction shape must be [B]")
        diagnostics = dict(core_out.diagnostics)
        if diagnostics and self.static_cycle_input is not None:
            counts = self.static_cycle_input.last_cycle_counts
            diagnostics.update({
                "static_cycle_lengths": self.static_cycle_input.cycle_lengths,
                "static_cycle_count_sum": (
                    float(counts.sum().detach().cpu().item()) if counts is not None else 0.0
                ),
                "static_cycle_injection": "once_before_first_backbone_layer",
                "dynamic_cycle_channel": False,
            })
        return ZINCRegressionOutputV1(
            prediction=prediction,
            graph_embedding=core_out.graph_embeddings,
            diagnostics=diagnostics,
        )


def build_zinc_regression_batch_v1(
    records: Sequence[Any],
    artifacts: Sequence[Mapping[str, Any]],
    targets: Sequence[Any],
    *,
    hidden_dim: int = 64,
    K: int = 4,
    R: int = 6,
) -> ZINCRegressionBatchV1:
    if not (len(records) == len(artifacts) == len(targets)) or not records:
        raise ValueError("records, artifacts, and targets must be nonempty equal-length sequences")
    node_chunks = [record.node_categorical for record in records]
    edge_chunks = [record.edge_categorical.view(-1, 1) if record.edge_categorical.dim() == 1 else record.edge_categorical for record in records]
    node_ptr = [0]
    edge_ptr = [0]
    graph_inputs: list[CSGNNGraphInputV4] = []
    identities: list[dict[str, Any]] = []
    for record, artifact in zip(records, artifacts):
        node_ptr.append(node_ptr[-1] + int(record.node_categorical.size(0)))
        edge_ptr.append(edge_ptr[-1] + int(record.edge_categorical.size(0)))
        graph_inputs.append(
            CSGNNGraphInputV4(
                node_hidden=torch.zeros((int(record.node_categorical.size(0)), hidden_dim), dtype=torch.float32),
                original_edge_index=record.original_edge_index,
                original_edge_hidden=torch.zeros((int(record.edge_categorical.size(0)), hidden_dim), dtype=torch.float32),
                structural_artifact=artifact,
            )
        )
        identities.append(record.to_metadata_dict())
    target_tensor = torch.stack([target.target.reshape(()) for target in targets]).to(dtype=torch.float32)
    return ZINCRegressionBatchV1(
        node_categorical=torch.cat(node_chunks, dim=0).long(),
        edge_categorical=torch.cat(edge_chunks, dim=0).long(),
        node_ptr=torch.tensor(node_ptr, dtype=torch.long),
        directed_edge_ptr=torch.tensor(edge_ptr, dtype=torch.long),
        csgnn_batch=collate_csgnn_graph_inputs_v4(graph_inputs, hidden_dim=hidden_dim, K=K, R=R),
        targets=target_tensor,
        graph_identities=tuple(identities),
    )
