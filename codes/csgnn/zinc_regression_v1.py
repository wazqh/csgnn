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
    ):
        super().__init__()
        self.variant = variant
        self.hidden_dim = int(hidden_dim)
        self.node_encoder = ZINCNodeCategoricalEncoderV2(schema, hidden_dim=hidden_dim, seed=encoder_seed)
        self.edge_encoder = ZINCEdgeCategoricalEncoderV2(schema, hidden_dim=hidden_dim, seed=encoder_seed + 104729)
        self.core = build_csgnn_core_v1(
            variant,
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

    def forward(self, batch: ZINCRegressionBatchV1, *, return_diagnostics: bool | None = None, diagnostic_level: str = "none") -> ZINCRegressionOutputV1:
        device = next(self.parameters()).device
        tensor_devices = {batch.node_categorical.device, batch.edge_categorical.device, batch.node_ptr.device, batch.directed_edge_ptr.device, batch.targets.device, csgnn_batch_device_v4(batch.csgnn_batch)}
        if tensor_devices != {device}:
            raise ValueError("move the complete ZINC runtime batch once before forward")
        node_hidden = self.node_encoder(batch.node_categorical)
        edge_hidden = self.edge_encoder(batch.edge_categorical)
        csgnn_batch = _replace_batch_hidden(batch.csgnn_batch, node_hidden, edge_hidden)
        core_out = self.core(csgnn_batch, return_diagnostics=return_diagnostics, diagnostic_level=diagnostic_level)
        prediction = self.regression_head(core_out.graph_embeddings).reshape(-1)
        if prediction.shape != (int(batch.targets.numel()),):
            raise ValueError("prediction shape must be [B]")
        return ZINCRegressionOutputV1(prediction=prediction, graph_embedding=core_out.graph_embeddings, diagnostics=core_out.diagnostics)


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
