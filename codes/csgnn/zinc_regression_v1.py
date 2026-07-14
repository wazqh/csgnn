from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .neural_batch_v4 import CSGNNBatchV4, CSGNNGraphInputV4, collate_csgnn_graph_inputs_v4
from .neural_csgnn_v1 import CSGNNCoreV1, build_csgnn_core_v1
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
    return CSGNNBatchV4(
        node_hidden=node_hidden,
        original_edge_index=batch.original_edge_index.to(node_hidden.device),
        original_edge_hidden=edge_hidden,
        graph_batch=batch.graph_batch.to(node_hidden.device),
        num_graphs=batch.num_graphs,
        node_ptr=batch.node_ptr.to(node_hidden.device),
        original_directed_edge_ptr=batch.original_directed_edge_ptr.to(node_hidden.device),
        hop_edge_index_by_level={level: value.to(node_hidden.device) for level, value in batch.hop_edge_index_by_level.items()},
        cycle_nodes_flat=batch.cycle_nodes_flat.to(node_hidden.device),
        cycle_node_ptr=batch.cycle_node_ptr.to(node_hidden.device),
        cycle_lengths=batch.cycle_lengths.to(node_hidden.device),
        cycle_incidence_index=batch.cycle_incidence_index.to(node_hidden.device),
        cycle_edge_undirected_ids=batch.cycle_edge_undirected_ids.to(node_hidden.device),
        undirected_edge_pairs=batch.undirected_edge_pairs.to(node_hidden.device),
        undirected_edge_original_directed_ptr=batch.undirected_edge_original_directed_ptr.to(node_hidden.device),
        undirected_edge_original_directed_indices=batch.undirected_edge_original_directed_indices.to(node_hidden.device),
        graph_cycle_ptr=batch.graph_cycle_ptr.to(node_hidden.device),
        graph_undirected_edge_ptr=batch.graph_undirected_edge_ptr.to(node_hidden.device),
        source_graph_digests=batch.source_graph_digests,
        semantic_spec_sha256_by_graph=batch.semantic_spec_sha256_by_graph,
        preprocessing_id_by_graph=batch.preprocessing_id_by_graph,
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
        }

    def forward(self, batch: ZINCRegressionBatchV1, *, return_diagnostics: bool = True) -> ZINCRegressionOutputV1:
        node_hidden = self.node_encoder(batch.node_categorical.to(next(self.parameters()).device))
        edge_hidden = self.edge_encoder(batch.edge_categorical.to(next(self.parameters()).device))
        csgnn_batch = _replace_batch_hidden(batch.csgnn_batch, node_hidden, edge_hidden)
        core_out = self.core(csgnn_batch, return_diagnostics=return_diagnostics)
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
