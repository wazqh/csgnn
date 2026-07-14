from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from .structural_compiler_v4 import (
    ArtifactValidationError,
    CacheIdentityMismatch,
    StructuralArtifactV4,
    make_semantic_spec_v4,
    normalize_topology_v4,
    payload_semantic_sha256,
    validate_artifact_dict_v4,
)


class NeuralBatchValidationError(ValueError):
    pass


@dataclass(frozen=True)
class CSGNNGraphInputV4:
    node_hidden: torch.Tensor
    original_edge_index: torch.Tensor
    original_edge_hidden: torch.Tensor
    structural_artifact: Mapping[str, Any] | StructuralArtifactV4 | None
    edge_hidden_provenance_policy: str = "preencoded_runtime_edge_hidden_external_to_v4"


@dataclass(frozen=True)
class CSGNNBatchV4:
    node_hidden: torch.Tensor
    original_edge_index: torch.Tensor
    original_edge_hidden: torch.Tensor
    graph_batch: torch.Tensor
    num_graphs: int
    node_ptr: torch.Tensor
    original_directed_edge_ptr: torch.Tensor
    hop_edge_index_by_level: dict[int, torch.Tensor]
    cycle_nodes_flat: torch.Tensor
    cycle_node_ptr: torch.Tensor
    cycle_lengths: torch.Tensor
    cycle_incidence_index: torch.Tensor
    cycle_edge_undirected_ids: torch.Tensor
    undirected_edge_pairs: torch.Tensor
    undirected_edge_original_directed_ptr: torch.Tensor
    undirected_edge_original_directed_indices: torch.Tensor
    undirected_original_segment_ids: torch.Tensor
    undirected_mapping_multiplicity: torch.Tensor
    cycle_node_segment_ids: torch.Tensor
    cycle_edge_segment_ids: torch.Tensor
    cycle_incidence_node_ids: torch.Tensor
    cycle_incidence_cycle_ids: torch.Tensor
    cycle_support_mask: torch.Tensor
    graph_cycle_ptr: torch.Tensor
    graph_undirected_edge_ptr: torch.Tensor
    source_graph_digests: tuple[str, ...]
    semantic_spec_sha256_by_graph: tuple[str, ...]
    preprocessing_id_by_graph: tuple[str, ...]


def _artifact_dict(artifact: Mapping[str, Any] | StructuralArtifactV4 | None) -> dict[str, Any]:
    if artifact is None:
        raise NeuralBatchValidationError("structural artifact is required")
    if isinstance(artifact, StructuralArtifactV4):
        return artifact.to_dict()
    return dict(artifact)


def _as_long_tensor(value: Any) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.long)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NeuralBatchValidationError(message)


def _validate_edge_index(edge_index: torch.Tensor, num_nodes: int, name: str) -> None:
    _require(isinstance(edge_index, torch.Tensor), f"{name} must be a tensor")
    _require(edge_index.dtype == torch.long, f"{name} must be int64")
    _require(edge_index.dim() == 2 and edge_index.size(0) == 2, f"{name} must have shape [2,E]")
    if edge_index.numel():
        _require(int(edge_index.min().item()) >= 0, f"{name} contains negative node id")
        _require(int(edge_index.max().item()) < int(num_nodes), f"{name} references node outside graph")


def _validate_coo2(index: torch.Tensor, name: str) -> None:
    _require(isinstance(index, torch.Tensor), f"{name} must be a tensor")
    _require(index.dtype == torch.long, f"{name} must be int64")
    _require(index.dim() == 2 and index.size(0) == 2, f"{name} must have shape [2,E]")
    if index.numel():
        _require(int(index.min().item()) >= 0, f"{name} contains negative id")


def _validate_ptr(ptr: Sequence[int], total: int, name: str) -> None:
    _require(len(ptr) >= 1, f"{name} must be nonempty")
    _require(int(ptr[0]) == 0, f"{name} must start at zero")
    _require(int(ptr[-1]) == int(total), f"{name} must end at total={total}")
    for left, right in zip(ptr, ptr[1:]):
        _require(int(left) <= int(right), f"{name} must be monotonic")


def validate_graph_input_v4(
    graph: CSGNNGraphInputV4,
    *,
    hidden_dim: int,
    K: int,
    R: int,
    require_structural: bool = True,
) -> CSGNNGraphInputV4:
    node_hidden = graph.node_hidden
    edge_index = graph.original_edge_index
    edge_hidden = graph.original_edge_hidden
    _require(isinstance(node_hidden, torch.Tensor), "node_hidden must be a tensor")
    _require(node_hidden.dtype.is_floating_point, "node_hidden must be floating")
    _require(node_hidden.dim() == 2 and node_hidden.size(1) == int(hidden_dim), "node_hidden has wrong feature dimension")
    _require(isinstance(edge_hidden, torch.Tensor), "original_edge_hidden must be a tensor")
    _require(edge_hidden.dtype.is_floating_point, "original_edge_hidden must be floating")
    _require(edge_hidden.dim() == 2 and edge_hidden.size(1) == int(hidden_dim), "original_edge_hidden has wrong feature dimension")
    _validate_edge_index(edge_index, int(node_hidden.size(0)), "original_edge_index")
    _require(edge_hidden.size(0) == edge_index.size(1), "original directed-edge count mismatch")
    _require(bool(graph.edge_hidden_provenance_policy), "original edge-hidden provenance policy must be explicit")
    if not require_structural:
        return graph

    expected_spec = make_semantic_spec_v4(K, R)
    try:
        artifact = validate_artifact_dict_v4(_artifact_dict(graph.structural_artifact), expected_spec=expected_spec)
    except (ArtifactValidationError, CacheIdentityMismatch, KeyError, TypeError) as exc:
        raise NeuralBatchValidationError(str(exc)) from exc
    schema = artifact["schema"]
    _require(schema.get("artifact_schema_version") == 4, "V3 artifact cannot satisfy V4 request")
    source = artifact["source_graph"]
    payload = artifact["payload"]
    semantic = artifact["semantic_spec"]
    integrity = artifact["integrity"]
    topology = normalize_topology_v4(edge_index.detach().cpu(), num_nodes=int(node_hidden.size(0)))
    _require(source.get("num_nodes") == int(node_hidden.size(0)), "node count mismatch")
    _require(source.get("original_directed_edge_count") == int(edge_index.size(1)), "directed-edge count mismatch")
    _require(source.get("original_edge_index_sha256") == topology.original_edge_index_sha256, "modified edge_index digest mismatch")
    _require(source.get("simple_undirected_topology_sha256") == topology.simple_undirected_topology_sha256, "topology digest mismatch")
    _require(semantic.get("semantic_spec_sha256") == expected_spec.semantic_spec_sha256(), "semantic spec hash mismatch")
    _require(semantic.get("preprocessing_id") == expected_spec.preprocessing_id(), "preprocessing ID mismatch")
    _require(integrity.get("artifact_complete") is True, "artifact incomplete")
    _require(integrity.get("payload_semantic_sha256") == payload_semantic_sha256(payload), "payload semantic hash invalid")
    hops = payload.get("hop_edge_index_by_level")
    _require(isinstance(hops, Mapping), "missing hop_edge_index_by_level")
    _require("1" not in hops and 1 not in hops, "stored hop 1 is not allowed in V4 payload")
    for level in range(2, int(K) + 1):
        _require(str(level) in hops, f"missing hop level {level}")
        hop_edges = _as_long_tensor(hops[str(level)])
        _validate_edge_index(hop_edges, int(node_hidden.size(0)), f"hop level {level}")
    for key in (
        "cycle_nodes_flat",
        "cycle_node_ptr",
        "cycle_lengths",
        "cycle_incidence_index",
        "cycle_edge_undirected_ids",
        "undirected_edge_pairs",
        "undirected_edge_original_directed_ptr",
        "undirected_edge_original_directed_indices",
    ):
        _require(key in payload, f"missing {key}")
    cycle_nodes_flat = _as_long_tensor(payload["cycle_nodes_flat"])
    cycle_node_ptr = [int(v) for v in payload["cycle_node_ptr"]]
    cycle_lengths = [int(v) for v in payload["cycle_lengths"]]
    cycle_edge_ids = _as_long_tensor(payload["cycle_edge_undirected_ids"])
    incidence = _as_long_tensor(payload["cycle_incidence_index"])
    undirected_pairs = _as_long_tensor(payload["undirected_edge_pairs"])
    undirected_ptr = [int(v) for v in payload["undirected_edge_original_directed_ptr"]]
    directed_indices = _as_long_tensor(payload["undirected_edge_original_directed_indices"])
    num_cycles = len(cycle_lengths)
    num_undirected = int(undirected_pairs.size(1)) if undirected_pairs.dim() == 2 else 0
    _validate_ptr(cycle_node_ptr, int(cycle_nodes_flat.numel()), "cycle_node_ptr")
    _require(len(cycle_node_ptr) == num_cycles + 1, "cycle_node_ptr/cycle_lengths mismatch")
    _require(int(cycle_edge_ids.numel()) == int(cycle_nodes_flat.numel()), "cycle edge mapping length mismatch")
    if cycle_nodes_flat.numel():
        _require(int(cycle_nodes_flat.min().item()) >= 0, "invalid cycle node id")
        _require(int(cycle_nodes_flat.max().item()) < int(node_hidden.size(0)), "cycle node id outside graph")
    _validate_coo2(incidence, "cycle_incidence_index")
    if incidence.numel():
        _require(int(incidence[0].max().item()) < int(node_hidden.size(0)), "cycle incidence node outside graph")
        _require(int(incidence[1].max().item()) < num_cycles, "invalid cycle ID")
    for length in cycle_lengths:
        _require(3 <= length <= int(R), "cycle length outside model range")
    if cycle_edge_ids.numel():
        _require(num_undirected > 0, "cycle edge reference without undirected edges")
        _require(int(cycle_edge_ids.min().item()) >= 0, "invalid undirected edge ID")
        _require(int(cycle_edge_ids.max().item()) < num_undirected, "invalid undirected edge ID")
    _validate_ptr(undirected_ptr, int(directed_indices.numel()), "undirected_edge_original_directed_ptr")
    _require(len(undirected_ptr) == num_undirected + 1, "undirected mapping pointer mismatch")
    for left, right in zip(undirected_ptr, undirected_ptr[1:]):
        _require(right > left, "missing undirected-to-directed edge mapping")
    if directed_indices.numel():
        _require(int(directed_indices.min().item()) >= 0, "directed edge mapping negative")
        _require(int(directed_indices.max().item()) < int(edge_index.size(1)), "directed edge mapping out of range")
    return graph


def collate_csgnn_graph_inputs_v4(
    graphs: Sequence[CSGNNGraphInputV4],
    *,
    hidden_dim: int,
    K: int,
    R: int,
    require_structural: bool = True,
) -> CSGNNBatchV4:
    _require(len(graphs) > 0, "cannot collate an empty CSGNN batch")
    validated = [
        validate_graph_input_v4(graph, hidden_dim=hidden_dim, K=K, R=R, require_structural=require_structural)
        for graph in graphs
    ]
    device = validated[0].node_hidden.device
    _require(device.type == "cpu", "runtime segment indexes must be constructed during CPU collation")
    dtype = validated[0].node_hidden.dtype
    for graph in validated:
        _require(graph.node_hidden.device == device, "all graph tensors must share device")
        _require(graph.original_edge_hidden.device == device, "edge_hidden device mismatch")
        _require(graph.node_hidden.dtype == dtype, "node_hidden dtype mismatch")
        _require(graph.original_edge_hidden.dtype == dtype, "edge_hidden dtype mismatch")
    node_chunks: list[torch.Tensor] = []
    edge_index_chunks: list[torch.Tensor] = []
    edge_hidden_chunks: list[torch.Tensor] = []
    batch_chunks: list[torch.Tensor] = []
    node_ptr = [0]
    directed_ptr = [0]
    graph_cycle_ptr = [0]
    graph_undirected_ptr = [0]
    hop_chunks: dict[int, list[torch.Tensor]] = {level: [] for level in range(2, int(K) + 1)}
    cycle_nodes_chunks: list[torch.Tensor] = []
    cycle_node_ptr = [0]
    cycle_lengths_chunks: list[torch.Tensor] = []
    incidence_chunks: list[torch.Tensor] = []
    cycle_edge_chunks: list[torch.Tensor] = []
    undirected_pair_chunks: list[torch.Tensor] = []
    undirected_mapping_ptr = [0]
    directed_index_chunks: list[torch.Tensor] = []
    source_digests: list[str] = []
    semantic_digests: list[str] = []
    preprocessing_ids: list[str] = []
    node_offset = 0
    edge_offset = 0
    cycle_offset = 0
    undirected_offset = 0
    for graph_id, graph in enumerate(validated):
        n = int(graph.node_hidden.size(0))
        e = int(graph.original_edge_index.size(1))
        artifact = _artifact_dict(graph.structural_artifact) if require_structural else None
        payload = artifact["payload"] if artifact is not None else {
            "hop_edge_index_by_level": {str(level): [[], []] for level in range(2, int(K) + 1)},
            "cycle_nodes_flat": [],
            "cycle_node_ptr": [0],
            "cycle_lengths": [],
            "cycle_incidence_index": [[], []],
            "cycle_edge_undirected_ids": [],
            "undirected_edge_pairs": [[], []],
            "undirected_edge_original_directed_ptr": [0],
            "undirected_edge_original_directed_indices": [],
        }
        node_chunks.append(graph.node_hidden)
        edge_index_chunks.append(graph.original_edge_index.to(device) + node_offset)
        edge_hidden_chunks.append(graph.original_edge_hidden)
        batch_chunks.append(torch.full((n,), graph_id, dtype=torch.long, device=device))
        for level in range(2, int(K) + 1):
            hop_edges = _as_long_tensor(payload["hop_edge_index_by_level"].get(str(level), [[], []])).to(device)
            hop_chunks[level].append(hop_edges + node_offset if hop_edges.numel() else hop_edges.reshape(2, 0))
        local_cycle_nodes = _as_long_tensor(payload["cycle_nodes_flat"]).to(device)
        local_cycle_ptr = [int(v) for v in payload["cycle_node_ptr"]]
        local_lengths = _as_long_tensor(payload["cycle_lengths"]).to(device)
        local_incidence = _as_long_tensor(payload["cycle_incidence_index"]).to(device)
        local_cycle_edges = _as_long_tensor(payload["cycle_edge_undirected_ids"]).to(device)
        local_pairs = _as_long_tensor(payload["undirected_edge_pairs"]).to(device)
        local_mapping_ptr = [int(v) for v in payload["undirected_edge_original_directed_ptr"]]
        local_directed_indices = _as_long_tensor(payload["undirected_edge_original_directed_indices"]).to(device)
        num_cycles = int(local_lengths.numel())
        num_undirected = int(local_pairs.size(1)) if local_pairs.dim() == 2 else 0
        cycle_nodes_chunks.append(local_cycle_nodes + node_offset if local_cycle_nodes.numel() else local_cycle_nodes)
        base_ptr = cycle_node_ptr[-1]
        for right in local_cycle_ptr[1:]:
            cycle_node_ptr.append(base_ptr + int(right))
        cycle_lengths_chunks.append(local_lengths)
        if local_incidence.numel():
            incidence_chunks.append(torch.stack((local_incidence[0] + node_offset, local_incidence[1] + cycle_offset), dim=0))
        else:
            incidence_chunks.append(local_incidence.reshape(2, 0))
        cycle_edge_chunks.append(local_cycle_edges + undirected_offset if local_cycle_edges.numel() else local_cycle_edges)
        undirected_pair_chunks.append(local_pairs + node_offset if local_pairs.numel() else local_pairs.reshape(2, 0))
        base_map = undirected_mapping_ptr[-1]
        for left, right in zip(local_mapping_ptr, local_mapping_ptr[1:]):
            undirected_mapping_ptr.append(base_map + int(right))
        directed_index_chunks.append(local_directed_indices + edge_offset if local_directed_indices.numel() else local_directed_indices)
        node_offset += n
        edge_offset += e
        cycle_offset += num_cycles
        undirected_offset += num_undirected
        node_ptr.append(node_offset)
        directed_ptr.append(edge_offset)
        graph_cycle_ptr.append(cycle_offset)
        graph_undirected_ptr.append(undirected_offset)
        if artifact is not None:
            source_digests.append(str(artifact["source_graph"]["original_edge_index_sha256"]))
            semantic_digests.append(str(artifact["semantic_spec"]["semantic_spec_sha256"]))
            preprocessing_ids.append(str(artifact["semantic_spec"]["preprocessing_id"]))
        else:
            source_digests.append("")
            semantic_digests.append("")
            preprocessing_ids.append("")
    batch = CSGNNBatchV4(
        node_hidden=torch.cat(node_chunks, dim=0),
        original_edge_index=torch.cat(edge_index_chunks, dim=1) if edge_index_chunks else torch.empty((2, 0), dtype=torch.long, device=device),
        original_edge_hidden=torch.cat(edge_hidden_chunks, dim=0),
        graph_batch=torch.cat(batch_chunks, dim=0),
        num_graphs=len(validated),
        node_ptr=torch.tensor(node_ptr, dtype=torch.long, device=device),
        original_directed_edge_ptr=torch.tensor(directed_ptr, dtype=torch.long, device=device),
        hop_edge_index_by_level={
            level: torch.cat(chunks, dim=1) if chunks else torch.empty((2, 0), dtype=torch.long, device=device)
            for level, chunks in hop_chunks.items()
        },
        cycle_nodes_flat=torch.cat(cycle_nodes_chunks, dim=0) if cycle_nodes_chunks else torch.empty((0,), dtype=torch.long, device=device),
        cycle_node_ptr=torch.tensor(cycle_node_ptr, dtype=torch.long, device=device),
        cycle_lengths=torch.cat(cycle_lengths_chunks, dim=0) if cycle_lengths_chunks else torch.empty((0,), dtype=torch.long, device=device),
        cycle_incidence_index=torch.cat(incidence_chunks, dim=1) if incidence_chunks else torch.empty((2, 0), dtype=torch.long, device=device),
        cycle_edge_undirected_ids=torch.cat(cycle_edge_chunks, dim=0) if cycle_edge_chunks else torch.empty((0,), dtype=torch.long, device=device),
        undirected_edge_pairs=torch.cat(undirected_pair_chunks, dim=1) if undirected_pair_chunks else torch.empty((2, 0), dtype=torch.long, device=device),
        undirected_edge_original_directed_ptr=torch.tensor(undirected_mapping_ptr, dtype=torch.long, device=device),
        undirected_edge_original_directed_indices=torch.cat(directed_index_chunks, dim=0) if directed_index_chunks else torch.empty((0,), dtype=torch.long, device=device),
        undirected_original_segment_ids=torch.repeat_interleave(
            torch.arange(undirected_offset, dtype=torch.long, device=device),
            torch.diff(torch.tensor(undirected_mapping_ptr, dtype=torch.long, device=device)),
        ),
        undirected_mapping_multiplicity=torch.diff(torch.tensor(undirected_mapping_ptr, dtype=torch.long, device=device)),
        cycle_node_segment_ids=torch.repeat_interleave(
            torch.arange(cycle_offset, dtype=torch.long, device=device),
            torch.diff(torch.tensor(cycle_node_ptr, dtype=torch.long, device=device)),
        ),
        cycle_edge_segment_ids=torch.repeat_interleave(
            torch.arange(cycle_offset, dtype=torch.long, device=device),
            torch.diff(torch.tensor(cycle_node_ptr, dtype=torch.long, device=device)),
        ),
        cycle_incidence_node_ids=(torch.cat(incidence_chunks, dim=1)[0] if incidence_chunks else torch.empty((0,), dtype=torch.long, device=device)),
        cycle_incidence_cycle_ids=(torch.cat(incidence_chunks, dim=1)[1] if incidence_chunks else torch.empty((0,), dtype=torch.long, device=device)),
        cycle_support_mask=torch.zeros((node_offset, 1), dtype=torch.bool, device=device),
        graph_cycle_ptr=torch.tensor(graph_cycle_ptr, dtype=torch.long, device=device),
        graph_undirected_edge_ptr=torch.tensor(graph_undirected_ptr, dtype=torch.long, device=device),
        source_graph_digests=tuple(source_digests),
        semantic_spec_sha256_by_graph=tuple(semantic_digests),
        preprocessing_id_by_graph=tuple(preprocessing_ids),
    )
    if batch.cycle_incidence_node_ids.numel():
        batch.cycle_support_mask[batch.cycle_incidence_node_ids] = True
    validate_csgnn_batch_v4(batch, hidden_dim=hidden_dim, K=K, R=R)
    return batch


def validate_csgnn_batch_v4(batch: CSGNNBatchV4, *, hidden_dim: int, K: int, R: int) -> CSGNNBatchV4:
    _require(batch.node_hidden.device.type == "cpu", "full runtime batch validation is CPU-only")
    _require(batch.node_hidden.dim() == 2 and batch.node_hidden.size(1) == int(hidden_dim), "batch node_hidden dimension mismatch")
    _validate_edge_index(batch.original_edge_index, int(batch.node_hidden.size(0)), "batch original_edge_index")
    _require(batch.original_edge_hidden.dim() == 2 and batch.original_edge_hidden.size(1) == int(hidden_dim), "batch edge_hidden dimension mismatch")
    _require(batch.original_edge_hidden.size(0) == batch.original_edge_index.size(1), "batch edge count mismatch")
    _require(batch.graph_batch.shape == (batch.node_hidden.size(0),), "graph_batch shape mismatch")
    _validate_ptr([int(v) for v in batch.node_ptr.tolist()], int(batch.node_hidden.size(0)), "node_ptr")
    _validate_ptr([int(v) for v in batch.original_directed_edge_ptr.tolist()], int(batch.original_edge_index.size(1)), "original_directed_edge_ptr")
    _validate_ptr([int(v) for v in batch.graph_cycle_ptr.tolist()], int(batch.cycle_lengths.numel()), "graph_cycle_ptr")
    _validate_ptr([int(v) for v in batch.graph_undirected_edge_ptr.tolist()], int(batch.undirected_edge_pairs.size(1)), "graph_undirected_edge_ptr")
    _validate_ptr([int(v) for v in batch.cycle_node_ptr.tolist()], int(batch.cycle_nodes_flat.numel()), "cycle_node_ptr")
    _validate_ptr([int(v) for v in batch.undirected_edge_original_directed_ptr.tolist()], int(batch.undirected_edge_original_directed_indices.numel()), "undirected edge directed ptr")
    for level in range(2, int(K) + 1):
        _require(level in batch.hop_edge_index_by_level, f"missing batch hop level {level}")
        _validate_edge_index(batch.hop_edge_index_by_level[level], int(batch.node_hidden.size(0)), f"batch hop {level}")
        _require(_references_stay_inside_graphs(batch.hop_edge_index_by_level[level], batch.node_ptr), f"hop {level} crosses graph boundary")
    _require(1 not in batch.hop_edge_index_by_level, "hop 1 branch is forbidden")
    if batch.cycle_incidence_index.numel():
        _require(int(batch.cycle_incidence_index[0].max().item()) < int(batch.node_hidden.size(0)), "cycle incidence node out of range")
        _require(int(batch.cycle_incidence_index[1].max().item()) < int(batch.cycle_lengths.numel()), "cycle incidence cycle out of range")
        _require(_incidence_stays_inside_graphs(batch), "cycle incidence crosses graph boundary")
    if batch.cycle_edge_undirected_ids.numel():
        _require(int(batch.cycle_edge_undirected_ids.max().item()) < int(batch.undirected_edge_pairs.size(1)), "cycle edge id out of range")
    if batch.undirected_edge_original_directed_indices.numel():
        _require(int(batch.undirected_edge_original_directed_indices.max().item()) < int(batch.original_edge_index.size(1)), "directed index out of range")
    num_undirected = int(batch.undirected_edge_pairs.size(1))
    num_cycles = int(batch.cycle_lengths.numel())
    _require(batch.undirected_original_segment_ids.shape == batch.undirected_edge_original_directed_indices.shape, "undirected segment shape mismatch")
    _require(batch.undirected_mapping_multiplicity.shape == (num_undirected,), "undirected multiplicity shape mismatch")
    _require(bool(torch.all(batch.undirected_mapping_multiplicity > 0)), "empty undirected mapping")
    expected_multiplicity = torch.diff(batch.undirected_edge_original_directed_ptr)
    _require(torch.equal(batch.undirected_mapping_multiplicity, expected_multiplicity), "undirected multiplicity mismatch")
    expected_segments = torch.repeat_interleave(torch.arange(num_undirected), expected_multiplicity)
    _require(torch.equal(batch.undirected_original_segment_ids, expected_segments), "undirected segment IDs mismatch")
    _require(batch.cycle_node_segment_ids.shape == batch.cycle_nodes_flat.shape, "cycle node segment shape mismatch")
    _require(batch.cycle_edge_segment_ids.shape == batch.cycle_edge_undirected_ids.shape, "cycle edge segment shape mismatch")
    expected_cycle_segments = torch.repeat_interleave(torch.arange(num_cycles), torch.diff(batch.cycle_node_ptr))
    _require(torch.equal(batch.cycle_node_segment_ids, expected_cycle_segments), "cycle node segment IDs mismatch")
    _require(torch.equal(batch.cycle_edge_segment_ids, expected_cycle_segments), "cycle edge segment IDs mismatch")
    _require(torch.equal(batch.cycle_incidence_node_ids, batch.cycle_incidence_index[0]), "cycle incidence node IDs mismatch")
    _require(torch.equal(batch.cycle_incidence_cycle_ids, batch.cycle_incidence_index[1]), "cycle incidence cycle IDs mismatch")
    _require(batch.cycle_support_mask.dtype == torch.bool and batch.cycle_support_mask.shape == (batch.node_hidden.size(0), 1), "cycle support mask mismatch")
    expected_support = torch.zeros_like(batch.cycle_support_mask)
    if batch.cycle_incidence_node_ids.numel():
        expected_support[batch.cycle_incidence_node_ids] = True
    _require(torch.equal(batch.cycle_support_mask, expected_support), "cycle support mask values mismatch")
    if batch.cycle_lengths.numel():
        _require(int(batch.cycle_lengths.min().item()) >= 3 and int(batch.cycle_lengths.max().item()) <= int(R), "cycle length outside model range")
    return batch


def csgnn_batch_device_v4(batch: CSGNNBatchV4) -> torch.device:
    devices: set[torch.device] = set()
    for field in batch.__dataclass_fields__:
        value = getattr(batch, field)
        if isinstance(value, torch.Tensor):
            devices.add(value.device)
        elif isinstance(value, dict):
            devices.update(item.device for item in value.values() if isinstance(item, torch.Tensor))
    if len(devices) != 1:
        raise NeuralBatchValidationError("mixed-device runtime batch")
    return next(iter(devices))


def _graph_id_for_index(ptr: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.bucketize(values, ptr[1:-1], right=True)


def _references_stay_inside_graphs(edge_index: torch.Tensor, node_ptr: torch.Tensor) -> bool:
    if edge_index.numel() == 0:
        return True
    src_graph = _graph_id_for_index(node_ptr, edge_index[0])
    dst_graph = _graph_id_for_index(node_ptr, edge_index[1])
    return bool(torch.equal(src_graph, dst_graph))


def _incidence_stays_inside_graphs(batch: CSGNNBatchV4) -> bool:
    node_graph = _graph_id_for_index(batch.node_ptr, batch.cycle_incidence_index[0])
    cycle_graph = _graph_id_for_index(batch.graph_cycle_ptr, batch.cycle_incidence_index[1])
    return bool(torch.equal(node_graph, cycle_graph))


def move_csgnn_batch_v4(batch: CSGNNBatchV4, device: torch.device | str) -> CSGNNBatchV4:
    kwargs = {}
    for field in batch.__dataclass_fields__:
        value = getattr(batch, field)
        if isinstance(value, torch.Tensor):
            kwargs[field] = value.to(device)
        elif isinstance(value, dict):
            kwargs[field] = {key: item.to(device) if isinstance(item, torch.Tensor) else item for key, item in value.items()}
        else:
            kwargs[field] = value
    moved = CSGNNBatchV4(**kwargs)
    csgnn_batch_device_v4(moved)
    return moved
