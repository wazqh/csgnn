from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import networkx as nx
import torch

from .cem_artifacts import CEMArtifacts
from .cem_variants import CYCLE_ENUM_BACKEND, PATH_ENUM_BACKEND_CP, PATHMASK_BACKEND_BFS
from .preprocessing import (
    DEFAULT_PATH_ENUM_BACKEND,
    chordless_path_edges_by_hop_with_stats,
    cycle_pair_support,
    original_edge_index,
)

CEM_CACHE_SCHEMA_VERSION_V2 = 2
PREPROCESSING_VERSION_V2 = "molhiv_cem_v2"
CEM_CACHE_SCHEMA_VERSION = CEM_CACHE_SCHEMA_VERSION_V2
PREPROCESSING_VERSION = PREPROCESSING_VERSION_V2

CEM_CACHE_SCHEMA_VERSION_V3 = 3
PREPROCESSING_VERSION_V3 = "molhiv_cem_v3_semantic_cache"
V3_ARTIFACT_FORMAT_VERSION = "molhiv_structural_artifact_v3"


@dataclass(frozen=True)
class MolHIVStructuralPreprocessingSpec:
    cache_schema_version: int
    preprocessing_version: str
    preprocessing_id: str
    dataset: str
    dataset_release: str
    dataset_num_graphs: int
    source_graph_digest_version: str
    path_enabled: bool
    path_support_semantics: str
    path_backend: str
    path_hop_start: int | None
    path_hop_end: int | None
    path_directedness: str
    path_duplicate_policy: str
    cc_enabled: bool
    cycle_backend: str
    cc_encoding: str
    cc_length_bins: tuple[int, ...]
    cc_channels: tuple[str, ...]
    cc_value_transform: str
    artifact_format_version: str

    def canonical_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["cc_length_bins"] = list(self.cc_length_bins)
        payload["cc_channels"] = list(self.cc_channels)
        return payload

    @property
    def path_semantics(self) -> str:
        if not self.path_enabled:
            return "none"
        if not self.path_support_semantics or self.path_support_semantics == "none":
            raise ValueError("enabled MolHIV path preprocessing spec lacks path_support_semantics")
        return self.path_support_semantics

    def canonical_json(self) -> str:
        return json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def _as_integer_graph(graph: nx.Graph) -> nx.Graph:
    if set(graph.nodes()) == set(range(graph.number_of_nodes())):
        return graph.copy()
    return nx.convert_node_labels_to_integers(graph, ordering="sorted")


def _tensor_from_pairs(pairs: Iterable[tuple[int, int]]) -> torch.Tensor:
    ordered = sorted(set((int(u), int(v)) for u, v in pairs if int(u) != int(v)))
    if not ordered:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(ordered, dtype=torch.long).t().contiguous()


def graph_hash_from_edge_index(edge_index: torch.Tensor, num_nodes: int) -> str:
    edges = sorted((int(src), int(dst)) for src, dst in edge_index.t().tolist())
    payload = {"num_nodes": int(num_nodes), "edges": edges}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def bfs_hop_edge_index(graph: nx.Graph, path_radius_K: int) -> dict[int, torch.Tensor]:
    graph = _as_integer_graph(graph)
    supports: dict[int, set[tuple[int, int]]] = {hop: set() for hop in range(1, path_radius_K + 1)}
    for source, lengths in nx.all_pairs_shortest_path_length(graph, cutoff=path_radius_K):
        for target, distance in lengths.items():
            if source != target and 1 <= int(distance) <= path_radius_K:
                supports[int(distance)].add((int(target), int(source)))
    return {hop: _tensor_from_pairs(pairs) for hop, pairs in supports.items()}


def flat_edge_index(edge_index_by_hop: dict[int, torch.Tensor]) -> torch.Tensor:
    pieces = [edges for _, edges in sorted(edge_index_by_hop.items()) if edges.numel() > 0]
    if not pieces:
        return torch.empty((2, 0), dtype=torch.long)
    return _tensor_from_pairs(tuple(edge) for edges in pieces for edge in edges.t().tolist())


def _bounded_chordless_cycles(graph: nx.Graph, cycle_length_bound: int) -> tuple[list[list[int]], float]:
    start = time.perf_counter()
    cycles = [list(cycle) for cycle in nx.chordless_cycles(graph, length_bound=cycle_length_bound)]
    return cycles, time.perf_counter() - start


def _bounded_simple_cycles_count(graph: nx.Graph, cycle_length_bound: int) -> int:
    try:
        return sum(1 for _ in nx.simple_cycles(graph, length_bound=cycle_length_bound))
    except nx.NetworkXNotImplemented:
        directed = nx.DiGraph()
        directed.add_nodes_from(graph.nodes())
        for u, v in graph.edges():
            directed.add_edge(u, v)
            directed.add_edge(v, u)
        return sum(1 for _ in nx.simple_cycles(directed, length_bound=cycle_length_bound))


def _cycle_features(num_nodes: int, cycles: list[list[int]], cycle_length_bound: int) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = list(range(3, cycle_length_bound + 1))
    length_to_col = {length: idx for idx, length in enumerate(lengths)}
    binary = torch.zeros((num_nodes, len(lengths)), dtype=torch.float)
    count = torch.zeros((num_nodes, len(lengths)), dtype=torch.float)
    for cycle in cycles:
        col = length_to_col.get(len(cycle))
        if col is None:
            continue
        for node in cycle:
            binary[int(node), col] = 1.0
            count[int(node), col] += 1.0
    return binary, torch.log1p(count)


def make_cem_cache_key(
    *,
    dataset: str,
    graph_hash: str,
    path_radius_K: int,
    cycle_radius_R: int,
    pathmask_backend: str,
    path_enum_backend: str,
    cycle_enum_backend: str,
    ccfeat_variant: str,
    cycle_length_bound: int,
    path_length_bound: int,
    cycle_budget: int | None = None,
    random_seed: int | None = None,
) -> str:
    payload = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "dataset": dataset,
        "graph_hash": graph_hash,
        "path_radius_K": int(path_radius_K),
        "cycle_radius_R": int(cycle_radius_R),
        "pathmask_backend": pathmask_backend,
        "path_enum_backend": path_enum_backend,
        "cycle_enum_backend": cycle_enum_backend,
        "ccfeat_variant": ccfeat_variant,
        "cycle_length_bound": int(cycle_length_bound),
        "path_length_bound": int(path_length_bound),
        "cycle_budget": cycle_budget,
        "random_seed": random_seed,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def compile_cem_artifacts(
    graph: nx.Graph,
    *,
    dataset: str,
    graph_id: str,
    path_radius_K: int,
    cycle_radius_R: int,
    x_original: torch.Tensor | None = None,
    edge_attr_original: torch.Tensor | None = None,
    input_edge_index: torch.Tensor | None = None,
    split: str = "",
    pathmask_backend: str = PATHMASK_BACKEND_BFS,
    path_enum_backend: str = DEFAULT_PATH_ENUM_BACKEND,
    cycle_enum_backend: str = CYCLE_ENUM_BACKEND,
    ccfeat_variant: str = "binary_count",
    include_cp_all_witness: bool = False,
    include_chordless_cycles: bool = True,
    cycle_budget: int | None = None,
    random_seed: int | None = None,
) -> CEMArtifacts:
    if pathmask_backend != PATHMASK_BACKEND_BFS:
        raise NotImplementedError(
            f"compile_cem_artifacts currently builds the main {PATHMASK_BACKEND_BFS} artifacts. "
            f"Requested {pathmask_backend!r}; use variant-specific runners for CP ablations."
        )
    if cycle_enum_backend != CYCLE_ENUM_BACKEND:
        raise ValueError(f"Unsupported cycle_enum_backend: {cycle_enum_backend}")

    total_start = time.perf_counter()
    graph = _as_integer_graph(graph)
    edge_index_original = original_edge_index(graph)
    if input_edge_index is not None and not torch.equal(edge_index_original, input_edge_index.cpu()):
        raise AssertionError("edge_index_original does not match input_data.edge_index")

    graph_hash = graph_hash_from_edge_index(edge_index_original, graph.number_of_nodes())
    path_length_bound = int(path_radius_K)
    cycle_length_bound = max(3, int(cycle_radius_R))

    path_start = time.perf_counter()
    hop_edge_index = bfs_hop_edge_index(graph, path_radius_K)
    path_compile_time_sec = time.perf_counter() - path_start
    cp_min_edge_index = {hop: edges.clone() for hop, edges in hop_edge_index.items()}

    cp_all_witness_edge_index = None
    path_stats = {
        "num_chordless_path_instances": 0,
        "num_chordless_path_endpoint_hop_supports": 0,
    }
    if include_cp_all_witness:
        cp_all_witness_edge_index, path_stats = chordless_path_edges_by_hop_with_stats(
            graph,
            path_radius_K,
            path_enum_backend=path_enum_backend,
        )
    elif path_enum_backend != PATH_ENUM_BACKEND_CP:
        raise ValueError(f"Unsupported path_enum_backend for unified metadata: {path_enum_backend}")

    chordless_cycles, cycle_enum_time_sec = _bounded_chordless_cycles(graph, cycle_length_bound)
    if cycle_budget is not None and len(chordless_cycles) > cycle_budget:
        chordless_cycles = chordless_cycles[:cycle_budget]

    feature_start = time.perf_counter()
    ccfeat_binary, ccfeat_count = _cycle_features(graph.number_of_nodes(), chordless_cycles, cycle_length_bound)
    cc_membership = cycle_pair_support(chordless_cycles)
    feature_build_time_sec = time.perf_counter() - feature_start

    cache_key = make_cem_cache_key(
        dataset=dataset,
        graph_hash=graph_hash,
        path_radius_K=path_radius_K,
        cycle_radius_R=cycle_radius_R,
        pathmask_backend=pathmask_backend,
        path_enum_backend=path_enum_backend,
        cycle_enum_backend=cycle_enum_backend,
        ccfeat_variant=ccfeat_variant,
        cycle_length_bound=cycle_length_bound,
        path_length_bound=path_length_bound,
        cycle_budget=cycle_budget,
        random_seed=random_seed,
    )

    return CEMArtifacts(
        x_original=x_original.detach().cpu().clone() if x_original is not None else None,
        edge_index_original=edge_index_original,
        edge_attr_original=edge_attr_original.detach().cpu().clone() if edge_attr_original is not None else None,
        hop_edge_index=hop_edge_index,
        cp_min_edge_index=cp_min_edge_index,
        cp_all_witness_edge_index=cp_all_witness_edge_index,
        ccfeat_binary=ccfeat_binary,
        ccfeat_count=ccfeat_count,
        cc_membership=cc_membership,
        chordless_cycles=chordless_cycles if include_chordless_cycles else None,
        graph_id=str(graph_id),
        graph_hash=graph_hash,
        dataset=str(dataset),
        split=str(split),
        path_radius_K=int(path_radius_K),
        cycle_radius_R=int(cycle_radius_R),
        pathmask_backend=pathmask_backend,
        path_enum_backend=path_enum_backend,
        cycle_enum_backend=cycle_enum_backend,
        path_length_bound=path_length_bound,
        cycle_length_bound=cycle_length_bound,
        num_chordless_cycles=len(chordless_cycles),
        num_cycles_all=_bounded_simple_cycles_count(graph, cycle_length_bound),
        num_cp_support_edges=sum(int(edges.size(1)) for edges in hop_edge_index.values()),
        num_cc_support_edges=int(cc_membership.size(1)),
        num_chordless_path_instances=int(path_stats["num_chordless_path_instances"]),
        num_chordless_path_endpoint_hop_supports=int(path_stats["num_chordless_path_endpoint_hop_supports"]),
        path_compile_time_sec=path_compile_time_sec,
        cycle_enum_time_sec=cycle_enum_time_sec,
        feature_build_time_sec=feature_build_time_sec,
        preprocess_time_sec=time.perf_counter() - total_start,
        cache_hit=0,
        cache_miss=1,
        preprocessing_version=PREPROCESSING_VERSION,
        cache_key=cache_key,
    )


def load_or_compile_cem_artifacts(
    graph: nx.Graph,
    *,
    dataset: str,
    graph_id: str,
    path_radius_K: int,
    cycle_radius_R: int,
    cache_root: str | Path,
    **kwargs,
) -> CEMArtifacts:
    probe = _as_integer_graph(graph)
    edge_index = original_edge_index(probe)
    graph_hash = graph_hash_from_edge_index(edge_index, probe.number_of_nodes())
    pathmask_backend = kwargs.get("pathmask_backend", PATHMASK_BACKEND_BFS)
    path_enum_backend = kwargs.get("path_enum_backend", DEFAULT_PATH_ENUM_BACKEND)
    cycle_enum_backend = kwargs.get("cycle_enum_backend", CYCLE_ENUM_BACKEND)
    ccfeat_variant = kwargs.get("ccfeat_variant", "binary_count")
    cycle_length_bound = max(3, int(cycle_radius_R))
    path_length_bound = int(path_radius_K)
    cache_key = make_cem_cache_key(
        dataset=dataset,
        graph_hash=graph_hash,
        path_radius_K=path_radius_K,
        cycle_radius_R=cycle_radius_R,
        pathmask_backend=pathmask_backend,
        path_enum_backend=path_enum_backend,
        cycle_enum_backend=cycle_enum_backend,
        ccfeat_variant=ccfeat_variant,
        cycle_length_bound=cycle_length_bound,
        path_length_bound=path_length_bound,
        cycle_budget=kwargs.get("cycle_budget"),
        random_seed=kwargs.get("random_seed"),
    )
    cache_path = Path(cache_root) / "cem_v2" / str(dataset) / cache_key / f"{graph_id}.pt"
    if cache_path.exists():
        return CEMArtifacts.load(cache_path).mark_cache_hit(cache_path)

    artifacts = compile_cem_artifacts(
        graph,
        dataset=dataset,
        graph_id=graph_id,
        path_radius_K=path_radius_K,
        cycle_radius_R=cycle_radius_R,
        **kwargs,
    )
    artifacts.cache_path = str(cache_path)
    artifacts.save(cache_path)
    return artifacts
