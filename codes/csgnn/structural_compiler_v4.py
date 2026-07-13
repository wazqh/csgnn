from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence


COMPILER_ID = "csgnn_structural_compiler_v4"
COMPILER_VERSION = "csgnn_structural_compiler_v4_1"
ARTIFACT_SCHEMA_VERSION = 4
PATH_REPRESENTATION = "exact_hop_geodesic_strata"
PATH_SEMANTICS = "bfs_shortest_distance_equal_to_chordless_geodesic_distance"
CYCLE_REPRESENTATION = "chordless_cycle_witness_incidence"
CANONICALIZATION = "lexicographically_minimum_rotation_over_both_orientations"
PROHIBITED_PAYLOAD_KEYS = {
    "pruned_edge_index",
    "reduced_original_edge_index",
    "removed_chord_edges",
    "deleted_bond_indices",
    "cc_edge_index",
    "cycle_clique_edge_index",
    "all_pairs_within_cycle",
    "directed_cycle_comembership_edges",
}


class StructuralCompilerError(RuntimeError):
    pass


class InvalidGraphTopologyError(StructuralCompilerError):
    pass


class CycleEnumerationBudgetExceeded(StructuralCompilerError):
    def __init__(self, budget_name: str, observed: int | float, limit: int | float):
        super().__init__(f"{budget_name} exceeded: observed={observed} limit={limit}")
        self.budget_name = budget_name
        self.observed = observed
        self.limit = limit


class ArtifactValidationError(StructuralCompilerError):
    pass


class CacheIdentityMismatch(StructuralCompilerError):
    pass


@dataclass(frozen=True)
class CompilerBudgets:
    max_dfs_states: int = 100000
    max_cycles: int = 10000
    max_raw_cycle_node_incidences: int = 100000
    max_cycle_edge_occurrences: int = 100000
    max_compilation_seconds: float | None = None


@dataclass(frozen=True)
class StructuralCompilerV4Spec:
    artifact_schema_version: int
    compiler_id: str
    compiler_version: str
    topology_projection_policy: str
    self_loop_policy: str
    parallel_edge_policy: str
    path_representation: str
    path_hop_start: int
    path_hop_end: int
    path_pair_direction: str
    path_ordering: str
    cycle_representation: str
    cycle_length_min: int
    cycle_length_max: int
    cycle_canonicalization: str
    cycle_ordering: str
    cycle_incidence_convention: str
    cycle_edge_reference_policy: str
    original_edges_retained: bool
    labels_used: bool
    node_features_used_for_extraction: bool
    edge_features_used_for_extraction: bool

    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        return canonical_json(self.canonical_dict())

    def semantic_spec_sha256(self) -> str:
        return sha256_text(self.canonical_json())

    def preprocessing_id(self) -> str:
        return f"exact_hops_2_{self.path_hop_end}__cc_witness_len3_{self.cycle_length_max}__incidence_edges_v4"


@dataclass
class CompilerTelemetry:
    num_bfs_queue_pops: int = 0
    num_distance_pairs_examined: int = 0
    num_dfs_states: int = 0
    num_cycle_candidates_closed: int = 0
    num_cycle_candidates_rejected_by_chord: int = 0
    num_duplicate_canonical_cycles_seen: int = 0
    path_compilation_sec: float = 0.0
    cycle_compilation_sec: float = 0.0
    serialization_sec: float = 0.0
    validation_sec: float = 0.0
    total_compilation_sec: float = 0.0
    estimated_payload_bytes: int = 0
    serialized_artifact_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TopologyProjection:
    num_nodes: int
    original_edge_index: tuple[tuple[int, int], ...]
    undirected_edge_pairs: tuple[tuple[int, int], ...]
    undirected_edge_original_directed_indices: tuple[tuple[int, ...], ...]
    original_directed_edge_count: int
    simple_undirected_edge_count: int
    original_edge_index_sha256: str
    original_edge_attr_sha256_or_null: str | None
    simple_undirected_topology_sha256: str

    def edge_id(self, u: int, v: int) -> int:
        pair = (min(int(u), int(v)), max(int(u), int(v)))
        try:
            return self.undirected_edge_pairs.index(pair)
        except ValueError as exc:
            raise InvalidGraphTopologyError(f"edge {pair} is absent from structural topology") from exc

    def adjacency(self) -> dict[int, set[int]]:
        adj = {node: set() for node in range(self.num_nodes)}
        for u, v in self.undirected_edge_pairs:
            adj[u].add(v)
            adj[v].add(u)
        return adj


@dataclass
class StructuralArtifactV4:
    schema: dict[str, Any]
    source_graph: dict[str, Any]
    semantic_spec: dict[str, Any]
    payload: dict[str, Any]
    statistics: dict[str, Any]
    telemetry: dict[str, Any]
    integrity: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source_graph": self.source_graph,
            "semantic_spec": self.semantic_spec,
            "payload": self.payload,
            "statistics": self.statistics,
            "telemetry": self.telemetry,
            "integrity": self.integrity,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StructuralArtifactV4":
        return cls(
            schema=dict(payload["schema"]),
            source_graph=dict(payload["source_graph"]),
            semantic_spec=dict(payload["semantic_spec"]),
            payload=dict(payload["payload"]),
            statistics=dict(payload["statistics"]),
            telemetry=dict(payload["telemetry"]),
            integrity=dict(payload["integrity"]),
        )


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_payload(payload: Any) -> str:
    return sha256_text(canonical_json(payload))


def make_semantic_spec_v4(K: int, R: int, **ignored_model_or_alias_fields: Any) -> StructuralCompilerV4Spec:
    del ignored_model_or_alias_fields
    if int(K) < 2:
        raise ValueError("K must be at least 2 for V4 mainline exact-hop strata")
    if int(R) < 3:
        raise ValueError("R must be at least 3 for chordless-cycle witnesses")
    return StructuralCompilerV4Spec(
        artifact_schema_version=ARTIFACT_SCHEMA_VERSION,
        compiler_id=COMPILER_ID,
        compiler_version=COMPILER_VERSION,
        topology_projection_policy="simple_undirected_from_directed_or_bidirectional_edge_index",
        self_loop_policy="excluded_from_structural_witness_extraction_but_preserved_in_original_graph",
        parallel_edge_policy="coalesced_to_one_undirected_structural_pair_with_full_original_index_mapping",
        path_representation=PATH_REPRESENTATION,
        path_hop_start=2,
        path_hop_end=int(K),
        path_pair_direction="source_to_destination",
        path_ordering="destination_then_source",
        cycle_representation=CYCLE_REPRESENTATION,
        cycle_length_min=3,
        cycle_length_max=int(R),
        cycle_canonicalization=CANONICALIZATION,
        cycle_ordering="length_then_canonical_tuple",
        cycle_incidence_convention="row0_node_id_row1_local_cycle_id",
        cycle_edge_reference_policy="canonical_order_undirected_structural_edge_ids",
        original_edges_retained=True,
        labels_used=False,
        node_features_used_for_extraction=False,
        edge_features_used_for_extraction=False,
    )


def parse_edge_index(edge_index: Any) -> tuple[tuple[int, int], ...]:
    if edge_index is None:
        return ()
    if hasattr(edge_index, "detach") and hasattr(edge_index, "cpu"):
        edge_index = edge_index.detach().cpu().tolist()
    if isinstance(edge_index, tuple):
        edge_index = list(edge_index)
    if isinstance(edge_index, list) and len(edge_index) == 2 and all(isinstance(row, (list, tuple)) for row in edge_index):
        if len(edge_index[0]) != len(edge_index[1]):
            raise InvalidGraphTopologyError("edge_index rows must have equal length")
        return tuple((int(u), int(v)) for u, v in zip(edge_index[0], edge_index[1]))
    if isinstance(edge_index, list) and all(isinstance(edge, (list, tuple)) and len(edge) == 2 for edge in edge_index):
        return tuple((int(u), int(v)) for u, v in edge_index)
    raise InvalidGraphTopologyError("edge_index must be [2, E] or a list of directed pairs")


def edge_index_2x(edges: Iterable[tuple[int, int]]) -> list[list[int]]:
    pairs = list(edges)
    return [[int(u) for u, _ in pairs], [int(v) for _, v in pairs]]


def normalize_topology_v4(
    edge_index: Any,
    num_nodes: int | None = None,
    edge_attr: Any = None,
) -> TopologyProjection:
    original_edges = parse_edge_index(edge_index)
    inferred_nodes = 0
    if original_edges:
        inferred_nodes = max(max(u, v) for u, v in original_edges) + 1
    num_nodes = inferred_nodes if num_nodes is None else int(num_nodes)
    if num_nodes < 0:
        raise InvalidGraphTopologyError("num_nodes must be nonnegative")
    for u, v in original_edges:
        if u < 0 or v < 0 or u >= num_nodes or v >= num_nodes:
            raise InvalidGraphTopologyError(f"edge {(u, v)} is outside num_nodes={num_nodes}")
    mapping: dict[tuple[int, int], list[int]] = {}
    for idx, (u, v) in enumerate(original_edges):
        if u == v:
            continue
        pair = (min(u, v), max(u, v))
        mapping.setdefault(pair, []).append(idx)
    undirected_pairs = tuple(sorted(mapping))
    original_indices = tuple(tuple(mapping[pair]) for pair in undirected_pairs)
    topology_payload = {"num_nodes": num_nodes, "undirected_edge_pairs": undirected_pairs}
    edge_attr_digest = None if edge_attr is None else sha256_payload(edge_attr.detach().cpu().tolist() if hasattr(edge_attr, "detach") else edge_attr)
    return TopologyProjection(
        num_nodes=num_nodes,
        original_edge_index=tuple(original_edges),
        undirected_edge_pairs=undirected_pairs,
        undirected_edge_original_directed_indices=original_indices,
        original_directed_edge_count=len(original_edges),
        simple_undirected_edge_count=len(undirected_pairs),
        original_edge_index_sha256=sha256_payload({"num_nodes": num_nodes, "edge_index": original_edges}),
        original_edge_attr_sha256_or_null=edge_attr_digest,
        simple_undirected_topology_sha256=sha256_payload(topology_payload),
    )


def exact_hop_strata_v4(topology: TopologyProjection, K: int, telemetry: CompilerTelemetry | None = None) -> dict[int, list[list[int]]]:
    start = time.perf_counter()
    K = int(K)
    if K < 2:
        raise ValueError("K must be at least 2")
    adj = topology.adjacency()
    by_level: dict[int, list[tuple[int, int]]] = {hop: [] for hop in range(2, K + 1)}
    for dest in range(topology.num_nodes):
        distances = {dest: 0}
        queue: deque[int] = deque([dest])
        while queue:
            current = queue.popleft()
            if telemetry is not None:
                telemetry.num_bfs_queue_pops += 1
            if distances[current] >= K:
                continue
            for nxt in sorted(adj[current]):
                if telemetry is not None:
                    telemetry.num_distance_pairs_examined += 1
                if nxt in distances:
                    continue
                distances[nxt] = distances[current] + 1
                queue.append(nxt)
        for source, distance in distances.items():
            if source != dest and 2 <= distance <= K:
                by_level[distance].append((source, dest))
    result = {hop: edge_index_2x(sorted(pairs, key=lambda pair: (pair[1], pair[0]))) for hop, pairs in by_level.items()}
    if telemetry is not None:
        telemetry.path_compilation_sec = time.perf_counter() - start
    return result


def reference_exact_hop_strata(topology: TopologyProjection, K: int) -> dict[int, list[list[int]]]:
    n = topology.num_nodes
    inf = n + 1
    dist = [[inf for _ in range(n)] for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for u, v in topology.undirected_edge_pairs:
        dist[u][v] = 1
        dist[v][u] = 1
    for mid in range(n):
        for i in range(n):
            for j in range(n):
                if dist[i][mid] + dist[mid][j] < dist[i][j]:
                    dist[i][j] = dist[i][mid] + dist[mid][j]
    out: dict[int, list[list[int]]] = {}
    for hop in range(2, int(K) + 1):
        pairs = [(source, dest) for dest in range(n) for source in range(n) if source != dest and dist[dest][source] == hop]
        out[hop] = edge_index_2x(pairs)
    return out


def canonical_cycle(cycle: Sequence[int]) -> tuple[int, ...]:
    nodes = tuple(int(node) for node in cycle)
    if len(nodes) < 3 or len(set(nodes)) != len(nodes):
        raise ValueError("cycle must contain at least three distinct nodes")
    rotations: list[tuple[int, ...]] = []
    for seq in (nodes, tuple(reversed(nodes))):
        for idx in range(len(seq)):
            rotations.append(seq[idx:] + seq[:idx])
    return min(rotations)


def _is_chordless(cycle: Sequence[int], adj: Mapping[int, set[int]]) -> bool:
    length = len(cycle)
    for i, u in enumerate(cycle):
        for j in range(i + 1, length):
            v = cycle[j]
            consecutive = j == i + 1 or (i == 0 and j == length - 1)
            if not consecutive and v in adj[u]:
                return False
    return True


def _check_budget(name: str, observed: int | float, limit: int | float | None) -> None:
    if limit is not None and observed > limit:
        raise CycleEnumerationBudgetExceeded(name, observed, limit)


def enumerate_chordless_cycles_v4(
    topology: TopologyProjection,
    R: int,
    budgets: CompilerBudgets | None = None,
    telemetry: CompilerTelemetry | None = None,
) -> list[tuple[int, ...]]:
    start_time = time.perf_counter()
    R = int(R)
    if R < 3:
        raise ValueError("R must be at least 3")
    budgets = budgets or CompilerBudgets()
    telemetry = telemetry or CompilerTelemetry()
    adj = topology.adjacency()
    canonical_seen: set[tuple[int, ...]] = set()

    def time_check() -> None:
        if budgets.max_compilation_seconds is not None:
            _check_budget("max_compilation_seconds", time.perf_counter() - start_time, budgets.max_compilation_seconds)

    for start in range(topology.num_nodes):
        stack: list[tuple[int, list[int], set[int]]] = [(start, [start], {start})]
        while stack:
            current, path, visited = stack.pop()
            telemetry.num_dfs_states += 1
            _check_budget("max_dfs_states", telemetry.num_dfs_states, budgets.max_dfs_states)
            time_check()
            if len(path) > R:
                continue
            for nxt in sorted(adj[current], reverse=True):
                if nxt == start and len(path) >= 3:
                    candidate = tuple(path)
                    telemetry.num_cycle_candidates_closed += 1
                    if not _is_chordless(candidate, adj):
                        telemetry.num_cycle_candidates_rejected_by_chord += 1
                        continue
                    canon = canonical_cycle(candidate)
                    if min(canon) != start:
                        continue
                    if canon in canonical_seen:
                        telemetry.num_duplicate_canonical_cycles_seen += 1
                        continue
                    canonical_seen.add(canon)
                    _check_budget("max_cycles", len(canonical_seen), budgets.max_cycles)
                    incidences = sum(len(cycle) for cycle in canonical_seen)
                    _check_budget("max_raw_cycle_node_incidences", incidences, budgets.max_raw_cycle_node_incidences)
                    _check_budget("max_cycle_edge_occurrences", incidences, budgets.max_cycle_edge_occurrences)
                elif nxt not in visited and nxt > start and len(path) < R:
                    stack.append((nxt, path + [nxt], visited | {nxt}))
    cycles = sorted(canonical_seen, key=lambda item: (len(item), item))
    telemetry.cycle_compilation_sec = time.perf_counter() - start_time
    return cycles


def reference_chordless_cycles(topology: TopologyProjection, R: int) -> list[tuple[int, ...]]:
    adj = topology.adjacency()
    seen: set[tuple[int, ...]] = set()
    for start in range(topology.num_nodes):
        def dfs(path: list[int], visited: set[int]) -> None:
            current = path[-1]
            if len(path) > R:
                return
            for nxt in sorted(adj[current]):
                if nxt == start and len(path) >= 3:
                    candidate = tuple(path)
                    if _is_chordless(candidate, adj):
                        seen.add(canonical_cycle(candidate))
                elif nxt not in visited and len(path) < R:
                    dfs(path + [nxt], visited | {nxt})
        dfs([start], {start})
    return sorted(seen, key=lambda item: (len(item), item))


def build_cycle_payload(topology: TopologyProjection, cycles: Sequence[Sequence[int]]) -> dict[str, Any]:
    cycle_nodes_flat: list[int] = []
    cycle_node_ptr: list[int] = [0]
    cycle_lengths: list[int] = []
    incidence_pairs: list[tuple[int, int]] = []
    cycle_edge_undirected_ids: list[int] = []
    for cycle_id, raw_cycle in enumerate(cycles):
        cycle = tuple(raw_cycle)
        cycle_lengths.append(len(cycle))
        for node in cycle:
            cycle_nodes_flat.append(int(node))
            incidence_pairs.append((int(node), cycle_id))
        for idx, u in enumerate(cycle):
            v = cycle[(idx + 1) % len(cycle)]
            cycle_edge_undirected_ids.append(topology.edge_id(u, v))
        cycle_node_ptr.append(len(cycle_nodes_flat))
    return {
        "cycle_nodes_flat": cycle_nodes_flat,
        "cycle_node_ptr": cycle_node_ptr,
        "cycle_lengths": cycle_lengths,
        "cycle_incidence_index": edge_index_2x(incidence_pairs),
        "cycle_edge_undirected_ids": cycle_edge_undirected_ids,
    }


def _count_by_length(cycles: Sequence[Sequence[int]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for cycle in cycles:
        key = str(len(cycle))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: int(item[0])))


def structural_statistics(
    topology: TopologyProjection,
    hop_edge_index_by_level: Mapping[int, list[list[int]]],
    cycles: Sequence[Sequence[int]],
    num_duplicate_cycles_removed: int,
) -> dict[str, Any]:
    raw_incidences = sum(len(cycle) for cycle in cycles)
    nodes_in_cycles = {node for cycle in cycles for node in cycle}
    node_length_memberships = {(node, len(cycle)) for cycle in cycles for node in cycle}
    used_edges = {
        topology.edge_id(cycle[idx], cycle[(idx + 1) % len(cycle)])
        for cycle in cycles
        for idx in range(len(cycle))
    }
    support_by_level = {str(level): len(edges[0]) for level, edges in sorted(hop_edge_index_by_level.items())}
    empty_by_level = {}
    for level, edges in sorted(hop_edge_index_by_level.items()):
        destinations = set(edges[1])
        empty_by_level[str(level)] = topology.num_nodes - len(destinations)
    nonempty = [int(level) for level, count in support_by_level.items() if count > 0]
    return {
        "num_hop_support_pairs_by_level": support_by_level,
        "num_total_hop_support_pairs": sum(support_by_level.values()),
        "num_nodes_with_empty_support_by_level": empty_by_level,
        "maximum_reached_hop": max(nonempty) if nonempty else 0,
        "path_representation": PATH_REPRESENTATION,
        "path_semantics": PATH_SEMANTICS,
        "num_cycles": len(cycles),
        "num_cycles_by_length": _count_by_length(cycles),
        "num_raw_cycle_node_incidences": raw_incidences,
        "num_unique_nodes_in_any_cycle": len(nodes_in_cycles),
        "num_unique_node_length_memberships": len(node_length_memberships),
        "num_cycle_edge_occurrences": raw_incidences,
        "num_unique_undirected_edges_used_by_cycles": len(used_edges),
        "num_graph_nodes_with_zero_cycle_incidence": topology.num_nodes - len(nodes_in_cycles),
        "num_duplicate_cycles_removed_during_canonicalization": int(num_duplicate_cycles_removed),
        "num_serialized_cc_support_edges": 0,
    }


def _array_descriptor(name: str, value: Any) -> dict[str, Any]:
    if isinstance(value, list) and value and all(isinstance(row, list) for row in value):
        shape = [len(value), len(value[0]) if value else 0]
    elif isinstance(value, list):
        shape = [len(value)]
    else:
        shape = []
    return {"name": name, "dtype": "int64", "shape": shape, "data": value}


def payload_semantic_sha256(payload: Mapping[str, Any]) -> str:
    descriptors = [_array_descriptor(name, payload[name]) for name in sorted(payload)]
    return sha256_payload(descriptors)


def metadata_sha256(metadata: Mapping[str, Any]) -> str:
    return sha256_payload(metadata)


def build_payload(
    topology: TopologyProjection,
    hop_edge_index_by_level: Mapping[int, list[list[int]]],
    cycles: Sequence[Sequence[int]],
) -> dict[str, Any]:
    cycle_payload = build_cycle_payload(topology, cycles)
    payload: dict[str, Any] = {
        "hop_edge_index_by_level": {str(level): edges for level, edges in sorted(hop_edge_index_by_level.items())},
        "undirected_edge_pairs": edge_index_2x(topology.undirected_edge_pairs),
        "undirected_edge_original_directed_ptr": _ptr_from_groups(topology.undirected_edge_original_directed_indices),
        "undirected_edge_original_directed_indices": [
            idx for group in topology.undirected_edge_original_directed_indices for idx in group
        ],
        **cycle_payload,
    }
    if PROHIBITED_PAYLOAD_KEYS.intersection(payload):
        raise ArtifactValidationError("prohibited payload key emitted")
    return payload


def _ptr_from_groups(groups: Sequence[Sequence[int]]) -> list[int]:
    ptr = [0]
    total = 0
    for group in groups:
        total += len(group)
        ptr.append(total)
    return ptr


def estimate_payload_bytes(payload: Mapping[str, Any]) -> int:
    return len(canonical_json(payload).encode("utf-8"))


def compile_graph_structure_v4(
    edge_index: Any,
    *,
    num_nodes: int | None = None,
    K: int,
    R: int,
    graph_index: int | str = 0,
    edge_attr: Any = None,
    budgets: CompilerBudgets | None = None,
) -> StructuralArtifactV4:
    total_start = time.perf_counter()
    telemetry = CompilerTelemetry()
    spec = make_semantic_spec_v4(K, R)
    topology = normalize_topology_v4(edge_index, num_nodes=num_nodes, edge_attr=edge_attr)
    hop_payload = exact_hop_strata_v4(topology, K, telemetry)
    cycles = enumerate_chordless_cycles_v4(topology, R, budgets=budgets, telemetry=telemetry)
    payload = build_payload(topology, hop_payload, cycles)
    stats = structural_statistics(
        topology,
        hop_payload,
        cycles,
        telemetry.num_duplicate_canonical_cycles_seen,
    )
    telemetry.estimated_payload_bytes = estimate_payload_bytes(payload)
    telemetry.total_compilation_sec = time.perf_counter() - total_start
    semantic_dict = {
        "canonical_spec": spec.canonical_dict(),
        "canonical_semantic_spec_json": spec.canonical_json(),
        "semantic_spec_sha256": spec.semantic_spec_sha256(),
        "preprocessing_id": spec.preprocessing_id(),
    }
    source_graph = {
        "graph_index": graph_index,
        "num_nodes": topology.num_nodes,
        "original_directed_edge_count": topology.original_directed_edge_count,
        "simple_undirected_edge_count": topology.simple_undirected_edge_count,
        "original_edge_index_sha256": topology.original_edge_index_sha256,
        "original_edge_attr_sha256_or_null": topology.original_edge_attr_sha256_or_null,
        "simple_undirected_topology_sha256": topology.simple_undirected_topology_sha256,
    }
    schema = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "compiler_id": COMPILER_ID,
        "compiler_version": COMPILER_VERSION,
    }
    metadata = {"schema": schema, "source_graph": source_graph, "semantic_spec": semantic_dict, "statistics": stats}
    integrity = {
        "payload_semantic_sha256": payload_semantic_sha256(payload),
        "metadata_sha256": metadata_sha256(metadata),
        "artifact_complete": True,
    }
    return StructuralArtifactV4(
        schema=schema,
        source_graph=source_graph,
        semantic_spec=semantic_dict,
        payload=payload,
        statistics=stats,
        telemetry=telemetry.to_dict(),
        integrity=integrity,
    )


def validate_artifact_dict_v4(artifact: Mapping[str, Any], expected_spec: StructuralCompilerV4Spec | None = None) -> dict[str, Any]:
    required = {"schema", "source_graph", "semantic_spec", "payload", "statistics", "telemetry", "integrity"}
    missing = required - set(artifact)
    if missing:
        raise ArtifactValidationError(f"artifact missing sections: {sorted(missing)}")
    schema = artifact["schema"]
    if schema.get("artifact_schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ArtifactValidationError("artifact schema is not V4")
    if schema.get("compiler_id") != COMPILER_ID:
        raise ArtifactValidationError("compiler_id mismatch")
    if artifact["integrity"].get("artifact_complete") is not True:
        raise ArtifactValidationError("artifact is incomplete")
    payload = artifact["payload"]
    if PROHIBITED_PAYLOAD_KEYS.intersection(payload):
        raise ArtifactValidationError("artifact contains prohibited payload key")
    if artifact["integrity"].get("payload_semantic_sha256") != payload_semantic_sha256(payload):
        raise ArtifactValidationError("payload semantic digest mismatch")
    metadata = {
        "schema": artifact["schema"],
        "source_graph": artifact["source_graph"],
        "semantic_spec": artifact["semantic_spec"],
        "statistics": artifact["statistics"],
    }
    if artifact["integrity"].get("metadata_sha256") != metadata_sha256(metadata):
        raise ArtifactValidationError("metadata digest mismatch")
    if expected_spec is not None and artifact["semantic_spec"].get("semantic_spec_sha256") != expected_spec.semantic_spec_sha256():
        raise CacheIdentityMismatch("semantic spec mismatch")
    stats = artifact["statistics"]
    if stats.get("num_serialized_cc_support_edges") != 0:
        raise ArtifactValidationError("V4 must not serialize CC support edges")
    if stats.get("num_cycle_edge_occurrences") != stats.get("num_raw_cycle_node_incidences"):
        raise ArtifactValidationError("cycle edge occurrence count must equal raw incidences")
    payload_len = len(payload.get("cycle_nodes_flat", []))
    if payload_len != len(payload.get("cycle_edge_undirected_ids", [])):
        raise ArtifactValidationError("cycle edge references must match cycle node payload length")
    return dict(artifact)


def inverse_permutation(perm: Sequence[int]) -> dict[int, int]:
    return {int(new): old for old, new in enumerate(perm)}


def remap_edge_index(edge_index: Any, mapping: Mapping[int, int]) -> list[tuple[int, int]]:
    return [(int(mapping[int(u)]), int(mapping[int(v)])) for u, v in parse_edge_index(edge_index)]


def permute_edge_index(edge_index: Any, perm: Sequence[int]) -> list[tuple[int, int]]:
    return [(int(perm[u]), int(perm[v])) for u, v in parse_edge_index(edge_index)]


def remap_cycles_to_original(cycles: Iterable[Sequence[int]], inverse: Mapping[int, int]) -> list[tuple[int, ...]]:
    return sorted(canonical_cycle(tuple(inverse[int(node)] for node in cycle)) for cycle in cycles)


def cycles_from_payload(artifact: Mapping[str, Any]) -> list[tuple[int, ...]]:
    payload = artifact["payload"]
    flat = payload["cycle_nodes_flat"]
    ptr = payload["cycle_node_ptr"]
    return [tuple(flat[ptr[idx]:ptr[idx + 1]]) for idx in range(len(ptr) - 1)]


def hop_pairs_from_payload(artifact: Mapping[str, Any]) -> dict[int, set[tuple[int, int]]]:
    return {
        int(level): set(zip(edges[0], edges[1]))
        for level, edges in artifact["payload"]["hop_edge_index_by_level"].items()
    }


def named_graph_fixture(name: str) -> tuple[int, list[tuple[int, int]]]:
    undirected: list[tuple[int, int]]
    if name == "isolated_node":
        return 1, []
    if name == "single_edge":
        return 2, [(0, 1)]
    if name == "P4":
        return 4, [(0, 1), (1, 2), (2, 3)]
    if name == "K1_3":
        return 4, [(0, 1), (0, 2), (0, 3)]
    if name == "triangle_C3":
        return 3, [(0, 1), (1, 2), (2, 0)]
    if name == "square_C4":
        return 4, [(0, 1), (1, 2), (2, 3), (3, 0)]
    if name == "square_with_diagonal":
        return 4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    if name == "K4":
        return 4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    if name == "two_disjoint_cycles":
        return 7, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3)]
    if name == "naphthalene":
        return 10, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (4, 9), (9, 8), (8, 7), (7, 6), (6, 5)]
    if name == "self_loop":
        return 2, [(0, 0), (0, 1)]
    if name == "duplicate_directed":
        return 2, [(0, 1), (1, 0), (0, 1), (1, 0)]
    raise KeyError(f"unknown fixture: {name}")


def bidirected_edges(undirected_edges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for u, v in undirected_edges:
        out.append((u, v))
        if u != v:
            out.append((v, u))
    return out


def naphthalene_audit() -> dict[str, Any]:
    num_nodes, undirected = named_graph_fixture("naphthalene")
    artifact = compile_graph_structure_v4(bidirected_edges(undirected), num_nodes=num_nodes, K=4, R=10)
    cycles = [list(cycle) for cycle in cycles_from_payload(artifact.to_dict())]
    lengths = [len(cycle) for cycle in cycles]
    shared_bond = [4, 5]
    return {
        "num_original_undirected_bonds": len(undirected),
        "num_retained_original_bonds": len(undirected),
        "num_removed_original_bonds": 0,
        "chordless_cycles": cycles,
        "chordless_cycle_lengths": lengths,
        "excluded_chorded_cycle_candidates": [{"cycle_length": 10, "reason": "shared bond is a chord"}],
        "shared_bond": shared_bond,
        "shared_bond_retained_in_original_graph": True,
        "shared_bond_used_in_local_cycle_witnesses": True,
        "required_statement": "No molecular bond is removed; only the chorded higher-order perimeter witness is excluded.",
    }
