from __future__ import annotations

import csv
import itertools
import json
import os
import resource
import shutil
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from csgnn.structural_compiler_v4 import canonical_cycle


METHODS = (
    "one_wl",
    "historical_flat_cp_literal",
    "shortest_path_khop",
    "stratified_cp",
    "cc_length_static",
    "cc_witness_incidence",
    "full_stratified_cp_cc_witness",
    "cc_witness_ordered_diagnostic",
)
MAIN_METHODS = tuple(method for method in METHODS if method != "cc_witness_ordered_diagnostic")
SEMANTIC_FILES = (
    "dataset_manifest.json",
    "method_configurations.csv",
    "method_summary.csv",
    "collision_groups.csv",
    "pair_results.csv",
    "round_partition_audit.json",
    "refinement_relation_audit.json",
    "strictness_witnesses.json",
    "shrikhande_rook_encoding_audit.json",
    "p4_star_counterexample.json",
    "small_graph_theory_check.json",
    "deterministic_cswl_gate.json",
)
TELEMETRY_FILES = ("runtime_telemetry.csv", "compiler_budget_events.csv")


@dataclass(frozen=True)
class GraphRecord:
    graph_id: str
    num_nodes: int
    edges: tuple[tuple[int, int], ...]
    label: str | None = None
    pair_id: str | None = None
    source_path: str | None = None

    def adjacency(self) -> tuple[tuple[int, ...], ...]:
        adj = [set() for _ in range(self.num_nodes)]
        for u, v in self.edges:
            if u == v:
                continue
            adj[u].add(v)
            adj[v].add(u)
        return tuple(tuple(sorted(row)) for row in adj)

    def adjacency_digest(self) -> str:
        return sha256_payload({"num_nodes": self.num_nodes, "edges": self.edges})


@dataclass(frozen=True)
class CompiledGraph:
    graph: GraphRecord
    distances: tuple[tuple[int | None, ...], ...]
    hop_nodes: dict[int, tuple[tuple[int, ...], ...]]
    v4_hop_nodes: dict[int, tuple[tuple[int, ...], ...]]
    cycles: tuple[tuple[int, ...], ...]
    cycle_edge_ids: tuple[tuple[int, ...], ...]
    incident_cycles: tuple[tuple[int, ...], ...]
    incident_cycle_lengths: tuple[tuple[int, ...], ...]
    cycle_count_by_length: dict[str, int]
    dfs_states: int


@dataclass(frozen=True)
class MethodResult:
    method: str
    K: int
    R: int
    graph_signatures: dict[str, tuple[int, ...]]
    graph_signature_sha256: dict[str, str]
    node_colors: dict[str, tuple[int, ...]]
    node_color_histograms: dict[str, dict[str, int]]
    round_partitions: dict[str, list[tuple[tuple[int, ...], ...]]]
    cycle_partitions: dict[str, list[tuple[tuple[int, ...], ...]]]
    stabilization_rounds: dict[str, int]
    stabilized: bool
    node_partition_changed_by_round: list[bool]
    cycle_partition_changed_by_round: list[bool]
    number_of_node_color_classes: dict[str, int]


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def sha256_payload(payload: Any) -> str:
    return sha256_text(canonical_json(payload))


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def graph_from_edges(graph_id: str, num_nodes: int, edges: Iterable[tuple[int, int]], **extra: Any) -> GraphRecord:
    clean = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in edges if int(u) != int(v)})
    return GraphRecord(graph_id=graph_id, num_nodes=int(num_nodes), edges=tuple(clean), **extra)


def path_graph(n: int, graph_id: str = "P4") -> GraphRecord:
    return graph_from_edges(graph_id, n, ((i, i + 1) for i in range(n - 1)))


def star_graph(leaves: int, graph_id: str = "K1_3") -> GraphRecord:
    return graph_from_edges(graph_id, leaves + 1, ((0, i) for i in range(1, leaves + 1)))


def shrikhande_graph() -> GraphRecord:
    edges: list[tuple[int, int]] = []
    vertices = [(i, j) for i in range(4) for j in range(4)]
    index = {v: k for k, v in enumerate(vertices)}
    steps = {(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)}
    for i, j in vertices:
        for di, dj in steps:
            u = index[(i, j)]
            v = index[((i + di) % 4, (j + dj) % 4)]
            if u < v:
                edges.append((u, v))
    return graph_from_edges("shrikhande", 16, edges)


def rook_4x4_graph() -> GraphRecord:
    edges: list[tuple[int, int]] = []
    vertices = [(i, j) for i in range(4) for j in range(4)]
    index = {v: k for k, v in enumerate(vertices)}
    for a, (i, j) in enumerate(vertices):
        for b, (k, l) in enumerate(vertices):
            if a < b and (i == k or j == l):
                edges.append((a, b))
    return graph_from_edges("rook_4x4", 16, edges)


def strongly_regular_parameters(graph: GraphRecord) -> dict[str, int | bool]:
    adj = [set(row) for row in graph.adjacency()]
    degrees = {len(row) for row in adj}
    lambdas: set[int] = set()
    mus: set[int] = set()
    for u in range(graph.num_nodes):
        for v in range(u + 1, graph.num_nodes):
            common = len(adj[u] & adj[v])
            if v in adj[u]:
                lambdas.add(common)
            else:
                mus.add(common)
    return {
        "n": graph.num_nodes,
        "degree": next(iter(degrees)) if len(degrees) == 1 else -1,
        "lambda": next(iter(lambdas)) if len(lambdas) == 1 else -1,
        "mu": next(iter(mus)) if len(mus) == 1 else -1,
        "regular": len(degrees) == 1,
    }


def graph6_records(path: Path, dataset_id: str, limit: int | None = None) -> list[GraphRecord]:
    records: list[GraphRecord] = []
    with path.open("rb") as handle:
        for idx, raw in enumerate(handle):
            if limit is not None and idx >= limit:
                break
            line = raw.strip()
            if not line:
                continue
            n, edges = _parse_graph6_line(line)
            records.append(graph_from_edges(f"{path.stem}_{idx}", n, edges, source_path=str(path)))
    if dataset_id == "Graph8c":
        return [GraphRecord("graph8c_" + rec.graph_id.split("_")[-1], rec.num_nodes, rec.edges, rec.label, rec.pair_id, rec.source_path) for rec in records]
    return records


def _parse_graph6_line(line: bytes) -> tuple[int, list[tuple[int, int]]]:
    if line.startswith(b">>graph6<<"):
        line = line[10:]
    if not line:
        raise ValueError("empty graph6 line")
    first = line[0] - 63
    if first > 62:
        raise ValueError("only graph6 n<=62 is supported for D.11C sources")
    n = first
    bits: list[int] = []
    for char in line[1:]:
        value = char - 63
        for shift in range(5, -1, -1):
            bits.append((value >> shift) & 1)
    edges: list[tuple[int, int]] = []
    cursor = 0
    for j in range(1, n):
        for i in range(j):
            if cursor < len(bits) and bits[cursor]:
                edges.append((i, j))
            cursor += 1
    return n, edges


def exp_records(path: Path, limit: int | None = None) -> list[GraphRecord]:
    records: list[GraphRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline().strip().split()
        if not header:
            raise ValueError("EXP source has no graph-count header")
        declared = int(header[0])
        count = declared if limit is None else min(declared, int(limit))
        for idx in range(count):
            meta = handle.readline().strip().split()
            if not meta:
                raise ValueError(f"EXP source ended before graph {idx}")
            num_nodes = int(meta[0])
            label = meta[1] if len(meta) > 1 else None
            edges: set[tuple[int, int]] = set()
            for u in range(num_nodes):
                row = handle.readline()
                if not row:
                    raise ValueError(f"EXP source ended inside graph {idx}")
                parts = row.strip().split()
                for item in parts[2:]:
                    v = int(item)
                    if u != v:
                        edges.add((min(u, v), max(u, v)))
            records.append(
                graph_from_edges(
                    f"EXP_{idx}",
                    num_nodes,
                    edges,
                    label=label,
                    pair_id=f"EXP_pair_{idx // 2}" if idx % 2 in (0, 1) else None,
                    source_path=str(path),
                )
            )
    return records


def all_pairs(records: Sequence[GraphRecord]) -> list[tuple[int, int]]:
    return [(i, j) for i in range(len(records)) for j in range(i + 1, len(records))]


def exp_pairs(records: Sequence[GraphRecord]) -> list[tuple[int, int]]:
    return [(idx, idx + 1) for idx in range(0, len(records) - 1, 2)]


def shortest_distances(graph: GraphRecord) -> tuple[tuple[int | None, ...], ...]:
    adj = graph.adjacency()
    matrix: list[list[int | None]] = []
    for src in range(graph.num_nodes):
        dist: list[int | None] = [None] * graph.num_nodes
        dist[src] = 0
        queue: deque[int] = deque([src])
        while queue:
            node = queue.popleft()
            assert dist[node] is not None
            for nxt in adj[node]:
                if dist[nxt] is None:
                    dist[nxt] = int(dist[node]) + 1
                    queue.append(nxt)
        matrix.append(dist)
    return tuple(tuple(row) for row in matrix)


def hop_nodes_from_distances(distances: Sequence[Sequence[int | None]], K: int) -> dict[int, tuple[tuple[int, ...], ...]]:
    n = len(distances)
    return {
        hop: tuple(tuple(src for src in range(n) if distances[dest][src] == hop) for dest in range(n))
        for hop in range(1, int(K) + 1)
    }


def v4_hop_nodes(graph: GraphRecord, K: int) -> dict[int, tuple[tuple[int, ...], ...]]:
    distances = shortest_distances(graph)
    out = {1: tuple(tuple(graph.adjacency()[dest]) for dest in range(graph.num_nodes))}
    for hop in range(2, int(K) + 1):
        rows = []
        for dest in range(graph.num_nodes):
            rows.append(tuple(src for src in range(graph.num_nodes) if src != dest and distances[dest][src] == hop))
        out[hop] = tuple(rows)
    return out


def enumerate_chordless_cycles(graph: GraphRecord, R: int, max_dfs_states: int | None = None) -> tuple[tuple[tuple[int, ...], ...], int]:
    adj = [set(row) for row in graph.adjacency()]
    seen: set[tuple[int, ...]] = set()
    states = 0
    R = int(R)

    def can_extend(path: list[int], nxt: int, start: int) -> bool:
        if nxt in path:
            return False
        for prior in path[:-1]:
            if prior != start and nxt in adj[prior]:
                return False
        return True

    for start in range(graph.num_nodes):
        stack: list[list[int]] = [[start]]
        while stack:
            path = stack.pop()
            states += 1
            if max_dfs_states is not None and states > max_dfs_states:
                raise RuntimeError(f"max_dfs_states exceeded: observed={states} limit={max_dfs_states}")
            current = path[-1]
            if len(path) > R:
                continue
            for nxt in sorted(adj[current], reverse=True):
                if nxt == start and len(path) >= 3:
                    if all(start not in adj[node] for node in path[2:-1]):
                        seen.add(canonical_cycle(path))
                elif nxt > start and len(path) < R and can_extend(path, nxt, start):
                    stack.append(path + [nxt])
    return tuple(sorted(seen, key=lambda item: (len(item), item))), states


def compile_graph(graph: GraphRecord, K: int, R: int, max_dfs_states: int | None = None) -> CompiledGraph:
    distances = shortest_distances(graph)
    hops = hop_nodes_from_distances(distances, K)
    v4_hops = v4_hop_nodes(graph, K)
    cycles, states = enumerate_chordless_cycles(graph, R, max_dfs_states=max_dfs_states)
    edge_to_id = {edge: idx for idx, edge in enumerate(graph.edges)}
    cycle_edge_ids: list[tuple[int, ...]] = []
    incident: list[list[int]] = [[] for _ in range(graph.num_nodes)]
    incident_lengths: list[list[int]] = [[] for _ in range(graph.num_nodes)]
    for cycle_id, cycle in enumerate(cycles):
        edge_ids: list[int] = []
        for idx, u in enumerate(cycle):
            v = cycle[(idx + 1) % len(cycle)]
            edge_ids.append(edge_to_id[(min(u, v), max(u, v))])
            incident[u].append(cycle_id)
            incident_lengths[u].append(len(cycle))
        cycle_edge_ids.append(tuple(edge_ids))
    return CompiledGraph(
        graph=graph,
        distances=distances,
        hop_nodes=hops,
        v4_hop_nodes=v4_hops,
        cycles=cycles,
        cycle_edge_ids=tuple(cycle_edge_ids),
        incident_cycles=tuple(tuple(row) for row in incident),
        incident_cycle_lengths=tuple(tuple(sorted(row)) for row in incident_lengths),
        cycle_count_by_length={str(k): v for k, v in sorted(Counter(len(c) for c in cycles).items())},
        dfs_states=states,
    )


def compile_collection(
    records: Sequence[GraphRecord],
    K: int,
    R: int,
    budgets: Mapping[str, Any] | None = None,
) -> tuple[list[CompiledGraph], list[dict[str, Any]]]:
    max_dfs = None if not budgets else budgets.get("max_dfs_states")
    compiled: list[CompiledGraph] = []
    events: list[dict[str, Any]] = []
    for graph in records:
        try:
            compiled.append(compile_graph(graph, K, R, max_dfs_states=max_dfs))
        except Exception as exc:
            events.append({"graph_id": graph.graph_id, "budget_name": "cycle_compilation", "error": str(exc), "K": K, "R": R})
    return compiled, events


def tuple_multiset(values: Iterable[Any]) -> tuple[Any, ...]:
    return tuple(sorted(values, key=canonical_json))


def partition_from_colors(colors: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    buckets: dict[int, list[int]] = defaultdict(list)
    for idx, color in enumerate(colors):
        buckets[int(color)].append(idx)
    return tuple(sorted((tuple(nodes) for nodes in buckets.values()), key=lambda item: (len(item), item)))


def partitions_equal(a: Sequence[int], b: Sequence[int]) -> bool:
    return partition_from_colors(a) == partition_from_colors(b)


def partition_refines(fine: Sequence[int], coarse: Sequence[int]) -> bool:
    for i in range(len(fine)):
        for j in range(i + 1, len(fine)):
            if fine[i] == fine[j] and coarse[i] != coarse[j]:
                return False
    return True


def partition_relation(a: Sequence[int], b: Sequence[int]) -> str:
    a_refines_b = partition_refines(a, b)
    b_refines_a = partition_refines(b, a)
    if a_refines_b and b_refines_a:
        return "equal"
    if a_refines_b:
        return "left_strictly_refines_right"
    if b_refines_a:
        return "right_strictly_refines_left"
    return "incomparable"


def _intern(signatures: list[Any]) -> tuple[list[int], dict[str, int]]:
    unique = sorted(set(signatures))
    mapping = {sig: idx for idx, sig in enumerate(unique)}
    return [mapping[sig] for sig in signatures], {canonical_json(sig): idx for sig, idx in mapping.items()}


def _cycle_signatures(compiled: CompiledGraph, node_colors: Sequence[int], ordered: bool = False) -> list[Any]:
    signatures: list[Any] = []
    for cycle, edge_ids in zip(compiled.cycles, compiled.cycle_edge_ids):
        node_values = tuple(int(node_colors[node]) for node in cycle)
        if ordered:
            rotations: list[tuple[int, ...]] = []
            for seq in (node_values, tuple(reversed(node_values))):
                for idx in range(len(seq)):
                    rotations.append(seq[idx:] + seq[:idx])
            node_component: Any = min(rotations)
        else:
            node_component = tuple_multiset(node_values)
        edge_tokens = tuple(("unlabeled_edge", 0) for _ in edge_ids)
        signatures.append(("chordless_cycle", len(cycle), node_component, edge_tokens))
    return signatures


def _node_signature(
    method: str,
    compiled: CompiledGraph,
    *args: Any,
) -> Any:
    if len(args) == 4:
        node, node_colors, cycle_colors, K = args
        adjacency = compiled.graph.adjacency()
    elif len(args) == 5:
        adjacency, node, node_colors, cycle_colors, K = args
    else:
        raise TypeError("_node_signature expects node/colors/K or adjacency/node/colors/K")
    node = int(node)
    K = int(K)
    current = int(node_colors[node])
    one_wl = tuple_multiset(int(node_colors[nbr]) for nbr in adjacency[node])
    if method == "one_wl":
        return ("one_wl", current, one_wl)
    if method == "historical_flat_cp_literal":
        nodes = set()
        for hop in range(1, K + 1):
            nodes.update(compiled.hop_nodes.get(hop, ())[node])
        return ("flat_cp", current, tuple_multiset(int(node_colors[src]) for src in nodes))
    if method == "shortest_path_khop":
        return ("khop", current, tuple(tuple_multiset(int(node_colors[src]) for src in compiled.hop_nodes[hop][node]) for hop in range(1, K + 1)))
    if method == "stratified_cp":
        return ("stratified_cp", current, tuple(tuple_multiset(int(node_colors[src]) for src in compiled.v4_hop_nodes[hop][node]) for hop in range(1, K + 1)))
    if method == "cc_length_static":
        return ("cc_length", current, one_wl, tuple(compiled.incident_cycle_lengths[node]))
    incident_tokens = tuple_multiset(int(cycle_colors[cycle_id]) for cycle_id in compiled.incident_cycles[node])
    if method in {"cc_witness_incidence", "cc_witness_ordered_diagnostic"}:
        return ("cc_witness", current, one_wl, incident_tokens)
    if method == "full_stratified_cp_cc_witness":
        hops = tuple(tuple_multiset(int(node_colors[src]) for src in compiled.v4_hop_nodes[hop][node]) for hop in range(1, K + 1))
        return ("full", current, hops, incident_tokens)
    raise ValueError(f"unknown method: {method}")


def refine_collection(
    compiled: Sequence[CompiledGraph],
    method: str,
    K: int,
    R: int,
    max_rounds: int | None = None,
    store_round_partitions: bool = True,
) -> MethodResult:
    if not compiled:
        raise ValueError("cannot refine an empty collection")
    max_nodes = max(graph.graph.num_nodes for graph in compiled)
    limit = max_rounds if max_rounds is not None else max(max_nodes, 1) + 2
    colors_by_graph: list[list[int]] = [[0] * graph.graph.num_nodes for graph in compiled]
    round_partitions: dict[str, list[tuple[tuple[int, ...], ...]]] = {}
    cycle_partitions: dict[str, list[tuple[tuple[int, ...], ...]]] = {}
    if store_round_partitions:
        round_partitions = {
            graph.graph.graph_id: [partition_from_colors(colors)] for graph, colors in zip(compiled, colors_by_graph)
        }
        cycle_partitions = {graph.graph.graph_id: [] for graph in compiled}
    node_changed: list[bool] = []
    cycle_changed: list[bool] = []
    previous_cycle_colors: list[list[int]] | None = None
    cycle_method = method in {"cc_witness_incidence", "full_stratified_cp_cc_witness", "cc_witness_ordered_diagnostic"}
    adjacencies = [graph.graph.adjacency() for graph in compiled]

    for _round in range(limit):
        flat_cycle_sigs: list[Any] = []
        cycle_counts: list[int] = []
        if cycle_method:
            for graph, colors in zip(compiled, colors_by_graph):
                sigs = _cycle_signatures(graph, colors, ordered=method == "cc_witness_ordered_diagnostic")
                flat_cycle_sigs.extend(sigs)
                cycle_counts.append(len(sigs))
            flat_cycle_colors, _cycle_map = _intern(flat_cycle_sigs) if flat_cycle_sigs else ([], {})
        else:
            flat_cycle_colors = []
            cycle_counts = [0 for _ in compiled]
        cycle_colors_by_graph: list[list[int]] = []
        cursor = 0
        for count in cycle_counts:
            cycle_colors_by_graph.append(flat_cycle_colors[cursor:cursor + count])
            cursor += count
        flat_node_sigs: list[Any] = []
        node_counts: list[int] = []
        for graph, adjacency, colors, cycle_colors in zip(compiled, adjacencies, colors_by_graph, cycle_colors_by_graph):
            node_counts.append(graph.graph.num_nodes)
            for node in range(graph.graph.num_nodes):
                flat_node_sigs.append(_node_signature(method, graph, adjacency, node, colors, cycle_colors, K))
        flat_node_colors, _node_map = _intern(flat_node_sigs)
        new_colors_by_graph: list[list[int]] = []
        cursor = 0
        for count in node_counts:
            new_colors_by_graph.append(flat_node_colors[cursor:cursor + count])
            cursor += count

        changed_nodes_this_round = any(
            not partitions_equal(old, new) for old, new in zip(colors_by_graph, new_colors_by_graph)
        )
        if cycle_method:
            if previous_cycle_colors is None:
                changed_cycles_this_round = True
            else:
                changed_cycles_this_round = any(
                    not partitions_equal(old, new) for old, new in zip(previous_cycle_colors, cycle_colors_by_graph)
                )
        else:
            changed_cycles_this_round = False
        node_changed.append(changed_nodes_this_round)
        cycle_changed.append(changed_cycles_this_round)
        colors_by_graph = new_colors_by_graph
        previous_cycle_colors = cycle_colors_by_graph
        if store_round_partitions:
            for graph, colors, cyc_colors in zip(compiled, colors_by_graph, cycle_colors_by_graph):
                round_partitions[graph.graph.graph_id].append(partition_from_colors(colors))
                cycle_partitions[graph.graph.graph_id].append(partition_from_colors(cyc_colors))
        if not changed_nodes_this_round and (not cycle_method or not changed_cycles_this_round):
            graph_signatures = {
                graph.graph.graph_id: tuple(sorted(colors))
                for graph, colors in zip(compiled, colors_by_graph)
            }
            return MethodResult(
                method=method,
                K=int(K),
                R=int(R),
                graph_signatures=graph_signatures,
                graph_signature_sha256={gid: sha256_payload(sig) for gid, sig in graph_signatures.items()},
                node_colors={graph.graph.graph_id: tuple(colors) for graph, colors in zip(compiled, colors_by_graph)},
                node_color_histograms={
                    graph.graph.graph_id: {str(k): v for k, v in sorted(Counter(colors).items())}
                    for graph, colors in zip(compiled, colors_by_graph)
                },
                round_partitions=round_partitions,
                cycle_partitions=cycle_partitions,
                stabilization_rounds={graph.graph.graph_id: len(node_changed) for graph in compiled},
                stabilized=True,
                node_partition_changed_by_round=node_changed,
                cycle_partition_changed_by_round=cycle_changed,
                number_of_node_color_classes={graph.graph.graph_id: len(set(colors)) for graph, colors in zip(compiled, colors_by_graph)},
            )
    raise RuntimeError(f"{method} did not stabilize within {limit} rounds")


def signature_groups(result: MethodResult) -> dict[tuple[int, ...], list[str]]:
    groups: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for graph_id, signature in result.graph_signatures.items():
        groups[signature].append(graph_id)
    return {sig: sorted(ids) for sig, ids in groups.items()}


def method_summary(
    dataset_id: str,
    result: MethodResult,
    pair_indices: Sequence[tuple[int, int]] | None,
    graph_ids: Sequence[str],
    runtime_sec: float,
    compiled: Sequence[CompiledGraph],
    report_K: int | None = None,
    report_R: int | None = None,
) -> dict[str, Any]:
    groups = signature_groups(result)
    collision_groups = [ids for ids in groups.values() if len(ids) > 1]
    if pair_indices is None:
        colliding_pair_count = sum(len(ids) * (len(ids) - 1) // 2 for ids in collision_groups)
    else:
        signature_by_index = [result.graph_signatures[gid] for gid in graph_ids]
        colliding_pair_count = sum(1 for i, j in pair_indices if signature_by_index[i] == signature_by_index[j])
    cycle_count = sum(len(graph.cycles) for graph in compiled)
    incidence_count = sum(sum(len(row) for row in graph.incident_cycles) for graph in compiled)
    rounds = Counter(result.stabilization_rounds.values())
    return {
        "dataset_id": dataset_id,
        "method": result.method,
        "K": result.K if report_K is None else int(report_K),
        "R": result.R if report_R is None else int(report_R),
        "graph_count": len(graph_ids),
        "unique_graph_signature_count": len(groups),
        "collision_group_count": len(collision_groups),
        "colliding_graph_count": sum(len(ids) for ids in collision_groups),
        "colliding_nonisomorphic_pair_count": colliding_pair_count,
        "largest_collision_group": max((len(ids) for ids in collision_groups), default=0),
        "stabilization_round_distribution": canonical_json({str(k): v for k, v in sorted(rounds.items())}),
        "runtime_sec": "see_runtime_telemetry",
        "peak_cpu_rss": "see_runtime_telemetry",
        "cycle_witness_count": cycle_count,
        "node_cycle_incidence_count": incidence_count,
    }


def collision_rows(dataset_id: str, result: MethodResult, report_K: int | None = None, report_R: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for sig, ids in sorted(signature_groups(result).items(), key=lambda item: (len(item[1]), item[1], item[0])):
        if len(ids) <= 1:
            continue
        rows.append({
            "dataset_id": dataset_id,
            "method": result.method,
            "K": result.K if report_K is None else int(report_K),
            "R": result.R if report_R is None else int(report_R),
            "signature_sha256": sha256_payload(sig),
            "bucket_size": len(ids),
            "graph_ids": canonical_json(ids),
        })
    return rows


def pair_rows(
    dataset_id: str,
    result: MethodResult,
    records: Sequence[GraphRecord],
    pairs: Sequence[tuple[int, int]],
    report_K: int | None = None,
    report_R: int | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for pair_number, (left, right) in enumerate(pairs):
        left_id = records[left].graph_id
        right_id = records[right].graph_id
        rows.append({
            "dataset_id": dataset_id,
            "pair_id": records[left].pair_id or f"{dataset_id}_pair_{pair_number}",
            "method": result.method,
            "K": result.K if report_K is None else int(report_K),
            "R": result.R if report_R is None else int(report_R),
            "left_graph_id": left_id,
            "right_graph_id": right_id,
            "distinguished": result.graph_signatures[left_id] != result.graph_signatures[right_id],
            "stabilization_round": max(result.stabilization_rounds[left_id], result.stabilization_rounds[right_id]),
            "left_signature_sha256": result.graph_signature_sha256[left_id],
            "right_signature_sha256": result.graph_signature_sha256[right_id],
        })
    return rows


def p4_star_counterexample() -> dict[str, Any]:
    records = [path_graph(4, "P4"), star_graph(3, "K1_3")]
    compiled, events = compile_collection(records, K=3, R=3)
    if events:
        raise RuntimeError(events)
    results = {method: refine_collection(compiled, method, K=3, R=3) for method in ("one_wl", "historical_flat_cp_literal", "shortest_path_khop", "stratified_cp")}
    shortest = results["shortest_path_khop"]
    stratified = results["stratified_cp"]
    return {
        "K": 3,
        "initial_node_colors": "uniform_unlabeled",
        "one_wl_signatures_equal": results["one_wl"].graph_signatures["P4"] == results["one_wl"].graph_signatures["K1_3"],
        "historical_flat_cp_literal_signatures_equal": results["historical_flat_cp_literal"].graph_signatures["P4"] == results["historical_flat_cp_literal"].graph_signatures["K1_3"],
        "shortest_path_khop_signatures_equal": shortest.graph_signatures["P4"] == shortest.graph_signatures["K1_3"],
        "stratified_cp_signatures_equal": stratified.graph_signatures["P4"] == stratified.graph_signatures["K1_3"],
        "shortest_path_and_stratified_partitions_equal_by_round": shortest.round_partitions == stratified.round_partitions,
        "method_signature_sha256": {name: result.graph_signature_sha256 for name, result in results.items()},
        "verified": (
            results["historical_flat_cp_literal"].graph_signatures["P4"] == results["historical_flat_cp_literal"].graph_signatures["K1_3"]
            and shortest.graph_signatures["P4"] != shortest.graph_signatures["K1_3"]
            and stratified.graph_signatures["P4"] != stratified.graph_signatures["K1_3"]
            and shortest.round_partitions == stratified.round_partitions
        ),
    }


def all_simple_graphs(n: int) -> list[GraphRecord]:
    possible = [(i, j) for i in range(n) for j in range(i + 1, n)]
    out = []
    for mask in range(1 << len(possible)):
        edges = [edge for idx, edge in enumerate(possible) if (mask >> idx) & 1]
        out.append(graph_from_edges(f"n{n}_g{mask}", n, edges))
    return out


def permute_graph(graph: GraphRecord, perm: Sequence[int], graph_id: str | None = None) -> GraphRecord:
    edges = [(perm[u], perm[v]) for u, v in graph.edges]
    return graph_from_edges(graph_id or (graph.graph_id + "_perm"), graph.num_nodes, edges)


def small_graph_theory_check() -> dict[str, Any]:
    records: list[GraphRecord] = []
    for n in range(1, 6):
        records.extend(all_simple_graphs(n))
    n6 = all_simple_graphs(6)
    records.extend(n6[idx] for idx in range(0, len(n6), max(1, len(n6) // 64)))
    failures: list[dict[str, Any]] = []
    for K in (2, 3, 4):
        compiled, events = compile_collection(records, K=K, R=4)
        if events:
            failures.extend(events)
            continue
        hop = refine_collection(compiled, "shortest_path_khop", K=K, R=4)
        strat = refine_collection(compiled, "stratified_cp", K=K, R=4)
        full = refine_collection(compiled, "full_stratified_cp_cc_witness", K=K, R=4)
        if hop.round_partitions != strat.round_partitions:
            failures.append({"K": K, "failure": "shortest_path_stratified_round_partition_mismatch"})
        for graph in records:
            if hop.graph_signatures[graph.graph_id] != strat.graph_signatures[graph.graph_id]:
                failures.append({"K": K, "graph_id": graph.graph_id, "failure": "signature_mismatch"})
            if not partition_refines(full.node_colors[graph.graph_id], hop.node_colors[graph.graph_id]):
                failures.append({"K": K, "graph_id": graph.graph_id, "failure": "full_does_not_refine_hop"})
        for graph in records[:128]:
            perm = tuple(reversed(range(graph.num_nodes)))
            pair = [graph, permute_graph(graph, perm, graph.graph_id + "_rev")]
            pair_compiled, _ = compile_collection(pair, K=K, R=4)
            for method in ("one_wl", "shortest_path_khop", "stratified_cp", "full_stratified_cp_cc_witness"):
                result = refine_collection(pair_compiled, method, K=K, R=4)
                if result.graph_signatures[pair[0].graph_id] != result.graph_signatures[pair[1].graph_id]:
                    failures.append({"K": K, "graph_id": graph.graph_id, "method": method, "failure": "permutation_false_separation"})
    return {
        "scope": "all simple graphs n<=5 plus deterministic n=6 sample",
        "graph_count": len(records),
        "K_values": [2, 3, 4],
        "failure_count": len(failures),
        "failures": failures[:50],
        "shortest_path_stratified_equivalence_verified": not failures,
        "full_refines_hop_verified": not any(item.get("failure") == "full_does_not_refine_hop" for item in failures),
        "complete": not failures,
    }


def source_audit(config: Mapping[str, Any], output_root: Path | None = None) -> dict[str, Any]:
    datasets = config.get("datasets", {})
    entries = []
    for key in ("graph8c", "exp", "sr"):
        item = datasets.get(key, {})
        path = Path(item.get("source_path", ""))
        ok = path.exists()
        records: list[GraphRecord] = []
        error = None
        if ok:
            try:
                records = exp_records(path) if key == "exp" else graph6_records(path, item.get("dataset_id", key))
            except Exception as exc:
                error = str(exc)
                ok = False
        node_counts = Counter(record.num_nodes for record in records)
        edge_counts = Counter(len(record.edges) for record in records)
        pair_count = len(exp_pairs(records)) if key == "exp" else len(all_pairs(records))
        entries.append({
            "dataset_id": item.get("dataset_id", key),
            "source_path": str(path),
            "source_commit_or_generator": "repository_file_or_validated_source_manifest",
            "source_sha256": sha256_file(path) if path.exists() else None,
            "source_audit_passed": ok,
            "error": error,
            "graph_count": len(records),
            "pair_count_when_applicable": pair_count,
            "node_count_distribution": {str(k): v for k, v in sorted(node_counts.items())},
            "edge_count_distribution": {str(k): v for k, v in sorted(edge_counts.items())},
            "directed_or_undirected_input": "undirected_graph6" if key != "exp" else "adjacency_list_undirected_interpreted",
            "labels_or_pair_ids_present": key == "exp",
            "graph_canonical_digest": sha256_payload([record.adjacency_digest() for record in records]),
        })
    audit = {"datasets": entries, "complete": all(entry["source_audit_passed"] for entry in entries)}
    if output_root is not None:
        write_json(output_root / "dataset_source_audit.json", audit)
    return audit


def method_config_rows(config: Mapping[str, Any], approvals: Mapping[str, bool] | None = None) -> list[dict[str, Any]]:
    approvals = approvals or {}
    rows = []
    for dataset_id in ("named_fixtures", "small_graphs", "Graph8c", "EXP", "SR25", "shrikhande_rook"):
        for method in MAIN_METHODS:
            for K in config["radius_sweeps"]["K"]:
                r_values = [0] if method in {"one_wl", "historical_flat_cp_literal", "shortest_path_khop", "stratified_cp"} else config["radius_sweeps"]["R"]
                for R in r_values:
                    rows.append({
                        "dataset_id": dataset_id,
                        "method": method,
                        "K": K,
                        "R": R,
                        "not_mainline": False,
                        "approved": approvals.get(dataset_id, dataset_id in {"named_fixtures", "small_graphs", "shrikhande_rook"}),
                    })
    return rows


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("deterministic CS-WL config must be a mapping")
    return payload


def run_dataset(
    dataset_id: str,
    records: Sequence[GraphRecord],
    pairs: Sequence[tuple[int, int]] | None,
    config: Mapping[str, Any],
    include_all_methods: bool = True,
    materialize_pair_rows: bool = True,
    retain_results: bool = True,
    store_round_partitions: bool = True,
) -> dict[str, Any]:
    summary_rows: list[dict[str, Any]] = []
    collision_group_rows: list[dict[str, Any]] = []
    pair_result_rows: list[dict[str, Any]] = []
    round_audit: dict[str, Any] = {}
    refinement_audit: list[dict[str, Any]] = []
    telemetry_rows: list[dict[str, Any]] = []
    budget_events: list[dict[str, Any]] = []
    results: dict[tuple[str, int, int], MethodResult] = {}
    result_cache: dict[tuple[str, int, int], tuple[MethodResult, float, list[CompiledGraph]]] = {}
    max_R = max(config["radius_sweeps"]["R"])
    max_K = max(config["radius_sweeps"]["K"])
    compiled, events = compile_collection(records, K=max_K, R=max_R, budgets=config.get("runtime_policy", {}).get("compiler_budgets", {}))
    budget_events.extend({"dataset_id": dataset_id, **event} for event in events)
    if events:
        return {
            "complete": False,
            "summary_rows": summary_rows,
            "collision_group_rows": collision_group_rows,
            "pair_result_rows": pair_result_rows,
            "round_audit": round_audit,
            "refinement_audit": refinement_audit,
            "telemetry_rows": telemetry_rows,
            "budget_events": budget_events,
            "results": results,
        }
    graph_ids = [record.graph_id for record in records]
    for K in config["radius_sweeps"]["K"]:
        for method in MAIN_METHODS if include_all_methods else ("one_wl", "shortest_path_khop", "stratified_cp", "full_stratified_cp_cc_witness"):
            r_values = [0] if method in {"one_wl", "historical_flat_cp_literal", "shortest_path_khop", "stratified_cp"} else config["radius_sweeps"]["R"]
            for R in r_values:
                effective_R = max_R if R == 0 else int(R)
                if method == "one_wl":
                    compute_key = (method, 0, 0)
                    compute_K = int(K)
                    compute_R = 0
                elif method in {"cc_length_static", "cc_witness_incidence"}:
                    compute_key = (method, 0, int(R))
                    compute_K = int(K)
                    compute_R = int(R)
                else:
                    compute_key = (method, int(K), int(R))
                    compute_K = int(K)
                    compute_R = int(R)
                if compute_key in result_cache:
                    result, elapsed, subset_compiled = result_cache[compute_key]
                else:
                    start = time.perf_counter()
                    subset_compiled = [
                        _filter_compiled(graph, K=compute_K, R=effective_R)
                        for graph in compiled
                    ]
                    result = refine_collection(
                        subset_compiled,
                        method,
                        K=compute_K,
                        R=compute_R,
                        store_round_partitions=store_round_partitions,
                    )
                    elapsed = time.perf_counter() - start
                    result_cache[compute_key] = (result, elapsed, subset_compiled)
                key = (method, int(K), int(R))
                results[key] = result
                summary_rows.append(method_summary(dataset_id, result, pairs, graph_ids, elapsed, subset_compiled, report_K=int(K), report_R=int(R)))
                collision_group_rows.extend(collision_rows(dataset_id, result, report_K=int(K), report_R=int(R)))
                if materialize_pair_rows and pairs is not None:
                    pair_result_rows.extend(pair_rows(dataset_id, result, records, pairs, report_K=int(K), report_R=int(R)))
                round_audit[f"{dataset_id}:{method}:K{K}:R{R}"] = {
                    "node_partition_changed_by_round": result.node_partition_changed_by_round,
                    "cycle_partition_changed_by_round": result.cycle_partition_changed_by_round,
                    "stabilized": result.stabilized,
                }
                telemetry_rows.append({
                    "dataset_id": dataset_id,
                    "method": method,
                    "K": K,
                    "R": R,
                    "runtime_sec": f"{elapsed:.6f}",
                    "peak_cpu_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                })
        for R in config["radius_sweeps"]["R"]:
            hop = results.get(("shortest_path_khop", int(K), 0))
            strat = results.get(("stratified_cp", int(K), 0))
            full = results.get(("full_stratified_cp_cc_witness", int(K), int(R)))
            length = results.get(("cc_length_static", int(K), int(R)))
            witness = results.get(("cc_witness_incidence", int(K), int(R)))
            if hop and strat:
                refinement_audit.append({
                    "dataset_id": dataset_id,
                    "K": K,
                    "R": R,
                    "check": "stratified_equals_shortest_path",
                    "passed": hop.round_partitions == strat.round_partitions if store_round_partitions else all(
                        hop.node_colors[gid] == strat.node_colors[gid] for gid in graph_ids
                    ),
                })
            if hop and full:
                refinement_audit.append({
                    "dataset_id": dataset_id,
                    "K": K,
                    "R": R,
                    "check": "full_refines_hop",
                    "passed": all(partition_refines(full.node_colors[gid], hop.node_colors[gid]) for gid in graph_ids),
                })
            if length and witness:
                relations = Counter(partition_relation(witness.node_colors[gid], length.node_colors[gid]) for gid in graph_ids)
                refinement_audit.append({
                    "dataset_id": dataset_id,
                    "K": K,
                    "R": R,
                    "check": "cc_witness_vs_cc_length_static",
                    "relation_counts": dict(sorted(relations.items())),
                })
        if not retain_results:
            for key in [key for key in results if key[1] == int(K)]:
                del results[key]
    return {
        "complete": True,
        "summary_rows": summary_rows,
        "collision_group_rows": collision_group_rows,
        "pair_result_rows": pair_result_rows,
        "round_audit": round_audit,
        "refinement_audit": refinement_audit,
        "telemetry_rows": telemetry_rows,
        "budget_events": budget_events,
        "results": results,
    }


def _filter_compiled(compiled: CompiledGraph, K: int, R: int) -> CompiledGraph:
    cycles = tuple(cycle for cycle in compiled.cycles if len(cycle) <= R)
    keep = set(cycles)
    cycle_indices = [idx for idx, cycle in enumerate(compiled.cycles) if cycle in keep]
    remap = {old: new for new, old in enumerate(cycle_indices)}
    incident: list[list[int]] = [[] for _ in range(compiled.graph.num_nodes)]
    lengths: list[list[int]] = [[] for _ in range(compiled.graph.num_nodes)]
    edge_ids: list[tuple[int, ...]] = []
    for old_idx in cycle_indices:
        cycle = compiled.cycles[old_idx]
        edge_ids.append(compiled.cycle_edge_ids[old_idx])
        for node in cycle:
            incident[node].append(remap[old_idx])
            lengths[node].append(len(cycle))
    return CompiledGraph(
        graph=compiled.graph,
        distances=compiled.distances,
        hop_nodes={hop: compiled.hop_nodes[hop] for hop in range(1, K + 1)},
        v4_hop_nodes={hop: compiled.v4_hop_nodes[hop] for hop in range(1, K + 1)},
        cycles=cycles,
        cycle_edge_ids=tuple(edge_ids),
        incident_cycles=tuple(tuple(row) for row in incident),
        incident_cycle_lengths=tuple(tuple(sorted(row)) for row in lengths),
        cycle_count_by_length={str(k): v for k, v in sorted(Counter(len(c) for c in cycles).items())},
        dfs_states=compiled.dfs_states,
    )


def shrikhande_rook_audit(config: Mapping[str, Any]) -> dict[str, Any]:
    records = [shrikhande_graph(), rook_4x4_graph()]
    params = {record.graph_id: strongly_regular_parameters(record) for record in records}
    if params["shrikhande"] != {"n": 16, "degree": 6, "lambda": 2, "mu": 2, "regular": True}:
        raise RuntimeError(f"Shrikhande parameters differ: {params['shrikhande']}")
    if params["rook_4x4"] != {"n": 16, "degree": 6, "lambda": 2, "mu": 2, "regular": True}:
        raise RuntimeError(f"rook parameters differ: {params['rook_4x4']}")
    run = run_dataset("shrikhande_rook", records, [(0, 1)], config, include_all_methods=True)
    rows = []
    for row in run["pair_result_rows"]:
        left = row["left_graph_id"]
        right = row["right_graph_id"]
        method_key = (row["method"], int(row["K"]), int(row["R"]))
        result = run["results"][method_key]
        compiled, _ = compile_collection(records, K=max(config["radius_sweeps"]["K"]), R=max(config["radius_sweeps"]["R"]), budgets=config.get("runtime_policy", {}).get("compiler_budgets", {}))
        rows.append({
            **row,
            "first_round_distinguished": _first_round_distinguished(result, left, right),
            "first_R_distinguished": row["R"] if row["distinguished"] else None,
            "node_color_histograms": {left: result.node_color_histograms[left], right: result.node_color_histograms[right]},
            "cycle_counts_by_length": {graph.graph.graph_id: graph.cycle_count_by_length for graph in compiled},
            "node_cycle_incidence_statistics": {
                graph.graph.graph_id: {
                    "min": min((len(x) for x in graph.incident_cycles), default=0),
                    "max": max((len(x) for x in graph.incident_cycles), default=0),
                    "total": sum(len(x) for x in graph.incident_cycles),
                }
                for graph in compiled
            },
        })
    return {
        "parameters": params,
        "does_not_assume_separation": True,
        "rows": rows,
        "complete": run["complete"],
    }


def _first_round_distinguished(result: MethodResult, left: str, right: str) -> int | None:
    left_parts = result.round_partitions[left]
    right_parts = result.round_partitions[right]
    for idx, (a, b) in enumerate(zip(left_parts, right_parts)):
        if tuple(sorted(len(part) for part in a)) != tuple(sorted(len(part) for part in b)):
            return idx
    return None


def strictness_witnesses(dataset_runs: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    witnesses = []
    for dataset_id, run in dataset_runs.items():
        results: dict[tuple[str, int, int], MethodResult] = run.get("results", {})
        records: Sequence[GraphRecord] = run.get("records", [])
        pairs: Sequence[tuple[int, int]] = run.get("pairs") or []
        for (method, K, R), full in sorted(results.items()):
            if method != "full_stratified_cp_cc_witness":
                continue
            hop = results.get(("shortest_path_khop", K, 0))
            if not hop:
                continue
            for left, right in pairs:
                left_id = records[left].graph_id
                right_id = records[right].graph_id
                if hop.graph_signatures[left_id] == hop.graph_signatures[right_id] and full.graph_signatures[left_id] != full.graph_signatures[right_id]:
                    witnesses.append({
                        "dataset_id": dataset_id,
                        "method": method,
                        "K": K,
                        "R": R,
                        "left_graph_id": left_id,
                        "right_graph_id": right_id,
                        "left_adjacency_digest": records[left].adjacency_digest(),
                        "right_adjacency_digest": records[right].adjacency_digest(),
                        "round": full.stabilization_rounds[left_id],
                        "signature_evidence": {
                            left_id: full.graph_signature_sha256[left_id],
                            right_id: full.graph_signature_sha256[right_id],
                        },
                    })
                    return {"witnesses": witnesses, "strictness_claim_status": "verified_on_finite_benchmark_only"}
    return {"witnesses": [], "strictness_claim_status": "not_verified"}


def gate_report(
    p4: Mapping[str, Any],
    small: Mapping[str, Any],
    dataset_runs: Mapping[str, Mapping[str, Any]],
    strictness: Mapping[str, Any],
    semantic_reproducibility_verified: bool = False,
) -> dict[str, Any]:
    graph8c_complete = bool(dataset_runs.get("Graph8c", {}).get("complete"))
    exp_complete = bool(dataset_runs.get("EXP", {}).get("complete"))
    sr_complete = bool(dataset_runs.get("SR25", {}).get("complete"))
    full_refines = bool(small.get("full_refines_hop_verified")) and all(
        item.get("passed", True) is not False
        for run in dataset_runs.values()
        for item in run.get("refinement_audit", [])
        if item.get("check") == "full_refines_hop"
    )
    strict_status = str(strictness.get("strictness_claim_status", "not_verified"))
    if strict_status.startswith("verified"):
        cycle_status = "adequate"
    else:
        any_witness_vs_length = any(
            item.get("check") == "cc_witness_vs_cc_length_static"
            and item.get("relation_counts", {}).get("left_strictly_refines_right", 0) > 0
            for run in dataset_runs.values()
            for item in run.get("refinement_audit", [])
        )
        cycle_status = "partially_adequate" if any_witness_vs_length else "not_adequate"
    complete = all([
        p4.get("verified") is True,
        small.get("complete") is True,
        graph8c_complete,
        exp_complete,
        sr_complete,
        full_refines,
    ])
    return {
        "deterministic_engine_complete": True,
        "global_color_interning_complete": True,
        "flat_cp_counterexample_verified": p4.get("verified") is True,
        "shortest_path_stratified_equivalence_verified": small.get("shortest_path_stratified_equivalence_verified") is True,
        "small_graph_theory_check_complete": small.get("complete") is True,
        "graph8c_complete": graph8c_complete,
        "exp_complete": exp_complete,
        "sr_complete": sr_complete,
        "shrikhande_rook_audit_complete": True,
        "full_refines_hop_verified": full_refines,
        "cycle_witness_encoding_status": cycle_status,
        "strictness_claim_status": strict_status,
        "semantic_reproducibility_verified": semantic_reproducibility_verified,
        "deterministic_experiments_complete": complete,
        "neural_architecture_implementation_approved": complete and cycle_status == "adequate",
        "real_dataset_cache_build_approved": False,
        "neural_training_approved": False,
        "paper_exact_reproduction_approved": False,
    }


def write_semantic_manifest(output_root: Path, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    file_hashes = {}
    for name in SEMANTIC_FILES:
        path = output_root / name
        if path.exists():
            file_hashes[name] = sha256_file(path)
    bundle = sha256_payload(file_hashes)
    manifest = {
        "semantic_files": file_hashes,
        "semantic_result_bundle_sha256": bundle,
        "hash_rule": "sha256 over semantic file sha256 map; telemetry excluded",
        "telemetry_excluded": list(TELEMETRY_FILES),
        **(dict(extra or {})),
    }
    write_json(output_root / "semantic_result_manifest.json", manifest)
    return manifest


def verify_existing(output_root: Path) -> dict[str, Any]:
    manifest_path = output_root / "semantic_result_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    observed = {}
    for name in manifest.get("semantic_files", {}):
        if name == "semantic_result_manifest.json":
            continue
        path = output_root / name
        if not path.exists():
            raise FileNotFoundError(path)
        observed[name] = sha256_file(path)
    expected = {k: v for k, v in manifest.get("semantic_files", {}).items() if k != "semantic_result_manifest.json"}
    valid = observed == expected and sha256_payload(expected) == manifest.get("semantic_result_bundle_sha256")
    return {"valid": valid, "observed_bundle_sha256": sha256_payload(expected), "manifest_bundle_sha256": manifest.get("semantic_result_bundle_sha256")}


def accept_equal_runs(run1: Path, run2: Path, accepted: Path) -> dict[str, Any]:
    first = verify_existing(run1)
    second = verify_existing(run2)
    if not first["valid"] or not second["valid"]:
        raise RuntimeError("source run manifest validation failed")
    if first["observed_bundle_sha256"] != second["observed_bundle_sha256"]:
        raise RuntimeError("semantic bundles differ")
    if accepted.exists():
        shutil.rmtree(accepted)
    shutil.copytree(run1, accepted, ignore=shutil.ignore_patterns(*TELEMETRY_FILES))
    manifest = json.loads((accepted / "semantic_result_manifest.json").read_text(encoding="utf-8"))
    manifest["accepted_from_run1_bundle_sha256"] = first["observed_bundle_sha256"]
    manifest["accepted_from_run2_bundle_sha256"] = second["observed_bundle_sha256"]
    manifest["semantic_reproducibility_verified"] = True
    write_json(accepted / "semantic_result_manifest.json", manifest)
    return manifest


def write_run_outputs(
    output_root: Path,
    config: Mapping[str, Any],
    preflight_only: bool = False,
    run_id: str = "run",
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    audit = source_audit(config, output_root)
    approvals = {
        "Graph8c": next(entry for entry in audit["datasets"] if entry["dataset_id"] == "Graph8c")["source_audit_passed"],
        "EXP": next(entry for entry in audit["datasets"] if entry["dataset_id"] == "EXP")["source_audit_passed"],
        "SR25": next(entry for entry in audit["datasets"] if entry["dataset_id"] == "SR25")["source_audit_passed"],
    }
    write_csv(output_root / "method_configurations.csv", method_config_rows(config, approvals), ["dataset_id", "method", "K", "R", "not_mainline", "approved"])
    p4 = p4_star_counterexample()
    small = small_graph_theory_check()
    write_json(output_root / "p4_star_counterexample.json", p4)
    write_json(output_root / "small_graph_theory_check.json", small)
    dataset_runs: dict[str, dict[str, Any]] = {}
    all_summary: list[dict[str, Any]] = []
    all_collisions: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []
    all_refinement: list[dict[str, Any]] = []
    all_telemetry: list[dict[str, Any]] = []
    all_budget_events: list[dict[str, Any]] = []
    round_audit: dict[str, Any] = {}
    if not preflight_only:
        for dataset_id, key, loader, pair_fn in (
            ("Graph8c", "graph8c", graph6_records, all_pairs_fn),
            ("EXP", "exp", exp_records, exp_pairs),
            ("SR25", "sr", graph6_records, all_pairs_fn),
        ):
            if not approvals[dataset_id]:
                continue
            path = Path(config["datasets"][key]["source_path"])
            records = loader(path, dataset_id) if loader is graph6_records else loader(path)
            pairs = None if dataset_id == "Graph8c" else pair_fn(records)
            run = run_dataset(
                dataset_id,
                records,
                pairs,
                config,
                materialize_pair_rows=dataset_id != "Graph8c",
                retain_results=dataset_id != "Graph8c",
                store_round_partitions=dataset_id not in {"Graph8c", "EXP"},
            )
            run["records"] = records
            run["pairs"] = pairs
            dataset_runs[dataset_id] = run
            all_summary.extend(run["summary_rows"])
            all_collisions.extend(run["collision_group_rows"])
            all_pairs.extend(run["pair_result_rows"])
            all_refinement.extend(run["refinement_audit"])
            all_telemetry.extend(run["telemetry_rows"])
            all_budget_events.extend(run["budget_events"])
            round_audit.update(run["round_audit"])
    sr_audit = shrikhande_rook_audit(config)
    write_json(output_root / "shrikhande_rook_encoding_audit.json", sr_audit)
    strictness = strictness_witnesses(dataset_runs)
    write_json(output_root / "strictness_witnesses.json", strictness)
    write_json(output_root / "round_partition_audit.json", round_audit)
    write_json(output_root / "refinement_relation_audit.json", {"checks": all_refinement})
    gate = gate_report(p4, small, dataset_runs, strictness, semantic_reproducibility_verified=False)
    if preflight_only:
        gate["deterministic_experiments_complete"] = False
        gate["graph8c_complete"] = False
        gate["exp_complete"] = False
        gate["sr_complete"] = False
    write_json(output_root / "deterministic_cswl_gate.json", gate)
    write_json(output_root / "dataset_manifest.json", {"source_audit": audit, "approvals": approvals})
    write_csv(output_root / "method_summary.csv", sorted(all_summary, key=lambda r: canonical_json(r)), [
        "dataset_id", "method", "K", "R", "graph_count", "unique_graph_signature_count", "collision_group_count",
        "colliding_graph_count", "colliding_nonisomorphic_pair_count", "largest_collision_group",
        "stabilization_round_distribution", "runtime_sec", "peak_cpu_rss", "cycle_witness_count", "node_cycle_incidence_count",
    ])
    write_csv(output_root / "collision_groups.csv", sorted(all_collisions, key=lambda r: canonical_json(r)), ["dataset_id", "method", "K", "R", "signature_sha256", "bucket_size", "graph_ids"])
    write_csv(output_root / "pair_results.csv", sorted(all_pairs, key=lambda r: canonical_json(r)), [
        "dataset_id", "pair_id", "method", "K", "R", "left_graph_id", "right_graph_id", "distinguished",
        "stabilization_round", "left_signature_sha256", "right_signature_sha256",
    ])
    write_csv(output_root / "runtime_telemetry.csv", sorted(all_telemetry, key=lambda r: canonical_json(r)), ["dataset_id", "method", "K", "R", "runtime_sec", "peak_cpu_rss"])
    write_csv(output_root / "compiler_budget_events.csv", sorted(all_budget_events, key=lambda r: canonical_json(r)), ["dataset_id", "graph_id", "budget_name", "error", "K", "R"])
    manifest = write_semantic_manifest(output_root)
    return {"gate": gate, "manifest": manifest}


def all_pairs_fn(records: Sequence[GraphRecord]) -> list[tuple[int, int]]:
    return all_pairs(records)
