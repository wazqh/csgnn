from __future__ import annotations

import csv
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import networkx as nx
import torch

Pair = Tuple[int, int]

STATS_FIELDS = [
    "dataset",
    "graph_id",
    "num_nodes",
    "num_edges",
    "num_cp",
    "num_cc",
    "num_cycles_all",
    "num_chord_edges",
    "preprocess_time_sec",
    "cycle_enum_backend",
    "path_enum_backend",
    "cycle_length_bound",
    "path_length_bound",
    "num_cp_support_edges",
    "num_cc_support_edges",
    "num_chordless_cycles",
    "num_chordless_path_instances",
    "num_chordless_path_endpoint_hop_supports",
    "cycle_enum_time_sec",
    "path_enum_time_sec",
    "cache_hit",
    "cache_miss",
    "cache_path",
]

PATH_ENUM_BACKENDS = {"all_simple_paths_filter", "chordless_dfs_pruned"}
CYCLE_ENUM_BACKEND = "networkx_chordless_cycles"
DEFAULT_PATH_ENUM_BACKEND = "chordless_dfs_pruned"


def _as_integer_graph(graph: nx.Graph) -> nx.Graph:
    if set(graph.nodes()) == set(range(graph.number_of_nodes())):
        return graph.copy()
    return nx.convert_node_labels_to_integers(graph, ordering="sorted")


def _tensor_from_pairs(pairs: Iterable[Pair]) -> torch.Tensor:
    ordered = sorted(set((int(u), int(v)) for u, v in pairs if u != v))
    if not ordered:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(ordered, dtype=torch.long).t().contiguous()


def original_edge_index(graph: nx.Graph) -> torch.Tensor:
    pairs: List[Pair] = []
    if graph.is_directed():
        pairs.extend((int(u), int(v)) for u, v in graph.edges())
    else:
        for u, v in graph.edges():
            pairs.append((int(u), int(v)))
            pairs.append((int(v), int(u)))
    return _tensor_from_pairs(pairs)


def _is_chordless_path(graph: nx.Graph, path: Sequence[int]) -> bool:
    path_edges = {frozenset((path[i], path[i + 1])) for i in range(len(path) - 1)}
    for i, u in enumerate(path):
        for v in path[i + 1:]:
            edge = frozenset((u, v))
            if graph.has_edge(u, v) and edge not in path_edges:
                return False
    return True


def _path_result(supports: Dict[int, Set[Pair]], path_instances: int, elapsed: float) -> tuple[Dict[int, torch.Tensor], dict]:
    tensors = {hop: _tensor_from_pairs(pairs) for hop, pairs in supports.items()}
    support_edges = sum(int(edges.size(1)) for edges in tensors.values())
    return tensors, {
        "num_chordless_path_instances": int(path_instances),
        "num_chordless_path_endpoint_hop_supports": int(support_edges),
        "path_enum_time_sec": float(elapsed),
    }


def _chordless_paths_all_simple_paths_filter(graph: nx.Graph, k: int) -> tuple[Dict[int, torch.Tensor], dict]:
    start = time.perf_counter()
    supports: Dict[int, Set[Pair]] = {hop: set() for hop in range(1, k + 1)}
    path_instances = 0
    nodes = list(graph.nodes())
    for i, source in enumerate(nodes):
        for target in nodes[i + 1:]:
            for path in nx.all_simple_paths(graph, source, target, cutoff=k):
                hop = len(path) - 1
                if 1 <= hop <= k and _is_chordless_path(graph, path):
                    path_instances += 1
                    supports[hop].add((int(source), int(target)))
                    supports[hop].add((int(target), int(source)))
    return _path_result(supports, path_instances, time.perf_counter() - start)


def _can_extend_chordless(graph: nx.Graph, path: Sequence[int], candidate: int) -> bool:
    if candidate in path:
        return False
    return not any(graph.has_edge(candidate, earlier) for earlier in path[:-1])


def _chordless_paths_dfs_pruned(graph: nx.Graph, k: int) -> tuple[Dict[int, torch.Tensor], dict]:
    start = time.perf_counter()
    supports: Dict[int, Set[Pair]] = {hop: set() for hop in range(1, k + 1)}
    path_instances = 0
    nodes = list(graph.nodes())
    node_order = {node: idx for idx, node in enumerate(nodes)}
    adjacency = {node: sorted(graph.neighbors(node), key=lambda item: node_order.get(item, item)) for node in nodes}

    for source in nodes:
        stack: list[list[int]] = [[source]]
        while stack:
            path = stack.pop()
            current = path[-1]
            hop = len(path) - 1
            if hop >= 1 and node_order[current] > node_order[source]:
                path_instances += 1
                supports[hop].add((int(source), int(current)))
                supports[hop].add((int(current), int(source)))
            if hop >= k:
                continue
            for candidate in reversed(adjacency[current]):
                if _can_extend_chordless(graph, path, candidate):
                    stack.append(path + [candidate])
    return _path_result(supports, path_instances, time.perf_counter() - start)


def chordless_path_edges_by_hop(
    graph: nx.Graph,
    k: int,
    path_enum_backend: str = DEFAULT_PATH_ENUM_BACKEND,
) -> Dict[int, torch.Tensor]:
    edges_by_hop, _ = chordless_path_edges_by_hop_with_stats(graph, k, path_enum_backend)
    return edges_by_hop


def chordless_path_edges_by_hop_with_stats(
    graph: nx.Graph,
    k: int,
    path_enum_backend: str = DEFAULT_PATH_ENUM_BACKEND,
) -> tuple[Dict[int, torch.Tensor], dict]:
    if path_enum_backend == "all_simple_paths_filter":
        return _chordless_paths_all_simple_paths_filter(graph, k)
    if path_enum_backend == "chordless_dfs_pruned":
        return _chordless_paths_dfs_pruned(graph, k)
    raise ValueError(f"Unsupported path_enum_backend: {path_enum_backend}. Expected one of {sorted(PATH_ENUM_BACKENDS)}")


def _bounded_chordless_cycles(graph: nx.Graph, k: int) -> tuple[List[List[int]], float]:
    length_bound = max(3, 2 * k)
    start = time.perf_counter()
    cycles = [list(cycle) for cycle in nx.chordless_cycles(graph, length_bound)]
    return cycles, time.perf_counter() - start


def _bounded_simple_cycles(graph: nx.Graph, k: int) -> List[List[int]]:
    length_bound = max(3, 2 * k)
    return [list(cycle) for cycle in nx.simple_cycles(graph, length_bound=length_bound)]


def cycle_pair_support(cycles: Sequence[Sequence[int]]) -> torch.Tensor:
    pairs: Set[Pair] = set()
    for cycle in cycles:
        for i, u in enumerate(cycle):
            for v in cycle[i + 1:]:
                pairs.add((int(u), int(v)))
                pairs.add((int(v), int(u)))
    return _tensor_from_pairs(pairs)


def chord_edges_from_cycles(graph: nx.Graph, cycles: Sequence[Sequence[int]]) -> Set[Pair]:
    chord_edges: Set[Pair] = set()
    for cycle in cycles:
        n = len(cycle)
        cycle_edges = {
            frozenset((cycle[i], cycle[(i + 1) % n]))
            for i in range(n)
        }
        for i, u in enumerate(cycle):
            for v in cycle[i + 1:]:
                edge = frozenset((u, v))
                if graph.has_edge(u, v) and edge not in cycle_edges:
                    chord_edges.add(tuple(sorted((int(u), int(v)))))
    return chord_edges


def preprocess_graph(
    graph: nx.Graph,
    k: int,
    path_enum_backend: str = DEFAULT_PATH_ENUM_BACKEND,
    cycle_enum_backend: str = CYCLE_ENUM_BACKEND,
) -> dict:
    start = time.perf_counter()
    graph = _as_integer_graph(graph)
    if cycle_enum_backend != CYCLE_ENUM_BACKEND:
        raise ValueError(f"Unsupported cycle_enum_backend: {cycle_enum_backend}")
    cycle_length_bound = max(3, 2 * k)
    path_length_bound = k

    cp_edges_by_hop, path_stats = chordless_path_edges_by_hop_with_stats(graph, k, path_enum_backend)
    chordless_cycles, cycle_enum_time = _bounded_chordless_cycles(graph, k)
    all_cycles = _bounded_simple_cycles(graph, k)
    cc_membership = cycle_pair_support(chordless_cycles)
    chord_edges = chord_edges_from_cycles(graph, all_cycles)
    preprocess_time = time.perf_counter() - start

    num_cp = sum(int(edges.size(1)) for edges in cp_edges_by_hop.values())
    num_cc = int(cc_membership.size(1))

    return {
        "edge_index": original_edge_index(graph),
        "cp_edges_by_hop": cp_edges_by_hop,
        "cc_membership": cc_membership,
        "num_cp": num_cp,
        "num_cc": num_cc,
        "num_cycles_all": len(all_cycles),
        "num_chord_edges": len(chord_edges),
        "preprocess_time": preprocess_time,
        "preprocess_time_sec": preprocess_time,
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "cycle_enum_backend": cycle_enum_backend,
        "path_enum_backend": path_enum_backend,
        "cycle_length_bound": cycle_length_bound,
        "path_length_bound": path_length_bound,
        "num_cp_support_edges": num_cp,
        "num_cc_support_edges": num_cc,
        "num_chordless_cycles": len(chordless_cycles),
        "num_chordless_path_instances": path_stats["num_chordless_path_instances"],
        "num_chordless_path_endpoint_hop_supports": path_stats["num_chordless_path_endpoint_hop_supports"],
        "cycle_enum_time_sec": cycle_enum_time,
        "path_enum_time_sec": path_stats["path_enum_time_sec"],
        "cache_hit": 0,
        "cache_miss": 1,
        "chord_edges": sorted(chord_edges),
        "all_cycles": all_cycles,
        "chordless_cycles": chordless_cycles,
        "loaded_from_cache": False,
    }


def _read_stats(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_stats(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=STATS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _upsert_stats(path: Path, row: dict) -> None:
    rows = _read_stats(path)
    rows = [
        old for old in rows
        if not (old["dataset"] == row["dataset"] and old["graph_id"] == row["graph_id"])
    ]
    rows.append(row)
    _write_stats(path, rows)


def _stats_row(dataset: str, graph_id: str, payload: dict, cache_path: Path) -> dict:
    return {
        "dataset": dataset,
        "graph_id": graph_id,
        "num_nodes": payload["num_nodes"],
        "num_edges": payload["num_edges"],
        "num_cp": payload["num_cp"],
        "num_cc": payload["num_cc"],
        "num_cycles_all": payload["num_cycles_all"],
        "num_chord_edges": payload["num_chord_edges"],
        "preprocess_time_sec": f"{payload['preprocess_time']:.6f}",
        "cycle_enum_backend": payload.get("cycle_enum_backend", CYCLE_ENUM_BACKEND),
        "path_enum_backend": payload.get("path_enum_backend", DEFAULT_PATH_ENUM_BACKEND),
        "cycle_length_bound": payload.get("cycle_length_bound", ""),
        "path_length_bound": payload.get("path_length_bound", ""),
        "num_cp_support_edges": payload.get("num_cp_support_edges", payload["num_cp"]),
        "num_cc_support_edges": payload.get("num_cc_support_edges", payload["num_cc"]),
        "num_chordless_cycles": payload.get("num_chordless_cycles", ""),
        "num_chordless_path_instances": payload.get("num_chordless_path_instances", ""),
        "num_chordless_path_endpoint_hop_supports": payload.get("num_chordless_path_endpoint_hop_supports", payload["num_cp"]),
        "cycle_enum_time_sec": f"{float(payload.get('cycle_enum_time_sec', 0.0)):.6f}",
        "path_enum_time_sec": f"{float(payload.get('path_enum_time_sec', 0.0)):.6f}",
        "cache_hit": payload.get("cache_hit", 0),
        "cache_miss": payload.get("cache_miss", 1),
        "cache_path": str(cache_path),
    }


def _safe_slug(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value))


def preprocessing_cache_subdir(
    k: int,
    use_cp: bool = True,
    use_cc: bool = True,
    cycle_enum_backend: str = CYCLE_ENUM_BACKEND,
    path_enum_backend: str = DEFAULT_PATH_ENUM_BACKEND,
    cycle_length_bound: int | None = None,
    path_length_bound: int | None = None,
) -> str:
    cycle_length_bound = max(3, 2 * k) if cycle_length_bound is None else cycle_length_bound
    path_length_bound = k if path_length_bound is None else path_length_bound
    return (
        f"k{k}_cp{int(use_cp)}_cc{int(use_cc)}"
        f"_cycle-{_safe_slug(cycle_enum_backend)}"
        f"_path-{_safe_slug(path_enum_backend)}"
        f"_clb{cycle_length_bound}_plb{path_length_bound}"
    )


def load_or_preprocess_graph(
    graph: nx.Graph,
    dataset: str,
    graph_id: str,
    k: int,
    cache_root: Path | str = Path("data") / "processed_chordless",
    stats_root: Path | str = Path("results") / "preprocess_stats",
    use_cp: bool = True,
    use_cc: bool = True,
    cycle_enum_backend: str = CYCLE_ENUM_BACKEND,
    path_enum_backend: str = DEFAULT_PATH_ENUM_BACKEND,
) -> dict:
    cache_root = Path(cache_root)
    stats_root = Path(stats_root)
    cycle_length_bound = max(3, 2 * k)
    path_length_bound = k
    cache_subdir = preprocessing_cache_subdir(
        k=k,
        use_cp=use_cp,
        use_cc=use_cc,
        cycle_enum_backend=cycle_enum_backend,
        path_enum_backend=path_enum_backend,
        cycle_length_bound=cycle_length_bound,
        path_length_bound=path_length_bound,
    )
    cache_path = cache_root / dataset / cache_subdir / f"{graph_id}.pt"
    stats_path = stats_root / f"{dataset}_{cache_subdir}.csv"

    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        payload["loaded_from_cache"] = True
        payload["cache_path"] = str(cache_path)
        payload["cache_hit"] = 1
        payload["cache_miss"] = 0
        return payload

    payload = preprocess_graph(
        graph,
        k,
        path_enum_backend=path_enum_backend,
        cycle_enum_backend=cycle_enum_backend,
    )
    payload["cache_path"] = str(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    _upsert_stats(stats_path, _stats_row(dataset, graph_id, payload, cache_path))
    return payload
