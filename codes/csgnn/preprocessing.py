from __future__ import annotations

import csv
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
    "cache_path",
]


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


def chordless_path_edges_by_hop(graph: nx.Graph, k: int) -> Dict[int, torch.Tensor]:
    supports: Dict[int, Set[Pair]] = {hop: set() for hop in range(1, k + 1)}
    nodes = list(graph.nodes())
    for i, source in enumerate(nodes):
        for target in nodes[i + 1:]:
            for path in nx.all_simple_paths(graph, source, target, cutoff=k):
                hop = len(path) - 1
                if 1 <= hop <= k and _is_chordless_path(graph, path):
                    supports[hop].add((int(source), int(target)))
                    supports[hop].add((int(target), int(source)))
    return {hop: _tensor_from_pairs(pairs) for hop, pairs in supports.items()}


def _bounded_chordless_cycles(graph: nx.Graph, k: int) -> List[List[int]]:
    length_bound = max(3, 2 * k)
    return [list(cycle) for cycle in nx.chordless_cycles(graph, length_bound)]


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


def preprocess_graph(graph: nx.Graph, k: int) -> dict:
    start = time.perf_counter()
    graph = _as_integer_graph(graph)

    cp_edges_by_hop = chordless_path_edges_by_hop(graph, k)
    chordless_cycles = _bounded_chordless_cycles(graph, k)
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
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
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
        "cache_path": str(cache_path),
    }


def load_or_preprocess_graph(
    graph: nx.Graph,
    dataset: str,
    graph_id: str,
    k: int,
    cache_root: Path | str = Path("data") / "processed_chordless",
    stats_root: Path | str = Path("results") / "preprocess_stats",
) -> dict:
    cache_root = Path(cache_root)
    stats_root = Path(stats_root)
    cache_path = cache_root / dataset / f"k{k}" / f"{graph_id}.pt"
    stats_path = stats_root / f"{dataset}_k{k}.csv"

    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        payload["loaded_from_cache"] = True
        payload["cache_path"] = str(cache_path)
        return payload

    payload = preprocess_graph(graph, k)
    payload["cache_path"] = str(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    _upsert_stats(stats_path, _stats_row(dataset, graph_id, payload, cache_path))
    return payload
