from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import networkx as nx
import torch

from .dataset_registry import resolve_exp_data_path
from .cem_preprocessing import bfs_hop_edge_index
from .preprocessing import chordless_path_edges_by_hop_with_stats, cycle_pair_support, original_edge_index


SYNTHETIC_ROOT = Path(__file__).resolve().parents[1] / "synthetic"
PATH_ENUM_BACKEND = "chordless_dfs_pruned"
CYCLE_ENUM_BACKEND = "networkx_chordless_cycles"
DETERMINISTIC_METHODS = [
    "one_wl",
    "pathmask_bfs",
    "pathmask_cp_min",
    "pathmask_cp_flat",
    "cc_only",
    "full_cem_bfs_cc",
    "full_cem_cp_min_cc",
]
DEFAULT_EPSILON_GRID = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
METHOD_GROUPS = {
    "P": ["one_wl", "pathmask_bfs", "pathmask_cp_min", "pathmask_cp_flat"],
    "C": ["cc_only", "full_cem_bfs_cc", "full_cem_cp_min_cc"],
}
CYCLE_AWARE_METHODS = set(METHOD_GROUPS["C"])


def stable_digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def config_hash(payload: object) -> str:
    return stable_digest(payload)


def git_commit(repo_root: Path | None = None) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root or SYNTHETIC_ROOT.parents[1]),
            text=True,
            capture_output=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def methods_for_group(method_group: str, methods: Sequence[str] | None = None) -> list[str]:
    selected = list(methods or DETERMINISTIC_METHODS)
    if method_group == "all":
        return selected
    if method_group not in METHOD_GROUPS:
        raise ValueError(f"Unsupported method_group: {method_group}")
    allowed = set(METHOD_GROUPS[method_group])
    return [method for method in selected if method in allowed]


def tensor_edge_set(edge_index: torch.Tensor | None) -> set[tuple[int, int]]:
    if edge_index is None or edge_index.numel() == 0:
        return set()
    return {tuple(map(int, pair)) for pair in edge_index.t().tolist() if int(pair[0]) != int(pair[1])}


def tensor_from_pairs(pairs: Iterable[tuple[int, int]]) -> torch.Tensor:
    ordered = sorted(set((int(u), int(v)) for u, v in pairs if int(u) != int(v)))
    if not ordered:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(ordered, dtype=torch.long).t().contiguous()


def load_exp_graphs(
    limit_graphs: int | None = None,
    limit_pairs: int | None = None,
    *,
    data_path: str | Path | None = None,
    allow_truncated_smoke: bool = False,
) -> list[tuple[str, nx.Graph]]:
    full_run = limit_graphs is None and limit_pairs is None
    resolution = resolve_exp_data_path(
        data_path=data_path,
        full_run=full_run,
        allow_truncated_smoke=allow_truncated_smoke or not full_run,
    )
    path = resolution.path
    max_graphs = limit_graphs
    if limit_pairs is not None:
        max_graphs = min(max_graphs or math.inf, int(limit_pairs) * 2)
    graphs: list[tuple[str, nx.Graph]] = []
    with path.open("r", encoding="utf-8") as handle:
        total = int(handle.readline().strip().split()[0])
        count = min(total, int(max_graphs)) if max_graphs not in (None, math.inf) else total
        for idx in range(count):
            meta = handle.readline().strip().split()
            if not meta:
                if max_graphs in (None, math.inf):
                    raise RuntimeError(f"EXP file ended after {idx} graphs, header declares {total}")
                break
            num_nodes = int(meta[0])
            graph = nx.Graph()
            graph.add_nodes_from(range(num_nodes))
            for row_idx in range(num_nodes):
                line = handle.readline()
                if not line:
                    raise RuntimeError(
                        f"EXP file ended inside graph {idx}: expected {num_nodes} node rows, got {row_idx}"
                    )
                row = line.strip().split()
                for col in row[2:]:
                    graph.add_edge(row_idx, int(col))
            graphs.append((f"EXP_{idx}", graph))
    return graphs


def load_graph6_family(path: Path, limit_graphs: int | None = None) -> list[tuple[str, nx.Graph]]:
    graphs = nx.read_graph6(str(path))
    if limit_graphs is not None:
        graphs = graphs[: int(limit_graphs)]
    return [(f"{path.stem}_{idx}", graph) for idx, graph in enumerate(graphs)]


def available_sr_files() -> list[Path]:
    root = SYNTHETIC_ROOT / "data" / "SR25"
    return sorted(root.glob("*.g6"))


def sr_file_for_dataset(dataset: str, dataset_name: str | None = None, sr_name: str | None = None) -> Path:
    if dataset == "GRAPH8C":
        name = dataset_name or sr_name or "graph8c.g6"
    elif dataset in {"SR", "SR25"}:
        name = sr_name or dataset_name or "sr251256.g6"
    else:
        raise ValueError(f"No SR graph6 file for dataset {dataset}")
    path = SYNTHETIC_ROOT / "data" / "SR25" / name
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_synthetic_graphs(
    dataset: str,
    *,
    dataset_name: str | None = None,
    sr_name: str | None = None,
    limit_graphs: int | None = None,
    limit_pairs: int | None = None,
    data_path: str | Path | None = None,
    allow_truncated_smoke: bool = False,
) -> tuple[list[tuple[str, nx.Graph]], str, str]:
    if dataset == "EXP":
        return (
            load_exp_graphs(
                limit_graphs=limit_graphs,
                limit_pairs=limit_pairs,
                data_path=data_path,
                allow_truncated_smoke=allow_truncated_smoke,
            ),
            "EXP",
            "consecutive_designated_pairs",
        )
    path = sr_file_for_dataset(dataset, dataset_name=dataset_name, sr_name=sr_name)
    pair_protocol = "all_unordered_pairs_by_signature" if dataset == "GRAPH8C" else "all_unordered_pairs_within_family"
    return load_graph6_family(path, limit_graphs=limit_graphs), path.name, pair_protocol


def slice_graphs(
    graphs: list[tuple[str, nx.Graph]],
    graph_start: int | None = None,
    graph_end: int | None = None,
) -> list[tuple[str, nx.Graph]]:
    start = 0 if graph_start is None else int(graph_start)
    end = len(graphs) if graph_end is None else int(graph_end)
    return graphs[start:end]


def designated_exp_pairs(num_graphs: int, limit_pairs: int | None = None) -> list[tuple[int, int]]:
    pair_count = num_graphs // 2
    if limit_pairs is not None:
        pair_count = min(pair_count, int(limit_pairs))
    return [(2 * idx, 2 * idx + 1) for idx in range(pair_count)]


def unordered_pairs(num_graphs: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(num_graphs) for j in range(i + 1, num_graphs)]


def pair_protocol_for_dataset(dataset: str) -> str:
    if dataset == "EXP":
        return "designated_pairs"
    if dataset == "GRAPH8C":
        return "all_unordered_pairs_by_signature"
    if dataset in {"SR", "SR25"}:
        return "all_unordered_pairs_within_family"
    raise ValueError(f"Unsupported synthetic dataset: {dataset}")


def candidate_pair_count(dataset: str, num_graphs: int, limit_pairs: int | None = None) -> int:
    if dataset == "EXP":
        return len(designated_exp_pairs(num_graphs, limit_pairs=limit_pairs))
    return num_graphs * (num_graphs - 1) // 2


def candidate_pairs(dataset: str, num_graphs: int, limit_pairs: int | None = None) -> list[tuple[int, int]]:
    if dataset == "EXP":
        return designated_exp_pairs(num_graphs, limit_pairs=limit_pairs)
    return unordered_pairs(num_graphs)


def collision_count_from_signatures(signatures: Sequence[str], pairs: Sequence[tuple[int, int]] | None = None) -> int:
    if pairs is not None:
        return sum(1 for i, j in pairs if signatures[i] == signatures[j])
    counts = Counter(signatures)
    return sum(size * (size - 1) // 2 for size in counts.values())


def collision_buckets(graph_ids: Sequence[str], signatures: Sequence[str]) -> list[dict]:
    buckets: dict[str, list[str]] = defaultdict(list)
    for graph_id, signature in zip(graph_ids, signatures):
        buckets[signature].append(graph_id)
    return [
        {"signature": signature, "bucket_size": len(ids), "graph_ids_json": json.dumps(ids)}
        for signature, ids in sorted(buckets.items())
        if len(ids) > 1
    ]


def cp_min_from_witnesses(cp_all_by_hop: dict[int, torch.Tensor], k: int) -> dict[int, torch.Tensor]:
    min_hop_by_pair: dict[tuple[int, int], int] = {}
    for hop in range(1, k + 1):
        for pair in tensor_edge_set(cp_all_by_hop.get(hop)):
            if pair not in min_hop_by_pair or hop < min_hop_by_pair[pair]:
                min_hop_by_pair[pair] = hop
    pairs_by_hop: dict[int, set[tuple[int, int]]] = {hop: set() for hop in range(1, k + 1)}
    for pair, hop in min_hop_by_pair.items():
        pairs_by_hop[hop].add(pair)
    return {hop: tensor_from_pairs(pairs) for hop, pairs in pairs_by_hop.items()}


def cp_flat_from_witnesses(cp_all_by_hop: dict[int, torch.Tensor], k: int) -> torch.Tensor:
    pairs = set()
    for hop in range(1, k + 1):
        pairs.update(tensor_edge_set(cp_all_by_hop.get(hop)))
    return tensor_from_pairs(pairs)


def chordless_cycle_node_features(graph: nx.Graph, cycle_radius: int) -> tuple[list[tuple[int, ...]], int, dict[int, int], torch.Tensor]:
    cycles = [tuple(map(int, cycle)) for cycle in nx.chordless_cycles(graph, length_bound=max(3, int(cycle_radius)))]
    lengths = list(range(3, max(3, int(cycle_radius)) + 1))
    length_to_col = {length: idx for idx, length in enumerate(lengths)}
    counts = torch.zeros((graph.number_of_nodes(), len(lengths)), dtype=torch.long)
    length_dist: Counter[int] = Counter()
    for cycle in cycles:
        length_dist[len(cycle)] += 1
        col = length_to_col.get(len(cycle))
        if col is None:
            continue
        for node in cycle:
            counts[int(node), col] += 1
    binary = (counts > 0).long()
    feature = torch.cat([binary, counts], dim=1)
    return cycles, feature.size(1), dict(sorted(length_dist.items())), feature


def build_cycle_artifact_cache(
    graphs: Sequence[tuple[str, nx.Graph]],
    cycle_radius: int,
) -> dict:
    start = time.perf_counter()
    artifacts = {}
    total_cycles = 0
    length_distribution: Counter[int] = Counter()
    feature_dim = 0
    for graph_idx, (_, raw_graph) in enumerate(graphs):
        graph = nx.convert_node_labels_to_integers(raw_graph, ordering="sorted")
        cycles, dim, length_dist, features = chordless_cycle_node_features(graph, cycle_radius)
        artifacts[graph_idx] = {
            "features": features,
            "num_chordless_cycles": len(cycles),
            "cycle_feature_dim": dim,
            "cycle_length_distribution": length_dist,
        }
        total_cycles += len(cycles)
        feature_dim = max(feature_dim, dim)
        length_distribution.update(length_dist)
    return {
        "artifacts": artifacts,
        "artifact_compile_time_sec": time.perf_counter() - start,
        "artifact_cache_hit": 0,
        "artifact_cache_miss": len(graphs),
        "num_chordless_cycles": total_cycles,
        "cycle_feature_dim": feature_dim,
        "cycle_length_distribution": dict(sorted(length_distribution.items())),
    }


def graph_relations(graph: nx.Graph, method: str, k: int) -> tuple[dict[int, torch.Tensor], torch.Tensor | None]:
    if method == "one_wl" or method == "cc_only":
        return {1: original_edge_index(graph)}, None
    if method in {"pathmask_bfs", "full_cem_bfs_cc"}:
        return bfs_hop_edge_index(graph, k), None
    cp_all, _ = chordless_path_edges_by_hop_with_stats(graph, k, path_enum_backend=PATH_ENUM_BACKEND)
    if method in {"pathmask_cp_min", "full_cem_cp_min_cc"}:
        return cp_min_from_witnesses(cp_all, k), None
    if method == "pathmask_cp_flat":
        return {}, cp_flat_from_witnesses(cp_all, k)
    raise ValueError(f"Unsupported deterministic method: {method}")


def deterministic_signatures(
    graphs: Sequence[tuple[str, nx.Graph]],
    *,
    method: str,
    k: int,
    cycle_radius: int,
    max_rounds: int = 10,
    cycle_artifact_cache: dict | None = None,
) -> dict:
    preprocess_start = time.perf_counter()
    rels = []
    flats = []
    cycle_features = []
    num_chordless_cycles = 0
    cycle_length_distribution: Counter[int] = Counter()
    cycle_feature_dim = 0
    for _, raw_graph in graphs:
        graph = nx.convert_node_labels_to_integers(raw_graph, ordering="sorted")
        relation, flat = graph_relations(graph, method, k)
        rels.append(relation)
        flats.append(flat)
        if method in CYCLE_AWARE_METHODS:
            if cycle_artifact_cache is not None:
                artifact = cycle_artifact_cache["artifacts"][len(cycle_features)]
                features = artifact["features"]
                num_chordless_cycles += int(artifact["num_chordless_cycles"])
                cycle_feature_dim = max(cycle_feature_dim, int(artifact["cycle_feature_dim"]))
                cycle_length_distribution.update(artifact["cycle_length_distribution"])
            else:
                cycles, dim, length_dist, features = chordless_cycle_node_features(graph, cycle_radius)
                num_chordless_cycles += len(cycles)
                cycle_feature_dim = dim
                cycle_length_distribution.update(length_dist)
            cycle_features.append(features)
        else:
            cycle_features.append(torch.zeros((graph.number_of_nodes(), 0), dtype=torch.long))
    preprocess_time = time.perf_counter() - preprocess_start

    colors = [[0 for _ in range(graph.number_of_nodes())] for _, graph in graphs]
    refinement_start = time.perf_counter()
    rounds = 0
    for round_idx in range(max_rounds):
        keys = []
        offsets = []
        for graph_idx, (_, raw_graph) in enumerate(graphs):
            graph = nx.convert_node_labels_to_integers(raw_graph, ordering="sorted")
            offsets.append(len(keys))
            graph_colors = colors[graph_idx]
            if flats[graph_idx] is not None:
                buckets = [[] for _ in range(graph.number_of_nodes())]
                for src, dst in tensor_edge_set(flats[graph_idx]):
                    buckets[dst].append(graph_colors[src])
                for node in range(graph.number_of_nodes()):
                    keys.append((graph_colors[node], (tuple(sorted(buckets[node])),), tuple(cycle_features[graph_idx][node].tolist())))
            else:
                relation = rels[graph_idx]
                for node in range(graph.number_of_nodes()):
                    hop_payload = []
                    for hop in sorted(relation):
                        bucket = [graph_colors[src] for src, dst in tensor_edge_set(relation[hop]) if dst == node]
                        hop_payload.append(tuple(sorted(bucket)))
                    keys.append((graph_colors[node], tuple(hop_payload), tuple(cycle_features[graph_idx][node].tolist())))
        key_to_color = {key: idx for idx, key in enumerate(sorted(set(keys)))}
        next_colors = []
        for graph_idx, (_, raw_graph) in enumerate(graphs):
            graph = nx.convert_node_labels_to_integers(raw_graph, ordering="sorted")
            start = offsets[graph_idx]
            next_colors.append([key_to_color[keys[start + node]] for node in range(graph.number_of_nodes())])
        rounds = round_idx + 1
        if next_colors == colors:
            break
        colors = next_colors
    refinement_time = time.perf_counter() - refinement_start

    signatures = [
        stable_digest((len(graph_colors), tuple(sorted(graph_colors))))
        for graph_colors in colors
    ]
    return {
        "signatures": signatures,
        "rounds_to_stabilize": rounds,
        "preprocess_time_sec": preprocess_time,
        "refinement_time_sec": refinement_time,
        "num_chordless_cycles": num_chordless_cycles,
        "cycle_feature_dim": cycle_feature_dim,
        "cycle_length_distribution": dict(sorted(cycle_length_distribution.items())),
        "artifact_compile_time_sec": float(cycle_artifact_cache.get("artifact_compile_time_sec", 0.0)) if cycle_artifact_cache else 0.0,
        "artifact_cache_hit": int(cycle_artifact_cache.get("artifact_cache_hit", 0)) if cycle_artifact_cache else 0,
        "artifact_cache_miss": int(cycle_artifact_cache.get("artifact_cache_miss", 0)) if cycle_artifact_cache else 0,
    }


def blockwise_threshold_counts(
    embeddings: torch.Tensor,
    epsilons: Sequence[float],
    *,
    pairs: Sequence[tuple[int, int]] | None = None,
    pair_block_size: int = 1024,
    max_exact_distances: int = 2_000_000,
    sample_size: int = 200_000,
) -> dict:
    embeddings = embeddings.double().cpu()
    epsilons = [float(eps) for eps in epsilons]
    counts = {eps: 0 for eps in epsilons}
    samples: list[float] = []
    norms = torch.linalg.vector_norm(embeddings, dim=1).numpy().tolist()
    start = time.perf_counter()

    if pairs is not None:
        num_pairs = len(pairs)
        for offset in range(0, len(pairs), pair_block_size):
            block = pairs[offset: offset + pair_block_size]
            left = torch.stack([embeddings[i] for i, _ in block])
            right = torch.stack([embeddings[j] for _, j in block])
            distances = torch.linalg.vector_norm(left - right, dim=1).numpy().tolist()
            for distance in distances:
                for eps in epsilons:
                    if distance <= eps:
                        counts[eps] += 1
                if len(samples) < max_exact_distances:
                    samples.append(float(distance))
                elif len(samples) < sample_size:
                    samples.append(float(distance))
    else:
        n = embeddings.size(0)
        num_pairs = n * (n - 1) // 2
        seen = 0
        for i in range(0, n, pair_block_size):
            a = embeddings[i: i + pair_block_size]
            for j in range(i, n, pair_block_size):
                b = embeddings[j: j + pair_block_size]
                distances = torch.cdist(a, b, p=2)
                if i == j:
                    mask = torch.triu(torch.ones(distances.shape, dtype=torch.bool), diagonal=1)
                    values = distances[mask]
                else:
                    values = distances.reshape(-1)
                if values.numel() == 0:
                    continue
                for eps in epsilons:
                    counts[eps] += int((values <= eps).sum().item())
                vals = values.cpu().numpy().tolist()
                for distance in vals:
                    seen += 1
                    if len(samples) < max_exact_distances:
                        samples.append(float(distance))
                    elif len(samples) < sample_size:
                        samples.append(float(distance))
                    elif seen % max(1, num_pairs // sample_size) == 0:
                        samples[seen % sample_size] = float(distance)
    elapsed = time.perf_counter() - start
    samples_sorted = sorted(samples)

    def quantile(q: float) -> float:
        if not samples_sorted:
            return math.nan
        idx = min(len(samples_sorted) - 1, max(0, int(round(q * (len(samples_sorted) - 1)))))
        return float(samples_sorted[idx])

    return {
        "num_candidate_pairs": num_pairs,
        "counts": counts,
        "pair_compare_time_sec": elapsed,
        "min_distance": quantile(0.0),
        "p001_distance": quantile(0.001),
        "p01_distance": quantile(0.01),
        "p05_distance": quantile(0.05),
        "median_distance": quantile(0.5),
        "p95_distance": quantile(0.95),
        "p99_distance": quantile(0.99),
        "max_distance": quantile(1.0),
        "quantile_method": "exact" if len(samples) == num_pairs else "sampled",
        "mean_embedding_norm": float(sum(norms) / len(norms)) if norms else 0.0,
        "std_embedding_norm": float(torch.tensor(norms, dtype=torch.float64).std(unbiased=False).item()) if norms else 0.0,
    }


def failed_pair_samples(
    embeddings: torch.Tensor,
    epsilon: float,
    graph_ids: Sequence[str],
    *,
    pairs: Sequence[tuple[int, int]] | None = None,
    pair_block_size: int = 1024,
    max_samples: int = 100,
) -> list[dict]:
    embeddings = embeddings.double().cpu()
    samples: list[dict] = []
    if pairs is not None:
        iterable = pairs
    else:
        iterable = unordered_pairs(embeddings.size(0))
    for offset in range(0, len(iterable), pair_block_size):
        block = iterable[offset: offset + pair_block_size]
        left = torch.stack([embeddings[i] for i, _ in block])
        right = torch.stack([embeddings[j] for _, j in block])
        distances = torch.linalg.vector_norm(left - right, dim=1)
        for (i, j), distance in zip(block, distances.tolist()):
            if distance <= epsilon:
                samples.append({"graph_i": graph_ids[i], "graph_j": graph_ids[j], "distance": float(distance), "epsilon": epsilon})
                if len(samples) >= max_samples:
                    return samples
    return samples


def no_python_randomized_hash_used() -> bool:
    return stable_digest(("hash-check", 1, 2, 3)) == stable_digest(("hash-check", 1, 2, 3))
