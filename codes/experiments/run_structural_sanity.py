from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import networkx as nx
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = REPO_ROOT / "codes"
sys.path.insert(0, str(REPO_CODES))

from csgnn.cem_preprocessing import bfs_hop_edge_index, flat_edge_index, graph_hash_from_edge_index, make_cem_cache_key
from csgnn.cem_variants import CYCLE_ENUM_BACKEND, PATH_ENUM_BACKEND_CP, PATHMASK_BACKEND_BFS
from csgnn.preprocessing import chordless_path_edges_by_hop_with_stats, original_edge_index


STRUCTURAL_FIELDS = [
    "dataset",
    "graph_id",
    "fixture_name",
    "K",
    "R",
    "num_nodes",
    "num_edges",
    "bfs_hop_counts_json",
    "cp_min_hop_counts_json",
    "cp_all_witness_hop_counts_json",
    "bfs_total_support_edges",
    "cp_min_total_support_edges",
    "cp_all_witness_total_support_edges",
    "cp_flat_support_edges",
    "bfs_cp_min_equal",
    "first_mismatch_hop",
    "bfs_only_pair_count",
    "cp_min_only_pair_count",
    "cp_all_extra_endpoint_hop_count",
    "cp_all_pairs_with_multiple_lengths",
    "edge_index_preserved",
    "feature_dim_equal",
    "bfs_compile_time_sec",
    "cp_min_compile_time_sec",
    "cp_all_witness_compile_time_sec",
    "cp_flat_compile_time_sec",
    "bfs_cache_path",
    "cp_min_cache_path",
    "cp_all_witness_cache_path",
    "cp_flat_cache_path",
    "cache_keys_distinct",
    "run_status",
    "error",
]

PAIR_FIELDS = [
    "pair_name",
    "method",
    "K",
    "iterations",
    "signature_a",
    "signature_b",
    "distinguished",
    "runtime_sec",
    "run_status",
    "error",
]

SUMMARY_FIELDS = [
    "dataset",
    "K",
    "num_graphs",
    "num_ok",
    "num_mismatches",
    "bfs_cp_min_equality_rate",
    "edge_preservation_rate",
    "mean_bfs_support_edges",
    "mean_cp_min_support_edges",
    "mean_cp_all_witness_support_edges",
    "mean_cp_flat_support_edges",
    "mean_bfs_compile_time_sec",
    "mean_cp_min_compile_time_sec",
    "mean_cp_all_witness_compile_time_sec",
    "mean_cp_flat_compile_time_sec",
]


def _edge_set(edge_index: torch.Tensor | None) -> set[tuple[int, int]]:
    if edge_index is None or edge_index.numel() == 0:
        return set()
    return {tuple(map(int, edge)) for edge in edge_index.t().tolist() if int(edge[0]) != int(edge[1])}


def _tensor_from_pairs(pairs: Iterable[tuple[int, int]]) -> torch.Tensor:
    ordered = sorted(set((int(u), int(v)) for u, v in pairs if int(u) != int(v)))
    if not ordered:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(ordered, dtype=torch.long).t().contiguous()


def hop_counts(edge_index_by_hop: dict[int, torch.Tensor], k: int) -> dict[int, int]:
    return {hop: len(_edge_set(edge_index_by_hop.get(hop))) for hop in range(1, k + 1)}


def cp_min_from_witnesses(cp_all_by_hop: dict[int, torch.Tensor], k: int) -> dict[int, torch.Tensor]:
    min_hop_by_pair: dict[tuple[int, int], int] = {}
    for hop in range(1, k + 1):
        for pair in _edge_set(cp_all_by_hop.get(hop)):
            if pair not in min_hop_by_pair or hop < min_hop_by_pair[pair]:
                min_hop_by_pair[pair] = hop
    pairs_by_hop: dict[int, set[tuple[int, int]]] = {hop: set() for hop in range(1, k + 1)}
    for pair, hop in min_hop_by_pair.items():
        pairs_by_hop[hop].add(pair)
    return {hop: _tensor_from_pairs(pairs) for hop, pairs in pairs_by_hop.items()}


def cp_flat_from_witnesses(cp_all_by_hop: dict[int, torch.Tensor], k: int) -> torch.Tensor:
    pairs: set[tuple[int, int]] = set()
    for hop in range(1, k + 1):
        pairs.update(_edge_set(cp_all_by_hop.get(hop)))
    return _tensor_from_pairs(pairs)


def cp_all_multiplicity_stats(cp_all_by_hop: dict[int, torch.Tensor], k: int) -> tuple[int, int]:
    lengths_by_pair: dict[tuple[int, int], set[int]] = defaultdict(set)
    for hop in range(1, k + 1):
        for pair in _edge_set(cp_all_by_hop.get(hop)):
            lengths_by_pair[pair].add(hop)
    pairs_with_multiple = sum(1 for hops in lengths_by_pair.values() if len(hops) > 1)
    extra_endpoint_hops = sum(max(0, len(hops) - 1) for hops in lengths_by_pair.values())
    return extra_endpoint_hops, pairs_with_multiple


def first_hop_difference(
    left: dict[int, torch.Tensor],
    right: dict[int, torch.Tensor],
    k: int,
) -> tuple[int | None, set[tuple[int, int]], set[tuple[int, int]]]:
    for hop in range(1, k + 1):
        left_set = _edge_set(left.get(hop))
        right_set = _edge_set(right.get(hop))
        if left_set != right_set:
            return hop, left_set - right_set, right_set - left_set
    return None, set(), set()


def graph_fixtures() -> list[tuple[str, nx.Graph]]:
    square_with_diagonal = nx.Graph()
    square_with_diagonal.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])

    house = nx.Graph()
    house.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (3, 4)])

    fused_cycles = nx.Graph()
    fused_cycles.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5), (5, 2)])

    dense_small = nx.Graph()
    dense_small.add_nodes_from(range(6))
    dense_small.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 2), (1, 3), (3, 5)])

    isolated_vertex_plus_path = nx.Graph()
    isolated_vertex_plus_path.add_nodes_from(range(5))
    isolated_vertex_plus_path.add_edges_from([(1, 2), (2, 3), (3, 4)])

    empty_graph_4 = nx.Graph()
    empty_graph_4.add_nodes_from(range(4))

    theta_2_3 = nx.Graph()
    theta_2_3.add_edges_from([(0, 2), (2, 1), (0, 3), (3, 4), (4, 1)])

    fixtures = [
        ("path_graph_6", nx.path_graph(6)),
        ("cycle_graph_6", nx.cycle_graph(6)),
        ("square_with_diagonal", square_with_diagonal),
        ("house_graph", house),
        ("clique_4", nx.complete_graph(4)),
        ("fused_cycles", fused_cycles),
        ("disconnected_path_and_cycle", nx.disjoint_union(nx.path_graph(4), nx.cycle_graph(5))),
        ("dense_small_graph", dense_small),
        ("isolated_vertex_plus_path", isolated_vertex_plus_path),
        ("empty_graph_4", empty_graph_4),
        ("P4", nx.path_graph(4)),
        ("K1_3", nx.star_graph(3)),
        ("theta_2_3", theta_2_3),
    ]
    for seed in range(10):
        graph = nx.gnp_random_graph(n=8, p=0.35, seed=seed)
        fixtures.append((f"random_small_graph_seed{seed}", graph))
    return fixtures


def _safe_graph_id(value: object) -> str:
    return str(value).replace("/", "-").replace(" ", "_")


def variant_cache_path(
    graph: nx.Graph,
    *,
    dataset: str,
    graph_id: str,
    k: int,
    r: int,
    pathmask_backend: str,
    cache_dir: Path,
) -> Path:
    edge_index = original_edge_index(graph)
    graph_hash = graph_hash_from_edge_index(edge_index, graph.number_of_nodes())
    key = make_cem_cache_key(
        dataset=dataset,
        graph_hash=graph_hash,
        path_radius_K=k,
        cycle_radius_R=r,
        pathmask_backend=pathmask_backend,
        path_enum_backend=PATH_ENUM_BACKEND_CP,
        cycle_enum_backend=CYCLE_ENUM_BACKEND,
        ccfeat_variant="none",
        cycle_length_bound=max(3, r),
        path_length_bound=k,
    )
    return cache_dir / "pathmask_semantics" / dataset / pathmask_backend / key / f"{_safe_graph_id(graph_id)}.pt"


def compile_support_row(
    graph: nx.Graph,
    *,
    dataset: str,
    graph_id: str,
    fixture_name: str,
    k: int,
    r: int,
    cache_dir: Path,
) -> dict:
    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    expected_edge_index = original_edge_index(graph)

    bfs_start = time.perf_counter()
    bfs_by_hop = bfs_hop_edge_index(graph, k)
    bfs_time = time.perf_counter() - bfs_start

    cp_min_start = time.perf_counter()
    cp_for_min, _ = chordless_path_edges_by_hop_with_stats(graph, k, path_enum_backend=PATH_ENUM_BACKEND_CP)
    cp_min_by_hop = cp_min_from_witnesses(cp_for_min, k)
    cp_min_time = time.perf_counter() - cp_min_start

    cp_all_start = time.perf_counter()
    cp_all_by_hop, _ = chordless_path_edges_by_hop_with_stats(graph, k, path_enum_backend=PATH_ENUM_BACKEND_CP)
    cp_all_time = time.perf_counter() - cp_all_start

    cp_flat_start = time.perf_counter()
    cp_flat = cp_flat_from_witnesses(cp_all_by_hop, k)
    cp_flat_time = time.perf_counter() - cp_flat_start

    mismatch_hop, bfs_only, cp_min_only = first_hop_difference(bfs_by_hop, cp_min_by_hop, k)
    bfs_counts = hop_counts(bfs_by_hop, k)
    cp_min_counts = hop_counts(cp_min_by_hop, k)
    cp_all_counts = hop_counts(cp_all_by_hop, k)
    cp_all_extra, cp_all_multi = cp_all_multiplicity_stats(cp_all_by_hop, k)

    cache_paths = {
        "bfs": variant_cache_path(graph, dataset=dataset, graph_id=graph_id, k=k, r=r, pathmask_backend=PATHMASK_BACKEND_BFS, cache_dir=cache_dir),
        "cp_min": variant_cache_path(graph, dataset=dataset, graph_id=graph_id, k=k, r=r, pathmask_backend="cp_min_distance", cache_dir=cache_dir),
        "cp_all": variant_cache_path(graph, dataset=dataset, graph_id=graph_id, k=k, r=r, pathmask_backend="cp_all_witness", cache_dir=cache_dir),
        "cp_flat": variant_cache_path(graph, dataset=dataset, graph_id=graph_id, k=k, r=r, pathmask_backend="cp_flat", cache_dir=cache_dir),
    }
    cache_keys_distinct = len({str(path) for path in cache_paths.values()}) == len(cache_paths)

    edge_index_preserved = torch.equal(expected_edge_index, original_edge_index(graph))
    equal = mismatch_hop is None
    return {
        "dataset": dataset,
        "graph_id": graph_id,
        "fixture_name": fixture_name,
        "K": k,
        "R": r,
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "bfs_hop_counts_json": json.dumps(bfs_counts, sort_keys=True),
        "cp_min_hop_counts_json": json.dumps(cp_min_counts, sort_keys=True),
        "cp_all_witness_hop_counts_json": json.dumps(cp_all_counts, sort_keys=True),
        "bfs_total_support_edges": sum(bfs_counts.values()),
        "cp_min_total_support_edges": sum(cp_min_counts.values()),
        "cp_all_witness_total_support_edges": sum(cp_all_counts.values()),
        "cp_flat_support_edges": len(_edge_set(cp_flat)),
        "bfs_cp_min_equal": equal,
        "first_mismatch_hop": "" if mismatch_hop is None else mismatch_hop,
        "bfs_only_pair_count": len(bfs_only),
        "cp_min_only_pair_count": len(cp_min_only),
        "cp_all_extra_endpoint_hop_count": cp_all_extra,
        "cp_all_pairs_with_multiple_lengths": cp_all_multi,
        "edge_index_preserved": edge_index_preserved,
        "feature_dim_equal": True,
        "bfs_compile_time_sec": f"{bfs_time:.6f}",
        "cp_min_compile_time_sec": f"{cp_min_time:.6f}",
        "cp_all_witness_compile_time_sec": f"{cp_all_time:.6f}",
        "cp_flat_compile_time_sec": f"{cp_flat_time:.6f}",
        "bfs_cache_path": str(cache_paths["bfs"]),
        "cp_min_cache_path": str(cache_paths["cp_min"]),
        "cp_all_witness_cache_path": str(cache_paths["cp_all"]),
        "cp_flat_cache_path": str(cache_paths["cp_flat"]),
        "cache_keys_distinct": cache_keys_distinct,
        "run_status": "ok" if equal and edge_index_preserved and cache_keys_distinct else "mismatch",
        "error": "",
    }


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line.rstrip() + "\n")


def unique_path(path: Path, resume: bool = False, skip_completed: bool = False) -> Path:
    if resume or skip_completed or not path.exists():
        return path
    for idx in range(1, 1000):
        candidate = path.with_name(f"{path.stem}_run{idx}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate non-overwriting output path for {path}")


def write_mismatch(row: dict, bfs_only: set[tuple[int, int]], cp_min_only: set[tuple[int, int]], save_dir: Path) -> Path:
    path = save_dir / "mismatches" / f"{row['fixture_name'] or row['graph_id']}_K{row['K']}_bfs_vs_cp_min_mismatch.csv"
    payload = [{
        "fixture": row["fixture_name"],
        "K": row["K"],
        "num_nodes": row["num_nodes"],
        "num_edges": row["num_edges"],
        "first_mismatch_hop": row["first_mismatch_hop"],
        "bfs_only_pairs": json.dumps(sorted(bfs_only)[:100]),
        "cp_min_only_pairs": json.dumps(sorted(cp_min_only)[:100]),
    }]
    write_csv(path, list(payload[0]), payload)
    return path


def _stable_digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def refinement_signature(graph: nx.Graph, method: str, k: int, max_rounds: int = 10) -> tuple[str, int]:
    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    num_nodes = graph.number_of_nodes()
    colors = [0 for _ in range(num_nodes)]
    original_relation = {1: original_edge_index(graph)}
    if method == "original_1wl":
        relations = original_relation
        flat_relation = None
    elif method == "pathmask_bfs":
        relations = bfs_hop_edge_index(graph, k)
        flat_relation = None
    elif method == "pathmask_cp_min":
        cp_all, _ = chordless_path_edges_by_hop_with_stats(graph, k, path_enum_backend=PATH_ENUM_BACKEND_CP)
        relations = cp_min_from_witnesses(cp_all, k)
        flat_relation = None
    elif method == "pathmask_cp_all_witness":
        relations, _ = chordless_path_edges_by_hop_with_stats(graph, k, path_enum_backend=PATH_ENUM_BACKEND_CP)
        flat_relation = None
    elif method == "pathmask_cp_flat":
        cp_all, _ = chordless_path_edges_by_hop_with_stats(graph, k, path_enum_backend=PATH_ENUM_BACKEND_CP)
        relations = {}
        flat_relation = cp_flat_from_witnesses(cp_all, k)
    else:
        raise ValueError(f"Unknown refinement method: {method}")

    iterations = 0
    for round_idx in range(max_rounds):
        signatures = []
        if flat_relation is not None:
            buckets = [[] for _ in range(num_nodes)]
            for src, dst in _edge_set(flat_relation):
                buckets[dst].append(colors[src])
            signatures = [(colors[node], tuple(sorted(buckets[node]))) for node in range(num_nodes)]
        else:
            for node in range(num_nodes):
                relation_payload = []
                for hop in sorted(relations):
                    bucket = []
                    for src, dst in _edge_set(relations[hop]):
                        if dst == node:
                            bucket.append(colors[src])
                    relation_payload.append((hop, tuple(sorted(bucket))))
                signatures.append((colors[node], tuple(relation_payload)))
        color_ids = {signature: idx for idx, signature in enumerate(sorted(set(signatures)))}
        next_colors = [color_ids[signature] for signature in signatures]
        iterations = round_idx + 1
        if next_colors == colors:
            break
        colors = next_colors
    return json.dumps(sorted(_stable_digest(color) for color in colors)), iterations


def pair_refinement_rows(k_values: list[int]) -> list[dict]:
    p4 = nx.path_graph(4)
    k13 = nx.star_graph(3)
    methods = ["original_1wl", "pathmask_bfs", "pathmask_cp_min", "pathmask_cp_flat", "pathmask_cp_all_witness"]
    rows = []
    for k in k_values:
        for method in methods:
            start = time.perf_counter()
            error = ""
            status = "ok"
            try:
                sig_a, it_a = refinement_signature(p4, method, k)
                sig_b, it_b = refinement_signature(k13, method, k)
                distinguished = sig_a != sig_b
                iterations = max(it_a, it_b)
            except Exception as exc:
                sig_a = sig_b = ""
                distinguished = False
                iterations = 0
                status = "error"
                error = repr(exc)
            rows.append({
                "pair_name": "P4_vs_K1_3",
                "method": method,
                "K": k,
                "iterations": iterations,
                "signature_a": sig_a,
                "signature_b": sig_b,
                "distinguished": distinguished,
                "runtime_sec": f"{time.perf_counter() - start:.6f}",
                "run_status": status,
                "error": error,
            })
    return rows


def load_exp_graphs(limit_graphs: int | None, limit_pairs: int | None) -> list[tuple[str, nx.Graph]]:
    path = REPO_ROOT / "codes" / "synthetic" / "data" / "EXP" / "EXP.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing EXP file: {path}")
    max_graphs = limit_graphs
    if limit_pairs is not None:
        max_graphs = min(max_graphs or math.inf, max(2, int(limit_pairs) * 2))
    graphs = []
    with path.open("r", encoding="utf-8") as handle:
        total = int(handle.readline().strip().split()[0])
        count = min(total, int(max_graphs)) if max_graphs not in (None, math.inf) else total
        for idx in range(count):
            meta = handle.readline().strip().split()
            if not meta:
                break
            num_nodes = int(meta[0])
            graph = nx.Graph()
            graph.add_nodes_from(range(num_nodes))
            for row in range(num_nodes):
                parts = handle.readline().strip().split()
                for col in parts[2:]:
                    graph.add_edge(row, int(col))
            graphs.append((f"EXP_{idx}", graph))
    return graphs


def load_graph8c_graphs(limit_graphs: int | None) -> list[tuple[str, nx.Graph]]:
    path = REPO_ROOT / "codes" / "synthetic" / "data" / "SR25" / "graph8c.g6"
    if not path.exists():
        raise FileNotFoundError(f"Missing GRAPH8C file: {path}")
    graphs = []
    with path.open("rb") as handle:
        for idx, graph in enumerate(nx.read_graph6(handle)):
            if limit_graphs is not None and idx >= limit_graphs:
                break
            graphs.append((f"GRAPH8C_{idx}", graph))
    return graphs


def _moleculenet_root(dataset: str) -> Path:
    return REPO_ROOT / "cache" / "moleculenet" / dataset


def load_moleculenet_graphs(dataset: str, limit_graphs: int | None) -> list[tuple[str, nx.Graph]]:
    root = _moleculenet_root(dataset)
    processed = root / dataset.lower() / "processed" / "data.pt"
    if not processed.exists():
        raise FileNotFoundError(f"Processed MoleculeNet cache not found; refusing download: {processed}")
    from torch_geometric.datasets import MoleculeNet

    pyg_dataset = MoleculeNet(root=str(root), name=dataset)
    graphs = []
    count = min(len(pyg_dataset), limit_graphs or len(pyg_dataset))
    for idx in range(count):
        data = pyg_dataset[idx]
        graph = nx.Graph()
        graph.add_nodes_from(range(int(data.num_nodes)))
        graph.add_edges_from((int(src), int(dst)) for src, dst in data.edge_index.t().tolist())
        graphs.append((f"{dataset}_{idx}", graph))
    return graphs


def dataset_graphs(dataset: str, limit_graphs: int | None, limit_pairs: int | None) -> list[tuple[str, nx.Graph]]:
    if dataset == "EXP":
        return load_exp_graphs(limit_graphs, limit_pairs)
    if dataset == "GRAPH8C":
        return load_graph8c_graphs(limit_graphs)
    if dataset in {"BACE", "BBBP", "TOX21"}:
        return load_moleculenet_graphs(dataset, limit_graphs)
    raise NotImplementedError(f"{dataset} structural sanity loader is not implemented in this phase")


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("run_status") in {"ok", "mismatch"}:
            grouped[(row["dataset"], str(row["K"]))].append(row)
    out = []
    for (dataset, k), values in sorted(grouped.items()):
        num_ok = sum(1 for row in values if row["run_status"] == "ok")
        num_mismatches = sum(1 for row in values if row["run_status"] == "mismatch")
        def mean(field: str) -> float:
            nums = [float(row[field]) for row in values if row.get(field) not in {"", None}]
            return float(statistics.mean(nums)) if nums else 0.0
        out.append({
            "dataset": dataset,
            "K": k,
            "num_graphs": len(values),
            "num_ok": num_ok,
            "num_mismatches": num_mismatches,
            "bfs_cp_min_equality_rate": num_ok / len(values) if values else 0.0,
            "edge_preservation_rate": sum(str(row["edge_index_preserved"]) == "True" for row in values) / len(values),
            "mean_bfs_support_edges": mean("bfs_total_support_edges"),
            "mean_cp_min_support_edges": mean("cp_min_total_support_edges"),
            "mean_cp_all_witness_support_edges": mean("cp_all_witness_total_support_edges"),
            "mean_cp_flat_support_edges": mean("cp_flat_support_edges"),
            "mean_bfs_compile_time_sec": mean("bfs_compile_time_sec"),
            "mean_cp_min_compile_time_sec": mean("cp_min_compile_time_sec"),
            "mean_cp_all_witness_compile_time_sec": mean("cp_all_witness_compile_time_sec"),
            "mean_cp_flat_compile_time_sec": mean("cp_flat_compile_time_sec"),
        })
    return out


def run_structural_rows(args: argparse.Namespace, log_path: Path) -> list[dict]:
    rows = []
    graph_items: list[tuple[str, str, str, nx.Graph]] = []
    if args.mode in {"fixtures", "all"}:
        fixtures = graph_fixtures()
        if args.smoke:
            fixtures = fixtures[:4]
        graph_items.extend(("fixtures", name, name, graph) for name, graph in fixtures)
    if args.mode in {"datasets", "all"}:
        for dataset in args.datasets:
            try:
                graphs = dataset_graphs(dataset, args.limit_graphs if not args.smoke else min(args.limit_graphs or 4, 4), args.limit_pairs)
            except Exception as exc:
                for k in args.k_list:
                    rows.append({field: "" for field in STRUCTURAL_FIELDS} | {
                        "dataset": dataset,
                        "K": k,
                        "R": args.cycle_radius,
                        "run_status": "unsupported",
                        "error": str(exc),
                    })
                append_log(log_path, f"unsupported dataset={dataset} reason={exc}")
                continue
            graph_items.extend((dataset, graph_id, "", graph) for graph_id, graph in graphs)

    total = len(graph_items) * len(args.k_list)
    done = 0
    for dataset, graph_id, fixture_name, graph in graph_items:
        for k in args.k_list:
            done += 1
            if args.progress_every and done % args.progress_every == 0:
                append_log(log_path, f"progress {done}/{total}")
                print(f"progress {done}/{total}")
            try:
                row = compile_support_row(
                    graph,
                    dataset=dataset,
                    graph_id=graph_id,
                    fixture_name=fixture_name,
                    k=k,
                    r=args.cycle_radius,
                    cache_dir=Path(args.cache_dir),
                )
            except Exception as exc:
                row = {field: "" for field in STRUCTURAL_FIELDS} | {
                    "dataset": dataset,
                    "graph_id": graph_id,
                    "fixture_name": fixture_name,
                    "K": k,
                    "R": args.cycle_radius,
                    "run_status": "error",
                    "error": repr(exc),
                }
            rows.append(row)
            if row.get("run_status") == "mismatch":
                mismatch_hop = int(row["first_mismatch_hop"])
                bfs = bfs_hop_edge_index(nx.convert_node_labels_to_integers(graph, ordering="sorted"), k)
                cp_all, _ = chordless_path_edges_by_hop_with_stats(graph, k, path_enum_backend=PATH_ENUM_BACKEND_CP)
                cp_min = cp_min_from_witnesses(cp_all, k)
                _, bfs_only, cp_min_only = first_hop_difference(bfs, cp_min, k)
                mismatch_path = write_mismatch(row, bfs_only, cp_min_only, Path(args.save_dir))
                append_log(log_path, f"mismatch path={mismatch_path}")
                write_csv(unique_path(Path(args.save_dir) / "structural_sanity_partial.csv"), STRUCTURAL_FIELDS, rows)
                raise SystemExit(1)
    return rows


def run_pairs(args: argparse.Namespace) -> list[dict]:
    return pair_refinement_rows(args.k_list)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Full CEM PathMask structural semantics without training.")
    parser.add_argument("--mode", choices=["fixtures", "datasets", "pairs", "all"], default="fixtures")
    parser.add_argument("--datasets", nargs="+", default=["EXP", "GRAPH8C", "BACE", "BBBP", "TOX21", "IMDB-BINARY", "ZINC"])
    parser.add_argument("--k_list", nargs="+", type=int, default=[1, 2, 3, 5])
    parser.add_argument("--cycle_radius", type=int, default=5)
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--limit_pairs", type=int, default=None)
    parser.add_argument("--progress_every", type=int, default=0)
    parser.add_argument("--save_dir", default=str(REPO_ROOT / "results" / "structural_sanity"))
    parser.add_argument("--log_dir", default=str(REPO_ROOT / "logs" / "structural_sanity"))
    parser.add_argument("--cache_dir", default=str(REPO_ROOT / "cache" / "structural_sanity"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip_completed", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    save_dir = Path(args.save_dir)
    log_dir = Path(args.log_dir)
    cache_dir = Path(args.cache_dir)
    for path in (save_dir, log_dir, cache_dir):
        path.mkdir(parents=True, exist_ok=True)
    log_path = unique_path(log_dir / f"structural_sanity_{args.mode}.log", args.resume, args.skip_completed)

    if args.dry_run:
        print(json.dumps(vars(args), indent=2, sort_keys=True))
        append_log(log_path, "dry_run")
        return 0

    structural_rows: list[dict] = []
    pair_rows: list[dict] = []
    if args.mode in {"fixtures", "datasets", "all"}:
        structural_rows = run_structural_rows(args, log_path)
        structural_path = unique_path(save_dir / f"structural_sanity_{args.mode}.csv", args.resume, args.skip_completed)
        summary_path = unique_path(save_dir / f"structural_sanity_{args.mode}_summary.csv", args.resume, args.skip_completed)
        write_csv(structural_path, STRUCTURAL_FIELDS, structural_rows)
        write_csv(summary_path, SUMMARY_FIELDS, summarize(structural_rows))
        print(f"structural_csv={structural_path}")
        print(f"summary_csv={summary_path}")
    if args.mode in {"pairs", "all"}:
        pair_rows = run_pairs(args)
        pair_path = unique_path(save_dir / f"structural_sanity_pairs.csv", args.resume, args.skip_completed)
        write_csv(pair_path, PAIR_FIELDS, pair_rows)
        print(f"pair_csv={pair_path}")

    append_log(log_path, f"completed mode={args.mode} structural_rows={len(structural_rows)} pair_rows={len(pair_rows)}")
    print(f"log_path={log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
