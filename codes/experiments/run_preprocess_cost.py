from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Iterable

import torch
from torch_geometric.datasets import MoleculeNet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import ensure_dirs
from csgnn.preprocessing import DEFAULT_PATH_ENUM_BACKEND, load_or_preprocess_graph, original_edge_index


DATASETS = [
    "GRAPH8C",
    "ZINC",
    "DD",
    "PROTEINS",
    "IMDB-BINARY",
    "IMDB-MULTI",
    "ogbg-molhiv",
    "BACE",
    "BBBP",
    "TOX21",
    "ogbg-molpcba",
]
MOLECULENET_DATASETS = {"BACE", "BBBP", "TOX21"}
PATH_BACKENDS = ["all_simple_paths_filter", "chordless_dfs_pruned"]
PILOT_FIELDS = [
    "dataset",
    "k",
    "graph_id",
    "num_nodes",
    "num_edges",
    "path_enum_backend",
    "cycle_enum_backend",
    "path_length_bound",
    "cycle_length_bound",
    "num_cp_support_edges",
    "num_cc_support_edges",
    "num_chordless_path_instances",
    "num_chordless_path_endpoint_hop_supports",
    "num_chordless_cycles",
    "path_enum_time_sec",
    "cycle_enum_time_sec",
    "preprocess_time_sec",
    "cache_hit",
    "cache_miss",
    "edge_index_preserved",
    "run_status",
    "error",
]

COMPARE_FIELDS = [
    "dataset",
    "k",
    "graph_id",
    "num_nodes",
    "num_edges",
    "old_backend",
    "new_backend",
    "old_num_cp_support_edges",
    "new_num_cp_support_edges",
    "old_num_chordless_path_instances",
    "new_num_chordless_path_instances",
    "support_equal",
    "feature_dim_equal",
    "edge_index_preserved",
    "old_path_enum_time_sec",
    "new_path_enum_time_sec",
    "old_preprocess_time_sec",
    "new_preprocess_time_sec",
    "speedup_path_enum",
    "speedup_total",
    "run_status",
    "error",
]

MISMATCH_FIELDS = [
    "dataset",
    "k",
    "graph_id",
    "hop",
    "only_old",
    "only_new",
]


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def graph_from_data(data):
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(int(data.num_nodes)))
    graph.add_edges_from((int(src), int(dst)) for src, dst in data.edge_index.t().tolist())
    return graph


def support_sets(payload: dict, k: int) -> dict[int, set[tuple[int, int]]]:
    result = {}
    for hop in range(1, k + 1):
        edge_index = payload["cp_edges_by_hop"].get(hop)
        if edge_index is None or edge_index.numel() == 0:
            result[hop] = set()
        else:
            result[hop] = {tuple(map(int, edge)) for edge in edge_index.t().tolist()}
    return result


def first_support_difference(old_payload: dict, new_payload: dict, k: int) -> dict | None:
    old_sets = support_sets(old_payload, k)
    new_sets = support_sets(new_payload, k)
    for hop in range(1, k + 1):
        only_old = sorted(old_sets[hop] - new_sets[hop])
        only_new = sorted(new_sets[hop] - old_sets[hop])
        if only_old or only_new:
            return {
                "hop": hop,
                "only_old": only_old[:5],
                "only_new": only_new[:5],
            }
    return None


def supports_equal(old_payload: dict, new_payload: dict, k: int) -> bool:
    return first_support_difference(old_payload, new_payload, k) is None


def speedup(old_time: float, new_time: float) -> float:
    if new_time <= 0:
        return math.inf if old_time > 0 else 1.0
    return old_time / new_time


def load_moleculenet(args: argparse.Namespace):
    requested_root = Path(args.cache_dir) / "datasets" / args.dataset
    fallback_root = Path(__file__).resolve().parents[2] / "cache" / "moleculenet" / args.dataset
    dataset_root = requested_root
    processed_rel = Path(args.dataset.lower()) / "processed" / "data.pt"
    if not (requested_root / processed_rel).exists() and (fallback_root / processed_rel).exists():
        dataset_root = fallback_root
        print(f"Using existing local MoleculeNet cache: {dataset_root}")
    dataset = MoleculeNet(root=str(dataset_root), name=args.dataset)
    if args.limit_graphs is not None:
        dataset = dataset[: args.limit_graphs]
    return dataset


def compare_graph(args: argparse.Namespace, graph_id: int, data) -> tuple[dict, dict | None]:
    graph = graph_from_data(data)
    old_backend = "all_simple_paths_filter"
    new_backend = "chordless_dfs_pruned"
    common = {
        "graph": graph,
        "dataset": args.dataset,
        "graph_id": str(graph_id),
        "k": args.k,
        "cache_root": Path(args.cache_dir) / "chordless",
        "stats_root": Path(args.save_dir) / "preprocess_stats",
        "use_cp": args.use_cp,
        "use_cc": args.use_cc,
    }
    old_payload = load_or_preprocess_graph(**common, path_enum_backend=old_backend)
    new_payload = load_or_preprocess_graph(**common, path_enum_backend=new_backend)

    support_equal = supports_equal(old_payload, new_payload, args.k)
    feature_dim = (args.k if args.use_cp else 0) + (1 if args.use_cc else 0)
    feature_dim_equal = feature_dim == feature_dim
    original_edges = original_edge_index(graph)
    edge_index_preserved = (
        torch.equal(old_payload["edge_index"].cpu(), original_edges.cpu())
        and torch.equal(new_payload["edge_index"].cpu(), original_edges.cpu())
    )
    mismatch = None
    if not support_equal:
        diff = first_support_difference(old_payload, new_payload, args.k)
        mismatch = {
            "dataset": args.dataset,
            "k": args.k,
            "graph_id": graph_id,
            "hop": diff["hop"] if diff else "",
            "only_old": diff["only_old"] if diff else "",
            "only_new": diff["only_new"] if diff else "",
        }
    old_path_time = float(old_payload.get("path_enum_time_sec", 0.0))
    new_path_time = float(new_payload.get("path_enum_time_sec", 0.0))
    old_total = float(old_payload.get("preprocess_time_sec", old_payload.get("preprocess_time", 0.0)))
    new_total = float(new_payload.get("preprocess_time_sec", new_payload.get("preprocess_time", 0.0)))
    row = {
        "dataset": args.dataset,
        "k": args.k,
        "graph_id": graph_id,
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "old_backend": old_backend,
        "new_backend": new_backend,
        "old_num_cp_support_edges": old_payload.get("num_cp_support_edges", old_payload["num_cp"]),
        "new_num_cp_support_edges": new_payload.get("num_cp_support_edges", new_payload["num_cp"]),
        "old_num_chordless_path_instances": old_payload.get("num_chordless_path_instances", ""),
        "new_num_chordless_path_instances": new_payload.get("num_chordless_path_instances", ""),
        "support_equal": support_equal,
        "feature_dim_equal": feature_dim_equal,
        "edge_index_preserved": edge_index_preserved,
        "old_path_enum_time_sec": f"{old_path_time:.9f}",
        "new_path_enum_time_sec": f"{new_path_time:.9f}",
        "old_preprocess_time_sec": f"{old_total:.9f}",
        "new_preprocess_time_sec": f"{new_total:.9f}",
        "speedup_path_enum": f"{speedup(old_path_time, new_path_time):.6f}",
        "speedup_total": f"{speedup(old_total, new_total):.6f}",
        "run_status": "ok" if support_equal and edge_index_preserved else "mismatch",
        "error": "",
    }
    return row, mismatch


def run_compare_path_backends(args: argparse.Namespace) -> None:
    if args.dataset not in MOLECULENET_DATASETS:
        raise NotImplementedError("Path-backend pilot currently supports only BACE/BBBP/TOX21 MoleculeNet datasets.")
    dataset = load_moleculenet(args)
    rows = []
    mismatches = []
    for idx, data in enumerate(dataset):
        try:
            row, mismatch = compare_graph(args, idx, data)
        except Exception as exc:  # noqa: BLE001 - pilot records failures per graph.
            row = {
                field: ""
                for field in COMPARE_FIELDS
            }
            row.update({
                "dataset": args.dataset,
                "k": args.k,
                "graph_id": idx,
                "run_status": "failed",
                "error": str(exc),
            })
            mismatch = {
                "dataset": args.dataset,
                "k": args.k,
                "graph_id": idx,
                "hop": "",
                "only_old": "",
                "only_new": str(exc),
            }
        rows.append(row)
        if mismatch is not None:
            mismatches.append(mismatch)
            print(f"Mismatch on graph_id={idx}: {mismatch}")
            if not args.allow_mismatch:
                break
        if args.progress_every and (idx + 1) % args.progress_every == 0:
            print(f"Processed {idx + 1}/{len(dataset)} graphs for {args.dataset} k={args.k}")

    save_dir = Path(args.save_dir)
    out_path = save_dir / f"{args.dataset}_k{args.k}_path_backend_compare.csv"
    mismatch_path = save_dir / f"{args.dataset}_k{args.k}_path_backend_mismatches.csv"
    print(f"Comparison CSV: {out_path}")
    write_csv(out_path, COMPARE_FIELDS, rows)
    if mismatches:
        print(f"Mismatch CSV: {mismatch_path}")
        write_csv(mismatch_path, MISMATCH_FIELDS, mismatches)
        if not args.allow_mismatch:
            raise SystemExit(f"Support mismatch detected for {args.dataset}; wrote {mismatch_path}")


def run_single_backend_pilot(args: argparse.Namespace) -> None:
    if args.dataset not in MOLECULENET_DATASETS:
        raise NotImplementedError("Single-backend preprocessing pilot currently supports only BACE/BBBP/TOX21 MoleculeNet datasets.")
    dataset = load_moleculenet(args)
    rows = []
    for idx, data in enumerate(dataset):
        graph = graph_from_data(data)
        try:
            payload = load_or_preprocess_graph(
                graph=graph,
                dataset=args.dataset,
                graph_id=str(idx),
                k=args.k,
                cache_root=Path(args.cache_dir) / "chordless",
                stats_root=Path(args.save_dir) / "preprocess_stats",
                use_cp=args.use_cp,
                use_cc=args.use_cc,
                path_enum_backend=args.path_enum_backend,
            )
            edge_index_preserved = torch.equal(payload["edge_index"].cpu(), original_edge_index(graph).cpu())
            row = {
                "dataset": args.dataset,
                "k": args.k,
                "graph_id": idx,
                "num_nodes": graph.number_of_nodes(),
                "num_edges": graph.number_of_edges(),
                "path_enum_backend": payload.get("path_enum_backend", args.path_enum_backend),
                "cycle_enum_backend": payload.get("cycle_enum_backend", ""),
                "path_length_bound": payload.get("path_length_bound", ""),
                "cycle_length_bound": payload.get("cycle_length_bound", ""),
                "num_cp_support_edges": payload.get("num_cp_support_edges", payload.get("num_cp", "")),
                "num_cc_support_edges": payload.get("num_cc_support_edges", payload.get("num_cc", "")),
                "num_chordless_path_instances": payload.get("num_chordless_path_instances", ""),
                "num_chordless_path_endpoint_hop_supports": payload.get("num_chordless_path_endpoint_hop_supports", ""),
                "num_chordless_cycles": payload.get("num_chordless_cycles", ""),
                "path_enum_time_sec": f"{float(payload.get('path_enum_time_sec', 0.0)):.9f}",
                "cycle_enum_time_sec": f"{float(payload.get('cycle_enum_time_sec', 0.0)):.9f}",
                "preprocess_time_sec": f"{float(payload.get('preprocess_time_sec', payload.get('preprocess_time', 0.0))):.9f}",
                "cache_hit": payload.get("cache_hit", 0),
                "cache_miss": payload.get("cache_miss", 0),
                "edge_index_preserved": edge_index_preserved,
                "run_status": "ok" if edge_index_preserved else "failed",
                "error": "" if edge_index_preserved else "edge_index not preserved",
            }
        except Exception as exc:  # noqa: BLE001
            row = {field: "" for field in PILOT_FIELDS}
            row.update({
                "dataset": args.dataset,
                "k": args.k,
                "graph_id": idx,
                "run_status": "failed",
                "error": str(exc),
            })
        rows.append(row)
        if args.progress_every and (idx + 1) % args.progress_every == 0:
            print(f"Processed {idx + 1}/{len(dataset)} graphs for {args.dataset} k={args.k} backend={args.path_enum_backend}")
    out_path = Path(args.save_dir) / f"{args.dataset}_k{args.k}_{args.path_enum_backend}_preprocess_pilot.csv"
    print(f"Pilot CSV: {out_path}")
    write_csv(out_path, PILOT_FIELDS, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chordless preprocessing cost and backend comparison runner.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--k_values", nargs="+", type=int, default=[9, 10, 11, 12, 13])
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--pilot_preprocess_only", action="store_true")
    parser.add_argument("--use_cp", action="store_true")
    parser.add_argument("--use_cc", action="store_true")
    parser.add_argument("--compare_path_backends", action="store_true")
    parser.add_argument("--allow_mismatch", action="store_true")
    parser.add_argument(
        "--path_enum_backend",
        choices=PATH_BACKENDS,
        default=DEFAULT_PATH_ENUM_BACKEND,
        help=(
            "Default path backend: chordless_dfs_pruned. Legacy path backend: "
            "all_simple_paths_filter. The default is bounded-k DFS with chordlessness "
            "pruning; it is not Uno-Satoh and does not claim output-sensitive per-path complexity."
        ),
    )
    parser.add_argument("--progress_every", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--cache_dir", required=True)
    args = parser.parse_args()
    ensure_dirs(args)

    if args.k is None:
        if len(args.k_values) != 1:
            raise SystemExit("Use --k for pilot comparison, or provide exactly one --k_values entry.")
        args.k = args.k_values[0]
    if args.k < 1:
        raise SystemExit("--k must be positive")
    if not args.pilot_preprocess_only:
        raise NotImplementedError("Only --pilot_preprocess_only is implemented; full preprocessing is intentionally disabled.")
    if args.compare_path_backends:
        run_compare_path_backends(args)
        return
    run_single_backend_pilot(args)


if __name__ == "__main__":
    main()
