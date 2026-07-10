from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Iterable

import networkx as nx
import torch
from torch_geometric.loader import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = REPO_ROOT / "codes"
SYNTHETIC_ROOT = REPO_CODES / "synthetic"
sys.path.insert(0, str(REPO_CODES))
sys.path.insert(0, str(SYNTHETIC_ROOT))

from csgnn.experiment_harness import select_device, set_seed
from csgnn.experiment_timing import peak_gpu_mem_mb
from csgnn.synthetic_protocol import (
    CYCLE_ENUM_BACKEND,
    DEFAULT_EPSILON_GRID,
    DETERMINISTIC_METHODS,
    PATH_ENUM_BACKEND,
    available_sr_files,
    blockwise_threshold_counts,
    candidate_pair_count,
    candidate_pairs,
    collision_buckets,
    collision_count_from_signatures,
    deterministic_signatures,
    failed_pair_samples,
    load_synthetic_graphs,
    pair_protocol_for_dataset,
)
from networks.model import CSGNN
from utils.dataset import CSDataset


DETERMINISTIC_FIELDS = [
    "track",
    "protocol",
    "dataset",
    "dataset_name",
    "method",
    "K",
    "R",
    "rounds_to_stabilize",
    "pair_protocol",
    "num_graphs",
    "num_candidate_pairs",
    "num_failed_pairs",
    "failure_rate",
    "num_signature_buckets",
    "largest_collision_bucket",
    "num_collision_buckets",
    "preprocess_time_sec",
    "refinement_time_sec",
    "total_time_sec",
    "pathmask_backend",
    "path_enum_backend",
    "cycle_enum_backend",
    "ccfeat_variant",
    "cycle_feature_dim",
    "num_chordless_cycles",
    "cycle_length_distribution_json",
    "run_status",
    "error",
]

COLLISION_FIELDS = [
    "track",
    "protocol",
    "dataset",
    "dataset_name",
    "method",
    "signature",
    "bucket_size",
    "graph_ids_json",
]

LEGACY_FIELDS = [
    "track",
    "protocol",
    "dataset",
    "dataset_name",
    "model",
    "variant",
    "seed",
    "epsilon",
    "pair_protocol",
    "num_graphs",
    "num_candidate_pairs",
    "num_failed_pairs",
    "failure_rate",
    "min_distance",
    "p01_distance",
    "p05_distance",
    "median_distance",
    "p95_distance",
    "p99_distance",
    "max_distance",
    "mean_embedding_norm",
    "std_embedding_norm",
    "embedding_time_sec",
    "pair_compare_time_sec",
    "preprocess_time_sec",
    "total_time_sec",
    "peak_gpu_mem_mb",
    "device",
    "quantile_method",
    "run_status",
    "error",
]

FAILED_SAMPLE_FIELDS = [
    "track",
    "protocol",
    "dataset",
    "dataset_name",
    "seed",
    "epsilon",
    "graph_i",
    "graph_j",
    "distance",
]

MANIFEST_FIELDS = [
    "track",
    "protocol",
    "dataset",
    "dataset_name",
    "method/model",
    "K",
    "R",
    "seed",
    "epsilon",
    "num_graphs",
    "num_candidate_pairs",
    "estimated_preprocess_sec",
    "estimated_embedding_sec",
    "estimated_pair_compare_sec",
    "estimated_total_sec",
    "estimated_peak_memory_mb",
    "command",
    "status",
]


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def unique_path(path: Path, resume: bool = False, skip_completed: bool = False) -> Path:
    if resume or skip_completed or not path.exists():
        return path
    for idx in range(1, 1000):
        candidate = path.with_name(f"{path.stem}_run{idx}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate non-overwriting path for {path}")


def phase_root(path: Path, protocol: str) -> Path:
    track = "deterministic" if protocol == "deterministic" else "legacy"
    return path if path.name == track else path / track


def dataset_name_for(args: argparse.Namespace) -> str:
    if args.dataset == "EXP":
        return "EXP"
    if args.dataset == "GRAPH8C":
        return args.dataset_name or args.sr_name or "graph8c.g6"
    return args.sr_name or args.dataset_name or "sr251256.g6"


def load_graphs_for_args(args: argparse.Namespace) -> tuple[list[tuple[str, nx.Graph]], str, str]:
    limit_graphs = args.limit_graphs
    if args.smoke and limit_graphs is None:
        limit_graphs = 4 if args.dataset == "EXP" else 64
    return load_synthetic_graphs(
        args.dataset,
        dataset_name=args.dataset_name,
        sr_name=args.sr_name,
        limit_graphs=limit_graphs,
        limit_pairs=args.limit_pairs,
    )


def run_deterministic(args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict]]:
    graphs, dataset_name, pair_protocol = load_graphs_for_args(args)
    graph_ids = [graph_id for graph_id, _ in graphs]
    pair_list = candidate_pairs(args.dataset, len(graphs), limit_pairs=args.limit_pairs)
    expected_denominator = candidate_pair_count(args.dataset, len(graphs), limit_pairs=args.limit_pairs)
    if expected_denominator != len(pair_list):
        raise RuntimeError("Internal denominator mismatch")

    rows: list[dict] = []
    collision_rows: list[dict] = []
    signatures_by_method: dict[str, list[str]] = {}
    for method in args.methods:
        if method not in DETERMINISTIC_METHODS:
            raise NotImplementedError(f"Deterministic method {method!r} is not implemented")
        total_start = time.perf_counter()
        error = ""
        status = "ok"
        try:
            result = deterministic_signatures(
                graphs,
                method=method,
                k=args.K,
                cycle_radius=args.cycle_radius,
                max_rounds=args.max_rounds,
            )
            signatures = result["signatures"]
            signatures_by_method[method] = signatures
            failed = collision_count_from_signatures(signatures, pair_list if args.dataset == "EXP" else None)
            buckets = collision_buckets(graph_ids, signatures)
            counts = [bucket["bucket_size"] for bucket in buckets]
            num_signature_buckets = len(set(signatures))
            largest_collision_bucket = max(counts) if counts else 1
            for bucket in buckets:
                collision_rows.append({
                    "track": "unified_deterministic",
                    "protocol": "deterministic",
                    "dataset": args.dataset,
                    "dataset_name": dataset_name,
                    "method": method,
                    **bucket,
                })
        except Exception as exc:
            result = {
                "rounds_to_stabilize": 0,
                "preprocess_time_sec": 0.0,
                "refinement_time_sec": 0.0,
                "num_chordless_cycles": 0,
                "cycle_feature_dim": 0,
                "cycle_length_distribution": {},
            }
            failed = 0
            num_signature_buckets = 0
            largest_collision_bucket = 0
            buckets = []
            status = "error"
            error = repr(exc)
        total_time = time.perf_counter() - total_start
        rows.append({
            "track": "unified_deterministic",
            "protocol": "deterministic",
            "dataset": args.dataset,
            "dataset_name": dataset_name,
            "method": method,
            "K": args.K,
            "R": args.cycle_radius,
            "rounds_to_stabilize": result["rounds_to_stabilize"],
            "pair_protocol": pair_protocol,
            "num_graphs": len(graphs),
            "num_candidate_pairs": expected_denominator,
            "num_failed_pairs": failed,
            "failure_rate": failed / expected_denominator if expected_denominator else 0.0,
            "num_signature_buckets": num_signature_buckets,
            "largest_collision_bucket": largest_collision_bucket,
            "num_collision_buckets": len(buckets),
            "preprocess_time_sec": f"{float(result['preprocess_time_sec']):.6f}",
            "refinement_time_sec": f"{float(result['refinement_time_sec']):.6f}",
            "total_time_sec": f"{total_time:.6f}",
            "pathmask_backend": "bfs_hop_strata" if "bfs" in method else ("cp_min_distance" if "cp_min" in method else ("cp_flat" if "flat" in method else "original_edges")),
            "path_enum_backend": PATH_ENUM_BACKEND,
            "cycle_enum_backend": CYCLE_ENUM_BACKEND,
            "ccfeat_variant": "ccfeat_binary_count" if method in {"cc_only", "full_cem_bfs_cc", "full_cem_cp_min_cc"} else "none",
            "cycle_feature_dim": result["cycle_feature_dim"],
            "num_chordless_cycles": result["num_chordless_cycles"],
            "cycle_length_distribution_json": json.dumps(result["cycle_length_distribution"], sort_keys=True),
            "run_status": status,
            "error": error,
        })

    if {"pathmask_bfs", "pathmask_cp_min"}.issubset(signatures_by_method):
        if signatures_by_method["pathmask_bfs"] != signatures_by_method["pathmask_cp_min"]:
            raise RuntimeError("pathmask_bfs and pathmask_cp_min deterministic signatures differ")
    if {"full_cem_bfs_cc", "full_cem_cp_min_cc"}.issubset(signatures_by_method):
        if signatures_by_method["full_cem_bfs_cc"] != signatures_by_method["full_cem_cp_min_cc"]:
            raise RuntimeError("full_cem_bfs_cc and full_cem_cp_min_cc deterministic signatures differ")
    return rows, collision_rows, []


def build_legacy_dataset(graphs: list[tuple[str, nx.Graph]], k: int):
    graph_objs = [graph for _, graph in graphs]
    features = [[[1.0] for _ in range(graph.number_of_nodes())] for graph in graph_objs]
    labels = list(range(len(graph_objs)))
    return CSDataset(graph_objs, features, labels, cutoff=k, task="iso")


def legacy_embeddings(args: argparse.Namespace, graphs: list[tuple[str, nx.Graph]], device: torch.device, seed: int) -> tuple[torch.Tensor, float, float, float]:
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        set_seed(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        preprocess_start = time.perf_counter()
        dataset = build_legacy_dataset(graphs, args.K)
        preprocess_time = sum(float(getattr(data, "preprocess_time", 0.0)) for data in dataset.datalist)
        preprocess_wall = time.perf_counter() - preprocess_start
        loader = DataLoader(dataset, batch_size=1, shuffle=False)
        model = CSGNN(
            input_dim=1,
            hidden_dim=16,
            cutoff=args.K,
            n_classes=1,
            dropout=0.0,
            residuals=True,
            l2_norm=True,
            predict=False,
            device=device,
        ).to(device)
        model.reset_parameters()
        model.eval()
        embedding_start = time.perf_counter()
        outs = []
        with torch.no_grad():
            for data in loader:
                outs.append(model(data.to(device)).detach().cpu())
        return torch.cat(outs, dim=0).double(), preprocess_time or preprocess_wall, time.perf_counter() - embedding_start, peak_gpu_mem_mb(device)
    finally:
        torch.set_default_dtype(old_dtype)


def run_legacy(args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict]]:
    graphs, dataset_name, pair_protocol = load_graphs_for_args(args)
    graph_ids = [graph_id for graph_id, _ in graphs]
    pair_list = candidate_pairs(args.dataset, len(graphs), limit_pairs=args.limit_pairs)
    epsilons = [float(eps) for eps in args.epsilon_grid]
    device = select_device(args.device)
    rows: list[dict] = []
    sample_rows: list[dict] = []
    distance_rows: list[dict] = []
    for seed in args.seeds:
        status = "ok"
        error = ""
        total_start = time.perf_counter()
        try:
            embeddings, preprocess_time, embedding_time, mem = legacy_embeddings(args, graphs, device, seed)
            pair_arg = pair_list if args.dataset == "EXP" else None
            compare = blockwise_threshold_counts(
                embeddings,
                epsilons,
                pairs=pair_arg,
                pair_block_size=args.pair_block_size,
            )
            for sample in failed_pair_samples(
                embeddings,
                1e-5 if 1e-5 in epsilons else epsilons[0],
                graph_ids,
                pairs=pair_arg,
                pair_block_size=args.pair_block_size,
            ):
                sample_rows.append({
                    "track": "legacy_reproduction",
                    "protocol": "legacy_neural",
                    "dataset": args.dataset,
                    "dataset_name": dataset_name,
                    "seed": seed,
                    **sample,
                })
        except Exception as exc:
            status = "error"
            error = repr(exc)
            preprocess_time = embedding_time = mem = 0.0
            compare = {
                "num_candidate_pairs": len(pair_list),
                "counts": {eps: 0 for eps in epsilons},
                "pair_compare_time_sec": 0.0,
                "min_distance": math.nan,
                "p01_distance": math.nan,
                "p05_distance": math.nan,
                "median_distance": math.nan,
                "p95_distance": math.nan,
                "p99_distance": math.nan,
                "max_distance": math.nan,
                "quantile_method": "",
                "mean_embedding_norm": math.nan,
                "std_embedding_norm": math.nan,
            }
        total_time = time.perf_counter() - total_start
        for epsilon in epsilons:
            failed = int(compare["counts"][epsilon])
            row = {
                "track": "legacy_reproduction",
                "protocol": "legacy_neural",
                "dataset": args.dataset,
                "dataset_name": dataset_name,
                "model": "legacy_csgnn_original",
                "variant": "untrained_threshold",
                "seed": seed,
                "epsilon": epsilon,
                "pair_protocol": pair_protocol,
                "num_graphs": len(graphs),
                "num_candidate_pairs": compare["num_candidate_pairs"],
                "num_failed_pairs": failed,
                "failure_rate": failed / compare["num_candidate_pairs"] if compare["num_candidate_pairs"] else 0.0,
                "min_distance": compare["min_distance"],
                "p01_distance": compare["p01_distance"],
                "p05_distance": compare["p05_distance"],
                "median_distance": compare["median_distance"],
                "p95_distance": compare["p95_distance"],
                "p99_distance": compare["p99_distance"],
                "max_distance": compare["max_distance"],
                "mean_embedding_norm": compare["mean_embedding_norm"],
                "std_embedding_norm": compare["std_embedding_norm"],
                "embedding_time_sec": f"{embedding_time:.6f}",
                "pair_compare_time_sec": f"{float(compare['pair_compare_time_sec']):.6f}",
                "preprocess_time_sec": f"{preprocess_time:.6f}",
                "total_time_sec": f"{total_time:.6f}",
                "peak_gpu_mem_mb": f"{mem:.3f}",
                "device": str(device),
                "quantile_method": compare["quantile_method"],
                "run_status": status,
                "error": error,
            }
            rows.append(row)
            distance_rows.append(row.copy())
    return rows, sample_rows, distance_rows


def summarize_deterministic(rows: list[dict]) -> list[dict]:
    return rows


def summarize_legacy(rows: list[dict]) -> list[dict]:
    return rows


def write_dry_run_manifest(args: argparse.Namespace) -> Path:
    rows = []
    for dataset in [args.dataset]:
        graphs, dataset_name, _ = load_graphs_for_args(args)
        num_pairs = candidate_pair_count(dataset, len(graphs), limit_pairs=args.limit_pairs)
        if args.protocol == "deterministic":
            for method in args.methods:
                rows.append({
                    "track": "unified_deterministic",
                    "protocol": "deterministic",
                    "dataset": dataset,
                    "dataset_name": dataset_name,
                    "method/model": method,
                    "K": args.K,
                    "R": args.cycle_radius,
                    "seed": "",
                    "epsilon": "",
                    "num_graphs": len(graphs),
                    "num_candidate_pairs": num_pairs,
                    "estimated_preprocess_sec": "estimated",
                    "estimated_embedding_sec": "0",
                    "estimated_pair_compare_sec": "estimated_bucketed",
                    "estimated_total_sec": "estimated",
                    "estimated_peak_memory_mb": "estimated",
                    "command": " ".join(sys.argv),
                    "status": "estimated",
                })
        else:
            for seed in args.seeds:
                for epsilon in args.epsilon_grid:
                    rows.append({
                        "track": "legacy_reproduction",
                        "protocol": "legacy_neural",
                        "dataset": dataset,
                        "dataset_name": dataset_name,
                        "method/model": "legacy_csgnn_original",
                        "K": args.K,
                        "R": args.cycle_radius,
                        "seed": seed,
                        "epsilon": epsilon,
                        "num_graphs": len(graphs),
                        "num_candidate_pairs": num_pairs,
                        "estimated_preprocess_sec": "estimated",
                        "estimated_embedding_sec": "estimated",
                        "estimated_pair_compare_sec": "estimated_blockwise",
                        "estimated_total_sec": "estimated",
                        "estimated_peak_memory_mb": "estimated",
                        "command": " ".join(sys.argv),
                        "status": "estimated",
                    })
    path = REPO_ROOT / "results" / "synthetic_phase_c" / "phase_c_dry_run_manifest.csv"
    write_csv(path, MANIFEST_FIELDS, rows)
    return path


def output_paths(args: argparse.Namespace) -> dict[str, Path]:
    save_root = phase_root(Path(args.save_dir), args.protocol)
    if args.protocol == "deterministic":
        return {
            "runs": unique_path(save_root / "synthetic_deterministic_runs.csv", args.resume, args.skip_completed),
            "summary": unique_path(save_root / "synthetic_deterministic_summary.csv", args.resume, args.skip_completed),
            "collisions": unique_path(save_root / "synthetic_deterministic_collisions.csv", args.resume, args.skip_completed),
        }
    return {
        "runs": unique_path(save_root / "synthetic_legacy_threshold_runs.csv", args.resume, args.skip_completed),
        "summary": unique_path(save_root / "synthetic_legacy_threshold_summary.csv", args.resume, args.skip_completed),
        "failed_samples": unique_path(save_root / "synthetic_legacy_failed_pair_samples.csv", args.resume, args.skip_completed),
        "distance_summary": unique_path(save_root / "synthetic_legacy_distance_summary.csv", args.resume, args.skip_completed),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Protocol-correct synthetic deterministic and legacy-neural runner.")
    parser.add_argument("--protocol", choices=["deterministic", "legacy_neural"], default="legacy_neural")
    parser.add_argument("--dataset", choices=["EXP", "GRAPH8C", "SR25", "SR"], required=True)
    parser.add_argument("--dataset_name", default=None)
    parser.add_argument("--sr_name", default=None)
    parser.add_argument("--methods", nargs="+", default=DETERMINISTIC_METHODS)
    parser.add_argument("--model", default="CSGNN")
    parser.add_argument("--K", "--k", dest="K", type=int, default=3)
    parser.add_argument("--cycle_radius", "--radius", dest="cycle_radius", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epsilon_grid", nargs="+", type=float, default=DEFAULT_EPSILON_GRID)
    parser.add_argument("--pair_block_size", type=int, default=1024)
    parser.add_argument("--max_rounds", type=int, default=10)
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--limit_pairs", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--progress_every", type=int, default=0)
    parser.add_argument("--save_dir", default=str(REPO_ROOT / "results" / "synthetic_phase_c"))
    parser.add_argument("--log_dir", default=str(REPO_ROOT / "logs" / "synthetic_phase_c"))
    parser.add_argument("--cache_dir", default=str(REPO_ROOT / "cache" / "synthetic_phase_c"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip_completed", action="store_true")
    parser.add_argument("--threshold", type=float, default=None, help="Backward-compatible alias; prefer --epsilon_grid.")
    parser.add_argument("--untrained", action="store_true", default=True)
    parser.add_argument("--identity_aggregation", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.threshold is not None and args.epsilon_grid == DEFAULT_EPSILON_GRID:
        args.epsilon_grid = [args.threshold]
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        path = write_dry_run_manifest(args)
        print(f"dry_run_manifest={path}")
        return 0

    log_root = phase_root(Path(args.log_dir), args.protocol)
    log_root.mkdir(parents=True, exist_ok=True)
    log_path = unique_path(log_root / f"synthetic_{args.protocol}_{args.dataset}.log", args.resume, args.skip_completed)
    start = time.perf_counter()
    try:
        if args.protocol == "deterministic":
            rows, collisions, _ = run_deterministic(args)
            paths = output_paths(args)
            write_csv(paths["runs"], DETERMINISTIC_FIELDS, rows)
            write_csv(paths["summary"], DETERMINISTIC_FIELDS, summarize_deterministic(rows))
            write_csv(paths["collisions"], COLLISION_FIELDS, collisions)
            print(f"deterministic_runs={paths['runs']}")
            print(f"deterministic_summary={paths['summary']}")
            print(f"deterministic_collisions={paths['collisions']}")
        else:
            rows, samples, distance_rows = run_legacy(args)
            paths = output_paths(args)
            write_csv(paths["runs"], LEGACY_FIELDS, rows)
            write_csv(paths["summary"], LEGACY_FIELDS, summarize_legacy(rows))
            write_csv(paths["failed_samples"], FAILED_SAMPLE_FIELDS, samples)
            write_csv(paths["distance_summary"], LEGACY_FIELDS, distance_rows)
            print(f"legacy_runs={paths['runs']}")
            print(f"legacy_summary={paths['summary']}")
            print(f"legacy_failed_samples={paths['failed_samples']}")
            print(f"legacy_distance_summary={paths['distance_summary']}")
        status = "ok"
        error = ""
    except Exception as exc:
        status = "error"
        error = repr(exc)
        raise
    finally:
        log_path.write_text(
            "\n".join(
                [
                    f"protocol={args.protocol}",
                    f"dataset={args.dataset}",
                    f"dataset_name={dataset_name_for(args)}",
                    f"K={args.K} R={args.cycle_radius}",
                    f"status={status if 'status' in locals() else 'error'}",
                    f"error={error if 'error' in locals() else ''}",
                    f"elapsed_sec={time.perf_counter() - start:.6f}",
                    "sr_files=" + json.dumps([path.name for path in available_sr_files()]),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"log_path={log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
