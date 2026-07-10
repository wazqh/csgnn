from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime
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

from csgnn.dataset_registry import resolve_exp_data_path
from csgnn.experiment_harness import select_device, set_seed
from csgnn.experiment_timing import peak_gpu_mem_mb
from csgnn.synthetic_protocol import (
    CYCLE_ENUM_BACKEND,
    CYCLE_AWARE_METHODS,
    DEFAULT_EPSILON_GRID,
    DETERMINISTIC_METHODS,
    PATH_ENUM_BACKEND,
    available_sr_files,
    blockwise_threshold_counts,
    build_cycle_artifact_cache,
    candidate_pair_count,
    candidate_pairs,
    collision_buckets,
    collision_count_from_signatures,
    config_hash,
    deterministic_signatures,
    failed_pair_samples,
    git_commit,
    load_synthetic_graphs,
    methods_for_group,
    pair_protocol_for_dataset,
    slice_graphs,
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
    "artifact_compile_time_sec",
    "artifact_cache_hit",
    "artifact_cache_miss",
    "data_source",
    "data_path",
    "data_sha256",
    "data_upstream_commit",
    "data_validation_status",
    "git_commit",
    "config_hash",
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
    "data_source",
    "data_path",
    "data_sha256",
    "data_upstream_commit",
    "data_validation_status",
    "git_commit",
    "config_hash",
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

ESTIMATE_FIELDS = [
    "dataset",
    "method_group",
    "num_probe_graphs",
    "full_num_graphs",
    "cold_cache_sec",
    "warm_cache_sec",
    "estimated_full_cold_sec",
    "estimated_full_warm_sec",
    "estimated_cache_size_mb",
    "estimated_peak_memory_mb",
    "estimate_method",
    "command",
]

EXECUTION_FIELDS = [
    "track",
    "dataset",
    "method",
    "seed",
    "epsilon",
    "status",
    "checkpoint_path",
    "result_path",
    "log_path",
    "start_time",
    "end_time",
    "runtime_sec",
    "device",
    "notes",
]


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict], atomic: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_suffix(path.suffix + ".partial") if atomic else path
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    if atomic:
        target.replace(path)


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
    graphs, dataset_name, pair_protocol = load_synthetic_graphs(
        args.dataset,
        dataset_name=args.dataset_name,
        sr_name=args.sr_name,
        limit_graphs=limit_graphs,
        limit_pairs=args.limit_pairs,
        data_path=args.data_path,
        allow_truncated_smoke=args.allow_truncated_smoke or args.smoke,
    )
    return slice_graphs(graphs, args.graph_start, args.graph_end), dataset_name, pair_protocol


def data_provenance_for_args(args: argparse.Namespace) -> dict:
    if args.dataset != "EXP":
        return {
            "data_source": "",
            "data_path": "",
            "data_sha256": "",
            "data_upstream_commit": "",
            "data_validation_status": "",
        }
    full_run = args.limit_graphs is None and args.limit_pairs is None and args.graph_start is None and args.graph_end is None
    resolution = resolve_exp_data_path(
        data_path=args.data_path,
        full_run=full_run,
        allow_truncated_smoke=args.allow_truncated_smoke or args.smoke or not full_run,
    )
    return {
        "data_source": resolution.data_source,
        "data_path": str(resolution.path),
        "data_sha256": resolution.data_sha256,
        "data_upstream_commit": resolution.data_upstream_commit,
        "data_validation_status": resolution.data_validation_status,
    }


def run_config(args: argparse.Namespace) -> dict:
    return {
        "protocol": args.protocol,
        "dataset": args.dataset,
        "dataset_name": args.dataset_name,
        "sr_name": args.sr_name,
        "methods": args.methods,
        "method_group": args.method_group,
        "K": args.K,
        "R": args.cycle_radius,
        "seeds": args.seeds,
        "epsilon_grid": args.epsilon_grid,
        "pair_block_size": args.pair_block_size,
        "limit_graphs": args.limit_graphs,
        "limit_pairs": args.limit_pairs,
        "graph_start": args.graph_start,
        "graph_end": args.graph_end,
        "data_path": getattr(args, "data_path", None),
        "allow_truncated_smoke": getattr(args, "allow_truncated_smoke", False),
    }


def checkpoint_path(args: argparse.Namespace, method: str, seed: int | str = "") -> Path:
    cfg_hash = config_hash(run_config(args) | {"method": method, "seed": seed})
    track = "unified_deterministic" if args.protocol == "deterministic" else "legacy_reproduction"
    name = f"{track}_{args.dataset}_{method}_K{args.K}_R{args.cycle_radius}_seed{seed}_{cfg_hash}.json"
    return Path(args.cache_dir) / "checkpoints" / name


def write_checkpoint(args: argparse.Namespace, method: str, payload: dict, seed: int | str = "") -> Path:
    path = checkpoint_path(args, method, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg_hash = config_hash(run_config(args) | {"method": method, "seed": seed})
    payload = dict(payload)
    payload.update({
        "configuration_hash": cfg_hash,
        "git_commit": git_commit(REPO_ROOT),
        "protocol": args.protocol,
        "dataset": args.dataset,
        "method": method,
        "seed": seed,
    })
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_checkpoint(args: argparse.Namespace, method: str, seed: int | str = "") -> dict | None:
    path = checkpoint_path(args, method, seed)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = config_hash(run_config(args) | {"method": method, "seed": seed})
    if payload.get("configuration_hash") != expected:
        raise RuntimeError(f"Checkpoint config hash mismatch for {path}")
    return payload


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
    selected_methods = methods_for_group(args.method_group, args.methods)
    cycle_cache = None
    if any(method in CYCLE_AWARE_METHODS for method in selected_methods):
        cycle_cache = build_cycle_artifact_cache(graphs, args.cycle_radius)
    phase_start = time.perf_counter()
    cfg_hash = config_hash(run_config(args))
    commit = git_commit(REPO_ROOT)
    provenance = data_provenance_for_args(args)
    for method_idx, method in enumerate(selected_methods):
        if args.resume:
            checkpoint = read_checkpoint(args, method)
            if checkpoint and checkpoint.get("run_status") == "ok":
                rows.extend(checkpoint.get("rows", []))
                collision_rows.extend(checkpoint.get("collision_rows", []))
                continue
        if method not in DETERMINISTIC_METHODS:
            raise NotImplementedError(f"Deterministic method {method!r} is not implemented")
        if args.progress_every:
            print(json.dumps({
                "dataset": args.dataset,
                "method": method,
                "processed_graphs": len(graphs),
                "total_graphs": len(graphs),
                "processed_pairs": expected_denominator,
                "elapsed_sec": time.perf_counter() - phase_start,
                "avg_sec_per_graph": (time.perf_counter() - phase_start) / max(1, len(graphs)),
                "estimated_remaining_sec": 0,
                "cache_hits": int(cycle_cache.get("artifact_cache_hit", 0)) if cycle_cache else 0,
                "cache_misses": int(cycle_cache.get("artifact_cache_miss", 0)) if cycle_cache else 0,
                "current_output_path": str(output_paths(args)["runs"]),
            }))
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
                cycle_artifact_cache=cycle_cache if method in CYCLE_AWARE_METHODS else None,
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
        row = {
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
            "artifact_compile_time_sec": f"{float(result.get('artifact_compile_time_sec', 0.0)):.6f}",
            "artifact_cache_hit": result.get("artifact_cache_hit", 0),
            "artifact_cache_miss": result.get("artifact_cache_miss", 0),
            **provenance,
            "git_commit": commit,
            "config_hash": cfg_hash,
            "run_status": status,
            "error": error,
        }
        rows.append(row)
        method_collision_rows = [item for item in collision_rows if item["method"] == method]
        ckpt_path = write_checkpoint(args, method, {"run_status": status, "rows": [row], "collision_rows": method_collision_rows})
        if args.max_wall_minutes > 0 and (time.perf_counter() - phase_start) >= args.max_wall_minutes * 60:
            row = dict(row)
            row["run_status"] = "checkpointed"
            row["error"] = f"max_wall_minutes reached; checkpoint={ckpt_path}"
            rows[-1] = row
            write_checkpoint(args, method, {"run_status": "checkpointed", "rows": [row], "collision_rows": method_collision_rows})
            return rows, collision_rows, []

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
        torch.manual_seed(seed)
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
    cfg_hash = config_hash(run_config(args))
    commit = git_commit(REPO_ROOT)
    provenance = data_provenance_for_args(args)
    phase_start = time.perf_counter()
    for seed in args.seeds:
        if args.resume:
            checkpoint = read_checkpoint(args, "legacy_csgnn_original", seed)
            if checkpoint and checkpoint.get("run_status") == "ok":
                rows.extend(checkpoint.get("rows", []))
                sample_rows.extend(checkpoint.get("sample_rows", []))
                distance_rows.extend(checkpoint.get("distance_rows", []))
                continue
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
                **provenance,
                "git_commit": commit,
                "config_hash": cfg_hash,
                "run_status": status,
                "error": error,
            }
            rows.append(row)
            distance_rows.append(row.copy())
        seed_rows = [row for row in rows if str(row["seed"]) == str(seed)]
        seed_samples = [row for row in sample_rows if str(row["seed"]) == str(seed)]
        seed_distance = [row for row in distance_rows if str(row["seed"]) == str(seed)]
        write_checkpoint(
            args,
            "legacy_csgnn_original",
            {"run_status": status, "rows": seed_rows, "sample_rows": seed_samples, "distance_rows": seed_distance},
            seed,
        )
        if args.max_wall_minutes > 0 and (time.perf_counter() - phase_start) >= args.max_wall_minutes * 60:
            for row in seed_rows:
                row["run_status"] = "checkpointed"
                row["error"] = "max_wall_minutes reached"
            return rows, sample_rows, distance_rows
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


def write_production_estimate(args: argparse.Namespace) -> Path:
    rows = []
    probe_graphs, dataset_name, _ = load_graphs_for_args(args)
    full_load_error = ""
    try:
        full_graphs, _, _ = load_synthetic_graphs(
            args.dataset,
            dataset_name=args.dataset_name,
            sr_name=args.sr_name,
            data_path=args.data_path,
            allow_truncated_smoke=args.allow_truncated_smoke,
        )
        full_num_graphs = len(full_graphs)
    except Exception as exc:
        full_load_error = repr(exc)
        full_num_graphs = 0
    group = args.method_group
    start = time.perf_counter()
    if args.protocol == "deterministic":
        cycle_cache = build_cycle_artifact_cache(probe_graphs, args.cycle_radius) if group in {"C", "all"} else None
        elapsed = time.perf_counter() - start
    else:
        elapsed = 0.0
        cycle_cache = None
    scale = full_num_graphs / max(1, len(probe_graphs)) if full_num_graphs else 0.0
    rows.append({
        "dataset": args.dataset,
        "method_group": group,
        "num_probe_graphs": len(probe_graphs),
        "full_num_graphs": full_num_graphs,
        "cold_cache_sec": f"{elapsed:.6f}",
        "warm_cache_sec": "0.000000",
        "estimated_full_cold_sec": f"{elapsed * scale:.6f}",
        "estimated_full_warm_sec": "estimated",
        "estimated_cache_size_mb": "estimated",
        "estimated_peak_memory_mb": "estimated",
        "estimate_method": f"blocked_full_load:{full_load_error}" if full_load_error else "linear_probe_scaling",
        "command": " ".join(sys.argv),
    })
    path = REPO_ROOT / "results" / "synthetic_phase_c" / "phase_c_production_estimate.csv"
    existing = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    write_csv(path, ESTIMATE_FIELDS, existing + rows)
    return path


def append_execution_manifest(
    args: argparse.Namespace,
    rows: list[dict],
    result_path: Path,
    log_path: Path,
    start_time: str,
    end_time: str,
    runtime_sec: float,
) -> Path:
    manifest_path = REPO_ROOT / "results" / "synthetic_phase_c" / "phase_c_execution_manifest.csv"
    existing = []
    if manifest_path.exists():
        with manifest_path.open("r", newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))

    entries = []
    for row in rows:
        if args.protocol == "deterministic":
            method = row.get("method", "")
            seed = ""
            epsilon = ""
            checkpoint = checkpoint_path(args, method)
            device = "cpu"
        else:
            method = row.get("model", "")
            seed = str(row.get("seed", ""))
            epsilon = str(row.get("epsilon", ""))
            checkpoint = checkpoint_path(args, "legacy_csgnn_original", seed)
            device = row.get("device", "")
        entries.append({
            "track": row.get("track", ""),
            "dataset": row.get("dataset", args.dataset),
            "method": method,
            "seed": seed,
            "epsilon": epsilon,
            "status": row.get("run_status", ""),
            "checkpoint_path": str(checkpoint),
            "result_path": str(result_path),
            "log_path": str(log_path),
            "start_time": start_time,
            "end_time": end_time,
            "runtime_sec": f"{runtime_sec:.6f}",
            "device": device,
            "notes": row.get("error", ""),
        })

    seen = set()
    merged = []
    for entry in existing + entries:
        key = (
            entry.get("track"),
            entry.get("dataset"),
            entry.get("method"),
            entry.get("seed"),
            entry.get("epsilon"),
            entry.get("result_path"),
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(entry)
    write_csv(manifest_path, EXECUTION_FIELDS, merged)
    return manifest_path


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
    parser.add_argument("--method_group", choices=["P", "C", "all"], default="all")
    parser.add_argument("--model", default="CSGNN")
    parser.add_argument("--K", "--k", dest="K", type=int, default=3)
    parser.add_argument("--cycle_radius", "--radius", dest="cycle_radius", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epsilon_grid", nargs="+", type=float, default=DEFAULT_EPSILON_GRID)
    parser.add_argument("--pair_block_size", type=int, default=1024)
    parser.add_argument("--max_rounds", type=int, default=10)
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--limit_pairs", type=int, default=None)
    parser.add_argument("--graph_start", type=int, default=None)
    parser.add_argument("--graph_end", type=int, default=None)
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--allow_truncated_smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--progress_every", type=int, default=0)
    parser.add_argument("--checkpoint_every", type=int, default=100)
    parser.add_argument("--max_wall_minutes", type=float, default=0.0)
    parser.add_argument("--save_dir", default=str(REPO_ROOT / "results" / "synthetic_phase_c"))
    parser.add_argument("--log_dir", default=str(REPO_ROOT / "logs" / "synthetic_phase_c"))
    parser.add_argument("--cache_dir", default=str(REPO_ROOT / "cache" / "synthetic_phase_c"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--production_estimate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip_completed", action="store_true")
    parser.add_argument("--atomic_write", action=argparse.BooleanOptionalAction, default=True)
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
    if args.production_estimate:
        path = write_production_estimate(args)
        print(f"production_estimate={path}")
        return 0

    log_root = phase_root(Path(args.log_dir), args.protocol)
    log_root.mkdir(parents=True, exist_ok=True)
    log_path = unique_path(log_root / f"synthetic_{args.protocol}_{args.dataset}.log", args.resume, args.skip_completed)
    start = time.perf_counter()
    start_time = datetime.now().isoformat(timespec="seconds")
    try:
        if args.protocol == "deterministic":
            rows, collisions, _ = run_deterministic(args)
            paths = output_paths(args)
            write_csv(paths["runs"], DETERMINISTIC_FIELDS, rows, atomic=args.atomic_write)
            write_csv(paths["summary"], DETERMINISTIC_FIELDS, summarize_deterministic(rows), atomic=args.atomic_write)
            write_csv(paths["collisions"], COLLISION_FIELDS, collisions, atomic=args.atomic_write)
            manifest_path = append_execution_manifest(
                args,
                rows,
                paths["runs"],
                log_path,
                start_time,
                datetime.now().isoformat(timespec="seconds"),
                time.perf_counter() - start,
            )
            print(f"deterministic_runs={paths['runs']}")
            print(f"deterministic_summary={paths['summary']}")
            print(f"deterministic_collisions={paths['collisions']}")
            print(f"execution_manifest={manifest_path}")
        else:
            rows, samples, distance_rows = run_legacy(args)
            paths = output_paths(args)
            write_csv(paths["runs"], LEGACY_FIELDS, rows, atomic=args.atomic_write)
            write_csv(paths["summary"], LEGACY_FIELDS, summarize_legacy(rows), atomic=args.atomic_write)
            write_csv(paths["failed_samples"], FAILED_SAMPLE_FIELDS, samples, atomic=args.atomic_write)
            write_csv(paths["distance_summary"], LEGACY_FIELDS, distance_rows, atomic=args.atomic_write)
            manifest_path = append_execution_manifest(
                args,
                rows,
                paths["runs"],
                log_path,
                start_time,
                datetime.now().isoformat(timespec="seconds"),
                time.perf_counter() - start,
            )
            print(f"legacy_runs={paths['runs']}")
            print(f"legacy_summary={paths['summary']}")
            print(f"legacy_failed_samples={paths['failed_samples']}")
            print(f"legacy_distance_summary={paths['distance_summary']}")
            print(f"execution_manifest={manifest_path}")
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
