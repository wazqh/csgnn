from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import networkx as nx
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = REPO_ROOT / "codes"
sys.path.insert(0, str(REPO_CODES))

from csgnn.cem_adapters import CCFeatAdapter, HopStratifiedAdapter
from csgnn.cem_preprocessing import bfs_hop_edge_index
from csgnn.cem_variants import CYCLE_ENUM_BACKEND, PATH_ENUM_BACKEND_CP, PATHMASK_BACKEND_BFS, require_variant, variant_metadata
from csgnn.experiment_harness import select_device, set_seed
from csgnn.experiment_timing import peak_gpu_mem_mb
from scripts.check_molecular_environment import build_report as build_molecular_environment_report


RUN_FIELDS = [
    "track", "dataset", "protocol", "backbone", "variant", "seed", "split_source",
    "train_size", "valid_size", "test_size", "metric", "valid_value", "test_value", "best_epoch",
    "metric_status", "selection_metric", "test_evaluations", "checkpoint_selection_split",
    "num_params", "epochs", "batch_size", "lr", "weight_decay", "hidden_dim", "num_layers", "dropout",
    "path_radius_K", "cycle_radius_R", "pathmask_backend", "path_enum_backend", "cycle_enum_backend",
    "num_chordless_cycles", "num_cp_support_edges", "num_cc_support_edges",
    "path_compile_time_sec", "cycle_enum_time_sec", "feature_build_time_sec", "preprocess_time_sec",
    "train_time_sec", "eval_time_sec", "inference_time_sec", "total_time_sec", "total_wall_time_sec",
    "cache_state", "cold_preprocess_time_sec", "warm_artifact_load_time_sec",
    "peak_gpu_mem_mb", "peak_cpu_mem_mb", "cache_hit", "cache_miss",
    "edge_index_preserved", "edge_attr_preserved",
    "device", "git_commit", "config_hash", "run_status", "error",
    "numpy_version", "rdkit_distribution", "rdkit_version", "ogb_version", "torch_version", "pyg_version",
    "environment_abi_status", "environment_preflight_passed",
    "smoke_only", "integration_smoke", "exclude_from_final_summary", "limit_graphs", "legacy_fidelity",
    "pilot_only", "configuration_selection_source", "test_used_for_configuration_selection",
    "target_num_params", "actual_num_params", "absolute_param_difference",
    "parameter_difference_pct", "parameter_match_status",
    "smoke_subset_seed", "smoke_subset_class_aware",
    "smoke_train_size", "smoke_valid_size", "smoke_test_size",
    "smoke_train_positive", "smoke_train_negative",
    "smoke_valid_positive", "smoke_valid_negative",
    "smoke_test_positive", "smoke_test_negative",
]

SUMMARY_FIELDS = [
    "track", "dataset", "backbone", "variant", "num_runs", "valid_mean", "valid_std",
    "test_mean", "test_std", "test_stderr", "ci_method", "test_ci95_low", "test_ci95_high",
    "small_sample_warning",
    "mean_delta_vs_base", "delta_ci95_low", "delta_ci95_high", "seeds",
    "path_radius_K", "cycle_radius_R", "run_status",
]

EPOCH_FIELDS = [
    "track", "dataset", "protocol", "backbone", "variant", "seed", "epoch",
    "train_loss", "valid_rocauc", "is_best_epoch", "validation_improved",
    "learning_rate", "epoch_train_time_sec", "epoch_valid_time_sec",
    "checkpoint_saved", "run_status", "error", "config_hash",
]

CACHE_PRECOMPUTE_FIELDS = [
    "dataset", "variant", "path_radius_K", "cycle_radius_R", "num_graphs",
    "expected_cache_files", "cache_files", "cache_complete", "cache_size_mb",
    "cache_state", "cache_hit", "cache_miss", "cold_preprocess_time_sec",
    "warm_artifact_load_time_sec", "edge_index_preserved", "edge_attr_preserved",
    "run_status", "error",
]

COST_MANIFEST_FIELDS = [
    "mode", "variants", "seeds", "epochs", "patience", "num_runs",
    "estimated_gpu_hours", "expected_cache_reuse", "expected_cache_size_mb",
    "expected_peak_gpu_mem_mb", "command", "status",
]

MOLHIV_NUM_GRAPHS = 41127
STRUCTURAL_CACHE_VARIANTS = {"ccfeat_binary_count", "pathmask_bfs", "full_cem_bfs_cc"}

STUDENT_T_975 = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818356,
    6: 2.4469118511,
    7: 2.3646242510,
    8: 2.3060041350,
    9: 2.2621571627,
    10: 2.2281388519,
}


def git_commit() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def stable_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def molecular_environment_metadata(strict: bool = True) -> dict[str, Any]:
    report = build_molecular_environment_report()
    versions = report.get("versions", {})
    meta = {
        "numpy_version": versions.get("numpy", ""),
        "rdkit_distribution": versions.get("rdkit_distribution", ""),
        "rdkit_version": versions.get("rdkit_version", ""),
        "ogb_version": versions.get("ogb", ""),
        "torch_version": versions.get("torch", ""),
        "pyg_version": versions.get("torch-geometric", ""),
        "environment_abi_status": report.get("environment_abi_status", "unknown"),
        "environment_preflight_passed": bool(report.get("environment_preflight_passed", False)),
    }
    if strict and not meta["environment_preflight_passed"]:
        forbidden = ",".join(report.get("forbidden_abi_strings_detected", []))
        raise RuntimeError(
            "Molecular environment preflight failed before MolHIV data loading: "
            f"environment_abi_status={meta['environment_abi_status']} forbidden={forbidden}"
        )
    return meta


def merge_csv_by_key(path: Path, fieldnames: list[str], rows: list[dict], key_fields: tuple[str, ...]) -> None:
    existing = read_csv(path)
    merged = {tuple(row.get(field, "") for field in key_fields): row for row in existing}
    for row in rows:
        merged[tuple(str(row.get(field, "")) for field in key_fields)] = row
    write_csv(path, fieldnames, list(merged.values()))


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def unique_path(path: Path, resume: bool = False, skip_completed: bool = False) -> Path:
    if resume or skip_completed or not path.exists():
        return path
    for idx in range(1, 1000):
        candidate = path.with_name(f"{path.stem}_run{idx}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate output path for {path}")


def load_dataset(data_root: str | Path) -> tuple[Any, dict, Any]:
    from ogb.graphproppred import Evaluator, PygGraphPropPredDataset

    original_torch_load = torch.load

    def _torch_load_compat(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = _torch_load_compat
    try:
        dataset = PygGraphPropPredDataset(name="ogbg-molhiv", root=str(data_root))
    finally:
        torch.load = original_torch_load
    split = dataset.get_idx_split()
    evaluator = Evaluator(name="ogbg-molhiv")
    return dataset, split, evaluator


def split_indices(split: dict, limit_graphs: int | None = None) -> dict[str, torch.Tensor]:
    out = {key: value.clone() for key, value in split.items()}
    if limit_graphs is None:
        return out
    allowed = set(range(int(limit_graphs)))
    for key, value in out.items():
        kept = [int(idx) for idx in value.tolist() if int(idx) in allowed]
        out[key] = torch.tensor(kept, dtype=torch.long)
    return out


def label_stats_for_indices(y: torch.Tensor, indices: torch.Tensor | list[int]) -> dict[str, Any]:
    if not isinstance(indices, torch.Tensor):
        indices = torch.tensor(list(indices), dtype=torch.long)
    if indices.numel() == 0:
        labels = torch.empty((0,), dtype=torch.float)
    else:
        labels = y[indices].float().view(-1)
    missing = torch.isnan(labels)
    valid = labels[~missing]
    positives = int((valid == 1).sum().item())
    negatives = int((valid == 0).sum().item())
    return {
        "num_graphs": int(indices.numel()),
        "num_positive": positives,
        "num_negative": negatives,
        "num_missing": int(missing.sum().item()),
        "rocauc_defined": bool(positives > 0 and negatives > 0),
    }


def _deterministic_sample(values: list[int], count: int, seed: int, salt: str) -> list[int]:
    if count <= 0:
        return []
    rng_seed = int(hashlib.sha256(f"{seed}:{salt}".encode("utf-8")).hexdigest()[:16], 16)
    rng = np.random.default_rng(rng_seed)
    values = list(values)
    if not values:
        return []
    order = rng.permutation(len(values)).tolist()
    return [values[i] for i in order[: min(count, len(values))]]


def _class_aware_indices_for_split(
    split_name: str,
    official_indices: torch.Tensor,
    y: torch.Tensor,
    requested_size: int,
    seed: int,
) -> torch.Tensor:
    requested_size = int(requested_size)
    official = [int(idx) for idx in official_indices.tolist()]
    if requested_size <= 0 or not official:
        return torch.empty((0,), dtype=torch.long)
    labels = y[official_indices].float().view(-1)
    valid_mask = ~torch.isnan(labels)
    pos = [idx for idx, label, valid in zip(official, labels.tolist(), valid_mask.tolist()) if valid and label == 1.0]
    neg = [idx for idx, label, valid in zip(official, labels.tolist(), valid_mask.tolist()) if valid and label == 0.0]
    preferred = {"train": (4, 4), "valid": (2, 2), "test": (2, 2)}.get(split_name, (1, 1))
    if pos and neg and requested_size >= 2:
        min_pos = min(preferred[0], len(pos), max(1, requested_size - 1))
        min_neg = min(preferred[1], len(neg), max(1, requested_size - min_pos))
        while min_pos + min_neg > requested_size:
            if min_pos >= min_neg and min_pos > 1:
                min_pos -= 1
            elif min_neg > 1:
                min_neg -= 1
            else:
                break
    else:
        min_pos = 0
        min_neg = 0
    selected = []
    selected.extend(_deterministic_sample(pos, min_pos, seed, f"{split_name}:pos"))
    selected.extend(_deterministic_sample(neg, min_neg, seed, f"{split_name}:neg"))
    selected_set = set(selected)
    remaining = [idx for idx in official if idx not in selected_set]
    selected.extend(_deterministic_sample(remaining, requested_size - len(selected), seed, f"{split_name}:fill"))
    return torch.tensor(selected[:requested_size], dtype=torch.long)


def build_class_aware_smoke_split(
    split: dict,
    y: torch.Tensor,
    *,
    train_size: int,
    valid_size: int,
    test_size: int,
    seed: int,
    cache_dir: str | Path,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], Path]:
    sizes = {"train": int(train_size), "valid": int(valid_size), "test": int(test_size)}
    selected = {
        key: _class_aware_indices_for_split(key, split[key], y, sizes[key], seed)
        for key in ("train", "valid", "test")
    }
    for key in ("train", "valid", "test"):
        official_set = set(int(idx) for idx in split[key].tolist())
        selected_set = set(int(idx) for idx in selected[key].tolist())
        if not selected_set.issubset(official_set):
            raise RuntimeError(f"Smoke subset for {key} left the official OGB split")
    stats = {key: label_stats_for_indices(y, selected[key]) for key in ("train", "valid", "test")}
    meta: dict[str, Any] = {
        "smoke_subset_seed": int(seed),
        "smoke_subset_class_aware": True,
        "smoke_train_size": int(selected["train"].numel()),
        "smoke_valid_size": int(selected["valid"].numel()),
        "smoke_test_size": int(selected["test"].numel()),
        "smoke_train_positive": stats["train"]["num_positive"],
        "smoke_train_negative": stats["train"]["num_negative"],
        "smoke_valid_positive": stats["valid"]["num_positive"],
        "smoke_valid_negative": stats["valid"]["num_negative"],
        "smoke_test_positive": stats["test"]["num_positive"],
        "smoke_test_negative": stats["test"]["num_negative"],
    }
    cache_root = Path(cache_dir) / "splits"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / (
        f"molhiv_smoke_seed{seed}_train{train_size}_valid{valid_size}_test{test_size}.json"
    )
    payload = {
        "dataset": "ogbg-molhiv",
        "source": "class_aware_subset_of_official_ogb_splits",
        "seed": int(seed),
        "sizes": sizes,
        "indices": {key: [int(idx) for idx in value.tolist()] for key, value in selected.items()},
        "stats": stats,
    }
    cache_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return selected, meta, cache_path


def split_label_diagnostic_rows(split: dict, y: torch.Tensor, *, mode: str) -> list[dict]:
    rows = []
    for key in ("train", "valid", "test"):
        stats = label_stats_for_indices(y, split[key])
        rows.append({
            "mode": mode,
            "split": key,
            "num_graphs": stats["num_graphs"],
            "num_positive": stats["num_positive"],
            "num_negative": stats["num_negative"],
            "num_missing": stats["num_missing"],
            "rocauc_defined": stats["rocauc_defined"],
        })
    return rows


def write_split_diagnostics(args: argparse.Namespace) -> Path:
    dataset, split, _ = load_dataset(args.data_root)
    y = dataset.data.y
    if args.diagnose_naive_limit:
        selected = split_indices(split, args.limit_graphs)
        mode = f"naive_first_n_limit_{args.limit_graphs}"
    elif args.smoke:
        selected, _, _ = build_class_aware_smoke_split(
            split,
            y,
            train_size=args.smoke_train_size,
            valid_size=args.smoke_valid_size,
            test_size=args.smoke_test_size,
            seed=args.smoke_subset_seed,
            cache_dir=args.cache_dir,
        )
        mode = "class_aware_smoke_subset"
    else:
        selected = split_indices(split, args.limit_graphs)
        mode = "official_ogb_split" if args.limit_graphs is None else f"naive_first_n_limit_{args.limit_graphs}"
    rows = split_label_diagnostic_rows(selected, y, mode=mode)
    path = Path(args.save_dir) / "molhiv_smoke_split_diagnostic.csv"
    existing = read_csv(path)
    write_csv(path, ["mode", "split", "num_graphs", "num_positive", "num_negative", "num_missing", "rocauc_defined"], existing + rows)
    return path


def mask_nan_labels(y_true: torch.Tensor, y_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mask = ~torch.isnan(y_true)
    return y_true[mask], y_pred[mask]


def rocauc_precondition(y_true: torch.Tensor) -> dict[str, Any]:
    flat = y_true.float().view(-1)
    missing = torch.isnan(flat)
    valid = flat[~missing]
    positives = int((valid == 1).sum().item())
    negatives = int((valid == 0).sum().item())
    return {
        "num_positive": positives,
        "num_negative": negatives,
        "num_missing": int(missing.sum().item()),
        "rocauc_defined": bool(positives > 0 and negatives > 0),
    }


def ensure_rocauc_defined(y_true: torch.Tensor, *, split_name: str, protocol: str) -> dict[str, Any]:
    stats = rocauc_precondition(y_true)
    if not stats["rocauc_defined"] and protocol != "smoke":
        raise ValueError(
            "ROC-AUC is undefined for "
            f"{split_name}: positives={stats['num_positive']} "
            f"negatives={stats['num_negative']} missing={stats['num_missing']}"
        )
    return stats


def evaluator_rocauc(evaluator: Any, y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    ensure_rocauc_defined(y_true, split_name="unknown", protocol="full")
    return float(evaluator.eval({"y_true": y_true.detach().cpu(), "y_pred": y_pred.detach().cpu()})["rocauc"])


def student_t_critical_975(df: int) -> tuple[float | None, str]:
    if df <= 0:
        return None, "undefined_df_lt_1"
    try:
        from scipy import stats

        return float(stats.t.ppf(0.975, df)), "scipy"
    except Exception:
        if df in STUDENT_T_975:
            return STUDENT_T_975[df], "internal_table"
    return None, "missing_critical_value"


def ci95_interval(values: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if not math.isnan(float(value))]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "mean": "",
            "std": "",
            "stderr": "",
            "ci_method": "undefined_n_lt_2",
            "ci95_low": "",
            "ci95_high": "",
            "low": "",
            "high": "",
            "small_sample_warning": True,
            "ci_critical_source": "undefined",
        }
    mean = statistics.mean(clean)
    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "std": "",
            "stderr": "",
            "ci_method": "undefined_n_lt_2",
            "ci95_low": "",
            "ci95_high": "",
            "low": "",
            "high": "",
            "small_sample_warning": True,
            "ci_critical_source": "undefined",
        }
    std = statistics.stdev(clean)
    stderr = std / math.sqrt(n)
    crit, source = student_t_critical_975(n - 1)
    if crit is None:
        return {
            "n": n,
            "mean": mean,
            "std": std,
            "stderr": stderr,
            "ci_method": "undefined_t_critical",
            "ci95_low": "",
            "ci95_high": "",
            "low": "",
            "high": "",
            "small_sample_warning": n < 5,
            "ci_critical_source": source,
        }
    low = mean - crit * stderr
    high = mean + crit * stderr
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "stderr": stderr,
        "ci_method": "student_t",
        "ci95_low": low,
        "ci95_high": high,
        "low": low,
        "high": high,
        "small_sample_warning": n < 5,
        "ci_critical_source": source,
    }


def matched_seed_deltas(rows: list[dict], treatment_variant: str, control_variant: str = "base", metric_field: str = "test_value") -> list[dict]:
    treatment = {str(row["seed"]): row for row in rows if row.get("variant") == treatment_variant and row.get(metric_field, "") != ""}
    control = {str(row["seed"]): row for row in rows if row.get("variant") == control_variant and row.get(metric_field, "") != ""}
    out = []
    for seed in sorted(set(treatment).intersection(control), key=lambda item: int(item) if str(item).isdigit() else str(item)):
        delta = float(treatment[seed][metric_field]) - float(control[seed][metric_field])
        out.append({
            "seed": seed,
            "treatment_value": float(treatment[seed][metric_field]),
            "control_value": float(control[seed][metric_field]),
            "delta": delta,
        })
    return out


def paired_delta_ci(rows: list[dict], treatment_variant: str, control_variant: str = "base", metric_field: str = "test_value") -> dict[str, Any]:
    deltas = matched_seed_deltas(rows, treatment_variant, control_variant, metric_field)
    values = [row["delta"] for row in deltas]
    ci = ci95_interval(values)
    return {
        "num_matched_seeds": len(deltas),
        "mean_delta": ci["mean"],
        "std_delta": ci["std"],
        "delta_stderr": ci["stderr"],
        "ci_method": ci["ci_method"],
        "delta_ci95_low": ci["ci95_low"],
        "delta_ci95_high": ci["ci95_high"],
        "small_sample_warning": ci["small_sample_warning"],
        "matched_seeds": "|".join(str(row["seed"]) for row in deltas),
    }


def variant_uses_structural_cache(variant: str) -> bool:
    spec = require_variant(variant)
    return bool(spec.use_pathmask or spec.use_ccfeat)


def neutral_adapter_num_params(hidden_dim: int, width: int) -> int:
    return hidden_dim * width + width + width * hidden_dim + hidden_dim


def choose_neutral_adapter_width(hidden_dim: int, *, target_extra_params: int = 9091, max_width: int = 512) -> int:
    candidates = range(1, max_width + 1)
    return min(candidates, key=lambda width: abs(neutral_adapter_num_params(hidden_dim, width) - target_extra_params))


def graph_to_nx(data: Data) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(int(data.num_nodes)))
    edges = data.edge_index.t().detach().cpu().tolist()
    graph.add_edges_from((int(u), int(v)) for u, v in edges if int(u) != int(v))
    return graph


def chordless_cycle_features(graph: nx.Graph, cycle_radius: int) -> tuple[torch.Tensor, int, float, float, int]:
    cycle_start = time.perf_counter()
    cycles = [tuple(cycle) for cycle in nx.chordless_cycles(graph, length_bound=max(3, int(cycle_radius)))]
    cycle_time = time.perf_counter() - cycle_start
    feat_start = time.perf_counter()
    lengths = list(range(3, max(3, int(cycle_radius)) + 1))
    col = {length: idx for idx, length in enumerate(lengths)}
    counts = torch.zeros((graph.number_of_nodes(), len(lengths)), dtype=torch.float)
    support_edges = 0
    for cycle in cycles:
        c = col.get(len(cycle))
        if c is None:
            continue
        support_edges += len(cycle) * (len(cycle) - 1)
        for node in cycle:
            counts[int(node), c] += 1.0
    binary = (counts > 0).float()
    feat = torch.cat([binary, torch.log1p(counts)], dim=1)
    return feat, len(cycles), cycle_time, time.perf_counter() - feat_start, support_edges


def prepare_graph(
    data: Data,
    *,
    graph_id: int,
    variant: str,
    path_radius: int,
    cycle_radius: int,
) -> tuple[Data, dict]:
    spec = require_variant(variant)
    original_edge_index = data.edge_index.detach().cpu().clone()
    original_edge_attr = data.edge_attr.detach().cpu().clone() if getattr(data, "edge_attr", None) is not None else None
    out = data.clone()
    graph = graph_to_nx(data)
    meta = {
        "num_chordless_cycles": 0,
        "num_cp_support_edges": 0,
        "num_cc_support_edges": 0,
        "path_compile_time_sec": 0.0,
        "cycle_enum_time_sec": 0.0,
        "feature_build_time_sec": 0.0,
        "preprocess_time_sec": 0.0,
        "edge_index_preserved": True,
        "edge_attr_preserved": True,
    }
    total_start = time.perf_counter()
    if spec.use_pathmask:
        path_start = time.perf_counter()
        hops = bfs_hop_edge_index(graph, path_radius)
        meta["path_compile_time_sec"] = time.perf_counter() - path_start
        for hop, edge_index in hops.items():
            setattr(out, f"hop_edge_index_{hop}", edge_index)
        meta["num_cp_support_edges"] = sum(int(edge_index.size(1)) for edge_index in hops.values())
    if spec.use_ccfeat:
        feat, ncycles, cycle_t, feat_t, cc_edges = chordless_cycle_features(graph, cycle_radius)
        out.ccfeat = feat
        meta["num_chordless_cycles"] = ncycles
        meta["cycle_enum_time_sec"] = cycle_t
        meta["feature_build_time_sec"] = feat_t
        meta["num_cc_support_edges"] = cc_edges
    else:
        out.ccfeat = torch.zeros((int(out.num_nodes), 0), dtype=torch.float)
    meta["preprocess_time_sec"] = time.perf_counter() - total_start
    meta["edge_index_preserved"] = torch.equal(original_edge_index, out.edge_index.detach().cpu())
    if original_edge_attr is not None:
        meta["edge_attr_preserved"] = torch.equal(original_edge_attr, out.edge_attr.detach().cpu())
    out.graph_id = int(graph_id)
    return out, meta


def prepare_dataset(
    dataset: PygGraphPropPredDataset,
    indices: list[int],
    *,
    variant: str,
    path_radius: int,
    cycle_radius: int,
    cache_dir: str | Path,
    smoke: bool = False,
) -> tuple[list[Data], dict]:
    if not variant_uses_structural_cache(variant):
        rows = []
        stats = Counter()
        times = Counter()
        for idx in indices:
            data, meta = prepare_graph(dataset[idx], graph_id=idx, variant=variant, path_radius=path_radius, cycle_radius=cycle_radius)
            rows.append(data)
            for key in ("num_chordless_cycles", "num_cp_support_edges", "num_cc_support_edges"):
                stats[key] += int(meta.get(key, 0))
            for key in ("path_compile_time_sec", "cycle_enum_time_sec", "feature_build_time_sec", "preprocess_time_sec"):
                times[key] += float(meta.get(key, 0.0))
            if not meta.get("edge_index_preserved", False):
                stats["edge_index_failures"] += 1
            if not meta.get("edge_attr_preserved", False):
                stats["edge_attr_failures"] += 1
        meta_out = dict(stats)
        meta_out.update(times)
        meta_out["preprocessing_failures"] = int(stats["edge_index_failures"] + stats["edge_attr_failures"])
        meta_out["edge_index_preserved"] = int(stats["edge_index_failures"]) == 0
        meta_out["edge_attr_preserved"] = int(stats["edge_attr_failures"]) == 0
        meta_out["cache_state"] = "none"
        meta_out["cache_hit"] = 0
        meta_out["cache_miss"] = 0
        meta_out["cold_preprocess_time_sec"] = 0.0
        meta_out["warm_artifact_load_time_sec"] = 0.0
        return rows, meta_out

    cache_dir = Path(cache_dir) / "prepared" / variant / f"K{path_radius}_R{cycle_radius}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    stats = Counter()
    times = Counter()
    for idx in indices:
        cache_path = cache_dir / f"graph_{idx}.pt"
        if cache_path.exists():
            load_start = time.perf_counter()
            data, meta = torch.load(cache_path, map_location="cpu", weights_only=False)
            times["warm_artifact_load_time_sec"] += time.perf_counter() - load_start
            stats["cache_hit"] += 1
        else:
            data, meta = prepare_graph(dataset[idx], graph_id=idx, variant=variant, path_radius=path_radius, cycle_radius=cycle_radius)
            torch.save((data, meta), cache_path)
            stats["cache_miss"] += 1
            times["cold_preprocess_time_sec"] += float(meta.get("preprocess_time_sec", 0.0))
        rows.append(data)
        for key in ("num_chordless_cycles", "num_cp_support_edges", "num_cc_support_edges"):
            stats[key] += int(meta.get(key, 0))
        for key in ("path_compile_time_sec", "cycle_enum_time_sec", "feature_build_time_sec", "preprocess_time_sec"):
            times[key] += float(meta.get(key, 0.0))
        if not meta.get("edge_index_preserved", False):
            stats["edge_index_failures"] += 1
        if not meta.get("edge_attr_preserved", False):
            stats["edge_attr_failures"] += 1
    meta_out = dict(stats)
    meta_out.update(times)
    meta_out["preprocessing_failures"] = int(stats["edge_index_failures"] + stats["edge_attr_failures"])
    meta_out["edge_index_preserved"] = int(stats["edge_index_failures"]) == 0
    meta_out["edge_attr_preserved"] = int(stats["edge_attr_failures"]) == 0
    meta_out.setdefault("cold_preprocess_time_sec", 0.0)
    meta_out.setdefault("warm_artifact_load_time_sec", 0.0)
    if int(stats["cache_miss"]) and int(stats["cache_hit"]):
        meta_out["cache_state"] = "mixed"
    elif int(stats["cache_miss"]):
        meta_out["cache_state"] = "cold"
    else:
        meta_out["cache_state"] = "warm"
    return rows, meta_out


class MolHIVGINE(nn.Module):
    def __init__(
        self,
        *,
        variant: str,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        path_radius: int,
        cc_dim: int,
    ):
        super().__init__()
        self.variant = variant
        self.spec = require_variant(variant)
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

        self.atom_encoder = AtomEncoder(hidden_dim)
        self.bond_encoder = BondEncoder(hidden_dim)
        self.convs = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        for _ in range(num_layers):
            mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            self.convs.append(GINEConv(mlp))
        self.cc_adapter = CCFeatAdapter(cc_dim, hidden_dim) if self.spec.use_ccfeat else None
        self.path_adapter = HopStratifiedAdapter(hidden_dim, path_radius, share_hop_weights=True) if self.spec.use_pathmask else None
        neutral_width = choose_neutral_adapter_width(hidden_dim)
        self.parameter_matched = (
            nn.Sequential(nn.Linear(hidden_dim, neutral_width), nn.ReLU(), nn.Linear(neutral_width, hidden_dim))
            if variant == "parameter_matched_base" else None
        )
        self.head = nn.Linear(hidden_dim, 1)

    def _hop_edges(self, batch: Data) -> dict[int, torch.Tensor]:
        edges = {}
        for name in dir(batch):
            if name.startswith("hop_edge_index_"):
                hop = int(name.rsplit("_", 1)[1])
                value = getattr(batch, name)
                if isinstance(value, torch.Tensor):
                    edges[hop] = value
        return edges

    def forward(self, batch: Data) -> torch.Tensor:
        h = self.atom_encoder(batch.x)
        edge_attr = self.bond_encoder(batch.edge_attr)
        for conv in self.convs:
            h = conv(h, batch.edge_index, edge_attr)
            h = torch.relu(h)
            h = self.dropout(h)
        if self.path_adapter is not None:
            h = self.path_adapter(h, self._hop_edges(batch))
        if self.cc_adapter is not None:
            h = self.cc_adapter(h, getattr(batch, "ccfeat", None))
        if self.parameter_matched is not None:
            h = h + self.parameter_matched(h)
        graph_h = global_mean_pool(h, batch.batch)
        return self.head(graph_h)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer, device: torch.device) -> float:
    model.train()
    total = 0.0
    batches = 0
    loss_fn = nn.BCEWithLogitsLoss()
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch).view_as(batch.y.float())
        y = batch.y.float()
        mask = ~torch.isnan(y)
        if not mask.any():
            continue
        loss = loss_fn(pred[mask], y[mask])
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        batches += 1
    return total / max(1, batches)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    evaluator: Any,
    device: torch.device,
    *,
    split_name: str,
    protocol: str,
) -> dict[str, Any]:
    model.eval()
    ys, preds = [], []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch).view_as(batch.y.float())
        ys.append(batch.y.float().detach().cpu())
        preds.append(pred.detach().cpu())
    if not ys:
        y_true = torch.empty((0, 1), dtype=torch.float)
        y_pred = torch.empty((0, 1), dtype=torch.float)
    else:
        y_true = torch.cat(ys, dim=0)
        y_pred = torch.cat(preds, dim=0)
    stats = ensure_rocauc_defined(y_true, split_name=split_name, protocol=protocol)
    if not stats["rocauc_defined"]:
        return {
            "value": float("nan"),
            "metric_status": "undefined_single_class_smoke",
            **stats,
        }
    value = float(evaluator.eval({"y_true": y_true.detach().cpu(), "y_pred": y_pred.detach().cpu()})["rocauc"])
    return {
        "value": value,
        "metric_status": "ok",
        **stats,
    }


def parameter_match_metadata(model: nn.Module, variant: str, target_num_params: int = 46084) -> dict[str, Any]:
    actual = count_parameters(model)
    diff = abs(actual - target_num_params)
    pct = 100.0 * diff / float(target_num_params)
    if variant != "parameter_matched_base":
        status = ""
    elif diff == 0:
        status = "exact"
    elif pct <= 1.0:
        status = "within_1pct"
    elif pct <= 2.0:
        status = "within_2pct"
    else:
        status = "not_matched"
    return {
        "target_num_params": target_num_params if variant == "parameter_matched_base" else "",
        "actual_num_params": actual,
        "absolute_param_difference": diff if variant == "parameter_matched_base" else "",
        "parameter_difference_pct": f"{pct:.6f}" if variant == "parameter_matched_base" else "",
        "parameter_match_status": status,
    }


def protocol_name(args: argparse.Namespace) -> str:
    if args.smoke:
        return "smoke"
    if args.integration_smoke:
        return "integration_smoke"
    if args.convergence_pilot:
        return "convergence_pilot"
    return "official_ogb_split"


def is_pilot_run(args: argparse.Namespace) -> bool:
    return bool(
        args.track == "unified_cem"
        and not args.smoke
        and not args.integration_smoke
        and not args.convergence_pilot
        and not getattr(args, "final_run", False)
    )


def run_training(args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict]]:
    env_meta = getattr(args, "environment_meta", molecular_environment_metadata(strict=True))
    run_wall_start = time.perf_counter()
    dataset, split, evaluator = load_dataset(args.data_root)
    split_meta = {
        "smoke_subset_seed": "",
        "smoke_subset_class_aware": False,
        "smoke_train_size": "",
        "smoke_valid_size": "",
        "smoke_test_size": "",
        "smoke_train_positive": "",
        "smoke_train_negative": "",
        "smoke_valid_positive": "",
        "smoke_valid_negative": "",
        "smoke_test_positive": "",
        "smoke_test_negative": "",
    }
    if args.smoke:
        split, split_meta, _ = build_class_aware_smoke_split(
            split,
            dataset.data.y,
            train_size=args.smoke_train_size,
            valid_size=args.smoke_valid_size,
            test_size=args.smoke_test_size,
            seed=args.smoke_subset_seed,
            cache_dir=args.cache_dir,
        )
        protocol = "smoke"
    else:
        split = split_indices(split, args.limit_graphs)
        protocol = protocol_name(args)
    all_indices = sorted(set(int(i) for key in split for i in split[key].tolist()))
    prepared, prep_meta = prepare_dataset(
        dataset,
        all_indices,
        variant=args.variant,
        path_radius=args.path_radius,
        cycle_radius=args.cycle_radius,
        cache_dir=args.cache_dir,
        smoke=args.smoke,
    )
    preprocess_wall_elapsed = time.perf_counter() - run_wall_start
    data_by_id = {int(data.graph_id): data for data in prepared}
    split_data = {key: [data_by_id[int(idx)] for idx in split[key].tolist() if int(idx) in data_by_id] for key in split}
    device = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows = []
    epoch_rows = []
    commit = git_commit()
    cfg_hash = stable_hash(vars(args))
    for seed in args.seeds:
        set_seed(seed)
        train_loader = DataLoader(split_data["train"], batch_size=args.batch_size, shuffle=True)
        valid_loader = DataLoader(split_data["valid"], batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(split_data["test"], batch_size=args.batch_size, shuffle=False)
        cc_dim = int(prepared[0].ccfeat.size(1)) if prepared and hasattr(prepared[0], "ccfeat") else 0
        model = MolHIVGINE(
            variant=args.variant,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            path_radius=args.path_radius,
            cc_dim=cc_dim,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        seed_wall_start = time.perf_counter()
        train_time = 0.0
        eval_time = 0.0
        best_valid = -math.inf
        best_state = None
        best_epoch = 0
        metric_status = "ok"
        test_evaluations = 0
        bad_epochs = 0
        seed_epoch_rows = []
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            epoch_train_time = time.perf_counter() - t0
            train_time += epoch_train_time
            e0 = time.perf_counter()
            valid_eval = evaluate(model, valid_loader, evaluator, device, split_name="valid", protocol=protocol)
            epoch_valid_time = time.perf_counter() - e0
            eval_time += epoch_valid_time
            valid = float(valid_eval["value"])
            if valid_eval["metric_status"] != "ok":
                metric_status = valid_eval["metric_status"]
            improved = not math.isnan(valid) and valid > best_valid
            if improved:
                best_valid = valid
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
            seed_epoch_rows.append({
                "track": args.track,
                "dataset": "ogbg-molhiv",
                "protocol": protocol,
                "backbone": args.backbone,
                "variant": args.variant,
                "seed": seed,
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_rocauc": valid,
                "is_best_epoch": False,
                "validation_improved": improved,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_train_time_sec": f"{epoch_train_time:.6f}",
                "epoch_valid_time_sec": f"{epoch_valid_time:.6f}",
                "checkpoint_saved": improved,
                "run_status": "ok" if valid_eval["metric_status"] == "ok" else valid_eval["metric_status"],
                "error": "",
                "config_hash": cfg_hash,
            })
            if args.early_stopping_patience and bad_epochs >= args.early_stopping_patience:
                break
        for epoch_row in seed_epoch_rows:
            epoch_row["is_best_epoch"] = int(epoch_row["epoch"]) == int(best_epoch)
        epoch_rows.extend(seed_epoch_rows)
        if best_state is not None:
            model.load_state_dict(best_state)
        e0 = time.perf_counter()
        final_valid_eval = evaluate(model, valid_loader, evaluator, device, split_name="valid", protocol=protocol)
        eval_time += time.perf_counter() - e0
        final_valid = float(final_valid_eval["value"])
        if final_valid_eval["metric_status"] != "ok":
            metric_status = final_valid_eval["metric_status"]
        i0 = time.perf_counter()
        test_eval = evaluate(model, test_loader, evaluator, device, split_name="test", protocol=protocol)
        test_evaluations += 1
        test = float(test_eval["value"])
        if test_eval["metric_status"] != "ok":
            metric_status = test_eval["metric_status"]
        inference_time = time.perf_counter() - i0
        seed_wall_elapsed = time.perf_counter() - seed_wall_start
        total_wall_time = preprocess_wall_elapsed + seed_wall_elapsed
        run_status = "smoke_metric_undefined" if metric_status != "ok" and args.smoke else "ok"
        meta = variant_metadata(args.variant)
        param_meta = parameter_match_metadata(model, args.variant)
        pathmask_backend = meta["pathmask_backend"] if meta["use_pathmask"] else "none"
        path_enum_backend = PATH_ENUM_BACKEND_CP if meta["use_pathmask"] else "none"
        cycle_enum_backend = CYCLE_ENUM_BACKEND if meta["use_ccfeat"] else "none"
        rows.append({
            "track": args.track,
            "dataset": "ogbg-molhiv",
            "protocol": protocol,
            "backbone": args.backbone,
            "variant": args.variant,
            "seed": seed,
            "split_source": "official_ogb",
            "train_size": len(split_data["train"]),
            "valid_size": len(split_data["valid"]),
            "test_size": len(split_data["test"]),
            "metric": "rocauc",
            "valid_value": final_valid,
            "test_value": test,
            "best_epoch": best_epoch,
            "metric_status": metric_status,
            "selection_metric": "valid_rocauc",
            "test_evaluations": test_evaluations,
            "checkpoint_selection_split": "valid",
            "num_params": count_parameters(model),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "path_radius_K": args.path_radius,
            "cycle_radius_R": args.cycle_radius,
            "pathmask_backend": pathmask_backend,
            "path_enum_backend": path_enum_backend,
            "cycle_enum_backend": cycle_enum_backend,
            "num_chordless_cycles": prep_meta.get("num_chordless_cycles", 0),
            "num_cp_support_edges": prep_meta.get("num_cp_support_edges", 0),
            "num_cc_support_edges": prep_meta.get("num_cc_support_edges", 0),
            "path_compile_time_sec": f"{prep_meta.get('path_compile_time_sec', 0.0):.6f}",
            "cycle_enum_time_sec": f"{prep_meta.get('cycle_enum_time_sec', 0.0):.6f}",
            "feature_build_time_sec": f"{prep_meta.get('feature_build_time_sec', 0.0):.6f}",
            "preprocess_time_sec": f"{prep_meta.get('preprocess_time_sec', 0.0):.6f}",
            "train_time_sec": f"{train_time:.6f}",
            "eval_time_sec": f"{eval_time:.6f}",
            "inference_time_sec": f"{inference_time:.6f}",
            "total_time_sec": f"{total_wall_time:.6f}",
            "total_wall_time_sec": f"{total_wall_time:.6f}",
            "cache_state": prep_meta.get("cache_state", ""),
            "cold_preprocess_time_sec": f"{prep_meta.get('cold_preprocess_time_sec', 0.0):.6f}",
            "warm_artifact_load_time_sec": f"{prep_meta.get('warm_artifact_load_time_sec', 0.0):.6f}",
            "peak_gpu_mem_mb": f"{peak_gpu_mem_mb(device):.3f}",
            "peak_cpu_mem_mb": "",
            "cache_hit": prep_meta.get("cache_hit", 0),
            "cache_miss": prep_meta.get("cache_miss", 0),
            "edge_index_preserved": bool(prep_meta.get("edge_index_preserved", False)),
            "edge_attr_preserved": bool(prep_meta.get("edge_attr_preserved", False)),
            "device": str(device),
            "git_commit": commit,
            "config_hash": cfg_hash,
            "run_status": run_status,
            "error": "",
            **env_meta,
            "smoke_only": bool(args.smoke or args.integration_smoke),
            "integration_smoke": bool(args.integration_smoke),
            "exclude_from_final_summary": bool(args.smoke or args.integration_smoke or args.convergence_pilot or is_pilot_run(args)),
            "limit_graphs": args.limit_graphs or "",
            "legacy_fidelity": "partial" if args.track == "legacy_reproduction" else "",
            "pilot_only": bool(args.convergence_pilot or is_pilot_run(args)),
            "configuration_selection_source": "predefined_or_validation",
            "test_used_for_configuration_selection": False,
            **param_meta,
            **split_meta,
        })
    return rows, summarize_rows(rows, summary_scope_for_args(args)), epoch_rows


def truthy(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def row_belongs_to_summary(row: dict, summary_scope: str) -> bool:
    if row.get("run_status") != "ok":
        return False
    protocol = row.get("protocol", "")
    track = row.get("track", "")
    if summary_scope == "smoke":
        return protocol == "smoke" and truthy(row.get("smoke_only", False))
    if summary_scope == "integration":
        return protocol == "integration_smoke" and truthy(row.get("integration_smoke", False))
    if summary_scope == "convergence_pilot":
        return protocol == "convergence_pilot" and truthy(row.get("pilot_only", False))
    if summary_scope == "legacy":
        return track == "legacy_reproduction" and row.get("legacy_fidelity") == "partial"
    if summary_scope == "final":
        return (
            track == "unified_cem"
            and protocol == "official_ogb_split"
            and not truthy(row.get("smoke_only", False))
            and not truthy(row.get("integration_smoke", False))
            and not truthy(row.get("pilot_only", False))
            and not truthy(row.get("exclude_from_final_summary", False))
        )
    if summary_scope == "pilot":
        return (
            track == "unified_cem"
            and protocol == "official_ogb_split"
            and not truthy(row.get("smoke_only", False))
            and not truthy(row.get("integration_smoke", False))
            and (
                truthy(row.get("pilot_only", False))
                or (
                    row.get("pilot_only", "") == ""
                    and not truthy(row.get("exclude_from_final_summary", False))
                )
            )
        )
    raise ValueError(f"Unknown MolHIV summary scope: {summary_scope}")


def summary_scope_for_args(args: argparse.Namespace) -> str:
    if args.smoke:
        return "smoke"
    if args.integration_smoke:
        return "integration"
    if args.track == "legacy_reproduction":
        return "legacy"
    if args.convergence_pilot:
        return "convergence_pilot"
    if getattr(args, "final_run", False):
        return "final"
    return "pilot"


def summarize_rows(rows: list[dict], summary_scope: str = "pilot") -> list[dict]:
    usable = [row for row in rows if row_belongs_to_summary(row, summary_scope)]
    if not usable:
        return []
    grouped: dict[tuple, list[dict]] = {}
    for row in usable:
        key = (row["track"], row["dataset"], row["backbone"], row["variant"])
        grouped.setdefault(key, []).append(row)
    out = []
    for (track, dataset, backbone, variant), values in grouped.items():
        valid = [float(row["valid_value"]) for row in values]
        test = [float(row["test_value"]) for row in values]
        std = statistics.stdev(test) if len(test) > 1 else 0.0
        mean = statistics.mean(test)
        ci = ci95_interval(test)
        delta = paired_delta_ci(usable, variant, "base") if variant != "base" else {}
        out.append({
            "track": track,
            "dataset": dataset,
            "backbone": backbone,
            "variant": variant,
            "num_runs": len(values),
            "valid_mean": statistics.mean(valid),
            "valid_std": statistics.stdev(valid) if len(valid) > 1 else 0.0,
            "test_mean": mean,
            "test_std": std,
            "test_stderr": ci["stderr"],
            "ci_method": ci["ci_method"],
            "test_ci95_low": ci["low"],
            "test_ci95_high": ci["high"],
            "small_sample_warning": ci["small_sample_warning"],
            "mean_delta_vs_base": delta.get("mean_delta", ""),
            "delta_ci95_low": delta.get("delta_ci95_low", ""),
            "delta_ci95_high": delta.get("delta_ci95_high", ""),
            "seeds": "|".join(str(row["seed"]) for row in values),
            "path_radius_K": values[0]["path_radius_K"],
            "cycle_radius_R": values[0]["cycle_radius_R"],
            "run_status": "ok",
        })
    return out


def write_data_provenance(dataset: PygGraphPropPredDataset, split: dict, data_root: Path) -> None:
    path = REPO_ROOT / "docs" / "data_sources" / "ogbg_molhiv.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "ogbg-molhiv",
        "ogb_version": __import__("ogb").__version__,
        "num_graphs": len(dataset),
        "num_tasks": int(dataset.num_tasks),
        "split_sizes": {key: int(value.numel()) for key, value in split.items()},
        "dataset_root": str(data_root),
        "processed_file_paths": [str(item) for item in Path(data_root).glob("**/processed/*")],
        "official_evaluator_name": "ogbg-molhiv",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "data_status": "official_ogb_loaded",
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_data_pilot(args: argparse.Namespace) -> None:
    dataset, split, evaluator = load_dataset(args.data_root)
    write_data_provenance(dataset, split, Path(args.data_root))
    limited_split = split_indices(split, args.limit_graphs)
    indices = sorted(set(int(i) for key in limited_split for i in limited_split[key].tolist()))
    prepared, meta = prepare_dataset(
        dataset, indices, variant=args.variant, path_radius=args.path_radius, cycle_radius=args.cycle_radius, cache_dir=args.cache_dir
    )
    y = dataset.data.y
    sizes = [int(dataset[i].num_nodes) for i in range(len(dataset) if args.limit_graphs is None else min(len(dataset), args.limit_graphs))]
    edges = [int(dataset[i].edge_index.size(1)) for i in range(len(dataset) if args.limit_graphs is None else min(len(dataset), args.limit_graphs))]
    out = Path(args.save_dir)
    write_csv(out / "molhiv_dataset_stats.csv", ["field", "value"], [
        {"field": "num_graphs", "value": len(dataset)},
        {"field": "num_tasks", "value": int(dataset.num_tasks)},
        {"field": "node_feature_dim", "value": int(dataset[0].x.size(1))},
        {"field": "edge_feature_dim", "value": int(dataset[0].edge_attr.size(1))},
        {"field": "avg_nodes", "value": statistics.mean(sizes)},
        {"field": "min_nodes", "value": min(sizes)},
        {"field": "max_nodes", "value": max(sizes)},
        {"field": "avg_edges", "value": statistics.mean(edges)},
        {"field": "min_edges", "value": min(edges)},
        {"field": "max_edges", "value": max(edges)},
    ])
    split_rows = [{"split": key, "size": int(value.numel())} for key, value in split.items()]
    write_csv(out / "molhiv_split_stats.csv", ["split", "size"], split_rows)
    label_rows = []
    for key, value in split.items():
        labels = y[value].view(-1)
        valid = labels[~torch.isnan(labels)]
        label_rows.append({
            "split": key,
            "num_valid": int(valid.numel()),
            "num_missing": int(torch.isnan(labels).sum().item()),
            "num_positive": int((valid == 1).sum().item()),
            "num_negative": int((valid == 0).sum().item()),
            "has_both_classes": bool(((valid == 1).sum() > 0) and ((valid == 0).sum() > 0)),
        })
    write_csv(out / "molhiv_label_stats.csv", list(label_rows[0]), label_rows)
    structural = [{
        "variant": args.variant,
        "limit_graphs": args.limit_graphs or "",
        "edge_index_preserved": meta.get("edge_index_failures", 0) == 0,
        "edge_attr_preserved": meta.get("edge_attr_failures", 0) == 0,
        "ccfeat_dim": int(prepared[0].ccfeat.size(1)) if prepared else 0,
        "num_chordless_cycles": meta.get("num_chordless_cycles", 0),
        "num_cp_support_edges": meta.get("num_cp_support_edges", 0),
        "num_cc_support_edges": meta.get("num_cc_support_edges", 0),
        "preprocessing_failures": meta.get("preprocessing_failures", 0),
        "cache_hit": meta.get("cache_hit", 0),
        "cache_miss": meta.get("cache_miss", 0),
        "pathmask_backend": variant_metadata(args.variant)["pathmask_backend"] if variant_metadata(args.variant)["use_pathmask"] else "none",
        "path_enum_backend": PATH_ENUM_BACKEND_CP if variant_metadata(args.variant)["use_pathmask"] else "none",
        "cycle_enum_backend": CYCLE_ENUM_BACKEND if variant_metadata(args.variant)["use_ccfeat"] else "none",
    }]
    merge_csv_by_key(out / "molhiv_structural_stats.csv", list(structural[0]), structural, ("variant", "limit_graphs"))


def cache_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(item.stat().st_size for item in path.glob("**/*") if item.is_file()) / (1024 * 1024)


def run_precompute_cache_only(args: argparse.Namespace) -> Path:
    if not variant_uses_structural_cache(args.variant):
        raise ValueError(f"--precompute_cache_only is only valid for structural variants; got {args.variant}")
    dataset, split, _ = load_dataset(args.data_root)
    selected = split_indices(split, args.limit_graphs)
    indices = sorted(set(int(i) for key in selected for i in selected[key].tolist()))
    _, meta = prepare_dataset(
        dataset,
        indices,
        variant=args.variant,
        path_radius=args.path_radius,
        cycle_radius=args.cycle_radius,
        cache_dir=args.cache_dir,
        smoke=False,
    )
    cache_path = Path(args.cache_dir) / "prepared" / args.variant / f"K{args.path_radius}_R{args.cycle_radius}"
    cache_files = len(list(cache_path.glob("graph_*.pt")))
    expected_cache_files = len(indices)
    report = [{
        "dataset": "ogbg-molhiv",
        "variant": args.variant,
        "path_radius_K": args.path_radius,
        "cycle_radius_R": args.cycle_radius,
        "num_graphs": len(indices),
        "expected_cache_files": expected_cache_files,
        "cache_files": cache_files,
        "cache_complete": cache_files == expected_cache_files,
        "cache_size_mb": f"{cache_size_mb(cache_path):.3f}",
        "cache_state": meta.get("cache_state", ""),
        "cache_hit": meta.get("cache_hit", 0),
        "cache_miss": meta.get("cache_miss", 0),
        "cold_preprocess_time_sec": f"{meta.get('cold_preprocess_time_sec', 0.0):.6f}",
        "warm_artifact_load_time_sec": f"{meta.get('warm_artifact_load_time_sec', 0.0):.6f}",
        "edge_index_preserved": meta.get("edge_index_preserved", False),
        "edge_attr_preserved": meta.get("edge_attr_preserved", False),
        "run_status": "ok" if cache_files == expected_cache_files else "incomplete",
        "error": "" if cache_files == expected_cache_files else "cache_file_count_mismatch",
    }]
    out = Path(args.save_dir) / "molhiv_cache_precompute_report.csv"
    merge_csv_by_key(out, CACHE_PRECOMPUTE_FIELDS, report, ("dataset", "variant", "path_radius_K", "cycle_radius_R"))
    return out


def write_cost_manifest(args: argparse.Namespace, rows: list[dict]) -> None:
    out = Path(args.save_dir).parents[0] if Path(args.save_dir).name in {"smoke", "integration", "pilot_runs", "legacy", "convergence_core", "convergence_components"} else Path(args.save_dir)
    path = out / "phase_d_cost_manifest.csv"
    entries = planned_cost_manifest_entries(args.path_radius, args.cycle_radius)
    write_csv(path, COST_MANIFEST_FIELDS, entries)


def planned_cost_manifest_entries(path_radius: int = 3, cycle_radius: int = 6) -> list[dict]:
    modes = [
        ("convergence-core-seeds012", ["base", "parameter_matched_base", "full_cem_bfs_cc"], [0, 1, 2], 30, 10, "warm structural cache expected for full_cem_bfs_cc after precompute-pilot-caches"),
        ("convergence-components-seeds012", ["base", "ccfeat_binary_count", "pathmask_bfs", "full_cem_bfs_cc"], [0, 1, 2], 30, 10, "warm structural cache expected for structural variants after precompute-pilot-caches"),
    ]
    entries = []
    for mode, variants, seeds, epochs, patience, cache_reuse in modes:
        entries.append({
            "mode": mode,
            "variants": "|".join(variants),
            "seeds": "|".join(str(seed) for seed in seeds),
            "epochs": epochs,
            "patience": patience,
            "num_runs": len(variants) * len(seeds),
            "estimated_gpu_hours": "from_current_pilot_warm_train_eval_inference_times",
            "expected_cache_reuse": cache_reuse,
            "expected_cache_size_mb": "from_cache_precompute_report",
            "expected_peak_gpu_mem_mb": "from_current_pilot_or_integration_rows",
            "command": f"bash scripts/run_phase_d_molhiv_gpu.sh {mode}",
            "status": "planned_not_run",
        })
    entries.append({
        "mode": "precompute-pilot-caches",
        "variants": "ccfeat_binary_count|pathmask_bfs|full_cem_bfs_cc",
        "seeds": "",
        "epochs": 0,
        "patience": "",
        "num_runs": 3,
        "estimated_gpu_hours": "no_training_precompute_only",
        "expected_cache_reuse": "creates or validates structural caches before convergence pilots",
        "expected_cache_size_mb": "reported_by_molhiv_cache_precompute_report_csv",
        "expected_peak_gpu_mem_mb": "minimal_no_optimizer",
        "command": "bash scripts/run_phase_d_molhiv_gpu.sh precompute-pilot-caches",
        "status": "planned_not_run",
    })
    return entries


def command_matrix() -> list[dict]:
    return planned_cost_manifest_entries(3, 6)


def output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    save_dir = Path(args.save_dir)
    if args.smoke:
        return unique_path(save_dir / "molhiv_smoke_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_smoke_summary.csv"
    if args.integration_smoke:
        return unique_path(save_dir / "molhiv_integration_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_integration_summary.csv"
    if args.track == "legacy_reproduction":
        return unique_path(save_dir / "molhiv_legacy_smoke.csv", args.resume, args.skip_completed), save_dir / "molhiv_legacy_summary.csv"
    if args.convergence_pilot:
        return unique_path(save_dir / "molhiv_convergence_pilot_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_convergence_pilot_summary.csv"
    return unique_path(save_dir / "molhiv_pilot_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_pilot_summary.csv"


def learning_curve_path(args: argparse.Namespace, runs_path: Path) -> Path:
    molhiv_root = Path(args.save_dir).parents[0] if Path(args.save_dir).name != "molhiv" else Path(args.save_dir)
    out = molhiv_root / "learning_curves"
    if args.convergence_pilot:
        name = f"{Path(args.save_dir).name}_learning_curves.csv"
    else:
        name = runs_path.stem.replace("_runs", "_learning_curves") + runs_path.suffix
    return out / name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official ogbg-molhiv legacy and unified CEM runner.")
    parser.add_argument("--track", choices=["legacy_reproduction", "unified_cem"], required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--backbone", default="GINE")
    parser.add_argument("--path_radius", type=int, default=3)
    parser.add_argument("--cycle_radius", type=int, default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pilot_data_only", action="store_true")
    parser.add_argument("--precompute_cache_only", action="store_true")
    parser.add_argument("--diagnose_splits", action="store_true")
    parser.add_argument("--diagnose_naive_limit", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke_subset_seed", type=int, default=0)
    parser.add_argument("--smoke_train_size", type=int, default=64)
    parser.add_argument("--smoke_valid_size", type=int, default=32)
    parser.add_argument("--smoke_test_size", type=int, default=32)
    parser.add_argument("--integration_smoke", action="store_true")
    parser.add_argument("--convergence_pilot", action="store_true")
    parser.add_argument("--final_run", action="store_true")
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--print_command_matrix", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip_completed", action="store_true")
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--save_dir", default=str(REPO_ROOT / "results" / "molhiv" / "pilot"))
    parser.add_argument("--log_dir", default=str(REPO_ROOT / "logs" / "molhiv"))
    parser.add_argument("--cache_dir", default=str(REPO_ROOT / "cache" / "molhiv"))
    parser.add_argument("--data_root", default=str(REPO_ROOT / "datasets" / "ogb"))
    parser.add_argument("--progress_every", type=int, default=0)
    parser.add_argument("--checkpoint_every", type=int, default=100)
    parser.add_argument("--max_wall_minutes", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in (args.save_dir, args.log_dir, args.cache_dir, args.data_root):
        Path(path).mkdir(parents=True, exist_ok=True)
    if args.backbone != "GINE":
        raise NotImplementedError("Phase D MolHIV runner currently implements the GINE backbone only.")
    require_variant(args.variant)
    log_path = Path(args.log_dir) / f"molhiv_{args.track}_{args.variant}.log"
    start = time.perf_counter()
    status = "ok"
    error = ""
    try:
        if args.dry_run:
            print(json.dumps({"status": "dry_run", "args": vars(args)}, sort_keys=True))
            return 0
        if args.print_command_matrix:
            print(json.dumps(command_matrix(), sort_keys=True))
            return 0
        args.environment_meta = molecular_environment_metadata(strict=True)
        if args.diagnose_splits:
            path = write_split_diagnostics(args)
            print(f"split_diagnostic={path}")
            return 0
        if args.pilot_data_only:
            write_data_pilot(args)
            print(f"pilot_data_dir={args.save_dir}")
            return 0
        if args.precompute_cache_only:
            path = run_precompute_cache_only(args)
            print(f"cache_precompute_report={path}")
            return 0
        rows, summary, epoch_rows = run_training(args)
        runs_path, summary_path = output_paths(args)
        existing = read_csv(runs_path) if (args.resume or args.skip_completed) else []
        seen = {(row.get("track"), row.get("variant"), row.get("seed"), row.get("config_hash")) for row in existing}
        merged = existing + [row for row in rows if (row.get("track"), row.get("variant"), str(row.get("seed")), row.get("config_hash")) not in seen]
        write_csv(runs_path, RUN_FIELDS, merged)
        write_csv(summary_path, SUMMARY_FIELDS, summarize_rows(merged, summary_scope_for_args(args)))
        if epoch_rows:
            epoch_path = learning_curve_path(args, runs_path)
            write_csv(epoch_path, EPOCH_FIELDS, epoch_rows)
        write_cost_manifest(args, rows)
        print(f"runs={runs_path}")
        print(f"summary={summary_path}")
        print(f"cost_manifest={Path(args.save_dir).parents[0] / 'phase_d_cost_manifest.csv'}")
    except Exception as exc:
        status = "error"
        error = repr(exc)
        raise
    finally:
        log_path.write_text(
            "\n".join([
                f"track={args.track}",
                f"variant={args.variant}",
                f"backbone={args.backbone}",
                f"status={status}",
                f"error={error}",
                f"elapsed_sec={time.perf_counter() - start:.6f}",
            ]) + "\n",
            encoding="utf-8",
        )
        print(f"log_path={log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
