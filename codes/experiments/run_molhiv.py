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


RUN_FIELDS = [
    "track", "dataset", "protocol", "backbone", "variant", "seed", "split_source",
    "train_size", "valid_size", "test_size", "metric", "valid_value", "test_value", "best_epoch",
    "num_params", "epochs", "batch_size", "lr", "weight_decay", "hidden_dim", "num_layers", "dropout",
    "path_radius_K", "cycle_radius_R", "pathmask_backend", "path_enum_backend", "cycle_enum_backend",
    "num_chordless_cycles", "num_cp_support_edges", "num_cc_support_edges",
    "path_compile_time_sec", "cycle_enum_time_sec", "feature_build_time_sec", "preprocess_time_sec",
    "train_time_sec", "eval_time_sec", "inference_time_sec", "total_time_sec",
    "peak_gpu_mem_mb", "peak_cpu_mem_mb", "cache_hit", "cache_miss",
    "device", "git_commit", "config_hash", "run_status", "error",
    "smoke_only", "integration_smoke", "limit_graphs", "legacy_fidelity",
]

SUMMARY_FIELDS = [
    "track", "dataset", "backbone", "variant", "num_runs", "valid_mean", "valid_std",
    "test_mean", "test_std", "test_stderr", "test_ci95_low", "test_ci95_high",
    "mean_delta_vs_base", "delta_ci95_low", "delta_ci95_high", "seeds",
    "path_radius_K", "cycle_radius_R", "run_status",
]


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


def mask_nan_labels(y_true: torch.Tensor, y_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mask = ~torch.isnan(y_true)
    return y_true[mask], y_pred[mask]


def evaluator_rocauc(evaluator: Any, y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    return float(evaluator.eval({"y_true": y_true.detach().cpu(), "y_pred": y_pred.detach().cpu()})["rocauc"])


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
    cache_dir = Path(cache_dir) / "prepared" / variant / f"K{path_radius}_R{cycle_radius}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    stats = Counter()
    times = Counter()
    for idx in indices:
        cache_path = cache_dir / f"graph_{idx}.pt"
        if cache_path.exists():
            data, meta = torch.load(cache_path, map_location="cpu", weights_only=False)
            stats["cache_hit"] += 1
        else:
            data, meta = prepare_graph(dataset[idx], graph_id=idx, variant=variant, path_radius=path_radius, cycle_radius=cycle_radius)
            torch.save((data, meta), cache_path)
            stats["cache_miss"] += 1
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
        self.parameter_matched = (
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.ReLU(), nn.Linear(hidden_dim * 2, hidden_dim))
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
def evaluate(model: nn.Module, loader: DataLoader, evaluator: Any, device: torch.device) -> float:
    model.eval()
    ys, preds = [], []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch).view_as(batch.y.float())
        ys.append(batch.y.float().detach().cpu())
        preds.append(pred.detach().cpu())
    return evaluator_rocauc(evaluator, torch.cat(ys, dim=0), torch.cat(preds, dim=0))


def run_training(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    dataset, split, evaluator = load_dataset(args.data_root)
    split = split_indices(split, args.limit_graphs)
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
    data_by_id = {int(data.graph_id): data for data in prepared}
    split_data = {key: [data_by_id[int(idx)] for idx in split[key].tolist() if int(idx) in data_by_id] for key in split}
    device = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows = []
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
        total_start = time.perf_counter()
        train_time = 0.0
        eval_time = 0.0
        best_valid = -math.inf
        best_state = None
        best_epoch = 0
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train_one_epoch(model, train_loader, optimizer, device)
            train_time += time.perf_counter() - t0
            e0 = time.perf_counter()
            valid = evaluate(model, valid_loader, evaluator, device) if len(valid_loader.dataset) else float("nan")
            eval_time += time.perf_counter() - e0
            if valid > best_valid:
                best_valid = valid
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state)
        i0 = time.perf_counter()
        test = evaluate(model, test_loader, evaluator, device) if len(test_loader.dataset) else float("nan")
        inference_time = time.perf_counter() - i0
        meta = variant_metadata(args.variant)
        pathmask_backend = meta["pathmask_backend"] if meta["use_pathmask"] else "none"
        path_enum_backend = PATH_ENUM_BACKEND_CP if meta["use_pathmask"] else "none"
        cycle_enum_backend = CYCLE_ENUM_BACKEND if meta["use_ccfeat"] else "none"
        rows.append({
            "track": args.track,
            "dataset": "ogbg-molhiv",
            "protocol": "official_ogb_split",
            "backbone": args.backbone,
            "variant": args.variant,
            "seed": seed,
            "split_source": "official_ogb",
            "train_size": len(split_data["train"]),
            "valid_size": len(split_data["valid"]),
            "test_size": len(split_data["test"]),
            "metric": "rocauc",
            "valid_value": best_valid,
            "test_value": test,
            "best_epoch": best_epoch,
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
            "total_time_sec": f"{time.perf_counter() - total_start:.6f}",
            "peak_gpu_mem_mb": f"{peak_gpu_mem_mb(device):.3f}",
            "peak_cpu_mem_mb": "",
            "cache_hit": prep_meta.get("cache_hit", 0),
            "cache_miss": prep_meta.get("cache_miss", 0),
            "device": str(device),
            "git_commit": commit,
            "config_hash": cfg_hash,
            "run_status": "ok",
            "error": "",
            "smoke_only": bool(args.smoke),
            "integration_smoke": bool(args.integration_smoke),
            "limit_graphs": args.limit_graphs or "",
            "legacy_fidelity": "partial" if args.track == "legacy_reproduction" else "",
        })
    return rows, summarize_rows(rows)


def summarize_rows(rows: list[dict]) -> list[dict]:
    usable = [row for row in rows if str(row.get("smoke_only", "False")) != "True" and row.get("run_status") == "ok"]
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
        stderr = std / math.sqrt(len(test)) if test else 0.0
        mean = statistics.mean(test)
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
            "test_stderr": stderr,
            "test_ci95_low": mean - 1.96 * stderr,
            "test_ci95_high": mean + 1.96 * stderr,
            "mean_delta_vs_base": "",
            "delta_ci95_low": "",
            "delta_ci95_high": "",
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


def write_cost_manifest(args: argparse.Namespace, rows: list[dict]) -> None:
    out = Path(args.save_dir).parents[0] if Path(args.save_dir).name in {"smoke", "integration", "pilot_runs", "legacy"} else Path(args.save_dir)
    path = out / "phase_d_cost_manifest.csv"
    entries = []
    variants = ["base", "parameter_matched_base", "ccfeat_binary_count", "pathmask_bfs", "full_cem_bfs_cc"]
    for variant in variants:
        entries.append({
            "track": "unified_cem",
            "variant": variant,
            "backbone": "GINE",
            "num_seeds": 5,
            "epochs": 100,
            "K": args.path_radius,
            "R": args.cycle_radius,
            "estimated_preprocess_sec": "from_phase_d_pilot",
            "estimated_train_sec_per_seed": "from_phase_d_pilot",
            "estimated_total_sec": "pending_final_approval",
            "estimated_gpu_hours": "pending_final_approval",
            "estimated_cache_size_mb": "pending_final_approval",
            "estimated_peak_gpu_mem_mb": "from_phase_d_pilot",
            "command": f"codes/experiments/run_molhiv.py --track unified_cem --variant {variant} --backbone GINE --seeds 0 1 2 3 4 --epochs 100 --device cuda",
            "status": "planned_not_run",
        })
    write_csv(path, list(entries[0]), entries)


def output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    save_dir = Path(args.save_dir)
    if args.smoke:
        return unique_path(save_dir / "molhiv_smoke_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_smoke_summary.csv"
    if args.integration_smoke:
        return unique_path(save_dir / "molhiv_integration_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_integration_summary.csv"
    if args.track == "legacy_reproduction":
        return unique_path(save_dir / "molhiv_legacy_smoke.csv", args.resume, args.skip_completed), save_dir / "molhiv_legacy_summary.csv"
    return unique_path(save_dir / "molhiv_pilot_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_pilot_summary.csv"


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
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--integration_smoke", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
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
        if args.pilot_data_only:
            write_data_pilot(args)
            print(f"pilot_data_dir={args.save_dir}")
            return 0
        rows, summary = run_training(args)
        runs_path, summary_path = output_paths(args)
        existing = read_csv(runs_path) if (args.resume or args.skip_completed) else []
        seen = {(row.get("track"), row.get("variant"), row.get("seed"), row.get("config_hash")) for row in existing}
        merged = existing + [row for row in rows if (row.get("track"), row.get("variant"), str(row.get("seed")), row.get("config_hash")) not in seen]
        write_csv(runs_path, RUN_FIELDS, merged)
        write_csv(summary_path, SUMMARY_FIELDS, summarize_rows(merged))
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
