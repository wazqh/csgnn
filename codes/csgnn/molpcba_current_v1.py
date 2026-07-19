from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import resource
import sqlite3
import statistics
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .neural_batch_v4 import (
    CSGNNBatchV4,
    CSGNNGraphInputV4,
    collate_csgnn_graph_inputs_v4,
    csgnn_batch_device_v4,
    move_csgnn_batch_v4,
)
from .neural_csgnn_v1 import RUNTIME_BACKEND_IDENTITY_V2, build_csgnn_core_v1
from .structural_compiler_v4 import (
    canonical_json,
    compile_graph_structure_v4,
    make_semantic_spec_v4,
    validate_artifact_dict_v4,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = REPO_ROOT / "configs/csgnn_molpcba_current_v1.yaml"
VARIANTS = ("hop_gine_geodesic", "full_csgnn_geodesic_cc")
SEEDS = (0, 1, 2)
SPLIT_COUNTS = {"train": 350343, "valid": 43793, "test": 43793}
NUM_GRAPHS = 437929
NUM_TASKS = 128
K = 4
R = 6
HIDDEN_DIM = 64
NUM_LAYERS = 4
BATCH_SIZE = 128
MAX_EPOCHS = 300
PATIENCE = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0
GRADIENT_CLIP_NORM = 5.0
ZIP_SHA256 = "0bb12da2f3ec8b0bb80564114a6174fad2df6a3a0d3c19470b3a27813a7d4e53"
CACHE_SCHEMA_VERSION = 1
RUN_SCHEMA_VERSION = 1


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json_write(path: str | Path, payload: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def atomic_torch_save(path: str | Path, payload: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    torch.save(dict(payload), temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def git_value(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def tracked_worktree_clean() -> bool:
    return subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--"], cwd=REPO_ROOT, check=False
    ).returncode == 0


def load_protocol(path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    protocol_path = Path(path)
    if not protocol_path.is_absolute():
        protocol_path = REPO_ROOT / protocol_path
    payload = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    expected = {
        "protocol_name": "csgnn_molpcba_current_v1",
        "dataset.name": "ogbg-molpcba",
        "dataset.split": "scaffold",
        "dataset.split_counts": SPLIT_COUNTS,
        "dataset.num_graphs": NUM_GRAPHS,
        "dataset.num_tasks": NUM_TASKS,
        "dataset.metric": "ap",
        "model.variants": list(VARIANTS),
        "model.hidden_dim": HIDDEN_DIM,
        "model.num_layers": NUM_LAYERS,
        "model.K": K,
        "model.R": R,
        "model.dropout": 0.0,
        "model.readout": "sum",
        "model.runtime_backend": "vectorized_cycle_segment_v2",
        "training.seeds": list(SEEDS),
        "training.optimizer": "Adam",
        "training.learning_rate": LEARNING_RATE,
        "training.weight_decay": WEIGHT_DECAY,
        "training.scheduler": "none",
        "training.loss": "BCEWithLogitsLoss",
        "training.batch_size": BATCH_SIZE,
        "training.max_epochs": MAX_EPOCHS,
        "training.patience": PATIENCE,
        "training.gradient_clip_norm": GRADIENT_CLIP_NORM,
        "training.checkpoint_selection": "best_validation_ap",
        "training.test_policy": "exactly_once_after_validation_best_restore",
        "execution.automatic_retry": False,
        "execution.automatic_resume": False,
    }

    def nested(key: str) -> Any:
        value: Any = payload
        for component in key.split("."):
            value = value[component]
        return value

    mismatches = [key for key, value in expected.items() if nested(key) != value]
    if payload["dataset"]["local_zip_sha256"] != ZIP_SHA256:
        mismatches.append("dataset.local_zip_sha256")
    expected_order = [[variant, seed] for seed in SEEDS for variant in VARIANTS]
    if payload["execution"]["run_order"] != expected_order:
        mismatches.append("execution.run_order")
    if mismatches:
        raise ValueError("invalid csgnn_molpcba_current_v1 protocol: " + ", ".join(mismatches))
    payload["_path"] = str(protocol_path.relative_to(REPO_ROOT))
    payload["_sha256"] = file_sha256(protocol_path)
    return payload


def load_official_dataset(
    root: str | Path,
    *,
    with_evaluator: bool = True,
) -> tuple[Any, dict[str, torch.Tensor], Any | None]:
    from ogb.graphproppred import Evaluator, PygGraphPropPredDataset

    original_torch_load = torch.load

    def torch_load_compat(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = torch_load_compat
    try:
        dataset = PygGraphPropPredDataset(name="ogbg-molpcba", root=str(root))
    finally:
        torch.load = original_torch_load
    split = {key: value.clone().long() for key, value in dataset.get_idx_split().items()}
    if len(dataset) != NUM_GRAPHS:
        raise ValueError(f"official graph count mismatch: {len(dataset)}")
    if {key: int(value.numel()) for key, value in split.items()} != SPLIT_COUNTS:
        raise ValueError("official scaffold split counts mismatch")
    if int(dataset.num_tasks) != NUM_TASKS or dataset.eval_metric != "ap":
        raise ValueError("official MolPCBA task metadata mismatch")
    all_indices = torch.cat([split[key] for key in ("train", "valid", "test")])
    if int(torch.unique(all_indices).numel()) != NUM_GRAPHS:
        raise ValueError("official scaffold splits are not a disjoint full partition")
    evaluator = Evaluator(name="ogbg-molpcba") if with_evaluator else None
    return dataset, split, evaluator


def cpu_parsing_check(protocol_path: str | Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    started = time.perf_counter()
    protocol = load_protocol(protocol_path)
    dataset_root = REPO_ROOT / protocol["dataset"]["local_root"]
    zip_path = REPO_ROOT / protocol["dataset"]["local_zip"]
    if not zip_path.is_file() or file_sha256(zip_path) != ZIP_SHA256:
        raise ValueError("official local MolPCBA ZIP identity mismatch")
    dataset, split, evaluator = load_official_dataset(dataset_root, with_evaluator=True)
    probes = [int(split["train"][0]), int(split["valid"][0]), int(split["test"][0])]
    rows = [dataset[index] for index in probes]
    for row in rows:
        if row.x.dtype != torch.long or row.x.dim() != 2 or row.x.size(1) != 9:
            raise ValueError("official atom features are not OGB categorical features")
        if row.edge_attr.dtype != torch.long or row.edge_attr.dim() != 2 or row.edge_attr.size(1) != 3:
            raise ValueError("official bond features are not OGB categorical features")
        if row.y.shape != (1, NUM_TASKS):
            raise ValueError("official target shape mismatch")
    labels = dataset._data.y.float()
    report = {
        "cpu_parsing_schema_version": 1,
        "dataset": "ogbg-molpcba",
        "dataset_release": 1,
        "official_zip_path": protocol["dataset"]["local_zip"],
        "official_zip_sha256": ZIP_SHA256,
        "num_graphs": len(dataset),
        "num_tasks": int(dataset.num_tasks),
        "metric": dataset.eval_metric,
        "evaluator_class": type(evaluator).__name__,
        "split": "scaffold",
        "split_counts": {key: int(value.numel()) for key, value in split.items()},
        "label_shape": list(labels.shape),
        "observed_label_count": int((~torch.isnan(labels)).sum().item()),
        "missing_label_count": int(torch.isnan(labels).sum().item()),
        "node_feature_width": 9,
        "edge_feature_width": 3,
        "sample_indices": probes,
        "wall_time_sec": time.perf_counter() - started,
        "finite_and_valid": True,
    }
    return report


@dataclass(frozen=True)
class MolPCBABatchV1:
    node_categorical: torch.Tensor
    edge_categorical: torch.Tensor
    csgnn_batch: CSGNNBatchV4
    targets: torch.Tensor
    graph_indices: tuple[int, ...]


@dataclass(frozen=True)
class MolPCBAOutputV1:
    logits: torch.Tensor
    graph_embedding: torch.Tensor


def move_batch(batch: MolPCBABatchV1, device: torch.device | str) -> MolPCBABatchV1:
    return replace(
        batch,
        node_categorical=batch.node_categorical.to(device),
        edge_categorical=batch.edge_categorical.to(device),
        csgnn_batch=move_csgnn_batch_v4(batch.csgnn_batch, device),
        targets=batch.targets.to(device),
    )


def compile_data_artifact(data: Any, graph_index: int) -> dict[str, Any]:
    return compile_graph_structure_v4(
        data.edge_index,
        num_nodes=int(data.num_nodes),
        K=K,
        R=R,
        graph_index=int(graph_index),
        edge_attr=data.edge_attr,
    ).to_dict()


def build_batch(
    rows: Sequence[tuple[int, Any]],
    artifacts: Sequence[Mapping[str, Any]] | None = None,
) -> MolPCBABatchV1:
    if not rows:
        raise ValueError("cannot build an empty MolPCBA batch")
    if artifacts is None:
        artifacts = [compile_data_artifact(data, index) for index, data in rows]
    if len(rows) != len(artifacts):
        raise ValueError("rows/artifacts length mismatch")
    graph_inputs: list[CSGNNGraphInputV4] = []
    node_chunks: list[torch.Tensor] = []
    edge_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []
    graph_indices: list[int] = []
    for (index, data), artifact in zip(rows, artifacts):
        node = data.x.detach().cpu().long()
        edge = data.edge_attr.detach().cpu().long()
        edge_index = data.edge_index.detach().cpu().long()
        validate_artifact_dict_v4(artifact, expected_spec=make_semantic_spec_v4(K, R))
        node_chunks.append(node)
        edge_chunks.append(edge)
        target_chunks.append(data.y.detach().cpu().float().reshape(1, NUM_TASKS))
        graph_indices.append(int(index))
        graph_inputs.append(
            CSGNNGraphInputV4(
                node_hidden=torch.zeros((int(node.size(0)), HIDDEN_DIM), dtype=torch.float32),
                original_edge_index=edge_index,
                original_edge_hidden=torch.zeros((int(edge.size(0)), HIDDEN_DIM), dtype=torch.float32),
                structural_artifact=artifact,
            )
        )
    return MolPCBABatchV1(
        node_categorical=torch.cat(node_chunks, dim=0),
        edge_categorical=torch.cat(edge_chunks, dim=0),
        csgnn_batch=collate_csgnn_graph_inputs_v4(
            graph_inputs, hidden_dim=HIDDEN_DIM, K=K, R=R
        ),
        targets=torch.cat(target_chunks, dim=0),
        graph_indices=tuple(graph_indices),
    )


class MolPCBACSGNNV1(nn.Module):
    def __init__(self, variant: str):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unsupported MolPCBA variant: {variant}")
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

        self.variant = variant
        self.atom_encoder = AtomEncoder(HIDDEN_DIM)
        self.bond_encoder = BondEncoder(HIDDEN_DIM)
        self.core = build_csgnn_core_v1(
            variant,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            K=K,
            R=R,
            dropout=0.0,
            readout="sum",
        )
        self.head = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, NUM_TASKS),
        )

    def forward(self, batch: MolPCBABatchV1) -> MolPCBAOutputV1:
        device = next(self.parameters()).device
        devices = {
            batch.node_categorical.device,
            batch.edge_categorical.device,
            batch.targets.device,
            csgnn_batch_device_v4(batch.csgnn_batch),
        }
        if devices != {device}:
            raise ValueError("move the complete MolPCBA batch once before forward")
        node_hidden = self.atom_encoder(batch.node_categorical)
        edge_hidden = self.bond_encoder(batch.edge_categorical)
        runtime_batch = replace(
            batch.csgnn_batch,
            node_hidden=node_hidden,
            original_edge_hidden=edge_hidden,
        )
        core_out = self.core(runtime_batch, diagnostic_level="none")
        logits = self.head(core_out.graph_embeddings)
        if logits.shape != batch.targets.shape:
            raise ValueError("MolPCBA prediction shape mismatch")
        return MolPCBAOutputV1(logits=logits, graph_embedding=core_out.graph_embeddings)


def masked_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, int]:
    if logits.shape != targets.shape or targets.dim() != 2 or targets.size(1) != NUM_TASKS:
        raise ValueError("MolPCBA logits/targets must both have shape [B,128]")
    mask = ~torch.isnan(targets)
    observed = int(mask.sum().item())
    if observed == 0:
        raise ValueError("MolPCBA batch has no observed labels")
    labels = targets[mask]
    if not bool(((labels == 0) | (labels == 1)).all()):
        raise ValueError("observed MolPCBA labels must be binary")
    return nn.functional.binary_cross_entropy_with_logits(logits[mask], labels), observed


def gradients_finite(model: nn.Module, *, require_present: bool = True) -> tuple[bool, int, list[str]]:
    checked = 0
    failures: list[str] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            if require_present:
                failures.append(name + ":missing")
            continue
        checked += 1
        if not bool(torch.isfinite(parameter.grad).all()):
            failures.append(name + ":nonfinite")
    return not failures, checked, failures


def _sample_indices(dataset: Any, sample_count: int) -> list[int]:
    count = max(1, min(int(sample_count), len(dataset)))
    slices = dataset.slices
    nodes = (slices["x"][1:] - slices["x"][:-1]).long()
    edges = (slices["edge_index"][1:] - slices["edge_index"][:-1]).long()
    base = torch.linspace(0, len(dataset) - 1, steps=count).round().long().tolist()
    extreme = min(64, len(dataset))
    return sorted(set(base + torch.topk(nodes, extreme).indices.tolist() + torch.topk(edges, extreme).indices.tolist()))


def _quantile(values: Sequence[float | int], probability: float) -> float | int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(probability * len(ordered)) - 1)]


def measure_preprocessing_scalability(
    protocol_path: str | Path,
    *,
    sample_count: int,
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    load_started = time.perf_counter()
    dataset, split, _ = load_official_dataset(REPO_ROOT / protocol["dataset"]["local_root"], with_evaluator=False)
    load_sec = time.perf_counter() - load_started
    indices = _sample_indices(dataset, sample_count)
    compile_seconds: list[float] = []
    artifact_bytes: list[int] = []
    cycles: list[int] = []
    dfs_states: list[int] = []
    started = time.perf_counter()
    for position, index in enumerate(indices, 1):
        data = dataset[index]
        one_started = time.perf_counter()
        artifact = compile_data_artifact(data, index)
        compile_seconds.append(time.perf_counter() - one_started)
        artifact_bytes.append(len(canonical_json(artifact).encode("utf-8")))
        cycles.append(int(artifact["statistics"]["num_cycles"]))
        dfs_states.append(int(artifact["telemetry"]["num_dfs_states"]))
        if position % 1024 == 0:
            print(json.dumps({"event": "preprocessing_sample", "compiled": position, "total": len(indices)}), flush=True)
    slices = dataset.slices
    nodes = (slices["x"][1:] - slices["x"][:-1]).long().tolist()
    edges = (slices["edge_index"][1:] - slices["edge_index"][:-1]).long().tolist()
    mean_compile = statistics.mean(compile_seconds)
    mean_bytes = statistics.mean(artifact_bytes)
    processed_path = Path(dataset.processed_paths[0])
    return {
        "molpcba_scalability_schema_version": 1,
        "dataset": "ogbg-molpcba",
        "protocol_path": protocol["_path"],
        "protocol_sha256": protocol["_sha256"],
        "source_commit": git_value("rev-parse", "HEAD"),
        "source_tree": git_value("rev-parse", "HEAD^{tree}"),
        "runtime_backend": "vectorized_cycle_segment_v2",
        "K": K,
        "R": R,
        "official_split_counts": {key: int(value.numel()) for key, value in split.items()},
        "processed_dataset_path": str(processed_path.relative_to(REPO_ROOT)),
        "processed_dataset_size_bytes": processed_path.stat().st_size,
        "warm_dataset_load_sec": load_sec,
        "sample_selection": "evenly_spaced_plus_64_largest_node_and_edge_graphs",
        "sample_count": len(indices),
        "sample_failures": 0,
        "nodes": {
            "mean": statistics.mean(nodes), "median": statistics.median(nodes),
            "p95": _quantile(nodes, 0.95), "p99": _quantile(nodes, 0.99), "maximum": max(nodes),
        },
        "directed_edges": {
            "mean": statistics.mean(edges), "median": statistics.median(edges),
            "p95": _quantile(edges, 0.95), "p99": _quantile(edges, 0.99), "maximum": max(edges),
        },
        "compile_seconds": {
            "mean": mean_compile, "median": statistics.median(compile_seconds),
            "p95": _quantile(compile_seconds, 0.95), "p99": _quantile(compile_seconds, 0.99),
            "maximum": max(compile_seconds), "sample_sum": sum(compile_seconds),
            "projected_full_dataset": mean_compile * len(dataset),
        },
        "canonical_json_artifact_bytes": {
            "mean": mean_bytes, "median": statistics.median(artifact_bytes),
            "p95": _quantile(artifact_bytes, 0.95), "p99": _quantile(artifact_bytes, 0.99),
            "maximum": max(artifact_bytes),
            "projected_full_dataset": mean_bytes * len(dataset),
        },
        "cycles": {"mean": statistics.mean(cycles), "p99": _quantile(cycles, 0.99), "maximum": max(cycles)},
        "dfs_states": {"mean": statistics.mean(dfs_states), "p99": _quantile(dfs_states, 0.99), "maximum": max(dfs_states)},
        "measurement_wall_sec": time.perf_counter() - started,
        "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "predictive_result_generated": False,
    }


def cache_manifest_path(cache_path: str | Path) -> Path:
    path = Path(cache_path)
    return path.with_suffix(path.suffix + ".manifest.json")


def build_structural_cache(protocol_path: str | Path) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    cache_path = REPO_ROOT / protocol["paths"]["structural_cache"]
    manifest_path = cache_manifest_path(cache_path)
    building = cache_path.with_suffix(cache_path.suffix + ".building")
    if cache_path.exists() or manifest_path.exists() or building.exists():
        raise FileExistsError("MolPCBA structural cache or partial build already exists; refusing overwrite/resume")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    dataset, split, _ = load_official_dataset(REPO_ROOT / protocol["dataset"]["local_root"], with_evaluator=False)
    started = time.perf_counter()
    aggregate = hashlib.sha256()
    connection = sqlite3.connect(building)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("CREATE TABLE artifacts (graph_index INTEGER PRIMARY KEY, artifact_json BLOB NOT NULL, artifact_sha256 TEXT NOT NULL)")
        connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")
        for index in range(len(dataset)):
            artifact_bytes = canonical_json_bytes(compile_data_artifact(dataset[index], index))
            digest = hashlib.sha256(artifact_bytes).hexdigest()
            aggregate.update(int(index).to_bytes(8, "big"))
            aggregate.update(bytes.fromhex(digest))
            connection.execute("INSERT INTO artifacts VALUES (?, ?, ?)", (index, artifact_bytes, digest))
            if (index + 1) % 1000 == 0:
                connection.commit()
            if (index + 1) % 10000 == 0:
                print(json.dumps({"event": "cache_build", "graphs": index + 1, "total": len(dataset)}), flush=True)
        metadata = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "dataset": "ogbg-molpcba",
            "dataset_release": 1,
            "official_zip_sha256": ZIP_SHA256,
            "graph_count": len(dataset),
            "split_counts": {key: int(value.numel()) for key, value in split.items()},
            "K": K,
            "R": R,
            "structural_semantic_sha256": make_semantic_spec_v4(K, R).semantic_spec_sha256(),
            "runtime_backend": "vectorized_cycle_segment_v2",
            "artifact_collection_sha256": aggregate.hexdigest(),
            "protocol_path": protocol["_path"],
            "protocol_sha256": protocol["_sha256"],
            "source_commit": git_value("rev-parse", "HEAD"),
            "source_tree": git_value("rev-parse", "HEAD^{tree}"),
            "build_wall_time_sec": time.perf_counter() - started,
        }
        for key, value in metadata.items():
            connection.execute("INSERT INTO metadata VALUES (?, ?)", (key, json.dumps(value, sort_keys=True)))
        connection.commit()
    except BaseException:
        connection.close()
        raise
    else:
        connection.close()
    os.replace(building, cache_path)
    manifest = {
        **metadata,
        "cache_path": str(cache_path.relative_to(REPO_ROOT)),
        "cache_size_bytes": cache_path.stat().st_size,
        "cache_file_sha256": file_sha256(cache_path),
        "cache_complete": True,
    }
    manifest["cache_identity_sha256"] = sha256_payload(manifest)
    atomic_json_write(manifest_path, manifest)
    return manifest


def validate_structural_cache(protocol_path: str | Path) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    cache_path = REPO_ROOT / protocol["paths"]["structural_cache"]
    manifest_path = cache_manifest_path(cache_path)
    if not cache_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("complete MolPCBA structural cache and manifest are required")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    identity = manifest.pop("cache_identity_sha256", None)
    failures: list[str] = []
    if identity != sha256_payload(manifest): failures.append("cache_identity_sha256")
    if manifest.get("cache_complete") is not True: failures.append("cache_complete")
    if manifest.get("graph_count") != NUM_GRAPHS: failures.append("graph_count")
    if manifest.get("split_counts") != SPLIT_COUNTS: failures.append("split_counts")
    if manifest.get("K") != K or manifest.get("R") != R: failures.append("K_R")
    if manifest.get("protocol_sha256") != protocol["_sha256"]: failures.append("protocol_sha256")
    if manifest.get("cache_size_bytes") != cache_path.stat().st_size: failures.append("cache_size")
    if manifest.get("cache_file_sha256") != file_sha256(cache_path): failures.append("cache_file_sha256")
    with sqlite3.connect(f"file:{cache_path}?mode=ro", uri=True) as connection:
        count = int(connection.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0])
    if count != NUM_GRAPHS: failures.append("artifact_count")
    if failures:
        raise ValueError("invalid MolPCBA structural cache: " + ", ".join(failures))
    manifest["cache_identity_sha256"] = identity
    manifest["artifact_count"] = count
    return manifest


class StructuralCacheReader:
    def __init__(self, cache_path: str | Path):
        self.path = Path(cache_path)
        self.connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)

    def get(self, graph_index: int) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT artifact_json, artifact_sha256 FROM artifacts WHERE graph_index=?", (int(graph_index),)
        ).fetchone()
        if row is None:
            raise KeyError(f"missing structural artifact {graph_index}")
        raw = bytes(row[0])
        if hashlib.sha256(raw).hexdigest() != row[1]:
            raise ValueError(f"structural artifact digest mismatch for graph {graph_index}")
        return json.loads(raw)

    def close(self) -> None:
        self.connection.close()


class IndexDataset(Dataset):
    def __init__(self, indices: Iterable[int]):
        self.indices = tuple(int(index) for index in indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> int:
        return self.indices[int(position)]


def make_cached_collate(dataset: Any, cache_path: Path):
    reader: StructuralCacheReader | None = None

    def collate(indices: Sequence[int]) -> MolPCBABatchV1:
        nonlocal reader
        if reader is None:
            reader = StructuralCacheReader(cache_path)
        rows = [(int(index), dataset[int(index)]) for index in indices]
        artifacts = [reader.get(int(index)) for index in indices]
        return build_batch(rows, artifacts)

    return collate


@torch.no_grad()
def evaluate_ap(
    model: nn.Module,
    loader: DataLoader,
    evaluator: Any,
    device: torch.device,
) -> tuple[float, int]:
    model.eval()
    labels: list[torch.Tensor] = []
    predictions: list[torch.Tensor] = []
    for batch in loader:
        moved = move_batch(batch, device)
        output = model(moved)
        if not bool(torch.isfinite(output.logits).all()):
            raise FloatingPointError("nonfinite MolPCBA evaluation prediction")
        labels.append(moved.targets.detach().cpu())
        predictions.append(output.logits.detach().cpu())
    y_true = torch.cat(labels, dim=0)
    y_pred = torch.cat(predictions, dim=0)
    value = float(evaluator.eval({"y_true": y_true, "y_pred": y_pred})["ap"])
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite official MolPCBA AP")
    return value, int(y_true.size(0))


def set_deterministic_seed(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def gpu_smoke(
    protocol_path: str | Path,
    *,
    device_name: str,
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    if device_name != "cuda:0" or not torch.cuda.is_available():
        raise RuntimeError("MolPCBA smoke requires logical cuda:0")
    dataset, split, _ = load_official_dataset(REPO_ROOT / protocol["dataset"]["local_root"], with_evaluator=False)
    indices = [int(index) for index in split["train"][:BATCH_SIZE].tolist()]
    compile_started = time.perf_counter()
    rows = [(index, dataset[index]) for index in indices]
    artifacts = [compile_data_artifact(data, index) for index, data in rows]
    batch = build_batch(rows, artifacts)
    compilation_sec = time.perf_counter() - compile_started
    device = torch.device(device_name)
    moved = move_batch(batch, device)
    variants: dict[str, Any] = {}
    for variant in VARIANTS:
        set_deterministic_seed(0)
        model = MolPCBACSGNNV1(variant).to(device)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        output = model(moved)
        loss, observed = masked_bce_loss(output.logits, moved.targets)
        loss.backward()
        torch.cuda.synchronize(device)
        wall = time.perf_counter() - started
        finite_gradients, gradient_tensors, gradient_failures = gradients_finite(model)
        result = {
            "wall_time_sec": wall,
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
            "prediction_finite": bool(torch.isfinite(output.logits).all()),
            "loss": float(loss.detach().cpu()),
            "loss_finite": bool(torch.isfinite(loss)),
            "gradients_finite": finite_gradients,
            "gradient_tensor_count": gradient_tensors,
            "gradient_failures": gradient_failures,
            "observed_label_count": observed,
            "batch_graph_count": int(moved.targets.size(0)),
        }
        if not all((result["prediction_finite"], result["loss_finite"], result["gradients_finite"])):
            raise FloatingPointError(f"MolPCBA GPU smoke failed for {variant}: {result}")
        variants[variant] = result
        del model
    projected_batches = math.ceil(SPLIT_COUNTS["train"] / BATCH_SIZE)
    projected_minimum = sum(variants[v]["wall_time_sec"] * projected_batches * PATIENCE for v in VARIANTS) * len(SEEDS)
    return {
        "molpcba_gpu_smoke_schema_version": 1,
        "dataset": "ogbg-molpcba",
        "protocol_path": protocol["_path"],
        "protocol_sha256": protocol["_sha256"],
        "source_commit": git_value("rev-parse", "HEAD"),
        "source_tree": git_value("rev-parse", "HEAD^{tree}"),
        "device": device_name,
        "physical_gpu": 0,
        "K": K,
        "R": R,
        "runtime_backend": "vectorized_cycle_segment_v2",
        "train_only_indices": [indices[0], indices[-1]],
        "batch_size": BATCH_SIZE,
        "batch_structure_compilation_sec": compilation_sec,
        "variants": variants,
        "projected_train_batches_per_epoch": projected_batches,
        "projected_six_run_minimum_train_only_wall_sec_at_patience_epochs": projected_minimum,
        "optimizer_constructed": False,
        "scheduler_constructed": False,
        "checkpoint_written": False,
        "test_loader_constructed": False,
        "all_finite": True,
    }


def run_identity(
    protocol: Mapping[str, Any],
    cache: Mapping[str, Any],
    variant: str,
    seed: int,
) -> dict[str, Any]:
    if variant not in VARIANTS or int(seed) not in SEEDS:
        raise ValueError("MolPCBA run must be P/Full seed 0,1,2")
    payload = {
        "identity_schema_version": 1,
        "dataset": "ogbg-molpcba",
        "dataset_release": 1,
        "official_zip_sha256": ZIP_SHA256,
        "official_split": "scaffold",
        "official_split_counts": SPLIT_COUNTS,
        "official_evaluator": "ogbg-molpcba",
        "metric": "ap",
        "protocol_path": protocol["_path"],
        "protocol_sha256": protocol["_sha256"],
        "source_commit": git_value("rev-parse", "HEAD"),
        "source_tree": git_value("rev-parse", "HEAD^{tree}"),
        "cache_identity_sha256": cache["cache_identity_sha256"],
        "cache_file_sha256": cache["cache_file_sha256"],
        "structural_semantic_sha256": cache["structural_semantic_sha256"],
        "runtime_backend": "vectorized_cycle_segment_v2",
        "variant": variant,
        "seed": int(seed),
        "model_profile": protocol["model"],
        "training_profile": protocol["training"],
        "adapter_sha256": file_sha256(Path(__file__)),
        "neural_csgnn_v1_sha256": file_sha256(REPO_ROOT / "codes/csgnn/neural_csgnn_v1.py"),
        "neural_batch_v4_sha256": file_sha256(REPO_ROOT / "codes/csgnn/neural_batch_v4.py"),
    }
    payload["run_identity_sha256"] = sha256_payload(payload)
    return payload


def _run_paths(protocol: Mapping[str, Any], variant: str, seed: int) -> tuple[Path, Path]:
    run_dir = REPO_ROOT / protocol["paths"]["result_root"] / variant / f"seed_{seed}"
    checkpoint_dir = REPO_ROOT / protocol["paths"]["checkpoint_root"] / variant / f"seed_{seed}"
    return run_dir, checkpoint_dir


def _checkpoint_payload(
    identity: Mapping[str, Any],
    *,
    kind: str,
    epoch: int,
    best_epoch: int,
    best_validation_ap: float,
    model: nn.Module,
    optimizer: Any,
    train_generator: torch.Generator,
) -> dict[str, Any]:
    checkpoint_identity = {
        "checkpoint_schema_version": 1,
        "checkpoint_kind": kind,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_sha256": identity["protocol_sha256"],
        "source_commit": identity["source_commit"],
        "source_tree": identity["source_tree"],
        "cache_identity_sha256": identity["cache_identity_sha256"],
        "variant": identity["variant"],
        "seed": identity["seed"],
    }
    return {
        **checkpoint_identity,
        "checkpoint_identity_sha256": sha256_payload(checkpoint_identity),
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_validation_ap": float(best_validation_ap),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "train_generator_state": train_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
    }


def _load_checkpoint(path: Path, identity: Mapping[str, Any], *, kind: str) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected = {
        "checkpoint_kind": kind,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_sha256": identity["protocol_sha256"],
        "source_commit": identity["source_commit"],
        "source_tree": identity["source_tree"],
        "cache_identity_sha256": identity["cache_identity_sha256"],
        "variant": identity["variant"],
        "seed": identity["seed"],
    }
    mismatches = [key for key, value in expected.items() if payload.get(key) != value]
    checkpoint_identity = {key: payload[key] for key in (
        "checkpoint_schema_version", "checkpoint_kind", "run_identity_sha256", "protocol_sha256",
        "source_commit", "source_tree", "cache_identity_sha256", "variant", "seed"
    )}
    if payload.get("checkpoint_identity_sha256") != sha256_payload(checkpoint_identity):
        mismatches.append("checkpoint_identity_sha256")
    if mismatches:
        raise ValueError(f"MolPCBA checkpoint identity mismatch: {mismatches}")
    return payload


def train_one_run(
    protocol_path: str | Path,
    *,
    variant: str,
    seed: int,
    device_name: str,
) -> dict[str, Any]:
    if device_name != "cuda:0" or not torch.cuda.is_available():
        raise RuntimeError("production MolPCBA training requires logical cuda:0")
    if not tracked_worktree_clean():
        raise RuntimeError("production MolPCBA training requires a clean tracked worktree")
    protocol = load_protocol(protocol_path)
    cache = validate_structural_cache(protocol_path)
    identity = run_identity(protocol, cache, variant, seed)
    run_dir, checkpoint_dir = _run_paths(protocol, variant, seed)
    if run_dir.exists() or checkpoint_dir.exists():
        raise FileExistsError("MolPCBA run is complete or partial; refusing overwrite/retry/resume")
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    atomic_json_write(run_dir / "identity_manifest.json", identity)
    dataset, split, evaluator = load_official_dataset(REPO_ROOT / protocol["dataset"]["local_root"], with_evaluator=True)
    cache_path = REPO_ROOT / protocol["paths"]["structural_cache"]
    collate = make_cached_collate(dataset, cache_path)
    generator = set_deterministic_seed(int(seed))
    train_loader = DataLoader(
        IndexDataset(split["train"].tolist()), batch_size=BATCH_SIZE, shuffle=True,
        generator=generator, num_workers=0, pin_memory=False, collate_fn=collate,
    )
    valid_loader = DataLoader(
        IndexDataset(split["valid"].tolist()), batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=False, collate_fn=collate,
    )
    device = torch.device(device_name)
    model = MolPCBACSGNNV1(variant).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history_path = run_dir / "epoch_history.csv"
    fields = ["epoch", "train_loss", "observed_labels", "validation_ap", "best_validation_ap", "best_epoch", "epoch_wall_time_sec"]
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields).writeheader()
    best_ap = -math.inf
    best_epoch = 0
    stale = 0
    history: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)
    training_started = time.perf_counter()
    termination = "maximum_epochs"
    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss_sum = 0.0
        observed_sum = 0
        batches = 0
        for batch in train_loader:
            moved = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(moved)
            loss, observed = masked_bce_loss(output.logits, moved.targets)
            if not bool(torch.isfinite(output.logits).all()) or not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite MolPCBA training metric")
            loss.backward()
            finite, _, failures = gradients_finite(model, require_present=False)
            if not finite:
                raise FloatingPointError(f"nonfinite/missing MolPCBA gradients: {failures}")
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            optimizer.step()
            loss_sum += float(loss.detach()) * observed
            observed_sum += observed
            batches += 1
        validation_ap, validation_count = evaluate_ap(model, valid_loader, evaluator, device)
        if validation_count != SPLIT_COUNTS["valid"]:
            raise RuntimeError("incomplete MolPCBA validation split")
        train_loss = loss_sum / observed_sum
        improved = validation_ap > best_ap
        if improved:
            best_ap = validation_ap
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        row = {
            "epoch": epoch, "train_loss": train_loss, "observed_labels": observed_sum,
            "validation_ap": validation_ap, "best_validation_ap": best_ap,
            "best_epoch": best_epoch, "epoch_wall_time_sec": time.perf_counter() - epoch_started,
        }
        history.append(row)
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        checkpoint = _checkpoint_payload(
            identity, kind="last", epoch=epoch, best_epoch=best_epoch,
            best_validation_ap=best_ap, model=model, optimizer=optimizer, train_generator=generator,
        )
        atomic_torch_save(checkpoint_dir / "last.pt", checkpoint)
        if improved:
            best_checkpoint = dict(checkpoint)
            best_checkpoint["checkpoint_kind"] = "best"
            checkpoint_identity = {key: best_checkpoint[key] for key in (
                "checkpoint_schema_version", "checkpoint_kind", "run_identity_sha256", "protocol_sha256",
                "source_commit", "source_tree", "cache_identity_sha256", "variant", "seed"
            )}
            best_checkpoint["checkpoint_identity_sha256"] = sha256_payload(checkpoint_identity)
            atomic_torch_save(checkpoint_dir / "best.pt", best_checkpoint)
        print(json.dumps({"event": "epoch_complete", "variant": variant, "seed": seed, **row}), flush=True)
        if stale >= PATIENCE:
            termination = "early_stopping_patience"
            break
    best_path = checkpoint_dir / "best.pt"
    best_checkpoint = _load_checkpoint(best_path, identity, kind="best")
    if best_checkpoint["best_epoch"] != best_epoch or best_checkpoint["best_validation_ap"] != best_ap:
        raise RuntimeError("validation-best checkpoint mismatch")
    model.load_state_dict(best_checkpoint["model_state"])
    best_sha = file_sha256(best_path)
    atomic_json_write(run_dir / "validation_freeze.json", {
        "validation_freeze_schema_version": 1,
        "run_identity_sha256": identity["run_identity_sha256"],
        "best_epoch": best_epoch,
        "best_validation_ap": best_ap,
        "best_checkpoint_sha256": best_sha,
        "checkpoint_identity_sha256": best_checkpoint["checkpoint_identity_sha256"],
        "selection_split": "valid",
        "test_evaluations": 0,
    })
    test_paths = [run_dir / name for name in ("test_inference_started.json", "test_result.json", "test_once_receipt.json")]
    if any(path.exists() for path in test_paths):
        raise RuntimeError("test-once artifact exists before MolPCBA test inference")
    atomic_json_write(test_paths[0], {
        "run_identity_sha256": identity["run_identity_sha256"],
        "best_checkpoint_sha256": best_sha,
        "test_inference_count": 0,
    })
    test_loader = DataLoader(
        IndexDataset(split["test"].tolist()), batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=False, collate_fn=collate,
    )
    test_started = time.perf_counter()
    test_ap, test_count = evaluate_ap(model, test_loader, evaluator, device)
    test_wall = time.perf_counter() - test_started
    if test_count != SPLIT_COUNTS["test"]:
        raise RuntimeError("incomplete MolPCBA test split")
    test_result = {
        "test_result_schema_version": 1,
        "run_identity_sha256": identity["run_identity_sha256"],
        "best_checkpoint_sha256": best_sha,
        "checkpoint_identity_sha256": best_checkpoint["checkpoint_identity_sha256"],
        "best_epoch": best_epoch,
        "best_validation_ap": best_ap,
        "test_ap": test_ap,
        "test_graph_count": test_count,
        "test_evaluation_count": 1,
        "used_for_checkpoint_selection": False,
    }
    atomic_json_write(test_paths[1], test_result)
    receipt = {
        "test_once_receipt_schema_version": 1,
        "run_identity_sha256": identity["run_identity_sha256"],
        "best_checkpoint_sha256": best_sha,
        "test_result_sha256": file_sha256(test_paths[1]),
        "test_evaluation_count": 1,
    }
    atomic_json_write(test_paths[2], receipt)
    cost = {
        "cost_schema_version": 1,
        "training_wall_time_sec": time.perf_counter() - training_started - test_wall,
        "test_wall_time_sec": test_wall,
        "total_wall_time_sec": time.perf_counter() - training_started,
        "epoch_wall_time_sec": [row["epoch_wall_time_sec"] for row in history],
        "mean_epoch_wall_time_sec": statistics.mean(row["epoch_wall_time_sec"] for row in history),
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cache_size_bytes": cache["cache_size_bytes"],
        "cache_build_wall_time_sec": cache["build_wall_time_sec"],
    }
    atomic_json_write(run_dir / "cost_report.json", cost)
    completion = {
        "run_completion_schema_version": RUN_SCHEMA_VERSION,
        "status": "completed",
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_path": identity["protocol_path"],
        "protocol_sha256": identity["protocol_sha256"],
        "source_commit": identity["source_commit"],
        "source_tree": identity["source_tree"],
        "cache_identity_sha256": identity["cache_identity_sha256"],
        "variant": variant,
        "seed": int(seed),
        "completed_epochs": len(history),
        "termination_reason": termination,
        "best_epoch": best_epoch,
        "best_validation_ap": best_ap,
        "best_checkpoint_sha256": best_sha,
        "checkpoint_identity_sha256": best_checkpoint["checkpoint_identity_sha256"],
        "test_ap": test_ap,
        "test_result_sha256": file_sha256(test_paths[1]),
        "test_once_receipt_sha256": file_sha256(test_paths[2]),
        "test_evaluation_count": 1,
        "validation_selection_split": "valid",
        "official_evaluator": "ogbg-molpcba",
        "missing_label_mask": "not_nan",
        "runtime_backend": "vectorized_cycle_segment_v2",
        "K": K,
        "R": R,
    }
    completion["completion_identity_sha256"] = sha256_payload(completion)
    atomic_json_write(run_dir / "run_completion.json", completion)
    verify_run(protocol_path, variant=variant, seed=seed)
    return completion


def verify_run(protocol_path: str | Path, *, variant: str, seed: int) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    cache = validate_structural_cache(protocol_path)
    identity = run_identity(protocol, cache, variant, seed)
    run_dir, checkpoint_dir = _run_paths(protocol, variant, seed)
    completion_path = run_dir / "run_completion.json"
    if not completion_path.is_file():
        raise FileNotFoundError(f"partial or absent MolPCBA run: {run_dir}")
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    observed_identity = completion.pop("completion_identity_sha256", None)
    failures: list[str] = []
    if observed_identity != sha256_payload(completion): failures.append("completion_identity_sha256")
    checks = {
        "status": "completed", "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_sha256": identity["protocol_sha256"], "source_commit": identity["source_commit"],
        "source_tree": identity["source_tree"], "cache_identity_sha256": identity["cache_identity_sha256"],
        "variant": variant, "seed": int(seed), "test_evaluation_count": 1,
    }
    failures.extend(key for key, value in checks.items() if completion.get(key) != value)
    best = _load_checkpoint(checkpoint_dir / "best.pt", identity, kind="best")
    _load_checkpoint(checkpoint_dir / "last.pt", identity, kind="last")
    if completion.get("best_checkpoint_sha256") != file_sha256(checkpoint_dir / "best.pt"): failures.append("best_checkpoint_sha256")
    if completion.get("checkpoint_identity_sha256") != best["checkpoint_identity_sha256"]: failures.append("checkpoint_identity_sha256")
    result_path = run_dir / "test_result.json"
    receipt_path = run_dir / "test_once_receipt.json"
    if not result_path.is_file() or not receipt_path.is_file(): failures.append("test_once_files")
    else:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if result.get("test_evaluation_count") != 1 or receipt.get("test_evaluation_count") != 1: failures.append("test_once_count")
        if receipt.get("test_result_sha256") != file_sha256(result_path): failures.append("test_result_sha256")
        if result.get("best_checkpoint_sha256") != completion.get("best_checkpoint_sha256"): failures.append("test_best_checkpoint")
    if not math.isfinite(float(completion.get("best_validation_ap", math.nan))) or not math.isfinite(float(completion.get("test_ap", math.nan))):
        failures.append("nonfinite_metric")
    if failures:
        raise ValueError(f"invalid MolPCBA completion {variant} seed {seed}: {failures}")
    completion["completion_identity_sha256"] = observed_identity
    return {"valid": True, "completion": completion, "run_dir": str(run_dir), "checkpoint_dir": str(checkpoint_dir)}


def aggregate_runs(protocol_path: str | Path) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    rows: list[dict[str, Any]] = []
    completions: list[dict[str, Any]] = []
    for seed in SEEDS:
        by_variant: dict[str, dict[str, Any]] = {}
        for variant in VARIANTS:
            report = verify_run(protocol_path, variant=variant, seed=seed)
            by_variant[variant] = report["completion"]
            completions.append({
                "variant": variant,
                "seed": seed,
                "run_identity_sha256": report["completion"]["run_identity_sha256"],
                "completion_identity_sha256": report["completion"]["completion_identity_sha256"],
                "checkpoint_identity_sha256": report["completion"]["checkpoint_identity_sha256"],
            })
        p = by_variant[VARIANTS[0]]
        full = by_variant[VARIANTS[1]]
        rows.append({
            "seed": seed,
            "p_validation_ap": p["best_validation_ap"],
            "full_validation_ap": full["best_validation_ap"],
            "validation_delta_full_minus_p": full["best_validation_ap"] - p["best_validation_ap"],
            "p_test_ap": p["test_ap"],
            "full_test_ap": full["test_ap"],
            "test_delta_full_minus_p": full["test_ap"] - p["test_ap"],
        })
    def paired(key: str) -> dict[str, Any]:
        values = [float(row[key]) for row in rows]
        return {
            "mean_delta": statistics.mean(values),
            "sample_std_delta": statistics.stdev(values),
            "median_delta": statistics.median(values),
            "full_win_count": sum(value > 0 for value in values),
            "p_win_count": sum(value < 0 for value in values),
            "tie_count": sum(value == 0 for value in values),
        }
    payload = {
        "molpcba_paired_summary_schema_version": 1,
        "dataset": "ogbg-molpcba",
        "metric": "ap",
        "higher_is_better": True,
        "protocol_path": protocol["_path"],
        "protocol_sha256": protocol["_sha256"],
        "source_commit": git_value("rev-parse", "HEAD"),
        "source_tree": git_value("rev-parse", "HEAD^{tree}"),
        "variants": {"P": VARIANTS[0], "Full": VARIANTS[1]},
        "seeds": list(SEEDS),
        "per_seed": rows,
        "validation_paired_summary": paired("validation_delta_full_minus_p"),
        "test_paired_summary": paired("test_delta_full_minus_p"),
        "completion_identities": completions,
        "test_evaluations_per_run": 1,
        "automatic_retry_used": False,
        "automatic_resume_used": False,
    }
    output = REPO_ROOT / protocol["paths"]["summary"]
    atomic_json_write(output, payload)
    return payload


def classify_run(protocol_path: str | Path, variant: str, seed: int) -> str:
    protocol = load_protocol(protocol_path)
    run_dir, checkpoint_dir = _run_paths(protocol, variant, seed)
    if not run_dir.exists() and not checkpoint_dir.exists():
        return "absent"
    if (run_dir / "run_completion.json").is_file():
        try:
            verify_run(protocol_path, variant=variant, seed=seed)
        except Exception:
            return "invalid_complete"
        return "valid_complete"
    if any((run_dir / name).exists() for name in ("test_inference_started.json", "test_result.json", "test_once_receipt.json")):
        return "post_test_incomplete_nonresumable"
    return "partial_nonresumable"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exact current-realization ogbg-molpcba P/Full runner")
    parser.add_argument("--dataset", choices=["ogbg-molpcba"], default="ogbg-molpcba")
    parser.add_argument("--model", choices=["CSGNN"], default="CSGNN")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--cpu-check", action="store_true")
    modes.add_argument("--measure-preprocessing", action="store_true")
    modes.add_argument("--prepare-cache", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--train", action="store_true")
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--aggregate", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample-count", type=int, default=4096)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cpu_check:
        payload = cpu_parsing_check(args.protocol)
    elif args.measure_preprocessing:
        payload = measure_preprocessing_scalability(args.protocol, sample_count=args.sample_count)
    elif args.prepare_cache:
        payload = build_structural_cache(args.protocol)
    elif args.smoke:
        payload = gpu_smoke(args.protocol, device_name=args.device)
    elif args.aggregate:
        payload = aggregate_runs(args.protocol)
    else:
        if args.variant is None or args.seed is None:
            raise SystemExit("--variant and --seed are required for --train/--verify")
        if args.train:
            payload = train_one_run(args.protocol, variant=args.variant, seed=args.seed, device_name=args.device)
        else:
            payload = verify_run(args.protocol, variant=args.variant, seed=args.seed)
    if args.output:
        output = args.output if args.output.is_absolute() else REPO_ROOT / args.output
        atomic_json_write(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
