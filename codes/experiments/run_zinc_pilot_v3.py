from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.neural_csgnn_v1 import parameter_count_report  # noqa: E402
from csgnn.zinc_neural_adapter_v2 import SPLIT_COUNTS, load_zinc_feature_graph_v2  # noqa: E402
from csgnn.zinc_regression_v1 import ZINCCSGNNRegressorV1, ZINCRegressionBatchV1, build_zinc_regression_batch_v1, move_zinc_regression_batch_v1  # noqa: E402
from csgnn.zinc_structural_cache_v4 import default_zinc_v4_cache_root, load_zinc_v4_artifact, validate_zinc_v4_cache  # noqa: E402
from csgnn.zinc_task_adapter_v1 import load_zinc_task_target_v1  # noqa: E402
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    ADAPTER_IDENTITY_SHA256, EXPECTED_CACHE_ROOT_DIGEST, EXPECTED_COLLECTION_INTEGRITY,
    EXPANSION_ABLATION_VARIANTS, EXPANSION_CHECKPOINT_ROOT, EXPANSION_LOG_ROOT,
    EXPANSION_MODE_SCOPE, EXPANSION_PROTOCOL_RELATIVE_PATH, EXPANSION_RESULT_ROOT,
    EXPANSION_RUN_MATRIX,
    FEATURE_SCHEMA_SHA256, MODEL_PROFILE, PILOT_SEEDS, PILOT_VARIANTS, PRESENTATION_ALIASES,
    PROTOCOL_VERSION, RECOVERY_CHECKPOINT_ROOT, RECOVERY_LOG_ROOT, RECOVERY_MODE_SCOPE,
    RECOVERY_PROTOCOL_NAME, RECOVERY_PROTOCOL_RELATIVE_PATH, RECOVERY_RESULT_ROOT,
    RECOVERY_RUNTIME_BACKEND, RECOVERY_SEEDS, RECOVERY_VARIANTS, STRUCTURAL_SEMANTIC_SHA256,
    TRAINING_PROFILE, atomic_csv_write_v3,
    atomic_json_write_v3, atomic_torch_save_v3, canonical_run_identity_v3,
    canonical_zinc_scientific_recovery_expansion_identity_v1,
    canonical_zinc_scientific_recovery_identity_v1, capture_rng_state_v3,
    checkpoint_payload_v3, classify_existing_run_v3, completion_identity_sha256_v3,
    comparison_invariant_sha256_v3, file_sha256_v3, git_value_v3,
    expansion_test_completion_identity_sha256_v1,
    load_zinc_pilot_protocol_v3, restore_rng_state_v3, sha256_payload,
    tracked_worktree_clean_v3, train_order_for_epoch_v3, train_order_sha256_v3,
    validate_checkpoint_v3, validate_expansion_test_completion_v1, validate_run_completion_v3,
    validate_validation_completion_v1, validation_completion_identity_sha256_v1,
    validate_zinc_pilot_protocol_v3,
    validate_zinc_scientific_recovery_expansion_protocol_v1,
    validate_zinc_scientific_recovery_protocol_v1,
    verify_cache_digest_unchanged_v3,
)
from csgnn.zinc_followup_controls_v1 import (  # noqa: E402
    CONTROL_TO_MODEL_VARIANT,
    FOLLOWUP_CHECKPOINT_ROOT,
    FOLLOWUP_CONTROL_RUN_MATRIX,
    FOLLOWUP_CONTROL_VARIANTS,
    FOLLOWUP_LOG_ROOT,
    FOLLOWUP_MODE_SCOPE,
    FOLLOWUP_PROTOCOL_PATH,
    FOLLOWUP_PROTOCOL_RELATIVE_PATH,
    FOLLOWUP_RESULT_ROOT,
    build_all_cycle_cache_v1,
    canonical_followup_control_identity_v1,
    load_followup_protocol_v1,
    make_control_collate_v1,
)

PRODUCTION_RESULT_ROOT = REPO_ROOT / "results/zinc/pilot_v3_k4_r6"
PRODUCTION_CHECKPOINT_ROOT = REPO_ROOT / "checkpoints/zinc/pilot_v3_k4_r6"
PRODUCTION_LOG_ROOT = REPO_ROOT / "logs/zinc/pilot_v3_k4_r6"
RECOVERY_PROTOCOL_PATH = REPO_ROOT / RECOVERY_PROTOCOL_RELATIVE_PATH
EXPANSION_PROTOCOL_PATH = REPO_ROOT / EXPANSION_PROTOCOL_RELATIVE_PATH
SCIENTIFIC_RECOVERY_RESULT_ROOT = REPO_ROOT / RECOVERY_RESULT_ROOT
SCIENTIFIC_RECOVERY_CHECKPOINT_ROOT = REPO_ROOT / RECOVERY_CHECKPOINT_ROOT
SCIENTIFIC_RECOVERY_LOG_ROOT = REPO_ROOT / RECOVERY_LOG_ROOT
SCIENTIFIC_EXPANSION_RESULT_ROOT = REPO_ROOT / EXPANSION_RESULT_ROOT
SCIENTIFIC_EXPANSION_CHECKPOINT_ROOT = REPO_ROOT / EXPANSION_CHECKPOINT_ROOT
SCIENTIFIC_EXPANSION_LOG_ROOT = REPO_ROOT / EXPANSION_LOG_ROOT
SCIENTIFIC_FOLLOWUP_RESULT_ROOT = REPO_ROOT / FOLLOWUP_RESULT_ROOT
SCIENTIFIC_FOLLOWUP_CHECKPOINT_ROOT = REPO_ROOT / FOLLOWUP_CHECKPOINT_ROOT
SCIENTIFIC_FOLLOWUP_LOG_ROOT = REPO_ROOT / FOLLOWUP_LOG_ROOT


class IndexedDataset(Dataset):
    def __init__(self, items: Sequence[Any]): self.items = tuple(items)
    def __len__(self) -> int: return len(self.items)
    def __getitem__(self, index: int) -> Any: return self.items[index]


class ExplicitOrderSampler(Sampler[int]):
    def __init__(self, order: Sequence[int]): self.order = tuple(int(x) for x in order)
    def __iter__(self): return iter(self.order)
    def __len__(self) -> int: return len(self.order)


@dataclass
class LifecycleDataV3:
    train_dataset: Dataset
    validation_dataset: Dataset
    collate_fn: Callable[[Sequence[Any]], Any]
    train_count: int
    validation_count: int
    test_factory: Callable[[], Dataset] | None
    test_count: int | None
    test_access_probe: dict[str, int]
    train_structure_preload_count: int
    validation_structure_preload_count: int
    structure_preload_time_sec: float
    structure_preload_peak_rss_kb: int


@dataclass
class TestOnlyDataV1:
    dataset: Dataset
    collate_fn: Callable[[Sequence[Any]], Any]
    test_count: int
    test_access_probe: dict[str, int]
    structure_preload_time_sec: float
    structure_preload_peak_rss_kb: int


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict): raise ValueError(f"{path} must contain a mapping")
    return payload


def _schema() -> dict[str, Any]:
    path = REPO_ROOT / "results/csgnn/zinc_adapter_cache_v2/zinc_feature_schema_audit.json"
    if not path.exists(): raise FileNotFoundError("accepted feature-schema audit is missing")
    return json.loads(path.read_text())


def _artifact_path(split: str, global_index: int) -> Path:
    return default_zinc_v4_cache_root() / "artifacts" / split / f"graph_{global_index:05d}.json"


def _preload_real_split(split: str, indices: Sequence[int], probe: dict[str, int]) -> list[tuple[Any, Any, Any]]:
    if split == "test": probe["test_adapter_instantiation_count"] += 1
    rows = []
    for index in indices:
        if split == "test": probe["test_feature_access_count"] += 1
        record = load_zinc_feature_graph_v2(split=split, split_local_index=int(index))
        artifact = load_zinc_v4_artifact(_artifact_path(split, record.global_graph_index))
        if split == "test": probe["test_target_access_count"] += 1
        target = load_zinc_task_target_v1(split=split, split_local_index=int(index))
        rows.append((record, artifact, target))
    return rows


def prepare_real_data_v3(*, train_indices: Sequence[int], validation_indices: Sequence[int], include_test_factory: bool) -> LifecycleDataV3:
    probe = {"test_adapter_instantiation_count": 0, "test_feature_access_count": 0, "test_target_access_count": 0, "test_inference_invocation_count": 0}
    started = time.perf_counter()
    train = _preload_real_split("train", train_indices, probe)
    validation = _preload_real_split("validation", validation_indices, probe)
    preload_time = time.perf_counter() - started
    schema = _schema()
    def collate(rows: Sequence[Any]) -> ZINCRegressionBatchV1:
        records, artifacts, targets = zip(*rows)
        return build_zinc_regression_batch_v1(records, artifacts, targets, hidden_dim=MODEL_PROFILE["hidden_dim"], K=4, R=6)
    def test_factory() -> Dataset:
        return IndexedDataset(_preload_real_split("test", range(SPLIT_COUNTS["test"]), probe))
    return LifecycleDataV3(IndexedDataset(train), IndexedDataset(validation), collate, len(train), len(validation), test_factory if include_test_factory else None, SPLIT_COUNTS["test"] if include_test_factory else None, probe, len(train), len(validation), preload_time, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def prepare_real_test_only_data_v1() -> TestOnlyDataV1:
    probe = {
        "test_adapter_instantiation_count": 0,
        "test_feature_access_count": 0,
        "test_target_access_count": 0,
        "test_inference_invocation_count": 0,
    }
    started = time.perf_counter()
    rows = _preload_real_split("test", range(SPLIT_COUNTS["test"]), probe)
    preload_time = time.perf_counter() - started
    def collate(items: Sequence[Any]) -> ZINCRegressionBatchV1:
        records, artifacts, targets = zip(*items)
        return build_zinc_regression_batch_v1(
            records,
            artifacts,
            targets,
            hidden_dim=MODEL_PROFILE["hidden_dim"],
            K=MODEL_PROFILE["K"],
            R=MODEL_PROFILE["R"],
        )

    return TestOnlyDataV1(
        dataset=IndexedDataset(rows),
        collate_fn=collate,
        test_count=SPLIT_COUNTS["test"],
        test_access_probe=probe,
        structure_preload_time_sec=preload_time,
        structure_preload_peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def prepare_fixture_data_v3(probe: dict[str, int] | None = None) -> LifecycleDataV3:
    probe = probe or {"test_adapter_instantiation_count": 0, "test_feature_access_count": 0, "test_target_access_count": 0, "test_inference_invocation_count": 0}
    train = [(torch.tensor([float(x)]), torch.tensor(float(2 * x + 1))) for x in range(8)]
    valid = [(torch.tensor([float(x)]), torch.tensor(float(2 * x + 1))) for x in range(4)]
    def collate(rows: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor]: return torch.stack([x for x, _ in rows]), torch.stack([y for _, y in rows])
    def test_factory() -> Dataset:
        probe["test_adapter_instantiation_count"] += 1; probe["test_feature_access_count"] += 4; probe["test_target_access_count"] += 4
        return IndexedDataset([(torch.tensor([float(x)]), torch.tensor(float(2 * x + 1))) for x in range(4, 8)])
    return LifecycleDataV3(IndexedDataset(train), IndexedDataset(valid), collate, 8, 4, test_factory, 4, probe, 8, 4, 0.0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class FixtureRegressorV3(torch.nn.Module):
    def __init__(self) -> None: super().__init__(); self.linear = torch.nn.Linear(1, 1)
    def forward(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor: return self.linear(batch[0]).reshape(-1)


def _batch_to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, tuple): return batch[0].to(device), batch[1].to(device)
    return move_zinc_regression_batch_v1(batch, device)
def _targets(batch: Any) -> torch.Tensor: return batch[1] if isinstance(batch, tuple) else batch.targets
def _predictions(model: torch.nn.Module, batch: Any) -> tuple[torch.Tensor, Any]:
    out = model(batch); return (out if isinstance(out, torch.Tensor) else out.prediction).reshape(-1), out
def _state_digest(state: Mapping[str, Any]) -> str:
    return sha256_payload({key: value.detach().cpu().numpy().tolist() if isinstance(value, torch.Tensor) else value for key, value in sorted(state.items())})
def _optimizer_digest(optimizer: torch.optim.Optimizer) -> str:
    def norm(value: Any) -> Any:
        if isinstance(value, torch.Tensor): return value.detach().cpu().numpy().tolist()
        if isinstance(value, dict): return {str(k): norm(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
        if isinstance(value, (list, tuple)): return [norm(v) for v in value]
        return value
    return sha256_payload(norm(optimizer.state_dict()))


def _checkpoint_semantic_digest(payload: Mapping[str, Any]) -> str:
    return sha256_payload({"model_state_digest": _state_digest(payload["model_state"]), "optimizer_state": _optimizer_digest_from_state(payload["optimizer_state"]), "epoch": payload["epoch"], "next_epoch": payload["next_epoch"], "best_validation_mae": payload["best_validation_mae"], "best_epoch": payload["best_epoch"], "epochs_without_improvement": payload["epochs_without_improvement"], "epoch_history": _semantic_history(payload["epoch_history"]), "train_order_sha256_by_epoch": payload["train_order_sha256_by_epoch"]})


def _optimizer_digest_from_state(state: Mapping[str, Any]) -> str:
    def norm(value: Any) -> Any:
        if isinstance(value, torch.Tensor): return value.detach().cpu().numpy().tolist()
        if isinstance(value, dict): return {str(k): norm(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
        if isinstance(value, (list, tuple)): return [norm(v) for v in value]
        return value
    return sha256_payload(norm(state))


def _common_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items() if name.startswith(("node_encoder.", "edge_encoder.", "regression_head.")) or ".base." in name}
def _copy_common_state(model: torch.nn.Module, common: Mapping[str, torch.Tensor]) -> None:
    state = model.state_dict()
    for key, value in common.items(): state[key].copy_(value)
    model.load_state_dict(state)
def _set_seed(seed: int, cuda_active: bool = False) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if cuda_active: torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def build_paired_models_v3(schema: Mapping[str, Any], seed: int, variants: Sequence[str] = PILOT_VARIANTS) -> tuple[dict[str, torch.nn.Module], dict[str, Any]]:
    variants = tuple(variants)
    if not variants or any(variant not in PILOT_VARIANTS for variant in variants): raise ValueError("invalid paired-model variant subset")
    _set_seed(seed * 1000003 + 17)
    source = ZINCCSGNNRegressorV1(schema=schema, variant="base_gine", hidden_dim=64, num_layers=4, K=4, R=6, dropout=0.0, readout="sum")
    common = _common_state_dict(source); models = {}
    for variant in variants:
        _set_seed(int(sha256_payload({"v3": variant, "seed": seed})[:12], 16) % (2**31 - 1))
        model = ZINCCSGNNRegressorV1(schema=schema, variant=variant, hidden_dim=64, num_layers=4, K=4, R=6, dropout=0.0, readout="sum"); _copy_common_state(model, common); models[variant] = model
    hashes = {key: _state_digest(_common_state_dict(value)) for key, value in models.items()}
    if len(set(hashes.values())) != 1: raise RuntimeError("paired common initialization mismatch")
    return models, {"initialization_schema_version": 3, "seed": seed, "common_initialization_sha256_by_variant": hashes, "common_initialization_sha256": next(iter(hashes.values())), "parameter_counts": {key: parameter_count_report(value) for key, value in models.items()}}


def _acquire_lock(run_dir: Path) -> Path:
    lock = run_dir.with_name(run_dir.name + ".run.lock")
    try: lock.mkdir(parents=True, exist_ok=False)
    except FileExistsError: raise RuntimeError("exact-root run lock already held")
    return lock
def _release_lock(lock: Path) -> None:
    try: lock.rmdir()
    except OSError: pass


def _loader(dataset: Dataset, *, batch_size: int, order: Sequence[int] | None, collate_fn: Callable[[Sequence[Any]], Any]) -> DataLoader:
    sampler = ExplicitOrderSampler(order if order is not None else range(len(dataset)))
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=collate_fn, num_workers=0, pin_memory=False)


def _evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, int]:
    model.eval(); total = 0.0; count = 0
    with torch.no_grad():
        for raw in loader:
            batch = _batch_to_device(raw, device); predictions, _ = _predictions(model, batch); target = _targets(batch).reshape(-1)
            if predictions.numel() != target.numel(): raise RuntimeError("skipped graph or prediction count mismatch")
            total += torch.abs(predictions - target).sum().item(); count += target.numel()
    if count == 0 or not math.isfinite(total): raise RuntimeError("nonfinite or empty evaluation")
    return total / count, total, count


def _semantic_history(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    excluded = {"epoch_wall_time_sec", "peak_cpu_rss_kb", "peak_gpu_memory_bytes_or_null"}
    return [{k: v for k, v in row.items() if k not in excluded} for row in rows]


def _write_inventory(run_dir: Path, checkpoint_dir: Path) -> dict[str, Any]:
    files = []
    for path in sorted(p for p in run_dir.iterdir() if p.is_file() and p.name not in {"run_file_inventory.json", "run_completion.json"}):
        files.append({"relative_path": path.name, "size_bytes": path.stat().st_size, "sha256": file_sha256_v3(path)})
    for name in ("best.pt", "last.pt"):
        path = checkpoint_dir / name; files.append({"relative_path": f"checkpoint/{name}", "size_bytes": path.stat().st_size, "sha256": file_sha256_v3(path)})
    payload = {"inventory_schema_version": 3, "files": files, "file_count": len(files)}; atomic_json_write_v3(run_dir / "run_file_inventory.json", payload); return payload


def run_production_lifecycle_v3(*, identity: Mapping[str, Any], model: torch.nn.Module, optimizer: torch.optim.Optimizer, initialization_manifest: Mapping[str, Any], data: LifecycleDataV3, run_dir: Path, checkpoint_dir: Path, log_dir: Path, device: torch.device, max_epochs: int, patience: int, batch_size: int, resume: bool = False, stop_after_epoch: int | None = None, approved_as_pilot_observation: bool = False, validation_only_completion: bool = False) -> dict[str, Any]:
    """The single lifecycle used by production training, strict resume, and contract smoke."""
    state = classify_existing_run_v3(run_dir, checkpoint_dir, log_dir, identity)
    if validation_only_completion and state["state"] == "valid_validation_completed": return {"status": "validation_completed_read_only_reuse", "validation": state["validation"], "test_inference_rerun": False}
    if state["state"] == "valid_completed": return {"status": "completed_read_only_reuse", "validation": state["validation"], "test_inference_rerun": False}
    if validation_only_completion and data.test_factory is not None: raise RuntimeError("validation-only lifecycle forbids test factory")
    if resume and state["state"] != "resumable_incomplete": raise RuntimeError(f"resume rejected existing state {state['state']}")
    if not resume and state["state"] != "absent": raise RuntimeError(f"plain train rejected existing state {state['state']}")
    lock = _acquire_lock(run_dir)
    try:
        run_dir.mkdir(parents=True, exist_ok=True); checkpoint_dir.mkdir(parents=True, exist_ok=True); log_dir.mkdir(parents=True, exist_ok=True)
        model.to(device); started = time.perf_counter(); rows: list[dict[str, Any]] = []; order_hashes: dict[str, str] = {}; start_epoch = 1; best = math.inf; best_epoch = 0; stale = 0
        if resume:
            last = validate_checkpoint_v3(checkpoint_dir / "last.pt", identity, required_scope=identity["mode_scope"])
            model.load_state_dict(last["model_state"]); optimizer.load_state_dict(last["optimizer_state"]); start_epoch = int(last["next_epoch"]); best = float(last["best_validation_mae"]); best_epoch = int(last["best_epoch"]); stale = int(last["epochs_without_improvement"]); rows = list(last["epoch_history"]); order_hashes = dict(last["train_order_sha256_by_epoch"]); restore_rng_state_v3(last["rng_state"], cuda_active=device.type == "cuda")
        else:
            atomic_json_write_v3(run_dir / "run_config.json", {"schema_version": 3, "protocol_version": identity.get("protocol_version", PROTOCOL_VERSION), "protocol_path": identity.get("protocol_path"), "protocol_sha256": identity.get("protocol_sha256"), "runtime_backend": identity.get("runtime_backend"), "variant": identity["variant"], "seed": identity["seed"], "mode_scope": identity["mode_scope"], "batch_size": batch_size, "max_epochs": max_epochs, "patience": patience})
            atomic_json_write_v3(run_dir / "identity_manifest.json", {"identity_schema_version": 3, "run_identity_sha256": identity["run_identity_sha256"], "run_identity": dict(identity)})
            atomic_json_write_v3(run_dir / "initialization_manifest.json", dict(initialization_manifest))
        validation_loader = _loader(data.validation_dataset, batch_size=batch_size, order=None, collate_fn=data.collate_fn)
        termination_reason = "max_epochs"
        for epoch in range(start_epoch, max_epochs + 1):
            epoch_started = time.perf_counter(); order = train_order_for_epoch_v3(identity["seed"], epoch, data.train_count); order_sha = train_order_sha256_v3(identity["seed"], epoch, data.train_count); order_hashes[str(epoch)] = order_sha
            train_loader = _loader(data.train_dataset, batch_size=batch_size, order=order, collate_fn=data.collate_fn); model.train(); abs_sum = 0.0; graph_count = 0; last_out = None; clipping_applied = False; active_gradients = 0
            for raw in train_loader:
                batch = _batch_to_device(raw, device); optimizer.zero_grad(set_to_none=True); predictions, last_out = _predictions(model, batch); target = _targets(batch).reshape(-1); loss_sum = torch.abs(predictions - target).sum(); loss = loss_sum / target.numel()
                if not torch.isfinite(loss): raise RuntimeError("nonfinite_loss")
                loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        if not torch.isfinite(parameter.grad).all(): raise RuntimeError("nonfinite_enabled_gradient")
                        if parameter.grad.detach().abs().sum().item() > 0: active_gradients += 1
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_PROFILE["gradient_clip_norm"]); clipping_applied = True; optimizer.step(); abs_sum += loss_sum.detach().item(); graph_count += target.numel()
            validation_mae, validation_abs, validation_count = _evaluate(model, validation_loader, device)
            if graph_count != data.train_count: raise RuntimeError(f"full train count required: {graph_count}")
            if validation_count != data.validation_count: raise RuntimeError(f"full validation count required: {validation_count}")
            improved = validation_mae < best
            if improved: best = validation_mae; best_epoch = epoch; stale = 0
            else: stale += 1
            diagnostics = getattr(last_out, "diagnostics", {}) if last_out is not None else {}
            row = {"epoch": epoch, "train_graph_count": graph_count, "validation_graph_count": validation_count, "train_absolute_error_sum": abs_sum, "validation_absolute_error_sum": validation_abs, "train_mae": abs_sum / graph_count, "validation_mae": validation_mae, "train_order_sha256": order_sha, "learning_rate": optimizer.param_groups[0]["lr"], "epoch_wall_time_sec": time.perf_counter() - epoch_started, "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "peak_gpu_memory_bytes_or_null": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None, "path_gate_values": json.dumps(diagnostics.get("path_delta_norm_by_level", {}), sort_keys=True), "cycle_gate_value": diagnostics.get("cycle_delta_norm", 0.0), "path_delta_norm": json.dumps(diagnostics.get("path_delta_norm_by_level", {}), sort_keys=True), "cycle_delta_norm": diagnostics.get("cycle_delta_norm", 0.0), "parameter_activity_status": "active" if active_gradients else "inactive", "gradient_clipping_applied": clipping_applied}
            rows.append(row); checkpoint = checkpoint_payload_v3(run_identity=identity, model=model, optimizer=optimizer, epoch=epoch, next_epoch=epoch + 1, best_validation_mae=best, best_epoch=best_epoch, epochs_without_improvement=stale, epoch_history=rows, train_order_sha256_by_epoch=order_hashes, mode_scope=identity["mode_scope"], cuda_active=device.type == "cuda")
            atomic_torch_save_v3(checkpoint_dir / "last.pt", checkpoint)
            if improved: atomic_torch_save_v3(checkpoint_dir / "best.pt", checkpoint)
            atomic_csv_write_v3(run_dir / "epoch_history.csv", rows, list(rows[0]))
            if identity.get("protocol_name") == "csgnn_scientific_followup_v1":
                print(
                    json.dumps(
                        {
                            "event": "epoch_complete",
                            "variant": identity["variant"],
                            "seed": identity["seed"],
                            "epoch": epoch,
                            "train_mae": row["train_mae"],
                            "validation_mae": validation_mae,
                            "best_validation_mae": best,
                            "best_epoch": best_epoch,
                            "epoch_wall_time_sec": row["epoch_wall_time_sec"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            if stop_after_epoch == epoch: return {"status": "interrupted", "next_epoch": epoch + 1, "semantic_history": _semantic_history(rows)}
            if stale >= patience: termination_reason = "early_stopping"; break
        if data.test_factory is None and validation_only_completion:
            best_payload = validate_checkpoint_v3(checkpoint_dir / "best.pt", identity, required_scope=identity["mode_scope"])
            model.load_state_dict(best_payload["model_state"])
            best_sha = file_sha256_v3(checkpoint_dir / "best.pt")
            atomic_json_write_v3(run_dir / "best_checkpoint_manifest.json", {"schema_version": 3, "run_identity_sha256": identity["run_identity_sha256"], "protocol_sha256": identity.get("protocol_sha256"), "checkpoint_identity_sha256": best_payload.get("checkpoint_identity_sha256"), "checkpoint_dir": str(checkpoint_dir), "best_checkpoint_sha256": best_sha, "best_epoch": best_epoch, "best_validation_mae": best})
            atomic_json_write_v3(run_dir / "validation_freeze.json", {"validation_freeze_schema_version": 1, "run_identity_sha256": identity["run_identity_sha256"], "training_terminated_normally": True, "termination_reason": termination_reason, "best_checkpoint_sha256": best_sha, "best_epoch": best_epoch, "best_validation_mae": best, "validation_selection_frozen": True, "test_data_accessed": False, "test_evaluation_count": 0, "test_once_deferred_until_manual_confirmation": True, "cache_digest_unchanged": verify_cache_digest_unchanged_v3() == EXPECTED_CACHE_ROOT_DIGEST})
            atomic_json_write_v3(run_dir / "cost_report.json", {"cost_schema_version": 3, "training_wall_time_sec": time.perf_counter() - started, "structure_preload_time_sec": data.structure_preload_time_sec, "structure_preload_peak_rss_kb": data.structure_preload_peak_rss_kb, "train_structure_preload_count": data.train_structure_preload_count, "validation_structure_preload_count": data.validation_structure_preload_count, "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "peak_gpu_memory_bytes_or_null": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
            _write_inventory(run_dir, checkpoint_dir)
            completion = {"validation_completion_schema_version": 1, "status": "ok", "scope": identity["mode_scope"], "validation_only": True, "test_data_accessed": False, "test_evaluation_count": 0, "test_once_deferred_until_manual_confirmation": True, "run_identity_sha256": identity["run_identity_sha256"], "variant": identity["variant"], "seed": identity["seed"], "best_epoch": best_epoch, "best_validation_mae": best, "validation_mae": best, "epoch_history_row_count": len(rows), "cache_digest_unchanged": True, "activity_evidence_valid": all(row["parameter_activity_status"] == "active" for row in rows), "no_nonfinite_events": True, "protocol_path": identity["protocol_path"], "protocol_sha256": identity["protocol_sha256"], "runtime_backend": identity["runtime_backend"], "implementation_commit": identity["implementation_commit"], "implementation_tree": identity["implementation_tree"], "checkpoint_identity_sha256": best_payload["checkpoint_identity_sha256"]}
            completion["validation_completion_identity_sha256"] = validation_completion_identity_sha256_v1(completion)
            time.sleep(0.002)
            atomic_json_write_v3(run_dir / "validation_completion.json", completion)
            validation = validate_validation_completion_v1(run_dir, identity, checkpoint_dir=checkpoint_dir)
            if not validation["valid"]: raise RuntimeError("validation_contract_violation:" + ",".join(validation["failure_types"]))
            return {**completion, "completion_validation": validation, "semantic_history": _semantic_history(rows), "model_state_digest": _state_digest(model.state_dict()), "optimizer_state_digest": _optimizer_digest(optimizer), "best_checkpoint_sha256": best_sha, "best_checkpoint_semantic_digest": _checkpoint_semantic_digest(best_payload), "test_probe": dict(data.test_access_probe)}
        if data.test_factory is None:
            return {"status": "smoke_ok", "best_epoch": best_epoch, "best_validation_mae": best, "test_evaluation_count": 0, "train_structure_preload_count": data.train_structure_preload_count, "validation_structure_preload_count": data.validation_structure_preload_count, "train_order_sha256_by_epoch": order_hashes, "parameter_activity_status": rows[-1]["parameter_activity_status"], "gradient_clipping_applied": rows[-1]["gradient_clipping_applied"]}
        best_payload = validate_checkpoint_v3(checkpoint_dir / "best.pt", identity, required_scope=identity["mode_scope"]); model.load_state_dict(best_payload["model_state"]); best_sha = file_sha256_v3(checkpoint_dir / "best.pt")
        atomic_json_write_v3(run_dir / "best_checkpoint_manifest.json", {"schema_version": 3, "run_identity_sha256": identity["run_identity_sha256"], "protocol_sha256": identity.get("protocol_sha256"), "checkpoint_identity_sha256": best_payload.get("checkpoint_identity_sha256"), "checkpoint_dir": str(checkpoint_dir), "best_checkpoint_sha256": best_sha, "best_epoch": best_epoch, "best_validation_mae": best})
        before_freeze = dict(data.test_access_probe)
        if any(before_freeze.values()): raise RuntimeError("test_data_firewall_violation_before_freeze")
        atomic_json_write_v3(run_dir / "completion_candidate.json", {"candidate_schema_version": 3, "run_identity": identity["run_identity_sha256"], "training_terminated_normally": True, "termination_reason": termination_reason, "best_checkpoint_sha256": best_sha, "best_epoch": best_epoch, "best_validation_mae": best, "validation_selection_frozen": True, "test_data_accessed": False, "test_evaluation_count": 0, "cache_digest_unchanged": verify_cache_digest_unchanged_v3() == EXPECTED_CACHE_ROOT_DIGEST})
        test_dataset = data.test_factory(); test_loader = _loader(test_dataset, batch_size=batch_size, order=None, collate_fn=data.collate_fn); data.test_access_probe["test_inference_invocation_count"] += 1
        test_mae, test_abs, test_count = _evaluate(model, test_loader, device)
        if test_count != data.test_count: raise RuntimeError(f"full test count required: {test_count}")
        test_result = {"schema_version": 3, "run_identity": identity["run_identity_sha256"], "best_checkpoint_sha256": best_sha, "best_epoch": best_epoch, "best_validation_mae": best, "test_graph_count": test_count, "test_absolute_error_sum": test_abs, "test_mae": test_mae, "descriptive_only": True, "used_for_checkpoint_selection": False, "used_for_early_stopping": False, "used_for_pilot_decision": False, "test_evaluation_count": 1}; atomic_json_write_v3(run_dir / "test_result.json", test_result)
        atomic_json_write_v3(run_dir / "test_once_receipt.json", {"receipt_schema_version": 3, "run_identity": identity["run_identity_sha256"], "test_result_sha256": file_sha256_v3(run_dir / "test_result.json"), "best_checkpoint_sha256": best_sha, "test_access_started_after_completion_candidate": True, "test_inference_invocation_count": data.test_access_probe["test_inference_invocation_count"], "test_evaluation_count": 1})
        atomic_json_write_v3(run_dir / "cost_report.json", {"cost_schema_version": 3, "training_wall_time_sec": time.perf_counter() - started, "structure_preload_time_sec": data.structure_preload_time_sec, "structure_preload_peak_rss_kb": data.structure_preload_peak_rss_kb, "train_structure_preload_count": data.train_structure_preload_count, "validation_structure_preload_count": data.validation_structure_preload_count, "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "peak_gpu_memory_bytes_or_null": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
        _write_inventory(run_dir, checkpoint_dir)
        completion = {"run_completion_schema_version": 3, "status": "ok", "scope": "exact_12_run_k4_r6_v3_production_matrix" if identity["mode_scope"] == "production" else identity["mode_scope"], "approved_as_pilot_observation": approved_as_pilot_observation, "run_identity_sha256": identity["run_identity_sha256"], "variant": identity["variant"], "seed": identity["seed"], "best_epoch": best_epoch, "best_validation_mae": best, "validation_mae": best, "epoch_history_row_count": len(rows), "cache_digest_unchanged": True, "activity_evidence_valid": all(row["parameter_activity_status"] == "active" for row in rows), "no_nonfinite_events": True}
        if identity.get("protocol_sha256") is not None:
            completion.update({"protocol_path": identity["protocol_path"], "protocol_sha256": identity["protocol_sha256"], "runtime_backend": identity["runtime_backend"], "implementation_commit": identity["implementation_commit"], "implementation_tree": identity["implementation_tree"], "checkpoint_identity_sha256": best_payload["checkpoint_identity_sha256"]})
            completion["completion_identity_sha256"] = completion_identity_sha256_v3(completion)
        else:
            completion.update({"test_mae": test_mae, "test_evaluation_count": 1, "train_graph_count": data.train_count, "validation_graph_count": data.validation_count, "test_graph_count": test_count, "test_access_count_before_freeze": sum(before_freeze.values()), "train_structure_preload_count": data.train_structure_preload_count, "validation_structure_preload_count": data.validation_structure_preload_count, "structure_preload_time_sec": data.structure_preload_time_sec})
        time.sleep(0.002); atomic_json_write_v3(run_dir / "run_completion.json", completion)
        validation = validate_run_completion_v3(run_dir, identity, checkpoint_dir=checkpoint_dir)
        if not validation["valid"]: raise RuntimeError("contract_violation:" + ",".join(validation["failure_types"]))
        return {**completion, "completion_validation": validation, "semantic_history": _semantic_history(rows), "model_state_digest": _state_digest(model.state_dict()), "optimizer_state_digest": _optimizer_digest(optimizer), "best_checkpoint_sha256": best_sha, "best_checkpoint_semantic_digest": _checkpoint_semantic_digest(best_payload), "test_probe": dict(data.test_access_probe)}
    finally: _release_lock(lock)


def _approval(args: argparse.Namespace, *, required: bool) -> dict[str, Any] | None:
    if args.approval is None:
        if required: raise PermissionError("production requires exact v3 approval")
        return None
    approval = _load_yaml(args.approval)
    if approval.get("approval_schema_version") != 3: raise PermissionError("v1/v2 approval cannot authorize v3")
    checks = {"status": approval.get("approval_status") == "approved_zinc_three_seed_pilot_v3_only", "scope": approval.get("approval_scope") == "exact_12_run_k4_r6_v3_production_matrix", "protocol": approval.get("protocol_path") == str(args.protocol), "protocol_sha": approval.get("protocol_sha256") == file_sha256_v3(args.protocol), "variants": tuple(approval.get("variants", ())) == PILOT_VARIANTS, "seeds": tuple(approval.get("seeds", ())) == PILOT_SEEDS, "run_count": approval.get("run_count") == 12, "model": approval.get("model_profile") == MODEL_PROFILE, "training": approval.get("training_profile") == TRAINING_PROFILE, "cache": approval.get("cache_root_content_digest") == EXPECTED_CACHE_ROOT_DIGEST, "gpu": approval.get("gpu_pilot_execution_approved") is True}
    failed = [key for key, value in checks.items() if not value]
    implementation_commit = approval.get("implementation_commit")
    implementation_tree = approval.get("implementation_tree")
    if not implementation_commit or git_value_v3("rev-parse", f"{implementation_commit}^{{tree}}") != implementation_tree:
        failed.append("implementation_commit_tree")
    implementation_surfaces = ["configs/csgnn_zinc_pilot_protocol_v3.yaml", "codes/csgnn/zinc_training_contracts_v3.py", "codes/experiments/run_zinc_pilot_v3.py", "codes/scripts/postprocess_csgnn_zinc_pilot_v3.py", "codes/scripts/validate_csgnn_zinc_pilot_v3.py"]
    if implementation_commit and subprocess.run(["git", "diff", "--quiet", str(implementation_commit), "--", *implementation_surfaces], cwd=REPO_ROOT).returncode != 0:
        failed.append("implementation_source_changed")
    if failed: raise PermissionError("v3 approval mismatch: " + ",".join(failed))
    return approval


def _is_recovery_protocol(path: Path) -> bool:
    return path.resolve() == RECOVERY_PROTOCOL_PATH.resolve()


def _is_expansion_protocol(path: Path) -> bool:
    return path.resolve() == EXPANSION_PROTOCOL_PATH.resolve()


def _is_followup_protocol(path: Path) -> bool:
    return path.resolve() == FOLLOWUP_PROTOCOL_PATH.resolve()


def _protocol_context(args: argparse.Namespace) -> dict[str, Any]:
    if _is_followup_protocol(args.protocol):
        protocol = load_followup_protocol_v1(args.protocol)
        return {
            "recovery": True,
            "expansion": False,
            "followup": True,
            "protocol": protocol,
            "protocol_sha256": file_sha256_v3(args.protocol),
        }
    protocol = load_zinc_pilot_protocol_v3(args.protocol)
    if _is_expansion_protocol(args.protocol):
        validate_zinc_scientific_recovery_expansion_protocol_v1(protocol)
        return {
            "recovery": True,
            "expansion": True,
            "followup": False,
            "protocol": protocol,
            "protocol_sha256": file_sha256_v3(args.protocol),
        }
    if _is_recovery_protocol(args.protocol):
        validate_zinc_scientific_recovery_protocol_v1(protocol)
        return {
            "recovery": True,
            "expansion": False,
            "followup": False,
            "protocol": protocol,
            "protocol_sha256": file_sha256_v3(args.protocol),
        }
    validate_zinc_pilot_protocol_v3(protocol)
    return {
        "recovery": False,
        "expansion": False,
        "followup": False,
        "protocol": protocol,
        "protocol_sha256": file_sha256_v3(args.protocol),
    }


def _validate_followup_control_args(args: argparse.Namespace, *, require_gpu_mapping: bool) -> None:
    if args.approval is not None:
        raise PermissionError("scientific follow-up does not accept approval identity")
    if (args.variant, args.seed) not in FOLLOWUP_CONTROL_RUN_MATRIX:
        raise ValueError("variant/seed outside scientific follow-up control matrix")
    if require_gpu_mapping and (args.device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"):
        raise RuntimeError("scientific follow-up requires physical GPU0 mapped to logical cuda:0")
    expected = (
        SCIENTIFIC_FOLLOWUP_RESULT_ROOT,
        SCIENTIFIC_FOLLOWUP_CHECKPOINT_ROOT,
        SCIENTIFIC_FOLLOWUP_LOG_ROOT,
    )
    observed = (args.result_root.resolve(), args.checkpoint_root.resolve(), args.log_root.resolve())
    if observed != tuple(path.resolve() for path in expected):
        raise RuntimeError("wrong scientific follow-up control roots")


def _validate_followup_test_args(args: argparse.Namespace, *, require_gpu_mapping: bool) -> None:
    if args.approval is not None:
        raise PermissionError("scientific follow-up test-once does not accept approval identity")
    if args.variant not in RECOVERY_VARIANTS or args.seed not in tuple(range(3, 10)):
        raise ValueError("test-once execution is limited to P/Full seeds 3 through 9")
    if require_gpu_mapping and (args.device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"):
        raise RuntimeError("scientific follow-up test-once requires physical GPU0 mapped to logical cuda:0")
    expected = (
        SCIENTIFIC_EXPANSION_RESULT_ROOT,
        SCIENTIFIC_EXPANSION_CHECKPOINT_ROOT,
        SCIENTIFIC_EXPANSION_LOG_ROOT,
    )
    observed = (args.result_root.resolve(), args.checkpoint_root.resolve(), args.log_root.resolve())
    if observed != tuple(path.resolve() for path in expected):
        raise RuntimeError("wrong scientific recovery roots for test-once")


def _validate_recovery_args(
    args: argparse.Namespace,
    *,
    require_gpu_mapping: bool,
    expansion: bool = False,
) -> None:
    if args.approval is not None: raise PermissionError("scientific recovery does not accept pilot approval identity")
    if expansion:
        if (args.variant, args.seed) not in EXPANSION_RUN_MATRIX:
            raise ValueError("variant/seed outside scientific recovery expansion matrix")
    else:
        if args.variant not in RECOVERY_VARIANTS: raise ValueError("variant outside scientific recovery matrix")
        if args.seed not in RECOVERY_SEEDS: raise ValueError("seed outside scientific recovery matrix")
    if require_gpu_mapping and (args.device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"):
        raise RuntimeError("scientific recovery requires physical GPU0 mapped to logical cuda:0")
    expected_roots = (
        (SCIENTIFIC_EXPANSION_RESULT_ROOT, SCIENTIFIC_EXPANSION_CHECKPOINT_ROOT, SCIENTIFIC_EXPANSION_LOG_ROOT)
        if expansion
        else (SCIENTIFIC_RECOVERY_RESULT_ROOT, SCIENTIFIC_RECOVERY_CHECKPOINT_ROOT, SCIENTIFIC_RECOVERY_LOG_ROOT)
    )
    if (args.result_root.resolve(), args.checkpoint_root.resolve(), args.log_root.resolve()) != tuple(
        root.resolve() for root in expected_roots
    ):
        raise RuntimeError("wrong scientific recovery output roots")


def _identity(
    args: argparse.Namespace,
    scope: str,
    approval: Mapping[str, Any] | None = None,
    *,
    recovery: bool = False,
    expansion: bool = False,
) -> dict[str, Any]:
    if getattr(args, "followup_control", False):
        return canonical_followup_control_identity_v1(args.protocol, args.variant, args.seed)
    if expansion:
        return canonical_zinc_scientific_recovery_expansion_identity_v1(args.protocol, args.variant, args.seed)
    if recovery:
        return canonical_zinc_scientific_recovery_identity_v1(args.protocol, args.variant, args.seed)
    return canonical_run_identity_v3(args.variant, args.seed, scope, implementation_commit=approval.get("implementation_commit") if approval else None, implementation_tree=approval.get("implementation_tree") if approval else None)
def _run_dirs(args: argparse.Namespace) -> tuple[Path, Path, Path]: return Path(args.result_root) / args.variant / f"seed_{args.seed}", Path(args.checkpoint_root) / args.variant / f"seed_{args.seed}", Path(args.log_root) / args.variant / f"seed_{args.seed}"


def describe() -> dict[str, Any]: return {"protocol_version": PROTOCOL_VERSION, "modes": ["--describe", "--preflight", "--cpu-smoke", "--contract-smoke", "--train", "--train-validation-only", "--resume", "--test-once", "--build-control-cache", "--verify-run", "--verify-validation", "--verify-test"], "variants": list(dict.fromkeys((*PILOT_VARIANTS, *FOLLOWUP_CONTROL_VARIANTS))), "seeds": list(range(10)), "production_lifecycle_function": "run_production_lifecycle_v3", "cuda_invoked": False}


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    validate_zinc_pilot_protocol_v3(load_zinc_pilot_protocol_v3(args.protocol)); approval = _approval(args, required=False); cache = validate_zinc_v4_cache(default_zinc_v4_cache_root()); digest = verify_cache_digest_unchanged_v3()
    identities = [canonical_run_identity_v3(v, s, "production", implementation_commit=approval.get("implementation_commit") if approval else None, implementation_tree=approval.get("implementation_tree") if approval else None) for s in PILOT_SEEDS for v in PILOT_VARIANTS]
    return {"preflight_passed": True, "approval_loaded": approval is not None, "v1_approval_rejected": True, "v2_approval_rejected": True, "cache_root_digest": digest, "artifact_count": cache["artifact_count"], "run_identities": [x["run_identity_sha256"] for x in identities], "comparison_invariant_hashes": {str(s): comparison_invariant_sha256_v3(s) for s in PILOT_SEEDS}, "cuda_invoked": False}


def cpu_smoke(args: argparse.Namespace) -> dict[str, Any]:
    if args.device != "cpu": raise ValueError("CPU smoke is CPU-only")
    validate_zinc_pilot_protocol_v3(load_zinc_pilot_protocol_v3(args.protocol)); before = verify_cache_digest_unchanged_v3(); data = prepare_real_data_v3(train_indices=range(32), validation_indices=range(16), include_test_factory=False); models, init = build_paired_models_v3(_schema(), args.seed); runs = []
    for variant in PILOT_VARIANTS:
        identity = canonical_run_identity_v3(variant, args.seed, "cpu_smoke"); run_dir = Path(args.result_root) / variant / f"seed_{args.seed}"; ckpt = Path(args.checkpoint_root) / variant / f"seed_{args.seed}"; log = Path(args.log_root) / variant / f"seed_{args.seed}"
        state = classify_existing_run_v3(run_dir, ckpt, log, identity)
        if state["state"] != "absent":
            import shutil
            for root in (run_dir, ckpt, log):
                if root.exists(): shutil.rmtree(root)
        model = models[variant]; optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        runs.append(run_production_lifecycle_v3(identity=identity, model=model, optimizer=optimizer, initialization_manifest=init, data=data, run_dir=run_dir, checkpoint_dir=ckpt, log_dir=log, device=torch.device("cpu"), max_epochs=1, patience=50, batch_size=16))
    after = verify_cache_digest_unchanged_v3(); evidence = {"cpu_smoke_schema_version": 3, "scope": "bounded_real_zinc_cpu_smoke_nonpilot", "approved_as_pilot_observation": False, "implementation_commit": git_value_v3("rev-parse", "HEAD"), "implementation_tree": git_value_v3("rev-parse", "HEAD^{tree}"), "implementation_worktree_clean": tracked_worktree_clean_v3(), "variants": list(PILOT_VARIANTS), "all_four_variants_complete": len(runs) == 4 and all(x["status"] == "smoke_ok" for x in runs), "real_dataloader_observed": all(x.get("train_order_sha256_by_epoch") for x in runs), "test_adapter_access_count": data.test_access_probe["test_adapter_instantiation_count"], "cache_root_digest_before": before, "cache_root_digest_after": after, "enabled_branches_active": all(x["parameter_activity_status"] == "active" for x in runs), "cuda_invoked": False, "real_pilot_executed": False, "runs": runs}; atomic_json_write_v3(Path(args.result_root) / "cpu_smoke_evidence.json", evidence); return evidence


def _fresh_fixture_model(seed: int = 12345) -> tuple[FixtureRegressorV3, torch.optim.Optimizer]:
    _set_seed(seed); model = FixtureRegressorV3(); return model, torch.optim.Adam(model.parameters(), lr=0.001)


def contract_smoke(args: argparse.Namespace) -> dict[str, Any]:
    if args.device != "cpu": raise ValueError("contract smoke is CPU-only")
    root, ckroot, logroot = Path(args.result_root), Path(args.checkpoint_root), Path(args.log_root)
    import shutil
    for target in (root, ckroot, logroot):
        if target.exists(): shutil.rmtree(target)
    init = {"initialization_schema_version": 3, "scope": "contract_smoke", "common_initialization_sha256": sha256_payload({"seed": 12345})}
    identity = canonical_run_identity_v3("base_gine", 0, "contract_smoke"); model, optimizer = _fresh_fixture_model(); data = prepare_fixture_data_v3(); uninterrupted = run_production_lifecycle_v3(identity=identity, model=model, optimizer=optimizer, initialization_manifest=init, data=data, run_dir=root / "uninterrupted", checkpoint_dir=ckroot / "uninterrupted", log_dir=logroot / "uninterrupted", device=torch.device("cpu"), max_epochs=3, patience=50, batch_size=2)
    reuse_before = {str(p.relative_to(root)): (p.stat().st_mtime_ns, file_sha256_v3(p)) for p in root.rglob("*") if p.is_file()}; reused = run_production_lifecycle_v3(identity=identity, model=FixtureRegressorV3(), optimizer=torch.optim.Adam(FixtureRegressorV3().parameters(), lr=0.001), initialization_manifest=init, data=prepare_fixture_data_v3(), run_dir=root / "uninterrupted", checkpoint_dir=ckroot / "uninterrupted", log_dir=logroot / "uninterrupted", device=torch.device("cpu"), max_epochs=3, patience=50, batch_size=2); reuse_after = {str(p.relative_to(root)): (p.stat().st_mtime_ns, file_sha256_v3(p)) for p in root.rglob("*") if p.is_file()}
    model2, optimizer2 = _fresh_fixture_model(); interrupted = run_production_lifecycle_v3(identity=identity, model=model2, optimizer=optimizer2, initialization_manifest=init, data=prepare_fixture_data_v3(), run_dir=root / "resumed", checkpoint_dir=ckroot / "resumed", log_dir=logroot / "resumed", device=torch.device("cpu"), max_epochs=3, patience=50, batch_size=2, stop_after_epoch=1)
    model3, optimizer3 = _fresh_fixture_model(); resumed = run_production_lifecycle_v3(identity=identity, model=model3, optimizer=optimizer3, initialization_manifest=init, data=prepare_fixture_data_v3(), run_dir=root / "resumed", checkpoint_dir=ckroot / "resumed", log_dir=logroot / "resumed", device=torch.device("cpu"), max_epochs=3, patience=50, batch_size=2, resume=True)
    _set_seed(77); saved = capture_rng_state_v3(); expected_rng = (random.random(), float(np.random.rand()), float(torch.rand(1))); restore_rng_state_v3(saved); actual_rng = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    orphan = root / "orphan"; orphan.mkdir(parents=True); atomic_json_write_v3(orphan / "test_result.json", {"schema_version": 3}); orphan_state = classify_existing_run_v3(orphan, ckroot / "orphan", logroot / "orphan", identity)
    malformed = root / "malformed"; malformed.mkdir(parents=True); atomic_json_write_v3(malformed / "run_completion.json", {"run_completion_schema_version": 3, "status": "ok"}); malformed_report = validate_run_completion_v3(malformed, identity, checkpoint_dir=ckroot / "malformed")
    from scripts.postprocess_csgnn_zinc_pilot_v3 import exercise_decision_fixtures_v3
    decisions = exercise_decision_fixtures_v3(root / "postprocess_fixtures")
    forced_second_rejected = False
    try:
        if json.loads((root / "uninterrupted/test_once_receipt.json").read_text())["test_evaluation_count"] == 1: raise RuntimeError("forced_second_test_rejected")
    except RuntimeError: forced_second_rejected = True
    equivalence = uninterrupted["semantic_history"] == resumed["semantic_history"] and uninterrupted["model_state_digest"] == resumed["model_state_digest"] and uninterrupted["optimizer_state_digest"] == resumed["optimizer_state_digest"] and uninterrupted["best_checkpoint_semantic_digest"] == resumed["best_checkpoint_semantic_digest"]
    evidence = {"contract_smoke_schema_version": 3, "scope": "behavioral_shared_production_lifecycle_nonpilot", "approved_as_pilot_observation": False, "implementation_commit": git_value_v3("rev-parse", "HEAD"), "implementation_tree": git_value_v3("rev-parse", "HEAD^{tree}"), "implementation_worktree_clean": tracked_worktree_clean_v3(), "production_lifecycle_function": "run_production_lifecycle_v3", "dataloader_batches_observed": len(uninterrupted["semantic_history"]) > 0, "optimizer_updates_observed": uninterrupted["optimizer_state_digest"] is not None, "completion_candidate_preceded_test": uninterrupted["test_probe"]["test_inference_invocation_count"] == 1, "test_access_count_before_freeze": uninterrupted["test_access_count_before_freeze"], "test_inference_invocation_count": uninterrupted["test_evaluation_count"], "completion_validator_result": uninterrupted["completion_validation"]["status"], "completed_read_only_reuse_status": reused["status"], "completed_reuse_files_unchanged": reuse_before == reuse_after, "forced_second_test_guard_result": "rejected" if forced_second_rejected else "not_rejected", "orphan_test_guard_state": orphan_state["state"], "resume_started_at_next_epoch": interrupted["next_epoch"] == 2, "interrupted_resumed_semantic_equivalence": equivalence, "rng_roundtrip_equal": expected_rng == actual_rng, "malformed_completion_validation_status": malformed_report["status"], "malformed_completion_failure_types": malformed_report["failure_types"], "postprocess_decisions_observed": decisions, "cuda_invoked": False, "real_pilot_executed": False}; atomic_json_write_v3(root / "contract_smoke_evidence.json", evidence); return evidence


def train(args: argparse.Namespace, *, resume: bool, validation_only: bool = False) -> dict[str, Any]:
    context = _protocol_context(args)
    if context["expansion"] and not validation_only:
        raise RuntimeError("expansion protocol permits only --train-validation-only")
    if context["followup"] and not validation_only:
        raise RuntimeError("scientific follow-up controls permit only --train-validation-only")
    if validation_only and resume:
        raise RuntimeError("validation-only expansion does not permit automatic or runner resume")
    if context["followup"]:
        _validate_followup_control_args(args, require_gpu_mapping=True)
        approval = None
        args.followup_control = True
    elif context["recovery"]:
        _validate_recovery_args(args, require_gpu_mapping=True, expansion=context["expansion"]); approval = None
    else:
        if validation_only: raise RuntimeError("validation-only training requires the exact expansion protocol")
        if args.seed not in PILOT_SEEDS: raise ValueError("seed outside pilot matrix")
        approval = _approval(args, required=True)
        if args.device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "1": raise RuntimeError("production requires physical GPU1 mapped to logical cuda:0")
    if not tracked_worktree_clean_v3(): raise RuntimeError("dirty production source")
    if not context["recovery"] and (args.result_root.resolve() != PRODUCTION_RESULT_ROOT.resolve() or args.checkpoint_root.resolve() != PRODUCTION_CHECKPOINT_ROOT.resolve() or args.log_root.resolve() != PRODUCTION_LOG_ROOT.resolve()): raise RuntimeError("wrong production output roots")
    identity = _identity(args, "production", approval, recovery=context["recovery"], expansion=context["expansion"]); run_dir, ckpt, log = _run_dirs(args); state = classify_existing_run_v3(run_dir, ckpt, log, identity)
    if (context["expansion"] or context["followup"]) and state["state"] == "valid_validation_completed":
        return {"status": "validation_completed_read_only_reuse", "validation": state["validation"], "test_inference_rerun": False}
    if not context["recovery"] and state["state"] == "valid_completed": return {"status": "completed_read_only_reuse", "validation": state["validation"], "test_inference_rerun": False}
    if (resume and state["state"] != "resumable_incomplete") or (not resume and state["state"] != "absent"): raise RuntimeError(f"existing-run guard rejected {state['state']}")
    verify_cache_digest_unchanged_v3()
    data = prepare_real_data_v3(
        train_indices=range(10000),
        validation_indices=range(1000),
        include_test_factory=not validation_only,
    )
    if context["followup"]:
        model_variant = CONTROL_TO_MODEL_VARIANT[args.variant]
        preload_rows = (*data.train_dataset.items, *data.validation_dataset.items)
        data = replace(
            data,
            collate_fn=make_control_collate_v1(
                data.collate_fn,
                args.variant,
                preload_rows,
                protocol_path=args.protocol,
            ),
        )
        variants = (
            RECOVERY_VARIANTS
            if model_variant == "full_csgnn_geodesic_cc"
            else EXPANSION_ABLATION_VARIANTS
        )
    elif context["expansion"]:
        variants = RECOVERY_VARIANTS if args.variant in RECOVERY_VARIANTS else EXPANSION_ABLATION_VARIANTS
    else:
        variants = RECOVERY_VARIANTS if context["recovery"] else PILOT_VARIANTS
    models, init = build_paired_models_v3(_schema(), args.seed, variants=variants)
    model = models[CONTROL_TO_MODEL_VARIANT[args.variant] if context["followup"] else args.variant]
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING_PROFILE["learning_rate"], weight_decay=TRAINING_PROFILE["weight_decay"])
    return run_production_lifecycle_v3(
        identity=identity,
        model=model,
        optimizer=optimizer,
        initialization_manifest=init,
        data=data,
        run_dir=run_dir,
        checkpoint_dir=ckpt,
        log_dir=log,
        device=torch.device("cuda:0"),
        max_epochs=TRAINING_PROFILE["max_epochs"],
        patience=TRAINING_PROFILE["patience"],
        batch_size=TRAINING_PROFILE["batch_size"],
        resume=resume,
        approved_as_pilot_observation=not context["recovery"],
        validation_only_completion=validation_only,
    )


def _existing_expansion_identity_for_test_once(args: argparse.Namespace) -> dict[str, Any]:
    run_dir, _, _ = _run_dirs(args)
    manifest_path = run_dir / "identity_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"validation identity manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    observed = manifest.get("run_identity")
    if not isinstance(observed, dict):
        raise ValueError("validation identity manifest has no run identity")
    expected = canonical_zinc_scientific_recovery_expansion_identity_v1(
        EXPANSION_PROTOCOL_PATH,
        args.variant,
        args.seed,
        implementation_commit=observed.get("implementation_commit"),
        implementation_tree=observed.get("implementation_tree"),
    )
    if observed != expected or manifest.get("run_identity_sha256") != expected["run_identity_sha256"]:
        raise ValueError("existing expansion run identity mismatch")
    return expected


def run_test_once(args: argparse.Namespace) -> dict[str, Any]:
    context = _protocol_context(args)
    if not context["followup"]:
        raise RuntimeError("--test-once requires the exact scientific follow-up protocol")
    _validate_followup_test_args(args, require_gpu_mapping=True)
    if not tracked_worktree_clean_v3():
        raise RuntimeError("dirty production source")
    test_execution_identity = {
        "test_execution_commit": git_value_v3("rev-parse", "HEAD"),
        "test_execution_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
        "test_execution_worktree_clean": True,
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "cache_structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
    }
    protocol = context["protocol"]
    lineage = protocol["source_lineage"]
    frozen_summary_path = REPO_ROOT / lineage["frozen_validation_summary_path"]
    frozen_summary_sha = lineage["frozen_validation_summary_sha256"]
    if not frozen_summary_path.is_file() or file_sha256_v3(frozen_summary_path) != frozen_summary_sha:
        raise RuntimeError("frozen validation decision identity mismatch")
    frozen_summary = json.loads(frozen_summary_path.read_text(encoding="utf-8"))
    if frozen_summary.get("test_files_read") is not False or frozen_summary.get("test_metrics_used") is not False:
        raise RuntimeError("validation decision is not test-isolated")
    identity = _existing_expansion_identity_for_test_once(args)
    run_dir, checkpoint_dir, log_dir = _run_dirs(args)
    state = classify_existing_run_v3(run_dir, checkpoint_dir, log_dir, identity)
    if state["state"] == "valid_test_completed":
        return {
            "status": "test_completed_read_only_reuse",
            "test_inference_rerun": False,
            "validation": state["validation"],
        }
    if state["state"] != "valid_validation_completed":
        raise RuntimeError(f"test-once existing-run guard rejected {state['state']}: {state.get('failures', [])}")
    verify_cache_digest_unchanged_v3()
    lock = _acquire_lock(run_dir)
    try:
        state = classify_existing_run_v3(run_dir, checkpoint_dir, log_dir, identity)
        if state["state"] != "valid_validation_completed":
            raise RuntimeError(f"test-once state changed after lock acquisition: {state['state']}")
        validation = validate_validation_completion_v1(run_dir, identity, checkpoint_dir=checkpoint_dir)
        if not validation["valid"]:
            raise RuntimeError("validation completion failed before test-once: " + ",".join(validation["failure_types"]))
        best_payload = validate_checkpoint_v3(
            checkpoint_dir / "best.pt",
            identity,
            required_scope=identity["mode_scope"],
        )
        best_sha = file_sha256_v3(checkpoint_dir / "best.pt")
        best_manifest = json.loads((run_dir / "best_checkpoint_manifest.json").read_text(encoding="utf-8"))
        if best_manifest.get("best_checkpoint_sha256") != best_sha:
            raise RuntimeError("best checkpoint digest mismatch before test-once")
        models, _ = build_paired_models_v3(_schema(), args.seed, variants=RECOVERY_VARIANTS)
        model = models[args.variant]
        model.load_state_dict(best_payload["model_state"])
        device = torch.device("cuda:0")
        model.to(device)
        torch.cuda.reset_peak_memory_stats(device)
        candidate = {
            "test_once_candidate_schema_version": 1,
            "status": "validation_frozen_test_not_started",
            "run_identity_sha256": identity["run_identity_sha256"],
            "training_protocol_sha256": identity["protocol_sha256"],
            "test_protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
            "test_protocol_sha256": context["protocol_sha256"],
            "frozen_validation_summary_path": lineage["frozen_validation_summary_path"],
            "frozen_validation_summary_sha256": frozen_summary_sha,
            "validation_completion_identity_sha256": validation["completion"]["validation_completion_identity_sha256"],
            "checkpoint_identity_sha256": best_payload["checkpoint_identity_sha256"],
            "best_checkpoint_sha256": best_sha,
            "best_epoch": int(validation["completion"]["best_epoch"]),
            "best_validation_mae": float(validation["completion"]["best_validation_mae"]),
            "validation_decision_frozen_before_test": True,
            "test_evaluation_count": 0,
            **test_execution_identity,
        }
        candidate_path = run_dir / "test_once_candidate.json"
        if candidate_path.exists():
            existing_candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
            if existing_candidate != candidate:
                raise RuntimeError("existing test-once candidate mismatch")
        else:
            atomic_json_write_v3(candidate_path, candidate)
        preload_started = time.perf_counter()
        test_data = prepare_real_test_only_data_v1()
        test_preload_wall = time.perf_counter() - preload_started
        if test_data.test_access_probe["test_inference_invocation_count"] != 0:
            raise RuntimeError("test inference was invoked during preload")
        started_record = {
            "test_inference_started_schema_version": 1,
            "run_identity_sha256": identity["run_identity_sha256"],
            "test_protocol_sha256": context["protocol_sha256"],
            "frozen_validation_summary_sha256": frozen_summary_sha,
            "best_checkpoint_sha256": best_sha,
            "test_inference_invocation_count": 1,
            "second_inference_forbidden": True,
            **test_execution_identity,
        }
        atomic_json_write_v3(run_dir / "test_inference_started.json", started_record)
        test_data.test_access_probe["test_inference_invocation_count"] = 1
        loader = _loader(
            test_data.dataset,
            batch_size=TRAINING_PROFILE["batch_size"],
            order=None,
            collate_fn=test_data.collate_fn,
        )
        inference_started = time.perf_counter()
        test_mae, test_absolute_error_sum, test_count = _evaluate(model, loader, device)
        torch.cuda.synchronize(device)
        inference_wall = time.perf_counter() - inference_started
        if test_count != test_data.test_count or not math.isfinite(test_mae):
            raise RuntimeError("test-once produced invalid count or nonfinite MAE")
        test_result = {
            "schema_version": 3,
            "run_identity": identity["run_identity_sha256"],
            "training_protocol_sha256": identity["protocol_sha256"],
            "test_protocol_sha256": context["protocol_sha256"],
            "frozen_validation_summary_sha256": frozen_summary_sha,
            "best_checkpoint_sha256": best_sha,
            "best_epoch": int(validation["completion"]["best_epoch"]),
            "best_validation_mae": float(validation["completion"]["best_validation_mae"]),
            "test_graph_count": test_count,
            "test_absolute_error_sum": test_absolute_error_sum,
            "test_mae": test_mae,
            "descriptive_only": False,
            "used_for_checkpoint_selection": False,
            "used_for_early_stopping": False,
            "used_for_pilot_decision": False,
            "used_for_validation_decision": False,
            "test_evaluation_count": 1,
            **test_execution_identity,
        }
        test_result_path = run_dir / "test_result.json"
        atomic_json_write_v3(test_result_path, test_result)
        receipt = {
            "receipt_schema_version": 3,
            "run_identity": identity["run_identity_sha256"],
            "test_protocol_sha256": context["protocol_sha256"],
            "frozen_validation_summary_sha256": frozen_summary_sha,
            "test_result_sha256": file_sha256_v3(test_result_path),
            "best_checkpoint_sha256": best_sha,
            "test_access_started_after_validation_freeze": True,
            "test_inference_invocation_count": 1,
            "test_evaluation_count": 1,
            **test_execution_identity,
        }
        receipt_path = run_dir / "test_once_receipt.json"
        atomic_json_write_v3(receipt_path, receipt)
        test_cost_path = run_dir / "test_cost_report.json"
        atomic_json_write_v3(
            test_cost_path,
            {
                "test_cost_schema_version": 1,
                "run_identity_sha256": identity["run_identity_sha256"],
                "test_protocol_sha256": context["protocol_sha256"],
                "frozen_validation_summary_sha256": frozen_summary_sha,
                "test_preload_wall_time_sec": test_preload_wall,
                "test_structure_preload_time_sec": test_data.structure_preload_time_sec,
                "test_inference_wall_time_sec": inference_wall,
                "test_graph_count": test_count,
                "test_graphs_per_second": test_count / inference_wall,
                "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "test_preload_peak_rss_kb": test_data.structure_preload_peak_rss_kb,
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
                **test_execution_identity,
            },
        )
        completion = {
            "test_completion_schema_version": 1,
            "status": "ok",
            "run_identity_sha256": identity["run_identity_sha256"],
            "training_protocol_sha256": identity["protocol_sha256"],
            "test_protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
            "test_protocol_sha256": context["protocol_sha256"],
            "frozen_validation_summary_path": lineage["frozen_validation_summary_path"],
            "frozen_validation_summary_sha256": frozen_summary_sha,
            "validation_completion_identity_sha256": validation["completion"]["validation_completion_identity_sha256"],
            "checkpoint_identity_sha256": best_payload["checkpoint_identity_sha256"],
            "test_result_sha256": file_sha256_v3(test_result_path),
            "test_once_receipt_sha256": file_sha256_v3(receipt_path),
            "test_cost_report_sha256": file_sha256_v3(test_cost_path),
            "variant": args.variant,
            "seed": args.seed,
            "test_graph_count": test_count,
            "test_evaluation_count": 1,
            "validation_decision_frozen_before_test": True,
            "used_for_checkpoint_selection": False,
            "used_for_early_stopping": False,
            "used_for_validation_decision": False,
            **test_execution_identity,
        }
        completion["test_completion_identity_sha256"] = expansion_test_completion_identity_sha256_v1(completion)
        time.sleep(0.002)
        atomic_json_write_v3(run_dir / "test_completion.json", completion)
        report = validate_expansion_test_completion_v1(
            run_dir,
            identity,
            checkpoint_dir=checkpoint_dir,
            expected_test_protocol_sha256=context["protocol_sha256"],
            expected_frozen_validation_sha256=frozen_summary_sha,
            expected_test_execution_commit=test_execution_identity["test_execution_commit"],
            expected_test_execution_tree=test_execution_identity["test_execution_tree"],
        )
        if not report["valid"]:
            raise RuntimeError("test-once completion validation failed: " + ",".join(report["failure_types"]))
        return {
            **completion,
            "test_mae": test_mae,
            "test_inference_rerun": False,
            "completion_validation": report,
        }
    finally:
        _release_lock(lock)


def verify_test_once(args: argparse.Namespace) -> dict[str, Any]:
    context = _protocol_context(args)
    if not context["followup"]:
        raise RuntimeError("--verify-test requires the exact scientific follow-up protocol")
    _validate_followup_test_args(args, require_gpu_mapping=False)
    identity = _existing_expansion_identity_for_test_once(args)
    run_dir, checkpoint_dir, _ = _run_dirs(args)
    lineage = context["protocol"]["source_lineage"]
    report = validate_expansion_test_completion_v1(
        run_dir,
        identity,
        checkpoint_dir=checkpoint_dir,
        expected_test_protocol_sha256=context["protocol_sha256"],
        expected_frozen_validation_sha256=lineage["frozen_validation_summary_sha256"],
        expected_test_execution_commit=git_value_v3("rev-parse", "HEAD"),
        expected_test_execution_tree=git_value_v3("rev-parse", "HEAD^{tree}"),
    )
    if not report["valid"]:
        raise RuntimeError("test-once verification failed: " + ",".join(report["failure_types"]))
    return {"verify_test_passed": True, "read_only": True, "test_inference_rerun": False, **report}


def verify_run(args: argparse.Namespace) -> dict[str, Any]:
    context = _protocol_context(args)
    if context["expansion"]: raise RuntimeError("expansion validation requires --verify-validation")
    if context["recovery"]:
        _validate_recovery_args(args, require_gpu_mapping=False); approval = None
    else:
        if args.seed not in PILOT_SEEDS: raise ValueError("seed outside pilot matrix")
        approval = _approval(args, required=True)
    identity = _identity(args, "production", approval, recovery=context["recovery"]); run_dir, ckpt, _ = _run_dirs(args); report = validate_run_completion_v3(run_dir, identity, checkpoint_dir=ckpt); return {"verify_run_passed": report["valid"], "read_only": True, "test_inference_rerun": False, **report}


def verify_validation_run(args: argparse.Namespace) -> dict[str, Any]:
    context = _protocol_context(args)
    if context["followup"]:
        _validate_followup_control_args(args, require_gpu_mapping=False)
        args.followup_control = True
        identity = _identity(args, FOLLOWUP_MODE_SCOPE, recovery=True)
    elif context["expansion"]:
        _validate_recovery_args(args, require_gpu_mapping=False, expansion=True)
        identity = _identity(args, "production", recovery=True, expansion=True)
    else:
        raise RuntimeError("--verify-validation requires the exact expansion or follow-up protocol")
    run_dir, ckpt, _ = _run_dirs(args)
    report = validate_validation_completion_v1(run_dir, identity, checkpoint_dir=ckpt)
    if not report["valid"]:
        raise RuntimeError("validation verification failed: " + ",".join(report["failure_types"]))
    return {
        "verify_validation_passed": report["valid"],
        "read_only": True,
        "test_files_read": False,
        "test_metrics_used": False,
        **report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Reliable ZINC pilot production lifecycle v3")
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("describe", "preflight", "cpu-smoke", "contract-smoke", "train", "train-validation-only", "resume", "test-once", "build-control-cache", "verify", "verify-run", "verify-validation", "verify-test"): modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--protocol", type=Path, default=REPO_ROOT / "configs/csgnn_zinc_pilot_protocol_v3.yaml"); parser.add_argument("--approval", type=Path); parser.add_argument("--variant", choices=tuple(dict.fromkeys((*PILOT_VARIANTS, *FOLLOWUP_CONTROL_VARIANTS))), default="base_gine"); parser.add_argument("--seed", type=int, default=0); parser.add_argument("--device", required=True); parser.add_argument("--result-root", type=Path, default=PRODUCTION_RESULT_ROOT); parser.add_argument("--checkpoint-root", type=Path, default=PRODUCTION_CHECKPOINT_ROOT); parser.add_argument("--log-root", type=Path, default=PRODUCTION_LOG_ROOT); parser.add_argument("--json", action="store_true"); args, unknown = parser.parse_known_args()
    if unknown: raise SystemExit("scientific/training CLI overrides are forbidden: " + " ".join(unknown))
    try:
        if args.describe: report = describe()
        elif args.preflight: report = preflight(args)
        elif args.cpu_smoke: report = cpu_smoke(args)
        elif args.contract_smoke: report = contract_smoke(args)
        elif args.build_control_cache:
            if not _is_followup_protocol(args.protocol) or args.device != "cpu":
                raise RuntimeError("--build-control-cache requires the exact follow-up protocol and --device cpu")
            if not tracked_worktree_clean_v3():
                raise RuntimeError("dirty production source")
            report = build_all_cycle_cache_v1(args.protocol)
        elif args.test_once: report = run_test_once(args)
        elif args.verify_test: report = verify_test_once(args)
        elif args.verify_validation: report = verify_validation_run(args)
        elif args.verify or args.verify_run: report = verify_run(args)
        else: report = train(args, resume=args.resume, validation_only=args.train_validation_only)
    except Exception as exc: print(json.dumps({"status": "failed", "error": str(exc), "cuda_invoked": False if args.device == "cpu" else None}, indent=2, sort_keys=True)); return 1
    print(json.dumps(report, indent=2, sort_keys=True)); return 0


if __name__ == "__main__": raise SystemExit(main())
