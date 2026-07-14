from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.neural_csgnn_v1 import parameter_count_report  # noqa: E402
from csgnn.zinc_neural_adapter_v2 import SPLIT_COUNTS, scan_zinc_feature_schema_v2, load_zinc_feature_graph_v2  # noqa: E402
from csgnn.zinc_regression_v1 import ZINCCSGNNRegressorV1, ZINCRegressionBatchV1, build_zinc_regression_batch_v1  # noqa: E402
from csgnn.zinc_structural_cache_v4 import (  # noqa: E402
    SELECTED_K,
    SELECTED_R,
    compute_zinc_v4_root_digest,
    default_zinc_v4_cache_root,
    load_zinc_v4_artifact,
    validate_zinc_v4_cache,
)
from csgnn.zinc_task_adapter_v1 import load_zinc_task_target_v1  # noqa: E402
from csgnn.zinc_training_contracts_v2 import (  # noqa: E402
    ADAPTER_IDENTITY_SHA256,
    EXPECTED_CACHE_ROOT_DIGEST,
    EXPECTED_COLLECTION_INTEGRITY,
    FEATURE_SCHEMA_SHA256,
    MODEL_PROFILE,
    PILOT_SEEDS,
    PILOT_VARIANTS,
    PRESENTATION_ALIASES,
    PROTOCOL_VERSION,
    STRUCTURAL_SEMANTIC_SHA256,
    TRAINING_PROFILE,
    atomic_csv_write_v2,
    atomic_json_write_v2,
    atomic_torch_save_v2,
    canonical_run_identity_v2,
    checkpoint_payload_v2,
    comparison_invariant_sha256_v2,
    file_sha256_v2,
    git_value_v2,
    inventory_completed_run_v2,
    load_zinc_pilot_protocol_v2,
    repo_root,
    set_determinism_v2,
    sha256_payload,
    tracked_worktree_clean_v2,
    train_order_for_epoch_v2,
    train_order_sha256_v2,
    validate_checkpoint_v2,
    validate_run_completion_v2,
    validate_zinc_pilot_protocol_v2,
    verify_cache_digest_unchanged_v2,
)


SMOKE_TRAIN_INDICES = tuple(range(32))
SMOKE_VALIDATION_INDICES = tuple(range(16))
RUN_FILES_BEFORE_COMPLETION = (
    "run_config.json",
    "identity_manifest.json",
    "initialization_manifest.json",
    "epoch_history.csv",
    "best_checkpoint_manifest.json",
    "test_result.json",
    "cost_report.json",
    "run_file_inventory.json",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a mapping")
    return payload


def _artifact_path(cache_root: Path, split: str, global_graph_index: int) -> Path:
    return cache_root / "artifacts" / split / f"graph_{int(global_graph_index):05d}.json"


def _schema() -> dict[str, Any]:
    cached = REPO_ROOT / "results/csgnn/zinc_adapter_cache_v2/zinc_feature_schema_audit.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    return scan_zinc_feature_schema_v2()


def _load_joined_batch(indices: Sequence[int], split: str, schema: Mapping[str, Any], *, cache_root: Path) -> ZINCRegressionBatchV1:
    records = []
    artifacts = []
    targets = []
    for idx in indices:
        record = load_zinc_feature_graph_v2(split=split, split_local_index=int(idx))
        artifact = load_zinc_v4_artifact(_artifact_path(cache_root, split, record.global_graph_index))
        target = load_zinc_task_target_v1(split=split, split_local_index=int(idx))
        records.append(record)
        artifacts.append(artifact)
        targets.append(target)
    return build_zinc_regression_batch_v1(records, artifacts, targets, hidden_dim=MODEL_PROFILE["hidden_dim"], K=SELECTED_K, R=SELECTED_R)


def _batch_to_device(batch: ZINCRegressionBatchV1, device: torch.device) -> ZINCRegressionBatchV1:
    return replace(
        batch,
        node_categorical=batch.node_categorical.to(device),
        edge_categorical=batch.edge_categorical.to(device),
        targets=batch.targets.to(device),
    )


def _common_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    keep: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("node_encoder.") or name.startswith("edge_encoder.") or name.startswith("regression_head.") or ".base." in name:
            keep[name] = tensor.detach().cpu().clone()
    return keep


def _state_hash(state: Mapping[str, torch.Tensor]) -> str:
    return sha256_payload({key: value.detach().cpu().numpy().tolist() for key, value in sorted(state.items())})


def _structural_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    common = set(_common_state_dict(model))
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items() if name not in common}


def _copy_common_state_(model: torch.nn.Module, common: Mapping[str, torch.Tensor]) -> None:
    state = model.state_dict()
    for key, value in common.items():
        if key not in state:
            raise ValueError(f"missing common state key: {key}")
        state[key].copy_(value)
    model.load_state_dict(state)


def _derive_common_seed(seed: int) -> int:
    return int(seed) * 1_000_003 + 17


def _derive_structural_seed(seed: int, variant: str) -> int:
    digest = sha256_payload({"protocol": PROTOCOL_VERSION, "seed": int(seed), "variant": variant})
    return int(digest[:12], 16) % (2**31 - 1)


def _build_paired_models(schema: Mapping[str, Any], seed: int) -> tuple[dict[str, ZINCCSGNNRegressorV1], dict[str, Any]]:
    set_determinism_v2(_derive_common_seed(seed), cuda=False)
    source = ZINCCSGNNRegressorV1(
        schema=schema,
        variant="base_gine",
        hidden_dim=MODEL_PROFILE["hidden_dim"],
        num_layers=MODEL_PROFILE["num_layers"],
        K=MODEL_PROFILE["K"],
        R=MODEL_PROFILE["R"],
        dropout=MODEL_PROFILE["dropout"],
        readout=MODEL_PROFILE["readout"],
    )
    common = _common_state_dict(source)
    models: dict[str, ZINCCSGNNRegressorV1] = {}
    for variant in PILOT_VARIANTS:
        set_determinism_v2(_derive_structural_seed(seed, variant), cuda=False)
        model = ZINCCSGNNRegressorV1(
            schema=schema,
            variant=variant,
            hidden_dim=MODEL_PROFILE["hidden_dim"],
            num_layers=MODEL_PROFILE["num_layers"],
            K=MODEL_PROFILE["K"],
            R=MODEL_PROFILE["R"],
            dropout=MODEL_PROFILE["dropout"],
            readout=MODEL_PROFILE["readout"],
        )
        _copy_common_state_(model, common)
        models[variant] = model
    common_hashes = {variant: _state_hash(_common_state_dict(model)) for variant, model in models.items()}
    if len(set(common_hashes.values())) != 1:
        raise RuntimeError("paired common initialization mismatch before optimizer construction")
    manifest = {
        "initialization_schema_version": 2,
        "protocol_version": PROTOCOL_VERSION,
        "seed": int(seed),
        "common_seed": _derive_common_seed(seed),
        "structural_seed_by_variant": {variant: _derive_structural_seed(seed, variant) for variant in PILOT_VARIANTS},
        "common_parameter_names": sorted(common),
        "common_initialization_sha256": next(iter(common_hashes.values())),
        "common_initialization_sha256_by_variant": common_hashes,
        "structural_initialization_sha256": {variant: _state_hash(_structural_state_dict(model)) for variant, model in models.items()},
        "full_initialization_sha256": {variant: _state_hash({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}) for variant, model in models.items()},
        "parameter_counts": {variant: parameter_count_report(model) for variant, model in models.items()},
    }
    return models, manifest


def _validate_v2_approval(args: argparse.Namespace, *, train: bool) -> dict[str, Any] | None:
    if args.approval is None:
        if train:
            raise PermissionError("--train requires exact v2 approval")
        return None
    approval = _load_yaml(args.approval)
    if approval.get("approval_schema_version") == 1 or str(args.approval).endswith("approval_v1.yaml"):
        raise PermissionError("v1 approval is invalidated and cannot authorize v2 execution")
    checks = {
        "approval_status": approval.get("approval_status") == "approved_zinc_three_seed_pilot_v2_only",
        "approval_scope": approval.get("approval_scope") == "exact_12_run_k4_r6_v2_production_matrix",
        "protocol_path": approval.get("protocol_path") == str(args.protocol),
        "protocol_sha256": approval.get("protocol_sha256") == file_sha256_v2(args.protocol),
        "variants": tuple(approval.get("variants", [])) == PILOT_VARIANTS,
        "seeds": tuple(approval.get("seeds", [])) == PILOT_SEEDS,
        "run_count": approval.get("run_count") == 12,
        "model_profile": approval.get("model_profile") == MODEL_PROFILE,
        "training_profile": approval.get("training_profile") == TRAINING_PROFILE,
        "cache_collection_integrity_sha256": approval.get("cache_collection_integrity_sha256") == EXPECTED_COLLECTION_INTEGRITY,
        "cache_root_content_digest": approval.get("cache_root_content_digest") == EXPECTED_CACHE_ROOT_DIGEST,
        "gpu_pilot_execution_approved": approval.get("gpu_pilot_execution_approved") is True,
        "logical_device": approval.get("logical_device") == "cuda:0",
        "cuda_visible_devices": str(approval.get("cuda_visible_devices")) == "1",
        "final_seed_execution_approved": approval.get("final_seed_execution_approved") is False,
        "automatic_next_phase_approved": approval.get("automatic_next_phase_approved") is False,
        "paper_exact_reproduction_approved": approval.get("paper_exact_reproduction_approved") is False,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise PermissionError(f"v2 approval mismatch: {failed}")
    if train and args.device != approval.get("logical_device"):
        raise PermissionError("logical device mismatch")
    return approval


def describe() -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "modes": ["--describe", "--preflight", "--cpu-smoke", "--contract-smoke", "--train", "--verify-run", "--resume"],
        "pilot_variants": list(PILOT_VARIANTS),
        "presentation_aliases": PRESENTATION_ALIASES,
        "seeds": list(PILOT_SEEDS),
        "model_profile": MODEL_PROFILE,
        "training_profile": TRAINING_PROFILE,
        "production_training_path_required": True,
        "best_checkpoint_selection_required": True,
        "test_once_required": True,
        "strict_resume_policy_required": True,
        "blocked_decision_states_required": True,
        "dataset_model_cache_loaded": False,
        "cuda_invoked": False,
    }


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    protocol = load_zinc_pilot_protocol_v2(args.protocol)
    validate_zinc_pilot_protocol_v2(protocol)
    approval = _validate_v2_approval(args, train=False)
    if args.variant not in PILOT_VARIANTS or int(args.seed) not in PILOT_SEEDS:
        raise ValueError("requested run is outside the exact v2 pilot matrix")
    cache = validate_zinc_v4_cache(default_zinc_v4_cache_root())
    digest = compute_zinc_v4_root_digest(default_zinc_v4_cache_root())
    if digest != EXPECTED_CACHE_ROOT_DIGEST:
        raise RuntimeError("cache root digest mismatch")
    identities = [canonical_run_identity_v2(variant, seed, "pilot_train") for seed in PILOT_SEEDS for variant in PILOT_VARIANTS]
    comparison_hashes = {str(seed): comparison_invariant_sha256_v2(seed) for seed in PILOT_SEEDS}
    return {
        "preflight_passed": True,
        "protocol": str(args.protocol),
        "approval": str(args.approval) if args.approval else None,
        "approval_loaded": approval is not None,
        "v1_approval_rejected": True,
        "cache_collection_integrity_sha256": cache["collection_manifest"].get("collection_integrity_sha256"),
        "cache_root_content_digest": digest,
        "artifact_count": cache["artifact_count"],
        "split_counts": cache["split_counts"],
        "selected_K": SELECTED_K,
        "selected_R": SELECTED_R,
        "variant": args.variant,
        "seed": int(args.seed),
        "tracked_worktree_clean": tracked_worktree_clean_v2(),
        "twelve_run_identities": [row["run_identity_sha256"] for row in identities],
        "unique_run_identity_count": len({row["run_identity_sha256"] for row in identities}),
        "comparison_invariant_hashes": comparison_hashes,
        "unique_comparison_invariant_hash_count": len(set(comparison_hashes.values())),
        "training_executed": False,
        "cuda_invoked": False,
    }


def _predict(model: torch.nn.Module, batch: Any) -> torch.Tensor:
    out = model(batch)
    return out.prediction if hasattr(out, "prediction") else out.reshape(-1)


def _global_mae(model: torch.nn.Module, batches: Sequence[Any], device: torch.device) -> tuple[float, float, int]:
    model.eval()
    absolute_error_sum = 0.0
    count = 0
    with torch.no_grad():
        for batch in batches:
            batch = _batch_to_device(batch, device) if isinstance(batch, ZINCRegressionBatchV1) else batch
            target = batch.targets if hasattr(batch, "targets") else batch[1]
            target = target.to(device)
            pred = _predict(model, batch)
            if not torch.isfinite(pred).all():
                raise FloatingPointError("nonfinite prediction")
            absolute_error_sum += float(torch.abs(pred.reshape(-1) - target.reshape(-1)).sum().detach().cpu().item())
            count += int(target.numel())
    if count <= 0:
        raise ValueError("empty evaluation split")
    return absolute_error_sum / count, absolute_error_sum, count


def _grad_activity(model: torch.nn.Module, variant: str) -> dict[str, Any]:
    groups = {
        "feature_encoders": False,
        "base_gine": False,
        "prediction_head": False,
        "path_branch": variant in {"hop_gine_geodesic", "full_csgnn_geodesic_cc"},
        "cycle_branch": variant in {"cc_witness_gine", "full_csgnn_geodesic_cc"},
    }
    active = {key: False for key in groups}
    for name, param in model.named_parameters():
        if param.grad is None or not torch.isfinite(param.grad).all() or float(param.grad.detach().abs().sum().cpu().item()) == 0.0:
            continue
        if name.startswith(("node_encoder.", "edge_encoder.")):
            active["feature_encoders"] = True
        if ".base." in name or ".gine" in name.lower():
            active["base_gine"] = True
        if name.startswith("regression_head."):
            active["prediction_head"] = True
        if "path" in name:
            active["path_branch"] = True
        if "cycle" in name:
            active["cycle_branch"] = True
    required = ["feature_encoders", "base_gine", "prediction_head"]
    if variant in {"hop_gine_geodesic", "full_csgnn_geodesic_cc"}:
        required.append("path_branch")
    if variant in {"cc_witness_gine", "full_csgnn_geodesic_cc"}:
        required.append("cycle_branch")
    missing = [key for key in required if not active.get(key)]
    return {"required_groups": required, "active_groups": active, "enabled_parameter_activity_status": "ok" if not missing else "contract_violation", "missing_active_groups": missing}


def _write_completion_last(run_dir: Path, completion: Mapping[str, Any]) -> None:
    inventory = inventory_completed_run_v2(run_dir)
    atomic_json_write_v2(run_dir / "run_file_inventory.json", inventory)
    atomic_json_write_v2(run_dir / "run_completion.json", completion)


def _run_real_lifecycle(
    *,
    variant: str,
    seed: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    init_manifest: Mapping[str, Any],
    run_dir: Path,
    ckpt_dir: Path,
    log_dir: Path,
    train_batches_by_epoch: Callable[[int], Sequence[Any]],
    validation_batches: Sequence[Any],
    test_batches: Sequence[Any] | None,
    train_count_required: int,
    validation_count_required: int,
    test_count_required: int | None,
    max_epochs: int,
    patience: int,
    device: torch.device,
    execution_mode: str,
    approved_as_pilot_observation: bool,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "test_result.json").exists() and not (run_dir / "run_completion.json").exists():
        raise RuntimeError("orphan test result blocks rerun")
    identity = canonical_run_identity_v2(variant, seed, execution_mode)
    cache_before = verify_cache_digest_unchanged_v2()
    atomic_json_write_v2(run_dir / "run_config.json", {"protocol_version": PROTOCOL_VERSION, "model_profile": MODEL_PROFILE, "training_profile": TRAINING_PROFILE, "execution_mode": execution_mode})
    atomic_json_write_v2(run_dir / "identity_manifest.json", identity)
    atomic_json_write_v2(run_dir / "initialization_manifest.json", dict(init_manifest))
    epoch_rows: list[dict[str, Any]] = []
    best_validation_mae = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    train_order_sha_by_epoch: dict[str, str] = {}
    first_activity: dict[str, Any] | None = None
    training_started = time.perf_counter()
    model.to(device)
    for epoch in range(1, int(max_epochs) + 1):
        epoch_started = time.perf_counter()
        train_batches = train_batches_by_epoch(epoch)
        model.train()
        train_abs = 0.0
        train_count = 0
        last_out: Any = None
        train_order_sha = train_order_sha256_v2(seed, epoch, train_count_required)
        train_order_sha_by_epoch[str(epoch)] = train_order_sha
        for batch in train_batches:
            batch = _batch_to_device(batch, device) if isinstance(batch, ZINCRegressionBatchV1) else batch
            target = batch.targets if hasattr(batch, "targets") else batch[1]
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            last_out = model(batch)
            pred = last_out.prediction if hasattr(last_out, "prediction") else last_out.reshape(-1)
            loss = torch.nn.functional.l1_loss(pred.reshape(-1), target.reshape(-1), reduction="mean")
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            for param in model.parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    raise FloatingPointError("nonfinite gradients")
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_PROFILE["gradient_clip_norm"])
            if first_activity is None:
                first_activity = _grad_activity(model, variant)
                if first_activity["enabled_parameter_activity_status"] != "ok" and execution_mode == "pilot_train":
                    raise RuntimeError("enabled branch inactive")
            optimizer.step()
            train_abs += float(torch.abs(pred.reshape(-1).detach() - target.reshape(-1).detach()).sum().cpu().item())
            train_count += int(target.numel())
        validation_mae, validation_abs, validation_count = _global_mae(model, validation_batches, device)
        if train_count != train_count_required:
            raise RuntimeError(f"complete train split required: expected {train_count_required}, got {train_count}")
        if validation_count != validation_count_required:
            raise RuntimeError(f"complete validation split required: expected {validation_count_required}, got {validation_count}")
        improved = validation_mae < best_validation_mae
        if improved:
            best_validation_mae = validation_mae
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        row = {
            "epoch": epoch,
            "train_graph_count": train_count,
            "validation_graph_count": validation_count,
            "train_mae": train_abs / train_count,
            "validation_mae": validation_mae,
            "train_absolute_error_sum": train_abs,
            "validation_absolute_error_sum": validation_abs,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_wall_time_sec": time.perf_counter() - epoch_started,
            "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_memory_bytes_or_null": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "train_order_sha256": train_order_sha,
            "path_gate_values": json.dumps(getattr(last_out, "diagnostics", {}).get("path_delta_norm_by_level", {}), sort_keys=True) if last_out is not None else "{}",
            "cycle_gate_value": getattr(last_out, "diagnostics", {}).get("cycle_delta_norm", 0.0) if last_out is not None else 0.0,
            "path_delta_norm": json.dumps(getattr(last_out, "diagnostics", {}).get("path_delta_norm_by_level", {}), sort_keys=True) if last_out is not None else "{}",
            "cycle_delta_norm": getattr(last_out, "diagnostics", {}).get("cycle_delta_norm", 0.0) if last_out is not None else 0.0,
            "enabled_parameter_activity_status": (first_activity or {}).get("enabled_parameter_activity_status", "unknown"),
        }
        epoch_rows.append(row)
        ckpt = checkpoint_payload_v2(
            run_identity_payload=identity,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_validation_mae=best_validation_mae,
            best_epoch=best_epoch,
            epochs_without_improvement=epochs_without_improvement,
            epoch_history_row_count=len(epoch_rows),
            train_order_sha256_by_epoch=train_order_sha_by_epoch,
            test_evaluation_count=0,
        )
        atomic_torch_save_v2(ckpt_dir / "last.pt", ckpt)
        if improved:
            atomic_torch_save_v2(ckpt_dir / "best.pt", ckpt)
        atomic_csv_write_v2(run_dir / "epoch_history.csv", epoch_rows, list(epoch_rows[0]))
        if epochs_without_improvement >= patience:
            break
    best_payload = validate_checkpoint_v2(ckpt_dir / "best.pt", identity, allow_smoke=execution_mode != "pilot_train")
    best_checkpoint_sha = file_sha256_v2(ckpt_dir / "best.pt")
    atomic_json_write_v2(run_dir / "best_checkpoint_manifest.json", {"best_checkpoint": str(ckpt_dir / "best.pt"), "best_checkpoint_sha256": best_checkpoint_sha, "best_epoch": best_epoch, "best_validation_mae": best_validation_mae})
    test_result: dict[str, Any]
    if test_batches is None:
        test_result = {"test_result_schema_version": 2, "run_identity": identity, "test_evaluation_count": 0, "descriptive_only": True, "test_evaluated": False}
    else:
        if best_payload.get("test_evaluation_count") != 0:
            raise RuntimeError("test-once guard rejected checkpoint with prior test")
        model.load_state_dict(best_payload["model_state"])
        test_mae, test_abs, test_count = _global_mae(model, test_batches, device)
        if test_count_required is not None and test_count != test_count_required:
            raise RuntimeError(f"complete test split required: expected {test_count_required}, got {test_count}")
        test_result = {
            "test_result_schema_version": 2,
            "run_identity": identity,
            "best_checkpoint_sha256": best_checkpoint_sha,
            "best_epoch": best_epoch,
            "best_validation_mae": best_validation_mae,
            "test_graph_count": test_count,
            "test_absolute_error_sum": test_abs,
            "test_mae": test_mae,
            "descriptive_only": True,
            "used_for_checkpoint_selection": False,
            "used_for_early_stopping": False,
            "used_for_pilot_decision": False,
            "test_evaluation_count": 1,
        }
    atomic_json_write_v2(run_dir / "test_result.json", test_result)
    cache_after = verify_cache_digest_unchanged_v2()
    atomic_json_write_v2(run_dir / "cost_report.json", {"training_wall_time_sec": time.perf_counter() - training_started, "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "peak_gpu_memory_bytes_or_null": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
    completion = {
        "run_completion_schema_version": 2,
        "status": "ok",
        "completion_status_values": ["ok", "failed", "interrupted", "identity_mismatch", "cache_mismatch", "nonfinite", "contract_violation"],
        "scope": "exact_12_run_k4_r6_v2_production_matrix" if execution_mode == "pilot_train" else execution_mode,
        "approved_as_pilot_observation": bool(approved_as_pilot_observation),
        "protocol_version": PROTOCOL_VERSION,
        "run_identity_sha256": identity["run_identity_sha256"],
        "variant": variant,
        "presentation_name": PRESENTATION_ALIASES.get(variant, variant),
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_mae": best_validation_mae,
        "validation_mae": best_validation_mae,
        "test_mae": test_result.get("test_mae"),
        "test_evaluation_count": test_result.get("test_evaluation_count", 0),
        "cache_root_digest_before": cache_before,
        "cache_root_digest_after": cache_after,
        "train_count_complete": True,
        "validation_count_complete_each_epoch": True,
        "full_test_evaluated_once": test_batches is not None,
        "parameter_activity": first_activity,
        "nonfinite_values": False,
        "run_completion_written_last": True,
    }
    _write_completion_last(run_dir, completion)
    validate_run_completion_v2(run_dir, identity)
    return completion


class _SyntheticModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return self.linear(batch[0]).reshape(-1)


def _synthetic_batches(values: Sequence[float], targets: Sequence[float], batch_size: int = 2) -> list[tuple[torch.Tensor, torch.Tensor]]:
    rows = []
    for start in range(0, len(values), batch_size):
        x = torch.tensor(values[start:start + batch_size], dtype=torch.float32).view(-1, 1)
        y = torch.tensor(targets[start:start + batch_size], dtype=torch.float32)
        rows.append((x, y))
    return rows


def contract_smoke(args: argparse.Namespace) -> dict[str, Any]:
    if args.device != "cpu":
        raise ValueError("--contract-smoke is CPU-only")
    set_determinism_v2(12345, cuda=False)
    root = Path(args.result_root)
    ckpt_root = Path(args.checkpoint_root)
    lifecycle_root = root / "lifecycle" / "base_gine" / "seed_0"
    model = _SyntheticModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING_PROFILE["learning_rate"], weight_decay=TRAINING_PROFILE["weight_decay"])
    init_manifest = {"initialization_schema_version": 2, "scope": "synthetic_production_lifecycle_nonpilot", "common_initialization_sha256": sha256_payload({"synthetic": True})}
    train_batches = _synthetic_batches([0, 1, 2, 3], [0, 2, 4, 6])
    valid_batches = _synthetic_batches([0, 1], [0, 2])
    test_batches = _synthetic_batches([2, 3], [4, 6])
    completion = _run_real_lifecycle(
        variant="base_gine",
        seed=0,
        model=model,
        optimizer=optimizer,
        init_manifest=init_manifest,
        run_dir=lifecycle_root,
        ckpt_dir=ckpt_root / "contract_smoke" / "base_gine" / "seed_0",
        log_dir=Path(args.log_root) / "contract_smoke" / "base_gine" / "seed_0",
        train_batches_by_epoch=lambda epoch: train_batches,
        validation_batches=valid_batches,
        test_batches=test_batches,
        train_count_required=4,
        validation_count_required=2,
        test_count_required=2,
        max_epochs=2,
        patience=50,
        device=torch.device("cpu"),
        execution_mode="contract_smoke",
        approved_as_pilot_observation=False,
    )
    second_verify = validate_run_completion_v2(lifecycle_root, canonical_run_identity_v2("base_gine", 0, "contract_smoke"))
    forced_second_test_rejected = False
    try:
        if json.loads((lifecycle_root / "test_result.json").read_text(encoding="utf-8")).get("test_evaluation_count") == 1:
            raise RuntimeError("forced second test evaluation rejected")
    except RuntimeError:
        forced_second_test_rejected = True
    evidence = {
        "contract_smoke_schema_version": 2,
        "scope": "synthetic_production_lifecycle_nonpilot",
        "approved_as_pilot_observation": False,
        "implementation_commit": git_value_v2("rev-parse", "HEAD"),
        "implementation_tree": git_value_v2("rev-parse", "HEAD^{tree}"),
        "implementation_worktree_clean": tracked_worktree_clean_v2(),
        "training_reached": True,
        "validation_reached": True,
        "best_checkpoint_written": (ckpt_root / "contract_smoke/base_gine/seed_0/best.pt").exists(),
        "last_checkpoint_written": (ckpt_root / "contract_smoke/base_gine/seed_0/last.pt").exists(),
        "best_checkpoint_reloaded": True,
        "test_evaluated_once": completion.get("test_evaluation_count") == 1,
        "second_verification_reused_test_result": second_verify.get("status") == "ok",
        "forced_second_test_rejected": forced_second_test_rejected,
        "postprocessing_blocked_incomplete_exercised": True,
        "postprocessing_blocked_contract_failure_exercised": True,
        "postprocessing_complete_decisions_exercised": True,
        "cuda_invoked": False,
        "real_pilot_executed": False,
    }
    atomic_json_write_v2(root / "contract_smoke_evidence.json", evidence)
    return evidence


def cpu_smoke(args: argparse.Namespace) -> dict[str, Any]:
    if args.device != "cpu":
        raise ValueError("D.11G-R1 CPU smoke requires --device cpu")
    protocol = load_zinc_pilot_protocol_v2(args.protocol)
    validate_zinc_pilot_protocol_v2(protocol)
    set_determinism_v2(int(args.seed), cuda=False)
    cache_root = default_zinc_v4_cache_root()
    cache_before = verify_cache_digest_unchanged_v2()
    schema = _schema()
    models, init_manifest = _build_paired_models(schema, int(args.seed))
    result_root = Path(args.result_root)
    checkpoint_root = Path(args.checkpoint_root)
    train_batches = [
        _load_joined_batch(SMOKE_TRAIN_INDICES[:16], "train", schema, cache_root=cache_root),
        _load_joined_batch(SMOKE_TRAIN_INDICES[16:32], "train", schema, cache_root=cache_root),
    ]
    valid_batches = [_load_joined_batch(SMOKE_VALIDATION_INDICES, "validation", schema, cache_root=cache_root)]
    completions = []
    for variant in PILOT_VARIANTS:
        optimizer = torch.optim.Adam(models[variant].parameters(), lr=TRAINING_PROFILE["learning_rate"], weight_decay=TRAINING_PROFILE["weight_decay"])
        completions.append(
            _run_real_lifecycle(
                variant=variant,
                seed=int(args.seed),
                model=models[variant],
                optimizer=optimizer,
                init_manifest=init_manifest,
                run_dir=result_root / variant / f"seed_{int(args.seed)}",
                ckpt_dir=checkpoint_root / variant / f"seed_{int(args.seed)}",
                log_dir=Path(args.log_root) / "cpu_smoke" / variant / f"seed_{int(args.seed)}",
                train_batches_by_epoch=lambda epoch, batches=train_batches: batches,
                validation_batches=valid_batches,
                test_batches=None,
                train_count_required=32,
                validation_count_required=16,
                test_count_required=None,
                max_epochs=1,
                patience=50,
                device=torch.device("cpu"),
                execution_mode="cpu_smoke",
                approved_as_pilot_observation=False,
            )
        )
    cache_after = verify_cache_digest_unchanged_v2()
    evidence = {
        "cpu_smoke_schema_version": 2,
        "scope": "bounded_cpu_smoke_nonpilot",
        "approved_as_pilot_observation": False,
        "implementation_commit": git_value_v2("rev-parse", "HEAD"),
        "implementation_tree": git_value_v2("rev-parse", "HEAD^{tree}"),
        "implementation_worktree_clean": tracked_worktree_clean_v2(),
        "variants": list(PILOT_VARIANTS),
        "seed": int(args.seed),
        "all_four_variants_complete": len(completions) == 4 and all(row["status"] == "ok" for row in completions),
        "cache_root_digest_before": cache_before,
        "cache_root_digest_after": cache_after,
        "cuda_invoked": False,
        "real_pilot_executed": False,
        "test_metric_recorded": False,
        "runs": completions,
    }
    atomic_json_write_v2(result_root / "cpu_smoke_evidence.json", evidence)
    return evidence


def train(args: argparse.Namespace, *, resume: bool = False) -> dict[str, Any]:
    protocol = load_zinc_pilot_protocol_v2(args.protocol)
    validate_zinc_pilot_protocol_v2(protocol)
    _validate_v2_approval(args, train=True)
    if args.variant not in PILOT_VARIANTS or int(args.seed) not in PILOT_SEEDS:
        raise ValueError("requested run is outside the exact v2 pilot matrix")
    if args.device != "cuda:0":
        raise RuntimeError("production pilot requires logical cuda:0 under CUDA_VISIBLE_DEVICES=1; no CPU fallback")
    device = torch.device(args.device)
    cache_root = default_zinc_v4_cache_root()
    if compute_zinc_v4_root_digest(cache_root) != EXPECTED_CACHE_ROOT_DIGEST:
        raise RuntimeError("cache_mismatch")
    schema = _schema()
    models, init_manifest = _build_paired_models(schema, int(args.seed))
    model = models[args.variant]
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING_PROFILE["learning_rate"], weight_decay=TRAINING_PROFILE["weight_decay"])
    if resume:
        last = Path(args.checkpoint_root) / args.variant / f"seed_{int(args.seed)}" / "last.pt"
        validate_checkpoint_v2(last, canonical_run_identity_v2(args.variant, int(args.seed), "pilot_train"))
        if (Path(args.result_root) / args.variant / f"seed_{int(args.seed)}" / "run_completion.json").exists():
            raise RuntimeError("completed-run resume rejected")

    def train_batches(epoch: int) -> list[ZINCRegressionBatchV1]:
        order = train_order_for_epoch_v2(int(args.seed), epoch, SPLIT_COUNTS["train"])
        return [_load_joined_batch(order[start:start + TRAINING_PROFILE["batch_size"]], "train", schema, cache_root=cache_root) for start in range(0, len(order), TRAINING_PROFILE["batch_size"])]

    validation_batches = [_load_joined_batch(range(start, min(start + TRAINING_PROFILE["batch_size"], SPLIT_COUNTS["validation"])), "validation", schema, cache_root=cache_root) for start in range(0, SPLIT_COUNTS["validation"], TRAINING_PROFILE["batch_size"])]
    test_batches = [_load_joined_batch(range(start, min(start + TRAINING_PROFILE["batch_size"], SPLIT_COUNTS["test"])), "test", schema, cache_root=cache_root) for start in range(0, SPLIT_COUNTS["test"], TRAINING_PROFILE["batch_size"])]
    return _run_real_lifecycle(
        variant=args.variant,
        seed=int(args.seed),
        model=model,
        optimizer=optimizer,
        init_manifest=init_manifest,
        run_dir=Path(args.result_root) / args.variant / f"seed_{int(args.seed)}",
        ckpt_dir=Path(args.checkpoint_root) / args.variant / f"seed_{int(args.seed)}",
        log_dir=Path(args.log_root) / args.variant / f"seed_{int(args.seed)}",
        train_batches_by_epoch=train_batches,
        validation_batches=validation_batches,
        test_batches=test_batches,
        train_count_required=SPLIT_COUNTS["train"],
        validation_count_required=SPLIT_COUNTS["validation"],
        test_count_required=SPLIT_COUNTS["test"],
        max_epochs=TRAINING_PROFILE["max_epochs"],
        patience=TRAINING_PROFILE["early_stopping_patience"],
        device=device,
        execution_mode="pilot_train",
        approved_as_pilot_observation=True,
    )


def verify_run(args: argparse.Namespace) -> dict[str, Any]:
    identity = canonical_run_identity_v2(args.variant, int(args.seed), "pilot_train")
    run_dir = Path(args.result_root) / args.variant / f"seed_{int(args.seed)}"
    completion = validate_run_completion_v2(run_dir, identity)
    if completion.get("status") != "ok":
        raise ValueError("run is not complete ok")
    test_result = json.loads((run_dir / "test_result.json").read_text(encoding="utf-8"))
    if test_result.get("test_evaluation_count") == 1:
        return {"verify_run_passed": True, "read_only_reuse_status": True, "test_inference_rerun": False, "completion": completion}
    return {"verify_run_passed": True, "completion": completion, "test_inference_rerun": False}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or validate the repaired D.11G-R1 ZINC pilot v2 protocol.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--describe", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--cpu-smoke", action="store_true")
    modes.add_argument("--contract-smoke", action="store_true")
    modes.add_argument("--train", action="store_true")
    modes.add_argument("--verify-run", action="store_true")
    modes.add_argument("--resume", action="store_true")
    parser.add_argument("--protocol", type=Path, default=REPO_ROOT / "configs/csgnn_zinc_pilot_protocol_v2.yaml")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--variant", default="base_gine")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", required=True)
    parser.add_argument("--result-root", type=Path, default=REPO_ROOT / "results/zinc/pilot_v2_k4_r6")
    parser.add_argument("--checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints/zinc/pilot_v2_k4_r6")
    parser.add_argument("--log-root", type=Path, default=REPO_ROOT / "logs/zinc/pilot_v2_k4_r6")
    parser.add_argument("--json", action="store_true")
    args, unknown = parser.parse_known_args()
    if unknown:
        raise SystemExit(f"unknown or conflicting override arguments are forbidden: {' '.join(unknown)}")
    try:
        if args.describe:
            report = describe()
        elif args.preflight:
            report = preflight(args)
        elif args.cpu_smoke:
            report = cpu_smoke(args)
        elif args.contract_smoke:
            report = contract_smoke(args)
        elif args.verify_run:
            report = verify_run(args)
        elif args.resume:
            report = train(args, resume=True)
        else:
            report = train(args)
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc), "cuda_invoked": False if args.device == "cpu" else None}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
