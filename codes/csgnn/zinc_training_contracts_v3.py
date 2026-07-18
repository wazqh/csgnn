from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

from .structural_compiler_v4 import sha256_payload
from .zinc_neural_adapter_v2 import DATASET_ID, DATASET_SOURCE_DIGEST, SPLIT_COUNTS
from .zinc_structural_cache_v4 import compute_zinc_v4_root_digest, default_zinc_v4_cache_root

PILOT_VARIANTS = ("base_gine", "hop_gine_geodesic", "cc_witness_gine", "full_csgnn_geodesic_cc")
PILOT_SEEDS = (0, 1, 2)
RECOVERY_VARIANTS = ("hop_gine_geodesic", "full_csgnn_geodesic_cc")
RECOVERY_SEEDS = (0, 1, 2)
PRESENTATION_ALIASES = {"base_gine": "Base GINE", "hop_gine_geodesic": "CSGNN-P", "cc_witness_gine": "CSGNN-C", "full_csgnn_geodesic_cc": "CSGNN-Full"}
PROTOCOL_VERSION = "csgnn_zinc_pilot_protocol_v3"
RECOVERY_PROTOCOL_NAME = "csgnn_zinc_scientific_recovery_v1"
RECOVERY_PROTOCOL_RELATIVE_PATH = "configs/csgnn_zinc_scientific_recovery_v1.yaml"
RECOVERY_MODE_SCOPE = "scientific_recovery_v1"
RECOVERY_RUNTIME_BACKEND = "vectorized_cycle_segment_v2"
RECOVERY_RESULT_ROOT = "results/zinc/scientific_recovery_v1_k4_r6"
RECOVERY_CHECKPOINT_ROOT = "checkpoints/zinc/scientific_recovery_v1_k4_r6"
RECOVERY_LOG_ROOT = "logs/zinc/scientific_recovery_v1_k4_r6"
EXPANSION_PROTOCOL_NAME = "csgnn_zinc_scientific_recovery_expansion_v1"
EXPANSION_PROTOCOL_RELATIVE_PATH = "configs/csgnn_zinc_scientific_recovery_expansion_v1.yaml"
EXPANSION_MODE_SCOPE = "scientific_recovery_expansion_validation_v1"
EXPANSION_RUNTIME_BACKEND = RECOVERY_RUNTIME_BACKEND
EXPANSION_PRIMARY_VARIANTS = RECOVERY_VARIANTS
EXPANSION_PRIMARY_SEEDS = tuple(range(3, 10))
EXPANSION_ABLATION_VARIANTS = ("base_gine", "cc_witness_gine")
EXPANSION_ABLATION_SEEDS = RECOVERY_SEEDS
EXPANSION_RUN_MATRIX = tuple(
    (variant, seed)
    for seed in EXPANSION_PRIMARY_SEEDS
    for variant in EXPANSION_PRIMARY_VARIANTS
) + tuple(
    (variant, seed)
    for seed in EXPANSION_ABLATION_SEEDS
    for variant in EXPANSION_ABLATION_VARIANTS
)
EXPANSION_RESULT_ROOT = RECOVERY_RESULT_ROOT
EXPANSION_CHECKPOINT_ROOT = RECOVERY_CHECKPOINT_ROOT
EXPANSION_LOG_ROOT = RECOVERY_LOG_ROOT
EXPANSION_BOOTSTRAP_RESAMPLES = 100000
EXPANSION_BOOTSTRAP_SEED = 20260717
EXPANSION_CONFIDENCE_LEVEL = 0.95
EXPANSION_TEST_ALPHA = 0.05
EXPECTED_CACHE_ROOT_DIGEST = "d0147d285a458653dbd1c044096c8c168d8383357655cc8e63f07b1f8c4b0f47"
EXPECTED_COLLECTION_INTEGRITY = "f4621e37ac119e22c65ec31f22ee5a09b58c55d905a2a1ce78f55f55b01b859f"
STRUCTURAL_SEMANTIC_SHA256 = "c1c6f25961fdc7059e13b31a2616b6fe282e064a493a500f7e369880063e6bb4"
FEATURE_SCHEMA_SHA256 = "a98c5456f9b89aa488e930949ada79f248eeb317441b1de6d255f0b80404a4db"
ADAPTER_IDENTITY_SHA256 = "a6a608b8f9d3b43fbaab362096c3b20a20989bc51cea8b30586a22501a296c33"
MODEL_PROFILE = {"hidden_dim": 64, "num_layers": 4, "K": 4, "R": 6, "dropout": 0.0, "readout": "sum", "path_gate_init": 0.1, "cycle_gate_init": 0.1, "prediction_head": [64, 64, 1], "prediction_head_activation": "GELU"}
TRAINING_PROFILE = {"optimizer": "Adam", "learning_rate": 0.001, "weight_decay": 0.0, "loss": "L1", "batch_size": 128, "max_epochs": 300, "patience": 50, "min_delta": 0.0, "gradient_clip_norm": 5.0, "scheduler": "none", "dtype": "float32", "AMP": False, "target_normalization": "none", "num_workers": 0, "pin_memory": False}
REQUIRED_PROTOCOL_FLAGS = ("production_training_path_required", "deterministic_dataloader_required", "structure_preload_once_required", "resume_state_restoration_required", "completed_run_reuse_guard_required", "test_data_firewall_required", "best_checkpoint_selection_required", "test_once_required", "test_result_identity_required", "completion_full_validation_required", "blocked_decision_states_required", "contract_smoke_behavioral_required", "validator_behavioral_evidence_required", "run_completion_written_last")


@dataclass(frozen=True)
class ZINCPilotProtocolV3: protocol_version: str; variants: tuple[str, ...]; seeds: tuple[int, ...]; run_count: int
@dataclass(frozen=True)
class ZINCScientificRecoveryProtocolV1: protocol_name: str; variants: tuple[str, ...]; seeds: tuple[int, ...]; run_count: int; runtime_backend: str
@dataclass(frozen=True)
class ZINCScientificRecoveryExpansionProtocolV1: protocol_name: str; run_matrix: tuple[tuple[str, int], ...]; run_count: int; runtime_backend: str
@dataclass(frozen=True)
class ZINCModelIdentityV3: variant: str; payload: Mapping[str, Any]; sha256: str
@dataclass(frozen=True)
class ZINCTrainingIdentityV3: payload: Mapping[str, Any]; sha256: str
@dataclass(frozen=True)
class ZINCRunIdentityV3: variant: str; seed: int; mode_scope: str; payload: Mapping[str, Any]; sha256: str
@dataclass(frozen=True)
class ZINCComparisonIdentityV3: seed: int; payload: Mapping[str, Any]; sha256: str
@dataclass(frozen=True)
class ZINCCheckpointIdentityV3: path: Path; run_identity_sha256: str; epoch: int; next_epoch: int
@dataclass(frozen=True)
class ZINCTestReceiptV3: path: Path; run_identity_sha256: str; test_result_sha256: str
@dataclass(frozen=True)
class ZINCRunCompletionV3: path: Path; status: str; valid: bool; failure_types: tuple[str, ...]


def repo_root() -> Path: return Path(__file__).resolve().parents[2]
def canonical_json_bytes(payload: Any) -> bytes: return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
def file_sha256_v3(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()
def git_value_v3(*args: str) -> str:
    try: return subprocess.check_output(["git", *args], cwd=repo_root(), text=True).strip()
    except Exception: return "unknown"
def tracked_worktree_clean_v3() -> bool: return git_value_v3("status", "--short") == ""


def load_zinc_pilot_protocol_v3(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict): raise ValueError("v3 protocol must be a mapping")
    return payload


def validate_zinc_pilot_protocol_v3(protocol: Mapping[str, Any]) -> ZINCPilotProtocolV3:
    errors: list[str] = []
    if protocol.get("protocol_version") != PROTOCOL_VERSION: errors.append("protocol_version")
    errors += [key for key in REQUIRED_PROTOCOL_FLAGS if protocol.get(key) is not True]
    variants = tuple(protocol.get("variant_contract", {}).get("variants", ()))
    seeds = tuple(protocol.get("comparison_contract", {}).get("seeds", ()))
    if variants != PILOT_VARIANTS: errors.append("variants")
    if seeds != PILOT_SEEDS: errors.append("seeds")
    if protocol.get("comparison_contract", {}).get("run_count") != 12: errors.append("run_count")
    for key, value in MODEL_PROFILE.items():
        if protocol.get("model_contract", {}).get(key) != value: errors.append(f"model.{key}")
    for key, value in TRAINING_PROFILE.items():
        if protocol.get("training_contract", {}).get(key) != value: errors.append(f"training.{key}")
    roots = protocol.get("result_contract", {})
    if roots.get("production_result_root") != "results/zinc/pilot_v3_k4_r6": errors.append("result_root")
    if errors: raise ValueError("invalid v3 protocol: " + ", ".join(errors))
    return ZINCPilotProtocolV3(PROTOCOL_VERSION, variants, seeds, 12)


def validate_zinc_scientific_recovery_protocol_v1(protocol: Mapping[str, Any]) -> ZINCScientificRecoveryProtocolV1:
    errors: list[str] = []
    if protocol.get("protocol_name") != RECOVERY_PROTOCOL_NAME: errors.append("protocol_name")
    if protocol.get("protocol_version") != RECOVERY_PROTOCOL_NAME: errors.append("protocol_version")
    if protocol.get("runtime_backend") != RECOVERY_RUNTIME_BACKEND: errors.append("runtime_backend")
    errors += [key for key in REQUIRED_PROTOCOL_FLAGS if protocol.get(key) is not True]
    accepted_dataset = protocol.get("accepted_dataset", {})
    if accepted_dataset.get("dataset_id") != DATASET_ID: errors.append("dataset_id")
    if accepted_dataset.get("dataset_source_digest") != DATASET_SOURCE_DIGEST: errors.append("dataset_source_digest")
    if accepted_dataset.get("split_counts") != dict(SPLIT_COUNTS): errors.append("split_counts")
    accepted_cache = protocol.get("accepted_structure_cache", {})
    cache_checks = {
        "selected_K": 4,
        "selected_R": 6,
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
    }
    for key, value in cache_checks.items():
        if accepted_cache.get(key) != value: errors.append(f"cache.{key}")
    if protocol.get("model_contract") != MODEL_PROFILE: errors.append("model_contract")
    if protocol.get("training_contract") != TRAINING_PROFILE: errors.append("training_contract")
    variants = tuple(protocol.get("variant_contract", {}).get("variants", ()))
    seeds = tuple(protocol.get("comparison_contract", {}).get("seeds", ()))
    if variants != RECOVERY_VARIANTS: errors.append("variants")
    if seeds != RECOVERY_SEEDS: errors.append("seeds")
    if protocol.get("comparison_contract", {}).get("run_count") != 6: errors.append("run_count")
    roots = protocol.get("result_contract", {})
    expected_roots = {
        "production_result_root": RECOVERY_RESULT_ROOT,
        "production_checkpoint_root": RECOVERY_CHECKPOINT_ROOT,
        "production_log_root": RECOVERY_LOG_ROOT,
    }
    for key, value in expected_roots.items():
        if roots.get(key) != value: errors.append(key)
    if errors: raise ValueError("invalid scientific recovery protocol: " + ", ".join(errors))
    return ZINCScientificRecoveryProtocolV1(
        RECOVERY_PROTOCOL_NAME, variants, seeds, 6, RECOVERY_RUNTIME_BACKEND
    )


def validate_zinc_scientific_recovery_expansion_protocol_v1(
    protocol: Mapping[str, Any],
) -> ZINCScientificRecoveryExpansionProtocolV1:
    errors: list[str] = []
    if protocol.get("protocol_name") != EXPANSION_PROTOCOL_NAME: errors.append("protocol_name")
    if protocol.get("protocol_version") != EXPANSION_PROTOCOL_NAME: errors.append("protocol_version")
    if protocol.get("runtime_backend") != EXPANSION_RUNTIME_BACKEND: errors.append("runtime_backend")
    errors += [key for key in REQUIRED_PROTOCOL_FLAGS if protocol.get(key) is not True]
    accepted_dataset = protocol.get("accepted_dataset", {})
    if accepted_dataset.get("dataset_id") != DATASET_ID: errors.append("dataset_id")
    if accepted_dataset.get("dataset_source_digest") != DATASET_SOURCE_DIGEST: errors.append("dataset_source_digest")
    if accepted_dataset.get("split_counts") != dict(SPLIT_COUNTS): errors.append("split_counts")
    accepted_cache = protocol.get("accepted_structure_cache", {})
    cache_checks = {
        "selected_K": 4,
        "selected_R": 6,
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
    }
    for key, value in cache_checks.items():
        if accepted_cache.get(key) != value: errors.append(f"cache.{key}")
    if protocol.get("model_contract") != MODEL_PROFILE: errors.append("model_contract")
    if protocol.get("training_contract") != TRAINING_PROFILE: errors.append("training_contract")
    expansion = protocol.get("expansion_contract", {})
    run_matrix = tuple((str(row[0]), int(row[1])) for row in expansion.get("run_order", ()) if isinstance(row, (list, tuple)) and len(row) == 2)
    if run_matrix != EXPANSION_RUN_MATRIX: errors.append("run_order")
    if expansion.get("run_count") != len(EXPANSION_RUN_MATRIX): errors.append("run_count")
    if tuple(expansion.get("primary_variants", ())) != EXPANSION_PRIMARY_VARIANTS: errors.append("primary_variants")
    if tuple(expansion.get("primary_seeds", ())) != EXPANSION_PRIMARY_SEEDS: errors.append("primary_seeds")
    if tuple(expansion.get("ablation_variants", ())) != EXPANSION_ABLATION_VARIANTS: errors.append("ablation_variants")
    if tuple(expansion.get("ablation_seeds", ())) != EXPANSION_ABLATION_SEEDS: errors.append("ablation_seeds")
    validation_stage = protocol.get("validation_stage_contract", {})
    validation_checks = {
        "validation_only": True,
        "test_loader_forbidden": True,
        "test_once_deferred_until_manual_confirmation": True,
        "validation_completion_written_last": True,
        "automatic_retry": False,
        "automatic_resume": False,
    }
    for key, value in validation_checks.items():
        if validation_stage.get(key) is not value: errors.append(f"validation_stage.{key}")
    statistics = protocol.get("statistical_contract", {})
    statistical_checks = {
        "delta_definition": "full_csgnn_geodesic_cc_minus_hop_gine_geodesic_validation_mae",
        "confidence_interval_method": "paired_bootstrap_percentile",
        "confidence_level": EXPANSION_CONFIDENCE_LEVEL,
        "bootstrap_resamples": EXPANSION_BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": EXPANSION_BOOTSTRAP_SEED,
        "paired_test": "exact_two_sided_sign_flip_permutation",
        "paired_test_alpha": EXPANSION_TEST_ALPHA,
        "test_metrics_forbidden": True,
    }
    for key, value in statistical_checks.items():
        if statistics.get(key) != value: errors.append(f"statistics.{key}")
    roots = protocol.get("result_contract", {})
    expected_roots = {
        "production_result_root": EXPANSION_RESULT_ROOT,
        "production_checkpoint_root": EXPANSION_CHECKPOINT_ROOT,
        "production_log_root": EXPANSION_LOG_ROOT,
    }
    for key, value in expected_roots.items():
        if roots.get(key) != value: errors.append(key)
    if errors: raise ValueError("invalid scientific recovery expansion protocol: " + ", ".join(errors))
    return ZINCScientificRecoveryExpansionProtocolV1(
        EXPANSION_PROTOCOL_NAME,
        run_matrix,
        len(EXPANSION_RUN_MATRIX),
        EXPANSION_RUNTIME_BACKEND,
    )


def canonical_model_identity_v3(variant: str) -> dict[str, Any]:
    if variant not in PILOT_VARIANTS: raise ValueError("variant outside v3 matrix")
    payload = {"identity_schema_version": 3, "protocol_version": PROTOCOL_VERSION, "dataset_id": DATASET_ID, "feature_schema_sha256": FEATURE_SCHEMA_SHA256, "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256, "variant": variant, **MODEL_PROFILE}
    payload["model_identity_sha256"] = sha256_payload(payload); return payload
def canonical_training_identity_v3() -> dict[str, Any]:
    payload = {"identity_schema_version": 3, "protocol_version": PROTOCOL_VERSION, **TRAINING_PROFILE}; payload["training_identity_sha256"] = sha256_payload(payload); return payload
def canonical_comparison_identity_v3(seed: int, *, allow_expansion_seed: bool = False) -> dict[str, Any]:
    allowed_seeds = tuple(range(10)) if allow_expansion_seed else PILOT_SEEDS
    if isinstance(seed, bool) or seed not in allowed_seeds: raise ValueError("seed outside v3 matrix")
    payload = {"identity_schema_version": 3, "protocol_version": PROTOCOL_VERSION, "dataset_id": DATASET_ID, "dataset_source_digest": DATASET_SOURCE_DIGEST, "split_counts": dict(SPLIT_COUNTS), "feature_schema_sha256": FEATURE_SCHEMA_SHA256, "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256, "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST, "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY, "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256, "model_profile_without_variant": MODEL_PROFILE, "training_profile": TRAINING_PROFILE, "seed": int(seed)}
    payload["comparison_invariant_sha256"] = sha256_payload(payload); return payload
def canonical_run_identity_v3(variant: str, seed: int, mode_scope: str = "production", *, implementation_commit: str | None = None, implementation_tree: str | None = None, protocol_name: str = PROTOCOL_VERSION, protocol_path: str | None = None, protocol_sha256: str | None = None, runtime_backend: str | None = None, allow_expansion_seed: bool = False) -> dict[str, Any]:
    if protocol_sha256 is not None and (len(protocol_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in protocol_sha256)):
        raise ValueError("protocol_sha256 must be a lowercase SHA-256")
    payload = {"identity_schema_version": 3, "protocol_version": protocol_name, "model_identity": canonical_model_identity_v3(variant), "training_identity": canonical_training_identity_v3(), "dataset_id": DATASET_ID, "dataset_source_digest": DATASET_SOURCE_DIGEST, "split_counts": dict(SPLIT_COUNTS), "cache_root": str(default_zinc_v4_cache_root()), "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST, "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY, "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256, "feature_schema_sha256": FEATURE_SCHEMA_SHA256, "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256, "variant": variant, "seed": int(seed), "mode_scope": mode_scope, "implementation_commit": implementation_commit or git_value_v3("rev-parse", "HEAD"), "implementation_tree": implementation_tree or git_value_v3("rev-parse", "HEAD^{tree}"), "comparison_invariant_sha256": comparison_invariant_sha256_v3(seed, allow_expansion_seed=allow_expansion_seed)}
    if protocol_sha256 is not None:
        if not protocol_path or not runtime_backend: raise ValueError("recovery protocol path and runtime backend are required")
        payload.update({"protocol_path": protocol_path, "protocol_sha256": protocol_sha256, "runtime_backend": runtime_backend})
    payload["run_identity_sha256"] = sha256_payload(payload); return payload
def model_identity_sha256_v3(variant: str) -> str: return canonical_model_identity_v3(variant)["model_identity_sha256"]
def training_identity_sha256_v3() -> str: return canonical_training_identity_v3()["training_identity_sha256"]
def run_identity_sha256_v3(variant: str, seed: int, mode_scope: str = "production", **kwargs: Any) -> str: return canonical_run_identity_v3(variant, seed, mode_scope, **kwargs)["run_identity_sha256"]
def comparison_invariant_sha256_v3(seed: int, *, allow_expansion_seed: bool = False) -> str: return canonical_comparison_identity_v3(seed, allow_expansion_seed=allow_expansion_seed)["comparison_invariant_sha256"]


def canonical_zinc_scientific_recovery_identity_v1(
    protocol_path: str | Path,
    variant: str,
    seed: int,
    *,
    implementation_commit: str | None = None,
    implementation_tree: str | None = None,
) -> dict[str, Any]:
    path = Path(protocol_path)
    expected_path = repo_root() / RECOVERY_PROTOCOL_RELATIVE_PATH
    if path.resolve() != expected_path.resolve(): raise ValueError("recovery requires the exact recovery protocol path")
    validate_zinc_scientific_recovery_protocol_v1(load_zinc_pilot_protocol_v3(path))
    if variant not in RECOVERY_VARIANTS: raise ValueError("variant outside scientific recovery matrix")
    if seed not in RECOVERY_SEEDS: raise ValueError("seed outside scientific recovery matrix")
    return canonical_run_identity_v3(
        variant,
        seed,
        RECOVERY_MODE_SCOPE,
        implementation_commit=implementation_commit,
        implementation_tree=implementation_tree,
        protocol_name=RECOVERY_PROTOCOL_NAME,
        protocol_path=RECOVERY_PROTOCOL_RELATIVE_PATH,
        protocol_sha256=file_sha256_v3(path),
        runtime_backend=RECOVERY_RUNTIME_BACKEND,
    )


def canonical_zinc_scientific_recovery_expansion_identity_v1(
    protocol_path: str | Path,
    variant: str,
    seed: int,
    *,
    implementation_commit: str | None = None,
    implementation_tree: str | None = None,
) -> dict[str, Any]:
    path = Path(protocol_path)
    expected_path = repo_root() / EXPANSION_PROTOCOL_RELATIVE_PATH
    if path.resolve() != expected_path.resolve(): raise ValueError("expansion requires the exact expansion protocol path")
    validate_zinc_scientific_recovery_expansion_protocol_v1(load_zinc_pilot_protocol_v3(path))
    if (variant, seed) not in EXPANSION_RUN_MATRIX: raise ValueError("variant/seed outside scientific recovery expansion matrix")
    return canonical_run_identity_v3(
        variant,
        seed,
        EXPANSION_MODE_SCOPE,
        implementation_commit=implementation_commit,
        implementation_tree=implementation_tree,
        protocol_name=EXPANSION_PROTOCOL_NAME,
        protocol_path=EXPANSION_PROTOCOL_RELATIVE_PATH,
        protocol_sha256=file_sha256_v3(path),
        runtime_backend=EXPANSION_RUNTIME_BACKEND,
        allow_expansion_seed=True,
    )


def capture_rng_state_v3(*, cuda_active: bool = False) -> dict[str, Any]:
    return {"python_random_state": random.getstate(), "numpy_random_state": np.random.get_state(), "torch_cpu_rng_state": torch.get_rng_state(), "torch_cuda_rng_state_all": torch.cuda.get_rng_state_all() if cuda_active else None}
def restore_rng_state_v3(state: Mapping[str, Any], *, cuda_active: bool = False) -> None:
    random.setstate(state["python_random_state"]); np.random.set_state(state["numpy_random_state"]); torch.set_rng_state(state["torch_cpu_rng_state"])
    if cuda_active:
        if state.get("torch_cuda_rng_state_all") is None: raise ValueError("missing CUDA RNG state")
        torch.cuda.set_rng_state_all(state["torch_cuda_rng_state_all"])


def _fsync_parent(path: Path) -> None:
    fd = os.open(str(path.parent), os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
def atomic_json_write_v3(path: str | Path, payload: Mapping[str, Any]) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle: json.dump(payload, handle, indent=2, sort_keys=True); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path); _fsync_parent(path)
def atomic_csv_write_v3(path: str | Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames); writer.writeheader()
        for row in rows: writer.writerow({key: row.get(key) for key in fieldnames})
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path); _fsync_parent(path)
def atomic_torch_save_v3(path: str | Path, payload: Mapping[str, Any]) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle: torch.save(dict(payload), handle); handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path); _fsync_parent(path)


def epoch_seed_v3(seed: int, epoch: int) -> int: return int(sha256_payload({"protocol": PROTOCOL_VERSION, "seed": int(seed), "epoch": int(epoch)})[:16], 16) % (2**63 - 1)
def train_order_for_epoch_v3(seed: int, epoch: int, count: int) -> list[int]:
    generator = torch.Generator(device="cpu"); generator.manual_seed(epoch_seed_v3(seed, epoch)); return torch.randperm(count, generator=generator).tolist()
def train_order_sha256_v3(seed: int, epoch: int, count: int) -> str: return sha256_payload({"order": train_order_for_epoch_v3(seed, epoch, count)})
def verify_cache_digest_unchanged_v3() -> str:
    digest = compute_zinc_v4_root_digest(default_zinc_v4_cache_root())
    if digest != EXPECTED_CACHE_ROOT_DIGEST: raise RuntimeError("cache_identity_mismatch")
    return digest


def checkpoint_identity_sha256_v3(run_identity: Mapping[str, Any], epoch: int, next_epoch: int) -> str:
    return sha256_payload({
        "checkpoint_identity_schema_version": 1,
        "run_identity_sha256": run_identity["run_identity_sha256"],
        "protocol_sha256": run_identity.get("protocol_sha256"),
        "variant": run_identity["variant"],
        "seed": run_identity["seed"],
        "mode_scope": run_identity["mode_scope"],
        "epoch": int(epoch),
        "next_epoch": int(next_epoch),
    })


def completion_identity_sha256_v3(completion: Mapping[str, Any]) -> str:
    return sha256_payload({key: completion.get(key) for key in ("run_completion_schema_version", "status", "run_identity_sha256", "protocol_sha256", "checkpoint_identity_sha256", "variant", "seed", "best_epoch", "best_validation_mae")})


def validation_completion_identity_sha256_v1(completion: Mapping[str, Any]) -> str:
    return sha256_payload({
        key: completion.get(key)
        for key in (
            "validation_completion_schema_version",
            "status",
            "scope",
            "run_identity_sha256",
            "protocol_sha256",
            "checkpoint_identity_sha256",
            "variant",
            "seed",
            "best_epoch",
            "best_validation_mae",
            "epoch_history_row_count",
            "test_evaluation_count",
        )
    })


def expansion_test_completion_identity_sha256_v1(completion: Mapping[str, Any]) -> str:
    return sha256_payload({
        key: completion.get(key)
        for key in (
            "test_completion_schema_version",
            "status",
            "run_identity_sha256",
            "training_protocol_sha256",
            "test_protocol_sha256",
            "frozen_validation_summary_sha256",
            "test_execution_commit",
            "test_execution_tree",
            "test_execution_worktree_clean",
            "cache_root_content_digest",
            "cache_collection_integrity_sha256",
            "cache_structural_semantic_sha256",
            "adapter_identity_sha256",
            "feature_schema_sha256",
            "validation_completion_identity_sha256",
            "checkpoint_identity_sha256",
            "test_result_sha256",
            "test_once_receipt_sha256",
            "test_cost_report_sha256",
            "variant",
            "seed",
            "test_evaluation_count",
        )
    })


def checkpoint_payload_v3(*, run_identity: Mapping[str, Any], model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, next_epoch: int, best_validation_mae: float, best_epoch: int, epochs_without_improvement: int, epoch_history: Sequence[Mapping[str, Any]], train_order_sha256_by_epoch: Mapping[str, str], mode_scope: str, cuda_active: bool = False) -> dict[str, Any]:
    return {"checkpoint_schema_version": 3, "protocol_identity": run_identity.get("protocol_version", PROTOCOL_VERSION), "protocol_path": run_identity.get("protocol_path"), "protocol_sha256": run_identity.get("protocol_sha256"), "runtime_backend": run_identity.get("runtime_backend"), "checkpoint_identity_sha256": checkpoint_identity_sha256_v3(run_identity, epoch, next_epoch), "model_identity": run_identity["model_identity"], "training_identity": run_identity["training_identity"], "run_identity": dict(run_identity), "comparison_invariant_sha256": run_identity["comparison_invariant_sha256"], "implementation_commit": run_identity["implementation_commit"], "implementation_tree": run_identity["implementation_tree"], "implementation_worktree_clean": tracked_worktree_clean_v3(), "dataset_source_digest": DATASET_SOURCE_DIGEST, "feature_schema_sha256": FEATURE_SCHEMA_SHA256, "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256, "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY, "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST, "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256, "variant": run_identity["variant"], "seed": run_identity["seed"], "epoch": epoch, "next_epoch": next_epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "best_validation_mae": best_validation_mae, "best_epoch": best_epoch, "epochs_without_improvement": epochs_without_improvement, "epoch_history": list(epoch_history), "epoch_history_row_count": len(epoch_history), "train_order_sha256_by_epoch": dict(train_order_sha256_by_epoch), "rng_state": capture_rng_state_v3(cuda_active=cuda_active), "test_evaluation_count": 0, "mode_scope": mode_scope}


def validate_checkpoint_v3(path: str | Path, expected: Mapping[str, Any], *, required_scope: str = "production") -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    failures = []
    if payload.get("checkpoint_schema_version") != 3: failures.append("checkpoint_schema")
    found = payload.get("run_identity", {})
    for key in ("run_identity_sha256", "comparison_invariant_sha256", "seed", "variant", "implementation_commit", "implementation_tree", "dataset_source_digest", "feature_schema_sha256", "adapter_identity_sha256", "cache_root_content_digest", "cache_collection_integrity_sha256", "structural_semantic_sha256", "model_identity", "training_identity", "protocol_path", "protocol_sha256", "runtime_backend"):
        if found.get(key) != expected.get(key): failures.append(f"checkpoint_identity_{key}")
    for key in ("protocol_path", "protocol_sha256", "runtime_backend"):
        if expected.get(key) is not None and payload.get(key) != expected.get(key): failures.append(f"checkpoint_{key}")
    if expected.get("protocol_sha256") is not None:
        checkpoint_identity = checkpoint_identity_sha256_v3(expected, int(payload.get("epoch", -1)), int(payload.get("next_epoch", -1)))
        if payload.get("checkpoint_identity_sha256") != checkpoint_identity: failures.append("checkpoint_identity_sha256")
    if payload.get("mode_scope") != required_scope: failures.append("checkpoint_scope")
    if payload.get("test_evaluation_count") != 0: failures.append("checkpoint_test_count")
    if payload.get("next_epoch") != payload.get("epoch", 0) + 1: failures.append("checkpoint_next_epoch")
    if failures: raise ValueError(";".join(failures))
    return payload


def validate_test_receipt_v3(run_dir: str | Path, expected: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(run_dir); result_path = root / "test_result.json"; receipt_path = root / "test_once_receipt.json"
    if not result_path.exists() or not receipt_path.exists(): raise ValueError("missing_test_result_or_receipt")
    result = json.loads(result_path.read_text()); receipt = json.loads(receipt_path.read_text())
    failures = []
    if result.get("schema_version") != 3 or result.get("run_identity") != expected["run_identity_sha256"]: failures.append("test_result_identity")
    if result.get("test_evaluation_count") != 1 or result.get("test_graph_count") is None: failures.append("test_count")
    if any(result.get(key) is not False for key in ("used_for_checkpoint_selection", "used_for_early_stopping", "used_for_pilot_decision")): failures.append("test_selection_firewall")
    if receipt.get("run_identity") != expected["run_identity_sha256"] or receipt.get("test_result_sha256") != file_sha256_v3(result_path): failures.append("test_receipt_identity")
    if receipt.get("test_inference_invocation_count") != 1 or receipt.get("test_evaluation_count") != 1: failures.append("test_receipt_count")
    if failures: raise ValueError(";".join(failures))
    return {"result": result, "receipt": receipt}


REQUIRED_RESULT_FILES = ("run_config.json", "identity_manifest.json", "initialization_manifest.json", "epoch_history.csv", "best_checkpoint_manifest.json", "completion_candidate.json", "test_result.json", "test_once_receipt.json", "cost_report.json", "run_file_inventory.json", "run_completion.json")
def validate_run_file_inventory_v3(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir); inventory = json.loads((root / "run_file_inventory.json").read_text())
    failures = []
    by_name = {row["relative_path"]: row for row in inventory.get("files", [])}
    for name in REQUIRED_RESULT_FILES[:-2]:
        path = root / name
        if not path.exists(): failures.append(f"inventory_missing_{name}")
        elif name not in by_name or by_name[name].get("sha256") != file_sha256_v3(path): failures.append(f"inventory_hash_{name}")
    if failures: raise ValueError(";".join(failures))
    return inventory


def validate_run_completion_v3(run_dir: str | Path, expected: Mapping[str, Any] | None = None, *, checkpoint_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(run_dir); failures: list[str] = []
    def read(name: str) -> dict[str, Any]:
        try:
            value = json.loads((root / name).read_text()); return value if isinstance(value, dict) else {}
        except Exception: failures.append(f"malformed_or_missing_{name}"); return {}
    completion = read("run_completion.json")
    if completion.get("status") != "ok": failures.append("completion_status")
    if completion.get("run_completion_schema_version") != 3: failures.append("completion_schema")
    identity_manifest = read("identity_manifest.json"); run_config = read("run_config.json"); read("initialization_manifest.json")
    candidate = read("completion_candidate.json"); best_manifest = read("best_checkpoint_manifest.json"); cost = read("cost_report.json")
    identity = expected or identity_manifest.get("run_identity", {})
    if not identity or identity_manifest.get("run_identity_sha256") != identity.get("run_identity_sha256"): failures.append("run_identity")
    if completion.get("run_identity_sha256") != identity.get("run_identity_sha256"): failures.append("completion_identity")
    for key in ("protocol_path", "protocol_sha256", "runtime_backend", "implementation_commit", "implementation_tree"):
        if identity.get(key) is not None and completion.get(key) != identity.get(key): failures.append(f"completion_{key}")
    if run_config.get("variant") != identity.get("variant") or run_config.get("seed") != identity.get("seed"): failures.append("run_config_identity")
    if identity.get("protocol_sha256") is not None:
        for key in ("protocol_path", "protocol_sha256", "runtime_backend"):
            if run_config.get(key) != identity.get(key): failures.append(f"run_config_{key}")
    if candidate.get("candidate_schema_version") != 3 or candidate.get("validation_selection_frozen") is not True or candidate.get("test_data_accessed") is not False or candidate.get("test_evaluation_count") != 0: failures.append("completion_candidate")
    if candidate.get("best_checkpoint_sha256") != best_manifest.get("best_checkpoint_sha256"): failures.append("best_manifest_identity")
    if identity.get("protocol_sha256") is not None:
        if best_manifest.get("run_identity_sha256") != identity.get("run_identity_sha256"): failures.append("best_manifest_run_identity")
        if best_manifest.get("protocol_sha256") != identity.get("protocol_sha256"): failures.append("best_manifest_protocol_sha256")
        if completion.get("checkpoint_identity_sha256") != best_manifest.get("checkpoint_identity_sha256"): failures.append("completion_checkpoint_identity")
        completion_identity = completion_identity_sha256_v3(completion)
        if completion.get("completion_identity_sha256") != completion_identity: failures.append("completion_identity_sha256")
    try: validate_test_receipt_v3(root, identity)
    except Exception as exc: failures.extend(str(exc).split(";"))
    try: validate_run_file_inventory_v3(root)
    except Exception as exc: failures.extend(str(exc).split(";"))
    try:
        rows = list(csv.DictReader((root / "epoch_history.csv").open()))
        if not rows or any(int(row["train_graph_count"]) <= 0 or int(row["validation_graph_count"]) <= 0 for row in rows): failures.append("epoch_history")
        if completion.get("epoch_history_row_count") != len(rows): failures.append("epoch_history_count")
    except Exception: failures.append("epoch_history")
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir else Path(best_manifest.get("checkpoint_dir", ""))
    if ckpt_root:
        try:
            best = validate_checkpoint_v3(ckpt_root / "best.pt", identity, required_scope=identity.get("mode_scope", "production")); validate_checkpoint_v3(ckpt_root / "last.pt", identity, required_scope=identity.get("mode_scope", "production"))
            if file_sha256_v3(ckpt_root / "best.pt") != candidate.get("best_checkpoint_sha256"): failures.append("best_checkpoint_hash")
            if best.get("best_epoch") != candidate.get("best_epoch"): failures.append("best_checkpoint_epoch")
        except Exception as exc: failures.append("checkpoint_validation:" + str(exc))
    for field in ("cache_digest_unchanged", "activity_evidence_valid", "no_nonfinite_events"):
        if completion.get(field) is not True: failures.append(field)
    completion_path = root / "run_completion.json"
    if completion_path.exists():
        for name in REQUIRED_RESULT_FILES[:-1]:
            path = root / name
            if path.exists() and completion_path.stat().st_mtime_ns < path.stat().st_mtime_ns: failures.append("completion_not_written_last"); break
    return {"valid": not failures, "status": "valid" if not failures else "contract_violation", "failure_types": sorted(set(failures)), "completion": completion, "run_identity": identity, "cost_report": cost}


VALIDATION_INVENTORIED_RESULT_FILES = (
    "run_config.json",
    "identity_manifest.json",
    "initialization_manifest.json",
    "epoch_history.csv",
    "best_checkpoint_manifest.json",
    "validation_freeze.json",
    "cost_report.json",
)


def validate_validation_run_file_inventory_v1(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    inventory = json.loads((root / "run_file_inventory.json").read_text())
    failures = []
    by_name = {row["relative_path"]: row for row in inventory.get("files", [])}
    for name in VALIDATION_INVENTORIED_RESULT_FILES:
        path = root / name
        if not path.exists(): failures.append(f"inventory_missing_{name}")
        elif name not in by_name or by_name[name].get("sha256") != file_sha256_v3(path): failures.append(f"inventory_hash_{name}")
    for name in ("best.pt", "last.pt"):
        key = f"checkpoint/{name}"
        if key not in by_name: failures.append(f"inventory_missing_{key}")
    if failures: raise ValueError(";".join(failures))
    return inventory


def validate_validation_completion_v1(
    run_dir: str | Path,
    expected: Mapping[str, Any] | None = None,
    *,
    checkpoint_dir: str | Path | None = None,
    allow_test_artifacts: bool = False,
) -> dict[str, Any]:
    root = Path(run_dir)
    failures: list[str] = []

    def read(name: str) -> dict[str, Any]:
        try:
            value = json.loads((root / name).read_text())
            return value if isinstance(value, dict) else {}
        except Exception:
            failures.append(f"malformed_or_missing_{name}")
            return {}

    completion = read("validation_completion.json")
    identity_manifest = read("identity_manifest.json")
    run_config = read("run_config.json")
    read("initialization_manifest.json")
    freeze = read("validation_freeze.json")
    best_manifest = read("best_checkpoint_manifest.json")
    cost = read("cost_report.json")
    identity = expected or identity_manifest.get("run_identity", {})
    if completion.get("status") != "ok": failures.append("validation_completion_status")
    if completion.get("validation_completion_schema_version") != 1: failures.append("validation_completion_schema")
    if completion.get("validation_only") is not True: failures.append("validation_only")
    if completion.get("test_evaluation_count") != 0 or completion.get("test_data_accessed") is not False: failures.append("test_firewall")
    if completion.get("test_once_deferred_until_manual_confirmation") is not True: failures.append("test_once_not_deferred")
    if not identity or identity_manifest.get("run_identity_sha256") != identity.get("run_identity_sha256"): failures.append("run_identity")
    if completion.get("run_identity_sha256") != identity.get("run_identity_sha256"): failures.append("validation_completion_identity")
    if completion.get("scope") != identity.get("mode_scope"): failures.append("validation_completion_scope")
    if completion.get("variant") != identity.get("variant") or completion.get("seed") != identity.get("seed"): failures.append("validation_completion_variant_seed")
    for key in ("protocol_path", "protocol_sha256", "runtime_backend", "implementation_commit", "implementation_tree"):
        if identity.get(key) is not None and completion.get(key) != identity.get(key): failures.append(f"validation_completion_{key}")
    if run_config.get("variant") != identity.get("variant") or run_config.get("seed") != identity.get("seed"): failures.append("run_config_identity")
    run_config_training = {
        "batch_size": TRAINING_PROFILE["batch_size"],
        "max_epochs": TRAINING_PROFILE["max_epochs"],
        "patience": TRAINING_PROFILE["patience"],
        "mode_scope": identity.get("mode_scope"),
    }
    if any(run_config.get(key) != value for key, value in run_config_training.items()): failures.append("run_config_training")
    for key in ("protocol_path", "protocol_sha256", "runtime_backend"):
        if identity.get(key) is not None and run_config.get(key) != identity.get(key): failures.append(f"run_config_{key}")
    freeze_checks = {
        "validation_freeze_schema_version": 1,
        "run_identity_sha256": identity.get("run_identity_sha256"),
        "validation_selection_frozen": True,
        "test_data_accessed": False,
        "test_evaluation_count": 0,
        "test_once_deferred_until_manual_confirmation": True,
    }
    if any(freeze.get(key) != value for key, value in freeze_checks.items()): failures.append("validation_freeze")
    try:
        rows = list(csv.DictReader((root / "epoch_history.csv").open()))
        if not rows or any(int(row["train_graph_count"]) <= 0 or int(row["validation_graph_count"]) <= 0 for row in rows): failures.append("epoch_history")
        values = [(int(row["epoch"]), float(row["validation_mae"])) for row in rows]
        if any(not np.isfinite(value) for _, value in values): failures.append("epoch_history_nonfinite")
        history_best_epoch, history_best_value = min(values, key=lambda row: (row[1], row[0]))
        if completion.get("epoch_history_row_count") != len(rows): failures.append("epoch_history_count")
        if completion.get("best_epoch") != history_best_epoch or not np.isclose(float(completion.get("best_validation_mae", np.nan)), history_best_value, rtol=0.0, atol=1e-12): failures.append("best_validation_history")
        if freeze.get("best_epoch") != history_best_epoch or not np.isclose(float(freeze.get("best_validation_mae", np.nan)), history_best_value, rtol=0.0, atol=1e-12): failures.append("validation_freeze_best")
    except Exception:
        rows = []
        failures.append("epoch_history")
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir else Path(best_manifest.get("checkpoint_dir", ""))
    if ckpt_root:
        try:
            best = validate_checkpoint_v3(ckpt_root / "best.pt", identity, required_scope=identity.get("mode_scope", EXPANSION_MODE_SCOPE))
            validate_checkpoint_v3(ckpt_root / "last.pt", identity, required_scope=identity.get("mode_scope", EXPANSION_MODE_SCOPE))
            best_sha = file_sha256_v3(ckpt_root / "best.pt")
            manifest_checks = {
                "schema_version": 3,
                "run_identity_sha256": identity.get("run_identity_sha256"),
                "protocol_sha256": identity.get("protocol_sha256"),
                "checkpoint_identity_sha256": best.get("checkpoint_identity_sha256"),
                "best_checkpoint_sha256": best_sha,
                "best_epoch": best.get("best_epoch"),
                "best_validation_mae": best.get("best_validation_mae"),
            }
            if any(best_manifest.get(key) != value for key, value in manifest_checks.items()): failures.append("best_checkpoint_manifest")
            if freeze.get("best_checkpoint_sha256") != best_sha: failures.append("validation_freeze_checkpoint")
            if completion.get("checkpoint_identity_sha256") != best.get("checkpoint_identity_sha256"): failures.append("validation_completion_checkpoint_identity")
        except Exception as exc:
            failures.append("checkpoint_validation:" + str(exc))
    try:
        validate_validation_run_file_inventory_v1(root)
    except Exception as exc:
        failures.extend(str(exc).split(";"))
    expected_completion_identity = validation_completion_identity_sha256_v1(completion)
    if completion.get("validation_completion_identity_sha256") != expected_completion_identity: failures.append("validation_completion_identity_sha256")
    for field in ("cache_digest_unchanged", "activity_evidence_valid", "no_nonfinite_events"):
        if completion.get(field) is not True: failures.append(field)
    if not allow_test_artifacts and (
        (root / "test_result.json").exists()
        or (root / "test_once_receipt.json").exists()
        or (root / "test_inference_started.json").exists()
        or (root / "test_cost_report.json").exists()
        or (root / "test_completion.json").exists()
    ):
        failures.append("test_artifact_present")
    completion_path = root / "validation_completion.json"
    if completion_path.exists():
        for name in (*VALIDATION_INVENTORIED_RESULT_FILES, "run_file_inventory.json"):
            path = root / name
            if path.exists() and completion_path.stat().st_mtime_ns < path.stat().st_mtime_ns:
                failures.append("validation_completion_not_written_last")
                break
        if ckpt_root:
            for name in ("best.pt", "last.pt"):
                path = ckpt_root / name
                if path.exists() and completion_path.stat().st_mtime_ns < path.stat().st_mtime_ns:
                    failures.append("validation_completion_not_written_last")
                    break
    return {
        "valid": not failures,
        "status": "valid" if not failures else "contract_violation",
        "failure_types": sorted(set(failures)),
        "completion": completion,
        "run_identity": identity,
        "cost_report": cost,
    }


def validate_expansion_test_completion_v1(
    run_dir: str | Path,
    expected: Mapping[str, Any],
    *,
    checkpoint_dir: str | Path,
    expected_test_protocol_sha256: str | None = None,
    expected_frozen_validation_sha256: str | None = None,
    expected_test_execution_commit: str | None = None,
    expected_test_execution_tree: str | None = None,
) -> dict[str, Any]:
    root = Path(run_dir)
    failures: list[str] = []

    def read(name: str) -> dict[str, Any]:
        try:
            value = json.loads((root / name).read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except Exception:
            failures.append(f"malformed_or_missing_{name}")
            return {}

    completion = read("test_completion.json")
    validation_report = validate_validation_completion_v1(
        root,
        expected,
        checkpoint_dir=checkpoint_dir,
        allow_test_artifacts=True,
    )
    if not validation_report["valid"]:
        failures.extend(f"validation_stage:{item}" for item in validation_report["failure_types"])
    try:
        receipt_report = validate_test_receipt_v3(root, expected)
    except Exception as exc:
        receipt_report = {}
        failures.extend(str(exc).split(";"))
    result_path = root / "test_result.json"
    receipt_path = root / "test_once_receipt.json"
    cost_path = root / "test_cost_report.json"
    started_path = root / "test_inference_started.json"
    started = read("test_inference_started.json")
    cost = read("test_cost_report.json")
    required = {
        "test_completion_schema_version": 1,
        "status": "ok",
        "run_identity_sha256": expected.get("run_identity_sha256"),
        "training_protocol_sha256": expected.get("protocol_sha256"),
        "checkpoint_identity_sha256": validation_report.get("completion", {}).get("checkpoint_identity_sha256"),
        "variant": expected.get("variant"),
        "seed": expected.get("seed"),
        "test_evaluation_count": 1,
        "validation_decision_frozen_before_test": True,
        "used_for_checkpoint_selection": False,
        "used_for_early_stopping": False,
        "used_for_validation_decision": False,
        "test_execution_worktree_clean": True,
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "cache_structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
    }
    mismatches = [key for key, value in required.items() if completion.get(key) != value]
    if mismatches:
        failures.extend(f"test_completion_{key}" for key in mismatches)
    if completion.get("validation_completion_identity_sha256") != validation_report.get("completion", {}).get(
        "validation_completion_identity_sha256"
    ):
        failures.append("test_completion_validation_identity")
    if len(str(completion.get("test_protocol_sha256", ""))) != 64:
        failures.append("test_completion_protocol_sha256")
    if len(str(completion.get("frozen_validation_summary_sha256", ""))) != 64:
        failures.append("test_completion_frozen_validation_sha256")
    if expected_test_protocol_sha256 is not None and completion.get("test_protocol_sha256") != expected_test_protocol_sha256:
        failures.append("test_completion_expected_protocol_sha256")
    if expected_frozen_validation_sha256 is not None and completion.get("frozen_validation_summary_sha256") != expected_frozen_validation_sha256:
        failures.append("test_completion_expected_frozen_validation_sha256")
    if expected_test_execution_commit is not None and completion.get("test_execution_commit") != expected_test_execution_commit:
        failures.append("test_completion_expected_execution_commit")
    if expected_test_execution_tree is not None and completion.get("test_execution_tree") != expected_test_execution_tree:
        failures.append("test_completion_expected_execution_tree")
    if len(str(completion.get("test_execution_commit", ""))) != 40 or len(str(completion.get("test_execution_tree", ""))) != 40:
        failures.append("test_completion_execution_source")
    if result_path.exists() and completion.get("test_result_sha256") != file_sha256_v3(result_path):
        failures.append("test_completion_result_sha256")
    if receipt_path.exists() and completion.get("test_once_receipt_sha256") != file_sha256_v3(receipt_path):
        failures.append("test_completion_receipt_sha256")
    if cost_path.exists() and completion.get("test_cost_report_sha256") != file_sha256_v3(cost_path):
        failures.append("test_completion_cost_sha256")
    if started.get("run_identity_sha256") != expected.get("run_identity_sha256"):
        failures.append("test_inference_started_identity")
    if started.get("test_inference_invocation_count") != 1:
        failures.append("test_inference_started_count")
    lineage_protocol = completion.get("test_protocol_sha256")
    lineage_frozen = completion.get("frozen_validation_summary_sha256")
    artifact_identity = {
        "test_protocol_sha256": lineage_protocol,
        "frozen_validation_summary_sha256": lineage_frozen,
        "test_execution_commit": completion.get("test_execution_commit"),
        "test_execution_tree": completion.get("test_execution_tree"),
        "test_execution_worktree_clean": True,
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "cache_structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
    }
    if any(started.get(key) != value for key, value in artifact_identity.items()):
        failures.append("test_inference_started_lineage")
    if receipt_report:
        result = receipt_report["result"]
        receipt = receipt_report["receipt"]
        if result.get("test_evaluation_count") != 1:
            failures.append("test_result_count")
        if receipt.get("test_inference_invocation_count") != 1:
            failures.append("test_receipt_invocation_count")
        if any(result.get(key) != value for key, value in artifact_identity.items()):
            failures.append("test_result_lineage")
        if any(receipt.get(key) != value for key, value in artifact_identity.items()):
            failures.append("test_receipt_lineage")
    cost_checks = {
        "test_cost_schema_version": 1,
        "run_identity_sha256": expected.get("run_identity_sha256"),
        "test_protocol_sha256": lineage_protocol,
        "test_graph_count": completion.get("test_graph_count"),
        **artifact_identity,
    }
    if any(cost.get(key) != value for key, value in cost_checks.items()):
        failures.append("test_cost_identity")
    for key in (
        "test_preload_wall_time_sec",
        "test_structure_preload_time_sec",
        "test_inference_wall_time_sec",
        "test_graphs_per_second",
        "peak_cpu_rss_kb",
        "test_preload_peak_rss_kb",
        "peak_gpu_memory_bytes",
    ):
        try:
            if not np.isfinite(float(cost[key])) or float(cost[key]) < 0.0:
                failures.append(f"test_cost_{key}")
        except Exception:
            failures.append(f"test_cost_{key}")
    expected_identity = expansion_test_completion_identity_sha256_v1(completion)
    if completion.get("test_completion_identity_sha256") != expected_identity:
        failures.append("test_completion_identity_sha256")
    completion_path = root / "test_completion.json"
    if completion_path.exists():
        for path in (result_path, receipt_path, cost_path, started_path):
            if path.exists() and completion_path.stat().st_mtime_ns < path.stat().st_mtime_ns:
                failures.append("test_completion_not_written_last")
                break
    return {
        "valid": not failures,
        "status": "valid" if not failures else "contract_violation",
        "failure_types": sorted(set(failures)),
        "completion": completion,
        "validation": validation_report,
        "receipt": receipt_report,
        "test_cost": cost,
    }


def classify_existing_run_v3(run_dir: str | Path, checkpoint_dir: str | Path, log_dir: str | Path, expected: Mapping[str, Any]) -> dict[str, Any]:
    run = Path(run_dir); ckpt = Path(checkpoint_dir); log = Path(log_dir)
    all_paths = [run, ckpt, log]
    existing_files = [p for root in all_paths if root.exists() for p in root.rglob("*") if p.is_file()]
    if not existing_files: return {"state": "absent", "failures": []}
    test_evidence_exists = any(
        (run / name).exists()
        for name in (
            "test_inference_started.json",
            "test_result.json",
            "test_once_receipt.json",
            "test_cost_report.json",
            "test_completion.json",
        )
    )
    if (run / "run_completion.json").exists():
        report = validate_run_completion_v3(run, expected, checkpoint_dir=ckpt)
        if report["valid"]: return {"state": "valid_completed", "failures": [], "validation": report}
        if test_evidence_exists: return {"state": "post_test_incomplete_nonresumable", "failures": report["failure_types"], "validation": report}
        return {"state": "corrupt", "failures": report["failure_types"], "validation": report}
    if (run / "validation_completion.json").exists():
        if (run / "test_completion.json").exists():
            report = validate_expansion_test_completion_v1(run, expected, checkpoint_dir=ckpt)
            if report["valid"]:
                return {"state": "valid_test_completed", "failures": [], "validation": report}
            return {"state": "post_test_incomplete_nonresumable", "failures": report["failure_types"], "validation": report}
        if test_evidence_exists: return {"state": "post_test_incomplete_nonresumable", "failures": ["test_evidence_after_validation_completion_without_final_completion"]}
        report = validate_validation_completion_v1(run, expected, checkpoint_dir=ckpt)
        if report["valid"]: return {"state": "valid_validation_completed", "failures": [], "validation": report}
        return {"state": "corrupt", "failures": report["failure_types"], "validation": report}
    if test_evidence_exists:
        return {"state": "post_test_incomplete_nonresumable", "failures": ["test_evidence_without_valid_completion"]}
    last = ckpt / "last.pt"
    if last.exists():
        try: validate_checkpoint_v3(last, expected, required_scope=expected.get("mode_scope", "production")); return {"state": "resumable_incomplete", "failures": []}
        except ValueError as exc:
            state = "identity_mismatch" if "identity" in str(exc) or "scope" in str(exc) else "corrupt"; return {"state": state, "failures": str(exc).split(";")}
    return {"state": "partial_nonresumable", "failures": ["missing_valid_last_checkpoint"]}
