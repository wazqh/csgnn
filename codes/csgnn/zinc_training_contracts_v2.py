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
from .zinc_structural_cache_v4 import SELECTED_K, SELECTED_R, compute_zinc_v4_root_digest, default_zinc_v4_cache_root


PILOT_VARIANTS = ("base_gine", "hop_gine_geodesic", "cc_witness_gine", "full_csgnn_geodesic_cc")
PRESENTATION_ALIASES = {
    "base_gine": "Base GINE",
    "hop_gine_geodesic": "CSGNN-P",
    "cc_witness_gine": "CSGNN-C",
    "full_csgnn_geodesic_cc": "CSGNN-Full",
}
PILOT_SEEDS = (0, 1, 2)
PROTOCOL_VERSION = "csgnn_zinc_pilot_protocol_v2"
EXPECTED_CACHE_ROOT_DIGEST = "d0147d285a458653dbd1c044096c8c168d8383357655cc8e63f07b1f8c4b0f47"
EXPECTED_COLLECTION_INTEGRITY = "f4621e37ac119e22c65ec31f22ee5a09b58c55d905a2a1ce78f55f55b01b859f"
STRUCTURAL_SEMANTIC_SHA256 = "c1c6f25961fdc7059e13b31a2616b6fe282e064a493a500f7e369880063e6bb4"
FEATURE_SCHEMA_SHA256 = "a98c5456f9b89aa488e930949ada79f248eeb317441b1de6d255f0b80404a4db"
ADAPTER_IDENTITY_SHA256 = "a6a608b8f9d3b43fbaab362096c3b20a20989bc51cea8b30586a22501a296c33"

MODEL_PROFILE = {
    "hidden_dim": 64,
    "num_layers": 4,
    "K": 4,
    "R": 6,
    "dropout": 0.0,
    "readout": "sum",
    "path_gate_init": 0.1,
    "cycle_gate_init": 0.1,
    "prediction_head": [64, 64, 1],
    "prediction_head_activation": "GELU",
}
TRAINING_PROFILE = {
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "loss": "L1",
    "batch_size": 128,
    "max_epochs": 300,
    "early_stopping_patience": 50,
    "early_stopping_min_delta": 0.0,
    "gradient_clip_norm": 5.0,
    "scheduler": "none",
    "dtype": "float32",
    "AMP": False,
    "target_normalization": "none",
    "num_workers": 0,
    "pin_memory": False,
    "train_shuffle": True,
    "validation_shuffle": False,
    "test_shuffle": False,
}


@dataclass(frozen=True)
class ZINCPilotProtocolV2:
    protocol_version: str
    variants: tuple[str, ...]
    seeds: tuple[int, ...]
    run_count: int


@dataclass(frozen=True)
class ZINCModelIdentityV2:
    variant: str
    payload: Mapping[str, Any]
    sha256: str


@dataclass(frozen=True)
class ZINCTrainingIdentityV2:
    payload: Mapping[str, Any]
    sha256: str


@dataclass(frozen=True)
class ZINCRunIdentityV2:
    variant: str
    seed: int
    execution_mode: str
    payload: Mapping[str, Any]
    sha256: str


@dataclass(frozen=True)
class ZINCComparisonIdentityV2:
    seed: int
    payload: Mapping[str, Any]
    sha256: str


@dataclass(frozen=True)
class ZINCCheckpointIdentityV2:
    path: Path
    run_identity_sha256: str
    epoch: int
    test_evaluation_count: int


@dataclass(frozen=True)
class ZINCRunCompletionV2:
    path: Path
    status: str
    run_identity_sha256: str
    written_last: bool


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def file_sha256_v2(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value_v2(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=repo_root(), text=True).strip()
    except Exception:
        return "unknown"


def tracked_worktree_clean_v2() -> bool:
    return git_value_v2("status", "--short") == ""


def load_zinc_pilot_protocol_v2(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("v2 protocol must be a mapping")
    return payload


def validate_zinc_pilot_protocol_v2(protocol: Mapping[str, Any]) -> ZINCPilotProtocolV2:
    errors: list[str] = []
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        errors.append("protocol_version mismatch")
    if protocol.get("production_training_path_required") is not True:
        errors.append("production training path is not required")
    for key in ("best_checkpoint_selection_required", "test_once_required", "blocked_decision_states_required", "strict_resume_policy_required", "run_completion_written_last"):
        if protocol.get(key) is not True:
            errors.append(f"{key} must be true")
    variants = tuple(protocol.get("variant_contract", {}).get("variants", ()))
    seeds = tuple(int(seed) for seed in protocol.get("comparison_contract", {}).get("seeds", ()))
    if variants != PILOT_VARIANTS:
        errors.append("variant matrix mismatch")
    if seeds != PILOT_SEEDS:
        errors.append("seed matrix mismatch")
    if int(protocol.get("comparison_contract", {}).get("run_count", -1)) != 12:
        errors.append("run_count mismatch")
    model = protocol.get("model_contract", {})
    for key, value in MODEL_PROFILE.items():
        if model.get(key) != value:
            errors.append(f"model profile mismatch: {key}")
    training = protocol.get("training_contract", {})
    for key, value in TRAINING_PROFILE.items():
        if training.get(key) != value:
            errors.append(f"training profile mismatch: {key}")
    if errors:
        raise ValueError("; ".join(errors))
    return ZINCPilotProtocolV2(PROTOCOL_VERSION, variants, seeds, 12)


def canonical_model_identity_v2(variant: str) -> dict[str, Any]:
    if variant not in PILOT_VARIANTS:
        raise ValueError("variant is not in v2 pilot matrix")
    payload = {
        "identity_schema_version": 2,
        "protocol_version": PROTOCOL_VERSION,
        "dataset_id": DATASET_ID,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
        "neural_core_identity": "csgnn_witness_incidence_neural_core",
        "prediction_head_identity": "linear_64_gelu_linear_1_shared",
        "variant": variant,
        **MODEL_PROFILE,
    }
    payload["model_identity_sha256"] = sha256_payload(payload)
    return payload


def canonical_training_identity_v2() -> dict[str, Any]:
    payload = {"identity_schema_version": 2, "protocol_version": PROTOCOL_VERSION, **TRAINING_PROFILE}
    payload["training_identity_sha256"] = sha256_payload(payload)
    return payload


def canonical_comparison_identity_v2(seed: int) -> dict[str, Any]:
    payload = {
        "identity_schema_version": 2,
        "protocol_version": PROTOCOL_VERSION,
        "dataset_id": DATASET_ID,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": dict(SPLIT_COUNTS),
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "model_profile_without_variant": MODEL_PROFILE,
        "training_profile": TRAINING_PROFILE,
        "seed": int(seed),
    }
    payload["comparison_invariant_sha256"] = sha256_payload(payload)
    return payload


def canonical_run_identity_v2(variant: str, seed: int, execution_mode: str = "pilot_train") -> dict[str, Any]:
    payload = {
        "identity_schema_version": 2,
        "protocol_version": PROTOCOL_VERSION,
        "model_identity": canonical_model_identity_v2(variant),
        "training_identity": canonical_training_identity_v2(),
        "dataset_id": DATASET_ID,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": dict(SPLIT_COUNTS),
        "cache_root": str(default_zinc_v4_cache_root()),
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
        "variant": variant,
        "seed": int(seed),
        "execution_mode": execution_mode,
        "source_git_commit": git_value_v2("rev-parse", "HEAD"),
        "source_git_tree": git_value_v2("rev-parse", "HEAD^{tree}"),
        "source_worktree_clean": tracked_worktree_clean_v2(),
        "comparison_invariant_hash": comparison_invariant_sha256_v2(seed),
    }
    payload["run_identity_sha256"] = sha256_payload(payload)
    return payload


def model_identity_sha256_v2(variant: str) -> str:
    return canonical_model_identity_v2(variant)["model_identity_sha256"]


def training_identity_sha256_v2() -> str:
    return canonical_training_identity_v2()["training_identity_sha256"]


def run_identity_sha256_v2(variant: str, seed: int, execution_mode: str = "pilot_train") -> str:
    return canonical_run_identity_v2(variant, seed, execution_mode)["run_identity_sha256"]


def comparison_invariant_sha256_v2(seed: int) -> str:
    return canonical_comparison_identity_v2(seed)["comparison_invariant_sha256"]


def _fsync_parent(path: Path) -> None:
    fd = os.open(str(path.parent), os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json_write_v2(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_parent(path)


def atomic_csv_write_v2(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_parent(path)


def atomic_torch_save_v2(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        torch.save(dict(payload), handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_parent(path)


def set_determinism_v2(seed: int, *, cuda: bool = False) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", str(int(seed)))
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if cuda:
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True, warn_only=False)


def train_order_for_epoch_v2(seed: int, epoch: int, count: int) -> list[int]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 1_000_003 + int(epoch) * 9_176 + 41)
    return torch.randperm(int(count), generator=generator).tolist()


def train_order_sha256_v2(seed: int, epoch: int, count: int) -> str:
    return sha256_payload({"seed": int(seed), "epoch": int(epoch), "order": train_order_for_epoch_v2(seed, epoch, count)})


def verify_cache_digest_unchanged_v2() -> str:
    digest = compute_zinc_v4_root_digest(default_zinc_v4_cache_root())
    if digest != EXPECTED_CACHE_ROOT_DIGEST:
        raise RuntimeError(f"cache root digest mismatch: {digest}")
    return digest


def checkpoint_payload_v2(
    *,
    run_identity_payload: Mapping[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_validation_mae: float,
    best_epoch: int,
    epochs_without_improvement: int,
    epoch_history_row_count: int,
    train_order_sha256_by_epoch: Mapping[str, str],
    test_evaluation_count: int = 0,
    cuda_rng_state: Any = None,
) -> dict[str, Any]:
    return {
        "checkpoint_schema_version": 2,
        "protocol_identity": PROTOCOL_VERSION,
        "model_identity": run_identity_payload["model_identity"],
        "training_identity": run_identity_payload["training_identity"],
        "run_identity": dict(run_identity_payload),
        "comparison_invariant_hash": run_identity_payload["comparison_invariant_hash"],
        "source_git_commit": run_identity_payload["source_git_commit"],
        "source_git_tree": run_identity_payload["source_git_tree"],
        "source_worktree_clean": run_identity_payload["source_worktree_clean"],
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "variant": run_identity_payload["variant"],
        "seed": int(run_identity_payload["seed"]),
        "epoch": int(epoch),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_validation_mae": float(best_validation_mae),
        "best_epoch": int(best_epoch),
        "epochs_without_improvement": int(epochs_without_improvement),
        "epoch_history_row_count": int(epoch_history_row_count),
        "train_order_sha256_by_epoch": dict(train_order_sha256_by_epoch),
        "python_rng_state": repr(random.getstate()),
        "numpy_rng_state": np.random.get_state()[1].tolist(),
        "torch_cpu_rng_state": torch.get_rng_state().tolist(),
        "torch_cuda_rng_state": cuda_rng_state,
        "test_evaluation_count": int(test_evaluation_count),
    }


def validate_checkpoint_v2(path: str | Path, expected_run_identity: Mapping[str, Any], *, allow_smoke: bool = False) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("checkpoint_schema_version") != 2:
        raise ValueError("checkpoint schema mismatch")
    found = payload.get("run_identity", {})
    for key in ("run_identity_sha256", "comparison_invariant_hash", "seed", "variant", "source_git_commit", "source_git_tree"):
        if found.get(key) != expected_run_identity.get(key):
            raise ValueError(f"checkpoint identity mismatch: {key}")
    if found.get("execution_mode") in {"cpu_smoke", "contract_smoke"} and not allow_smoke:
        raise ValueError("smoke checkpoint cannot resume pilot")
    if payload.get("test_evaluation_count") not in {0, 1}:
        raise ValueError("invalid test_evaluation_count")
    return payload


def inventory_completed_run_v2(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    rows = []
    for path in sorted(p for p in root.glob("*") if p.is_file()):
        stat = path.stat()
        rows.append({"relative_path": path.name, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": file_sha256_v2(path)})
    return {"inventory_schema_version": 2, "files": rows, "file_count": len(rows)}


def validate_run_completion_v2(run_dir: str | Path, expected_run_identity: Mapping[str, Any] | None = None) -> dict[str, Any]:
    root = Path(run_dir)
    path = root / "run_completion.json"
    if not path.exists():
        raise FileNotFoundError(f"missing run completion: {path}")
    completion = json.loads(path.read_text(encoding="utf-8"))
    if completion.get("run_completion_schema_version") != 2:
        raise ValueError("run completion schema mismatch")
    if expected_run_identity and completion.get("run_identity_sha256") != expected_run_identity.get("run_identity_sha256"):
        raise ValueError("run completion identity mismatch")
    inventory_path = root / "run_file_inventory.json"
    if not inventory_path.exists():
        raise ValueError("missing run file inventory")
    if completion.get("status") == "ok":
        required = {"run_config.json", "identity_manifest.json", "initialization_manifest.json", "epoch_history.csv", "best_checkpoint_manifest.json", "test_result.json", "cost_report.json", "run_file_inventory.json", "run_completion.json"}
        missing = sorted(required - {p.name for p in root.glob("*") if p.is_file()})
        if missing:
            raise ValueError(f"complete run missing files: {missing}")
        if path.stat().st_mtime_ns < inventory_path.stat().st_mtime_ns:
            raise ValueError("run completion was not written last")
    return completion
