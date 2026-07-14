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

from .neural_csgnn_v1 import parameter_count_report
from .structural_compiler_v4 import sha256_payload
from .zinc_neural_adapter_v2 import DATASET_ID, DATASET_SOURCE_DIGEST
from .zinc_structural_cache_v4 import SELECTED_K, SELECTED_R, compute_zinc_v4_root_digest, default_zinc_v4_cache_root


PILOT_VARIANTS = ("base_gine", "hop_gine_geodesic", "cc_witness_gine", "full_csgnn_geodesic_cc")
PRESENTATION_ALIASES = {
    "base_gine": "Base GINE",
    "hop_gine_geodesic": "CSGNN-P",
    "cc_witness_gine": "CSGNN-C",
    "full_csgnn_geodesic_cc": "CSGNN-Full",
}
PILOT_SEEDS = (0, 1, 2)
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
    "base_activation": "GELU",
    "base_normalization": "LayerNorm",
    "base_residual": True,
    "path_gate_initialization": 0.1,
    "cycle_gate_initialization": 0.1,
    "prediction_head": [64, 64, 1],
    "lstm": False,
}
TRAINING_PROFILE = {
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "loss": "mean_absolute_error",
    "batch_size": 128,
    "max_epochs": 300,
    "early_stopping_patience": 50,
    "early_stopping_min_delta": 0.0,
    "gradient_clip_norm": 5.0,
    "scheduler": "none",
    "dtype": "float32",
    "amp": "disabled",
    "train_shuffle": True,
    "validation_shuffle": False,
    "test_shuffle": False,
    "num_workers": 0,
    "pin_memory": False,
    "target_normalization": "none",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=repo_root(), text=True).strip()
    except Exception:
        return "unknown"


def tracked_worktree_clean() -> bool:
    return git_value("status", "--short") == ""


def set_determinism(seed: int, *, cuda: bool = False) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", str(int(seed)))
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if cuda:
        torch.cuda.manual_seed_all(int(seed))
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def hash_state_dict(state: Mapping[str, torch.Tensor]) -> str:
    payload = {key: value.detach().cpu().numpy().tolist() for key, value in sorted(state.items())}
    return sha256_payload(payload)


def module_hash(module: torch.nn.Module) -> str:
    return hash_state_dict(module.state_dict())


def common_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    keep: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("node_encoder.") or name.startswith("edge_encoder.") or name.startswith("regression_head.") or ".base." in name:
            keep[name] = tensor.detach().cpu().clone()
    return keep


def variant_specific_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    common = set(common_state_dict(model))
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items() if name not in common}


def copy_common_state_(target: torch.nn.Module, source_state: Mapping[str, torch.Tensor]) -> None:
    state = target.state_dict()
    for key, value in source_state.items():
        if key not in state:
            raise ValueError(f"missing common state key: {key}")
        state[key].copy_(value)
    target.load_state_dict(state)


def initialization_manifest_for_models(models: Mapping[str, torch.nn.Module], *, seed: int) -> dict[str, Any]:
    common_hashes = {variant: hash_state_dict(common_state_dict(model)) for variant, model in models.items()}
    if len(set(common_hashes.values())) != 1:
        raise ValueError("common module initialization mismatch")
    return {
        "initialization_schema_version": 1,
        "seed": int(seed),
        "common_initialization_hash": next(iter(common_hashes.values())),
        "common_initialization_hash_by_variant": common_hashes,
        "variant_specific_initialization_hash": {
            variant: hash_state_dict(variant_specific_state_dict(model)) for variant, model in models.items()
        },
        "full_model_initialization_hash": {variant: module_hash(model) for variant, model in models.items()},
        "parameter_counts": {variant: parameter_count_report(model) for variant, model in models.items()},
    }


def model_identity(variant: str) -> dict[str, Any]:
    payload = {
        "identity_schema_version": 1,
        "feature_encoder_identity": FEATURE_SCHEMA_SHA256,
        "adapter_identity": ADAPTER_IDENTITY_SHA256,
        "neural_core_identity": "csgnn_witness_incidence_neural_core",
        "prediction_head_identity": "linear_64_gelu_linear_1_shared",
        "variant": variant,
        "hidden_dim": MODEL_PROFILE["hidden_dim"],
        "layers": MODEL_PROFILE["num_layers"],
        "K": SELECTED_K,
        "R": SELECTED_R,
    }
    payload["model_identity_hash"] = sha256_payload(payload)
    return payload


def training_identity() -> dict[str, Any]:
    payload = {"identity_schema_version": 1, **TRAINING_PROFILE}
    payload["training_identity_hash"] = sha256_payload(payload)
    return payload


def comparison_invariant_hash(seed: int) -> str:
    return sha256_payload(
        {
            "dataset_id": DATASET_ID,
            "dataset_source_digest": DATASET_SOURCE_DIGEST,
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
            "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
            "model_profile_without_variant": MODEL_PROFILE,
            "training_profile": TRAINING_PROFILE,
            "seed": int(seed),
        }
    )


def run_identity(variant: str, seed: int, execution_mode: str) -> dict[str, Any]:
    payload = {
        "identity_schema_version": 1,
        "model_identity": model_identity(variant),
        "training_identity": training_identity(),
        "dataset_id": DATASET_ID,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "cache_root": str(default_zinc_v4_cache_root()),
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "seed": int(seed),
        "execution_mode": execution_mode,
        "source_git_commit": git_value("rev-parse", "HEAD"),
        "source_git_tree": git_value("rev-parse", "HEAD^{tree}"),
        "comparison_invariant_hash": comparison_invariant_hash(seed),
    }
    payload["run_identity_hash"] = sha256_payload(payload)
    return payload


def verify_cache_digest_unchanged() -> str:
    digest = compute_zinc_v4_root_digest(default_zinc_v4_cache_root())
    if digest != EXPECTED_CACHE_ROOT_DIGEST:
        raise RuntimeError(f"cache root digest mismatch: {digest}")
    return digest


def checkpoint_payload(
    *,
    run_identity_payload: Mapping[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_validation_mae: float,
    best_epoch: int,
    epochs_without_improvement: int,
) -> dict[str, Any]:
    return {
        "checkpoint_schema_version": 1,
        "run_identity": dict(run_identity_payload),
        "model_identity": run_identity_payload["model_identity"],
        "training_identity": run_identity_payload["training_identity"],
        "comparison_invariant_hash": run_identity_payload["comparison_invariant_hash"],
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "variant": run_identity_payload["model_identity"]["variant"],
        "seed": int(run_identity_payload["seed"]),
        "epoch": int(epoch),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_validation_mae": float(best_validation_mae),
        "best_epoch": int(best_epoch),
        "epochs_without_improvement": int(epochs_without_improvement),
        "python_rng_state": repr(random.getstate()),
        "numpy_rng_state": np.random.get_state()[1].tolist(),
        "torch_cpu_rng_state": torch.get_rng_state().tolist(),
        "torch_cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), tmp)
    os.replace(tmp, path)


def validate_checkpoint_identity(path: Path, expected_run_identity: Mapping[str, Any], *, allow_smoke: bool = False) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu")
    if payload.get("checkpoint_schema_version") != 1:
        raise ValueError("checkpoint schema mismatch")
    found = payload.get("run_identity", {})
    for key in ("run_identity_hash", "comparison_invariant_hash", "seed", "execution_mode"):
        if found.get(key) != expected_run_identity.get(key):
            raise ValueError(f"checkpoint identity mismatch: {key}")
    if found.get("execution_mode") == "cpu_smoke" and not allow_smoke:
        raise ValueError("CPU smoke checkpoint cannot resume pilot")
    return payload
