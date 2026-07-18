from __future__ import annotations

import argparse
import csv
import fcntl
import getpass
import hashlib
import json
import math
import os
import platform
import random
import socket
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

from csgnn.cem_adapters import CCFeatAdapter, HopStratifiedAdapter, NormalizedCCFeatAdapter, NormalizedHopStratifiedAdapter
from csgnn.cem_preprocessing import (
    CEM_CACHE_SCHEMA_VERSION,
    CEM_CACHE_SCHEMA_VERSION_V2,
    CEM_CACHE_SCHEMA_VERSION_V3,
    PREPROCESSING_VERSION,
    PREPROCESSING_VERSION_V2,
    PREPROCESSING_VERSION_V3,
    V3_ARTIFACT_FORMAT_VERSION,
    MolHIVStructuralPreprocessingSpec,
    bfs_hop_edge_index,
)
from csgnn.cem_variants import CYCLE_ENUM_BACKEND, PATHMASK_BACKEND_BFS
from csgnn.molhiv_contracts import (
    MolHIVVariantContract,
    cc_feature_channels as contract_cc_feature_channels,
    cc_length_bins as contract_cc_length_bins,
    contract_metadata,
    require_molhiv_contract,
)
from csgnn.molhiv_cc_metrics import (
    CC_COUNT_METADATA_SEMANTICS_VERSION,
    cc_count_metrics_from_cycles,
    future_manifest_cc_count_fields,
    node_feature_only_serialized_cc_support_edges,
    normalize_cc_count_metadata,
)
from csgnn.molhiv_run_identity import (
    MolHIVRunIdentity,
    MolHIVSourceIdentity,
    build_run_identity,
    code_identity_hash as build_code_identity_hash,
    canonical_json_hash,
    collect_mismatches,
    format_identity_mismatches,
    resolve_source_identity,
    sha256_hex,
    training_identity,
)
from csgnn import molhiv_study_results as study_results
from csgnn.experiment_harness import select_device, set_seed
from csgnn.experiment_timing import peak_gpu_mem_mb
from scripts.check_molecular_environment import build_report as build_molecular_environment_report


REQUIRED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
CUDA_DETERMINISM_POLICY_CUBLAS_WORKSPACE = "torch_deterministic_algorithms_cublas_workspace_config"

RUN_FIELDS = [
    "runner_schema_version", "model_schema_version", "checkpoint_schema_version", "completion_schema_version",
    "study_id", "comparison_group_id", "treatment_axis",
    "track", "dataset", "dataset_release", "protocol", "split_protocol", "evaluator",
    "scientific_protocol_path", "scientific_protocol_sha256",
    "backbone", "variant", "requested_variant", "canonical_variant",
    "implementation_id", "implementation_version",
    "molhiv_implementation_id", "molhiv_implementation_version", "model_family", "backbone_implementation",
    "path_support_semantics", "path_hop_start", "cc_encoding", "cc_length_bins", "cc_channels", "structural_placement",
    "historical_reference", "reconstruction", "seed", "split_source",
    "train_size", "valid_size", "test_size", "metric", "valid_value", "test_value", "best_epoch",
    "metric_status", "selection_metric", "test_evaluations", "checkpoint_selection_split",
    "num_params", "total_trainable_params", "active_trainable_params", "inactive_trainable_params",
    "inactive_parameter_names", "parameter_activity_status",
    "epochs", "max_epochs", "early_stopping_patience", "batch_size", "lr", "learning_rate", "weight_decay",
    "optimizer", "scheduler", "gradient_clipping", "loss", "class_weighting",
    "hidden_dim", "num_layers", "dropout", "pooling", "readout",
    "path_radius_K", "cycle_radius_R", "pathmask_backend", "path_enum_backend", "cycle_enum_backend",
    "num_chordless_cycles", "num_cp_support_edges", "num_cc_support_edges",
    "num_raw_cycle_node_incidences", "num_unique_node_length_memberships",
    "num_directed_cycle_co_membership_pair_occurrences", "num_serialized_cc_support_edges",
    "cc_count_metadata_semantics_version", "legacy_num_cc_memberships",
    "cc_feature_payload_consumed", "cc_edge_payload_consumed",
    "path_compile_time_sec", "cycle_enum_time_sec", "feature_build_time_sec", "preprocess_time_sec",
    "train_time_sec", "eval_time_sec", "inference_time_sec", "total_time_sec", "total_wall_time_sec",
    "cache_state", "cold_preprocess_time_sec", "warm_artifact_load_time_sec",
    "cache_schema_version", "preprocessing_version", "preprocessing_id", "structural_config_hash",
    "cache_manifest_path", "cache_scope", "hop_levels_present", "path_hop_end",
    "num_path_support_edges_built", "num_path_support_edges_consumed",
    "source_graph_digest_validation", "cache_provenance_status", "cache_validation_status",
    "cache_created_git_commit", "cache_validated_by_git_commit", "created_git_commit",
    "created_git_tree", "validated_by_git_commit", "validated_by_git_tree", "provenance_warning",
    "peak_gpu_mem_mb", "peak_cpu_mem_mb", "cache_hit", "cache_miss",
    "edge_index_preserved", "edge_attr_preserved",
    "device", "git_commit", "git_tree_hash", "worktree_dirty", "source_state_digest",
    "source_git_commit", "source_git_tree", "source_worktree_dirty",
    "approved_physical_gpu_index", "physical_gpu_index", "logical_cuda_index",
    "cuda_visible_devices", "gpu_execution_amendment_sha256", "gpu_execution_amendment_status",
    "cublas_workspace_config", "cuda_determinism_policy", "cuda_determinism_environment_validated",
    "comparison_invariant_config", "comparison_invariant_hash",
    "model_identity_hash", "training_config_hash", "code_identity_hash", "run_identity_hash", "config_hash",
    "postprocessing_schema_version",
    "checkpoint_dir", "best_checkpoint_sha256", "last_checkpoint_sha256",
    "epochs_run", "last_completed_epoch", "early_stopped", "stop_reason",
    "completion_status", "test_completed", "test_evaluation_policy",
    "contract_implementation_id", "contract_implementation_version",
    "run_status", "error",
    "numpy_version", "rdkit_distribution", "rdkit_version", "ogb_version", "torch_version", "pyg_version",
    "environment_abi_status", "environment_preflight_passed",
    "smoke_only", "integration_smoke", "exclude_from_final_summary", "limit_graphs", "legacy_fidelity",
    "integration_only", "exclude_from_performance_claims", "decision_allowed", "decision_status", "decision_source",
    "expected_run_count", "test_descriptive_only",
    "scientific_label", "paper_reproduction",
    "pilot_only", "configuration_selection_source", "test_used_for_configuration_selection",
    "epoch_budget_previous", "epoch_budget_current", "epoch_budget_change_reason",
    "target_num_params", "actual_num_params", "absolute_param_difference",
    "parameter_difference_pct", "parameter_match_status",
    "hop1_source", "pathmask_extra_hops_start", "double_count_1hop",
    "path_aggregation", "path_message_norm", "path_gate_init",
    "cc_gate_init", "channel_norm", "zero_support_update",
    "reproduction_fidelity", "not_exact_reproduction", "missing_legacy_fields_json",
    "smoke_subset_seed", "smoke_subset_class_aware",
    "smoke_train_size", "smoke_valid_size", "smoke_test_size",
    "smoke_train_positive", "smoke_train_negative",
    "smoke_valid_positive", "smoke_valid_negative",
    "smoke_test_positive", "smoke_test_negative",
    "deterministic_flags", "precision", "amp_mode", "dry_run", "cache_only", "result_row_sha256",
    "cc_metadata_source", "cc_metadata_source_sha256",
]

SUMMARY_FIELDS = study_results.SUMMARY_FIELDS

EPOCH_FIELDS = [
    "track", "dataset", "protocol", "backbone", "variant", "seed", "epoch",
    "train_loss", "valid_rocauc", "learning_rate",
    "validation_improved", "is_best_epoch", "best_valid_so_far",
    "epoch_train_time_sec", "epoch_valid_time_sec",
    "checkpoint_saved", "early_stop_counter", "early_stop_triggered",
    "run_status", "error", "config_hash", "training_config_hash", "run_identity_hash",
]

CACHE_PRECOMPUTE_FIELDS = [
    "dataset", "variant", "path_radius_K", "cycle_radius_R", "num_graphs",
    "expected_cache_files", "cache_files", "cache_complete", "cache_size_mb",
    "cache_state", "cache_hit", "cache_miss", "cold_preprocess_time_sec",
    "warm_artifact_load_time_sec", "edge_index_preserved", "edge_attr_preserved",
    "cache_schema_version", "preprocessing_version", "preprocessing_id",
    "structural_config_hash", "cache_manifest_path", "cache_scope",
    "hop_levels_present", "num_path_support_edges_built", "num_path_support_edges_consumed",
    "source_graph_digest_validation", "cache_provenance_status", "cache_validation_status",
    "build_time_sec", "validation_time_sec", "num_chordless_cycles",
    "num_cp_support_edges", "num_cc_support_edges", "num_cycles",
    "num_raw_cycle_node_incidences", "num_unique_node_length_memberships",
    "num_directed_cycle_co_membership_pair_occurrences", "num_serialized_cc_support_edges",
    "cc_edge_payload_present", "cc_edge_payload_consumed", "cc_feature_payload_consumed",
    "cc_count_metadata_semantics_version", "legacy_num_cc_memberships", "created_git_commit",
    "run_status", "error",
]

COST_MANIFEST_FIELDS = study_results.COST_MANIFEST_FIELDS

MOLHIV_NUM_GRAPHS = 41127
STRUCTURAL_CACHE_VARIANTS = {
    "ccfeat_binary_count",
    "ccfeat_binary_count_R6",
    "pathmask_bfs",
    "full_cem_bfs_cc",
    "full_cem_no_dup1hop",
    "corrected_path_cem",
    "corrected_path_cem_K3",
    "corrected_full_cem",
    "corrected_full_cem_K3_R6",
    "reconstruction_gine_cc_lenbin_R11",
}
DATASET_NAME = "ogbg-molhiv"
DATASET_RELEASE = "ogb-1.3.6-ogbg-molhiv"
SCIENTIFIC_FOLLOWUP_PROTOCOL_RELATIVE_PATH = "configs/csgnn_scientific_followup_v1.yaml"
SCIENTIFIC_FOLLOWUP_PROTOCOL_PATH = REPO_ROOT / SCIENTIFIC_FOLLOWUP_PROTOCOL_RELATIVE_PATH
V3_BOUNDED_SMOKE_MAX_GRAPHS = 32
MOLHIV_RUNNER_SCHEMA_VERSION = 2
MOLHIV_MODEL_SCHEMA_VERSION = 2
MOLHIV_CHECKPOINT_SCHEMA_VERSION = 2
MOLHIV_COMPLETION_SCHEMA_VERSION = 1
MOLHIV_POSTPROCESSING_SCHEMA_VERSION = 2
V3_AUDIT_DERIVED_CC_COUNTS = {
    "bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c": {
        "num_raw_cycle_node_incidences": 706685,
        "num_unique_node_length_memberships": 650730,
        "num_directed_cycle_co_membership_pair_occurrences": 3369960,
        "num_serialized_cc_support_edges": 0,
        "cc_count_metadata_provenance": "audit_derived_d8c1",
    },
    "e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17": {
        "num_raw_cycle_node_incidences": 748057,
        "num_unique_node_length_memberships": 683569,
        "num_directed_cycle_co_membership_pair_occurrences": 3686890,
        "num_serialized_cc_support_edges": 0,
        "cc_count_metadata_provenance": "audit_derived_d8c1",
    },
}
HISTORICAL_CHECKPOINT_SCHEMA_VERSIONS = {None, 0, 1}
MISSING_LEGACY_FIELDS = [
    "exact_molhiv_code_commit",
    "reported_82_22_seed_protocol",
    "exact_section_4_4_molhiv_feature_code",
    "paper_checkpoint_selection_trace",
    "paper_test_evaluation_trace",
    "paper_batch_size_implementation",
    "paper_k_selection_source",
]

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


def git_tree_hash() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def stable_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def training_config_hash(args: argparse.Namespace) -> str:
    contract = getattr(args, "molhiv_contract", None) or require_molhiv_contract(args.variant)
    protocol = protocol_name(args) if "protocol_name" in globals() else "unknown"
    config = canonical_training_config(args, contract, protocol=protocol)
    return training_identity(config).training_config_hash


def _split_size_config(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "smoke", False):
        return {
            "train_size": int(args.smoke_train_size),
            "valid_size": int(args.smoke_valid_size),
            "test_size": int(args.smoke_test_size),
        }
    if getattr(args, "limit_graphs", None) is not None:
        return {"train_size": None, "valid_size": None, "test_size": None, "limit_graphs": int(args.limit_graphs)}
    return {"train_size": 32901, "valid_size": 4113, "test_size": 4113}


def structural_identity_config(args: argparse.Namespace, contract: MolHIVVariantContract) -> dict[str, Any]:
    spec = v3_structural_preprocessing_spec(
        variant=args.variant,
        path_radius_K=args.path_radius,
        cycle_radius_R=args.cycle_radius,
    )
    if spec is not None:
        return {
            "cache_schema_version": spec.cache_schema_version,
            "preprocessing_version": spec.preprocessing_version,
            "preprocessing_id": spec.preprocessing_id,
            "structural_config_hash": v3_config_hash(spec),
            "cache_scope": getattr(args, "cache_scope", "full_dataset"),
            "path_enabled": spec.path_enabled,
            "path_semantics": spec.path_semantics if spec.path_enabled else "none",
            "path_hop_start": spec.path_hop_start,
            "path_hop_end": spec.path_hop_end,
            "cc_enabled": spec.cc_enabled,
            "cc_encoding": spec.cc_encoding if spec.cc_enabled else "none",
            "cc_bins": list(spec.cc_length_bins),
            "cc_channels": list(spec.cc_channels),
        }
    if contract.use_pathmask or contract.use_ccfeat:
        config = canonical_structural_cache_config(
            dataset=DATASET_NAME,
            dataset_release=DATASET_RELEASE,
            variant=args.variant,
            path_radius_K=args.path_radius,
            cycle_radius_R=args.cycle_radius,
            cache_schema_version=args.cache_schema_version,
        )
        return {
            "cache_schema_version": int(args.cache_schema_version),
            "preprocessing_version": PREPROCESSING_VERSION,
            "preprocessing_id": "historical_v2",
            "structural_config_hash": structural_config_hash(config),
            "cache_scope": getattr(args, "cache_scope", "full_dataset"),
            "path_enabled": bool(contract.use_pathmask),
            "path_semantics": contract.path_support_semantics if contract.use_pathmask else "none",
            "path_hop_start": contract.path_hop_start if contract.use_pathmask else None,
            "path_hop_end": int(args.path_radius) if contract.use_pathmask else None,
            "cc_enabled": bool(contract.use_ccfeat),
            "cc_encoding": contract.cc_encoding if contract.use_ccfeat else "none",
            "cc_bins": contract_cc_length_bins(contract, args.cycle_radius) if contract.use_ccfeat else [],
            "cc_channels": contract_cc_feature_channels(contract, args.cycle_radius) if contract.use_ccfeat else [],
        }
    return {
        "cache_schema_version": None,
        "preprocessing_version": None,
        "preprocessing_id": None,
        "structural_config_hash": "",
        "cache_scope": "none",
        "path_enabled": False,
        "path_semantics": "none",
        "path_hop_start": None,
        "path_hop_end": None,
        "cc_enabled": False,
        "cc_encoding": "none",
        "cc_bins": [],
        "cc_channels": [],
    }


def canonical_training_config(args: argparse.Namespace, contract: MolHIVVariantContract, *, protocol: str) -> dict[str, Any]:
    structural = structural_identity_config(args, contract)
    sizes = _split_size_config(args)
    cublas_workspace_config = getattr(args, "cublas_workspace_config", None)
    if cublas_workspace_config is None:
        cublas_workspace_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    config = {
        "schemas": {
            "runner_schema_version": MOLHIV_RUNNER_SCHEMA_VERSION,
            "model_schema_version": MOLHIV_MODEL_SCHEMA_VERSION,
        },
        "data": {
            "dataset": DATASET_NAME,
            "dataset_release": DATASET_RELEASE,
            "split_protocol": protocol,
            "evaluator": "ogbg-molhiv",
            "task_type": "binary graph classification",
            "num_tasks": 1,
            **sizes,
        },
        "model": {
            "requested_variant": args.variant,
            "canonical_variant": contract.canonical_name,
            "model_family": contract.model_family,
            "backbone_implementation": contract.backbone_implementation,
            "contract_implementation_id": contract.implementation_id,
            "contract_implementation_version": contract.implementation_version,
            "hidden_dim": int(args.hidden_dim),
            "num_layers": int(args.num_layers),
            "dropout": float(args.dropout),
            "readout": "global_mean_pool",
            "path_gate_init": float(args.path_gate_init),
            "cc_gate_init": float(args.cc_gate_init),
            "path_aggregation": args.path_aggregation,
            "channel_norm": args.channel_norm,
            "parameter_matched_control": args.variant == "parameter_matched_base",
        },
        "structure": structural,
        "training": {
            "max_epochs": int(args.epochs),
            "early_stopping_patience": int(args.early_stopping_patience),
            "batch_size": int(args.batch_size),
            "optimizer": "Adam",
            "learning_rate": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "scheduler": None,
            "gradient_clipping": None,
            "loss": "BCEWithLogitsLoss",
            "class_weighting": None,
            "dataloader_worker_count": 0,
        },
        "selection": {
            "selection_metric": "valid_rocauc",
            "checkpoint_selection_split": "valid",
            "test_evaluation_policy": "exactly_once_after_validation_best_restore",
            "test_evaluations_expected": 1,
        },
        "reproducibility": {
            "deterministic_flags": "set_seed",
            "cublas_workspace_config": cublas_workspace_config,
            "cuda_determinism_policy": getattr(args, "cuda_determinism_policy", ""),
            "cuda_determinism_environment_validated": bool(getattr(args, "cuda_determinism_environment_validated", False)),
            "precision": "float32",
            "amp": False,
        },
    }
    scientific_protocol = getattr(args, "scientific_protocol_identity", None)
    if scientific_protocol:
        config["scientific_protocol"] = dict(scientific_protocol)
    if getattr(args, "gpu_execution_amendment_sha256", ""):
        config["execution_device"] = {
            "approved_physical_gpu_index": int(args.approved_physical_gpu_index),
            "physical_gpu_index": int(args.physical_gpu_index),
            "logical_cuda_index": int(args.logical_cuda_index),
            "cuda_visible_devices": str(args.cuda_visible_devices),
            "gpu_execution_amendment_sha256": str(args.gpu_execution_amendment_sha256),
            "gpu_execution_amendment_status": str(args.gpu_execution_amendment_status),
        }
    return config


def scientific_protocol_identity(args: argparse.Namespace) -> dict[str, Any] | None:
    requested = str(getattr(args, "scientific_protocol", "") or "")
    if not requested:
        return None
    path = Path(requested)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if path.resolve() != SCIENTIFIC_FOLLOWUP_PROTOCOL_PATH.resolve():
        raise ValueError("MolHIV scientific follow-up requires the exact follow-up protocol path")
    from csgnn.zinc_followup_controls_v1 import load_followup_protocol_v1

    protocol = load_followup_protocol_v1(path)
    molhiv = protocol["molhiv"]
    if getattr(args, "protocol_override", "") != "current_p_full_v1":
        raise ValueError("scientific follow-up protocol requires --protocol_override current_p_full_v1")
    expected_variants = set(molhiv["variants"].values())
    if args.variant not in expected_variants or any(int(seed) not in molhiv["seeds"] for seed in args.seeds):
        raise ValueError("MolHIV variant/seed outside the scientific follow-up matrix")
    return {
        "path": SCIENTIFIC_FOLLOWUP_PROTOCOL_RELATIVE_PATH,
        "sha256": file_sha256(path),
        "protocol_name": protocol["protocol_name"],
    }


def validate_cuda_determinism_environment(args: argparse.Namespace) -> None:
    policy = getattr(args, "cuda_determinism_policy", "")
    if not policy:
        return
    if policy != CUDA_DETERMINISM_POLICY_CUBLAS_WORKSPACE:
        raise ValueError(f"Unsupported CUDA determinism policy: {policy}")
    actual = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
    requested = getattr(args, "cublas_workspace_config", "")
    if actual != REQUIRED_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            "CUBLAS_WORKSPACE_CONFIG must be set to "
            f"{REQUIRED_CUBLAS_WORKSPACE_CONFIG} before Python startup; observed {actual!r}"
        )
    if requested != REQUIRED_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            f"--cublas_workspace_config must equal {REQUIRED_CUBLAS_WORKSPACE_CONFIG}; observed {requested!r}"
        )
    if not bool(getattr(args, "cuda_determinism_environment_validated", False)):
        raise RuntimeError("--cuda_determinism_environment_validated is required for CUDA recovery execution")


def source_identity_for_args(args: argparse.Namespace) -> MolHIVSourceIdentity:
    return getattr(args, "source_identity", None) or resolve_source_identity(REPO_ROOT)


def dirty_worktree_allowed(args: argparse.Namespace, protocol: str) -> bool:
    return bool(getattr(args, "allow_dirty_worktree", False) and getattr(args, "smoke", False) and protocol == "smoke")


def validate_dirty_worktree_policy(args: argparse.Namespace, source: MolHIVSourceIdentity, protocol: str) -> None:
    if source.worktree_dirty and not dirty_worktree_allowed(args, protocol):
        raise RuntimeError(
            "Dirty worktree is prohibited for this MolHIV protocol before dataset loading: "
            f"protocol={protocol} source_state_digest={source.source_state_digest}"
        )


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


def merge_epoch_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    key_fields = ("track", "protocol", "variant", "seed", "epoch", "config_hash")
    existing = read_csv(path)
    merged = {tuple(str(row.get(field, "")) for field in key_fields): row for row in existing}
    for row in rows:
        merged[tuple(str(row.get(field, "")) for field in key_fields)] = row

    def sort_key(row: dict) -> tuple:
        return (
            row.get("track", ""),
            row.get("protocol", ""),
            row.get("variant", ""),
            int(row.get("seed", 0) or 0),
            int(row.get("epoch", 0) or 0),
        )

    write_csv(path, EPOCH_FIELDS, sorted(merged.values(), key=sort_key))


def unique_path(path: Path, resume: bool = False, skip_completed: bool = False) -> Path:
    if resume or skip_completed or not path.exists():
        return path
    for idx in range(1, 1000):
        candidate = path.with_name(f"{path.stem}_run{idx}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate output path for {path}")


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    tmp.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cuda_rng_state() -> list[torch.Tensor]:
    if not torch.cuda.is_available():
        return []
    return torch.cuda.get_rng_state_all()


def restore_cuda_rng_state(state: list[torch.Tensor]) -> None:
    if state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state)


def checkpoint_dir(save_dir: str | Path, variant: str, seed: int, training_config_hash_value: str | None = None) -> Path:
    if training_config_hash_value is None:
        return Path(save_dir) / "checkpoints" / variant / f"seed_{seed}"
    return (
        Path(save_dir)
        / "checkpoints"
        / f"checkpoint_schema_v{MOLHIV_CHECKPOINT_SCHEMA_VERSION}"
        / variant
        / training_config_hash_value
        / f"seed_{int(seed)}"
    )


def checkpoint_identity_fields(
    run_identity: MolHIVRunIdentity,
    *,
    contract: MolHIVVariantContract,
    requested_variant: str,
    cache_schema_version: Any,
    preprocessing_version: Any,
    preprocessing_id: Any,
    structural_config_hash: Any,
    cache_scope: Any,
) -> dict[str, Any]:
    source = run_identity.source
    model_identity_hash = canonical_json_hash(run_identity.training.canonical_training_config["model"])
    return {
        "checkpoint_schema_version": MOLHIV_CHECKPOINT_SCHEMA_VERSION,
        "runner_schema_version": MOLHIV_RUNNER_SCHEMA_VERSION,
        "model_schema_version": MOLHIV_MODEL_SCHEMA_VERSION,
        "completion_schema_version": MOLHIV_COMPLETION_SCHEMA_VERSION,
        "git_commit": source.git_commit,
        "git_tree_hash": source.git_tree_hash,
        "worktree_dirty": source.worktree_dirty,
        "source_state_digest": source.source_state_digest,
        "code_identity_hash": run_identity.code_identity_hash,
        "model_identity_hash": model_identity_hash,
        "contract_implementation_id": contract.implementation_id,
        "contract_implementation_version": contract.implementation_version,
        "training_config_hash": run_identity.training.training_config_hash,
        "run_identity_hash": run_identity.run_identity_hash,
        "canonical_training_config": run_identity.training.canonical_training_config,
        "requested_variant": requested_variant,
        "canonical_variant": contract.canonical_name,
        "variant": requested_variant,
        "seed": int(run_identity.seed),
        "protocol": run_identity.protocol,
        "cache_schema_version": cache_schema_version,
        "preprocessing_version": preprocessing_version,
        "preprocessing_id": preprocessing_id,
        "structural_config_hash": structural_config_hash,
        "cache_scope": cache_scope,
    }


def checkpoint_metadata(
    *,
    variant: str,
    seed: int,
    epoch: int,
    best_epoch: int,
    best_valid: float,
    early_stop_counter: int,
    config_hash: str,
    git_commit_value: str,
    protocol: str,
    path_radius: int,
    cycle_radius: int,
    cache_schema_version: int,
    preprocessing_version: str,
    structural_config_hash: str,
) -> dict[str, Any]:
    return {
        "variant": variant,
        "seed": int(seed),
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_valid": float(best_valid),
        "early_stop_counter": int(early_stop_counter),
        "config_hash": config_hash,
        "git_commit": git_commit_value,
        "protocol": protocol,
        "K": int(path_radius),
        "R": int(cycle_radius),
        "cache_schema_version": cache_schema_version,
        "preprocessing_version": preprocessing_version,
        "structural_config_hash": structural_config_hash,
    }


def save_training_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    metadata: dict[str, Any],
    train_generator: torch.Generator | None = None,
    scheduler: Any = None,
    grad_scaler: Any = None,
    checkpoint_kind: str = "last",
) -> None:
    payload = {
        **metadata,
        "model_state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "grad_scaler_state_dict": grad_scaler.state_dict() if grad_scaler is not None else None,
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state": cuda_rng_state(),
        "train_generator_state": train_generator.get_state() if train_generator is not None else None,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint_kind": checkpoint_kind,
    }
    atomic_torch_save(path, payload)
    state = {
        "run_identity_hash": metadata.get("run_identity_hash", ""),
        "training_config_hash": metadata.get("training_config_hash", metadata.get("config_hash", "")),
        "model_identity_hash": metadata.get("model_identity_hash", ""),
        "state": metadata.get("run_state", "training"),
        "last_completed_epoch": int(metadata.get("epoch", 0)),
        "best_epoch": int(metadata.get("best_epoch", 0)),
        "best_valid": metadata.get("best_valid", ""),
        "early_stop_counter": int(metadata.get("early_stop_counter", 0)),
        "test_evaluations": int(metadata.get("test_evaluations", 0)),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint_path": str(path.resolve()),
    }
    atomic_write_json(path.parent / "run_state.json", state)


def expected_checkpoint_identity(
    run_identity: MolHIVRunIdentity,
    *,
    contract: MolHIVVariantContract,
    requested_variant: str,
    cache_schema_version: Any,
    preprocessing_version: Any,
    preprocessing_id: Any,
    structural_config_hash: Any,
    cache_scope: Any,
) -> dict[str, Any]:
    return checkpoint_identity_fields(
        run_identity,
        contract=contract,
        requested_variant=requested_variant,
        cache_schema_version=cache_schema_version,
        preprocessing_version=preprocessing_version,
        preprocessing_id=preprocessing_id,
        structural_config_hash=structural_config_hash,
        cache_scope=cache_scope,
    )


def load_training_checkpoint(
    path: Path,
    *,
    variant: str | None = None,
    seed: int | None = None,
    protocol: str | None = None,
    config_hash: str | None = None,
    expected_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if path.name.startswith(".") or ".tmp." in path.name:
        raise RuntimeError(f"Temporary checkpoint file is not a valid checkpoint: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    observed_schema = payload.get("checkpoint_schema_version")
    if observed_schema in HISTORICAL_CHECKPOINT_SCHEMA_VERSIONS:
        raise RuntimeError(
            f"Historical checkpoint format rejected before state loading: {path} "
            f"checkpoint_schema_version={observed_schema!r}"
        )
    if observed_schema != MOLHIV_CHECKPOINT_SCHEMA_VERSION:
        raise RuntimeError(
            f"Unsupported checkpoint schema for {path}: observed={observed_schema!r} "
            f"expected={MOLHIV_CHECKPOINT_SCHEMA_VERSION!r}"
        )
    expected = dict(expected_identity or {})
    if not expected:
        expected = {
            "variant": variant,
            "seed": int(seed) if seed is not None else None,
            "protocol": protocol,
            "training_config_hash": config_hash,
        }
    mismatches = collect_mismatches(expected, payload)
    if mismatches:
        raise RuntimeError(f"Incompatible checkpoint {path}: {format_identity_mismatches(mismatches)}")
    return payload


def restore_training_rng(payload: dict[str, Any]) -> None:
    random.setstate(payload["python_random_state"])
    np.random.set_state(payload["numpy_random_state"])
    torch.set_rng_state(payload["torch_cpu_rng_state"])
    restore_cuda_rng_state(payload.get("torch_cuda_rng_state", []))


def restore_train_generator(payload: dict[str, Any], generator: torch.Generator) -> None:
    state = payload.get("train_generator_state")
    if state is not None:
        generator.set_state(state)


def write_run_state(path: Path, payload: dict[str, Any]) -> None:
    state = {
        "run_identity_hash": payload.get("run_identity_hash", ""),
        "training_config_hash": payload.get("training_config_hash", ""),
        "model_identity_hash": payload.get("model_identity_hash", ""),
        "state": payload.get("state", "initialized"),
        "last_completed_epoch": int(payload.get("last_completed_epoch", 0)),
        "best_epoch": int(payload.get("best_epoch", 0)),
        "best_valid": payload.get("best_valid", ""),
        "early_stop_counter": int(payload.get("early_stop_counter", 0)),
        "test_evaluations": int(payload.get("test_evaluations", 0)),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    if payload.get("error"):
        state["error"] = payload["error"]
    atomic_write_json(path, state)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def final_row_checksum(row: dict[str, Any]) -> str:
    return canonical_json_hash(row)


def completion_path(ckpt_dir: Path) -> Path:
    return ckpt_dir / "completion.json"


def finalization_path(ckpt_dir: Path) -> Path:
    return ckpt_dir / "finalization.json"


def run_state_path(ckpt_dir: Path) -> Path:
    return ckpt_dir / "run_state.json"


def finalization_state(ckpt_dir: Path) -> dict[str, Any]:
    payload = read_json(finalization_path(ckpt_dir))
    if payload is not None:
        return payload
    return {
        "run_identity_hash": "",
        "best_checkpoint_sha256": "",
        "best_epoch": 0,
        "best_valid": "",
        "test_status": "not_started",
        "test_evaluations": 0,
        "test_value": "",
        "test_metrics": {},
        "test_started_at": "",
        "test_finished_at": "",
        "final_run_row": {},
        "final_run_row_sha256": "",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }


def update_finalization(ckpt_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    merged = finalization_state(ckpt_dir)
    merged.update(payload)
    merged["updated_at"] = datetime.now().isoformat(timespec="seconds")
    atomic_write_json(finalization_path(ckpt_dir), merged)
    return merged


def validate_completion_record(path: Path, run_identity: MolHIVRunIdentity) -> dict[str, Any]:
    payload = read_json(path)
    if payload is None:
        raise RuntimeError(f"Completion record missing: {path}")
    expected = {
        "completion_schema_version": MOLHIV_COMPLETION_SCHEMA_VERSION,
        "status": "completed",
        "run_identity_hash": run_identity.run_identity_hash,
        "training_config_hash": run_identity.training.training_config_hash,
        "model_identity_hash": canonical_json_hash(run_identity.training.canonical_training_config["model"]),
        "code_identity_hash": run_identity.code_identity_hash,
        "git_commit": run_identity.source.git_commit,
        "git_tree_hash": run_identity.source.git_tree_hash,
        "source_state_digest": run_identity.source.source_state_digest,
        "canonical_variant": run_identity.canonical_variant,
        "seed": int(run_identity.seed),
        "protocol": run_identity.protocol,
        "test_evaluations": 1,
        "test_completed": True,
    }
    mismatches = collect_mismatches(expected, payload)
    row = payload.get("final_run_row", {})
    if payload.get("final_run_row_sha256") != final_row_checksum(row):
        mismatches.append(type("Mismatch", (), {"field": "final_run_row_sha256", "expected": final_row_checksum(row), "observed": payload.get("final_run_row_sha256")})())
    for key in ("best_checkpoint_path", "last_checkpoint_path"):
        checkpoint = payload.get(key)
        digest_key = key.replace("_path", "_sha256")
        if checkpoint and Path(checkpoint).exists() and file_sha256(Path(checkpoint)) != payload.get(digest_key):
            mismatches.append(type("Mismatch", (), {"field": digest_key, "expected": file_sha256(Path(checkpoint)), "observed": payload.get(digest_key)})())
    finalization = read_json(finalization_path(path.parent)) or {}
    if finalization.get("test_status") not in {"test_done", "row_committed", "completed"}:
        mismatches.append(type("Mismatch", (), {"field": "finalization.test_status", "expected": "test_done|row_committed|completed", "observed": finalization.get("test_status")})())
    if row.get("run_identity_hash") != run_identity.run_identity_hash:
        mismatches.append(type("Mismatch", (), {"field": "final_run_row.run_identity_hash", "expected": run_identity.run_identity_hash, "observed": row.get("run_identity_hash")})())
    if mismatches:
        raise RuntimeError(f"Invalid completion record {path}: {format_identity_mismatches(mismatches)}")
    return payload


def cache_provenance_fields(prep_meta: dict[str, Any], *, commit: str, structural: bool) -> dict[str, Any]:
    if not structural:
        return {
            "cache_created_git_commit": "",
            "cache_validated_by_git_commit": "",
            "provenance_warning": "",
            "cache_provenance_status": "not_applicable",
        }
    created = str(prep_meta.get("created_git_commit", ""))
    warning = "precommit_cache_build" if created and created != commit else ""
    status = "validated_v2_with_warning" if warning else prep_meta.get("cache_provenance_status", "")
    return {
        "cache_created_git_commit": created,
        "cache_validated_by_git_commit": commit,
        "provenance_warning": warning,
        "cache_provenance_status": status,
    }


def cc_run_row_metadata(prep_meta: dict[str, Any], *, structural: bool) -> dict[str, Any]:
    if not structural:
        return {
            "num_chordless_cycles": study_results.NOT_APPLICABLE,
            "num_cp_support_edges": study_results.NOT_APPLICABLE,
            "num_cc_support_edges": study_results.NOT_APPLICABLE,
            "num_raw_cycle_node_incidences": study_results.NOT_APPLICABLE,
            "num_unique_node_length_memberships": study_results.NOT_APPLICABLE,
            "num_directed_cycle_co_membership_pair_occurrences": study_results.NOT_APPLICABLE,
            "num_serialized_cc_support_edges": study_results.NOT_APPLICABLE,
            "cc_count_metadata_semantics_version": study_results.NOT_APPLICABLE,
            "legacy_num_cc_memberships": study_results.NOT_APPLICABLE,
            "cc_metadata_source": study_results.NOT_APPLICABLE,
            "cc_metadata_source_sha256": "",
        }
    out = {
        "num_chordless_cycles": prep_meta.get("num_chordless_cycles", "not_recorded"),
        "num_cp_support_edges": prep_meta.get("num_cp_support_edges", "not_recorded"),
        "num_cc_support_edges": prep_meta.get("num_cc_support_edges", "not_recorded"),
        "num_directed_cycle_co_membership_pair_occurrences": prep_meta.get(
            "num_directed_cycle_co_membership_pair_occurrences", "not_recorded"
        ),
        "num_serialized_cc_support_edges": prep_meta.get("num_serialized_cc_support_edges", prep_meta.get("num_cc_support_edges", "not_recorded")),
        "cc_count_metadata_semantics_version": prep_meta.get("cc_count_metadata_semantics_version", "not_recorded"),
        "legacy_num_cc_memberships": prep_meta.get("legacy_num_cc_memberships", "not_recorded"),
        "cc_metadata_source": prep_meta.get("cc_metadata_source", "cache_manifest"),
        "cc_metadata_source_sha256": prep_meta.get("cc_metadata_source_sha256", ""),
    }
    for key in ("num_raw_cycle_node_incidences", "num_unique_node_length_memberships"):
        out[key] = prep_meta[key] if key in prep_meta else "not_recorded"
    return out


def epoch_budget_fields(args: argparse.Namespace, protocol: str) -> dict[str, Any]:
    if protocol == "convergence_pilot_v2":
        return {
            "epoch_budget_previous": 30,
            "epoch_budget_current": args.epochs,
            "epoch_budget_change_reason": "validation_curve_boundary_and_logging_gap",
        }
    return {
        "epoch_budget_previous": "",
        "epoch_budget_current": "",
        "epoch_budget_change_reason": "",
    }


def tensor_digest(tensor: torch.Tensor | None) -> str:
    if tensor is None:
        payload = {"none": True}
    else:
        cpu = tensor.detach().cpu().contiguous()
        payload = {
            "dtype": str(cpu.dtype),
            "shape": list(cpu.shape),
            "values": cpu.tolist(),
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def source_graph_digest(data: Data) -> str:
    edge_index = data.edge_index.detach().cpu()
    edge_attr = data.edge_attr.detach().cpu() if getattr(data, "edge_attr", None) is not None else None
    triples = []
    for pos, (src, dst) in enumerate(edge_index.t().tolist()):
        attr = edge_attr[pos].tolist() if edge_attr is not None and edge_attr.numel() else None
        triples.append((int(src), int(dst), attr))
    payload = {
        "num_nodes": int(data.num_nodes),
        "x": data.x.detach().cpu().contiguous().tolist() if getattr(data, "x", None) is not None else None,
        "directed_edges": sorted(triples, key=lambda item: (item[0], item[1], json.dumps(item[2], sort_keys=True))),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonical_structural_cache_config(
    *,
    dataset: str,
    dataset_release: str,
    variant: str,
    path_radius_K: int,
    cycle_radius_R: int,
    source_graph_digest_version: str = "source_graph_digest_v1",
    preprocessing_version: str = PREPROCESSING_VERSION,
    cache_schema_version: int = CEM_CACHE_SCHEMA_VERSION,
) -> dict[str, Any]:
    contract = require_molhiv_contract(variant)
    cc_length_bins = cc_feature_bins_for_variant(variant, cycle_radius_R, contract=contract)
    cc_channels = cc_feature_channels_for_variant(variant, cycle_radius_R, contract=contract)
    pathmask_backend = PATHMASK_BACKEND_BFS if contract.use_pathmask else "none"
    path_enum_backend = contract.path_support_semantics if contract.use_pathmask else "none"
    cycle_enum_backend = CYCLE_ENUM_BACKEND if contract.use_ccfeat else "none"
    return {
        "cache_schema_version": int(cache_schema_version),
        "preprocessing_version": preprocessing_version,
        "dataset": dataset,
        "dataset_release": dataset_release,
        "variant": variant,
        "path_radius_K": int(path_radius_K),
        "cycle_radius_R": int(cycle_radius_R),
        "pathmask_backend": pathmask_backend,
        "path_enum_backend": path_enum_backend,
        "cycle_enum_backend": cycle_enum_backend,
        "ccfeat_variant": contract.cc_encoding,
        "cc_length_bins": cc_length_bins,
        "cc_feature_channels": cc_channels,
        "hop_weight_sharing": "shared_by_hop" if contract.use_pathmask else "none",
        "pathmask_hops_start": int(contract.path_hop_start),
        "path_aggregation": contract.path_aggregation,
        "channel_norm": contract.path_channel_norm,
        "structural_normalization_version": (
            "none"
            if not contract.use_pathmask
            else ("normalized_no_dup1hop_v1" if not contract.double_count_1hop else "legacy_sum_v1")
        ),
        "cycle_length_bound": max(3, int(cycle_radius_R)),
        "path_length_bound": int(path_radius_K),
        "source_graph_digest_version": source_graph_digest_version,
    }


def cc_feature_bins_for_variant(
    variant: str,
    cycle_radius: int,
    contract: MolHIVVariantContract | None = None,
) -> list[int]:
    resolved = contract or require_molhiv_contract(variant)
    return contract_cc_length_bins(resolved, cycle_radius)


def cc_feature_channels_for_variant(
    variant: str,
    cycle_radius: int,
    contract: MolHIVVariantContract | None = None,
) -> list[str]:
    resolved = contract or require_molhiv_contract(variant)
    return contract_cc_feature_channels(resolved, cycle_radius)


def variant_semantics_metadata(args: argparse.Namespace) -> dict[str, Any]:
    contract = getattr(args, "molhiv_contract", None) or require_molhiv_contract(args.variant)
    corrected = contract.model_family == "corrected_gine"
    use_pathmask = bool(contract.use_pathmask)
    contract_meta = contract_metadata(contract, cycle_radius=getattr(args, "cycle_radius", 6))
    return {
        **contract_meta,
        "hop1_source": "original_gine_edge_channel" if not contract.double_count_1hop else "original_gine_plus_pathmask_hop1",
        "pathmask_extra_hops_start": contract.path_hop_start if use_pathmask else "",
        "double_count_1hop": contract.double_count_1hop,
        "path_aggregation": contract.path_aggregation if use_pathmask else "",
        "path_message_norm": contract.path_channel_norm if use_pathmask else "",
        "path_gate_init": args.path_gate_init if corrected and use_pathmask else "",
        "cc_gate_init": args.cc_gate_init if contract.use_ccfeat and (corrected or contract.reconstruction) else "",
        "channel_norm": args.channel_norm if corrected or contract.reconstruction else "",
        "reproduction_fidelity": "explicit_nonexact_reconstruction" if contract.reconstruction else "",
        "not_exact_reproduction": contract.not_exact_reproduction,
        "missing_legacy_fields_json": json.dumps(MISSING_LEGACY_FIELDS, sort_keys=True) if contract.reconstruction else "",
    }


def structural_config_hash(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def git_tree_hash() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def git_worktree_dirty() -> bool:
    try:
        import subprocess
        return bool(subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        return True


def variant_uses_v3_cache(contract: MolHIVVariantContract) -> bool:
    return contract.model_family in {"corrected_gine", "generic_csgnn_reconstruction"} and bool(contract.use_pathmask or contract.use_ccfeat)


def v3_structural_preprocessing_spec(
    *,
    variant: str,
    path_radius_K: int,
    cycle_radius_R: int,
    dataset: str = DATASET_NAME,
    dataset_release: str = DATASET_RELEASE,
    dataset_num_graphs: int = MOLHIV_NUM_GRAPHS,
    source_graph_digest_version: str = "source_graph_digest_v1",
) -> MolHIVStructuralPreprocessingSpec | None:
    contract = require_molhiv_contract(variant)
    if not variant_uses_v3_cache(contract):
        return None
    if contract.use_pathmask:
        path_start = int(contract.path_hop_start)
        path_end = int(path_radius_K)
        path_enabled = True
        path_backend = "bfs"
        path_semantics = contract.path_support_semantics
        path_directedness = "directed_target_to_source"
        path_duplicate_policy = "deduplicate_sorted_pairs_per_hop"
    else:
        path_start = None
        path_end = None
        path_enabled = False
        path_backend = "none"
        path_semantics = "none"
        path_directedness = "none"
        path_duplicate_policy = "none"
    bins = tuple(cc_feature_bins_for_variant(variant, cycle_radius_R, contract=contract))
    if contract.cc_encoding == "cycle_length_3_to_R_binary_logcount":
        cc_encoding = "cycle_length_binary_logcount"
        cc_channels = ("binary", "log1p_count")
        cc_value_transform = "binary_and_log1p_count"
    elif contract.cc_encoding == "cycle_length_4_to_11_binary":
        cc_encoding = "cycle_length_binary"
        cc_channels = ("binary",)
        cc_value_transform = "binary"
    else:
        cc_encoding = "none"
        cc_channels = ()
        cc_value_transform = "none"
    if path_enabled and bins:
        preprocessing_id = f"bfs_exact_hops_{path_start}_{path_end}__cc_len{bins[0]}_{bins[-1]}_binary_logcount"
    elif path_enabled:
        preprocessing_id = f"bfs_exact_hops_{path_start}_{path_end}__cc_none"
    elif bins and cc_channels == ("binary",):
        preprocessing_id = f"path_none__cc_len{bins[0]}_{bins[-1]}_binary"
    elif bins:
        preprocessing_id = f"path_none__cc_len{bins[0]}_{bins[-1]}_binary_logcount"
    else:
        preprocessing_id = "path_none__cc_none"
    return MolHIVStructuralPreprocessingSpec(
        cache_schema_version=CEM_CACHE_SCHEMA_VERSION_V3,
        preprocessing_version=PREPROCESSING_VERSION_V3,
        preprocessing_id=preprocessing_id,
        dataset=dataset,
        dataset_release=dataset_release,
        dataset_num_graphs=int(dataset_num_graphs),
        source_graph_digest_version=source_graph_digest_version,
        path_enabled=path_enabled,
        path_support_semantics=path_semantics,
        path_backend=path_backend,
        path_hop_start=path_start,
        path_hop_end=path_end,
        path_directedness=path_directedness,
        path_duplicate_policy=path_duplicate_policy,
        cc_enabled=bool(contract.use_ccfeat),
        cycle_backend=CYCLE_ENUM_BACKEND if contract.use_ccfeat else "none",
        cc_encoding=cc_encoding,
        cc_length_bins=bins,
        cc_channels=cc_channels,
        cc_value_transform=cc_value_transform,
        artifact_format_version=V3_ARTIFACT_FORMAT_VERSION,
    )


def v3_config_hash(spec: MolHIVStructuralPreprocessingSpec) -> str:
    return spec.config_hash()


def v3_config_root(cache_root: str | Path, spec: MolHIVStructuralPreprocessingSpec, config_hash: str) -> Path:
    root = Path(cache_root)
    if root.name in {"prepared_v3", "smoke_prepared_v3"}:
        return root / spec.preprocessing_id / config_hash
    return root / "prepared_v3" / spec.preprocessing_id / config_hash


def v3_artifact_path(config_root: Path, graph_id: int) -> Path:
    return config_root / "artifacts" / f"graph_{int(graph_id):06d}.pt"


def graph_indices_digest(indices: list[int]) -> str:
    encoded = json.dumps([int(idx) for idx in indices], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def v3_manifest_path(config_root: Path) -> Path:
    return config_root / "manifest.json"


def v3_expected_hop_levels(spec: MolHIVStructuralPreprocessingSpec) -> list[int]:
    if not spec.path_enabled:
        return []
    return list(range(int(spec.path_hop_start), int(spec.path_hop_end) + 1))


def v3_empty_cache_meta(
    *,
    spec: MolHIVStructuralPreprocessingSpec,
    config_hash: str,
    cache_root: Path,
    cache_scope: str,
    cache_state: str,
    error: str = "",
) -> dict[str, Any]:
    return {
        "cache_schema_version": spec.cache_schema_version,
        "preprocessing_version": spec.preprocessing_version,
        "preprocessing_id": spec.preprocessing_id,
        "structural_config_hash": config_hash,
        "cache_manifest_path": str(v3_manifest_path(cache_root)),
        "cache_scope": cache_scope,
        "cache_state": cache_state,
        "cache_hit": 0,
        "cache_miss": 0,
        "cold_preprocess_time_sec": 0.0,
        "warm_artifact_load_time_sec": 0.0,
        "hop_levels_present": "|".join(str(level) for level in v3_expected_hop_levels(spec)),
        "path_hop_start": spec.path_hop_start if spec.path_hop_start is not None else "",
        "path_hop_end": spec.path_hop_end if spec.path_hop_end is not None else "",
        "num_path_support_edges_built": 0,
        "num_path_support_edges_consumed": 0,
        "num_cycles": 0,
        "num_raw_cycle_node_incidences": 0,
        "num_unique_node_length_memberships": 0,
        "num_directed_cycle_co_membership_pair_occurrences": 0,
        "num_serialized_cc_support_edges": 0,
        "cc_edge_payload_present": False,
        "cc_edge_payload_consumed": False,
        "cc_feature_payload_consumed": bool(spec.cc_enabled),
        "cc_count_metadata_semantics_version": CC_COUNT_METADATA_SEMANTICS_VERSION,
        "source_graph_digest_validation": "failed" if error else "",
        "cache_provenance_status": "invalid" if error else "",
        "cache_validation_status": "invalid" if error else "",
        "created_git_commit": "",
        "created_git_tree": "",
        "validated_by_git_commit": "",
        "validated_by_git_tree": "",
        "edge_index_preserved": False,
        "edge_attr_preserved": False,
        "error": error,
    }


def _v3_build_state_payload(
    *,
    status: str,
    spec: MolHIVStructuralPreprocessingSpec,
    config_hash: str,
    cache_scope: str,
    expected_artifact_count: int,
    written_artifact_count: int = 0,
    error: str = "",
    started_at: str | None = None,
    finished_at: str | None = None,
) -> dict[str, Any]:
    now = datetime.now().isoformat(timespec="seconds")
    return {
        "status": status,
        "builder_pid": os.getpid(),
        "hostname": socket.gethostname(),
        "user": getpass.getuser(),
        "started_at": started_at or now,
        "finished_at": finished_at or (now if status in {"complete", "failed"} else ""),
        "producer_git_commit": git_commit(),
        "producer_git_tree": git_tree_hash(),
        "producer_worktree_dirty": git_worktree_dirty(),
        "preprocessing_id": spec.preprocessing_id,
        "config_hash": config_hash,
        "cache_scope": cache_scope,
        "expected_artifact_count": int(expected_artifact_count),
        "written_artifact_count": int(written_artifact_count),
        "error": error,
    }


def _v3_counts_from_prepared(data: Data, prepared: Data, meta: dict[str, Any]) -> dict[str, int]:
    hop_levels = sorted(
        int(name.rsplit("_", 1)[1])
        for name in prepared.keys()
        if str(name).startswith("hop_edge_index_") and isinstance(getattr(prepared, str(name)), torch.Tensor)
    )
    path_edges = sum(int(getattr(prepared, f"hop_edge_index_{level}").size(1)) for level in hop_levels)
    return {
        "num_original_directed_edges": int(data.edge_index.size(1)),
        "num_path_support_edges_built": path_edges,
        "num_path_support_edges_consumed": path_edges,
        "num_cycles": int(meta.get("num_chordless_cycles", 0)),
        "num_raw_cycle_node_incidences": int(meta.get("num_raw_cycle_node_incidences", 0)),
        "num_unique_node_length_memberships": int(meta.get("num_unique_node_length_memberships", 0)),
        "num_directed_cycle_co_membership_pair_occurrences": int(
            meta.get("num_directed_cycle_co_membership_pair_occurrences", 0)
        ),
        "num_serialized_cc_support_edges": int(meta.get("num_serialized_cc_support_edges", 0)),
    }


def v3_artifact_payload(
    data: Data,
    prepared: Data,
    meta: dict[str, Any],
    spec: MolHIVStructuralPreprocessingSpec,
    config_hash: str,
    graph_id: int,
) -> dict[str, Any]:
    original_edge_attr = data.edge_attr.detach().cpu() if getattr(data, "edge_attr", None) is not None else None
    hop_levels = sorted(
        int(name.rsplit("_", 1)[1])
        for name in prepared.keys()
        if str(name).startswith("hop_edge_index_") and isinstance(getattr(prepared, str(name)), torch.Tensor)
    )
    counts = _v3_counts_from_prepared(data, prepared, meta)
    metadata = {
        "artifact_schema_version": spec.artifact_format_version,
        "cache_schema_version": spec.cache_schema_version,
        "preprocessing_version": spec.preprocessing_version,
        "graph_index": int(graph_id),
        "source_graph_digest": source_graph_digest(data),
        "preprocessing_id": spec.preprocessing_id,
        "config_hash": config_hash,
        "hop_levels_present": hop_levels,
        "cc_length_bins": list(spec.cc_length_bins),
        "cc_feature_channels": cc_feature_channels_for_v3_spec(spec),
        "original_num_nodes": int(data.num_nodes),
        "original_num_directed_edges": int(data.edge_index.size(1)),
        "original_edge_digest": tensor_digest(data.edge_index),
        "original_edge_attr_digest": tensor_digest(original_edge_attr),
        **counts,
        **future_manifest_cc_count_fields(
            num_raw_cycle_node_incidences=counts["num_raw_cycle_node_incidences"],
            num_unique_node_length_memberships=counts["num_unique_node_length_memberships"],
            num_directed_cycle_co_membership_pair_occurrences=counts[
                "num_directed_cycle_co_membership_pair_occurrences"
            ],
            num_serialized_cc_support_edges=counts["num_serialized_cc_support_edges"],
            include_legacy_alias=True,
        ),
        "cc_edge_payload_present": False,
        "cc_edge_payload_consumed": False,
        "cc_feature_payload_consumed": bool(spec.cc_enabled),
    }
    return {
        "metadata": metadata,
        "payload": {
            "hop_edge_index_by_level": {
                int(level): getattr(prepared, f"hop_edge_index_{level}").detach().cpu().clone()
                for level in hop_levels
            },
            "cc_features": prepared.ccfeat.detach().cpu().clone() if hasattr(prepared, "ccfeat") else torch.empty((int(data.num_nodes), 0), dtype=torch.float),
        },
    }


def cc_feature_channels_for_v3_spec(spec: MolHIVStructuralPreprocessingSpec) -> list[str]:
    if not spec.cc_enabled:
        return []
    if spec.cc_channels == ("binary",):
        return [f"binary_len_{length}" for length in spec.cc_length_bins]
    return [f"binary_len_{length}" for length in spec.cc_length_bins] + [f"log1p_count_len_{length}" for length in spec.cc_length_bins]


def apply_v3_artifact(data: Data, artifact: dict[str, Any]) -> tuple[Data, dict[str, Any]]:
    metadata = artifact["metadata"]
    payload = artifact["payload"]
    out = data.clone()
    out.graph_id = int(metadata["graph_index"])
    out.ccfeat = payload.get("cc_features", torch.empty((int(out.num_nodes), 0), dtype=torch.float)).clone()
    for level, edge_index in payload.get("hop_edge_index_by_level", {}).items():
        setattr(out, f"hop_edge_index_{int(level)}", edge_index.clone())
    cc_counts = normalize_cc_count_metadata(metadata)
    return out, {
        "num_chordless_cycles": int(metadata.get("num_cycles", 0)),
        "num_cp_support_edges": int(metadata.get("num_path_support_edges_consumed", 0)),
        "num_cc_support_edges": int(metadata.get("num_serialized_cc_support_edges", 0)),
        "num_cycles": int(metadata.get("num_cycles", 0)),
        "num_raw_cycle_node_incidences": int(metadata.get("num_raw_cycle_node_incidences", 0)),
        "num_unique_node_length_memberships": int(metadata.get("num_unique_node_length_memberships", 0)),
        "num_directed_cycle_co_membership_pair_occurrences": cc_counts[
            "num_directed_cycle_co_membership_pair_occurrences"
        ],
        "num_serialized_cc_support_edges": int(metadata.get("num_serialized_cc_support_edges", 0)),
        "cc_count_metadata_semantics_version": cc_counts["cc_count_metadata_semantics_version"],
        "legacy_num_cc_memberships": cc_counts.get("legacy_num_cc_memberships", ""),
        "cc_edge_payload_present": False,
        "cc_edge_payload_consumed": False,
        "cc_feature_payload_consumed": bool(out.ccfeat.numel() > 0),
        "num_path_support_edges_built": int(metadata.get("num_path_support_edges_built", 0)),
        "num_path_support_edges_consumed": int(metadata.get("num_path_support_edges_consumed", 0)),
        "num_original_directed_edges": int(metadata.get("num_original_directed_edges", 0)),
        "hop_levels_present": list(metadata.get("hop_levels_present", [])),
        "edge_index_preserved": True,
        "edge_attr_preserved": True,
        "source_graph_digest_validation": "ok",
    }


def validate_v3_artifact(path: Path, data: Data, spec: MolHIVStructuralPreprocessingSpec, config_hash: str) -> tuple[dict[str, Any] | None, str]:
    if not path.exists():
        return None, "missing_artifact"
    if path.stat().st_size == 0:
        return None, "zero_byte_artifact"
    try:
        artifact = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None, "corrupt_artifact"
    if not isinstance(artifact, dict) or "metadata" not in artifact or "payload" not in artifact:
        return None, "invalid_artifact_shape"
    metadata = artifact["metadata"]
    checks = {
        "artifact_schema_version": spec.artifact_format_version,
        "cache_schema_version": spec.cache_schema_version,
        "preprocessing_version": spec.preprocessing_version,
        "preprocessing_id": spec.preprocessing_id,
        "config_hash": config_hash,
        "source_graph_digest": source_graph_digest(data),
        "original_edge_digest": tensor_digest(data.edge_index),
        "original_edge_attr_digest": tensor_digest(data.edge_attr if getattr(data, "edge_attr", None) is not None else None),
    }
    for key, expected in checks.items():
        if metadata.get(key) != expected:
            return None, f"metadata_mismatch:{key}"
    if int(metadata.get("graph_index", -1)) != int(getattr(data, "graph_id", metadata.get("graph_index", -1))):
        return None, "graph_id_mismatch"
    if metadata.get("cc_length_bins") != list(spec.cc_length_bins):
        return None, "metadata_mismatch:cc_length_bins"
    if metadata.get("cc_feature_channels") != cc_feature_channels_for_v3_spec(spec):
        return None, "metadata_mismatch:cc_feature_channels"
    try:
        normalize_cc_count_metadata(metadata)
    except ValueError:
        return None, "metadata_mismatch:cc_count_metadata"
    expected_hops = list(range(int(spec.path_hop_start), int(spec.path_hop_end) + 1)) if spec.path_enabled else []
    if metadata.get("hop_levels_present") != expected_hops:
        return None, "metadata_mismatch:hop_levels_present"
    payload = artifact["payload"]
    if sorted(int(level) for level in payload.get("hop_edge_index_by_level", {})) != expected_hops:
        return None, "metadata_mismatch:hop_edge_index_by_level"
    if "cc_features" not in payload:
        return None, "missing_payload_tensor"
    return artifact, "ok"


def validate_v3_artifacts_for_build(
    *,
    config_root: Path,
    spec: MolHIVStructuralPreprocessingSpec,
    config_hash: str,
    dataset: Any,
    indices: list[int],
) -> tuple[bool, Counter, dict[str, Any]]:
    stats = Counter()
    totals = Counter()
    expected = set(int(idx) for idx in indices)
    artifact_dir = config_root / "artifacts"
    files = list(artifact_dir.glob("graph_*.pt")) if artifact_dir.exists() else []
    seen = set()
    for path in files:
        try:
            graph_id = int(path.stem.split("_")[1])
        except Exception:
            stats["extra_graph_count"] += 1
            continue
        if graph_id in seen:
            stats["duplicate_graph_count"] += 1
        seen.add(graph_id)
        if graph_id not in expected:
            stats["extra_graph_count"] += 1
    stats["missing_graph_count"] = len(expected - seen)
    stats["artifact_count"] = len(files)
    stats["source_graph_digest_validation"] = "ok"
    for graph_id in sorted(expected):
        path = v3_artifact_path(config_root, graph_id)
        raw = dataset[graph_id]
        raw.graph_id = int(graph_id)
        artifact, reason = validate_v3_artifact(path, raw, spec, config_hash)
        if reason != "ok" or artifact is None:
            if reason == "missing_artifact":
                stats["missing_graph_count"] += 1
            elif reason == "zero_byte_artifact":
                stats["zero_byte_count"] += 1
            elif reason == "corrupt_artifact":
                stats["corrupt_count"] += 1
            elif "mismatch" in reason:
                stats["metadata_mismatch_count"] += 1
                if reason == "metadata_mismatch:source_graph_digest":
                    stats["source_graph_digest_validation"] = "failed"
            else:
                stats["invalid_artifact_count"] += 1
            stats["error"] = stats.get("error", reason)
            continue
        metadata = artifact["metadata"]
        for key in (
            "num_original_directed_edges",
            "num_path_support_edges_built",
            "num_path_support_edges_consumed",
            "num_cycles",
            "num_raw_cycle_node_incidences",
            "num_unique_node_length_memberships",
            "num_directed_cycle_co_membership_pair_occurrences",
            "num_serialized_cc_support_edges",
        ):
            totals[key] += int(metadata.get(key, 0))
        cc_counts = normalize_cc_count_metadata(metadata)
        if cc_counts["num_directed_cycle_co_membership_pair_occurrences"] != "not_recorded":
            totals["num_directed_cycle_co_membership_pair_occurrences"] += int(
                cc_counts["num_directed_cycle_co_membership_pair_occurrences"]
            ) - int(metadata.get("num_directed_cycle_co_membership_pair_occurrences", 0))
    complete = (
        stats["artifact_count"] == len(expected)
        and stats["missing_graph_count"] == 0
        and stats["extra_graph_count"] == 0
        and stats["duplicate_graph_count"] == 0
        and stats["zero_byte_count"] == 0
        and stats["corrupt_count"] == 0
        and stats["metadata_mismatch_count"] == 0
        and stats["invalid_artifact_count"] == 0
    )
    return bool(complete), totals, dict(stats)


def build_v3_manifest_payload(
    *,
    spec: MolHIVStructuralPreprocessingSpec,
    config_hash: str,
    cache_scope: str,
    graph_indices: list[int],
    totals: Counter,
    producer_variant: str,
    producer_contract: MolHIVVariantContract,
    build_status: str,
    cache_complete: bool,
    validation_status: str,
    validation_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validation_stats = validation_stats or {}
    hop_levels = list(range(int(spec.path_hop_start), int(spec.path_hop_end) + 1)) if spec.path_enabled else []
    return {
        "cache_schema_version": spec.cache_schema_version,
        "preprocessing_version": spec.preprocessing_version,
        "artifact_schema_version": spec.artifact_format_version,
        "preprocessing_id": spec.preprocessing_id,
        "config_hash": config_hash,
        "canonical_config_json": spec.canonical_json(),
        "dataset": spec.dataset,
        "dataset_release": spec.dataset_release,
        "dataset_num_graphs": spec.dataset_num_graphs,
        "source_graph_digest_version": spec.source_graph_digest_version,
        "cache_scope": cache_scope,
        "requested_graph_count": len(graph_indices),
        "artifact_count": int(totals.get("artifact_count", 0)),
        "graph_indices": [int(idx) for idx in graph_indices],
        "graph_indices_digest": graph_indices_digest(graph_indices),
        "path_enabled": spec.path_enabled,
        "path_support_semantics": spec.path_support_semantics,
        "path_backend": spec.path_backend,
        "path_hop_start": spec.path_hop_start,
        "path_hop_end": spec.path_hop_end,
        "hop_levels_present": hop_levels,
        "cc_enabled": spec.cc_enabled,
        "cycle_backend": spec.cycle_backend,
        "cc_encoding": spec.cc_encoding,
        "cc_length_bins": list(spec.cc_length_bins),
        "cc_channels": list(spec.cc_channels),
        "cc_value_transform": spec.cc_value_transform,
        "num_original_directed_edges": int(totals.get("num_original_directed_edges", 0)),
        "num_path_support_edges_built": int(totals.get("num_path_support_edges_built", 0)),
        "num_path_support_edges_consumed": int(totals.get("num_path_support_edges_consumed", 0)),
        "num_cycles": int(totals.get("num_cycles", 0)),
        **future_manifest_cc_count_fields(
            num_raw_cycle_node_incidences=int(totals.get("num_raw_cycle_node_incidences", 0)),
            num_unique_node_length_memberships=int(totals.get("num_unique_node_length_memberships", 0)),
            num_directed_cycle_co_membership_pair_occurrences=int(
                totals.get("num_directed_cycle_co_membership_pair_occurrences", 0)
            ),
            num_serialized_cc_support_edges=int(totals.get("num_serialized_cc_support_edges", 0)),
            include_legacy_alias=True,
        ),
        "cc_edge_payload_present": False,
        "cc_edge_payload_consumed": False,
        "cc_feature_payload_consumed": bool(spec.cc_enabled),
        "producer_variant": producer_variant,
        "producer_contract_implementation_id": producer_contract.implementation_id,
        "producer_contract_implementation_version": producer_contract.implementation_version,
        "created_git_commit": git_commit(),
        "created_git_tree": git_tree_hash(),
        "created_worktree_dirty": git_worktree_dirty(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "build_status": build_status,
        "cache_complete": bool(cache_complete),
        "validation_status": validation_status,
        "validated_at": datetime.now().isoformat(timespec="seconds") if validation_status else "",
        "metadata_mismatch_count": int(validation_stats.get("metadata_mismatch_count", 0)),
        "corrupt_count": int(validation_stats.get("corrupt_count", 0)),
        "zero_byte_count": int(validation_stats.get("zero_byte_count", 0)),
        "missing_graph_count": int(validation_stats.get("missing_graph_count", 0)),
        "extra_graph_count": int(validation_stats.get("extra_graph_count", 0)),
        "duplicate_graph_count": int(validation_stats.get("duplicate_graph_count", 0)),
        "source_graph_digest_validation": validation_stats.get("source_graph_digest_validation", ""),
    }


def _v3_manifest_expected_pairs(
    spec: MolHIVStructuralPreprocessingSpec,
    config_hash: str,
    cache_scope: str,
    graph_indices: list[int],
) -> dict[str, Any]:
    return {
        "cache_schema_version": spec.cache_schema_version,
        "preprocessing_version": spec.preprocessing_version,
        "artifact_schema_version": spec.artifact_format_version,
        "preprocessing_id": spec.preprocessing_id,
        "config_hash": config_hash,
        "canonical_config_json": spec.canonical_json(),
        "dataset": spec.dataset,
        "dataset_release": spec.dataset_release,
        "dataset_num_graphs": spec.dataset_num_graphs,
        "cache_scope": cache_scope,
        "requested_graph_count": len(graph_indices),
        "graph_indices": [int(idx) for idx in graph_indices],
        "graph_indices_digest": graph_indices_digest(graph_indices),
    }


def validate_v3_cache(
    *,
    config_root: Path,
    spec: MolHIVStructuralPreprocessingSpec,
    config_hash: str,
    dataset: Any | None,
    indices: list[int],
    cache_scope: str,
    require_full_scope: bool = False,
    write_validation: bool = False,
) -> dict[str, Any]:
    start = time.perf_counter()
    manifest, status = load_manifest(v3_manifest_path(config_root))
    stats = Counter()
    stats["cache_schema_version"] = spec.cache_schema_version
    stats["preprocessing_version"] = spec.preprocessing_version
    stats["preprocessing_id"] = spec.preprocessing_id
    stats["structural_config_hash"] = config_hash
    stats["cache_manifest_path"] = str(v3_manifest_path(config_root))
    stats["cache_scope"] = cache_scope
    stats["graph_indices_digest"] = graph_indices_digest(indices)
    stats["cache_validation_status"] = "invalid"
    stats["source_graph_digest_validation"] = "failed"
    if require_full_scope and cache_scope != "full_dataset":
        stats["error"] = "wrong_scope:bounded_smoke_cannot_satisfy_full_dataset"
        stats["cache_complete"] = False
        stats["cache_state"] = "invalid"
        return dict(stats)
    if status != "ok" or manifest is None:
        stats["error"] = status
        stats["cache_complete"] = False
        stats["cache_state"] = "invalid"
        return dict(stats)
    expected = _v3_manifest_expected_pairs(spec, config_hash, cache_scope, indices)
    for key, value in expected.items():
        if manifest.get(key) != value:
            stats["metadata_mismatch_count"] += 1
            stats["error"] = f"manifest_mismatch:{key}"
    if cache_scope == "full_dataset":
        if len(indices) != spec.dataset_num_graphs or sorted(indices) != list(range(spec.dataset_num_graphs)):
            stats["metadata_mismatch_count"] += 1
            stats["error"] = stats.get("error", "full_scope_indices_mismatch")
    elif cache_scope == "bounded_smoke":
        if not indices:
            stats["metadata_mismatch_count"] += 1
            stats["error"] = stats.get("error", "empty_bounded_smoke_scope")
    else:
        stats["metadata_mismatch_count"] += 1
        stats["error"] = stats.get("error", f"unknown_cache_scope:{cache_scope}")
    if manifest.get("build_status") != "complete" or manifest.get("cache_complete") is not True:
        stats["error"] = stats.get("error", "incomplete_manifest")
    artifact_dir = config_root / "artifacts"
    files = list(artifact_dir.glob("graph_*.pt")) if artifact_dir.exists() else []
    ids = []
    seen = set()
    for path in files:
        try:
            graph_id = int(path.stem.split("_")[1])
        except Exception:
            stats["extra_graph_count"] += 1
            continue
        if graph_id in seen:
            stats["duplicate_graph_count"] += 1
        seen.add(graph_id)
        ids.append(graph_id)
    expected_ids = set(int(idx) for idx in indices)
    stats["extra_graph_count"] += len(set(ids) - expected_ids)
    stats["missing_graph_count"] = len(expected_ids - set(ids))
    stats["artifact_count"] = len(files)
    totals = Counter()
    for graph_id in sorted(expected_ids):
        path = v3_artifact_path(config_root, graph_id)
        if not path.exists():
            continue
        if path.stat().st_size == 0:
            stats["zero_byte_count"] += 1
            continue
        data = dataset[graph_id] if dataset is not None else None
        if data is not None:
            data.graph_id = int(graph_id)
            artifact, reason = validate_v3_artifact(path, data, spec, config_hash)
        else:
            try:
                artifact = torch.load(path, map_location="cpu", weights_only=False)
                reason = "ok"
            except Exception:
                artifact = None
                reason = "corrupt_artifact"
        if reason != "ok" or artifact is None:
            if reason == "corrupt_artifact":
                stats["corrupt_count"] += 1
            elif "mismatch" in reason:
                stats["metadata_mismatch_count"] += 1
                stats["error"] = stats.get("error", reason)
            elif reason == "zero_byte_artifact":
                stats["zero_byte_count"] += 1
            else:
                stats["invalid_artifact_count"] += 1
                stats["error"] = stats.get("error", reason)
            continue
        metadata = artifact["metadata"]
        for key in (
            "num_original_directed_edges",
            "num_path_support_edges_built",
            "num_path_support_edges_consumed",
            "num_cycles",
            "num_raw_cycle_node_incidences",
            "num_unique_node_length_memberships",
            "num_directed_cycle_co_membership_pair_occurrences",
            "num_serialized_cc_support_edges",
        ):
            totals[key] += int(metadata.get(key, 0))
        cc_counts = normalize_cc_count_metadata(metadata)
        if cc_counts["num_directed_cycle_co_membership_pair_occurrences"] != "not_recorded":
            totals["num_directed_cycle_co_membership_pair_occurrences"] += int(
                cc_counts["num_directed_cycle_co_membership_pair_occurrences"]
            ) - int(metadata.get("num_directed_cycle_co_membership_pair_occurrences", 0))
    for key, value in totals.items():
        stats[key] = value
    try:
        manifest_cc_counts = normalize_cc_count_metadata(manifest)
    except ValueError:
        manifest_cc_counts = {
            "num_directed_cycle_co_membership_pair_occurrences": "not_recorded",
            "cc_count_metadata_semantics_version": CC_COUNT_METADATA_SEMANTICS_VERSION,
        }
        stats["metadata_mismatch_count"] += 1
        stats["error"] = stats.get("error", "manifest_mismatch:cc_count_metadata")
    audit_counts = (
        V3_AUDIT_DERIVED_CC_COUNTS.get(config_hash, {})
        if cache_scope == "full_dataset" and len(indices) == spec.dataset_num_graphs
        else {}
    )
    for key in (
        "num_raw_cycle_node_incidences",
        "num_unique_node_length_memberships",
        "num_directed_cycle_co_membership_pair_occurrences",
        "num_serialized_cc_support_edges",
    ):
        if int(stats.get(key, 0) or 0) == 0 and key in audit_counts:
            stats[key] = int(audit_counts[key])
    if audit_counts:
        stats["cc_count_metadata_provenance"] = audit_counts["cc_count_metadata_provenance"]
    if manifest_cc_counts["num_directed_cycle_co_membership_pair_occurrences"] != "not_recorded":
        stats["legacy_num_cc_memberships"] = manifest_cc_counts.get("legacy_num_cc_memberships", "")
        stats["cc_count_metadata_semantics_version"] = manifest_cc_counts[
            "cc_count_metadata_semantics_version"
        ]
        stats["num_directed_cycle_co_membership_pair_occurrences"] = int(
            audit_counts.get(
                "num_directed_cycle_co_membership_pair_occurrences",
                manifest_cc_counts["num_directed_cycle_co_membership_pair_occurrences"],
            )
        )
    else:
        stats["cc_count_metadata_semantics_version"] = manifest_cc_counts[
            "cc_count_metadata_semantics_version"
        ]
        stats["num_directed_cycle_co_membership_pair_occurrences"] = "not_recorded"
    stats["num_serialized_cc_support_edges"] = int(stats.get("num_serialized_cc_support_edges", 0))
    stats["num_cc_support_edges"] = stats["num_serialized_cc_support_edges"]
    stats["cc_edge_payload_present"] = False
    stats["cc_edge_payload_consumed"] = False
    stats["cc_feature_payload_consumed"] = bool(spec.cc_enabled)
    complete = (
        stats["metadata_mismatch_count"] == 0
        and stats["corrupt_count"] == 0
        and stats["zero_byte_count"] == 0
        and stats["missing_graph_count"] == 0
        and stats["extra_graph_count"] == 0
        and stats["duplicate_graph_count"] == 0
        and stats["invalid_artifact_count"] == 0
        and int(manifest.get("artifact_count", -1)) == len(expected_ids)
        and int(stats["artifact_count"]) == len(expected_ids)
        and manifest.get("build_status") == "complete"
        and manifest.get("cache_complete") is True
    )
    for key in (
        "num_original_directed_edges",
        "num_path_support_edges_built",
        "num_path_support_edges_consumed",
        "num_cycles",
        "num_raw_cycle_node_incidences",
        "num_unique_node_length_memberships",
        "num_directed_cycle_co_membership_pair_occurrences",
        "num_serialized_cc_support_edges",
    ):
        manifest_value = manifest_cc_counts["num_directed_cycle_co_membership_pair_occurrences"] if key == "num_directed_cycle_co_membership_pair_occurrences" else manifest.get(key, 0)
        if manifest_value == "not_recorded" and key in {"num_raw_cycle_node_incidences", "num_unique_node_length_memberships"}:
            continue
        if int(manifest_value or 0) != int(totals.get(key, 0)):
            complete = False
            stats["metadata_mismatch_count"] += 1
            stats["error"] = stats.get("error", f"manifest_mismatch:{key}")
    stats["cache_complete"] = bool(complete)
    stats["build_status"] = "complete" if complete else "invalid"
    stats["cache_state"] = "warm" if complete else "invalid"
    stats["cache_validation_status"] = "valid" if complete else "invalid"
    stats["validation_status"] = stats["cache_validation_status"]
    stats["source_graph_digest_validation"] = "ok" if complete else "failed"
    stats["cache_provenance_status"] = "v3_validated" if complete else "invalid"
    stats["error"] = "" if complete else stats.get("error", "cache_validation_failed")
    stats["validation_time_sec"] = time.perf_counter() - start
    stats["created_git_commit"] = manifest.get("created_git_commit", "")
    stats["created_git_tree"] = manifest.get("created_git_tree", "")
    stats["validated_by_git_commit"] = git_commit()
    stats["validated_by_git_tree"] = git_tree_hash()
    if write_validation:
        atomic_write_json(config_root / "validation.json", dict(stats))
    return dict(stats)


def load_v3_cache(
    *,
    dataset: Any,
    indices: list[int],
    spec: MolHIVStructuralPreprocessingSpec,
    config_hash: str,
    cache_root: str | Path,
    cache_scope: str,
    require_full_scope: bool = False,
) -> tuple[list[Data], dict[str, Any]]:
    config_root = v3_config_root(cache_root, spec, config_hash)
    validation = validate_v3_cache(
        config_root=config_root,
        spec=spec,
        config_hash=config_hash,
        dataset=dataset,
        indices=indices,
        cache_scope=cache_scope,
        require_full_scope=require_full_scope,
        write_validation=False,
    )
    if not validation.get("cache_complete"):
        raise RuntimeError(f"V3 cache validation failed for {spec.preprocessing_id}: {validation.get('error')}")
    rows = []
    stats = Counter()
    load_start = time.perf_counter()
    for idx in indices:
        raw = dataset[idx]
        raw.graph_id = int(idx)
        artifact, reason = validate_v3_artifact(v3_artifact_path(config_root, idx), raw, spec, config_hash)
        if reason != "ok" or artifact is None:
            raise RuntimeError(f"V3 artifact validation failed for graph {idx}: {reason}")
        prepared, meta = apply_v3_artifact(raw, artifact)
        rows.append(prepared)
        for key in (
            "num_chordless_cycles",
            "num_cp_support_edges",
            "num_cc_support_edges",
            "num_cycles",
            "num_raw_cycle_node_incidences",
            "num_unique_node_length_memberships",
            "num_directed_cycle_co_membership_pair_occurrences",
            "num_serialized_cc_support_edges",
            "num_path_support_edges_built",
            "num_path_support_edges_consumed",
            "num_original_directed_edges",
        ):
            stats[key] += int(meta.get(key, 0))
        stats["legacy_num_cc_memberships"] += int(meta.get("legacy_num_cc_memberships") or 0)
    validation.update(stats)
    validation["cache_hit"] = len(indices)
    validation["cache_miss"] = 0
    validation["cold_preprocess_time_sec"] = 0.0
    validation["warm_artifact_load_time_sec"] = time.perf_counter() - load_start
    validation["edge_index_preserved"] = True
    validation["edge_attr_preserved"] = True
    validation["hop_levels_present"] = "|".join(str(level) for level in (range(int(spec.path_hop_start), int(spec.path_hop_end) + 1) if spec.path_enabled else []))
    validation["path_hop_end"] = spec.path_hop_end if spec.path_hop_end is not None else ""
    return rows, validation


def build_v3_cache(
    *,
    dataset: Any,
    indices: list[int],
    spec: MolHIVStructuralPreprocessingSpec,
    config_hash: str,
    cache_root: str | Path,
    cache_scope: str,
    producer_variant: str,
    producer_contract: MolHIVVariantContract,
    path_radius: int,
    cycle_radius: int,
    lock_timeout_sec: float = 0.0,
) -> dict[str, Any]:
    config_root = v3_config_root(cache_root, spec, config_hash)
    config_root.mkdir(parents=True, exist_ok=True)
    lock_path = config_root / "build.lock"
    lock_handle = lock_path.open("w", encoding="utf-8")
    lock_start = time.perf_counter()
    while True:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.perf_counter() - lock_start >= lock_timeout_sec:
                raise RuntimeError(f"V3 cache build lock is held for {config_root}")
            time.sleep(0.1)
    started_at = datetime.now().isoformat(timespec="seconds")
    try:
        artifact_dir = config_root / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            config_root / "build_state.json",
            _v3_build_state_payload(
                status="building",
                spec=spec,
                config_hash=config_hash,
                cache_scope=cache_scope,
                expected_artifact_count=len(indices),
                started_at=started_at,
            ),
        )
        totals = Counter()
        written = 0
        for idx in indices:
            raw = dataset[idx]
            raw.graph_id = int(idx)
            prepared, meta = prepare_graph(raw, graph_id=idx, variant=producer_variant, path_radius=path_radius, cycle_radius=cycle_radius, contract=producer_contract)
            artifact = v3_artifact_payload(raw, prepared, meta, spec, config_hash, idx)
            atomic_torch_save(v3_artifact_path(config_root, idx), artifact)
            counts = artifact["metadata"]
            totals["artifact_count"] += 1
            for key in (
                "num_original_directed_edges",
                "num_path_support_edges_built",
                "num_path_support_edges_consumed",
                "num_cycles",
                "num_raw_cycle_node_incidences",
                "num_unique_node_length_memberships",
                "num_directed_cycle_co_membership_pair_occurrences",
                "num_serialized_cc_support_edges",
            ):
                totals[key] += int(counts.get(key, 0))
            written += 1
            atomic_write_json(
                config_root / "build_state.json",
                _v3_build_state_payload(
                    status="building",
                    spec=spec,
                    config_hash=config_hash,
                    cache_scope=cache_scope,
                    expected_artifact_count=len(indices),
                    written_artifact_count=written,
                    started_at=started_at,
                ),
            )
        build_valid, validated_totals, validation_stats = validate_v3_artifacts_for_build(
            config_root=config_root,
            spec=spec,
            config_hash=config_hash,
            dataset=dataset,
            indices=indices,
        )
        if not build_valid:
            atomic_write_json(
                config_root / "build_state.json",
                _v3_build_state_payload(
                    status="failed",
                    spec=spec,
                    config_hash=config_hash,
                    cache_scope=cache_scope,
                    expected_artifact_count=len(indices),
                    written_artifact_count=written,
                    error=validation_stats.get("error", "validation_failed"),
                    started_at=started_at,
                ),
            )
            raise RuntimeError(f"V3 cache validation failed after build: {validation_stats.get('error', 'validation_failed')}")
        for key in validated_totals:
            totals[key] = validated_totals[key]
        atomic_write_json(
            v3_manifest_path(config_root),
            build_v3_manifest_payload(
                spec=spec,
                config_hash=config_hash,
                cache_scope=cache_scope,
                graph_indices=indices,
                totals=totals,
                producer_variant=producer_variant,
                producer_contract=producer_contract,
                build_status="complete",
                cache_complete=True,
                validation_status="valid",
                validation_stats={
                    **validation_stats,
                    "source_graph_digest_validation": "ok",
                },
            ),
        )
        validation = validate_v3_cache(
            config_root=config_root,
            spec=spec,
            config_hash=config_hash,
            dataset=dataset,
            indices=indices,
            cache_scope=cache_scope,
            write_validation=True,
        )
        if not validation.get("cache_complete"):
            raise RuntimeError(f"V3 cache validation failed after manifest publication: {validation.get('error')}")
        atomic_write_json(
            config_root / "build_state.json",
            _v3_build_state_payload(
                status="complete",
                spec=spec,
                config_hash=config_hash,
                cache_scope=cache_scope,
                expected_artifact_count=len(indices),
                written_artifact_count=written,
                started_at=started_at,
            ),
        )
        validation["cache_root"] = str(config_root)
        return validation
    except Exception as exc:
        atomic_write_json(
            config_root / "build_state.json",
            _v3_build_state_payload(
                status="failed",
                spec=spec,
                config_hash=config_hash,
                cache_scope=cache_scope,
                expected_artifact_count=len(indices),
                error=str(exc),
                started_at=started_at,
            ),
        )
        raise
    finally:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        lock_handle.close()

def v2_config_root(cache_root: str | Path, config: dict[str, Any], config_hash: str) -> Path:
    return (
        Path(cache_root)
        / "prepared_v2"
        / str(config["variant"])
        / f"K{config['path_radius_K']}_R{config['cycle_radius_R']}"
        / config_hash
    )


def v2_artifact_path(config_root: Path, graph_id: int) -> Path:
    return config_root / "artifacts" / f"graph_{int(graph_id):08d}.pt"


def artifact_index_digest(rows: list[dict]) -> str:
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_dataset(data_root: str | Path, *, with_evaluator: bool = True) -> tuple[Any, dict, Any]:
    from ogb.graphproppred import PygGraphPropPredDataset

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
    evaluator = None
    if with_evaluator:
        from ogb.graphproppred import Evaluator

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
    dataset, split, _ = load_dataset(args.data_root, with_evaluator=False)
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


def matched_seed_deltas(rows: list[dict], treatment_variant: str, control_variant: str, metric_field: str) -> list[dict]:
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


def paired_delta_ci(
    rows: list[dict],
    *,
    treatment_variant: str,
    control_variant: str,
    metric_field: str,
    study_id: str,
    comparison_group_id: str,
    comparison_spec: study_results.MolHIVComparisonSpec,
) -> dict[str, Any]:
    return study_results.paired_delta_ci(
        rows,
        treatment_variant=treatment_variant,
        control_variant=control_variant,
        metric_field=metric_field,
        study_id=study_id,
        comparison_group_id=comparison_group_id,
        comparison_spec=comparison_spec,
    )


def variant_uses_structural_cache(variant: str) -> bool:
    contract = require_molhiv_contract(variant)
    return bool(contract.use_pathmask or contract.use_ccfeat)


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


def chordless_cycle_features(graph: nx.Graph, cycle_radius: int) -> tuple[torch.Tensor, int, float, float, dict[str, int]]:
    cycle_start = time.perf_counter()
    cycles = [tuple(cycle) for cycle in nx.chordless_cycles(graph, length_bound=max(3, int(cycle_radius)))]
    cycle_time = time.perf_counter() - cycle_start
    feat_start = time.perf_counter()
    lengths = list(range(3, max(3, int(cycle_radius)) + 1))
    col = {length: idx for idx, length in enumerate(lengths)}
    counts = torch.zeros((graph.number_of_nodes(), len(lengths)), dtype=torch.float)
    kept_cycles = []
    for cycle in cycles:
        c = col.get(len(cycle))
        if c is None:
            continue
        kept_cycles.append(cycle)
        for node in cycle:
            counts[int(node), c] += 1.0
    binary = (counts > 0).float()
    feat = torch.cat([binary, torch.log1p(counts)], dim=1)
    metrics = cc_count_metrics_from_cycles(
        kept_cycles,
        binary,
        num_serialized_cc_support_edges=node_feature_only_serialized_cc_support_edges(),
    )
    return feat, len(kept_cycles), cycle_time, time.perf_counter() - feat_start, metrics


def paperlike_binary_cycle_features(graph: nx.Graph) -> tuple[torch.Tensor, int, float, float, dict[str, int]]:
    cycle_start = time.perf_counter()
    cycles = [tuple(cycle) for cycle in nx.chordless_cycles(graph, length_bound=11)]
    cycle_time = time.perf_counter() - cycle_start
    feat_start = time.perf_counter()
    bins = list(range(4, 12))
    col = {length: idx for idx, length in enumerate(bins)}
    feat = torch.zeros((graph.number_of_nodes(), len(bins)), dtype=torch.float)
    kept_cycles = []
    for cycle in cycles:
        c = col.get(len(cycle))
        if c is None:
            continue
        kept_cycles.append(cycle)
        for node in cycle:
            feat[int(node), c] = 1.0
    metrics = cc_count_metrics_from_cycles(
        kept_cycles,
        feat,
        num_serialized_cc_support_edges=node_feature_only_serialized_cc_support_edges(),
    )
    return feat, len(kept_cycles), cycle_time, time.perf_counter() - feat_start, metrics


def prepare_graph(
    data: Data,
    *,
    graph_id: int,
    variant: str,
    path_radius: int,
    cycle_radius: int,
    contract: MolHIVVariantContract | None = None,
) -> tuple[Data, dict]:
    contract = contract or require_molhiv_contract(variant)
    original_edge_index = data.edge_index.detach().cpu().clone()
    original_edge_attr = data.edge_attr.detach().cpu().clone() if getattr(data, "edge_attr", None) is not None else None
    out = data.clone()
    graph = graph_to_nx(data)
    cc_bins = cc_feature_bins_for_variant(variant, cycle_radius, contract=contract)
    cc_channels = cc_feature_channels_for_variant(variant, cycle_radius, contract=contract)
    meta = {
        "num_chordless_cycles": 0,
        "num_cp_support_edges": 0,
        "num_cc_support_edges": 0,
        "num_raw_cycle_node_incidences": 0,
        "num_unique_node_length_memberships": 0,
        "num_directed_cycle_co_membership_pair_occurrences": 0,
        "num_serialized_cc_support_edges": 0,
        "cc_count_metadata_semantics_version": CC_COUNT_METADATA_SEMANTICS_VERSION,
        "path_compile_time_sec": 0.0,
        "cycle_enum_time_sec": 0.0,
        "feature_build_time_sec": 0.0,
        "preprocess_time_sec": 0.0,
        "edge_index_preserved": True,
        "edge_attr_preserved": True,
        "path_support_semantics": contract.path_support_semantics,
        "path_hop_start": contract.path_hop_start,
        "path_hop_end": int(path_radius) if contract.use_pathmask else 0,
        "produced_hop_tensors": "",
        "cc_encoding": contract.cc_encoding,
        "cc_length_bins": "|".join(str(item) for item in cc_bins),
        "cc_feature_channels": "|".join(cc_channels),
    }
    total_start = time.perf_counter()
    if contract.use_pathmask:
        if contract.path_support_semantics not in {"bfs_exact_hops_1_to_K", "bfs_exact_hops_2_to_K"}:
            raise NotImplementedError(
                f"MolHIV variant {variant!r} requested unsupported path semantics "
                f"{contract.path_support_semantics!r}; refusing silent fallback to BFS tensors."
            )
        path_start = time.perf_counter()
        hops = bfs_hop_edge_index(graph, path_radius)
        meta["path_compile_time_sec"] = time.perf_counter() - path_start
        selected_hops = {
            hop: edge_index
            for hop, edge_index in hops.items()
            if int(hop) >= int(contract.path_hop_start)
        }
        for hop, edge_index in hops.items():
            if hop not in selected_hops:
                continue
            setattr(out, f"hop_edge_index_{hop}", edge_index)
        meta["produced_hop_tensors"] = "|".join(str(hop) for hop in sorted(selected_hops))
        meta["num_cp_support_edges"] = sum(int(edge_index.size(1)) for edge_index in selected_hops.values())
    if contract.use_ccfeat:
        if contract.cc_encoding == "cycle_length_4_to_11_binary":
            feat, ncycles, cycle_t, feat_t, cc_metrics = paperlike_binary_cycle_features(graph)
        elif contract.cc_encoding == "cycle_length_3_to_R_binary_logcount":
            feat, ncycles, cycle_t, feat_t, cc_metrics = chordless_cycle_features(graph, cycle_radius)
        else:
            raise NotImplementedError(
                f"MolHIV variant {variant!r} requested unsupported CC semantics "
                f"{contract.cc_encoding!r}; refusing silent fallback."
            )
        out.ccfeat = feat
        meta["num_chordless_cycles"] = ncycles
        meta["cycle_enum_time_sec"] = cycle_t
        meta["feature_build_time_sec"] = feat_t
        meta.update(cc_metrics)
        meta["num_cc_support_edges"] = cc_metrics["num_serialized_cc_support_edges"]
    else:
        out.ccfeat = torch.zeros((int(out.num_nodes), 0), dtype=torch.float)
    meta["preprocess_time_sec"] = time.perf_counter() - total_start
    meta["edge_index_preserved"] = torch.equal(original_edge_index, out.edge_index.detach().cpu())
    if original_edge_attr is not None:
        meta["edge_attr_preserved"] = torch.equal(original_edge_attr, out.edge_attr.detach().cpu())
    out.graph_id = int(graph_id)
    return out, meta


def v2_artifact_payload(data: Data, prepared: Data, meta: dict, config: dict[str, Any], config_hash: str, graph_id: int) -> dict:
    original_edge_attr = data.edge_attr.detach().cpu() if getattr(data, "edge_attr", None) is not None else None
    hop_levels = sorted(
        int(name.rsplit("_", 1)[1])
        for name in prepared.keys()
        if str(name).startswith("hop_edge_index_") and isinstance(getattr(prepared, str(name)), torch.Tensor)
    )
    artifact_meta = {
        "artifact_schema_version": int(config["cache_schema_version"]),
        "preprocessing_version": config["preprocessing_version"],
        "dataset": config["dataset"],
        "dataset_release": config["dataset_release"],
        "graph_id": int(graph_id),
        "variant": config["variant"],
        "path_radius_K": int(config["path_radius_K"]),
        "cycle_radius_R": int(config["cycle_radius_R"]),
        "pathmask_backend": config["pathmask_backend"],
        "path_enum_backend": config["path_enum_backend"],
        "cycle_enum_backend": config["cycle_enum_backend"],
        "config_hash": config_hash,
        "source_graph_digest": source_graph_digest(data),
        "original_edge_index_digest": tensor_digest(data.edge_index),
        "original_edge_attr_digest": tensor_digest(original_edge_attr),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_chordless_cycles": int(meta.get("num_chordless_cycles", 0)),
        "num_cp_support_edges": int(meta.get("num_cp_support_edges", 0)),
        "num_cc_support_edges": int(meta.get("num_cc_support_edges", 0)),
        "ccfeat_dim": int(prepared.ccfeat.size(1)) if hasattr(prepared, "ccfeat") else 0,
        "hop_levels_present": hop_levels,
        "path_support_semantics": meta.get("path_support_semantics", "none"),
        "path_hop_start": int(meta.get("path_hop_start", 0) or 0),
        "produced_hop_tensors": meta.get("produced_hop_tensors", ""),
        "cc_encoding": meta.get("cc_encoding", "none"),
        "cc_length_bins": meta.get("cc_length_bins", ""),
        "cc_feature_channels": meta.get("cc_feature_channels", ""),
        "edge_index_preserved": bool(meta.get("edge_index_preserved", False)),
        "edge_attr_preserved": bool(meta.get("edge_attr_preserved", False)),
        "created_git_commit": git_commit(),
        "path_compile_time_sec": float(meta.get("path_compile_time_sec", 0.0)),
        "cycle_enum_time_sec": float(meta.get("cycle_enum_time_sec", 0.0)),
        "feature_build_time_sec": float(meta.get("feature_build_time_sec", 0.0)),
        "preprocess_time_sec": float(meta.get("preprocess_time_sec", 0.0)),
    }
    payload = {
        "metadata": artifact_meta,
        "payload": {
            "ccfeat": prepared.ccfeat.detach().cpu().clone() if hasattr(prepared, "ccfeat") else torch.empty((int(data.num_nodes), 0), dtype=torch.float),
            "hop_edge_index": {
                int(level): getattr(prepared, f"hop_edge_index_{level}").detach().cpu().clone()
                for level in hop_levels
            },
        },
    }
    return payload


def apply_v2_artifact(data: Data, artifact: dict) -> tuple[Data, dict]:
    metadata = artifact["metadata"]
    payload = artifact["payload"]
    out = data.clone()
    out.graph_id = int(metadata["graph_id"])
    out.ccfeat = payload.get("ccfeat", torch.empty((int(out.num_nodes), 0), dtype=torch.float)).clone()
    for level, edge_index in payload.get("hop_edge_index", {}).items():
        setattr(out, f"hop_edge_index_{int(level)}", edge_index.clone())
    meta = {
        "num_chordless_cycles": int(metadata.get("num_chordless_cycles", 0)),
        "num_cp_support_edges": int(metadata.get("num_cp_support_edges", 0)),
        "num_cc_support_edges": int(metadata.get("num_cc_support_edges", 0)),
        "path_compile_time_sec": float(metadata.get("path_compile_time_sec", 0.0)),
        "cycle_enum_time_sec": float(metadata.get("cycle_enum_time_sec", 0.0)),
        "feature_build_time_sec": float(metadata.get("feature_build_time_sec", 0.0)),
        "preprocess_time_sec": float(metadata.get("preprocess_time_sec", 0.0)),
        "edge_index_preserved": bool(metadata.get("edge_index_preserved", False)),
        "edge_attr_preserved": bool(metadata.get("edge_attr_preserved", False)),
        "ccfeat_dim": int(metadata.get("ccfeat_dim", 0)),
        "hop_levels_present": list(metadata.get("hop_levels_present", [])),
        "source_graph_digest_validation": "ok",
    }
    return out, meta


def validate_v2_artifact(path: Path, data: Data, config: dict[str, Any], config_hash: str, manifest: dict | None = None) -> tuple[dict | None, str]:
    if not path.exists():
        return None, "missing_artifact"
    if path.stat().st_size == 0:
        return None, "zero_byte_artifact"
    try:
        artifact = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None, "corrupt_artifact"
    if not isinstance(artifact, dict) or "metadata" not in artifact or "payload" not in artifact:
        return None, "invalid_artifact_shape"
    metadata = artifact["metadata"]
    required = [
        "artifact_schema_version", "preprocessing_version", "dataset", "dataset_release",
        "graph_id", "variant", "path_radius_K", "cycle_radius_R", "pathmask_backend",
        "path_enum_backend", "cycle_enum_backend", "config_hash", "source_graph_digest",
        "original_edge_index_digest", "original_edge_attr_digest", "num_nodes", "num_edges",
        "edge_index_preserved", "edge_attr_preserved",
    ]
    for key in required:
        if key not in metadata:
            return None, f"missing_metadata:{key}"
    checks = {
        "artifact_schema_version": int(config["cache_schema_version"]),
        "preprocessing_version": config["preprocessing_version"],
        "dataset": config["dataset"],
        "dataset_release": config["dataset_release"],
        "variant": config["variant"],
        "path_radius_K": int(config["path_radius_K"]),
        "cycle_radius_R": int(config["cycle_radius_R"]),
        "pathmask_backend": config["pathmask_backend"],
        "path_enum_backend": config["path_enum_backend"],
        "cycle_enum_backend": config["cycle_enum_backend"],
        "config_hash": config_hash,
    }
    for key, expected in checks.items():
        if metadata.get(key) != expected:
            return None, f"metadata_mismatch:{key}"
    if int(metadata["graph_id"]) != int(getattr(data, "graph_id", metadata["graph_id"])):
        return None, "graph_id_mismatch"
    if metadata["source_graph_digest"] != source_graph_digest(data):
        return None, "source_graph_digest_mismatch"
    if metadata["original_edge_index_digest"] != tensor_digest(data.edge_index):
        return None, "edge_index_digest_mismatch"
    edge_attr = data.edge_attr if getattr(data, "edge_attr", None) is not None else None
    if metadata["original_edge_attr_digest"] != tensor_digest(edge_attr):
        return None, "edge_attr_digest_mismatch"
    if not metadata.get("edge_index_preserved") or not metadata.get("edge_attr_preserved"):
        return None, "edge_preservation_failed"
    payload = artifact["payload"]
    if "ccfeat" not in payload or "hop_edge_index" not in payload:
        return None, "missing_payload_tensor"
    if manifest is not None and metadata.get("config_hash") != manifest.get("config_hash"):
        return None, "manifest_artifact_hash_mismatch"
    return artifact, "ok"


def build_manifest_payload(
    *,
    config: dict[str, Any],
    config_hash: str,
    expected_graph_count: int,
    completed_graph_count: int,
    artifact_file_count: int,
    artifact_index_rows: list[dict],
    totals: Counter,
    build_status: str,
    cache_complete: bool,
    created_git_commit: str,
    created_timestamp: str | None = None,
) -> dict:
    return {
        "cache_schema_version": int(config["cache_schema_version"]),
        "preprocessing_version": config["preprocessing_version"],
        "dataset": config["dataset"],
        "dataset_release": config["dataset_release"],
        "variant": config["variant"],
        "K": int(config["path_radius_K"]),
        "R": int(config["cycle_radius_R"]),
        "pathmask_backend": config["pathmask_backend"],
        "path_enum_backend": config["path_enum_backend"],
        "cycle_enum_backend": config["cycle_enum_backend"],
        "ccfeat_variant": config["ccfeat_variant"],
        "config_hash": config_hash,
        "canonical_config_json": json.dumps(config, sort_keys=True, separators=(",", ":")),
        "created_git_commit": created_git_commit,
        "created_timestamp": created_timestamp or datetime.now().isoformat(timespec="seconds"),
        "expected_graph_count": int(expected_graph_count),
        "completed_graph_count": int(completed_graph_count),
        "artifact_file_count": int(artifact_file_count),
        "artifact_index_digest": artifact_index_digest(artifact_index_rows),
        "total_num_chordless_cycles": int(totals.get("num_chordless_cycles", 0)),
        "total_num_cp_support_edges": int(totals.get("num_cp_support_edges", 0)),
        "total_num_cc_support_edges": int(totals.get("num_cc_support_edges", 0)),
        "cache_complete": bool(cache_complete),
        "build_status": build_status,
    }


def load_manifest(path: Path) -> tuple[dict | None, str]:
    if not path.exists():
        return None, "missing_manifest"
    try:
        return json.loads(path.read_text(encoding="utf-8")), "ok"
    except Exception:
        return None, "corrupt_manifest"


def validate_v2_manifest(
    *,
    config_root: Path,
    config: dict[str, Any],
    config_hash: str,
    dataset: Any | None,
    indices: list[int],
    strict_graph_count: bool = False,
) -> dict[str, Any]:
    start = time.perf_counter()
    manifest, status = load_manifest(config_root / "cache_manifest.json")
    stats = Counter()
    stats["expected_graph_count"] = len(indices)
    stats["validation_time_sec"] = 0.0
    if status != "ok" or manifest is None:
        stats["build_status"] = "invalid"
        stats["cache_complete"] = False
        stats["cache_state"] = "invalid"
        stats["error"] = status
        stats["validation_time_sec"] = time.perf_counter() - start
        return dict(stats)
    expected_pairs = {
        "cache_schema_version": int(config["cache_schema_version"]),
        "preprocessing_version": config["preprocessing_version"],
        "dataset": config["dataset"],
        "dataset_release": config["dataset_release"],
        "variant": config["variant"],
        "K": int(config["path_radius_K"]),
        "R": int(config["cycle_radius_R"]),
        "config_hash": config_hash,
    }
    for key, expected in expected_pairs.items():
        if manifest.get(key) != expected:
            stats["metadata_mismatch_count"] += 1
            stats["error"] = f"manifest_mismatch:{key}"
    if manifest.get("build_status") != "complete" or manifest.get("cache_complete") is not True:
        stats["error"] = stats.get("error", "incomplete_manifest")
    artifact_dir = config_root / "artifacts"
    files = list(artifact_dir.glob("graph_*.pt")) if artifact_dir.exists() else []
    ids = []
    seen = set()
    duplicate_count = 0
    extra_count = 0
    for path in files:
        try:
            graph_id = int(path.stem.split("_")[1])
        except Exception:
            extra_count += 1
            continue
        if graph_id in seen:
            duplicate_count += 1
        seen.add(graph_id)
        ids.append(graph_id)
    expected_ids = set(int(idx) for idx in indices)
    extra_count += len(set(ids) - expected_ids)
    missing = sorted(expected_ids - set(ids))
    stats["artifact_file_count"] = len(files)
    stats["completed_graph_count"] = len(set(ids).intersection(expected_ids))
    stats["missing_graph_count"] = len(missing)
    stats["extra_graph_count"] = extra_count
    stats["duplicate_graph_count"] = duplicate_count
    totals = Counter()
    index_rows = []
    for graph_id in sorted(expected_ids):
        path = v2_artifact_path(config_root, graph_id)
        if not path.exists():
            continue
        if path.stat().st_size == 0:
            stats["zero_byte_count"] += 1
            continue
        data = dataset[graph_id] if dataset is not None else None
        if data is not None:
            data.graph_id = int(graph_id)
            artifact, reason = validate_v2_artifact(path, data, config, config_hash, manifest)
        else:
            try:
                artifact = torch.load(path, map_location="cpu", weights_only=False)
                reason = "ok"
            except Exception:
                artifact = None
                reason = "corrupt_artifact"
        if reason != "ok" or artifact is None:
            if reason == "corrupt_artifact":
                stats["corrupt_count"] += 1
            elif "mismatch" in reason:
                stats["metadata_mismatch_count"] += 1
                if reason == "graph_id_mismatch":
                    stats["duplicate_graph_count"] += 1
            elif reason == "zero_byte_artifact":
                stats["zero_byte_count"] += 1
            else:
                stats["invalid_artifact_count"] += 1
            continue
        metadata = artifact["metadata"]
        for key in ("num_chordless_cycles", "num_cp_support_edges", "num_cc_support_edges"):
            totals[key] += int(metadata.get(key, 0))
        index_rows.append({
            "graph_id": int(graph_id),
            "file": f"artifacts/graph_{int(graph_id):08d}.pt",
            "source_graph_digest": metadata["source_graph_digest"],
            "config_hash": metadata["config_hash"],
        })
    for key, value in totals.items():
        stats[key] = value
    expected_count = MOLHIV_NUM_GRAPHS if strict_graph_count else len(expected_ids)
    complete = (
        int(manifest.get("expected_graph_count", -1)) == expected_count
        and stats["completed_graph_count"] == expected_count
        and stats["artifact_file_count"] == expected_count
        and stats["missing_graph_count"] == 0
        and stats["extra_graph_count"] == 0
        and stats["duplicate_graph_count"] == 0
        and stats["zero_byte_count"] == 0
        and stats["corrupt_count"] == 0
        and stats["metadata_mismatch_count"] == 0
        and stats["invalid_artifact_count"] == 0
        and manifest.get("cache_complete") is True
        and manifest.get("build_status") == "complete"
        and manifest.get("artifact_index_digest") == artifact_index_digest(index_rows)
        and manifest.get("total_num_chordless_cycles") == int(totals.get("num_chordless_cycles", 0))
        and manifest.get("total_num_cp_support_edges") == int(totals.get("num_cp_support_edges", 0))
        and manifest.get("total_num_cc_support_edges") == int(totals.get("num_cc_support_edges", 0))
    )
    stats["cache_complete"] = bool(complete)
    stats["build_status"] = "complete" if complete else "invalid"
    stats["cache_state"] = "warm" if complete else "invalid"
    stats["error"] = "" if complete else stats.get("error", "cache_validation_failed")
    stats["validation_time_sec"] = time.perf_counter() - start
    stats["cache_manifest_path"] = str(config_root / "cache_manifest.json")
    stats["structural_config_hash"] = config_hash
    stats["cache_schema_version"] = int(config["cache_schema_version"])
    stats["preprocessing_version"] = config["preprocessing_version"]
    stats["source_graph_digest_validation"] = "ok" if complete else "failed"
    stats["cache_provenance_status"] = "v2_validated" if complete else "invalid"
    stats["cache_size_mb"] = cache_size_mb(config_root)
    stats["created_git_commit"] = manifest.get("created_git_commit", "")
    return dict(stats)


def prepare_dataset(
    dataset: PygGraphPropPredDataset,
    indices: list[int],
    *,
    variant: str,
    path_radius: int,
    cycle_radius: int,
    cache_dir: str | Path,
    smoke: bool = False,
    cache_schema_version: int = CEM_CACHE_SCHEMA_VERSION,
    force_rebuild_cache: bool = False,
    validate_cache_only: bool = False,
    strict_graph_count: bool = False,
    precompute_cache_only: bool = False,
    require_complete_cache: bool = False,
    allow_bounded_cache_build: bool = False,
    allow_full_v3_cache_build: bool = False,
    cache_scope: str = "full_dataset",
    cache_limit_graphs: int | None = None,
) -> tuple[list[Data], dict]:
    if not variant_uses_structural_cache(variant):
        if validate_cache_only:
            return [], {
                "cache_state": "none",
                "cache_hit": 0,
                "cache_miss": 0,
                "cold_preprocess_time_sec": 0.0,
                "warm_artifact_load_time_sec": 0.0,
                "structural_cache_root": "",
                "cache_provenance_status": "not_applicable",
            }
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
        meta_out["cache_schema_version"] = ""
        meta_out["preprocessing_version"] = ""
        meta_out["structural_config_hash"] = ""
        meta_out["cache_manifest_path"] = ""
        meta_out["source_graph_digest_validation"] = ""
        meta_out["cache_provenance_status"] = "not_applicable"
        meta_out["cache_validation_status"] = "not_applicable"
        meta_out["preprocessing_id"] = ""
        meta_out["cache_scope"] = ""
        return rows, meta_out

    contract = require_molhiv_contract(variant)
    spec = v3_structural_preprocessing_spec(
        variant=variant,
        path_radius_K=path_radius,
        cycle_radius_R=cycle_radius,
    )
    if spec is not None:
        config_hash = v3_config_hash(spec)
        config_root = v3_config_root(cache_dir, spec, config_hash)
        if cache_schema_version not in {CEM_CACHE_SCHEMA_VERSION, CEM_CACHE_SCHEMA_VERSION_V3}:
            raise RuntimeError(f"V3 MolHIV cache request cannot use schema version {cache_schema_version}")
        if cache_scope not in {"full_dataset", "bounded_smoke"}:
            raise RuntimeError(f"Unknown V3 cache_scope={cache_scope!r}")
        normal_v3_training = not validate_cache_only and not precompute_cache_only
        if normal_v3_training and cache_scope == "full_dataset" and not require_complete_cache:
            raise RuntimeError("full-dataset structural training requires an explicitly prebuilt and validated cache")
        if normal_v3_training and cache_scope == "bounded_smoke":
            raise RuntimeError("bounded smoke V3 cache training is not enabled in this task")
        if cache_scope == "full_dataset":
            expected_indices = list(range(spec.dataset_num_graphs))
            if sorted(int(idx) for idx in indices) != expected_indices:
                raise RuntimeError("full_dataset V3 cache scope requires all official MolHIV graph indices")
        if cache_scope == "bounded_smoke":
            if cache_limit_graphs is None:
                raise RuntimeError("bounded_smoke V3 cache requires --cache_limit_graphs")
            if int(cache_limit_graphs) > V3_BOUNDED_SMOKE_MAX_GRAPHS:
                raise RuntimeError(
                    f"bounded_smoke V3 cache limit {cache_limit_graphs} exceeds max {V3_BOUNDED_SMOKE_MAX_GRAPHS}"
                )
            if len(indices) > int(cache_limit_graphs):
                raise RuntimeError("bounded_smoke V3 cache selected more graphs than --cache_limit_graphs")
        if validate_cache_only:
            validation = validate_v3_cache(
                config_root=config_root,
                spec=spec,
                config_hash=config_hash,
                dataset=dataset,
                indices=indices,
                cache_scope=cache_scope,
                require_full_scope=cache_scope == "full_dataset",
                write_validation=False,
            )
            if not validation.get("cache_complete"):
                raise RuntimeError(f"V3 cache validation failed for {variant}: {validation.get('error')}")
            validation.update({
                "cache_hit": int(validation.get("artifact_count", len(indices))),
                "cache_miss": 0,
                "cold_preprocess_time_sec": 0.0,
                "warm_artifact_load_time_sec": 0.0,
                "edge_index_preserved": True,
                "edge_attr_preserved": True,
                "hop_levels_present": "|".join(str(level) for level in v3_expected_hop_levels(spec)),
                "path_hop_start": spec.path_hop_start if spec.path_hop_start is not None else "",
                "path_hop_end": spec.path_hop_end if spec.path_hop_end is not None else "",
            })
            return [], validation
        if precompute_cache_only:
            if cache_scope == "full_dataset":
                if not allow_full_v3_cache_build:
                    raise RuntimeError("full_dataset V3 cache precompute requires explicit full-cache approval")
            if cache_scope != "bounded_smoke" or not allow_bounded_cache_build or cache_limit_graphs is None:
                if cache_scope != "full_dataset":
                    raise RuntimeError(
                        "bounded smoke V3 cache build requires --cache_scope bounded_smoke, "
                        "--allow_bounded_cache_build, and --cache_limit_graphs"
                    )
            validation = build_v3_cache(
                dataset=dataset,
                indices=indices,
                spec=spec,
                config_hash=config_hash,
                cache_root=cache_dir,
                cache_scope=cache_scope,
                producer_variant=variant,
                producer_contract=contract,
                path_radius=path_radius,
                cycle_radius=cycle_radius,
            )
            validation.update({
                "cache_hit": 0,
                "cache_miss": len(indices),
                "cold_preprocess_time_sec": validation.get("preprocess_time_sec", 0.0),
                "warm_artifact_load_time_sec": 0.0,
                "edge_index_preserved": True,
                "edge_attr_preserved": True,
                "hop_levels_present": "|".join(str(level) for level in v3_expected_hop_levels(spec)),
                "path_hop_start": spec.path_hop_start if spec.path_hop_start is not None else "",
                "path_hop_end": spec.path_hop_end if spec.path_hop_end is not None else "",
            })
            return [], validation
        rows, meta = load_v3_cache(
            dataset=dataset,
            indices=indices,
            spec=spec,
            config_hash=config_hash,
            cache_root=cache_dir,
            cache_scope=cache_scope,
            require_full_scope=True,
        )
        return rows, meta

    config = canonical_structural_cache_config(
        dataset=DATASET_NAME,
        dataset_release=DATASET_RELEASE,
        variant=variant,
        path_radius_K=path_radius,
        cycle_radius_R=cycle_radius,
        cache_schema_version=cache_schema_version,
    )
    config_hash = structural_config_hash(config)
    cache_root = v2_config_root(cache_dir, config, config_hash)
    artifact_dir = cache_root / "artifacts"
    manifest_path = cache_root / "cache_manifest.json"
    existing = validate_v2_manifest(
        config_root=cache_root,
        config=config,
        config_hash=config_hash,
        dataset=dataset,
        indices=indices,
        strict_graph_count=strict_graph_count,
    )
    if validate_cache_only:
        if not existing.get("cache_complete"):
            raise RuntimeError(f"V2 cache validation failed for {variant}: {existing.get('error')}")
        return [], {
            **existing,
            "cache_hit": int(existing.get("artifact_file_count", 0)),
            "cache_miss": 0,
            "cold_preprocess_time_sec": 0.0,
            "warm_artifact_load_time_sec": 0.0,
            "edge_index_preserved": True,
            "edge_attr_preserved": True,
        }
    if existing.get("cache_complete") and not force_rebuild_cache:
        cache_state_if_all_hit = "warm"
    else:
        cache_state_if_all_hit = ""
        artifact_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            manifest_path,
            build_manifest_payload(
                config=config,
                config_hash=config_hash,
                expected_graph_count=MOLHIV_NUM_GRAPHS if strict_graph_count else len(indices),
                completed_graph_count=0,
                artifact_file_count=0,
                artifact_index_rows=[],
                totals=Counter(),
                build_status="building",
                cache_complete=False,
                created_git_commit=git_commit(),
            ),
        )
    rows = []
    stats = Counter()
    times = Counter()
    index_rows = []
    totals = Counter()
    created_git = git_commit()
    for idx in indices:
        raw_data = dataset[idx]
        raw_data.graph_id = int(idx)
        cache_path = v2_artifact_path(cache_root, idx)
        artifact = None
        reason = "missing_artifact"
        if cache_path.exists() and not force_rebuild_cache:
            artifact, reason = validate_v2_artifact(cache_path, raw_data, config, config_hash)
        if reason == "ok" and artifact is not None:
            load_start = time.perf_counter()
            data, meta = apply_v2_artifact(raw_data, artifact)
            times["warm_artifact_load_time_sec"] += time.perf_counter() - load_start
            stats["cache_hit"] += 1
        else:
            if reason not in {"missing_artifact", "ok"}:
                stats["cache_stale"] += 1
            prepared, meta = prepare_graph(raw_data, graph_id=idx, variant=variant, path_radius=path_radius, cycle_radius=cycle_radius)
            artifact = v2_artifact_payload(raw_data, prepared, meta, config, config_hash, idx)
            atomic_torch_save(cache_path, artifact)
            data = prepared
            stats["cache_miss"] += 1
            times["cold_preprocess_time_sec"] += float(meta.get("preprocess_time_sec", 0.0))
        rows.append(data)
        for key in ("num_chordless_cycles", "num_cp_support_edges", "num_cc_support_edges"):
            stats[key] += int(meta.get(key, 0))
            totals[key] += int(meta.get(key, 0))
        for key in ("path_compile_time_sec", "cycle_enum_time_sec", "feature_build_time_sec", "preprocess_time_sec"):
            times[key] += float(meta.get(key, 0.0))
        if not meta.get("edge_index_preserved", False):
            stats["edge_index_failures"] += 1
        if not meta.get("edge_attr_preserved", False):
            stats["edge_attr_failures"] += 1
        index_rows.append({
            "graph_id": int(idx),
            "file": f"artifacts/graph_{int(idx):08d}.pt",
            "source_graph_digest": source_graph_digest(raw_data),
            "config_hash": config_hash,
        })
    expected_graph_count = MOLHIV_NUM_GRAPHS if strict_graph_count else len(indices)
    if stats["cache_miss"] or not existing.get("cache_complete"):
        manifest = build_manifest_payload(
            config=config,
            config_hash=config_hash,
            expected_graph_count=expected_graph_count,
            completed_graph_count=len(index_rows),
            artifact_file_count=len(list(artifact_dir.glob("graph_*.pt"))),
            artifact_index_rows=index_rows,
            totals=totals,
            build_status="complete",
            cache_complete=len(index_rows) == expected_graph_count,
            created_git_commit=created_git,
        )
        atomic_write_json(manifest_path, manifest)
    validation = validate_v2_manifest(
        config_root=cache_root,
        config=config,
        config_hash=config_hash,
        dataset=dataset,
        indices=indices,
        strict_graph_count=strict_graph_count,
    )
    if not validation.get("cache_complete"):
        raise RuntimeError(f"V2 cache validation failed for {variant}: {validation.get('error')}")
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
        meta_out["cache_state"] = cache_state_if_all_hit or "warm"
    meta_out.update({
        "cache_schema_version": CEM_CACHE_SCHEMA_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "structural_config_hash": config_hash,
        "cache_manifest_path": str(manifest_path),
        "source_graph_digest_validation": validation.get("source_graph_digest_validation", ""),
        "cache_provenance_status": validation.get("cache_provenance_status", "v2_validated"),
        "cache_size_mb": validation.get("cache_size_mb", 0.0),
        "validation_time_sec": validation.get("validation_time_sec", 0.0),
        "build_status": validation.get("build_status", ""),
        "cache_complete": validation.get("cache_complete", False),
        "artifact_file_count": validation.get("artifact_file_count", 0),
        "created_git_commit": validation.get("created_git_commit", ""),
    })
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
        path_aggregation: str = "mean",
        channel_norm: str = "layernorm",
        path_gate_init: float = 0.1,
        cc_gate_init: float = 0.1,
        molhiv_contract: MolHIVVariantContract | None = None,
    ):
        super().__init__()
        self.variant = variant
        self.contract = molhiv_contract or require_molhiv_contract(variant)
        if self.contract.name != variant:
            raise ValueError(
                f"MolHIV model contract mismatch: requested variant {variant!r}, "
                f"contract is for {self.contract.name!r}"
            )
        if self.contract.backbone_implementation.lower().find("gin, not gine") >= 0:
            raise NotImplementedError("MolHIV contracts may not claim literal GIN for this GINE implementation.")
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

        self.atom_encoder = AtomEncoder(hidden_dim)
        self.bond_encoder = BondEncoder(hidden_dim)
        self.convs = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        for _ in range(num_layers):
            mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            self.convs.append(GINEConv(mlp))
        corrected = self.contract.model_family == "corrected_gine"
        self.cc_adapter = None
        if self.contract.use_ccfeat:
            if corrected or self.contract.reconstruction:
                self.cc_adapter = NormalizedCCFeatAdapter(cc_dim, hidden_dim, channel_norm=channel_norm, gate_init=cc_gate_init)
            else:
                self.cc_adapter = CCFeatAdapter(cc_dim, hidden_dim)
        self.path_adapter = None
        if self.contract.use_pathmask:
            if self.contract.path_support_semantics not in {"bfs_exact_hops_1_to_K", "bfs_exact_hops_2_to_K"}:
                raise NotImplementedError(
                    f"MolHIV contract {self.contract.name!r} requests unsupported path semantics "
                    f"{self.contract.path_support_semantics!r}."
                )
            if corrected:
                self.path_adapter = NormalizedHopStratifiedAdapter(
                    hidden_dim,
                    path_radius,
                    start_hop=self.contract.path_hop_start,
                    aggregation=self.contract.path_aggregation,
                    channel_norm=self.contract.path_channel_norm,
                    gate_init=path_gate_init,
                    share_hop_weights=True,
                )
            else:
                self.path_adapter = HopStratifiedAdapter(hidden_dim, path_radius, share_hop_weights=True)
        self.final_channel_norm = nn.LayerNorm(hidden_dim) if corrected and channel_norm == "layernorm" else None
        neutral_width = choose_neutral_adapter_width(hidden_dim)
        self.parameter_matched = (
            nn.Sequential(nn.Linear(hidden_dim, neutral_width), nn.ReLU(), nn.Linear(neutral_width, hidden_dim))
            if self.contract.name == "parameter_matched_base" else None
        )
        self.head = nn.Linear(hidden_dim, 1)

    def _hop_edges(self, batch: Data) -> dict[int, torch.Tensor]:
        edges = {}
        names = list(batch.keys()) if hasattr(batch, "keys") else dir(batch)
        for name in names:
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
        if self.final_channel_norm is not None:
            h = self.final_channel_norm(h)
        if self.parameter_matched is not None:
            h = h + self.parameter_matched(h)
        graph_h = global_mean_pool(h, batch.batch)
        return self.head(graph_h)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def unchecked_parameter_activity(model: nn.Module, status: str = "not_checked") -> dict[str, Any]:
    total = count_parameters(model)
    return {
        "total_trainable_params": total,
        "active_trainable_params": 0,
        "inactive_trainable_params": total,
        "inactive_parameter_names": "|".join(sorted(name for name, param in model.named_parameters() if param.requires_grad)),
        "parameter_activity_status": status,
    }


def parameter_activity_from_gradients(model: nn.Module) -> dict[str, Any]:
    total = 0
    active = 0
    inactive_names = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        count = int(param.numel())
        total += count
        if param.grad is None:
            inactive_names.append(name)
        else:
            active += count
    return {
        "total_trainable_params": total,
        "active_trainable_params": active,
        "inactive_trainable_params": total - active,
        "inactive_parameter_names": "|".join(sorted(inactive_names)),
        "parameter_activity_status": "verified",
    }


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer, device: torch.device) -> tuple[float, dict[str, Any]]:
    model.train()
    total = 0.0
    batches = 0
    activity: dict[str, Any] | None = None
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
        if activity is None:
            activity = parameter_activity_from_gradients(model)
        optimizer.step()
        total += float(loss.item())
        batches += 1
    if activity is None:
        activity = unchecked_parameter_activity(model, status="no_train_batch")
    return total / max(1, batches), activity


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
    if getattr(args, "protocol_override", ""):
        return str(args.protocol_override)
    if args.smoke:
        return "smoke"
    if args.integration_smoke:
        return "integration_smoke"
    if args.convergence_pilot:
        return getattr(args, "convergence_protocol", "") or "convergence_pilot"
    if getattr(args, "study_id", study_results.NOT_APPLICABLE) != study_results.NOT_APPLICABLE:
        if getattr(args, "final_run", False):
            return "final"
        if is_pilot_run(args):
            return "pilot"
    return "official_ogb_split"


def is_pilot_run(args: argparse.Namespace) -> bool:
    return bool(
        args.track == "unified_cem"
        and not args.smoke
        and not args.integration_smoke
        and not getattr(args, "integration_only", False)
        and not args.convergence_pilot
        and not getattr(args, "final_run", False)
    )


def build_run_identities(args: argparse.Namespace, contract: MolHIVVariantContract, protocol: str) -> dict[int, MolHIVRunIdentity]:
    source = source_identity_for_args(args)
    if getattr(args, "enforce_dirty_worktree_policy", False):
        validate_dirty_worktree_policy(args, source, protocol)
    training = training_identity(canonical_training_config(args, contract, protocol=protocol))
    code_hash = build_code_identity_hash(
        source,
        runner_schema_version=MOLHIV_RUNNER_SCHEMA_VERSION,
        model_schema_version=MOLHIV_MODEL_SCHEMA_VERSION,
        checkpoint_schema_version=MOLHIV_CHECKPOINT_SCHEMA_VERSION,
        completion_schema_version=MOLHIV_COMPLETION_SCHEMA_VERSION,
    )
    return {
        int(seed): build_run_identity(
            source=source,
            training=training,
            code_hash=code_hash,
            seed=int(seed),
            dataset=DATASET_NAME,
            protocol=protocol,
            canonical_variant=contract.canonical_name,
        )
        for seed in args.seeds
    }


def run_identity_checkpoint_dir(args: argparse.Namespace, run_identity: MolHIVRunIdentity) -> Path:
    return checkpoint_dir(
        getattr(args, "save_dir", REPO_ROOT / "tmp" / "molhiv_checkpoints"),
        run_identity.canonical_variant,
        run_identity.seed,
        run_identity.training.training_config_hash,
    )


def skipped_completed_row(args: argparse.Namespace, completion: dict[str, Any]) -> dict[str, Any]:
    row = dict(completion["final_run_row"])
    row["run_status"] = "skipped_completed"
    return row


def completed_rows_if_all_valid(args: argparse.Namespace, identities: dict[int, MolHIVRunIdentity]) -> list[dict[str, Any]] | None:
    if not getattr(args, "skip_completed", False):
        return None
    rows = []
    for seed, identity in identities.items():
        path = completion_path(run_identity_checkpoint_dir(args, identity))
        if not path.exists():
            return None
        rows.append(skipped_completed_row(args, validate_completion_record(path, identity)))
    return rows


def existing_completion_policy(args: argparse.Namespace, identity: MolHIVRunIdentity) -> dict[str, Any] | None:
    path = completion_path(run_identity_checkpoint_dir(args, identity))
    if not path.exists():
        return None
    completion = validate_completion_record(path, identity)
    if getattr(args, "skip_completed", False):
        return skipped_completed_row(args, completion)
    raise RuntimeError(f"Valid completion already exists for run_identity_hash={identity.run_identity_hash}; use --skip_completed")


def validate_epoch_log_for_resume(path: Path, run_identity: MolHIVRunIdentity, checkpoint_epoch: int) -> int:
    rows = [
        row for row in read_csv(path)
        if row.get("run_identity_hash") == run_identity.run_identity_hash
    ]
    by_epoch: dict[int, dict[str, Any]] = {}
    for row in rows:
        epoch = int(row.get("epoch", 0))
        if epoch in by_epoch and by_epoch[epoch] != row:
            raise RuntimeError(f"Conflicting epoch rows for run_identity_hash={run_identity.run_identity_hash} epoch={epoch}")
        by_epoch[epoch] = row
    highest = max(by_epoch, default=0)
    if highest and highest != checkpoint_epoch:
        raise RuntimeError(f"Checkpoint/epoch-log disagreement: checkpoint_epoch={checkpoint_epoch} epoch_log_highest={highest}")
    return highest


def normalize_study_args(args: argparse.Namespace) -> None:
    if not hasattr(args, "study_id"):
        args.study_id = study_results.NOT_APPLICABLE
    if not hasattr(args, "comparison_group_id"):
        args.comparison_group_id = study_results.NOT_APPLICABLE
    if not hasattr(args, "treatment_axis"):
        args.treatment_axis = "variant"
    study_results.MolHIVComparisonSpec(args.treatment_axis)


def run_training(args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict]]:
    normalize_study_args(args)
    contract = getattr(args, "molhiv_contract", None) or require_molhiv_contract(args.variant)
    args.molhiv_contract = contract
    env_meta = getattr(args, "environment_meta", molecular_environment_metadata(strict=True))
    run_wall_start = time.perf_counter()
    protocol = protocol_name(args)
    identities = build_run_identities(args, contract, protocol)
    all_completed = completed_rows_if_all_valid(args, identities)
    if all_completed is not None:
        return all_completed, summarize_rows(all_completed, summary_scope_for_args(args)), []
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
    else:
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
        cache_schema_version=args.cache_schema_version,
        force_rebuild_cache=args.force_rebuild_cache,
        validate_cache_only=False,
        strict_graph_count=bool(args.limit_graphs is None and variant_uses_structural_cache(args.variant)),
        precompute_cache_only=False,
        require_complete_cache=getattr(args, "require_complete_cache", False),
        allow_bounded_cache_build=False,
        cache_scope=getattr(args, "cache_scope", "full_dataset"),
        cache_limit_graphs=getattr(args, "cache_limit_graphs", None),
    )
    preprocess_wall_elapsed = time.perf_counter() - run_wall_start
    data_by_id = {int(data.graph_id): data for data in prepared}
    split_data = {key: [data_by_id[int(idx)] for idx in split[key].tolist() if int(idx) in data_by_id] for key in split}
    device = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows = []
    epoch_rows = []
    first_identity = next(iter(identities.values()))
    commit = first_identity.source.git_commit
    cfg_hash = first_identity.training.training_config_hash
    code_hash = first_identity.code_identity_hash
    structural_variant = variant_uses_structural_cache(args.variant)
    cache_fields = cache_provenance_fields(prep_meta, commit=commit, structural=structural_variant)
    budget_fields = epoch_budget_fields(args, protocol)
    effective_cache_status = cache_fields["cache_provenance_status"]
    model_identity_hash = canonical_json_hash(first_identity.training.canonical_training_config["model"])
    cc_meta = cc_run_row_metadata(prep_meta, structural=structural_variant)
    for seed in args.seeds:
        run_identity = identities[int(seed)]
        completed_row = existing_completion_policy(args, run_identity)
        if completed_row is not None:
            rows.append(completed_row)
            continue
        set_seed(seed)
        train_generator = torch.Generator()
        train_generator.manual_seed(int(seed))
        train_loader = DataLoader(split_data["train"], batch_size=args.batch_size, shuffle=True, generator=train_generator)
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
            path_aggregation=args.path_aggregation,
            channel_norm=args.channel_norm,
            path_gate_init=args.path_gate_init,
            cc_gate_init=args.cc_gate_init,
            molhiv_contract=contract,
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
        parameter_activity = unchecked_parameter_activity(model)
        ckpt_dir = run_identity_checkpoint_dir(args, run_identity)
        best_path = ckpt_dir / "best.pt"
        last_path = ckpt_dir / "last.pt"
        run_state_file = run_state_path(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        expected_identity = expected_checkpoint_identity(
            run_identity,
            contract=contract,
            requested_variant=args.variant,
            cache_schema_version=prep_meta.get("cache_schema_version", None),
            preprocessing_version=prep_meta.get("preprocessing_version", None),
            preprocessing_id=prep_meta.get("preprocessing_id", None),
            structural_config_hash=prep_meta.get("structural_config_hash", ""),
            cache_scope=prep_meta.get("cache_scope", "none" if not structural_variant else getattr(args, "cache_scope", "full_dataset")),
        )
        start_epoch = 1
        stop_reason = "max_epoch_reached"
        last_completed_epoch = 0
        if getattr(args, "resume", False) and last_path.exists():
            if not best_path.exists():
                raise RuntimeError(f"Cannot resume because last checkpoint exists but best checkpoint is missing: {best_path}")
            payload = load_training_checkpoint(last_path, expected_identity=expected_identity)
            validate_epoch_log_for_resume(learning_curve_path(args, output_paths(args)[0]), run_identity, int(payload["epoch"]))
            model.load_state_dict(payload["model_state_dict"])
            optimizer.load_state_dict(payload["optimizer_state_dict"])
            restore_training_rng(payload)
            restore_train_generator(payload, train_generator)
            start_epoch = int(payload["epoch"]) + 1
            last_completed_epoch = int(payload["epoch"])
            best_epoch = int(payload["best_epoch"])
            best_valid = float(payload["best_valid"])
            bad_epochs = int(payload["early_stop_counter"])
            best_payload = load_training_checkpoint(best_path, expected_identity={**expected_identity, "checkpoint_kind": "best"})
            best_state = best_payload["model_state_dict"]
        elif getattr(args, "resume", False) and best_path.exists() and not last_path.exists():
            finalization = read_json(finalization_path(ckpt_dir)) or {}
            if finalization.get("test_status") not in {"validation_restored", "test_done", "row_committed", "completed"}:
                raise RuntimeError(f"Best checkpoint without last checkpoint is not resumable incomplete training: {best_path}")
        elif last_path.exists() and not best_path.exists():
            raise RuntimeError(f"Last checkpoint exists but best checkpoint is missing: {best_path}")
        elif not getattr(args, "resume", False) and any(
            path.exists()
            for path in (
                best_path,
                last_path,
                run_state_file,
                finalization_path(ckpt_dir),
            )
        ):
            raise RuntimeError(
                f"Partial run exists and will not be overwritten: {ckpt_dir}; use explicit --resume after audit"
            )
        elif getattr(args, "resume", False) and not last_path.exists():
            raise RuntimeError(f"Explicit resume requires a compatible last checkpoint: {last_path}")
        if not getattr(args, "resume", False):
            write_run_state(run_state_file, {
                "run_identity_hash": run_identity.run_identity_hash,
                "training_config_hash": cfg_hash,
                "model_identity_hash": model_identity_hash,
                "state": "initialized",
                "last_completed_epoch": 0,
                "best_epoch": 0,
                "best_valid": "",
                "early_stop_counter": 0,
                "test_evaluations": 0,
            })
        for epoch in range(start_epoch, args.epochs + 1):
            write_run_state(run_state_file, {
                "run_identity_hash": run_identity.run_identity_hash,
                "training_config_hash": cfg_hash,
                "state": "training",
                "last_completed_epoch": last_completed_epoch,
                "best_epoch": best_epoch,
                "best_valid": best_valid,
                "early_stop_counter": bad_epochs,
                "test_evaluations": 0,
            })
            t0 = time.perf_counter()
            train_result = train_one_epoch(model, train_loader, optimizer, device)
            if isinstance(train_result, tuple):
                train_loss, epoch_activity = train_result
                if parameter_activity.get("parameter_activity_status") != "verified":
                    parameter_activity = epoch_activity
            else:
                train_loss = train_result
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
            early_stop_triggered = bool(args.early_stopping_patience and bad_epochs >= args.early_stopping_patience)
            checkpoint_every = int(getattr(args, "checkpoint_every", 0))
            checkpoint_saved = improved or (checkpoint_every > 0 and epoch % checkpoint_every == 0) or early_stop_triggered
            last_completed_epoch = epoch
            metadata = {
                **expected_identity,
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_valid": best_valid,
                "early_stop_counter": bad_epochs,
                "config_hash": cfg_hash,
                "K": int(args.path_radius),
                "R": int(args.cycle_radius),
                "test_evaluations": 0,
            }
            if improved:
                save_training_checkpoint(best_path, model=model, optimizer=optimizer, metadata=metadata, train_generator=train_generator, checkpoint_kind="best")
            if checkpoint_saved:
                save_training_checkpoint(last_path, model=model, optimizer=optimizer, metadata=metadata, train_generator=train_generator, checkpoint_kind="last")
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
                "learning_rate": optimizer.param_groups[0]["lr"],
                "validation_improved": improved,
                "is_best_epoch": False,
                "best_valid_so_far": best_valid,
                "epoch_train_time_sec": f"{epoch_train_time:.6f}",
                "epoch_valid_time_sec": f"{epoch_valid_time:.6f}",
                "checkpoint_saved": checkpoint_saved,
                "early_stop_counter": bad_epochs,
                "early_stop_triggered": early_stop_triggered,
                "run_status": "ok" if valid_eval["metric_status"] == "ok" else valid_eval["metric_status"],
                "error": "",
                "config_hash": cfg_hash,
                "training_config_hash": cfg_hash,
                "run_identity_hash": run_identity.run_identity_hash,
            })
            if getattr(args, "scientific_protocol_identity", None):
                print(
                    json.dumps(
                        {
                            "event": "epoch_complete",
                            "variant": args.variant,
                            "seed": seed,
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "validation_rocauc": valid,
                            "best_validation_rocauc": best_valid,
                            "best_epoch": best_epoch,
                            "epoch_train_time_sec": epoch_train_time,
                            "epoch_validation_time_sec": epoch_valid_time,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            if early_stop_triggered:
                stop_reason = "early_stopped"
                break
        if bad_epochs >= int(args.early_stopping_patience or 0) and int(args.early_stopping_patience or 0):
            stop_reason = "early_stopped"
        elif last_completed_epoch >= int(args.epochs):
            stop_reason = "max_epoch_reached"
        for epoch_row in seed_epoch_rows:
            epoch_row["is_best_epoch"] = int(epoch_row["epoch"]) == int(best_epoch)
        epoch_rows.extend(seed_epoch_rows)
        if best_state is None and best_path.exists():
            best_payload = load_training_checkpoint(best_path, expected_identity={**expected_identity, "checkpoint_kind": "best"})
            best_state = best_payload["model_state_dict"]
        if best_state is None:
            raise RuntimeError(f"No validation-best checkpoint available for finalization: {best_path}")
        finalization = read_json(finalization_path(ckpt_dir)) or {}
        if finalization.get("test_status") == "test_pending":
            raise RuntimeError(f"Ambiguous interrupted finalization; test result was not persisted: {finalization_path(ckpt_dir)}")
        if finalization.get("test_status") in {"test_done", "row_committed", "completed"}:
            test_eval = {"value": finalization["test_value"], "metric_status": finalization.get("test_metrics", {}).get("metric_status", "ok")}
            test = float(finalization["test_value"])
            test_evaluations = int(finalization.get("test_evaluations", 1))
            final_valid = float(best_valid)
            inference_time = 0.0
            final_row_from_journal = finalization.get("final_run_row") if finalization.get("final_run_row") else None
        else:
            model.load_state_dict(best_state)
            best_digest = file_sha256(best_path)
            update_finalization(ckpt_dir, {
                "run_identity_hash": run_identity.run_identity_hash,
                "best_checkpoint_sha256": best_digest,
                "best_epoch": int(best_epoch),
                "best_valid": best_valid,
                "test_status": "validation_restored",
                "test_evaluations": 0,
            })
            update_finalization(ckpt_dir, {
                "test_status": "test_pending",
                "test_started_at": datetime.now().isoformat(timespec="seconds"),
                "test_evaluations": 0,
            })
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
            update_finalization(ckpt_dir, {
                "test_status": "test_done",
                "test_evaluations": 1,
                "test_value": test,
                "test_metrics": test_eval,
                "test_finished_at": datetime.now().isoformat(timespec="seconds"),
            })
            final_row_from_journal = None
        seed_wall_elapsed = time.perf_counter() - seed_wall_start
        total_wall_time = preprocess_wall_elapsed + seed_wall_elapsed
        run_status = "smoke_metric_undefined" if metric_status != "ok" and args.smoke else "ok"
        param_meta = parameter_match_metadata(model, args.variant)
        pathmask_backend = PATHMASK_BACKEND_BFS if contract.use_pathmask else "none"
        path_enum_backend = contract.path_support_semantics if contract.use_pathmask else "none"
        cycle_enum_backend = CYCLE_ENUM_BACKEND if contract.use_ccfeat else "none"
        semantics_meta = variant_semantics_metadata(args)
        if final_row_from_journal is not None:
            rows.append(dict(final_row_from_journal))
            update_finalization(ckpt_dir, {"test_status": "completed"})
            continue
        row = {
            "runner_schema_version": MOLHIV_RUNNER_SCHEMA_VERSION,
            "model_schema_version": MOLHIV_MODEL_SCHEMA_VERSION,
            "checkpoint_schema_version": MOLHIV_CHECKPOINT_SCHEMA_VERSION,
            "completion_schema_version": MOLHIV_COMPLETION_SCHEMA_VERSION,
            "study_id": args.study_id,
            "comparison_group_id": args.comparison_group_id,
            "treatment_axis": args.treatment_axis,
            "track": args.track,
            "dataset": "ogbg-molhiv",
            "dataset_release": DATASET_RELEASE,
            "protocol": protocol,
            "split_protocol": protocol,
            "evaluator": "ogbg-molhiv",
            "scientific_protocol_path": (getattr(args, "scientific_protocol_identity", None) or {}).get("path", ""),
            "scientific_protocol_sha256": (getattr(args, "scientific_protocol_identity", None) or {}).get("sha256", ""),
            "backbone": args.backbone,
            "variant": args.variant,
            "requested_variant": args.variant,
            "canonical_variant": contract.canonical_name,
            "implementation_id": contract.implementation_id,
            "implementation_version": contract.implementation_version,
            "molhiv_implementation_id": contract.implementation_id,
            "molhiv_implementation_version": contract.implementation_version,
            "contract_implementation_id": contract.implementation_id,
            "contract_implementation_version": contract.implementation_version,
            "model_family": contract.model_family,
            "backbone_implementation": contract.backbone_implementation,
            "path_support_semantics": contract.path_support_semantics,
            "path_hop_start": contract.path_hop_start,
            "cc_encoding": contract.cc_encoding,
            "cc_length_bins": semantics_meta["cc_length_bins"],
            "cc_channels": "|".join(contract_cc_feature_channels(contract, args.cycle_radius)) if contract.use_ccfeat else "",
            "structural_placement": contract.structural_placement,
            "historical_reference": contract.historical_reference,
            "reconstruction": contract.reconstruction,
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
            "test_completed": test_evaluations == 1,
            "checkpoint_selection_split": "valid",
            "num_params": parameter_activity["total_trainable_params"],
            "total_trainable_params": parameter_activity["total_trainable_params"],
            "active_trainable_params": parameter_activity["active_trainable_params"],
            "inactive_trainable_params": parameter_activity["inactive_trainable_params"],
            "inactive_parameter_names": parameter_activity["inactive_parameter_names"],
            "parameter_activity_status": parameter_activity["parameter_activity_status"],
            "epochs": args.epochs,
            "max_epochs": args.epochs,
            "early_stopping_patience": args.early_stopping_patience,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "optimizer": "Adam",
            "scheduler": "",
            "gradient_clipping": "",
            "loss": "BCEWithLogitsLoss",
            "class_weighting": "",
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "pooling": "global_mean_pool",
            "readout": "global_mean_pool",
            "path_radius_K": args.path_radius,
            "cycle_radius_R": args.cycle_radius,
            "pathmask_backend": pathmask_backend,
            "path_enum_backend": path_enum_backend,
            "cycle_enum_backend": cycle_enum_backend,
            "num_chordless_cycles": cc_meta["num_chordless_cycles"],
            "num_cp_support_edges": cc_meta["num_cp_support_edges"],
            "num_cc_support_edges": cc_meta["num_cc_support_edges"],
            "num_raw_cycle_node_incidences": cc_meta["num_raw_cycle_node_incidences"],
            "num_unique_node_length_memberships": cc_meta["num_unique_node_length_memberships"],
            "num_directed_cycle_co_membership_pair_occurrences": cc_meta["num_directed_cycle_co_membership_pair_occurrences"],
            "num_serialized_cc_support_edges": cc_meta["num_serialized_cc_support_edges"],
            "cc_count_metadata_semantics_version": cc_meta["cc_count_metadata_semantics_version"],
            "legacy_num_cc_memberships": cc_meta["legacy_num_cc_memberships"],
            "cc_feature_payload_consumed": bool(contract.use_ccfeat),
            "cc_edge_payload_consumed": False,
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
            "cache_schema_version": prep_meta.get("cache_schema_version", ""),
            "preprocessing_version": prep_meta.get("preprocessing_version", ""),
            "preprocessing_id": prep_meta.get("preprocessing_id", ""),
            "structural_config_hash": prep_meta.get("structural_config_hash", ""),
            "cache_manifest_path": prep_meta.get("cache_manifest_path", ""),
            "cache_scope": prep_meta.get("cache_scope", ""),
            "hop_levels_present": prep_meta.get("hop_levels_present", ""),
            "path_hop_end": prep_meta.get("path_hop_end", ""),
            "num_path_support_edges_built": prep_meta.get("num_path_support_edges_built", ""),
            "num_path_support_edges_consumed": prep_meta.get("num_path_support_edges_consumed", ""),
            "source_graph_digest_validation": prep_meta.get("source_graph_digest_validation", ""),
            "cache_provenance_status": effective_cache_status,
            "cache_validation_status": prep_meta.get("cache_validation_status", ""),
            "cache_created_git_commit": cache_fields["cache_created_git_commit"],
            "cache_validated_by_git_commit": cache_fields["cache_validated_by_git_commit"],
            "created_git_commit": prep_meta.get("created_git_commit", ""),
            "created_git_tree": prep_meta.get("created_git_tree", ""),
            "validated_by_git_commit": prep_meta.get("validated_by_git_commit", ""),
            "validated_by_git_tree": prep_meta.get("validated_by_git_tree", ""),
            "provenance_warning": cache_fields["provenance_warning"],
            "peak_gpu_mem_mb": f"{peak_gpu_mem_mb(device):.3f}",
            "peak_cpu_mem_mb": "",
            "cache_hit": prep_meta.get("cache_hit", 0),
            "cache_miss": prep_meta.get("cache_miss", 0),
            "edge_index_preserved": bool(prep_meta.get("edge_index_preserved", False)),
            "edge_attr_preserved": bool(prep_meta.get("edge_attr_preserved", False)),
            "device": str(device),
            "git_commit": commit,
            "git_tree_hash": run_identity.source.git_tree_hash,
            "worktree_dirty": run_identity.source.worktree_dirty,
            "source_state_digest": run_identity.source.source_state_digest,
            "source_git_commit": commit,
            "source_git_tree": run_identity.source.git_tree_hash,
            "source_worktree_dirty": run_identity.source.worktree_dirty,
            "approved_physical_gpu_index": getattr(args, "approved_physical_gpu_index", ""),
            "physical_gpu_index": getattr(args, "physical_gpu_index", ""),
            "logical_cuda_index": getattr(args, "logical_cuda_index", ""),
            "cuda_visible_devices": getattr(args, "cuda_visible_devices", ""),
            "gpu_execution_amendment_sha256": getattr(args, "gpu_execution_amendment_sha256", ""),
            "gpu_execution_amendment_status": getattr(args, "gpu_execution_amendment_status", ""),
            "cublas_workspace_config": getattr(args, "cublas_workspace_config", ""),
            "cuda_determinism_policy": getattr(args, "cuda_determinism_policy", ""),
            "cuda_determinism_environment_validated": bool(getattr(args, "cuda_determinism_environment_validated", False)),
            "model_identity_hash": model_identity_hash,
            "training_config_hash": cfg_hash,
            "code_identity_hash": code_hash,
            "run_identity_hash": run_identity.run_identity_hash,
            "config_hash": cfg_hash,
            "postprocessing_schema_version": MOLHIV_POSTPROCESSING_SCHEMA_VERSION,
            "checkpoint_dir": str(ckpt_dir.resolve()),
            "best_checkpoint_sha256": file_sha256(best_path) if best_path.exists() else "",
            "last_checkpoint_sha256": file_sha256(last_path) if last_path.exists() else "",
            "epochs_run": last_completed_epoch,
            "last_completed_epoch": last_completed_epoch,
            "early_stopped": stop_reason == "early_stopped",
            "stop_reason": stop_reason,
            "completion_status": "completed",
            "test_evaluation_policy": "exactly_once_after_validation_best_restore",
            "run_status": run_status,
            "error": "",
            **env_meta,
            "smoke_only": bool(args.smoke or args.integration_smoke),
            "integration_smoke": bool(args.integration_smoke),
            "exclude_from_final_summary": bool(args.smoke or args.integration_smoke or args.convergence_pilot or is_pilot_run(args) or getattr(args, "integration_only", False)),
            "limit_graphs": args.limit_graphs or "",
            "legacy_fidelity": "partial" if args.track == "legacy_reproduction" else "",
            "integration_only": bool(getattr(args, "integration_only", False)),
            "exclude_from_performance_claims": bool(getattr(args, "exclude_from_performance_claims", False)),
            "decision_allowed": bool(getattr(args, "decision_allowed", False)),
            "decision_status": "not_applicable" if (getattr(args, "integration_only", False) or getattr(args, "decision_allowed", False)) else "",
            "decision_source": "validation_only" if getattr(args, "decision_allowed", False) else "",
            "expected_run_count": int(getattr(args, "expected_run_count", 0) or 0),
            "test_descriptive_only": bool(getattr(args, "test_descriptive_only", False) or getattr(args, "integration_only", False)),
            "scientific_label": getattr(args, "scientific_label", ""),
            "paper_reproduction": bool(getattr(args, "paper_reproduction", False)),
            "pilot_only": bool(args.convergence_pilot or is_pilot_run(args)),
            "configuration_selection_source": "validation_curve_audit_v1" if protocol == "convergence_pilot_v2" else "predefined_or_validation",
            "test_used_for_configuration_selection": False,
            "deterministic_flags": "set_seed",
            "precision": "float32",
            "amp_mode": "disabled",
            "dry_run": False,
            "cache_only": False,
            "cc_metadata_source": cc_meta["cc_metadata_source"],
            "cc_metadata_source_sha256": cc_meta["cc_metadata_source_sha256"],
            **budget_fields,
            **param_meta,
            **semantics_meta,
            **split_meta,
        }
        study_results.attach_comparison_invariant(row, study_results.MolHIVComparisonSpec(args.treatment_axis))
        row_sha = final_row_checksum(row)
        update_finalization(ckpt_dir, {
            "test_status": "row_committed",
            "final_run_row": row,
            "final_run_row_sha256": row_sha,
        })
        completion = {
            "completion_schema_version": MOLHIV_COMPLETION_SCHEMA_VERSION,
            "status": "completed",
            "run_identity_hash": run_identity.run_identity_hash,
            "training_config_hash": cfg_hash,
            "model_identity_hash": model_identity_hash,
            "code_identity_hash": code_hash,
            "git_commit": commit,
            "git_tree_hash": run_identity.source.git_tree_hash,
            "source_state_digest": run_identity.source.source_state_digest,
            "requested_variant": args.variant,
            "canonical_variant": contract.canonical_name,
            "contract_implementation_id": contract.implementation_id,
            "contract_implementation_version": contract.implementation_version,
            "seed": int(seed),
            "protocol": protocol,
            "scientific_protocol_path": (getattr(args, "scientific_protocol_identity", None) or {}).get("path", ""),
            "scientific_protocol_sha256": (getattr(args, "scientific_protocol_identity", None) or {}).get("sha256", ""),
            "epochs_run": last_completed_epoch,
            "last_completed_epoch": last_completed_epoch,
            "best_epoch": int(best_epoch),
            "best_valid": best_valid,
            "early_stopped": stop_reason == "early_stopped",
            "stop_reason": stop_reason,
            "test_evaluations": 1,
            "test_completed": True,
            "test_value": test,
            "test_metrics": test_eval,
            "final_run_row": row,
            "final_run_row_sha256": row_sha,
            "best_checkpoint_path": str(best_path.resolve()),
            "best_checkpoint_sha256": file_sha256(best_path),
            "last_checkpoint_path": str(last_path.resolve()) if last_path.exists() else "",
            "last_checkpoint_sha256": file_sha256(last_path) if last_path.exists() else "",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        }
        atomic_write_json(completion_path(ckpt_dir), completion)
        update_finalization(ckpt_dir, {"test_status": "completed"})
        write_run_state(run_state_file, {
            "run_identity_hash": run_identity.run_identity_hash,
            "training_config_hash": cfg_hash,
            "model_identity_hash": model_identity_hash,
            "state": "completed",
            "last_completed_epoch": last_completed_epoch,
            "best_epoch": best_epoch,
            "best_valid": best_valid,
            "early_stop_counter": bad_epochs,
            "test_evaluations": 1,
        })
        rows.append(row)
    return rows, summarize_rows(rows, summary_scope_for_args(args)), epoch_rows


def truthy(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def row_belongs_to_summary(row: dict, summary_scope: str) -> bool:
    del summary_scope
    return study_results.summary_eligible(row)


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
    return study_results.summarize_rows(rows, summary_scope)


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
    contract = getattr(args, "molhiv_contract", None) or require_molhiv_contract(args.variant)
    args.molhiv_contract = contract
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
        "num_cycles": meta.get("num_cycles", meta.get("num_chordless_cycles", 0)),
        "num_cp_support_edges": meta.get("num_cp_support_edges", 0),
        "num_cc_support_edges": meta.get("num_cc_support_edges", 0),
        "num_raw_cycle_node_incidences": meta.get("num_raw_cycle_node_incidences", 0),
        "num_unique_node_length_memberships": meta.get("num_unique_node_length_memberships", 0),
        "num_directed_cycle_co_membership_pair_occurrences": meta.get(
            "num_directed_cycle_co_membership_pair_occurrences", 0
        ),
        "num_serialized_cc_support_edges": meta.get("num_serialized_cc_support_edges", meta.get("num_cc_support_edges", 0)),
        "cc_count_metadata_semantics_version": meta.get("cc_count_metadata_semantics_version", ""),
        "cc_feature_payload_consumed": bool(contract.use_ccfeat),
        "cc_edge_payload_consumed": False,
        "preprocessing_failures": meta.get("preprocessing_failures", 0),
        "cache_hit": meta.get("cache_hit", 0),
        "cache_miss": meta.get("cache_miss", 0),
        "pathmask_backend": PATHMASK_BACKEND_BFS if contract.use_pathmask else "none",
        "path_enum_backend": contract.path_support_semantics if contract.use_pathmask else "none",
        "cycle_enum_backend": CYCLE_ENUM_BACKEND if contract.use_ccfeat else "none",
    }]
    merge_csv_by_key(out / "molhiv_structural_stats.csv", list(structural[0]), structural, ("variant", "limit_graphs"))


def cache_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(item.stat().st_size for item in path.glob("**/*") if item.is_file()) / (1024 * 1024)


def run_precompute_cache_only(args: argparse.Namespace) -> Path:
    if not variant_uses_structural_cache(args.variant):
        raise ValueError(f"--precompute_cache_only is only valid for structural variants; got {args.variant}")
    build_start = time.perf_counter()
    dataset, split, _ = load_dataset(args.data_root, with_evaluator=False)
    cache_limit = getattr(args, "cache_limit_graphs", None)
    graph_limit = cache_limit if cache_limit is not None else args.limit_graphs
    selected = split_indices(split, graph_limit)
    indices = sorted(set(int(i) for key in selected for i in selected[key].tolist()))
    spec = v3_structural_preprocessing_spec(
        variant=args.variant,
        path_radius_K=args.path_radius,
        cycle_radius_R=args.cycle_radius,
    )
    if spec is not None:
        cache_scope = getattr(args, "cache_scope", "full_dataset")
        allow_bounded = getattr(args, "allow_bounded_cache_build", False)
        if cache_scope == "bounded_smoke" and cache_limit is None:
            raise RuntimeError("--cache_limit_graphs is required for bounded_smoke V3 cache operations")
        _, meta = prepare_dataset(
            dataset,
            indices,
            variant=args.variant,
            path_radius=args.path_radius,
            cycle_radius=args.cycle_radius,
            cache_dir=args.cache_dir,
            smoke=False,
            cache_schema_version=CEM_CACHE_SCHEMA_VERSION_V3,
            force_rebuild_cache=False,
            validate_cache_only=args.validate_cache_only,
            strict_graph_count=False,
            precompute_cache_only=not args.validate_cache_only,
            require_complete_cache=False,
            allow_bounded_cache_build=allow_bounded,
            allow_full_v3_cache_build=getattr(args, "allow_full_v3_cache_build", False),
            cache_scope=cache_scope,
            cache_limit_graphs=cache_limit,
        )
        config_hash = v3_config_hash(spec)
        cache_path = v3_config_root(args.cache_dir, spec, config_hash)
        cache_files = len(list((cache_path / "artifacts").glob("graph_*.pt")))
        build_elapsed = time.perf_counter() - build_start
        if args.validate_cache_only:
            return Path(meta.get("cache_manifest_path", v3_manifest_path(cache_path)))
        report = [{
            "dataset": DATASET_NAME,
            "variant": args.variant,
            "path_radius_K": args.path_radius,
            "cycle_radius_R": args.cycle_radius,
            "num_graphs": len(indices),
            "expected_cache_files": len(indices),
            "cache_files": cache_files,
            "cache_complete": bool(meta.get("cache_complete", cache_files == len(indices))),
            "cache_size_mb": f"{cache_size_mb(cache_path):.3f}",
            "cache_state": meta.get("cache_state", ""),
            "cache_hit": meta.get("cache_hit", 0),
            "cache_miss": meta.get("cache_miss", 0),
            "cold_preprocess_time_sec": f"{meta.get('cold_preprocess_time_sec', 0.0):.6f}",
            "warm_artifact_load_time_sec": f"{meta.get('warm_artifact_load_time_sec', 0.0):.6f}",
            "edge_index_preserved": meta.get("edge_index_preserved", False),
            "edge_attr_preserved": meta.get("edge_attr_preserved", False),
            "cache_schema_version": meta.get("cache_schema_version", CEM_CACHE_SCHEMA_VERSION_V3),
            "preprocessing_version": meta.get("preprocessing_version", PREPROCESSING_VERSION_V3),
            "preprocessing_id": meta.get("preprocessing_id", spec.preprocessing_id),
            "structural_config_hash": meta.get("structural_config_hash", config_hash),
            "cache_manifest_path": meta.get("cache_manifest_path", str(v3_manifest_path(cache_path))),
            "cache_scope": meta.get("cache_scope", cache_scope),
            "hop_levels_present": meta.get("hop_levels_present", ""),
            "num_path_support_edges_built": meta.get("num_path_support_edges_built", 0),
            "num_path_support_edges_consumed": meta.get("num_path_support_edges_consumed", 0),
            "source_graph_digest_validation": meta.get("source_graph_digest_validation", ""),
            "cache_provenance_status": meta.get("cache_provenance_status", ""),
            "cache_validation_status": meta.get("cache_validation_status", ""),
            "build_time_sec": f"{build_elapsed:.6f}",
            "validation_time_sec": f"{meta.get('validation_time_sec', 0.0):.6f}",
            "num_chordless_cycles": meta.get("num_chordless_cycles", meta.get("num_cycles", 0)),
            "num_cp_support_edges": meta.get("num_cp_support_edges", meta.get("num_path_support_edges_consumed", 0)),
            "num_cc_support_edges": meta.get("num_cc_support_edges", meta.get("num_serialized_cc_support_edges", 0)),
            "num_cycles": meta.get("num_cycles", meta.get("num_chordless_cycles", 0)),
            "num_raw_cycle_node_incidences": meta.get("num_raw_cycle_node_incidences", 0),
            "num_unique_node_length_memberships": meta.get("num_unique_node_length_memberships", 0),
            "num_directed_cycle_co_membership_pair_occurrences": meta.get(
                "num_directed_cycle_co_membership_pair_occurrences", 0
            ),
            "num_serialized_cc_support_edges": meta.get("num_serialized_cc_support_edges", meta.get("num_cc_support_edges", 0)),
            "cc_edge_payload_present": meta.get("cc_edge_payload_present", False),
            "cc_edge_payload_consumed": meta.get("cc_edge_payload_consumed", False),
            "cc_feature_payload_consumed": meta.get("cc_feature_payload_consumed", bool(spec.cc_enabled)),
            "cc_count_metadata_semantics_version": meta.get("cc_count_metadata_semantics_version", ""),
            "legacy_num_cc_memberships": meta.get("legacy_num_cc_memberships", ""),
            "created_git_commit": meta.get("created_git_commit", git_commit()),
            "run_status": "ok" if meta.get("cache_complete", cache_files == len(indices)) else "incomplete",
            "error": "" if meta.get("cache_complete", cache_files == len(indices)) else "cache_file_count_mismatch",
        }]
        out = Path(args.save_dir) / "molhiv_cache_precompute_v3_report.csv"
        merge_csv_by_key(out, CACHE_PRECOMPUTE_FIELDS, report, ("dataset", "variant", "path_radius_K", "cycle_radius_R"))
        return out
    _, meta = prepare_dataset(
        dataset,
        indices,
        variant=args.variant,
        path_radius=args.path_radius,
        cycle_radius=args.cycle_radius,
        cache_dir=args.cache_dir,
        smoke=False,
        cache_schema_version=args.cache_schema_version,
        force_rebuild_cache=args.force_rebuild_cache,
        validate_cache_only=args.validate_cache_only,
        strict_graph_count=bool(args.limit_graphs is None),
        precompute_cache_only=True,
    )
    config = canonical_structural_cache_config(
        dataset=DATASET_NAME,
        dataset_release=DATASET_RELEASE,
        variant=args.variant,
        path_radius_K=args.path_radius,
        cycle_radius_R=args.cycle_radius,
        cache_schema_version=args.cache_schema_version,
    )
    config_hash = structural_config_hash(config)
    cache_path = v2_config_root(args.cache_dir, config, config_hash)
    cache_files = len(list(cache_path.glob("graph_*.pt")))
    if cache_files == 0:
        cache_files = len(list((cache_path / "artifacts").glob("graph_*.pt")))
    expected_cache_files = len(indices)
    build_elapsed = time.perf_counter() - build_start
    report = [{
        "dataset": DATASET_NAME,
        "variant": args.variant,
        "path_radius_K": args.path_radius,
        "cycle_radius_R": args.cycle_radius,
        "num_graphs": len(indices),
        "expected_cache_files": expected_cache_files,
        "cache_files": cache_files,
        "cache_complete": bool(meta.get("cache_complete", cache_files == expected_cache_files)),
        "cache_size_mb": f"{cache_size_mb(cache_path):.3f}",
        "cache_state": meta.get("cache_state", ""),
        "cache_hit": meta.get("cache_hit", 0),
        "cache_miss": meta.get("cache_miss", 0),
        "cold_preprocess_time_sec": f"{meta.get('cold_preprocess_time_sec', 0.0):.6f}",
        "warm_artifact_load_time_sec": f"{meta.get('warm_artifact_load_time_sec', 0.0):.6f}",
        "edge_index_preserved": meta.get("edge_index_preserved", False),
        "edge_attr_preserved": meta.get("edge_attr_preserved", False),
        "cache_schema_version": meta.get("cache_schema_version", CEM_CACHE_SCHEMA_VERSION),
        "preprocessing_version": meta.get("preprocessing_version", PREPROCESSING_VERSION),
        "structural_config_hash": meta.get("structural_config_hash", config_hash),
        "cache_manifest_path": meta.get("cache_manifest_path", str(cache_path / "cache_manifest.json")),
        "source_graph_digest_validation": meta.get("source_graph_digest_validation", ""),
        "cache_provenance_status": meta.get("cache_provenance_status", ""),
        "build_time_sec": f"{build_elapsed:.6f}",
        "validation_time_sec": f"{meta.get('validation_time_sec', 0.0):.6f}",
        "num_chordless_cycles": meta.get("num_chordless_cycles", 0),
        "num_cp_support_edges": meta.get("num_cp_support_edges", 0),
        "num_cc_support_edges": meta.get("num_cc_support_edges", 0),
        "created_git_commit": meta.get("created_git_commit", git_commit()),
        "run_status": "ok" if meta.get("cache_complete", cache_files == expected_cache_files) else "incomplete",
        "error": "" if meta.get("cache_complete", cache_files == expected_cache_files) else "cache_file_count_mismatch",
    }]
    out_name = "molhiv_cache_precompute_v2_report.csv" if args.cache_schema_version == 2 else "molhiv_cache_precompute_report.csv"
    out = Path(args.save_dir) / out_name
    merge_csv_by_key(out, CACHE_PRECOMPUTE_FIELDS, report, ("dataset", "variant", "path_radius_K", "cycle_radius_R"))
    return out


def cost_manifest_root(args: argparse.Namespace) -> Path:
    out = Path(args.save_dir).parents[0] if Path(args.save_dir).name in {
        "smoke", "integration", "pilot_runs", "legacy", "convergence_core", "convergence_core_v2",
        "convergence_components", "parity_integration_seed0", "parity_pilot_seeds012",
    } else Path(args.save_dir)
    return out


def mode_for_args(args: argparse.Namespace) -> str:
    return Path(args.save_dir).name


def write_cost_manifest(
    args: argparse.Namespace,
    rows: list[dict],
    *,
    result_path: Path,
    summary_path: Path,
    paired_effect_path: Path | None = None,
    epoch_path: Path | None = None,
) -> None:
    out = cost_manifest_root(args)
    path = out / "phase_d_cost_manifest.csv"
    entries = planned_cost_manifest_entries(args.path_radius, args.cycle_radius)
    entries.extend(study_results.actual_cost_records(
        rows,
        mode=mode_for_args(args),
        result_path=result_path,
        summary_path=summary_path,
        paired_effect_path=paired_effect_path,
        learning_curve_path=epoch_path,
    ))
    study_results.upsert_cost_manifest(path, entries)


def planned_cost_manifest_entries(path_radius: int = 3, cycle_radius: int = 6) -> list[dict]:
    return study_results.planned_study_records(path_radius, cycle_radius)


def command_matrix() -> list[dict]:
    return planned_cost_manifest_entries(3, 6)


def output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    save_dir = Path(args.save_dir)
    study_id = getattr(args, "study_id", study_results.NOT_APPLICABLE)
    if study_id and study_id != study_results.NOT_APPLICABLE:
        if args.smoke:
            return unique_path(save_dir / "molhiv_smoke_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_smoke_summary.csv"
        if args.integration_smoke:
            return unique_path(save_dir / "molhiv_integration_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_integration_summary.csv"
        return unique_path(save_dir / f"{study_id}_runs.csv", args.resume, args.skip_completed), save_dir / f"{study_id}_summary.csv"
    if args.smoke:
        return unique_path(save_dir / "molhiv_smoke_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_smoke_summary.csv"
    if args.integration_smoke:
        return unique_path(save_dir / "molhiv_integration_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_integration_summary.csv"
    if args.track == "legacy_reproduction":
        return unique_path(save_dir / "molhiv_legacy_smoke.csv", args.resume, args.skip_completed), save_dir / "molhiv_legacy_summary.csv"
    if args.convergence_pilot:
        return unique_path(save_dir / "molhiv_convergence_pilot_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_convergence_pilot_summary.csv"
    return unique_path(save_dir / "molhiv_pilot_runs.csv", args.resume, args.skip_completed), save_dir / "molhiv_pilot_summary.csv"


def paired_effect_output_path(args: argparse.Namespace) -> Path | None:
    study_id = getattr(args, "study_id", study_results.NOT_APPLICABLE)
    if not study_id or study_id == study_results.NOT_APPLICABLE:
        return None
    if args.smoke or args.integration_smoke or args.track == "legacy_reproduction":
        return None
    return Path(args.save_dir) / f"{study_id}_paired_effects.csv"


def paired_effect_seed_diagnostic_output_path(args: argparse.Namespace) -> Path | None:
    paired_path = paired_effect_output_path(args)
    if paired_path is None:
        return None
    return paired_path.with_name(paired_path.stem + "_seed_diagnostics" + paired_path.suffix)


def learning_curve_path(args: argparse.Namespace, runs_path: Path) -> Path:
    molhiv_root = Path(args.save_dir).parents[0] if Path(args.save_dir).name != "molhiv" else Path(args.save_dir)
    out = molhiv_root / "learning_curves"
    if getattr(args, "integration_only", False) and getattr(args, "study_id", "") == "molhiv_seed0_integration_v3":
        name = "integration_v3_seed0_learning_curves.csv"
    elif getattr(args, "integration_only", False) and getattr(args, "study_id", "") == "molhiv_seed0_integration_v3_recovery1":
        name = "integration_v3_seed0_recovery1_learning_curves.csv"
    elif getattr(args, "integration_only", False) and getattr(args, "study_id", "") == "molhiv_seed0_integration_v3_recovery2":
        name = "integration_v3_seed0_recovery2_learning_curves.csv"
    elif getattr(args, "study_id", "") == "molhiv_pilot_v3_seeds012":
        name = "pilot_v3_seeds012_learning_curves.csv"
    elif args.convergence_pilot:
        name = f"{Path(args.save_dir).name}_learning_curves.csv"
    else:
        name = runs_path.stem.replace("_runs", "_learning_curves") + runs_path.suffix
    return out / name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official ogbg-molhiv legacy and unified CEM runner.")
    parser.add_argument("--track", choices=["legacy_reproduction", "unified_cem"], required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--study_id", default=study_results.NOT_APPLICABLE)
    parser.add_argument("--comparison_group_id", default=study_results.NOT_APPLICABLE)
    parser.add_argument("--treatment_axis", choices=sorted(study_results.ALLOWED_TREATMENT_AXES), default="variant")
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
    parser.add_argument("--path_gate_init", type=float, default=0.1)
    parser.add_argument("--cc_gate_init", type=float, default=0.1)
    parser.add_argument("--path_aggregation", choices=["mean", "sum"], default="mean")
    parser.add_argument("--channel_norm", choices=["layernorm", "none"], default="layernorm")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pilot_data_only", action="store_true")
    parser.add_argument("--precompute_cache_only", action="store_true")
    parser.add_argument("--cache_schema_version", type=int, default=CEM_CACHE_SCHEMA_VERSION)
    parser.add_argument("--force_rebuild_cache", action="store_true")
    parser.add_argument("--validate_cache_only", action="store_true")
    parser.add_argument("--require_complete_cache", action="store_true")
    parser.add_argument("--allow_bounded_cache_build", action="store_true")
    parser.add_argument("--allow_full_v3_cache_build", action="store_true")
    parser.add_argument("--cache_scope", choices=["full_dataset", "bounded_smoke"], default="full_dataset")
    parser.add_argument("--cache_limit_graphs", type=int, default=None)
    parser.add_argument("--diagnose_splits", action="store_true")
    parser.add_argument("--diagnose_naive_limit", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke_subset_seed", type=int, default=0)
    parser.add_argument("--smoke_train_size", type=int, default=64)
    parser.add_argument("--smoke_valid_size", type=int, default=32)
    parser.add_argument("--smoke_test_size", type=int, default=32)
    parser.add_argument("--integration_smoke", action="store_true")
    parser.add_argument("--convergence_pilot", action="store_true")
    parser.add_argument("--convergence_protocol", default="")
    parser.add_argument("--protocol_override", choices=["integration_v3", "integration_v3_recovery1", "integration_v3_recovery2", "pilot_v3", "current_p_full_v1"], default="")
    parser.add_argument("--scientific_protocol", default="")
    parser.add_argument("--final_run", action="store_true")
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--print_command_matrix", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume only a compatible incomplete run.")
    parser.add_argument("--skip_completed", action="store_true", help="Reuse a strictly validated completion record; no model/training/test execution.")
    parser.add_argument("--integration_only", action="store_true")
    parser.add_argument("--exclude_from_performance_claims", action="store_true")
    parser.add_argument("--decision_allowed", action="store_true")
    parser.add_argument("--expected_run_count", type=int, default=0)
    parser.add_argument("--test_descriptive_only", action="store_true")
    parser.add_argument("--scientific_label", default="")
    parser.add_argument("--paper_reproduction", action="store_true")
    parser.add_argument("--approved_physical_gpu_index", default="")
    parser.add_argument("--physical_gpu_index", default="")
    parser.add_argument("--logical_cuda_index", default="")
    parser.add_argument("--cuda_visible_devices", default="")
    parser.add_argument("--gpu_execution_amendment_sha256", default="")
    parser.add_argument("--gpu_execution_amendment_status", default="")
    parser.add_argument("--cublas_workspace_config", default="")
    parser.add_argument("--cuda_determinism_policy", default="")
    parser.add_argument("--cuda_determinism_environment_validated", action="store_true")
    parser.add_argument("--allow_dirty_worktree", action="store_true", help="Development smoke only; prohibited for official/full performance protocols.")
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--save_dir", default=str(REPO_ROOT / "results" / "molhiv" / "pilot"))
    parser.add_argument("--log_dir", default=str(REPO_ROOT / "logs" / "molhiv"))
    parser.add_argument("--cache_dir", default=str(REPO_ROOT / "cache" / "molhiv"))
    parser.add_argument("--cache_root", default="")
    parser.add_argument("--data_root", default=str(REPO_ROOT / "datasets" / "ogb"))
    parser.add_argument("--progress_every", type=int, default=0)
    parser.add_argument("--checkpoint_every", type=int, default=100)
    parser.add_argument("--max_wall_minutes", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cache_root:
        args.cache_dir = args.cache_root
    if args.backbone != "GINE":
        raise NotImplementedError("Phase D MolHIV runner currently implements the GINE backbone only.")
    args.molhiv_contract = require_molhiv_contract(args.variant)
    args.scientific_protocol_identity = scientific_protocol_identity(args)
    args.enforce_dirty_worktree_policy = True
    validate_cuda_determinism_environment(args)
    for path in (args.save_dir, args.log_dir, args.data_root):
        Path(path).mkdir(parents=True, exist_ok=True)
    if not args.validate_cache_only:
        Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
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
        if args.precompute_cache_only or args.validate_cache_only:
            path = run_precompute_cache_only(args)
            label = "cache_validation_manifest" if args.validate_cache_only else "cache_precompute_report"
            print(f"{label}={path}")
            return 0
        rows, summary, epoch_rows = run_training(args)
        runs_path, summary_path = output_paths(args)
        existing = read_csv(runs_path) if (args.resume or args.skip_completed) else []
        merged = study_results.merge_run_rows_by_identity(existing + rows)
        write_csv(runs_path, RUN_FIELDS, merged)
        write_csv(summary_path, SUMMARY_FIELDS, summarize_rows(merged, summary_scope_for_args(args)))
        paired_path = paired_effect_output_path(args)
        if paired_path is not None:
            effect_rows = study_results.paired_effect_rows(
                merged,
                study_results.MolHIVComparisonSpec(args.treatment_axis),
            )
            if protocol_name(args) == "pilot_v3":
                effect_rows = [
                    row for row in effect_rows
                    if row.get("row_type") == "aggregate" and row.get("metric") == "valid_value"
                ]
            study_results.atomic_write_csv(paired_path, study_results.PAIRED_EFFECT_FIELDS, effect_rows)
            diagnostic_path = paired_effect_seed_diagnostic_output_path(args)
            if diagnostic_path is not None:
                diagnostic_rows = study_results.paired_effect_seed_diagnostic_rows(
                    merged,
                    study_results.MolHIVComparisonSpec(args.treatment_axis),
                )
                study_results.atomic_write_csv(diagnostic_path, study_results.PAIRED_EFFECT_FIELDS, diagnostic_rows)
        epoch_path = None
        if epoch_rows:
            epoch_path = learning_curve_path(args, runs_path)
            merge_epoch_rows(epoch_path, epoch_rows)
        write_cost_manifest(args, rows, result_path=runs_path, summary_path=summary_path, paired_effect_path=paired_path, epoch_path=epoch_path)
        print(f"runs={runs_path}")
        print(f"summary={summary_path}")
        if paired_path is not None:
            print(f"paired_effects={paired_path}")
            diagnostic_path = paired_effect_seed_diagnostic_output_path(args)
            if diagnostic_path is not None:
                print(f"paired_effect_seed_diagnostics={diagnostic_path}")
        print(f"cost_manifest={cost_manifest_root(args) / 'phase_d_cost_manifest.csv'}")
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
