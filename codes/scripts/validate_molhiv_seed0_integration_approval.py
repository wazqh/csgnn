from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = ROOT / "codes"
sys.path.insert(0, str(REPO_CODES))

from csgnn.molhiv_cc_metrics import (  # noqa: E402
    CC_COUNT_METADATA_SEMANTICS_VERSION,
    normalize_cc_count_metadata,
)


APPROVAL_PATH = ROOT / "configs" / "molhiv_seed0_integration_approval.yaml"
EXPECTED_PARENT_COMMIT = "fd281f41a76dc7d87a84e47ad72e63f2215b923e"
EXPECTED_PARENT_TREE = "5e4f9dccd3fd30fd2ceb4c7add0e99739e4915a9"
EXPECTED_GRAPH_COUNT = 41127
EXPECTED_STUDY_ID = "molhiv_seed0_integration_v3"
EXPECTED_PROTOCOL = "integration_v3"

EXPECTED_FILES = {
    "settings_lock_file": "d3a4a7cc462e788f7c150779b3c04592d55f43e75548e6d694b09cafaf625770",
    "full_cache_approval_file": "202b1c0ab27344e9e455c4562c7e5d36f82b5467e2ea54783ac74da0207d0930",
    "corrected_cache_audit_path": "9e68323c01dcec07db3d89bffe94639344c7f1c72d80034a29f22b4f2a0bacf6",
    "reconstruction_cache_audit_path": "2751ea72768c0e98fd396a65e1cef93a8400ae926027af57cccfdec4e3f35595",
    "cc_payload_audit_path": "b491599962d693cc23632cb282bd00db5a0644784636a3d695b0918ac47403bd",
}
FILE_DIGEST_KEYS = {
    "settings_lock_file": "settings_lock_file_sha256",
    "full_cache_approval_file": "full_cache_approval_file_sha256",
    "corrected_cache_audit_path": "corrected_cache_audit_sha256",
    "reconstruction_cache_audit_path": "reconstruction_cache_audit_sha256",
    "cc_payload_audit_path": "cc_payload_audit_sha256",
}

EXPECTED_VARIANTS = [
    {
        "variant": "base",
        "scientific_label": "current_gine_control",
        "path_radius_K": 3,
        "cycle_radius_R": 6,
        "cache_state": "none",
        "cache_provenance_status": "not_applicable",
        "paper_reproduction": False,
    },
    {
        "variant": "corrected_full_cem_K3_R6",
        "route_id": "corrected_current_k3r6_v3",
        "scientific_label": "corrected_current_evaluation",
        "path_radius_K": 3,
        "cycle_radius_R": 6,
        "cache_schema_version": 3,
        "preprocessing_id": "bfs_exact_hops_2_3__cc_len3_6_binary_logcount",
        "config_hash": "bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c",
        "cache_root": "/data3/qhu/CSGNN/cache/molhiv/prepared_v3/bfs_exact_hops_2_3__cc_len3_6_binary_logcount/bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c",
        "root_content_digest": "fea4abeb95de79d657280cf81a0277f262a5aae8f869a7404cd33098f732a5a8",
        "artifact_count": EXPECTED_GRAPH_COUNT,
        "hop_levels_present": [2, 3],
        "cc_bins": [3, 4, 5, 6],
        "cc_channels": ["binary", "log1p_count"],
        "paper_reproduction": False,
    },
    {
        "variant": "reconstruction_gine_cc_lenbin_R11",
        "route_id": "reconstruction_gine_cc_r11_v3",
        "scientific_label": "explicit_nonexact_reconstruction",
        "path_radius_K": 3,
        "cycle_radius_R": 11,
        "cache_schema_version": 3,
        "preprocessing_id": "path_none__cc_len4_11_binary",
        "config_hash": "e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17",
        "cache_root": "/data3/qhu/CSGNN/cache/molhiv/prepared_v3/path_none__cc_len4_11_binary/e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17",
        "root_content_digest": "70a7fbccd263eb8c825e53f491ebc432740c7868fd7fee0d43f11b812ea97929",
        "artifact_count": EXPECTED_GRAPH_COUNT,
        "path_enabled": False,
        "hop_levels_present": [],
        "cc_bins": [4, 5, 6, 7, 8, 9, 10, 11],
        "cc_channels": ["binary"],
        "reconstruction": True,
        "not_exact_reproduction": True,
        "paper_reproduction": False,
    },
]

EXPECTED_LOCKED_SETTINGS = {
    "hidden_dim": 64,
    "num_gine_layers": 3,
    "dropout": 0.0,
    "batch_size": 32,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "scheduler": None,
    "gradient_clipping": None,
    "loss": "BCEWithLogitsLoss",
    "class_weighting": None,
    "dataloader_worker_count": 0,
    "deterministic_settings": "set_seed",
    "precision": "float32",
    "amp_policy": "disabled",
    "pooling_readout": "global_mean_pool",
    "atom_encoder": True,
    "bond_encoder": True,
}

REQUIRED_PROHIBITIONS = {
    "seeds other than 0",
    "more than one epoch",
    "hyperparameter tuning",
    "K/R changes",
    "batch/hidden/dropout changes",
    "cache building or repair",
    "CPU fallback",
    "pilot/final runs",
    "using test metrics for decisions",
    "exact paper reproduction claims",
    "historical double-hop variants",
    "summary inclusion as final evidence",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: Path = APPROVAL_PATH) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return payload


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _relpath(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _expect(payload: dict[str, Any], key: str, expected: Any) -> None:
    if payload.get(key) != expected:
        raise ValueError(f"{key} mismatch: expected {expected!r}, observed {payload.get(key)!r}")


def _validate_file_hashes(payload: dict[str, Any]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for path_key, expected_hash in EXPECTED_FILES.items():
        digest_key = FILE_DIGEST_KEYS[path_key]
        path_value = payload.get(path_key)
        if not isinstance(path_value, str):
            raise ValueError(f"{path_key} must be a path string")
        _expect(payload, digest_key, expected_hash)
        observed_hash = sha256_file(_relpath(path_value))
        if observed_hash != expected_hash:
            raise ValueError(f"{digest_key} mismatch: expected {expected_hash}, observed {observed_hash}")
        observed[path_key] = observed_hash
    return observed


def _profile_fields(settings_lock: dict[str, Any], profile_name: str) -> dict[str, Any]:
    profiles = settings_lock.get("profiles")
    if not isinstance(profiles, dict) or profile_name not in profiles:
        raise ValueError(f"missing settings-lock profile: {profile_name}")
    fields = profiles[profile_name].get("fields")
    if not isinstance(fields, dict):
        raise ValueError(f"settings-lock profile has no fields: {profile_name}")
    return fields


def _field_value(fields: dict[str, Any], field: str) -> Any:
    entry = fields.get(field)
    if not isinstance(entry, dict):
        raise ValueError(f"missing settings-lock field: {field}")
    if entry.get("status") not in {"confirmed", "functionally_equivalent", "material_mismatch"}:
        raise ValueError(f"settings-lock field {field} is not verified: {entry.get('status')!r}")
    return entry.get("value")


def validate_settings_lock(path: Path) -> dict[str, Any]:
    settings = load_yaml(path)
    approvals = settings.get("global_approvals", {})
    if approvals.get("seed0_integration_approved") is not False:
        raise ValueError("settings lock must not pre-approve seed0 integration")
    if approvals.get("gpu_training_approved") is not False:
        raise ValueError("settings lock must not pre-approve GPU training")
    corrected = settings.get("profiles", {}).get("current_corrected_k3r6_verified", {})
    reconstruction = settings.get("profiles", {}).get("reconstruction_gine_cc_lenbin_r11_v1", {})
    paper = settings.get("profiles", {}).get("paper_text_literal", {})
    if corrected.get("implementation_verified") is not True:
        raise ValueError("current corrected settings are not verified")
    if reconstruction.get("not_exact_reproduction") is not True:
        raise ValueError("current reconstruction settings are not verified as non-exact")
    if paper.get("paper_reproduction") is not False:
        raise ValueError("paper exact reproduction must remain impossible/unapproved")

    corrected_fields = _profile_fields(settings, "current_corrected_k3r6_verified")
    historical_fields = _profile_fields(settings, "current_historical_doublehop_verified")
    reconstruction_fields = _profile_fields(settings, "reconstruction_gine_cc_lenbin_r11_v1")
    required = {
        "dataset_name": "ogbg-molhiv",
        "split_protocol": "official_ogb",
        "evaluator": "ogbg-molhiv",
        "backbone": "GINE",
        "atom_encoder": True,
        "bond_encoder": True,
        "selection_metric": "valid_rocauc",
        "test_policy": "exactly_once_after_validation_best_restore",
    }
    for field, expected in required.items():
        if _field_value(corrected_fields, field) != expected:
            raise ValueError(f"corrected settings-lock field mismatch: {field}")
    if _field_value(reconstruction_fields, "preprocessing_id") != "path_none__cc_len4_11_binary":
        raise ValueError("reconstruction preprocessing identity mismatch")
    for field, expected in {
        "hidden_dim": 64,
        "num_layers": 3,
        "dropout": 0.0,
        "batch_size": 32,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "early_stopping_patience": 10,
    }.items():
        if _field_value(historical_fields, field) != expected:
            raise ValueError(f"locked current training setting mismatch: {field}")
    return {"settings_classification": "settings_partially_locked"}


def validate_full_cache_approval(path: Path) -> None:
    approval = load_yaml(path)
    _expect(approval, "approval_status", "approved_cache_build_only")
    _expect(approval, "approval_scope", "exact_preprocessing_specs_only")
    _expect(approval, "full_cache_build_approved", True)
    _expect(approval, "paper_exact_reproduction_approved", False)
    _expect(approval, "seed0_integration_approved", False)
    _expect(approval, "gpu_training_approved", False)
    route_ids = [route.get("route_id") for route in approval.get("approved_routes", [])]
    if route_ids != ["corrected_current_k3r6_v3", "reconstruction_gine_cc_r11_v3"]:
        raise ValueError("full-cache approval must approve exactly the two V3 routes")


def _validate_manifest(variant: dict[str, Any]) -> None:
    if variant["variant"] == "base":
        return
    root = Path(variant["cache_root"])
    manifest = load_json(root / "manifest.json")
    for key in ("cache_schema_version", "cache_scope", "artifact_count", "config_hash", "preprocessing_id"):
        expected = variant.get(key)
        if key == "cache_scope":
            expected = "full_dataset"
        if manifest.get(key) != expected:
            raise ValueError(f"cache manifest {variant['route_id']} {key} mismatch")
    if manifest.get("cache_complete") is not True or manifest.get("build_status") != "complete":
        raise ValueError(f"cache manifest {variant['route_id']} is not complete")
    if manifest.get("dataset_num_graphs") != EXPECTED_GRAPH_COUNT:
        raise ValueError(f"cache manifest {variant['route_id']} graph count mismatch")
    if manifest.get("cc_length_bins") != variant["cc_bins"]:
        raise ValueError(f"cache manifest {variant['route_id']} CC bins mismatch")
    if manifest.get("cc_channels") != variant["cc_channels"]:
        raise ValueError(f"cache manifest {variant['route_id']} CC channels mismatch")
    if variant["variant"] == "corrected_full_cem_K3_R6":
        if manifest.get("path_hop_start") != 2 or manifest.get("path_hop_end") != 3:
            raise ValueError("corrected cache hop identity mismatch")
    if variant["variant"] == "reconstruction_gine_cc_lenbin_R11":
        if manifest.get("path_enabled") is not False:
            raise ValueError("R11 reconstruction cache must have no PathMask")
    cc_counts = normalize_cc_count_metadata(manifest)
    if cc_counts["cc_count_metadata_semantics_version"] != CC_COUNT_METADATA_SEMANTICS_VERSION:
        raise ValueError("precise CC metadata normalization version mismatch")
    if cc_counts["num_directed_cycle_co_membership_pair_occurrences"] == "not_recorded":
        raise ValueError("precise CC directed-pair count missing")
    if manifest.get("num_serialized_cc_support_edges", 0) not in {0, "0"}:
        raise ValueError("V3 cache must not serialize CC support edges")


def validate_audits(payload: dict[str, Any]) -> dict[str, Any]:
    corrected = load_json(_relpath(payload["corrected_cache_audit_path"]))
    reconstruction = load_json(_relpath(payload["reconstruction_cache_audit_path"]))
    cc_payload = load_json(_relpath(payload["cc_payload_audit_path"]))

    for audit, label, complete_key, digest in (
        (corrected, "corrected", "full_cache_build_complete", EXPECTED_VARIANTS[1]["root_content_digest"]),
        (reconstruction, "reconstruction", "reconstruction_full_cache_complete", EXPECTED_VARIANTS[2]["root_content_digest"]),
    ):
        _expect(audit, "status", "passed")
        _expect(audit, "artifact_count", EXPECTED_GRAPH_COUNT)
        _expect(audit, "strict_validation_status", "ok")
        _expect(audit, "validation_write_free", True)
        _expect(audit, complete_key, True)
        if audit.get("root_content_digest_after_validation") != digest:
            raise ValueError(f"{label} root content digest mismatch")
        if audit.get("source_graph_digest_validation") != "ok":
            raise ValueError(f"{label} source graph digest validation mismatch")
    _expect(reconstruction, "not_exact_reproduction", True)

    _expect(cc_payload, "cache_rebuild_required", False)
    _expect(cc_payload, "seed0_integration_semantically_safe", True)
    _expect(cc_payload, "metadata_fix_required", True)
    if cc_payload.get("issue_classifications", {}).get("model_semantics_mismatch", {}).get("applies") is not False:
        raise ValueError("model_semantics_mismatch must be false")
    if cc_payload.get("cache_identity_findings", {}).get("cache_identity_under_specified") is not False:
        raise ValueError("cache_identity_under_specified must be false")
    return {
        "corrected_cache_status": "passed",
        "reconstruction_cache_status": "passed",
        "cc_payload_status": cc_payload.get("cc_payload_audit_status", cc_payload.get("status")),
    }


def validate_matrix(matrix: dict[str, Any]) -> None:
    expected_top = {
        "study_id": EXPECTED_STUDY_ID,
        "comparison_group_id": EXPECTED_STUDY_ID,
        "protocol": EXPECTED_PROTOCOL,
        "track": "unified_cem",
        "dataset": "ogbg-molhiv",
        "split_protocol": "official_ogb",
        "split_sizes": {"train": 32901, "valid": 4113, "test": 4113},
        "evaluator_name": "ogbg-molhiv",
        "backbone_implementation": "GINE",
        "seed_values": [0],
        "expected_run_count": 3,
        "max_epochs": 1,
        "checkpoint_every": 1,
        "selection_metric": "valid_rocauc",
        "checkpoint_selection_split": "valid",
        "test_policy": "exactly_once_after_validation_best_restore",
        "test_used_for_configuration_selection": False,
        "integration_only": True,
        "exclude_from_final_summary": True,
        "exclude_from_performance_claims": True,
        "decision_allowed": False,
        "decision_status": "not_applicable",
        "paper_reproduction": False,
        "small_sample_warning": True,
    }
    for key, expected in expected_top.items():
        if matrix.get(key) != expected:
            raise ValueError(f"approved_matrix.{key} mismatch")
    if matrix.get("early_stopping_patience") != 10:
        raise ValueError("early_stopping_patience must use locked current value 10")
    if matrix.get("max_epochs") != 1:
        raise ValueError("max_epochs must be exactly 1")
    variants = matrix.get("variants")
    if variants != EXPECTED_VARIANTS:
        observed = [item.get("variant") for item in variants or [] if isinstance(item, dict)]
        raise ValueError(f"approved_matrix variants mismatch: {observed}")
    settings = matrix.get("locked_training_settings")
    if settings != EXPECTED_LOCKED_SETTINGS:
        raise ValueError("locked_training_settings mismatch")
    for variant in variants:
        _validate_manifest(variant)


def validate_payload(payload: dict[str, Any], *, preflight_only: bool = False) -> dict[str, Any]:
    del preflight_only
    required_top = {
        "approval_schema_version": 1,
        "approval_status": "approved_seed0_integration_only",
        "approval_scope": "exact_three_run_matrix_only",
        "approved_study_id": EXPECTED_STUDY_ID,
        "approved_comparison_group_id": EXPECTED_STUDY_ID,
        "approved_protocol": EXPECTED_PROTOCOL,
        "approval_parent_commit": EXPECTED_PARENT_COMMIT,
        "approval_parent_tree": EXPECTED_PARENT_TREE,
        "cc_metadata_fix_commit": EXPECTED_PARENT_COMMIT,
        "paper_exact_reproduction_approved": False,
        "paper_nonexact_reconstruction_label_required": True,
        "seed0_integration_approved": True,
        "seed0_gpu_execution_approved": True,
        "pilot_approved": False,
        "final_seed_approved": False,
        "general_gpu_training_approved": False,
    }
    for key, expected in required_top.items():
        _expect(payload, key, expected)
    parent_tree = git("rev-parse", f"{EXPECTED_PARENT_COMMIT}^{{tree}}")
    if parent_tree != EXPECTED_PARENT_TREE:
        raise ValueError("approval_parent_tree does not match approval_parent_commit")
    observed_hashes = _validate_file_hashes(payload)
    settings_status = validate_settings_lock(_relpath(payload["settings_lock_file"]))
    validate_full_cache_approval(_relpath(payload["full_cache_approval_file"]))
    audit_status = validate_audits(payload)
    validate_matrix(payload.get("approved_matrix", {}))

    required_preflight = payload.get("required_preflight", {})
    for key, expected in {
        "clean_tracked_worktree": True,
        "current_committed_source_identity_required": True,
        "corrected_full_cache_complete": True,
        "reconstruction_full_cache_complete": True,
        "require_complete_cache": True,
        "cuda_required_for_execution": True,
        "cpu_fallback_allowed": False,
        "foreign_gpu_process_allowed": False,
    }.items():
        if required_preflight.get(key) != expected:
            raise ValueError(f"required_preflight.{key} mismatch")
    prohibitions = set(payload.get("prohibited_operations", []))
    missing = sorted(REQUIRED_PROHIBITIONS - prohibitions)
    if missing:
        raise ValueError(f"missing prohibited operations: {missing}")

    matrix = payload["approved_matrix"]
    return {
        "approval_validation_status": "passed",
        "approval_status": payload["approval_status"],
        "approval_scope": payload["approval_scope"],
        "approval_parent_commit": payload["approval_parent_commit"],
        "approval_parent_tree": payload["approval_parent_tree"],
        "settings_classification": settings_status["settings_classification"],
        "file_sha256": observed_hashes,
        "study_id": matrix["study_id"],
        "comparison_group_id": matrix["comparison_group_id"],
        "protocol": matrix["protocol"],
        "variants": [variant["variant"] for variant in matrix["variants"]],
        "seed_values": matrix["seed_values"],
        "expected_run_count": matrix["expected_run_count"],
        "max_epochs": matrix["max_epochs"],
        "test_policy": matrix["test_policy"],
        "integration_only": matrix["integration_only"],
        "decision_status": matrix["decision_status"],
        "paper_reproduction": matrix["paper_reproduction"],
        "cache_status": audit_status,
        "cache_roots": {
            variant["variant"]: variant.get("cache_root", "")
            for variant in matrix["variants"]
        },
        "cache_root_digests": {
            variant["variant"]: variant.get("root_content_digest", "")
            for variant in matrix["variants"]
            if variant["variant"] != "base"
        },
        "locked_training_settings": matrix["locked_training_settings"],
        "preflight_only_side_effects": {
            "loads_full_dataset": False,
            "constructs_model": False,
            "constructs_optimizer": False,
            "invokes_cuda": False,
            "writes_cache": False,
            "executes_training": False,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate scoped MolHIV seed-0 integration approval.")
    parser.add_argument("--approval", default=str(APPROVAL_PATH))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    approval_path = Path(args.approval)
    if not approval_path.is_absolute():
        approval_path = ROOT / approval_path
    payload = load_yaml(approval_path)
    result = validate_payload(payload, preflight_only=args.preflight_only)
    if args.output:
        out = Path(args.output)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json or args.preflight_only:
        print(json.dumps(result, sort_keys=True))
    else:
        print("approval_validation_status=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
