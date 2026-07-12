from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = ROOT / "codes"
sys.path.insert(0, str(REPO_CODES))

from csgnn.molhiv_run_identity import canonical_json_hash  # noqa: E402
from csgnn.molhiv_contracts import require_molhiv_contract  # noqa: E402
from experiments import run_molhiv as molhiv  # noqa: E402
from scripts import validate_molhiv_seed0_gpu_amendment as gpu_validator  # noqa: E402
from scripts import validate_molhiv_seed0_integration_approval as base_validator  # noqa: E402


APPROVAL_PATH = ROOT / "configs" / "molhiv_seed0_integration_recovery_approval.yaml"
EXPECTED_SUPERSEDED_COMMIT = "a440f0cee831644582469a34f297f1e1eb13799c"
EXPECTED_RECOVERY_STUDY_ID = "molhiv_seed0_integration_v3_recovery1"
EXPECTED_RECOVERY_PROTOCOL = "integration_v3_recovery1"
EXPECTED_CUBLAS_WORKSPACE = molhiv.REQUIRED_CUBLAS_WORKSPACE_CONFIG
EXPECTED_POLICY = molhiv.CUDA_DETERMINISM_POLICY_CUBLAS_WORKSPACE
EXPECTED_VARIANTS = ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"]
EXPECTED_RESULT_ROOT = "results/molhiv/integration_v3_seed0_recovery1/"
EXPECTED_LOG_ROOT = "logs/molhiv/integration_v3_seed0_recovery1/"
EXPECTED_CHECKPOINT_ROOT = "results/molhiv/integration_v3_seed0_recovery1/checkpoints/"
EXPECTED_CURVE_PATH = "results/molhiv/learning_curves/integration_v3_seed0_recovery1_learning_curves.csv"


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


def _relpath(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _expect(payload: dict[str, Any], key: str, expected: Any) -> None:
    if payload.get(key) != expected:
        raise ValueError(f"{key} mismatch: expected {expected!r}, observed {payload.get(key)!r}")


def _validate_file_sha(payload: dict[str, Any], path_key: str, sha_key: str) -> str:
    path_value = payload.get(path_key)
    if not isinstance(path_value, str):
        raise ValueError(f"{path_key} must be a path string")
    expected = payload.get(sha_key)
    observed = sha256_file(_relpath(path_value))
    if observed != expected:
        raise ValueError(f"{sha_key} mismatch: expected {expected}, observed {observed}")
    return observed


def _identity_args(variant: str, path_radius: int, cycle_radius: int) -> SimpleNamespace:
    values = dict(
        track="unified_cem",
        variant=variant,
        backbone="GINE",
        seeds=[0],
        epochs=1,
        batch_size=32,
        hidden_dim=64,
        num_layers=3,
        dropout=0.0,
        path_gate_init=0.1,
        cc_gate_init=0.1,
        path_aggregation="mean",
        channel_norm="layernorm",
        lr=0.001,
        weight_decay=0.0,
        path_radius=path_radius,
        cycle_radius=cycle_radius,
        device="cuda",
        data_root=str(ROOT / "datasets" / "ogb"),
        cache_dir=str(ROOT / "cache" / "molhiv" / "prepared_v3"),
        save_dir=str(ROOT / EXPECTED_RESULT_ROOT),
        log_dir=str(ROOT / EXPECTED_LOG_ROOT),
        smoke=False,
        integration_smoke=False,
        convergence_pilot=False,
        convergence_protocol="",
        final_run=False,
        cache_schema_version=3,
        force_rebuild_cache=False,
        validate_cache_only=False,
        require_complete_cache=True,
        cache_scope="full_dataset",
        cache_limit_graphs=None,
        early_stopping_patience=10,
        resume=False,
        skip_completed=True,
        allow_dirty_worktree=False,
        checkpoint_every=1,
        limit_graphs=None,
        smoke_subset_seed=0,
        smoke_train_size=64,
        smoke_valid_size=32,
        smoke_test_size=32,
        study_id=EXPECTED_RECOVERY_STUDY_ID,
        comparison_group_id=EXPECTED_RECOVERY_STUDY_ID,
        treatment_axis="variant",
        protocol_override=EXPECTED_RECOVERY_PROTOCOL,
        integration_only=True,
        exclude_from_performance_claims=True,
        decision_allowed=False,
        expected_run_count=3,
        test_descriptive_only=True,
        scientific_label={
            "base": "current_gine_control",
            "corrected_full_cem_K3_R6": "corrected_current_evaluation",
            "reconstruction_gine_cc_lenbin_R11": "explicit_nonexact_reconstruction",
        }[variant],
        paper_reproduction=False,
        approved_physical_gpu_index=1,
        physical_gpu_index=1,
        logical_cuda_index=0,
        cuda_visible_devices="1",
        gpu_execution_amendment_sha256=sha256_file(ROOT / "configs" / "molhiv_seed0_gpu_execution_amendment.yaml"),
        gpu_execution_amendment_status="validated",
        cublas_workspace_config=EXPECTED_CUBLAS_WORKSPACE,
        cuda_determinism_policy=EXPECTED_POLICY,
        cuda_determinism_environment_validated=True,
        enforce_dirty_worktree_policy=False,
    )
    args = SimpleNamespace(**values)
    args.molhiv_contract = require_molhiv_contract(args.variant)
    return args


def build_identity_preflight_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant, path_radius, cycle_radius in (
        ("base", 3, 6),
        ("corrected_full_cem_K3_R6", 3, 6),
        ("reconstruction_gine_cc_lenbin_R11", 3, 11),
    ):
        args = _identity_args(variant, path_radius, cycle_radius)
        contract = args.molhiv_contract
        structural = molhiv.structural_identity_config(args, contract)
        training_config = molhiv.canonical_training_config(args, contract, protocol=EXPECTED_RECOVERY_PROTOCOL)
        identity = molhiv.build_run_identities(args, contract, EXPECTED_RECOVERY_PROTOCOL)[0]
        rows.append({
            "variant": variant,
            "contract_id": contract.implementation_id,
            "implementation_version": contract.implementation_version,
            "path_enabled": structural["path_enabled"],
            "path_semantics": structural["path_semantics"],
            "path_hop_start": structural["path_hop_start"],
            "path_hop_end": structural["path_hop_end"],
            "hop_levels": list(range(int(structural["path_hop_start"]), int(structural["path_hop_end"]) + 1))
            if structural["path_enabled"] else [],
            "cc_bins": structural["cc_bins"],
            "cc_channels": structural["cc_channels"],
            "cache_root": "" if variant == "base" else str(
                molhiv.v3_config_root(ROOT / "cache" / "molhiv" / "prepared_v3",
                                      molhiv.v3_structural_preprocessing_spec(
                                          variant=variant,
                                          path_radius_K=path_radius,
                                          cycle_radius_R=cycle_radius,
                                      ),
                                      structural["structural_config_hash"])
            ),
            "cache_state": "none" if variant == "base" else "complete_full_dataset_required",
            "cache_config_hash": structural["structural_config_hash"],
            "training_config_hash": identity.training.training_config_hash,
            "model_identity_hash": canonical_json_hash(training_config["model"]),
            "run_identity_hash": identity.run_identity_hash,
        })
    return rows


def validate_payload(payload: dict[str, Any], *, preflight_only: bool = False) -> dict[str, Any]:
    del preflight_only
    required = {
        "approval_schema_version": 1,
        "approval_status": "approved_failed_launch_recovery_only",
        "approval_scope": "exact_three_run_recovery_matrix_only",
        "superseded_attempt_study_id": "molhiv_seed0_integration_v3",
        "superseded_attempt_commit": EXPECTED_SUPERSEDED_COMMIT,
        "superseded_attempt_status": "failed_partial",
        "superseded_attempt_reusable": False,
        "recovery_study_id": EXPECTED_RECOVERY_STUDY_ID,
        "recovery_comparison_group_id": EXPECTED_RECOVERY_STUDY_ID,
        "recovery_protocol": EXPECTED_RECOVERY_PROTOCOL,
        "recovery_attempt_id": "recovery1",
        "approved_variants": EXPECTED_VARIANTS,
        "approved_seed_values": [0],
        "max_epochs": 1,
        "required_physical_gpu_index": 1,
        "logical_cuda_device": "cuda:0",
        "required_cuda_visible_devices": "1",
        "required_cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE,
        "result_root": EXPECTED_RESULT_ROOT,
        "log_root": EXPECTED_LOG_ROOT,
        "checkpoint_root": EXPECTED_CHECKPOINT_ROOT,
        "learning_curve_path": EXPECTED_CURVE_PATH,
        "integration_only": True,
        "exclude_from_final_summary": True,
        "exclude_from_performance_claims": True,
        "decision_allowed": False,
        "paper_reproduction": False,
        "pilot_approved": False,
        "final_seed_approved": False,
        "general_gpu_training_approved": False,
    }
    for key, expected in required.items():
        _expect(payload, key, expected)
    _expect(payload, "parent_repair_commit", EXPECTED_SUPERSEDED_COMMIT)
    _expect(payload, "cuda_determinism_policy", EXPECTED_POLICY)
    if EXPECTED_RESULT_ROOT.rstrip("/") == "results/molhiv/integration_v3_seed0":
        raise ValueError("internal recovery root constant overlaps failed attempt")
    if payload["result_root"].rstrip("/") == "results/molhiv/integration_v3_seed0":
        raise ValueError("recovery result root overlaps failed attempt")

    original_sha = _validate_file_sha(payload, "original_approval_file", "original_approval_sha256")
    amendment_sha = _validate_file_sha(payload, "gpu_amendment_file", "gpu_amendment_sha256")
    failed_audit_sha = _validate_file_sha(payload, "failed_attempt_audit_path", "failed_attempt_audit_sha256")

    base_result = base_validator.validate_payload(base_validator.load_yaml(_relpath(payload["original_approval_file"])), preflight_only=True)
    gpu_result = gpu_validator.validate_payload(gpu_validator.load_yaml(_relpath(payload["gpu_amendment_file"])), preflight_only=True)
    if base_result["variants"] != EXPECTED_VARIANTS:
        raise ValueError("original approval variants changed")
    if base_result["seed_values"] != [0] or base_result["max_epochs"] != 1:
        raise ValueError("original approval seed/epoch settings changed")
    if base_result["locked_training_settings"] != payload.get("locked_training_settings"):
        raise ValueError("locked training settings differ from original approval")
    if gpu_result["approved_physical_gpu_index"] != 1:
        raise ValueError("GPU amendment must approve physical GPU 1 only")

    audit = load_json(_relpath(payload["failed_attempt_audit_path"]))
    _expect(audit, "attempt_status", "failed_partial")
    _expect(audit, "failure_commit", EXPECTED_SUPERSEDED_COMMIT)
    _expect(audit.get("study", {}), "expected_runs", 3)
    _expect(audit.get("study", {}), "matrix_complete", False)
    _expect(audit.get("study", {}), "integration_complete", False)
    _expect(audit.get("study", {}), "reusable_for_recovery", False)

    expected_cache = {
        "corrected_full_cem_K3_R6": base_validator.EXPECTED_VARIANTS[1],
        "reconstruction_gine_cc_lenbin_R11": base_validator.EXPECTED_VARIANTS[2],
    }
    for variant, expected in expected_cache.items():
        observed = payload.get("validated_full_caches", {}).get(variant)
        if not isinstance(observed, dict):
            raise ValueError(f"missing validated cache entry for {variant}")
        for key in ("cache_root", "config_hash", "root_content_digest", "artifact_count"):
            if observed.get(key) != expected.get(key):
                raise ValueError(f"validated_full_caches.{variant}.{key} mismatch")

    identity_rows = build_identity_preflight_rows()
    return {
        "recovery_approval_validation_status": "passed",
        "approval_status": payload["approval_status"],
        "approval_scope": payload["approval_scope"],
        "original_approval_sha256": original_sha,
        "gpu_amendment_sha256": amendment_sha,
        "failed_attempt_audit_sha256": failed_audit_sha,
        "superseded_attempt_reusable": payload["superseded_attempt_reusable"],
        "recovery_study_id": payload["recovery_study_id"],
        "recovery_protocol": payload["recovery_protocol"],
        "variants": payload["approved_variants"],
        "seed_values": payload["approved_seed_values"],
        "max_epochs": payload["max_epochs"],
        "required_physical_gpu_index": payload["required_physical_gpu_index"],
        "required_cuda_visible_devices": payload["required_cuda_visible_devices"],
        "required_cublas_workspace_config": payload["required_cublas_workspace_config"],
        "cuda_determinism_policy": payload["cuda_determinism_policy"],
        "result_root": payload["result_root"],
        "log_root": payload["log_root"],
        "checkpoint_root": payload["checkpoint_root"],
        "learning_curve_path": payload["learning_curve_path"],
        "cache_roots": {variant: data["cache_root"] for variant, data in payload["validated_full_caches"].items()},
        "identity_preflight": identity_rows,
        "preflight_only_side_effects": {
            "loads_full_dataset": False,
            "reads_all_cache_artifacts": False,
            "constructs_model": False,
            "constructs_optimizer": False,
            "invokes_cuda": False,
            "writes_results": False,
            "executes_training": False,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate MolHIV seed-0 failed-launch recovery approval.")
    parser.add_argument("--approval", default=str(APPROVAL_PATH))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--identity-jsonl", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    approval_path = Path(args.approval)
    if not approval_path.is_absolute():
        approval_path = ROOT / approval_path
    result = validate_payload(load_yaml(approval_path), preflight_only=args.preflight_only)
    if args.output:
        out = Path(args.output)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.identity_jsonl:
        for row in result["identity_preflight"]:
            print(json.dumps(row, sort_keys=True))
    elif args.json or args.preflight_only:
        print(json.dumps(result, sort_keys=True))
    else:
        print("recovery_approval_validation_status=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
