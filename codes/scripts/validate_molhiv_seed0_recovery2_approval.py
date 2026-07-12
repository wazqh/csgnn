from __future__ import annotations

import argparse
import json
import hashlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = ROOT / "codes"
sys.path.insert(0, str(REPO_CODES))

from csgnn import molhiv_study_results as study_results  # noqa: E402
from csgnn.molhiv_contracts import require_molhiv_contract  # noqa: E402
from csgnn.molhiv_run_identity import canonical_json_hash  # noqa: E402
from experiments import run_molhiv as molhiv  # noqa: E402
from scripts import validate_molhiv_seed0_gpu_amendment as gpu_validator  # noqa: E402
from scripts import validate_molhiv_seed0_integration_approval as base_validator  # noqa: E402


APPROVAL_PATH = ROOT / "configs" / "molhiv_seed0_integration_recovery2_approval.yaml"
EXPECTED_PARENT_COMMIT = "7434df5572894b05157915c1ca951d3d5d487290"
EXPECTED_PARENT_TREE = "af779cca702e35ec21530edd4c05e873794584a4"
EXPECTED_RECOVERY_STUDY_ID = "molhiv_seed0_integration_v3_recovery2"
EXPECTED_RECOVERY_PROTOCOL = "integration_v3_recovery2"
EXPECTED_CUBLAS_WORKSPACE = molhiv.REQUIRED_CUBLAS_WORKSPACE_CONFIG
EXPECTED_POLICY = molhiv.CUDA_DETERMINISM_POLICY_CUBLAS_WORKSPACE
EXPECTED_VARIANTS = ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"]
EXPECTED_RESULT_ROOT = "results/molhiv/integration_v3_seed0_recovery2/"
EXPECTED_LOG_ROOT = "logs/molhiv/integration_v3_seed0_recovery2/"
EXPECTED_CHECKPOINT_ROOT = "results/molhiv/integration_v3_seed0_recovery2/checkpoints/"
EXPECTED_CURVE_PATH = "results/molhiv/learning_curves/integration_v3_seed0_recovery2_learning_curves.csv"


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


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _validate_parent_lineage() -> dict[str, str]:
    head = _git(["rev-parse", "HEAD"])
    tree = _git(["rev-parse", "HEAD^{tree}"])
    if head != EXPECTED_PARENT_COMMIT:
        subprocess.check_call(["git", "merge-base", "--is-ancestor", EXPECTED_PARENT_COMMIT, "HEAD"], cwd=ROOT)
    return {"git_commit": head, "git_tree": tree}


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
            "canonical_variant": contract.canonical_name,
            "model_family": contract.model_family,
            "backbone": args.backbone,
            "backbone_implementation": contract.backbone_implementation,
            "contract_implementation_id": contract.implementation_id,
            "contract_implementation_version": contract.implementation_version,
            "path_enabled": structural["path_enabled"],
            "path_semantics": structural["path_semantics"],
            "path_hop_start": structural["path_hop_start"],
            "path_hop_end": structural["path_hop_end"],
            "hop_levels": list(range(int(structural["path_hop_start"]), int(structural["path_hop_end"]) + 1))
            if structural["path_enabled"] else [],
            "cc_bins": structural["cc_bins"],
            "cc_channels": structural["cc_channels"],
            "cache_root": "" if variant == "base" else str(
                molhiv.v3_config_root(
                    ROOT / "cache" / "molhiv" / "prepared_v3",
                    molhiv.v3_structural_preprocessing_spec(
                        variant=variant,
                        path_radius_K=path_radius,
                        cycle_radius_R=cycle_radius,
                    ),
                    structural["structural_config_hash"],
                )
            ),
            "cache_state": "none" if variant == "base" else "complete_full_dataset_required",
            "cache_config_hash": structural["structural_config_hash"],
            "training_config_hash": identity.training.training_config_hash,
            "model_identity_hash": canonical_json_hash(training_config["model"]),
            "run_identity_hash": identity.run_identity_hash,
        })
    return rows


def build_completed_fixture_rows(identity_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values = {
        "base": (0.62, 0.61),
        "corrected_full_cem_K3_R6": (0.66, 0.64),
        "reconstruction_gine_cc_lenbin_R11": (0.65, 0.63),
    }
    rows: list[dict[str, Any]] = []
    for identity in identity_rows:
        variant = identity["variant"]
        args = _identity_args(variant, 3, 11 if variant == "reconstruction_gine_cc_lenbin_R11" else 6)
        contract = args.molhiv_contract
        valid_value, test_value = values[variant]
        row = {
            "study_id": EXPECTED_RECOVERY_STUDY_ID,
            "comparison_group_id": EXPECTED_RECOVERY_STUDY_ID,
            "treatment_axis": "variant",
            "track": "unified_cem",
            "dataset": "ogbg-molhiv",
            "dataset_release": molhiv.DATASET_RELEASE,
            "protocol": EXPECTED_RECOVERY_PROTOCOL,
            "split_protocol": EXPECTED_RECOVERY_PROTOCOL,
            "split_source": "official_ogb",
            "train_size": 32901,
            "valid_size": 4113,
            "test_size": 4113,
            "evaluator": "ogbg-molhiv",
            "metric": "rocauc",
            "backbone": "GINE",
            "variant": variant,
            "requested_variant": variant,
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
            "path_hop_end": identity["path_hop_end"] or "",
            "cc_encoding": contract.cc_encoding,
            "cc_length_bins": "|".join(str(item) for item in identity["cc_bins"]),
            "cc_channels": "|".join(str(item) for item in identity["cc_channels"]),
            "structural_placement": contract.structural_placement,
            "historical_reference": contract.historical_reference,
            "reconstruction": contract.reconstruction,
            "seed": 0,
            "valid_value": valid_value,
            "test_value": test_value,
            "best_epoch": 1,
            "metric_status": "ok",
            "selection_metric": "valid_rocauc",
            "test_evaluations": 1,
            "test_completed": True,
            "checkpoint_selection_split": "valid",
            "epochs": 1,
            "max_epochs": 1,
            "early_stopping_patience": 10,
            "batch_size": 32,
            "lr": 0.001,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "optimizer": "Adam",
            "scheduler": "",
            "gradient_clipping": "",
            "loss": "BCEWithLogitsLoss",
            "class_weighting": "",
            "hidden_dim": 64,
            "num_layers": 3,
            "dropout": 0.0,
            "pooling": "global_mean_pool",
            "readout": "global_mean_pool",
            "path_radius_K": args.path_radius,
            "cycle_radius_R": args.cycle_radius,
            "pathmask_backend": "bfs_hop_strata" if contract.use_pathmask else "none",
            "path_enum_backend": contract.path_support_semantics if contract.use_pathmask else "none",
            "cycle_enum_backend": "networkx_chordless_cycles" if contract.use_ccfeat else "none",
            "cache_state": "none" if variant == "base" else "warm",
            "cache_schema_version": "" if variant == "base" else 3,
            "preprocessing_version": "" if variant == "base" else molhiv.PREPROCESSING_VERSION_V3,
            "preprocessing_id": "" if variant == "base" else (
                "bfs_exact_hops_2_3__cc_len3_6_binary_logcount"
                if variant == "corrected_full_cem_K3_R6" else "path_none__cc_len4_11_binary"
            ),
            "structural_config_hash": identity["cache_config_hash"],
            "cache_scope": "" if variant == "base" else "full_dataset",
            "hop_levels_present": "|".join(str(item) for item in identity["hop_levels"]),
            "cache_provenance_status": "not_applicable" if variant == "base" else "validated_v2_with_warning",
            "cache_validation_status": "not_applicable" if variant == "base" else "valid",
            "approved_physical_gpu_index": 1,
            "physical_gpu_index": 1,
            "logical_cuda_index": 0,
            "cuda_visible_devices": "1",
            "gpu_execution_amendment_sha256": sha256_file(ROOT / "configs" / "molhiv_seed0_gpu_execution_amendment.yaml"),
            "gpu_execution_amendment_status": "validated",
            "cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE,
            "cuda_determinism_policy": EXPECTED_POLICY,
            "cuda_determinism_environment_validated": True,
            "training_config_hash": identity["training_config_hash"],
            "model_identity_hash": identity["model_identity_hash"],
            "code_identity_hash": "synthetic_recovery2_preflight_code_identity",
            "run_identity_hash": identity["run_identity_hash"],
            "config_hash": identity["training_config_hash"],
            "epochs_run": 1,
            "last_completed_epoch": 1,
            "early_stopped": False,
            "stop_reason": "max_epoch_reached",
            "completion_status": "completed",
            "test_evaluation_policy": "exactly_once_after_validation_best_restore",
            "runner_schema_version": molhiv.MOLHIV_RUNNER_SCHEMA_VERSION,
            "model_schema_version": molhiv.MOLHIV_MODEL_SCHEMA_VERSION,
            "run_status": "ok",
            "error": "",
            "smoke_only": False,
            "integration_smoke": False,
            "exclude_from_final_summary": True,
            "integration_only": True,
            "exclude_from_performance_claims": True,
            "decision_allowed": False,
            "decision_status": "not_applicable",
            "expected_run_count": 3,
            "test_descriptive_only": True,
            "scientific_label": args.scientific_label,
            "paper_reproduction": False,
            "pilot_only": False,
            "configuration_selection_source": "predefined_or_validation",
            "test_used_for_configuration_selection": False,
            "deterministic_flags": "set_seed",
            "precision": "float32",
            "amp_mode": "disabled",
            "dry_run": False,
            "cache_only": False,
        }
        study_results.attach_comparison_invariant(row, study_results.MolHIVComparisonSpec("variant"))
        rows.append(row)
    return rows


def _aggregate_pairing_status(effect_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_treatment: dict[str, dict[str, Any]] = {}
    for row in effect_rows:
        if row.get("row_type") != "aggregate":
            continue
        treatment = str(row.get("treatment_variant", ""))
        item = by_treatment.setdefault(treatment, {
            "comparison_invariant_hash": row.get("comparison_invariant_hash", ""),
            "control_variant": row.get("control_variant", ""),
            "treatment_variant": treatment,
            "pairing_status": "ok",
            "valid_paired_n": 0,
            "test_descriptive_paired_n": 0,
            "decision_status": study_results.NOT_APPLICABLE,
        })
        if row.get("metric") == "valid_value":
            item["valid_paired_n"] = int(row.get("valid_paired_n", 0) or 0)
        if row.get("metric") == "test_value":
            item["test_descriptive_paired_n"] = int(row.get("test_descriptive_paired_n", row.get("test_paired_n", 0)) or 0)
    return [by_treatment[key] for key in sorted(by_treatment)]


def validate_payload(payload: dict[str, Any], *, preflight_only: bool = False) -> dict[str, Any]:
    del preflight_only
    required = {
        "approval_schema_version": 1,
        "approval_status": "approved_postprocessing_recovery_only",
        "approval_scope": "exact_three_run_recovery2_matrix_only",
        "pairing_repair_parent_commit": EXPECTED_PARENT_COMMIT,
        "pairing_repair_parent_tree": EXPECTED_PARENT_TREE,
        "superseded_study_id": "molhiv_seed0_integration_v3_recovery1",
        "superseded_attempt_status": "failed_partial_postprocessing",
        "superseded_attempt_reusable": False,
        "recovery_study_id": EXPECTED_RECOVERY_STUDY_ID,
        "recovery_comparison_group_id": EXPECTED_RECOVERY_STUDY_ID,
        "recovery_protocol": EXPECTED_RECOVERY_PROTOCOL,
        "recovery_attempt_id": "recovery2",
        "approved_variants": EXPECTED_VARIANTS,
        "approved_seed_values": [0],
        "max_epochs": 1,
        "required_physical_gpu_index": 1,
        "logical_cuda_device": "cuda:0",
        "required_cuda_visible_devices": "1",
        "required_cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE,
        "cuda_determinism_policy": EXPECTED_POLICY,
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
    if payload["result_root"].rstrip("/") in {
        "results/molhiv/integration_v3_seed0",
        "results/molhiv/integration_v3_seed0_recovery1",
    }:
        raise ValueError("Recovery2 result root overlaps a superseded attempt")

    source = _validate_parent_lineage()
    original_sha = _validate_file_sha(payload, "original_approval_file", "original_approval_sha256")
    amendment_sha = _validate_file_sha(payload, "gpu_amendment_file", "gpu_amendment_sha256")
    recovery1_approval_sha = _validate_file_sha(payload, "recovery1_approval_file", "recovery1_approval_sha256")
    audit_sha = _validate_file_sha(
        payload,
        "recovery1_failed_postprocessing_audit_path",
        "recovery1_failed_postprocessing_audit_sha256",
    )
    inventory_sha = _validate_file_sha(
        payload,
        "recovery1_failed_postprocessing_inventory_path",
        "recovery1_failed_postprocessing_inventory_sha256",
    )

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

    audit = load_json(_relpath(payload["recovery1_failed_postprocessing_audit_path"]))
    _expect(audit, "attempt_status", "failed_partial_postprocessing")
    _expect(audit, "failure_commit", EXPECTED_PARENT_COMMIT)
    _expect(audit.get("study", {}), "matrix_complete", False)
    _expect(audit.get("study", {}), "integration_complete", False)
    _expect(audit.get("study", {}), "reusable_as_complete_study", False)
    _expect(audit.get("study", {}), "preserve_for_provenance", True)
    _expect(audit.get("reconstruction", {}), "execution_started", False)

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

    contract = payload.get("comparison_contract", {})
    if contract.get("treatment_axis") != "variant" or contract.get("contract_id") != "variant_treatment_gine_v1":
        raise ValueError("explicit variant treatment comparison contract is required")
    if contract.get("required_backbone") != "GINE":
        raise ValueError("comparison contract must require GINE")

    identity_rows = build_identity_preflight_rows()
    fixture_rows = build_completed_fixture_rows(identity_rows)
    hashes = {row["comparison_invariant_hash"] for row in fixture_rows}
    if len(hashes) != 1:
        raise ValueError(f"Recovery2 fixture comparison_invariant_hash mismatch: {sorted(hashes)}")
    if len({row["training_config_hash"] for row in fixture_rows}) != 3:
        raise ValueError("training_config_hash values must remain treatment-specific")
    if len({row["run_identity_hash"] for row in fixture_rows}) != 3:
        raise ValueError("run_identity_hash values must remain treatment-specific")

    summaries = study_results.summarize_rows(fixture_rows)
    effects = study_results.paired_effect_rows(fixture_rows, study_results.MolHIVComparisonSpec("variant"))
    pairing = _aggregate_pairing_status(effects)
    if [row["treatment_variant"] for row in pairing] != ["corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"]:
        raise ValueError(f"unexpected paired treatments: {pairing}")
    for row in pairing:
        if row["control_variant"] != "base" or row["valid_paired_n"] != 1 or row["test_descriptive_paired_n"] != 1:
            raise ValueError(f"bad pairing preflight row: {row}")
        if row["decision_status"] != study_results.NOT_APPLICABLE:
            raise ValueError("Recovery2 pairing must be non-decision-bearing")

    return {
        "recovery2_approval_validation_status": "passed",
        "approval_status": payload["approval_status"],
        "approval_scope": payload["approval_scope"],
        "source_identity": source,
        "original_approval_sha256": original_sha,
        "gpu_amendment_sha256": amendment_sha,
        "recovery1_approval_sha256": recovery1_approval_sha,
        "recovery1_failed_postprocessing_audit_sha256": audit_sha,
        "recovery1_failed_postprocessing_inventory_sha256": inventory_sha,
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
        "comparison_invariant_hash": next(iter(hashes)),
        "identity_preflight": identity_rows,
        "summary_preflight_rows": len(summaries),
        "paired_effect_preflight_rows": pairing,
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
    parser = argparse.ArgumentParser(description="Validate MolHIV seed-0 Recovery2 approval.")
    parser.add_argument("--approval", default=str(APPROVAL_PATH))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--identity-jsonl", action="store_true")
    parser.add_argument("--pairing-jsonl", action="store_true")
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
    elif args.pairing_jsonl:
        for row in result["paired_effect_preflight_rows"]:
            print(json.dumps(row, sort_keys=True))
    elif args.json or args.preflight_only:
        print(json.dumps(result, sort_keys=True))
    else:
        print("recovery2_approval_validation_status=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
