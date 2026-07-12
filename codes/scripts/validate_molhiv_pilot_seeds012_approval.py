from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
from csgnn.molhiv_cc_metrics import (  # noqa: E402
    CC_COUNT_METADATA_SEMANTICS_VERSION,
    normalize_cc_count_metadata,
)
from csgnn.molhiv_contracts import require_molhiv_contract  # noqa: E402
from csgnn.molhiv_run_identity import canonical_json_hash  # noqa: E402
from experiments import run_molhiv as molhiv  # noqa: E402


APPROVAL_PATH = ROOT / "configs" / "molhiv_pilot_seeds012_approval.yaml"
EXPECTED_PARENT_COMMIT = "8e6c6c2b27f8093591ccdecd18704b06afe2e534"
EXPECTED_PARENT_TREE = "16321c755c202e5019d6317bc9237bb32ae4a36d"
EXPECTED_STUDY_ID = "molhiv_pilot_v3_seeds012"
EXPECTED_PROTOCOL = "pilot_v3"
EXPECTED_VARIANTS = ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"]
EXPECTED_SEEDS = [0, 1, 2]
EXPECTED_RUN_COUNT = 9
EXPECTED_GRAPH_COUNT = 41127
EXPECTED_CUBLAS_WORKSPACE = ":4096:8"
EXPECTED_FINAL_AUDIT_DIGEST = "395cc9c6e4202edcda863021c097b9bd5b717d5784950dd8d81727c846e47588"
EXPECTED_IDEMPOTENCE_DIGEST = "41950001c4fa247541e20939cf2f3a80266097679058be4baf37d9ea07606e06"
EXPECTED_EXECUTION_BUNDLE_DIGEST = "f4fa2be912b15c31d563da96c0bcf8da1476c05ec1ac6b70ca16317989a441be"
EXPECTED_SEMANTIC_BUNDLE_DIGEST = "23c57da36940c18edba2d521eb5c1d7ec171ab20710ddb6080c4d4beeabc7ebe"
EXPECTED_SETTINGS_SHA = "d3a4a7cc462e788f7c150779b3c04592d55f43e75548e6d694b09cafaf625770"
EXPECTED_FULL_CACHE_APPROVAL_SHA = "202b1c0ab27344e9e455c4562c7e5d36f82b5467e2ea54783ac74da0207d0930"

EXPECTED_CACHE_SPECS = {
    "corrected_full_cem_K3_R6": {
        "root_key": "corrected_cache_root",
        "digest_key": "corrected_cache_digest",
        "manifest_sha_key": "corrected_cache_manifest_sha256",
        "root": "/data3/qhu/CSGNN/cache/molhiv/prepared_v3/bfs_exact_hops_2_3__cc_len3_6_binary_logcount/bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c",
        "digest": "fea4abeb95de79d657280cf81a0277f262a5aae8f869a7404cd33098f732a5a8",
        "manifest_sha256": "4e43b382e025fe3a256cce2d3a1dba8c955697eaa0f5ab1dfe650fbb58d6ab6d",
        "config_hash": "bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c",
        "preprocessing_id": "bfs_exact_hops_2_3__cc_len3_6_binary_logcount",
        "cc_bins": [3, 4, 5, 6],
        "cc_channels": ["binary", "log1p_count"],
        "path_enabled": True,
        "path_hop_start": 2,
        "path_hop_end": 3,
    },
    "reconstruction_gine_cc_lenbin_R11": {
        "root_key": "reconstruction_cache_root",
        "digest_key": "reconstruction_cache_digest",
        "manifest_sha_key": "reconstruction_cache_manifest_sha256",
        "root": "/data3/qhu/CSGNN/cache/molhiv/prepared_v3/path_none__cc_len4_11_binary/e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17",
        "digest": "70a7fbccd263eb8c825e53f491ebc432740c7868fd7fee0d43f11b812ea97929",
        "manifest_sha256": "66e107fb5b4cc6e58d864c067e34924cc89258879df2a3b021d1bbd0e2068d80",
        "config_hash": "e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17",
        "preprocessing_id": "path_none__cc_len4_11_binary",
        "cc_bins": [4, 5, 6, 7, 8, 9, 10, 11],
        "cc_channels": ["binary"],
        "path_enabled": False,
        "path_hop_start": None,
        "path_hop_end": None,
    },
}

EXPECTED_LOCKED_SETTINGS = {
    "hidden_dim": 64,
    "num_gine_layers": 3,
    "dropout": 0.0,
    "batch_size": 32,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "scheduler": None,
    "warmup": None,
    "gradient_clipping": None,
    "loss": "BCEWithLogitsLoss",
    "class_weighting": None,
    "maximum_epochs": 50,
    "early_stopping_patience": 10,
    "minimum_epoch": None,
    "checkpoint_every": 1,
    "checkpoint_cadence": "every_epoch_and_validation_best",
    "dataloader_worker_count": 0,
    "precision": "float32",
    "amp_policy": "disabled",
    "deterministic_settings": "set_seed_and_torch_deterministic_algorithms_cublas_workspace_config",
    "pooling_readout": "global_mean_pool",
    "atom_encoder": True,
    "bond_encoder": True,
    "path_gate_init": 0.1,
    "cc_gate_init": 0.1,
    "path_aggregation": "mean",
    "channel_norm": "layernorm",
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


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _relpath(value: str | Path) -> Path:
    path = value if isinstance(value, Path) else Path(value)
    return path if path.is_absolute() else ROOT / path


def _expect(payload: dict[str, Any], key: str, expected: Any) -> None:
    if payload.get(key) != expected:
        raise ValueError(f"{key} mismatch: expected {expected!r}, observed {payload.get(key)!r}")


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def validate_source_parent(payload: dict[str, Any]) -> dict[str, str]:
    _expect(payload, "approval_parent_commit", EXPECTED_PARENT_COMMIT)
    _expect(payload, "approval_parent_tree", EXPECTED_PARENT_TREE)
    observed_tree = _git(["rev-parse", f"{EXPECTED_PARENT_COMMIT}^{{tree}}"])
    if observed_tree != EXPECTED_PARENT_TREE:
        raise ValueError("approval_parent_tree does not match approval_parent_commit")
    head = _git(["rev-parse", "HEAD"])
    tree = _git(["rev-parse", "HEAD^{tree}"])
    if head != EXPECTED_PARENT_COMMIT:
        subprocess.check_call(["git", "merge-base", "--is-ancestor", EXPECTED_PARENT_COMMIT, "HEAD"], cwd=ROOT)
    return {"git_commit": head, "git_tree": tree}


def validate_referenced_hash(payload: dict[str, Any], path_key: str, sha_key: str, expected: str) -> str:
    _expect(payload, sha_key, expected)
    path_value = payload.get(path_key)
    if not isinstance(path_value, str):
        raise ValueError(f"{path_key} must be a path string")
    observed = sha256_file(_relpath(path_value))
    if observed != expected:
        raise ValueError(f"{sha_key} mismatch: expected {expected}, observed {observed}")
    return observed


def validate_settings_lock(payload: dict[str, Any]) -> dict[str, Any]:
    validate_referenced_hash(payload, "settings_lock_file", "settings_lock_sha256", EXPECTED_SETTINGS_SHA)
    settings = load_yaml(_relpath(payload["settings_lock_file"]))
    profiles = settings.get("profiles", {})
    historical = profiles.get("current_historical_doublehop_verified", {}).get("fields", {})
    corrected = profiles.get("current_corrected_k3r6_verified", {}).get("fields", {})
    reconstruction = profiles.get("reconstruction_gine_cc_lenbin_r11_v1", {}).get("fields", {})
    if not historical or not corrected or not reconstruction:
        raise ValueError("settings lock missing current verified profiles")

    def field_value(fields: dict[str, Any], name: str) -> Any:
        entry = fields.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"missing settings-lock field: {name}")
        if entry.get("status") not in {"confirmed", "functionally_equivalent", "material_mismatch"}:
            raise ValueError(f"settings-lock field {name} is not verified")
        return entry.get("value")

    expected_historical = {
        "hidden_dim": 64,
        "num_layers": 3,
        "dropout": 0.0,
        "batch_size": 32,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "early_stopping_patience": 10,
        "epochs": 50,
    }
    for field, expected in expected_historical.items():
        if field_value(historical, field) != expected:
            raise ValueError(f"settings-lock current full-training setting mismatch: {field}")
    for fields in (corrected, reconstruction):
        if field_value(fields, "selection_metric") != "valid_rocauc":
            raise ValueError("selection_metric must be valid_rocauc")
        if field_value(fields, "test_policy") != "exactly_once_after_validation_best_restore":
            raise ValueError("test policy mismatch")
        if field_value(fields, "atom_encoder") is not True or field_value(fields, "bond_encoder") is not True:
            raise ValueError("AtomEncoder/BondEncoder settings mismatch")
    if payload.get("locked_training_settings") != EXPECTED_LOCKED_SETTINGS:
        raise ValueError("locked_training_settings mismatch")
    return {"settings_lock_sha256": EXPECTED_SETTINGS_SHA, "locked_training_settings": EXPECTED_LOCKED_SETTINGS}


def validate_seed0_acceptance(payload: dict[str, Any]) -> dict[str, Any]:
    validate_referenced_hash(
        payload,
        "seed0_final_acceptance_path",
        "seed0_final_acceptance_sha256",
        EXPECTED_FINAL_AUDIT_DIGEST,
    )
    validate_referenced_hash(
        payload,
        "seed0_idempotence_evidence_path",
        "seed0_idempotence_evidence_sha256",
        EXPECTED_IDEMPOTENCE_DIGEST,
    )
    audit = load_json(_relpath(payload["seed0_final_acceptance_path"]))
    evidence = load_json(_relpath(payload["seed0_idempotence_evidence_path"]))
    required_audit = {
        "status": "passed",
        "seed0_recovery2_execution_complete": True,
        "seed0_recovery2_postprocessing_v2_complete": True,
        "seed0_recovery2_final_acceptance": True,
        "pilot_semantically_possible": True,
        "pilot_approved": False,
        "immutable_bundle_digest_verified": True,
        "original_bundle_unchanged": True,
        "postprocessor_idempotence_verified": True,
        "durable_generation_evidence_verified": True,
        "method_evidence": False,
        "statistical_claim_allowed": False,
        "paper_result_allowed": False,
        "final_seed_approved": False,
        "general_gpu_training_approved": False,
        "paper_exact_reproduction_approved": False,
    }
    for key, expected in required_audit.items():
        if audit.get(key) != expected:
            raise ValueError(f"seed0 final acceptance mismatch: {key}")
    if audit.get("immutable_bundle_digest") != EXPECTED_EXECUTION_BUNDLE_DIGEST:
        raise ValueError("immutable execution bundle digest mismatch")
    if audit.get("semantic_output_bundle_digest") != EXPECTED_SEMANTIC_BUNDLE_DIGEST:
        raise ValueError("semantic v2 bundle digest mismatch")
    required_evidence = {
        "status": "passed",
        "execution_bundle_digest": EXPECTED_EXECUTION_BUNDLE_DIGEST,
        "semantic_output_bundle_digest": EXPECTED_SEMANTIC_BUNDLE_DIGEST,
        "idempotence_check_passed": True,
        "original_execution_bundle_modified": False,
        "existing_semantic_outputs_modified": False,
        "byte_different_file_count": 0,
        "semantic_output_file_count": 9,
    }
    for key, expected in required_evidence.items():
        if evidence.get(key) != expected:
            raise ValueError(f"seed0 idempotence evidence mismatch: {key}")
    output_root = _relpath(evidence["output_root"])
    runs = read_csv(output_root / "molhiv_seed0_integration_v3_recovery2_runs_v2.csv")
    summaries = read_csv(output_root / "molhiv_seed0_integration_v3_recovery2_summary_v2.csv")
    effects = read_csv(output_root / "molhiv_seed0_integration_v3_recovery2_paired_effects_v2.csv")
    diagnostics = read_csv(output_root / "molhiv_seed0_integration_v3_recovery2_paired_effect_seed_diagnostics_v2.csv")
    if len(runs) != 3 or sorted(row["variant"] for row in runs) != EXPECTED_VARIANTS:
        raise ValueError("seed0 accepted run identities mismatch")
    if len({row["run_identity_hash"] for row in runs}) != 3:
        raise ValueError("seed0 accepted run identities are not unique")
    if len(summaries) != 3 or len(effects) != 2 or len(diagnostics) != 2:
        raise ValueError("seed0 postprocessed summary/pairing contract mismatch")
    skip_audit = load_json(output_root / "completion_skip_audit_v2.json")
    if skip_audit.get("posthoc_verified_skippable_run_count") != 3 or skip_audit.get("loads_dataset") is not False:
        raise ValueError("posthoc skippable-run evidence mismatch")
    for row in runs:
        if row["variant"] == "base":
            continue
        if row.get("cc_count_metadata_semantics_version") not in {
            str(CC_COUNT_METADATA_SEMANTICS_VERSION),
            "cc_count_metadata_v2_precise_counts",
        }:
            raise ValueError("precise CC metadata version missing from seed0 runs")
        if row.get("num_directed_cycle_co_membership_pair_occurrences") in {"", "not_applicable", "not_recorded"}:
            raise ValueError("precise CC directed-pair metadata missing from seed0 runs")
        if row.get("num_serialized_cc_support_edges") not in {"0", 0}:
            raise ValueError("V3 seed0 rows must not serialize CC support edges")
    return {
        "seed0_final_acceptance_status": "passed",
        "seed0_execution_bundle_digest": EXPECTED_EXECUTION_BUNDLE_DIGEST,
        "seed0_semantic_v2_bundle_digest": EXPECTED_SEMANTIC_BUNDLE_DIGEST,
        "seed0_run_identity_count": len(runs),
    }


def validate_cache(payload: dict[str, Any], variant: str) -> dict[str, Any]:
    spec = EXPECTED_CACHE_SPECS[variant]
    _expect(payload, spec["root_key"], spec["root"])
    _expect(payload, spec["digest_key"], spec["digest"])
    _expect(payload, spec["manifest_sha_key"], spec["manifest_sha256"])
    root = Path(spec["root"])
    manifest_path = root / "manifest.json"
    if sha256_file(manifest_path) != spec["manifest_sha256"]:
        raise ValueError(f"{variant} manifest digest mismatch")
    manifest = load_json(manifest_path)
    expected = {
        "cache_schema_version": 3,
        "cache_scope": "full_dataset",
        "artifact_count": EXPECTED_GRAPH_COUNT,
        "dataset_num_graphs": EXPECTED_GRAPH_COUNT,
        "cache_complete": True,
        "build_status": "complete",
        "config_hash": spec["config_hash"],
        "preprocessing_id": spec["preprocessing_id"],
        "cc_length_bins": spec["cc_bins"],
        "cc_channels": spec["cc_channels"],
        "path_enabled": spec["path_enabled"],
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{variant} manifest {key} mismatch")
    if manifest.get("path_hop_start") != spec["path_hop_start"] or manifest.get("path_hop_end") != spec["path_hop_end"]:
        raise ValueError(f"{variant} manifest path hop identity mismatch")
    cc_counts = normalize_cc_count_metadata(manifest)
    if cc_counts["cc_count_metadata_semantics_version"] != CC_COUNT_METADATA_SEMANTICS_VERSION:
        raise ValueError(f"{variant} precise CC metadata version mismatch")
    if cc_counts["num_directed_cycle_co_membership_pair_occurrences"] == "not_recorded":
        raise ValueError(f"{variant} precise CC directed-pair count missing")
    if manifest.get("num_serialized_cc_support_edges", 0) not in {0, "0"}:
        raise ValueError(f"{variant} V3 cache must not serialize CC support edges")
    return {
        "variant": variant,
        "cache_root": spec["root"],
        "root_content_digest": spec["digest"],
        "manifest_sha256": spec["manifest_sha256"],
        "artifact_count": EXPECTED_GRAPH_COUNT,
    }


def validate_cache_approval(payload: dict[str, Any]) -> dict[str, Any]:
    validate_referenced_hash(
        payload,
        "full_cache_approval_file",
        "full_cache_approval_sha256",
        EXPECTED_FULL_CACHE_APPROVAL_SHA,
    )
    approval = load_yaml(_relpath(payload["full_cache_approval_file"]))
    if approval.get("approval_status") != "approved_cache_build_only":
        raise ValueError("full-cache approval status mismatch")
    if approval.get("seed0_integration_approved") is not False or approval.get("gpu_training_approved") is not False:
        raise ValueError("full-cache approval must remain cache-build-only")
    return {
        "full_cache_approval_sha256": EXPECTED_FULL_CACHE_APPROVAL_SHA,
        "cache_status": {
            "corrected_full_cem_K3_R6": validate_cache(payload, "corrected_full_cem_K3_R6"),
            "reconstruction_gine_cc_lenbin_R11": validate_cache(payload, "reconstruction_gine_cc_lenbin_R11"),
        },
    }


def _identity_args(variant: str, seed: int) -> SimpleNamespace:
    path_radius = 3
    cycle_radius = 11 if variant == "reconstruction_gine_cc_lenbin_R11" else 6
    args = SimpleNamespace(
        track="unified_cem",
        variant=variant,
        backbone="GINE",
        seeds=[seed],
        epochs=50,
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
        save_dir=str(ROOT / "results" / "molhiv" / "pilot_v3_seeds012"),
        log_dir=str(ROOT / "logs" / "molhiv" / "pilot_v3_seeds012"),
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
        study_id=EXPECTED_STUDY_ID,
        comparison_group_id=EXPECTED_STUDY_ID,
        treatment_axis="variant",
        protocol_override=EXPECTED_PROTOCOL,
        integration_only=False,
        exclude_from_performance_claims=True,
        decision_allowed=True,
        expected_run_count=EXPECTED_RUN_COUNT,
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
        gpu_execution_amendment_sha256=sha256_file(APPROVAL_PATH),
        gpu_execution_amendment_status="validated",
        cublas_workspace_config=EXPECTED_CUBLAS_WORKSPACE,
        cuda_determinism_policy=molhiv.CUDA_DETERMINISM_POLICY_CUBLAS_WORKSPACE,
        cuda_determinism_environment_validated=True,
        enforce_dirty_worktree_policy=False,
    )
    args.molhiv_contract = require_molhiv_contract(args.variant)
    return args


def build_identity_preflight_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in EXPECTED_VARIANTS:
        for seed in EXPECTED_SEEDS:
            args = _identity_args(variant, seed)
            contract = args.molhiv_contract
            identity = molhiv.build_run_identities(args, contract, EXPECTED_PROTOCOL)[seed]
            training_config = molhiv.canonical_training_config(args, contract, protocol=EXPECTED_PROTOCOL)
            structural = molhiv.structural_identity_config(args, contract)
            rows.append({
                "study_id": EXPECTED_STUDY_ID,
                "protocol": EXPECTED_PROTOCOL,
                "variant": variant,
                "canonical_variant": contract.canonical_name,
                "seed": seed,
                "model_identity_hash": canonical_json_hash(training_config["model"]),
                "training_config_hash": identity.training.training_config_hash,
                "code_identity_hash": identity.code_identity_hash,
                "run_identity_hash": identity.run_identity_hash,
                "structural_config_hash": structural["structural_config_hash"],
                "path_enabled": structural["path_enabled"],
                "cc_bins": structural["cc_bins"],
                "cc_channels": structural["cc_channels"],
            })
    return rows


def _fixture_row(identity: dict[str, Any]) -> dict[str, Any]:
    variant = identity["variant"]
    seed = int(identity["seed"])
    contract = require_molhiv_contract(variant)
    valid_values = {
        "base": [0.60, 0.62, 0.64],
        "corrected_full_cem_K3_R6": [0.63, 0.61, 0.67],
        "reconstruction_gine_cc_lenbin_R11": [0.62, 0.65, 0.63],
    }
    test_values = {
        "base": [0.58, 0.60, 0.62],
        "corrected_full_cem_K3_R6": [0.59, 0.61, 0.60],
        "reconstruction_gine_cc_lenbin_R11": [0.57, 0.62, 0.64],
    }
    row = {field: "" for field in molhiv.RUN_FIELDS}
    row.update({
        "runner_schema_version": molhiv.MOLHIV_RUNNER_SCHEMA_VERSION,
        "model_schema_version": molhiv.MOLHIV_MODEL_SCHEMA_VERSION,
        "checkpoint_schema_version": molhiv.MOLHIV_CHECKPOINT_SCHEMA_VERSION,
        "completion_schema_version": molhiv.MOLHIV_COMPLETION_SCHEMA_VERSION,
        "study_id": EXPECTED_STUDY_ID,
        "comparison_group_id": EXPECTED_STUDY_ID,
        "treatment_axis": "variant",
        "track": "unified_cem",
        "dataset": "ogbg-molhiv",
        "dataset_release": molhiv.DATASET_RELEASE,
        "protocol": EXPECTED_PROTOCOL,
        "split_protocol": EXPECTED_PROTOCOL,
        "evaluator": "ogbg-molhiv",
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
        "path_hop_end": 3 if contract.use_pathmask else "",
        "cc_encoding": contract.cc_encoding,
        "cc_length_bins": "|".join(
            str(item) for item in molhiv.contract_cc_length_bins(
                contract,
                11 if variant == "reconstruction_gine_cc_lenbin_R11" else 6,
            )
        ),
        "cc_channels": "|".join(molhiv.contract_cc_feature_channels(contract, 11 if variant == "reconstruction_gine_cc_lenbin_R11" else 6)) if contract.use_ccfeat else "",
        "structural_placement": contract.structural_placement,
        "historical_reference": contract.historical_reference,
        "reconstruction": contract.reconstruction,
        "seed": seed,
        "split_source": "official_ogb",
        "train_size": 32901,
        "valid_size": 4113,
        "test_size": 4113,
        "metric": "rocauc",
        "valid_value": valid_values[variant][seed],
        "test_value": test_values[variant][seed],
        "best_epoch": 12 + seed,
        "metric_status": "ok",
        "selection_metric": "valid_rocauc",
        "test_evaluations": 1,
        "checkpoint_selection_split": "valid",
        "num_params": 1,
        "total_trainable_params": 1,
        "active_trainable_params": 1,
        "inactive_trainable_params": 0,
        "parameter_activity_status": "verified",
        "epochs": 50,
        "max_epochs": 50,
        "early_stopping_patience": 10,
        "batch_size": 32,
        "lr": 0.001,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "hidden_dim": 64,
        "num_layers": 3,
        "dropout": 0.0,
        "pooling": "global_mean_pool",
        "readout": "global_mean_pool",
        "path_radius_K": 3,
        "cycle_radius_R": 11 if variant == "reconstruction_gine_cc_lenbin_R11" else 6,
        "pathmask_backend": molhiv.PATHMASK_BACKEND_BFS if contract.use_pathmask else "none",
        "path_enum_backend": contract.path_support_semantics if contract.use_pathmask else "none",
        "cycle_enum_backend": molhiv.CYCLE_ENUM_BACKEND if contract.use_ccfeat else "none",
        "num_serialized_cc_support_edges": 0 if contract.use_ccfeat else "not_applicable",
        "cc_count_metadata_semantics_version": CC_COUNT_METADATA_SEMANTICS_VERSION if contract.use_ccfeat else "",
        "cc_feature_payload_consumed": bool(contract.use_ccfeat),
        "cc_edge_payload_consumed": False,
        "cache_state": "none" if variant == "base" else "complete_full_dataset_required",
        "cache_schema_version": "" if variant == "base" else 3,
        "preprocessing_id": "" if variant == "base" else EXPECTED_CACHE_SPECS[variant]["preprocessing_id"],
        "structural_config_hash": identity["structural_config_hash"],
        "cache_scope": "none" if variant == "base" else "full_dataset",
        "source_graph_digest_validation": "ok" if variant != "base" else "not_applicable",
        "cache_provenance_status": "not_applicable" if variant == "base" else "validated_full_v3_cache",
        "cache_validation_status": "not_applicable" if variant == "base" else "ok",
        "edge_index_preserved": True,
        "edge_attr_preserved": True,
        "device": "cuda",
        "git_commit": EXPECTED_PARENT_COMMIT,
        "git_tree_hash": EXPECTED_PARENT_TREE,
        "worktree_dirty": False,
        "source_state_digest": "pilot_preflight_fixture",
        "approved_physical_gpu_index": 1,
        "physical_gpu_index": 1,
        "logical_cuda_index": 0,
        "cuda_visible_devices": "1",
        "gpu_execution_amendment_sha256": sha256_file(APPROVAL_PATH),
        "gpu_execution_amendment_status": "validated",
        "cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE,
        "cuda_determinism_policy": molhiv.CUDA_DETERMINISM_POLICY_CUBLAS_WORKSPACE,
        "cuda_determinism_environment_validated": True,
        "model_identity_hash": identity["model_identity_hash"],
        "training_config_hash": identity["training_config_hash"],
        "code_identity_hash": identity["code_identity_hash"],
        "run_identity_hash": identity["run_identity_hash"],
        "config_hash": identity["training_config_hash"],
        "checkpoint_dir": f"results/molhiv/pilot_v3_seeds012/checkpoints/{variant}/seed_{seed}",
        "best_checkpoint_sha256": f"fixture-best-{variant}-{seed}",
        "last_checkpoint_sha256": f"fixture-last-{variant}-{seed}",
        "epochs_run": 50,
        "last_completed_epoch": 50,
        "early_stopped": False,
        "stop_reason": "max_epoch_reached",
        "completion_status": "completed",
        "test_completed": True,
        "test_evaluation_policy": "exactly_once_after_validation_best_restore",
        "run_status": "ok",
        "numpy_version": "fixture",
        "rdkit_distribution": "fixture",
        "rdkit_version": "fixture",
        "ogb_version": "fixture",
        "torch_version": "fixture",
        "pyg_version": "fixture",
        "environment_abi_status": "compatible",
        "environment_preflight_passed": True,
        "smoke_only": False,
        "integration_smoke": False,
        "exclude_from_final_summary": True,
        "integration_only": False,
        "exclude_from_performance_claims": True,
        "decision_allowed": True,
        "decision_status": "not_applicable",
        "decision_source": "validation_only",
        "expected_run_count": EXPECTED_RUN_COUNT,
        "test_descriptive_only": True,
        "scientific_label": {
            "base": "current_gine_control",
            "corrected_full_cem_K3_R6": "corrected_current_evaluation",
            "reconstruction_gine_cc_lenbin_R11": "explicit_nonexact_reconstruction",
        }[variant],
        "paper_reproduction": False,
        "pilot_only": True,
        "configuration_selection_source": "predefined_approval_and_validation_only",
        "test_used_for_configuration_selection": False,
        "path_aggregation": "mean" if contract.use_pathmask else "",
        "path_gate_init": 0.1 if contract.use_pathmask else "",
        "cc_gate_init": 0.1 if contract.use_ccfeat else "",
        "channel_norm": "layernorm" if (contract.use_pathmask or contract.use_ccfeat) else "",
        "not_exact_reproduction": True if variant == "reconstruction_gine_cc_lenbin_R11" else "",
        "deterministic_flags": "set_seed",
        "precision": "float32",
        "amp_mode": "disabled",
        "dry_run": False,
        "cache_only": False,
    })
    study_results.attach_comparison_invariant(row, study_results.MolHIVComparisonSpec("variant"))
    return row


def build_completed_fixture_rows(identity_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_fixture_row(identity) for identity in identity_rows]


def validation_only_paired_effect_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row for row in study_results.paired_effect_rows(rows, study_results.MolHIVComparisonSpec("variant"))
        if row.get("row_type") == "aggregate" and row.get("metric") == "valid_value"
    ]


def validate_matrix_and_policies(payload: dict[str, Any]) -> None:
    required_top = {
        "approval_schema_version": 1,
        "approval_status": "approved_three_seed_pilot_only",
        "approval_scope": "exact_nine_run_matrix_only",
        "approved_study_id": EXPECTED_STUDY_ID,
        "approved_comparison_group_id": EXPECTED_STUDY_ID,
        "approved_protocol": EXPECTED_PROTOCOL,
        "approved_variants": EXPECTED_VARIANTS,
        "approved_seeds": EXPECTED_SEEDS,
        "expected_run_count": EXPECTED_RUN_COUNT,
        "physical_gpu_index": 1,
        "logical_cuda_device": "cuda:0",
        "cuda_visible_devices": "1",
        "cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE,
        "result_root": "results/molhiv/pilot_v3_seeds012/",
        "log_root": "logs/molhiv/pilot_v3_seeds012/",
        "checkpoint_root": "results/molhiv/pilot_v3_seeds012/checkpoints/",
        "learning_curve_path": "results/molhiv/learning_curves/pilot_v3_seeds012_learning_curves.csv",
        "integration_results_reusable": False,
        "historical_checkpoints_reusable": False,
        "pilot_approved": True,
        "final_seed_approved": False,
        "general_gpu_training_approved": False,
        "paper_exact_reproduction_approved": False,
    }
    for key, expected in required_top.items():
        _expect(payload, key, expected)
    if any(item in payload["approved_variants"] for item in ("parameter_matched_base", "full_cem_bfs_cc", "paperlike_gin_cc_R11")):
        raise ValueError("forbidden pilot variant approved")
    selection = payload.get("selection_policy", {})
    if selection.get("selection_metric") != "valid_rocauc" or selection.get("checkpoint_selection_split") != "valid":
        raise ValueError("validation-only selection policy required")
    if "seed0" in str(selection.get("configuration_selection_source", "")).lower():
        raise ValueError("pilot settings must not be inferred from seed-0 results")
    test_policy = payload.get("test_policy", {})
    if test_policy.get("test_evaluation_policy") != "exactly_once_after_validation_best_restore":
        raise ValueError("test exactly once policy required")
    if test_policy.get("test_descriptive_only") is not True or test_policy.get("test_used_for_configuration_selection") is not False:
        raise ValueError("test descriptive-only policy required")
    decision = payload.get("pilot_decision_policy", {})
    if decision.get("significance_required") is not False or decision.get("test_delta_changes_decision") is not False:
        raise ValueError("pilot decision policy must not require significance or use test deltas")
    if decision.get("paired_seeds") != EXPECTED_SEEDS:
        raise ValueError("pilot decision policy paired seeds mismatch")
    if decision.get("primary_comparison", {}).get("decision_source") != "validation_only":
        raise ValueError("primary decision source must be validation_only")


def validate_payload(payload: dict[str, Any], *, preflight_only: bool = False) -> dict[str, Any]:
    del preflight_only
    source = validate_source_parent(payload)
    validate_matrix_and_policies(payload)
    settings = validate_settings_lock(payload)
    seed0 = validate_seed0_acceptance(payload)
    caches = validate_cache_approval(payload)
    identity_rows = build_identity_preflight_rows()
    if len(identity_rows) != EXPECTED_RUN_COUNT:
        raise ValueError("identity preflight did not construct 9 rows")
    if len({row["run_identity_hash"] for row in identity_rows}) != EXPECTED_RUN_COUNT:
        raise ValueError("run identities are not unique")
    if sorted({row["seed"] for row in identity_rows}) != EXPECTED_SEEDS:
        raise ValueError("identity preflight seed mismatch")
    if any(not row["model_identity_hash"] for row in identity_rows):
        raise ValueError("model identity hash missing")
    fixture_rows = build_completed_fixture_rows(identity_rows)
    summaries = study_results.summarize_rows(fixture_rows)
    paired = validation_only_paired_effect_rows(fixture_rows)
    diagnostics = study_results.paired_effect_seed_diagnostic_rows(fixture_rows, study_results.MolHIVComparisonSpec("variant"))
    shared_hash = canonical_json_hash({
        "study_id": EXPECTED_STUDY_ID,
        "comparison_group_id": EXPECTED_STUDY_ID,
        "protocol": EXPECTED_PROTOCOL,
        "variants": EXPECTED_VARIANTS,
        "seeds": EXPECTED_SEEDS,
        "locked_training_settings": EXPECTED_LOCKED_SETTINGS,
        "selection_metric": "valid_rocauc",
        "test_policy": "descriptive_only",
    })
    if len(summaries) != 3 or len(paired) != 2 or len(diagnostics) != 6:
        raise ValueError("preflight summary/pairing fixture counts mismatch")
    return {
        "approval_validation_status": "passed",
        "approval_status": payload["approval_status"],
        "study_id": EXPECTED_STUDY_ID,
        "comparison_group_id": EXPECTED_STUDY_ID,
        "protocol": EXPECTED_PROTOCOL,
        "variants": EXPECTED_VARIANTS,
        "seeds": EXPECTED_SEEDS,
        "expected_run_count": EXPECTED_RUN_COUNT,
        "full_training_budget": {"maximum_epochs": 50, "early_stopping_patience": 10, "checkpoint_every": 1},
        "source_identity": source,
        "settings": settings,
        "seed0_acceptance": seed0,
        "cache_identities": caches["cache_status"],
        "run_identity_count": len(identity_rows),
        "distinct_seed_count": len({row["seed"] for row in identity_rows}),
        "run_identities": identity_rows,
        "comparison_invariant_hash": shared_hash,
        "summary_preflight_rows": len(summaries),
        "aggregate_paired_effect_rows": len(paired),
        "seed_diagnostic_pair_rows": len(diagnostics),
        "decision_policy": payload["pilot_decision_policy"],
        "result_roots": {
            "result_root": payload["result_root"],
            "log_root": payload["log_root"],
            "checkpoint_root": payload["checkpoint_root"],
            "learning_curve_path": payload["learning_curve_path"],
        },
        "completion_cost_policy": {
            "study_plan_count": 1,
            "expected_run_actual_count_after_completion": 9,
            "study_actual_after_all_complete": True,
            "skip_invocation_count_distinct_from_skipped_run_count": True,
            "skipped_completed_runs_add_gpu_cost": 0,
            "test_finalization_policy": "fail_closed_exactly_once",
        },
        "preflight_only_side_effects": {
            "loads_ogb": False,
            "constructs_model": False,
            "constructs_optimizer": False,
            "invokes_cuda": False,
            "writes_results": False,
            "writes_cache": False,
            "executes_training": False,
            "evaluates_model": False,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate MolHIV three-seed pilot approval.")
    parser.add_argument("--approval", default=str(APPROVAL_PATH))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    approval_path = _relpath(args.approval)
    result = validate_payload(load_yaml(approval_path), preflight_only=args.preflight_only)
    if args.output:
        output = _relpath(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json or args.preflight_only:
        print(json.dumps(result, sort_keys=True))
    else:
        print("approval_validation_status=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
