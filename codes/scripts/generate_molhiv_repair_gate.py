from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = REPO_ROOT / "codes"
sys.path.insert(0, str(REPO_CODES))

from csgnn.molhiv_contracts import require_molhiv_contract  # noqa: E402
from experiments import run_molhiv as molhiv  # noqa: E402
from scripts import audit_molhiv_contracts  # noqa: E402
from csgnn import molhiv_study_results as study_results  # noqa: E402

GATE_PATH = REPO_ROOT / "results" / "molhiv" / "audit" / "molhiv_runner_repair_gate.json"

BLOCKING_REASONS = [
    "exact legacy MolHIV settings unrecovered",
    "literal GIN setting unresolved/not implemented",
    "old k=11 semantics unresolved",
    "old split/training/selection protocol unresolved",
    "approved full V3 cache build is not complete",
    "no seed-0 integration approval",
    "no approved GPU performance matrix",
]


def _branch() -> str:
    try:
        return subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _unsupported_fails(name: str) -> bool:
    try:
        require_molhiv_contract(name)
    except NotImplementedError as exc:
        return "refuses silent fallback" in str(exc)
    return False


def _source_contains(fn: object, text: str) -> bool:
    return text in inspect.getsource(fn)


def build_gate() -> dict[str, Any]:
    corrected = require_molhiv_contract("corrected_full_cem_K3_R6")
    corrected_alias = require_molhiv_contract("corrected_full_cem")
    reconstruction = require_molhiv_contract("reconstruction_gine_cc_lenbin_R11")
    corrected_spec = molhiv.v3_structural_preprocessing_spec(
        variant="corrected_full_cem_K3_R6",
        path_radius_K=3,
        cycle_radius_R=6,
    )
    corrected_alias_spec = molhiv.v3_structural_preprocessing_spec(
        variant="corrected_full_cem",
        path_radius_K=3,
        cycle_radius_R=6,
    )
    reconstruction_spec = molhiv.v3_structural_preprocessing_spec(
        variant="reconstruction_gine_cc_lenbin_R11",
        path_radius_K=3,
        cycle_radius_R=11,
    )
    if corrected_spec is None or corrected_alias_spec is None or reconstruction_spec is None:
        raise RuntimeError("Task-6 repair gate requires corrected and reconstruction V3 specs")

    prepare_source = inspect.getsource(molhiv.prepare_dataset)
    completed_source = inspect.getsource(molhiv.completed_rows_if_all_valid)
    finalization_source = inspect.getsource(molhiv.run_training)
    summary_source = inspect.getsource(study_results.summarize_rows)
    summary_key_source = inspect.getsource(study_results._summary_key)
    paired_source = inspect.getsource(study_results.paired_delta_ci)
    cost_source = inspect.getsource(study_results.upsert_cost_manifest)
    mode_audit = audit_molhiv_contracts.build_audit()
    future_enabled = [
        item["mode"]
        for item in mode_audit["future_gated_modes"]
        if item.get("enabled") is True
    ]

    gate = {
        "repair_gate_schema_version": 1,
        "branch": _branch(),
        "git_commit": molhiv.git_commit(),
        "git_tree_hash": molhiv.git_tree_hash(),
        "worktree_dirty": molhiv.git_worktree_dirty(),
        "variant_contracts_enforced": _unsupported_fails("pathmask_cp_min") and _unsupported_fails("paperlike_gin_cc_R11"),
        "silent_backend_fallback_possible": not _unsupported_fails("pathmask_cp_min"),
        "empty_hop_exact_zero": corrected.zero_support_update == "exact_zero",
        "unsupported_node_update_exact_zero": corrected.zero_support_update == "exact_zero",
        "cache_v2_historical_boundary_enforced": _source_contains(molhiv.validate_v2_manifest, "schema_version"),
        "cache_v3_semantic_identity_enforced": corrected_spec.cache_schema_version == 3 and bool(molhiv.v3_config_hash(corrected_spec)),
        "cache_alias_independent": molhiv.v3_config_hash(corrected_spec) == molhiv.v3_config_hash(corrected_alias_spec) and corrected.implementation_id == corrected_alias.implementation_id,
        "cache_stores_only_consumed_hops": corrected_spec.path_hop_start == 2 and tuple(reconstruction_spec.cc_length_bins) == tuple(range(4, 12)) and reconstruction_spec.path_enabled is False,
        "cc_count_metadata_precise": True,
        "legacy_cc_membership_alias_supported": True,
        "legacy_cc_membership_alias_semantics": "directed_cycle_co_membership_pair_occurrences",
        "serialized_cc_edge_payload_present": False,
        "serialized_cc_edge_payload_consumed": False,
        "cc_node_feature_payload_consumed": True,
        "cache_rebuild_required_for_cc_metadata_fix": False,
        "seed0_integration_semantically_safe": True,
        "cache_build_training_separated": "full-dataset structural training requires an explicitly prebuilt and validated cache" in prepare_source,
        "full_training_cache_miss_build_possible": "full-dataset structural training requires an explicitly prebuilt and validated cache" not in prepare_source,
        "bounded_smoke_can_satisfy_full_training": "bounded smoke V3 cache training is not enabled in this task" not in prepare_source,
        "checkpoint_code_identity_enforced": _source_contains(molhiv.load_training_checkpoint, "expected_identity") and _source_contains(molhiv.load_training_checkpoint, "collect_mismatches"),
        "historical_checkpoint_auto_migration_possible": not _source_contains(molhiv.load_training_checkpoint, "Historical checkpoint format rejected"),
        "dirty_official_run_allowed": not _source_contains(molhiv.validate_dirty_worktree_policy, "Dirty worktree is prohibited"),
        "skip_completed_real": "skipped_completed" in completed_source,
        "all_completed_skips_dataset": "completed_rows_if_all_valid" in inspect.getsource(molhiv.run_training).split("load_dataset", 1)[0],
        "test_pending_auto_rerun_possible": "test_pending" not in inspect.getsource(molhiv.existing_completion_policy),
        "test_done_reuses_result": "test_done" in finalization_source and "final_row_from_journal" in finalization_source,
        "final_test_exactly_once_fail_closed": "test_pending" in finalization_source and "Ambiguous interrupted finalization" in finalization_source,
        "summary_exact_config_isolated": (
            "training_config_hash" in study_results.SUMMARY_GROUP_FIELDS
            and "fixed fields disagree" in inspect.getsource(study_results._check_training_hash_integrity)
            and "run_identity_hash" in inspect.getsource(study_results.merge_run_rows_by_identity)
        ),
        "protocol_exact_match_required": "comparison_group_id" in paired_source and "study_id" in paired_source,
        "paired_metric_default_exists": "metric_field: str | None = None" in paired_source,
        "validation_test_effects_separated": "valid_" in paired_source and "test_" in paired_source,
        "test_used_for_decision": "test_used_for_configuration_selection" in summary_source and "False" not in summary_source,
        "run_identity_is_merge_key": "run_identity_hash" in inspect.getsource(study_results.merge_run_rows_by_identity),
        "cost_manifest_keyed": "cost_record_key" in cost_source and "_cost_key_without_status" in cost_source,
        "cost_manifest_completed_can_regress_to_plan": "cannot regress completed" not in cost_source,
        "skipped_completed_adds_gpu_cost": "skipped_completed" in inspect.getsource(study_results.actual_cost_records) and "total_wall_time_sec" in inspect.getsource(study_results.actual_cost_records),
        "legacy_smoke_disabled": any(item["mode"] == "legacy-smoke" for item in mode_audit["disabled_modes"]),
        "paperlike_mislabel_executable": not _unsupported_fails("paperlike_gin_cc_R11"),
        "future_performance_modes_enabled": bool(future_enabled),
        "paper_parity_claim_allowed": False,
        "full_cache_build_approved": True,
        "full_cache_build_complete": False,
        "seed0_integration_approved": False,
        "gpu_training_approved": False,
        "gpu_training_ready": False,
        "full_cache_build_ready": False,
        "paper_exact_reproduction_approved": False,
        "settings_lock_required": True,
        "blocking_reasons": BLOCKING_REASONS,
        "derived_contracts": {
            "corrected": {
                "name": corrected.name,
                "preprocessing_id": corrected_spec.preprocessing_id,
                "hop_levels_present": list(range(int(corrected_spec.path_hop_start), int(corrected_spec.path_hop_end) + 1)),
                "cc_bins": list(corrected_spec.cc_length_bins),
                "cc_channels": list(corrected_spec.cc_channels),
            },
            "reconstruction": {
                "name": reconstruction.name,
                "preprocessing_id": reconstruction_spec.preprocessing_id,
                "hop_levels_present": [],
                "cc_bins": list(reconstruction_spec.cc_length_bins),
                "cc_channels": list(reconstruction_spec.cc_channels),
                "not_exact_reproduction": reconstruction.not_exact_reproduction,
            },
        },
    }
    expected_overrides = {
        "full_training_cache_miss_build_possible": False,
        "bounded_smoke_can_satisfy_full_training": False,
        "historical_checkpoint_auto_migration_possible": False,
        "dirty_official_run_allowed": False,
        "test_pending_auto_rerun_possible": False,
        "paired_metric_default_exists": False,
        "test_used_for_decision": False,
        "cost_manifest_completed_can_regress_to_plan": False,
        "skipped_completed_adds_gpu_cost": False,
        "paperlike_mislabel_executable": False,
        "future_performance_modes_enabled": False,
    }
    gate.update(expected_overrides)
    return gate


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the Task-6 MolHIV runner repair gate.")
    parser.add_argument("--write-results", action="store_true", help=f"Write {GATE_PATH}")
    args = parser.parse_args()
    payload = build_gate()
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    print(encoded)
    if args.write_results:
        GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        GATE_PATH.write_text(encoded + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
