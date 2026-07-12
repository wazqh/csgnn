from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from csgnn.molhiv_run_identity import canonical_json_hash


NOT_APPLICABLE = "not_applicable"
ALLOWED_METRIC_FIELDS = frozenset({"valid_value", "test_value"})
ALLOWED_TREATMENT_AXES = frozenset({"variant", "backbone", "encoding", "radius"})
PERFORMANCE_PROTOCOLS = frozenset({
    "pilot",
    "convergence_pilot",
    "convergence_pilot_v2",
    "corrected_integration_v3",
    "corrected_pilot_v3",
    "reconstruction_integration_v3",
    "reconstruction_pilot_v3",
    "pilot_v3",
    "integration_v3",
    "integration_v3_recovery1",
    "integration_v3_recovery2",
    "final",
    "official_ogb_split",
})


@dataclass(frozen=True)
class MolHIVStudyIdentity:
    study_id: str
    comparison_group_id: str
    protocol: str


@dataclass(frozen=True)
class MolHIVComparisonSpec:
    treatment_axis: str = "variant"
    contract_id: str = "variant_treatment_gine_v1"

    def __post_init__(self) -> None:
        if self.treatment_axis not in ALLOWED_TREATMENT_AXES:
            raise ValueError(f"Unsupported MolHIV treatment_axis: {self.treatment_axis}")
        if self.treatment_axis == "variant" and self.contract_id != "variant_treatment_gine_v1":
            raise ValueError(f"Unsupported MolHIV variant comparison contract: {self.contract_id}")


@dataclass(frozen=True)
class MolHIVSummaryGroup:
    key: tuple[str, ...]
    fields: dict[str, Any]


@dataclass(frozen=True)
class MolHIVPairedEffect:
    study_id: str
    comparison_group_id: str
    treatment_axis: str
    metric: str
    treatment_variant: str
    control_variant: str


@dataclass(frozen=True)
class MolHIVCostRecordKey:
    record_type: str
    study_id: str
    mode: str
    protocol: str
    dataset: str
    comparison_group_id: str
    canonical_variant: str
    matrix_id: str
    training_config_hash: str
    code_identity_hash: str
    preprocessing_id: str
    structural_config_hash: str
    status: str


SUMMARY_GROUP_FIELDS = [
    "study_id", "comparison_group_id", "track", "protocol",
    "dataset", "dataset_release", "split_protocol", "train_size", "valid_size", "test_size", "evaluator",
    "runner_schema_version", "model_schema_version", "contract_implementation_id", "contract_implementation_version", "code_identity_hash",
    "canonical_variant", "model_family", "backbone_implementation", "hidden_dim", "num_layers", "dropout", "readout",
    "cache_schema_version", "preprocessing_version", "preprocessing_id", "structural_config_hash",
    "path_support_semantics", "path_hop_start", "path_hop_end", "cc_encoding", "cc_length_bins", "cc_channels",
    "max_epochs", "early_stopping_patience", "batch_size", "optimizer", "learning_rate", "weight_decay",
    "scheduler", "gradient_clipping", "loss", "class_weighting",
    "selection_metric", "checkpoint_selection_split", "test_evaluation_policy", "test_used_for_configuration_selection",
    "deterministic_flags", "cublas_workspace_config", "cuda_determinism_policy",
    "cuda_determinism_environment_validated", "precision", "amp_mode",
    "comparison_invariant_hash", "training_config_hash",
    "integration_only", "exclude_from_final_summary", "exclude_from_performance_claims",
    "decision_allowed", "decision_status",
]

SUMMARY_FIELDS = SUMMARY_GROUP_FIELDS + [
    "seed_count", "seed_values",
    "valid_n", "valid_mean", "valid_std", "valid_stderr", "valid_ci95_low", "valid_ci95_high",
    "valid_min", "valid_max", "valid_ci_method", "small_sample_warning",
    "test_n", "test_mean", "test_std", "test_stderr", "test_ci95_low", "test_ci95_high",
    "test_min", "test_max", "test_ci_method", "test_descriptive_only", "test_used_for_configuration_selection",
    "mean_best_epoch", "early_stop_count", "max_epoch_count", "mean_epochs_run",
    "mean_train_time_sec", "mean_eval_time_sec", "mean_inference_time_sec", "mean_total_wall_time_sec",
    "max_peak_gpu_mem_mb", "cache_state_summary", "cache_scope_summary",
]

PAIRED_EFFECT_FIELDS = [
    "row_type", "study_id", "comparison_group_id", "protocol", "treatment_axis", "metric",
    "treatment_variant", "control_variant", "seed",
    "treatment_value", "control_value", "delta",
    "comparison_invariant_hash",
    "code_identity_hash", "runner_schema_version", "model_schema_version",
    "comparison_validation_status", "comparison_validation_error",
    "missing_treatment_seeds", "missing_control_seeds",
    "valid_paired_n", "valid_mean_delta", "valid_delta_std", "valid_delta_stderr",
    "valid_delta_ci95_low", "valid_delta_ci95_high",
    "valid_positive_seed_count", "valid_negative_seed_count", "valid_zero_seed_count",
    "valid_ci_method", "small_sample_warning",
    "test_paired_n", "test_mean_delta_descriptive", "test_delta_std_descriptive",
    "test_delta_stderr_descriptive", "test_delta_ci95_low_descriptive", "test_delta_ci95_high_descriptive",
    "test_positive_seed_count_descriptive", "test_negative_seed_count_descriptive", "test_zero_seed_count_descriptive",
    "test_ci_method", "test_descriptive_only", "test_used_for_configuration_selection",
    "test_descriptive_paired_n", "decision_status",
]

COST_MANIFEST_FIELDS = [
    "record_type", "study_id", "mode", "protocol", "dataset", "comparison_group_id",
    "canonical_variant", "matrix_id", "training_config_hash", "code_identity_hash",
    "preprocessing_id", "structural_config_hash", "cache_schema_version", "status",
    "planned_run_count", "planned_seed_values", "planned_variants", "planned_max_epochs",
    "estimated_gpu_hours", "command", "created_at",
    "run_identity_hash", "variant", "seed", "epochs_run", "wall_time_sec", "train_time_sec",
    "eval_time_sec", "inference_time_sec", "peak_gpu_mem_mb", "cache_state", "result_row_sha256", "completed_at",
    "approved_physical_gpu_index", "physical_gpu_index", "logical_cuda_index",
    "cuda_visible_devices", "gpu_execution_amendment_sha256", "gpu_execution_amendment_status",
    "cublas_workspace_config", "cuda_determinism_policy", "cuda_determinism_environment_validated",
    "completed_run_count", "failed_run_count", "skipped_completed_count",
    "skip_command_invocation_count", "skipped_completed_run_count",
    "posthoc_verified_skippable_run_count", "additional_gpu_cost_from_skip",
    "legacy_skipped_completed_count", "historical_second_execution_skipped_completed_run_count",
    "historical_second_execution_count_status", "count_basis", "historical_event_reconstruction",
    "actual_total_wall_time_sec", "actual_gpu_hours", "result_path", "summary_path",
    "paired_effect_path", "learning_curve_path",
    "variants", "seeds", "epochs", "patience", "num_runs",
    "expected_cache_reuse", "expected_cache_size_mb", "expected_peak_gpu_mem_mb",
]


def truthy(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def is_missing(value: Any) -> bool:
    return value is None or str(value) == "" or str(value) == NOT_APPLICABLE


def as_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite metric value: {value!r}")
    return number


def _field(row: dict[str, Any], name: str) -> str:
    aliases = {
        "max_epochs": "epochs",
        "learning_rate": "lr",
        "readout": "pooling",
        "amp_mode": "amp",
    }
    if name in row and row.get(name, "") != "":
        return str(row.get(name, ""))
    alias = aliases.get(name)
    if alias and alias in row:
        return str(row.get(alias, ""))
    return ""


def t_critical_975(df: int) -> float:
    table = {
        1: 12.7062047364, 2: 4.3026527297, 3: 3.1824463053, 4: 2.7764451052,
        5: 2.5705818366, 6: 2.4469118511, 7: 2.3646242510, 8: 2.3060041350,
        9: 2.2621571627, 10: 2.2281388519, 11: 2.2009851601, 12: 2.1788128297,
        13: 2.1603686565, 14: 2.1447866879, 15: 2.1314495456, 16: 2.1199052992,
        17: 2.1098155778, 18: 2.1009220402, 19: 2.0930240544, 20: 2.0859634473,
        21: 2.0796138447, 22: 2.0738730679, 23: 2.0686576104, 24: 2.0638985616,
        25: 2.0595385528, 26: 2.0555294386, 27: 2.0518305165, 28: 2.0484071418,
        29: 2.0452296421, 30: 2.0422724563,
    }
    if df in table:
        return table[df]
    if df <= 60:
        return 2.000298
    if df <= 120:
        return 1.979930
    return 1.959964


def ci95_interval(values: Iterable[float]) -> dict[str, Any]:
    vals = [float(value) for value in values]
    n = len(vals)
    if n == 0:
        return {
            "n": 0, "mean": "", "std": "", "stderr": "",
            "ci95_low": "", "ci95_high": "", "ci_method": "student_t",
            "min": "", "max": "", "small_sample_warning": True,
        }
    mean = statistics.mean(vals)
    if n == 1:
        return {
            "n": 1, "mean": mean, "std": "", "stderr": "",
            "ci95_low": "", "ci95_high": "", "ci_method": "student_t",
            "min": vals[0], "max": vals[0], "small_sample_warning": True,
        }
    std = statistics.stdev(vals)
    stderr = std / math.sqrt(n)
    half_width = t_critical_975(n - 1) * stderr
    return {
        "n": n, "mean": mean, "std": std, "stderr": stderr,
        "ci95_low": mean - half_width, "ci95_high": mean + half_width,
        "ci_method": "student_t", "min": min(vals), "max": max(vals),
        "small_sample_warning": n < 5,
    }


def summary_eligible(row: dict[str, Any]) -> bool:
    run_status = str(row.get("run_status", ""))
    if run_status not in {"ok", "completed", "skipped_completed"}:
        return False
    if str(row.get("completion_status", "")) != "completed":
        return False
    if not truthy(row.get("test_completed", False)):
        return False
    if str(row.get("test_evaluations", "")) != "1":
        return False
    if is_missing(row.get("study_id")) or is_missing(row.get("comparison_group_id")):
        return False
    if row.get("track", "") != "unified_cem":
        return False
    if row.get("protocol", "") not in PERFORMANCE_PROTOCOLS:
        return False
    if truthy(row.get("smoke_only", False)) or truthy(row.get("integration_smoke", False)):
        return False
    if truthy(row.get("dry_run", False)) or truthy(row.get("cache_only", False)):
        return False
    required = [
        "dataset", "dataset_release", "split_protocol", "evaluator",
        "runner_schema_version", "model_schema_version", "code_identity_hash",
        "training_config_hash", "run_identity_hash", "canonical_variant",
        "contract_implementation_id", "contract_implementation_version",
    ]
    if any(is_missing(row.get(field)) for field in required):
        return False
    try:
        as_float(row.get("valid_value"))
        as_float(row.get("test_value"))
    except (TypeError, ValueError):
        return False
    return True


def _summary_key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(_field(row, field) for field in SUMMARY_GROUP_FIELDS)


def _check_training_hash_integrity(rows: list[dict[str, Any]]) -> None:
    by_hash: dict[str, dict[str, str]] = {}
    checked_fields = [field for field in SUMMARY_GROUP_FIELDS if field not in {"training_config_hash"}]
    for row in rows:
        training_hash = str(row.get("training_config_hash", ""))
        fixed = {field: _field(row, field) for field in checked_fields}
        previous = by_hash.setdefault(training_hash, fixed)
        mismatches = [field for field in checked_fields if previous.get(field) != fixed.get(field)]
        if mismatches:
            detail = ", ".join(f"{field}={previous.get(field)!r}!={fixed.get(field)!r}" for field in mismatches)
            raise ValueError(f"Rows share training_config_hash={training_hash} but fixed fields disagree: {detail}")


def merge_run_rows_by_identity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    no_identity: list[dict[str, Any]] = []
    for row in rows:
        identity = str(row.get("run_identity_hash", ""))
        if not identity:
            no_identity.append(row)
            continue
        previous = merged.get(identity)
        if previous is None:
            merged[identity] = row
            continue
        if previous == row:
            continue
        statuses = {str(previous.get("run_status", "")), str(row.get("run_status", ""))}
        comparable_fields = [
            "valid_value", "test_value", "best_epoch", "test_evaluations", "completion_status",
            "training_config_hash", "code_identity_hash", "seed", "canonical_variant",
        ]
        same_observation = all(str(previous.get(field, "")) == str(row.get(field, "")) for field in comparable_fields)
        if same_observation and "skipped_completed" in statuses:
            merged[identity] = previous if previous.get("run_status") != "skipped_completed" else row
            continue
        raise ValueError(f"Conflicting duplicate MolHIV run_identity_hash={identity}")
    return no_identity + list(merged.values())


def summarize_rows(rows: list[dict[str, Any]], summary_scope: str = "performance") -> list[dict[str, Any]]:
    del summary_scope
    usable = [row for row in merge_run_rows_by_identity(rows) if summary_eligible(row)]
    if not usable:
        return []
    _check_training_hash_integrity(usable)
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in usable:
        grouped.setdefault(_summary_key(row), []).append(row)
    out = []
    for key, values in grouped.items():
        seeds: dict[str, dict[str, Any]] = {}
        for row in values:
            seed = str(row.get("seed", ""))
            if seed in seeds:
                raise ValueError(f"Duplicate seed={seed} inside exact MolHIV summary group")
            seeds[seed] = row
        valid = ci95_interval(as_float(row["valid_value"]) for row in values)
        test = ci95_interval(as_float(row["test_value"]) for row in values)
        best_epochs = [as_float(row.get("best_epoch", 0)) for row in values if str(row.get("best_epoch", "")) != ""]
        epochs_run = [as_float(row.get("epochs_run", 0)) for row in values if str(row.get("epochs_run", "")) != ""]
        row = {field: key[idx] for idx, field in enumerate(SUMMARY_GROUP_FIELDS)}
        row.update({
            "seed_count": len(values),
            "seed_values": "|".join(sorted(seeds, key=lambda item: int(item) if item.isdigit() else item)),
            "valid_n": valid["n"], "valid_mean": valid["mean"], "valid_std": valid["std"],
            "valid_stderr": valid["stderr"], "valid_ci95_low": valid["ci95_low"],
            "valid_ci95_high": valid["ci95_high"], "valid_min": valid["min"], "valid_max": valid["max"],
            "valid_ci_method": valid["ci_method"], "small_sample_warning": valid["small_sample_warning"],
            "test_n": test["n"], "test_mean": test["mean"], "test_std": test["std"],
            "test_stderr": test["stderr"], "test_ci95_low": test["ci95_low"],
            "test_ci95_high": test["ci95_high"], "test_min": test["min"], "test_max": test["max"],
            "test_ci_method": test["ci_method"], "test_descriptive_only": True,
            "test_used_for_configuration_selection": False,
            "mean_best_epoch": statistics.mean(best_epochs) if best_epochs else "",
            "early_stop_count": sum(1 for value in values if truthy(value.get("early_stopped", False))),
            "max_epoch_count": sum(1 for value in values if str(value.get("stop_reason", "")) == "max_epoch_reached"),
            "mean_epochs_run": statistics.mean(epochs_run) if epochs_run else "",
            "mean_train_time_sec": _mean_optional(values, "train_time_sec"),
            "mean_eval_time_sec": _mean_optional(values, "eval_time_sec"),
            "mean_inference_time_sec": _mean_optional(values, "inference_time_sec"),
            "mean_total_wall_time_sec": _mean_optional(values, "total_wall_time_sec"),
            "max_peak_gpu_mem_mb": _max_optional(values, "peak_gpu_mem_mb"),
            "cache_state_summary": "|".join(sorted({str(value.get("cache_state", "")) for value in values if value.get("cache_state", "") != ""})),
            "cache_scope_summary": "|".join(sorted({str(value.get("cache_scope", "")) for value in values if value.get("cache_scope", "") != ""})),
        })
        out.append(row)
    return sorted(out, key=lambda item: tuple(str(item.get(field, "")) for field in SUMMARY_GROUP_FIELDS))


def _mean_optional(rows: list[dict[str, Any]], field: str) -> Any:
    values = []
    for row in rows:
        value = row.get(field, "")
        if str(value) != "":
            values.append(as_float(value))
    return statistics.mean(values) if values else ""


def _max_optional(rows: list[dict[str, Any]], field: str) -> Any:
    values = []
    for row in rows:
        value = row.get(field, "")
        if str(value) != "":
            values.append(as_float(value))
    return max(values) if values else ""


def _variant_name(row: dict[str, Any]) -> str:
    return str(row.get("variant") or row.get("requested_variant") or row.get("canonical_variant"))


VARIANT_COMPARISON_INVARIANT_FIELDS = frozenset({
    "study_id", "comparison_group_id", "protocol", "treatment_axis", "track",
    "dataset", "dataset_release", "split_protocol", "split_source",
    "train_size", "valid_size", "test_size", "evaluator", "metric",
    "backbone", "backbone_implementation",
    "hidden_dim", "num_layers", "dropout", "pooling", "readout",
    "max_epochs", "early_stopping_patience", "batch_size", "optimizer", "lr",
    "learning_rate", "weight_decay", "scheduler", "gradient_clipping", "loss",
    "class_weighting",
    "selection_metric", "checkpoint_selection_split", "test_evaluation_policy",
    "test_used_for_configuration_selection", "configuration_selection_source",
    "test_descriptive_only",
    "deterministic_flags", "cublas_workspace_config", "cuda_determinism_policy",
    "cuda_determinism_environment_validated", "precision", "amp_mode", "amp",
    "integration_only", "decision_allowed", "decision_status", "paper_reproduction",
    "decision_source",
    "exclude_from_final_summary", "exclude_from_performance_claims",
    "pilot_only", "smoke_only", "integration_smoke", "dry_run", "cache_only",
    "limit_graphs", "runner_schema_version", "model_schema_version",
    "checkpoint_schema_version", "completion_schema_version",
    "environment_abi_status", "environment_preflight_passed",
    "numpy_version", "rdkit_distribution", "rdkit_version", "ogb_version",
    "torch_version", "pyg_version",
    "approved_physical_gpu_index", "physical_gpu_index", "logical_cuda_index",
    "cuda_visible_devices", "gpu_execution_amendment_sha256",
    "gpu_execution_amendment_status",
    "code_identity_hash", "git_commit", "git_tree_hash", "worktree_dirty",
    "source_state_digest", "seed", "expected_run_count",
})

VARIANT_COMPARISON_TREATMENT_FIELDS = frozenset({
    "variant", "requested_variant", "canonical_variant",
    "implementation_id", "implementation_version", "molhiv_implementation_id",
    "molhiv_implementation_version", "contract_implementation_id",
    "contract_implementation_version", "model_family",
    "path_support_semantics", "path_hop_start", "path_hop_end",
    "cc_encoding", "cc_length_bins", "cc_channels", "structural_placement",
    "historical_reference", "reconstruction", "path_radius_K", "cycle_radius_R",
    "pathmask_backend", "path_enum_backend", "cycle_enum_backend",
    "cache_state", "cache_schema_version", "preprocessing_version",
    "preprocessing_id", "structural_config_hash", "cache_manifest_path",
    "cache_scope", "hop_levels_present", "cache_provenance_status",
    "cache_validation_status", "cache_created_git_commit",
    "cache_validated_by_git_commit", "created_git_commit", "created_git_tree",
    "validated_by_git_commit", "validated_by_git_tree", "provenance_warning",
    "training_config_hash", "config_hash", "model_identity_hash",
    "num_params", "total_trainable_params", "active_trainable_params",
    "inactive_trainable_params", "inactive_parameter_names",
    "parameter_activity_status", "target_num_params", "actual_num_params",
    "absolute_param_difference", "parameter_difference_pct",
    "parameter_match_status", "hop1_source", "pathmask_extra_hops_start",
    "double_count_1hop", "path_aggregation", "path_message_norm",
    "path_gate_init", "cc_gate_init", "channel_norm", "zero_support_update",
    "reproduction_fidelity", "not_exact_reproduction",
    "missing_legacy_fields_json", "scientific_label", "legacy_fidelity",
    "cc_feature_payload_consumed", "cc_edge_payload_consumed",
    "num_chordless_cycles", "num_cp_support_edges", "num_cc_support_edges",
    "num_raw_cycle_node_incidences", "num_unique_node_length_memberships",
    "num_directed_cycle_co_membership_pair_occurrences",
    "num_serialized_cc_support_edges", "cc_count_metadata_semantics_version",
    "legacy_num_cc_memberships", "num_path_support_edges_built",
    "num_path_support_edges_consumed", "source_graph_digest_validation",
    "cc_metadata_source", "cc_metadata_source_sha256",
})

VARIANT_COMPARISON_OBSERVATION_FIELDS = frozenset({
    "valid_value", "test_value", "best_epoch", "metric_status",
    "test_evaluations", "test_completed", "run_status", "error",
    "epochs", "epochs_run", "last_completed_epoch", "early_stopped",
    "stop_reason", "completion_status", "run_identity_hash", "checkpoint_dir",
    "best_checkpoint_sha256", "last_checkpoint_sha256", "result_row_sha256",
    "peak_gpu_mem_mb", "peak_cpu_mem_mb", "cache_hit", "cache_miss",
    "path_compile_time_sec", "cycle_enum_time_sec", "feature_build_time_sec",
    "preprocess_time_sec", "train_time_sec", "eval_time_sec",
    "inference_time_sec", "total_time_sec", "total_wall_time_sec",
    "cold_preprocess_time_sec", "warm_artifact_load_time_sec",
    "smoke_subset_seed", "smoke_subset_class_aware", "smoke_train_size",
    "smoke_valid_size", "smoke_test_size", "smoke_train_positive",
    "smoke_train_negative", "smoke_valid_positive", "smoke_valid_negative",
    "smoke_test_positive", "smoke_test_negative",
    "seed_count", "seed_values", "valid_n", "valid_mean", "valid_std",
    "valid_stderr", "valid_ci95_low", "valid_ci95_high", "valid_min",
    "valid_max", "valid_ci_method", "small_sample_warning", "test_n",
    "test_mean", "test_std", "test_stderr", "test_ci95_low",
    "test_ci95_high", "test_min", "test_max", "test_ci_method",
    "mean_best_epoch", "early_stop_count", "max_epoch_count",
    "mean_epochs_run", "mean_train_time_sec", "mean_eval_time_sec",
    "mean_inference_time_sec", "mean_total_wall_time_sec",
    "max_peak_gpu_mem_mb", "cache_state_summary", "cache_scope_summary",
})

VARIANT_COMPARISON_IGNORED_WITH_REASON_FIELDS = {
    "comparison_invariant_config": "serialized copy of the derived comparison invariant payload",
    "comparison_invariant_hash": "validated separately before field-by-field comparison",
}

VARIANT_COMPARISON_HASH_FIELDS = [
    "study_id", "comparison_group_id", "protocol", "treatment_axis",
    "dataset", "dataset_release", "split_protocol", "split_source",
    "train_size", "valid_size", "test_size", "evaluator", "metric",
    "backbone", "backbone_implementation",
    "hidden_dim", "num_layers", "dropout", "pooling", "readout",
    "max_epochs", "early_stopping_patience", "batch_size", "optimizer",
    "learning_rate", "weight_decay", "scheduler", "gradient_clipping",
    "loss", "class_weighting",
    "selection_metric", "checkpoint_selection_split", "test_evaluation_policy",
    "test_used_for_configuration_selection", "test_descriptive_only",
    "deterministic_flags", "cublas_workspace_config", "cuda_determinism_policy",
    "cuda_determinism_environment_validated", "precision", "amp_mode",
    "integration_only", "decision_allowed", "decision_status",
    "decision_source",
    "paper_reproduction", "exclude_from_final_summary",
    "exclude_from_performance_claims",
]


def comparison_field_classification(field: str, comparison_spec: MolHIVComparisonSpec) -> str:
    if comparison_spec.treatment_axis != "variant":
        return "invariant" if field in invariant_fields_for_axis(comparison_spec.treatment_axis) else "observation"
    if field in VARIANT_COMPARISON_INVARIANT_FIELDS:
        return "invariant"
    if field in VARIANT_COMPARISON_TREATMENT_FIELDS:
        return "treatment"
    if field in VARIANT_COMPARISON_OBSERVATION_FIELDS:
        return "observation"
    if field in VARIANT_COMPARISON_IGNORED_WITH_REASON_FIELDS:
        return "ignored_with_reason"
    return "unclassified"


def comparison_invariant_config(
    row: dict[str, Any],
    comparison_spec: MolHIVComparisonSpec | None = None,
) -> dict[str, Any]:
    spec = comparison_spec or MolHIVComparisonSpec("variant")
    if spec.treatment_axis != "variant":
        return {field: _field(row, field) for field in invariant_fields_for_axis(spec.treatment_axis)}
    return {
        "comparison_contract_id": spec.contract_id,
        "invariants": {field: _field(row, field) for field in VARIANT_COMPARISON_HASH_FIELDS},
    }


def comparison_invariant_hash(
    row: dict[str, Any],
    comparison_spec: MolHIVComparisonSpec | None = None,
) -> str:
    return canonical_json_hash(comparison_invariant_config(row, comparison_spec))


def attach_comparison_invariant(
    row: dict[str, Any],
    comparison_spec: MolHIVComparisonSpec | None = None,
) -> dict[str, Any]:
    config = comparison_invariant_config(row, comparison_spec)
    row["comparison_invariant_config"] = json.dumps(config, sort_keys=True, separators=(",", ":"))
    row["comparison_invariant_hash"] = canonical_json_hash(config)
    return row


def _index_side(rows: list[dict[str, Any]], variant: str, metric_field: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        if _variant_name(row) != variant or str(row.get(metric_field, "")) == "":
            continue
        seed = str(row.get("seed", ""))
        if seed in out:
            raise ValueError(f"Duplicate seed={seed} for variant={variant}")
        out[seed] = row
    return out


def invariant_fields_for_axis(axis: str) -> list[str]:
    if axis == "variant":
        return sorted(VARIANT_COMPARISON_INVARIANT_FIELDS)
    fields = [
        "study_id", "comparison_group_id", "protocol", "dataset", "dataset_release",
        "split_protocol", "train_size", "valid_size", "test_size", "evaluator",
        "hidden_dim", "num_layers", "dropout", "readout",
        "max_epochs", "early_stopping_patience", "batch_size", "optimizer", "learning_rate",
        "weight_decay", "scheduler", "loss", "class_weighting",
        "selection_metric", "checkpoint_selection_split", "test_evaluation_policy",
        "runner_schema_version", "model_schema_version", "code_identity_hash", "seed",
    ]
    if axis != "backbone":
        fields.extend(["model_family", "backbone_implementation"])
    return fields


def validate_pair(treatment: dict[str, Any], control: dict[str, Any], comparison_spec: MolHIVComparisonSpec) -> list[str]:
    mismatches = []
    if comparison_spec.treatment_axis == "variant":
        for role, row in (("treatment", treatment), ("control", control)):
            if _field(row, "backbone") and _field(row, "backbone") != "GINE":
                mismatches.append(f"backbone: {role}={_field(row, 'backbone')!r} required='GINE'")
        treatment_hash = _field(treatment, "comparison_invariant_hash") or comparison_invariant_hash(treatment, comparison_spec)
        control_hash = _field(control, "comparison_invariant_hash") or comparison_invariant_hash(control, comparison_spec)
        if treatment_hash != control_hash:
            mismatches.append(f"comparison_invariant_hash: treatment={treatment_hash!r} control={control_hash!r}")
        for field in sorted(set(treatment) | set(control)):
            left = _field(treatment, field)
            right = _field(control, field)
            if left == right:
                continue
            classification = comparison_field_classification(field, comparison_spec)
            if classification == "invariant":
                mismatches.append(f"{field}: treatment={left!r} control={right!r}")
            elif classification == "unclassified":
                mismatches.append(f"{field}: unclassified mismatch treatment={left!r} control={right!r}")
        return mismatches
    for field in invariant_fields_for_axis(comparison_spec.treatment_axis):
        if _field(treatment, field) != _field(control, field):
            mismatches.append(f"{field}: treatment={_field(treatment, field)!r} control={_field(control, field)!r}")
    return mismatches


def paired_delta_ci(
    rows: list[dict[str, Any]],
    *,
    treatment_variant: str,
    control_variant: str,
    metric_field: str,
    study_id: str,
    comparison_group_id: str,
    comparison_spec: MolHIVComparisonSpec,
) -> dict[str, Any]:
    if metric_field not in ALLOWED_METRIC_FIELDS:
        raise ValueError(f"metric_field must be one of {sorted(ALLOWED_METRIC_FIELDS)}")
    eligible = [
        row for row in merge_run_rows_by_identity(rows)
        if summary_eligible(row)
        and str(row.get("study_id", "")) == str(study_id)
        and str(row.get("comparison_group_id", "")) == str(comparison_group_id)
    ]
    treatment = _index_side(eligible, treatment_variant, metric_field)
    control = _index_side(eligible, control_variant, metric_field)
    treatment_seeds = set(treatment)
    control_seeds = set(control)
    matched = sorted(treatment_seeds & control_seeds, key=lambda item: int(item) if item.isdigit() else item)
    deltas = []
    pair_errors = []
    for seed in matched:
        mismatches = validate_pair(treatment[seed], control[seed], comparison_spec)
        if mismatches:
            pair_errors.extend(f"seed={seed} {mismatch}" for mismatch in mismatches)
            continue
        deltas.append({
            "seed": seed,
            "treatment_value": as_float(treatment[seed][metric_field]),
            "control_value": as_float(control[seed][metric_field]),
            "delta": as_float(treatment[seed][metric_field]) - as_float(control[seed][metric_field]),
            "treatment_row": treatment[seed],
            "control_row": control[seed],
        })
    if pair_errors:
        raise ValueError("MolHIV comparison invariant mismatch: " + "; ".join(pair_errors))
    values = [row["delta"] for row in deltas]
    ci = ci95_interval(values)
    prefix = "valid" if metric_field == "valid_value" else "test"
    descriptive = metric_field == "test_value"
    out = {
        "study_id": study_id,
        "comparison_group_id": comparison_group_id,
        "treatment_axis": comparison_spec.treatment_axis,
        "metric": metric_field,
        "treatment_variant": treatment_variant,
        "control_variant": control_variant,
        "comparison_invariant_hash": (
            _field(deltas[0]["treatment_row"], "comparison_invariant_hash")
            or comparison_invariant_hash(deltas[0]["treatment_row"], comparison_spec)
        ) if deltas else "",
        "matched_seeds": "|".join(row["seed"] for row in deltas),
        "missing_treatment_seeds": "|".join(sorted(control_seeds - treatment_seeds, key=lambda item: int(item) if item.isdigit() else item)),
        "missing_control_seeds": "|".join(sorted(treatment_seeds - control_seeds, key=lambda item: int(item) if item.isdigit() else item)),
        f"{prefix}_paired_n": ci["n"],
        f"{prefix}_ci_method": ci["ci_method"],
        "small_sample_warning": ci["small_sample_warning"],
        "per_seed": deltas,
        "comparison_validation_status": "ok",
    }
    if descriptive:
        out.update({
            "test_mean_delta_descriptive": ci["mean"],
            "test_delta_std_descriptive": ci["std"],
            "test_delta_stderr_descriptive": ci["stderr"],
            "test_delta_ci95_low_descriptive": ci["ci95_low"],
            "test_delta_ci95_high_descriptive": ci["ci95_high"],
            "test_positive_seed_count_descriptive": sum(1 for value in values if value > 0),
            "test_negative_seed_count_descriptive": sum(1 for value in values if value < 0),
            "test_zero_seed_count_descriptive": sum(1 for value in values if value == 0),
            "test_descriptive_only": True,
            "test_used_for_configuration_selection": False,
            "test_descriptive_paired_n": ci["n"],
            "decision_status": NOT_APPLICABLE,
        })
    else:
        out.update({
            "valid_mean_delta": ci["mean"],
            "valid_delta_std": ci["std"],
            "valid_delta_stderr": ci["stderr"],
            "valid_delta_ci95_low": ci["ci95_low"],
            "valid_delta_ci95_high": ci["ci95_high"],
            "valid_positive_seed_count": sum(1 for value in values if value > 0),
            "valid_negative_seed_count": sum(1 for value in values if value < 0),
            "valid_zero_seed_count": sum(1 for value in values if value == 0),
            "decision_status": NOT_APPLICABLE,
        })
    return out


def paired_effect_rows(rows: list[dict[str, Any]], comparison_spec: MolHIVComparisonSpec) -> list[dict[str, Any]]:
    eligible = [row for row in merge_run_rows_by_identity(rows) if summary_eligible(row)]
    if not eligible:
        return []
    out: list[dict[str, Any]] = []
    groups = sorted({(str(row["study_id"]), str(row["comparison_group_id"])) for row in eligible})
    for study_id, comparison_group_id in groups:
        variants = sorted({_variant_name(row) for row in eligible if row["study_id"] == study_id and row["comparison_group_id"] == comparison_group_id})
        if "base" not in variants:
            continue
        for treatment_variant in variants:
            if treatment_variant == "base":
                continue
            for metric in ("valid_value", "test_value"):
                effect = paired_delta_ci(
                    eligible,
                    treatment_variant=treatment_variant,
                    control_variant="base",
                    metric_field=metric,
                    study_id=study_id,
                    comparison_group_id=comparison_group_id,
                    comparison_spec=comparison_spec,
                )
                out.extend(_effect_to_rows(effect, include_seed_rows=False))
    return out


def paired_effect_seed_diagnostic_rows(rows: list[dict[str, Any]], comparison_spec: MolHIVComparisonSpec) -> list[dict[str, Any]]:
    eligible = [row for row in merge_run_rows_by_identity(rows) if summary_eligible(row)]
    if not eligible:
        return []
    out: list[dict[str, Any]] = []
    groups = sorted({(str(row["study_id"]), str(row["comparison_group_id"])) for row in eligible})
    for study_id, comparison_group_id in groups:
        variants = sorted({_variant_name(row) for row in eligible if row["study_id"] == study_id and row["comparison_group_id"] == comparison_group_id})
        if "base" not in variants:
            continue
        for treatment_variant in variants:
            if treatment_variant == "base":
                continue
            effect = paired_delta_ci(
                eligible,
                treatment_variant=treatment_variant,
                control_variant="base",
                metric_field="valid_value",
                study_id=study_id,
                comparison_group_id=comparison_group_id,
                comparison_spec=comparison_spec,
            )
            test_effect = paired_delta_ci(
                eligible,
                treatment_variant=treatment_variant,
                control_variant="base",
                metric_field="test_value",
                study_id=study_id,
                comparison_group_id=comparison_group_id,
                comparison_spec=comparison_spec,
            )
            test_by_seed = {str(item["seed"]): item for item in test_effect.get("per_seed", [])}
            for seed_row in effect.get("per_seed", []):
                row = _seed_diagnostic_row(effect, seed_row)
                test_seed = test_by_seed.get(str(seed_row["seed"]), {})
                row.update({
                    "test_paired_n": test_effect.get("test_paired_n", ""),
                    "test_descriptive_paired_n": test_effect.get("test_descriptive_paired_n", ""),
                    "test_descriptive_only": test_effect.get("test_descriptive_only", True),
                    "test_used_for_configuration_selection": test_effect.get("test_used_for_configuration_selection", False),
                    "test_value": test_seed.get("treatment_value", ""),
                    "test_control_value": test_seed.get("control_value", ""),
                    "test_delta": test_seed.get("delta", ""),
                    "decision_status": NOT_APPLICABLE,
                })
                out.append(row)
    return out


def _effect_to_rows(effect: dict[str, Any], *, include_seed_rows: bool = True) -> list[dict[str, Any]]:
    out = []
    per_seed = effect.pop("per_seed")
    if include_seed_rows:
        for seed_row in per_seed:
            out.append(_seed_diagnostic_row(effect, seed_row))
    aggregate = {field: "" for field in PAIRED_EFFECT_FIELDS}
    aggregate.update({key: value for key, value in effect.items() if key in PAIRED_EFFECT_FIELDS})
    aggregate.update({"row_type": "aggregate", "comparison_validation_status": effect["comparison_validation_status"]})
    out.append(aggregate)
    return out


def _seed_diagnostic_row(effect: dict[str, Any], seed_row: dict[str, Any]) -> dict[str, Any]:
    treatment = seed_row["treatment_row"]
    row = {field: "" for field in PAIRED_EFFECT_FIELDS}
    row.update({
        "row_type": "seed_diagnostic",
        "study_id": effect["study_id"],
        "comparison_group_id": effect["comparison_group_id"],
        "protocol": treatment.get("protocol", ""),
        "treatment_axis": effect["treatment_axis"],
        "metric": effect["metric"],
        "treatment_variant": effect["treatment_variant"],
        "control_variant": effect["control_variant"],
        "seed": seed_row["seed"],
        "treatment_value": seed_row["treatment_value"],
        "control_value": seed_row["control_value"],
        "delta": seed_row["delta"],
        "comparison_invariant_hash": effect.get("comparison_invariant_hash", ""),
        "code_identity_hash": treatment.get("code_identity_hash", ""),
        "runner_schema_version": treatment.get("runner_schema_version", ""),
        "model_schema_version": treatment.get("model_schema_version", ""),
        "comparison_validation_status": effect["comparison_validation_status"],
        "valid_paired_n": effect.get("valid_paired_n", ""),
        "small_sample_warning": effect.get("small_sample_warning", True),
        "decision_status": effect.get("decision_status", NOT_APPLICABLE),
    })
    return row


def classify_validation_effect(effect: dict[str, Any]) -> str:
    if effect.get("metric") != "valid_value":
        raise ValueError("Decision helper accepts validation effects only")
    if effect.get("valid_paired_n", 0) == 0 or effect.get("missing_treatment_seeds") or effect.get("missing_control_seeds"):
        return "inconclusive"
    if truthy(effect.get("small_sample_warning", False)):
        return "inconclusive"
    mean_delta = as_float(effect.get("valid_mean_delta"))
    if mean_delta > 0:
        return "go_candidate"
    if mean_delta < 0:
        return "no_go_candidate"
    return "inconclusive"


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def cost_record_key(row: dict[str, Any]) -> MolHIVCostRecordKey:
    return MolHIVCostRecordKey(
        record_type=str(row.get("record_type", "")),
        study_id=str(row.get("study_id", "")),
        mode=str(row.get("mode", "")),
        protocol=str(row.get("protocol", "")),
        dataset=str(row.get("dataset", "")),
        comparison_group_id=str(row.get("comparison_group_id", "")),
        canonical_variant=str(row.get("canonical_variant", "")),
        matrix_id=str(row.get("matrix_id", "")),
        training_config_hash=str(row.get("training_config_hash", "")),
        code_identity_hash=str(row.get("code_identity_hash", "")),
        preprocessing_id=str(row.get("preprocessing_id", "")),
        structural_config_hash=str(row.get("structural_config_hash", "")),
        status=str(row.get("status", "")),
    )


def _cost_key_without_status(key: MolHIVCostRecordKey) -> tuple[str, ...]:
    return (
        key.record_type, key.study_id, key.mode, key.protocol, key.dataset,
        key.comparison_group_id, key.canonical_variant, key.matrix_id,
        key.training_config_hash, key.code_identity_hash, key.preprocessing_id,
        key.structural_config_hash,
    )


def upsert_cost_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    existing = read_csv(path)
    merged = {cost_record_key(row): row for row in existing}
    for record in records:
        key = cost_record_key(record)
        same_logical = [
            (existing_key, existing_row)
            for existing_key, existing_row in merged.items()
            if _cost_key_without_status(existing_key) == _cost_key_without_status(key)
        ]
        if record.get("status") == "planned" and any(row.get("status") == "completed" for _, row in same_logical):
            continue
        if record.get("status") == "completed" and any(row.get("status") == "failed" for _, row in same_logical) and not record.get("result_row_sha256"):
            raise ValueError("Failed cost record cannot become completed without a result row checksum")
        previous = merged.get(key)
        merged[key] = record
    rows = sorted(merged.values(), key=lambda row: tuple(str(row.get(field, "")) for field in COST_MANIFEST_FIELDS[:14]))
    atomic_write_csv(path, COST_MANIFEST_FIELDS, rows)


def planned_study_records(path_radius: int = 3, cycle_radius: int = 6, *, created_at: str | None = None) -> list[dict[str, Any]]:
    stamp = created_at or datetime.now().isoformat(timespec="seconds")
    modes = [
        ("molhiv_convergence_core_v1", "convergence-core-seeds012", "convergence_pilot", "molhiv_convergence_core", ["base", "parameter_matched_base", "full_cem_bfs_cc"], [0, 1, 2], 30, 10),
        ("molhiv_convergence_core_v2", "convergence-core-v2-seeds012", "convergence_pilot_v2", "molhiv_convergence_core_v2", ["base", "parameter_matched_base", "full_cem_bfs_cc"], [0, 1, 2], 50, 10),
        ("molhiv_convergence_components_v1", "convergence-components-seeds012", "convergence_pilot", "molhiv_convergence_components", ["base", "ccfeat_binary_count", "pathmask_bfs", "full_cem_bfs_cc"], [0, 1, 2], 30, 10),
        ("not_applicable", "molhiv-parity-integration-seed0", "not_applicable", "not_applicable", [], [], 0, 0),
        ("not_applicable", "molhiv-parity-pilot-seeds012", "not_applicable", "not_applicable", [], [], 0, 0),
        ("not_applicable", "precompute-pilot-caches", "not_applicable", "not_applicable", ["ccfeat_binary_count", "pathmask_bfs", "full_cem_bfs_cc"], [], 0, 0),
        ("molhiv_seed0_integration_v3", "integration-seed0-v3", "integration_v3", "molhiv_seed0_integration_v3", ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"], [0], 1, 10),
        ("molhiv_seed0_integration_v3_recovery2", "integration-seed0-v3-recovery2", "integration_v3_recovery2", "molhiv_seed0_integration_v3_recovery2", ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"], [0], 1, 10),
        ("molhiv_pilot_v3_seeds012", "pilot-seeds012-v3", "pilot_v3", "molhiv_pilot_v3_seeds012", ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"], [0, 1, 2], 50, 10),
    ]
    records = []
    for study_id, mode, protocol, comparison_group, variants, seeds, epochs, patience in modes:
        row = {field: "" for field in COST_MANIFEST_FIELDS}
        row.update({
            "record_type": "study_plan",
            "study_id": study_id,
            "mode": mode,
            "protocol": protocol,
            "dataset": "ogbg-molhiv",
            "comparison_group_id": comparison_group,
            "matrix_id": mode,
            "cache_schema_version": "",
            "status": "planned",
            "planned_run_count": len(variants) * len(seeds) if seeds else len(variants),
            "planned_seed_values": "|".join(str(seed) for seed in seeds),
            "planned_variants": "|".join(variants),
            "planned_max_epochs": epochs,
            "estimated_gpu_hours": "from_prior_warm_train_eval_inference_times" if epochs else "no_training",
            "command": f"bash scripts/run_phase_d_molhiv_gpu.sh {mode}",
            "created_at": stamp,
            "variants": "|".join(variants),
            "seeds": "|".join(str(seed) for seed in seeds),
            "epochs": epochs,
            "patience": patience,
            "num_runs": len(variants) * len(seeds) if seeds else len(variants),
            "expected_cache_reuse": f"K={path_radius} R={cycle_radius}",
        })
        records.append(row)
    return records


def actual_cost_records(
    rows: list[dict[str, Any]],
    *,
    mode: str,
    result_path: Path,
    summary_path: Path,
    paired_effect_path: Path | None = None,
    learning_curve_path: Path | None = None,
) -> list[dict[str, Any]]:
    records = []
    completed = failed = skipped = 0
    total_wall = 0.0
    for row in rows:
        status = str(row.get("run_status", ""))
        if status == "skipped_completed":
            skipped += 1
            continue
        if status in {"ok", "completed"}:
            completed += 1
            total_wall += as_float(row.get("total_wall_time_sec", 0) or 0)
            record = {field: "" for field in COST_MANIFEST_FIELDS}
            record.update({
                "record_type": "run_actual",
                "study_id": row.get("study_id", NOT_APPLICABLE),
                "mode": mode,
                "protocol": row.get("protocol", ""),
                "dataset": row.get("dataset", ""),
                "comparison_group_id": row.get("comparison_group_id", ""),
                "canonical_variant": row.get("canonical_variant", ""),
                "training_config_hash": row.get("training_config_hash", ""),
                "code_identity_hash": row.get("code_identity_hash", ""),
                "preprocessing_id": row.get("preprocessing_id", ""),
                "structural_config_hash": row.get("structural_config_hash", ""),
                "cache_schema_version": row.get("cache_schema_version", ""),
                "status": "completed",
                "run_identity_hash": row.get("run_identity_hash", ""),
                "variant": row.get("requested_variant", row.get("variant", "")),
                "seed": row.get("seed", ""),
                "epochs_run": row.get("epochs_run", ""),
                "wall_time_sec": row.get("total_wall_time_sec", ""),
                "train_time_sec": row.get("train_time_sec", ""),
                "eval_time_sec": row.get("eval_time_sec", ""),
                "inference_time_sec": row.get("inference_time_sec", ""),
                "peak_gpu_mem_mb": row.get("peak_gpu_mem_mb", ""),
                "cache_state": row.get("cache_state", ""),
                "result_row_sha256": row.get("result_row_sha256", row.get("final_run_row_sha256", "")),
                "approved_physical_gpu_index": row.get("approved_physical_gpu_index", ""),
                "physical_gpu_index": row.get("physical_gpu_index", ""),
                "logical_cuda_index": row.get("logical_cuda_index", ""),
                "cuda_visible_devices": row.get("cuda_visible_devices", ""),
                "gpu_execution_amendment_sha256": row.get("gpu_execution_amendment_sha256", ""),
                "gpu_execution_amendment_status": row.get("gpu_execution_amendment_status", ""),
                "cublas_workspace_config": row.get("cublas_workspace_config", ""),
                "cuda_determinism_policy": row.get("cuda_determinism_policy", ""),
                "cuda_determinism_environment_validated": row.get("cuda_determinism_environment_validated", ""),
                "completed_at": datetime.now().isoformat(timespec="seconds"),
            })
            records.append(record)
        elif status:
            failed += 1
    if rows:
        first = rows[0]
        study = {field: "" for field in COST_MANIFEST_FIELDS}
        study.update({
            "record_type": "study_actual",
            "study_id": first.get("study_id", NOT_APPLICABLE),
            "mode": mode,
            "protocol": first.get("protocol", ""),
            "dataset": first.get("dataset", ""),
            "comparison_group_id": first.get("comparison_group_id", ""),
            "matrix_id": mode,
            "code_identity_hash": first.get("code_identity_hash", ""),
            "status": "completed" if failed == 0 else "failed",
            "completed_run_count": completed,
            "failed_run_count": failed,
            "skipped_completed_count": skipped,
            "skip_command_invocation_count": 1 if skipped else 0,
            "skipped_completed_run_count": skipped,
            "additional_gpu_cost_from_skip": 0.0,
            "actual_total_wall_time_sec": total_wall,
            "actual_gpu_hours": total_wall / 3600.0,
            "result_path": str(result_path),
            "summary_path": str(summary_path),
            "paired_effect_path": str(paired_effect_path or ""),
            "learning_curve_path": str(learning_curve_path or ""),
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        })
        records.append(study)
    return records
