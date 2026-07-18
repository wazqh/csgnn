from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.molhiv_run_identity import canonical_json_hash  # noqa: E402
from csgnn.structural_compiler_v4 import sha256_payload  # noqa: E402
from csgnn.zinc_followup_controls_v1 import (  # noqa: E402
    ALL_BONDS_STATEMENT,
    FOLLOWUP_ALL_CYCLE_CACHE_ROOT,
    FOLLOWUP_CHECKPOINT_ROOT,
    FOLLOWUP_CONTROL_RUN_MATRIX,
    FOLLOWUP_LOG_ROOT,
    FOLLOWUP_PROTOCOL_PATH,
    FOLLOWUP_PROTOCOL_RELATIVE_PATH,
    FOLLOWUP_RESULT_ROOT,
    canonical_followup_control_identity_v1,
    load_followup_protocol_v1,
    validate_all_cycle_cache_v1,
)
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    EXPANSION_CHECKPOINT_ROOT,
    EXPANSION_PROTOCOL_RELATIVE_PATH,
    EXPANSION_RESULT_ROOT,
    RECOVERY_PROTOCOL_RELATIVE_PATH,
    atomic_json_write_v3,
    canonical_zinc_scientific_recovery_expansion_identity_v1,
    canonical_zinc_scientific_recovery_identity_v1,
    file_sha256_v3,
    git_value_v3,
    validate_expansion_test_completion_v1,
    validate_run_completion_v3,
    validate_test_receipt_v3,
    validate_validation_completion_v1,
)


P_VARIANT = "hop_gine_geodesic"
FULL_VARIANT = "full_csgnn_geodesic_cc"
BASE_VARIANT = "base_gine"
C_VARIANT = "cc_witness_gine"
SHUFFLED_VARIANT = "full_shuffled_incidence"
ALL_CYCLE_VARIANT = "full_all_bounded_cycles"
ZINC_RECOVERY_RESULT_ROOT = REPO_ROOT / EXPANSION_RESULT_ROOT
ZINC_RECOVERY_CHECKPOINT_ROOT = REPO_ROOT / EXPANSION_CHECKPOINT_ROOT
ZINC_FOLLOWUP_RESULT_ROOT = REPO_ROOT / FOLLOWUP_RESULT_ROOT
ZINC_FOLLOWUP_CHECKPOINT_ROOT = REPO_ROOT / FOLLOWUP_CHECKPOINT_ROOT
MOLHIV_RESULT_ROOT = REPO_ROOT / "results/molhiv/current_p_full_v1"
REPORT_ROOT = REPO_ROOT / "results/scientific_followup_v1"


def _aggregation_source_identity() -> dict[str, Any]:
    return {
        "source_commit": git_value_v3("rev-parse", "HEAD"),
        "source_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
    }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _mean(values: Sequence[float]) -> float:
    return float(np.asarray(values, dtype=np.float64).mean())


def descriptive_statistics(values: Sequence[float]) -> dict[str, Any]:
    vector = tuple(float(value) for value in values)
    if not vector or any(not math.isfinite(value) for value in vector):
        raise ValueError("finite nonempty observations required")
    return {
        "count": len(vector),
        "mean": statistics.mean(vector),
        "sample_std": statistics.stdev(vector) if len(vector) > 1 else None,
        "median": statistics.median(vector),
        "minimum": min(vector),
        "maximum": max(vector),
    }


def paired_statistics(
    deltas: Sequence[float],
    *,
    bootstrap_seed: int,
    bootstrap_resamples: int = 100000,
    confidence_level: float = 0.95,
    alpha: float = 0.05,
    significance_allowed: bool = True,
) -> dict[str, Any]:
    values = np.asarray(tuple(float(value) for value in deltas), dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("at least two finite paired deltas are required")
    mean_delta = float(values.mean())
    sample_std = float(values.std(ddof=1))
    rng = np.random.default_rng(int(bootstrap_seed))
    bootstrap_indices = rng.integers(0, len(values), size=(int(bootstrap_resamples), len(values)))
    bootstrap_means = values[bootstrap_indices].mean(axis=1)
    tail = (1.0 - float(confidence_level)) / 2.0
    lower, upper = np.quantile(bootstrap_means, [tail, 1.0 - tail])
    observed = abs(mean_delta)
    tolerance = np.finfo(np.float64).eps * max(1.0, observed) * 8.0
    permutation_count = 2 ** len(values)
    extreme = sum(
        abs(float(np.mean(values * np.asarray(signs, dtype=np.float64)))) >= observed - tolerance
        for signs in itertools.product((-1.0, 1.0), repeat=len(values))
    )
    p_value = float(extreme / permutation_count)
    return {
        "count": len(values),
        "mean_delta": mean_delta,
        "sample_std_delta": sample_std,
        "median_delta": float(np.median(values)),
        "standard_error_delta": sample_std / math.sqrt(len(values)),
        "negative_delta_count": int(np.sum(values < 0.0)),
        "positive_delta_count": int(np.sum(values > 0.0)),
        "tie_count": int(np.sum(values == 0.0)),
        "paired_cohen_dz": mean_delta / sample_std if sample_std > 0.0 else None,
        "paired_confidence_interval": {
            "method": "paired_bootstrap_percentile",
            "confidence_level": confidence_level,
            "resamples": bootstrap_resamples,
            "random_seed": bootstrap_seed,
            "lower": float(lower),
            "upper": float(upper),
        },
        "paired_test": {
            "method": "exact_two_sided_sign_flip_permutation",
            "permutations": permutation_count,
            "extreme_count": int(extreme),
            "p_value": p_value,
            "alpha": alpha,
            "significance_claim_allowed": bool(significance_allowed),
            "reject_null": bool(significance_allowed and p_value < alpha),
        },
    }


def _observed_identity(run_dir: Path) -> dict[str, Any]:
    manifest = _read_json(run_dir / "identity_manifest.json")
    identity = manifest.get("run_identity")
    if not isinstance(identity, dict) or manifest.get("run_identity_sha256") != identity.get("run_identity_sha256"):
        raise ValueError(f"invalid identity manifest: {run_dir}")
    return identity


def _existing_zinc_identity(variant: str, seed: int) -> dict[str, Any]:
    run_dir = ZINC_RECOVERY_RESULT_ROOT / variant / f"seed_{seed}"
    observed = _observed_identity(run_dir)
    builder = (
        canonical_zinc_scientific_recovery_identity_v1
        if seed <= 2
        else canonical_zinc_scientific_recovery_expansion_identity_v1
    )
    protocol_path = REPO_ROOT / (
        RECOVERY_PROTOCOL_RELATIVE_PATH if seed <= 2 else EXPANSION_PROTOCOL_RELATIVE_PATH
    )
    expected = builder(
        protocol_path,
        variant,
        seed,
        implementation_commit=observed.get("implementation_commit"),
        implementation_tree=observed.get("implementation_tree"),
    )
    if observed != expected:
        raise ValueError(f"existing ZINC identity mismatch: {variant} seed {seed}")
    return expected


def aggregate_zinc_test_once_v1(
    protocol_path: Path = FOLLOWUP_PROTOCOL_PATH,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    protocol = load_followup_protocol_v1(protocol_path)
    protocol_sha = file_sha256_v3(protocol_path)
    lineage = protocol["source_lineage"]
    frozen_path = REPO_ROOT / lineage["frozen_validation_summary_path"]
    if file_sha256_v3(frozen_path) != lineage["frozen_validation_summary_sha256"]:
        raise RuntimeError("frozen validation summary changed before test aggregation")
    frozen = _read_json(frozen_path)
    if frozen.get("test_files_read") is not False or frozen.get("test_metrics_used") is not False:
        raise RuntimeError("frozen validation summary is not test-isolated")
    observations: dict[tuple[str, int], dict[str, Any]] = {}
    completion_identities: list[dict[str, Any]] = []
    for seed in range(10):
        for variant in (P_VARIANT, FULL_VARIANT):
            identity = _existing_zinc_identity(variant, seed)
            run_dir = ZINC_RECOVERY_RESULT_ROOT / variant / f"seed_{seed}"
            checkpoint_dir = ZINC_RECOVERY_CHECKPOINT_ROOT / variant / f"seed_{seed}"
            if seed <= 2:
                report = validate_run_completion_v3(run_dir, identity, checkpoint_dir=checkpoint_dir)
                if not report["valid"]:
                    raise RuntimeError(f"invalid original test completion {variant} seed {seed}: {report['failure_types']}")
                receipt = validate_test_receipt_v3(run_dir, identity)
                completion_identity = report["completion"].get("completion_identity_sha256")
                completion_file = "run_completion.json"
            else:
                report = validate_expansion_test_completion_v1(
                    run_dir,
                    identity,
                    checkpoint_dir=checkpoint_dir,
                    expected_test_protocol_sha256=protocol_sha,
                    expected_frozen_validation_sha256=lineage["frozen_validation_summary_sha256"],
                    expected_test_execution_commit=git_value_v3("rev-parse", "HEAD"),
                    expected_test_execution_tree=git_value_v3("rev-parse", "HEAD^{tree}"),
                )
                if not report["valid"]:
                    raise RuntimeError(f"invalid expansion test completion {variant} seed {seed}: {report['failure_types']}")
                receipt = report["receipt"]
                completion_identity = report["completion"]["test_completion_identity_sha256"]
                completion_file = "test_completion.json"
            result = receipt["result"]
            if any(
                result.get(key) is not False
                for key in (
                    "used_for_checkpoint_selection",
                    "used_for_early_stopping",
                    "used_for_pilot_decision",
                )
            ):
                raise RuntimeError("test metric entered model selection")
            value = float(result["test_mae"])
            if not math.isfinite(value):
                raise RuntimeError("nonfinite ZINC test MAE")
            observations[(variant, seed)] = {
                "test_mae": value,
                "run_identity_sha256": identity["run_identity_sha256"],
                "test_result_sha256": file_sha256_v3(run_dir / "test_result.json"),
                "receipt_sha256": file_sha256_v3(run_dir / "test_once_receipt.json"),
                "test_cost": report.get("test_cost") if seed > 2 else None,
            }
            completion_identities.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "completion_file": completion_file,
                    "completion_identity_sha256": completion_identity,
                    **observations[(variant, seed)],
                }
            )
    per_seed: list[dict[str, Any]] = []
    deltas: list[float] = []
    for seed in range(10):
        p = observations[(P_VARIANT, seed)]["test_mae"]
        full = observations[(FULL_VARIANT, seed)]["test_mae"]
        delta = full - p
        deltas.append(delta)
        per_seed.append(
            {
                "seed": seed,
                "p_test_mae": p,
                "full_test_mae": full,
                "delta_full_minus_p": delta,
            }
        )
    paired = paired_statistics(deltas, bootstrap_seed=20260718, significance_allowed=True)
    payload = {
        "zinc_test_summary_schema_version": 1,
        "protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": protocol_sha,
        **_aggregation_source_identity(),
        "frozen_validation_summary_path": lineage["frozen_validation_summary_path"],
        "frozen_validation_summary_sha256": lineage["frozen_validation_summary_sha256"],
        "validation_decision_frozen_before_test": True,
        "variants": [P_VARIANT, FULL_VARIANT],
        "seeds": list(range(10)),
        "delta_definition": "full_test_mae_minus_p_test_mae",
        "lower_is_better": True,
        "per_seed": per_seed,
        "p_test_mae": descriptive_statistics([row["p_test_mae"] for row in per_seed]),
        "full_test_mae": descriptive_statistics([row["full_test_mae"] for row in per_seed]),
        "paired_summary": paired,
        "full_win_count": paired["negative_delta_count"],
        "all_completion_identities": completion_identities,
        "test_files_read": True,
        "test_metrics_used": True,
        "test_metrics_used_for_validation_decision": False,
        "test_inference_count_per_run": 1,
        "automatic_retry_used": False,
        "automatic_resume_used": False,
    }
    payload["aggregation_identity_sha256"] = sha256_payload(
        {
            "protocol_sha256": protocol_sha,
            "source": _aggregation_source_identity(),
            "frozen_validation_summary_sha256": lineage["frozen_validation_summary_sha256"],
            "completion_identities": completion_identities,
            "statistics": protocol["zinc"]["statistics"],
        }
    )
    destination = output_path or REPO_ROOT / protocol["zinc"]["test_once"]["aggregate_output"]
    atomic_json_write_v3(destination, payload)
    return payload


def _control_run(variant: str, seed: int, protocol_path: Path) -> dict[str, Any]:
    run_dir = ZINC_FOLLOWUP_RESULT_ROOT / variant / f"seed_{seed}"
    checkpoint_dir = ZINC_FOLLOWUP_CHECKPOINT_ROOT / variant / f"seed_{seed}"
    observed = _observed_identity(run_dir)
    current_source = _aggregation_source_identity()
    if (
        observed.get("implementation_commit") != current_source["source_commit"]
        or observed.get("implementation_tree") != current_source["source_tree"]
    ):
        raise ValueError(f"follow-up control source mismatch: {variant} seed {seed}")
    expected = canonical_followup_control_identity_v1(
        protocol_path,
        variant,
        seed,
        implementation_commit=observed.get("implementation_commit"),
        implementation_tree=observed.get("implementation_tree"),
        all_cycle_collection_identity=observed.get("all_cycle_collection_identity_sha256"),
    )
    if observed != expected:
        raise ValueError(f"follow-up control identity mismatch: {variant} seed {seed}")
    report = validate_validation_completion_v1(run_dir, expected, checkpoint_dir=checkpoint_dir)
    if not report["valid"]:
        raise RuntimeError(f"invalid control completion {variant} seed {seed}: {report['failure_types']}")
    completion = report["completion"]
    return {
        "variant": variant,
        "seed": seed,
        "best_validation_mae": float(completion["best_validation_mae"]),
        "best_epoch": int(completion["best_epoch"]),
        "completed_epochs": int(completion["epoch_history_row_count"]),
        "run_identity_sha256": expected["run_identity_sha256"],
        "checkpoint_identity_sha256": completion["checkpoint_identity_sha256"],
        "completion_identity_sha256": completion["validation_completion_identity_sha256"],
    }


def _comparison_payload(
    name: str,
    seeds: Sequence[int],
    reference_values: Mapping[int, float],
    treatment_values: Mapping[int, float],
    *,
    treatment_label: str,
    reference_label: str,
    significance_allowed: bool,
) -> dict[str, Any]:
    rows = []
    deltas = []
    for seed in seeds:
        reference = float(reference_values[int(seed)])
        treatment = float(treatment_values[int(seed)])
        delta = treatment - reference
        deltas.append(delta)
        rows.append(
            {
                "seed": int(seed),
                "reference_validation_mae": reference,
                "treatment_validation_mae": treatment,
                "delta_treatment_minus_reference": delta,
            }
        )
    return {
        "name": name,
        "reference": reference_label,
        "treatment": treatment_label,
        "lower_is_better": True,
        "per_seed": rows,
        "reference_summary": descriptive_statistics([row["reference_validation_mae"] for row in rows]),
        "treatment_summary": descriptive_statistics([row["treatment_validation_mae"] for row in rows]),
        "paired_summary": paired_statistics(
            deltas,
            bootstrap_seed=20260718,
            significance_allowed=significance_allowed,
        ),
    }


def aggregate_zinc_controls_v1(
    protocol_path: Path = FOLLOWUP_PROTOCOL_PATH,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    protocol = load_followup_protocol_v1(protocol_path)
    lineage = protocol["source_lineage"]
    frozen_path = REPO_ROOT / lineage["frozen_validation_summary_path"]
    if file_sha256_v3(frozen_path) != lineage["frozen_validation_summary_sha256"]:
        raise RuntimeError("frozen validation summary identity mismatch")
    frozen = _read_json(frozen_path)
    existing_full = {
        int(row["seed"]): float(row["full_validation_mae"])
        for row in frozen["primary_per_seed"]
    }
    old_ablation = frozen["ablation_summary"]["per_seed"]
    base_values = {int(row["seed"]): float(row["base_validation_mae"]) for row in old_ablation}
    c_values = {int(row["seed"]): float(row["c_validation_mae"]) for row in old_ablation}
    controls = {
        (variant, seed): _control_run(variant, seed, protocol_path)
        for variant, seed in FOLLOWUP_CONTROL_RUN_MATRIX
    }
    for seed in (3, 4):
        base_values[seed] = controls[(BASE_VARIANT, seed)]["best_validation_mae"]
        c_values[seed] = controls[(C_VARIANT, seed)]["best_validation_mae"]
    shuffled_values = {
        seed: controls[(SHUFFLED_VARIANT, seed)]["best_validation_mae"]
        for seed in range(5)
    }
    all_cycle_values = {
        seed: controls[(ALL_CYCLE_VARIANT, seed)]["best_validation_mae"]
        for seed in range(3)
    }
    payload = {
        "zinc_control_summary_schema_version": 1,
        "protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": file_sha256_v3(protocol_path),
        **_aggregation_source_identity(),
        "frozen_validation_summary_sha256": lineage["frozen_validation_summary_sha256"],
        "K": 4,
        "R": 6,
        "runtime_backend": protocol["runtime_backend"],
        "base_vs_c": _comparison_payload(
            "Base_vs_C_five_seed_ablation",
            range(5),
            base_values,
            c_values,
            treatment_label=C_VARIANT,
            reference_label=BASE_VARIANT,
            significance_allowed=True,
        ),
        "full_vs_shuffled": _comparison_payload(
            "Full_chordless_vs_Full_Shuffled_five_seed_specificity",
            range(5),
            existing_full,
            shuffled_values,
            treatment_label=SHUFFLED_VARIANT,
            reference_label=FULL_VARIANT,
            significance_allowed=True,
        ),
        "full_vs_all_cycle": _comparison_payload(
            "Full_chordless_vs_Full_All_Cycle_three_seed_specificity",
            range(3),
            existing_full,
            all_cycle_values,
            treatment_label=ALL_CYCLE_VARIANT,
            reference_label=FULL_VARIANT,
            significance_allowed=False,
        ),
        "control_runs": list(controls.values()),
        "all_original_bonds_retained": True,
        "all_bonds_statement": ALL_BONDS_STATEMENT,
        "test_files_read": False,
        "test_metrics_used": False,
        "significance_claim_for_three_seed_all_cycle": False,
    }
    payload["aggregation_identity_sha256"] = sha256_payload(
        {
            "protocol_sha256": payload["protocol_sha256"],
            "source": _aggregation_source_identity(),
            "frozen_validation_summary_sha256": payload["frozen_validation_summary_sha256"],
            "control_runs": payload["control_runs"],
        }
    )
    destination = output_path or REPO_ROOT / protocol["zinc"]["controls"]["aggregate_output"]
    atomic_json_write_v3(destination, payload)
    return payload


def _molhiv_completion_records(result_root: Path) -> list[dict[str, Any]]:
    paths = sorted(result_root.glob("checkpoints/checkpoint_schema_v*/**/completion.json"))
    records = [_read_json(path) for path in paths]
    for path, record in zip(paths, records):
        record["_completion_path"] = str(path)
    return records


def aggregate_molhiv_v1(
    protocol_path: Path = FOLLOWUP_PROTOCOL_PATH,
    *,
    result_root: Path = MOLHIV_RESULT_ROOT,
    output_path: Path | None = None,
) -> dict[str, Any]:
    protocol = load_followup_protocol_v1(protocol_path)
    protocol_sha = file_sha256_v3(protocol_path)
    molhiv = protocol["molhiv"]
    current_source = _aggregation_source_identity()
    required = tuple((str(row[0]), int(row[1])) for row in molhiv["run_order"])
    records = _molhiv_completion_records(result_root)
    by_pair: dict[tuple[str, int], dict[str, Any]] = {}
    for completion in records:
        pair = (str(completion.get("requested_variant")), int(completion.get("seed", -1)))
        if pair not in required:
            raise ValueError(f"unexpected MolHIV completion: {pair}")
        if pair in by_pair:
            raise ValueError(f"duplicate MolHIV completion: {pair}")
        row = completion.get("final_run_row", {})
        checks = {
            "completion_schema_version": 1,
            "status": "completed",
            "protocol": "current_p_full_v1",
            "scientific_protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
            "scientific_protocol_sha256": protocol_sha,
            "requested_variant": pair[0],
            "seed": pair[1],
            "test_evaluations": 1,
            "test_completed": True,
        }
        mismatches = [key for key, expected in checks.items() if completion.get(key) != expected]
        if completion.get("final_run_row_sha256") != canonical_json_hash(row):
            mismatches.append("final_run_row_sha256")
        if row.get("scientific_protocol_sha256") != protocol_sha:
            mismatches.append("row_scientific_protocol_sha256")
        if row.get("run_identity_hash") != completion.get("run_identity_hash"):
            mismatches.append("row_run_identity_hash")
        if completion.get("git_commit") != current_source["source_commit"]:
            mismatches.append("source_commit")
        if completion.get("git_tree_hash") != current_source["source_tree"]:
            mismatches.append("source_tree")
        if row.get("source_git_commit") != current_source["source_commit"]:
            mismatches.append("row_source_commit")
        if row.get("source_git_tree") != current_source["source_tree"]:
            mismatches.append("row_source_tree")
        if row.get("source_worktree_dirty") is not False:
            mismatches.append("row_source_worktree_dirty")
        if row.get("cache_validation_status") != "valid":
            mismatches.append("cache_validation_status")
        if len(str(row.get("structural_config_hash", ""))) != 64:
            mismatches.append("structural_config_hash")
        cache_manifest = Path(str(row.get("cache_manifest_path", "")))
        if not cache_manifest.is_file():
            mismatches.append("cache_manifest_path")
        for key in ("best_checkpoint_path", "last_checkpoint_path"):
            path = Path(str(completion.get(key, "")))
            digest_key = key.replace("_path", "_sha256")
            if (
                result_root.resolve() not in path.resolve().parents
                or not path.is_file()
                or file_sha256_v3(path) != completion.get(digest_key)
            ):
                mismatches.append(digest_key)
        if mismatches:
            raise ValueError(f"invalid MolHIV completion {pair}: {','.join(mismatches)}")
        for field in ("valid_value", "test_value", "total_wall_time_sec", "train_time_sec", "eval_time_sec", "inference_time_sec"):
            if not math.isfinite(float(row[field])):
                raise ValueError(f"nonfinite MolHIV field {field}: {pair}")
        by_pair[pair] = completion
    if set(by_pair) != set(required):
        missing = sorted(set(required) - set(by_pair))
        raise ValueError(f"missing MolHIV completions: {missing}")
    p_variant = molhiv["variants"]["P"]
    full_variant = molhiv["variants"]["Full"]
    per_seed = []
    validation_deltas = []
    test_deltas = []
    for seed in molhiv["seeds"]:
        p_row = by_pair[(p_variant, seed)]["final_run_row"]
        full_row = by_pair[(full_variant, seed)]["final_run_row"]
        validation_delta = float(full_row["valid_value"]) - float(p_row["valid_value"])
        test_delta = float(full_row["test_value"]) - float(p_row["test_value"])
        validation_deltas.append(validation_delta)
        test_deltas.append(test_delta)
        per_seed.append(
            {
                "seed": seed,
                "p_validation_rocauc": float(p_row["valid_value"]),
                "full_validation_rocauc": float(full_row["valid_value"]),
                "validation_delta_full_minus_p": validation_delta,
                "p_test_rocauc": float(p_row["test_value"]),
                "full_test_rocauc": float(full_row["test_value"]),
                "test_delta_full_minus_p": test_delta,
                "p_best_epoch": int(p_row["best_epoch"]),
                "full_best_epoch": int(full_row["best_epoch"]),
            }
        )
    payload = {
        "molhiv_paired_summary_schema_version": 1,
        "protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": protocol_sha,
        **_aggregation_source_identity(),
        "dataset": molhiv["dataset"],
        "metric": "rocauc",
        "higher_is_better": True,
        "variants": molhiv["variants"],
        "seeds": molhiv["seeds"],
        "per_seed": per_seed,
        "validation_paired_summary": paired_statistics(
            validation_deltas,
            bootstrap_seed=20260718,
            significance_allowed=True,
        ),
        "test_paired_summary": paired_statistics(
            test_deltas,
            bootstrap_seed=20260718,
            significance_allowed=True,
        ),
        "delta_definition": "Full_ROCAUC_minus_P_ROCAUC",
        "p_validation_rocauc": descriptive_statistics([row["p_validation_rocauc"] for row in per_seed]),
        "full_validation_rocauc": descriptive_statistics([row["full_validation_rocauc"] for row in per_seed]),
        "p_test_rocauc": descriptive_statistics([row["p_test_rocauc"] for row in per_seed]),
        "full_test_rocauc": descriptive_statistics([row["full_test_rocauc"] for row in per_seed]),
        "full_validation_win_count": int(sum(delta > 0.0 for delta in validation_deltas)),
        "full_test_win_count": int(sum(delta > 0.0 for delta in test_deltas)),
        "completion_identities": [
            {
                "variant": pair[0],
                "seed": pair[1],
                "run_identity_hash": completion["run_identity_hash"],
                "training_config_hash": completion["training_config_hash"],
                "code_identity_hash": completion["code_identity_hash"],
                "best_checkpoint_sha256": completion["best_checkpoint_sha256"],
            }
            for pair, completion in sorted(by_pair.items())
        ],
        "test_evaluations_per_run": 1,
        "automatic_retry_used": False,
        "automatic_resume_used": False,
    }
    destination = output_path or REPO_ROOT / molhiv["aggregate_output"]
    atomic_json_write_v3(destination, payload)
    return payload


def audit_molpcba_readiness_v1(
    protocol_path: Path = FOLLOWUP_PROTOCOL_PATH,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    protocol = load_followup_protocol_v1(protocol_path)
    spec = protocol["molpcba"]
    dataset_root = REPO_ROOT / spec["local_dataset_root"]
    runner_path = REPO_ROOT / spec["existing_runner"]
    runner_text = runner_path.read_text(encoding="utf-8")
    local_dataset_present = dataset_root.is_dir()
    official_backend_implemented = "not_implemented(\"ogbg-molpcba AP backend" not in runner_text
    requirements = {
        "local_dataset_present": local_dataset_present,
        "official_AP_backend_implemented": official_backend_implemented,
        "bounded_preprocessing_scaling_audit": False,
        "storage_estimate": False,
        "explicit_large_scale_confirmation": False,
    }
    ready = all(requirements.values())
    payload = {
        "molpcba_readiness_schema_version": 1,
        "protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": file_sha256_v3(protocol_path),
        **_aggregation_source_identity(),
        "dataset": spec["dataset"],
        "readiness_policy": spec["readiness_policy"],
        "requirements": requirements,
        "ready_for_training": ready,
        "status": "ready" if ready else "blocked_fail_closed",
        "download_attempted": False,
        "training_attempted": False,
        "measured_preprocessing_cost": None,
        "measured_end_to_end_cost": None,
        "cost_status": "not_measured_missing_local_dataset_and_backend" if not ready else "pending_measurement",
        "next_action": (
            "Implement and test the official OGB AP backend, then run a bounded local scaling audit before any full study."
            if not ready
            else "Run the bounded preprocessing and storage audit."
        ),
    }
    destination = output_path or REPO_ROOT / spec["readiness_output"]
    atomic_json_write_v3(destination, payload)
    return payload


def _directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.exists() else 0


def _iso_elapsed_seconds(started: str, finished: str) -> float | None:
    try:
        return (datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds()
    except Exception:
        return None


def _group_zinc_costs(result_root: Path, pairs: Sequence[tuple[str, int]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for variant, seed in pairs:
        run_dir = result_root / variant / f"seed_{seed}"
        cost = _read_json(run_dir / "cost_report.json")
        init = _read_json(run_dir / "initialization_manifest.json")
        model_variant = (
            FULL_VARIANT if variant in (SHUFFLED_VARIANT, ALL_CYCLE_VARIANT) else variant
        )
        params = int(init["parameter_counts"][model_variant]["total_trainable_parameters"])
        grouped.setdefault(variant, []).append(
            {
                "seed": seed,
                "training_wall_time_sec": float(cost["training_wall_time_sec"]),
                "structure_preload_time_sec": float(cost["structure_preload_time_sec"]),
                "peak_cpu_rss_kb": int(cost["peak_cpu_rss_kb"]),
                "peak_gpu_memory_bytes": int(cost["peak_gpu_memory_bytes_or_null"]),
                "trainable_parameters": params,
            }
        )
    return {
        variant: {
            "runs": rows,
            "mean_training_wall_time_sec": _mean([row["training_wall_time_sec"] for row in rows]),
            "mean_structure_preload_time_sec": _mean([row["structure_preload_time_sec"] for row in rows]),
            "maximum_peak_cpu_rss_kb": max(row["peak_cpu_rss_kb"] for row in rows),
            "maximum_peak_gpu_memory_bytes": max(row["peak_gpu_memory_bytes"] for row in rows),
            "trainable_parameters": rows[0]["trainable_parameters"],
        }
        for variant, rows in grouped.items()
    }


def _group_zinc_test_costs(result_root: Path, pairs: Sequence[tuple[str, int]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    unavailable: list[dict[str, Any]] = []
    for variant, seed in pairs:
        path = result_root / variant / f"seed_{seed}" / "test_cost_report.json"
        if not path.is_file():
            unavailable.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "reason": "legacy_test_once_completed_before_test_cost_schema_v1",
                }
            )
            continue
        cost = _read_json(path)
        grouped.setdefault(variant, []).append(
            {
                "seed": seed,
                "test_preload_wall_time_sec": float(cost["test_preload_wall_time_sec"]),
                "test_structure_preload_time_sec": float(cost["test_structure_preload_time_sec"]),
                "test_inference_wall_time_sec": float(cost["test_inference_wall_time_sec"]),
                "test_graphs_per_second": float(cost["test_graphs_per_second"]),
                "peak_cpu_rss_kb": int(cost["peak_cpu_rss_kb"]),
                "peak_gpu_memory_bytes": int(cost["peak_gpu_memory_bytes"]),
            }
        )
    return {
        "measured": {
            variant: {
                "runs": rows,
                "mean_test_preload_wall_time_sec": _mean([row["test_preload_wall_time_sec"] for row in rows]),
                "mean_test_inference_wall_time_sec": _mean([row["test_inference_wall_time_sec"] for row in rows]),
                "mean_test_graphs_per_second": _mean([row["test_graphs_per_second"] for row in rows]),
                "maximum_peak_cpu_rss_kb": max(row["peak_cpu_rss_kb"] for row in rows),
                "maximum_peak_gpu_memory_bytes": max(row["peak_gpu_memory_bytes"] for row in rows),
            }
            for variant, rows in grouped.items()
        },
        "unavailable": unavailable,
        "test_metric_values_included": False,
    }


def aggregate_costs_v1(
    protocol_path: Path = FOLLOWUP_PROTOCOL_PATH,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    protocol = load_followup_protocol_v1(protocol_path)
    zinc_validation = _read_json(
        REPO_ROOT / protocol["source_lineage"]["frozen_validation_summary_path"]
    )
    zinc_test_path = REPO_ROOT / protocol["zinc"]["test_once"]["aggregate_output"]
    zinc_control_path = REPO_ROOT / protocol["zinc"]["controls"]["aggregate_output"]
    molhiv_summary_path = REPO_ROOT / protocol["molhiv"]["aggregate_output"]
    molpcba_path = REPO_ROOT / protocol["molpcba"]["readiness_output"]
    for path in (zinc_test_path, zinc_control_path, molhiv_summary_path, molpcba_path):
        if not path.is_file():
            raise FileNotFoundError(f"cost aggregation prerequisite is missing: {path}")
    accepted_telemetry = _read_json(
        REPO_ROOT / "results/csgnn/zinc_coverage_cost_v1/accepted_v2/aggregate_runtime_telemetry.json"
    )
    accepted_cache_root = REPO_ROOT / "cache/csgnn/prepared_v4"
    all_cycle_cache = validate_all_cycle_cache_v1(protocol_path)
    original_pairs = [
        (variant, seed)
        for seed in range(10)
        for variant in (P_VARIANT, FULL_VARIANT)
    ] + [
        (variant, seed)
        for seed in range(3)
        for variant in (BASE_VARIANT, C_VARIANT)
    ]
    control_pairs = list(FOLLOWUP_CONTROL_RUN_MATRIX)
    molhiv_records = _molhiv_completion_records(MOLHIV_RESULT_ROOT)
    molhiv_costs: dict[str, list[dict[str, Any]]] = {}
    for completion in molhiv_records:
        row = completion["final_run_row"]
        molhiv_costs.setdefault(row["requested_variant"], []).append(
            {
                "seed": int(row["seed"]),
                "train_time_sec": float(row["train_time_sec"]),
                "validation_and_restore_eval_time_sec": float(row["eval_time_sec"]),
                "test_inference_time_sec": float(row["inference_time_sec"]),
                "end_to_end_wall_time_sec": float(row["total_wall_time_sec"]),
                "warm_artifact_load_time_sec": float(row["warm_artifact_load_time_sec"]),
                "peak_gpu_mem_mb": float(row["peak_gpu_mem_mb"]),
                "trainable_parameters": int(row["num_params"]),
                "validation_rocauc": float(row["valid_value"]),
                "test_rocauc": float(row["test_value"]),
            }
        )
    molhiv_cost_summary = {
        variant: {
            "runs": rows,
            "mean_train_time_sec": _mean([row["train_time_sec"] for row in rows]),
            "mean_test_inference_time_sec": _mean([row["test_inference_time_sec"] for row in rows]),
            "mean_end_to_end_wall_time_sec": _mean([row["end_to_end_wall_time_sec"] for row in rows]),
            "maximum_peak_gpu_mem_mb": max(row["peak_gpu_mem_mb"] for row in rows),
            "trainable_parameters": rows[0]["trainable_parameters"],
        }
        for variant, rows in molhiv_costs.items()
    }
    molhiv_cache_rows = []
    for manifest_path in sorted((REPO_ROOT / protocol["molhiv"]["cache_root"]).glob("**/manifest.json")):
        manifest = _read_json(manifest_path)
        if manifest.get("preprocessing_id") not in {
            "bfs_exact_hops_2_3__cc_none",
            "bfs_exact_hops_2_3__cc_len3_6_binary_logcount",
        }:
            continue
        build_state = _read_json(manifest_path.with_name("build_state.json"))
        validation = _read_json(manifest_path.with_name("validation.json"))
        molhiv_cache_rows.append(
            {
                "preprocessing_id": manifest["preprocessing_id"],
                "artifact_count": int(manifest["artifact_count"]),
                "build_wall_time_sec": _iso_elapsed_seconds(build_state.get("started_at", ""), build_state.get("finished_at", "")),
                "validation_time_sec": float(validation.get("validation_time_sec", 0.0)),
                "cache_bytes": _directory_bytes(manifest_path.parent),
                "cache_complete": validation.get("cache_complete") is True,
            }
        )
    payload = {
        "scientific_cost_summary_schema_version": 1,
        "protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": file_sha256_v3(protocol_path),
        **_aggregation_source_identity(),
        "units": {"time": "seconds", "memory": "bytes unless field suffix states otherwise"},
        "zinc": {
            "accuracy": {
                "validation": zinc_validation["primary_paired_summary"],
                "test": _read_json(zinc_test_path)["paired_summary"],
                "controls": _read_json(zinc_control_path),
            },
            "preprocessing": {
                "accepted_chordless_v4": {
                    "artifact_count": 12000,
                    "wall_time_sec": float(accepted_telemetry["total_wall_time_sec"]),
                    "cpu_time_sec": float(accepted_telemetry["total_cpu_time_sec"]),
                    "peak_cpu_rss_kb": int(accepted_telemetry["peak_cpu_rss_kb"]),
                    "cache_bytes": _directory_bytes(accepted_cache_root),
                },
                "all_cycle_control_validation_splits": {
                    **all_cycle_cache,
                    "cache_bytes": _directory_bytes(REPO_ROOT / FOLLOWUP_ALL_CYCLE_CACHE_ROOT),
                },
            },
            "end_to_end": {
                "existing_primary_and_ablation": _group_zinc_costs(ZINC_RECOVERY_RESULT_ROOT, original_pairs),
                "followup_controls": _group_zinc_costs(ZINC_FOLLOWUP_RESULT_ROOT, control_pairs),
                "test_once_inference": _group_zinc_test_costs(
                    ZINC_RECOVERY_RESULT_ROOT,
                    [(variant, seed) for seed in range(10) for variant in (P_VARIANT, FULL_VARIANT)],
                ),
            },
        },
        "molhiv": {
            "accuracy": _read_json(molhiv_summary_path),
            "preprocessing": molhiv_cache_rows,
            "end_to_end": molhiv_cost_summary,
        },
        "molpcba": _read_json(molpcba_path),
        "all_original_bonds_retained": True,
        "all_bonds_statement": ALL_BONDS_STATEMENT,
    }
    destination = output_path or REPO_ROOT / protocol["reporting"]["cost_output"]
    atomic_json_write_v3(destination, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate the predefined scientific follow-up experiments")
    parser.add_argument(
        "command",
        choices=("zinc-test", "zinc-controls", "molhiv", "molpcba-readiness", "costs"),
    )
    parser.add_argument("--protocol", type=Path, default=FOLLOWUP_PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    functions = {
        "zinc-test": aggregate_zinc_test_once_v1,
        "zinc-controls": aggregate_zinc_controls_v1,
        "molhiv": aggregate_molhiv_v1,
        "molpcba-readiness": audit_molpcba_readiness_v1,
        "costs": aggregate_costs_v1,
    }
    try:
        payload = functions[args.command](args.protocol, output_path=args.output)
    except Exception as exc:
        print(json.dumps({"status": "failed", "command": args.command, "error": str(exc)}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
