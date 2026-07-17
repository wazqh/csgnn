from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.structural_compiler_v4 import sha256_payload  # noqa: E402
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    EXPANSION_ABLATION_SEEDS,
    EXPANSION_ABLATION_VARIANTS,
    EXPANSION_BOOTSTRAP_RESAMPLES,
    EXPANSION_BOOTSTRAP_SEED,
    EXPANSION_CONFIDENCE_LEVEL,
    EXPANSION_MODE_SCOPE,
    EXPANSION_PRIMARY_SEEDS,
    EXPANSION_PROTOCOL_RELATIVE_PATH,
    EXPANSION_RESULT_ROOT,
    EXPANSION_RUN_MATRIX,
    EXPANSION_RUNTIME_BACKEND,
    EXPANSION_TEST_ALPHA,
    MODEL_PROFILE,
    RECOVERY_PROTOCOL_RELATIVE_PATH,
    RECOVERY_SEEDS,
    RECOVERY_VARIANTS,
    atomic_json_write_v3,
    canonical_zinc_scientific_recovery_expansion_identity_v1,
    checkpoint_identity_sha256_v3,
    file_sha256_v3,
    load_zinc_pilot_protocol_v3,
    validate_zinc_scientific_recovery_expansion_protocol_v1,
    validation_completion_identity_sha256_v1,
)
from scripts.aggregate_zinc_scientific_recovery_v1 import (  # noqa: E402
    FULL_VARIANT,
    P_VARIANT,
    ValidationOnlyReader,
    _validate_run as validate_original_recovery_run,
)

SUMMARY_FILENAME = "ten_seed_validation_summary.json"
BASE_VARIANT = "base_gine"
C_VARIANT = "cc_witness_gine"
PROHIBITED_INPUT_NAMES = {"test_result.json", "test_once_receipt.json"}


def required_completion_paths(result_root: Path) -> tuple[Path, ...]:
    original = tuple(
        result_root / variant / f"seed_{seed}" / "run_completion.json"
        for seed in RECOVERY_SEEDS
        for variant in RECOVERY_VARIANTS
    )
    expansion = tuple(
        result_root / variant / f"seed_{seed}" / "validation_completion.json"
        for variant, seed in EXPANSION_RUN_MATRIX
    )
    return original + expansion


def _validate_explicit_inputs(
    result_root: Path,
    completion_paths: Sequence[Path] | None,
) -> tuple[Path, ...]:
    expected = required_completion_paths(result_root)
    if completion_paths is None:
        return expected
    supplied = tuple(Path(path) for path in completion_paths)
    for path in supplied:
        if path.name in PROHIBITED_INPUT_NAMES:
            raise ValueError(f"test artifact is not an aggregation input: {path}")
    if supplied != expected:
        raise ValueError("aggregation inputs must be exactly the 26 prescribed completion records")
    return supplied


def _validate_expansion_run(
    *,
    protocol_path: Path,
    protocol_sha256: str,
    result_root: Path,
    variant: str,
    seed: int,
    reader: ValidationOnlyReader,
) -> dict[str, Any]:
    run_dir = result_root / variant / f"seed_{seed}"
    identity_manifest = reader.read_json(run_dir / "identity_manifest.json")
    completion = reader.read_json(run_dir / "validation_completion.json")
    best_manifest = reader.read_json(run_dir / "best_checkpoint_manifest.json")
    history = reader.read_validation_history(run_dir / "epoch_history.csv")
    identity = identity_manifest.get("run_identity")
    if not isinstance(identity, dict):
        raise ValueError(f"missing run identity: {run_dir}")
    expected_identity = canonical_zinc_scientific_recovery_expansion_identity_v1(
        protocol_path,
        variant,
        seed,
        implementation_commit=identity.get("implementation_commit"),
        implementation_tree=identity.get("implementation_tree"),
    )
    if identity != expected_identity or identity_manifest.get("run_identity_sha256") != expected_identity["run_identity_sha256"]:
        raise ValueError(f"run identity mismatch: {variant} seed {seed}")
    if identity.get("protocol_sha256") != protocol_sha256:
        raise ValueError(f"protocol SHA mismatch: {variant} seed {seed}")
    required_completion = {
        "validation_completion_schema_version": 1,
        "status": "ok",
        "scope": EXPANSION_MODE_SCOPE,
        "validation_only": True,
        "test_data_accessed": False,
        "test_evaluation_count": 0,
        "test_once_deferred_until_manual_confirmation": True,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_path": EXPANSION_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": protocol_sha256,
        "runtime_backend": EXPANSION_RUNTIME_BACKEND,
        "implementation_commit": identity["implementation_commit"],
        "implementation_tree": identity["implementation_tree"],
        "variant": variant,
        "seed": seed,
        "cache_digest_unchanged": True,
        "activity_evidence_valid": True,
        "no_nonfinite_events": True,
    }
    mismatches = [key for key, value in required_completion.items() if completion.get(key) != value]
    if mismatches:
        raise ValueError(f"invalid validation completion {variant} seed {seed}: {','.join(mismatches)}")
    best_epoch = int(completion.get("best_epoch", 0))
    best_validation_mae = float(completion.get("best_validation_mae", math.nan))
    if best_epoch <= 0 or not math.isfinite(best_validation_mae):
        raise ValueError(f"invalid best validation value: {variant} seed {seed}")
    if completion.get("epoch_history_row_count") != len(history):
        raise ValueError(f"history count mismatch: {variant} seed {seed}")
    history_best_epoch, history_best_value = min(history, key=lambda row: (row[1], row[0]))
    if history_best_epoch != best_epoch or not math.isclose(history_best_value, best_validation_mae, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"best validation mismatch: {variant} seed {seed}")
    checkpoint_identity = checkpoint_identity_sha256_v3(identity, best_epoch, best_epoch + 1)
    manifest_checks = {
        "schema_version": 3,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_sha256": protocol_sha256,
        "checkpoint_identity_sha256": checkpoint_identity,
        "best_epoch": best_epoch,
        "best_validation_mae": best_validation_mae,
    }
    if any(best_manifest.get(key) != value for key, value in manifest_checks.items()):
        raise ValueError(f"best checkpoint manifest mismatch: {variant} seed {seed}")
    if completion.get("checkpoint_identity_sha256") != checkpoint_identity:
        raise ValueError(f"completion checkpoint identity mismatch: {variant} seed {seed}")
    completion_identity = validation_completion_identity_sha256_v1(completion)
    if completion.get("validation_completion_identity_sha256") != completion_identity:
        raise ValueError(f"validation completion identity mismatch: {variant} seed {seed}")
    return {
        "variant": variant,
        "seed": seed,
        "run_identity_sha256": identity["run_identity_sha256"],
        "checkpoint_identity_sha256": checkpoint_identity,
        "completion_identity_sha256": completion_identity,
        "completion_filename": "validation_completion.json",
        "source_commit": identity["implementation_commit"],
        "source_tree": identity["implementation_tree"],
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_mae": best_validation_mae,
    }


def paired_statistics(deltas: Sequence[float]) -> dict[str, Any]:
    values = np.asarray(tuple(float(value) for value in deltas), dtype=np.float64)
    if values.shape != (10,) or not np.isfinite(values).all():
        raise ValueError("exactly ten finite paired deltas are required")
    mean_delta = float(values.mean())
    sample_std = float(values.std(ddof=1))
    rng = np.random.default_rng(EXPANSION_BOOTSTRAP_SEED)
    bootstrap_indices = rng.integers(0, len(values), size=(EXPANSION_BOOTSTRAP_RESAMPLES, len(values)))
    bootstrap_means = values[bootstrap_indices].mean(axis=1)
    alpha_tail = (1.0 - EXPANSION_CONFIDENCE_LEVEL) / 2.0
    ci_lower, ci_upper = np.quantile(bootstrap_means, [alpha_tail, 1.0 - alpha_tail])
    observed = abs(mean_delta)
    tolerance = np.finfo(np.float64).eps * max(1.0, observed) * 8.0
    permutation_statistics = (
        abs(float(np.mean(values * np.asarray(signs, dtype=np.float64))))
        for signs in itertools.product((-1.0, 1.0), repeat=len(values))
    )
    extreme_count = int(sum(statistic >= observed - tolerance for statistic in permutation_statistics))
    permutation_count = 2 ** len(values)
    p_value = extreme_count / permutation_count
    return {
        "mean_delta": mean_delta,
        "std_delta": sample_std,
        "sample_std_delta": sample_std,
        "std_definition": "sample",
        "median_delta": float(np.median(values)),
        "standard_error_delta": sample_std / math.sqrt(len(values)),
        "full_win_count": int(np.sum(values < 0.0)),
        "p_win_count": int(np.sum(values > 0.0)),
        "tie_count": int(np.sum(values == 0.0)),
        "paired_cohen_dz": mean_delta / sample_std if sample_std > 0.0 else None,
        "paired_confidence_interval": {
            "method": "paired_bootstrap_percentile",
            "confidence_level": EXPANSION_CONFIDENCE_LEVEL,
            "resamples": EXPANSION_BOOTSTRAP_RESAMPLES,
            "random_seed": EXPANSION_BOOTSTRAP_SEED,
            "lower": float(ci_lower),
            "upper": float(ci_upper),
        },
        "paired_test": {
            "method": "exact_two_sided_sign_flip_permutation",
            "null_hypothesis": "mean paired validation delta equals zero",
            "alternative": "two-sided",
            "permutations": permutation_count,
            "extreme_count": extreme_count,
            "p_value": p_value,
            "alpha": EXPANSION_TEST_ALPHA,
            "reject_null": p_value < EXPANSION_TEST_ALPHA,
        },
    }


def descriptive_statistics(values: Sequence[float]) -> dict[str, Any]:
    finite = tuple(float(value) for value in values)
    if len(finite) != 3 or any(not math.isfinite(value) for value in finite):
        raise ValueError("exactly three finite ablation observations are required")
    return {
        "count": len(finite),
        "mean": statistics.mean(finite),
        "sample_std": statistics.stdev(finite),
        "median": statistics.median(finite),
        "minimum": min(finite),
        "maximum": max(finite),
    }


def aggregate_zinc_scientific_recovery_expansion_v1(
    expansion_protocol_path: Path,
    result_root: Path,
    *,
    recovery_protocol_path: Path | None = None,
    output_path: Path | None = None,
    completion_paths: Sequence[Path] | None = None,
) -> dict[str, Any]:
    expansion_protocol_path = Path(expansion_protocol_path)
    recovery_protocol_path = Path(recovery_protocol_path or REPO_ROOT / RECOVERY_PROTOCOL_RELATIVE_PATH)
    result_root = Path(result_root)
    if expansion_protocol_path.resolve() != (REPO_ROOT / EXPANSION_PROTOCOL_RELATIVE_PATH).resolve():
        raise ValueError("aggregator requires the exact expansion protocol")
    if recovery_protocol_path.resolve() != (REPO_ROOT / RECOVERY_PROTOCOL_RELATIVE_PATH).resolve():
        raise ValueError("aggregator requires the exact original recovery protocol")
    if result_root.resolve() != (REPO_ROOT / EXPANSION_RESULT_ROOT).resolve() and output_path is None:
        raise ValueError("aggregator requires the exact recovery result root")
    validate_zinc_scientific_recovery_expansion_protocol_v1(load_zinc_pilot_protocol_v3(expansion_protocol_path))
    expansion_protocol_sha256 = file_sha256_v3(expansion_protocol_path)
    recovery_protocol_sha256 = file_sha256_v3(recovery_protocol_path)
    paths = _validate_explicit_inputs(result_root, completion_paths)
    if len(paths) != 26:
        raise ValueError("all 26 prescribed completion records are required")

    reader = ValidationOnlyReader()
    original_runs = [
        validate_original_recovery_run(
            protocol_path=recovery_protocol_path,
            protocol_sha256=recovery_protocol_sha256,
            result_root=result_root,
            variant=variant,
            seed=seed,
            reader=reader,
        )
        for seed in RECOVERY_SEEDS
        for variant in RECOVERY_VARIANTS
    ]
    for run in original_runs:
        run["completion_filename"] = "run_completion.json"
    expansion_runs = [
        _validate_expansion_run(
            protocol_path=expansion_protocol_path,
            protocol_sha256=expansion_protocol_sha256,
            result_root=result_root,
            variant=variant,
            seed=seed,
            reader=reader,
        )
        for variant, seed in EXPANSION_RUN_MATRIX
    ]
    if reader.test_files_read:
        raise RuntimeError("test artifact read detected")
    if any(path.name in PROHIBITED_INPUT_NAMES for path in reader.paths_read):
        raise RuntimeError("test artifact entered the aggregation path")

    original_commits = {run["source_commit"] for run in original_runs}
    original_trees = {run["source_tree"] for run in original_runs}
    if len(original_commits) != 1 or len(original_trees) != 1:
        raise ValueError("all original recovery runs must share one source commit and tree")
    expansion_commits = {run["source_commit"] for run in expansion_runs}
    expansion_trees = {run["source_tree"] for run in expansion_runs}
    if len(expansion_commits) != 1 or len(expansion_trees) != 1:
        raise ValueError("all expansion runs must share one source commit and tree")
    all_runs = original_runs + expansion_runs
    by_pair = {(run["variant"], run["seed"]): run for run in all_runs}

    per_seed = []
    deltas = []
    for seed in range(10):
        p_run = by_pair[(P_VARIANT, seed)]
        full_run = by_pair[(FULL_VARIANT, seed)]
        delta = full_run["best_validation_mae"] - p_run["best_validation_mae"]
        deltas.append(delta)
        per_seed.append({
            "seed": seed,
            "p_validation_mae": p_run["best_validation_mae"],
            "full_validation_mae": full_run["best_validation_mae"],
            "delta_full_minus_p": delta,
            "p_completed_epochs": p_run["completed_epochs"],
            "p_best_epoch": p_run["best_epoch"],
            "full_completed_epochs": full_run["completed_epochs"],
            "full_best_epoch": full_run["best_epoch"],
        })
    paired = paired_statistics(deltas)

    base_values = [by_pair[(BASE_VARIANT, seed)]["best_validation_mae"] for seed in EXPANSION_ABLATION_SEEDS]
    c_values = [by_pair[(C_VARIANT, seed)]["best_validation_mae"] for seed in EXPANSION_ABLATION_SEEDS]
    c_minus_base = [c_value - base_value for base_value, c_value in zip(base_values, c_values)]
    ablations = {
        "descriptive_only": True,
        "seeds": list(EXPANSION_ABLATION_SEEDS),
        "per_seed": [
            {
                "seed": seed,
                "base_validation_mae": base_values[index],
                "c_validation_mae": c_values[index],
                "delta_c_minus_base": c_minus_base[index],
            }
            for index, seed in enumerate(EXPANSION_ABLATION_SEEDS)
        ],
        "base_gine": descriptive_statistics(base_values),
        "cc_witness_gine": descriptive_statistics(c_values),
        "delta_c_minus_base": descriptive_statistics(c_minus_base),
        "significance_test_performed": False,
    }

    completion_identities = [
        {
            key: run[key]
            for key in (
                "variant",
                "seed",
                "completion_filename",
                "run_identity_sha256",
                "checkpoint_identity_sha256",
                "completion_identity_sha256",
            )
        }
        for run in all_runs
    ]
    original_source = {
        "commit": next(iter(original_commits)),
        "tree": next(iter(original_trees)),
    }
    expansion_source = {
        "commit": next(iter(expansion_commits)),
        "tree": next(iter(expansion_trees)),
    }
    aggregation_identity = {
        "aggregation_identity_schema_version": 1,
        "recovery_protocol_sha256": recovery_protocol_sha256,
        "expansion_protocol_sha256": expansion_protocol_sha256,
        "original_source": original_source,
        "expansion_source": expansion_source,
        "required_primary_seeds": list(range(10)),
        "required_ablation_seeds": list(EXPANSION_ABLATION_SEEDS),
        "completion_identities": completion_identities,
        "statistical_contract": load_zinc_pilot_protocol_v3(expansion_protocol_path)["statistical_contract"],
    }
    payload = {
        "summary_schema_version": 1,
        "recovery_protocol_path": RECOVERY_PROTOCOL_RELATIVE_PATH,
        "recovery_protocol_sha256": recovery_protocol_sha256,
        "expansion_protocol_path": EXPANSION_PROTOCOL_RELATIVE_PATH,
        "expansion_protocol_sha256": expansion_protocol_sha256,
        "original_source": original_source,
        "expansion_source": expansion_source,
        "runtime_backend": EXPANSION_RUNTIME_BACKEND,
        "K": MODEL_PROFILE["K"],
        "R": MODEL_PROFILE["R"],
        "primary_variants": [P_VARIANT, FULL_VARIANT],
        "primary_seeds": list(range(10)),
        "primary_per_seed": per_seed,
        "primary_paired_summary": paired,
        "ablation_variants": list(EXPANSION_ABLATION_VARIANTS),
        "ablation_summary": ablations,
        "all_completion_identities": completion_identities,
        "aggregation_identity_sha256": sha256_payload(aggregation_identity),
        "test_files_read": False,
        "test_metrics_used": False,
        "test_once_status": "deferred_pending_manual_confirmation",
    }
    destination = output_path or result_root / SUMMARY_FILENAME
    atomic_json_write_v3(destination, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate validation-only ZINC recovery expansion observations")
    parser.add_argument("--protocol", type=Path, default=REPO_ROOT / EXPANSION_PROTOCOL_RELATIVE_PATH)
    parser.add_argument("--recovery-protocol", type=Path, default=REPO_ROOT / RECOVERY_PROTOCOL_RELATIVE_PATH)
    parser.add_argument("--result-root", type=Path, default=REPO_ROOT / EXPANSION_RESULT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        payload = aggregate_zinc_scientific_recovery_expansion_v1(
            args.protocol,
            args.result_root,
            recovery_protocol_path=args.recovery_protocol,
            output_path=args.output,
        )
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
