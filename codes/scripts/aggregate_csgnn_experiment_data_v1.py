from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import statistics
import sys
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    atomic_json_write_v3,
    file_sha256_v3,
    git_value_v3,
    sha256_payload,
)
from experiments.run_zinc_all_cycle_extension_v1 import (  # noqa: E402
    ALL_SEEDS,
    EXISTING_SEEDS,
    PROTOCOL_RELATIVE_PATH,
    VARIANT,
    _protocol_sha,
    _read_json,
    _run_dirs,
    load_protocol,
    validate_test_cache,
    validation_identity,
    verify_test,
    verify_validation,
)


CONTROL_ROOT = REPO_ROOT / "results/zinc/scientific_followup_v1_k4_r6"
RECOVERY_ROOT = REPO_ROOT / "results/zinc/scientific_recovery_v1_k4_r6"
OUTPUT_ROOT = REPO_ROOT / "results/scientific_followup_v1"
ABSOLUTE_JSON = OUTPUT_ROOT / "controlled_variant_absolute_statistics_v1.json"
ABSOLUTE_CSV = OUTPUT_ROOT / "controlled_variant_absolute_statistics_v1.csv"
FINAL_DATA = OUTPUT_ROOT / "csgnn_experiment_data_completion_v1.json"


def _summary(values: Sequence[float]) -> dict[str, Any]:
    values = tuple(float(value) for value in values)
    if not values:
        return {"count": 0, "mean": None, "sample_std": None, "median": None}
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def _paired(values: Sequence[float]) -> dict[str, Any]:
    deltas = np.asarray(values, dtype=np.float64)
    if deltas.size == 0 or not np.isfinite(deltas).all():
        raise ValueError("paired deltas must be nonempty and finite")
    protocol = load_protocol()
    spec = protocol["statistics"]
    rng = np.random.default_rng(int(spec["bootstrap_seed"]))
    indices = rng.integers(
        0,
        deltas.size,
        size=(int(spec["bootstrap_resamples"]), deltas.size),
    )
    boot = deltas[indices].mean(axis=1)
    alpha = 1.0 - float(spec["confidence_level"])
    observed = abs(float(deltas.mean()))
    sign_means = [
        abs(float(np.mean(deltas * np.asarray(signs, dtype=np.float64))))
        for signs in itertools.product((-1.0, 1.0), repeat=deltas.size)
    ]
    extreme = sum(value >= observed - 1e-15 for value in sign_means)
    return {
        "count": int(deltas.size),
        "mean_delta": float(deltas.mean()),
        "sample_std_delta": float(deltas.std(ddof=1)) if deltas.size > 1 else 0.0,
        "median_delta": float(np.median(deltas)),
        "negative_delta_count": int((deltas < 0).sum()),
        "positive_delta_count": int((deltas > 0).sum()),
        "tie_count": int((deltas == 0).sum()),
        "paired_confidence_interval": {
            "method": spec["confidence_interval_method"],
            "confidence_level": float(spec["confidence_level"]),
            "lower": float(np.quantile(boot, alpha / 2.0)),
            "upper": float(np.quantile(boot, 1.0 - alpha / 2.0)),
            "resamples": int(spec["bootstrap_resamples"]),
            "random_seed": int(spec["bootstrap_seed"]),
        },
        "paired_test": {
            "method": spec["paired_test"],
            "permutations": len(sign_means),
            "extreme_count": extreme,
            "p_value": extreme / len(sign_means),
            "alpha": float(spec["paired_test_alpha"]),
            "reject_null": extreme / len(sign_means) < float(spec["paired_test_alpha"]),
        },
    }


def _full_validation_rows() -> dict[int, dict[str, Any]]:
    summary = _read_json(RECOVERY_ROOT / "ten_seed_validation_summary.json")
    if summary.get("test_files_read") is not False or summary.get("test_metrics_used") is not False:
        raise RuntimeError("P/Full validation summary is not test-isolated")
    return {int(row["seed"]): row for row in summary["primary_per_seed"]}


def freeze_validation() -> dict[str, Any]:
    protocol = load_protocol()
    destination = REPO_ROOT / protocol["zinc"]["frozen_five_seed_validation_summary"]
    if destination.exists():
        existing = _read_json(destination)
        if existing.get("test_files_read") is not False or existing.get("test_metrics_used") is not False:
            raise RuntimeError("existing frozen validation summary violates the test firewall")
        return {
            "status": "frozen_validation_verified_reuse",
            "path": str(destination),
            "sha256": file_sha256_v3(destination),
            "summary": existing,
        }
    full = _full_validation_rows()
    rows: list[dict[str, Any]] = []
    completion_ids: list[str] = []
    for seed in ALL_SEEDS:
        run_dir, _, _ = _run_dirs(seed)
        for test_name in (
            "test_inference_started.json",
            "test_result.json",
            "test_once_receipt.json",
            "test_cost_report.json",
            "test_completion.json",
        ):
            if (run_dir / test_name).exists():
                raise RuntimeError(
                    f"test artifact exists before five-seed validation freeze: seed={seed} file={test_name}"
                )
        verification = verify_validation(seed)
        completion = verification["validation"]["completion"]
        all_mae = float(completion["best_validation_mae"])
        full_mae = float(full[seed]["full_validation_mae"])
        rows.append(
            {
                "seed": seed,
                "full_validation_mae": full_mae,
                "all_cycle_validation_mae": all_mae,
                "delta_all_cycle_minus_full": all_mae - full_mae,
                "full_best_epoch": int(full[seed]["full_best_epoch"]),
                "all_cycle_best_epoch": int(completion["best_epoch"]),
                "all_cycle_completed_epochs": int(completion["epoch_history_row_count"]),
                "all_cycle_run_identity_sha256": validation_identity(seed)[
                    "run_identity_sha256"
                ],
                "all_cycle_completion_identity_sha256": completion[
                    "validation_completion_identity_sha256"
                ],
                "all_cycle_checkpoint_identity_sha256": completion[
                    "checkpoint_identity_sha256"
                ],
            }
        )
        completion_ids.append(completion["validation_completion_identity_sha256"])
    deltas = [row["delta_all_cycle_minus_full"] for row in rows]
    payload = {
        "all_cycle_five_seed_validation_schema_version": 1,
        "protocol_path": PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": _protocol_sha(),
        "source_commit": git_value_v3("rev-parse", "HEAD"),
        "source_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
        "runtime_backend": protocol["runtime_backend"],
        "K": 4,
        "R": 6,
        "reference_variant": "full_csgnn_geodesic_cc",
        "treatment_variant": VARIANT,
        "seeds": list(ALL_SEEDS),
        "per_seed": rows,
        "full_validation_mae": _summary([row["full_validation_mae"] for row in rows]),
        "all_cycle_validation_mae": _summary(
            [row["all_cycle_validation_mae"] for row in rows]
        ),
        "paired_summary": _paired(deltas),
        "all_completion_identities": completion_ids,
        "all_original_bonds_retained": True,
        "validation_selection_frozen_before_test": True,
        "test_files_read": False,
        "test_metrics_used": False,
        "test_once_status": "not_started",
    }
    payload["aggregation_identity_sha256"] = sha256_payload(payload)
    atomic_json_write_v3(destination, payload)
    return {
        "status": "frozen_validation_written",
        "path": str(destination),
        "sha256": file_sha256_v3(destination),
        "summary": payload,
    }


def _epoch_cost(root: Path, variant: str, seeds: Iterable[int]) -> dict[str, Any]:
    epoch_times: list[float] = []
    peak: list[int] = []
    training: list[float] = []
    available: list[int] = []
    for seed in seeds:
        run = root / variant / f"seed_{seed}"
        history = run / "epoch_history.csv"
        cost_path = run / "cost_report.json"
        if not history.is_file() or not cost_path.is_file():
            continue
        rows = list(csv.DictReader(history.open(encoding="utf-8")))
        epoch_times.extend(float(row["epoch_wall_time_sec"]) for row in rows)
        cost = _read_json(cost_path)
        if cost.get("peak_gpu_memory_bytes_or_null") is not None:
            peak.append(int(cost["peak_gpu_memory_bytes_or_null"]))
        if cost.get("peak_gpu_memory_bytes") is not None:
            peak.append(int(cost["peak_gpu_memory_bytes"]))
        if cost.get("training_wall_time_sec") is not None:
            training.append(float(cost["training_wall_time_sec"]))
        available.append(int(seed))
    return {
        "available_seeds": available,
        "epoch_wall_time_sec": _summary(epoch_times),
        "peak_gpu_memory_bytes_max": max(peak) if peak else None,
        "training_wall_time_sec": _summary(training),
        "measurement_note": (
            "observational wall times on shared physical GPU0; historical runs may include "
            "contention and are not a pristine isolated microbenchmark"
        ),
    }


def _test_cost(root: Path, variant: str, seeds: Iterable[int]) -> dict[str, Any]:
    latency: list[float] = []
    memory: list[int] = []
    available: list[int] = []
    for seed in seeds:
        path = root / variant / f"seed_{seed}" / "test_cost_report.json"
        if not path.is_file():
            continue
        cost = _read_json(path)
        latency.append(float(cost["test_inference_wall_time_sec"]))
        memory.append(int(cost["peak_gpu_memory_bytes"]))
        available.append(int(seed))
    return {
        "available_seeds": available,
        "test_inference_wall_time_sec": _summary(latency),
        "peak_gpu_memory_bytes_max": max(memory) if memory else None,
    }


def _parameters(result_root: Path, variant: str, seed: int, model_variant: str) -> int:
    payload = _read_json(result_root / variant / f"seed_{seed}" / "initialization_manifest.json")
    return int(payload["parameter_counts"][model_variant]["total_trainable_parameters"])


def _directory_size(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _accepted_cache_cost() -> dict[str, Any]:
    candidates = list((REPO_ROOT / "cache/csgnn/prepared_v4").rglob("collection_manifest.json"))
    if len(candidates) != 1:
        raise RuntimeError("expected exactly one accepted V4 collection manifest")
    manifest_path = candidates[0]
    manifest = _read_json(manifest_path)
    train_validation = {"cycles": 0, "incidences": 0, "hop_pairs": 0}
    for split in ("train", "validation"):
        split_manifest = _read_json(manifest_path.parent / f"{split}_manifest.json")
        for entry in split_manifest["artifacts"]:
            artifact = _read_json(manifest_path.parent.parent / entry["relative_path"])
            stats = artifact["statistics"]
            train_validation["cycles"] += int(stats["num_cycles"])
            train_validation["incidences"] += int(stats["num_raw_cycle_node_incidences"])
            train_validation["hop_pairs"] += int(stats["num_total_hop_support_pairs"])
    return {
        "manifest_path": str(manifest_path.relative_to(REPO_ROOT)),
        "manifest_sha256": file_sha256_v3(manifest_path),
        "train_validation_graph_count": 11000,
        "train_validation_cycle_tokens": train_validation["cycles"],
        "train_validation_node_cycle_incidences": train_validation["incidences"],
        "train_validation_hop_pairs": train_validation["hop_pairs"],
        "all_split_cycle_tokens": sum(
            int(value)
            for value in manifest["aggregate_cycle_statistics"]["cycles_by_length"].values()
        ),
        "all_split_node_cycle_incidences": int(manifest["num_raw_cycle_node_incidences"]),
        "all_split_hop_pairs": sum(
            int(value) for value in manifest["aggregate_hop_statistics"]["hop_support_pairs"].values()
        ),
        "build_wall_time_sec": float(manifest["build_duration_seconds"]),
        "logical_file_bytes": int(manifest["logical_file_bytes"]),
        "telemetry_mismatch_note": (
            "actual accepted artifacts are authoritative; the older graph_structure_records "
            "total of 30596 train+validation cycles is stale and is not used"
        ),
    }


def _all_cycle_cache_cost() -> dict[str, Any]:
    protocol = load_protocol()
    train_root = REPO_ROOT / protocol["zinc"]["train_validation_cache_root"]
    train = _read_json(train_root / "manifest.json")
    test = validate_test_cache()
    test_root = Path(test["cache_root"])
    return {
        "train_validation_manifest_path": str((train_root / "manifest.json").relative_to(REPO_ROOT)),
        "train_validation_manifest_sha256": file_sha256_v3(train_root / "manifest.json"),
        "train_validation_graph_count": int(train["artifact_count"]),
        "train_validation_cycle_tokens": int(train["total_cycles"]),
        "train_validation_node_cycle_incidences": int(train["total_cycle_incidences"]),
        "train_validation_build_wall_time_sec": float(train["build_wall_time_sec"]),
        "train_validation_cache_bytes": _directory_size(train_root),
        "test_manifest_path": str(Path(test["manifest_path"]).relative_to(REPO_ROOT)),
        "test_graph_count": int(test["artifact_count"]),
        "test_cycle_tokens": int(test["total_cycles"]),
        "test_node_cycle_incidences": int(test["total_cycle_incidences"]),
        "test_build_wall_time_sec": float(test["build_wall_time_sec"]),
        "test_cache_bytes": _directory_size(test_root),
        "all_original_bonds_retained": True,
    }


def _molpcba_cost() -> dict[str, Any]:
    root = REPO_ROOT / "results/molpcba/current_p_full_v1"
    cache = _read_json(
        REPO_ROOT
        / "cache/csgnn/molpcba_current_v1_k4_r6/structural_cache.sqlite3.manifest.json"
    )
    structural_totals = {
        "hop_pairs": 101719726,
        "cycle_tokens": 1361715,
        "node_cycle_incidences": 7787701,
    }
    variants: dict[str, Any] = {}
    for variant in ("hop_gine_geodesic", "full_csgnn_geodesic_cc"):
        costs = [_read_json(root / variant / f"seed_{seed}" / "cost_report.json") for seed in range(3)]
        variants[variant] = {
            "mean_epoch_wall_time_sec": _summary(
                [float(cost["mean_epoch_wall_time_sec"]) for cost in costs]
            ),
            "pooled_epoch_wall_time_sec": _summary(
                [
                    float(value)
                    for cost in costs
                    for value in cost["epoch_wall_time_sec"]
                ]
            ),
            "peak_gpu_memory_bytes_max": max(
                int(cost["peak_gpu_memory_bytes"]) for cost in costs
            ),
            "test_wall_time_sec": _summary(
                [float(cost["test_wall_time_sec"]) for cost in costs]
            ),
            "training_wall_time_sec": _summary(
                [float(cost["training_wall_time_sec"]) for cost in costs]
            ),
            "total_wall_time_sec": _summary(
                [float(cost["total_wall_time_sec"]) for cost in costs]
            ),
            "total_wall_time_sec_sum": sum(
                float(cost["total_wall_time_sec"]) for cost in costs
            ),
        }
    return {
        "cache_manifest_path": (
            "cache/csgnn/molpcba_current_v1_k4_r6/structural_cache.sqlite3.manifest.json"
        ),
        "preprocessing_wall_time_sec": float(cache["build_wall_time_sec"]),
        "cache_size_bytes": int(cache["cache_size_bytes"]),
        **structural_totals,
        "variants": variants,
        "measurement_note": (
            "observational end-to-end wall times; the shared GPU had intermittent external "
            "contention during the completed runs"
        ),
    }


def _control_values() -> dict[str, list[float]]:
    old = _read_json(CONTROL_ROOT / "control_validation_summary.json")
    return {
        "base_gine": [
            float(row["reference_validation_mae"])
            for row in old["base_vs_c"]["per_seed"]
        ],
        "cc_witness_gine": [
            float(row["treatment_validation_mae"])
            for row in old["base_vs_c"]["per_seed"]
        ],
        "full_shuffled_incidence": [
            float(row["treatment_validation_mae"])
            for row in old["full_vs_shuffled"]["per_seed"]
        ],
    }


def _absolute_rows(final_all_cycle: Mapping[str, Any]) -> list[dict[str, Any]]:
    zinc_validation = _read_json(RECOVERY_ROOT / "ten_seed_validation_summary.json")
    zinc_test = _read_json(RECOVERY_ROOT / "ten_seed_test_summary.json")
    p_validation = [
        float(row["p_validation_mae"]) for row in zinc_validation["primary_per_seed"]
    ]
    full_validation = [
        float(row["full_validation_mae"]) for row in zinc_validation["primary_per_seed"]
    ]
    controls = _control_values()
    all_validation = [
        float(row["all_cycle_validation_mae"])
        for row in final_all_cycle["validation"]["per_seed"]
    ]
    all_test = [float(row["all_cycle_test_mae"]) for row in final_all_cycle["test"]["per_seed"]]
    parameters = {
        "base_gine": _parameters(RECOVERY_ROOT, "base_gine", 0, "base_gine"),
        "hop_gine_geodesic": _parameters(
            RECOVERY_ROOT, "hop_gine_geodesic", 0, "hop_gine_geodesic"
        ),
        "cc_witness_gine": _parameters(
            RECOVERY_ROOT, "cc_witness_gine", 0, "cc_witness_gine"
        ),
        "full_csgnn_geodesic_cc": _parameters(
            RECOVERY_ROOT, "full_csgnn_geodesic_cc", 0, "full_csgnn_geodesic_cc"
        ),
    }
    rows = [
        {
            "dataset": "ZINC-12K",
            "variant": "base_gine",
            "display": "Base/E",
            "seeds": 5,
            "validation": _summary(controls["base_gine"]),
            "test": None,
            "test_status": "not_evaluated",
            "parameters": parameters["base_gine"],
            "cost": _epoch_cost(
                RECOVERY_ROOT, "base_gine", range(3)
            ),
        },
        {
            "dataset": "ZINC-12K",
            "variant": "hop_gine_geodesic",
            "display": "CSGNN-P",
            "seeds": 10,
            "validation": _summary(p_validation),
            "test": zinc_test["p_test_mae"],
            "test_status": "one_time_complete",
            "parameters": parameters["hop_gine_geodesic"],
            "cost": _epoch_cost(RECOVERY_ROOT, "hop_gine_geodesic", range(10)),
        },
        {
            "dataset": "ZINC-12K",
            "variant": "cc_witness_gine",
            "display": "CSGNN-C (edge-cycle)",
            "seeds": 5,
            "validation": _summary(controls["cc_witness_gine"]),
            "test": None,
            "test_status": "not_evaluated",
            "parameters": parameters["cc_witness_gine"],
            "cost": _epoch_cost(
                RECOVERY_ROOT, "cc_witness_gine", range(3)
            ),
        },
        {
            "dataset": "ZINC-12K",
            "variant": "full_csgnn_geodesic_cc",
            "display": "CSGNN-Full",
            "seeds": 10,
            "validation": _summary(full_validation),
            "test": zinc_test["full_test_mae"],
            "test_status": "one_time_complete",
            "parameters": parameters["full_csgnn_geodesic_cc"],
            "cost": _epoch_cost(
                RECOVERY_ROOT, "full_csgnn_geodesic_cc", range(10)
            ),
        },
        {
            "dataset": "ZINC-12K",
            "variant": "full_shuffled_incidence",
            "display": "Full-Shuffled",
            "seeds": 5,
            "validation": _summary(controls["full_shuffled_incidence"]),
            "test": None,
            "test_status": "not_evaluated",
            "parameters": parameters["full_csgnn_geodesic_cc"],
            "cost": _epoch_cost(
                CONTROL_ROOT, "full_shuffled_incidence", range(5)
            ),
        },
        {
            "dataset": "ZINC-12K",
            "variant": VARIANT,
            "display": "Full-All-Cycle",
            "seeds": 5,
            "validation": _summary(all_validation),
            "test": _summary(all_test),
            "test_status": "one_time_complete",
            "parameters": parameters["full_csgnn_geodesic_cc"],
            "cost": {
                **_epoch_cost(CONTROL_ROOT, VARIANT, range(3)),
                "extension_seed_cost": _epoch_cost(
                    REPO_ROOT / "results/zinc/all_cycle_extension_v1_k4_r6",
                    VARIANT,
                    (3, 4),
                ),
            },
        },
    ]
    molpcba = _read_json(
        REPO_ROOT / "results/molpcba/current_p_full_v1/three_seed_paired_summary.json"
    )
    for label, key in (("MolPCBA-P", "p"), ("MolPCBA-Full", "full")):
        rows.append(
            {
                "dataset": "ogbg-molpcba",
                "variant": molpcba["variants"]["P" if key == "p" else "Full"],
                "display": label,
                "seeds": 3,
                "validation": _summary(
                    [float(row[f"{key}_validation_ap"]) for row in molpcba["per_seed"]]
                ),
                "test": _summary(
                    [float(row[f"{key}_test_ap"]) for row in molpcba["per_seed"]]
                ),
                "test_status": "one_time_complete",
                "parameters": None,
                "cost": _molpcba_cost()["variants"][
                    molpcba["variants"]["P" if key == "p" else "Full"]
                ],
            }
        )
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fields = [
        "dataset",
        "variant",
        "display",
        "seeds",
        "validation_mean",
        "validation_sample_std",
        "test_mean",
        "test_sample_std",
        "test_status",
        "parameters",
        "mean_epoch_wall_time_sec",
        "peak_gpu_memory_bytes",
    ]
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            cost = row.get("cost") or {}
            epoch = cost.get("epoch_wall_time_sec") or cost.get(
                "pooled_epoch_wall_time_sec"
            ) or cost.get("mean_epoch_wall_time_sec") or {}
            writer.writerow(
                {
                    "dataset": row["dataset"],
                    "variant": row["variant"],
                    "display": row["display"],
                    "seeds": row["seeds"],
                    "validation_mean": row["validation"]["mean"],
                    "validation_sample_std": row["validation"]["sample_std"],
                    "test_mean": row["test"]["mean"] if row.get("test") else "",
                    "test_sample_std": (
                        row["test"]["sample_std"] if row.get("test") else ""
                    ),
                    "test_status": row["test_status"],
                    "parameters": row.get("parameters") or "",
                    "mean_epoch_wall_time_sec": epoch.get("mean"),
                    "peak_gpu_memory_bytes": cost.get("peak_gpu_memory_bytes_max"),
                }
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def aggregate_final() -> dict[str, Any]:
    protocol = load_protocol()
    frozen_path = REPO_ROOT / protocol["zinc"]["frozen_five_seed_validation_summary"]
    frozen = _read_json(frozen_path)
    full_test = {
        int(row["seed"]): row
        for row in _read_json(RECOVERY_ROOT / "ten_seed_test_summary.json")["per_seed"]
    }
    test_rows: list[dict[str, Any]] = []
    completion_ids: list[str] = []
    for seed in ALL_SEEDS:
        verify_test(seed)
        run_dir, _, _ = _run_dirs(seed)
        result = _read_json(run_dir / "test_result.json")
        completion = _read_json(run_dir / "test_completion.json")
        all_value = float(result["test_mae"])
        reference = float(full_test[seed]["full_test_mae"])
        test_rows.append(
            {
                "seed": seed,
                "full_test_mae": reference,
                "all_cycle_test_mae": all_value,
                "delta_all_cycle_minus_full": all_value - reference,
                "all_cycle_test_completion_identity_sha256": completion[
                    "test_completion_identity_sha256"
                ],
            }
        )
        completion_ids.append(completion["test_completion_identity_sha256"])
    validation_deltas = [
        float(row["delta_all_cycle_minus_full"]) for row in frozen["per_seed"]
    ]
    test_deltas = [float(row["delta_all_cycle_minus_full"]) for row in test_rows]
    all_cycle = {
        "protocol_path": PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": _protocol_sha(),
        "frozen_validation_summary_path": str(frozen_path.relative_to(REPO_ROOT)),
        "frozen_validation_summary_sha256": file_sha256_v3(frozen_path),
        "validation": {
            "per_seed": frozen["per_seed"],
            "paired_summary": _paired(validation_deltas),
        },
        "test": {
            "per_seed": test_rows,
            "full_test_mae": _summary([row["full_test_mae"] for row in test_rows]),
            "all_cycle_test_mae": _summary(
                [row["all_cycle_test_mae"] for row in test_rows]
            ),
            "paired_summary": _paired(test_deltas),
            "completion_identities": completion_ids,
            "test_evaluation_count_per_run": 1,
        },
        "cost": {
            "full": {
                "train": _epoch_cost(
                    RECOVERY_ROOT, "full_csgnn_geodesic_cc", ALL_SEEDS
                ),
                "test": _test_cost(
                    RECOVERY_ROOT, "full_csgnn_geodesic_cc", ALL_SEEDS
                ),
                "structure": _accepted_cache_cost(),
            },
            "all_cycle": {
                "train_existing": _epoch_cost(CONTROL_ROOT, VARIANT, EXISTING_SEEDS),
                "train_extension": _epoch_cost(
                    REPO_ROOT / protocol["zinc"]["extension_result_root"],
                    VARIANT,
                    (3, 4),
                ),
                "test": {
                    **_test_cost(CONTROL_ROOT, VARIANT, EXISTING_SEEDS),
                    "extension": _test_cost(
                        REPO_ROOT / protocol["zinc"]["extension_result_root"],
                        VARIANT,
                        (3, 4),
                    ),
                },
                "structure": _all_cycle_cache_cost(),
            },
            "claim_interpretation": (
                "Report witness selection and inductive bias. Efficiency superiority is not "
                "claimed unless the matched observed costs support it."
            ),
        },
        "all_original_bonds_retained": True,
        "test_metrics_used_for_validation_decision": False,
    }
    final_path = REPO_ROOT / protocol["zinc"]["final_five_seed_summary"]
    all_cycle["aggregation_identity_sha256"] = sha256_payload(all_cycle)
    atomic_json_write_v3(final_path, all_cycle)
    absolute_rows = _absolute_rows(all_cycle)
    absolute = {
        "controlled_variant_absolute_statistics_schema_version": 1,
        "source_commit": git_value_v3("rev-parse", "HEAD"),
        "source_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
        "rows": absolute_rows,
        "metric_directions": {
            "ZINC-12K_MAE": "lower_is_better",
            "ogbg-molpcba_AP": "higher_is_better",
        },
        "test_values_are_null_when_not_evaluated": True,
    }
    atomic_json_write_v3(ABSOLUTE_JSON, absolute)
    _write_csv(ABSOLUTE_CSV, absolute_rows)
    molhiv = _read_json(
        REPO_ROOT / "results/molhiv/current_p_full_v1/five_seed_paired_summary.json"
    )
    molpcba = _read_json(
        REPO_ROOT / "results/molpcba/current_p_full_v1/three_seed_paired_summary.json"
    )
    data = {
        "csgnn_experiment_data_completion_schema_version": 1,
        "source_commit": git_value_v3("rev-parse", "HEAD"),
        "source_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
        "zinc_all_cycle_five_seed": all_cycle,
        "absolute_statistics_path": str(ABSOLUTE_JSON.relative_to(REPO_ROOT)),
        "absolute_statistics_csv_path": str(ABSOLUTE_CSV.relative_to(REPO_ROOT)),
        "molhiv_summary_path": "results/molhiv/current_p_full_v1/five_seed_paired_summary.json",
        "molhiv_summary_sha256": file_sha256_v3(
            REPO_ROOT / "results/molhiv/current_p_full_v1/five_seed_paired_summary.json"
        ),
        "molhiv": molhiv,
        "molpcba_summary_path": (
            "results/molpcba/current_p_full_v1/three_seed_paired_summary.json"
        ),
        "molpcba_summary_sha256": file_sha256_v3(
            REPO_ROOT
            / "results/molpcba/current_p_full_v1/three_seed_paired_summary.json"
        ),
        "molpcba": molpcba,
        "molpcba_cost": _molpcba_cost(),
        "blocked_experiments": [
            {
                "name": "external_near_neighbor_baselines",
                "status": "blocked_not_run",
                "reason": (
                    "No runnable SPD-KGNN, SP-MPNN, full KP-GNN, d-DRFWL(2), "
                    "Message Detouring, CycleNet, or GEFL implementation and frozen fair "
                    "protocol exists in this repository."
                ),
                "predictive_result_invented": False,
            },
            {
                "name": "parameter_matched_P_wide",
                "status": "blocked_not_run",
                "reason": (
                    "The existing parameter_matched_base_gine is a local Base control, not "
                    "a wider P model. A true P-wide run requires a new neural model definition."
                ),
                "predictive_result_invented": False,
            },
            {
                "name": "historical_ZINC_0.0226_uncertainty",
                "status": "blocked_untraceable",
                "reason": (
                    "0.0226 appears only in historical snippets and has no recoverable frozen "
                    "multi-seed evaluation protocol."
                ),
            },
            {
                "name": "historical_MolHIV_82.22_uncertainty",
                "status": "blocked_untraceable",
                "reason": (
                    "82.22 has no traceable raw run, checkpoint, split, config, and seed "
                    "provenance in the repository."
                ),
            },
        ],
        "test_files_read": True,
        "test_metrics_used": True,
        "test_metrics_used_for_validation_decision": False,
    }
    data["aggregation_identity_sha256"] = sha256_payload(data)
    atomic_json_write_v3(FINAL_DATA, data)
    return {
        "status": "complete",
        "all_cycle_summary": str(final_path),
        "absolute_json": str(ABSOLUTE_JSON),
        "absolute_csv": str(ABSOLUTE_CSV),
        "final_data": str(FINAL_DATA),
        "all_cycle_validation": all_cycle["validation"]["paired_summary"],
        "all_cycle_test": all_cycle["test"]["paired_summary"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CSGNN experiment/data-only aggregation")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze-all-cycle-validation", action="store_true")
    modes.add_argument("--aggregate-final", action="store_true")
    args = parser.parse_args()
    try:
        report = freeze_validation() if args.freeze_all_cycle_validation else aggregate_final()
    except Exception as exc:
        traceback.print_exc()
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
