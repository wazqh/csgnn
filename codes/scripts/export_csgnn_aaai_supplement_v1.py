#!/usr/bin/env python3
"""Export the immutable current-realization CSGNN evidence for the AAAI supplement.

The exporter reads accepted summaries and completion/checkpoint manifests.  It never
opens a model checkpoint and never mutates an experiment, checkpoint, cache, or log
root.  The only writes are the generated files below ``supplementary/aaai``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "supplementary" / "aaai"
DATA = OUT / "data"
EXPORTER = Path("codes/scripts/export_csgnn_aaai_supplement_v1.py")
EVIDENCE_SOURCE_COMMIT = "900f24c40cf2000932fc1e401ac78d63f2425f61"
EVIDENCE_SOURCE_TREE = "2bc0b344aecaf1afaf28222629a8dd5811843681"

ZINC_PRIMARY_VALIDATION = Path(
    "results/zinc/scientific_recovery_v1_k4_r6/ten_seed_validation_summary.json"
)
ZINC_PRIMARY_TEST = Path(
    "results/zinc/scientific_recovery_v1_k4_r6/ten_seed_test_summary.json"
)
ZINC_CONTROLS = Path(
    "results/zinc/scientific_followup_v1_k4_r6/control_validation_summary.json"
)
ZINC_ALL_CYCLE = Path(
    "results/zinc/all_cycle_extension_v1_k4_r6/"
    "five_seed_validation_test_cost_summary.json"
)
MOLHIV_SUMMARY = Path("results/molhiv/current_p_full_v1/five_seed_paired_summary.json")
MOLHIV_SANITY = Path("results/paper/molhiv_sanity_check.json")
MOLPCBA_SUMMARY = Path(
    "results/molpcba/current_p_full_v1/three_seed_paired_summary.json"
)
MOLPCBA_CACHE_MANIFEST = Path(
    "cache/csgnn/molpcba_current_v1_k4_r6/structural_cache.sqlite3.manifest.json"
)
MOLPCBA_CACHE = Path(
    "cache/csgnn/molpcba_current_v1_k4_r6/structural_cache.sqlite3"
)
MOLPCBA_CPU = Path("results/paper/molpcba_cpu_parsing.json")
MOLPCBA_SMOKE = Path("results/paper/molpcba_gpu_smoke.json")
MOLPCBA_SCALABILITY = Path("results/paper/molpcba_scalability.json")
DETERMINISTIC_METHODS = Path(
    "results/csgnn/deterministic_cswl_v1/accepted/method_summary.csv"
)
DETERMINISTIC_GATE = Path(
    "results/csgnn/deterministic_cswl_v1/accepted/deterministic_cswl_gate.json"
)
THEORY_ALIGNMENT = Path(
    "results/scientific_followup_v1/theory_alignment_prism_k33_v1.json"
)
SYNTHETIC_EXP = Path(
    "results/synthetic_full/"
    "EXP_EXP_CSGNN_k3_radius3_seeds0-1-2-3-4_full_summary.csv"
)
SYNTHETIC_GRAPH8C = Path(
    "results/synthetic_full/"
    "GRAPH8C_graph8cpg6_CSGNN_k3_radius3_seeds0-1-2-3-4_full_summary.csv"
)

P = "hop_gine_geodesic"
FULL = "full_csgnn_geodesic_cc"
BASE = "base_gine"
CYCLE = "cc_witness_gine"
SHUFFLED = "full_shuffled_incidence"
ALL_CYCLE = "full_all_bounded_cycles"

PRESENTATION = {
    P: "P",
    FULL: "Full",
    BASE: "E",
    CYCLE: "C",
    SHUFFLED: "Full-Shuffled",
    ALL_CYCLE: "Full-All-Cycle",
    "corrected_path_cem_K3": "P",
    "corrected_full_cem_K3_R6": "Full",
}

PARAMETERS = {
    BASE: 72_705,
    P: 273_165,
    CYCLE: 305_669,
    FULL: 506_129,
    SHUFFLED: 506_129,
    ALL_CYCLE: 506_129,
}

INVENTORY_FIELDS = [
    "run_key",
    "dataset",
    "comparison",
    "split",
    "seed",
    "variant",
    "presentation",
    "metric",
    "metric_direction",
    "metric_value",
    "paired_delta_treatment_minus_reference",
    "completion_state",
    "completion_record",
    "best_checkpoint",
    "best_checkpoint_sha256",
    "checkpoint_identity",
    "run_identity",
    "best_epoch",
    "completed_epochs",
    "test_evaluated_once",
    "test_once_evidence",
    "protocol_path",
    "protocol_sha256",
    "source_commit",
    "source_tree",
]


class ExportError(RuntimeError):
    pass


def rel(path: Path) -> str:
    return path.as_posix()


def absolute(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def require_file(path: Path) -> Path:
    target = absolute(path)
    if not target.is_file():
        raise ExportError(f"required file is absent: {rel(path)}")
    return target


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(require_file(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with require_file(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True).encode("utf-8")
        + b"\n"
    )


def write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def write_json(path: Path, value: Any) -> None:
    write_bytes(path, json_bytes(value))


def git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def mean_sd(values: Iterable[float]) -> dict[str, Any]:
    numbers = [float(value) for value in values]
    return {
        "count": len(numbers),
        "mean": statistics.fmean(numbers),
        "sample_std": statistics.stdev(numbers) if len(numbers) > 1 else 0.0,
        "median": statistics.median(numbers),
        "minimum": min(numbers),
        "maximum": max(numbers),
    }


def assert_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12):
        raise ExportError(f"{label}: {actual!r} != {expected!r}")


def first_existing(*paths: Path) -> Path:
    for path in paths:
        if absolute(path).is_file():
            return path
    raise ExportError("none of the required alternatives exists: " + ", ".join(map(rel, paths)))


def zinc_run_dir(variant: str, seed: int) -> Path:
    recovery = Path("results/zinc/scientific_recovery_v1_k4_r6")
    followup = Path("results/zinc/scientific_followup_v1_k4_r6")
    extension = Path("results/zinc/all_cycle_extension_v1_k4_r6")
    if variant in (P, FULL):
        return recovery / variant / f"seed_{seed}"
    if variant in (BASE, CYCLE):
        return (recovery if seed <= 2 else followup) / variant / f"seed_{seed}"
    if variant == SHUFFLED:
        return followup / variant / f"seed_{seed}"
    if variant == ALL_CYCLE:
        return (followup if seed <= 2 else extension) / variant / f"seed_{seed}"
    raise ExportError(f"unknown ZINC variant: {variant}")


def zinc_completion(run_dir: Path, split: str) -> Path:
    if split == "validation":
        return first_existing(
            run_dir / "validation_completion.json",
            run_dir / "run_completion.json",
        )
    if split == "test":
        return first_existing(
            run_dir / "test_completion.json",
            run_dir / "run_completion.json",
        )
    raise ExportError(f"unknown split: {split}")


def manifest_checkpoint_path(manifest: dict[str, Any]) -> Path:
    checkpoint_dir = Path(str(manifest["checkpoint_dir"]))
    return checkpoint_dir / "best.pt"


def zinc_record(
    *,
    variant: str,
    seed: int,
    split: str,
    comparison: str,
    value: float,
    delta: float | None,
    all_tested: bool,
    source_files: set[Path],
) -> dict[str, Any]:
    run_dir = zinc_run_dir(variant, seed)
    completion_path = zinc_completion(run_dir, split)
    manifest_path = run_dir / "best_checkpoint_manifest.json"
    identity_path = run_dir / "identity_manifest.json"
    history_path = run_dir / "epoch_history.csv"
    completion = load_json(completion_path)
    manifest = load_json(manifest_path)
    identity = load_json(identity_path)["run_identity"]
    with require_file(history_path).open(newline="", encoding="utf-8") as handle:
        completed_epochs = sum(1 for _ in csv.DictReader(handle))
    receipt_path = run_dir / "test_once_receipt.json"
    if all_tested and not absolute(receipt_path).is_file():
        raise ExportError(f"test-once receipt absent: {rel(receipt_path)}")
    status = str(completion.get("status", ""))
    if status not in {"ok", "completed"}:
        raise ExportError(f"non-complete ZINC state in {rel(completion_path)}: {status}")
    best_checkpoint = manifest_checkpoint_path(manifest)
    require_file(best_checkpoint)
    checkpoint_sha = str(manifest["best_checkpoint_sha256"])
    if sha256_file(best_checkpoint) != checkpoint_sha:
        raise ExportError(f"best checkpoint SHA mismatch: {rel(best_checkpoint)}")
    completion_value = completion.get(
        "validation_mae",
        completion.get("best_validation_mae"),
    )
    if split == "validation" and completion_value is not None:
        assert_close(float(completion_value), value, f"validation value {variant} seed {seed}")
    test_count = completion.get("test_evaluation_count")
    if split == "test" and test_count is not None and int(test_count) != 1:
        raise ExportError(f"test count is not one: {rel(completion_path)}")
    source_files.update(
        {
            completion_path,
            manifest_path,
            identity_path,
            history_path,
            best_checkpoint,
        }
    )
    if all_tested:
        source_files.add(receipt_path)
    return {
        "run_key": f"zinc/{variant}/seed_{seed}",
        "dataset": "ZINC-12K",
        "comparison": comparison,
        "split": split,
        "seed": seed,
        "variant": variant,
        "presentation": PRESENTATION[variant],
        "metric": "MAE",
        "metric_direction": "lower_is_better",
        "metric_value": float(value),
        "paired_delta_treatment_minus_reference": delta,
        "completion_state": "complete_test_once" if all_tested else "complete_validation_only",
        "completion_record": rel(completion_path),
        "best_checkpoint": rel(best_checkpoint),
        "best_checkpoint_sha256": checkpoint_sha,
        "checkpoint_identity": str(manifest["checkpoint_identity_sha256"]),
        "run_identity": str(manifest["run_identity_sha256"]),
        "best_epoch": int(manifest["best_epoch"]),
        "completed_epochs": completed_epochs,
        "test_evaluated_once": all_tested,
        "test_once_evidence": rel(receipt_path) if all_tested else "",
        "protocol_path": str(identity["protocol_path"]),
        "protocol_sha256": str(identity["protocol_sha256"]),
        "source_commit": str(identity["implementation_commit"]),
        "source_tree": str(identity["implementation_tree"]),
    }


def discover_one(pattern: str) -> Path:
    matches = sorted(ROOT.glob(pattern))
    if len(matches) != 1:
        raise ExportError(f"expected one match for {pattern!r}, found {len(matches)}")
    return matches[0].relative_to(ROOT)


def molhiv_record(
    *,
    run: dict[str, Any],
    split: str,
    delta: float | None,
    source_files: set[Path],
) -> dict[str, Any]:
    presentation = str(run["presentation"])
    canonical = "corrected_path_cem" if presentation == "P" else "corrected_full_cem"
    seed = int(run["seed"])
    finalization_path = discover_one(
        "results/molhiv/current_p_full_v1/checkpoints/checkpoint_schema_v2/"
        f"{canonical}/*/seed_{seed}/finalization.json"
    )
    finalization = load_json(finalization_path)
    row = finalization["final_run_row"]
    if str(row["completion_status"]) != "completed":
        raise ExportError(f"MolHIV run not completed: {rel(finalization_path)}")
    if int(finalization["test_evaluations"]) != 1:
        raise ExportError(f"MolHIV test count is not one: {rel(finalization_path)}")
    checkpoint = finalization_path.parent / "best.pt"
    require_file(checkpoint)
    checkpoint_sha = str(finalization["best_checkpoint_sha256"])
    if sha256_file(checkpoint) != checkpoint_sha:
        raise ExportError(f"MolHIV checkpoint SHA mismatch: {rel(checkpoint)}")
    value = float(run[f"{split}_rocauc"])
    recorded = float(finalization["best_valid"] if split == "validation" else finalization["test_value"])
    assert_close(recorded, value, f"MolHIV {presentation} seed {seed} {split}")
    source_files.update({finalization_path, checkpoint})
    return {
        "run_key": f"molhiv/{presentation.lower()}/seed_{seed}",
        "dataset": "ogbg-molhiv",
        "comparison": "P vs Full",
        "split": split,
        "seed": seed,
        "variant": str(run["variant"]),
        "presentation": presentation,
        "metric": "ROC-AUC",
        "metric_direction": "higher_is_better",
        "metric_value": value,
        "paired_delta_treatment_minus_reference": delta,
        "completion_state": "complete_test_once",
        "completion_record": rel(finalization_path),
        "best_checkpoint": rel(checkpoint),
        "best_checkpoint_sha256": checkpoint_sha,
        "checkpoint_identity": str(row["model_identity_hash"]),
        "run_identity": str(finalization["run_identity_hash"]),
        "best_epoch": int(finalization["best_epoch"]),
        "completed_epochs": int(row["epochs_run"]),
        "test_evaluated_once": True,
        "test_once_evidence": rel(finalization_path),
        "protocol_path": str(row["scientific_protocol_path"]),
        "protocol_sha256": str(row["scientific_protocol_sha256"]),
        "source_commit": str(row["source_git_commit"]),
        "source_tree": str(row["source_git_tree"]),
    }


def molpcba_record(
    *,
    variant: str,
    seed: int,
    split: str,
    value: float,
    delta: float | None,
    source_files: set[Path],
) -> dict[str, Any]:
    run_dir = Path("results/molpcba/current_p_full_v1") / variant / f"seed_{seed}"
    completion_path = run_dir / "run_completion.json"
    receipt_path = run_dir / "test_once_receipt.json"
    completion = load_json(completion_path)
    if str(completion["status"]) != "completed":
        raise ExportError(f"MolPCBA run not completed: {rel(completion_path)}")
    if int(completion["test_evaluation_count"]) != 1:
        raise ExportError(f"MolPCBA test count is not one: {rel(completion_path)}")
    require_file(receipt_path)
    checkpoint = (
        Path("checkpoints/molpcba/current_p_full_v1")
        / variant
        / f"seed_{seed}"
        / "best.pt"
    )
    require_file(checkpoint)
    checkpoint_sha = str(completion["best_checkpoint_sha256"])
    if sha256_file(checkpoint) != checkpoint_sha:
        raise ExportError(f"MolPCBA checkpoint SHA mismatch: {rel(checkpoint)}")
    recorded = completion["best_validation_ap"] if split == "validation" else completion["test_ap"]
    assert_close(float(recorded), value, f"MolPCBA {variant} seed {seed} {split}")
    source_files.update({completion_path, receipt_path, checkpoint})
    return {
        "run_key": f"molpcba/{variant}/seed_{seed}",
        "dataset": "ogbg-molpcba",
        "comparison": "P vs Full",
        "split": split,
        "seed": seed,
        "variant": variant,
        "presentation": PRESENTATION[variant],
        "metric": "AP",
        "metric_direction": "higher_is_better",
        "metric_value": float(value),
        "paired_delta_treatment_minus_reference": delta,
        "completion_state": "complete_test_once",
        "completion_record": rel(completion_path),
        "best_checkpoint": rel(checkpoint),
        "best_checkpoint_sha256": checkpoint_sha,
        "checkpoint_identity": str(completion["checkpoint_identity_sha256"]),
        "run_identity": str(completion["run_identity_sha256"]),
        "best_epoch": int(completion["best_epoch"]),
        "completed_epochs": int(completion["completed_epochs"]),
        "test_evaluated_once": True,
        "test_once_evidence": rel(receipt_path),
        "protocol_path": str(completion["protocol_path"]),
        "protocol_sha256": str(completion["protocol_sha256"]),
        "source_commit": str(completion["source_commit"]),
        "source_tree": str(completion["source_tree"]),
    }


def read_csv_row(path: Path) -> dict[str, str]:
    with require_file(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ExportError(f"expected one summary row in {rel(path)}")
    return rows[0]


def molpcba_structure_counts() -> dict[str, int]:
    uri = "file:" + str(require_file(MOLPCBA_CACHE)) + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        row = connection.execute(
            """
            SELECT
              count(*),
              sum(cast(json_extract(
                artifact_json, '$.statistics.num_total_hop_support_pairs'
              ) AS integer)),
              sum(cast(json_extract(
                artifact_json, '$.statistics.num_cycles'
              ) AS integer)),
              sum(cast(json_extract(
                artifact_json, '$.statistics.num_raw_cycle_node_incidences'
              ) AS integer))
            FROM artifacts
            """
        ).fetchone()
    finally:
        connection.close()
    result = {
        "graph_count": int(row[0]),
        "hop_pairs": int(row[1]),
        "cycle_tokens": int(row[2]),
        "node_cycle_incidences": int(row[3]),
    }
    expected = {
        "graph_count": 437_929,
        "hop_pairs": 101_719_726,
        "cycle_tokens": 1_361_715,
        "node_cycle_incidences": 7_787_701,
    }
    if result != expected:
        raise ExportError(f"MolPCBA structural totals changed: {result!r}")
    return result


def pooled_zinc_cost(variant: str, seeds: Iterable[int]) -> dict[str, Any]:
    epoch_times: list[float] = []
    training_times: list[float] = []
    peak_gpu: list[int] = []
    paths: list[str] = []
    for seed in seeds:
        run_dir = zinc_run_dir(variant, seed)
        history_path = run_dir / "epoch_history.csv"
        cost_path = run_dir / "cost_report.json"
        with require_file(history_path).open(newline="", encoding="utf-8") as handle:
            epoch_times.extend(
                float(row["epoch_wall_time_sec"]) for row in csv.DictReader(handle)
            )
        cost = load_json(cost_path)
        training_times.append(float(cost["training_wall_time_sec"]))
        peak = cost.get(
            "peak_gpu_memory_bytes_or_null",
            cost.get("peak_gpu_memory_bytes"),
        )
        if peak is not None:
            peak_gpu.append(int(peak))
        paths.extend([rel(history_path), rel(cost_path)])
    return {
        "measurement": "observational shared-GPU telemetry",
        "seeds": list(seeds),
        "epoch_wall_time_sec": mean_sd(epoch_times),
        "training_wall_time_sec": mean_sd(training_times),
        "peak_gpu_memory_bytes_max": max(peak_gpu),
        "provenance_paths": paths,
    }


def molpcba_cost(variant: str) -> dict[str, Any]:
    costs = [
        load_json(
            Path("results/molpcba/current_p_full_v1")
            / variant
            / f"seed_{seed}"
            / "cost_report.json"
        )
        for seed in range(3)
    ]
    epoch_times = [
        float(value) for cost in costs for value in cost["epoch_wall_time_sec"]
    ]
    return {
        "measurement": "observational shared-GPU telemetry",
        "seeds": [0, 1, 2],
        "mean_of_per_run_mean_epoch_wall_time_sec": statistics.fmean(
            float(cost["mean_epoch_wall_time_sec"]) for cost in costs
        ),
        "pooled_epoch_wall_time_sec": mean_sd(epoch_times),
        "test_wall_time_sec": mean_sd(
            float(cost["test_wall_time_sec"]) for cost in costs
        ),
        "total_wall_time_sec": {
            **mean_sd(float(cost["total_wall_time_sec"]) for cost in costs),
            "sum": sum(float(cost["total_wall_time_sec"]) for cost in costs),
        },
        "peak_gpu_memory_bytes_max": max(
            int(cost["peak_gpu_memory_bytes"]) for cost in costs
        ),
        "provenance_paths": [
            rel(
                Path("results/molpcba/current_p_full_v1")
                / variant
                / f"seed_{seed}"
                / "cost_report.json"
            )
            for seed in range(3)
        ],
    }


def molhiv_cost(presentation: str) -> dict[str, Any]:
    canonical = "corrected_path_cem" if presentation == "P" else "corrected_full_cem"
    rows = []
    paths = []
    for seed in range(5):
        path = discover_one(
            "results/molhiv/current_p_full_v1/checkpoints/checkpoint_schema_v2/"
            f"{canonical}/*/seed_{seed}/finalization.json"
        )
        finalization = load_json(path)
        rows.append(finalization["final_run_row"])
        paths.append(rel(path))
    return {
        "measurement": "observational shared-GPU telemetry",
        "seeds": list(range(5)),
        "parameters": int(rows[0]["total_trainable_params"]),
        "mean_epoch_wall_time_sec": mean_sd(
            float(row["train_time_sec"]) / int(row["epochs_run"]) for row in rows
        ),
        "total_wall_time_sec": mean_sd(float(row["total_wall_time_sec"]) for row in rows),
        "peak_gpu_memory_mb_max": max(float(row["peak_gpu_mem_mb"]) for row in rows),
        "provenance_paths": paths,
    }


def selected_deterministic_rows() -> list[dict[str, Any]]:
    with require_file(DETERMINISTIC_METHODS).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result = []
    for dataset, method, k, radius in [
        ("EXP", "one_wl", 4, 0),
        ("EXP", "shortest_path_khop", 4, 0),
        ("EXP", "full_stratified_cp_cc_witness", 4, 6),
        ("Graph8c", "one_wl", 4, 0),
        ("Graph8c", "shortest_path_khop", 4, 0),
        ("Graph8c", "full_stratified_cp_cc_witness", 4, 6),
        ("SR25", "one_wl", 4, 0),
        ("SR25", "shortest_path_khop", 4, 0),
        ("SR25", "full_stratified_cp_cc_witness", 4, 6),
    ]:
        matches = [
            row
            for row in rows
            if row["dataset_id"] == dataset
            and row["method"] == method
            and int(row["K"]) == k
            and int(row["R"]) == radius
        ]
        if len(matches) != 1:
            raise ExportError(
                f"deterministic row missing/ambiguous: {dataset} {method} K={k} R={radius}"
            )
        row = matches[0]
        result.append(
            {
                "dataset": dataset,
                "method": method,
                "K": k,
                "R": radius,
                "graph_count": int(row["graph_count"]),
                "colliding_nonisomorphic_pair_count": int(
                    row["colliding_nonisomorphic_pair_count"]
                ),
                "cycle_witness_count": int(row["cycle_witness_count"]),
                "node_cycle_incidence_count": int(row["node_cycle_incidence_count"]),
            }
        )
    return result


def latex_number(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def latex_mean_sd(summary: dict[str, Any], digits: int = 4) -> str:
    return (
        f"{latex_number(summary['mean'], digits)} "
        f"$\\mathbin{{\\pm}}$ {latex_number(summary['sample_std'], digits)}"
    )


def latex_tables(summary: dict[str, Any]) -> str:
    z = summary["results"]["zinc"]
    mh = summary["results"]["molhiv"]
    mp = summary["results"]["molpcba"]
    costs = summary["costs"]
    lines = [
        "% Generated by export_csgnn_aaai_supplement_v1.py. Do not edit.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Current-realization molecular results. Values are mean $\\mathbin{\\pm}$ sample standard deviation.}",
        "\\label{tab:current-molecular}",
        "\\small",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Dataset & Variant & Seeds & Validation & Test \\\\",
        "\\midrule",
    ]
    molecular_rows = [
        ("ZINC-12K", "P", 10, z["absolute"]["P"]["validation"], z["absolute"]["P"]["test"]),
        ("ZINC-12K", "Full", 10, z["absolute"]["Full"]["validation"], z["absolute"]["Full"]["test"]),
        ("ogbg-molhiv", "P", 5, mh["absolute"]["P"]["validation"], mh["absolute"]["P"]["test"]),
        ("ogbg-molhiv", "Full", 5, mh["absolute"]["Full"]["validation"], mh["absolute"]["Full"]["test"]),
        ("ogbg-molpcba", "P", 3, mp["absolute"]["P"]["validation"], mp["absolute"]["P"]["test"]),
        ("ogbg-molpcba", "Full", 3, mp["absolute"]["Full"]["validation"], mp["absolute"]["Full"]["test"]),
    ]
    for dataset, variant, seeds, validation, test in molecular_rows:
        digits = 4
        lines.append(
            f"{dataset} & {variant} & {seeds} & "
            f"{latex_mean_sd(validation, digits)} & {latex_mean_sd(test, digits)} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{ZINC-12K controlled variants. Test entries marked ``--'' were deliberately not evaluated. C is the edge--cycle variant.}",
        "\\label{tab:zinc-controls}",
        "\\small",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Variant & Seeds & Validation MAE & Test MAE & Parameters & Peak GPU (MiB) \\\\",
        "\\midrule",
    ]
    for key in ("E", "P", "C", "Full", "Full-Shuffled", "Full-All-Cycle"):
        row = z["absolute"][key]
        test = "--" if row["test"] is None else latex_mean_sd(row["test"], 4)
        cost_key = {
            "E": BASE,
            "P": P,
            "C": CYCLE,
            "Full": FULL,
            "Full-Shuffled": SHUFFLED,
            "Full-All-Cycle": ALL_CYCLE,
        }[key]
        peak = costs["zinc"][cost_key]["peak_gpu_memory_bytes_max"] / (1024 * 1024)
        lines.append(
            f"{key} & {row['seeds']} & {latex_mean_sd(row['validation'], 4)} & "
            f"{test} & {row['parameters']:,} & {peak:.1f} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Paired effects. The delta is treatment minus reference; its favorable sign depends on the metric direction.}",
        "\\label{tab:paired-effects}",
        "\\small",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Dataset/split & Pair & $n$ & Mean delta & Wins & Exact $p$ \\\\",
        "\\midrule",
    ]
    paired_rows = [
        ("ZINC val.", "Full$-$P", z["p_full"]["validation"], 10),
        ("ZINC test", "Full$-$P", z["p_full"]["test"], 10),
        ("ZINC val.", "C$-$E", z["base_c"]["validation"], 5),
        ("ZINC val.", "Shuffled$-$Full", z["shuffled_full"]["validation"], 5),
        ("ZINC val.", "All-Cycle$-$Full", z["all_cycle_full"]["validation"], 5),
        ("ZINC test", "All-Cycle$-$Full", z["all_cycle_full"]["test"], 5),
        ("MolHIV val.", "Full$-$P", mh["paired"]["validation"], 5),
        ("MolHIV test", "Full$-$P", mh["paired"]["test"], 5),
        ("MolPCBA val.", "Full$-$P", mp["paired"]["validation"], 3),
        ("MolPCBA test", "Full$-$P", mp["paired"]["test"], 3),
    ]
    for dataset, pair, block, count in paired_rows:
        wins = block["treatment_win_count"]
        p_value = block.get("p_value")
        p_text = "--" if p_value is None else latex_number(p_value, 4)
        lines.append(
            f"{dataset} & {pair} & {count} & {latex_number(block['mean_delta'], 4)} & "
            f"{wins}/{count} & {p_text} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Structural preprocessing and observed runtime costs. Runtime values are observational shared-GPU telemetry, not isolated microbenchmarks.}",
        "\\label{tab:costs}",
        "\\small",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Dataset/variant & Cache (GiB) & Compile (s) & Epoch (s) & Peak GPU (MiB) & Total wall (h) \\\\",
        "\\midrule",
    ]
    zfull = costs["zinc"][FULL]
    zall = costs["zinc"][ALL_CYCLE]
    mp_p = costs["molpcba"][P]
    mp_f = costs["molpcba"][FULL]
    mp_struct = costs["molpcba"]["structure"]
    lines += [
        f"ZINC Full & {costs['zinc_structure']['full']['logical_file_bytes'] / 2**30:.3f} & "
        f"{costs['zinc_structure']['full']['build_wall_time_sec']:.1f} & "
        f"{zfull['epoch_wall_time_sec']['mean']:.2f} & "
        f"{zfull['peak_gpu_memory_bytes_max'] / 2**20:.1f} & "
        f"{zfull['training_wall_time_sec']['mean'] / 3600:.2f} \\\\",
        f"ZINC All-Cycle & {costs['zinc_structure']['all_cycle']['combined_cache_bytes'] / 2**30:.3f} & "
        f"{costs['zinc_structure']['all_cycle']['combined_build_wall_time_sec']:.1f} & "
        f"{zall['epoch_wall_time_sec']['mean']:.2f} & "
        f"{zall['peak_gpu_memory_bytes_max'] / 2**20:.1f} & "
        f"{zall['training_wall_time_sec']['mean'] / 3600:.2f} \\\\",
        f"MolPCBA P & {mp_struct['cache_size_bytes'] / 2**30:.3f} & "
        f"{mp_struct['build_wall_time_sec']:.1f} & "
        f"{mp_p['pooled_epoch_wall_time_sec']['mean']:.1f} & "
        f"{mp_p['peak_gpu_memory_bytes_max'] / 2**20:.1f} & "
        f"{mp_p['total_wall_time_sec']['mean'] / 3600:.2f} \\\\",
        f"MolPCBA Full & {mp_struct['cache_size_bytes'] / 2**30:.3f} & "
        f"{mp_struct['build_wall_time_sec']:.1f} & "
        f"{mp_f['pooled_epoch_wall_time_sec']['mean']:.1f} & "
        f"{mp_f['peak_gpu_memory_bytes_max'] / 2**20:.1f} & "
        f"{mp_f['total_wall_time_sec']['mean'] / 3600:.2f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def paired_block(
    source: dict[str, Any],
    *,
    favorable: str,
    treatment_wins: int,
) -> dict[str, Any]:
    test = source.get("paired_test", {})
    interval = source.get("paired_confidence_interval")
    return {
        "mean_delta": float(source["mean_delta"]),
        "sample_std_delta": float(source["sample_std_delta"]),
        "median_delta": float(source["median_delta"]),
        "treatment_win_count": int(treatment_wins),
        "favorable_delta_sign": favorable,
        "confidence_interval": interval,
        "p_value": float(test["p_value"]) if "p_value" in test else None,
        "test_method": test.get("method"),
        "reject_null": test.get("reject_null"),
    }


def build() -> tuple[dict[str, Any], list[dict[str, Any]], set[Path]]:
    if git_value("rev-parse", f"{EVIDENCE_SOURCE_COMMIT}^{{tree}}") != EVIDENCE_SOURCE_TREE:
        raise ExportError("frozen evidence source commit/tree mismatch")
    source_files: set[Path] = {
        EXPORTER,
        ZINC_PRIMARY_VALIDATION,
        ZINC_PRIMARY_TEST,
        ZINC_CONTROLS,
        ZINC_ALL_CYCLE,
        MOLHIV_SUMMARY,
        MOLHIV_SANITY,
        MOLPCBA_SUMMARY,
        MOLPCBA_CACHE_MANIFEST,
        MOLPCBA_CACHE,
        MOLPCBA_CPU,
        MOLPCBA_SMOKE,
        MOLPCBA_SCALABILITY,
        DETERMINISTIC_METHODS,
        DETERMINISTIC_GATE,
        THEORY_ALIGNMENT,
        SYNTHETIC_EXP,
        SYNTHETIC_GRAPH8C,
    }
    zv = load_json(ZINC_PRIMARY_VALIDATION)
    zt = load_json(ZINC_PRIMARY_TEST)
    zc = load_json(ZINC_CONTROLS)
    za = load_json(ZINC_ALL_CYCLE)
    mh = load_json(MOLHIV_SUMMARY)
    mh_sanity = load_json(MOLHIV_SANITY)
    mp = load_json(MOLPCBA_SUMMARY)
    mp_manifest = load_json(MOLPCBA_CACHE_MANIFEST)
    mp_cpu = load_json(MOLPCBA_CPU)
    mp_smoke = load_json(MOLPCBA_SMOKE)
    mp_scalability = load_json(MOLPCBA_SCALABILITY)
    deterministic_gate = load_json(DETERMINISTIC_GATE)
    theory = load_json(THEORY_ALIGNMENT)

    if zv["test_files_read"] or zv["test_metrics_used"]:
        raise ExportError("ZINC validation decision is not test-free")
    if not zt["validation_decision_frozen_before_test"]:
        raise ExportError("ZINC validation decision was not frozen before test")
    if not mh_sanity["official_split_disjoint_full_partition"]:
        raise ExportError("MolHIV official split verification failed")
    if mh_sanity["implementation_defect_found"]:
        raise ExportError("MolHIV sanity check reports an implementation defect")
    if not mh_sanity["all_tests_from_corresponding_validation_best_checkpoint"]:
        raise ExportError("MolHIV test did not use validation-best checkpoints")
    if not mh_sanity["test_evaluated_exactly_once_per_run"]:
        raise ExportError("MolHIV test-once check failed")
    if not deterministic_gate["deterministic_experiments_complete"]:
        raise ExportError("deterministic experiment gate is incomplete")

    records: list[dict[str, Any]] = []

    zt_by_seed = {int(row["seed"]): row for row in zt["per_seed"]}
    for row in zv["primary_per_seed"]:
        seed = int(row["seed"])
        test = zt_by_seed[seed]
        for variant, val_key, test_key, delta in [
            (P, "p_validation_mae", "p_test_mae", None),
            (FULL, "full_validation_mae", "full_test_mae", float(row["delta_full_minus_p"])),
        ]:
            records.append(
                zinc_record(
                    variant=variant,
                    seed=seed,
                    split="validation",
                    comparison="P vs Full",
                    value=float(row[val_key]),
                    delta=delta,
                    all_tested=True,
                    source_files=source_files,
                )
            )
            records.append(
                zinc_record(
                    variant=variant,
                    seed=seed,
                    split="test",
                    comparison="P vs Full",
                    value=float(test[test_key]),
                    delta=None if variant == P else float(test["delta_full_minus_p"]),
                    all_tested=True,
                    source_files=source_files,
                )
            )

    for row in zc["base_vs_c"]["per_seed"]:
        seed = int(row["seed"])
        records.append(
            zinc_record(
                variant=BASE,
                seed=seed,
                split="validation",
                comparison="E vs C",
                value=float(row["reference_validation_mae"]),
                delta=None,
                all_tested=False,
                source_files=source_files,
            )
        )
        records.append(
            zinc_record(
                variant=CYCLE,
                seed=seed,
                split="validation",
                comparison="E vs C",
                value=float(row["treatment_validation_mae"]),
                delta=float(row["delta_treatment_minus_reference"]),
                all_tested=False,
                source_files=source_files,
            )
        )

    for row in zc["full_vs_shuffled"]["per_seed"]:
        seed = int(row["seed"])
        records.append(
            zinc_record(
                variant=SHUFFLED,
                seed=seed,
                split="validation",
                comparison="Full vs Full-Shuffled",
                value=float(row["treatment_validation_mae"]),
                delta=float(row["delta_treatment_minus_reference"]),
                all_tested=False,
                source_files=source_files,
            )
        )

    all_validation = {int(row["seed"]): row for row in za["validation"]["per_seed"]}
    all_test = {int(row["seed"]): row for row in za["test"]["per_seed"]}
    for seed in range(5):
        records.append(
            zinc_record(
                variant=ALL_CYCLE,
                seed=seed,
                split="validation",
                comparison="Full vs Full-All-Cycle",
                value=float(all_validation[seed]["all_cycle_validation_mae"]),
                delta=float(all_validation[seed]["delta_all_cycle_minus_full"]),
                all_tested=True,
                source_files=source_files,
            )
        )
        records.append(
            zinc_record(
                variant=ALL_CYCLE,
                seed=seed,
                split="test",
                comparison="Full vs Full-All-Cycle",
                value=float(all_test[seed]["all_cycle_test_mae"]),
                delta=float(all_test[seed]["delta_all_cycle_minus_full"]),
                all_tested=True,
                source_files=source_files,
            )
        )

    mh_runs = {(str(row["presentation"]), int(row["seed"])): row for row in mh_sanity["per_run"]}
    for seed_row in mh["per_seed"]:
        seed = int(seed_row["seed"])
        for presentation in ("P", "Full"):
            run = mh_runs[(presentation, seed)]
            records.append(
                molhiv_record(
                    run=run,
                    split="validation",
                    delta=None
                    if presentation == "P"
                    else float(seed_row["validation_delta_full_minus_p"]),
                    source_files=source_files,
                )
            )
            records.append(
                molhiv_record(
                    run=run,
                    split="test",
                    delta=None
                    if presentation == "P"
                    else float(seed_row["test_delta_full_minus_p"]),
                    source_files=source_files,
                )
            )

    for seed_row in mp["per_seed"]:
        seed = int(seed_row["seed"])
        for variant, prefix in ((P, "p"), (FULL, "full")):
            for split in ("validation", "test"):
                records.append(
                    molpcba_record(
                        variant=variant,
                        seed=seed,
                        split=split,
                        value=float(seed_row[f"{prefix}_{split}_ap"]),
                        delta=None
                        if variant == P
                        else float(seed_row[f"{split}_delta_full_minus_p"]),
                        source_files=source_files,
                    )
                )

    records.sort(
        key=lambda row: (
            row["dataset"],
            row["run_key"],
            0 if row["split"] == "validation" else 1,
        )
    )
    unique_runs = {row["run_key"] for row in records}
    split_counts = Counter(row["split"] for row in records)
    if len(unique_runs) != 56 or len(records) != 97:
        raise ExportError(
            f"inventory count mismatch: {len(unique_runs)} runs, {len(records)} rows"
        )
    if split_counts != Counter({"validation": 56, "test": 41}):
        # There are 20 ZINC P/Full, 5 All-Cycle, 10 MolHIV, and 6 MolPCBA tests.
        raise ExportError(f"split count mismatch: {dict(split_counts)}")
    tested_runs = {
        row["run_key"] for row in records if row["test_evaluated_once"]
    }
    if len(tested_runs) != 41:
        raise ExportError(f"test-once run count mismatch: {len(tested_runs)}")

    def values(dataset: str, presentation: str, split: str) -> list[float]:
        return [
            float(row["metric_value"])
            for row in records
            if row["dataset"] == dataset
            and row["presentation"] == presentation
            and row["split"] == split
        ]

    z_absolute = {
        "E": {
            "seeds": 5,
            "validation": mean_sd(values("ZINC-12K", "E", "validation")),
            "test": None,
            "parameters": PARAMETERS[BASE],
        },
        "P": {
            "seeds": 10,
            "validation": mean_sd(values("ZINC-12K", "P", "validation")),
            "test": mean_sd(values("ZINC-12K", "P", "test")),
            "parameters": PARAMETERS[P],
        },
        "C": {
            "seeds": 5,
            "validation": mean_sd(values("ZINC-12K", "C", "validation")),
            "test": None,
            "parameters": PARAMETERS[CYCLE],
            "description": "edge-cycle variant",
        },
        "Full": {
            "seeds": 10,
            "validation": mean_sd(values("ZINC-12K", "Full", "validation")),
            "test": mean_sd(values("ZINC-12K", "Full", "test")),
            "parameters": PARAMETERS[FULL],
        },
        "Full-Shuffled": {
            "seeds": 5,
            "validation": mean_sd(values("ZINC-12K", "Full-Shuffled", "validation")),
            "test": None,
            "parameters": PARAMETERS[SHUFFLED],
        },
        "Full-All-Cycle": {
            "seeds": 5,
            "validation": mean_sd(values("ZINC-12K", "Full-All-Cycle", "validation")),
            "test": mean_sd(values("ZINC-12K", "Full-All-Cycle", "test")),
            "parameters": PARAMETERS[ALL_CYCLE],
        },
    }

    z_primary_val = paired_block(
        zv["primary_paired_summary"],
        favorable="negative",
        treatment_wins=int(zv["primary_paired_summary"]["full_win_count"]),
    )
    z_primary_test = paired_block(
        zt["paired_summary"],
        favorable="negative",
        treatment_wins=int(zt["paired_summary"]["negative_delta_count"]),
    )
    z_base_c = paired_block(
        zc["base_vs_c"]["paired_summary"],
        favorable="negative",
        treatment_wins=int(zc["base_vs_c"]["paired_summary"]["negative_delta_count"]),
    )
    z_shuffle = paired_block(
        zc["full_vs_shuffled"]["paired_summary"],
        favorable="positive_for_reference_full",
        treatment_wins=0,
    )
    z_all_val = paired_block(
        za["validation"]["paired_summary"],
        favorable="negative",
        treatment_wins=int(za["validation"]["paired_summary"]["negative_delta_count"]),
    )
    z_all_test = paired_block(
        za["test"]["paired_summary"],
        favorable="negative",
        treatment_wins=int(za["test"]["paired_summary"]["negative_delta_count"]),
    )
    mh_val = paired_block(
        mh["validation_paired_summary"],
        favorable="positive",
        treatment_wins=int(mh["full_validation_win_count"]),
    )
    mh_test = paired_block(
        mh["test_paired_summary"],
        favorable="positive",
        treatment_wins=int(mh["full_test_win_count"]),
    )
    mp_val = {
        "mean_delta": float(mp["validation_paired_summary"]["mean_delta"]),
        "sample_std_delta": float(mp["validation_paired_summary"]["sample_std_delta"]),
        "median_delta": float(mp["validation_paired_summary"]["median_delta"]),
        "treatment_win_count": int(mp["validation_paired_summary"]["full_win_count"]),
        "favorable_delta_sign": "positive",
        "confidence_interval": None,
        "p_value": None,
        "test_method": None,
        "reject_null": None,
    }
    mp_test = {
        "mean_delta": float(mp["test_paired_summary"]["mean_delta"]),
        "sample_std_delta": float(mp["test_paired_summary"]["sample_std_delta"]),
        "median_delta": float(mp["test_paired_summary"]["median_delta"]),
        "treatment_win_count": int(mp["test_paired_summary"]["full_win_count"]),
        "favorable_delta_sign": "positive",
        "confidence_interval": None,
        "p_value": None,
        "test_method": None,
        "reject_null": None,
    }

    all_cycle_cost = za["cost"]
    zinc_costs = {
        BASE: pooled_zinc_cost(BASE, range(5)),
        P: pooled_zinc_cost(P, range(10)),
        CYCLE: pooled_zinc_cost(CYCLE, range(5)),
        FULL: pooled_zinc_cost(FULL, range(10)),
        SHUFFLED: pooled_zinc_cost(SHUFFLED, range(5)),
        ALL_CYCLE: pooled_zinc_cost(ALL_CYCLE, range(5)),
    }
    for block in zinc_costs.values():
        source_files.update(Path(path) for path in block["provenance_paths"])
    zinc_structure = {
        "full": all_cycle_cost["full"]["structure"],
        "all_cycle": {
            **all_cycle_cost["all_cycle"]["structure"],
            "combined_build_wall_time_sec": (
                float(
                    all_cycle_cost["all_cycle"]["structure"][
                        "train_validation_build_wall_time_sec"
                    ]
                )
                + float(all_cycle_cost["all_cycle"]["structure"]["test_build_wall_time_sec"])
            ),
            "combined_cache_bytes": (
                int(
                    all_cycle_cost["all_cycle"]["structure"][
                        "train_validation_cache_bytes"
                    ]
                )
                + int(all_cycle_cost["all_cycle"]["structure"]["test_cache_bytes"])
            ),
        },
        "interpretation": all_cycle_cost["claim_interpretation"],
    }
    structure_counts = molpcba_structure_counts()
    molpcba_structure = {
        **structure_counts,
        "build_wall_time_sec": float(mp_manifest["build_wall_time_sec"]),
        "cache_size_bytes": int(mp_manifest["cache_size_bytes"]),
        "cache_file_sha256": str(mp_manifest["cache_file_sha256"]),
        "cache_identity_sha256": str(mp_manifest["cache_identity_sha256"]),
        "runtime_backend": str(mp_manifest["runtime_backend"]),
    }

    exp_row = read_csv_row(SYNTHETIC_EXP)
    graph8c_row = read_csv_row(SYNTHETIC_GRAPH8C)
    molhiv_costs = {
        "P": molhiv_cost("P"),
        "Full": molhiv_cost("Full"),
    }
    for block in molhiv_costs.values():
        source_files.update(Path(path) for path in block["provenance_paths"])
    molpcba_costs = {
        P: molpcba_cost(P),
        FULL: molpcba_cost(FULL),
    }
    for block in molpcba_costs.values():
        source_files.update(Path(path) for path in block["provenance_paths"])

    summary = {
        "supplement_export_schema_version": 1,
        "title": "CSGNN current-realization experimental evidence",
        "export_source": {
            "branch": git_value("branch", "--show-current"),
            "evidence_commit": EVIDENCE_SOURCE_COMMIT,
            "evidence_tree": EVIDENCE_SOURCE_TREE,
            "note": (
                "The supplement commit is intentionally outside this non-circular "
                "binding; the values identify the immutable evidence snapshot."
            ),
        },
        "fixed_structure": {
            "K": 4,
            "R": 6,
            "runtime_backend": "vectorized_cycle_segment_v2",
            "witness_semantics": "canonical chordless cycles of length 3 through 6",
            "all_original_edges_retained": True,
        },
        "inventory": {
            "unique_run_count": len(unique_runs),
            "split_record_count": len(records),
            "validation_record_count": split_counts["validation"],
            "test_record_count": split_counts["test"],
            "test_once_run_count": len(tested_runs),
            "validation_only_run_count": len(unique_runs) - len(tested_runs),
            "by_dataset_unique_runs": {
                dataset: len(
                    {
                        row["run_key"]
                        for row in records
                        if row["dataset"] == dataset
                    }
                )
                for dataset in ("ZINC-12K", "ogbg-molhiv", "ogbg-molpcba")
            },
            "zinc_controls_12_of_12_resolution": {
                "meaning": (
                    "The historical 12/12 status counts the second follow-up launcher's "
                    "twelve validation completions: Base seeds 3-4, C seeds 3-4, "
                    "Full-Shuffled seeds 0-4, and Full-All-Cycle seeds 0-2."
                ),
                "validation_runs": 12,
                "test_runs": 0,
                "not_the_total_number_of_current_control_runs": True,
                "current_control_unique_runs": 20,
            },
        },
        "results": {
            "zinc": {
                "metric": "MAE",
                "direction": "lower_is_better",
                "absolute": z_absolute,
                "p_full": {
                    "delta": "Full minus P",
                    "validation": z_primary_val,
                    "test": z_primary_test,
                    "validation_decision_frozen_before_test": True,
                },
                "base_c": {
                    "delta": "C minus E",
                    "validation": z_base_c,
                    "test_evaluated": False,
                    "c_description": "edge-cycle variant",
                },
                "shuffled_full": {
                    "delta": "Full-Shuffled minus Full",
                    "validation": z_shuffle,
                    "test_evaluated": False,
                },
                "all_cycle_full": {
                    "delta": "Full-All-Cycle minus Full",
                    "validation": z_all_val,
                    "test": z_all_test,
                    "all_original_bonds_retained": True,
                    "interpretation": (
                        "The evidence supports chordless witness selection and inductive "
                        "bias; it does not establish efficiency superiority."
                    ),
                },
            },
            "molhiv": {
                "metric": "ROC-AUC",
                "direction": "higher_is_better",
                "official_split_verified": True,
                "official_evaluator_verified": True,
                "missing_label_masking_verified": True,
                "test_from_validation_best_checkpoint": True,
                "test_evaluated_once": True,
                "absolute": {
                    "P": {
                        "validation": mean_sd(values("ogbg-molhiv", "P", "validation")),
                        "test": mean_sd(values("ogbg-molhiv", "P", "test")),
                    },
                    "Full": {
                        "validation": mean_sd(values("ogbg-molhiv", "Full", "validation")),
                        "test": mean_sd(values("ogbg-molhiv", "Full", "test")),
                    },
                },
                "paired": {"validation": mh_val, "test": mh_test},
                "conclusion": (
                    "The current realization has no statistically reliable MolHIV "
                    "test advantage."
                ),
            },
            "molpcba": {
                "metric": "AP",
                "direction": "higher_is_better",
                "official_split": "scaffold",
                "official_evaluator": "ogbg-molpcba",
                "missing_label_mask": "not_nan",
                "absolute": {
                    "P": {
                        "validation": mean_sd(values("ogbg-molpcba", "P", "validation")),
                        "test": mean_sd(values("ogbg-molpcba", "P", "test")),
                    },
                    "Full": {
                        "validation": mean_sd(values("ogbg-molpcba", "Full", "validation")),
                        "test": mean_sd(values("ogbg-molpcba", "Full", "test")),
                    },
                },
                "paired": {"validation": mp_val, "test": mp_test},
                "readiness": {
                    "cpu_parsing_finite_and_valid": bool(mp_cpu["finite_and_valid"]),
                    "graph_count": int(mp_cpu["num_graphs"]),
                    "task_count": int(mp_cpu["num_tasks"]),
                    "observed_label_count": int(mp_cpu["observed_label_count"]),
                    "missing_label_count": int(mp_cpu["missing_label_count"]),
                    "gpu_one_batch_smoke_all_finite": bool(mp_smoke["all_finite"]),
                    "gpu_one_batch_smoke": mp_smoke["variants"],
                    "scalability_sample_count": int(mp_scalability["sample_count"]),
                    "scalability_sample_failures": int(mp_scalability["sample_failures"]),
                    "predictive_result_generated_by_scalability_probe": bool(
                        mp_scalability["predictive_result_generated"]
                    ),
                },
                "conclusion": (
                    "Full has a small positive mean delta on validation and test and "
                    "wins two of three paired seeds; n=3 is descriptive evidence, not "
                    "a statistically reliable advantage."
                ),
            },
            "neural_synthetic": {
                "EXP": {
                    key: (
                        int(exp_row[key])
                        if key == "num_runs"
                        else float(exp_row[key])
                    )
                    for key in (
                        "num_runs",
                        "mean_failure_rate",
                        "std_failure_rate",
                        "mean_indistinguishable_pairs",
                        "std_indistinguishable_pairs",
                        "mean_runtime_sec",
                        "std_runtime_sec",
                    )
                },
                "Graph8c": {
                    key: (
                        int(graph8c_row[key])
                        if key == "num_runs"
                        else float(graph8c_row[key])
                    )
                    for key in (
                        "num_runs",
                        "mean_failure_rate",
                        "std_failure_rate",
                        "mean_indistinguishable_pairs",
                        "std_indistinguishable_pairs",
                        "mean_runtime_sec",
                        "std_runtime_sec",
                    )
                },
                "SR25": {
                    "accepted_full_neural_production_summary_available": False,
                    "claim": "No full neural SR25 production result is claimed.",
                },
            },
            "deterministic_structural": {
                "gate": deterministic_gate,
                "selected_rows": selected_deterministic_rows(),
                "scope": "deterministic finite-benchmark realization check",
            },
            "theory_alignment": theory,
        },
        "costs": {
            "zinc": zinc_costs,
            "zinc_structure": zinc_structure,
            "molhiv": {
                **molhiv_costs,
            },
            "molpcba": {
                "structure": molpcba_structure,
                **molpcba_costs,
            },
            "caveat": (
                "Epoch, inference, and total wall-clock measurements were collected "
                "during shared-machine runs and are observational, not isolated "
                "hardware microbenchmarks."
            ),
        },
        "test_usage": {
            "raw_test_result_files_read_by_exporter": False,
            "accepted_test_summary_files_read_by_exporter": True,
            "test_metrics_used_for_validation_decisions": False,
            "all_reported_test_runs_evaluated_exactly_once": True,
        },
        "provenance": {
            "run_inventory": "supplementary/aaai/data/run_inventory.csv",
            "per_seed_results": "supplementary/aaai/data/per_seed_results.csv",
            "manifest": "supplementary/aaai/data/provenance_manifest.json",
            "source_manifest": "supplementary/aaai/source_manifest.sha256",
        },
    }
    return summary, records, source_files


def csv_payload(rows: list[dict[str, Any]]) -> bytes:
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=INVENTORY_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def per_seed_payload(rows: list[dict[str, Any]]) -> bytes:
    fields = [
        "dataset",
        "comparison",
        "split",
        "seed",
        "variant",
        "presentation",
        "metric",
        "metric_direction",
        "metric_value",
        "paired_delta_treatment_minus_reference",
    ]
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row[field] for field in fields})
    return buffer.getvalue().encode("utf-8")


def file_record(path: Path) -> dict[str, Any]:
    target = require_file(path)
    return {
        "path": rel(path),
        "sha256": sha256_file(path),
        "size_bytes": target.stat().st_size,
    }


def export() -> None:
    summary, rows, source_files = build()
    DATA.mkdir(parents=True, exist_ok=True)
    summary_path = DATA / "experiment_summary.json"
    inventory_path = DATA / "run_inventory.csv"
    per_seed_path = DATA / "per_seed_results.csv"
    tables_path = OUT / "generated_tables.tex"
    write_json(summary_path, summary)
    write_bytes(inventory_path, csv_payload(rows))
    write_bytes(per_seed_path, per_seed_payload(rows))
    write_bytes(tables_path, latex_tables(summary).encode("utf-8"))

    generated = [
        summary_path.relative_to(ROOT),
        inventory_path.relative_to(ROOT),
        per_seed_path.relative_to(ROOT),
        tables_path.relative_to(ROOT),
    ]
    provenance = {
        "provenance_manifest_schema_version": 1,
        "export_source": summary["export_source"],
        "input_files": [
            file_record(path) for path in sorted(source_files, key=rel)
        ],
        "generated_files": [file_record(path) for path in generated],
        "source_files_mutated": False,
        "best_checkpoint_bytes_hashed": True,
        "model_checkpoints_deserialized": False,
        "raw_test_result_files_read": False,
        "accepted_test_summary_files_read": True,
    }
    provenance_path = DATA / "provenance_manifest.json"
    write_json(provenance_path, provenance)

    manifest_candidates = sorted(
        source_files
        | {
            path.relative_to(ROOT)
            for path in (
                summary_path,
                inventory_path,
                per_seed_path,
                tables_path,
                provenance_path,
            )
        },
        key=rel,
    )
    for static in (
        OUT / "README.md",
        OUT / "csgnn_supplement.tex",
        OUT / "figures" / "naphthalene_chordless.pdf",
        OUT / "figures" / "naphthalene_chordless.svg",
        OUT / "csgnn_supplement.pdf",
    ):
        if static.is_file():
            manifest_candidates.append(static.relative_to(ROOT))
    manifest_lines = [
        f"{sha256_file(path)}  {rel(path)}" for path in manifest_candidates
    ]
    write_bytes(
        OUT / "source_manifest.sha256",
        ("\n".join(manifest_lines) + "\n").encode("utf-8"),
    )


def verify() -> None:
    summary, rows, _ = build()
    expected = {
        DATA / "experiment_summary.json": json_bytes(summary),
        DATA / "run_inventory.csv": csv_payload(rows),
        DATA / "per_seed_results.csv": per_seed_payload(rows),
        OUT / "generated_tables.tex": latex_tables(summary).encode("utf-8"),
    }
    for path, payload in expected.items():
        if require_file(path).read_bytes() != payload:
            raise ExportError(f"generated file is stale: {path.relative_to(ROOT)}")
    if len({row["run_key"] for row in rows}) != 56 or len(rows) != 97:
        raise ExportError("inventory cardinality changed")
    print("AAAI supplementary export verification: PASS")
    print("unique neural runs: 56")
    print("split records: 97 (56 validation, 41 test)")
    print("test-once neural runs: 41")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify deterministic outputs instead of writing them",
    )
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        export()
        print("AAAI supplementary export written under supplementary/aaai")


if __name__ == "__main__":
    main()
