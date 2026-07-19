from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from experiments import run_molhiv  # noqa: E402


FROZEN_INPUTS = {
    "zinc_validation": (
        "results/zinc/scientific_recovery_v1_k4_r6/ten_seed_validation_summary.json",
        "a37f9f3fee56c1b9801309c31d8b43d4b4973d29d121573b21cc523546f841fe",
    ),
    "zinc_test": (
        "results/zinc/scientific_recovery_v1_k4_r6/ten_seed_test_summary.json",
        "e51ef032a8f781130d29623d138aad76988705d5df93c241467fc22e0828a92d",
    ),
    "zinc_controls": (
        "results/zinc/scientific_followup_v1_k4_r6/control_validation_summary.json",
        "ca1ece823ad051eddc80a87d92d00f6aaa2c552d5fd55c7dd96f265a23e08480",
    ),
    "molhiv": (
        "results/molhiv/current_p_full_v1/five_seed_paired_summary.json",
        "5e1bfb709fe87391a039ff179c4dd3675b5391642c3f00109856275230cf6b6c",
    ),
    "costs": (
        "results/scientific_followup_v1/preprocessing_end_to_end_costs.json",
        "57820c68dfdf708d455625f05d2ac62b2511acd1bf2773d815afe823b361c72f",
    ),
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_frozen_inputs() -> dict[str, dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    for name, (relative, expected) in FROZEN_INPUTS.items():
        path = REPO_ROOT / relative
        observed = file_sha256(path)
        if observed != expected:
            raise ValueError(f"immutable paper input changed: {relative}: {observed}")
        payloads[name] = load_json(path)
    return payloads


def _checkpoint_from_manifest(run_dir: Path) -> tuple[Path, str, dict[str, Any]]:
    manifest_path = run_dir / "best_checkpoint_manifest.json"
    manifest = load_json(manifest_path)
    checkpoint_dir = Path(manifest["checkpoint_dir"])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = REPO_ROOT / checkpoint_dir
    checkpoint = checkpoint_dir / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    observed = file_sha256(checkpoint)
    if observed != manifest["best_checkpoint_sha256"]:
        raise ValueError(f"best checkpoint hash mismatch: {checkpoint}")
    return checkpoint, observed, manifest


def _add_split_rows(
    rows: list[dict[str, Any]],
    *,
    run_key: str,
    dataset: str,
    comparison: str,
    variant: str,
    presentation: str,
    seed: int,
    completion_state: str,
    completion_path: Path,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    validation_name: str,
    validation_value: float,
    test_once: bool,
    test_name: str | None = None,
    test_value: float | None = None,
) -> None:
    common = {
        "run_key": run_key,
        "dataset": dataset,
        "comparison": comparison,
        "seed": seed,
        "variant": variant,
        "presentation": presentation,
        "completion_state": completion_state,
        "completion_path": str(completion_path.relative_to(REPO_ROOT)),
        "best_checkpoint": str(checkpoint_path.relative_to(REPO_ROOT)),
        "best_checkpoint_sha256": checkpoint_sha256,
        "test_evaluated_once": test_once,
    }
    rows.append({**common, "split": "validation", "metric": validation_name, "value": validation_value})
    if test_once:
        if test_name is None or test_value is None:
            raise ValueError(f"test-once row lacks a test metric: {run_key}")
        rows.append({**common, "split": "test", "metric": test_name, "value": test_value})


def zinc_inventory(inputs: Mapping[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    validation_by_seed = {int(row["seed"]): row for row in inputs["zinc_validation"]["primary_per_seed"]}
    test_by_seed = {int(row["seed"]): row for row in inputs["zinc_test"]["per_seed"]}
    presentation = {"hop_gine_geodesic": "P", "full_csgnn_geodesic_cc": "Full"}
    for seed in range(10):
        for variant in ("hop_gine_geodesic", "full_csgnn_geodesic_cc"):
            run_dir = REPO_ROOT / "results/zinc/scientific_recovery_v1_k4_r6" / variant / f"seed_{seed}"
            if seed <= 2:
                completion_path = run_dir / "run_completion.json"
                completion = load_json(completion_path)
                valid_value = float(completion["best_validation_mae"])
                completion_state = "completed_validation_and_test_once"
                receipt = run_dir / "test_once_receipt.json"
                if completion.get("status") != "ok": raise ValueError(f"invalid ZINC completion: {completion_path}")
            else:
                completion_path = run_dir / "validation_completion.json"
                completion = load_json(completion_path)
                test_completion = load_json(run_dir / "test_completion.json")
                valid_value = float(completion["best_validation_mae"])
                completion_state = "validation_completed_then_test_once_completed"
                receipt = run_dir / "test_once_receipt.json"
                if completion.get("status") != "ok" or test_completion.get("status") != "ok" or test_completion.get("test_evaluation_count") != 1:
                    raise ValueError(f"invalid ZINC validation/test completion: {run_dir}")
            if not receipt.is_file():
                raise FileNotFoundError(receipt)
            checkpoint_path, checkpoint_sha, manifest = _checkpoint_from_manifest(run_dir)
            if manifest["best_epoch"] != completion["best_epoch"] or float(manifest["best_validation_mae"]) != valid_value:
                raise ValueError(f"ZINC validation-best checkpoint mismatch: {run_dir}")
            summary_row = validation_by_seed[seed]
            key = "p_validation_mae" if variant == "hop_gine_geodesic" else "full_validation_mae"
            if float(summary_row[key]) != valid_value:
                raise ValueError(f"ZINC validation summary mismatch: {run_dir}")
            test_key = "p_test_mae" if variant == "hop_gine_geodesic" else "full_test_mae"
            _add_split_rows(
                rows,
                run_key=f"zinc:{variant}:seed_{seed}", dataset="ZINC-12K", comparison="P_vs_Full",
                variant=variant, presentation=presentation[variant], seed=seed,
                completion_state=completion_state, completion_path=completion_path,
                checkpoint_path=checkpoint_path, checkpoint_sha256=checkpoint_sha,
                validation_name="mae", validation_value=valid_value, test_once=True,
                test_name="mae", test_value=float(test_by_seed[seed][test_key]),
            )

    control_summary = inputs["zinc_controls"]
    base_c_rows = {int(row["seed"]): row for row in control_summary["base_vs_c"]["per_seed"]}
    for seed in range(5):
        for variant, presentation_name, key in (
            ("base_gine", "Base", "reference_validation_mae"),
            ("cc_witness_gine", "C", "treatment_validation_mae"),
        ):
            root = "results/zinc/scientific_recovery_v1_k4_r6" if seed <= 2 else "results/zinc/scientific_followup_v1_k4_r6"
            run_dir = REPO_ROOT / root / variant / f"seed_{seed}"
            completion_path = run_dir / "validation_completion.json"
            completion = load_json(completion_path)
            if completion.get("validation_only") is not True or completion.get("test_evaluation_count") != 0:
                raise ValueError(f"Base/C control is not validation-only: {run_dir}")
            checkpoint_path, checkpoint_sha, _ = _checkpoint_from_manifest(run_dir)
            _add_split_rows(
                rows, run_key=f"zinc:{variant}:seed_{seed}", dataset="ZINC-12K", comparison="C_vs_Base",
                variant=variant, presentation=presentation_name, seed=seed,
                completion_state="validation_only_completed", completion_path=completion_path,
                checkpoint_path=checkpoint_path, checkpoint_sha256=checkpoint_sha,
                validation_name="mae", validation_value=float(base_c_rows[seed][key]), test_once=False,
            )

    for comparison_key, variant, presentation_name, comparison_name, count, metric_key in (
        ("full_vs_shuffled", "full_shuffled_incidence", "Shuffled", "Shuffled_vs_Full", 5, "treatment_validation_mae"),
        ("full_vs_all_cycle", "full_all_bounded_cycles", "All-Cycle", "All-Cycle_vs_Full", 3, "treatment_validation_mae"),
    ):
        summary_rows = {int(row["seed"]): row for row in control_summary[comparison_key]["per_seed"]}
        for seed in range(count):
            run_dir = REPO_ROOT / "results/zinc/scientific_followup_v1_k4_r6" / variant / f"seed_{seed}"
            completion_path = run_dir / "validation_completion.json"
            completion = load_json(completion_path)
            if completion.get("validation_only") is not True or completion.get("test_evaluation_count") != 0:
                raise ValueError(f"ZINC control is not validation-only: {run_dir}")
            checkpoint_path, checkpoint_sha, _ = _checkpoint_from_manifest(run_dir)
            _add_split_rows(
                rows, run_key=f"zinc:{variant}:seed_{seed}", dataset="ZINC-12K", comparison=comparison_name,
                variant=variant, presentation=presentation_name, seed=seed,
                completion_state="validation_only_completed", completion_path=completion_path,
                checkpoint_path=checkpoint_path, checkpoint_sha256=checkpoint_sha,
                validation_name="mae", validation_value=float(summary_rows[seed][metric_key]), test_once=False,
            )
    scheduled = control_summary["control_runs"]
    scheduled_counts: dict[str, int] = {}
    for row in scheduled:
        scheduled_counts[row["variant"]] = scheduled_counts.get(row["variant"], 0) + 1
    if len(scheduled) != 12 or scheduled_counts != {
        "base_gine": 2, "cc_witness_gine": 2,
        "full_shuffled_incidence": 5, "full_all_bounded_cycles": 3,
    }:
        raise ValueError("ZINC controls 12/12 schedule does not match frozen evidence")
    resolution = {
        "completed": 12,
        "scheduled": 12,
        "unit": "individual validation-only runs, not pairs",
        "breakdown": scheduled_counts,
        "base_c_seed_0_to_2_reused_as_frozen_validation_references": 6,
        "full_reference_runs_reused_from_frozen_primary_validation": True,
        "control_test_runs": 0,
        "all_control_results_are_validation_only": True,
    }
    return rows, resolution


def molhiv_inventory_and_sanity(
    inputs: Mapping[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    summary = inputs["molhiv"]
    summary_rows = {int(row["seed"]): row for row in summary["per_seed"]}
    runs_csv = REPO_ROOT / "results/molhiv/current_p_full_v1/molhiv_current_p_full_v1_runs.csv"
    with runs_csv.open(newline="", encoding="utf-8") as handle:
        run_rows = list(csv.DictReader(handle))
    indexed = {(row["variant"], int(row["seed"])): row for row in run_rows}
    if len(indexed) != 10:
        raise ValueError("MolHIV current realization must contain ten unique runs")
    curves_path = REPO_ROOT / "results/molhiv/learning_curves/molhiv_current_p_full_v1_learning_curves.csv"
    with curves_path.open(newline="", encoding="utf-8") as handle:
        curve_rows = list(csv.DictReader(handle))
    curves: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in curve_rows:
        curves.setdefault((row["variant"], int(row["seed"])), []).append(row)
    dataset, split, evaluator = run_molhiv.load_dataset(REPO_ROOT / "datasets/ogb", with_evaluator=True)
    split_counts = {key: int(value.numel()) for key, value in split.items()}
    all_indices = torch.cat([split[key] for key in ("train", "valid", "test")])
    if split_counts != {"train": 32901, "valid": 4113, "test": 4113} or int(torch.unique(all_indices).numel()) != len(dataset):
        raise ValueError("MolHIV official split mismatch")
    dataset_missing_labels = int(torch.isnan(dataset._data.y.float()).sum().item())
    masked_y, masked_prediction = run_molhiv.mask_nan_labels(
        torch.tensor([[1.0, float("nan"), 0.0]]), torch.tensor([[0.1, 0.2, 0.3]])
    )
    if masked_y.numel() != 2 or masked_prediction.numel() != 2:
        raise ValueError("MolHIV missing-label mask defect")
    inventory: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    variants = summary["variants"]
    for seed in range(5):
        for label in ("P", "Full"):
            variant = variants[label]
            row = indexed[(variant, seed)]
            checkpoint_dir = Path(row["checkpoint_dir"])
            completion_path = checkpoint_dir / "completion.json"
            finalization_path = checkpoint_dir / "finalization.json"
            completion = load_json(completion_path)
            finalization = load_json(finalization_path)
            checkpoint = checkpoint_dir / "best.pt"
            checkpoint_sha = file_sha256(checkpoint)
            checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            summary_row = summary_rows[seed]
            validation_key = "p_validation_rocauc" if label == "P" else "full_validation_rocauc"
            test_key = "p_test_rocauc" if label == "P" else "full_test_rocauc"
            valid = float(summary_row[validation_key])
            test = float(summary_row[test_key])
            history = curves[(variant, seed)]
            history_best = max(history, key=lambda item: float(item["valid_rocauc"]))
            exact = all((
                completion.get("status") == "completed",
                completion.get("test_evaluations") == 1,
                completion.get("test_completed") is True,
                finalization.get("test_status") == "completed",
                finalization.get("test_evaluations") == 1,
                checkpoint_sha == completion.get("best_checkpoint_sha256"),
                checkpoint_sha == finalization.get("best_checkpoint_sha256"),
                int(completion.get("best_epoch")) == int(finalization.get("best_epoch")),
                float(completion.get("best_valid")) == valid,
                float(finalization.get("best_valid")) == valid,
                float(completion.get("test_value")) == test,
                float(finalization.get("test_value")) == test,
                completion["final_run_row"]["checkpoint_selection_split"] == "valid",
                completion["final_run_row"]["selection_metric"] == "valid_rocauc",
                completion["final_run_row"]["evaluator"] == "ogbg-molhiv",
                completion["final_run_row"]["split_source"] == "official_ogb",
                completion["final_run_row"]["source_git_commit"] == summary["source_commit"],
                completion["final_run_row"]["source_git_tree"] == summary["source_tree"],
                completion["final_run_row"]["scientific_protocol_sha256"] == summary["protocol_sha256"],
                checkpoint_payload.get("checkpoint_kind") == "best",
                checkpoint_payload.get("test_evaluations") == 0,
                checkpoint_payload.get("variant") == variant,
                checkpoint_payload.get("seed") == seed,
                checkpoint_payload.get("git_commit") == summary["source_commit"],
                checkpoint_payload.get("git_tree_hash") == summary["source_tree"],
                checkpoint_payload.get("training_config_hash") == row["training_config_hash"],
                checkpoint_payload.get("run_identity_hash") == row["run_identity_hash"],
                checkpoint_payload.get("code_identity_hash") == row["code_identity_hash"],
                int(checkpoint_payload.get("best_epoch")) == int(completion["best_epoch"]),
                float(checkpoint_payload.get("best_valid")) == valid,
                int(history_best["epoch"]) == int(completion["best_epoch"]),
                float(history_best["valid_rocauc"]) == valid,
            ))
            if not exact:
                raise ValueError(f"MolHIV sanity defect: {variant} seed {seed}")
            _add_split_rows(
                inventory, run_key=f"molhiv:{variant}:seed_{seed}", dataset="ogbg-molhiv",
                comparison="P_vs_Full", variant=variant, presentation=label, seed=seed,
                completion_state="completed_validation_best_then_test_once",
                completion_path=completion_path, checkpoint_path=checkpoint,
                checkpoint_sha256=checkpoint_sha, validation_name="rocauc", validation_value=valid,
                test_once=True, test_name="rocauc", test_value=test,
            )
            checks.append({
                "seed": seed, "variant": variant, "presentation": label,
                "best_epoch": int(completion["best_epoch"]), "validation_rocauc": valid,
                "test_rocauc": test, "best_checkpoint_sha256": checkpoint_sha,
                "test_evaluations": 1, "all_identity_and_lifecycle_checks_valid": True,
            })
    sanity = {
        "molhiv_sanity_schema_version": 1,
        "dataset": "ogbg-molhiv",
        "official_split_source": "official_ogb_scaffold",
        "official_split_counts": split_counts,
        "official_split_disjoint_full_partition": True,
        "official_evaluator": type(evaluator).__name__,
        "official_metric": "rocauc",
        "missing_label_masking": "not_nan",
        "missing_label_masking_verified": True,
        "dataset_missing_label_count": dataset_missing_labels,
        "paired_seeds": list(range(5)),
        "source_config_identity_valid": True,
        "checkpoint_selection": "best_validation_rocauc",
        "all_tests_from_corresponding_validation_best_checkpoint": True,
        "test_evaluated_exactly_once_per_run": True,
        "per_run": checks,
        "per_seed": summary["per_seed"],
        "validation_paired_summary": summary["validation_paired_summary"],
        "test_paired_summary": summary["test_paired_summary"],
        "conclusion": "no_statistically_reliable_current_realization_molhiv_test_advantage",
        "implementation_defect_found": False,
        "rerun_performed": False,
    }
    return inventory, sanity


def _describe(values: Sequence[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def paper_payload(
    inputs: Mapping[str, dict[str, Any]],
    inventory: Sequence[Mapping[str, Any]],
    controls_resolution: Mapping[str, Any],
    molhiv_sanity: Mapping[str, Any],
) -> dict[str, Any]:
    zinc_validation = inputs["zinc_validation"]
    zinc_test = inputs["zinc_test"]
    zinc_controls = inputs["zinc_controls"]
    molhiv = inputs["molhiv"]
    p_val = [float(row["p_validation_mae"]) for row in zinc_validation["primary_per_seed"]]
    full_val = [float(row["full_validation_mae"]) for row in zinc_validation["primary_per_seed"]]
    molpcba_summary = REPO_ROOT / "results/molpcba/current_p_full_v1/three_seed_paired_summary.json"
    molpcba_scalability = REPO_ROOT / "results/paper/molpcba_scalability.json"
    molpcba_smoke = REPO_ROOT / "results/paper/molpcba_gpu_smoke.json"
    if molpcba_summary.is_file():
        molpcba: dict[str, Any] = {
            "status": "completed",
            "summary": load_json(molpcba_summary),
            "provenance_path": str(molpcba_summary.relative_to(REPO_ROOT)),
            "provenance_sha256": file_sha256(molpcba_summary),
        }
    else:
        molpcba = {
            "status": "predictive_result_not_generated",
            "scalability_path": str(molpcba_scalability.relative_to(REPO_ROOT)) if molpcba_scalability.is_file() else None,
            "scalability_sha256": file_sha256(molpcba_scalability) if molpcba_scalability.is_file() else None,
            "gpu_smoke_path": str(molpcba_smoke.relative_to(REPO_ROOT)) if molpcba_smoke.is_file() else None,
            "gpu_smoke_sha256": file_sha256(molpcba_smoke) if molpcba_smoke.is_file() else None,
        }
    proof_files = list(REPO_ROOT.rglob("*.lean")) + list(REPO_ROOT.rglob("lakefile.lean"))
    paper_source = Path("/mnt/data/main_results_integrated.tex")
    return {
        "csgnn_current_results_schema_version": 1,
        "source_commit_at_export": subprocess_git("rev-parse", "HEAD"),
        "source_tree_at_export": subprocess_git("rev-parse", "HEAD^{tree}"),
        "immutable_inputs": {
            name: {"path": relative, "sha256": expected}
            for name, (relative, expected) in FROZEN_INPUTS.items()
        },
        "canonical_inventory": {
            "path": "results/paper/csgnn_current_run_inventory.csv",
            "split_row_count": len(inventory),
            "unique_run_count": len({row["run_key"] for row in inventory}),
            "validation_row_count": sum(row["split"] == "validation" for row in inventory),
            "test_row_count": sum(row["split"] == "test" for row in inventory),
            "test_once_unique_run_count": len({row["run_key"] for row in inventory if row["test_evaluated_once"]}),
            "zinc_controls_12_of_12_resolution": controls_resolution,
        },
        "zinc": {
            "P_vs_Full": {
                "validation": {
                    "P": _describe(p_val), "Full": _describe(full_val),
                    "per_seed": zinc_validation["primary_per_seed"],
                    "paired": zinc_validation["primary_paired_summary"],
                    "provenance_path": FROZEN_INPUTS["zinc_validation"][0],
                },
                "test": {
                    "P": zinc_test["p_test_mae"], "Full": zinc_test["full_test_mae"],
                    "per_seed": zinc_test["per_seed"], "paired": zinc_test["paired_summary"],
                    "provenance_path": FROZEN_INPUTS["zinc_test"][0],
                    "validation_decision_frozen_before_test": True,
                },
            },
            "C_vs_Base": {**zinc_controls["base_vs_c"], "split": "validation", "test_evaluated": False},
            "Shuffled_vs_Full": {**zinc_controls["full_vs_shuffled"], "split": "validation", "test_evaluated": False},
            "All_Cycle_vs_Full": {**zinc_controls["full_vs_all_cycle"], "split": "validation", "test_evaluated": False},
            "controls_provenance_path": FROZEN_INPUTS["zinc_controls"][0],
        },
        "molhiv": {
            "validation": {
                "P": molhiv["p_validation_rocauc"], "Full": molhiv["full_validation_rocauc"],
                "paired": molhiv["validation_paired_summary"],
            },
            "test": {
                "P": molhiv["p_test_rocauc"], "Full": molhiv["full_test_rocauc"],
                "paired": molhiv["test_paired_summary"],
            },
            "per_seed": molhiv["per_seed"],
            "sanity_check_path": "results/paper/molhiv_sanity_check.json",
            "sanity_check_passed": not molhiv_sanity["implementation_defect_found"],
            "conclusion": molhiv_sanity["conclusion"],
            "provenance_path": FROZEN_INPUTS["molhiv"][0],
        },
        "molpcba": molpcba,
        "costs": {**inputs["costs"], "provenance_path": FROZEN_INPUTS["costs"][0]},
        "naphthalene_figure": {
            "pdf": "figures/naphthalene_chordless.pdf",
            "svg": "figures/naphthalene_chordless.svg",
            "all_original_bonds_retained": True,
            "caption_claim": "CSGNN prunes auxiliary witnesses, not chemical bonds.",
        },
        "formal_proof": {
            "status": "blocked_missing_existing_supplementary_proof_package" if not proof_files else "package_present_requires_build",
            "lean_or_lake_files_found": len(proof_files),
        },
        "paper_update": {
            "requested_source": str(paper_source),
            "source_present": paper_source.is_file(),
            "status": "blocked_missing_input_tex" if not paper_source.is_file() else "input_present_not_modified_by_exporter",
        },
    }


def subprocess_git(*args: str) -> str:
    import subprocess
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def numeric_macros(payload: Mapping[str, Any]) -> dict[str, float | int]:
    zinc = payload["zinc"]
    molhiv = payload["molhiv"]
    macros: dict[str, float | int] = {
        "ZincPairedSeedCount": 10,
        "ZincPValidationMeanMAE": zinc["P_vs_Full"]["validation"]["P"]["mean"],
        "ZincFullValidationMeanMAE": zinc["P_vs_Full"]["validation"]["Full"]["mean"],
        "ZincValidationMeanDelta": zinc["P_vs_Full"]["validation"]["paired"]["mean_delta"],
        "ZincValidationDeltaStd": zinc["P_vs_Full"]["validation"]["paired"]["sample_std_delta"],
        "ZincValidationFullWins": zinc["P_vs_Full"]["validation"]["paired"]["full_win_count"],
        "ZincPTestMeanMAE": zinc["P_vs_Full"]["test"]["P"]["mean"],
        "ZincFullTestMeanMAE": zinc["P_vs_Full"]["test"]["Full"]["mean"],
        "ZincTestMeanDelta": zinc["P_vs_Full"]["test"]["paired"]["mean_delta"],
        "ZincTestDeltaStd": zinc["P_vs_Full"]["test"]["paired"]["sample_std_delta"],
        "ZincTestFullWins": zinc["P_vs_Full"]["test"]["paired"]["negative_delta_count"],
        "ZincCBaseMeanDelta": zinc["C_vs_Base"]["paired_summary"]["mean_delta"],
        "ZincCBaseSeedCount": zinc["C_vs_Base"]["paired_summary"]["count"],
        "ZincShuffledFullMeanDelta": zinc["Shuffled_vs_Full"]["paired_summary"]["mean_delta"],
        "ZincShuffledSeedCount": zinc["Shuffled_vs_Full"]["paired_summary"]["count"],
        "ZincAllCycleFullMeanDelta": zinc["All_Cycle_vs_Full"]["paired_summary"]["mean_delta"],
        "ZincAllCycleSeedCount": zinc["All_Cycle_vs_Full"]["paired_summary"]["count"],
        "MolHIVPairedSeedCount": 5,
        "MolHIVPValidationMeanROCAUC": molhiv["validation"]["P"]["mean"],
        "MolHIVFullValidationMeanROCAUC": molhiv["validation"]["Full"]["mean"],
        "MolHIVValidationMeanDelta": molhiv["validation"]["paired"]["mean_delta"],
        "MolHIVPTestMeanROCAUC": molhiv["test"]["P"]["mean"],
        "MolHIVFullTestMeanROCAUC": molhiv["test"]["Full"]["mean"],
        "MolHIVTestMeanDelta": molhiv["test"]["paired"]["mean_delta"],
        "MolHIVTestDeltaStd": molhiv["test"]["paired"]["sample_std_delta"],
        "MolHIVTestFullWins": molhiv["test"]["paired"]["positive_delta_count"],
    }
    if payload["molpcba"]["status"] == "completed":
        summary = payload["molpcba"]["summary"]
        macros.update({
            "MolPCBAPairedSeedCount": 3,
            "MolPCBAValidationMeanDelta": summary["validation_paired_summary"]["mean_delta"],
            "MolPCBATestMeanDelta": summary["test_paired_summary"]["mean_delta"],
        })
    return macros


def write_macros(path: Path, macros: Mapping[str, float | int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for name, value in macros.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError(f"non-numeric macro value: {name}")
            rendered = str(value) if isinstance(value, int) else format(value, ".15g")
            handle.write(f"\\newcommand{{\\{name}}}{{{rendered}}}\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_inventory(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = [
        "run_key", "dataset", "comparison", "split", "seed", "variant", "presentation",
        "completion_state", "completion_path", "best_checkpoint", "best_checkpoint_sha256",
        "test_evaluated_once", "metric", "value",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export verified current-realization CSGNN paper values")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/paper")
    args = parser.parse_args(argv)
    output_dir = args.output_dir if args.output_dir.is_absolute() else REPO_ROOT / args.output_dir
    inputs = load_frozen_inputs()
    zinc_rows, controls_resolution = zinc_inventory(inputs)
    molhiv_rows, molhiv_sanity = molhiv_inventory_and_sanity(inputs)
    inventory = zinc_rows + molhiv_rows
    if len({row["run_key"] for row in inventory}) != 48 or len(inventory) != 78:
        raise ValueError("canonical current-realization inventory count mismatch")
    write_inventory(output_dir / "csgnn_current_run_inventory.csv", inventory)
    atomic_json(output_dir / "molhiv_sanity_check.json", molhiv_sanity)
    payload = paper_payload(inputs, inventory, controls_resolution, molhiv_sanity)
    atomic_json(output_dir / "csgnn_current_results.json", payload)
    write_macros(output_dir / "csgnn_results_macros.tex", numeric_macros(payload))
    print(json.dumps({
        "current_results": str(output_dir / "csgnn_current_results.json"),
        "inventory": str(output_dir / "csgnn_current_run_inventory.csv"),
        "molhiv_sanity": str(output_dir / "molhiv_sanity_check.json"),
        "macros": str(output_dir / "csgnn_results_macros.tex"),
        "unique_runs": 48,
        "split_rows": 78,
        "controls_12_of_12": controls_resolution,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
