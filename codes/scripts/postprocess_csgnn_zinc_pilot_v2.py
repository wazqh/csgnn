from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.zinc_training_contracts_v2 import (  # noqa: E402
    PILOT_SEEDS,
    PILOT_VARIANTS,
    PRESENTATION_ALIASES,
    atomic_csv_write_v2,
    atomic_json_write_v2,
    canonical_run_identity_v2,
    validate_run_completion_v2,
)


COMPARISONS = {
    "full_vs_path": ("full_csgnn_geodesic_cc", "hop_gine_geodesic"),
    "path_vs_base": ("hop_gine_geodesic", "base_gine"),
    "cycle_vs_base": ("cc_witness_gine", "base_gine"),
}


def _identity(variant: str, seed: int) -> str:
    return canonical_run_identity_v2(variant, seed, "pilot_train")["run_identity_sha256"]


def _stderr(values: list[float]) -> float | None:
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None


def _small_ci(values: list[float]) -> tuple[float | None, float | None]:
    if len(values) != 3:
        return (None, None)
    se = _stderr(values)
    if se is None:
        return (None, None)
    m = mean(values)
    t975_df2 = 4.302652729911275
    return (m - t975_df2 * se, m + t975_df2 * se)


def _read_completion(result_root: Path, variant: str, seed: int) -> tuple[dict[str, Any] | None, str | None]:
    run_dir = result_root / variant / f"seed_{seed}"
    path = run_dir / "run_completion.json"
    if not path.exists():
        return None, "missing_completion"
    try:
        payload = validate_run_completion_v2(run_dir, canonical_run_identity_v2(variant, seed, "pilot_train"))
    except Exception as exc:
        return None, f"contract_failure:{exc}"
    if payload.get("status") != "ok":
        return None, f"status_{payload.get('status')}"
    if payload.get("approved_as_pilot_observation") is not True:
        return None, "contract_failure:not_pilot_observation"
    return payload, None


def build_postprocess(result_root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    incomplete: list[str] = []
    failed: list[str] = []
    failure_types: dict[str, str] = {}
    for seed in PILOT_SEEDS:
        for variant in PILOT_VARIANTS:
            completion, error = _read_completion(result_root, variant, seed)
            rid = _identity(variant, seed)
            if completion is None:
                if error == "missing_completion":
                    missing.append(rid)
                elif error and error.startswith("contract_failure"):
                    failed.append(rid)
                    failure_types[rid] = error
                else:
                    incomplete.append(rid)
                    failure_types[rid] = error or "incomplete"
                continue
            rows.append(
                {
                    "run_identity_sha256": rid,
                    "variant": variant,
                    "presentation_name": PRESENTATION_ALIASES[variant],
                    "seed": seed,
                    "validation_mae": float(completion["validation_mae"]),
                    "test_mae": completion.get("test_mae"),
                    "test_descriptive_only": True,
                    "test_used_for_decision": False,
                    "best_epoch": int(completion.get("best_epoch", 0)),
                    "training_time": float(completion.get("training_wall_time_sec", 0.0)),
                    "peak_gpu_memory": completion.get("peak_gpu_memory_bytes_or_null"),
                    "cache_preload_time": float(completion.get("structure_preload_time_sec", 0.0)),
                }
            )
    if failed:
        return {
            "decision": "blocked_contract_failure",
            "expected_run_count": 12,
            "observed_complete_count": len(rows),
            "failed_run_identities": failed,
            "contract_failure_types": failure_types,
            "run_observations": rows,
        }
    if len(rows) != 12:
        return {
            "decision": "blocked_incomplete",
            "expected_run_count": 12,
            "observed_complete_count": len(rows),
            "missing_run_identities": missing,
            "incomplete_run_identities": incomplete,
            "run_observations": rows,
        }
    summaries = []
    for variant in PILOT_VARIANTS:
        vals = [row["validation_mae"] for row in rows if row["variant"] == variant]
        tests = [float(row["test_mae"]) for row in rows if row["variant"] == variant and row["test_mae"] is not None]
        ci = _small_ci(vals)
        summaries.append(
            {
                "variant": variant,
                "presentation_name": PRESENTATION_ALIASES[variant],
                "seed_count": len(vals),
                "validation_mae_mean": mean(vals),
                "validation_mae_std": stdev(vals),
                "validation_mae_stderr": _stderr(vals),
                "validation_mae_small_sample_ci_low": ci[0],
                "validation_mae_small_sample_ci_high": ci[1],
                "test_mae_mean": mean(tests) if tests else None,
                "test_mae_std": stdev(tests) if len(tests) > 1 else None,
                "descriptive_only": True,
                "best_epoch_mean": mean([row["best_epoch"] for row in rows if row["variant"] == variant]),
                "training_time_mean": mean([row["training_time"] for row in rows if row["variant"] == variant]),
                "peak_gpu_memory_mean": None,
                "cache_preload_time_mean": mean([row["cache_preload_time"] for row in rows if row["variant"] == variant]),
            }
        )
    paired = []
    aggregates = []
    for name, (left, right) in COMPARISONS.items():
        deltas = []
        for seed in PILOT_SEEDS:
            lrow = next(row for row in rows if row["variant"] == left and row["seed"] == seed)
            rrow = next(row for row in rows if row["variant"] == right and row["seed"] == seed)
            delta = lrow["validation_mae"] - rrow["validation_mae"]
            deltas.append(delta)
            paired.append({"comparison": name, "left_variant": left, "right_variant": right, "seed": seed, "left_validation_mae": lrow["validation_mae"], "right_validation_mae": rrow["validation_mae"], "paired_validation_delta": delta, "left_test_mae_descriptive": lrow["test_mae"], "right_test_mae_descriptive": rrow["test_mae"], "test_used_for_decision": False})
        ci = _small_ci(deltas)
        aggregates.append({"comparison": name, "mean_delta": mean(deltas), "std_delta": stdev(deltas), "stderr_delta": _stderr(deltas), "small_sample_t_interval_low": ci[0], "small_sample_t_interval_high": ci[1], "positive_count": sum(d > 0 for d in deltas), "negative_count": sum(d < 0 for d in deltas), "zero_count": sum(d == 0 for d in deltas)})
    primary = next(row for row in aggregates if row["comparison"] == "full_vs_path")
    decision = "proceed_candidate" if primary["mean_delta"] < 0 and primary["negative_count"] >= 2 else "stop_candidate"
    return {
        "decision": decision,
        "expected_run_count": 12,
        "observed_complete_count": 12,
        "run_observations": rows,
        "variant_summary": summaries,
        "paired_seed_diagnostics": paired,
        "paired_aggregate_summary": aggregates,
        "pilot_decision": {"decision": decision, "test_metrics_used": False, "primary_comparison": "full_vs_path", "mean_delta": primary["mean_delta"], "negative_count": primary["negative_count"]},
    }


def write_outputs(output_root: Path, payload: dict[str, Any]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    observations = payload.get("run_observations", [])
    if observations:
        atomic_csv_write_v2(output_root / "run_observations.csv", observations, list(observations[0]))
    else:
        atomic_csv_write_v2(output_root / "run_observations.csv", [], ["run_identity_sha256", "variant", "seed", "validation_mae"])
    for key, filename in (
        ("variant_summary", "variant_summary.csv"),
        ("paired_seed_diagnostics", "paired_seed_diagnostics.csv"),
        ("paired_aggregate_summary", "paired_aggregate_summary.csv"),
    ):
        rows = payload.get(key, [])
        if rows:
            atomic_csv_write_v2(output_root / filename, rows, list(rows[0]))
        else:
            atomic_csv_write_v2(output_root / filename, [], ["decision"])
    atomic_json_write_v2(output_root / "pilot_decision.json", {k: v for k, v in payload.items() if k != "run_observations"})
    atomic_csv_write_v2(output_root / "pilot_cost_summary.csv", [{"cache_build_cost_external": True}], ["cache_build_cost_external"])
    atomic_json_write_v2(output_root / "pilot_semantic_manifest.json", {"postprocess_schema_version": 2, "test_metrics_used_for_decision": False})


def verify_outputs(output_root: Path, payload: dict[str, Any]) -> None:
    required = ["run_observations.csv", "variant_summary.csv", "paired_seed_diagnostics.csv", "paired_aggregate_summary.csv", "pilot_decision.json", "pilot_cost_summary.csv", "pilot_semantic_manifest.json"]
    missing = [name for name in required if not (output_root / name).exists()]
    if missing:
        raise FileNotFoundError(f"missing postprocessed outputs: {missing}")
    found = json.loads((output_root / "pilot_decision.json").read_text(encoding="utf-8"))
    if found.get("decision") != payload.get("decision"):
        raise ValueError("pilot decision mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description="Postprocess repaired ZINC pilot v2 results.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "results/zinc/pilot_v2_k4_r6/postprocessed")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    payload = build_postprocess(args.result_root)
    if args.write:
        write_outputs(args.output_root, payload)
    if args.verify_existing:
        verify_outputs(args.output_root, payload)
    report = {"postprocess_passed": True, "training_executed": False, "test_evaluated": False, **payload}
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else f"decision={payload['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
