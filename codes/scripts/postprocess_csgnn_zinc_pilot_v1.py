from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.zinc_training_contracts_v1 import PILOT_SEEDS, PILOT_VARIANTS, PRESENTATION_ALIASES, atomic_write_csv, atomic_write_json  # noqa: E402


COMPARISONS = {
    "full_vs_path": ("full_csgnn_geodesic_cc", "hop_gine_geodesic"),
    "path_vs_base": ("hop_gine_geodesic", "base_gine"),
    "cycle_vs_base": ("cc_witness_gine", "base_gine"),
}


def _read_completion(root: Path, variant: str, seed: int) -> dict[str, Any]:
    path = root / variant / f"seed_{seed}" / "run_completion.json"
    if not path.exists():
        raise FileNotFoundError(f"missing completion: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "ok":
        raise ValueError(f"run is not ok: {path}")
    if payload.get("approved_as_pilot_observation") is False:
        raise ValueError("CPU smoke/nonpilot run cannot satisfy pilot postprocessing")
    return payload


def _stderr(values: list[float]) -> float | None:
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None


def _small_ci(values: list[float]) -> tuple[float | None, float | None]:
    if len(values) != 3:
        return (None, None)
    m = mean(values)
    se = _stderr(values)
    assert se is not None
    t975_df2 = 4.302652729911275
    return (m - t975_df2 * se, m + t975_df2 * se)


def build_postprocess(result_root: Path) -> dict[str, Any]:
    rows = []
    for seed in PILOT_SEEDS:
        for variant in PILOT_VARIANTS:
            item = _read_completion(result_root, variant, seed)
            rows.append(
                {
                    "variant": variant,
                    "presentation_name": PRESENTATION_ALIASES[variant],
                    "seed": seed,
                    "validation_mae": float(item["validation_mae"]),
                    "test_mae": float(item.get("test_mae", "nan")),
                    "best_epoch": int(item.get("best_epoch", 0)),
                    "training_time": float(item.get("training_wall_time_sec", 0.0)),
                    "peak_gpu_memory": item.get("peak_gpu_memory_bytes_or_null"),
                    "cache_preload_time": float(item.get("structure_preload_time_sec", 0.0)),
                }
            )
    summaries = []
    for variant in PILOT_VARIANTS:
        vals = [row["validation_mae"] for row in rows if row["variant"] == variant]
        ci = _small_ci(vals)
        summaries.append(
            {
                "variant": variant,
                "presentation_name": PRESENTATION_ALIASES[variant],
                "seed_count": len(vals),
                "validation_mae_mean": mean(vals),
                "validation_mae_std": stdev(vals) if len(vals) > 1 else None,
                "validation_mae_stderr": _stderr(vals),
                "validation_mae_small_sample_ci_low": ci[0],
                "validation_mae_small_sample_ci_high": ci[1],
                "test_mae_mean": None,
                "test_mae_std": None,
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
            paired.append({"comparison": name, "left_variant": left, "right_variant": right, "seed": seed, "left_validation_mae": lrow["validation_mae"], "right_validation_mae": rrow["validation_mae"], "paired_validation_delta": delta, "left_test_mae": None, "right_test_mae": None, "paired_test_delta_descriptive": None})
        ci = _small_ci(deltas)
        aggregates.append({"comparison": name, "mean_delta": mean(deltas), "std_delta": stdev(deltas), "stderr_delta": _stderr(deltas), "small_sample_t_interval_low": ci[0], "small_sample_t_interval_high": ci[1], "positive_count": sum(d > 0 for d in deltas), "negative_count": sum(d < 0 for d in deltas), "zero_count": sum(d == 0 for d in deltas)})
    primary = next(row for row in aggregates if row["comparison"] == "full_vs_path")
    decision = "proceed_candidate" if primary["mean_delta"] < 0 and primary["negative_count"] >= 2 else "stop_candidate"
    return {"run_observations": rows, "variant_summary": summaries, "paired_seed_diagnostics": paired, "paired_aggregate_summary": aggregates, "pilot_decision": {"decision": decision, "test_metrics_used": False, "primary_comparison": "full_vs_path"}}


def main() -> int:
    parser = argparse.ArgumentParser(description="Postprocess locked ZINC pilot results.")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    try:
        payload = build_postprocess(args.result_root)
    except Exception as exc:
        print(json.dumps({"postprocess_passed": False, "error": str(exc), "training_executed": False, "test_evaluated": False}, indent=2, sort_keys=True))
        return 1
    if args.write:
        atomic_write_csv(args.output_root / "run_observations.csv", payload["run_observations"], list(payload["run_observations"][0]))
        atomic_write_csv(args.output_root / "variant_summary.csv", payload["variant_summary"], list(payload["variant_summary"][0]))
        atomic_write_csv(args.output_root / "paired_seed_diagnostics.csv", payload["paired_seed_diagnostics"], list(payload["paired_seed_diagnostics"][0]))
        atomic_write_csv(args.output_root / "paired_aggregate_summary.csv", payload["paired_aggregate_summary"], list(payload["paired_aggregate_summary"][0]))
        atomic_write_json(args.output_root / "pilot_decision.json", payload["pilot_decision"])
        atomic_write_json(args.output_root / "pilot_cost_summary.json", {"cache_build_cost_external": True})
        atomic_write_json(args.output_root / "pilot_semantic_manifest.json", {"postprocess_schema_version": 1})
    print(json.dumps({"postprocess_passed": True, **payload}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
