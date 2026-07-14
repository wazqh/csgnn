from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    PILOT_SEEDS, PILOT_VARIANTS, PRESENTATION_ALIASES, atomic_csv_write_v3,
    atomic_json_write_v3, canonical_run_identity_v3, validate_run_completion_v3,
)

COMPARISONS = {"full_vs_path": ("full_csgnn_geodesic_cc", "hop_gine_geodesic"), "path_vs_base": ("hop_gine_geodesic", "base_gine"), "cycle_vs_base": ("cc_witness_gine", "base_gine")}


def _stderr(values: list[float]) -> float | None: return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
def _ci(values: list[float]) -> tuple[float | None, float | None]:
    if len(values) != 3: return None, None
    se = _stderr(values); center = mean(values); return (center - 4.302652729911275 * se, center + 4.302652729911275 * se) if se is not None else (None, None)


def _decision_from_validated(rows: list[dict[str, Any]], missing: list[str], partial: list[str], failed: list[str], failures: Mapping[str, list[str]]) -> dict[str, Any]:
    if failed: return {"decision": "blocked_contract_failure", "expected_run_count": 12, "observed_complete_count": len(rows), "failed_run_identities": failed, "contract_failure_types": dict(failures), "run_observations": rows}
    if len(rows) != 12: return {"decision": "blocked_incomplete", "expected_run_count": 12, "observed_complete_count": len(rows), "missing_run_identities": missing, "partial_run_identities": partial, "run_observations": rows}
    paired, aggregates = [], []
    for name, (left, right) in COMPARISONS.items():
        deltas = []
        for seed in PILOT_SEEDS:
            left_row = next(row for row in rows if row["variant"] == left and row["seed"] == seed); right_row = next(row for row in rows if row["variant"] == right and row["seed"] == seed); delta = left_row["validation_mae"] - right_row["validation_mae"]; deltas.append(delta); paired.append({"comparison": name, "seed": seed, "left_variant": left, "right_variant": right, "left_validation_mae": left_row["validation_mae"], "right_validation_mae": right_row["validation_mae"], "paired_validation_delta": delta, "test_used_for_decision": False})
        low, high = _ci(deltas); aggregates.append({"comparison": name, "mean_delta": mean(deltas), "std_delta": stdev(deltas), "stderr_delta": _stderr(deltas), "small_sample_t_interval_low": low, "small_sample_t_interval_high": high, "negative_count": sum(x < 0 for x in deltas), "positive_count": sum(x > 0 for x in deltas), "zero_count": sum(x == 0 for x in deltas)})
    primary = next(row for row in aggregates if row["comparison"] == "full_vs_path"); decision = "proceed_candidate" if primary["mean_delta"] < 0 and primary["negative_count"] >= 2 else "stop_candidate"
    summaries = []
    for variant in PILOT_VARIANTS:
        values = [row["validation_mae"] for row in rows if row["variant"] == variant]; low, high = _ci(values); summaries.append({"variant": variant, "presentation_name": PRESENTATION_ALIASES[variant], "seed_count": 3, "validation_mae_mean": mean(values), "validation_mae_std": stdev(values), "validation_mae_stderr": _stderr(values), "validation_mae_small_sample_ci_low": low, "validation_mae_small_sample_ci_high": high, "descriptive_only": False})
    return {"decision": decision, "expected_run_count": 12, "observed_complete_count": 12, "run_observations": rows, "variant_summary": summaries, "paired_seed_diagnostics": paired, "paired_aggregate_summary": aggregates, "pilot_decision": {"decision": decision, "primary_comparison": "full_vs_path", "mean_delta": primary["mean_delta"], "negative_count": primary["negative_count"], "test_metrics_used": False}}


def build_postprocess_v3(result_root: Path, *, identity_factory: Callable[[str, int], Mapping[str, Any]] | None = None, validator: Callable[..., Mapping[str, Any]] = validate_run_completion_v3) -> dict[str, Any]:
    identity_factory = identity_factory or (lambda variant, seed: canonical_run_identity_v3(variant, seed, "production"))
    rows: list[dict[str, Any]] = []; missing: list[str] = []; partial: list[str] = []; failed: list[str] = []; failures: dict[str, list[str]] = {}
    for seed in PILOT_SEEDS:
        for variant in PILOT_VARIANTS:
            expected = identity_factory(variant, seed); rid = expected["run_identity_sha256"]; run_dir = result_root / variant / f"seed_{seed}"
            if not (run_dir / "run_completion.json").exists():
                (partial if run_dir.exists() and any(run_dir.iterdir()) else missing).append(rid); continue
            try: report = validator(run_dir, expected)
            except Exception as exc: report = {"valid": False, "failure_types": ["validator_exception:" + type(exc).__name__]}
            if report.get("valid") is not True:
                failed.append(rid); failures[rid] = list(report.get("failure_types", ["unknown_contract_failure"])); continue
            completion = report.get("completion", {})
            try: validation_mae = float(completion["validation_mae"])
            except Exception: failed.append(rid); failures[rid] = ["missing_validation_mae"]; continue
            rows.append({"run_identity_sha256": rid, "variant": variant, "presentation_name": PRESENTATION_ALIASES[variant], "seed": seed, "validation_mae": validation_mae, "best_epoch": int(completion.get("best_epoch", 0)), "test_mae_descriptive": completion.get("test_mae"), "test_used_for_decision": False})
    return _decision_from_validated(rows, missing, partial, failed, failures)


def exercise_decision_fixtures_v3(root: Path) -> dict[str, str]:
    identities = {(v, s): canonical_run_identity_v3(v, s, "production") for s in PILOT_SEEDS for v in PILOT_VARIANTS}
    empty = build_postprocess_v3(root / "incomplete", identity_factory=lambda v, s: identities[v, s])
    malformed_root = root / "malformed" / PILOT_VARIANTS[0] / "seed_0"; malformed_root.mkdir(parents=True, exist_ok=True); atomic_json_write_v3(malformed_root / "run_completion.json", {"status": "ok"})
    malformed = build_postprocess_v3(root / "malformed", identity_factory=lambda v, s: identities[v, s])
    def synthetic_validator(delta: float) -> Callable[..., Mapping[str, Any]]:
        def validate(path: Path, expected: Mapping[str, Any]) -> Mapping[str, Any]:
            variant = expected["variant"]; value = 0.20 + expected["seed"] * 0.01
            if variant == "full_csgnn_geodesic_cc": value += delta
            return {"valid": True, "failure_types": [], "completion": {"validation_mae": value, "best_epoch": 2, "test_mae": 999.0}}
        return validate
    complete_root = root / "complete"
    for seed in PILOT_SEEDS:
        for variant in PILOT_VARIANTS:
            path = complete_root / variant / f"seed_{seed}"; path.mkdir(parents=True, exist_ok=True); atomic_json_write_v3(path / "run_completion.json", {"fixture": True})
    proceed = build_postprocess_v3(complete_root, identity_factory=lambda v, s: identities[v, s], validator=synthetic_validator(-0.02)); stop = build_postprocess_v3(complete_root, identity_factory=lambda v, s: identities[v, s], validator=synthetic_validator(0.02))
    return {"incomplete": empty["decision"], "malformed": malformed["decision"], "proceed": proceed["decision"], "stop": stop["decision"]}


def write_outputs_v3(output_root: Path, payload: Mapping[str, Any]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    for key, filename, fallback in (("run_observations", "run_observations.csv", ["run_identity_sha256", "variant", "seed", "validation_mae"]), ("variant_summary", "variant_summary.csv", ["variant"]), ("paired_seed_diagnostics", "paired_seed_diagnostics.csv", ["comparison"]), ("paired_aggregate_summary", "paired_aggregate_summary.csv", ["comparison"])):
        rows = payload.get(key, []); atomic_csv_write_v3(output_root / filename, rows, list(rows[0]) if rows else fallback)
    atomic_json_write_v3(output_root / "pilot_decision.json", {k: v for k, v in payload.items() if k != "run_observations"}); atomic_json_write_v3(output_root / "pilot_semantic_manifest.json", {"postprocess_schema_version": 3, "test_metrics_used_for_decision": False})


def verify_outputs_v3(output_root: Path, payload: Mapping[str, Any]) -> None:
    found = json.loads((output_root / "pilot_decision.json").read_text())
    if found.get("decision") != payload.get("decision"): raise ValueError("postprocess decision mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description="Postprocess independently validated ZINC pilot v3 runs")
    modes = parser.add_mutually_exclusive_group(required=True); modes.add_argument("--inspect", action="store_true"); modes.add_argument("--write", action="store_true"); modes.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--protocol", type=Path, required=True); parser.add_argument("--approval", type=Path); parser.add_argument("--result-root", type=Path, required=True); parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "results/zinc/pilot_v3_k4_r6/postprocessed"); parser.add_argument("--json", action="store_true"); args = parser.parse_args()
    identity_factory = None
    if args.approval:
        import yaml
        approval = yaml.safe_load(args.approval.read_text())
        if not isinstance(approval, dict) or approval.get("approval_schema_version") != 3: raise SystemExit("exact v3 approval required")
        identity_factory = lambda variant, seed: canonical_run_identity_v3(variant, seed, "production", implementation_commit=approval["implementation_commit"], implementation_tree=approval["implementation_tree"])
    payload = build_postprocess_v3(args.result_root, identity_factory=identity_factory)
    if args.write: write_outputs_v3(args.output_root, payload)
    if args.verify_existing: verify_outputs_v3(args.output_root, payload)
    report = {"postprocess_passed": True, "training_executed": False, "test_evaluated": False, **payload}; print(json.dumps(report, indent=2, sort_keys=True) if args.json else f"decision={payload['decision']}"); return 0


if __name__ == "__main__": raise SystemExit(main())
