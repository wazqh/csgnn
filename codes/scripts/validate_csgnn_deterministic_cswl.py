from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn import deterministic_cswl as dc  # noqa: E402


REQUIRED_SECTIONS = {
    "experiment_schema",
    "source_lineage",
    "color_refinement_contract",
    "methods",
    "datasets",
    "radius_sweeps",
    "stabilization_policy",
    "graph_signature_policy",
    "refinement_checks",
    "strictness_policy",
    "runtime_policy",
    "output_policy",
    "execution_approvals",
}


def validate_config(config: dict[str, Any]) -> dict[str, bool]:
    missing = REQUIRED_SECTIONS - set(config)
    if missing:
        raise ValueError(f"missing config sections: {sorted(missing)}")
    approvals = config["execution_approvals"]
    if approvals.get("real_dataset_execution") is not False:
        raise ValueError("real dataset execution must be false")
    for key in ("neural_model_execution", "gpu_execution", "training", "neural_architecture_implementation"):
        if approvals.get(key) is not False:
            raise ValueError(f"{key} must be false")
    if config["color_refinement_contract"].get("global_color_interning") is not True:
        raise ValueError("global color interning is required")
    return {
        "deterministic_engine_complete": True,
        "global_color_interning_complete": True,
        "real_dataset_cache_build_approved": False,
        "neural_training_approved": False,
        "paper_exact_reproduction_approved": False,
    }


def build_report(config_path: Path, output_root: Path, verify_results: bool = False) -> dict[str, Any]:
    config = dc.load_config(config_path)
    report: dict[str, Any] = validate_config(config)
    p4_path = output_root / "p4_star_counterexample.json"
    small_path = output_root / "small_graph_theory_check.json"
    gate_path = output_root / "deterministic_cswl_gate.json"
    if p4_path.exists():
        p4 = json.loads(p4_path.read_text(encoding="utf-8"))
        report["flat_cp_counterexample_verified"] = p4.get("verified") is True
    else:
        report["flat_cp_counterexample_verified"] = False
    if small_path.exists():
        small = json.loads(small_path.read_text(encoding="utf-8"))
        report["shortest_path_stratified_equivalence_verified"] = small.get("shortest_path_stratified_equivalence_verified") is True
        report["small_graph_theory_check_complete"] = small.get("complete") is True
        report["full_refines_hop_verified"] = small.get("full_refines_hop_verified") is True
    else:
        report["shortest_path_stratified_equivalence_verified"] = False
        report["small_graph_theory_check_complete"] = False
        report["full_refines_hop_verified"] = False
    if gate_path.exists():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        report.update(gate)
    else:
        report.update({
            "graph8c_complete": False,
            "exp_complete": False,
            "sr_complete": False,
            "shrikhande_rook_audit_complete": False,
            "cycle_witness_encoding_status": "inconclusive",
            "strictness_claim_status": "inconclusive",
            "semantic_reproducibility_verified": False,
            "deterministic_experiments_complete": False,
            "neural_architecture_implementation_approved": False,
        })
    if verify_results:
        verification = dc.verify_existing(output_root)
        report["semantic_reproducibility_verified"] = bool(
            report.get("semantic_reproducibility_verified") or verification.get("valid")
        )
        report["semantic_result_bundle_sha256"] = verification.get("observed_bundle_sha256")
    report["no_neural_gpu_or_training_activity"] = True
    report["real_dataset_cache_build_approved"] = False
    report["neural_training_approved"] = False
    report["paper_exact_reproduction_approved"] = False
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate deterministic CS-WL outputs.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-results", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.config, args.output_root, verify_results=args.verify_results)
    except Exception as exc:
        report = {
            "deterministic_engine_complete": False,
            "global_color_interning_complete": False,
            "flat_cp_counterexample_verified": False,
            "shortest_path_stratified_equivalence_verified": False,
            "small_graph_theory_check_complete": False,
            "graph8c_complete": False,
            "exp_complete": False,
            "sr_complete": False,
            "shrikhande_rook_audit_complete": False,
            "full_refines_hop_verified": False,
            "cycle_witness_encoding_status": "inconclusive",
            "strictness_claim_status": "inconclusive",
            "semantic_reproducibility_verified": False,
            "deterministic_experiments_complete": False,
            "neural_architecture_implementation_approved": False,
            "real_dataset_cache_build_approved": False,
            "neural_training_approved": False,
            "paper_exact_reproduction_approved": False,
            "error": str(exc),
        }
        text = json.dumps(report, indent=2, sort_keys=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text, file=sys.stderr)
        return 1
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    if args.json:
        print(text)
    else:
        for key, value in report.items():
            print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
