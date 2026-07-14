from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_PATH = REPO_ROOT / "codes" / "csgnn" / "paper_mainline_contracts.py"

spec = importlib.util.spec_from_file_location("paper_mainline_contracts_direct", CONTRACTS_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load contract module: {CONTRACTS_PATH}")
contracts = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = contracts
spec.loader.exec_module(contracts)


def build_report(config_path: Path) -> dict[str, Any]:
    lock = contracts.load_mainline_lock(config_path)
    gates = contracts.validate_mainline_lock(lock)
    return {
        **gates,
        "config": str(config_path),
        "lock_digest": contracts.mainline_lock_digest(lock),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the CSGNN paper mainline lock.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "csgnn_paper_mainline_v1.yaml")
    parser.add_argument("--json", action="store_true", help="Print a JSON gate report.")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON gate report.")
    args = parser.parse_args(argv)

    try:
        report = build_report(args.config)
    except Exception as exc:
        failure = {
            "semantic_lock_complete": False,
            "theory_alignment_complete": False,
            "topology_preservation_complete": False,
            "path_contract_complete": False,
            "cycle_witness_contract_complete": False,
            "experiment_design_complete": False,
            "implementation_complete": False,
            "deterministic_experiments_complete": False,
            "coverage_cost_complete": False,
            "real_dataset_neural_adapter_implemented": False,
            "real_dataset_cache_build_approved": False,
            "full_v4_cache_complete": False,
            "full_v4_cache_strictly_validated": False,
            "tiny_cpu_integration_complete": False,
            "prediction_head_implemented": False,
            "training_runner_implemented": False,
            "zinc_pilot_v1_approval_invalidated": False,
            "zinc_pilot_v1_approval_usable": False,
            "zinc_pilot_v2_production_path_complete": False,
            "zinc_pilot_v2_approval_invalidated": False,
            "zinc_pilot_v2_approval_usable": False,
            "zinc_pilot_v2_execution_approved": False,
            "zinc_pilot_v3_production_path_complete": False,
            "deterministic_dataloader_complete": False,
            "structure_preload_once_complete": False,
            "checkpoint_contract_complete": False,
            "rng_restore_complete": False,
            "strict_resume_complete": False,
            "completed_run_reuse_guard_complete": False,
            "test_data_firewall_complete": False,
            "test_once_complete": False,
            "run_finalization_complete": False,
            "completion_validation_complete": False,
            "blocked_decision_states_complete": False,
            "cpu_training_smoke_v3_complete": False,
            "production_contract_smoke_v3_complete": False,
            "zinc_pilot_v3_approved": False,
            "zinc_pilot_v3_approval_invalidated": False,
            "zinc_pilot_v3_approval_usable": False,
            "zinc_pilot_v3_execution_approved": False,
            "zinc_pilot_v3_complete": False,
            "zinc_cycle_runtime_vectorized": False,
            "zinc_cycle_runtime_cpu_equivalence_complete": False,
            "zinc_cycle_runtime_cuda_equivalence_complete": False,
            "zinc_cycle_runtime_performance_gate_complete": False,
            "zinc_pilot_v4_approved": False,
            "zinc_pilot_v4_complete": False,
            "cpu_training_smoke_complete": False,
            "production_contract_smoke_complete": False,
            "zinc_three_seed_pilot_v2_approved": False,
            "zinc_three_seed_pilot_v2_complete": False,
            "neural_training_approved": False,
            "general_neural_training_approved": False,
            "error": str(exc),
        }
        text = json.dumps(failure, indent=2, sort_keys=True)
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
