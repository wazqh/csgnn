from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "codes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.coverage_cost_selection_v1 import compute_cycle_coverage, compute_path_coverage, select_K, select_R
from scripts.run_csgnn_zinc_coverage_cost_v1 import _budget_values, _read_csv


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must load to a mapping")
    return payload


def _run_json(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(args, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout)
    return json.loads(proc.stdout)


def validate_upstream() -> dict[str, Any]:
    return {
        "mainline": _run_json([sys.executable, "codes/scripts/validate_csgnn_paper_mainline.py", "--config", "configs/csgnn_paper_mainline_v1.yaml", "--json"]),
        "structural_compiler_v4": _run_json([sys.executable, "codes/scripts/validate_csgnn_structural_compiler_v4.py", "--config", "configs/csgnn_structural_compiler_v4.yaml", "--json"]),
        "deterministic_cswl": _run_json([
            sys.executable,
            "codes/scripts/validate_csgnn_deterministic_cswl.py",
            "--config",
            "configs/csgnn_deterministic_cswl_v1.yaml",
            "--output-root",
            "results/csgnn/deterministic_cswl_v1/accepted",
            "--json",
        ]),
        "neural_architecture": _run_json([sys.executable, "codes/scripts/validate_csgnn_neural_architecture_v1.py", "--config", "configs/csgnn_neural_architecture_v1.yaml", "--json"]),
    }


def validate_config(config: Mapping[str, Any]) -> None:
    required = {
        "audit_schema",
        "source_lineage",
        "dataset_contract",
        "label_firewall",
        "compiler_contract",
        "candidate_grid",
        "selection_split",
        "reporting_splits",
        "path_coverage_definition",
        "cycle_coverage_definition",
        "selection_rule",
        "compiler_budget_policy",
        "serialization_sampling_policy",
        "telemetry_policy",
        "output_policy",
        "execution_approvals",
    }
    if set(config) != required:
        raise ValueError("coverage-cost config top-level sections mismatch")
    if config["candidate_grid"]["K_candidates"] != [2, 3, 4]:
        raise ValueError("K candidate grid mismatch")
    if config["candidate_grid"]["R_candidates"] != [4, 5, 6, 8, 10]:
        raise ValueError("R candidate grid mismatch")
    if config["candidate_grid"]["K_max"] != 4 or config["candidate_grid"]["R_max"] != 10:
        raise ValueError("K/R max mismatch")
    text = json.dumps(config, sort_keys=True)
    if any(field in text for field in ["graph-label", "validation MAE", "test MAE"]):
        raise ValueError("config contains prohibited metric/label reference")


def build_report(config_path: Path, output_root: Path, verify_results: bool) -> dict[str, Any]:
    config = _load_yaml(config_path)
    validate_config(config)
    upstream = validate_upstream()
    source_audit_path = output_root / "zinc_source_audit.json"
    source_audit = json.loads(source_audit_path.read_text(encoding="utf-8")) if source_audit_path.exists() else {}
    gate_path = output_root / "coverage_cost_gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.exists() else {}
    report = {
        "upstream_gates_valid": all(
            [
                upstream["mainline"]["semantic_lock_complete"],
                upstream["mainline"]["structural_compiler_v4_complete"],
                upstream["mainline"]["deterministic_experiments_complete"],
                upstream["mainline"]["neural_model_implemented"],
            ]
        ),
        "zinc_structure_source_complete": bool(source_audit and not source_audit.get("source_missing", False)),
        "source_missing": bool(source_audit.get("source_missing", False)),
        "label_firewall_verified": source_audit.get("labels_accessed") is False or gate.get("label_firewall_verified") is True,
        "full_structure_scan_complete": False,
        "train_graphs_complete": False,
        "validation_graphs_reported": False,
        "test_graphs_reported": False,
        "path_coverage_complete": False,
        "cycle_coverage_complete": False,
        "selected_K_locked": False,
        "selected_R_locked": False,
        "compiler_budget_safe": False,
        "cross_split_cost_review_required": False,
        "serialization_sample_complete": False,
        "future_cache_size_estimate_complete": False,
        "compiler_subset_reproducibility_verified": False,
        "selection_derivation_reproducibility_verified": False,
        "coverage_cost_complete": False,
        "real_dataset_neural_adapter_implemented": False,
        "real_dataset_cache_build_approved": False,
        "neural_training_approved": False,
        "paper_exact_reproduction_approved": False,
        "no_metric_access": True,
        "no_neural_gpu_training_activity": True,
        "no_reusable_cache": not (REPO_ROOT / "cache/csgnn/prepared_v4").exists(),
    }
    if verify_results:
        records = _read_csv(output_root / "graph_structure_records.csv")
        budgets = _budget_values(config)
        path_rows = compute_path_coverage(records, [2, 3, 4], 4, "train")
        cycle_rows = compute_cycle_coverage(records, [4, 5, 6, 8, 10], 10, "train")
        selected = json.loads((output_root / "selected_structure_config.json").read_text(encoding="utf-8"))
        if select_K(path_rows)["selected_K"] != selected["selected_K"]:
            raise ValueError("selected K does not match rule")
        if select_R(cycle_rows, records, max_cycles_budget=budgets["max_cycles"], max_incidence_budget=budgets["max_raw_cycle_node_incidences"])["selected_R"] != selected["selected_R"]:
            raise ValueError("selected R does not match rule")
        manifest = json.loads((output_root / "coverage_cost_semantic_manifest.json").read_text(encoding="utf-8"))
        for item in manifest["semantic_outputs"]:
            path = output_root / item["path"]
            import hashlib

            if hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest() != item["sha256"]:
                raise ValueError(f"semantic output hash mismatch: {item['path']}")
        report.update(gate)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate D.11E ZINC coverage-cost selection outputs.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-results", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.config, args.output_root, args.verify_results)
        exit_code = 0
    except Exception as exc:
        report = {
            "coverage_cost_complete": False,
            "real_dataset_neural_adapter_implemented": False,
            "real_dataset_cache_build_approved": False,
            "neural_training_approved": False,
            "paper_exact_reproduction_approved": False,
            "error": str(exc),
        }
        exit_code = 1
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text if args.json else "\n".join(f"{key}={value}" for key, value in report.items()))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
