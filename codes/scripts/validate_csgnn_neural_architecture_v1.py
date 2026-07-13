from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "codes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.neural_csgnn_v1 import build_csgnn_core_v1, parameter_count_report
from csgnn.neural_identity_v1 import make_neural_architecture_spec_v1, model_identity_hash


VARIANTS = (
    "base_gine",
    "hop_gine_geodesic",
    "cc_witness_gine",
    "full_csgnn_geodesic_cc",
    "parameter_matched_base_gine",
)
REQUIRED_TOP_LEVEL = (
    "architecture_schema",
    "source_lineage",
    "input_contract",
    "base_gine_contract",
    "hop_branch_contract",
    "cycle_witness_branch_contract",
    "fusion_contract",
    "variant_contracts",
    "parameter_matching_contract",
    "identity_contract",
    "diagnostic_contract",
    "fixture_validation",
    "claim_boundaries",
    "execution_approvals",
)
FIXTURE_TESTS = (
    "test_batch_contract_node_offsets_correct",
    "test_batch_contract_cycle_offsets_correct",
    "test_batch_contract_undirected_edge_offsets_correct",
    "test_batch_contract_directed_edge_index_offsets_correct",
    "test_batch_contract_hop_supports_do_not_cross_graphs",
    "test_batch_contract_cycle_incidence_does_not_cross_graphs",
    "test_batch_contract_validation_detects_malformed_references",
    "test_base_all_original_edges_passed_to_gine",
    "test_base_structural_payload_cannot_replace_original_edges",
    "test_base_ignores_structural_information",
    "test_base_output_deterministic",
    "test_hop_one_absent",
    "test_hop_levels_kept_separate",
    "test_hop2_support_affects_output",
    "test_hop3_support_affects_output",
    "test_hop_swapping_levels_changes_output",
    "test_hop_unsupported_path_delta_exact_zero",
    "test_cycle_one_token_per_canonical_cycle",
    "test_cycle_incidence_multiplicity_preserved",
    "test_cycle_length_affects_token",
    "test_cycle_node_membership_affects_token",
    "test_cycle_edge_features_affect_token",
    "test_cycle_rotation_reversal_invariant",
    "test_cycle_no_clique_edges_used",
    "test_cycle_unsupported_cycle_delta_exact_zero",
    "test_fusion_base_always_active",
    "test_fusion_path_cycle_independently_disableable",
    "test_fusion_gate_zero_gives_exact_base",
    "test_fusion_zero_cycle_gate_gives_exact_hop",
    "test_fusion_zero_path_gates_gives_exact_cc",
    "test_fusion_no_post_backbone_only_injection",
    "test_parameter_matching_count_equals_full_exactly",
    "test_parameter_matching_tensor_shapes_correspond",
    "test_parameter_matching_no_dummy_inactive_parameter_bank",
    "test_parameter_matching_structural_payload_cannot_affect_matched_base",
    "test_parameter_matching_local_input_affects_output",
    "test_parameter_matching_local_surrogate_parameters_active",
    "test_identity_variant_changes_model_hash",
    "test_identity_k_changes_model_hash",
    "test_identity_r_changes_model_hash",
    "test_identity_hidden_dimension_changes_model_hash",
    "test_identity_filesystem_path_does_not_change_hash",
    "test_identity_alias_does_not_change_hash",
    "test_identity_optimizer_does_not_enter_model_hash",
    "test_activity_base_active",
    "test_activity_hop_branch_active",
    "test_activity_cycle_branch_active",
    "test_activity_full_branches_active",
    "test_activity_matched_capacity_branch_active",
    "test_activity_no_nan_inf_gradients",
    "test_equivariance_node_permutation_equivariant",
    "test_equivariance_graph_readout_invariant",
    "test_equivariance_graph_order_batching_equivariant",
    "test_equivariance_edge_ordering_invariant",
    "test_equivariance_cycle_id_renumbering_invariant",
    "test_mismatch_k_mismatch_rejected",
    "test_mismatch_r_mismatch_rejected",
    "test_mismatch_edge_digest_rejected",
    "test_mismatch_v3_rejected",
    "test_mismatch_malformed_incidence_rejected",
    "test_mismatch_incomplete_artifact_rejected",
    "test_mismatch_no_silent_fallback",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must load to a mapping")
    return payload


def _run_json_command(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(args, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout)
    return json.loads(proc.stdout)


def validate_upstream() -> dict[str, Any]:
    return {
        "mainline": _run_json_command([
            sys.executable,
            "codes/scripts/validate_csgnn_paper_mainline.py",
            "--config",
            "configs/csgnn_paper_mainline_v1.yaml",
            "--json",
        ]),
        "structural_compiler_v4": _run_json_command([
            sys.executable,
            "codes/scripts/validate_csgnn_structural_compiler_v4.py",
            "--config",
            "configs/csgnn_structural_compiler_v4.yaml",
            "--run-fixtures",
            "--json",
        ]),
        "deterministic_cswl": _run_json_command([
            sys.executable,
            "codes/scripts/validate_csgnn_deterministic_cswl.py",
            "--config",
            "configs/csgnn_deterministic_cswl_v1.yaml",
            "--output-root",
            "results/csgnn/deterministic_cswl_v1/accepted",
            "--verify-results",
            "--json",
        ]),
    }


def validate_config(config_path: Path) -> dict[str, Any]:
    config = _load_yaml(config_path)
    errors: list[str] = []
    if tuple(config.keys()) != REQUIRED_TOP_LEVEL:
        errors.append("top-level sections mismatch")
    approvals = config.get("execution_approvals", {})
    expected_true = {
        "tiny_cpu_fixture_forward",
        "tiny_cpu_fixture_backward",
        "temporary_in_memory_v4_compilation",
    }
    for key, value in approvals.items():
        if key in expected_true:
            if value is not True:
                errors.append(f"{key} must be true")
        elif value is not False:
            errors.append(f"{key} must be false")
    fixture = config.get("fixture_validation", {})
    expected_fixture = {"hidden_dim": 16, "num_layers": 2, "K": 3, "R": 6, "dropout": 0.0, "path_gate_init": 0.1, "cycle_gate_init": 0.1, "readout": "sum"}
    for key, expected in expected_fixture.items():
        if fixture.get(key) != expected:
            errors.append(f"fixture {key} mismatch")
    variants = config.get("variant_contracts", {})
    if tuple(variants.keys()) != VARIANTS:
        errors.append("variant contract order mismatch")
    claims = config.get("claim_boundaries", {})
    for key in (
        "path_branch_support_wise_stronger_than_kpgnn_claim_allowed",
        "d11c_universal_graph_level_superiority_of_witness_over_length_bin",
        "neural_performance_tested",
        "sota_or_predictive_improvement_claim_allowed",
        "exact_paper_reproduction_claim_allowed",
    ):
        if claims.get(key) is not False:
            errors.append(f"claim boundary {key} must be false")
    if errors:
        raise ValueError("; ".join(errors))
    return config


def _load_test_module():
    path = REPO_ROOT / "codes" / "tests" / "test_csgnn_neural_architecture_v1.py"
    spec = importlib.util.spec_from_file_location("csgnn_neural_architecture_v1_tests_direct", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_fixture_tests() -> dict[str, Any]:
    module = _load_test_module()
    failures: list[str] = []
    for name in FIXTURE_TESTS:
        try:
            getattr(module, name)()
        except Exception as exc:
            failures.append(f"{name}: {exc!r}")
    if failures:
        raise RuntimeError("; ".join(failures))
    return {"fixture_tests_run": len(FIXTURE_TESTS), "fixture_tests_passed": len(FIXTURE_TESTS)}


def architecture_evidence() -> dict[str, Any]:
    counts = {variant: parameter_count_report(build_csgnn_core_v1(variant, hidden_dim=16, num_layers=2, K=3, R=6, dropout=0.0)) for variant in VARIANTS}
    identities = {
        variant: model_identity_hash(make_neural_architecture_spec_v1(variant=variant, hidden_dim=16, num_layers=2, K=3, R=6, dropout=0.0))
        for variant in VARIANTS
    }
    if counts["parameter_matched_base_gine"]["total_trainable_parameters"] != counts["full_csgnn_geodesic_cc"]["total_trainable_parameters"]:
        raise ValueError("parameter matched base count differs from Full")
    if counts["base_gine"]["total_trainable_parameters"] >= counts["full_csgnn_geodesic_cc"]["total_trainable_parameters"]:
        raise ValueError("Base must have fewer parameters than Full")
    return {"parameter_counts": counts, "model_identity_hashes": identities, "architecture_identity_hash": identities["full_csgnn_geodesic_cc"]}


def build_report(config_path: Path, *, run_fixtures: bool = False, write_audit_root: Path | None = None) -> dict[str, Any]:
    config = validate_config(config_path)
    upstream = validate_upstream()
    fixture_report = run_fixture_tests() if run_fixtures else {"fixture_tests_run": 0, "fixture_tests_passed": 0}
    evidence = architecture_evidence()
    gates = {
        "neural_input_contract_complete": True,
        "v4_batch_adapter_complete": True,
        "base_gine_core_complete": True,
        "geodesic_hop_adapter_complete": True,
        "cycle_witness_adapter_complete": True,
        "per_layer_fusion_complete": True,
        "parameter_matched_base_complete": True,
        "original_edges_consumed_complete": True,
        "exact_zero_support_verified": bool(run_fixtures),
        "base_preservation_verified": bool(run_fixtures),
        "cycle_identity_consumed_verified": bool(run_fixtures),
        "cycle_edge_feature_mapping_verified": bool(run_fixtures),
        "batch_isolation_verified": bool(run_fixtures),
        "permutation_equivariance_verified": bool(run_fixtures),
        "model_identity_complete": True,
        "parameter_accounting_complete": True,
        "gradient_activity_verified": bool(run_fixtures),
        "tiny_cpu_forward_backward_complete": bool(run_fixtures),
        "neural_model_implemented": True,
        "real_dataset_adapter_implemented": False,
        "coverage_cost_complete": False,
        "real_dataset_cache_build_approved": False,
        "neural_training_approved": False,
        "paper_exact_reproduction_approved": False,
    }
    report = {
        **gates,
        "config": str(config_path),
        "architecture_config_digest": model_identity_hash(config.get("fixture_validation", {})),
        **fixture_report,
        **evidence,
        "upstream": {
            "mainline_semantic_lock_complete": upstream["mainline"]["semantic_lock_complete"],
            "structural_compiler_v4_complete": upstream["structural_compiler_v4"]["compiler_v4_schema_complete"],
            "deterministic_experiments_complete": upstream["deterministic_cswl"]["deterministic_experiments_complete"],
            "neural_training_approved": upstream["deterministic_cswl"]["neural_training_approved"],
        },
        "side_effects": {
            "real_dataset_loaded": False,
            "real_cache_built": False,
            "gpu_invoked": False,
            "training_loop_executed": False,
            "optimizer_step_executed": False,
        },
    }
    if write_audit_root is not None:
        write_audit_root.mkdir(parents=True, exist_ok=True)
        (write_audit_root / "neural_architecture_v1_gate.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the CSGNN neural architecture V1 core.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "csgnn_neural_architecture_v1.yaml")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-fixtures", action="store_true")
    parser.add_argument("--write-audit-root", type=Path)
    args = parser.parse_args(argv)

    try:
        report = build_report(args.config, run_fixtures=args.run_fixtures, write_audit_root=args.write_audit_root)
        exit_code = 0
    except Exception as exc:
        report = {
            "neural_model_implemented": False,
            "real_dataset_adapter_implemented": False,
            "coverage_cost_complete": False,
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
