from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from csgnn import paper_mainline_contracts as contracts
from scripts import validate_csgnn_paper_mainline as validator


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "csgnn_paper_mainline_v1.yaml"


def _lock():
    return contracts.load_mainline_lock(CONFIG)


def _gate(lock=None):
    return contracts.validate_mainline_lock(lock or _lock())


def _invalid(lock, text):
    try:
        contracts.validate_mainline_lock(lock)
    except ValueError as exc:
        assert text in str(exc)
    else:
        raise AssertionError(f"expected validation failure containing {text!r}")


def _mutated():
    return copy.deepcopy(_lock())


def test_lock_yaml_loads():
    assert _lock()["schema"]["version"] == 1


def test_source_lineage_is_present():
    source = _lock()["source_lineage"]
    assert source["parent_commit"] == "9f57617dfb49b30ca9d2cefeb6f9dced01fb593d"
    assert source["parent_tree"] == "9578732215df8fc127708c968a2b77834b385af0"


def test_global_cp_determinacy_is_trivial():
    cp = _lock()["theory_contract"]["chordless_path_global_determinacy"]
    assert cp["status"] == "true_but_trivial"
    assert cp["used_as_primary_expressiveness_claim"] is False


def test_shortest_walk_lemma_is_accepted():
    assert _lock()["theory_contract"]["shortest_walk_is_chordless"]["status"] == "accepted"


def test_cp_distance_equals_graph_distance():
    assert _lock()["theory_contract"]["chordless_geodesic_distance"]["relation_to_graph_distance"] == "exactly_equal"


def test_flat_cp_main_aggregation_is_rejected():
    lock = _mutated()
    lock["theory_contract"]["flat_cp_aggregation"]["allowed_in_main_model"] = True
    _invalid(lock, "flat CP aggregation")


def test_stratified_non_strict_refinement_is_recorded():
    assert _lock()["theory_contract"]["stratified_refinement"]["relation"] == "non_strict_refinement"


def test_unconditional_strictness_is_rejected():
    lock = _mutated()
    lock["theory_contract"]["strictness"]["unconditional_general_claim_allowed"] = True
    _invalid(lock, "unconditional strictness")


def test_original_edges_retained():
    assert _lock()["topology_contract"]["original_edges_retained"]["required"] is True


def test_physical_edge_deletion_rejected():
    lock = _mutated()
    lock["topology_contract"]["physical_edge_deletion"]["allowed"] = True
    _invalid(lock, "physical edge deletion")


def test_witness_pruning_wording_required():
    lock = _mutated()
    lock["topology_contract"]["required_mainline_wording"] = "edges may be pruned"
    _invalid(lock, "topology wording")


def test_path_starts_at_hop_2():
    assert _lock()["path_contract"]["allowed_hops"]["start"] == 2


def test_path_flattening_rejected():
    lock = _mutated()
    lock["path_contract"]["distance_flattening"]["allowed"] = True
    _invalid(lock, "path flattening")


def test_path_lstm_rejected():
    lock = _mutated()
    lock["path_contract"]["path_sequence_lstm"]["allowed"] = True
    _invalid(lock, "path LSTM")


def test_exact_zero_unsupported_path_update_required():
    lock = _mutated()
    lock["path_contract"]["aggregation"]["empty_support_update"] = "learned_bias"
    _invalid(lock, "path empty support")


def test_cc_witness_incidence_required():
    assert _lock()["cycle_contract"]["main_representation"] == "chordless_cycle_witness_incidence"


def test_rotation_reversal_invariance_required():
    invariant_to = set(_lock()["cycle_contract"]["canonicalization"]["invariant_to"])
    assert invariant_to == {"cyclic rotation", "orientation reversal"}


def test_duplicate_cycle_witnesses_rejected():
    lock = _mutated()
    lock["cycle_contract"]["canonicalization"]["duplicate_witnesses"] = "allowed"
    _invalid(lock, "duplicate cycle witnesses")


def test_length_bin_main_representation_rejected():
    lock = _mutated()
    lock["cycle_contract"]["main_representation"] = "cycle_length_bins"
    _invalid(lock, "cycle main representation")


def test_per_layer_injection_required():
    assert _lock()["cycle_contract"]["main_injection"] == "per GNN layer"


def test_post_backbone_only_main_injection_rejected():
    lock = _mutated()
    lock["fusion_contract"]["requirements"]["no_post_backbone_only_structural_injection_in_main_model"] = False
    _invalid(lock, "no_post_backbone_only")


def test_exact_five_mainline_variants_present():
    variants = {
        k: v
        for k, v in _lock()["model_variants"].items()
        if isinstance(v, dict) and k not in {"future_ablations"}
    }
    assert tuple(variants) == contracts.MAINLINE_VARIANT_NAMES


def test_old_failed_molhiv_routes_deprecated():
    deprecated = _lock()["deprecated_variants"]
    assert "corrected_full_cem_K3_R6" in deprecated
    assert "reconstruction_gine_cc_lenbin_R11" in deprecated


def test_old_routes_not_approved_for_training():
    for name in ("corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"):
        assert _lock()["deprecated_variants"][name]["approved_for_new_training"] is False


def test_deterministic_p4_k13_case_required():
    case = _lock()["deterministic_experiments"]["required_cases"]["P4_vs_K1_3"]
    assert case["flat_CP"] == "fails under the documented k condition"


def test_graph8c_required():
    graph8c = _lock()["deterministic_experiments"]["required_cases"]["Graph8c"]
    assert graph8c["all_non_isomorphic_graphs"] is True


def test_exp_required():
    assert _lock()["deterministic_experiments"]["required_cases"]["EXP_pairs"]["required"] is True


def test_sr_required():
    assert _lock()["deterministic_experiments"]["required_cases"]["strongly_regular_graph_families"]["required"] is True


def test_cc_adequacy_audit_required_before_strictness():
    sr = _lock()["deterministic_experiments"]["required_cases"]["Shrikhande_vs_4x4_rook_graph"]
    assert sr["do_not_assume_length_bins_distinguish_it"] is True
    assert _lock()["deterministic_experiments"]["strictness_claim_enabled"] is False


def test_k_candidates_exact():
    assert _lock()["coverage_cost_selection"]["candidate_K"] == [2, 3, 4]


def test_r_candidates_exact():
    assert _lock()["coverage_cost_selection"]["candidate_R"] == [4, 5, 6, 8, 10]


def test_label_free_selection_required():
    coverage = _lock()["coverage_cost_selection"]
    assert coverage["label_free"] is True
    assert set(coverage["forbidden_inputs"]) == {"labels", "validation metrics", "test metrics"}


def test_historical_k11_default_rejected():
    lock = _mutated()
    lock["coverage_cost_selection"]["historical_k11_automatic_default_allowed"] = True
    _invalid(lock, "historical k=11")


def test_zinc_pilot_has_four_main_variants():
    assert _lock()["neural_experiment_stages"]["stage_1_zinc_12k_pilot"]["variants"] == list(contracts.ZINC_STAGE_VARIANTS)


def test_zinc_seeds_are_0_1_2():
    assert _lock()["neural_experiment_stages"]["stage_1_zinc_12k_pilot"]["seeds"] == [0, 1, 2]


def test_primary_comparison_is_full_vs_hop():
    primary = _lock()["neural_experiment_stages"]["stage_1_zinc_12k_pilot"]["primary_comparison"]
    assert primary == {"treatment": "full_csgnn_geodesic_cc", "control": "hop_gine_geodesic"}


def test_metric_direction_is_explicit():
    assert _lock()["neural_experiment_stages"]["stage_1_zinc_12k_pilot"]["metric"]["direction"] == "lower_is_better"


def test_decision_is_validation_only():
    assert _lock()["neural_experiment_stages"]["stage_1_zinc_12k_pilot"]["decision"]["validation_only"] is True


def test_test_cannot_change_decision():
    assert _lock()["neural_experiment_stages"]["stage_1_zinc_12k_pilot"]["decision"]["test_descriptive_only"] is True


def test_lstm_absent_from_main_model():
    lock = _lock()
    assert lock["cycle_contract"]["LSTM"]["allowed"] is False
    assert lock["path_contract"]["path_sequence_lstm"]["allowed"] is False


def test_preprocessing_cost_fields_required():
    fields = set(_lock()["efficiency_policy"]["structural_preprocessing"])
    assert {"wall time", "CPU time", "peak CPU RSS", "witness count", "incidence count", "cache bytes"} <= fields


def test_molecule_visualization_states_no_bond_removal():
    assert (
        _lock()["qualitative_case_studies"]["required_caption_statement"]
        == "No molecular bond is removed; only redundant higher-order witnesses are excluded."
    )


def test_final_significance_cannot_be_claimed_from_n3():
    stats = _lock()["statistical_policy"]
    assert stats["pilot"]["significance_claim_allowed"] is False
    assert stats["forbidden"]["significance_from_n3"] is True


def test_implementation_complete_remains_false():
    assert _gate()["implementation_complete"] is False


def test_neural_model_implemented_is_recorded():
    gate = _gate()
    assert gate["neural_model_implemented"] is True
    assert gate["real_dataset_neural_adapter_implemented"] is True
    assert gate["real_dataset_cache_build_approved"] is True
    assert gate["full_v4_cache_complete"] is True
    assert gate["full_v4_cache_strictly_validated"] is True
    assert gate["tiny_cpu_integration_complete"] is True
    assert gate["implementation_complete"] is False
    assert gate["zinc_pilot_v1_approval_invalidated"] is True
    assert gate["zinc_pilot_v1_approval_usable"] is False
    assert gate["zinc_pilot_v2_production_path_complete"] is False
    assert gate["prediction_head_implemented"] is True
    assert gate["training_runner_implemented"] is True
    assert gate["cpu_training_smoke_complete"] is True
    assert gate["production_contract_smoke_complete"] is True
    assert gate["zinc_three_seed_pilot_v2_approved"] is False
    assert gate["zinc_three_seed_pilot_v2_complete"] is False
    assert gate["gpu_execution_approved"] is False
    assert gate["gpu_pilot_execution_approved"] is False
    assert gate["final_seed_execution_approved"] is False
    assert gate["pruning_specificity_execution_approved"] is False
    assert gate["automatic_postprocessing_approved"] is False
    assert gate["automatic_next_phase_approved"] is False
    assert gate["neural_training_approved"] is False
    assert gate["general_neural_training_approved"] is False
    assert gate["paper_exact_reproduction_approved"] is False
    assert gate["zinc_pilot_v2_protocol_path"] == "configs/csgnn_zinc_pilot_protocol_v2.yaml"
    assert gate["zinc_pilot_v2_approval_path"] == "configs/csgnn_zinc_pilot_approval_v2.yaml"
    assert gate["selected_zinc_K"] == 4
    assert gate["selected_zinc_R"] == 6
    assert gate["accepted_zinc_cache_acceptance_path"] == "configs/csgnn_zinc_v4_cache_acceptance_v2.yaml"


def test_structural_compiler_v4_complete_is_recorded():
    assert _gate()["structural_compiler_v4_complete"] is True


def test_deterministic_experiments_complete_is_recorded():
    assert _gate()["deterministic_experiments_complete"] is True


def test_cycle_witness_status_records_d11c_result():
    gate = _gate()
    assert gate["cycle_witness_encoding_status"] == "adequate"
    assert gate["strictness_claim_status"] == "verified_on_finite_benchmark_only"


def test_neural_training_approved_remains_false():
    assert _gate()["neural_training_approved"] is False


def _fresh_import_modules() -> set[str]:
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(ROOT / 'codes')!r}); "
        "import scripts.validate_csgnn_paper_mainline; "
        "print(json.dumps(sorted(sys.modules)))"
    )
    output = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, text=True)
    return set(json.loads(output))


def test_validator_imports_no_ogb():
    modules = _fresh_import_modules()
    assert not any(name == "ogb" or name.startswith("ogb.") for name in modules)


def test_validator_imports_no_torch_geometric():
    modules = _fresh_import_modules()
    assert not any(name == "torch_geometric" or name.startswith("torch_geometric.") for name in modules)


def test_validator_invokes_no_cuda():
    modules = _fresh_import_modules()
    assert not any(name == "torch" or name.startswith("torch.") for name in modules)


def test_validator_writes_no_cache():
    cache_root = ROOT / "cache"
    before = sorted(str(path.relative_to(ROOT)) for path in cache_root.rglob("*") if path.is_file()) if cache_root.exists() else []
    report = validator.build_report(CONFIG)
    after = sorted(str(path.relative_to(ROOT)) for path in cache_root.rglob("*") if path.is_file()) if cache_root.exists() else []
    assert report["semantic_lock_complete"] is True
    assert after == before


def test_historical_pilot_files_remain_unchanged():
    snapshot_path = ROOT / "results/csgnn/paper_mainline_audit/molhiv_v3_negative_pilot_snapshot.json"
    if not snapshot_path.exists():
        return
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    for item in snapshot["sha256_inventory"]:
        path = ROOT / item["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == item["sha256"]


def test_zinc_pilot_approval_records_d11g_identity():
    gate = _gate()
    assert gate["zinc_pilot_v1_approval_invalidated"] is True
    assert gate["zinc_pilot_v2_implementation_commit"] == "ba76b5ba4ed066cb70d875e1470797c42f13284c"
    assert gate["zinc_pilot_v2_implementation_tree"] == "594abcea60588aa2aae29c31d18b8d74b9d4a8f9"
    assert gate["zinc_pilot_v2_cpu_smoke_evidence_sha256"] == "a63b5d569335d198121bafedea6dab4d2d7914020d2e138fbef19db17704ce07"
    assert gate["zinc_pilot_v2_contract_smoke_evidence_sha256"] == "28dc7a602a8664805c2a28a9141ec5fc274ff1b649002a296d17621b1c4b24a2"
    assert gate["zinc_pilot_v2_approval_invalidated"] is True
    assert gate["zinc_pilot_v2_approval_usable"] is False
    assert gate["zinc_pilot_v2_execution_approved"] is False
    assert gate["zinc_pilot_v3_production_path_complete"] is True
    assert gate["deterministic_dataloader_complete"] is True
    assert gate["structure_preload_once_complete"] is True
    assert gate["checkpoint_contract_complete"] is True
    assert gate["rng_restore_complete"] is True
    assert gate["strict_resume_complete"] is True
    assert gate["completed_run_reuse_guard_complete"] is True
    assert gate["test_data_firewall_complete"] is True
    assert gate["test_once_complete"] is True
    assert gate["run_finalization_complete"] is True
    assert gate["completion_validation_complete"] is True
    assert gate["blocked_decision_states_complete"] is True
    assert gate["cpu_training_smoke_v3_complete"] is True
    assert gate["production_contract_smoke_v3_complete"] is True
    assert gate["zinc_pilot_v3_approved"] is False
    assert gate["zinc_pilot_v3_approval_invalidated"] is True
    assert gate["zinc_pilot_v3_approval_usable"] is False
    assert gate["zinc_pilot_v3_execution_approved"] is False
    assert gate["zinc_pilot_v3_complete"] is False
    assert gate["zinc_cycle_runtime_vectorized"] is False
    assert gate["zinc_cycle_runtime_cpu_equivalence_complete"] is False
    assert gate["zinc_cycle_runtime_cuda_equivalence_complete"] is False
    assert gate["zinc_cycle_runtime_performance_gate_complete"] is False
    assert gate["zinc_pilot_v4_approved"] is False
    assert gate["zinc_pilot_v4_complete"] is False
    assert gate["zinc_pilot_v3_approval_sha256"] == "1dbe798ad0a573c0afff3b9d74e99fa168cd7e69b0b06d5a222b2d0ffbea7f3e"
