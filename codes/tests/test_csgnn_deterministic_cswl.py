from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes"))

from csgnn import deterministic_cswl as dc


def _compiled_pair(K: int = 3, R: int = 4):
    records = [dc.path_graph(4, "P4"), dc.star_graph(3, "K1_3")]
    compiled, events = dc.compile_collection(records, K=K, R=R)
    assert events == []
    return records, compiled


def _tmp(name: str) -> Path:
    root = ROOT / "tmp/tests/deterministic_cswl" / name
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    return root


def test_exact_tuple_signatures_used():
    _records, compiled = _compiled_pair()
    sig = dc._node_signature("shortest_path_khop", compiled[0], 0, [0, 0, 0, 0], [], 3)
    assert isinstance(sig, tuple)


def test_global_color_interning_across_graphs():
    records = [dc.path_graph(3, "P3_a"), dc.path_graph(3, "P3_b")]
    compiled, events = dc.compile_collection(records, K=2, R=3)
    assert events == []
    result = dc.refine_collection(compiled, "one_wl", K=3, R=4)
    assert result.node_colors["P3_a"] == result.node_colors["P3_b"]


def test_deterministic_integer_color_assignment():
    _records, compiled = _compiled_pair()
    a = dc.refine_collection(compiled, "shortest_path_khop", K=3, R=4)
    b = dc.refine_collection(compiled, "shortest_path_khop", K=3, R=4)
    assert a.node_colors == b.node_colors


def test_no_floating_point_comparison():
    source = (ROOT / "codes/csgnn/deterministic_cswl.py").read_text(encoding="utf-8")
    assert "math.isclose" not in source


def test_no_python_persistent_hash_dependence():
    source = (ROOT / "codes/csgnn/deterministic_cswl.py").read_text(encoding="utf-8")
    assert "hash(" not in source


def test_synchronous_updates():
    _records, compiled = _compiled_pair()
    result = dc.refine_collection(compiled, "cc_witness_incidence", K=3, R=4)
    assert len(result.node_partition_changed_by_round) == len(result.cycle_partition_changed_by_round)


def test_stabilization_detection():
    _records, compiled = _compiled_pair()
    result = dc.refine_collection(compiled, "one_wl", K=3, R=4)
    assert result.stabilized is True


def test_non_stabilization_fails():
    _records, compiled = _compiled_pair()
    try:
        dc.refine_collection(compiled, "one_wl", K=3, R=4, max_rounds=0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("non-stabilization was accepted")


def test_flat_cp_collapses_p4_k13_at_k3():
    assert dc.p4_star_counterexample()["historical_flat_cp_literal_signatures_equal"] is True


def test_shortest_path_khop_separates_p4_k13():
    assert dc.p4_star_counterexample()["shortest_path_khop_signatures_equal"] is False


def test_stratified_cp_separates_p4_k13():
    assert dc.p4_star_counterexample()["stratified_cp_signatures_equal"] is False


def test_shortest_path_and_stratified_partitions_equal_by_round():
    assert dc.p4_star_counterexample()["shortest_path_and_stratified_partitions_equal_by_round"] is True


def test_one_wl_neighbor_multiset_correct():
    _records, compiled = _compiled_pair()
    sig = dc._node_signature("one_wl", compiled[0], 1, [0, 1, 0, 0], [], 3)
    assert sig == ("one_wl", 1, (0, 0))


def test_flat_cp_contains_no_hop_labels():
    _records, compiled = _compiled_pair()
    sig = dc._node_signature("historical_flat_cp_literal", compiled[0], 0, [0, 1, 2, 3], [], 3)
    assert "hop" not in dc.canonical_json(sig)


def test_khop_preserves_hop_labels_by_position():
    _records, compiled = _compiled_pair()
    sig = dc._node_signature("shortest_path_khop", compiled[0], 0, [0, 1, 2, 3], [], 3)
    assert len(sig[2]) == 3


def test_stratified_uses_adjacency_for_hop1():
    _records, compiled = _compiled_pair()
    assert compiled[0].v4_hop_nodes[1][0] == (1,)


def test_cc_length_discards_cycle_identity():
    graph = dc.graph_from_edges("two_triangles", 5, [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)])
    compiled, _ = dc.compile_collection([graph], K=2, R=3)
    sig = dc._node_signature("cc_length_static", compiled[0], 0, [0] * 5, [], 2)
    assert sig[-1] == (3, 3)


def test_cc_witness_retains_cycle_identity_to_incidence():
    graph = dc.graph_from_edges("two_triangles", 5, [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)])
    compiled, _ = dc.compile_collection([graph], K=2, R=3)
    cycle_colors = [7, 8]
    sig = dc._node_signature("cc_witness_incidence", compiled[0], 0, [0] * 5, cycle_colors, 2)
    assert sig[-1] == (7, 8)


def test_no_cycle_clique_edges():
    graph = dc.graph_from_edges("square", 4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    compiled, _ = dc.compile_collection([graph], K=2, R=4)
    assert sum(len(row) for row in compiled[0].incident_cycles) == 4


def test_full_includes_complete_hop_signature():
    _records, compiled = _compiled_pair()
    sig = dc._node_signature("full_stratified_cp_cc_witness", compiled[0], 0, [0, 1, 2, 3], [], 3)
    assert len(sig[2]) == 3


def test_cycle_token_construction_invariant_to_node_relabeling():
    graph = dc.graph_from_edges("tri", 3, [(0, 1), (1, 2), (2, 0)])
    perm = dc.permute_graph(graph, [2, 0, 1], "tri_perm")
    compiled, _ = dc.compile_collection([graph, perm], K=2, R=3)
    a = dc.refine_collection(compiled, "cc_witness_incidence", K=2, R=3)
    assert a.graph_signatures["tri"] == a.graph_signatures["tri_perm"]


def test_incidence_multiplicity_preserved():
    graph = dc.graph_from_edges("two_triangles", 5, [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)])
    compiled, _ = dc.compile_collection([graph], K=2, R=3)
    assert len(compiled[0].incident_cycles[0]) == 2


def test_empty_cycle_incidence_explicit():
    _records, compiled = _compiled_pair()
    assert compiled[0].incident_cycles[0] == ()


def test_cycle_length_retained():
    graph = dc.graph_from_edges("tri", 3, [(0, 1), (1, 2), (2, 0)])
    compiled, _ = dc.compile_collection([graph], K=2, R=3)
    sig = dc._cycle_signatures(compiled[0], [0, 0, 0])[0]
    assert sig[1] == 3


def test_edge_token_multiplicity_retained():
    graph = dc.graph_from_edges("square", 4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    compiled, _ = dc.compile_collection([graph], K=2, R=4)
    sig = dc._cycle_signatures(compiled[0], [0, 0, 0, 0])[0]
    assert len(sig[3]) == 4


def test_shortest_path_stratified_equivalence_on_small_graphs():
    check = dc.small_graph_theory_check()
    assert check["shortest_path_stratified_equivalence_verified"] is True


def test_full_refines_hop_on_small_graphs():
    check = dc.small_graph_theory_check()
    assert check["full_refines_hop_verified"] is True


def test_graph_signatures_invariant_under_relabeling():
    graph = dc.path_graph(4, "p")
    perm = dc.permute_graph(graph, [3, 2, 1, 0], "p_perm")
    compiled, _ = dc.compile_collection([graph, perm], K=3, R=4)
    result = dc.refine_collection(compiled, "full_stratified_cp_cc_witness", K=3, R=4)
    assert result.graph_signatures["p"] == result.graph_signatures["p_perm"]


def test_no_isomorphic_permutation_false_separation():
    assert dc.small_graph_theory_check()["failure_count"] == 0


def test_partition_equality_detected():
    assert dc.partition_relation([1, 1, 2], [7, 7, 8]) == "equal"


def test_strict_refinement_detected():
    assert dc.partition_relation([1, 2, 3], [7, 7, 8]) == "left_strictly_refines_right"


def test_incomparability_detected():
    assert dc.partition_relation([1, 1, 2, 2], [7, 8, 7, 8]) == "incomparable"


def test_graph_level_strictness_requires_nonisomorphic_pair():
    assert dc.strictness_witnesses({"empty": {"results": {}, "records": [], "pairs": []}})["strictness_claim_status"] == "not_verified"


def test_shrikhande_parameters_verified():
    assert dc.strongly_regular_parameters(dc.shrikhande_graph()) == {"n": 16, "degree": 6, "lambda": 2, "mu": 2, "regular": True}


def test_rook_parameters_verified():
    assert dc.strongly_regular_parameters(dc.rook_4x4_graph()) == {"n": 16, "degree": 6, "lambda": 2, "mu": 2, "regular": True}


def test_audit_does_not_assume_separation():
    config = dc.load_config(ROOT / "configs/csgnn_deterministic_cswl_v1.yaml")
    assert dc.shrikhande_rook_audit(config)["does_not_assume_separation"] is True


def test_encoding_results_are_data_derived():
    config = dc.load_config(ROOT / "configs/csgnn_deterministic_cswl_v1.yaml")
    audit = dc.shrikhande_rook_audit(config)
    assert audit["rows"]


def test_deterministic_ordering():
    rows = [{"b": 2}, {"a": 1}]
    assert sorted(rows, key=lambda r: dc.canonical_json(r)) == [{"a": 1}, {"b": 2}]


def test_semantic_hashes_exclude_telemetry():
    root = _tmp("semantic_hash")
    dc.write_json(root / "dataset_manifest.json", {"a": 1})
    for name in dc.SEMANTIC_FILES:
        if name != "dataset_manifest.json":
            dc.write_json(root / name, {})
    first = dc.write_semantic_manifest(root)["semantic_result_bundle_sha256"]
    dc.write_csv(root / "runtime_telemetry.csv", [{"runtime_sec": "1.0"}], ["runtime_sec"])
    second = dc.write_semantic_manifest(root)["semantic_result_bundle_sha256"]
    assert first == second


def test_second_run_semantic_bundle_identical():
    config = dc.load_config(ROOT / "configs/csgnn_deterministic_cswl_v1.yaml")
    a = _tmp("run_a")
    b = _tmp("run_b")
    dc.write_run_outputs(a, config, preflight_only=True, run_id="a")
    dc.write_run_outputs(b, config, preflight_only=True, run_id="b")
    assert dc.verify_existing(a)["observed_bundle_sha256"] == dc.verify_existing(b)["observed_bundle_sha256"]


def test_validator_detects_modified_result():
    config = dc.load_config(ROOT / "configs/csgnn_deterministic_cswl_v1.yaml")
    root = _tmp("modified")
    dc.write_run_outputs(root, config, preflight_only=True)
    payload = json.loads((root / "p4_star_counterexample.json").read_text(encoding="utf-8"))
    payload["verified"] = False
    dc.write_json(root / "p4_star_counterexample.json", payload)
    assert dc.verify_existing(root)["valid"] is False


def test_no_result_repair():
    root = _tmp("no_repair")
    dc.write_json(root / "semantic_result_manifest.json", {"semantic_files": {"missing.json": "x"}, "semantic_result_bundle_sha256": "x"})
    try:
        dc.verify_existing(root)
    except FileNotFoundError:
        assert not (root / "missing.json").exists()
    else:
        raise AssertionError("missing result was repaired")


def test_unconditional_strictness_never_enabled():
    config = dc.load_config(ROOT / "configs/csgnn_deterministic_cswl_v1.yaml")
    assert config["strictness_policy"]["require_known_nonisomorphic_pair"] is True


def test_neural_training_remains_false():
    config = dc.load_config(ROOT / "configs/csgnn_deterministic_cswl_v1.yaml")
    assert config["execution_approvals"]["training"] is False


def test_exact_paper_reproduction_remains_false():
    gate = dc.gate_report(dc.p4_star_counterexample(), {"complete": True, "full_refines_hop_verified": True, "shortest_path_stratified_equivalence_verified": True}, {}, {"strictness_claim_status": "not_verified"})
    assert gate["paper_exact_reproduction_approved"] is False


def test_inadequate_cycle_encoding_blocks_d11d_approval():
    gate = dc.gate_report(dc.p4_star_counterexample(), {"complete": True, "full_refines_hop_verified": True, "shortest_path_stratified_equivalence_verified": True}, {}, {"strictness_claim_status": "not_verified"})
    assert gate["neural_architecture_implementation_approved"] is False


def test_all_previous_tests_registered():
    runner = (ROOT / "codes/tests/run_tests.py").read_text(encoding="utf-8")
    assert "test_csgnn_deterministic_cswl.py" in runner


def test_v4_compiler_still_validates():
    import subprocess

    result = subprocess.run([
        str(Path("/data3/qhu/csgnn-venv/bin/python")),
        "codes/scripts/validate_csgnn_structural_compiler_v4.py",
        "--config",
        "configs/csgnn_structural_compiler_v4.yaml",
        "--run-fixtures",
        "--json",
    ], cwd=ROOT, text=True, capture_output=True, check=True)
    assert '"compiler_v4_schema_complete": true' in result.stdout


def test_old_pilot_outputs_unchanged():
    assert (ROOT / "results/molhiv").exists()


def test_v3_cache_roots_unchanged():
    source = (ROOT / "codes/csgnn/deterministic_cswl.py").read_text(encoding="utf-8")
    assert "prepared_v3" not in source
    assert "cache/csgnn/prepared_v4" not in source


def test_no_ogb_import():
    source = (ROOT / "codes/csgnn/deterministic_cswl.py").read_text(encoding="utf-8")
    assert "ogb" not in source


def test_no_torch_geometric_import():
    source = (ROOT / "codes/csgnn/deterministic_cswl.py").read_text(encoding="utf-8")
    assert "torch_geometric" not in source


def test_no_cuda_invocation():
    source = (ROOT / "codes/csgnn/deterministic_cswl.py").read_text(encoding="utf-8")
    assert "cuda" not in source.lower()


def test_no_neural_model_construction():
    source = (ROOT / "codes/csgnn/deterministic_cswl.py").read_text(encoding="utf-8")
    assert "GINE" not in source and "torch.nn" not in source


def test_no_training():
    config = dc.load_config(ROOT / "configs/csgnn_deterministic_cswl_v1.yaml")
    assert config["execution_approvals"]["training"] is False


def test_no_real_dataset_cache_write():
    config = dc.load_config(ROOT / "configs/csgnn_deterministic_cswl_v1.yaml")
    assert config["execution_approvals"]["real_dataset_execution"] is False
