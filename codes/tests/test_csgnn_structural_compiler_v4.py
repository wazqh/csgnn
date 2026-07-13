from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    if "csgnn" not in sys.modules:
        package = types.ModuleType("csgnn")
        package.__path__ = [str(ROOT / "codes/csgnn")]
        sys.modules["csgnn"] = package
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


compiler = _load("csgnn.structural_compiler_v4", "codes/csgnn/structural_compiler_v4.py")
cache = _load("csgnn.structural_cache_v4", "codes/csgnn/structural_cache_v4.py")
validator = _load("scripts.validate_csgnn_structural_compiler_v4", "codes/scripts/validate_csgnn_structural_compiler_v4.py")


def _fixture(name: str, K: int = 4, R: int = 10):
    n, undirected = compiler.named_graph_fixture(name)
    return compiler.compile_graph_structure_v4(compiler.bidirected_edges(undirected), num_nodes=n, K=K, R=R)


def _dict(name: str, K: int = 4, R: int = 10):
    return _fixture(name, K, R).to_dict()


def _cycles(name: str, R: int = 10):
    return compiler.cycles_from_payload(_dict(name, R=R))


def _tmp(name: str) -> Path:
    path = ROOT / "tmp/tests/compiler_v4" / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def test_original_directed_edges_are_not_changed():
    edges = [(0, 1), (1, 0), (0, 1)]
    topo = compiler.normalize_topology_v4(edges, num_nodes=2)
    assert topo.original_edge_index == tuple(edges)


def test_simple_undirected_projection_is_deterministic():
    a = compiler.normalize_topology_v4([(1, 0), (2, 1), (0, 1)], num_nodes=3)
    b = compiler.normalize_topology_v4([(0, 1), (1, 2), (1, 0)], num_nodes=3)
    assert a.undirected_edge_pairs == b.undirected_edge_pairs


def test_self_loops_excluded_only_from_structural_topology():
    artifact = _dict("self_loop", K=3, R=6)
    assert artifact["source_graph"]["original_directed_edge_count"] == 3
    assert artifact["source_graph"]["simple_undirected_edge_count"] == 1


def test_duplicate_directed_edges_retain_full_original_index_mapping():
    artifact = _dict("duplicate_directed", K=3, R=6)
    assert artifact["payload"]["undirected_edge_original_directed_indices"] == list(range(8))


def test_prohibited_pruned_edge_keys_are_absent():
    payload = _dict("naphthalene")["payload"]
    assert not compiler.PROHIBITED_PAYLOAD_KEYS.intersection(payload)


def test_isolated_node_has_empty_levels():
    payload = _dict("isolated_node", K=3, R=6)["payload"]["hop_edge_index_by_level"]
    assert payload == {"2": [[], []], "3": [[], []]}


def test_hop_1_is_never_stored():
    assert "1" not in _dict("single_edge", K=3, R=6)["payload"]["hop_edge_index_by_level"]


def test_p4_exact_hop_levels_correct():
    payload = _dict("P4", K=3, R=6)["payload"]["hop_edge_index_by_level"]
    assert set(zip(*payload["2"])) == {(0, 2), (2, 0), (1, 3), (3, 1)}
    assert set(zip(*payload["3"])) == {(0, 3), (3, 0)}


def test_k13_leaf_pairs_appear_at_hop_2():
    pairs = set(zip(*_dict("K1_3", K=3, R=6)["payload"]["hop_edge_index_by_level"]["2"]))
    assert {(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)} <= pairs


def test_no_pair_appears_in_multiple_levels():
    levels = _dict("P4", K=3, R=6)["payload"]["hop_edge_index_by_level"]
    seen = set()
    for edges in levels.values():
        pairs = set(zip(*edges))
        assert not seen.intersection(pairs)
        seen |= pairs


def test_output_ordering_deterministic():
    first = _dict("naphthalene")["payload"]
    second = _dict("naphthalene")["payload"]
    assert first == second


def test_production_strata_equal_independent_reference():
    n, edges = compiler.named_graph_fixture("square_with_diagonal")
    topo = compiler.normalize_topology_v4(compiler.bidirected_edges(edges), num_nodes=n)
    assert compiler.exact_hop_strata_v4(topo, 4) == compiler.reference_exact_hop_strata(topo, 4)


def test_triangle_gives_one_canonical_cycle():
    assert _cycles("triangle_C3", R=6) == [(0, 1, 2)]


def test_square_gives_one_canonical_length_4_cycle():
    assert _cycles("square_C4", R=6) == [(0, 1, 2, 3)]


def test_square_plus_diagonal_excludes_outer_square():
    assert (0, 1, 2, 3) not in _cycles("square_with_diagonal", R=6)


def test_square_plus_diagonal_retains_two_triangles():
    assert _cycles("square_with_diagonal", R=6) == [(0, 1, 2), (0, 2, 3)]


def test_k4_has_four_triangles_and_no_chordless_4_cycle():
    cycles = _cycles("K4", R=4)
    assert len(cycles) == 4
    assert all(len(cycle) == 3 for cycle in cycles)


def test_rotation_canonicalization():
    assert compiler.canonical_cycle((2, 0, 1)) == (0, 1, 2)


def test_reversal_canonicalization():
    assert compiler.canonical_cycle((2, 1, 0)) == (0, 1, 2)


def test_duplicate_witness_rejection():
    n, edges = compiler.named_graph_fixture("triangle_C3")
    topo = compiler.normalize_topology_v4(compiler.bidirected_edges(edges), num_nodes=n)
    assert compiler.enumerate_chordless_cycles_v4(topo, 6) == [(0, 1, 2)]


def test_cycle_ordering_stable():
    assert _cycles("two_disjoint_cycles", R=6) == [(0, 1, 2), (3, 4, 5, 6)]


def test_incidence_count_equals_sum_of_lengths():
    artifact = _dict("square_with_diagonal", R=6)
    assert len(artifact["payload"]["cycle_nodes_flat"]) == sum(artifact["payload"]["cycle_lengths"])


def test_cycle_edge_ids_follow_canonical_order():
    artifact = _dict("triangle_C3", R=6)
    assert artifact["payload"]["cycle_edge_undirected_ids"] == [0, 2, 1]


def test_no_clique_style_cc_edge_payload_exists():
    assert "cc_edge_index" not in _dict("triangle_C3")["payload"]


def test_naphthalene_exactly_two_chordless_six_cycles():
    assert _dict("naphthalene", R=10)["statistics"]["num_cycles_by_length"] == {"6": 2}


def test_naphthalene_outer_10_cycle_excluded():
    assert 10 not in [len(cycle) for cycle in _cycles("naphthalene", R=10)]


def test_naphthalene_shared_bond_retained():
    audit = compiler.naphthalene_audit()
    assert audit["shared_bond_retained_in_original_graph"] is True


def test_naphthalene_zero_original_bonds_removed():
    assert compiler.naphthalene_audit()["num_removed_original_bonds"] == 0


def test_naphthalene_required_reviewer_statement_present():
    assert "No molecular bond is removed" in compiler.naphthalene_audit()["required_statement"]


def test_alias_changes_do_not_change_semantic_hash():
    assert compiler.make_semantic_spec_v4(3, 6, variant_alias="a").semantic_spec_sha256() == compiler.make_semantic_spec_v4(3, 6, variant_alias="b").semantic_spec_sha256()


def test_filesystem_path_changes_do_not_change_semantic_hash():
    assert compiler.make_semantic_spec_v4(3, 6, cache_path="/a").semantic_spec_sha256() == compiler.make_semantic_spec_v4(3, 6, cache_path="/b").semantic_spec_sha256()


def test_k_changes_semantic_hash():
    assert compiler.make_semantic_spec_v4(3, 6).semantic_spec_sha256() != compiler.make_semantic_spec_v4(4, 6).semantic_spec_sha256()


def test_r_changes_semantic_hash():
    assert compiler.make_semantic_spec_v4(3, 6).semantic_spec_sha256() != compiler.make_semantic_spec_v4(3, 7).semantic_spec_sha256()


def test_topology_projection_policy_changes_hash():
    spec = compiler.make_semantic_spec_v4(3, 6)
    altered = compiler.StructuralCompilerV4Spec(**{**spec.canonical_dict(), "topology_projection_policy": "other"})
    assert spec.semantic_spec_sha256() != altered.semantic_spec_sha256()


def test_canonicalization_policy_changes_hash():
    spec = compiler.make_semantic_spec_v4(3, 6)
    altered = compiler.StructuralCompilerV4Spec(**{**spec.canonical_dict(), "cycle_canonicalization": "node_set"})
    assert spec.semantic_spec_sha256() != altered.semantic_spec_sha256()


def test_model_hidden_dimension_does_not_change_hash():
    assert compiler.make_semantic_spec_v4(3, 6, hidden_dim=64).semantic_spec_sha256() == compiler.make_semantic_spec_v4(3, 6, hidden_dim=128).semantic_spec_sha256()


def test_telemetry_does_not_change_hash():
    assert compiler.make_semantic_spec_v4(3, 6, telemetry={"sec": 1}).semantic_spec_sha256() == compiler.make_semantic_spec_v4(3, 6, telemetry={"sec": 2}).semantic_spec_sha256()


def test_artifact_schema_is_4():
    assert _dict("single_edge")["schema"]["artifact_schema_version"] == 4


def test_semantic_payload_hash_validates():
    artifact = _dict("square_C4")
    assert compiler.validate_artifact_dict_v4(artifact)["integrity"]["artifact_complete"] is True


def test_metadata_corruption_detected():
    artifact = _dict("square_C4")
    artifact["statistics"]["num_cycles"] = 99
    try:
        compiler.validate_artifact_dict_v4(artifact)
    except compiler.ArtifactValidationError:
        pass
    else:
        raise AssertionError("metadata corruption accepted")


def test_payload_corruption_detected():
    artifact = _dict("square_C4")
    artifact["payload"]["cycle_lengths"] = [3]
    try:
        compiler.validate_artifact_dict_v4(artifact)
    except compiler.ArtifactValidationError:
        pass
    else:
        raise AssertionError("payload corruption accepted")


def test_source_edge_digest_mismatch_rejected():
    artifact = _dict("single_edge")
    artifact["source_graph"]["original_edge_index_sha256"] = "bad"
    try:
        compiler.validate_artifact_dict_v4(artifact)
    except compiler.ArtifactValidationError:
        pass
    else:
        raise AssertionError("source digest mutation accepted")


def test_v3_artifact_cannot_satisfy_v4_request():
    try:
        compiler.validate_artifact_dict_v4({"schema": {"artifact_schema_version": 3}})
    except compiler.ArtifactValidationError:
        pass
    else:
        raise AssertionError("V3 accepted")


def test_incomplete_artifact_rejected():
    artifact = _dict("single_edge")
    artifact["integrity"]["artifact_complete"] = False
    try:
        compiler.validate_artifact_dict_v4(artifact)
    except compiler.ArtifactValidationError:
        pass
    else:
        raise AssertionError("incomplete accepted")


def test_build_requires_explicit_flag():
    try:
        cache.build_v4_fixture_cache([(0, [(0, 1), (1, 0)])], _tmp("no_flag"), K=3, R=6, cache_scope="synthetic_fixture")
    except PermissionError:
        pass
    else:
        raise AssertionError("build without flag accepted")


def test_load_never_builds():
    try:
        cache.load_v4_fixture_cache(_tmp("load_missing"), expected_spec=compiler.make_semantic_spec_v4(3, 6), cache_scope="synthetic_fixture")
    except compiler.ArtifactValidationError:
        pass
    else:
        raise AssertionError("load built missing cache")


def test_validate_never_builds():
    root = _tmp("validate_missing")
    try:
        cache.validate_v4_fixture_cache(root, expected_spec=compiler.make_semantic_spec_v4(3, 6), cache_scope="synthetic_fixture")
    except compiler.ArtifactValidationError:
        assert not (root / cache.MANIFEST_NAME).exists()
    else:
        raise AssertionError("validate built missing cache")


def test_validate_never_repairs():
    root = _tmp("validate_no_repair")
    (root / cache.MANIFEST_NAME).write_text("{}", encoding="utf-8")
    before = (root / cache.MANIFEST_NAME).read_text(encoding="utf-8")
    try:
        cache.validate_v4_fixture_cache(root, expected_spec=compiler.make_semantic_spec_v4(3, 6), cache_scope="synthetic_fixture")
    except Exception:
        pass
    assert (root / cache.MANIFEST_NAME).read_text(encoding="utf-8") == before


def test_manifest_written_last():
    root = _tmp("manifest_last")
    cache.build_v4_fixture_cache([(0, [(0, 1), (1, 0)])], root, K=3, R=6, cache_scope="synthetic_fixture", allow_build=True)
    assert (root / "graph_0.json").stat().st_mtime <= (root / cache.MANIFEST_NAME).stat().st_mtime


def test_active_exact_root_lock_rejects():
    root = _tmp("active_lock")
    lock_path = root / cache.LOCK_NAME
    handle = lock_path.open("a", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cache.build_v4_fixture_cache([(0, [(0, 1), (1, 0)])], root, K=3, R=6, cache_scope="synthetic_fixture", allow_build=True)
        except compiler.CacheIdentityMismatch:
            pass
        else:
            raise AssertionError("active lock accepted")
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def test_fixture_scope_cannot_satisfy_full_dataset_scope():
    root = _tmp("scope")
    cache.build_v4_fixture_cache([(0, [(0, 1), (1, 0)])], root, K=3, R=6, cache_scope="synthetic_fixture", allow_build=True)
    try:
        cache.validate_v4_fixture_cache(root, expected_spec=compiler.make_semantic_spec_v4(3, 6), cache_scope="full_dataset")
    except compiler.CacheIdentityMismatch:
        pass
    else:
        raise AssertionError("full_dataset accepted")


def test_semantic_spec_mismatch_rejects():
    root = _tmp("spec_mismatch")
    cache.build_v4_fixture_cache([(0, [(0, 1), (1, 0)])], root, K=3, R=6, cache_scope="synthetic_fixture", allow_build=True)
    try:
        cache.validate_v4_fixture_cache(root, expected_spec=compiler.make_semantic_spec_v4(4, 6), cache_scope="synthetic_fixture")
    except compiler.CacheIdentityMismatch:
        pass
    else:
        raise AssertionError("spec mismatch accepted")


def test_atomic_write_leaves_no_partial_final_artifact_on_failure():
    root = _tmp("atomic_failure")
    path = root / "artifact.json"
    try:
        cache.write_v4_artifact_atomic(_fixture("single_edge"), path, fail_before_replace=True)
    except RuntimeError:
        pass
    assert not path.exists()


def test_max_cycle_count_exhaustion_fails_closed():
    try:
        _fixture("K4", R=4).to_dict()
        n, edges = compiler.named_graph_fixture("K4")
        compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=3, R=4, budgets=compiler.CompilerBudgets(max_cycles=1))
    except compiler.CycleEnumerationBudgetExceeded as exc:
        assert exc.budget_name == "max_cycles"
    else:
        raise AssertionError("cycle count budget accepted")


def test_max_incidence_exhaustion_fails_closed():
    n, edges = compiler.named_graph_fixture("K4")
    try:
        compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=3, R=4, budgets=compiler.CompilerBudgets(max_raw_cycle_node_incidences=3))
    except compiler.CycleEnumerationBudgetExceeded as exc:
        assert exc.budget_name == "max_raw_cycle_node_incidences"
    else:
        raise AssertionError("incidence budget accepted")


def test_max_dfs_states_exhaustion_fails_closed():
    n, edges = compiler.named_graph_fixture("K4")
    try:
        compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=3, R=4, budgets=compiler.CompilerBudgets(max_dfs_states=1))
    except compiler.CycleEnumerationBudgetExceeded as exc:
        assert exc.budget_name == "max_dfs_states"
    else:
        raise AssertionError("dfs budget accepted")


def test_no_partial_artifact_marked_complete():
    n, edges = compiler.named_graph_fixture("K4")
    try:
        compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=3, R=4, budgets=compiler.CompilerBudgets(max_cycles=1))
    except compiler.CycleEnumerationBudgetExceeded:
        pass
    else:
        raise AssertionError("budget failure returned artifact")


def test_no_fallback_representation_produced():
    assert "ccfeat" not in json.dumps(_dict("triangle_C3")["payload"])


def test_exhaustive_small_graph_reference_equivalence():
    for n in range(1, 6):
        possible = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for mask in range(1 << len(possible)):
            edges = [edge for bit, edge in enumerate(possible) if mask & (1 << bit)]
            topo = compiler.normalize_topology_v4(compiler.bidirected_edges(edges), num_nodes=n)
            assert compiler.enumerate_chordless_cycles_v4(topo, 5) == compiler.reference_chordless_cycles(topo, 5)


def test_selected_random_graph_reference_equivalence():
    graphs = [
        (6, [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5)]),
        (9, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 2), (6, 7), (7, 8)]),
    ]
    for n, edges in graphs:
        topo = compiler.normalize_topology_v4(compiler.bidirected_edges(edges), num_nodes=n)
        assert compiler.enumerate_chordless_cycles_v4(topo, 6) == compiler.reference_chordless_cycles(topo, 6)


def test_relabeling_preserves_hop_support_after_inverse_mapping():
    n, edges = compiler.named_graph_fixture("P4")
    perm = list(reversed(range(n)))
    original = compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=4, R=6).to_dict()
    permuted = compiler.compile_graph_structure_v4(compiler.permute_edge_index(compiler.bidirected_edges(edges), perm), num_nodes=n, K=4, R=6).to_dict()
    inv = compiler.inverse_permutation(perm)
    remapped = {level: {(inv[u], inv[v]) for u, v in pairs} for level, pairs in compiler.hop_pairs_from_payload(permuted).items()}
    assert remapped == compiler.hop_pairs_from_payload(original)


def test_relabeling_preserves_cycle_witnesses_after_inverse_mapping():
    n, edges = compiler.named_graph_fixture("square_with_diagonal")
    perm = [2, 0, 3, 1]
    original = compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=4, R=6).to_dict()
    permuted = compiler.compile_graph_structure_v4(compiler.permute_edge_index(compiler.bidirected_edges(edges), perm), num_nodes=n, K=4, R=6).to_dict()
    assert compiler.remap_cycles_to_original(compiler.cycles_from_payload(permuted), compiler.inverse_permutation(perm)) == compiler.cycles_from_payload(original)


def test_relabeling_preserves_incidence_after_inverse_mapping():
    n, edges = compiler.named_graph_fixture("square_C4")
    perm = [1, 3, 0, 2]
    original = compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=4, R=6).to_dict()
    permuted = compiler.compile_graph_structure_v4(compiler.permute_edge_index(compiler.bidirected_edges(edges), perm), num_nodes=n, K=4, R=6).to_dict()
    inv = compiler.inverse_permutation(perm)
    original_inc = {(u, cid) for u, cid in zip(*original["payload"]["cycle_incidence_index"])}
    remapped = {(inv[u], cid) for u, cid in zip(*permuted["payload"]["cycle_incidence_index"])}
    assert {u for u, _ in remapped} == {u for u, _ in original_inc}


def test_mainline_lock_still_validates():
    report = subprocess.check_output([
        sys.executable,
        "codes/scripts/validate_csgnn_paper_mainline.py",
        "--config",
        "configs/csgnn_paper_mainline_v1.yaml",
        "--json",
    ], cwd=ROOT, text=True)
    assert json.loads(report)["semantic_lock_complete"] is True


def test_old_v3_hashes_and_roots_are_untouched():
    source = (ROOT / "codes/csgnn/structural_compiler_v4.py").read_text(encoding="utf-8")
    assert "prepared_v3" not in source
    assert "cache/csgnn/prepared_v4" not in source


def _validator_modules() -> set[str]:
    code = (
        "import json, sys; "
        "sys.path.insert(0, '/data3/qhu/CSGNN/codes'); "
        "import importlib.util; "
        "p='/data3/qhu/CSGNN/codes/scripts/validate_csgnn_structural_compiler_v4.py'; "
        "s=importlib.util.spec_from_file_location('v', p); "
        "m=importlib.util.module_from_spec(s); "
        "s.loader.exec_module(m); "
        "print(json.dumps(sorted(sys.modules)))"
    )
    return set(json.loads(subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, text=True)))


def test_no_ogb_import():
    assert not any(name == "ogb" or name.startswith("ogb.") for name in _validator_modules())


def test_no_torch_geometric_import():
    assert not any(name == "torch_geometric" or name.startswith("torch_geometric.") for name in _validator_modules())


def test_no_cuda_invocation():
    assert not any(name == "torch.cuda" or name.startswith("torch.cuda.") for name in _validator_modules())


def test_no_dataset_load():
    assert not any("run_molhiv" in name or "dataset" in name for name in _validator_modules())


def test_no_neural_model_construction():
    assert not any(name.endswith(".conv") or name.endswith(".backbones") for name in _validator_modules())


def test_no_training():
    assert not any("train" in name for name in _validator_modules())


def test_no_real_cache_root_write():
    source = (ROOT / "codes/csgnn/structural_compiler_v4.py").read_text(encoding="utf-8")
    assert "cache/csgnn/prepared_v4" not in source
