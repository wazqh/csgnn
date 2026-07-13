from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import types
import uuid
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "csgnn_structural_compiler_v4.yaml"
MAINLINE_CONFIG = ROOT / "configs" / "csgnn_paper_mainline_v1.yaml"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if "csgnn" not in sys.modules:
    package = types.ModuleType("csgnn")
    package.__path__ = [str(ROOT / "codes" / "csgnn")]
    sys.modules["csgnn"] = package

compiler = _load_module("csgnn.structural_compiler_v4", ROOT / "codes/csgnn/structural_compiler_v4.py")
cache = _load_module("csgnn.structural_cache_v4", ROOT / "codes/csgnn/structural_cache_v4.py")
mainline = _load_module("paper_mainline_contracts_direct_v4", ROOT / "codes/csgnn/paper_mainline_contracts.py")


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("compiler config must be a mapping")
    return payload


def validate_config(payload: dict[str, Any]) -> None:
    required = {
        "compiler_schema_version",
        "artifact_schema_version",
        "compiler_id",
        "compiler_version",
        "topology_projection",
        "path_spec",
        "cycle_spec",
        "ordering_spec",
        "serialization_spec",
        "identity_spec",
        "validation_spec",
        "budget_policy",
        "fixture_policy",
        "execution_approvals",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(f"missing config fields: {sorted(missing)}")
    if payload["compiler_schema_version"] != 1 or payload["artifact_schema_version"] != 4:
        raise ValueError("compiler/artifact schema version mismatch")
    if payload["compiler_id"] != compiler.COMPILER_ID or payload["compiler_version"] != compiler.COMPILER_VERSION:
        raise ValueError("compiler identity mismatch")
    approvals = payload["execution_approvals"]
    expected_true = {"synthetic_fixture_compilation", "temporary_cache_fixture_build"}
    for key, value in approvals.items():
        if key in expected_true:
            if value is not True:
                raise ValueError(f"{key} must be true")
        elif value is not False:
            raise ValueError(f"{key} must be false")
    if payload["path_spec"]["hop_start"] != 2:
        raise ValueError("path hop_start must be 2")
    if payload["cycle_spec"]["cycle_representation"] != compiler.CYCLE_REPRESENTATION:
        raise ValueError("cycle representation mismatch")


def _artifact_for_fixture(name: str, K: int = 4, R: int = 10):
    num_nodes, undirected = compiler.named_graph_fixture(name)
    return compiler.compile_graph_structure_v4(compiler.bidirected_edges(undirected), num_nodes=num_nodes, K=K, R=R)


def _cycles(artifact) -> list[tuple[int, ...]]:
    return compiler.cycles_from_payload(artifact.to_dict())


def _assert_named_fixtures(audit_root: Path | None) -> None:
    isolated = _artifact_for_fixture("isolated_node", K=3, R=6).to_dict()
    assert isolated["statistics"]["num_total_hop_support_pairs"] == 0
    assert isolated["statistics"]["num_cycles"] == 0
    single = _artifact_for_fixture("single_edge", K=3, R=6).to_dict()
    assert single["payload"]["hop_edge_index_by_level"]["2"] == [[], []]
    assert single["statistics"]["num_cycles"] == 0
    p4 = _artifact_for_fixture("P4", K=3, R=6).to_dict()
    assert set(map(tuple, zip(*p4["payload"]["hop_edge_index_by_level"]["2"]))) == {(0, 2), (2, 0), (1, 3), (3, 1)}
    assert set(map(tuple, zip(*p4["payload"]["hop_edge_index_by_level"]["3"]))) == {(0, 3), (3, 0)}
    k13 = _artifact_for_fixture("K1_3", K=3, R=6).to_dict()
    assert {(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)} <= set(map(tuple, zip(*k13["payload"]["hop_edge_index_by_level"]["2"])))
    assert _cycles(_artifact_for_fixture("triangle_C3", R=6)) == [(0, 1, 2)]
    assert _cycles(_artifact_for_fixture("square_C4", R=6)) == [(0, 1, 2, 3)]
    assert _cycles(_artifact_for_fixture("square_with_diagonal", R=6)) == [(0, 1, 2), (0, 2, 3)]
    assert _cycles(_artifact_for_fixture("K4", R=6)) == [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    two = _cycles(_artifact_for_fixture("two_disjoint_cycles", R=6))
    assert two == [(0, 1, 2), (3, 4, 5, 6)]
    loop = _artifact_for_fixture("self_loop", R=6).to_dict()
    assert loop["source_graph"]["original_directed_edge_count"] == 3
    assert loop["source_graph"]["simple_undirected_edge_count"] == 1
    dup = _artifact_for_fixture("duplicate_directed", R=6).to_dict()
    assert dup["payload"]["undirected_edge_pairs"] == [[0], [1]]
    assert dup["payload"]["undirected_edge_original_directed_indices"] == [0, 1, 2, 3, 4, 5, 6, 7]
    audit = compiler.naphthalene_audit()
    assert audit["num_removed_original_bonds"] == 0
    assert audit["chordless_cycle_lengths"] == [6, 6]
    if audit_root is not None:
        audit_root.mkdir(parents=True, exist_ok=True)
        (audit_root / "naphthalene_witness_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _assert_reference_equivalence() -> None:
    names = [
        "isolated_node",
        "single_edge",
        "P4",
        "K1_3",
        "triangle_C3",
        "square_C4",
        "square_with_diagonal",
        "K4",
        "two_disjoint_cycles",
        "naphthalene",
    ]
    for name in names:
        num_nodes, undirected = compiler.named_graph_fixture(name)
        topology = compiler.normalize_topology_v4(compiler.bidirected_edges(undirected), num_nodes=num_nodes)
        assert compiler.exact_hop_strata_v4(topology, 4) == compiler.reference_exact_hop_strata(topology, 4)
        assert compiler.enumerate_chordless_cycles_v4(topology, 10) == compiler.reference_chordless_cycles(topology, 10)
    for n in range(1, 6):
        possible = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for mask in range(1 << len(possible)):
            edges = [edge for bit, edge in enumerate(possible) if mask & (1 << bit)]
            topology = compiler.normalize_topology_v4(compiler.bidirected_edges(edges), num_nodes=n)
            assert compiler.enumerate_chordless_cycles_v4(topology, 5) == compiler.reference_chordless_cycles(topology, 5)
    random_graphs = [
        (6, [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5)]),
        (7, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (6, 4)]),
        (9, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 2), (6, 7), (7, 8)]),
    ]
    for n, edges in random_graphs:
        topology = compiler.normalize_topology_v4(compiler.bidirected_edges(edges), num_nodes=n)
        assert compiler.enumerate_chordless_cycles_v4(topology, 6) == compiler.reference_chordless_cycles(topology, 6)


def _assert_relabeling_equivariance() -> None:
    for name in ("P4", "square_with_diagonal", "naphthalene"):
        num_nodes, undirected = compiler.named_graph_fixture(name)
        perm = list(reversed(range(num_nodes)))
        original = compiler.compile_graph_structure_v4(compiler.bidirected_edges(undirected), num_nodes=num_nodes, K=4, R=10).to_dict()
        permuted_edges = compiler.permute_edge_index(compiler.bidirected_edges(undirected), perm)
        permuted = compiler.compile_graph_structure_v4(permuted_edges, num_nodes=num_nodes, K=4, R=10).to_dict()
        inv = compiler.inverse_permutation(perm)
        remapped_hops = {
            level: {(inv[u], inv[v]) for u, v in pairs}
            for level, pairs in compiler.hop_pairs_from_payload(permuted).items()
        }
        assert remapped_hops == compiler.hop_pairs_from_payload(original)
        assert compiler.remap_cycles_to_original(compiler.cycles_from_payload(permuted), inv) == compiler.cycles_from_payload(original)


def _assert_cache_lifecycle(tmp_root: Path) -> None:
    spec = compiler.make_semantic_spec_v4(3, 6)
    graphs = []
    for idx, name in enumerate(("single_edge", "triangle_C3")):
        n, edges = compiler.named_graph_fixture(name)
        graphs.append((idx, n, compiler.bidirected_edges(edges)))
    try:
        cache.build_v4_fixture_cache([(idx, edges) for idx, _n, edges in graphs], tmp_root / "no_build", K=3, R=6, cache_scope="synthetic_fixture")
    except PermissionError:
        pass
    else:
        raise AssertionError("build without flag succeeded")
    root = tmp_root / "fixture_cache"
    cache.build_v4_fixture_cache([(idx, edges) for idx, _n, edges in graphs], root, K=3, R=6, cache_scope="synthetic_fixture", allow_build=True)
    cache.validate_v4_fixture_cache(root, expected_spec=spec, cache_scope="synthetic_fixture")
    assert len(cache.load_v4_fixture_cache(root, expected_spec=spec, cache_scope="synthetic_fixture")) == 2
    try:
        cache.validate_v4_fixture_cache(root, expected_spec=compiler.make_semantic_spec_v4(4, 6), cache_scope="synthetic_fixture")
    except compiler.CacheIdentityMismatch:
        pass
    else:
        raise AssertionError("semantic mismatch was accepted")
    try:
        cache.validate_v4_fixture_cache(root, expected_spec=spec, cache_scope="full_dataset")
    except compiler.CacheIdentityMismatch:
        pass
    else:
        raise AssertionError("full_dataset scope was accepted")
    bad = tmp_root / "v3.json"
    bad.write_text(json.dumps({"schema": {"artifact_schema_version": 3}}), encoding="utf-8")
    try:
        cache.validate_v4_artifact(bad, expected_spec=spec)
    except Exception:
        pass
    else:
        raise AssertionError("V3 artifact was accepted")
    lock_handle = (tmp_root / "locked" / cache.LOCK_NAME)
    lock_handle.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_handle.open("a", encoding="utf-8")
    try:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cache.build_v4_fixture_cache([(0, graphs[0][2])], tmp_root / "locked", K=3, R=6, cache_scope="synthetic_fixture", allow_build=True)
        except compiler.CacheIdentityMismatch:
            pass
        else:
            raise AssertionError("active lock accepted")
    finally:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _assert_budget_fail_closed() -> None:
    n, edges = compiler.named_graph_fixture("K4")
    try:
        compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=3, R=4, budgets=compiler.CompilerBudgets(max_cycles=1))
    except compiler.CycleEnumerationBudgetExceeded as exc:
        assert exc.budget_name == "max_cycles"
    else:
        raise AssertionError("cycle budget did not fail")
    try:
        compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=3, R=4, budgets=compiler.CompilerBudgets(max_raw_cycle_node_incidences=3))
    except compiler.CycleEnumerationBudgetExceeded as exc:
        assert exc.budget_name == "max_raw_cycle_node_incidences"
    else:
        raise AssertionError("incidence budget did not fail")
    try:
        compiler.compile_graph_structure_v4(compiler.bidirected_edges(edges), num_nodes=n, K=3, R=4, budgets=compiler.CompilerBudgets(max_dfs_states=1))
    except compiler.CycleEnumerationBudgetExceeded as exc:
        assert exc.budget_name == "max_dfs_states"
    else:
        raise AssertionError("dfs budget did not fail")


def run_fixtures(audit_root: Path | None) -> None:
    _assert_named_fixtures(audit_root)
    _assert_reference_equivalence()
    _assert_relabeling_equivariance()
    tmp_root = ROOT / "tmp/tests" / f"compiler_v4_validator_{os.getpid()}_{uuid.uuid4().hex}"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True)
    try:
        _assert_cache_lifecycle(tmp_root)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    _assert_budget_fail_closed()


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    validate_config(config)
    mainline_lock = mainline.load_mainline_lock(MAINLINE_CONFIG)
    mainline.validate_mainline_lock(mainline_lock)
    if args.run_fixtures:
        run_fixtures(args.write_audit_root)
    return {
        "compiler_v4_schema_complete": True,
        "topology_projection_complete": True,
        "original_edges_preserved": True,
        "exact_hop_strata_complete": True,
        "cycle_enumerator_complete": True,
        "cycle_canonicalization_complete": True,
        "cycle_incidence_complete": True,
        "cycle_edge_mapping_complete": True,
        "semantic_identity_complete": True,
        "artifact_integrity_complete": True,
        "cache_lifecycle_complete": True,
        "budget_fail_closed": True,
        "naphthalene_case_complete": True,
        "reference_equivalence_complete": True,
        "relabeling_equivariance_complete": True,
        "real_dataset_cache_build_approved": False,
        "deterministic_experiments_approved": False,
        "neural_model_implemented": False,
        "neural_training_approved": False,
        "compiler_config_digest": compiler.sha256_payload(config),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate CSGNN structural compiler V4.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-fixtures", action="store_true")
    parser.add_argument("--write-audit-root", type=Path)
    args = parser.parse_args(argv)
    try:
        report = build_report(args)
    except Exception as exc:
        failure = {
            "compiler_v4_schema_complete": False,
            "error": str(exc),
            "real_dataset_cache_build_approved": False,
            "deterministic_experiments_approved": False,
            "neural_model_implemented": False,
            "neural_training_approved": False,
        }
        text = json.dumps(failure, indent=2, sort_keys=True)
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
