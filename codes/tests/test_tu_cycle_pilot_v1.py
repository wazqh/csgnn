from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import uuid

from csgnn.structural_compiler_v4 import (
    CompilerBudgets,
    enumerate_chordless_cycles_v4,
    normalize_topology_v4,
)
from csgnn.tu_cycle_pilot_v1 import (
    DEFAULT_PROTOCOL_PATH,
    REPO_ROOT,
    GraphInput,
    ResourceLimits,
    build_cycle_cache,
    canonical_cycle,
    deterministic_profile_indices,
    enumerate_bounded_cycles_v1,
    load_protocol,
    sha256_payload,
    summarize_complete_caches,
    validate_complete_cache,
)


def _edge_index(edges: list[tuple[int, int]]) -> list[list[int]]:
    directed = []
    for u, v in edges:
        directed.extend(((u, v), (v, u)))
    return [
        [u for u, _ in directed],
        [v for _, v in directed],
    ]


def _limits(cache_bytes: int = 2**30) -> ResourceLimits:
    return ResourceLimits(
        max_wall_seconds=60.0,
        max_peak_rss_bytes=2**50,
        max_serialized_cache_bytes=cache_bytes,
        mem_available_bytes_at_start=2**50,
        disk_available_bytes_at_start=2**50,
    )


def _tmp_root(name: str) -> Path:
    parent = REPO_ROOT / "tmp" / "tests"
    parent.mkdir(parents=True, exist_ok=True)
    root = parent / f"{name}_{uuid.uuid4().hex}"
    root.mkdir()
    return root


def test_protocol_is_stage0_cpu_only_and_exact_r6() -> None:
    protocol = load_protocol(DEFAULT_PROTOCOL_PATH)
    assert protocol["stage0"]["max_cycle_length"] == 6
    assert protocol["stage0"]["profile_graph_count"] == 100
    assert protocol["stage0"]["cycle_modes"] == ["chordless", "all"]
    assert protocol["safety"]["training_allowed"] is False
    assert protocol["safety"]["cuda_allowed"] is False
    assert protocol["safety"]["automatic_stage1_allowed"] is False


def test_cycle_canonicalization_is_rotation_and_reversal_invariant() -> None:
    expected = (0, 1, 2, 3)
    assert canonical_cycle([0, 1, 2, 3]) == expected
    assert canonical_cycle([2, 3, 0, 1]) == expected
    assert canonical_cycle([0, 3, 2, 1]) == expected


def test_square_with_diagonal_separates_chordless_and_all() -> None:
    edges = _edge_index([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    chordless = enumerate_bounded_cycles_v1(
        edges,
        num_nodes=4,
        cycle_mode="chordless",
        max_cycle_length=6,
    )
    all_cycles = enumerate_bounded_cycles_v1(
        edges,
        num_nodes=4,
        cycle_mode="all",
        max_cycle_length=6,
    )
    assert chordless.cycles == ((0, 1, 2), (0, 2, 3))
    assert all_cycles.cycles == (
        (0, 1, 2),
        (0, 2, 3),
        (0, 1, 2, 3),
    )
    assert chordless.node_cycle_incidences == 6
    assert all_cycles.node_cycle_incidences == 10


def test_none_mode_has_no_cycle_objects() -> None:
    result = enumerate_bounded_cycles_v1(
        _edge_index([(0, 1), (1, 2), (2, 0)]),
        num_nodes=3,
        cycle_mode="none",
        max_cycle_length=6,
    )
    assert result.cycles == ()
    assert result.cycle_occurrences == 0
    assert result.node_cycle_incidences == 0


def test_duplicate_and_bidirectional_edges_do_not_duplicate_occurrences() -> None:
    edges = _edge_index([(0, 1), (1, 2), (2, 0)])
    duplicated = [edges[0] + edges[0], edges[1] + edges[1]]
    result = enumerate_bounded_cycles_v1(
        duplicated,
        num_nodes=3,
        cycle_mode="all",
        max_cycle_length=6,
    )
    assert result.cycles == ((0, 1, 2),)


def test_chordless_mode_matches_v4_compiler_on_fixture() -> None:
    edges = _edge_index(
        [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 5), (5, 3)]
    )
    topology = normalize_topology_v4(edges, num_nodes=6)
    expected = enumerate_chordless_cycles_v4(
        topology,
        6,
        budgets=CompilerBudgets(
            max_dfs_states=None,
            max_cycles=None,
            max_raw_cycle_node_incidences=None,
            max_cycle_edge_occurrences=None,
            max_compilation_seconds=None,
        ),
    )
    observed = enumerate_bounded_cycles_v1(
        edges,
        num_nodes=6,
        cycle_mode="chordless",
        max_cycle_length=6,
    )
    assert list(observed.cycles) == expected


def test_profile_indices_are_fixed_seed_paired_and_without_replacement() -> None:
    first = deterministic_profile_indices(
        1000,
        100,
        20260728,
        required_indices=(452, 999),
    )
    second = deterministic_profile_indices(
        1000,
        100,
        20260728,
        required_indices=(452, 999),
    )
    assert first == second
    assert len(first) == len(set(first)) == 100
    assert min(first) >= 0
    assert max(first) < 1000
    assert 452 in first
    assert 999 in first


def test_complete_k5_all_cycle_count_has_no_rotation_or_reversal_duplicates() -> None:
    result = enumerate_bounded_cycles_v1(
        _edge_index(
            [(u, v) for u in range(5) for v in range(u + 1, 5)]
        ),
        num_nodes=5,
        cycle_mode="all",
        max_cycle_length=6,
    )
    assert result.cycle_occurrences == 37
    assert len(set(result.cycles)) == 37


def test_cache_build_records_required_metrics_and_validates() -> None:
    root = _tmp_root("tu_cycle_cache")
    try:
        graphs = {
            0: GraphInput(0, 3, _edge_index([(0, 1), (1, 2), (2, 0)])),
            1: GraphInput(
                1,
                4,
                _edge_index([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]),
            ),
        }
        source = {"collection_sha256": "a" * 64, "files": []}
        report = build_cycle_cache(
            dataset="IMDB-BINARY",
            dataset_size=2,
            selected_graph_indices=(0, 1),
            graph_loader=graphs.__getitem__,
            dataset_source_manifest=source,
            cycle_mode="all",
            max_cycle_length=6,
            scope="profile",
            cache_root=root / "all",
            protocol_sha256="b" * 64,
            limits=_limits(),
        )
        assert report["status"] == "complete"
        assert report["number_of_cycle_occurrences"] == 4
        assert report["number_of_node_cycle_incidences"] == 13
        assert report["maximum_cycles_in_one_graph"] == 3
        assert report["maximum_incidences_in_one_graph"] == 10
        assert report["serialized_cache_size_bytes"] > 0
        assert report["training_executed"] is False
        assert report["cuda_invoked"] is False
        validated = validate_complete_cache(root / "all")
        assert validated["entries_identity_sha256"] == sha256_payload(
            validated["entries"]
        )
    finally:
        shutil.rmtree(root)


def test_cache_limit_preserves_completed_graph_progress() -> None:
    root = _tmp_root("tu_cycle_limit")
    try:
        small = GraphInput(
            0,
            3,
            _edge_index([(0, 1), (1, 2), (2, 0)]),
        )
        dense = GraphInput(
            1,
            6,
            _edge_index(
                [(u, v) for u in range(6) for v in range(u + 1, 6)]
            ),
        )
        source = {"collection_sha256": "c" * 64, "files": []}
        probe = build_cycle_cache(
            dataset="IMDB-BINARY",
            dataset_size=2,
            selected_graph_indices=(0,),
            graph_loader={0: small}.__getitem__,
            dataset_source_manifest=source,
            cycle_mode="all",
            max_cycle_length=6,
            scope="profile",
            cache_root=root / "probe",
            protocol_sha256="d" * 64,
            limits=_limits(),
        )
        first_size = int(probe["serialized_cache_size_bytes"])
        stopped = build_cycle_cache(
            dataset="IMDB-BINARY",
            dataset_size=2,
            selected_graph_indices=(0, 1),
            graph_loader={0: small, 1: dense}.__getitem__,
            dataset_source_manifest=source,
            cycle_mode="all",
            max_cycle_length=6,
            scope="profile",
            cache_root=root / "limited",
            protocol_sha256="d" * 64,
            limits=_limits(first_size + 32),
        )
        assert stopped["status"] == "stopped_resource_limit"
        assert stopped["graphs_processed"] == 1
        assert stopped["stop"]["resource_name"] == (
            "maximum_serialized_cache_bytes"
        )
        assert stopped["stop"]["partial_graph"]["graph_index"] == 1
        assert (
            stopped["stop"]["partial_graph"][
                "cycle_occurrences_enumerated"
            ]
            > 0
        )
        assert (root / "limited" / "graphs" / "graph_000000.json").is_file()
        assert not (root / "limited" / "manifest.json").exists()
    finally:
        shutil.rmtree(root)


def test_summary_requires_paired_sources_and_reports_reduction() -> None:
    root = _tmp_root("tu_cycle_summary")
    try:
        graph = GraphInput(
            0,
            4,
            _edge_index([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]),
        )
        source = {
            "collection_sha256": "e" * 64,
            "files": [],
            "structural_inventory": {"required_profile_indices": [0]},
        }
        roots = {}
        for mode in ("chordless", "all"):
            mode_root = root / mode
            roots[("IMDB-BINARY", mode)] = mode_root
            build_cycle_cache(
                dataset="IMDB-BINARY",
                dataset_size=1,
                selected_graph_indices=(0,),
                graph_loader={0: graph}.__getitem__,
                dataset_source_manifest=source,
                cycle_mode=mode,
                max_cycle_length=6,
                scope="profile",
                cache_root=mode_root,
                protocol_sha256="f" * 64,
                limits=_limits(),
            )
        summary = summarize_complete_caches(
            cache_roots=roots,
            datasets=("IMDB-BINARY",),
            cycle_modes=("chordless", "all"),
            scope="profile",
            output_json=root / "summary.json",
            output_csv=root / "summary.csv",
        )
        comparison = summary["comparisons"]["IMDB-BINARY"]
        assert comparison["paired_graph_count"] == 1
        assert math.isclose(
            comparison["cycle_occurrence_reduction_fraction"],
            1 / 3,
        )
        assert math.isclose(
            comparison["node_cycle_incidence_reduction_fraction"],
            0.4,
        )
        assert json.loads((root / "summary.json").read_text())[
            "training_executed"
        ] is False
    finally:
        shutil.rmtree(root)
