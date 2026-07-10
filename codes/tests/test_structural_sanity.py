from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import networkx as nx
import torch

from experiments.run_structural_sanity import (
    cp_all_multiplicity_stats,
    cp_min_from_witnesses,
    compile_support_row,
    graph_fixtures,
    pair_refinement_rows,
    variant_cache_path,
)
from csgnn.cem_preprocessing import bfs_hop_edge_index
from csgnn.preprocessing import chordless_path_edges_by_hop_with_stats, original_edge_index


REPO_ROOT = Path(__file__).resolve().parents[2]


def _edge_set(edge_index: torch.Tensor | None) -> set[tuple[int, int]]:
    if edge_index is None or edge_index.numel() == 0:
        return set()
    return {tuple(map(int, edge)) for edge in edge_index.t().tolist()}


def test_bfs_equals_cp_min_on_fixtures():
    for name, graph in graph_fixtures():
        for k in (1, 2, 3, 5):
            row = compile_support_row(
                graph,
                dataset="fixtures",
                graph_id=name,
                fixture_name=name,
                k=k,
                r=5,
                cache_dir=Path("tmp") / "tests" / "structural_cache",
            )
            assert row["bfs_cp_min_equal"] is True, (name, k, row)


def test_bfs_equals_cp_min_on_random_graphs():
    for seed in range(10):
        graph = nx.gnp_random_graph(n=8, p=0.35, seed=seed)
        for k in (1, 2, 3, 5):
            row = compile_support_row(
                graph,
                dataset="random",
                graph_id=f"seed{seed}",
                fixture_name=f"seed{seed}",
                k=k,
                r=5,
                cache_dir=Path("tmp") / "tests" / "structural_cache",
            )
            assert row["bfs_cp_min_equal"] is True, (seed, k, row)


def test_theta_graph_cp_all_has_multiple_lengths():
    theta = dict(graph_fixtures())["theta_2_3"]
    cp_all, _ = chordless_path_edges_by_hop_with_stats(theta, 3)
    extra, multiple = cp_all_multiplicity_stats(cp_all, 3)
    assert (0, 1) in _edge_set(cp_all[2])
    assert (0, 1) in _edge_set(cp_all[3])
    assert extra >= 2
    assert multiple >= 2


def test_cp_flat_collapses_p4_vs_k13():
    rows = pair_refinement_rows([3])
    row = [item for item in rows if item["method"] == "pathmask_cp_flat"][0]
    assert row["distinguished"] is False


def test_bfs_distinguishes_p4_vs_k13():
    rows = pair_refinement_rows([3])
    row = [item for item in rows if item["method"] == "pathmask_bfs"][0]
    assert row["distinguished"] is True


def test_cp_min_distinguishes_p4_vs_k13():
    rows = pair_refinement_rows([3])
    row = [item for item in rows if item["method"] == "pathmask_cp_min"][0]
    assert row["distinguished"] is True


def test_edge_index_preserved():
    graph = nx.Graph()
    graph.add_nodes_from(range(4))
    graph.add_edges_from([(0, 1), (1, 2)])
    before = original_edge_index(graph)
    row = compile_support_row(
        graph,
        dataset="toy",
        graph_id="edge_preserved",
        fixture_name="edge_preserved",
        k=3,
        r=5,
        cache_dir=Path("tmp") / "tests" / "structural_cache",
    )
    after = original_edge_index(graph)
    assert row["edge_index_preserved"] is True
    assert torch.equal(before, after)


def test_pathmask_cache_keys_distinct():
    graph = nx.path_graph(4)
    paths = [
        variant_cache_path(graph, dataset="toy", graph_id="p4", k=3, r=5, pathmask_backend=backend, cache_dir=Path("tmp") / "tests")
        for backend in ("bfs_hop_strata", "cp_min_distance", "cp_all_witness", "cp_flat")
    ]
    assert len(set(map(str, paths))) == 4


def test_k_and_r_cache_keys_independent():
    graph = nx.path_graph(4)
    base = variant_cache_path(graph, dataset="toy", graph_id="p4", k=3, r=5, pathmask_backend="bfs_hop_strata", cache_dir=Path("tmp") / "tests")
    changed_k = variant_cache_path(graph, dataset="toy", graph_id="p4", k=5, r=5, pathmask_backend="bfs_hop_strata", cache_dir=Path("tmp") / "tests")
    changed_r = variant_cache_path(graph, dataset="toy", graph_id="p4", k=3, r=7, pathmask_backend="bfs_hop_strata", cache_dir=Path("tmp") / "tests")
    assert base != changed_k
    assert base != changed_r
    assert changed_k != changed_r


def test_disconnected_and_isolated_graphs():
    graph = nx.Graph()
    graph.add_nodes_from(range(5))
    graph.add_edges_from([(1, 2), (2, 3)])
    cp_all, _ = chordless_path_edges_by_hop_with_stats(graph, 3)
    cp_min = cp_min_from_witnesses(cp_all, 3)
    bfs = bfs_hop_edge_index(graph, 3)
    for hop in (1, 2, 3):
        assert _edge_set(cp_min[hop]) == _edge_set(bfs[hop])


def test_empty_graph():
    graph = nx.Graph()
    graph.add_nodes_from(range(4))
    row = compile_support_row(
        graph,
        dataset="toy",
        graph_id="empty",
        fixture_name="empty",
        k=5,
        r=5,
        cache_dir=Path("tmp") / "tests" / "structural_cache",
    )
    assert row["run_status"] == "ok"
    assert row["bfs_total_support_edges"] == 0
    assert row["cp_min_total_support_edges"] == 0


def test_direct_execution_exit_code():
    save_dir = REPO_ROOT / "tmp" / "tests" / "structural_sanity_results"
    log_dir = REPO_ROOT / "tmp" / "tests" / "structural_sanity_logs"
    cache_dir = REPO_ROOT / "tmp" / "tests" / "structural_sanity_cache"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "codes" / "experiments" / "run_structural_sanity.py"),
            "--mode",
            "fixtures",
            "--k_list",
            "1",
            "--cycle_radius",
            "5",
            "--smoke",
            "--save_dir",
            str(save_dir),
            "--log_dir",
            str(log_dir),
            "--cache_dir",
            str(cache_dir),
        ],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
