from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import networkx as nx
import torch

from csgnn.cem_preprocessing import (
    bfs_hop_edge_index,
    compile_cem_artifacts,
    flat_edge_index,
    load_or_compile_cem_artifacts,
)
from csgnn.cem_variants import require_variant
from csgnn.preprocessing import original_edge_index


def _edge_set(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    if edge_index.numel() == 0:
        return set()
    return {tuple(map(int, edge)) for edge in edge_index.t().tolist()}


def test_bfs_hop_strata_are_exact_shortest_path_supports():
    graph = nx.path_graph(4)
    hops = bfs_hop_edge_index(graph, path_radius_K=3)

    assert _edge_set(hops[1]) == {(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)}
    assert (0, 2) in _edge_set(hops[2])
    assert (0, 3) in _edge_set(hops[3])
    assert (0, 3) not in _edge_set(hops[1])


def test_compile_cem_artifacts_preserves_original_edge_index_and_uses_bfs_default():
    graph = nx.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    edge_index = original_edge_index(graph)

    artifacts = compile_cem_artifacts(
        graph,
        dataset="toy",
        graph_id="square_with_diagonal",
        path_radius_K=3,
        cycle_radius_R=6,
        input_edge_index=edge_index,
    )

    assert torch.equal(artifacts.edge_index_original, edge_index)
    assert artifacts.pathmask_backend == "bfs_hop_strata"
    assert artifacts.path_enum_backend == "chordless_dfs_pruned"
    assert artifacts.cycle_enum_backend == "networkx_chordless_cycles"
    assert set(artifacts.hop_edge_index) == {1, 2, 3}
    assert set(artifacts.cp_min_edge_index) == {1, 2, 3}
    assert artifacts.cp_all_witness_edge_index is None
    assert artifacts.ccfeat_binary is not None
    assert artifacts.ccfeat_count is not None
    assert artifacts.cc_membership is not None
    assert artifacts.num_cp_support_edges == sum(edges.size(1) for edges in artifacts.hop_edge_index.values())


def test_cem_cache_key_separates_path_and_cycle_radius():
    graph = nx.cycle_graph(6)
    root = Path("tmp") / "tests" / f"cem_cache_{uuid4().hex}"

    first = load_or_compile_cem_artifacts(
        graph,
        dataset="toy",
        graph_id="cycle6",
        path_radius_K=2,
        cycle_radius_R=6,
        cache_root=root,
    )
    second = load_or_compile_cem_artifacts(
        graph,
        dataset="toy",
        graph_id="cycle6",
        path_radius_K=3,
        cycle_radius_R=6,
        cache_root=root,
    )
    cached = load_or_compile_cem_artifacts(
        graph,
        dataset="toy",
        graph_id="cycle6",
        path_radius_K=2,
        cycle_radius_R=6,
        cache_root=root,
    )

    assert first.cache_key != second.cache_key
    assert first.cache_path != second.cache_path
    assert cached.cache_hit == 1
    assert cached.cache_miss == 0


def test_flat_support_discards_hop_labels_but_not_edges():
    graph = nx.path_graph(4)
    hops = bfs_hop_edge_index(graph, path_radius_K=3)
    flat = flat_edge_index(hops)

    flat_edges = _edge_set(flat)
    assert (0, 1) in flat_edges
    assert (0, 2) in flat_edges
    assert (0, 3) in flat_edges
    assert len(flat_edges) == sum(len(_edge_set(edges)) for edges in hops.values())


def test_rdkit_ring_variant_fails_explicitly():
    try:
        require_variant("rdkit_ring_feat")
    except NotImplementedError as exc:
        assert "not implemented" in str(exc)
    else:
        raise AssertionError("rdkit_ring_feat must not silently run as Full CEM")
