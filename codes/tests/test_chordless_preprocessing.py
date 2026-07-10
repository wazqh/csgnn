from pathlib import Path
from uuid import uuid4

import networkx as nx
import torch

from csgnn.preprocessing import load_or_preprocess_graph, preprocessing_cache_subdir


def _edge_set(edge_index):
    return {tuple(edge) for edge in edge_index.t().tolist()}


def test_chordless_cache_preserves_original_edges_and_stratifies_cp():
    graph = nx.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])

    run_root = Path("tmp") / "tests" / f"preprocess_{uuid4().hex}"
    cache_root = run_root / "processed_chordless"
    stats_root = run_root / "preprocess_stats"

    payload = load_or_preprocess_graph(
        graph,
        dataset="toy",
        graph_id="square_with_chord",
        k=3,
        cache_root=cache_root,
        stats_root=stats_root,
    )

    assert payload["edge_index"].shape[0] == 2
    assert (0, 2) in _edge_set(payload["edge_index"])
    assert set(payload["cp_edges_by_hop"]) == {1, 2, 3}
    assert all(payload["cp_edges_by_hop"][hop].shape[0] == 2 for hop in (1, 2, 3))
    assert payload["cc_membership"].shape[0] == 2
    assert payload["num_chord_edges"] >= 1

    cache_subdir = preprocessing_cache_subdir(k=3)
    cache_path = cache_root / "toy" / cache_subdir / "square_with_chord.pt"
    stats_path = stats_root / f"toy_{cache_subdir}.csv"
    assert cache_path.exists()
    assert stats_path.exists()

    second = load_or_preprocess_graph(
        graph,
        dataset="toy",
        graph_id="square_with_chord",
        k=3,
        cache_root=cache_root,
        stats_root=stats_root,
    )

    assert second["loaded_from_cache"] is True
    assert torch.equal(second["edge_index"], payload["edge_index"])
