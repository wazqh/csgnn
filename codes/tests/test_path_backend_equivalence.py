from __future__ import annotations

from pathlib import Path
import sys

import networkx as nx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.preprocessing import original_edge_index, preprocess_graph


OLD_BACKEND = "all_simple_paths_filter"
NEW_BACKEND = "chordless_dfs_pruned"
K_VALUES = (3, 5)


def _support_set(payload: dict, hop: int) -> set[tuple[int, int]]:
    edge_index = payload["cp_edges_by_hop"].get(hop)
    if edge_index is None or edge_index.numel() == 0:
        return set()
    return {tuple(map(int, edge)) for edge in edge_index.t().tolist()}


def _first_difference(old_payload: dict, new_payload: dict, k: int):
    for hop in range(1, k + 1):
        old = _support_set(old_payload, hop)
        new = _support_set(new_payload, hop)
        if old != new:
            return hop, sorted(old - new)[:10], sorted(new - old)[:10]
    return None


def _dense_small_graph() -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(6))
    graph.add_edges_from(
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 0),
            (0, 2),
            (1, 3),
            (3, 5),
        ]
    )
    return graph


def graph_fixtures() -> list[tuple[str, nx.Graph]]:
    square_with_diagonal = nx.Graph()
    square_with_diagonal.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])

    house = nx.Graph()
    house.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (2, 4), (3, 4)])

    fused_cycles = nx.Graph()
    fused_cycles.add_edges_from(
        [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5), (5, 2)]
    )

    disconnected = nx.disjoint_union(nx.path_graph(4), nx.cycle_graph(5))

    fixtures = [
        ("path_graph_6", nx.path_graph(6)),
        ("cycle_graph_6", nx.cycle_graph(6)),
        ("square_with_diagonal", square_with_diagonal),
        ("house_graph", house),
        ("clique_4", nx.complete_graph(4)),
        ("fused_cycles", fused_cycles),
        ("disconnected_graph", disconnected),
        ("dense_small_graph", _dense_small_graph()),
    ]
    for seed in range(5):
        graph = nx.gnp_random_graph(n=8, p=0.35, seed=seed)
        if graph.number_of_edges() > 0:
            fixtures.append((f"random_small_graph_seed{seed}", graph))
    return fixtures


def assert_backend_equivalent(name: str, graph: nx.Graph, k: int) -> None:
    old_payload = preprocess_graph(graph, k=k, path_enum_backend=OLD_BACKEND)
    new_payload = preprocess_graph(graph, k=k, path_enum_backend=NEW_BACKEND)
    diff = _first_difference(old_payload, new_payload, k)
    if diff is not None:
        hop, only_old, only_new = diff
        raise AssertionError(
            "\n".join(
                [
                    f"fixture={name}",
                    f"k={k}",
                    f"nodes={graph.number_of_nodes()} edges={graph.number_of_edges()}",
                    f"first_differing_hop={hop}",
                    f"old_only={only_old}",
                    f"new_only={only_new}",
                ]
            )
        )
    assert old_payload["num_cp_support_edges"] == new_payload["num_cp_support_edges"], name
    assert (
        old_payload["num_chordless_path_endpoint_hop_supports"]
        == new_payload["num_chordless_path_endpoint_hop_supports"]
    ), name
    feature_dim_old = sum(
        1 for hop in range(1, k + 1) if old_payload["cp_edges_by_hop"][hop].shape[0] == 2
    )
    feature_dim_new = sum(
        1 for hop in range(1, k + 1) if new_payload["cp_edges_by_hop"][hop].shape[0] == 2
    )
    assert feature_dim_old == feature_dim_new == k, name
    expected_edges = original_edge_index(nx.convert_node_labels_to_integers(graph, ordering="sorted"))
    assert torch.equal(old_payload["edge_index"], expected_edges), name
    assert torch.equal(new_payload["edge_index"], expected_edges), name


def test_path_backend_equivalence() -> None:
    for name, graph in graph_fixtures():
        for k in K_VALUES:
            assert_backend_equivalent(name, graph, k)


def main() -> None:
    test_path_backend_equivalence()
    print(f"backend equivalence passed for {len(graph_fixtures())} fixtures and k={list(K_VALUES)}")


if __name__ == "__main__":
    main()
