from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from csgnn.structural_compiler_v4 import (
    cycles_from_payload,
    named_graph_fixture,
    validate_artifact_dict_v4,
)
from csgnn.tu_cycle_pilot_v1 import sha256_payload
from csgnn.tu_stage1_cache_v1 import (
    TUGraphV1,
    load_tu_graphs,
)
from csgnn.tu_stage1_cache_v2 import (
    PRODUCTION_BACKEND,
    VERIFIER_BACKEND,
    compile_graph_structure_v2,
    enumerate_networkx_chordless_v2,
    enumerate_pruned_chordless_v2,
)
from csgnn.tu_stage1_training_v2 import load_protocol_v2


def _graph(
    graph_index: int,
    num_nodes: int,
    undirected_edges: list[tuple[int, int]],
) -> TUGraphV1:
    directed = tuple(
        edge
        for left, right in undirected_edges
        for edge in ((left, right), (right, left))
    )
    edge_index = (
        tuple(left for left, _ in directed),
        tuple(right for _, right in directed),
    )
    degrees = [0] * num_nodes
    for left, right in undirected_edges:
        if left != right:
            degrees[left] += 1
            degrees[right] += 1
    from csgnn.structural_compiler_v4 import normalize_topology_v4

    topology = normalize_topology_v4(
        edge_index,
        num_nodes=num_nodes,
    )
    return TUGraphV1(
        dataset="FIXTURE",
        graph_index=graph_index,
        num_nodes=num_nodes,
        edge_index=edge_index,
        label=0,
        simple_undirected_degrees=tuple(degrees),
        topology_sha256=topology.simple_undirected_topology_sha256,
    )


def test_v2_backends_are_explicit_and_networkx_pinned() -> None:
    assert PRODUCTION_BACKEND == (
        "networkx_chordless_cycles_3_6_1_canonical_v1"
    )
    assert VERIFIER_BACKEND == "chord_pruned_dfs_canonical_v1"
    assert nx.__version__ == "3.6.1"


def test_networkx_and_pruned_verifier_match_named_fixtures() -> None:
    for index, name in enumerate(
        (
            "isolated_node",
            "P4",
            "triangle_C3",
            "square_C4",
            "square_with_diagonal",
            "K4",
            "two_disjoint_cycles",
            "naphthalene",
        )
    ):
        num_nodes, edges = named_graph_fixture(name)
        graph = _graph(index, num_nodes, edges)
        production = enumerate_networkx_chordless_v2(
            graph.edge_index,
            num_nodes=graph.num_nodes,
            R=6,
        )
        verifier, states, _ = enumerate_pruned_chordless_v2(
            graph.edge_index,
            num_nodes=graph.num_nodes,
            R=6,
            maximum_states=5_000_000,
            maximum_seconds=30.0,
        )
        assert production == verifier
        assert states > 0


def test_v2_compiler_emits_valid_v4_payload() -> None:
    repair, _ = load_protocol_v2()
    num_nodes, edges = named_graph_fixture("naphthalene")
    graph = _graph(0, num_nodes, edges)
    artifact = compile_graph_structure_v2(
        graph,
        K=4,
        R=6,
        repair=repair["repair"],
    ).to_dict()
    validated = validate_artifact_dict_v4(artifact)
    assert validated["statistics"]["num_cycles"] == 2
    assert validated["telemetry"]["cycle_set_equivalent"] is True
    assert validated["schema"]["production_cycle_backend"] == (
        PRODUCTION_BACKEND
    )


def test_failed_dense_graph_122_is_exact_and_bounded() -> None:
    graphs = load_tu_graphs(
        "datasets/TUDataset", "IMDB-BINARY", 1000
    )
    graph = graphs[122]
    production = enumerate_networkx_chordless_v2(
        graph.edge_index,
        num_nodes=graph.num_nodes,
        R=6,
    )
    verifier, states, _ = enumerate_pruned_chordless_v2(
        graph.edge_index,
        num_nodes=graph.num_nodes,
        R=6,
        maximum_states=5_000_000,
        maximum_seconds=30.0,
    )
    assert production == verifier
    assert len(production) == 3615
    assert sum(len(cycle) for cycle in production) == 11020
    assert states == 229746
    assert sha256_payload(production) == (
        "1840d67cdf9b617b35be6fb33f8b69294b6703f33d005e554c6aff6ee4313004"
    )


def test_v2_matches_all_122_published_v1_prefix_graphs() -> None:
    graphs = load_tu_graphs(
        "datasets/TUDataset", "IMDB-BINARY", 1000
    )
    root = Path(
        "cache/csgnn/tu_stage1_v4_k4_r6/IMDB-BINARY/graphs"
    )
    paths = sorted(root.glob("*.json"))
    assert len(paths) == 122
    for path in paths:
        graph_index = int(path.stem)
        old_artifact = json.loads(
            path.read_text(encoding="utf-8")
        )["structural_artifact"]
        old_cycles = tuple(cycles_from_payload(old_artifact))
        new_cycles = enumerate_networkx_chordless_v2(
            graphs[graph_index].edge_index,
            num_nodes=graphs[graph_index].num_nodes,
            R=6,
        )
        assert old_cycles == new_cycles
