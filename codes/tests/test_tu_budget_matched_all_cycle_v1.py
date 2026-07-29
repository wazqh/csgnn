from __future__ import annotations

import json

import torch

from csgnn.tu_budget_matched_all_cycle_cache_v1 import (
    CONTROL_NAME,
    CONTROL_VARIANT,
    SELECTION_ALGORITHM,
    cycles_from_chordless_artifact,
    graph_adjacency,
    is_chordless_cycle,
    load_protocol,
    protocol_payload_sha256,
    replace_batch_cycles,
    select_budget_matched_cycles,
    source_hashes,
    stream_simple_cycles_exact_length,
    verify_frozen_inputs,
)
from csgnn.tu_stage1_cache_v1 import (
    REPO_ROOT,
    TUGraphV1,
    load_tu_graphs,
    validate_graph_cache_payload,
)
from csgnn.tu_stage1_training_v1 import (
    TUTargetAccessProbeV1,
    collate_indices,
)


def _graph(
    edges: list[tuple[int, int]],
    *,
    dataset: str = "fixture",
    graph_index: int = 0,
    label: int = 0,
) -> TUGraphV1:
    num_nodes = max(max(edge) for edge in edges) + 1
    directed: list[tuple[int, int]] = []
    degrees = [0] * num_nodes
    for left, right in edges:
        directed.extend(((left, right), (right, left)))
        degrees[left] += 1
        degrees[right] += 1
    return TUGraphV1(
        dataset=dataset,
        graph_index=graph_index,
        num_nodes=num_nodes,
        edge_index=(
            tuple(left for left, _ in directed),
            tuple(right for _, right in directed),
        ),
        label=label,
        simple_undirected_degrees=tuple(degrees),
        topology_sha256="fixture-topology",
    )


def test_budget_protocol_is_self_identifying() -> None:
    protocol, _, _ = load_protocol()
    assert (
        protocol["protocol_payload_sha256"]
        == protocol_payload_sha256(protocol)
    )


def test_control_name_does_not_claim_exact_all_cycle() -> None:
    protocol, _, _ = load_protocol()
    assert protocol["control"]["name"] == CONTROL_NAME
    assert protocol["control"]["variant"] == CONTROL_VARIANT
    assert protocol["control"]["exact_all_cycle"] is False
    assert (
        protocol["control"]["exact_all_cycle_preprocessing_resume_allowed"]
        is False
    )


def test_control_inherits_full_architecture_and_seed_zero_matrix() -> None:
    protocol, _, effective = load_protocol()
    assert effective["variants"]["core_mapping"]["CSGNN-Full"] == (
        "full_csgnn_geodesic_cc"
    )
    assert protocol["matrix"]["initialization_seeds"] == [0]
    assert protocol["matrix"]["outer_folds"] == list(range(10))


def test_frozen_stage1_and_exact_all_failure_evidence_validate() -> None:
    protocol, repair, effective = load_protocol()
    audit = verify_frozen_inputs(protocol, repair, effective)
    assert audit["stage1_training_completion"]["status"] == "complete"
    assert audit["stage1_training_self_audit"]["status"] == "valid"
    assert audit["exact_all_preprocessing_resumed"] is False


def test_source_manifest_covers_declared_control_files() -> None:
    rows = source_hashes()
    assert len(rows) == 6
    assert all(len(row["sha256"]) == 64 for row in rows)


def test_triangle_budget_is_exact_and_deterministic() -> None:
    graph = _graph([(0, 1), (1, 2), (2, 0)])
    kwargs = {
        "R": 6,
        "sampling_seed": 271828,
        "candidate_pool_multiplier": 4,
        "maximum_dfs_states_per_length": 10000,
    }
    first, first_stats = select_budget_matched_cycles(
        graph, ((0, 1, 2),), **kwargs
    )
    second, second_stats = select_budget_matched_cycles(
        graph, ((0, 1, 2),), **kwargs
    )
    assert first == second == ((0, 1, 2),)
    assert first_stats == second_stats
    assert first_stats["target_cycle_occurrences"] == 1
    assert first_stats["selected_cycle_occurrences"] == 1
    assert first_stats["target_node_cycle_incidences"] == 3
    assert first_stats["selected_node_cycle_incidences"] == 3


def test_selection_matches_tokens_and_can_change_length_histogram() -> None:
    graph = _graph(
        [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 3),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
        ]
    )
    selected, stats = select_budget_matched_cycles(
        graph,
        (
            (0, 1, 2),
            (0, 1, 3),
            (0, 2, 3),
            (1, 2, 3),
            (4, 5, 6, 7),
        ),
        R=6,
        sampling_seed=271828,
        candidate_pool_multiplier=4,
        maximum_dfs_states_per_length=10000,
    )
    assert len(selected) == 5
    assert stats["target_cycle_occurrences"] == 5
    assert stats["selected_cycle_occurrences"] == 5
    assert stats["target_cycles_by_length"] != (
        stats["selected_cycles_by_length"]
    )
    assert stats["target_node_cycle_incidences"] == 16
    assert stats["selected_node_cycle_incidences"] == 18
    assert stats["node_cycle_incidence_delta"] == 2
    assert stats["selected_chorded_cycles"] == 2


def test_candidate_stream_includes_chorded_simple_cycles() -> None:
    graph = _graph(
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (0, 2),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
        ]
    )
    adjacency = graph_adjacency(graph)
    pool, stream = stream_simple_cycles_exact_length(
        adjacency,
        dataset=graph.dataset,
        graph_index=graph.graph_index,
        length=4,
        sampling_seed=271828,
        seeded_cycles=((4, 5, 6, 7),),
        target_pool_size=4,
        maximum_dfs_states=10000,
    )
    assert stream["unique_candidates"] >= 2
    assert any(
        not is_chordless_cycle(cycle, adjacency) for cycle in pool
    )


def test_deterministic_state_budget_is_not_exact_enumeration() -> None:
    graph = _graph(
        [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 3),
        ]
    )
    pool, stream = stream_simple_cycles_exact_length(
        graph_adjacency(graph),
        dataset=graph.dataset,
        graph_index=graph.graph_index,
        length=4,
        sampling_seed=271828,
        seeded_cycles=((0, 1, 2, 3),),
        target_pool_size=10,
        maximum_dfs_states=1,
    )
    assert (0, 1, 2, 3) in pool
    assert stream["termination"] == "deterministic_state_budget_reached"
    assert SELECTION_ALGORITHM.endswith("_stream_v1")


def test_chordless_predicate_detects_a_diagonal() -> None:
    graph = _graph(
        [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    )
    adjacency = graph_adjacency(graph)
    assert is_chordless_cycle((0, 1, 2), adjacency)
    assert not is_chordless_cycle((0, 1, 2, 3), adjacency)


def test_cycle_extraction_preserves_canonical_payload_order() -> None:
    artifact = {
        "payload": {
            "cycle_nodes_flat": [0, 1, 2, 3, 4, 5, 6],
            "cycle_node_ptr": [0, 3, 7],
            "cycle_lengths": [3, 4],
        }
    }
    assert cycles_from_chordless_artifact(artifact) == (
        (0, 1, 2),
        (3, 4, 5, 6),
    )


def test_runtime_replacement_preserves_edges_and_hops() -> None:
    protocol, _, effective = load_protocol()
    graphs = load_tu_graphs(
        effective["datasets"]["root"], "IMDB-BINARY", 1000
    )
    graph = graphs[0]
    base_path = (
        REPO_ROOT
        / effective["outputs"]["cache_root"]
        / "IMDB-BINARY"
        / "graphs"
        / "000000.json"
    )
    base = validate_graph_cache_payload(
        json.loads(base_path.read_text(encoding="utf-8")),
        graph=graph,
        K=effective["structure"]["K"],
        R=effective["structure"]["R"],
    )
    probe = TUTargetAccessProbeV1()
    prepared = collate_indices(
        indices=[0],
        role="train",
        graphs=graphs,
        cache_records=[base],
        hidden_dim=effective["model"]["hidden_dim"],
        K=effective["structure"]["K"],
        R=effective["structure"]["R"],
        probe=probe,
    )
    cycles = cycles_from_chordless_artifact(base["structural_artifact"])
    record = {
        "graph_index": 0,
        "record_identity_sha256": "fixture-record",
        "selected_cycles": [list(cycle) for cycle in cycles],
    }
    replaced = replace_batch_cycles(
        prepared,
        budget_records=[record],
        hidden_dim=effective["model"]["hidden_dim"],
        K=effective["structure"]["K"],
        R=effective["structure"]["R"],
    )
    assert torch.equal(
        prepared.runtime_batch.original_edge_index,
        replaced.runtime_batch.original_edge_index,
    )
    for level in prepared.runtime_batch.hop_edge_index_by_level:
        assert torch.equal(
            prepared.runtime_batch.hop_edge_index_by_level[level],
            replaced.runtime_batch.hop_edge_index_by_level[level],
        )
    assert (
        replaced.runtime_batch.cycle_lengths.numel()
        == prepared.runtime_batch.cycle_lengths.numel()
    )
