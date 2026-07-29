from __future__ import annotations

import math

import torch

from csgnn.structural_compiler_v4 import compile_graph_structure_v4
from csgnn.tu_stage1_cache_v1 import TUGraphV1, graph_cache_payload
from csgnn.tu_stage1_training_v1 import (
    TUTargetAccessProbeV1,
    _exact_sign_flip_pvalue,
    _sample_std,
    batches,
    build_model,
    collate_indices,
    common_initialization_digests,
    deterministic_epoch_order,
    initialize_model_deterministically,
    protocol_payload_sha256,
)


def _protocol() -> dict:
    return {
        "model": {
            "hidden_dim": 8,
            "num_layers": 2,
            "dropout": 0.0,
            "readout": "sum",
        },
        "structure": {"K": 4, "R": 6},
        "variants": {
            "core_mapping": {
                "CSGNN-E": "base_gine",
                "CSGNN-P": "hop_gine_geodesic",
                "CSGNN-C": "cc_witness_gine",
                "CSGNN-Full": "full_csgnn_geodesic_cc",
            }
        },
        "datasets": {"num_classes": {"FIXTURE": 2}},
    }


def _graphs_and_cache() -> tuple[list[TUGraphV1], list[dict]]:
    graphs = []
    records = []
    topologies = (
        (3, ((0, 1, 1, 2, 2, 0), (1, 0, 2, 1, 0, 2))),
        (2, ((0, 1), (1, 0))),
        (1, ((), ())),
    )
    for index, (num_nodes, edge_index) in enumerate(topologies):
        artifact = compile_graph_structure_v4(
            edge_index,
            num_nodes=num_nodes,
            K=4,
            R=6,
            graph_index=index,
        )
        pairs = artifact.payload["undirected_edge_pairs"]
        degrees = [0] * num_nodes
        for left, right in zip(pairs[0], pairs[1]):
            degrees[left] += 1
            degrees[right] += 1
        graph = TUGraphV1(
            dataset="FIXTURE",
            graph_index=index,
            num_nodes=num_nodes,
            edge_index=(
                tuple(edge_index[0]),
                tuple(edge_index[1]),
            ),
            label=index % 2,
            simple_undirected_degrees=tuple(degrees),
            topology_sha256=artifact.source_graph[
                "simple_undirected_topology_sha256"
            ],
        )
        graphs.append(graph)
        records.append(graph_cache_payload(graph, artifact.to_dict()))
    return graphs, records


def test_target_probe_fails_closed_before_freeze() -> None:
    probe = TUTargetAccessProbeV1()
    try:
        probe.access("test", 1)
    except Exception as error:
        assert "before checkpoint" in str(error)
    else:
        raise AssertionError("pre-freeze test access was accepted")
    assert probe.test_access_before_checkpoint_freeze


def test_target_probe_test_once() -> None:
    probe = TUTargetAccessProbeV1()
    probe.freeze_checkpoint()
    probe.start_test_inference()
    probe.access("test", 2)
    try:
        probe.start_test_inference()
    except Exception as error:
        assert "exceed one" in str(error)
    else:
        raise AssertionError("second test inference was accepted")
    assert probe.counts["test"] == 2


def test_collation_handles_cycle_edge_and_isolated_graph() -> None:
    graphs, records = _graphs_and_cache()
    probe = TUTargetAccessProbeV1()
    batch = collate_indices(
        indices=[0, 1, 2],
        role="train",
        graphs=graphs,
        cache_records=records,
        hidden_dim=8,
        K=4,
        R=6,
        probe=probe,
    )
    assert batch.runtime_batch.num_graphs == 3
    assert batch.targets.tolist() == [0, 1, 0]
    assert batch.runtime_batch.cycle_lengths.tolist() == [3]
    assert probe.counts["train"] == 3


def test_all_variants_cpu_forward_backward() -> None:
    graphs, records = _graphs_and_cache()
    for variant in ("CSGNN-E", "CSGNN-P", "CSGNN-C", "CSGNN-Full"):
        model, _ = build_model(
            _protocol(),
            dataset="FIXTURE",
            variant=variant,
            seed=0,
        )
        probe = TUTargetAccessProbeV1()
        batch = collate_indices(
            indices=[0, 1, 2],
            role="train",
            graphs=graphs,
            cache_records=records,
            hidden_dim=8,
            K=4,
            R=6,
            probe=probe,
        )
        logits, _ = model(batch)
        loss = torch.nn.functional.cross_entropy(logits, batch.targets)
        loss.backward()
        assert logits.shape == (3, 2)
        assert torch.isfinite(loss)
        assert any(
            parameter.grad is not None for parameter in model.parameters()
        )


def test_common_initialization_is_identical() -> None:
    manifests = {}
    for variant in ("CSGNN-E", "CSGNN-P", "CSGNN-C", "CSGNN-Full"):
        model, manifest = build_model(
            _protocol(),
            dataset="FIXTURE",
            variant=variant,
            seed=17,
        )
        manifests[variant] = manifest
        initialize_model_deterministically(model, 17)
    common = common_initialization_digests(manifests)
    assert "node_encoder.0.weight" in common
    assert "classifier.2.weight" in common


def test_seed_changes_initialization() -> None:
    model0, manifest0 = build_model(
        _protocol(), dataset="FIXTURE", variant="CSGNN-E", seed=0
    )
    model1, manifest1 = build_model(
        _protocol(), dataset="FIXTURE", variant="CSGNN-E", seed=1
    )
    del model0, model1
    assert (
        manifest0["initialization_identity_sha256"]
        != manifest1["initialization_identity_sha256"]
    )


def test_epoch_order_is_deterministic_and_epoch_specific() -> None:
    values = list(range(50))
    first = deterministic_epoch_order(
        values, dataset="D", fold=0, seed=0, epoch=1
    )
    second = deterministic_epoch_order(
        values, dataset="D", fold=0, seed=0, epoch=1
    )
    other = deterministic_epoch_order(
        values, dataset="D", fold=0, seed=0, epoch=2
    )
    assert first == second
    assert first != other
    assert sorted(first) == values


def test_batches_preserve_all_indices() -> None:
    result = list(batches(list(range(7)), 3))
    assert result == [[0, 1, 2], [3, 4, 5], [6]]


def test_protocol_hash_excludes_own_field() -> None:
    left = {"a": 1, "protocol_payload_sha256": "x"}
    right = {"a": 1, "protocol_payload_sha256": "y"}
    assert protocol_payload_sha256(left) == protocol_payload_sha256(right)


def test_statistics_helpers() -> None:
    assert _sample_std([1.0]) == 0.0
    pvalue = _exact_sign_flip_pvalue([1.0, 1.0])
    assert math.isclose(pvalue, 0.5)
