from __future__ import annotations

import inspect
import json
from dataclasses import replace
from pathlib import Path

import torch

from csgnn.neural_batch_v4 import (
    CSGNNGraphInputV4,
    collate_csgnn_graph_inputs_v4,
)
from csgnn.neural_csgnn_v1 import parameter_count_report
from csgnn.neural_identity_v1 import make_neural_architecture_spec_v1
from csgnn.structural_compiler_v4 import (
    bidirected_edges,
    compile_graph_structure_v4,
)
from csgnn.zinc_mechanism_controls_v1 import (
    CONDITIONAL_RUN_MATRIX,
    CONTROL_VARIANTS,
    FULL_PARAMETER_COUNT,
    FULL_REFERENCE_SUMMARY_SHA256,
    INITIAL_RUN_MATRIX,
    INITIAL_SEEDS,
    MAXIMUM_RELATIVE_PARAMETER_GAP,
    P_VARIANT,
    P_WIDE_PARAMETER_COUNT,
    P_WIDE_PATH_MLP_HIDDEN_DIM,
    P_WIDE_VARIANT,
    PROTOCOL_PATH,
    STATIC_CYCLE_LENGTHS,
    STATIC_PARAMETER_COUNT,
    STATIC_VARIANT,
    build_mechanism_control_model_v1,
    canonical_mechanism_control_identity_v1,
    full_reference_validation_by_seed_v1,
    implementation_source_manifest_v1,
    load_mechanism_protocol_v1,
    p_wide_expansion_authorized_v1,
)
from csgnn.zinc_regression_v1 import (
    ZINCRegressionBatchV1,
    node_induced_cycle_counts_by_length_v1,
)
from csgnn.zinc_training_contracts_v3 import (
    MODEL_PROFILE,
    RECOVERY_VARIANTS,
    TRAINING_PROFILE,
    file_sha256_v3,
)
from experiments import run_zinc_mechanism_controls_v1 as runner
from experiments.run_zinc_pilot_v3 import _schema, build_paired_models_v3
from scripts.aggregate_zinc_mechanism_controls_v1 import _summary
from scripts.analyze_zinc_cycle_buckets_v1 import (
    BUCKET_ORDER,
    build_bucket_summaries_v1,
    classify_cycle_bucket_v1,
    graph_cycle_features_v1,
)


ROOT = Path(__file__).resolve().parents[2]


def _assert_raises(function, text: str = "") -> Exception:
    try:
        function()
    except Exception as exc:
        if text:
            assert text in str(exc)
        return exc
    raise AssertionError("expected failure")


def _edge_tensor(edges: list[tuple[int, int]]) -> torch.Tensor:
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def _fixture_graph(
    num_nodes: int,
    undirected_edges: list[tuple[int, int]],
) -> tuple[CSGNNGraphInputV4, torch.Tensor]:
    directed_edges = bidirected_edges(undirected_edges)
    edge_index = _edge_tensor(directed_edges)
    artifact = compile_graph_structure_v4(
        directed_edges,
        num_nodes=num_nodes,
        K=4,
        R=6,
    ).to_dict()
    graph = CSGNNGraphInputV4(
        node_hidden=torch.zeros((num_nodes, 64), dtype=torch.float32),
        original_edge_index=edge_index,
        original_edge_hidden=torch.zeros(
            (edge_index.size(1), 64),
            dtype=torch.float32,
        ),
        structural_artifact=artifact,
    )
    return graph, edge_index


def _fixture_batch() -> ZINCRegressionBatchV1:
    cyclic, cyclic_edges = _fixture_graph(
        4,
        [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)],
    )
    path, path_edges = _fixture_graph(
        6,
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
    )
    structural = collate_csgnn_graph_inputs_v4(
        (cyclic, path),
        hidden_dim=64,
        K=4,
        R=6,
    )
    return ZINCRegressionBatchV1(
        node_categorical=torch.arange(10, dtype=torch.long).reshape(-1, 1),
        edge_categorical=torch.ones(
            (cyclic_edges.size(1) + path_edges.size(1), 1),
            dtype=torch.long,
        ),
        node_ptr=torch.tensor([0, 4, 10], dtype=torch.long),
        directed_edge_ptr=torch.tensor(
            [0, cyclic_edges.size(1), cyclic_edges.size(1) + path_edges.size(1)],
            dtype=torch.long,
        ),
        csgnn_batch=structural,
        targets=torch.tensor([0.25, -0.5], dtype=torch.float32),
        graph_identities=(
            {"split_local_index": 0},
            {"split_local_index": 1},
        ),
    )


def _without_cycles(batch: ZINCRegressionBatchV1) -> ZINCRegressionBatchV1:
    structural = batch.csgnn_batch
    empty = torch.empty((0,), dtype=torch.long)
    empty_index = torch.empty((2, 0), dtype=torch.long)
    stripped = replace(
        structural,
        cycle_nodes_flat=empty,
        cycle_node_ptr=torch.tensor([0], dtype=torch.long),
        cycle_lengths=empty,
        cycle_incidence_index=empty_index,
        cycle_edge_undirected_ids=empty,
        cycle_node_segment_ids=empty,
        cycle_edge_segment_ids=empty,
        cycle_incidence_node_ids=empty,
        cycle_incidence_cycle_ids=empty,
        cycle_support_mask=torch.zeros_like(structural.cycle_support_mask),
        graph_cycle_ptr=torch.zeros_like(structural.graph_cycle_ptr),
    )
    return replace(batch, csgnn_batch=stripped)


def test_protocol_freezes_exact_dataset_cache_model_training_and_matrix() -> None:
    protocol = load_mechanism_protocol_v1()
    assert protocol["model_contract"] == MODEL_PROFILE
    assert protocol["training_contract"] == TRAINING_PROFILE
    assert tuple(tuple(row) for row in protocol["controls"]["initial_run_matrix"]) == INITIAL_RUN_MATRIX
    assert tuple(
        tuple(row)
        for row in protocol["controls"]["conditional_p_wide_expansion_matrix"]
    ) == CONDITIONAL_RUN_MATRIX
    assert len(INITIAL_RUN_MATRIX) == 10
    assert set(CONTROL_VARIANTS) == {P_WIDE_VARIANT, STATIC_VARIANT}
    assert protocol["accepted_structure_cache"]["new_cycle_enumeration_allowed"] is False
    assert protocol["execution_contract"]["test_loader_forbidden_during_training"] is True
    assert protocol["execution_contract"]["checkpoint_rule_identical_to_full"] is True


def test_frozen_full_reference_is_exact_and_contains_ten_seeds() -> None:
    protocol = load_mechanism_protocol_v1()
    reference = ROOT / protocol["source_lineage"]["frozen_full_validation_summary_path"]
    assert file_sha256_v3(reference) == FULL_REFERENCE_SUMMARY_SHA256
    values = full_reference_validation_by_seed_v1()
    assert tuple(sorted(values)) == tuple(range(10))
    assert all(value > 0.0 for value in values.values())


def test_p_wide_matches_full_parameters_within_one_percent_without_cycle_branch() -> None:
    model, initialization = build_mechanism_control_model_v1(
        _schema(),
        P_WIDE_VARIANT,
        0,
    )
    report = parameter_count_report(model)
    assert report["total_trainable_parameters"] == P_WIDE_PARAMETER_COUNT
    assert initialization["parameter_counts"]["reference_full"][
        "total_trainable_parameters"
    ] == FULL_PARAMETER_COUNT
    assert (
        abs(P_WIDE_PARAMETER_COUNT - FULL_PARAMETER_COUNT) / FULL_PARAMETER_COUNT
        <= MAXIMUM_RELATIVE_PARAMETER_GAP
    )
    assert report["cycle_trainable_parameters"] == 0
    assert model.static_cycle_input is None
    assert model.core.spec.variant == P_VARIANT
    assert model.hidden_dim == MODEL_PROFILE["hidden_dim"]
    assert len(model.core.layers) == MODEL_PROFILE["num_layers"]
    assert all(layer.cycle_adapter is None for layer in model.core.layers)
    assert all(
        layer.path_adapter is not None
        and layer.path_adapter.mlp_hidden_dim == P_WIDE_PATH_MLP_HIDDEN_DIM
        for layer in model.core.layers
    )


def test_static_baseline_uses_original_p_backbone_and_nonweak_64d_embedding() -> None:
    model, initialization = build_mechanism_control_model_v1(
        _schema(),
        STATIC_VARIANT,
        0,
    )
    assert parameter_count_report(model)["total_trainable_parameters"] == STATIC_PARAMETER_COUNT
    assert initialization["parameter_counts"]["control"][
        "cycle_trainable_parameters"
    ] == 0
    assert model.core.spec.variant == P_VARIANT
    assert len(model.core.layers) == MODEL_PROFILE["num_layers"]
    assert all(layer.cycle_adapter is None for layer in model.core.layers)
    static = model.static_cycle_input
    assert static is not None
    assert static.cycle_lengths == STATIC_CYCLE_LENGTHS
    assert static.cycle_mlp[0].in_features == len(STATIC_CYCLE_LENGTHS)
    assert static.cycle_mlp[0].out_features == 128
    assert static.cycle_mlp[2].out_features == MODEL_PROFILE["hidden_dim"]
    assert static.input_fusion[0].in_features == 2 * MODEL_PROFILE["hidden_dim"]
    assert static.input_fusion[0].out_features == MODEL_PROFILE["hidden_dim"]


def test_existing_p_and_full_architecture_identity_and_checkpoints_remain_compatible() -> None:
    for variant in RECOVERY_VARIANTS:
        spec = make_neural_architecture_spec_v1(
            variant=variant,
            hidden_dim=64,
            num_layers=4,
            K=4,
            R=6,
            dropout=0.0,
            readout="sum",
        )
        assert "path_mlp_hidden_dim" not in spec.canonical_dict()
    models, _ = build_paired_models_v3(
        _schema(),
        0,
        variants=RECOVERY_VARIANTS,
    )
    for variant, model in models.items():
        checkpoint = torch.load(
            ROOT
            / "checkpoints/zinc/scientific_recovery_v1_k4_r6"
            / variant
            / "seed_0/best.pt",
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state"], strict=True)


def test_control_initialization_preserves_exact_shared_and_p_compatible_weights() -> None:
    reference, _ = build_paired_models_v3(
        _schema(),
        2,
        variants=RECOVERY_VARIANTS,
    )
    p_state = reference[P_VARIANT].state_dict()
    for variant in CONTROL_VARIANTS:
        control, initialization = build_mechanism_control_model_v1(
            _schema(),
            variant,
            2,
        )
        state = control.state_dict()
        for key, value in p_state.items():
            if key in state and state[key].shape == value.shape:
                if variant == STATIC_VARIANT or (
                    key.startswith(("node_encoder.", "edge_encoder.", "regression_head."))
                    or ".base." in key
                ):
                    assert torch.equal(state[key], value), key
        hashes = initialization["common_initialization_sha256_by_variant"]
        assert len(set(hashes.values())) == 1


def test_static_counts_are_exact_and_p_wide_is_cycle_blind() -> None:
    batch = _fixture_batch()
    stripped = _without_cycles(batch)
    counts = node_induced_cycle_counts_by_length_v1(
        batch.csgnn_batch,
        STATIC_CYCLE_LENGTHS,
    )
    assert counts.shape == (10, 4)
    assert counts[:4, 0].tolist() == [2.0, 1.0, 2.0, 1.0]
    assert torch.count_nonzero(counts[:4, 1:]).item() == 0
    assert torch.count_nonzero(counts[4:]).item() == 0

    p_wide, _ = build_mechanism_control_model_v1(_schema(), P_WIDE_VARIANT, 0)
    p_wide.eval()
    with torch.no_grad():
        original_prediction = p_wide(batch).prediction
        stripped_prediction = p_wide(stripped).prediction
    assert torch.equal(original_prediction, stripped_prediction)

    static, _ = build_mechanism_control_model_v1(_schema(), STATIC_VARIANT, 0)
    static.eval()
    with torch.no_grad():
        original = static(batch, return_diagnostics=True)
        original_counts = static.static_cycle_input.last_cycle_counts.clone()
        no_cycles = static(stripped, return_diagnostics=True)
    assert original_counts.sum().item() == 6.0
    assert static.static_cycle_input.last_cycle_counts.sum().item() == 0.0
    assert original.diagnostics["static_cycle_count_sum"] == 6.0
    assert no_cycles.diagnostics["static_cycle_count_sum"] == 0.0
    assert not torch.equal(original.graph_embedding, no_cycles.graph_embedding)


def test_both_controls_have_finite_end_to_end_gradients() -> None:
    batch = _fixture_batch()
    for variant in CONTROL_VARIANTS:
        model, _ = build_mechanism_control_model_v1(_schema(), variant, 1)
        output = model(batch)
        torch.abs(output.prediction - batch.targets).mean().backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.requires_grad
        ]
        assert gradients
        assert all(gradient is not None for gradient in gradients)
        assert all(torch.isfinite(gradient).all().item() for gradient in gradients)


def test_control_identities_are_distinct_and_bind_protocol_and_treatment() -> None:
    identities = {
        variant: canonical_mechanism_control_identity_v1(
            PROTOCOL_PATH,
            variant,
            0,
            implementation_commit="fixture-commit",
            implementation_tree="fixture-tree",
        )
        for variant in CONTROL_VARIANTS
    }
    assert len({value["run_identity_sha256"] for value in identities.values()}) == 2
    assert identities[P_WIDE_VARIANT]["model_identity"]["treatment"][
        "cycle_information"
    ] == "none"
    assert identities[STATIC_VARIANT]["model_identity"]["treatment"][
        "dynamic_cycle_channel"
    ] is False
    assert all(
        value["protocol_sha256"] == file_sha256_v3(PROTOCOL_PATH)
        and value["validation_only"] is True
        and value["test_data_accessed"] is False
        for value in identities.values()
    )


def test_p_wide_expansion_gate_requires_five_strict_full_wins() -> None:
    assert p_wide_expansion_authorized_v1([0.1, 0.2, 0.3, 0.4, 0.5]) is True
    assert p_wide_expansion_authorized_v1([0.1, 0.2, 0.3, 0.4]) is False
    assert p_wide_expansion_authorized_v1([0.1, 0.2, 0.0, 0.4, 0.5]) is False
    assert p_wide_expansion_authorized_v1([0.1, 0.2, -0.1, 0.4, 0.5]) is False
    original = runner._five_seed_gate_path
    runner._five_seed_gate_path = lambda: ROOT / "tmp/tests/definitely_missing_gate.json"
    try:
        _assert_raises(
            runner._validate_conditional_gate,
            "requires the five-seed summary",
        )
    finally:
        runner._five_seed_gate_path = original
    assert "aggregate_p_wide_five_v1" in inspect.getsource(
        runner._validate_conditional_gate
    )


def test_paired_statistics_use_positive_delta_as_full_advantage() -> None:
    summary = _summary([0.01, 0.02, 0.03, 0.04, 0.05])
    assert summary["count"] == 5
    assert summary["positive_count"] == 5
    assert summary["negative_count"] == 0
    assert summary["significance_claim_allowed"] is True
    assert summary["exact_two_sided_sign_flip_pvalue"] == 0.0625


def test_cycle_bucket_definitions_and_expected_trend_are_exact() -> None:
    assert classify_cycle_bucket_v1(0, 0) == "Acyclic"
    assert classify_cycle_bucket_v1(1, 0) == "Single-cycle"
    assert classify_cycle_bucket_v1(2, 0) == "Multi-cycle"
    assert classify_cycle_bucket_v1(2, 1) == "Overlapping-cycle"
    _assert_raises(lambda: classify_cycle_bucket_v1(0, 1), "acyclic")

    delta_by_bucket = {
        "Acyclic": 0.0,
        "Single-cycle": 0.1,
        "Multi-cycle": 0.2,
        "Overlapping-cycle": 0.3,
    }
    rows = []
    for seed in INITIAL_SEEDS:
        for split_index, bucket in enumerate(BUCKET_ORDER):
            delta = delta_by_bucket[bucket]
            rows.append({
                "seed": seed,
                "split_local_index": split_index,
                "cycle_bucket": bucket,
                "p_absolute_error": 1.0 + delta,
                "full_absolute_error": 1.0,
                "delta_p_minus_full": delta,
            })
    per_seed, aggregate = build_bucket_summaries_v1(rows)
    assert len(per_seed) == len(INITIAL_SEEDS) * len(BUCKET_ORDER)
    assert aggregate["trend_check"]["strict_expected_order_observed"] is True
    assert aggregate["trend_check"]["observed_descending_order"] == [
        "Overlapping-cycle",
        "Multi-cycle",
        "Single-cycle",
        "Acyclic",
    ]


def test_graph_cycle_features_use_cached_witness_payload_without_enumeration() -> None:
    features = graph_cycle_features_v1(_fixture_batch())
    assert features[0] == {
        "induced_cycle_count": 2,
        "maximum_induced_cycle_length": 3,
        "mean_node_cycle_participation": 1.5,
        "multi_cycle_node_count": 2,
        "total_cycle_incidences": 6,
        "cycle_bucket": "Overlapping-cycle",
    }
    assert features[1]["cycle_bucket"] == "Acyclic"
    source = inspect.getsource(graph_cycle_features_v1)
    assert "cycle_nodes_flat" in source
    assert "compile_graph_structure" not in source
    assert "enumerate" not in source


def test_training_firewall_and_source_manifest_cover_execution_and_analysis() -> None:
    training_source = inspect.getsource(runner.train_validation_only)
    assert "include_test_factory=False" in training_source
    assert "validation_only_completion=True" in training_source
    assert "prepare_real_test_only_data_v1" not in training_source
    smoke_source = inspect.getsource(runner.cpu_smoke)
    assert "max_epochs=1" in smoke_source
    assert "validation_only_completion=False" in smoke_source
    assert "approved_as_paper_observation" in smoke_source
    manifest = implementation_source_manifest_v1()
    relative_paths = {row["relative_path"] for row in manifest["files"]}
    assert {
        "codes/experiments/run_zinc_mechanism_controls_v1.py",
        "codes/scripts/aggregate_zinc_mechanism_controls_v1.py",
        "codes/scripts/analyze_zinc_cycle_buckets_v1.py",
        "scripts/run_zinc_mechanism_controls_v1.sh",
    } <= relative_paths
    launcher = (ROOT / "scripts/run_zinc_mechanism_controls_v1.sh").read_text()
    assert "for seed in 0 1 2 3 4" in launcher
    assert "for seed in 5 6 7 8 9" in launcher
    assert "p_wide_expansion_authorized" not in launcher
    assert "Pairwise" not in launcher
    assert json.loads(
        (
            ROOT
            / "results/zinc/scientific_recovery_v1_k4_r6"
            / "hop_gine_geodesic/seed_0/test_result.json"
        ).read_text()
    )["test_evaluation_count"] == 1
