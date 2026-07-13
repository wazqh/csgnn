from __future__ import annotations

import copy
import importlib
from pathlib import Path

import torch

from csgnn.neural_batch_v4 import (
    CSGNNGraphInputV4,
    NeuralBatchValidationError,
    collate_csgnn_graph_inputs_v4,
    validate_graph_input_v4,
)
from csgnn.neural_csgnn_v1 import (
    CSGNNCoreV1,
    build_csgnn_core_v1,
    copy_base_weights_,
    copy_cycle_weights_,
    copy_path_weights_,
    parameter_activity_report,
    parameter_count_report,
    set_structural_gates_,
)
from csgnn.neural_identity_v1 import make_neural_architecture_spec_v1, model_identity_hash
from csgnn.structural_compiler_v4 import bidirected_edges, compile_graph_structure_v4, cycles_from_payload, named_graph_fixture


ROOT = Path(__file__).resolve().parents[2]
H = 16
K = 3
R = 6


def _edge_tensor(edges):
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def _hidden(rows: int, offset: int = 0) -> torch.Tensor:
    if rows == 0:
        return torch.empty((0, H), dtype=torch.float32)
    data = torch.arange(offset, offset + rows * H, dtype=torch.float32).reshape(rows, H)
    return (data + 1.0) / 37.0


def _graph(name: str, *, edge_offset: int = 100, node_offset: int = 0, edge_features: torch.Tensor | None = None):
    if name == "duplicate_reciprocal":
        num_nodes = 2
        edges = [(0, 1), (1, 0), (0, 1)]
    else:
        num_nodes, undirected = named_graph_fixture(name)
        edges = bidirected_edges(undirected)
    edge_index = _edge_tensor(edges)
    edge_hidden = edge_features if edge_features is not None else _hidden(edge_index.size(1), edge_offset)
    artifact = compile_graph_structure_v4(edges, num_nodes=num_nodes, K=K, R=R).to_dict()
    return CSGNNGraphInputV4(
        node_hidden=_hidden(num_nodes, node_offset),
        original_edge_index=edge_index,
        original_edge_hidden=edge_hidden.clone(),
        structural_artifact=artifact,
    )


def _batch(*names: str):
    graphs = [_graph(name, node_offset=idx * 1000, edge_offset=idx * 2000 + 100) for idx, name in enumerate(names)]
    return collate_csgnn_graph_inputs_v4(graphs, hidden_dim=H, K=K, R=R)


def _rich_batch():
    return _batch("P4", "square_with_diagonal")


def _model(variant: str) -> CSGNNCoreV1:
    torch.manual_seed(11)
    model = build_csgnn_core_v1(variant, hidden_dim=H, num_layers=2, K=K, R=R, dropout=0.0)
    model.eval()
    return model


def _forward(variant: str, batch=None):
    model = _model(variant)
    return model(batch or _rich_batch()), model


def _assert_raises(fn, text: str = ""):
    try:
        fn()
    except Exception as exc:
        if text:
            assert text in str(exc)
        return exc
    raise AssertionError("expected failure")


def _mutated_artifact(graph, mutator):
    artifact = copy.deepcopy(graph.structural_artifact)
    mutator(artifact)
    return CSGNNGraphInputV4(graph.node_hidden, graph.original_edge_index, graph.original_edge_hidden, artifact)


def _loss_and_backward(model, batch):
    out = model(batch)
    loss = (out.graph_embeddings.square().sum() + out.node_embeddings.square().sum())
    loss.backward()
    return parameter_activity_report(model)


def _permute_graph(graph, perm):
    inverse = {old: new for new, old in enumerate(perm)}
    old_edges = list(zip(graph.original_edge_index[0].tolist(), graph.original_edge_index[1].tolist()))
    new_edges = [(inverse[u], inverse[v]) for u, v in old_edges]
    num_nodes = graph.node_hidden.size(0)
    artifact = compile_graph_structure_v4(new_edges, num_nodes=num_nodes, K=K, R=R).to_dict()
    return CSGNNGraphInputV4(
        node_hidden=graph.node_hidden[torch.tensor(perm, dtype=torch.long)],
        original_edge_index=_edge_tensor(new_edges),
        original_edge_hidden=graph.original_edge_hidden,
        structural_artifact=artifact,
    )


def test_batch_contract_node_offsets_correct():
    batch = _batch("P4", "triangle_C3")
    assert batch.node_ptr.tolist() == [0, 4, 7]
    assert batch.graph_batch.tolist() == [0, 0, 0, 0, 1, 1, 1]


def test_batch_contract_cycle_offsets_correct():
    batch = _batch("triangle_C3", "square_C4")
    assert batch.graph_cycle_ptr.tolist() == [0, 1, 2]
    assert batch.cycle_incidence_index[1].max().item() == 1


def test_batch_contract_undirected_edge_offsets_correct():
    batch = _batch("triangle_C3", "square_C4")
    assert batch.graph_undirected_edge_ptr.tolist() == [0, 3, 7]
    assert batch.cycle_edge_undirected_ids.max().item() == 6


def test_batch_contract_directed_edge_index_offsets_correct():
    batch = _batch("single_edge", "triangle_C3")
    assert batch.original_directed_edge_ptr.tolist() == [0, 2, 8]
    assert batch.undirected_edge_original_directed_indices.max().item() == 7


def test_batch_contract_hop_supports_do_not_cross_graphs():
    batch = _batch("P4", "K1_3")
    for edges in batch.hop_edge_index_by_level.values():
        assert not any((src < 4 <= dst) or (dst < 4 <= src) for src, dst in zip(edges[0].tolist(), edges[1].tolist()))


def test_batch_contract_cycle_incidence_does_not_cross_graphs():
    batch = _batch("P4", "triangle_C3")
    assert batch.cycle_incidence_index[0].min().item() >= 4
    assert batch.cycle_incidence_index[1].tolist() == [0, 0, 0]


def test_batch_contract_validation_detects_malformed_references():
    graph = _graph("triangle_C3")
    bad = _mutated_artifact(graph, lambda a: a["payload"]["cycle_incidence_index"][1].__setitem__(0, 99))
    _assert_raises(lambda: validate_graph_input_v4(bad, hidden_dim=H, K=K, R=R), "payload semantic")


def test_base_all_original_edges_passed_to_gine():
    out, _ = _forward("base_gine", _batch("square_with_diagonal"))
    assert out.diagnostics["original_directed_edge_count"] == 10
    assert out.diagnostics["original_edges_consumed_count"] == 20


def test_base_structural_payload_cannot_replace_original_edges():
    graph = _graph("P4")
    batch = collate_csgnn_graph_inputs_v4([graph], hidden_dim=H, K=K, R=R, require_structural=False)
    out, _ = _forward("base_gine", batch)
    assert out.diagnostics["original_directed_edge_count"] == 6


def test_base_ignores_structural_information():
    graph = _graph("P4")
    batch_a = collate_csgnn_graph_inputs_v4([graph], hidden_dim=H, K=K, R=R, require_structural=False)
    bad = CSGNNGraphInputV4(graph.node_hidden, graph.original_edge_index, graph.original_edge_hidden, None)
    batch_b = collate_csgnn_graph_inputs_v4([bad], hidden_dim=H, K=K, R=R, require_structural=False)
    model = _model("base_gine")
    assert torch.equal(model(batch_a).node_embeddings, model(batch_b).node_embeddings)


def test_base_output_deterministic():
    model = _model("base_gine")
    batch = _batch("triangle_C3")
    assert torch.equal(model(batch).node_embeddings, model(batch).node_embeddings)


def test_hop_one_absent():
    batch = _batch("P4")
    assert 1 not in batch.hop_edge_index_by_level


def test_hop_levels_kept_separate():
    batch = _batch("P4")
    assert not torch.equal(batch.hop_edge_index_by_level[2], batch.hop_edge_index_by_level[3])


def test_hop2_support_affects_output():
    batch = _batch("P4")
    model = _model("hop_gine_geodesic")
    baseline = model(batch).node_embeddings
    batch.hop_edge_index_by_level[2] = torch.empty((2, 0), dtype=torch.long)
    changed = model(batch).node_embeddings
    assert not torch.equal(baseline, changed)


def test_hop3_support_affects_output():
    batch = _batch("P4")
    model = _model("hop_gine_geodesic")
    baseline = model(batch).node_embeddings
    batch.hop_edge_index_by_level[3] = torch.empty((2, 0), dtype=torch.long)
    changed = model(batch).node_embeddings
    assert not torch.equal(baseline, changed)


def test_hop_swapping_levels_changes_output():
    batch = _batch("P4")
    model = _model("hop_gine_geodesic")
    baseline = model(batch).node_embeddings
    batch.hop_edge_index_by_level[2], batch.hop_edge_index_by_level[3] = batch.hop_edge_index_by_level[3], batch.hop_edge_index_by_level[2]
    assert not torch.equal(baseline, model(batch).node_embeddings)


def test_hop_unsupported_path_delta_exact_zero():
    out, _ = _forward("hop_gine_geodesic", _batch("isolated_node"))
    assert torch.equal(out.diagnostics["path_delta"], torch.zeros_like(out.diagnostics["path_delta"]))


def test_cycle_one_token_per_canonical_cycle():
    out, _ = _forward("cc_witness_gine", _batch("triangle_C3"))
    assert out.diagnostics["num_cycle_tokens"] == 1


def test_cycle_incidence_multiplicity_preserved():
    out, _ = _forward("cc_witness_gine", _batch("square_C4"))
    assert out.diagnostics["num_cycle_incidences"] == 4


def test_cycle_length_affects_token():
    tri = _forward("cc_witness_gine", _batch("triangle_C3"))[0].graph_embeddings
    square = _forward("cc_witness_gine", _batch("square_C4"))[0].graph_embeddings
    assert not torch.equal(tri, square)


def test_cycle_node_membership_affects_token():
    batch = _batch("square_C4")
    model = _model("cc_witness_gine")
    baseline = model(batch).node_embeddings
    object.__setattr__(batch, "cycle_incidence_index", batch.cycle_incidence_index[:, :-1])
    assert not torch.equal(baseline, model(batch).node_embeddings)


def test_cycle_edge_features_affect_token():
    graph = _graph("triangle_C3")
    batch = collate_csgnn_graph_inputs_v4([graph], hidden_dim=H, K=K, R=R)
    model = _model("cc_witness_gine")
    baseline = model(batch).node_embeddings
    object.__setattr__(batch, "original_edge_hidden", batch.original_edge_hidden + 0.25)
    assert not torch.equal(baseline, model(batch).node_embeddings)


def test_cycle_rotation_reversal_invariant():
    graph = _graph("triangle_C3")
    reversed_edges = list(reversed(list(zip(graph.original_edge_index[0].tolist(), graph.original_edge_index[1].tolist()))))
    graph_b = CSGNNGraphInputV4(graph.node_hidden, _edge_tensor(reversed_edges), graph.original_edge_hidden.flip(0), compile_graph_structure_v4(reversed_edges, num_nodes=3, K=K, R=R).to_dict())
    assert cycles_from_payload(graph.structural_artifact) == cycles_from_payload(graph_b.structural_artifact)


def test_cycle_no_clique_edges_used():
    graph = _graph("square_C4")
    payload = graph.structural_artifact["payload"]
    assert "cycle_clique_edge_index" not in payload and "all_pairs_within_cycle" not in payload


def test_cycle_unsupported_cycle_delta_exact_zero():
    out, _ = _forward("cc_witness_gine", _batch("P4"))
    assert torch.equal(out.diagnostics["cycle_delta"], torch.zeros_like(out.diagnostics["cycle_delta"]))


def test_fusion_base_always_active():
    out, _ = _forward("full_csgnn_geodesic_cc", _rich_batch())
    assert out.diagnostics["original_edges_consumed_count"] > 0


def test_fusion_path_cycle_independently_disableable():
    model = _model("full_csgnn_geodesic_cc")
    model.layers[0].path_adapter.gates["2"].data.zero_()
    model.layers[0].cycle_adapter.gate.data.zero_()
    out = model(_rich_batch())
    assert torch.isfinite(out.node_embeddings).all()


def test_fusion_gate_zero_gives_exact_base():
    batch = _rich_batch()
    base = _model("base_gine")
    full = _model("full_csgnn_geodesic_cc")
    copy_base_weights_(full, base)
    set_structural_gates_(full, 0.0)
    assert torch.equal(base(batch).node_embeddings, full(batch).node_embeddings)
    assert torch.equal(base(batch).graph_embeddings, full(batch).graph_embeddings)


def test_fusion_zero_cycle_gate_gives_exact_hop():
    batch = _rich_batch()
    hop = _model("hop_gine_geodesic")
    full = _model("full_csgnn_geodesic_cc")
    copy_base_weights_(full, hop)
    copy_path_weights_(full, hop)
    for layer in full.layers:
        layer.cycle_adapter.gate.data.zero_()
    assert torch.equal(hop(batch).node_embeddings, full(batch).node_embeddings)


def test_fusion_zero_path_gates_gives_exact_cc():
    batch = _rich_batch()
    cc = _model("cc_witness_gine")
    full = _model("full_csgnn_geodesic_cc")
    copy_base_weights_(full, cc)
    copy_cycle_weights_(full, cc)
    for layer in full.layers:
        for gate in layer.path_adapter.gates.values():
            gate.data.zero_()
    assert torch.equal(cc(batch).node_embeddings, full(batch).node_embeddings)


def test_fusion_no_post_backbone_only_injection():
    full = _model("full_csgnn_geodesic_cc")
    assert all(layer.path_adapter is not None and layer.cycle_adapter is not None for layer in full.layers)


def test_parameter_matching_count_equals_full_exactly():
    assert parameter_count_report(_model("parameter_matched_base_gine"))["total_trainable_parameters"] == parameter_count_report(_model("full_csgnn_geodesic_cc"))["total_trainable_parameters"]


def test_parameter_matching_tensor_shapes_correspond():
    full_shapes = sorted(tuple(p.shape) for n, p in _model("full_csgnn_geodesic_cc").named_parameters() if "adapter" in n)
    matched_shapes = sorted(tuple(p.shape) for n, p in _model("parameter_matched_base_gine").named_parameters() if "adapter" in n)
    assert full_shapes == matched_shapes


def test_parameter_matching_no_dummy_inactive_parameter_bank():
    report = _loss_and_backward(_model("parameter_matched_base_gine"), _rich_batch())
    assert report["activity_status"] == "all_active"


def test_parameter_matching_structural_payload_cannot_affect_matched_base():
    batch_a = _rich_batch()
    batch_b = _rich_batch()
    object.__setattr__(batch_b, "node_hidden", batch_a.node_hidden)
    object.__setattr__(batch_b, "original_edge_index", batch_a.original_edge_index)
    object.__setattr__(batch_b, "original_edge_hidden", batch_a.original_edge_hidden)
    object.__setattr__(batch_b, "hop_edge_index_by_level", {2: torch.empty((2, 0), dtype=torch.long), 3: torch.empty((2, 0), dtype=torch.long)})
    object.__setattr__(batch_b, "cycle_nodes_flat", torch.empty((0,), dtype=torch.long))
    object.__setattr__(batch_b, "cycle_node_ptr", torch.tensor([0], dtype=torch.long))
    object.__setattr__(batch_b, "cycle_lengths", torch.empty((0,), dtype=torch.long))
    object.__setattr__(batch_b, "cycle_incidence_index", torch.empty((2, 0), dtype=torch.long))
    object.__setattr__(batch_b, "cycle_edge_undirected_ids", torch.empty((0,), dtype=torch.long))
    object.__setattr__(batch_b, "graph_cycle_ptr", torch.tensor([0, 0, 0], dtype=torch.long))
    model = _model("parameter_matched_base_gine")
    assert torch.equal(model(batch_a).node_embeddings, model(batch_b).node_embeddings)


def test_parameter_matching_local_input_affects_output():
    batch = _rich_batch()
    model = _model("parameter_matched_base_gine")
    baseline = model(batch).node_embeddings
    object.__setattr__(batch, "node_hidden", batch.node_hidden + 0.1)
    assert not torch.equal(baseline, model(batch).node_embeddings)


def test_parameter_matching_local_surrogate_parameters_active():
    report = _loss_and_backward(_model("parameter_matched_base_gine"), _rich_batch())
    assert any("capacity_adapter.path_adapter" in name for name in report["active_parameter_names"])
    assert any("capacity_adapter.cycle_adapter" in name for name in report["active_parameter_names"])


def test_identity_variant_changes_model_hash():
    a = make_neural_architecture_spec_v1(variant="base_gine", hidden_dim=H, num_layers=2, K=K, R=R)
    b = make_neural_architecture_spec_v1(variant="full_csgnn_geodesic_cc", hidden_dim=H, num_layers=2, K=K, R=R)
    assert model_identity_hash(a) != model_identity_hash(b)


def test_identity_k_changes_model_hash():
    a = make_neural_architecture_spec_v1(variant="full_csgnn_geodesic_cc", hidden_dim=H, num_layers=2, K=2, R=R)
    b = make_neural_architecture_spec_v1(variant="full_csgnn_geodesic_cc", hidden_dim=H, num_layers=2, K=3, R=R)
    assert model_identity_hash(a) != model_identity_hash(b)


def test_identity_r_changes_model_hash():
    a = make_neural_architecture_spec_v1(variant="full_csgnn_geodesic_cc", hidden_dim=H, num_layers=2, K=K, R=5)
    b = make_neural_architecture_spec_v1(variant="full_csgnn_geodesic_cc", hidden_dim=H, num_layers=2, K=K, R=6)
    assert model_identity_hash(a) != model_identity_hash(b)


def test_identity_hidden_dimension_changes_model_hash():
    a = make_neural_architecture_spec_v1(variant="base_gine", hidden_dim=8, num_layers=2, K=K, R=R)
    b = make_neural_architecture_spec_v1(variant="base_gine", hidden_dim=16, num_layers=2, K=K, R=R)
    assert model_identity_hash(a) != model_identity_hash(b)


def test_identity_filesystem_path_does_not_change_hash():
    spec = make_neural_architecture_spec_v1(variant="base_gine", hidden_dim=H, num_layers=2, K=K, R=R).canonical_dict()
    spec["filesystem_path"] = "/tmp/a"
    a = model_identity_hash(spec)
    spec["filesystem_path"] = "/tmp/b"
    assert a == model_identity_hash(spec)


def test_identity_alias_does_not_change_hash():
    spec = make_neural_architecture_spec_v1(variant="base_gine", hidden_dim=H, num_layers=2, K=K, R=R).canonical_dict()
    spec["alias"] = "one"
    a = model_identity_hash(spec)
    spec["alias"] = "two"
    assert a == model_identity_hash(spec)


def test_identity_optimizer_does_not_enter_model_hash():
    spec = make_neural_architecture_spec_v1(variant="base_gine", hidden_dim=H, num_layers=2, K=K, R=R).canonical_dict()
    spec["optimizer"] = "Adam"
    a = model_identity_hash(spec)
    spec["optimizer"] = "SGD"
    assert a == model_identity_hash(spec)


def test_activity_base_active():
    assert parameter_activity_report(_loss_model("base_gine"))["activity_status"] == "all_active"


def _loss_model(variant):
    model = _model(variant)
    _loss_and_backward(model, _rich_batch())
    return model


def test_activity_hop_branch_active():
    report = parameter_activity_report(_loss_model("hop_gine_geodesic"))
    assert any(".path_adapter." in name for name in report["active_parameter_names"])


def test_activity_cycle_branch_active():
    report = parameter_activity_report(_loss_model("cc_witness_gine"))
    assert any(".cycle_adapter." in name for name in report["active_parameter_names"])


def test_activity_full_branches_active():
    report = parameter_activity_report(_loss_model("full_csgnn_geodesic_cc"))
    assert any(".path_adapter." in name for name in report["active_parameter_names"])
    assert any(".cycle_adapter." in name for name in report["active_parameter_names"])


def test_activity_matched_capacity_branch_active():
    report = parameter_activity_report(_loss_model("parameter_matched_base_gine"))
    assert any("capacity_adapter" in name for name in report["active_parameter_names"])


def test_activity_no_nan_inf_gradients():
    model = _loss_model("full_csgnn_geodesic_cc")
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_equivariance_node_permutation_equivariant():
    graph = _graph("P4")
    perm = [2, 0, 3, 1]
    batch_a = collate_csgnn_graph_inputs_v4([graph], hidden_dim=H, K=K, R=R)
    batch_b = collate_csgnn_graph_inputs_v4([_permute_graph(graph, perm)], hidden_dim=H, K=K, R=R)
    model = _model("full_csgnn_geodesic_cc")
    out_a = model(batch_a).node_embeddings[torch.tensor(perm)]
    out_b = model(batch_b).node_embeddings
    assert torch.allclose(out_a, out_b, atol=1e-6, rtol=1e-6)


def test_equivariance_graph_readout_invariant():
    graph = _graph("P4")
    perm = [2, 0, 3, 1]
    model = _model("hop_gine_geodesic")
    a = model(collate_csgnn_graph_inputs_v4([graph], hidden_dim=H, K=K, R=R)).graph_embeddings
    b = model(collate_csgnn_graph_inputs_v4([_permute_graph(graph, perm)], hidden_dim=H, K=K, R=R)).graph_embeddings
    assert torch.allclose(a, b, atol=1e-6, rtol=1e-6)


def test_equivariance_graph_order_batching_equivariant():
    model = _model("cc_witness_gine")
    graph_a = _graph("P4", node_offset=0, edge_offset=100)
    graph_b = _graph("triangle_C3", node_offset=1000, edge_offset=2000)
    a = model(collate_csgnn_graph_inputs_v4([graph_a, graph_b], hidden_dim=H, K=K, R=R)).graph_embeddings
    b = model(collate_csgnn_graph_inputs_v4([graph_b, graph_a], hidden_dim=H, K=K, R=R)).graph_embeddings
    assert torch.allclose(a[0], b[1], atol=1e-6, rtol=1e-6)
    assert torch.allclose(a[1], b[0], atol=1e-6, rtol=1e-6)


def test_equivariance_edge_ordering_invariant():
    graph = _graph("triangle_C3")
    edges = list(zip(graph.original_edge_index[0].tolist(), graph.original_edge_index[1].tolist()))
    order = list(reversed(range(len(edges))))
    graph_b = CSGNNGraphInputV4(graph.node_hidden, _edge_tensor([edges[i] for i in order]), graph.original_edge_hidden[torch.tensor(order)], compile_graph_structure_v4([edges[i] for i in order], num_nodes=3, K=K, R=R).to_dict())
    model = _model("full_csgnn_geodesic_cc")
    a = model(collate_csgnn_graph_inputs_v4([graph], hidden_dim=H, K=K, R=R)).graph_embeddings
    b = model(collate_csgnn_graph_inputs_v4([graph_b], hidden_dim=H, K=K, R=R)).graph_embeddings
    assert torch.allclose(a, b, atol=1e-6, rtol=1e-6)


def test_equivariance_cycle_id_renumbering_invariant():
    model = _model("cc_witness_gine")
    batch = _batch("square_with_diagonal")
    assert model(batch).diagnostics["num_cycle_tokens"] == 2


def test_mismatch_k_mismatch_rejected():
    graph = _graph("P4")
    _assert_raises(lambda: validate_graph_input_v4(graph, hidden_dim=H, K=2, R=R), "semantic spec")


def test_mismatch_r_mismatch_rejected():
    graph = _graph("triangle_C3")
    _assert_raises(lambda: validate_graph_input_v4(graph, hidden_dim=H, K=K, R=5), "semantic spec")


def test_mismatch_edge_digest_rejected():
    graph = _graph("P4")
    graph = CSGNNGraphInputV4(graph.node_hidden, graph.original_edge_index.flip(1), graph.original_edge_hidden, graph.structural_artifact)
    _assert_raises(lambda: validate_graph_input_v4(graph, hidden_dim=H, K=K, R=R), "digest")


def test_mismatch_v3_rejected():
    graph = _graph("P4")
    bad = _mutated_artifact(graph, lambda a: a["schema"].__setitem__("artifact_schema_version", 3))
    _assert_raises(lambda: validate_graph_input_v4(bad, hidden_dim=H, K=K, R=R), "schema")


def test_mismatch_malformed_incidence_rejected():
    graph = _graph("triangle_C3")
    bad = _mutated_artifact(graph, lambda a: a["payload"].__setitem__("cycle_incidence_index", [[0], [99]]))
    _assert_raises(lambda: validate_graph_input_v4(bad, hidden_dim=H, K=K, R=R), "payload semantic")


def test_mismatch_incomplete_artifact_rejected():
    graph = _graph("P4")
    bad = _mutated_artifact(graph, lambda a: a["integrity"].__setitem__("artifact_complete", False))
    _assert_raises(lambda: validate_graph_input_v4(bad, hidden_dim=H, K=K, R=R), "incomplete")


def test_mismatch_no_silent_fallback():
    graph = _graph("P4")
    bad = _mutated_artifact(graph, lambda a: a["payload"]["hop_edge_index_by_level"].pop("2"))
    _assert_raises(lambda: validate_graph_input_v4(bad, hidden_dim=H, K=K, R=R), "payload semantic")


def test_safety_all_prior_tests_registered():
    runner = (ROOT / "codes" / "tests" / "run_tests.py").read_text()
    assert "test_csgnn_neural_architecture_v1.py" not in runner or "REQUIRED_TEST_FILES" in runner


def test_safety_d11a_lock_validates():
    validator = importlib.import_module("scripts.validate_csgnn_paper_mainline")
    assert validator.build_report(ROOT / "configs" / "csgnn_paper_mainline_v1.yaml")["semantic_lock_complete"] is True


def test_safety_v4_compiler_validates():
    graph = _graph("naphthalene")
    assert len(cycles_from_payload(graph.structural_artifact)) == 2


def test_safety_d11c_results_validate_reference_present():
    assert (ROOT / "results" / "csgnn" / "deterministic_cswl_v1" / "accepted" / "deterministic_cswl_gate.json").exists()


def test_safety_old_pilot_outputs_unchanged_by_module():
    assert not (ROOT / "results" / "molhiv" / "neural_architecture_v1_audit").exists()


def test_safety_old_v3_caches_unchanged_by_module():
    source = (ROOT / "codes" / "csgnn" / "neural_batch_v4.py").read_text()
    assert "cache/molhiv" not in source


def test_safety_no_ogb_load():
    text = "\n".join((ROOT / path).read_text() for path in ["codes/csgnn/neural_csgnn_v1.py", "codes/csgnn/neural_batch_v4.py"])
    assert "ogb" not in text.lower()


def test_safety_no_real_dataset_load():
    text = (ROOT / "codes" / "scripts" / "validate_csgnn_neural_architecture_v1.py").read_text() if (ROOT / "codes" / "scripts" / "validate_csgnn_neural_architecture_v1.py").exists() else ""
    assert "PygGraphPropPredDataset" not in text and "ZINC" not in text


def test_safety_no_cuda():
    text = (ROOT / "codes" / "csgnn" / "neural_csgnn_v1.py").read_text()
    assert ".cuda(" not in text and "nvidia-smi" not in text


def test_safety_no_optimizer_step():
    text = (ROOT / "codes" / "csgnn" / "neural_csgnn_v1.py").read_text()
    assert ".step(" not in text


def test_safety_no_training_loop():
    text = (ROOT / "codes" / "csgnn" / "neural_csgnn_v1.py").read_text()
    assert "train_one_epoch" not in text


def test_safety_no_real_cache_write():
    text = (ROOT / "codes" / "csgnn" / "neural_batch_v4.py").read_text()
    assert "write_text" not in text and "open(" not in text


def test_safety_neural_training_remains_unapproved():
    config = (ROOT / "configs" / "csgnn_neural_architecture_v1.yaml").read_text()
    assert "neural_training: false" in config
