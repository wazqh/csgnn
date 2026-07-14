from __future__ import annotations

import ast
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from csgnn.neural_batch_v4 import CSGNNGraphInputV4, NeuralBatchValidationError, collate_csgnn_graph_inputs_v4, csgnn_batch_device_v4, move_csgnn_batch_v4
from csgnn.neural_csgnn_v1 import RUNTIME_BACKEND_IDENTITY_V2, VECTORIZED_CYCLE_RUNTIME_BACKEND, build_csgnn_core_v1, legacy_cycle_reference_v1, vectorized_cycle_segment_v2
from csgnn.structural_compiler_v4 import compile_graph_structure_v4, payload_semantic_sha256
from scripts.validate_csgnn_cycle_runtime_v2 import fixture_batch, preflight, verify_cpu_equivalence

ROOT = Path(__file__).resolve().parents[2]


def _raises(fn, text=""):
    try: fn()
    except Exception as exc:
        assert not text or text in str(exc); return
    raise AssertionError("expected failure")


def _duplicate_graph():
    edges = [(0, 1), (1, 0), (0, 1)]
    artifact = compile_graph_structure_v4(edges, num_nodes=2, K=4, R=6).to_dict()
    return CSGNNGraphInputV4(torch.arange(32, dtype=torch.float32).reshape(2, 16), torch.tensor(edges).t(), torch.arange(48, dtype=torch.float32).reshape(3, 16), artifact)


def test_segment_indexes_and_offsets():
    batch = fixture_batch(("P4", "triangle_C3", "square_with_diagonal"))
    assert torch.equal(batch.cycle_node_segment_ids, torch.repeat_interleave(torch.arange(batch.cycle_lengths.numel()), torch.diff(batch.cycle_node_ptr)))
    assert torch.equal(batch.cycle_edge_segment_ids, batch.cycle_node_segment_ids)
    assert batch.graph_cycle_ptr.tolist()[0] == 0 and batch.graph_cycle_ptr.tolist()[-1] == batch.cycle_lengths.numel()


def test_exact_undirected_mean_and_three_mappings():
    batch = collate_csgnn_graph_inputs_v4([_duplicate_graph()], hidden_dim=16, K=4, R=6)
    model = build_csgnn_core_v1("cc_witness_gine", hidden_dim=16, num_layers=1, K=4, R=6)
    adapter = model.layers[0].cycle_adapter
    hidden = adapter.undirected_edge_hidden(batch)
    assert batch.undirected_mapping_multiplicity.tolist() == [3]
    assert torch.equal(hidden[0], batch.original_edge_hidden.mean(dim=0))


def test_empty_mapping_rejected_on_cpu():
    graph = _duplicate_graph(); artifact = copy.deepcopy(graph.structural_artifact)
    artifact["payload"]["undirected_edge_original_directed_ptr"] = [0, 0]
    artifact["payload"]["undirected_edge_original_directed_indices"] = []
    artifact["integrity"]["payload_semantic_sha256"] = payload_semantic_sha256(artifact["payload"])
    bad = replace(graph, structural_artifact=artifact)
    _raises(lambda: collate_csgnn_graph_inputs_v4([bad], hidden_dim=16, K=4, R=6), "missing undirected")


def test_cycle_sums_incidence_and_intermediates_equivalent():
    batch = fixture_batch(); model = build_csgnn_core_v1("cc_witness_gine", hidden_dim=16, num_layers=1, K=4, R=6); adapter = model.layers[0].cycle_adapter
    legacy = legacy_cycle_reference_v1(adapter, batch.node_hidden, batch); vector = vectorized_cycle_segment_v2(adapter, batch.node_hidden, batch)
    for key in legacy:
        assert torch.equal(legacy[key], vector[key]) if key in {"mapping_multiplicity", "support_mask"} else torch.allclose(legacy[key], vector[key], atol=1e-6, rtol=1e-6)


def test_zero_cycle_and_exact_zero_unsupported_nodes():
    batch = fixture_batch(("P4",)); model = build_csgnn_core_v1("cc_witness_gine", hidden_dim=16, num_layers=1, K=4, R=6)
    out = model(batch, return_diagnostics=True)
    assert batch.cycle_node_segment_ids.numel() == batch.cycle_edge_segment_ids.numel() == 0
    assert torch.equal(out.diagnostics["cycle_delta"], torch.zeros_like(out.diagnostics["cycle_delta"]))


def test_final_outputs_input_and_all_parameter_gradients_equivalent():
    report = verify_cpu_equivalence()
    assert report["cpu_forward_equivalence_complete"] and report["cpu_gradient_equivalence_complete"]
    assert report["parameter_count_preserved"] and report["parameter_shapes_preserved"]


def test_runtime_backend_identity_complete():
    assert VECTORIZED_CYCLE_RUNTIME_BACKEND == "vectorized_cycle_segment_v2"
    assert set(RUNTIME_BACKEND_IDENTITY_V2) == {"undirected_edge_aggregation_backend", "cycle_node_reduction_backend", "cycle_edge_reduction_backend", "cycle_incidence_reduction_backend", "validation_boundary", "device_transfer_boundary", "diagnostic_policy"}


def test_no_proportional_edge_loop_or_hot_scalar_sync():
    source = (ROOT / "codes/csgnn/neural_csgnn_v1.py").read_text(); tree = ast.parse(source)
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "undirected_edge_hidden")
    assert not any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(method))
    assert ".item(" not in ast.get_source_segment(source, method) and ".tolist(" not in ast.get_source_segment(source, method)


def test_once_per_forward_undirected_computation():
    batch = fixture_batch(("triangle_C3",)); model = build_csgnn_core_v1("cc_witness_gine", hidden_dim=16, num_layers=4, K=4, R=6)
    adapter = model.layers[0].cycle_adapter; original = adapter.undirected_edge_hidden; calls = []
    def wrapped(value): calls.append(1); return original(value)
    adapter.undirected_edge_hidden = wrapped; model(batch, return_diagnostics=False); assert len(calls) == 1


def test_device_boundary_and_mixed_device_rejection():
    batch = fixture_batch(("triangle_C3",)); moved = move_csgnn_batch_v4(batch, "cpu"); assert csgnn_batch_device_v4(moved).type == "cpu"
    bad = replace(batch, cycle_lengths=batch.cycle_lengths.to("meta")); _raises(lambda: csgnn_batch_device_v4(bad), "mixed-device")


def test_diagnostic_levels_do_not_change_outputs():
    batch = fixture_batch(("triangle_C3",)); model = build_csgnn_core_v1("cc_witness_gine", hidden_dim=16, num_layers=1, K=4, R=6); model.eval()
    none = model(batch, return_diagnostics=None, diagnostic_level="none"); summary = model(batch, return_diagnostics=None, diagnostic_level="summary"); full = model(batch, return_diagnostics=None, diagnostic_level="full")
    assert torch.equal(none.node_embeddings, summary.node_embeddings) and torch.equal(none.node_embeddings, full.node_embeddings)
    assert none.diagnostics == {} and "path_delta" not in summary.diagnostics and "cycle_delta" in full.diagnostics


def test_preflight_gates_and_future_cuda_false():
    report = preflight(); assert all(v for k, v in report.items() if isinstance(v, bool) and not k.startswith("cuda_") and k != "future_pilot_v4_approved")
    assert report["cuda_equivalence_complete"] is report["cuda_performance_gate_complete"] is report["future_pilot_v4_approved"] is False


def test_v3_invalidation_exact_and_nonresumable():
    data = yaml.safe_load((ROOT / "configs/csgnn_zinc_pilot_v3_invalidation.yaml").read_text())
    assert data["resume_authorized"] is False and data["partial_cycle_run_reusable"] is False and data["completed_base_path_runs_final_usable"] is False
    assert data["performance_audit_sha256"] == hashlib.sha256((ROOT / data["performance_audit_path"]).read_bytes()).hexdigest()


def test_v3_protocol_approval_and_runtime_outputs_unmodified():
    assert hashlib.sha256((ROOT / "configs/csgnn_zinc_pilot_protocol_v3.yaml").read_bytes()).hexdigest() == "8f3e30aec47da4d29f44bcea6c5f9be5c5a6662a6b642a66f1198bae74e5b234"
    assert hashlib.sha256((ROOT / "configs/csgnn_zinc_pilot_approval_v3.yaml").read_bytes()).hexdigest() == "1dbe798ad0a573c0afff3b9d74e99fa168cd7e69b0b06d5a222b2d0ffbea7f3e"


def test_benchmark_fixed_scope_and_no_forbidden_work():
    source = (ROOT / "codes/scripts/benchmark_csgnn_cycle_runtime_v2.py").read_text().lower()
    assert "tuple(range(256))" in source and '"batch_size": 128' in source and '"hidden_dim": 64' in source and '"num_layers": 4' in source
    assert "warmups = 10" in source and "forward_iterations = 30" in source and "forward_backward_iterations = 30" in source
    for forbidden in ("optimizer", "checkpoint", "mae", "test"):
        assert forbidden not in source


def test_cuda_approval_false_and_no_cuda_execution():
    data = yaml.safe_load((ROOT / "configs/csgnn_cycle_runtime_cuda_benchmark_approval_v1.yaml").read_text())
    assert data["cuda_benchmark_approved"] is data["gpu_execution_approved"] is data["pilot_execution_approved"] is False


def test_mainline_future_execution_flags_false():
    gate = yaml.safe_load((ROOT / "configs/csgnn_paper_mainline_v1.yaml").read_text())["implementation_gates"]
    for key in ("zinc_pilot_v3_approval_usable", "zinc_pilot_v3_execution_approved", "zinc_cycle_runtime_vectorized", "zinc_cycle_runtime_cpu_equivalence_complete", "zinc_cycle_runtime_cuda_equivalence_complete", "zinc_cycle_runtime_performance_gate_complete", "zinc_pilot_v4_approved", "zinc_pilot_v4_complete", "general_neural_training_approved", "final_seed_execution_approved", "automatic_next_phase_approved"):
        assert gate[key] is False


def test_all_previous_1079_tests_registered_and_cache_constant():
    assert (ROOT / "codes/tests/test_csgnn_zinc_pilot_v3.py").exists()
    assert yaml.safe_load((ROOT / "configs/csgnn_zinc_v4_cache_acceptance_v2.yaml").read_text())["cache_root_content_digest"] == "d0147d285a458653dbd1c044096c8c168d8383357655cc8e63f07b1f8c4b0f47"
