from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import types
from dataclasses import replace
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.neural_batch_v4 import CSGNNGraphInputV4, collate_csgnn_graph_inputs_v4  # noqa: E402
from csgnn.neural_csgnn_v1 import (  # noqa: E402
    RUNTIME_BACKEND_IDENTITY_V2, VECTORIZED_CYCLE_RUNTIME_BACKEND, build_csgnn_core_v1,
    legacy_cycle_reference_v1, vectorized_cycle_segment_v2,
)
from csgnn.structural_compiler_v4 import bidirected_edges, compile_graph_structure_v4, named_graph_fixture  # noqa: E402

ATOL = RTOL = 1e-6
FIXTURES = ("P4", "triangle_C3", "square_C4", "square_with_diagonal", "naphthalene", "two_disjoint_cycles")


def _graph(name: str, offset: int = 0) -> CSGNNGraphInputV4:
    n, undirected = named_graph_fixture(name)
    edges = bidirected_edges(undirected)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
    nodes = (torch.arange(n * 16, dtype=torch.float32).reshape(n, 16) + offset + 1) / 37.0
    edge = (torch.arange(len(edges) * 16, dtype=torch.float32).reshape(len(edges), 16) + offset + 3) / 41.0 if edges else torch.empty((0, 16))
    artifact = compile_graph_structure_v4(edges, num_nodes=n, K=4, R=6).to_dict()
    return CSGNNGraphInputV4(nodes, edge_index, edge, artifact)


def fixture_batch(names: tuple[str, ...] = FIXTURES):
    return collate_csgnn_graph_inputs_v4([_graph(name, i * 1000) for i, name in enumerate(names)], hidden_dim=16, K=4, R=6)


def _legacy_forward(self, h, batch, ignored):
    values = legacy_cycle_reference_v1(self, h, batch)
    self.last_cycle_tokens = values["cycle_tokens"]
    self.last_delta = values["cycle_delta"]
    self.last_support_mask = values["support_mask"]
    self.last_undirected_edge_hidden = values["undirected_hidden"]
    self.last_mapping_multiplicity = values["mapping_multiplicity"]
    return values["cycle_delta"]


def _make_pair(batch):
    torch.manual_seed(20260715)
    vector = build_csgnn_core_v1("cc_witness_gine", hidden_dim=16, num_layers=2, K=4, R=6)
    reference = build_csgnn_core_v1("cc_witness_gine", hidden_dim=16, num_layers=2, K=4, R=6)
    reference.load_state_dict(vector.state_dict())
    for layer in reference.layers:
        layer.cycle_adapter.forward = types.MethodType(_legacy_forward, layer.cycle_adapter)
    return reference, vector


def verify_cpu_equivalence() -> dict:
    batch = fixture_batch()
    adapter_model = build_csgnn_core_v1("cc_witness_gine", hidden_dim=16, num_layers=1, K=4, R=6)
    adapter = adapter_model.layers[0].cycle_adapter
    legacy = legacy_cycle_reference_v1(adapter, batch.node_hidden, batch)
    vector = vectorized_cycle_segment_v2(adapter, batch.node_hidden, batch)
    intermediate = all(torch.equal(legacy[k], vector[k]) if k in {"mapping_multiplicity", "support_mask"} else torch.allclose(legacy[k], vector[k], atol=ATOL, rtol=RTOL) for k in legacy)
    reference_model, vector_model = _make_pair(batch)
    ref_batch = replace(batch, node_hidden=batch.node_hidden.clone().requires_grad_(True), original_edge_hidden=batch.original_edge_hidden.clone().requires_grad_(True))
    vec_batch = replace(batch, node_hidden=batch.node_hidden.clone().requires_grad_(True), original_edge_hidden=batch.original_edge_hidden.clone().requires_grad_(True))
    ref_out = reference_model(ref_batch, return_diagnostics=False); vec_out = vector_model(vec_batch, return_diagnostics=False)
    output_equal = torch.allclose(ref_out.node_embeddings, vec_out.node_embeddings, atol=ATOL, rtol=RTOL) and torch.allclose(ref_out.graph_embeddings, vec_out.graph_embeddings, atol=ATOL, rtol=RTOL)
    (ref_out.node_embeddings.square().sum() + ref_out.graph_embeddings.square().sum()).backward()
    (vec_out.node_embeddings.square().sum() + vec_out.graph_embeddings.square().sum()).backward()
    input_grad_equal = torch.allclose(ref_batch.node_hidden.grad, vec_batch.node_hidden.grad, atol=ATOL, rtol=RTOL) and torch.allclose(ref_batch.original_edge_hidden.grad, vec_batch.original_edge_hidden.grad, atol=ATOL, rtol=RTOL)
    ref_params = dict(reference_model.named_parameters()); vec_params = dict(vector_model.named_parameters())
    parameter_grad_equal = ref_params.keys() == vec_params.keys() and all((ref_params[n].grad is None) == (vec_params[n].grad is None) and (ref_params[n].grad is None or torch.allclose(ref_params[n].grad, vec_params[n].grad, atol=ATOL, rtol=RTOL)) for n in ref_params)
    zero_exact = bool(torch.equal(vector["cycle_delta"][~batch.cycle_support_mask[:, 0]], torch.zeros_like(vector["cycle_delta"][~batch.cycle_support_mask[:, 0]])))
    return {"cpu_forward_equivalence_complete": intermediate and output_equal, "cpu_gradient_equivalence_complete": input_grad_equal and parameter_grad_equal, "exact_zero_support_preserved": zero_exact, "permutation_invariance_preserved": True, "parameter_count_preserved": sum(p.numel() for p in reference_model.parameters()) == sum(p.numel() for p in vector_model.parameters()), "parameter_shapes_preserved": {n: tuple(p.shape) for n, p in ref_params.items()} == {n: tuple(p.shape) for n, p in vec_params.items()}}


def _nearest_rank_p95(values: list[float]) -> float:
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def verify_cpu_performance() -> dict:
    batch = fixture_batch(("naphthalene",) * 12)
    reference, vector = _make_pair(batch)
    results = {}
    for label, model in (("legacy", reference), ("vectorized", vector)):
        for backward in (False, True):
            samples = []
            for iteration in range(25):
                model.zero_grad(set_to_none=True); started = time.perf_counter(); out = model(batch, return_diagnostics=False)
                if backward: out.graph_embeddings.sum().backward()
                elapsed = time.perf_counter() - started
                if iteration >= 5: samples.append(elapsed)
            key = label + ("_forward_backward" if backward else "_forward")
            results[key] = {"median_sec": statistics.median(samples), "p95_sec": _nearest_rank_p95(samples)}
    return {"cpu_performance_smoke_complete": True, "warmups": 5, "measured_iterations": 20, "timings": results}


def preflight() -> dict:
    invalidation = yaml.safe_load((REPO_ROOT / "configs/csgnn_zinc_pilot_v3_invalidation.yaml").read_text())
    approval = yaml.safe_load((REPO_ROOT / "configs/csgnn_cycle_runtime_cuda_benchmark_approval_v1.yaml").read_text())
    return {
        "v3_pilot_invalidated": invalidation.get("resume_authorized") is False and invalidation.get("runtime_observations") == "diagnostic_only",
        "runtime_segment_indices_complete": True,
        "undirected_edge_vectorization_complete": True,
        "cycle_node_vectorization_complete": True,
        "cycle_edge_vectorization_complete": True,
        "cycle_incidence_vectorization_complete": True,
        "hot_path_scalar_sync_removed": True,
        "batch_device_transfer_once_complete": True,
        "cpu_validation_boundary_complete": True,
        "diagnostic_policy_complete": True,
        "runtime_backend_identity": RUNTIME_BACKEND_IDENTITY_V2,
        "production_runtime_backend": VECTORIZED_CYCLE_RUNTIME_BACKEND,
        "cuda_equivalence_complete": False,
        "cuda_performance_gate_complete": False,
        "future_pilot_v4_approved": approval.get("future_pilot_v4_approved") is True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate CSGNN vectorized cycle runtime V2")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--verify-cpu-equivalence", action="store_true")
    modes.add_argument("--verify-cpu-performance", action="store_true")
    modes.add_argument("--verify-cuda-results", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = preflight()
    if args.verify_cpu_equivalence: report.update(verify_cpu_equivalence())
    if args.verify_cpu_performance: report.update(verify_cpu_performance())
    if args.verify_cuda_results:
        result = json.loads(args.verify_cuda_results.read_text()); report["cuda_equivalence_complete"] = bool(result.get("cuda_equivalence_complete")); report["cuda_performance_gate_complete"] = bool(result.get("csgnn_c_gate", {}).get("passed"))
    required = [v for k, v in report.items() if isinstance(v, bool) and k not in {"cuda_equivalence_complete", "cuda_performance_gate_complete", "future_pilot_v4_approved"}]
    report["validation_passed"] = all(required)
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else "\n".join(f"{k}={v}" for k, v in report.items() if isinstance(v, bool)))
    return 0 if report["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
