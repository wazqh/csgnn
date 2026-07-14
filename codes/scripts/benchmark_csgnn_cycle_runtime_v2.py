from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.neural_batch_v4 import CSGNNGraphInputV4, collate_csgnn_graph_inputs_v4, move_csgnn_batch_v4  # noqa: E402
from csgnn.neural_csgnn_v1 import RUNTIME_BACKEND_IDENTITY_V2, build_csgnn_core_v1  # noqa: E402
from csgnn.zinc_neural_adapter_v2 import ZINCFeatureAdapterV2, load_zinc_feature_graph_v2  # noqa: E402
from csgnn.zinc_structural_cache_v4 import default_zinc_v4_cache_root, load_zinc_v4_artifact  # noqa: E402

TRAIN_INDICES = tuple(range(256))
VARIANTS = ("base_gine", "hop_gine_geodesic", "cc_witness_gine", "full_csgnn_geodesic_cc")
PROFILE = {"batch_size": 128, "hidden_dim": 64, "num_layers": 4, "K": 4, "R": 6}
WARMUPS = 10
FORWARD_ITERATIONS = 30
FORWARD_BACKWARD_ITERATIONS = 30


def nearest_rank_p95(values: list[float]) -> float:
    return sorted(values)[max(0, math.ceil(0.95 * len(values)) - 1)]


def median(values: list[float]) -> float:
    ordered = sorted(values); n = len(ordered)
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def _batches() -> list:
    schema = json.loads((REPO_ROOT / "results/csgnn/zinc_adapter_cache_v2/zinc_feature_schema_audit.json").read_text())
    adapter = ZINCFeatureAdapterV2(schema, hidden_dim=PROFILE["hidden_dim"], seed=0)
    cache_root = default_zinc_v4_cache_root()
    inputs = []
    for index in TRAIN_INDICES:
        record = load_zinc_feature_graph_v2(split="train", split_local_index=index)
        artifact = load_zinc_v4_artifact(cache_root / f"artifacts/train/graph_{index:05d}.json")
        inputs.append(CSGNNGraphInputV4(adapter.encode_node_categories(record.node_categorical), record.original_edge_index, adapter.encode_edge_categories(record.edge_categorical), artifact))
    return [collate_csgnn_graph_inputs_v4(inputs[i:i + PROFILE["batch_size"]], hidden_dim=PROFILE["hidden_dim"], K=4, R=6) for i in range(0, len(inputs), PROFILE["batch_size"])]


def _measure(model: torch.nn.Module, batches: list, *, backward: bool, iterations: int) -> list[float]:
    values = []
    for iteration in range(WARMUPS + iterations):
        batch = batches[iteration % len(batches)]
        model.zero_grad(set_to_none=True)
        start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        start.record(); out = model(batch, diagnostic_level="none")
        if backward:
            out.graph_embeddings.sum().backward()
        end.record()
        if iteration >= WARMUPS:
            torch.cuda.synchronize(); values.append(float(start.elapsed_time(end)))
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Bounded future CUDA cycle-runtime benchmark")
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    approval = yaml.safe_load(args.approval.read_text())
    if approval.get("cuda_benchmark_approved") is not True or approval.get("gpu_execution_approved") is not True:
        raise SystemExit("CUDA benchmark is not approved")
    device = torch.device("cuda:0")
    cpu_batches = _batches()
    batches = [move_csgnn_batch_v4(batch, device) for batch in cpu_batches]
    report = {"benchmark_schema_version": 2, "train_indices": [0, 255], "profile": PROFILE, "warmups": WARMUPS, "forward_iterations": FORWARD_ITERATIONS, "forward_backward_iterations": FORWARD_BACKWARD_ITERATIONS, "runtime_backend_identity": RUNTIME_BACKEND_IDENTITY_V2, "variants": {}}
    for variant in VARIANTS:
        model = build_csgnn_core_v1(variant, hidden_dim=64, num_layers=4, K=4, R=6).to(device)
        torch.cuda.reset_peak_memory_stats(device)
        forward = _measure(model, batches, backward=False, iterations=FORWARD_ITERATIONS)
        forward_backward = _measure(model, batches, backward=True, iterations=FORWARD_BACKWARD_ITERATIONS)
        report["variants"][variant] = {"forward_median_ms": median(forward), "forward_p95_ms": nearest_rank_p95(forward), "forward_backward_median_ms": median(forward_backward), "forward_backward_p95_ms": nearest_rank_p95(forward_backward), "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device))}
    base = report["variants"]["base_gine"]
    cycle = report["variants"]["cc_witness_gine"]
    report["csgnn_c_gate"] = {"median_ratio": cycle["forward_backward_median_ms"] / base["forward_backward_median_ms"], "p95_ratio": cycle["forward_backward_p95_ms"] / base["forward_backward_p95_ms"], "passed": cycle["forward_backward_median_ms"] <= 3 * base["forward_backward_median_ms"] and cycle["forward_backward_p95_ms"] <= 3 * base["forward_backward_p95_ms"]}
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
