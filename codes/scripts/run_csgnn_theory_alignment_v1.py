from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.deterministic_cswl import (  # noqa: E402
    compile_collection,
    graph_from_edges,
    refine_collection,
    sha256_payload,
)
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    atomic_json_write_v3,
    git_value_v3,
)


OUTPUT = REPO_ROOT / "results/scientific_followup_v1/theory_alignment_prism_k33_v1.json"


def run() -> dict:
    triangular_prism = graph_from_edges(
        "triangular_prism",
        6,
        (
            (0, 1),
            (1, 2),
            (2, 0),
            (3, 4),
            (4, 5),
            (5, 3),
            (0, 3),
            (1, 4),
            (2, 5),
        ),
        pair_id="prism_vs_k33",
    )
    k33 = graph_from_edges(
        "K3_3",
        6,
        ((left, right) for left in range(3) for right in range(3, 6)),
        pair_id="prism_vs_k33",
    )
    compiled, budget_events = compile_collection(
        (triangular_prism, k33),
        K=4,
        R=6,
    )
    if budget_events:
        raise RuntimeError(f"unexpected compiler budget event: {budget_events}")
    methods = (
        "shortest_path_khop",
        "stratified_cp",
        "full_stratified_cp_cc_witness",
    )
    results = {
        method: refine_collection(compiled, method, K=4, R=6)
        for method in methods
    }
    per_graph = {}
    for graph in compiled:
        per_graph[graph.graph.graph_id] = {
            "num_nodes": graph.graph.num_nodes,
            "num_edges": len(graph.graph.edges),
            "induced_cycle_count_length_3_to_6": {
                str(length): int(graph.cycle_count_by_length.get(str(length), 0))
                for length in range(3, 7)
            },
            "total_induced_cycle_count": len(graph.cycles),
            "induced_cycles": [list(cycle) for cycle in graph.cycles],
        }
    method_rows = {}
    for method, result in results.items():
        left = result.graph_signatures["triangular_prism"]
        right = result.graph_signatures["K3_3"]
        method_rows[method] = {
            "distinguishes_pair": left != right,
            "triangular_prism_signature_sha256": result.graph_signature_sha256[
                "triangular_prism"
            ],
            "K3_3_signature_sha256": result.graph_signature_sha256["K3_3"],
            "stabilization_rounds": result.stabilization_rounds,
        }
    payload = {
        "theory_alignment_schema_version": 1,
        "source_commit": git_value_v3("rev-parse", "HEAD"),
        "source_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
        "pair": ["triangular_prism", "K3_3"],
        "K": 4,
        "R": 6,
        "initial_node_features": "uniform_unlabeled",
        "per_graph": per_graph,
        "methods": method_rows,
        "interpretation": (
            "The exact-hop P realization cannot distinguish this regular pair, while the "
            "dynamic chordless-cycle witness channel distinguishes it. This is a deterministic "
            "realization check, not an empirical SPD-KGNN or KP-GNN benchmark."
        ),
        "external_baseline_claim": False,
        "complete": (
            not method_rows["shortest_path_khop"]["distinguishes_pair"]
            and not method_rows["stratified_cp"]["distinguishes_pair"]
            and method_rows["full_stratified_cp_cc_witness"]["distinguishes_pair"]
        ),
    }
    payload["result_identity_sha256"] = sha256_payload(payload)
    if not payload["complete"]:
        raise RuntimeError("prism/K3,3 theory-alignment expectation failed")
    atomic_json_write_v3(OUTPUT, payload)
    return {"status": "complete", "output": str(OUTPUT), **payload}


def main() -> int:
    try:
        report = run()
    except Exception as exc:
        traceback.print_exc()
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
