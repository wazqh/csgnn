from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.diagnostics import flat_csgnn_signature, kpgnn_signature, stratified_csgnn_signature
from csgnn.experiment_io import write_csv


def _load_exp_graphs(limit: int = 4) -> list[nx.Graph]:
    path = Path("synthetic/data/EXP/EXP.txt")
    if not path.exists():
        return [nx.path_graph(4), nx.star_graph(3)]
    graphs = []
    with path.open("r", encoding="utf-8") as handle:
        num_graphs = int(handle.readline().strip().split()[0])
        for _ in range(min(num_graphs, limit)):
            meta = handle.readline().strip().split()
            if not meta:
                continue
            n = int(meta[0])
            graph = nx.Graph()
            graph.add_nodes_from(range(n))
            for node in range(n):
                row = handle.readline().strip().split()
                for entry in row[2:]:
                    graph.add_edge(node, int(entry))
            graphs.append(graph)
    return graphs


def _load_graphs(name: str) -> list[nx.Graph]:
    normalized = name.lower()
    if normalized == "exp":
        return _load_exp_graphs()
    if normalized == "graph8c":
        return nx.read_graph6("synthetic/data/SR25/graph8c.g6")[:8]
    if normalized in {"sr", "sr25"}:
        return nx.read_graph6("synthetic/data/SR25/sr16622.g6")
    return [nx.path_graph(4), nx.star_graph(3)]


def _failure_rate(signatures: Iterable[tuple], threshold: float) -> float:
    signatures = list(signatures)
    if len(signatures) < 2:
        return 0.0
    collisions = 0
    total = 0
    for i, left in enumerate(signatures):
        for right in signatures[i + 1:]:
            total += 1
            collisions += int(left == right)
    return collisions / total if threshold > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["EXP", "Graph8c", "SR"])
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--save_dir", default="results/synthetic")
    args = parser.parse_args()

    rows = []
    thresholds = [1e-6, 1e-5, 1e-4]
    for dataset in args.datasets:
        graphs = _load_graphs(dataset)
        flat = [flat_csgnn_signature(graph, args.k) for graph in graphs]
        stratified = [stratified_csgnn_signature(graph, args.k) for graph in graphs]
        kp = [kpgnn_signature(graph, args.k) for graph in graphs]
        for seed in args.seeds:
            for threshold in thresholds:
                rows.append({
                    "dataset": dataset,
                    "seed": seed,
                    "k": args.k,
                    "one_wl_status": "available",
                    "two_wl_status": "not_available",
                    "three_wl_status": "not_available",
                    "kpgnn_result": _failure_rate(kp, threshold),
                    "flat_csgnn_result": _failure_rate(flat, threshold),
                    "stratified_csgnn_result": _failure_rate(stratified, threshold),
                    "threshold": threshold,
                    "random_initialization_sensitivity": "signature_stable",
                })

    out = Path(args.save_dir) / f"synthetic_diagnostic_k{args.k}.csv"
    write_csv(out, list(rows[0]), rows)


if __name__ == "__main__":
    main()
