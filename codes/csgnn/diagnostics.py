from __future__ import annotations

from collections import Counter
from typing import Tuple

import networkx as nx

from .preprocessing import chordless_path_edges_by_hop


def _incoming_counts_by_hop(graph: nx.Graph, k: int) -> list[list[int]]:
    cp_edges_by_hop = chordless_path_edges_by_hop(graph, k)
    counts = [[0 for _ in range(k)] for _ in range(graph.number_of_nodes())]
    for hop, edge_index in cp_edges_by_hop.items():
        for _, dst in edge_index.t().tolist():
            counts[dst][hop - 1] += 1
    return counts


def flat_csgnn_signature(graph: nx.Graph, k: int = 3) -> Tuple[int, ...]:
    counts_by_hop = _incoming_counts_by_hop(graph, k)
    return tuple(sorted(sum(row) for row in counts_by_hop))


def stratified_csgnn_signature(graph: nx.Graph, k: int = 3) -> Tuple[Tuple[int, ...], ...]:
    counts_by_hop = _incoming_counts_by_hop(graph, k)
    return tuple(sorted(tuple(row) for row in counts_by_hop))


def kpgnn_signature(graph: nx.Graph, k: int = 3, rounds: int = 3) -> Tuple[int, ...]:
    hop_counts = _incoming_counts_by_hop(graph, k)
    colors = [tuple(row) for row in hop_counts]
    for _ in range(rounds):
        next_colors = []
        for node in range(graph.number_of_nodes()):
            neighborhood = []
            lengths = nx.single_source_shortest_path_length(graph, node, cutoff=k)
            for other, distance in lengths.items():
                if other != node:
                    neighborhood.append((distance, colors[other]))
            next_colors.append((colors[node], tuple(sorted(neighborhood))))
        palette = {color: idx for idx, color in enumerate(sorted(set(next_colors)))}
        colors = [palette[color] for color in next_colors]
    return tuple(sorted(Counter(colors).values()))
