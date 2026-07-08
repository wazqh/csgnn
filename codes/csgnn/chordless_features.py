from __future__ import annotations

from pathlib import Path

import torch

from .preprocessing import DEFAULT_PATH_ENUM_BACKEND, load_or_preprocess_graph


def graph_from_edge_index(num_nodes: int, edge_index):
    import networkx as nx
    graph = nx.Graph()
    graph.add_nodes_from(range(int(num_nodes)))
    graph.add_edges_from((int(src), int(dst)) for src, dst in edge_index.t().tolist())
    return graph


def chordless_node_features(
    data,
    dataset: str,
    graph_id: str,
    k: int,
    use_cp: bool,
    use_cc: bool,
    cache_dir: str,
    save_dir: str,
    path_enum_backend: str = DEFAULT_PATH_ENUM_BACKEND,
):
    payload = load_or_preprocess_graph(
        graph_from_edge_index(int(data.num_nodes), data.edge_index),
        dataset=dataset,
        graph_id=graph_id,
        k=k,
        cache_root=Path(cache_dir) / "chordless",
        stats_root=Path(save_dir) / "preprocess_stats",
        use_cp=use_cp,
        use_cc=use_cc,
        path_enum_backend=path_enum_backend,
    )
    pieces = []
    if use_cp:
        cp = torch.zeros((int(data.num_nodes), k), dtype=torch.float)
        for hop, edges in payload["cp_edges_by_hop"].items():
            if 1 <= int(hop) <= k and edges.numel():
                dst = edges[1].long()
                cp[:, int(hop) - 1].index_add_(0, dst, torch.ones(dst.numel()))
        pieces.append(torch.log1p(cp))
    if use_cc:
        cc = torch.zeros((int(data.num_nodes), 1), dtype=torch.float)
        edges = payload["cc_membership"]
        if edges.numel():
            dst = edges[1].long()
            cc[:, 0].index_add_(0, dst, torch.ones(dst.numel()))
        pieces.append(torch.log1p(cc))
    if not pieces:
        return torch.empty((int(data.num_nodes), 0), dtype=torch.float), payload
    return torch.cat(pieces, dim=-1), payload
