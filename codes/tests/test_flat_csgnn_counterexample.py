import networkx as nx

from csgnn.diagnostics import (
    flat_csgnn_signature,
    kpgnn_signature,
    stratified_csgnn_signature,
)


def test_flat_csgnn_collapses_p4_and_k13_at_k3():
    p4 = nx.path_graph(4)
    k13 = nx.star_graph(3)

    assert flat_csgnn_signature(p4, k=3) == flat_csgnn_signature(k13, k=3)


def test_stratified_csgnn_separates_p4_and_k13_at_k3():
    p4 = nx.path_graph(4)
    k13 = nx.star_graph(3)

    assert stratified_csgnn_signature(p4, k=3) != stratified_csgnn_signature(k13, k=3)


def test_kpgnn_separates_p4_and_k13_at_k3():
    p4 = nx.path_graph(4)
    k13 = nx.star_graph(3)

    assert kpgnn_signature(p4, k=3) != kpgnn_signature(k13, k=3)
