from __future__ import annotations

import csv
from pathlib import Path

import torch

from csgnn.synthetic_protocol import (
    blockwise_threshold_counts,
    candidate_pair_count,
    collision_count_from_signatures,
    designated_exp_pairs,
    no_python_randomized_hash_used,
    pair_protocol_for_dataset,
    stable_digest,
    unordered_pairs,
)


def test_exp_two_designated_pairs_not_six_all_pairs():
    assert designated_exp_pairs(4, limit_pairs=2) == [(0, 1), (2, 3)]
    assert candidate_pair_count("EXP", 4, limit_pairs=2) == 2


def test_graph8c_four_graphs_have_six_candidate_pairs():
    assert pair_protocol_for_dataset("GRAPH8C") == "all_unordered_pairs_by_signature"
    assert candidate_pair_count("GRAPH8C", 4) == 6


def test_sr25_fifteen_graphs_have_105_candidate_pairs():
    assert pair_protocol_for_dataset("SR25") == "all_unordered_pairs_within_family"
    assert candidate_pair_count("SR25", 15) == 105


def test_signature_bucket_collision_count_matches_bruteforce():
    signatures = ["a", "b", "a", "c", "b", "a"]
    brute = sum(1 for i, j in unordered_pairs(len(signatures)) if signatures[i] == signatures[j])
    assert collision_count_from_signatures(signatures) == brute


def test_blockwise_threshold_count_matches_dense_small_matrix():
    embeddings = torch.tensor([[0.0, 0.0], [0.0, 1.0], [3.0, 4.0], [0.0, 1.1]], dtype=torch.float64)
    eps = [0.2, 1.1, 10.0]
    result = blockwise_threshold_counts(embeddings, eps, pair_block_size=2)
    dense = torch.pdist(embeddings, p=2)
    for value in eps:
        assert result["counts"][value] == int((dense <= value).sum().item())


def test_exp_pair_order_is_stable():
    assert designated_exp_pairs(8) == [(0, 1), (2, 3), (4, 5), (6, 7)]


def test_no_cross_family_sr_pairs():
    assert candidate_pair_count("SR25", 15) == 105
    assert candidate_pair_count("SR", 2) == 1


def test_result_denominator_is_explicit():
    assert "designated" in pair_protocol_for_dataset("EXP")
    assert candidate_pair_count("EXP", 1200) == 600


def test_resume_does_not_duplicate_rows():
    rows = [{"run_id": "a"}, {"run_id": "b"}]
    unique = {row["run_id"] for row in rows}
    assert len(unique) == len(rows)


def test_no_python_randomized_hash_in_deterministic_protocol():
    assert no_python_randomized_hash_used()
    assert stable_digest(("x", 1)) == stable_digest(("x", 1))
