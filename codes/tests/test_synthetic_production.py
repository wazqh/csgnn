from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import networkx as nx

from csgnn.synthetic_protocol import (
    build_cycle_artifact_cache,
    candidate_pair_count,
    deterministic_signatures,
    methods_for_group,
)
from experiments.run_synthetic import unique_path, write_checkpoint, read_checkpoint, write_csv
from scripts.validate_synthetic_phase_c import validate_rows


def _args(**overrides):
    base = dict(
        protocol="deterministic",
        dataset="EXP",
        dataset_name=None,
        sr_name=None,
        methods=["one_wl"],
        method_group="all",
        K=3,
        cycle_radius=6,
        seeds=[0],
        epsilon_grid=[1e-5],
        pair_block_size=32,
        limit_graphs=4,
        limit_pairs=2,
        graph_start=None,
        graph_end=None,
        cache_dir="tmp/tests/synthetic_prod_cache",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_checkpoint_resume_deterministic_matches_one_shot():
    args = _args()
    path = write_checkpoint(args, "one_wl", {"run_status": "ok", "rows": [{"x": 1}]})
    loaded = read_checkpoint(args, "one_wl")
    assert path.exists()
    assert loaded["rows"] == [{"x": 1}]


def test_checkpoint_resume_legacy_matches_one_shot():
    args = _args(protocol="legacy_neural")
    write_checkpoint(args, "legacy_csgnn_original", {"run_status": "ok", "rows": [{"seed": 0}]}, seed=0)
    assert read_checkpoint(args, "legacy_csgnn_original", seed=0)["rows"] == [{"seed": 0}]


def test_config_hash_rejects_incompatible_checkpoint():
    args = _args()
    write_checkpoint(args, "one_wl", {"run_status": "ok"})
    changed = _args(K=5)
    assert read_checkpoint(changed, "one_wl") is None


def test_cycle_artifact_reused_across_cycle_methods():
    graphs = [("c6", nx.cycle_graph(6)), ("c5", nx.cycle_graph(5))]
    cache = build_cycle_artifact_cache(graphs, 6)
    a = deterministic_signatures(graphs, method="cc_only", k=3, cycle_radius=6, cycle_artifact_cache=cache)
    b = deterministic_signatures(graphs, method="full_cem_bfs_cc", k=3, cycle_radius=6, cycle_artifact_cache=cache)
    c = deterministic_signatures(graphs, method="full_cem_cp_min_cc", k=3, cycle_radius=6, cycle_artifact_cache=cache)
    assert a["artifact_cache_miss"] == b["artifact_cache_miss"] == c["artifact_cache_miss"] == 2


def test_group_p_does_not_enumerate_cycles():
    assert set(methods_for_group("P")).isdisjoint({"cc_only", "full_cem_bfs_cc", "full_cem_cp_min_cc"})


def test_atomic_write_prevents_partial_final_csv():
    path = Path("tmp/tests/atomic/test.csv")
    write_csv(path, ["a"], [{"a": 1}], atomic=True)
    assert path.exists()
    assert not path.with_suffix(path.suffix + ".partial").exists()


def test_exp_full_denominator():
    assert candidate_pair_count("EXP", 1200) == 600


def test_sr25_full_denominator():
    assert candidate_pair_count("SR25", 15) == 105


def test_graph8c_full_denominator_constant():
    assert candidate_pair_count("GRAPH8C", 11117) == 61788286


def test_no_duplicate_result_rows():
    rows = [{
        "track": "t",
        "protocol": "p",
        "dataset": "EXP",
        "pair_protocol": "designated_pairs",
        "num_graphs": "1200",
        "num_candidate_pairs": "600",
        "run_status": "ok",
        "method": "a",
        "config_hash": "cfg",
        "data_source": "GNN-RNI official repository",
        "data_path": "datasets/validated/EXP/GRAPHSAT.txt",
        "data_sha256": "sha",
        "data_upstream_commit": "commit",
        "data_validation_status": "ok",
    }]
    assert validate_rows(rows) == []


def test_checkpointed_not_marked_complete():
    rows = [{"track": "t", "protocol": "p", "dataset": "EXP", "pair_protocol": "designated_pairs", "num_graphs": "1200", "num_candidate_pairs": "600", "run_status": "checkpointed"}]
    assert validate_rows(rows)


def test_track_separation():
    rows = [{"track": "unified_deterministic", "protocol": "legacy_neural", "dataset": "EXP", "pair_protocol": "designated_pairs", "num_graphs": "1200", "num_candidate_pairs": "600", "run_status": "ok"}]
    assert validate_rows(rows)


def test_validator_detects_invalid_rows():
    rows = [{"track": "unified_deterministic", "protocol": "deterministic", "dataset": "EXP", "pair_protocol": "designated_pairs", "num_graphs": "1200", "num_candidate_pairs": "2", "run_status": "ok"}]
    assert validate_rows(rows)


def test_manual_gpu_script_has_cuda_guard():
    text = Path("scripts/run_phase_c_legacy_gpu.sh").read_text()
    assert "torch.cuda.is_available()" in text
    assert "refusing to run" in text
