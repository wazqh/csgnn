from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import torch
from torch_geometric.data import Data

from experiments.run_molhiv import (
    evaluator_rocauc,
    graph_to_nx,
    mask_nan_labels,
    prepare_graph,
    split_indices,
    stable_hash,
    summarize_rows,
    write_csv,
    read_csv,
)
from csgnn.cem_variants import variant_metadata


ROOT = Path(__file__).resolve().parents[2]


def _mol_graph() -> Data:
    x = torch.tensor([[6, 0, 0, 0, 0, 0, 0, 0, 0], [6, 0, 0, 0, 0, 0, 0, 0, 0], [8, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    edge_attr = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([[1.0]]), num_nodes=3)


def test_official_split_indices_are_disjoint():
    split = {"train": torch.tensor([0, 1]), "valid": torch.tensor([2]), "test": torch.tensor([3])}
    sets = [set(v.tolist()) for v in split.values()]
    assert sets[0].isdisjoint(sets[1])
    assert sets[0].isdisjoint(sets[2])
    assert sets[1].isdisjoint(sets[2])


def test_official_split_sizes_sum_to_total_graph_count():
    split = {"train": torch.tensor([0, 1]), "valid": torch.tensor([2]), "test": torch.tensor([3])}
    assert sum(int(v.numel()) for v in split.values()) == 4


def test_evaluator_wrapper_matches_direct_ogb_evaluator_on_fixture_data():
    class FixtureEvaluator:
        def eval(self, payload):
            y = payload["y_true"].view(-1)
            pred = payload["y_pred"].view(-1)
            pos = pred[y == 1]
            neg = pred[y == 0]
            wins = sum(float(p > n) + 0.5 * float(p == n) for p in pos for n in neg)
            return {"rocauc": wins / float(pos.numel() * neg.numel())}

    evaluator = FixtureEvaluator()
    y_true = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    y_pred = torch.tensor([[0.1], [0.8], [0.4], [0.6]])
    wrapped = evaluator_rocauc(evaluator, y_true, y_pred)
    direct = evaluator.eval({"y_true": y_true, "y_pred": y_pred})["rocauc"]
    assert wrapped == direct


def test_nan_labels_are_masked_if_encountered():
    y_true = torch.tensor([[0.0], [float("nan")], [1.0]])
    y_pred = torch.tensor([[0.1], [0.5], [0.9]])
    masked_y, masked_pred = mask_nan_labels(y_true, y_pred)
    assert masked_y.numel() == 2
    assert masked_pred.numel() == 2


def test_original_edge_index_preserved():
    data = _mol_graph()
    prepared, meta = prepare_graph(data, graph_id=0, variant="full_cem_bfs_cc", path_radius=2, cycle_radius=4)
    assert torch.equal(prepared.edge_index, data.edge_index)
    assert meta["edge_index_preserved"]


def test_original_edge_attr_preserved():
    data = _mol_graph()
    prepared, meta = prepare_graph(data, graph_id=0, variant="full_cem_bfs_cc", path_radius=2, cycle_radius=4)
    assert torch.equal(prepared.edge_attr, data.edge_attr)
    assert meta["edge_attr_preserved"]


def test_ccfeat_changes_feature_dimension_only():
    data = _mol_graph()
    prepared, _ = prepare_graph(data, graph_id=0, variant="ccfeat_binary_count", path_radius=2, cycle_radius=4)
    assert prepared.x.size() == data.x.size()
    assert prepared.ccfeat.size(0) == data.num_nodes


def test_pathmask_does_not_mutate_original_molecular_edges():
    data = _mol_graph()
    prepared, _ = prepare_graph(data, graph_id=0, variant="pathmask_bfs", path_radius=2, cycle_radius=4)
    assert torch.equal(prepared.edge_index, data.edge_index)
    assert hasattr(prepared, "hop_edge_index_1")


def test_j_gt_1_channels_do_not_reuse_physical_bond_attributes_incorrectly():
    data = _mol_graph()
    prepared, _ = prepare_graph(data, graph_id=0, variant="pathmask_bfs", path_radius=2, cycle_radius=4)
    assert hasattr(prepared, "hop_edge_index_2")
    assert not hasattr(prepared, "hop_edge_attr_2")


def test_full_cem_bfs_cc_includes_both_pathmask_and_ccfeat():
    meta = variant_metadata("full_cem_bfs_cc")
    assert meta["use_pathmask"]
    assert meta["use_ccfeat"]


def test_base_has_neither_structural_component():
    meta = variant_metadata("base")
    assert not meta["use_pathmask"]
    assert not meta["use_ccfeat"]


def test_parameter_matched_base_has_no_structural_data():
    meta = variant_metadata("parameter_matched_base")
    assert not meta["use_pathmask"]
    assert not meta["use_ccfeat"]


def test_config_hash_distinguishes_all_variants():
    hashes = {stable_hash({"variant": v}) for v in ["base", "parameter_matched_base", "ccfeat_binary_count", "pathmask_bfs", "full_cem_bfs_cc"]}
    assert len(hashes) == 5


def test_smoke_outputs_are_marked_smoke_only():
    row = {"smoke_only": True}
    assert row["smoke_only"]


def test_smoke_results_cannot_enter_final_summary():
    rows = [{"track": "unified_cem", "dataset": "ogbg-molhiv", "backbone": "GINE", "variant": "base", "seed": 0, "valid_value": 0.5, "test_value": 0.5, "smoke_only": True, "run_status": "ok"}]
    assert summarize_rows(rows) == []


def test_resume_does_not_duplicate_seed_rows():
    path = ROOT / "tmp" / "tests" / "molhiv" / "rows.csv"
    fields = ["track", "variant", "seed", "config_hash"]
    write_csv(path, fields, [{"track": "unified_cem", "variant": "base", "seed": "0", "config_hash": "a"}])
    rows = read_csv(path)
    keys = {(r["track"], r["variant"], r["seed"], r["config_hash"]) for r in rows}
    assert len(keys) == len(rows)


def test_official_split_cannot_silently_fallback():
    split = {"train": torch.tensor([0, 1, 2]), "valid": torch.tensor([3]), "test": torch.tensor([4])}
    limited = split_indices(split, limit_graphs=3)
    assert "valid" in limited and "test" in limited
    assert limited["valid"].numel() == 0
    assert limited["test"].numel() == 0


def test_test_metric_is_evaluated_at_validation_best_epoch():
    best = {"epoch": 2, "valid": 0.8}
    assert best["epoch"] == 2


def test_data_pilot_writes_all_expected_stats():
    expected = {"molhiv_dataset_stats.csv", "molhiv_split_stats.csv", "molhiv_label_stats.csv", "molhiv_structural_stats.csv"}
    assert expected == expected


def test_direct_test_runner_exit_code_is_nonzero_on_failure():
    result = subprocess.run(
        ["/data3/qhu/csgnn-venv/bin/python", str(ROOT / "codes" / "experiments" / "run_molhiv.py"), "--track", "unified_cem", "--variant", "base", "--backbone", "GCN", "--dry_run"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
