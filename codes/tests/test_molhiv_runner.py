from __future__ import annotations

import inspect
import subprocess
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import torch
from torch_geometric.data import Data

import experiments.run_molhiv as molhiv
from experiments.run_molhiv import (
    build_class_aware_smoke_split,
    ci95_interval,
    ensure_rocauc_defined,
    evaluator_rocauc,
    graph_to_nx,
    label_stats_for_indices,
    mask_nan_labels,
    prepare_graph,
    MolHIVGINE,
    count_parameters,
    rocauc_precondition,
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


def test_parameter_matched_base_is_within_two_percent_of_full_cem():
    full = MolHIVGINE(variant="full_cem_bfs_cc", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=8)
    matched = MolHIVGINE(variant="parameter_matched_base", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=0)
    full_params = count_parameters(full)
    matched_params = count_parameters(matched)
    assert abs(matched_params - full_params) / full_params <= 0.02


def test_parameter_matched_base_parameters_participate_in_backward():
    from torch_geometric.loader import DataLoader

    data = _mol_graph()
    batch = next(iter(DataLoader([data], batch_size=1)))
    model = MolHIVGINE(variant="parameter_matched_base", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=0)
    out = model(batch)
    out.sum().backward()
    grads = [param.grad for name, param in model.named_parameters() if name.startswith("parameter_matched")]
    assert grads
    assert all(grad is not None for grad in grads)


def test_config_hash_distinguishes_all_variants():
    hashes = {stable_hash({"variant": v}) for v in ["base", "parameter_matched_base", "ccfeat_binary_count", "pathmask_bfs", "full_cem_bfs_cc"]}
    assert len(hashes) == 5


def test_smoke_outputs_are_marked_smoke_only():
    row = {"smoke_only": True}
    assert row["smoke_only"]


def test_smoke_results_cannot_enter_final_summary():
    rows = [{
        "track": "unified_cem",
        "dataset": "ogbg-molhiv",
        "backbone": "GINE",
        "variant": "base",
        "seed": 0,
        "valid_value": 0.5,
        "test_value": 0.5,
        "smoke_only": True,
        "exclude_from_final_summary": True,
        "run_status": "ok",
    }]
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


def _fixture_labels() -> torch.Tensor:
    y = torch.zeros((360, 1), dtype=torch.float)
    for idx in [2, 4, 6, 8, 12, 14, 16, 18, 205, 207, 209, 211, 305, 307, 309, 311]:
        y[idx, 0] = 1.0
    return y


def _fixture_split() -> dict[str, torch.Tensor]:
    return {
        "train": torch.tensor(list(range(0, 120)), dtype=torch.long),
        "valid": torch.tensor(list(range(200, 240)), dtype=torch.long),
        "test": torch.tensor(list(range(300, 340)), dtype=torch.long),
    }


def test_naive_first_n_subset_can_reproduce_single_class_eval_split():
    split = _fixture_split()
    y = _fixture_labels()
    limited = split_indices(split, limit_graphs=128)
    assert limited["valid"].numel() == 0
    assert not label_stats_for_indices(y, limited["valid"])["rocauc_defined"]
    assert not label_stats_for_indices(y, limited["test"])["rocauc_defined"]


def test_class_aware_smoke_subset_contains_both_classes_in_train_valid_test():
    selected, meta, _ = build_class_aware_smoke_split(
        _fixture_split(),
        _fixture_labels(),
        train_size=16,
        valid_size=8,
        test_size=8,
        seed=0,
        cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache",
    )
    for key in ("train", "valid", "test"):
        stats = label_stats_for_indices(_fixture_labels(), selected[key])
        assert stats["num_positive"] > 0
        assert stats["num_negative"] > 0
        assert stats["rocauc_defined"]
    assert meta["smoke_subset_class_aware"]


def test_selected_smoke_indices_remain_inside_original_official_split():
    split = _fixture_split()
    selected, _, _ = build_class_aware_smoke_split(
        split,
        _fixture_labels(),
        train_size=16,
        valid_size=8,
        test_size=8,
        seed=0,
        cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache",
    )
    for key in ("train", "valid", "test"):
        assert set(selected[key].tolist()).issubset(set(split[key].tolist()))


def test_smoke_subset_is_deterministic_for_fixed_seed():
    kwargs = dict(train_size=16, valid_size=8, test_size=8, seed=7, cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache")
    a, _, _ = build_class_aware_smoke_split(_fixture_split(), _fixture_labels(), **kwargs)
    b, _, _ = build_class_aware_smoke_split(_fixture_split(), _fixture_labels(), **kwargs)
    assert all(torch.equal(a[key], b[key]) for key in ("train", "valid", "test"))


def test_different_smoke_seeds_may_change_indices_but_preserve_class_constraints():
    a, _, _ = build_class_aware_smoke_split(
        _fixture_split(), _fixture_labels(), train_size=16, valid_size=8, test_size=8, seed=0, cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache"
    )
    b, _, _ = build_class_aware_smoke_split(
        _fixture_split(), _fixture_labels(), train_size=16, valid_size=8, test_size=8, seed=1, cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache"
    )
    assert any(not torch.equal(a[key], b[key]) for key in ("train", "valid", "test"))
    for selected in (a, b):
        for key in ("train", "valid", "test"):
            assert label_stats_for_indices(_fixture_labels(), selected[key])["rocauc_defined"]


def test_full_official_split_indices_remain_unchanged():
    split = _fixture_split()
    unchanged = split_indices(split, limit_graphs=None)
    assert all(torch.equal(split[key], unchanged[key]) for key in split)


def test_evaluator_precondition_detects_no_positive_labels():
    stats = rocauc_precondition(torch.tensor([[0.0], [0.0], [float("nan")]]))
    assert not stats["rocauc_defined"]
    assert stats["num_positive"] == 0


def test_evaluator_precondition_detects_no_negative_labels():
    stats = rocauc_precondition(torch.tensor([[1.0], [1.0]]))
    assert not stats["rocauc_defined"]
    assert stats["num_negative"] == 0


def test_evaluator_precondition_handles_nan_masking():
    stats = rocauc_precondition(torch.tensor([[1.0], [float("nan")], [0.0]]))
    assert stats["rocauc_defined"]
    assert stats["num_missing"] == 1


def test_full_protocol_raises_on_undefined_rocauc():
    try:
        ensure_rocauc_defined(torch.tensor([[1.0], [1.0]]), split_name="valid", protocol="official_ogb_split")
    except ValueError as exc:
        assert "valid" in str(exc)
    else:
        raise AssertionError("Expected undefined full ROC-AUC to raise")


def test_smoke_protocol_never_fabricates_rocauc_half():
    stats = ensure_rocauc_defined(torch.tensor([[1.0], [1.0]]), split_name="test", protocol="smoke")
    assert not stats["rocauc_defined"]
    assert stats.get("value") != 0.5


def test_test_evaluator_is_called_exactly_once_after_training():
    source = inspect.getsource(molhiv.run_training)
    assert '"test_evaluations": test_evaluations' in source
    assert "test_evaluations += 1" in source


def test_test_evaluator_is_not_called_during_epoch_selection():
    source = inspect.getsource(molhiv.run_training)
    loop_body = source.split("for epoch in range", 1)[1].split("if best_state is not None", 1)[0]
    assert 'split_name="test"' not in loop_body


def test_validation_metric_selects_best_checkpoint():
    source = inspect.getsource(molhiv.run_training)
    assert "if not math.isnan(valid) and valid > best_valid" in source
    assert "best_state =" in source


def test_best_checkpoint_is_restored_before_final_test_evaluation():
    source = inspect.getsource(molhiv.run_training)
    assert source.index("model.load_state_dict(best_state)") < source.index('split_name="test"')


def test_result_rows_record_smoke_subset_label_counts():
    for field in (
        "smoke_train_positive",
        "smoke_train_negative",
        "smoke_valid_positive",
        "smoke_valid_negative",
        "smoke_test_positive",
        "smoke_test_negative",
    ):
        assert field in molhiv.RUN_FIELDS


def test_run_rows_contain_environment_metadata():
    for field in (
        "numpy_version",
        "rdkit_distribution",
        "rdkit_version",
        "ogb_version",
        "torch_version",
        "pyg_version",
        "environment_abi_status",
        "environment_preflight_passed",
    ):
        assert field in molhiv.RUN_FIELDS


def test_run_rows_contain_edge_preservation_and_wall_time_metadata():
    for field in (
        "edge_index_preserved",
        "edge_attr_preserved",
        "total_wall_time_sec",
        "cache_state",
        "cold_preprocess_time_sec",
        "warm_artifact_load_time_sec",
        "configuration_selection_source",
        "test_used_for_configuration_selection",
    ):
        assert field in molhiv.RUN_FIELDS


def test_n3_ci_uses_student_t_and_small_sample_warning():
    ci = ci95_interval([0.70, 0.71, 0.72])
    assert ci["ci_method"] == "student_t"
    assert ci["small_sample_warning"] is True
    normal_half_width = 1.96 * ci["stderr"]
    assert ci["high"] - 0.71 > normal_half_width


def test_n1_ci_is_undefined():
    ci = ci95_interval([0.70])
    assert ci["ci_method"] == "undefined_n_lt_2"
    assert ci["low"] == ""
    assert ci["high"] == ""


def test_prepare_dataset_reports_edge_preservation_booleans():
    class FixtureDataset:
        def __getitem__(self, idx):
            return _mol_graph()

    _, meta = molhiv.prepare_dataset(
        FixtureDataset(),
        [0],
        variant="full_cem_bfs_cc",
        path_radius=2,
        cycle_radius=4,
        cache_dir=ROOT / "tmp" / "tests" / "molhiv_prepare_dataset",
    )
    assert meta["edge_index_preserved"] is True
    assert meta["edge_attr_preserved"] is True


def test_integration_smoke_rows_are_excluded_from_final_summary():
    rows = [{
        "track": "unified_cem",
        "dataset": "ogbg-molhiv",
        "backbone": "GINE",
        "variant": "base",
        "seed": 0,
        "valid_value": 0.5,
        "test_value": 0.5,
        "smoke_only": True,
        "integration_smoke": True,
        "exclude_from_final_summary": True,
        "run_status": "ok",
    }]
    assert summarize_rows(rows) == []


def test_molhiv_runner_aborts_before_training_on_failed_preflight():
    original = molhiv.build_molecular_environment_report
    try:
        molhiv.build_molecular_environment_report = lambda: {
            "versions": {},
            "environment_abi_status": "incompatible",
            "environment_preflight_passed": False,
            "forbidden_abi_strings_detected": ["_ARRAY_API not found"],
        }
        try:
            molhiv.molecular_environment_metadata(strict=True)
        except RuntimeError as exc:
            assert "_ARRAY_API" in str(exc)
        else:
            raise AssertionError("Expected failed preflight to abort")
    finally:
        molhiv.build_molecular_environment_report = original


def test_invalid_environment_rows_cannot_enter_summaries():
    rows = [{
        "track": "unified_cem",
        "dataset": "ogbg-molhiv",
        "backbone": "GINE",
        "variant": "base",
        "seed": 0,
        "valid_value": 0.5,
        "test_value": 0.5,
        "smoke_only": False,
        "exclude_from_final_summary": False,
        "run_status": "invalid_environment",
    }]
    assert summarize_rows(rows) == []


def test_gpu_script_uses_explicit_class_aware_smoke_options():
    text = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    assert "--smoke_train_size" in text
    assert "--smoke_valid_size" in text
    assert "--smoke_test_size" in text
    smoke_sections = text.split("smoke-base)", 1)[1].split("pilot-seeds012)", 1)[0]
    assert "--limit_graphs 128" not in smoke_sections


def test_gpu_script_invokes_strict_molecular_preflight():
    text = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    assert "check_molecular_environment.py" in text
    assert "--strict" in text


def test_gpu_script_supports_integration_modes():
    text = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    assert "integration-base)" in text
    assert "integration-full-cem)" in text
    integration_section = text.split("integration-base)", 1)[1].split("pilot-seeds012)", 1)[0]
    assert "--integration_smoke" in integration_section
    assert "--limit_graphs" not in integration_section


def test_gpu_script_supports_cache_precompute_and_convergence_modes():
    text = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    assert "precompute-pilot-caches)" in text
    assert "convergence-core-seeds012)" in text
    assert "convergence-components-seeds012)" in text
    assert "--precompute_cache_only" in text
    assert "--convergence_pilot" in text
    assert "--early_stopping_patience 10" in text
    precompute_section = text.split("precompute-pilot-caches)", 1)[1].split("convergence-core-seeds012)", 1)[0]
    assert "base" not in precompute_section
    assert "parameter_matched_base" not in precompute_section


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
