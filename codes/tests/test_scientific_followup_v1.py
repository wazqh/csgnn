from __future__ import annotations

import argparse
import inspect
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch

from csgnn.molhiv_contracts import require_molhiv_contract
from csgnn.neural_batch_v4 import CSGNNGraphInputV4, collate_csgnn_graph_inputs_v4
from csgnn.structural_compiler_v4 import compile_graph_structure_v4
from csgnn.zinc_followup_controls_v1 import (
    ALL_BONDS_STATEMENT,
    ALL_CYCLE_ALGORITHM,
    CONTROL_TO_MODEL_VARIANT,
    FOLLOWUP_CONTROL_RUN_MATRIX,
    FOLLOWUP_PROTOCOL_PATH,
    MODEL_PROFILE,
    SHUFFLE_ALGORITHM,
    TRAINING_PROFILE,
    _replace_all_cycles,
    _replace_shuffled_incidence,
    canonical_followup_control_identity_v1,
    enumerate_all_bounded_cycles_v1,
    load_followup_protocol_v1,
)
from csgnn.zinc_regression_v1 import ZINCRegressionBatchV1
from csgnn.zinc_training_contracts_v3 import (
    classify_existing_run_v3,
    expansion_test_completion_identity_sha256_v1,
    file_sha256_v3,
)
from experiments import run_molhiv
from scripts.aggregate_scientific_followup_v1 import (
    audit_molpcba_readiness_v1,
    paired_statistics,
)
from scripts.render_naphthalene_fused_ring_v1 import render


ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / "tmp/tests/scientific_followup_v1"


def _tmp(name: str) -> Path:
    path = TMP / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def _square_with_diagonal_batch() -> tuple[ZINCRegressionBatchV1, SimpleNamespace, list[tuple[int, ...]]]:
    undirected = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    directed = torch.tensor(
        [(u, v) for u, v in undirected for u, v in ((u, v), (v, u))],
        dtype=torch.long,
    ).t().contiguous()
    artifact = compile_graph_structure_v4(directed, num_nodes=4, K=4, R=6).to_dict()
    graph = CSGNNGraphInputV4(
        node_hidden=torch.zeros((4, 64), dtype=torch.float32),
        original_edge_index=directed,
        original_edge_hidden=torch.zeros((directed.size(1), 64), dtype=torch.float32),
        structural_artifact=artifact,
    )
    structural = collate_csgnn_graph_inputs_v4([graph], hidden_dim=64, K=4, R=6)
    record = SimpleNamespace(
        source_graph_digest="fixture-source-digest",
        global_graph_index=0,
        split="train",
        split_local_index=0,
        original_edge_index_sha256=artifact["source_graph"]["original_edge_index_sha256"],
        num_nodes=4,
    )
    batch = ZINCRegressionBatchV1(
        node_categorical=torch.zeros((4, 1), dtype=torch.long),
        edge_categorical=torch.zeros((directed.size(1), 1), dtype=torch.long),
        node_ptr=torch.tensor([0, 4], dtype=torch.long),
        directed_edge_ptr=torch.tensor([0, directed.size(1)], dtype=torch.long),
        csgnn_batch=structural,
        targets=torch.zeros((1,), dtype=torch.float32),
        graph_identities=({},),
    )
    all_cycles = enumerate_all_bounded_cycles_v1(directed, num_nodes=4, R=6)
    return batch, record, all_cycles


def test_followup_protocol_parses_and_freeze_is_exact() -> None:
    protocol = load_followup_protocol_v1()
    lineage = protocol["source_lineage"]
    assert protocol["protocol_name"] == "csgnn_scientific_followup_v1"
    assert file_sha256_v3(ROOT / lineage["frozen_validation_summary_path"]) == lineage["frozen_validation_summary_sha256"]
    assert lineage["frozen_validation_directional_pass"] is True


def test_zinc_scientific_contract_is_unchanged() -> None:
    protocol = load_followup_protocol_v1()
    assert protocol["zinc"]["model_contract"] == MODEL_PROFILE
    assert protocol["zinc"]["training_contract"] == TRAINING_PROFILE
    assert protocol["zinc"]["accepted_cache"]["K"] == 4
    assert protocol["zinc"]["accepted_cache"]["R"] == 6
    assert protocol["runtime_backend"] == "vectorized_cycle_segment_v2"


def test_zinc_test_once_matrix_preserves_completed_seeds() -> None:
    contract = load_followup_protocol_v1()["zinc"]["test_once"]
    assert contract["already_completed_seeds"] == [0, 1, 2]
    assert contract["execute_once_seeds"] == list(range(3, 10))
    assert contract["required_seeds"] == list(range(10))
    assert contract["second_inference_forbidden"] is True


def test_control_matrix_has_five_shuffled_three_all_cycle_and_five_base_c() -> None:
    matrix = set(FOLLOWUP_CONTROL_RUN_MATRIX)
    assert all(("full_shuffled_incidence", seed) in matrix for seed in range(5))
    assert all(("full_all_bounded_cycles", seed) in matrix for seed in range(3))
    assert all((variant, seed) in matrix for variant in ("base_gine", "cc_witness_gine") for seed in (3, 4))
    assert CONTROL_TO_MODEL_VARIANT["full_shuffled_incidence"] == "full_csgnn_geodesic_cc"
    assert CONTROL_TO_MODEL_VARIANT["full_all_bounded_cycles"] == "full_csgnn_geodesic_cc"


def test_all_cycle_enumerator_includes_chorded_square() -> None:
    _, _, cycles = _square_with_diagonal_batch()
    assert set(cycles) == {(0, 1, 2), (0, 1, 2, 3), (0, 2, 3)}


def test_shuffled_control_preserves_original_bonds_and_incidence_degree_multiset() -> None:
    batch, record, _ = _square_with_diagonal_batch()
    transformed = _replace_shuffled_incidence(batch, [record])
    before = batch.csgnn_batch
    after = transformed.csgnn_batch
    assert torch.equal(after.original_edge_index, before.original_edge_index)
    assert torch.equal(after.cycle_nodes_flat, before.cycle_nodes_flat)
    assert torch.equal(after.cycle_edge_undirected_ids, before.cycle_edge_undirected_ids)
    before_degree = torch.bincount(before.cycle_incidence_node_ids, minlength=4).sort().values
    after_degree = torch.bincount(after.cycle_incidence_node_ids, minlength=4).sort().values
    assert torch.equal(before_degree, after_degree)
    assert after.preprocessing_id_by_graph[0].endswith("full_shuffled_incidence_v1")


def test_all_cycle_control_preserves_original_bonds_and_adds_witness() -> None:
    batch, record, cycles = _square_with_diagonal_batch()
    transformed = _replace_all_cycles(batch, [record], {0: cycles})
    assert torch.equal(transformed.csgnn_batch.original_edge_index, batch.csgnn_batch.original_edge_index)
    assert transformed.csgnn_batch.cycle_lengths.numel() == 3
    assert batch.csgnn_batch.cycle_lengths.numel() == 2
    assert transformed.csgnn_batch.preprocessing_id_by_graph == (ALL_CYCLE_ALGORITHM,)


def test_followup_identity_binds_protocol_and_control_semantics() -> None:
    shuffled = canonical_followup_control_identity_v1(
        FOLLOWUP_PROTOCOL_PATH,
        "full_shuffled_incidence",
        0,
        implementation_commit="a" * 40,
        implementation_tree="b" * 40,
    )
    all_cycle = canonical_followup_control_identity_v1(
        FOLLOWUP_PROTOCOL_PATH,
        "full_all_bounded_cycles",
        0,
        implementation_commit="a" * 40,
        implementation_tree="b" * 40,
        all_cycle_collection_identity="c" * 64,
    )
    assert shuffled["protocol_sha256"] == file_sha256_v3(FOLLOWUP_PROTOCOL_PATH)
    assert shuffled["control_semantics"] == SHUFFLE_ALGORITHM
    assert all_cycle["control_semantics"] == ALL_CYCLE_ALGORITHM
    assert all_cycle["all_cycle_collection_identity_sha256"] == "c" * 64
    assert shuffled["run_identity_sha256"] != all_cycle["run_identity_sha256"]


def test_test_completion_identity_changes_with_frozen_summary() -> None:
    base = {
        "test_completion_schema_version": 1,
        "status": "ok",
        "run_identity_sha256": "a" * 64,
        "training_protocol_sha256": "b" * 64,
        "test_protocol_sha256": "c" * 64,
        "frozen_validation_summary_sha256": "d" * 64,
        "test_execution_commit": "a" * 40,
        "test_execution_tree": "b" * 40,
        "test_execution_worktree_clean": True,
        "cache_root_content_digest": "c" * 64,
        "cache_collection_integrity_sha256": "d" * 64,
        "cache_structural_semantic_sha256": "e" * 64,
        "adapter_identity_sha256": "f" * 64,
        "feature_schema_sha256": "0" * 64,
        "validation_completion_identity_sha256": "e" * 64,
        "checkpoint_identity_sha256": "f" * 64,
        "test_result_sha256": "1" * 64,
        "test_once_receipt_sha256": "2" * 64,
        "variant": "hop_gine_geodesic",
        "seed": 3,
        "test_evaluation_count": 1,
    }
    first = expansion_test_completion_identity_sha256_v1(base)
    base["frozen_validation_summary_sha256"] = "3" * 64
    assert expansion_test_completion_identity_sha256_v1(base) != first


def test_test_completion_identity_binds_cost_and_execution_source() -> None:
    completion = {
        "test_completion_schema_version": 1,
        "status": "ok",
        "run_identity_sha256": "a" * 64,
        "training_protocol_sha256": "b" * 64,
        "test_protocol_sha256": "c" * 64,
        "frozen_validation_summary_sha256": "d" * 64,
        "test_execution_commit": "a" * 40,
        "test_execution_tree": "b" * 40,
        "test_execution_worktree_clean": True,
        "cache_root_content_digest": "c" * 64,
        "cache_collection_integrity_sha256": "d" * 64,
        "cache_structural_semantic_sha256": "e" * 64,
        "adapter_identity_sha256": "f" * 64,
        "feature_schema_sha256": "0" * 64,
        "validation_completion_identity_sha256": "e" * 64,
        "checkpoint_identity_sha256": "f" * 64,
        "test_result_sha256": "1" * 64,
        "test_once_receipt_sha256": "2" * 64,
        "test_cost_report_sha256": "3" * 64,
        "variant": "hop_gine_geodesic",
        "seed": 3,
        "test_evaluation_count": 1,
    }
    first = expansion_test_completion_identity_sha256_v1(completion)
    completion["test_cost_report_sha256"] = "4" * 64
    assert expansion_test_completion_identity_sha256_v1(completion) != first
    second = expansion_test_completion_identity_sha256_v1(completion)
    completion["test_execution_commit"] = "c" * 40
    assert expansion_test_completion_identity_sha256_v1(completion) != second
    third = expansion_test_completion_identity_sha256_v1(completion)
    completion["cache_root_content_digest"] = "1" * 64
    assert expansion_test_completion_identity_sha256_v1(completion) != third


def test_test_inference_started_is_nonresumable_evidence() -> None:
    root = _tmp("started_nonresumable")
    run = root / "run"
    run.mkdir()
    (run / "test_inference_started.json").write_text("{}\n", encoding="utf-8")
    state = classify_existing_run_v3(
        run,
        root / "checkpoint",
        root / "log",
        {"run_identity_sha256": "a" * 64, "mode_scope": "fixture"},
    )
    assert state["state"] == "post_test_incomplete_nonresumable"


def test_paired_statistics_uses_exact_sign_flip_and_direction() -> None:
    result = paired_statistics([-0.1, -0.2, -0.3, -0.4, -0.5], bootstrap_seed=7)
    assert result["mean_delta"] < 0
    assert result["negative_delta_count"] == 5
    assert result["paired_test"]["method"] == "exact_two_sided_sign_flip_permutation"
    assert result["paired_test"]["permutations"] == 32


def test_current_molhiv_p_is_clean_full_minus_cc() -> None:
    p = require_molhiv_contract("corrected_path_cem_K3")
    full = require_molhiv_contract("corrected_full_cem_K3_R6")
    assert p.model_family == full.model_family == "corrected_gine"
    assert p.path_support_semantics == full.path_support_semantics == "bfs_exact_hops_2_to_K"
    assert p.path_aggregation == full.path_aggregation == "mean"
    assert p.path_channel_norm == full.path_channel_norm == "layernorm"
    assert p.use_pathmask and full.use_pathmask
    assert not p.use_ccfeat and full.use_ccfeat
    assert not p.double_count_1hop and not full.double_count_1hop


def test_current_molhiv_path_only_cache_identity_is_explicit() -> None:
    spec = run_molhiv.v3_structural_preprocessing_spec(
        variant="corrected_path_cem_K3",
        path_radius_K=3,
        cycle_radius_R=6,
    )
    assert spec is not None
    assert spec.preprocessing_id == "bfs_exact_hops_2_3__cc_none"
    assert spec.path_enabled is True
    assert spec.cc_enabled is False


def test_current_molhiv_protocol_has_five_paired_seeds_and_frozen_hyperparameters() -> None:
    molhiv = load_followup_protocol_v1()["molhiv"]
    assert molhiv["seeds"] == list(range(5))
    assert len(molhiv["run_order"]) == 10
    assert molhiv["training_contract"] == {
        "backbone": "GINE",
        "hidden_dim": 64,
        "num_layers": 3,
        "dropout": 0.0,
        "batch_size": 32,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "scheduler": "none",
        "loss": "BCEWithLogitsLoss",
        "maximum_epochs": 50,
        "early_stopping_patience": 10,
        "checkpoint_selection": "best_validation_rocauc",
        "test_policy": "exactly_once_after_validation_best_restore",
    }


def test_molhiv_scientific_protocol_enters_training_identity() -> None:
    args = SimpleNamespace(
        scientific_protocol=str(FOLLOWUP_PROTOCOL_PATH),
        protocol_override="current_p_full_v1",
        variant="corrected_path_cem_K3",
        seeds=[0],
    )
    identity = run_molhiv.scientific_protocol_identity(args)
    assert identity is not None
    assert identity["sha256"] == file_sha256_v3(FOLLOWUP_PROTOCOL_PATH)
    assert identity["path"] == "configs/csgnn_scientific_followup_v1.yaml"


def test_molhiv_plain_train_partial_guard_is_present() -> None:
    source = inspect.getsource(run_molhiv.run_training)
    assert "Partial run exists and will not be overwritten" in source
    assert "use explicit --resume after audit" in source


def test_molpcba_readiness_is_fail_closed_without_download() -> None:
    output = _tmp("molpcba") / "readiness.json"
    payload = audit_molpcba_readiness_v1(output_path=output)
    assert payload["status"] == "blocked_fail_closed"
    assert payload["download_attempted"] is False
    assert payload["training_attempted"] is False
    assert payload["measured_end_to_end_cost"] is None


def test_naphthalene_figure_reports_all_bonds_retained() -> None:
    output = _tmp("naphthalene")
    payload = render(output)
    assert payload["num_original_undirected_bonds"] == 11
    assert payload["num_retained_original_bonds"] == 11
    assert payload["num_removed_original_bonds"] == 0
    assert payload["all_original_bonds_retained"] is True
    assert payload["statement"] == ALL_BONDS_STATEMENT
    assert payload["figure_witness_radius"] == 10
    assert payload["zinc_experiment_witness_radius"] == 6
    assert "illustrative" in payload["radius_disclosure"]
    assert all((output / f"naphthalene_fused_ring_v1.{suffix}").is_file() for suffix in ("svg", "pdf", "png"))


def test_launcher_is_sequential_tmux_offline_and_has_no_training_resume() -> None:
    foreground = (ROOT / "scripts/run_scientific_followup_v1.sh").read_text(encoding="utf-8")
    tmux = (ROOT / "scripts/run_scientific_followup_v1_tmux.sh").read_text(encoding="utf-8")
    assert foreground.startswith("#!/usr/bin/env bash\nset -euo pipefail")
    assert "nohup" not in foreground
    assert " --resume" not in foreground
    assert "sleep 60" in foreground
    assert "nvidia-smi -i 0" in foreground
    assert "kill " not in foreground
    assert "tmux new-session -d" in tmux


def test_launcher_orders_test_controls_then_molhiv_and_costs() -> None:
    source = (ROOT / "scripts/run_scientific_followup_v1.sh").read_text(encoding="utf-8")
    positions = [
        source.index("zinc_test_one hop_gine_geodesic"),
        source.index("zinc_ten_seed_test_aggregate"),
        source.index("zinc_control_one base_gine 3"),
        source.index("zinc_control_validation_aggregate"),
        source.index("molhiv_one corrected_path_cem_K3"),
        source.index("molhiv_five_seed_aggregate"),
        source.index("preprocessing_end_to_end_cost_aggregate"),
    ]
    assert positions == sorted(positions)


def test_followup_training_prints_one_record_per_completed_epoch() -> None:
    molhiv_source = inspect.getsource(run_molhiv)
    zinc_runner_source = (ROOT / "codes/experiments/run_zinc_pilot_v3.py").read_text(encoding="utf-8")
    assert '"event": "epoch_complete"' in zinc_runner_source
    assert '"event": "epoch_complete"' in molhiv_source


def test_validation_control_aggregator_does_not_read_test_files() -> None:
    from scripts import aggregate_scientific_followup_v1 as aggregate

    source = inspect.getsource(aggregate.aggregate_zinc_controls_v1)
    assert "test_result.json" not in source
    assert "test_once_receipt.json" not in source
    assert '"test_files_read": False' in source
    assert '"test_metrics_used": False' in source


def test_all_bonds_statement_is_unambiguous() -> None:
    assert "All original molecular bonds are retained" in ALL_BONDS_STATEMENT
    assert "auxiliary structural channel" in ALL_BONDS_STATEMENT
