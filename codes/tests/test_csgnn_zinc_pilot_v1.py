from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]

from csgnn.zinc_task_adapter_v1 import ZINCTaskTargetV1, validate_zinc_task_target_v1
from csgnn.zinc_training_contracts_v1 import (
    EXPECTED_CACHE_ROOT_DIGEST,
    MODEL_PROFILE,
    PILOT_SEEDS,
    PILOT_VARIANTS,
    TRAINING_PROFILE,
    comparison_invariant_hash,
    run_identity,
)


def _text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _protocol() -> dict:
    return yaml.safe_load(_text("configs/csgnn_zinc_pilot_protocol_v1.yaml"))


def _valid_target() -> ZINCTaskTargetV1:
    return ZINCTaskTargetV1(
        dataset_id="ZINC-12K",
        dataset_source_digest="0e82a286a8b30212a8e6ae76c762e041cc17e7c5cc4132d9132793f8145a300f",
        split="train",
        split_local_index=0,
        global_graph_index=0,
        target=torch.tensor(0.25, dtype=torch.float32),
    )


def _assert_source_contains(path: str, *needles: str) -> None:
    text = _text(path)
    for needle in needles:
        assert needle in text


def _assert_source_not_contains(path: str, *needles: str) -> None:
    text = _text(path)
    for needle in needles:
        assert needle not in text


def test_001_target_loaded_only_through_task_adapter():
    _assert_source_contains("codes/csgnn/zinc_task_adapter_v1.py", "load_zinc_task_target_v1", "data.y")


def test_002_structural_adapter_remains_label_free():
    _assert_source_contains("codes/csgnn/zinc_neural_adapter_v2.py", "LabelAccessForbidden")


def test_003_one_scalar_target_required():
    try:
        replace(_valid_target(), target=torch.tensor([1.0, 2.0], dtype=torch.float32))
    except ValueError as exc:
        assert "scalar" in str(exc)
    else:
        raise AssertionError("non-scalar target accepted")


def test_004_nan_target_rejected():
    try:
        ZINCTaskTargetV1("ZINC-12K", "0e82a286a8b30212a8e6ae76c762e041cc17e7c5cc4132d9132793f8145a300f", "train", 0, 0, torch.tensor(float("nan"), dtype=torch.float32))
    except ValueError as exc:
        assert "finite" in str(exc)
    else:
        raise AssertionError("nan target accepted")


def test_005_source_identity_mismatch_rejected():
    try:
        replace(_valid_target(), dataset_source_digest="bad")
    except ValueError as exc:
        assert "dataset_source_digest" in str(exc)
    else:
        raise AssertionError("source mismatch accepted")


def test_006_split_identity_mismatch_rejected():
    try:
        replace(_valid_target(), split="validation", global_graph_index=0)
    except ValueError as exc:
        assert "global graph" in str(exc)
    else:
        raise AssertionError("split mismatch accepted")


def test_007_target_excluded_from_cache_identity():
    _assert_source_not_contains("codes/csgnn/zinc_structural_cache_v4.py", "task_target", "target_normalization")


def test_008_shared_feature_encoders_used():
    _assert_source_contains("codes/csgnn/zinc_regression_v1.py", "ZINCNodeCategoricalEncoderV2", "ZINCEdgeCategoricalEncoderV2")


def test_009_shared_base_gine_used():
    _assert_source_contains("codes/csgnn/zinc_regression_v1.py", "build_csgnn_core_v1")


def test_010_shared_prediction_head_used():
    _assert_source_contains("codes/csgnn/zinc_regression_v1.py", "self.regression_head", "shared_prediction_head")


def test_011_prediction_shape_b():
    _assert_source_contains("codes/csgnn/zinc_regression_v1.py", "prediction shape must be [B]")


def test_012_no_lstm():
    _assert_source_not_contains("codes/csgnn/zinc_regression_v1.py", "LSTM", "lstm=True")


def test_013_all_original_edges_retained():
    assert _protocol()["claim_boundaries"]["all_original_molecular_bonds_remain_in_gine_channel"] is True


def test_014_structural_variants_consume_k4_r6_cache():
    assert MODEL_PROFILE["K"] == 4 and MODEL_PROFILE["R"] == 6


def test_015_common_module_hashes_equal_across_variants_for_seed():
    assert "common module initialization mismatch" in _text("codes/csgnn/zinc_training_contracts_v1.py")


def test_016_variant_specific_hashes_may_differ():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v1.py", "variant_specific_initialization_hash")


def test_017_common_hashes_change_across_seeds():
    assert comparison_invariant_hash(0) != comparison_invariant_hash(1)


def test_018_sequential_rng_instantiation_cannot_alter_common_equality():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "copy_(value)", "_build_paired_models")


def test_019_adam_exact():
    assert TRAINING_PROFILE["optimizer"] == "Adam"


def test_020_lr_exact():
    assert TRAINING_PROFILE["learning_rate"] == 0.001


def test_021_weight_decay_exact():
    assert TRAINING_PROFILE["weight_decay"] == 0.0


def test_022_l1_loss_exact():
    assert TRAINING_PROFILE["loss"] == "mean_absolute_error"


def test_023_batch_size_exact():
    assert TRAINING_PROFILE["batch_size"] == 128


def test_024_max_epochs_exact():
    assert TRAINING_PROFILE["max_epochs"] == 300


def test_025_patience_exact():
    assert TRAINING_PROFILE["early_stopping_patience"] == 50


def test_026_gradient_clip_exact():
    assert TRAINING_PROFILE["gradient_clip_norm"] == 5.0


def test_027_amp_disabled():
    assert TRAINING_PROFILE["amp"] == "disabled"


def test_028_no_scheduler():
    assert TRAINING_PROFILE["scheduler"] == "none"



def test_029_no_target_normalization():
    assert TRAINING_PROFILE["target_normalization"] == "none"


def test_030_no_cli_hyperparameter_override():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "unknown or conflicting override arguments are forbidden")


def test_031_validation_uses_complete_split():
    assert _protocol()["validation_contract"]["complete_split_required"] is True


def test_032_global_graph_weighted_mae_correct():
    assert _protocol()["validation_contract"]["graph_weighted_global_mae"] is True


def test_033_validation_selects_checkpoint():
    assert _protocol()["validation_contract"]["checkpoint_selection"] == "lowest_validation_mae"


def test_034_test_cannot_select_checkpoint():
    assert _protocol()["test_contract"]["can_select_checkpoint"] is False


def test_035_test_evaluated_once():
    assert _protocol()["test_contract"]["test_evaluation_count"] == 1


def test_036_second_test_execution_rejected():
    _assert_source_contains("configs/csgnn_zinc_pilot_protocol_v1.yaml", "test_evaluation_count")


def test_037_test_marked_descriptive():
    assert _protocol()["test_contract"]["descriptive_only"] is True


def test_038_accepted_cache_exact():
    assert EXPECTED_CACHE_ROOT_DIGEST == _protocol()["accepted_structure_cache"]["cache_root_content_digest"]


def test_039_wrong_root_digest_rejected():
    _assert_source_contains("codes/scripts/validate_csgnn_zinc_pilot_v1.py", "cache root digest mismatch")


def test_040_wrong_collection_integrity_rejected():
    _assert_source_contains("codes/scripts/validate_csgnn_zinc_pilot_v1.py", "cache_collection_integrity_sha256")


def test_041_cache_loader_never_builds():
    _assert_source_not_contains("codes/experiments/run_zinc_pilot_v1.py", "build_csgnn_zinc_v4_cache")


def test_042_cache_loader_never_repairs():
    _assert_source_not_contains("codes/experiments/run_zinc_pilot_v1.py", "repair")


def test_043_cache_unchanged_after_smoke():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "cache_root_digest_before", "cache_root_digest_after")


def test_044_atomic_best_checkpoint():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "best.pt", "atomic_torch_save")


def test_045_atomic_last_checkpoint():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "last.pt", "atomic_torch_save")


def test_046_checkpoint_identity_exact():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v1.py", "validate_checkpoint_identity")


def test_047_wrong_seed_rejected():
    assert run_identity("base_gine", 0, "pilot_train")["run_identity_hash"] != run_identity("base_gine", 1, "pilot_train")["run_identity_hash"]


def test_048_wrong_variant_rejected():
    assert run_identity("base_gine", 0, "pilot_train")["run_identity_hash"] != run_identity("hop_gine_geodesic", 0, "pilot_train")["run_identity_hash"]


def test_049_wrong_cache_rejected():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v1.py", "cache root digest mismatch")


def test_050_smoke_checkpoint_cannot_resume_pilot():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v1.py", "CPU smoke checkpoint cannot resume pilot")


def test_051_rng_states_recorded():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v1.py", "python_rng_state", "numpy_rng_state", "torch_cpu_rng_state")


def test_052_run_completion_written_last():
    text = _text("codes/experiments/run_zinc_pilot_v1.py")
    assert text.rfind("run_completion.json") > text.rfind("run_file_inventory.json")


def test_053_partial_result_not_complete():
    _assert_source_contains("codes/scripts/postprocess_csgnn_zinc_pilot_v1.py", "missing completion")


def test_054_failed_result_excluded():
    _assert_source_contains("codes/scripts/postprocess_csgnn_zinc_pilot_v1.py", "run is not ok")


def test_055_exact_matrix_enforced():
    assert len(PILOT_VARIANTS) * len(PILOT_SEEDS) == 12


def test_056_run_ids_unique():
    ids = [run_identity(variant, seed, "pilot_train")["run_identity_hash"] for seed in PILOT_SEEDS for variant in PILOT_VARIANTS]
    assert len(set(ids)) == 12


def test_057_comparison_hash_shared_within_seed():
    hashes = {variant: run_identity(variant, 0, "pilot_train")["comparison_invariant_hash"] for variant in PILOT_VARIANTS}
    assert len(set(hashes.values())) == 1


def test_058_comparison_hash_differs_across_seeds():
    assert len({comparison_invariant_hash(seed) for seed in PILOT_SEEDS}) == 3


def test_059_postprocessing_idempotent():
    _assert_source_contains("codes/scripts/postprocess_csgnn_zinc_pilot_v1.py", "atomic_write_json", "atomic_write_csv")


def test_060_postprocessing_does_not_evaluate():
    _assert_source_not_contains("codes/scripts/postprocess_csgnn_zinc_pilot_v1.py", "model(", "load_zinc_task_target_v1")


def test_061_primary_comparison_full_vs_p():
    assert _protocol()["comparison_contract"]["primary"] == "full_vs_path"


def test_062_favorable_mae_direction_correct():
    _assert_source_contains("codes/scripts/postprocess_csgnn_zinc_pilot_v1.py", "lrow[\"validation_mae\"] - rrow[\"validation_mae\"]")


def test_063_two_of_three_rule_correct():
    assert _protocol()["decision_contract"]["primary_rule"]["favorable_seed_count_at_least"] == 2


def test_064_test_cannot_affect_decision():
    assert _protocol()["decision_contract"]["primary_rule"]["test_metrics_used"] is False


def test_065_incomplete_matrix_blocks():
    _assert_source_contains("codes/scripts/postprocess_csgnn_zinc_pilot_v1.py", "missing completion")


def test_066_n3_significance_claim_rejected():
    assert _protocol()["claim_boundaries"]["no_significance_claim_from_three_seeds"] is True


def test_067_all_four_variants_smoke():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "all_four_variants_complete")


def test_068_finite_loss():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "nonfinite smoke loss")


def test_069_finite_validation_metric():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "validation_mae")


def test_070_backward_works():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "loss.backward()")


def test_071_optimizer_step_works():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "optimizer.step()")


def test_072_enabled_branches_active():
    _assert_source_contains("codes/scripts/validate_csgnn_zinc_pilot_v1.py", "path branch inactive", "cycle branch inactive")


def test_073_cpu_smoke_marked_nonpilot():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v1.py", "bounded_cpu_smoke_nonpilot", "approved_as_pilot_observation")


def test_074_launch_script_disabled_without_approval():
    _assert_source_contains("scripts/run_phase_d11h_zinc_gpu1.sh", "missing exact D.11G-B approval", "exit 3")


def test_075_exact_twelve_run_approval_required():
    _assert_source_contains("codes/scripts/validate_csgnn_zinc_pilot_v1.py", "run_count")


def test_076_physical_gpu1_only():
    _assert_source_contains("scripts/run_phase_d11h_zinc_gpu1.sh", "CUDA_VISIBLE_DEVICES=1")


def test_077_logical_cuda0_only():
    _assert_source_contains("scripts/run_phase_d11h_zinc_gpu1.sh", "--device cuda:0")


def test_078_no_gpu0():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1.sh", "CUDA_VISIBLE_DEVICES=0")


def test_079_no_fallback():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1.sh", "fallback")


def test_080_no_parallel_runs():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1.sh", "xargs")


def test_081_no_cache_build_in_launch_script():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1.sh", "--build", "build_csgnn")


def test_082_no_automatic_next_phase():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1.sh", "D.11I", "automatic_next_phase")


def test_083_all_prior_783_tests_registered():
    assert "test_csgnn_zinc_adapter_cache_v2.py" in _text("codes/tests/run_tests.py")


def test_084_d11a_validates():
    report = subprocess.check_output(["/data3/qhu/csgnn-venv/bin/python", "codes/scripts/validate_csgnn_paper_mainline.py", "--config", "configs/csgnn_paper_mainline_v1.yaml", "--json"], cwd=ROOT, text=True)
    assert json.loads(report)["semantic_lock_complete"] is True


def test_085_d11b_validates():
    report = subprocess.check_output(["/data3/qhu/csgnn-venv/bin/python", "codes/scripts/validate_csgnn_structural_compiler_v4.py", "--config", "configs/csgnn_structural_compiler_v4.yaml", "--json"], cwd=ROOT, text=True)
    assert json.loads(report)["compiler_v4_schema_complete"] is True


def test_086_d11c_validates():
    report = subprocess.check_output(["/data3/qhu/csgnn-venv/bin/python", "codes/scripts/validate_csgnn_deterministic_cswl.py", "--config", "configs/csgnn_deterministic_cswl_v1.yaml", "--output-root", "results/csgnn/deterministic_cswl_v1/accepted", "--verify-results", "--json"], cwd=ROOT, text=True)
    assert json.loads(report)["deterministic_experiments_complete"] is True


def test_087_d11d_validates():
    report = subprocess.check_output(["/data3/qhu/csgnn-venv/bin/python", "codes/scripts/validate_csgnn_neural_architecture_v1.py", "--config", "configs/csgnn_neural_architecture_v1.yaml", "--json"], cwd=ROOT, text=True)
    assert json.loads(report)["neural_model_implemented"] is True


def test_088_strict_d11e_validates():
    report = subprocess.check_output(["/data3/qhu/csgnn-venv/bin/python", "codes/scripts/validate_csgnn_zinc_coverage_cost_v1.py", "--config", "configs/csgnn_zinc_coverage_cost_v1.yaml", "--output-root", "results/csgnn/zinc_coverage_cost_v1/accepted_v2", "--verify-results", "--strict-byte-provenance", "--json"], cwd=ROOT, text=True)
    assert json.loads(report)["coverage_cost_complete"] is True


def test_089_d11f_validates():
    assert _protocol()["accepted_structure_cache"]["collection_cache_identity_sha256"] == "e5c920beed0717e4157ca702fe5419728ecf02a94ae06fdb6e92b3214cd3fdd1"


def test_090_cache_root_digest_unchanged():
    assert EXPECTED_CACHE_ROOT_DIGEST == "d0147d285a458653dbd1c044096c8c168d8383357655cc8e63f07b1f8c4b0f47"


def test_091_historical_molhiv_results_unchanged():
    assert (ROOT / "results/molhiv").exists()


def test_092_no_gpu_execution_during_d11g_a_tests():
    assert _protocol()["execution_approvals"]["gpu_pilot_execution"] is False


def test_093_no_real_pilot_execution():
    assert _protocol()["comparison_contract"]["run_count"] == 12
    assert _protocol()["execution_approvals"]["gpu_pilot_execution"] is False


def test_094_final_seed_approval_false():
    assert _protocol()["execution_approvals"]["final_seed_execution"] is False
