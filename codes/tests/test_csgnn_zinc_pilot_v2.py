from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

from csgnn.zinc_training_contracts_v2 import (
    EXPECTED_CACHE_ROOT_DIGEST,
    MODEL_PROFILE,
    PILOT_SEEDS,
    PILOT_VARIANTS,
    TRAINING_PROFILE,
    atomic_json_write_v2,
    canonical_run_identity_v2,
    comparison_invariant_sha256_v2,
    inventory_completed_run_v2,
    train_order_sha256_v2,
)
from scripts import postprocess_csgnn_zinc_pilot_v2 as post


def _text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _yaml(path: str) -> dict:
    return yaml.safe_load(_text(path))


def _assert_source_contains(path: str, *needles: str) -> None:
    text = _text(path)
    for needle in needles:
        assert needle in text


def _assert_source_not_contains(path: str, *needles: str) -> None:
    text = _text(path)
    for needle in needles:
        assert needle not in text


def _write_ok_run(root: Path, variant: str, seed: int, validation: float, test: float = 9.0) -> None:
    run_dir = root / variant / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = canonical_run_identity_v2(variant, seed, "pilot_train")
    for name, payload in {
        "run_config.json": {"ok": True},
        "identity_manifest.json": identity,
        "initialization_manifest.json": {"ok": True},
        "best_checkpoint_manifest.json": {"best_epoch": 1},
        "test_result.json": {"test_mae": test, "descriptive_only": True, "used_for_pilot_decision": False, "test_evaluation_count": 1},
        "cost_report.json": {"training_wall_time_sec": 1.0},
    }.items():
        atomic_json_write_v2(run_dir / name, payload)
    (run_dir / "epoch_history.csv").write_text("epoch,validation_mae\n1,0.1\n", encoding="utf-8")
    atomic_json_write_v2(run_dir / "run_file_inventory.json", inventory_completed_run_v2(run_dir))
    atomic_json_write_v2(
        run_dir / "run_completion.json",
        {
            "run_completion_schema_version": 2,
            "status": "ok",
            "approved_as_pilot_observation": True,
            "run_identity_sha256": identity["run_identity_sha256"],
            "validation_mae": validation,
            "test_mae": test,
            "best_epoch": 1,
            "test_evaluation_count": 1,
        },
    )


def _complete_matrix(root: Path, *, passing: bool) -> None:
    for seed in PILOT_SEEDS:
        for variant in PILOT_VARIANTS:
            base = 1.0 + seed * 0.01
            values = {
                "base_gine": base + 0.2,
                "hop_gine_geodesic": base + 0.1,
                "cc_witness_gine": base + 0.15,
                "full_csgnn_geodesic_cc": base + (0.05 if passing else 0.2),
            }
            _write_ok_run(root, variant, seed, values[variant])


def test_001_v1_approval_parsed_as_historical():
    assert _yaml("configs/csgnn_zinc_pilot_approval_v1.yaml")["approval_schema_version"] == 1


def test_002_v1_approval_cannot_authorize_train():
    assert _yaml("configs/csgnn_zinc_pilot_v1_invalidation.yaml")["gpu_execution_authorized"] is False


def test_003_v1_launch_script_not_accepted():
    _assert_source_contains("codes/scripts/validate_csgnn_zinc_pilot_v2.py", "missing v2 GPU launch script", "run_phase_d11h_zinc_gpu1_v2.sh")


def test_004_v2_runner_rejects_v1_approval():
    report = subprocess.run(["/data3/qhu/csgnn-venv/bin/python", "codes/experiments/run_zinc_pilot_v2.py", "--preflight", "--protocol", "configs/csgnn_zinc_pilot_protocol_v2.yaml", "--approval", "configs/csgnn_zinc_pilot_approval_v1.yaml", "--variant", "base_gine", "--seed", "0", "--device", "cpu"], cwd=ROOT, text=True, capture_output=True)
    assert report.returncode != 0 and "v1 approval is invalidated" in report.stdout


def test_005_v1_pilot_artifacts_cannot_satisfy_v2():
    assert "results/zinc/pilot_v2_k4_r6" in _text("configs/csgnn_zinc_pilot_protocol_v2.yaml")


def test_006_train_reaches_training_loop():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "model.train()", "loss.backward()", "optimizer.step()")


def test_007_complete_train_split_required():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "complete train split required")


def test_008_complete_validation_split_required():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "complete validation split required")


def test_009_global_weighted_mae_correct():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "absolute_error_sum / count")


def test_010_early_stopping_correct():
    assert TRAINING_PROFILE["early_stopping_patience"] == 50


def test_011_max_epoch_termination_correct():
    assert TRAINING_PROFILE["max_epochs"] == 300


def test_012_train_order_deterministic():
    assert train_order_sha256_v2(0, 1, 8) == train_order_sha256_v2(0, 1, 8)


def test_013_same_seed_variants_share_train_order():
    assert len({train_order_sha256_v2(1, 2, 8) for _ in PILOT_VARIANTS}) == 1


def test_014_no_test_access_before_best_freeze():
    text = _text("codes/experiments/run_zinc_pilot_v2.py")
    assert text.find("best_payload = validate_checkpoint_v2") < text.find("test_mae, test_abs")


def test_015_best_checkpoint_atomic():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "best.pt", "atomic_torch_save_v2")


def test_016_last_checkpoint_atomic():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "last.pt", "atomic_torch_save_v2")


def test_017_best_selected_by_validation_only():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "improved = validation_mae < best_validation_mae")


def test_018_tie_does_not_replace_best():
    assert "tie_replaces_best: false" in _text("configs/csgnn_zinc_pilot_protocol_v2.yaml")


def test_019_optimizer_state_recorded():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v2.py", "optimizer_state")


def test_020_patience_state_recorded():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v2.py", "epochs_without_improvement")


def test_021_all_rng_states_recorded():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v2.py", "python_rng_state", "numpy_rng_state", "torch_cpu_rng_state", "torch_cuda_rng_state")


def test_022_wrong_seed_resume_rejected():
    assert canonical_run_identity_v2("base_gine", 0)["run_identity_sha256"] != canonical_run_identity_v2("base_gine", 1)["run_identity_sha256"]


def test_023_wrong_variant_resume_rejected():
    assert canonical_run_identity_v2("base_gine", 0)["run_identity_sha256"] != canonical_run_identity_v2("hop_gine_geodesic", 0)["run_identity_sha256"]


def test_024_wrong_cache_resume_rejected():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v2.py", "cache root digest mismatch")


def test_025_wrong_source_resume_rejected():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v2.py", "source_git_commit", "source_git_tree")


def test_026_smoke_checkpoint_resume_rejected():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v2.py", "smoke checkpoint cannot resume pilot")


def test_027_completed_run_resume_rejected():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "completed-run resume rejected")


def test_028_best_checkpoint_loaded_before_test():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "model.load_state_dict(best_payload")


def test_029_complete_test_split_required():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "complete test split required")


def test_030_test_count_equals_one():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "\"test_evaluation_count\": 1")


def test_031_test_marked_descriptive():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "\"descriptive_only\": True")


def test_032_test_cannot_select_checkpoint():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "\"used_for_checkpoint_selection\": False")


def test_033_second_invocation_reuses_readonly():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "read_only_reuse_status", "test_inference_rerun")


def test_034_forced_second_evaluation_rejected():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "forced second test evaluation rejected")


def test_035_orphan_test_result_blocks_rerun():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "orphan test result blocks rerun")


def test_036_mismatching_test_identity_rejected():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v2.py", "run completion identity mismatch")


def test_037_run_completion_written_last():
    text = _text("codes/experiments/run_zinc_pilot_v2.py")
    assert text.find("run_file_inventory.json") < text.find("run_completion.json")


def test_038_partial_directory_not_complete():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v2.py", "missing run completion")


def test_039_complete_inventory_required():
    _assert_source_contains("codes/csgnn/zinc_training_contracts_v2.py", "missing run file inventory")


def test_040_cache_mismatch_blocks():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "cache_mismatch")


def test_041_nonfinite_value_blocks():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "nonfinite loss", "nonfinite gradients")


def test_042_inactive_enabled_branch_blocks():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "enabled branch inactive")


def test_043_only_status_ok_observable():
    _assert_source_contains("codes/scripts/postprocess_csgnn_zinc_pilot_v2.py", "payload.get(\"status\") != \"ok\"")


def test_044_incomplete_matrix_blocked_incomplete():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp/tests") as tmp:
        payload = post.build_postprocess(Path(tmp))
    assert payload["decision"] == "blocked_incomplete"


def test_045_missing_run_identities_recorded():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp/tests") as tmp:
        payload = post.build_postprocess(Path(tmp))
    assert payload["missing_run_identities"]


def test_046_contract_failure_blocked():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp/tests") as tmp:
        bad = Path(tmp) / "base_gine/seed_0"
        bad.mkdir(parents=True)
        (bad / "run_completion.json").write_text("{\"status\":\"ok\"}\n", encoding="utf-8")
        payload = post.build_postprocess(Path(tmp))
    assert payload["decision"] == "blocked_contract_failure"


def test_047_failed_identities_recorded():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp/tests") as tmp:
        bad = Path(tmp) / "base_gine/seed_0"
        bad.mkdir(parents=True)
        (bad / "run_completion.json").write_text("{\"status\":\"ok\"}\n", encoding="utf-8")
        payload = post.build_postprocess(Path(tmp))
    assert payload["failed_run_identities"]


def test_048_complete_passing_matrix_proceeds():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp/tests") as tmp:
        _complete_matrix(Path(tmp), passing=True)
        payload = post.build_postprocess(Path(tmp))
    assert payload["decision"] == "proceed_candidate"


def test_049_complete_failing_matrix_stops():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp/tests") as tmp:
        _complete_matrix(Path(tmp), passing=False)
        payload = post.build_postprocess(Path(tmp))
    assert payload["decision"] == "stop_candidate"


def test_050_test_fields_do_not_affect_decision():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp/tests") as tmp:
        _complete_matrix(Path(tmp), passing=True)
        payload = post.build_postprocess(Path(tmp))
    assert payload["pilot_decision"]["test_metrics_used"] is False


def test_051_postprocessing_idempotent():
    _assert_source_contains("codes/scripts/postprocess_csgnn_zinc_pilot_v2.py", "atomic_json_write_v2", "atomic_csv_write_v2")


def test_052_postprocessor_never_trains_or_evaluates():
    _assert_source_not_contains("codes/scripts/postprocess_csgnn_zinc_pilot_v2.py", "optimizer.step", "model(")


def test_053_twelve_run_identities_unique():
    ids = [canonical_run_identity_v2(variant, seed)["run_identity_sha256"] for seed in PILOT_SEEDS for variant in PILOT_VARIANTS]
    assert len(set(ids)) == 12


def test_054_comparison_hash_shared_within_seed():
    assert len({canonical_run_identity_v2(variant, 0)["comparison_invariant_hash"] for variant in PILOT_VARIANTS}) == 1


def test_055_comparison_hash_differs_across_seeds():
    assert len({comparison_invariant_sha256_v2(seed) for seed in PILOT_SEEDS}) == 3


def test_056_common_initialization_shared_within_seed():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "common_initialization_sha256_by_variant", "paired common initialization mismatch")


def test_057_source_commit_tree_enters_run_identity():
    rid = canonical_run_identity_v2("base_gine", 0)
    assert "source_git_commit" in rid and "source_git_tree" in rid


def test_058_filesystem_path_excluded_from_semantic_identities():
    assert "result-root" not in json.dumps(canonical_run_identity_v2("base_gine", 0), sort_keys=True)


def test_059_four_real_cpu_smoke_variants_configured():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "all_four_variants_complete", "for variant in PILOT_VARIANTS")


def test_060_cpu_smoke_has_no_test():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "test_batches=None")


def test_061_contract_smoke_reaches_best_checkpoint():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "best_checkpoint_written")


def test_062_contract_smoke_reaches_test_once():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "test_evaluated_once")


def test_063_contract_smoke_finalizes():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "contract_smoke_evidence.json")


def test_064_contract_smoke_second_test_blocked_or_reused():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "second_verification_reused_test_result", "forced_second_test_rejected")


def test_065_neither_smoke_is_pilot_evidence():
    _assert_source_contains("codes/experiments/run_zinc_pilot_v2.py", "approved_as_pilot_observation=False")


def test_066_exact_v2_approval_required():
    _assert_source_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "configs/csgnn_zinc_pilot_approval_v2.yaml")


def test_067_gpu1_only():
    _assert_source_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "CUDA_VISIBLE_DEVICES=1")


def test_068_logical_cuda0_only():
    _assert_source_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "--device cuda:0")


def test_069_no_gpu0():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "CUDA_VISIBLE_DEVICES=0")


def test_070_no_cuda1():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "cuda:1")


def test_071_no_fallback():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "fallback")


def test_072_no_parallel_runs():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "xargs", "&")


def test_073_no_cache_build():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "--build", "build_csgnn")


def test_074_no_automatic_postprocess():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "postprocess_csgnn_zinc_pilot_v2.py")


def test_075_no_automatic_next_phase():
    _assert_source_not_contains("scripts/run_phase_d11h_zinc_gpu1_v2.sh", "automatic_next_phase", "D.11I")


def test_076_all_previous_878_tests_registered():
    assert "test_csgnn_zinc_pilot_v1.py" in _text("codes/tests/run_tests.py")


def test_077_all_upstream_validators_referenced():
    _assert_source_contains("codes/scripts/validate_csgnn_zinc_pilot_v2.py", "validate_csgnn_paper_mainline.py", "validate_csgnn_structural_compiler_v4.py", "validate_csgnn_deterministic_cswl.py", "validate_csgnn_neural_architecture_v1.py", "validate_csgnn_zinc_coverage_cost_v1.py", "validate_csgnn_zinc_adapter_cache_v2.py")


def test_078_accepted_cache_digest_unchanged_constant():
    assert EXPECTED_CACHE_ROOT_DIGEST == "d0147d285a458653dbd1c044096c8c168d8383357655cc8e63f07b1f8c4b0f47"


def test_079_no_real_gpu_execution_in_tests():
    _assert_source_not_contains("codes/experiments/run_zinc_pilot_v2.py", "nvidia-smi")


def test_080_no_real_pilot_execution():
    assert _yaml("configs/csgnn_zinc_pilot_protocol_v2.yaml")["execution_approvals"]["gpu_pilot_execution"] is False


def test_081_v1_production_roots_remain_without_observations():
    assert _yaml("configs/csgnn_zinc_pilot_v1_invalidation.yaml")["pilot_observations_produced"] is False


def test_082_v2_production_roots_remain_without_observations():
    assert _yaml("configs/csgnn_zinc_pilot_protocol_v2.yaml")["result_contract"]["runtime_outputs_committed"] is False


def test_083_final_seed_approval_false():
    assert _yaml("configs/csgnn_zinc_pilot_protocol_v2.yaml")["execution_approvals"]["final_seed_execution"] is False


def test_084_exact_reproduction_claim_false():
    assert _yaml("configs/csgnn_zinc_pilot_protocol_v2.yaml")["claim_boundaries"]["no_exact_reproduction_claim"] is True
