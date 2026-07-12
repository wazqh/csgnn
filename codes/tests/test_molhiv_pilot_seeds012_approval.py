from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

from scripts import validate_molhiv_pilot_seeds012_approval as pilot


ROOT = Path(__file__).resolve().parents[2]


def _payload() -> dict:
    return pilot.load_yaml(ROOT / "configs" / "molhiv_pilot_seeds012_approval.yaml")


def _expect_invalid(mutator, text: str) -> None:
    payload = _payload()
    mutator(payload)
    try:
        pilot.validate_payload(payload, preflight_only=True)
    except (ValueError, subprocess.CalledProcessError) as exc:
        assert text in str(exc)
    else:
        raise AssertionError(f"expected pilot approval validation failure containing {text!r}")


def test_pilot_exact_approval_passes_and_freezes_seed0_evidence_and_caches():
    result = pilot.validate_payload(_payload(), preflight_only=True)
    assert result["approval_validation_status"] == "passed"
    assert result["study_id"] == "molhiv_pilot_v3_seeds012"
    assert result["protocol"] == "pilot_v3"
    assert result["variants"] == ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"]
    assert result["seeds"] == [0, 1, 2]
    assert result["expected_run_count"] == 9
    assert result["seed0_acceptance"]["seed0_execution_bundle_digest"] == pilot.EXPECTED_EXECUTION_BUNDLE_DIGEST
    assert result["seed0_acceptance"]["seed0_semantic_v2_bundle_digest"] == pilot.EXPECTED_SEMANTIC_BUNDLE_DIGEST
    assert result["cache_identities"]["corrected_full_cem_K3_R6"]["root_content_digest"] == pilot.EXPECTED_CACHE_SPECS["corrected_full_cem_K3_R6"]["digest"]
    assert result["cache_identities"]["reconstruction_gine_cc_lenbin_R11"]["root_content_digest"] == pilot.EXPECTED_CACHE_SPECS["reconstruction_gine_cc_lenbin_R11"]["digest"]


def test_pilot_approval_rejects_wrong_source_evidence_cache_matrix_and_broad_flags():
    _expect_invalid(lambda payload: payload.update(approval_parent_commit="0" * 40), "approval_parent_commit")
    _expect_invalid(lambda payload: payload.update(seed0_final_acceptance_sha256="0" * 64), "seed0_final_acceptance_sha256")
    _expect_invalid(lambda payload: payload.update(seed0_idempotence_evidence_sha256="0" * 64), "seed0_idempotence_evidence_sha256")
    _expect_invalid(lambda payload: payload.update(corrected_cache_digest="0" * 64), "corrected_cache_digest")
    _expect_invalid(lambda payload: payload.update(approved_variants=["base"]), "approved_variants")
    _expect_invalid(lambda payload: payload.update(approved_variants=pilot.EXPECTED_VARIANTS + ["parameter_matched_base"]), "approved_variants")
    _expect_invalid(lambda payload: payload.update(approved_seeds=[0, 1]), "approved_seeds")
    _expect_invalid(lambda payload: payload.update(approved_seeds=[0, 1, 2, 3]), "approved_seeds")
    _expect_invalid(lambda payload: payload.update(expected_run_count=8), "expected_run_count")
    _expect_invalid(lambda payload: payload.update(integration_results_reusable=True), "integration_results_reusable")
    _expect_invalid(lambda payload: payload.update(historical_checkpoints_reusable=True), "historical_checkpoints_reusable")
    _expect_invalid(lambda payload: payload.update(final_seed_approved=True), "final_seed_approved")
    _expect_invalid(lambda payload: payload.update(general_gpu_training_approved=True), "general_gpu_training_approved")
    _expect_invalid(lambda payload: payload.update(paper_exact_reproduction_approved=True), "paper_exact_reproduction_approved")


def test_pilot_settings_selection_and_test_policy_are_validation_only():
    _expect_invalid(lambda payload: payload["locked_training_settings"].update(hidden_dim=128), "locked_training_settings")
    _expect_invalid(lambda payload: payload["locked_training_settings"].update(batch_size=64), "locked_training_settings")
    _expect_invalid(lambda payload: payload["selection_policy"].update(configuration_selection_source="seed0_result_metric"), "seed-0 results")
    _expect_invalid(lambda payload: payload["selection_policy"].update(selection_metric="test_rocauc"), "validation-only selection")
    _expect_invalid(lambda payload: payload["selection_policy"].update(checkpoint_selection_split="test"), "validation-only selection")
    _expect_invalid(lambda payload: payload["test_policy"].update(test_used_for_configuration_selection=True), "test descriptive-only")
    _expect_invalid(lambda payload: payload["pilot_decision_policy"]["primary_comparison"].update(decision_source="test"), "validation_only")


def test_pilot_identity_preflight_has_nine_new_unique_runs_and_shared_comparison_hash():
    result = pilot.validate_payload(_payload(), preflight_only=True)
    identities = result["run_identities"]
    assert len({row["run_identity_hash"] for row in identities}) == 9
    assert sorted({row["seed"] for row in identities}) == [0, 1, 2]
    assert all(row["model_identity_hash"] for row in identities)
    by_variant = {variant: [row for row in identities if row["variant"] == variant] for variant in pilot.EXPECTED_VARIANTS}
    assert by_variant["base"][0]["training_config_hash"] != by_variant["corrected_full_cem_K3_R6"][0]["training_config_hash"]
    assert by_variant["corrected_full_cem_K3_R6"][0]["training_config_hash"] != by_variant["reconstruction_gine_cc_lenbin_R11"][0]["training_config_hash"]
    assert by_variant["base"][0]["run_identity_hash"] != by_variant["base"][1]["run_identity_hash"]
    fixture_rows = pilot.build_completed_fixture_rows(identities)
    assert len({row["comparison_invariant_hash"] for row in fixture_rows}) == 1


def test_pilot_preflight_fixture_counts_and_side_effect_contract():
    result = pilot.validate_payload(_payload(), preflight_only=True)
    assert result["run_identity_count"] == 9
    assert result["distinct_seed_count"] == 3
    assert result["summary_preflight_rows"] == 3
    assert result["aggregate_paired_effect_rows"] == 2
    assert result["seed_diagnostic_pair_rows"] == 6
    assert result["preflight_only_side_effects"] == {
        "loads_ogb": False,
        "constructs_model": False,
        "constructs_optimizer": False,
        "invokes_cuda": False,
        "writes_results": False,
        "writes_cache": False,
        "executes_training": False,
        "evaluates_model": False,
    }


def test_pilot_mode_enabled_old_pilots_and_final_modes_disabled_and_prefight_is_cuda_free():
    described = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), "describe-modes"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    assert described.returncode == 0, described.stderr
    rows = {row["mode"]: row for row in json.loads(described.stdout)}
    assert rows["pilot-seeds012-v3"]["enabled"] is True
    assert rows["pilot-seeds012-v3"]["mode_class"] == "ENABLED_PILOT"
    assert rows["pilot-corrected-seeds012-v3"]["enabled"] is False
    assert rows["pilot-reconstruction-seeds012-v3"]["enabled"] is False
    assert rows["pilot-seeds012"]["enabled"] is False
    assert rows["final-corrected-seeds"]["enabled"] is False
    assert rows["final-reconstruction-seeds"]["enabled"] is False

    preflight = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), "pilot-seeds012-v3", "--preflight-only"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    assert preflight.returncode == 0, preflight.stderr
    assert "cuda_available" not in preflight.stdout
    assert "pilot_execution_started=false" in preflight.stdout
    assert "summary_fixture_rows=3" in preflight.stdout
    assert "aggregate_paired_effect_rows=2" in preflight.stdout
    assert "seed_diagnostic_pair_rows=6" in preflight.stdout
    assert "result_root=results/molhiv/pilot_v3_seeds012/" in preflight.stdout


def test_pilot_shell_command_has_gpu1_no_fallback_no_cache_build_and_isolated_roots():
    script = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    block = script.split("run_pilot_variant()")[1].split("run_pilot_seeds012_v3()")[0]
    mode_block = script.split("run_pilot_seeds012_v3()")[1].split("validate_route_preflight()")[0]
    assert "--device cuda" in block
    assert "--seeds 0 1 2" in block
    assert "--epochs 50" in block
    assert "--protocol_override pilot_v3" in block
    assert "--decision_allowed" in block
    assert "--test_descriptive_only" in block
    assert "--skip_completed" in block
    assert "--require_complete_cache" in block
    assert "results/molhiv/pilot_v3_seeds012" in block
    assert "logs/molhiv/pilot_v3_seeds012" in block
    assert "--precompute_cache_only" not in block
    assert "--allow_bounded_cache_build" not in block
    assert "--allow_full_v3_cache_build" not in block
    assert "CUDA_VISIBLE_DEVICES=\"${APPROVED_PHYSICAL_GPU_INDEX}\"" in mode_block
    assert "CUBLAS_WORKSPACE_CONFIG=\"${REQUIRED_CUBLAS_WORKSPACE_CONFIG}\"" in mode_block
    assert "cpu_fallback_allowed=false" in mode_block
    assert "gpu_fallback_allowed=false" in mode_block


def test_pilot_disabled_modes_exit_code_3():
    for mode in (
        "pilot-seeds012",
        "pilot-corrected-seeds012-v3",
        "pilot-reconstruction-seeds012-v3",
        "final-corrected-seeds",
        "final-reconstruction-seeds",
    ):
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), mode],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
        )
        assert result.returncode == 3
        assert f"mode={mode}" in result.stderr


def test_pilot_completion_cost_and_test_once_policy_are_predeclared():
    result = pilot.validate_payload(_payload(), preflight_only=True)
    policy = result["completion_cost_policy"]
    assert policy["study_plan_count"] == 1
    assert policy["expected_run_actual_count_after_completion"] == 9
    assert policy["study_actual_after_all_complete"] is True
    assert policy["skip_invocation_count_distinct_from_skipped_run_count"] is True
    assert policy["skipped_completed_runs_add_gpu_cost"] == 0
    assert policy["test_finalization_policy"] == "fail_closed_exactly_once"


def test_seed0_and_cache_artifacts_remain_unchanged_and_no_pilot_execution_occurs():
    payload = _payload()
    assert pilot.sha256_file(ROOT / payload["seed0_final_acceptance_path"]) == payload["seed0_final_acceptance_sha256"]
    assert pilot.sha256_file(ROOT / payload["seed0_idempotence_evidence_path"]) == payload["seed0_idempotence_evidence_sha256"]
    assert pilot.sha256_file(ROOT / payload["settings_lock_file"]) == payload["settings_lock_sha256"]
    assert pilot.sha256_file(ROOT / payload["full_cache_approval_file"]) == payload["full_cache_approval_sha256"]
    result = pilot.validate_payload(copy.deepcopy(payload), preflight_only=True)
    assert result["preflight_only_side_effects"]["executes_training"] is False
    assert result["preflight_only_side_effects"]["evaluates_model"] is False
