from __future__ import annotations

import copy
import subprocess
from pathlib import Path

from scripts import validate_molhiv_seed0_recovery2_approval as recovery2


ROOT = Path(__file__).resolve().parents[2]


def _payload() -> dict:
    return recovery2.load_yaml(ROOT / "configs" / "molhiv_seed0_integration_recovery2_approval.yaml")


def _expect_invalid(mutator, text: str) -> None:
    payload = _payload()
    mutator(payload)
    try:
        recovery2.validate_payload(payload, preflight_only=True)
    except (ValueError, subprocess.CalledProcessError) as exc:
        assert text in str(exc)
    else:
        raise AssertionError(f"expected Recovery2 validation failure containing {text!r}")


def test_recovery2_approval_passes_and_references_recovery1_postprocessing_audit():
    result = recovery2.validate_payload(_payload(), preflight_only=True)
    assert result["recovery2_approval_validation_status"] == "passed"
    assert result["approval_status"] == "approved_postprocessing_recovery_only"
    assert result["superseded_attempt_reusable"] is False
    assert result["recovery1_failed_postprocessing_audit_sha256"] == "5d2c6f9ea76b1c42eeca64933a03e1ce5dbb9ad7b98515a10b945428e70c1b77"
    assert result["recovery1_failed_postprocessing_inventory_sha256"] == "ab2b6bfba568bb8a07a492f79569aad3edf7b2120098835acb18352fb2b6ab4f"


def test_recovery2_preflight_constructs_identities_summaries_and_pairing_without_side_effects():
    result = recovery2.validate_payload(_payload(), preflight_only=True)
    assert len(result["identity_preflight"]) == 3
    assert result["summary_preflight_rows"] == 3
    assert result["paired_effect_preflight_rows"] == [
        {
            "comparison_invariant_hash": result["comparison_invariant_hash"],
            "control_variant": "base",
            "decision_status": "not_applicable",
            "pairing_status": "ok",
            "test_descriptive_paired_n": 1,
            "treatment_variant": "corrected_full_cem_K3_R6",
            "valid_paired_n": 1,
        },
        {
            "comparison_invariant_hash": result["comparison_invariant_hash"],
            "control_variant": "base",
            "decision_status": "not_applicable",
            "pairing_status": "ok",
            "test_descriptive_paired_n": 1,
            "treatment_variant": "reconstruction_gine_cc_lenbin_R11",
            "valid_paired_n": 1,
        },
    ]
    side_effects = result["preflight_only_side_effects"]
    assert side_effects == {
        "loads_full_dataset": False,
        "reads_all_cache_artifacts": False,
        "constructs_model": False,
        "constructs_optimizer": False,
        "invokes_cuda": False,
        "writes_results": False,
        "executes_training": False,
    }


def test_recovery2_approval_rejects_reusable_or_complete_recovery1_audit():
    original = recovery2.load_json
    try:
        audit = recovery2.load_json(ROOT / "results/molhiv/integration_v3_seed0_recovery1/failed_postprocessing_attempt_7434df5_audit.json")
        reusable = copy.deepcopy(audit)
        reusable["study"]["reusable_as_complete_study"] = True
        recovery2.load_json = lambda path: reusable
        _expect_invalid(lambda payload: payload, "reusable_as_complete_study")
        complete = copy.deepcopy(audit)
        complete["study"]["matrix_complete"] = True
        recovery2.load_json = lambda path: complete
        _expect_invalid(lambda payload: payload, "matrix_complete")
    finally:
        recovery2.load_json = original


def test_recovery2_rejects_matrix_root_gpu_cache_and_approval_expansion():
    _expect_invalid(lambda payload: payload.update(approved_variants=["base"]), "approved_variants")
    _expect_invalid(lambda payload: payload.update(approved_seed_values=[0, 1]), "approved_seed_values")
    _expect_invalid(lambda payload: payload.update(max_epochs=2), "max_epochs")
    _expect_invalid(lambda payload: payload.update(result_root="results/molhiv/integration_v3_seed0_recovery1/"), "result_root")
    _expect_invalid(lambda payload: payload.update(required_physical_gpu_index=0), "required_physical_gpu_index")
    _expect_invalid(lambda payload: payload.update(pilot_approved=True), "pilot_approved")
    _expect_invalid(
        lambda payload: payload["validated_full_caches"]["corrected_full_cem_K3_R6"].update(config_hash="0" * 64),
        "validated_full_caches.corrected_full_cem_K3_R6.config_hash",
    )


def test_recovery2_shell_preflight_prints_identity_and_pairing_without_cuda():
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), "integration-seed0-v3-recovery2", "--preflight-only"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "cuda_available" not in result.stdout
    assert '"variant": "base"' in result.stdout
    assert '"pairing_status": "ok"' in result.stdout
    assert '"valid_paired_n": 1' in result.stdout
    assert '"test_descriptive_paired_n": 1' in result.stdout
    assert "result_root=results/molhiv/integration_v3_seed0_recovery2/" in result.stdout
