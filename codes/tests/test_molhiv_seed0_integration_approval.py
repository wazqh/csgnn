from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

from scripts import validate_molhiv_seed0_integration_approval as approval


ROOT = Path(__file__).resolve().parents[2]


def _payload():
    return approval.load_yaml(ROOT / "configs" / "molhiv_seed0_integration_approval.yaml")


def _expect_invalid(payload, text: str) -> None:
    try:
        approval.validate_payload(payload, preflight_only=True)
    except ValueError as exc:
        assert text in str(exc)
    else:
        raise AssertionError(f"expected seed0 approval validation failure containing {text!r}")


def _matrix(payload):
    return payload["approved_matrix"]


def test_valid_exact_seed0_approval_passes():
    result = approval.validate_payload(_payload(), preflight_only=True)
    assert result["approval_validation_status"] == "passed"
    assert result["study_id"] == "molhiv_seed0_integration_v3"
    assert result["variants"] == ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"]
    assert result["seed_values"] == [0]
    assert result["max_epochs"] == 1
    assert result["preflight_only_side_effects"]["invokes_cuda"] is False


def test_parent_commit_mismatch_rejected():
    payload = _payload()
    payload["approval_parent_commit"] = "0" * 40
    _expect_invalid(payload, "approval_parent_commit")


def test_referenced_file_digest_mismatches_rejected():
    digest_keys = [
        "settings_lock_file_sha256",
        "full_cache_approval_file_sha256",
        "corrected_cache_audit_sha256",
        "reconstruction_cache_audit_sha256",
        "cc_payload_audit_sha256",
    ]
    for key in digest_keys:
        payload = _payload()
        payload[key] = "0" * 64
        _expect_invalid(payload, key)


def test_semantic_safety_and_cache_rebuild_flags_gate_approval():
    payload = _payload()
    original = approval.load_json

    def unsafe(path):
        audit = original(path)
        if path.name == "molhiv_cc_payload_semantics_audit.json":
            audit["seed0_integration_semantically_safe"] = False
        return audit

    try:
        approval.load_json = unsafe
        _expect_invalid(payload, "seed0_integration_semantically_safe")
    finally:
        approval.load_json = original

    def rebuild(path):
        audit = original(path)
        if path.name == "molhiv_cc_payload_semantics_audit.json":
            audit["cache_rebuild_required"] = True
        return audit

    try:
        approval.load_json = rebuild
        _expect_invalid(payload, "cache_rebuild_required")
    finally:
        approval.load_json = original


def test_rejects_broad_or_paper_reproduction_approvals():
    for key in ("paper_exact_reproduction_approved", "pilot_approved", "final_seed_approved", "general_gpu_training_approved"):
        payload = _payload()
        payload[key] = True
        _expect_invalid(payload, key)


def test_exact_variants_only_and_forbidden_variants_rejected():
    payload = _payload()
    assert [row["variant"] for row in _matrix(payload)["variants"]] == [
        "base",
        "corrected_full_cem_K3_R6",
        "reconstruction_gine_cc_lenbin_R11",
    ]
    for bad_variant in ("parameter_matched_base", "full_cem_bfs_cc", "paperlike_gin_cc_R11"):
        bad = _payload()
        bad["approved_matrix"]["variants"] = copy.deepcopy(bad["approved_matrix"]["variants"])
        bad["approved_matrix"]["variants"].append({"variant": bad_variant})
        _expect_invalid(bad, "variants mismatch")
    missing = _payload()
    missing["approved_matrix"]["variants"] = missing["approved_matrix"]["variants"][:2]
    _expect_invalid(missing, "variants mismatch")


def test_seed_epoch_split_selection_and_exclusion_flags_required():
    cases = [
        ("seed_values", [0, 1], "seed_values"),
        ("max_epochs", 2, "max_epochs"),
        ("split_protocol", "random", "split_protocol"),
        ("evaluator_name", "custom", "evaluator_name"),
        ("test_policy", "test_every_epoch", "test_policy"),
        ("checkpoint_selection_split", "test", "checkpoint_selection_split"),
        ("integration_only", False, "integration_only"),
        ("exclude_from_final_summary", False, "exclude_from_final_summary"),
        ("exclude_from_performance_claims", False, "exclude_from_performance_claims"),
    ]
    for key, value, expected_error in cases:
        payload = _payload()
        payload["approved_matrix"][key] = value
        _expect_invalid(payload, expected_error)


def test_locked_training_setting_changes_rejected():
    payload = _payload()
    payload["approved_matrix"]["locked_training_settings"]["hidden_dim"] = 128
    _expect_invalid(payload, "locked_training_settings")
    payload = _payload()
    payload["approved_matrix"]["locked_training_settings"]["dropout"] = 0.5
    _expect_invalid(payload, "locked_training_settings")


def test_cache_manifest_identity_and_digest_requirements():
    result = approval.validate_payload(_payload(), preflight_only=True)
    assert result["cache_root_digests"]["corrected_full_cem_K3_R6"] == "fea4abeb95de79d657280cf81a0277f262a5aae8f869a7404cd33098f732a5a8"
    assert result["cache_root_digests"]["reconstruction_gine_cc_lenbin_R11"] == "70a7fbccd263eb8c825e53f491ebc432740c7868fd7fee0d43f11b812ea97929"
    payload = _payload()
    payload["approved_matrix"]["variants"][1]["config_hash"] = "0" * 64
    _expect_invalid(payload, "variants mismatch")


def test_script_registry_enables_only_combined_integration_mode():
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), "describe-modes"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    rows = {row["mode"]: row for row in json.loads(result.stdout)}
    original = rows["integration-seed0-v3"]
    assert original["enabled"] is False
    assert original["replacement"] == "integration-seed0-v3-recovery2"
    recovery1 = rows["integration-seed0-v3-recovery1"]
    assert recovery1["enabled"] is False
    assert recovery1["replacement"] == "integration-seed0-v3-recovery2"
    enabled = rows["integration-seed0-v3-recovery2"]
    assert enabled["enabled"] is True
    assert enabled["mode_class"] == "ENABLED_INTEGRATION_RECOVERY"
    assert enabled["device"] == "cuda"
    assert enabled["training"] is True
    assert enabled["max_epochs"] == 1
    assert enabled["paper_reproduction"] is False
    assert rows["integration-corrected-k3r6-seed0-v3"]["enabled"] is False
    assert rows["integration-reconstruction-r11-seed0-v3"]["enabled"] is False
    assert rows["pilot-corrected-seeds012-v3"]["enabled"] is False
    assert rows["final-corrected-seeds"]["enabled"] is False


def test_script_preflight_only_avoids_cuda_and_prints_matrix():
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), "integration-seed0-v3-recovery2", "--preflight-only"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "cuda_available" not in result.stdout
    assert '"variant": "base"' in result.stdout
    assert '"variant": "corrected_full_cem_K3_R6"' in result.stdout
    assert '"variant": "reconstruction_gine_cc_lenbin_R11"' in result.stdout
    assert '"pairing_status": "ok"' in result.stdout
    assert "result_root=results/molhiv/integration_v3_seed0_recovery2/" in result.stdout


def test_script_command_construction_has_required_guards_and_no_cache_build_flags():
    script = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    block = script.split("run_seed0_variant()")[1].split("run_seed0_integration()")[0]
    assert "--device cuda" in block
    assert "--require_complete_cache" in block
    assert "--skip_completed" in block
    assert "--epochs 1" in block
    assert "--checkpoint_every 1" in block
    assert "--study_id molhiv_seed0_integration_v3" in block
    assert "--comparison_group_id molhiv_seed0_integration_v3" in block
    assert "results/molhiv/integration_v3_seed0" in block
    assert "logs/molhiv/integration_v3_seed0" in block
    assert "--precompute_cache_only" not in block
    assert "--allow_bounded_cache_build" not in block
    recovery_block = script.split("run_seed0_recovery_variant()")[1].split("run_seed0_integration()")[0]
    assert "--study_id molhiv_seed0_integration_v3_recovery2" in recovery_block
    assert "results/molhiv/integration_v3_seed0_recovery2" in recovery_block


def test_run_metadata_policy_values_are_frozen_in_approval():
    matrix = _matrix(_payload())
    assert matrix["integration_only"] is True
    assert matrix["decision_status"] == "not_applicable"
    assert matrix["test_descriptive_only"] is True
    assert matrix["small_sample_warning"] is True
    assert matrix["expected_run_count"] == 3
    base, corrected, reconstruction = matrix["variants"]
    assert base["cache_state"] == "none"
    assert base["cache_provenance_status"] == "not_applicable"
    assert corrected["scientific_label"] == "corrected_current_evaluation"
    assert reconstruction["scientific_label"] == "explicit_nonexact_reconstruction"
    assert reconstruction["not_exact_reproduction"] is True


def test_disabled_pilot_final_modes_return_exit_code_3():
    for mode in ("pilot-corrected-seeds012-v3", "pilot-reconstruction-seeds012-v3", "final-corrected-seeds", "final-reconstruction-seeds"):
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), mode],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
        )
        assert result.returncode == 3
        assert f"mode={mode}" in result.stderr
