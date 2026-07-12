from __future__ import annotations

import copy
import os
import subprocess
from pathlib import Path

from csgnn.cem_preprocessing import (
    CEM_CACHE_SCHEMA_VERSION_V3,
    PREPROCESSING_VERSION_V3,
    V3_ARTIFACT_FORMAT_VERSION,
    MolHIVStructuralPreprocessingSpec,
)
from experiments import run_molhiv as molhiv
from scripts import validate_molhiv_seed0_recovery_approval as recovery


ROOT = Path(__file__).resolve().parents[2]


def _payload() -> dict:
    return recovery.load_yaml(ROOT / "configs" / "molhiv_seed0_integration_recovery_approval.yaml")


def _fake_audit(reusable: bool = False, matrix_complete: bool = False) -> dict:
    return {
        "attempt_status": "failed_partial",
        "failure_commit": recovery.EXPECTED_SUPERSEDED_COMMIT,
        "failure_exception_type": "AttributeError",
        "failure_exception_message": "'MolHIVStructuralPreprocessingSpec' object has no attribute 'path_semantics'",
        "corrected": {"identity_constructed": False},
        "reconstruction": {"execution_started": False},
        "study": {
            "expected_runs": 3,
            "matrix_complete": matrix_complete,
            "integration_complete": False,
            "reusable_for_recovery": reusable,
        },
    }


def _with_fake_recovery_dependencies(fn, *, audit: dict | None = None):
    original_sha = recovery.sha256_file
    original_json = recovery.load_json
    original_base = recovery.base_validator.validate_payload
    original_gpu = recovery.gpu_validator.validate_payload
    try:
        payload = _payload()
        sha_by_name = {
            "molhiv_seed0_integration_approval.yaml": payload["original_approval_sha256"],
            "molhiv_seed0_gpu_execution_amendment.yaml": payload["gpu_amendment_sha256"],
            "failed_attempt_a440f0c_audit.json": payload["failed_attempt_audit_sha256"],
        }
        recovery.sha256_file = lambda path: sha_by_name.get(Path(path).name, "patched-sha")
        recovery.load_json = lambda path: copy.deepcopy(audit or _fake_audit())
        recovery.base_validator.validate_payload = lambda payload, preflight_only=False: {
            "variants": recovery.EXPECTED_VARIANTS,
            "seed_values": [0],
            "max_epochs": 1,
            "locked_training_settings": _payload()["locked_training_settings"],
        }
        recovery.gpu_validator.validate_payload = lambda payload, preflight_only=False: {
            "approved_physical_gpu_index": 1,
        }
        return fn()
    finally:
        recovery.sha256_file = original_sha
        recovery.load_json = original_json
        recovery.base_validator.validate_payload = original_base
        recovery.gpu_validator.validate_payload = original_gpu


def _expect_recovery_failure(mutator, text: str) -> None:
    def run():
        payload = _payload()
        mutator(payload)
        try:
            recovery.validate_payload(payload, preflight_only=True)
        except ValueError as exc:
            assert text in str(exc)
            return
        raise AssertionError("expected recovery validation failure")

    _with_fake_recovery_dependencies(run)


def _spec(path_enabled: bool, path_support_semantics: str) -> MolHIVStructuralPreprocessingSpec:
    return MolHIVStructuralPreprocessingSpec(
        cache_schema_version=CEM_CACHE_SCHEMA_VERSION_V3,
        preprocessing_version=PREPROCESSING_VERSION_V3,
        preprocessing_id="test",
        dataset="ogbg-molhiv",
        dataset_release="ogb-1.3.6-ogbg-molhiv",
        dataset_num_graphs=41127,
        source_graph_digest_version="source_graph_digest_v1",
        path_enabled=path_enabled,
        path_support_semantics=path_support_semantics,
        path_backend="bfs" if path_enabled else "none",
        path_hop_start=2 if path_enabled else None,
        path_hop_end=3 if path_enabled else None,
        path_directedness="directed_target_to_source" if path_enabled else "none",
        path_duplicate_policy="deduplicate_sorted_pairs_per_hop" if path_enabled else "none",
        cc_enabled=False,
        cycle_backend="none",
        cc_encoding="none",
        cc_length_bins=(),
        cc_channels=(),
        cc_value_transform="none",
        artifact_format_version=V3_ARTIFACT_FORMAT_VERSION,
    )


def test_failed_attempt_audit_identifies_incomplete_matrix_and_not_reusable():
    audit = recovery.load_json(ROOT / "results/molhiv/integration_v3_seed0/failed_attempt_a440f0c_audit.json")
    assert audit["attempt_status"] == "failed_partial"
    assert audit["study"]["expected_runs"] == 3
    assert audit["study"]["matrix_complete"] is False
    assert audit["study"]["reusable_for_recovery"] is False


def test_failed_attempt_audit_records_corrected_failure_and_reconstruction_not_started():
    audit = recovery.load_json(ROOT / "results/molhiv/integration_v3_seed0/failed_attempt_a440f0c_audit.json")
    assert audit["failure_exception_type"] == "AttributeError"
    assert "path_semantics" in audit["failure_exception_message"]
    assert audit["corrected"]["identity_constructed"] is False
    assert audit["reconstruction"]["execution_started"] is False


def test_failed_attempt_inventory_records_old_artifact_hashes_without_source_tracking():
    inventory = ROOT / "results/molhiv/integration_v3_seed0/failed_attempt_a440f0c_inventory.csv"
    assert inventory.exists()
    assert subprocess.run(["git", "check-ignore", "-q", str(inventory)], cwd=str(ROOT)).returncode == 0
    assert "molhiv_seed0_integration_v3_runs.csv" in inventory.read_text(encoding="utf-8")


def test_base_corrected_and_reconstruction_identity_construction_succeeds():
    rows = {row["variant"]: row for row in recovery.build_identity_preflight_rows()}
    assert rows["base"]["path_semantics"] == "none"
    assert rows["corrected_full_cem_K3_R6"]["path_semantics"] == "bfs_exact_hops_2_to_K"
    assert rows["reconstruction_gine_cc_lenbin_R11"]["hop_levels"] == []


def test_path_disabled_specs_resolve_to_none_and_enabled_missing_semantics_fails_closed():
    assert _spec(False, "none").path_semantics == "none"
    try:
        _spec(True, "none").path_semantics
    except ValueError as exc:
        assert "lacks path_support_semantics" in str(exc)
    else:
        raise AssertionError("enabled path spec without semantics must fail")


def test_structural_identity_uses_canonical_path_support_semantics_without_silent_getattr():
    source = (ROOT / "codes" / "experiments" / "run_molhiv.py").read_text(encoding="utf-8")
    assert 'getattr(spec, "path_semantics"' not in source
    row = [item for item in recovery.build_identity_preflight_rows() if item["variant"] == "corrected_full_cem_K3_R6"][0]
    assert row["path_hop_start"] == 2
    assert row["path_hop_end"] == 3
    assert row["hop_levels"] == [2, 3]


def test_corrected_and_reconstruction_cache_hashes_unchanged():
    rows = {row["variant"]: row for row in recovery.build_identity_preflight_rows()}
    assert rows["corrected_full_cem_K3_R6"]["cache_config_hash"] == "bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c"
    assert rows["reconstruction_gine_cc_lenbin_R11"]["cache_config_hash"] == "e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17"


def test_recovery_shell_exports_cublas_before_python_and_records_required_value():
    script = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    block = script.split("run_seed0_recovery_integration()")[1].split("validate_route_preflight()")[0]
    assert 'export CUBLAS_WORKSPACE_CONFIG="${REQUIRED_CUBLAS_WORKSPACE_CONFIG}"' in block
    assert block.index("export CUBLAS_WORKSPACE_CONFIG") < block.index("verify_logical_cuda_device")
    assert "--cublas_workspace_config" in script
    assert "cublas_workspace_config=${CUBLAS_WORKSPACE_CONFIG}" in script


def test_cuda_determinism_environment_rejects_missing_and_wrong_values_before_dataset():
    original = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    args = recovery._identity_args("base", 3, 6)
    try:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        try:
            molhiv.validate_cuda_determinism_environment(args)
        except RuntimeError as exc:
            assert "before Python startup" in str(exc)
        else:
            raise AssertionError("missing CUBLAS_WORKSPACE_CONFIG should reject")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        try:
            molhiv.validate_cuda_determinism_environment(args)
        except RuntimeError as exc:
            assert "observed ':16:8'" in str(exc)
        else:
            raise AssertionError("wrong CUBLAS_WORKSPACE_CONFIG should reject")
    finally:
        if original is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = original


def test_cuda_determinism_value_enters_training_identity_for_all_variants():
    rows = recovery.build_identity_preflight_rows()
    hashes = {row["training_config_hash"] for row in rows}
    assert len(hashes) == 3
    for variant in recovery.EXPECTED_VARIANTS:
        args = recovery._identity_args(variant, 3, 11 if variant == "reconstruction_gine_cc_lenbin_R11" else 6)
        config = molhiv.canonical_training_config(args, args.molhiv_contract, protocol=recovery.EXPECTED_RECOVERY_PROTOCOL)
        assert config["reproducibility"]["cublas_workspace_config"] == ":4096:8"
        assert config["reproducibility"]["cuda_determinism_environment_validated"] is True


def test_cost_manifest_fields_include_cuda_determinism_metadata():
    from csgnn import molhiv_study_results as study_results

    assert "cublas_workspace_config" in molhiv.RUN_FIELDS
    assert "cuda_determinism_policy" in study_results.COST_MANIFEST_FIELDS
    assert "cuda_determinism_environment_validated" in study_results.SUMMARY_GROUP_FIELDS


def test_valid_recovery_approval_passes_with_no_side_effect_contract():
    def run():
        result = recovery.validate_payload(_payload(), preflight_only=True)
        assert result["recovery_approval_validation_status"] == "passed"
        assert result["preflight_only_side_effects"]["invokes_cuda"] is False
        assert result["preflight_only_side_effects"]["constructs_model"] is False

    _with_fake_recovery_dependencies(run)


def test_recovery_approval_rejects_failed_attempt_audit_digest_mismatch():
    _expect_recovery_failure(lambda payload: payload.update(failed_attempt_audit_sha256="bad"), "failed_attempt_audit_sha256 mismatch")


def test_recovery_approval_rejects_reusable_or_complete_failed_attempt():
    def run():
        try:
            recovery.validate_payload(_payload(), preflight_only=True)
        except ValueError as exc:
            assert "reusable_for_recovery mismatch" in str(exc)
            return
        raise AssertionError("expected reusable audit rejection")

    _with_fake_recovery_dependencies(run, audit=_fake_audit(reusable=True))


def test_recovery_approval_rejects_wrong_variants_extra_seed_or_epoch_change():
    _expect_recovery_failure(lambda payload: payload.update(approved_variants=["base"]), "approved_variants mismatch")
    _expect_recovery_failure(lambda payload: payload.update(approved_seed_values=[0, 1]), "approved_seed_values mismatch")
    _expect_recovery_failure(lambda payload: payload.update(max_epochs=2), "max_epochs mismatch")


def test_recovery_approval_rejects_root_overlap_gpu_change_and_broad_approval():
    _expect_recovery_failure(lambda payload: payload.update(result_root="results/molhiv/integration_v3_seed0/"), "result_root mismatch")
    _expect_recovery_failure(lambda payload: payload.update(required_physical_gpu_index=0), "required_physical_gpu_index mismatch")
    _expect_recovery_failure(lambda payload: payload.update(pilot_approved=True), "pilot_approved mismatch")


def test_recovery_mode_enabled_and_original_mode_superseded():
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), "describe-modes"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    rows = {row["mode"]: row for row in __import__("json").loads(result.stdout)}
    assert rows["integration-seed0-v3"]["enabled"] is False
    assert rows["integration-seed0-v3"]["replacement"] == "integration-seed0-v3-recovery2"
    assert rows["integration-seed0-v3-recovery1"]["enabled"] is False
    assert rows["integration-seed0-v3-recovery1"]["replacement"] == "integration-seed0-v3-recovery2"
    assert rows["integration-seed0-v3-recovery2"]["mode_class"] == "ENABLED_INTEGRATION_RECOVERY"


def test_route_specific_pilot_final_modes_remain_disabled_and_no_cpu_fallback():
    script = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    recovery_block = script.split("run_seed0_recovery_variant()")[1].split("run_seed0_integration()")[0]
    assert "--device cuda" in recovery_block
    assert "--device cpu" not in recovery_block
    for mode in ("integration-corrected-k3r6-seed0-v3", "integration-reconstruction-r11-seed0-v3", "pilot-corrected-seeds012-v3", "final-corrected-seeds"):
        result = subprocess.run(["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), mode], cwd=str(ROOT), text=True, capture_output=True)
        assert result.returncode == 3


def test_recovery_roots_are_isolated_from_failed_attempt():
    payload = _payload()
    assert payload["result_root"] != "results/molhiv/integration_v3_seed0/"
    assert payload["log_root"] != "logs/molhiv/integration_v3_seed0/"
    assert payload["learning_curve_path"] != "results/molhiv/learning_curves/integration_v3_seed0_learning_curves.csv"


def test_recovery1_shell_mode_is_superseded_exit_code_3():
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), "integration-seed0-v3-recovery1"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 3
    assert "failed partial postprocessing attempt preserved" in result.stderr
    assert "superseded by integration-seed0-v3-recovery2" in result.stderr


def test_preflight_identity_rows_have_required_fields_and_no_cuda_or_model_side_effects():
    def run():
        result = recovery.validate_payload(_payload(), preflight_only=True)
        assert len(result["identity_preflight"]) == 3
        for row in result["identity_preflight"]:
            for key in ("variant", "contract_id", "implementation_version", "training_config_hash", "model_identity_hash", "run_identity_hash"):
                assert key in row
        assert result["preflight_only_side_effects"]["loads_full_dataset"] is False
        assert result["preflight_only_side_effects"]["writes_results"] is False

    _with_fake_recovery_dependencies(run)
