from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import scripts.validate_molhiv_settings_lock as lock
from csgnn.molhiv_contracts import require_molhiv_contract
from experiments.run_molhiv import v3_structural_preprocessing_spec


ROOT = Path(__file__).resolve().parents[2]


def _config():
    return lock.load_config(ROOT / "configs" / "molhiv_settings_lock.yaml")


def _validated_gate(config=None):
    return lock.validate_payload(config or _config())


def _profile(config, name):
    return config["profiles"][name]


def _field(config, profile, name):
    return _profile(config, profile)["fields"][name]


def _expect_invalid(config, text):
    try:
        lock.validate_payload(config)
    except ValueError as exc:
        assert text in str(exc)
    else:
        raise AssertionError(f"expected invalid settings lock containing {text!r}")


def test_yaml_loads_successfully():
    assert _config()["settings_lock_schema_version"] == 1


def test_all_four_profiles_exist():
    assert lock.REQUIRED_PROFILES <= set(_config()["profiles"])


def test_paper_literal_unknowns_remain_null():
    config = _config()
    paper = _profile(config, "paper_text_literal")
    for name in lock.PAPER_UNKNOWN_FIELDS:
        assert paper["fields"][name]["value"] is None
        assert paper["fields"][name]["status"] == "unknown"


def test_paper_profile_contains_no_current_fallback_defaults():
    config = _config()
    paper = _profile(config, "paper_text_literal")["fields"]
    assert paper["batch_size"]["value"] is None
    assert paper["hidden_dim"]["value"] is None
    assert paper["dropout"]["value"] is None
    assert paper["optimizer"]["value"] is None


def test_historical_doublehop_profile_matches_historical_contract():
    config = _config()
    profile = _profile(config, "current_historical_doublehop_verified")
    contract = require_molhiv_contract("full_cem_bfs_cc")
    assert contract.double_count_1hop is True
    assert contract.historical_reference is True
    assert profile["fields"]["variant"]["value"] == contract.name
    assert profile["fields"]["path_support_semantics"]["value"] == contract.path_support_semantics
    assert profile["fields"]["path_hops"]["value"] == [1, 2, 3]


def test_corrected_profile_matches_corrected_contract():
    config = _config()
    profile = _profile(config, "current_corrected_k3r6_verified")
    contract = require_molhiv_contract("corrected_full_cem_K3_R6")
    assert contract.double_count_1hop is False
    assert contract.path_hop_start == 2
    assert contract.path_aggregation == "mean"
    assert profile["fields"]["path_hops"]["value"] == [2, 3]
    assert profile["fields"]["path_aggregation"]["value"] == "mean"


def test_corrected_profile_matches_v3_preprocessing_identity():
    config = _config()
    spec = v3_structural_preprocessing_spec(variant="corrected_full_cem_K3_R6", path_radius_K=3, cycle_radius_R=6)
    assert spec is not None
    assert _field(config, "current_corrected_k3r6_verified", "preprocessing_id")["value"] == spec.preprocessing_id
    assert _field(config, "current_corrected_k3r6_verified", "cache_schema_requirement")["value"] == spec.cache_schema_version


def test_corrected_profile_has_performance_approval_false():
    profile = _profile(_config(), "current_corrected_k3r6_verified")
    assert profile["performance_run_approved"] is False
    assert profile["full_cache_build_approved"] is False


def test_reconstruction_profile_reports_gine():
    assert _field(_config(), "reconstruction_gine_cc_lenbin_r11_v1", "backbone")["value"] == "GINE"


def test_reconstruction_profile_is_non_exact():
    profile = _profile(_config(), "reconstruction_gine_cc_lenbin_r11_v1")
    assert profile["not_exact_reproduction"] is True
    assert profile["reproduction_fidelity"] == "plausible_nonexact_reconstruction"


def test_reconstruction_bins_are_exactly_4_to_11():
    assert _field(_config(), "reconstruction_gine_cc_lenbin_r11_v1", "cc_bins")["value"] == list(range(4, 12))


def test_reconstruction_contains_no_pathmask():
    config = _config()
    contract = require_molhiv_contract("reconstruction_gine_cc_lenbin_R11")
    assert contract.use_pathmask is False
    assert _field(config, "reconstruction_gine_cc_lenbin_r11_v1", "path_hops")["value"] == []
    assert _field(config, "reconstruction_gine_cc_lenbin_r11_v1", "path_support_semantics")["value"] == "none"


def test_result_provenance_statuses_use_allowed_values():
    path = ROOT / "results" / "molhiv" / "settings_lock" / "molhiv_result_provenance_ledger.csv"
    if not path.exists():
        return
    import csv

    allowed = {"fully_traceable", "partially_traceable", "paper_number_only", "untraceable", "contradictory"}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            assert row["reproduction_status"] in allowed


def test_evidence_classes_use_allowed_values():
    config = _config()
    allowed = set(config["evidence_classes"])
    for profile in config["profiles"].values():
        for field in profile["fields"].values():
            assert field["evidence_class"] in allowed


def test_test_derived_rationale_is_rejected():
    config = _config()
    field = _field(config, "reconstruction_gine_cc_lenbin_r11_v1", "feature_formula_mapping")
    field["rationale"] = "selected from better test ROC-AUC"
    _expect_invalid(config, "forbidden test-derived rationale")


def test_paper_reproduction_approval_is_rejected():
    config = _config()
    _profile(config, "paper_text_literal")["paper_reproduction"] = True
    _expect_invalid(config, "claims paper reproduction")


def test_full_cache_approval_is_rejected():
    config = _config()
    config["global_approvals"]["full_cache_build_approved"] = True
    _expect_invalid(config, "full_cache_build_approved")


def test_gpu_performance_approval_is_rejected():
    config = _config()
    config["global_approvals"]["gpu_training_approved"] = True
    _expect_invalid(config, "gpu_training_approved")


def test_unknown_critical_fields_are_counted():
    gate = _validated_gate()
    assert gate["critical_unknown_count"] > 0
    assert gate["settings_lock_classification"] == "settings_partially_locked"


def test_validator_has_no_dataset_cache_model_cuda_side_effects():
    before = {
        "datasets": set((ROOT / "datasets").glob("*")) if (ROOT / "datasets").exists() else set(),
        "cache_lock": sorted((ROOT / "cache").glob("**/*.lock")) if (ROOT / "cache").exists() else [],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    gate = _validated_gate()
    after = {
        "datasets": set((ROOT / "datasets").glob("*")) if (ROOT / "datasets").exists() else set(),
        "cache_lock": sorted((ROOT / "cache").glob("**/*.lock")) if (ROOT / "cache").exists() else [],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    json.dumps(gate)
    assert after == before


def test_reconstruction_labeled_gin_is_rejected():
    config = _config()
    _field(config, "reconstruction_gine_cc_lenbin_r11_v1", "backbone")["value"] = "GIN"
    _expect_invalid(config, "R11 reconstruction must be labeled GINE")


def test_reconstruction_exact_label_is_rejected():
    config = _config()
    _profile(config, "reconstruction_gine_cc_lenbin_r11_v1")["reproduction_fidelity"] = "exact_match"
    _expect_invalid(config, "R11 reconstruction cannot be exact_match")


def test_paper_literal_current_default_is_rejected():
    config = _config()
    _field(config, "paper_text_literal", "batch_size")["value"] = 32
    _field(config, "paper_text_literal", "batch_size")["status"] = "confirmed"
    _expect_invalid(config, "paper_text_literal.batch_size must remain explicit null/unknown")
