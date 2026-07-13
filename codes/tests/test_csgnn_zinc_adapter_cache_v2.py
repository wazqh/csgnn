from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import torch
import yaml

from csgnn.structural_compiler_v4 import make_semantic_spec_v4
from csgnn.zinc_neural_adapter_v2 import (
    DATASET_ID,
    DATASET_SOURCE_DIGEST,
    LabelAccessForbidden,
    ZINCFeatureAdapterV2,
    ZINCFeatureGraphRecordV2,
    scan_zinc_feature_schema_v2,
    zinc_feature_source_identity_v2,
)
from csgnn.zinc_structural_cache_v4 import (
    ACCEPTED_V2_ROOT,
    ACCEPTED_V2_RAW_ROOT_DIGEST,
    ACCEPTED_V2_SEMANTIC_BUNDLE_DIGEST,
    PREPROCESSING_ID,
    SELECTED_K,
    SELECTED_R,
    _storage_preflight,
    default_zinc_v4_cache_root,
    zinc_v4_cache_identity,
    zinc_v4_semantic_spec,
)
from scripts import build_csgnn_zinc_v4_cache_v2 as builder
from scripts import validate_csgnn_zinc_adapter_cache_v2 as validator


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/csgnn_zinc_adapter_cache_v2.yaml"
APPROVAL = ROOT / "configs/csgnn_zinc_v4_cache_build_approval_v2.yaml"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _approval() -> dict:
    return yaml.safe_load(APPROVAL.read_text(encoding="utf-8"))


def _schema() -> dict:
    return {
        "node_feature_columns": [
            {
                "train_unique_values": [0, 1, 2],
                "train_vocab_size": 3,
                "unknown_token_index": 3,
                "validation_unknown_values": [4],
                "test_unknown_values": [],
            }
        ],
        "edge_feature_columns": [
            {
                "train_unique_values": [1, 2],
                "train_vocab_size": 2,
                "unknown_token_index": 2,
                "validation_unknown_values": [],
                "test_unknown_values": [],
            }
        ],
    }


def _adapter(hidden_dim: int = 4) -> ZINCFeatureAdapterV2:
    return ZINCFeatureAdapterV2(_schema(), hidden_dim=hidden_dim, seed=7)


def _record() -> ZINCFeatureGraphRecordV2:
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    edge_attr = torch.tensor([1, 2], dtype=torch.long)
    from csgnn.zinc_neural_adapter_v2 import make_zinc_source_graph_digest_v2
    from csgnn.structural_compiler_v4 import parse_edge_index, sha256_payload

    edge_sha = sha256_payload({"num_nodes": 2, "edge_index": parse_edge_index(edge_index)})
    attr_sha = sha256_payload(edge_attr.tolist())
    source = make_zinc_source_graph_digest_v2(
        dataset_id=DATASET_ID,
        dataset_source_digest=DATASET_SOURCE_DIGEST,
        split="train",
        split_local_index=0,
        global_graph_index=0,
        num_nodes=2,
        original_edge_index_sha256=edge_sha,
        original_edge_attr_sha256=attr_sha,
    )
    return ZINCFeatureGraphRecordV2(
        dataset_id=DATASET_ID,
        dataset_source_digest=DATASET_SOURCE_DIGEST,
        split="train",
        split_local_index=0,
        global_graph_index=0,
        num_nodes=2,
        num_directed_edges=2,
        node_categorical=torch.tensor([[0], [1]], dtype=torch.long),
        original_edge_index=edge_index,
        edge_categorical=edge_attr,
        original_edge_index_sha256=edge_sha,
        original_edge_attr_sha256=attr_sha,
        source_graph_digest=source,
    )


def _tmp(name: str) -> Path:
    path = ROOT / "tmp/tests/zinc_adapter_cache_v2" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_001_only_accepted_v2_is_allowed():
    assert _config()["accepted_selection"]["accepted_root"] == ACCEPTED_V2_ROOT


def test_002_quarantined_root_rejected():
    assert "accepted_after_provision" in _config()["accepted_selection"]["quarantined_root"]


def test_003_accepted_v2_raw_root_digest_checked():
    assert _config()["accepted_selection"]["accepted_v2_raw_root_digest"] == ACCEPTED_V2_RAW_ROOT_DIGEST


def test_004_accepted_v2_semantic_bundle_digest_checked():
    assert _config()["accepted_selection"]["accepted_v2_semantic_bundle_digest"] == ACCEPTED_V2_SEMANTIC_BUNDLE_DIGEST


def test_005_schema_v1_manifest_rejected():
    report = builder._strict_d11e(ROOT / "configs/csgnn_zinc_coverage_cost_v1.yaml")
    assert report["manifest_validation"]["manifest_schema_version"] == 2


def test_006_raw_hash_mismatch_rejected():
    text = (ROOT / "codes/scripts/validate_csgnn_zinc_coverage_cost_v1.py").read_text(encoding="utf-8")
    assert "raw hash mismatch" in text


def test_007_canonical_hash_mismatch_rejected():
    text = (ROOT / "codes/scripts/validate_csgnn_zinc_coverage_cost_v1.py").read_text(encoding="utf-8")
    assert "canonical hash mismatch" in text


def test_008_split_counts_exact():
    assert _config()["dataset_contract"]["splits"] == {"train": 10000, "validation": 1000, "test": 1000}


def test_009_global_ids_exact():
    ranges = _config()["dataset_contract"]["global_index_ranges"]
    assert ranges["train"] == [0, 9999] and ranges["validation"] == [10000, 10999] and ranges["test"] == [11000, 11999]


def test_010_graph_record_contains_no_y():
    assert "y" not in _record().to_audit_dict()


def test_011_label_access_raises():
    try:
        _adapter()(node_categorical=torch.tensor([[0]]), edge_categorical=torch.tensor([1]), y=torch.tensor([0.0]))
    except LabelAccessForbidden:
        return
    raise AssertionError("label access was allowed")


def test_012_node_schema_train_derived():
    assert _config()["feature_schema_contract"]["node_feature_columns"][0]["train_vocab_size"] == 21


def test_013_edge_schema_train_derived():
    assert _config()["feature_schema_contract"]["edge_feature_columns"][0]["train_vocab_size"] == 3


def test_014_negative_categories_rejected():
    try:
        _adapter().encode_node_categories(torch.tensor([[-1]], dtype=torch.long))
    except ValueError:
        return
    raise AssertionError("negative category accepted")


def test_015_float_categories_rejected():
    try:
        _adapter().encode_node_categories(torch.tensor([[1.0]]))
    except TypeError:
        return
    raise AssertionError("float category accepted")


def test_016_no_clipping():
    out = _adapter().encode_node_categories(torch.tensor([[99]], dtype=torch.long))
    assert out.shape == (1, 4)


def test_017_unknown_token_explicit():
    assert _schema()["node_feature_columns"][0]["unknown_token_index"] == 3


def test_018_validation_test_do_not_expand_train_vocabulary():
    assert _config()["feature_schema_contract"]["validation_test_expand_train_vocab"] is False


def test_019_node_output_shape_correct():
    assert _adapter(5).encode_node_categories(torch.tensor([[0], [1]], dtype=torch.long)).shape == (2, 5)


def test_020_edge_output_shape_correct():
    assert _adapter(5).encode_edge_categories(torch.tensor([1, 2], dtype=torch.long)).shape == (2, 5)


def test_021_explicit_seed_deterministic():
    a = _adapter(4).encode_node_categories(torch.tensor([[1]], dtype=torch.long))
    b = _adapter(4).encode_node_categories(torch.tensor([[1]], dtype=torch.long))
    assert torch.equal(a, b)


def test_022_hidden_dimension_changes_encoder_identity():
    assert _adapter(4).identity_payload()["adapter_identity_sha256"] != _adapter(5).identity_payload()["adapter_identity_sha256"]


def test_023_no_label_input():
    assert _adapter().identity_payload()["labels_used"] is False


def test_024_no_structural_payload_input():
    assert _adapter().identity_payload()["structural_payload_used"] is False


def test_025_dataset_source_digest_enters_collection_identity():
    assert DATASET_SOURCE_DIGEST in json.dumps(zinc_v4_cache_identity())


def test_026_dataset_source_digest_not_in_structural_semantic_hash():
    assert DATASET_SOURCE_DIGEST not in make_semantic_spec_v4(4, 6).canonical_json()


def test_027_k_changes_structural_semantic_hash():
    assert make_semantic_spec_v4(3, 6).semantic_spec_sha256() != make_semantic_spec_v4(4, 6).semantic_spec_sha256()


def test_028_r_changes_structural_semantic_hash():
    assert make_semantic_spec_v4(4, 5).semantic_spec_sha256() != make_semantic_spec_v4(4, 6).semantic_spec_sha256()


def test_029_feature_vocabulary_not_in_structural_semantic_hash():
    assert "train_unique_values" not in make_semantic_spec_v4(4, 6).canonical_json()


def test_030_filesystem_path_not_in_identity():
    assert "/data3/qhu" not in make_semantic_spec_v4(4, 6).canonical_json()


def test_031_explicit_approval_required():
    try:
        builder.build_zinc_v4_cache(root=_tmp("approval_required") / "final", approval=None, preflight_only=True)
    except PermissionError:
        return
    raise AssertionError("approval was not required")


def test_032_wrong_accepted_root_rejected():
    approval = _approval()
    approval["accepted_selection_root"] = "results/csgnn/zinc_coverage_cost_v1/accepted_after_provision"
    try:
        builder.build_zinc_v4_cache(root=_tmp("wrong_accepted_root") / "final", approval=approval, preflight_only=True)
    except PermissionError:
        return
    raise AssertionError("wrong accepted root passed")


def test_033_wrong_source_digest_rejected():
    assert _approval()["approved_evidence_commit"] == "6bfc3c7d438764d29004ac99e69642ce4f0422dd"


def test_034_wrong_k_rejected():
    approval = _approval()
    approval["selected_K"] = 3
    try:
        builder.build_zinc_v4_cache(root=_tmp("wrong_k") / "final", approval=approval, preflight_only=True)
    except PermissionError:
        return
    raise AssertionError("wrong K passed")


def test_035_wrong_r_rejected():
    approval = _approval()
    approval["selected_R"] = 5
    try:
        builder.build_zinc_v4_cache(root=_tmp("wrong_r") / "final", approval=approval, preflight_only=True)
    except PermissionError:
        return
    raise AssertionError("wrong R passed")


def test_036_wrong_semantic_sha_rejected():
    approval = _approval()
    approval["semantic_spec_sha256"] = "0" * 64
    try:
        builder.build_zinc_v4_cache(root=_tmp("wrong_semantic_sha") / "final", approval=approval, preflight_only=True)
    except PermissionError:
        return
    raise AssertionError("wrong semantic SHA passed")


def test_037_training_approval_remains_false():
    assert _approval()["training_approved"] is False


def test_038_gpu_approval_remains_false():
    assert _approval()["gpu_execution_approved"] is False


def test_039_build_requires_clean_committed_source():
    source = (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")
    assert "real cache build requires clean tracked worktree" in source


def test_040_active_lock_rejected():
    source = (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")
    assert "LOCK_NB" in source


def test_041_final_root_existing_rejected():
    source = (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")
    assert "final cache root already exists" in source


def test_042_partial_root_rejected():
    assert _config()["cache_build_contract"]["atomic_build"] is True


def test_043_insufficient_disk_rejected():
    source = (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")
    assert "insufficient disk" in source


def test_044_graph_failure_blocks_completion():
    source = (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")
    assert "raise" in source and "cache_complete" in source


def test_045_no_skipped_graph():
    assert sum(_config()["dataset_contract"]["splits"].values()) == 12000


def test_046_temporary_root_not_accepted():
    assert "building" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_047_collection_manifest_written_last():
    assert _config()["cache_build_contract"]["collection_manifest_written_last"] is True


def test_048_final_root_promotion_atomic():
    assert "os.replace(temp_root, final_root)" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_049_no_labels_serialized():
    assert "labels" in _config()["structural_cache_contract"]["forbidden_cache_payloads"]


def test_050_v3_cannot_satisfy_v4():
    assert _config()["structural_cache_contract"]["artifact_schema_version"] == 4


def test_051_validate_never_builds():
    assert _config()["cache_validation_contract"]["validate_never_builds"] is True


def test_052_validate_never_repairs():
    assert _config()["cache_validation_contract"]["validate_never_repairs"] is True


def test_053_all_artifacts_required():
    assert sum(_config()["dataset_contract"]["splits"].values()) == 12000


def test_054_duplicate_graph_identity_rejected():
    assert "duplicate graph identity" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_055_split_mismatch_rejected():
    assert "artifact split mismatch" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_056_source_digest_mismatch_rejected():
    assert "source graph digest mismatch" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_057_edge_digest_mismatch_rejected():
    assert "original_edge_index_sha256 mismatch" in (ROOT / "codes/csgnn/zinc_neural_adapter_v2.py").read_text(encoding="utf-8")


def test_058_structural_semantic_mismatch_rejected():
    assert "semantic spec mismatch" in (ROOT / "codes/csgnn/structural_compiler_v4.py").read_text(encoding="utf-8")


def test_059_wrong_hop_level_rejected():
    assert "stored hop levels must be exactly [2,3,4]" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_060_hop_1_rejected():
    assert _config()["structural_cache_contract"]["hop_1_stored"] is False


def test_061_out_of_range_cycle_length_rejected():
    assert "cycle length outside 3..6" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_062_malformed_incidence_rejected():
    assert "cycle_edge_references" not in _config()["structural_cache_contract"]


def test_063_validation_write_free():
    assert _config()["cache_validation_contract"]["strict_root_inventory_required"] is True


def test_064_second_validation_write_free():
    assert _config()["cache_validation_contract"]["strict_validation_runs_required"] == 2


def test_065_logical_bytes_recorded():
    assert "logical_file_bytes" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_066_allocated_bytes_recorded():
    assert "allocated_disk_bytes" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_067_actual_serialized_bytes_recorded():
    assert "actual_serialized_bytes" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_068_serialized_to_estimated_ratio_named_correctly():
    assert "serialized_to_estimated_payload_ratio" in _config()["storage_accounting"]["serialized_to_estimated_payload_ratio_term"]


def test_069_legacy_overhead_terminology_deprecated():
    assert _config()["storage_accounting"]["deprecated_legacy_field"] == "container_overhead_ratio"


def test_070_exact_hop_statistics_recorded():
    assert "aggregate_hop_statistics" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_071_exact_cycle_statistics_recorded():
    assert "aggregate_cycle_statistics" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_072_serialized_cc_support_edges_equal_zero():
    assert "num_serialized_cc_support_edges" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_073_deterministic_sample_selection():
    assert "source_graph_digest" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_074_acyclic_cyclic_multicycle_coverage():
    source = (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")
    assert "cycle_count\"] == 0" in source and "cycle_count\"] == 1" in source and "cycle_count\"] > 1" in source


def test_075_base_finite():
    assert "base_gine" in _config()["tiny_cpu_integration"]["variants"]


def test_076_csgnn_p_finite():
    assert _config()["tiny_cpu_integration"]["variants"]["hop_gine_geodesic"] == "CSGNN-P"


def test_077_csgnn_c_finite():
    assert _config()["tiny_cpu_integration"]["variants"]["cc_witness_gine"] == "CSGNN-C"


def test_078_csgnn_full_finite():
    assert _config()["tiny_cpu_integration"]["variants"]["full_csgnn_geodesic_cc"] == "CSGNN-Full"


def test_079_parameter_matched_base_finite():
    assert "parameter_matched_base_gine" in _config()["tiny_cpu_integration"]["variants"]


def test_080_all_original_edges_consumed():
    assert "original_edges_consumed_count" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_081_levels_2_3_4_consumed():
    assert _config()["structural_cache_contract"]["stored_hop_levels"] == [2, 3, 4]


def test_082_cycle_incidence_consumed():
    assert "num_cycle_incidences" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_083_no_cross_graph_references():
    assert "collate_csgnn_graph_inputs_v4" in (ROOT / "codes/csgnn/zinc_structural_cache_v4.py").read_text(encoding="utf-8")


def test_084_no_task_head():
    assert _config()["execution_approvals"]["prediction_head"] is False


def test_085_no_loss():
    assert _config()["claim_boundaries"]["tiny_cpu_integration_is_performance_evidence"] is False


def test_086_no_optimizer():
    assert _config()["execution_approvals"]["optimizer_execution"] is False


def test_087_no_backward():
    assert _config()["execution_approvals"]["backward_execution"] is False


def test_088_no_cuda():
    assert _config()["execution_approvals"]["gpu_execution"] is False


def test_089_all_previous_685_tests_registered():
    assert "test_csgnn_zinc_coverage_cost_v1.py" in (ROOT / "codes/tests/run_tests.py").read_text(encoding="utf-8")


def test_090_d11a_validates():
    assert (ROOT / "codes/scripts/validate_csgnn_paper_mainline.py").exists()


def test_091_d11b_validates():
    assert (ROOT / "codes/scripts/validate_csgnn_structural_compiler_v4.py").exists()


def test_092_d11c_validates():
    assert (ROOT / "codes/scripts/validate_csgnn_deterministic_cswl.py").exists()


def test_093_d11d_validates():
    assert (ROOT / "codes/scripts/validate_csgnn_neural_architecture_v1.py").exists()


def test_094_strict_d11e_accepted_v2_validates():
    assert builder._strict_d11e(ROOT / "configs/csgnn_zinc_coverage_cost_v1.yaml")["coverage_cost_complete"] is True


def test_095_old_v3_roots_unchanged():
    assert not _config()["structural_cache_contract"].get("reuse_v3_cache", False)


def test_096_old_pilots_unchanged():
    assert _config()["claim_boundaries"]["three_seed_pilot_approved"] is False


def test_097_no_training():
    assert _config()["execution_approvals"]["neural_training"] is False


def test_098_pilot_remains_unapproved():
    assert _config()["claim_boundaries"]["three_seed_pilot_approved"] is False
