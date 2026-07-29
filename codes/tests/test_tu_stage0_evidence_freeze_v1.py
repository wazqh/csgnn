from __future__ import annotations

import copy
import inspect
from pathlib import Path

from csgnn.tu_stage0_evidence_freeze_v1 import (
    DATASETS,
    DEFAULT_FREEZE_PATH,
    DEFAULT_REPORT_PATH,
    FORBIDDEN_WORDING,
    REQUIRED_WORDING,
    freeze_payload_sha256,
    load_freeze,
    validate_freeze_contract,
    validate_stage0_freeze,
)
import csgnn.tu_stage0_evidence_freeze_v1 as freeze_module


def test_freeze_schema_and_self_identity_are_exact() -> None:
    payload = load_freeze()
    assert payload["schema"] == {
        "name": "csgnn_tu_stage0_evidence_freeze",
        "version": 1,
    }
    assert payload["freeze_payload_sha256"] == freeze_payload_sha256(payload)
    assert validate_freeze_contract(payload) == []


def test_freeze_binds_exact_stage0_source_files() -> None:
    payload = load_freeze()
    rows = payload["source_anchor"]["stage0_source_files"]
    assert [row["path"] for row in rows] == [
        "codes/csgnn/tu_cycle_pilot_v1.py",
        "codes/experiments/run_tu_cycle_pilot_v1.py",
        "codes/tests/test_tu_cycle_pilot_v1.py",
        "configs/csgnn_tu_cycle_pilot_v1.yaml",
        "docs/csgnn_tu_cycle_pilot_v1.md",
    ]
    assert all(len(row["sha256"]) == 64 for row in rows)
    assert payload["source_anchor"]["binding_method"] == (
        "external_hash_pins_for_untracked_stage0_sources"
    )


def test_raw_dataset_version_is_three_byte_pinned_files_each() -> None:
    payload = load_freeze()
    assert tuple(payload["datasets"]) == DATASETS
    for dataset in DATASETS:
        spec = payload["datasets"][dataset]
        assert spec["version_identity_method"] == (
            "raw_file_size_and_sha256_set_v1"
        )
        assert len(spec["raw_files"]) == 3
        assert spec["raw_files_collection_sha256"] == freeze_module.sha256_payload(
            spec["raw_files"]
        )
        assert all(row["size_bytes"] > 0 for row in spec["raw_files"])
        assert all(len(row["sha256"]) == 64 for row in spec["raw_files"])


def test_selected_and_completed_indices_are_exact_paired_prefixes() -> None:
    payload = load_freeze()
    for dataset in DATASETS:
        spec = payload["datasets"][dataset]
        selected = spec["selected_graph_indices"]
        completed = spec["exact_all_completed_graph_indices"]
        assert len(selected) == 100
        assert len(completed) == 43
        assert completed == selected[:43]
        assert spec["selected_graph_indices_sha256"] == (
            freeze_module.sha256_payload(selected)
        )
        assert spec["exact_all_completed_graph_indices_sha256"] == (
            freeze_module.sha256_payload(completed)
        )


def test_preprocessing_and_resource_detection_semantics_are_frozen() -> None:
    payload = load_freeze()
    preprocessing = payload["preprocessing_contract"]
    resource = payload["resource_contract"]
    assert preprocessing["max_cycle_length"] == 6
    assert preprocessing["rotation_deduplicated"] is True
    assert preprocessing["reversal_deduplicated"] is True
    assert preprocessing["silent_truncation_allowed"] is False
    assert resource["threshold_kind"] == (
        "application_observed_soft_threshold"
    )
    assert resource["maximum_peak_rss_bytes"] == 6 * 2**30
    assert resource["candidate_check_interval"] == 1024
    assert resource["current_graph_completion_is_atomic"] is True
    assert (
        resource["post_materialization_peak_may_be_detected_at_next_graph"]
        is True
    )


def test_required_and_forbidden_paper_wording_are_exact() -> None:
    payload = load_freeze()
    assert payload["paper_wording"]["required_sentence"] == REQUIRED_WORDING
    assert tuple(payload["paper_wording"]["forbidden_phrases"]) == (
        FORBIDDEN_WORDING
    )
    assert (
        payload["paper_wording"]["general_impossibility_claim_allowed"]
        is False
    )


def test_exact_all_stage1_and_evidence_mutation_are_forbidden() -> None:
    boundary = load_freeze()["stage1_boundary"]
    assert boundary["exact_all_cycle_training_allowed"] is False
    assert boundary["exact_all_cycle_full_preprocessing_allowed"] is False
    assert boundary["stage0_evidence_mutation_allowed"] is False
    assert boundary["budget_matched_all_cycle_in_scope"] is False
    assert boundary["predictive_comparison_from_stage0_allowed"] is False


def test_contract_rejects_reworded_resource_stop_claim() -> None:
    payload = copy.deepcopy(load_freeze())
    payload["paper_wording"]["required_sentence"] = "Exact All was OOM."
    payload["freeze_payload_sha256"] = freeze_payload_sha256(payload)
    failures = validate_freeze_contract(payload)
    assert "paper_wording.required_sentence" in failures


def test_actual_freeze_fast_validation_passes_without_training() -> None:
    report = validate_stage0_freeze(deep_artifacts=False)
    assert report["status"] == "valid"
    assert report["deep_artifacts_verified"] is False
    assert report["training_executed"] is False
    assert report["cuda_invoked"] is False
    assert report["stage0_evidence_mutated"] is False
    assert report["exact_all_stage1_training_allowed"] is False
    assert all(
        row["paired_topology_sha256_match"] is True
        for row in report["dataset_evidence_audits"]
    )


def test_validator_output_is_stage1_local_and_source_has_no_cuda_or_training() -> None:
    assert DEFAULT_FREEZE_PATH == (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "csgnn_tu_stage0_evidence_freeze_v1.json"
    )
    assert DEFAULT_REPORT_PATH == (
        Path(__file__).resolve().parents[2]
        / "results"
        / "tu_stage1"
        / "stage0_freeze_audit.json"
    )
    source = inspect.getsource(freeze_module)
    assert "torch.cuda" not in source
    assert "optimizer.step" not in source
    assert "backward(" not in source
    assert "TUDataset(" not in source
