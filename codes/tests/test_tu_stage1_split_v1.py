from __future__ import annotations

import copy
from pathlib import Path
import tempfile

from csgnn.tu_stage1_split_v1 import (
    DATASETS,
    DEFAULT_PROTOCOL_PATH,
    TUStage1SplitError,
    _write_once_or_identical,
    build_split_artifact,
    load_protocol,
    load_raw_tud_dataset,
    make_nested_stratified_folds,
    payload_identity,
    protocol_payload_sha256,
    validate_fold,
    validate_split_artifact,
    verify_prior_stage,
    verify_topology_against_stage0,
)
from csgnn.tu_stage0_evidence_freeze_v1 import load_freeze


_PROTOCOL = None
_ARTIFACT = None
_RAW = {}


def _protocol():
    global _PROTOCOL
    if _PROTOCOL is None:
        _PROTOCOL = load_protocol(DEFAULT_PROTOCOL_PATH)
    return _PROTOCOL


def _artifact():
    global _ARTIFACT
    if _ARTIFACT is None:
        _ARTIFACT = build_split_artifact(_protocol())
    return _ARTIFACT


def _raw(dataset):
    if dataset not in _RAW:
        protocol = _protocol()
        root = Path(protocol["datasets"]["root"])
        _RAW[dataset] = load_raw_tud_dataset(
            root,
            dataset,
            expected_graph_count=protocol["datasets"][
                "expected_graph_counts"
            ][dataset],
        )
    return _RAW[dataset]


def _dataset_row(dataset):
    return next(
        row for row in _artifact()["datasets"] if row["dataset"] == dataset
    )


def test_protocol_hash_and_automatic_checkpoint_contract():
    protocol = _protocol()
    assert protocol["protocol_payload_sha256"] == protocol_payload_sha256(
        protocol
    )
    assert protocol["automatic_continuation"] == {
        "stage_boundaries_are_audit_checkpoints": True,
        "human_approval_required_after_pass": False,
        "continue_only_if_self_audit_passes": True,
    }


def test_protocol_forbids_split_regeneration_and_test_selection():
    split = _protocol()["split_contract"]
    assert split["folds_regenerated_per_variant"] is False
    assert split["folds_regenerated_per_initialization_seed"] is False
    assert split["failed_seed_replacement"] is False
    assert split["test_fold_access_before_checkpoint_freeze_allowed"] is False
    assert split["test_metric_in_checkpoint_selection_allowed"] is False


def test_prior_resource_stage_audits_are_exact_and_valid():
    verified = verify_prior_stage(_protocol())
    assert [row["name"] for row in verified] == [
        "first43_self_audit",
        "compact_storage_self_audit",
    ]
    assert all(row["status"] == "valid" for row in verified)


def test_raw_imdb_binary_counts_labels_and_class_mapping():
    raw = _raw("IMDB-BINARY")
    assert raw["graph_count"] == 1000
    assert raw["class_mapping"] == {0: 0, 1: 1}
    assert raw["raw_labels"].count(0) == 500
    assert raw["raw_labels"].count(1) == 500
    assert raw["canonical_labels"].count(0) == 500
    assert raw["canonical_labels"].count(1) == 500


def test_raw_imdb_multi_counts_labels_and_class_mapping():
    raw = _raw("IMDB-MULTI")
    assert raw["graph_count"] == 1500
    assert raw["class_mapping"] == {1: 0, 2: 1, 3: 2}
    assert [raw["canonical_labels"].count(label) for label in range(3)] == [
        500,
        500,
        500,
    ]


def test_raw_topology_reconstruction_matches_both_stage0_digests():
    freeze = load_freeze(
        _protocol()["frozen_stage0"]["freeze_path"]
    )
    for dataset in DATASETS:
        audit = verify_topology_against_stage0(
            _raw(dataset),
            freeze["datasets"][dataset],
        )
        assert audit["selected100_matches_frozen_stage0"] is True
        assert audit["exact_all_prefix43_matches_frozen_stage0"] is True
        assert len(audit["full_topology_records_sha256"]) == 64


def test_binary_fold_sizes_and_stratification_are_exact():
    row = _dataset_row("IMDB-BINARY")
    for fold in row["folds"]:
        assert (
            fold["train_graph_count"],
            fold["validation_graph_count"],
            fold["test_graph_count"],
        ) == (810, 90, 100)
        assert fold["train_label_distribution"] == {"0": 405, "1": 405}
        assert fold["validation_label_distribution"] == {"0": 45, "1": 45}
        assert fold["test_label_distribution"] == {"0": 50, "1": 50}


def test_multi_fold_sizes_and_stratification_are_exact():
    row = _dataset_row("IMDB-MULTI")
    for fold in row["folds"]:
        assert (
            fold["train_graph_count"],
            fold["validation_graph_count"],
            fold["test_graph_count"],
        ) == (1215, 135, 150)
        assert fold["train_label_distribution"] == {
            "0": 405,
            "1": 405,
            "2": 405,
        }
        assert fold["validation_label_distribution"] == {
            "0": 45,
            "1": 45,
            "2": 45,
        }
        assert fold["test_label_distribution"] == {
            "0": 50,
            "1": 50,
            "2": 50,
        }


def test_each_graph_is_test_exactly_once():
    for dataset in DATASETS:
        row = _dataset_row(dataset)
        test_indices = [
            index for fold in row["folds"] for index in fold["test_indices"]
        ]
        assert sorted(test_indices) == list(range(row["graph_count"]))


def test_split_artifact_is_deterministic_and_self_identifying():
    first = _artifact()
    second = build_split_artifact(_protocol())
    assert first == second
    assert first["split_artifact_identity_sha256"] == payload_identity(
        first,
        identity_key="split_artifact_identity_sha256",
    )
    assert validate_split_artifact(
        first,
        protocol=_protocol(),
        recomputed=second,
    ) == []


def test_split_artifact_has_no_training_download_cuda_or_exact_all_resume():
    observations = _artifact()["execution_observations"]
    assert observations == {
        "dataset_downloaded": False,
        "exact_all_preprocessing_resumed": False,
        "training_executed": False,
        "cuda_invoked": False,
    }
    assert _artifact()["shared_across_variants"] is True
    assert _artifact()["shared_across_initialization_seeds"] is True


def test_imdb_raw_feature_inventory_is_explicitly_empty():
    for dataset in DATASETS:
        inventory = _dataset_row(dataset)["feature_inventory"]
        assert inventory["raw_node_feature_dimension"] == 0
        assert inventory["raw_edge_feature_dimension"] == 0
        assert inventory["node_attributes_present"] is False
        assert inventory["node_labels_present"] is False
        assert inventory["edge_attributes_present"] is False
        assert inventory["edge_labels_present"] is False


def test_split_seed_changes_assignments_but_is_deterministic():
    labels = [0] * 100 + [1] * 100
    first = make_nested_stratified_folds(
        dataset="fixture",
        labels=labels,
        outer_folds=10,
        split_seed=7,
        validation_numerator=1,
        validation_denominator=10,
    )
    repeated = make_nested_stratified_folds(
        dataset="fixture",
        labels=labels,
        outer_folds=10,
        split_seed=7,
        validation_numerator=1,
        validation_denominator=10,
    )
    changed = make_nested_stratified_folds(
        dataset="fixture",
        labels=labels,
        outer_folds=10,
        split_seed=8,
        validation_numerator=1,
        validation_denominator=10,
    )
    assert first == repeated
    assert first != changed


def test_fold_overlap_fails_closed():
    row = _dataset_row("IMDB-BINARY")
    fold = copy.deepcopy(row["folds"][0])
    fold["validation_indices"][0] = fold["train_indices"][0]
    try:
        validate_fold(
            fold=fold,
            graph_count=1000,
            labels=_raw("IMDB-BINARY")["canonical_labels"],
            expected_classes=[0, 1],
        )
    except TUStage1SplitError as error:
        assert "overlap" in str(error) or "distribution" in str(error)
    else:
        raise AssertionError("overlapping fold did not fail closed")


def test_nonexact_validation_fraction_fails_closed():
    labels = [0] * 50 + [1] * 50
    try:
        make_nested_stratified_folds(
            dataset="fixture",
            labels=labels,
            outer_folds=10,
            split_seed=0,
            validation_numerator=1,
            validation_denominator=10,
        )
    except TUStage1SplitError as error:
        assert "validation fraction is not exact" in str(error)
    else:
        raise AssertionError("nonexact validation fraction did not fail")


def test_split_write_is_idempotent_and_rejects_nonidentical_bytes():
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "split.json"
        assert _write_once_or_identical(path, b"split-a\n") == "created"
        assert (
            _write_once_or_identical(path, b"split-a\n")
            == "reused_identical"
        )
        try:
            _write_once_or_identical(path, b"split-b\n")
        except TUStage1SplitError as error:
            assert "refusing to overwrite" in str(error)
        else:
            raise AssertionError("non-identical split overwrite did not fail")
