from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import tempfile

from csgnn.tu_stage1_resource_analysis_v1 import (
    DATASETS,
    DEFAULT_PROTOCOL_PATH,
    TUStage1ResourceAnalysisError,
    _entry_by_index,
    _percentile,
    _write_once_or_identical,
    bootstrap_log_ratio,
    build_compact_rows,
    build_paired_summary,
    compact_csv_bytes,
    load_paired_entries,
    load_protocol,
    paired_csv_bytes,
    payload_identity,
    protocol_payload_sha256,
)


_PROTOCOL = None
_PAIRED = None
_SUMMARY = None


def _protocol():
    global _PROTOCOL
    if _PROTOCOL is None:
        _PROTOCOL = load_protocol(DEFAULT_PROTOCOL_PATH)
    return _PROTOCOL


def _paired():
    global _PAIRED
    if _PAIRED is None:
        _PAIRED = load_paired_entries(_protocol())
    return _PAIRED


def _summary():
    global _SUMMARY
    if _SUMMARY is None:
        csv_payload = paired_csv_bytes(_paired())
        _SUMMARY = build_paired_summary(
            _protocol(),
            _paired(),
            paired_csv_sha256=hashlib.sha256(csv_payload).hexdigest(),
        )
    return _SUMMARY


def test_protocol_semantic_hash_and_exact_all_boundary():
    protocol = _protocol()
    assert protocol["protocol_payload_sha256"] == protocol_payload_sha256(
        protocol
    )
    assert protocol["exact_all_boundary"]["resume_preprocessing"] is False
    assert protocol["exact_all_boundary"]["training_allowed"] is False


def test_protocol_automatic_continuation_contract():
    continuation = _protocol()["automatic_continuation"]
    assert continuation["stage_boundaries_are_audit_checkpoints"] is True
    assert continuation["human_approval_required_after_pass"] is False
    assert continuation["continue_only_if_self_audit_passes"] is True
    assert len(continuation["fail_closed_conditions"]) == 10


def test_real_paired_prefix_has_43_topology_matched_graphs_per_dataset():
    paired = _paired()
    assert tuple(paired) == DATASETS
    for dataset in DATASETS:
        assert len(paired[dataset]) == 43
        assert [row["paired_position"] for row in paired[dataset]] == list(
            range(43)
        )
        assert all(
            len(row["simple_undirected_topology_sha256"]) == 64
            for row in paired[dataset]
        )


def test_real_imdb_binary_first43_totals():
    rows = _paired()["IMDB-BINARY"]
    assert sum(row["chordless_cycle_occurrences"] for row in rows) == 18053
    assert sum(row["exact_all_cycle_occurrences"] for row in rows) == 45879031
    assert (
        sum(row["chordless_node_cycle_incidences"] for row in rows) == 55668
    )
    assert (
        sum(row["exact_all_node_cycle_incidences"] for row in rows)
        == 272199395
    )
    assert (
        sum(row["chordless_serialized_artifact_bytes"] for row in rows)
        == 229558
    )
    assert (
        sum(row["exact_all_serialized_artifact_bytes"] for row in rows)
        == 928186291
    )


def test_real_imdb_multi_first43_totals():
    rows = _paired()["IMDB-MULTI"]
    assert sum(row["chordless_cycle_occurrences"] for row in rows) == 8927
    assert sum(row["exact_all_cycle_occurrences"] for row in rows) == 39987016
    assert (
        sum(row["chordless_node_cycle_incidences"] for row in rows) == 26782
    )
    assert (
        sum(row["exact_all_node_cycle_incidences"] for row in rows)
        == 237708195
    )
    assert (
        sum(row["chordless_serialized_artifact_bytes"] for row in rows)
        == 124309
    )
    assert (
        sum(row["exact_all_serialized_artifact_bytes"] for row in rows)
        == 727989019
    )


def test_paired_csv_is_deterministic_and_has_86_data_rows():
    first = paired_csv_bytes(_paired())
    second = paired_csv_bytes(_paired())
    assert first == second
    assert len(first.decode("utf-8").splitlines()) == 87


def test_paired_summary_is_deterministic_and_self_identifying():
    summary = _summary()
    assert summary["semantic_identity_sha256"] == payload_identity(summary)
    assert summary["comparison"]["exact_all_preprocessing_resumed"] is False
    assert summary["comparison"]["predictive_comparison"] is False
    assert [row["paired_graph_count"] for row in summary["datasets"]] == [
        43,
        43,
    ]


def test_paired_summary_ratios_match_frozen_aggregate_counts():
    by_dataset = {row["dataset"]: row for row in _summary()["datasets"]}
    binary = by_dataset["IMDB-BINARY"]["metrics"]
    multi = by_dataset["IMDB-MULTI"]["metrics"]
    assert abs(
        binary["cycle_occurrences"]["ratio_of_totals_all_over_chordless"]
        - 45879031 / 18053
    ) < 1e-12
    assert abs(
        multi["node_cycle_incidences"][
            "ratio_of_totals_all_over_chordless"
        ]
        - 237708195 / 26782
    ) < 1e-12


def test_bootstrap_is_seeded_and_reports_geometric_intervals():
    values = [0.0, 1.0, 2.0, 3.0]
    first = bootstrap_log_ratio(
        values,
        resamples=200,
        seed=11,
        confidence_level=0.95,
    )
    second = bootstrap_log_ratio(
        values,
        resamples=200,
        seed=11,
        confidence_level=0.95,
    )
    assert first == second
    assert first["mean_log_ratio_ci"][0] <= first[
        "mean_log_ratio_ci"
    ][1]
    assert first["geometric_mean_ratio_ci"][0] > 0


def test_percentile_uses_linear_interpolation():
    assert _percentile([0.0, 10.0], 0.25) == 2.5
    assert _percentile([3.0], 0.9) == 3.0


def test_compact_rows_have_declared_fixed_width_components():
    rows = build_compact_rows(_paired())
    assert len(rows) == 4
    for row in rows:
        assert row["cycle_offset_width_bytes"] == 4
        assert row["graph_cycle_pointer_width_bytes"] == 4
        assert row["incidence_pair_bytes"] == (
            row["node_cycle_incidences"] * 8
        )
        assert row["csr_node_index_bytes"] == (
            row["node_cycle_incidences"] * 4
        )
        assert row["ordered_cycle_csr_total_bytes"] > 0
        assert row["bitpacked_direct_payload_bytes"] > 0


def test_compact_exact_all_is_larger_for_both_datasets():
    rows = build_compact_rows(_paired())
    by_key = {(row["dataset"], row["support"]): row for row in rows}
    for dataset in DATASETS:
        chordless = by_key[(dataset, "chordless")]
        exact_all = by_key[(dataset, "exact_all")]
        for key in (
            "cycle_occurrences",
            "node_cycle_incidences",
            "incidence_pair_bytes",
            "ordered_cycle_csr_total_bytes",
            "bitpacked_direct_payload_bytes",
        ):
            assert exact_all[key] > chordless[key]


def test_compact_csv_is_deterministic_and_has_four_data_rows():
    rows = build_compact_rows(_paired())
    first = compact_csv_bytes(rows)
    second = compact_csv_bytes(rows)
    assert first == second
    assert len(first.decode("utf-8").splitlines()) == 5


def test_duplicate_graph_index_fails_closed():
    entries = [{"graph_index": 7}, {"graph_index": 7}]
    try:
        _entry_by_index(entries)
    except TUStage1ResourceAnalysisError as error:
        assert "duplicate graph index" in str(error)
    else:
        raise AssertionError("duplicate graph index did not fail closed")


def test_write_once_reuses_identical_bytes_and_rejects_mutation():
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "artifact.json"
        assert _write_once_or_identical(path, b"one\n") == "created"
        assert _write_once_or_identical(path, b"one\n") == "reused_identical"
        try:
            _write_once_or_identical(path, b"two\n")
        except TUStage1ResourceAnalysisError as error:
            assert "refusing to overwrite" in str(error)
        else:
            raise AssertionError("non-identical overwrite did not fail closed")


def test_payload_identity_ignores_only_requested_identity_field():
    payload = {"value": 3}
    payload["semantic_identity_sha256"] = payload_identity(payload)
    assert payload["semantic_identity_sha256"] == payload_identity(payload)
    modified = copy.deepcopy(payload)
    modified["value"] = 4
    assert modified["semantic_identity_sha256"] != payload_identity(modified)
