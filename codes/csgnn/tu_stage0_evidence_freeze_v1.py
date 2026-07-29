from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

from .tu_cycle_pilot_v1 import (
    canonical_json,
    sha256_file,
    sha256_payload,
    validate_complete_cache,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FREEZE_PATH = (
    REPO_ROOT / "configs" / "csgnn_tu_stage0_evidence_freeze_v1.json"
)
DEFAULT_REPORT_PATH = (
    REPO_ROOT / "results" / "tu_stage1" / "stage0_freeze_audit.json"
)
FREEZE_SCHEMA_NAME = "csgnn_tu_stage0_evidence_freeze"
FREEZE_SCHEMA_VERSION = 1
REPORT_SCHEMA_NAME = "csgnn_tu_stage0_freeze_audit"
REPORT_SCHEMA_VERSION = 1
DATASETS = ("IMDB-BINARY", "IMDB-MULTI")
REQUIRED_WORDING = (
    "Exact all-cycle preprocessing was stopped by a preregistered "
    "application-level resource threshold after the current graph completed."
)
FORBIDDEN_WORDING = (
    "OOM",
    "out of memory",
    "crash",
    "all-cycle is impossible in general",
)


class Stage0FreezeValidationError(RuntimeError):
    pass


def _repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_freeze(path: str | Path = DEFAULT_FREEZE_PATH) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise Stage0FreezeValidationError("freeze document must be an object")
    return payload


def freeze_payload_sha256(payload: Mapping[str, Any]) -> str:
    semantic = copy.deepcopy(dict(payload))
    semantic.pop("freeze_payload_sha256", None)
    return sha256_payload(semantic)


def _append_failure(
    failures: list[str],
    condition: bool,
    label: str,
) -> None:
    if not condition:
        failures.append(label)


def validate_freeze_contract(payload: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    schema = payload.get("schema", {})
    _append_failure(
        failures,
        schema.get("name") == FREEZE_SCHEMA_NAME,
        "schema.name",
    )
    _append_failure(
        failures,
        schema.get("version") == FREEZE_SCHEMA_VERSION,
        "schema.version",
    )
    _append_failure(
        failures,
        payload.get("freeze_payload_sha256")
        == freeze_payload_sha256(payload),
        "freeze_payload_sha256",
    )

    source = payload.get("source_anchor", {})
    _append_failure(
        failures,
        len(str(source.get("git_commit", ""))) == 40,
        "source_anchor.git_commit",
    )
    _append_failure(
        failures,
        len(str(source.get("git_tree", ""))) == 40,
        "source_anchor.git_tree",
    )
    _append_failure(
        failures,
        source.get("binding_method")
        == "external_hash_pins_for_untracked_stage0_sources",
        "source_anchor.binding_method",
    )

    preprocessing = payload.get("preprocessing_contract", {})
    expected_preprocessing = {
        "algorithm": (
            "networkx_bounded_undirected_cycle_generators_canonical_v1"
        ),
        "max_cycle_length": 6,
        "topology_projection": "simple_undirected_without_self_loops",
        "canonicalization": (
            "lexicographically_minimum_rotation_over_both_orientations"
        ),
        "distinct_occurrence": (
            "one_canonical_simple_undirected_node_cycle"
        ),
        "rotation_deduplicated": True,
        "reversal_deduplicated": True,
        "labels_used": False,
        "node_features_used": False,
        "edge_features_used": False,
        "silent_truncation_allowed": False,
    }
    for key, expected in expected_preprocessing.items():
        _append_failure(
            failures,
            preprocessing.get(key) == expected,
            f"preprocessing_contract.{key}",
        )

    resource = payload.get("resource_contract", {})
    expected_resource = {
        "threshold_kind": "application_observed_soft_threshold",
        "maximum_wall_seconds_per_dataset_mode": 21600,
        "maximum_peak_rss_bytes": 6442450944,
        "maximum_serialized_cache_bytes": 107374182400,
        "rss_comparison": "observed_peak_rss_bytes > limit",
        "candidate_check_interval": 1024,
        "current_graph_completion_is_atomic": True,
        "post_materialization_peak_may_be_detected_at_next_graph": True,
        "completed_graph_artifacts_are_preserved_on_stop": True,
    }
    for key, expected in expected_resource.items():
        _append_failure(
            failures,
            resource.get(key) == expected,
            f"resource_contract.{key}",
        )

    wording = payload.get("paper_wording", {})
    _append_failure(
        failures,
        wording.get("required_sentence") == REQUIRED_WORDING,
        "paper_wording.required_sentence",
    )
    _append_failure(
        failures,
        tuple(wording.get("forbidden_phrases", ())) == FORBIDDEN_WORDING,
        "paper_wording.forbidden_phrases",
    )
    _append_failure(
        failures,
        wording.get("general_impossibility_claim_allowed") is False,
        "paper_wording.general_impossibility_claim_allowed",
    )

    boundary = payload.get("stage1_boundary", {})
    expected_boundary = {
        "exact_all_cycle_training_allowed": False,
        "exact_all_cycle_full_preprocessing_allowed": False,
        "stage0_evidence_mutation_allowed": False,
        "budget_matched_all_cycle_in_scope": False,
        "predictive_comparison_from_stage0_allowed": False,
    }
    for key, expected in expected_boundary.items():
        _append_failure(
            failures,
            boundary.get(key) == expected,
            f"stage1_boundary.{key}",
        )

    datasets = payload.get("datasets", {})
    _append_failure(
        failures,
        tuple(datasets) == DATASETS,
        "datasets.order",
    )
    for dataset in DATASETS:
        spec = datasets.get(dataset, {})
        _append_failure(
            failures,
            spec.get("dataset_name") == dataset,
            f"datasets.{dataset}.dataset_name",
        )
        _append_failure(
            failures,
            spec.get("version_identity_method")
            == "raw_file_size_and_sha256_set_v1",
            f"datasets.{dataset}.version_identity_method",
        )
        selected = spec.get("selected_graph_indices", [])
        _append_failure(
            failures,
            len(selected) == 100 and len(set(selected)) == 100,
            f"datasets.{dataset}.selected_graph_indices",
        )
        _append_failure(
            failures,
            spec.get("selected_graph_indices_sha256")
            == sha256_payload(selected),
            f"datasets.{dataset}.selected_graph_indices_sha256",
        )
        completed = spec.get("exact_all_completed_graph_indices", [])
        _append_failure(
            failures,
            completed == selected[:43],
            f"datasets.{dataset}.exact_all_completed_graph_indices",
        )
        _append_failure(
            failures,
            spec.get("exact_all_completed_graph_indices_sha256")
            == sha256_payload(completed),
            (
                f"datasets.{dataset}."
                "exact_all_completed_graph_indices_sha256"
            ),
        )
        raw_files = spec.get("raw_files", [])
        _append_failure(
            failures,
            len(raw_files) == 3,
            f"datasets.{dataset}.raw_files",
        )
        _append_failure(
            failures,
            spec.get("raw_files_collection_sha256")
            == sha256_payload(raw_files),
            f"datasets.{dataset}.raw_files_collection_sha256",
        )

    return failures


def _git_output(*args: str) -> str:
    completed = subprocess.run(
        ("git", *args),
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _verify_source_anchor(
    payload: Mapping[str, Any],
    failures: list[str],
) -> dict[str, Any]:
    source = payload["source_anchor"]
    commit = str(source["git_commit"])
    expected_tree = str(source["git_tree"])
    try:
        actual_tree = _git_output("rev-parse", f"{commit}^{{tree}}")
    except (OSError, subprocess.CalledProcessError):
        failures.append("source_anchor.git_commit_resolves")
        actual_tree = None
    _append_failure(
        failures,
        actual_tree == expected_tree,
        "source_anchor.git_tree_resolves",
    )

    file_rows: list[dict[str, Any]] = []
    for row in source.get("stage0_source_files", []):
        path = _repo_path(str(row.get("path", "")))
        actual = sha256_file(path) if path.is_file() else None
        _append_failure(
            failures,
            actual == row.get("sha256"),
            f"source_file:{row.get('path')}",
        )
        file_rows.append(
            {
                "path": row.get("path"),
                "expected_sha256": row.get("sha256"),
                "actual_sha256": actual,
            }
        )
    return {
        "historical_commit": commit,
        "historical_tree_expected": expected_tree,
        "historical_tree_resolved": actual_tree,
        "source_files": file_rows,
    }


def _verify_raw_dataset(
    dataset: str,
    spec: Mapping[str, Any],
    failures: list[str],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for row in spec["raw_files"]:
        path = _repo_path(str(row["path"]))
        actual_size = path.stat().st_size if path.is_file() else None
        actual_sha = sha256_file(path) if path.is_file() else None
        _append_failure(
            failures,
            actual_size == row["size_bytes"],
            f"raw_file_size:{dataset}:{row['path']}",
        )
        _append_failure(
            failures,
            actual_sha == row["sha256"],
            f"raw_file_sha256:{dataset}:{row['path']}",
        )
        rows.append(
            {
                "path": row["path"],
                "expected_size_bytes": row["size_bytes"],
                "actual_size_bytes": actual_size,
                "expected_sha256": row["sha256"],
                "actual_sha256": actual_sha,
            }
        )
    return {
        "dataset": dataset,
        "raw_files_collection_sha256": sha256_payload(spec["raw_files"]),
        "raw_files": rows,
    }


def _topology_records(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "graph_index": int(entry["graph_index"]),
            "simple_undirected_topology_sha256": entry[
                "simple_undirected_topology_sha256"
            ],
        }
        for entry in entries
    ]


def _verify_metrics(
    observed: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    prefix: str,
    failures: list[str],
) -> None:
    for key, value in expected.items():
        _append_failure(
            failures,
            observed.get(key) == value,
            f"{prefix}.{key}",
        )


def _verify_dataset_evidence(
    dataset: str,
    spec: Mapping[str, Any],
    *,
    expected_core_source_sha256: str,
    deep_artifacts: bool,
    failures: list[str],
) -> dict[str, Any]:
    evidence = spec["evidence"]
    chordless_spec = evidence["chordless"]
    chordless_path = _repo_path(chordless_spec["evidence_file"])
    actual_chordless_file_sha = (
        sha256_file(chordless_path) if chordless_path.is_file() else None
    )
    _append_failure(
        failures,
        actual_chordless_file_sha == chordless_spec["evidence_file_sha256"],
        f"{dataset}.chordless.evidence_file_sha256",
    )
    try:
        chordless = validate_complete_cache(
            chordless_path.parent,
            verify_artifacts=deep_artifacts,
        )
    except Exception as exc:
        failures.append(f"{dataset}.chordless.validate:{type(exc).__name__}")
        chordless = {}
    _append_failure(
        failures,
        chordless.get("manifest_identity_sha256")
        == chordless_spec["evidence_identity_sha256"],
        f"{dataset}.chordless.evidence_identity_sha256",
    )
    _append_failure(
        failures,
        chordless.get("entries_identity_sha256")
        == chordless_spec["entries_identity_sha256"],
        f"{dataset}.chordless.entries_identity_sha256",
    )
    _append_failure(
        failures,
        chordless.get("training_executed") is False,
        f"{dataset}.chordless.training_executed",
    )
    _append_failure(
        failures,
        chordless.get("cuda_invoked") is False,
        f"{dataset}.chordless.cuda_invoked",
    )
    dataset_source = chordless.get("dataset_source_manifest", {})
    expected_dataset_source = {
        "dataset_class": "torch_geometric.datasets.TUDataset",
        "dataset_name": dataset,
        "dataset_length": spec["dataset_size"],
        "torch_version": spec["runtime_versions"]["torch"],
        "torch_geometric_version": spec["runtime_versions"][
            "torch_geometric"
        ],
        "networkx_version": spec["runtime_versions"]["networkx"],
        "collection_sha256": spec["stage0_dataset_source_digest"],
    }
    for key, value in expected_dataset_source.items():
        _append_failure(
            failures,
            dataset_source.get(key) == value,
            f"{dataset}.dataset_source_manifest.{key}",
        )
    _append_failure(
        failures,
        str(dataset_source.get("python_version", "")).startswith(
            spec["runtime_versions"]["python"] + " "
        ),
        f"{dataset}.dataset_source_manifest.python_version",
    )
    _append_failure(
        failures,
        dataset_source.get("structural_inventory", {}).get(
            "per_graph_statistics_sha256"
        )
        == spec["structural_inventory_sha256"],
        f"{dataset}.structural_inventory_sha256",
    )
    _append_failure(
        failures,
        chordless.get("source_state", {}).get("core_source_sha256")
        == expected_core_source_sha256,
        f"{dataset}.chordless.source_state.core_source_sha256",
    )

    all_spec = evidence["exact_all"]
    all_path = _repo_path(all_spec["evidence_file"])
    actual_all_file_sha = sha256_file(all_path) if all_path.is_file() else None
    _append_failure(
        failures,
        actual_all_file_sha == all_spec["evidence_file_sha256"],
        f"{dataset}.exact_all.evidence_file_sha256",
    )
    all_progress = (
        json.loads(all_path.read_text(encoding="utf-8"))
        if all_path.is_file()
        else {}
    )
    progress_identity_payload = copy.deepcopy(all_progress)
    actual_progress_identity = progress_identity_payload.pop(
        "progress_identity_sha256",
        None,
    )
    _append_failure(
        failures,
        actual_progress_identity == sha256_payload(progress_identity_payload),
        f"{dataset}.exact_all.progress_identity_internal",
    )
    _append_failure(
        failures,
        actual_progress_identity == all_spec["evidence_identity_sha256"],
        f"{dataset}.exact_all.evidence_identity_sha256",
    )
    _append_failure(
        failures,
        all_progress.get("status") == "stopped_resource_limit",
        f"{dataset}.exact_all.status",
    )
    _append_failure(
        failures,
        not (all_path.parent / "manifest.json").exists(),
        f"{dataset}.exact_all.no_complete_manifest",
    )

    selected = list(spec["selected_graph_indices"])
    chordless_request = chordless.get("request", {})
    all_request = all_progress.get("request", {})
    _append_failure(
        failures,
        chordless_request.get("selected_graph_indices") == selected,
        f"{dataset}.chordless.selected_graph_indices",
    )
    _append_failure(
        failures,
        all_request.get("selected_graph_indices") == selected,
        f"{dataset}.exact_all.selected_graph_indices",
    )
    for request_name, request in (
        ("chordless", chordless_request),
        ("exact_all", all_request),
    ):
        expected_request = {
            "dataset": dataset,
            "dataset_size": spec["dataset_size"],
            "max_cycle_length": 6,
            "algorithm": (
                "networkx_bounded_undirected_cycle_generators_canonical_v1"
            ),
            "canonicalization": (
                "lexicographically_minimum_rotation_over_both_orientations"
            ),
            "networkx_version": spec["runtime_versions"]["networkx"],
            "protocol_sha256": spec["stage0_protocol_sha256"],
            "dataset_source_digest": spec["stage0_dataset_source_digest"],
            "scope": "profile",
            "labels_used": False,
            "node_features_used_for_enumeration": False,
            "edge_features_used_for_enumeration": False,
        }
        for key, value in expected_request.items():
            _append_failure(
                failures,
                request.get(key) == value,
                f"{dataset}.{request_name}.request.{key}",
            )
    _append_failure(
        failures,
        chordless_request.get("cycle_mode") == "chordless",
        f"{dataset}.chordless.request.cycle_mode",
    )
    _append_failure(
        failures,
        all_request.get("cycle_mode") == "all",
        f"{dataset}.exact_all.request.cycle_mode",
    )

    chordless_entries = chordless.get("entries", [])
    all_entries = all_progress.get("entries", [])
    chordless_topology = _topology_records(chordless_entries)
    all_topology = _topology_records(all_entries)
    _append_failure(
        failures,
        sha256_payload(chordless_topology)
        == spec["selected_topology_records_sha256"],
        f"{dataset}.selected_topology_records_sha256",
    )
    _append_failure(
        failures,
        [row["graph_index"] for row in all_topology]
        == spec["exact_all_completed_graph_indices"],
        f"{dataset}.exact_all.completed_graph_indices",
    )
    _append_failure(
        failures,
        sha256_payload(all_topology)
        == spec["exact_all_completed_topology_records_sha256"],
        f"{dataset}.exact_all.completed_topology_records_sha256",
    )
    chordless_by_index = {
        row["graph_index"]: row["simple_undirected_topology_sha256"]
        for row in chordless_topology
    }
    _append_failure(
        failures,
        all(
            chordless_by_index.get(row["graph_index"])
            == row["simple_undirected_topology_sha256"]
            for row in all_topology
        ),
        f"{dataset}.paired_topology_sha256",
    )

    if deep_artifacts:
        for entry in all_entries:
            artifact_path = all_path.parent / str(entry["artifact_path"])
            actual_sha = (
                sha256_file(artifact_path) if artifact_path.is_file() else None
            )
            _append_failure(
                failures,
                actual_sha == entry["artifact_file_sha256"],
                f"{dataset}.exact_all.artifact:{entry['graph_index']}",
            )

    chordless_observed = {
        "status": chordless.get("status"),
        "graphs_processed": chordless.get("graphs_processed"),
        "cycle_occurrences": chordless.get("number_of_cycle_occurrences"),
        "node_cycle_incidences": chordless.get(
            "number_of_node_cycle_incidences"
        ),
        "serialized_cache_size_bytes": chordless.get(
            "serialized_cache_size_bytes"
        ),
        "preprocessing_wall_time_seconds": chordless.get(
            "preprocessing_wall_time_seconds"
        ),
        "preprocessing_peak_rss_bytes": chordless.get(
            "preprocessing_peak_rss_bytes"
        ),
        "maximum_cycles_in_one_graph": chordless.get(
            "maximum_cycles_in_one_graph"
        ),
        "maximum_incidences_in_one_graph": chordless.get(
            "maximum_incidences_in_one_graph"
        ),
    }
    _verify_metrics(
        chordless_observed,
        chordless_spec["metrics"],
        prefix=f"{dataset}.chordless.metrics",
        failures=failures,
    )
    all_observed = {
        "status": all_progress.get("status"),
        "graphs_processed": all_progress.get("graphs_processed"),
        "cycle_occurrences": sum(
            int(entry["cycle_occurrences"]) for entry in all_entries
        ),
        "node_cycle_incidences": sum(
            int(entry["node_cycle_incidences"]) for entry in all_entries
        ),
        "serialized_cache_size_bytes": all_progress.get(
            "serialized_cache_size_bytes"
        ),
        "preprocessing_wall_time_seconds": all_progress.get(
            "preprocessing_wall_time_seconds"
        ),
        "preprocessing_peak_rss_bytes": all_progress.get(
            "preprocessing_peak_rss_bytes"
        ),
        "maximum_cycles_in_one_completed_graph": max(
            (int(entry["cycle_occurrences"]) for entry in all_entries),
            default=0,
        ),
        "maximum_incidences_in_one_completed_graph": max(
            (int(entry["node_cycle_incidences"]) for entry in all_entries),
            default=0,
        ),
    }
    _verify_metrics(
        all_observed,
        all_spec["metrics"],
        prefix=f"{dataset}.exact_all.metrics",
        failures=failures,
    )
    _append_failure(
        failures,
        all_progress.get("stop") == all_spec["stop"],
        f"{dataset}.exact_all.stop",
    )
    for resource_name, resource_payload in (
        ("chordless", chordless),
        ("exact_all", all_progress),
    ):
        limits = resource_payload.get("resource_limits", {})
        expected_limits = {
            "max_wall_seconds": 21600.0,
            "max_peak_rss_bytes": 6442450944,
            "max_serialized_cache_bytes": 107374182400,
        }
        for key, value in expected_limits.items():
            _append_failure(
                failures,
                limits.get(key) == value,
                f"{dataset}.{resource_name}.resource_limits.{key}",
            )

    return {
        "dataset": dataset,
        "chordless_evidence_file_sha256": actual_chordless_file_sha,
        "chordless_manifest_identity_sha256": chordless.get(
            "manifest_identity_sha256"
        ),
        "exact_all_evidence_file_sha256": actual_all_file_sha,
        "exact_all_progress_identity_sha256": actual_progress_identity,
        "paired_selected_graphs": len(all_entries),
        "paired_topology_sha256_match": all(
            chordless_by_index.get(row["graph_index"])
            == row["simple_undirected_topology_sha256"]
            for row in all_topology
        ),
        "deep_artifacts_verified": bool(deep_artifacts),
        "chordless_metrics": chordless_observed,
        "exact_all_metrics": all_observed,
        "exact_all_stop": all_progress.get("stop"),
    }


def _verify_auxiliary_evidence(
    payload: Mapping[str, Any],
    failures: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in payload.get("auxiliary_evidence_files", []):
        path = _repo_path(str(spec.get("path", "")))
        actual = sha256_file(path) if path.is_file() else None
        _append_failure(
            failures,
            actual == spec.get("sha256"),
            f"auxiliary_evidence:{spec.get('path')}",
        )
        rows.append(
            {
                "path": spec.get("path"),
                "expected_sha256": spec.get("sha256"),
                "actual_sha256": actual,
            }
        )
    return rows


def validate_stage0_freeze(
    freeze_path: str | Path = DEFAULT_FREEZE_PATH,
    *,
    deep_artifacts: bool = True,
) -> dict[str, Any]:
    path = Path(freeze_path)
    payload = load_freeze(path)
    failures = validate_freeze_contract(payload)
    source_report = _verify_source_anchor(payload, failures)
    expected_core_source_sha256 = next(
        row["sha256"]
        for row in payload["source_anchor"]["stage0_source_files"]
        if row["path"] == "codes/csgnn/tu_cycle_pilot_v1.py"
    )
    raw_reports = [
        _verify_raw_dataset(dataset, payload["datasets"][dataset], failures)
        for dataset in DATASETS
    ]
    evidence_reports = [
        _verify_dataset_evidence(
            dataset,
            payload["datasets"][dataset],
            expected_core_source_sha256=expected_core_source_sha256,
            deep_artifacts=deep_artifacts,
            failures=failures,
        )
        for dataset in DATASETS
    ]
    auxiliary = _verify_auxiliary_evidence(payload, failures)
    if failures:
        raise Stage0FreezeValidationError(
            "invalid TU Stage 0 evidence freeze: " + ",".join(failures)
        )
    report: dict[str, Any] = {
        "schema": {
            "name": REPORT_SCHEMA_NAME,
            "version": REPORT_SCHEMA_VERSION,
        },
        "status": "valid",
        "freeze_path": path.relative_to(REPO_ROOT).as_posix(),
        "freeze_file_sha256": sha256_file(path),
        "freeze_payload_sha256": payload["freeze_payload_sha256"],
        "deep_artifacts_verified": bool(deep_artifacts),
        "source_anchor": source_report,
        "raw_dataset_audits": raw_reports,
        "dataset_evidence_audits": evidence_reports,
        "auxiliary_evidence_audits": auxiliary,
        "required_paper_sentence": REQUIRED_WORDING,
        "forbidden_paper_phrases": list(FORBIDDEN_WORDING),
        "exact_all_stage1_training_allowed": False,
        "stage0_evidence_mutated": False,
        "training_executed": False,
        "cuda_invoked": False,
    }
    report["report_identity_sha256"] = sha256_payload(report)
    return report


def atomic_write_report(
    report: Mapping[str, Any],
    path: str | Path = DEFAULT_REPORT_PATH,
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(canonical_json(report) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output)
    finally:
        if temporary_name is not None and Path(temporary_name).exists():
            Path(temporary_name).unlink()
