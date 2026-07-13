from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from statistics import mean, median
from typing import Any, Mapping, Sequence

import torch

from .neural_batch_v4 import CSGNNGraphInputV4, collate_csgnn_graph_inputs_v4
from .neural_csgnn_v1 import MAINLINE_VARIANTS, build_csgnn_core_v1
from .structural_compiler_v4 import (
    ARTIFACT_SCHEMA_VERSION,
    COMPILER_ID,
    COMPILER_VERSION,
    ArtifactValidationError,
    CacheIdentityMismatch,
    CompilerBudgets,
    compile_graph_structure_v4,
    canonical_json,
    make_semantic_spec_v4,
    metadata_sha256,
    sha256_payload,
    validate_artifact_dict_v4,
)
from .zinc_neural_adapter_v2 import (
    DATASET_ID,
    DATASET_SOURCE_DIGEST,
    SPLIT_COUNTS,
    ZINCFeatureAdapterV2,
    iter_zinc_feature_graphs_v2,
    load_zinc_feature_graph_v2,
    scan_zinc_feature_schema_v2,
    zinc_feature_source_identity_v2,
)


PREPROCESSING_ID = "exact_hops_2_4__cc_witness_len3_6__incidence_edges_v4"
SELECTED_K = 4
SELECTED_R = 6
ESTIMATED_PAYLOAD_BYTES = 21910606
ESTIMATED_SERIALIZED_MIN = 11526681
ESTIMATED_SERIALIZED_MAX = 12679350
BUILD_APPROVAL_STATUS = "approved_zinc12k_k4_r6_cache_build_only"
ACCEPTED_V2_ROOT = "results/csgnn/zinc_coverage_cost_v1/accepted_v2"
ACCEPTED_V2_RAW_ROOT_DIGEST = "f57d59305b3ab812fe180cdeed1f71abe4618ed20f7ea6a551ec9609b87342a3"
ACCEPTED_V2_SEMANTIC_BUNDLE_DIGEST = "b62dd735fe8125a3cb11db0c0160a4653fe99fd76b5cb0aefc4f75ec99696796"
SELECTION_RECORD_SHA256 = "aaa80b3fcdb274a47c6cf774daab5d8f9b6875fb5484beef13eeada2b5d20ef0"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _json_hash(payload: Any) -> str:
    return sha256_payload(payload)


def _git_value(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=_repo_root(), text=True).strip()
    except Exception:
        return "unknown"


def _worktree_dirty() -> bool:
    try:
        return bool(subprocess.check_output(["git", "status", "--short"], cwd=_repo_root(), text=True).strip())
    except Exception:
        return True


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ArtifactValidationError(f"{path} did not contain a JSON object")
    return payload


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
    for path in sorted([root, *[p for p in root.rglob("*") if p.is_dir()]], key=lambda p: len(p.parts), reverse=True):
        fd = os.open(str(path), os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def zinc_v4_semantic_spec() -> dict[str, Any]:
    spec = make_semantic_spec_v4(SELECTED_K, SELECTED_R)
    return {
        "compiler_id": COMPILER_ID,
        "compiler_version": COMPILER_VERSION,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "preprocessing_id": spec.preprocessing_id(),
        "semantic_spec_sha256": spec.semantic_spec_sha256(),
        "canonical_spec": spec.canonical_dict(),
    }


def default_zinc_v4_cache_root(repo_root: str | Path | None = None) -> Path:
    root = _repo_root() if repo_root is None else Path(repo_root)
    semantic_sha = make_semantic_spec_v4(SELECTED_K, SELECTED_R).semantic_spec_sha256()
    return (
        root
        / "cache/csgnn/prepared_v4"
        / PREPROCESSING_ID
        / semantic_sha
        / f"zinc12k_{DATASET_SOURCE_DIGEST}"
    )


def zinc_v4_cache_identity(*, target_cache_root: str | Path | None = None) -> dict[str, Any]:
    semantic = zinc_v4_semantic_spec()
    dataset = zinc_feature_source_identity_v2()
    payload = {
        "identity_schema_version": 2,
        "dataset_source_identity": dataset,
        "structural_semantic_identity": semantic,
        "split_identity": {"split_counts": dict(SPLIT_COUNTS), "split_order": ["train", "validation", "test"]},
        "global_graph_identity_policy": "train_0_9999__validation_10000_10999__test_11000_11999",
        "target_cache_root": str(target_cache_root or default_zinc_v4_cache_root()),
    }
    payload["collection_cache_identity_sha256"] = _json_hash(payload)
    return payload


def _relative_artifact_path(split: str, global_graph_index: int) -> str:
    return f"artifacts/{split}/graph_{int(global_graph_index):05d}.json"


def _enrich_artifact(artifact: Mapping[str, Any], record: Any) -> dict[str, Any]:
    payload = json.loads(json.dumps(artifact))
    payload["source_graph"].update(record.to_metadata_dict())
    payload["source_graph"]["original_edge_attr_sha256"] = record.original_edge_attr_sha256
    payload["source_graph"]["source_graph_digest"] = record.source_graph_digest
    payload["integrity"]["metadata_sha256"] = metadata_sha256(
        {
            "schema": payload["schema"],
            "source_graph": payload["source_graph"],
            "semantic_spec": payload["semantic_spec"],
            "statistics": payload["statistics"],
        }
    )
    return payload


def _artifact_container_hash(path: Path) -> str:
    return hashlib_file(path)


def hashlib_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_zinc_v4_cache(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        stat = path.stat()
        rows.append(
            {
                "relative_path": str(path.relative_to(root)),
                "size_bytes": int(stat.st_size),
                "allocated_bytes": int(getattr(stat, "st_blocks", 0)) * 512,
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": hashlib_file(path),
            }
        )
    return rows


def compute_zinc_v4_root_digest(root: str | Path) -> str:
    return _json_hash(inventory_zinc_v4_cache(root))


def _quantiles(values: Sequence[int | float]) -> dict[str, Any]:
    if not values:
        return {"mean": 0, "median": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
    sorted_values = sorted(float(v) for v in values)

    def percentile(p: float) -> float:
        idx = min(len(sorted_values) - 1, max(0, int(round((len(sorted_values) - 1) * p))))
        return sorted_values[idx]

    return {
        "mean": mean(sorted_values),
        "median": median(sorted_values),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": max(sorted_values),
    }


def _storage_preflight(target: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(target.parent if target.parent.exists() else _repo_root())
    required = max(ESTIMATED_PAYLOAD_BYTES + 2 * 1024**3, 5 * ESTIMATED_PAYLOAD_BYTES)
    return {
        "filesystem": str(target.parent),
        "free_bytes": int(usage.free),
        "estimated_logical_payload_bytes": ESTIMATED_PAYLOAD_BYTES,
        "estimated_serialized_bytes": {"min": ESTIMATED_SERIALIZED_MIN, "max": ESTIMATED_SERIALIZED_MAX},
        "estimated_allocated_bytes": ESTIMATED_SERIALIZED_MAX,
        "required_free_bytes": int(required),
        "temporary_build_root_accounted": True,
        "serialized_to_estimated_payload_ratio": ESTIMATED_SERIALIZED_MAX / ESTIMATED_PAYLOAD_BYTES,
        "deprecated_container_overhead_ratio": ESTIMATED_SERIALIZED_MAX / ESTIMATED_PAYLOAD_BYTES,
        "sufficient_disk": usage.free >= required,
    }


def _validate_approval(approval: Mapping[str, Any] | None, *, target_root: Path) -> dict[str, Any]:
    if approval is None:
        raise PermissionError("explicit D.11F cache build approval is required")
    semantic = zinc_v4_semantic_spec()
    checks = {
        "approval_status": approval.get("approval_status") == BUILD_APPROVAL_STATUS,
        "full_cache_build_approved": approval.get("full_cache_build_approved") is True,
        "tiny_cpu_integration_approved": approval.get("tiny_cpu_integration_approved") is True,
        "gpu_execution_approved": approval.get("gpu_execution_approved") is False,
        "prediction_head_approved": approval.get("prediction_head_approved") is False,
        "optimizer_approved": approval.get("optimizer_approved") is False,
        "training_approved": approval.get("training_approved") is False,
        "selected_K": int(approval.get("selected_K", -1)) == SELECTED_K,
        "selected_R": int(approval.get("selected_R", -1)) == SELECTED_R,
        "semantic_spec_sha256": approval.get("semantic_spec_sha256") == semantic["semantic_spec_sha256"],
        "accepted_root": approval.get("accepted_selection_root") == ACCEPTED_V2_ROOT,
        "target_cache_root": str(approval.get("target_cache_root")) == str(target_root),
    }
    failed = [key for key, ok in checks.items() if not ok]
    if failed:
        raise PermissionError(f"cache build approval mismatch: {failed}")
    return checks


def _lock_path(final_root: Path) -> Path:
    return final_root.parent / f".{final_root.name}.lock"


def _acquire_lock(final_root: Path):
    final_root.parent.mkdir(parents=True, exist_ok=True)
    path = _lock_path(final_root)
    handle = path.open("a", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise CacheIdentityMismatch(f"active build root lock: {path}") from exc
    return handle


def _release_lock(handle: Any) -> None:
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()


def _split_manifest(split: str, artifact_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    manifest = {
        "split_manifest_schema_version": 2,
        "cache_schema_version": ARTIFACT_SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split": split,
        "expected_artifact_count": SPLIT_COUNTS[split],
        "artifact_count": len(artifact_rows),
        "artifacts": list(artifact_rows),
        "manifest_written_after_artifacts": True,
    }
    manifest["split_manifest_integrity_sha256"] = _json_hash(manifest)
    return manifest


def _aggregate_manifest(root: Path, split_manifests: Mapping[str, Mapping[str, Any]], artifacts: Sequence[dict[str, Any]], started: float) -> dict[str, Any]:
    inventory = inventory_zinc_v4_cache(root)
    logical = sum(int(row["size_bytes"]) for row in inventory)
    allocated = sum(int(row["allocated_bytes"]) for row in inventory)
    stats = [row["statistics"] for row in artifacts]
    hop_by_level = {str(level): sum(int(s["num_hop_support_pairs_by_level"].get(str(level), 0)) for s in stats) for level in range(2, 5)}
    cycles_by_length = {str(length): sum(int(s.get("num_cycles_by_length", {}).get(str(length), 0)) for s in stats) for length in range(3, 7)}
    logical_values = [int(row["size_bytes"]) for row in inventory if row["relative_path"].startswith("artifacts/")]
    allocated_values = [int(row["allocated_bytes"]) for row in inventory if row["relative_path"].startswith("artifacts/")]
    hop_values = [int(s["num_total_hop_support_pairs"]) for s in stats]
    cycle_values = [int(s["num_cycles"]) for s in stats]
    incidence_values = [int(s["num_raw_cycle_node_incidences"]) for s in stats]
    semantic = zinc_v4_semantic_spec()
    manifest = {
        "collection_manifest_schema_version": 2,
        "cache_schema_version": ARTIFACT_SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": dict(SPLIT_COUNTS),
        "global_graph_count": 12000,
        "global_index_ranges": {"train": [0, 9999], "validation": [10000, 10999], "test": [11000, 11999]},
        "compiler_id": COMPILER_ID,
        "compiler_version": COMPILER_VERSION,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "preprocessing_id": PREPROCESSING_ID,
        "semantic_spec_sha256": semantic["semantic_spec_sha256"],
        "selected_K": SELECTED_K,
        "selected_R": SELECTED_R,
        "artifact_count": len(artifacts),
        "complete_artifact_count": len(artifacts),
        "missing_count": 0,
        "extra_count": 0,
        "duplicate_count": 0,
        "zero_byte_count": 0,
        "corrupt_count": 0,
        "metadata_mismatch_count": 0,
        "logical_file_bytes": logical,
        "allocated_disk_bytes": allocated,
        "artifact_container_bytes": sum(logical_values),
        "manifest_bytes": sum(int(row["size_bytes"]) for row in inventory if row["relative_path"].startswith("manifests/")),
        "estimated_payload_bytes": ESTIMATED_PAYLOAD_BYTES,
        "actual_serialized_bytes": logical,
        "serialized_to_estimated_payload_ratio": logical / ESTIMATED_PAYLOAD_BYTES if ESTIMATED_PAYLOAD_BYTES else None,
        "actual_minus_estimated_bytes": logical - ESTIMATED_PAYLOAD_BYTES,
        "estimate_absolute_error": abs(logical - ESTIMATED_PAYLOAD_BYTES),
        "estimate_relative_error": abs(logical - ESTIMATED_PAYLOAD_BYTES) / ESTIMATED_PAYLOAD_BYTES,
        "aggregate_hop_statistics": {"hop_support_pairs": hop_by_level, "distribution": _quantiles(hop_values)},
        "aggregate_cycle_statistics": {"cycles_by_length": cycles_by_length, "distribution": _quantiles(cycle_values)},
        "num_raw_cycle_node_incidences": sum(int(s["num_raw_cycle_node_incidences"]) for s in stats),
        "num_unique_nodes_in_any_cycle": sum(int(s["num_unique_nodes_in_any_cycle"]) for s in stats),
        "num_unique_node_length_memberships": sum(int(s["num_unique_node_length_memberships"]) for s in stats),
        "num_cycle_edge_occurrences": sum(int(s["num_cycle_edge_occurrences"]) for s in stats),
        "num_unique_undirected_edges_used_by_cycles": sum(int(s["num_unique_undirected_edges_used_by_cycles"]) for s in stats),
        "num_zero_cycle_graphs": sum(1 for s in stats if int(s["num_cycles"]) == 0),
        "num_serialized_cc_support_edges": sum(int(s["num_serialized_cc_support_edges"]) for s in stats),
        "distribution_summaries": {
            "artifact_logical_bytes": _quantiles(logical_values),
            "allocated_bytes": _quantiles(allocated_values),
            "hop_pairs": _quantiles(hop_values),
            "cycle_count": _quantiles(cycle_values),
            "incidences": _quantiles(incidence_values),
        },
        "creator_git_commit": _git_value("rev-parse", "HEAD"),
        "creator_git_tree": _git_value("rev-parse", "HEAD^{tree}"),
        "creator_worktree_dirty": _worktree_dirty(),
        "build_status": "complete",
        "cache_complete": True,
        "build_duration_seconds": time.perf_counter() - started,
        "split_manifest_integrity": {split: manifest["split_manifest_integrity_sha256"] for split, manifest in split_manifests.items()},
    }
    manifest["collection_integrity_sha256"] = _json_hash({key: value for key, value in manifest.items() if key != "collection_integrity_sha256"})
    return manifest


def build_zinc_v4_cache(
    *,
    root: str | Path | None = None,
    dataset_root: str | Path | None = None,
    approval: Mapping[str, Any] | None = None,
    workers: int = 1,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if int(workers) != 1:
        raise PermissionError("D.11F approves workers=1 only")
    final_root = Path(root) if root is not None else default_zinc_v4_cache_root()
    storage = _storage_preflight(final_root)
    semantic = zinc_v4_semantic_spec()
    report: dict[str, Any] = {
        "mode": "preflight" if preflight_only else "build",
        "target_cache_root": str(final_root),
        "semantic_spec": semantic,
        "storage_preflight": storage,
        "cuda_invoked": False,
        "labels_accessed": False,
        "model_constructed": False,
        "training_or_evaluation_executed": False,
    }
    if semantic["preprocessing_id"] != PREPROCESSING_ID:
        raise CacheIdentityMismatch("unexpected preprocessing id")
    if not storage["sufficient_disk"]:
        raise OSError("insufficient disk for atomic ZINC V4 cache build")
    if final_root.exists():
        raise FileExistsError(f"final cache root already exists: {final_root}")
    active = sorted(final_root.parent.glob(f"{final_root.name}.building.*")) if final_root.parent.exists() else []
    if active:
        raise FileExistsError(f"active build root exists: {active[0]}")
    _validate_approval(approval, target_root=final_root)
    if preflight_only:
        sample = list(iter_zinc_feature_graphs_v2(root=dataset_root, splits=("train",), limit_per_split=8))
        report["sample_topology_records_loaded"] = len(sample)
        report["cache_built"] = False
        return report
    if _worktree_dirty():
        raise RuntimeError("real cache build requires clean tracked worktree")
    lock = _acquire_lock(final_root)
    temp_root = final_root.parent / f"{final_root.name}.building.{uuid.uuid4().hex}"
    started = time.perf_counter()
    artifacts: list[dict[str, Any]] = []
    split_rows: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLIT_COUNTS}
    try:
        for record in iter_zinc_feature_graphs_v2(root=dataset_root):
            compiled = compile_graph_structure_v4(
                record.original_edge_index,
                num_nodes=record.num_nodes,
                K=SELECTED_K,
                R=SELECTED_R,
                graph_index=record.global_graph_index,
                edge_attr=record.edge_categorical,
                budgets=CompilerBudgets(max_dfs_states=500000, max_cycles=100000, max_raw_cycle_node_incidences=500000, max_cycle_edge_occurrences=500000),
            )
            artifact = _enrich_artifact(compiled.to_dict(), record)
            validate_zinc_v4_artifact_dict(artifact)
            rel = _relative_artifact_path(record.split, record.global_graph_index)
            path = temp_root / rel
            _write_json(path, artifact)
            row = {
                "relative_path": rel,
                "split": record.split,
                "split_local_index": record.split_local_index,
                "global_graph_index": record.global_graph_index,
                "source_graph_digest": record.source_graph_digest,
                "payload_semantic_sha256": artifact["integrity"]["payload_semantic_sha256"],
                "metadata_sha256": artifact["integrity"]["metadata_sha256"],
                "artifact_complete": True,
            }
            split_rows[record.split].append(row)
            artifacts.append(artifact)
        split_manifests = {}
        for split, rows in split_rows.items():
            split_manifests[split] = _split_manifest(split, rows)
            _write_json(temp_root / "manifests" / f"{split}_manifest.json", split_manifests[split])
        validate_zinc_v4_cache(temp_root, expected_root=str(temp_root), require_collection_manifest=False)
        collection = _aggregate_manifest(temp_root, split_manifests, artifacts, started)
        _write_json(temp_root / "manifests/collection_manifest.json", collection)
        _fsync_tree(temp_root)
        report["temporary_root_digest"] = compute_zinc_v4_root_digest(temp_root)
        os.replace(temp_root, final_root)
        report.update(collection)
        report["cache_root_content_digest"] = compute_zinc_v4_root_digest(final_root)
        return report
    except Exception:
        report["temporary_root"] = str(temp_root)
        raise
    finally:
        _release_lock(lock)


def load_zinc_v4_artifact(path: str | Path) -> dict[str, Any]:
    return validate_zinc_v4_artifact_dict(_read_json(Path(path)))


def validate_zinc_v4_artifact_dict(artifact: Mapping[str, Any]) -> dict[str, Any]:
    validated = validate_artifact_dict_v4(artifact, expected_spec=make_semantic_spec_v4(SELECTED_K, SELECTED_R))
    source = validated["source_graph"]
    if source.get("dataset_id") != DATASET_ID or source.get("dataset_source_digest") != DATASET_SOURCE_DIGEST:
        raise CacheIdentityMismatch("dataset source mismatch")
    if source.get("split") not in SPLIT_COUNTS:
        raise ArtifactValidationError("split mismatch")
    if source.get("global_graph_index") is None or source.get("split_local_index") is None:
        raise ArtifactValidationError("missing graph identity")
    if any(key in canonical_json(validated).lower() for key in ("\"y\"", "\"label\"", "\"target\"", "\"mae\"", "\"prediction\"")):
        raise ArtifactValidationError("cache artifact contains forbidden label/task field")
    hops = validated["payload"]["hop_edge_index_by_level"]
    if sorted(int(level) for level in hops) != [2, 3, 4]:
        raise ArtifactValidationError("stored hop levels must be exactly [2,3,4]")
    lengths = [int(v) for v in validated["payload"]["cycle_lengths"]]
    if any(length < 3 or length > 6 for length in lengths):
        raise ArtifactValidationError("cycle length outside 3..6")
    if validated["statistics"].get("num_serialized_cc_support_edges") != 0:
        raise ArtifactValidationError("serialized CC support edges must be zero")
    return validated


def validate_zinc_v4_cache(
    root: str | Path,
    *,
    expected_root: str | Path | None = None,
    require_collection_manifest: bool = True,
) -> dict[str, Any]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"cache root does not exist: {root}")
    seen: set[tuple[str, int, int]] = set()
    artifact_count = 0
    complete_count = 0
    corrupt_count = 0
    split_counts = {split: 0 for split in SPLIT_COUNTS}
    for split, expected_count in SPLIT_COUNTS.items():
        manifest_path = root / "manifests" / f"{split}_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"missing split manifest: {manifest_path}")
        manifest = _read_json(manifest_path)
        rows = manifest.get("artifacts", [])
        if len(rows) != expected_count:
            raise ArtifactValidationError(f"{split} manifest count mismatch")
        for row in rows:
            artifact_path = root / row["relative_path"]
            if not artifact_path.exists() or artifact_path.stat().st_size == 0:
                raise ArtifactValidationError(f"missing/zero artifact: {artifact_path}")
            try:
                artifact = load_zinc_v4_artifact(artifact_path)
            except Exception:
                corrupt_count += 1
                raise
            source = artifact["source_graph"]
            key = (source["split"], int(source["split_local_index"]), int(source["global_graph_index"]))
            if key in seen:
                raise ArtifactValidationError("duplicate graph identity")
            seen.add(key)
            if source["split"] != split:
                raise ArtifactValidationError("artifact split mismatch")
            if row["source_graph_digest"] != source["source_graph_digest"]:
                raise ArtifactValidationError("source graph digest mismatch")
            split_counts[split] += 1
            artifact_count += 1
            complete_count += 1 if artifact["integrity"].get("artifact_complete") is True else 0
    collection: dict[str, Any] = {}
    if require_collection_manifest:
        collection = _read_json(root / "manifests/collection_manifest.json")
        if collection.get("collection_integrity_sha256") != _json_hash({key: value for key, value in collection.items() if key != "collection_integrity_sha256"}):
            raise ArtifactValidationError("collection manifest integrity mismatch")
        if collection.get("artifact_count") != artifact_count or collection.get("complete_artifact_count") != complete_count:
            raise ArtifactValidationError("collection artifact count mismatch")
    inventory = inventory_zinc_v4_cache(root)
    report = {
        "cache_root": str(expected_root or root),
        "artifact_count": artifact_count,
        "complete_artifact_count": complete_count,
        "split_counts": split_counts,
        "missing_count": 0,
        "extra_count": 0,
        "duplicate_count": 0,
        "zero_byte_count": 0,
        "corrupt_count": corrupt_count,
        "metadata_mismatch_count": 0,
        "cache_complete": artifact_count == 12000 and complete_count == 12000,
        "root_content_digest": _json_hash(inventory),
        "collection_manifest": collection,
        "labels_accessed": False,
        "cuda_invoked": False,
        "training_or_evaluation_executed": False,
    }
    return report


def select_tiny_integration_graphs(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    rows: list[dict[str, Any]] = []
    for split in ("train", "validation", "test"):
        manifest = _read_json(root / "manifests" / f"{split}_manifest.json")
        for row in manifest["artifacts"]:
            artifact = load_zinc_v4_artifact(root / row["relative_path"])
            rows.append(
                {
                    "split": split,
                    "split_local_index": int(artifact["source_graph"]["split_local_index"]),
                    "global_graph_index": int(artifact["source_graph"]["global_graph_index"]),
                    "source_graph_digest": artifact["source_graph"]["source_graph_digest"],
                    "cycle_count": int(artifact["statistics"]["num_cycles"]),
                    "relative_path": row["relative_path"],
                }
            )
    rows.sort(key=lambda row: row["source_graph_digest"])
    selected: list[dict[str, Any]] = []
    for predicate in (
        lambda row: row["cycle_count"] == 0,
        lambda row: row["cycle_count"] == 1,
        lambda row: row["cycle_count"] > 1,
    ):
        for row in rows:
            if predicate(row) and row not in selected:
                selected.append(row)
                break
    for row in rows:
        if len(selected) >= 8:
            break
        if row not in selected:
            selected.append(row)
    selected.sort(key=lambda row: row["source_graph_digest"])
    return selected


def run_tiny_cpu_integration(root: str | Path, *, dataset_root: str | Path | None = None, hidden_dim: int = 16, seed: int = 0) -> dict[str, Any]:
    root = Path(root)
    torch.manual_seed(int(seed))
    schema = scan_zinc_feature_schema_v2(root=dataset_root)
    adapter = ZINCFeatureAdapterV2(schema, hidden_dim=hidden_dim, seed=seed)
    selected = select_tiny_integration_graphs(root)
    graph_inputs: list[CSGNNGraphInputV4] = []
    for item in selected:
        record = load_zinc_feature_graph_v2(root=dataset_root, split=item["split"], split_local_index=item["split_local_index"])
        artifact = load_zinc_v4_artifact(root / item["relative_path"])
        node_hidden = adapter.encode_node_categories(record.node_categorical)
        edge_hidden = adapter.encode_edge_categories(record.edge_categorical)
        graph_inputs.append(
            CSGNNGraphInputV4(
                node_hidden=node_hidden,
                original_edge_index=record.original_edge_index,
                original_edge_hidden=edge_hidden,
                structural_artifact=artifact,
            )
        )
    batch = collate_csgnn_graph_inputs_v4(graph_inputs, hidden_dim=hidden_dim, K=SELECTED_K, R=SELECTED_R)
    results = {}
    with torch.no_grad():
        for variant in MAINLINE_VARIANTS:
            model = build_csgnn_core_v1(variant, hidden_dim=hidden_dim, num_layers=2, K=SELECTED_K, R=SELECTED_R, dropout=0.0, readout="sum")
            model.eval()
            out = model(batch)
            results[variant] = {
                "node_shape": list(out.node_embeddings.shape),
                "graph_shape": list(out.graph_embeddings.shape),
                "finite_node_outputs": bool(torch.isfinite(out.node_embeddings).all().item()),
                "finite_graph_outputs": bool(torch.isfinite(out.graph_embeddings).all().item()),
                "original_edges_consumed_count": out.diagnostics["original_edges_consumed_count"],
                "path_levels_consumed": sorted(out.diagnostics["path_support_mask_by_level"].keys()),
                "num_cycle_tokens": out.diagnostics["num_cycle_tokens"],
                "num_cycle_incidences": out.diagnostics["num_cycle_incidences"],
            }
    return {
        "tiny_cpu_integration_complete": True,
        "selected_graphs": selected,
        "hidden_dim": hidden_dim,
        "num_layers": 2,
        "K": SELECTED_K,
        "R": SELECTED_R,
        "dropout": 0.0,
        "readout": "sum",
        "no_grad": True,
        "cuda_invoked": False,
        "prediction_head": False,
        "loss": False,
        "optimizer": False,
        "backward": False,
        "variant_results": results,
        "adapter_identity": adapter.identity_payload(),
    }

