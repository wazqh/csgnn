from __future__ import annotations

import fcntl
import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .structural_compiler_v4 import (
    ARTIFACT_SCHEMA_VERSION,
    COMPILER_ID,
    COMPILER_VERSION,
    ArtifactValidationError,
    CacheIdentityMismatch,
    CompilerBudgets,
    StructuralArtifactV4,
    StructuralCompilerV4Spec,
    bidirected_edges,
    canonical_json,
    compile_graph_structure_v4,
    make_semantic_spec_v4,
    metadata_sha256,
    named_graph_fixture,
    sha256_payload,
    validate_artifact_dict_v4,
)


ALLOWED_D11B_CACHE_SCOPES = {"synthetic_fixture", "bounded_unit_fixture"}
DISALLOWED_CACHE_SCOPES = {"full_dataset", "training_dataset", "production"}
MANIFEST_NAME = "manifest.json"
LOCK_NAME = "build.lock"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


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


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def _write_json_atomic(path: Path, payload: Mapping[str, Any], *, fail_before_replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True, default=_json_default))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if fail_before_replace:
            raise RuntimeError("injected atomic write failure before replace")
        os.replace(tmp, path)
        dir_fd = os.open(str(path.parent), os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if tmp.exists():
            tmp.unlink()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ArtifactValidationError(f"{path} did not contain a JSON object")
    return payload


def write_v4_artifact_atomic(
    artifact: StructuralArtifactV4 | Mapping[str, Any],
    path: str | Path,
    *,
    fail_before_replace: bool = False,
) -> None:
    payload = artifact.to_dict() if isinstance(artifact, StructuralArtifactV4) else dict(artifact)
    validate_artifact_dict_v4(payload)
    _write_json_atomic(Path(path), payload, fail_before_replace=fail_before_replace)


def validate_v4_artifact(path: str | Path, expected_spec: StructuralCompilerV4Spec | None = None) -> dict[str, Any]:
    artifact = _read_json(Path(path))
    return validate_artifact_dict_v4(artifact, expected_spec=expected_spec)


def load_v4_artifact(path: str | Path, expected_spec: StructuralCompilerV4Spec | None = None) -> StructuralArtifactV4:
    return StructuralArtifactV4.from_dict(validate_v4_artifact(path, expected_spec=expected_spec))


def _artifact_name(graph_index: int | str) -> str:
    return f"graph_{graph_index}.json"


def _acquire_exact_root_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / LOCK_NAME
    handle = lock_path.open("a", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise CacheIdentityMismatch(f"active exact-root builder lock: {lock_path}") from exc
    return handle


def _release_lock(handle) -> None:
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()


def _aggregate(values: Sequence[dict[str, Any]]) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "num_graphs": len(values),
        "num_cycles": sum(int(v["statistics"]["num_cycles"]) for v in values),
        "num_raw_cycle_node_incidences": sum(int(v["statistics"]["num_raw_cycle_node_incidences"]) for v in values),
        "num_total_hop_support_pairs": sum(int(v["statistics"]["num_total_hop_support_pairs"]) for v in values),
    }
    telemetry = {
        "num_dfs_states": sum(int(v["telemetry"]["num_dfs_states"]) for v in values),
        "num_bfs_queue_pops": sum(int(v["telemetry"]["num_bfs_queue_pops"]) for v in values),
        "estimated_payload_bytes": sum(int(v["telemetry"]["estimated_payload_bytes"]) for v in values),
    }
    return {"aggregate_semantic_statistics": stats, "aggregate_telemetry": telemetry}


def _manifest_integrity(payload: Mapping[str, Any]) -> str:
    clean = dict(payload)
    clean.pop("manifest_integrity_sha256", None)
    return sha256_payload(clean)


def _build_manifest(
    *,
    root: Path,
    spec: StructuralCompilerV4Spec,
    cache_scope: str,
    graph_indices: Sequence[int | str],
    artifacts: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    aggregate = _aggregate(artifacts)
    manifest: dict[str, Any] = {
        "cache_schema_version": ARTIFACT_SCHEMA_VERSION,
        "compiler_id": COMPILER_ID,
        "compiler_version": COMPILER_VERSION,
        "preprocessing_id": spec.preprocessing_id(),
        "semantic_spec_sha256": spec.semantic_spec_sha256(),
        "cache_scope": cache_scope,
        "expected_graph_count": len(graph_indices),
        "artifact_count": len(artifacts),
        "graph_indices": list(graph_indices),
        "graph_indices_sha256": sha256_payload(list(graph_indices)),
        "build_status": "complete",
        "cache_complete": True,
        "created_git_commit": _git_value("rev-parse", "HEAD"),
        "created_git_tree": _git_value("rev-parse", "HEAD^{tree}"),
        "created_worktree_dirty": _worktree_dirty(),
        "artifact_files": [_artifact_name(index) for index in graph_indices],
        **aggregate,
    }
    manifest["manifest_integrity_sha256"] = _manifest_integrity(manifest)
    return manifest


def _validate_cache_scope(cache_scope: str) -> None:
    if cache_scope in DISALLOWED_CACHE_SCOPES:
        raise CacheIdentityMismatch(f"cache scope {cache_scope!r} is disallowed in D.11B")
    if cache_scope not in ALLOWED_D11B_CACHE_SCOPES:
        raise CacheIdentityMismatch(f"cache scope {cache_scope!r} is not approved")


def build_v4_fixture_cache(
    graphs: Sequence[tuple[int, Any]],
    root: str | Path,
    *,
    K: int,
    R: int,
    cache_scope: str,
    allow_build: bool = False,
    budgets: CompilerBudgets | None = None,
) -> dict[str, Any]:
    if not allow_build:
        raise PermissionError("V4 fixture cache build requires allow_build=True")
    _validate_cache_scope(cache_scope)
    root = Path(root)
    spec = make_semantic_spec_v4(K, R)
    lock_handle = _acquire_exact_root_lock(root)
    artifacts: list[dict[str, Any]] = []
    graph_indices: list[int | str] = []
    try:
        for graph_index, edge_index in graphs:
            artifact = compile_graph_structure_v4(edge_index, num_nodes=None, K=K, R=R, graph_index=graph_index, budgets=budgets)
            artifact_path = root / _artifact_name(graph_index)
            write_v4_artifact_atomic(artifact, artifact_path)
            artifacts.append(artifact.to_dict())
            graph_indices.append(graph_index)
        manifest = _build_manifest(root=root, spec=spec, cache_scope=cache_scope, graph_indices=graph_indices, artifacts=artifacts)
        _write_json_atomic(root / MANIFEST_NAME, manifest)
        return manifest
    except Exception:
        for path in root.glob(".graph_*.tmp"):
            path.unlink(missing_ok=True)
        raise
    finally:
        _release_lock(lock_handle)


def validate_v4_fixture_cache(
    root: str | Path,
    *,
    expected_spec: StructuralCompilerV4Spec,
    cache_scope: str,
) -> dict[str, Any]:
    _validate_cache_scope(cache_scope)
    root = Path(root)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.exists():
        raise ArtifactValidationError("missing V4 fixture cache manifest")
    manifest = _read_json(manifest_path)
    if manifest.get("cache_schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ArtifactValidationError("cache schema is not V4")
    if manifest.get("semantic_spec_sha256") != expected_spec.semantic_spec_sha256():
        raise CacheIdentityMismatch("fixture cache semantic spec mismatch")
    if manifest.get("cache_scope") != cache_scope:
        raise CacheIdentityMismatch("fixture cache scope mismatch")
    if manifest.get("cache_complete") is not True or manifest.get("build_status") != "complete":
        raise ArtifactValidationError("fixture cache is incomplete")
    if manifest.get("manifest_integrity_sha256") != _manifest_integrity(manifest):
        raise ArtifactValidationError("manifest integrity mismatch")
    files = manifest.get("artifact_files", [])
    if len(files) != int(manifest.get("expected_graph_count", -1)):
        raise ArtifactValidationError("manifest artifact count mismatch")
    for file_name in files:
        validate_v4_artifact(root / file_name, expected_spec=expected_spec)
    return manifest


def load_v4_fixture_cache(
    root: str | Path,
    *,
    expected_spec: StructuralCompilerV4Spec,
    cache_scope: str,
) -> list[StructuralArtifactV4]:
    manifest = validate_v4_fixture_cache(root, expected_spec=expected_spec, cache_scope=cache_scope)
    return [load_v4_artifact(Path(root) / file_name, expected_spec=expected_spec) for file_name in manifest["artifact_files"]]


def fixture_graphs_for_cache() -> list[tuple[int, list[tuple[int, int]]]]:
    fixtures = ["isolated_node", "single_edge", "triangle_C3", "square_C4"]
    return [(idx, bidirected_edges(named_graph_fixture(name)[1])) for idx, name in enumerate(fixtures)]
