from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from .structural_compiler_v4 import canonical_cycle, normalize_topology_v4


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL_PATH = REPO_ROOT / "configs" / "csgnn_tu_cycle_pilot_v1.yaml"
CACHE_SCHEMA_VERSION = 1
ARTIFACT_SCHEMA_VERSION = 1
ALGORITHM_VERSION = "networkx_bounded_undirected_cycle_generators_canonical_v1"
CANONICALIZATION = "lexicographically_minimum_rotation_over_both_orientations"
CycleMode = Literal["none", "chordless", "all"]
VALID_CYCLE_MODES: tuple[CycleMode, ...] = ("none", "chordless", "all")


class TUCyclePilotError(RuntimeError):
    pass


class ResourceLimitReached(TUCyclePilotError):
    def __init__(
        self,
        resource_name: str,
        observed: int | float,
        limit: int | float,
        *,
        partial_graph: Mapping[str, Any] | None = None,
    ):
        super().__init__(
            f"{resource_name} limit reached: observed={observed} limit={limit}"
        )
        self.resource_name = resource_name
        self.observed = observed
        self.limit = limit
        self.partial_graph = (
            dict(partial_graph) if partial_graph is not None else None
        )


@dataclass(frozen=True)
class ResourceLimits:
    max_wall_seconds: float
    max_peak_rss_bytes: int
    max_serialized_cache_bytes: int
    mem_available_bytes_at_start: int
    disk_available_bytes_at_start: int


@dataclass(frozen=True)
class GraphInput:
    graph_index: int
    num_nodes: int
    edge_index: Any


@dataclass(frozen=True)
class EnumerationResult:
    cycles: tuple[tuple[int, ...], ...]
    cycle_occurrences: int
    node_cycle_incidences: int
    enumeration_candidates: int
    wall_time_seconds: float
    simple_undirected_topology_sha256: str
    original_edge_index_sha256: str
    num_nodes: int
    simple_undirected_edge_count: int


def canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def sha256_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None and Path(temporary_name).exists():
            Path(temporary_name).unlink()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_bytes(path, (canonical_json(payload) + "\n").encode("utf-8"))


def _append_event(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_json(payload)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(line, flush=True)


def _git_value(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def source_state() -> dict[str, Any]:
    status = _git_value("status", "--short")
    return {
        "branch": _git_value("branch", "--show-current"),
        "commit": _git_value("rev-parse", "HEAD"),
        "tree": _git_value("rev-parse", "HEAD^{tree}"),
        "worktree_dirty": bool(status),
        "core_source_path": "codes/csgnn/tu_cycle_pilot_v1.py",
        "core_source_sha256": sha256_file(__file__),
    }


def read_mem_available_bytes() -> int:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        raise TUCyclePilotError("/proc/meminfo is required for the RAM gate")
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise TUCyclePilotError("MemAvailable is absent from /proc/meminfo")


def peak_rss_bytes() -> int:
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    observed = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return observed if sys.platform == "darwin" else observed * 1024


def load_protocol(path: str | Path = DEFAULT_PROTOCOL_PATH) -> dict[str, Any]:
    import yaml

    protocol_path = Path(path)
    payload = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("TU cycle pilot protocol must be a mapping")
    validate_protocol(payload)
    return payload


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    failures: list[str] = []
    schema = protocol.get("schema", {})
    if schema.get("name") != "csgnn_tu_cycle_pilot" or schema.get("version") != 1:
        failures.append("schema")
    stage0 = protocol.get("stage0", {})
    if tuple(stage0.get("datasets", ())) != ("IMDB-BINARY", "IMDB-MULTI"):
        failures.append("stage0.datasets")
    if tuple(stage0.get("cycle_modes", ())) != ("chordless", "all"):
        failures.append("stage0.cycle_modes")
    if int(stage0.get("max_cycle_length", -1)) != 6:
        failures.append("stage0.max_cycle_length")
    if int(stage0.get("profile_graph_count", -1)) != 100:
        failures.append("stage0.profile_graph_count")
    if (
        stage0.get("profile_selection")
        != "fixed_seed_uniform_plus_structural_extremes"
    ):
        failures.append("stage0.profile_selection")
    resources = protocol.get("resource_limits", {})
    if float(resources.get("maximum_wall_seconds_per_dataset_mode", -1)) != 21600:
        failures.append("resource_limits.maximum_wall_seconds_per_dataset_mode")
    fraction = float(resources.get("maximum_fraction_of_mem_available", -1))
    if not 0.0 < fraction <= 0.8:
        failures.append("resource_limits.maximum_fraction_of_mem_available")
    if int(resources.get("maximum_peak_rss_bytes", -1)) != 6 * 2**30:
        failures.append("resource_limits.maximum_peak_rss_bytes")
    if int(resources.get("maximum_cache_bytes_per_dataset_mode", -1)) != 100 * 2**30:
        failures.append("resource_limits.maximum_cache_bytes_per_dataset_mode")
    disk_fraction = float(resources.get("maximum_fraction_of_disk_available", -1))
    if not 0.0 < disk_fraction <= 0.1:
        failures.append("resource_limits.maximum_fraction_of_disk_available")
    safety = protocol.get("safety", {})
    for field in ("training_allowed", "cuda_allowed", "automatic_stage1_allowed"):
        if safety.get(field) is not False:
            failures.append(f"safety.{field}")
    paths = protocol.get("paths", {})
    for field in ("dataset_root", "cache_root", "result_root"):
        value = paths.get(field)
        if not isinstance(value, str) or not value:
            failures.append(f"paths.{field}")
    if failures:
        raise ValueError("invalid TU cycle pilot protocol: " + ",".join(failures))


def resolve_resource_limits(
    protocol: Mapping[str, Any],
    *,
    cache_parent: str | Path,
) -> ResourceLimits:
    resources = protocol["resource_limits"]
    mem_available = read_mem_available_bytes()
    Path(cache_parent).mkdir(parents=True, exist_ok=True)
    disk_available = shutil.disk_usage(Path(cache_parent)).free
    rss_limit = int(
        mem_available * float(resources["maximum_fraction_of_mem_available"])
    )
    disk_fraction_limit = int(
        disk_available * float(resources["maximum_fraction_of_disk_available"])
    )
    fixed_rss_limit = int(resources["maximum_peak_rss_bytes"])
    fixed_cache_limit = int(
        resources["maximum_cache_bytes_per_dataset_mode"]
    )
    if fixed_rss_limit > rss_limit:
        raise TUCyclePilotError(
            "insufficient launch memory: the fixed 6 GiB process-RSS cap "
            "would exceed 80% of current MemAvailable"
        )
    if fixed_cache_limit > disk_fraction_limit:
        raise TUCyclePilotError(
            "insufficient launch disk: the fixed 100 GiB cache cap would "
            "exceed 10% of current available disk"
        )
    return ResourceLimits(
        max_wall_seconds=float(
            resources["maximum_wall_seconds_per_dataset_mode"]
        ),
        max_peak_rss_bytes=fixed_rss_limit,
        max_serialized_cache_bytes=fixed_cache_limit,
        mem_available_bytes_at_start=mem_available,
        disk_available_bytes_at_start=disk_available,
    )


def deterministic_profile_indices(
    dataset_size: int,
    sample_size: int,
    seed: int,
    *,
    required_indices: Sequence[int] = (),
) -> tuple[int, ...]:
    dataset_size = int(dataset_size)
    sample_size = int(sample_size)
    if dataset_size < 1:
        raise ValueError("dataset_size must be positive")
    if sample_size < 1 or sample_size > dataset_size:
        raise ValueError("sample_size must be in [1, dataset_size]")
    required = tuple(sorted(set(int(index) for index in required_indices)))
    if any(index < 0 or index >= dataset_size for index in required):
        raise ValueError("required profile index is outside the dataset")
    if len(required) > sample_size:
        raise ValueError("required profile indices exceed sample_size")
    required_set = set(required)
    remaining = [
        index for index in range(dataset_size) if index not in required_set
    ]
    sampled = random.Random(int(seed)).sample(
        remaining,
        sample_size - len(required),
    )
    return tuple(sorted((*required, *sampled)))


def enumerate_bounded_cycles_v1(
    edge_index: Any,
    *,
    num_nodes: int,
    cycle_mode: CycleMode,
    max_cycle_length: int,
    deadline_monotonic: float | None = None,
    max_peak_rss_bytes: int | None = None,
    resource_check_interval: int = 1024,
) -> EnumerationResult:
    import networkx as nx

    if cycle_mode not in VALID_CYCLE_MODES:
        raise ValueError(f"unknown cycle_mode: {cycle_mode}")
    if int(max_cycle_length) < 3:
        raise ValueError("max_cycle_length must be at least three")
    if int(resource_check_interval) < 1:
        raise ValueError("resource_check_interval must be positive")
    started = time.perf_counter()
    topology = normalize_topology_v4(edge_index, num_nodes=int(num_nodes))
    cycles: set[tuple[int, ...]] = set()
    enumeration_candidates = 0

    def partial_graph() -> dict[str, Any]:
        return {
            "cycle_occurrences_enumerated": len(cycles),
            "node_cycle_incidences_enumerated": sum(
                len(cycle) for cycle in cycles
            ),
            "enumeration_candidates_seen": enumeration_candidates,
            "enumeration_wall_time_seconds": time.perf_counter() - started,
        }

    def check_limits() -> None:
        if deadline_monotonic is not None and time.perf_counter() >= deadline_monotonic:
            raise ResourceLimitReached(
                "maximum_wall_seconds_per_dataset_mode",
                time.perf_counter() - started,
                max(0.0, deadline_monotonic - started),
                partial_graph=partial_graph(),
            )
        if max_peak_rss_bytes is not None:
            observed_rss = peak_rss_bytes()
            if observed_rss > int(max_peak_rss_bytes):
                raise ResourceLimitReached(
                    "maximum_peak_rss_bytes",
                    observed_rss,
                    int(max_peak_rss_bytes),
                    partial_graph=partial_graph(),
                )

    check_limits()
    if cycle_mode != "none":
        graph = nx.Graph()
        graph.add_nodes_from(range(topology.num_nodes))
        graph.add_edges_from(topology.undirected_edge_pairs)
        if cycle_mode == "chordless":
            generated = nx.chordless_cycles(
                graph,
                length_bound=int(max_cycle_length),
            )
        else:
            generated = nx.simple_cycles(
                graph,
                length_bound=int(max_cycle_length),
            )
        for raw_cycle in generated:
            if len(raw_cycle) < 3:
                continue
            enumeration_candidates += 1
            if enumeration_candidates % int(resource_check_interval) == 0:
                check_limits()
            cycles.add(canonical_cycle(raw_cycle))
    check_limits()
    ordered = tuple(sorted(cycles, key=lambda cycle: (len(cycle), cycle)))
    incidences = sum(len(cycle) for cycle in ordered)
    return EnumerationResult(
        cycles=ordered,
        cycle_occurrences=len(ordered),
        node_cycle_incidences=incidences,
        enumeration_candidates=enumeration_candidates,
        wall_time_seconds=time.perf_counter() - started,
        simple_undirected_topology_sha256=(
            topology.simple_undirected_topology_sha256
        ),
        original_edge_index_sha256=topology.original_edge_index_sha256,
        num_nodes=topology.num_nodes,
        simple_undirected_edge_count=topology.simple_undirected_edge_count,
    )


def file_manifest(root: str | Path) -> dict[str, Any]:
    root_path = Path(root)
    entries: list[dict[str, Any]] = []
    if root_path.exists():
        for path in sorted(item for item in root_path.rglob("*") if item.is_file()):
            entries.append(
                {
                    "path": path.relative_to(root_path).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    payload = {
        "root": root_path.as_posix(),
        "files": entries,
    }
    payload["collection_sha256"] = sha256_payload(entries)
    return payload


def _artifact_payload(
    *,
    dataset: str,
    cycle_mode: CycleMode,
    max_cycle_length: int,
    request_identity_sha256: str,
    graph: GraphInput,
    result: EnumerationResult,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "algorithm": ALGORITHM_VERSION,
        "canonicalization": CANONICALIZATION,
        "dataset": dataset,
        "graph_index": int(graph.graph_index),
        "num_nodes": int(result.num_nodes),
        "simple_undirected_edge_count": int(
            result.simple_undirected_edge_count
        ),
        "original_edge_index_sha256": result.original_edge_index_sha256,
        "simple_undirected_topology_sha256": (
            result.simple_undirected_topology_sha256
        ),
        "request_identity_sha256": request_identity_sha256,
        "cycle_mode": cycle_mode,
        "max_cycle_length": int(max_cycle_length),
        "rotation_deduplicated": True,
        "reversal_deduplicated": True,
        "unbounded_cycle_enumeration": False,
        "silent_truncation": False,
        "cycles": [list(cycle) for cycle in result.cycles],
        "cycle_occurrences": int(result.cycle_occurrences),
        "node_cycle_incidences": int(result.node_cycle_incidences),
    }
    payload["artifact_identity_sha256"] = sha256_payload(payload)
    return payload


def _request_payload(
    *,
    protocol_sha256: str,
    dataset_source_digest: str,
    dataset: str,
    dataset_size: int,
    selected_graph_indices: Sequence[int],
    cycle_mode: CycleMode,
    max_cycle_length: int,
    scope: str,
) -> dict[str, Any]:
    import networkx as nx

    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "algorithm": ALGORITHM_VERSION,
        "networkx_version": nx.__version__,
        "canonicalization": CANONICALIZATION,
        "protocol_sha256": protocol_sha256,
        "dataset_source_digest": dataset_source_digest,
        "dataset": dataset,
        "dataset_size": int(dataset_size),
        "selected_graph_indices": [int(index) for index in selected_graph_indices],
        "cycle_mode": cycle_mode,
        "max_cycle_length": int(max_cycle_length),
        "scope": scope,
        "labels_used": False,
        "node_features_used_for_enumeration": False,
        "edge_features_used_for_enumeration": False,
    }


def _progress_payload(
    *,
    status: str,
    request: Mapping[str, Any],
    request_identity_sha256: str,
    entries: Sequence[Mapping[str, Any]],
    wall_time_seconds: float,
    peak_rss: int,
    serialized_bytes: int,
    limits: ResourceLimits,
    stop: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "status": status,
        "request": dict(request),
        "request_identity_sha256": request_identity_sha256,
        "graphs_processed": len(entries),
        "entries": list(entries),
        "preprocessing_wall_time_seconds": float(wall_time_seconds),
        "preprocessing_peak_rss_bytes": int(peak_rss),
        "serialized_cache_size_bytes": int(serialized_bytes),
        "resource_limits": asdict(limits),
        "stop": dict(stop) if stop is not None else None,
    }
    payload["progress_identity_sha256"] = sha256_payload(payload)
    return payload


def _validate_resume_entries(
    cache_root: Path,
    selected_indices: Sequence[int],
    entries: Sequence[Mapping[str, Any]],
) -> None:
    completed_indices = tuple(int(entry["graph_index"]) for entry in entries)
    if completed_indices != tuple(int(index) for index in selected_indices[: len(entries)]):
        raise TUCyclePilotError("progress entries are not an exact selected-index prefix")
    for entry in entries:
        path = cache_root / str(entry["artifact_path"])
        if not path.is_file() or sha256_file(path) != entry["artifact_file_sha256"]:
            raise TUCyclePilotError(f"resume artifact mismatch: {path}")


def validate_complete_cache(
    cache_root: str | Path,
    *,
    expected_request_identity: str | None = None,
    verify_artifacts: bool = True,
) -> dict[str, Any]:
    root = Path(cache_root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    if manifest.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
        failures.append("cache_schema_version")
    if manifest.get("status") != "complete":
        failures.append("status")
    if expected_request_identity is not None and (
        manifest.get("request_identity_sha256") != expected_request_identity
    ):
        failures.append("request_identity_sha256")
    entries = manifest.get("entries", [])
    if int(manifest.get("graphs_processed", -1)) != len(entries):
        failures.append("graphs_processed")
    if verify_artifacts:
        for entry in entries:
            path = root / str(entry.get("artifact_path", ""))
            if not path.is_file():
                failures.append(f"missing:{path.name}")
            elif sha256_file(path) != entry.get("artifact_file_sha256"):
                failures.append(f"sha256:{path.name}")
    identity = manifest.pop("manifest_identity_sha256", None)
    if identity != sha256_payload(manifest):
        failures.append("manifest_identity_sha256")
    manifest["manifest_identity_sha256"] = identity
    if failures:
        raise TUCyclePilotError("invalid TU cycle cache: " + ",".join(failures))
    return manifest


def build_cycle_cache(
    *,
    dataset: str,
    dataset_size: int,
    selected_graph_indices: Sequence[int],
    graph_loader: Callable[[int], GraphInput],
    dataset_source_manifest: Mapping[str, Any],
    cycle_mode: CycleMode,
    max_cycle_length: int,
    scope: str,
    cache_root: str | Path,
    protocol_sha256: str,
    limits: ResourceLimits,
    resume: bool = False,
) -> dict[str, Any]:
    if cycle_mode not in VALID_CYCLE_MODES:
        raise ValueError(f"unknown cycle_mode: {cycle_mode}")
    selected = tuple(int(index) for index in selected_graph_indices)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("selected_graph_indices must be nonempty and unique")
    if any(index < 0 or index >= int(dataset_size) for index in selected):
        raise ValueError("selected graph index is outside the dataset")
    source_digest = str(dataset_source_manifest.get("collection_sha256", ""))
    if len(source_digest) != 64:
        raise ValueError("dataset source manifest requires collection_sha256")
    request = _request_payload(
        protocol_sha256=protocol_sha256,
        dataset_source_digest=source_digest,
        dataset=dataset,
        dataset_size=dataset_size,
        selected_graph_indices=selected,
        cycle_mode=cycle_mode,
        max_cycle_length=max_cycle_length,
        scope=scope,
    )
    request_identity = sha256_payload(request)
    root = Path(cache_root)
    manifest_path = root / "manifest.json"
    progress_path = root / "progress.json"
    event_path = root / "events.jsonl"
    artifact_root = root / "graphs"

    if manifest_path.is_file():
        report = validate_complete_cache(
            root,
            expected_request_identity=request_identity,
        )
        return {**report, "cache_reused_read_only": True}
    if root.exists() and not progress_path.is_file():
        raise TUCyclePilotError(
            f"cache root exists without progress or completion manifest: {root}"
        )
    if root.exists() and not resume:
        raise TUCyclePilotError(
            f"partial cache exists; pass resume=True to continue: {root}"
        )
    if not root.exists():
        root.mkdir(parents=True, exist_ok=False)
        artifact_root.mkdir(parents=True, exist_ok=False)

    entries: list[dict[str, Any]] = []
    previous_wall = 0.0
    previous_peak_rss = peak_rss_bytes()
    serialized_bytes = 0
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("request_identity_sha256") != request_identity:
            raise TUCyclePilotError("partial cache request identity mismatch")
        entries = [dict(entry) for entry in progress.get("entries", [])]
        _validate_resume_entries(root, selected, entries)
        previous_wall = float(progress.get("preprocessing_wall_time_seconds", 0.0))
        previous_peak_rss = int(
            progress.get("preprocessing_peak_rss_bytes", previous_peak_rss)
        )
        serialized_bytes = int(
            progress.get("serialized_cache_size_bytes", 0)
        )

    remaining_seconds = float(limits.max_wall_seconds) - previous_wall
    if remaining_seconds <= 0:
        stop = {
            "resource_name": "maximum_wall_seconds_per_dataset_mode",
            "observed": previous_wall,
            "limit": limits.max_wall_seconds,
        }
        progress = _progress_payload(
            status="stopped_resource_limit",
            request=request,
            request_identity_sha256=request_identity,
            entries=entries,
            wall_time_seconds=previous_wall,
            peak_rss=previous_peak_rss,
            serialized_bytes=serialized_bytes,
            limits=limits,
            stop=stop,
        )
        atomic_write_json(progress_path, progress)
        return progress

    invocation_started = time.perf_counter()
    deadline = invocation_started + remaining_seconds
    source = source_state()
    current_graph_index: int | None = None
    try:
        for graph_index in selected[len(entries) :]:
            current_graph_index = graph_index
            graph = graph_loader(graph_index)
            if int(graph.graph_index) != graph_index:
                raise TUCyclePilotError("graph loader returned the wrong graph index")
            result = enumerate_bounded_cycles_v1(
                graph.edge_index,
                num_nodes=graph.num_nodes,
                cycle_mode=cycle_mode,
                max_cycle_length=max_cycle_length,
                deadline_monotonic=deadline,
                max_peak_rss_bytes=limits.max_peak_rss_bytes,
            )
            artifact = _artifact_payload(
                dataset=dataset,
                cycle_mode=cycle_mode,
                max_cycle_length=max_cycle_length,
                request_identity_sha256=request_identity,
                graph=graph,
                result=result,
            )
            artifact_bytes = (canonical_json(artifact) + "\n").encode("utf-8")
            projected_serialized = serialized_bytes + len(artifact_bytes)
            if projected_serialized > int(limits.max_serialized_cache_bytes):
                raise ResourceLimitReached(
                    "maximum_serialized_cache_bytes",
                    projected_serialized,
                    int(limits.max_serialized_cache_bytes),
                    partial_graph={
                        "cycle_occurrences_enumerated": (
                            result.cycle_occurrences
                        ),
                        "node_cycle_incidences_enumerated": (
                            result.node_cycle_incidences
                        ),
                        "enumeration_candidates_seen": (
                            result.enumeration_candidates
                        ),
                        "enumeration_wall_time_seconds": (
                            result.wall_time_seconds
                        ),
                    },
                )
            relative_path = Path("graphs") / f"graph_{graph_index:06d}.json"
            artifact_path = root / relative_path
            _atomic_write_bytes(artifact_path, artifact_bytes)
            entry = {
                "graph_index": graph_index,
                "artifact_path": relative_path.as_posix(),
                "artifact_file_sha256": sha256_file(artifact_path),
                "artifact_identity_sha256": artifact[
                    "artifact_identity_sha256"
                ],
                "simple_undirected_topology_sha256": (
                    result.simple_undirected_topology_sha256
                ),
                "num_nodes": result.num_nodes,
                "simple_undirected_edge_count": (
                    result.simple_undirected_edge_count
                ),
                "cycle_occurrences": result.cycle_occurrences,
                "node_cycle_incidences": result.node_cycle_incidences,
                "enumeration_wall_time_seconds": result.wall_time_seconds,
                "enumeration_candidates": result.enumeration_candidates,
                "serialized_artifact_bytes": len(artifact_bytes),
            }
            entries.append(entry)
            serialized_bytes = projected_serialized
            wall = previous_wall + time.perf_counter() - invocation_started
            observed_peak = max(previous_peak_rss, peak_rss_bytes())
            progress = _progress_payload(
                status="running",
                request=request,
                request_identity_sha256=request_identity,
                entries=entries,
                wall_time_seconds=wall,
                peak_rss=observed_peak,
                serialized_bytes=serialized_bytes,
                limits=limits,
            )
            atomic_write_json(progress_path, progress)
            _append_event(
                event_path,
                {
                    "event": "tu_cycle_cache_progress",
                    "dataset": dataset,
                    "cycle_mode": cycle_mode,
                    "scope": scope,
                    "graphs_processed": len(entries),
                    "graphs_requested": len(selected),
                    "latest_graph_index": graph_index,
                    "cycle_occurrences_complete": sum(
                        int(item["cycle_occurrences"]) for item in entries
                    ),
                    "node_cycle_incidences_complete": sum(
                        int(item["node_cycle_incidences"]) for item in entries
                    ),
                    "serialized_cache_size_bytes": serialized_bytes,
                    "wall_time_seconds": wall,
                    "peak_rss_bytes": observed_peak,
                },
            )
    except ResourceLimitReached as exc:
        wall = previous_wall + time.perf_counter() - invocation_started
        observed_peak = max(previous_peak_rss, peak_rss_bytes())
        observed = exc.observed
        limit = exc.limit
        if exc.resource_name == "maximum_wall_seconds_per_dataset_mode":
            observed = wall
            limit = limits.max_wall_seconds
        partial = (
            {
                "graph_index": current_graph_index,
                **exc.partial_graph,
            }
            if exc.partial_graph is not None
            else None
        )
        stop = {
            "resource_name": exc.resource_name,
            "observed": observed,
            "limit": limit,
            "next_graph_index": (
                selected[len(entries)] if len(entries) < len(selected) else None
            ),
            "partial_graph": partial,
        }
        progress = _progress_payload(
            status="stopped_resource_limit",
            request=request,
            request_identity_sha256=request_identity,
            entries=entries,
            wall_time_seconds=wall,
            peak_rss=observed_peak,
            serialized_bytes=serialized_bytes,
            limits=limits,
            stop=stop,
        )
        atomic_write_json(progress_path, progress)
        _append_event(
            event_path,
            {
                "event": "tu_cycle_cache_stopped_resource_limit",
                "dataset": dataset,
                "cycle_mode": cycle_mode,
                "scope": scope,
                "graphs_processed": len(entries),
                **stop,
            },
        )
        return progress
    except BaseException as exc:
        wall = previous_wall + time.perf_counter() - invocation_started
        progress = _progress_payload(
            status="failed",
            request=request,
            request_identity_sha256=request_identity,
            entries=entries,
            wall_time_seconds=wall,
            peak_rss=max(previous_peak_rss, peak_rss_bytes()),
            serialized_bytes=serialized_bytes,
            limits=limits,
            stop={
                "error_type": type(exc).__name__,
                "error": str(exc),
                "next_graph_index": (
                    selected[len(entries)] if len(entries) < len(selected) else None
                ),
            },
        )
        atomic_write_json(progress_path, progress)
        raise

    wall = previous_wall + time.perf_counter() - invocation_started
    observed_peak = max(previous_peak_rss, peak_rss_bytes())
    cycle_count = sum(int(entry["cycle_occurrences"]) for entry in entries)
    incidence_count = sum(
        int(entry["node_cycle_incidences"]) for entry in entries
    )
    scale = int(dataset_size) / len(entries)
    manifest: dict[str, Any] = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "status": "complete",
        "request": request,
        "request_identity_sha256": request_identity,
        "source_state": source,
        "dataset_source_manifest": dict(dataset_source_manifest),
        "graphs_processed": len(entries),
        "entries": entries,
        "number_of_cycle_occurrences": cycle_count,
        "number_of_node_cycle_incidences": incidence_count,
        "preprocessing_wall_time_seconds": wall,
        "preprocessing_peak_rss_bytes": observed_peak,
        "preprocessing_peak_rss_mb": observed_peak / 2**20,
        "serialized_cache_size_bytes": serialized_bytes,
        "serialized_cache_size_mb": serialized_bytes / 2**20,
        "maximum_cycles_in_one_graph": max(
            int(entry["cycle_occurrences"]) for entry in entries
        ),
        "maximum_incidences_in_one_graph": max(
            int(entry["node_cycle_incidences"]) for entry in entries
        ),
        "estimated_full": {
            "graph_count": int(dataset_size),
            "cycle_occurrences": round(cycle_count * scale),
            "node_cycle_incidences": round(incidence_count * scale),
            "preprocessing_wall_time_seconds": wall * scale,
            "serialized_cache_size_bytes": round(serialized_bytes * scale),
            "estimation_method": (
                "linear_expansion_of_fixed_seed_uniform_plus_structural_extremes_sample"
                if len(entries) < int(dataset_size)
                else "observed_full_dataset"
            ),
        },
        "resource_limits": asdict(limits),
        "rotation_deduplicated": True,
        "reversal_deduplicated": True,
        "distinct_occurrence_definition": (
            "one canonical simple undirected node cycle after rotation and "
            "orientation deduplication"
        ),
        "silent_truncation": False,
        "training_executed": False,
        "cuda_invoked": False,
        "entries_identity_sha256": sha256_payload(entries),
        "cache_reused_read_only": False,
    }
    manifest["manifest_identity_sha256"] = sha256_payload(manifest)
    atomic_write_json(manifest_path, manifest)
    _append_event(
        event_path,
        {
            "event": "tu_cycle_cache_complete",
            "dataset": dataset,
            "cycle_mode": cycle_mode,
            "scope": scope,
            "graphs_processed": len(entries),
            "number_of_cycle_occurrences": cycle_count,
            "number_of_node_cycle_incidences": incidence_count,
            "preprocessing_wall_time_seconds": wall,
            "preprocessing_peak_rss_bytes": observed_peak,
            "serialized_cache_size_bytes": serialized_bytes,
        },
    )
    return manifest


SUMMARY_FIELDS = [
    "dataset",
    "cycle_mode",
    "scope",
    "graphs_processed",
    "dataset_size",
    "number_of_cycle_occurrences",
    "number_of_node_cycle_incidences",
    "preprocessing_wall_time_seconds",
    "preprocessing_peak_rss_mb",
    "serialized_cache_size_mb",
    "maximum_cycles_in_one_graph",
    "maximum_incidences_in_one_graph",
    "estimated_full_cycle_occurrences",
    "estimated_full_node_cycle_incidences",
    "estimated_full_preprocessing_wall_time_seconds",
    "estimated_full_serialized_cache_size_mb",
    "status",
]


def _summary_row(manifest: Mapping[str, Any]) -> dict[str, Any]:
    request = manifest["request"]
    estimated = manifest["estimated_full"]
    return {
        "dataset": request["dataset"],
        "cycle_mode": request["cycle_mode"],
        "scope": request["scope"],
        "graphs_processed": manifest["graphs_processed"],
        "dataset_size": request["dataset_size"],
        "number_of_cycle_occurrences": manifest[
            "number_of_cycle_occurrences"
        ],
        "number_of_node_cycle_incidences": manifest[
            "number_of_node_cycle_incidences"
        ],
        "preprocessing_wall_time_seconds": manifest[
            "preprocessing_wall_time_seconds"
        ],
        "preprocessing_peak_rss_mb": manifest["preprocessing_peak_rss_mb"],
        "serialized_cache_size_mb": manifest["serialized_cache_size_mb"],
        "maximum_cycles_in_one_graph": manifest[
            "maximum_cycles_in_one_graph"
        ],
        "maximum_incidences_in_one_graph": manifest[
            "maximum_incidences_in_one_graph"
        ],
        "estimated_full_cycle_occurrences": estimated["cycle_occurrences"],
        "estimated_full_node_cycle_incidences": estimated[
            "node_cycle_incidences"
        ],
        "estimated_full_preprocessing_wall_time_seconds": estimated[
            "preprocessing_wall_time_seconds"
        ],
        "estimated_full_serialized_cache_size_mb": (
            estimated["serialized_cache_size_bytes"] / 2**20
        ),
        "status": manifest["status"],
    }


def _safe_reduction(smaller: float, larger: float) -> float | None:
    return None if larger == 0 else 1.0 - smaller / larger


def summarize_complete_caches(
    *,
    cache_roots: Mapping[tuple[str, str], str | Path],
    datasets: Sequence[str],
    cycle_modes: Sequence[str],
    scope: str,
    output_json: str | Path,
    output_csv: str | Path,
) -> dict[str, Any]:
    manifests: dict[tuple[str, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        for cycle_mode in cycle_modes:
            manifest = validate_complete_cache(
                cache_roots[(dataset, cycle_mode)]
            )
            request = manifest["request"]
            if request["dataset"] != dataset:
                raise TUCyclePilotError("summary dataset mismatch")
            if request["cycle_mode"] != cycle_mode:
                raise TUCyclePilotError("summary cycle_mode mismatch")
            if request["scope"] != scope:
                raise TUCyclePilotError("summary scope mismatch")
            manifests[(dataset, cycle_mode)] = manifest
            rows.append(_summary_row(manifest))

    comparisons: dict[str, Any] = {}
    for dataset in datasets:
        chordless = manifests[(dataset, "chordless")]
        all_cycles = manifests[(dataset, "all")]
        if (
            chordless["request"]["selected_graph_indices"]
            != all_cycles["request"]["selected_graph_indices"]
        ):
            raise TUCyclePilotError(
                f"{dataset} cycle modes used different graph subsets"
            )
        chordless_sources = [
            entry["simple_undirected_topology_sha256"]
            for entry in chordless["entries"]
        ]
        all_sources = [
            entry["simple_undirected_topology_sha256"]
            for entry in all_cycles["entries"]
        ]
        if chordless_sources != all_sources:
            raise TUCyclePilotError(
                f"{dataset} cycle modes used different graph sources"
            )
        required_extremes = set(
            all_cycles["dataset_source_manifest"]["structural_inventory"][
                "required_profile_indices"
            ]
        )
        selected_indices = set(
            all_cycles["request"]["selected_graph_indices"]
        )
        extremes_covered = required_extremes.issubset(selected_indices)
        comparisons[dataset] = {
            "paired_graph_count": chordless["graphs_processed"],
            "cycle_occurrence_reduction_fraction": _safe_reduction(
                chordless["number_of_cycle_occurrences"],
                all_cycles["number_of_cycle_occurrences"],
            ),
            "node_cycle_incidence_reduction_fraction": _safe_reduction(
                chordless["number_of_node_cycle_incidences"],
                all_cycles["number_of_node_cycle_incidences"],
            ),
            "preprocessing_wall_time_reduction_fraction": _safe_reduction(
                chordless["preprocessing_wall_time_seconds"],
                all_cycles["preprocessing_wall_time_seconds"],
            ),
            "serialized_cache_size_reduction_fraction": _safe_reduction(
                chordless["serialized_cache_size_bytes"],
                all_cycles["serialized_cache_size_bytes"],
            ),
            "all_to_chordless_cycle_occurrence_ratio": (
                None
                if chordless["number_of_cycle_occurrences"] == 0
                else all_cycles["number_of_cycle_occurrences"]
                / chordless["number_of_cycle_occurrences"]
            ),
            "profile_contains_all_declared_structural_extremes": (
                extremes_covered
            ),
            "full_all_within_predeclared_limits": (
                all_cycles["estimated_full"][
                    "preprocessing_wall_time_seconds"
                ]
                <= all_cycles["resource_limits"]["max_wall_seconds"]
                and all_cycles["estimated_full"]["serialized_cache_size_bytes"]
                <= all_cycles["resource_limits"][
                    "max_serialized_cache_bytes"
                ]
                and all_cycles["preprocessing_peak_rss_bytes"]
                <= all_cycles["resource_limits"]["max_peak_rss_bytes"]
                and extremes_covered
            ),
        }
    summary: dict[str, Any] = {
        "tu_cycle_profile_summary_schema_version": 1,
        "scope": scope,
        "datasets": list(datasets),
        "cycle_modes": list(cycle_modes),
        "rows": rows,
        "comparisons": comparisons,
        "training_executed": False,
        "cuda_invoked": False,
    }
    summary["summary_identity_sha256"] = sha256_payload(summary)
    atomic_write_json(Path(output_json), summary)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_bytes(Path(output_csv), buffer.getvalue().encode("utf-8"))
    return summary
