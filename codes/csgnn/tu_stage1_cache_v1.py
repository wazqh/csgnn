from __future__ import annotations

import hashlib
import json
import os
import resource
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .structural_compiler_v4 import (
    CompilerBudgets,
    compile_graph_structure_v4,
    make_semantic_spec_v4,
    normalize_topology_v4,
    validate_artifact_dict_v4,
)
from .tu_cycle_pilot_v1 import canonical_json, sha256_file, sha256_payload


REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_SCHEMA = {"name": "csgnn_tu_stage1_chordless_cache", "version": 1}


class TUStage1CacheError(RuntimeError):
    pass


@dataclass(frozen=True)
class TUGraphV1:
    dataset: str
    graph_index: int
    num_nodes: int
    edge_index: tuple[tuple[int, ...], tuple[int, ...]]
    label: int
    simple_undirected_degrees: tuple[int, ...]
    topology_sha256: str


def repo_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def json_bytes(payload: Any) -> bytes:
    return (canonical_json(payload) + "\n").encode("utf-8")


def write_once_or_identical(path: Path, payload: Any) -> str:
    content = json_bytes(payload)
    if path.is_file():
        if path.read_bytes() != content:
            raise TUStage1CacheError(
                f"refusing to overwrite non-identical artifact: {path}"
            )
        return "reused_identical"
    if path.exists():
        raise TUStage1CacheError(f"artifact target is not a file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        return "created"
    finally:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()


def atomic_json(path: Path, payload: Any) -> None:
    content = json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()


def peak_rss_mib() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / 1024.0


def directory_bytes(root: Path) -> int:
    return sum(
        path.stat().st_size for path in root.rglob("*") if path.is_file()
    )


def _read_int_lines(path: Path) -> list[int]:
    if not path.is_file():
        raise TUStage1CacheError(
            f"required raw TU file absent; download is forbidden: {path}"
        )
    values: list[int] = []
    for number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        try:
            values.append(int(raw.strip()))
        except ValueError as error:
            raise TUStage1CacheError(
                f"{path}: invalid integer at line {number}"
            ) from error
    return values


def _read_edges(path: Path) -> list[tuple[int, int]]:
    if not path.is_file():
        raise TUStage1CacheError(
            f"required raw TU file absent; download is forbidden: {path}"
        )
    edges: list[tuple[int, int]] = []
    for number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        fields = [field.strip() for field in raw.split(",")]
        if len(fields) != 2:
            raise TUStage1CacheError(
                f"{path}: invalid edge at line {number}"
            )
        try:
            edges.append((int(fields[0]), int(fields[1])))
        except ValueError as error:
            raise TUStage1CacheError(
                f"{path}: invalid edge integer at line {number}"
            ) from error
    return edges


def load_tu_graphs(
    dataset_root: str | Path,
    dataset: str,
    expected_graph_count: int,
) -> list[TUGraphV1]:
    root = repo_path(dataset_root) / dataset / "raw"
    prefix = root / dataset
    indicators = _read_int_lines(
        Path(f"{prefix}_graph_indicator.txt")
    )
    raw_labels = _read_int_lines(Path(f"{prefix}_graph_labels.txt"))
    raw_edges = _read_edges(Path(f"{prefix}_A.txt"))
    if len(raw_labels) != int(expected_graph_count):
        raise TUStage1CacheError(f"{dataset}: graph-label count mismatch")
    if not indicators or min(indicators) != 1:
        raise TUStage1CacheError(f"{dataset}: invalid graph indicators")
    if max(indicators) != int(expected_graph_count):
        raise TUStage1CacheError(f"{dataset}: graph indicator range mismatch")
    if any(a > b for a, b in zip(indicators, indicators[1:])):
        raise TUStage1CacheError(
            f"{dataset}: graph indicators are not nondecreasing"
        )
    nodes: list[list[int]] = [[] for _ in raw_labels]
    local_by_global = [0] * len(indicators)
    for global_index, graph_one in enumerate(indicators):
        graph_index = graph_one - 1
        local_by_global[global_index] = len(nodes[graph_index])
        nodes[graph_index].append(global_index)
    graph_edges: list[list[tuple[int, int]]] = [
        [] for _ in raw_labels
    ]
    for left_one, right_one in raw_edges:
        left = left_one - 1
        right = right_one - 1
        if min(left, right) < 0 or max(left, right) >= len(indicators):
            raise TUStage1CacheError(
                f"{dataset}: edge references invalid global node"
            )
        graph_left = indicators[left] - 1
        graph_right = indicators[right] - 1
        if graph_left != graph_right:
            raise TUStage1CacheError(
                f"{dataset}: edge crosses graph boundary"
            )
        graph_edges[graph_left].append(
            (local_by_global[left], local_by_global[right])
        )
    unique_labels = sorted(set(raw_labels))
    label_mapping = {
        raw: canonical for canonical, raw in enumerate(unique_labels)
    }
    graphs: list[TUGraphV1] = []
    for graph_index in range(len(raw_labels)):
        topology = normalize_topology_v4(
            graph_edges[graph_index],
            num_nodes=len(nodes[graph_index]),
        )
        directed = topology.original_edge_index
        edge_index = (
            tuple(int(edge[0]) for edge in directed),
            tuple(int(edge[1]) for edge in directed),
        )
        degrees = [0] * topology.num_nodes
        for left, right in topology.undirected_edge_pairs:
            degrees[left] += 1
            degrees[right] += 1
        graphs.append(
            TUGraphV1(
                dataset=dataset,
                graph_index=graph_index,
                num_nodes=topology.num_nodes,
                edge_index=edge_index,
                label=label_mapping[raw_labels[graph_index]],
                simple_undirected_degrees=tuple(degrees),
                topology_sha256=topology.simple_undirected_topology_sha256,
            )
        )
    return graphs


def graph_cache_payload(
    graph: TUGraphV1,
    structural_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    artifact = dict(structural_artifact)
    wrapper = {
        "schema": CACHE_SCHEMA,
        "dataset": graph.dataset,
        "graph_index": graph.graph_index,
        "num_nodes": graph.num_nodes,
        "original_edge_index": [
            list(graph.edge_index[0]),
            list(graph.edge_index[1]),
        ],
        "simple_undirected_degrees": list(
            graph.simple_undirected_degrees
        ),
        "simple_undirected_topology_sha256": graph.topology_sha256,
        "structural_artifact": artifact,
    }
    wrapper["cache_record_identity_sha256"] = sha256_payload(wrapper)
    return wrapper


def validate_graph_cache_payload(
    payload: Mapping[str, Any],
    *,
    graph: TUGraphV1,
    K: int,
    R: int,
) -> dict[str, Any]:
    candidate = dict(payload)
    identity = candidate.pop("cache_record_identity_sha256", None)
    if identity != sha256_payload(candidate):
        raise TUStage1CacheError("cache record identity mismatch")
    if candidate.get("schema") != CACHE_SCHEMA:
        raise TUStage1CacheError("cache record schema mismatch")
    checks = {
        "dataset": graph.dataset,
        "graph_index": graph.graph_index,
        "num_nodes": graph.num_nodes,
        "original_edge_index": [
            list(graph.edge_index[0]),
            list(graph.edge_index[1]),
        ],
        "simple_undirected_degrees": list(
            graph.simple_undirected_degrees
        ),
        "simple_undirected_topology_sha256": graph.topology_sha256,
    }
    for key, expected in checks.items():
        if candidate.get(key) != expected:
            raise TUStage1CacheError(f"cache record {key} mismatch")
    artifact = validate_artifact_dict_v4(
        candidate["structural_artifact"],
        expected_spec=make_semantic_spec_v4(K, R),
    )
    source = artifact["source_graph"]
    if source.get("graph_index") != graph.graph_index:
        raise TUStage1CacheError("structural graph index mismatch")
    if source.get("num_nodes") != graph.num_nodes:
        raise TUStage1CacheError("structural node count mismatch")
    if (
        source.get("simple_undirected_topology_sha256")
        != graph.topology_sha256
    ):
        raise TUStage1CacheError("structural topology digest mismatch")
    candidate["structural_artifact"] = artifact
    candidate["cache_record_identity_sha256"] = identity
    return candidate


def _graph_path(dataset_root: Path, graph_index: int) -> Path:
    return dataset_root / "graphs" / f"{graph_index:06d}.json"


def audit_dataset_cache(
    cache_root: str | Path,
    *,
    dataset: str,
    graphs: Sequence[TUGraphV1],
    K: int,
    R: int,
) -> dict[str, Any]:
    dataset_root = repo_path(cache_root) / dataset
    manifest_path = dataset_root / "manifest.json"
    if not manifest_path.is_file():
        raise TUStage1CacheError(f"cache manifest absent: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise TUStage1CacheError(f"{dataset}: cache is not complete")
    if manifest.get("graph_count") != len(graphs):
        raise TUStage1CacheError(f"{dataset}: manifest graph count mismatch")
    if manifest.get("K") != K or manifest.get("R") != R:
        raise TUStage1CacheError(f"{dataset}: cache K/R mismatch")
    records: list[dict[str, Any]] = []
    cycle_total = 0
    incidence_total = 0
    hop_total = 0
    for graph in graphs:
        path = _graph_path(dataset_root, graph.graph_index)
        if not path.is_file():
            raise TUStage1CacheError(f"cache graph absent: {path}")
        payload = validate_graph_cache_payload(
            json.loads(path.read_text(encoding="utf-8")),
            graph=graph,
            K=K,
            R=R,
        )
        artifact = payload["structural_artifact"]
        stats = artifact["statistics"]
        cycle_total += int(stats["num_cycles"])
        incidence_total += int(stats["num_raw_cycle_node_incidences"])
        hop_total += int(stats["num_total_hop_support_pairs"])
        records.append(
            {
                "graph_index": graph.graph_index,
                "file_sha256": sha256_file(path),
                "cache_record_identity_sha256": payload[
                    "cache_record_identity_sha256"
                ],
                "topology_sha256": graph.topology_sha256,
            }
        )
    records_sha = sha256_payload(records)
    if manifest.get("graph_records_sha256") != records_sha:
        raise TUStage1CacheError(
            f"{dataset}: graph-record collection digest mismatch"
        )
    expected = {
        "cycle_occurrences": cycle_total,
        "node_cycle_incidences": incidence_total,
        "hop_directed_pairs": hop_total,
    }
    if manifest.get("support_totals") != expected:
        raise TUStage1CacheError(f"{dataset}: support totals mismatch")
    audit = {
        "schema": {
            "name": "csgnn_tu_stage1_cache_self_audit",
            "version": 1,
        },
        "status": "valid",
        "dataset": dataset,
        "manifest_sha256": sha256_file(manifest_path),
        "graph_count": len(graphs),
        "graph_records_sha256": records_sha,
        "support_totals": expected,
        "semantic_spec_sha256": make_semantic_spec_v4(
            K, R
        ).semantic_spec_sha256(),
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(dataset_root / "self_audit.json", audit)
    return audit


def build_dataset_cache(
    cache_root: str | Path,
    *,
    dataset: str,
    graphs: Sequence[TUGraphV1],
    K: int,
    R: int,
    compiler_budgets: Mapping[str, Any],
    resource_gate: Mapping[str, Any],
    input_identity: Mapping[str, Any],
) -> dict[str, Any]:
    dataset_root = repo_path(cache_root) / dataset
    manifest_path = dataset_root / "manifest.json"
    if manifest_path.is_file():
        return audit_dataset_cache(
            cache_root,
            dataset=dataset,
            graphs=graphs,
            K=K,
            R=R,
        )
    if dataset_root.exists() and any(dataset_root.iterdir()):
        raise TUStage1CacheError(
            f"{dataset}: incomplete cache exists; automatic resume forbidden"
        )
    dataset_root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    budgets = CompilerBudgets(**dict(compiler_budgets))
    records: list[dict[str, Any]] = []
    cycle_total = 0
    incidence_total = 0
    hop_total = 0
    status = "building"
    try:
        for graph in graphs:
            graph_start = time.perf_counter()
            artifact = compile_graph_structure_v4(
                graph.edge_index,
                num_nodes=graph.num_nodes,
                K=K,
                R=R,
                graph_index=graph.graph_index,
                budgets=budgets,
            ).to_dict()
            record = graph_cache_payload(graph, artifact)
            path = _graph_path(dataset_root, graph.graph_index)
            write_once_or_identical(path, record)
            stats = artifact["statistics"]
            cycle_total += int(stats["num_cycles"])
            incidence_total += int(
                stats["num_raw_cycle_node_incidences"]
            )
            hop_total += int(stats["num_total_hop_support_pairs"])
            records.append(
                {
                    "graph_index": graph.graph_index,
                    "file_sha256": sha256_file(path),
                    "cache_record_identity_sha256": record[
                        "cache_record_identity_sha256"
                    ],
                    "topology_sha256": graph.topology_sha256,
                    "wall_seconds": time.perf_counter() - graph_start,
                }
            )
            elapsed = time.perf_counter() - start
            rss = peak_rss_mib()
            cache_bytes = directory_bytes(dataset_root)
            progress = {
                "schema": {
                    "name": "csgnn_tu_stage1_cache_progress",
                    "version": 1,
                },
                "status": "building",
                "dataset": dataset,
                "completed_graphs": len(records),
                "last_completed_graph_index": graph.graph_index,
                "wall_seconds": elapsed,
                "peak_rss_mib": rss,
                "cache_bytes": cache_bytes,
                "support_totals": {
                    "cycle_occurrences": cycle_total,
                    "node_cycle_incidences": incidence_total,
                    "hop_directed_pairs": hop_total,
                },
                "exact_all_preprocessing_resumed": False,
            }
            atomic_json(dataset_root / "progress.json", progress)
            exceeded: list[str] = []
            if elapsed > float(resource_gate["maximum_wall_seconds"]):
                exceeded.append("maximum_wall_seconds")
            if rss > float(resource_gate["maximum_peak_rss_mib"]):
                exceeded.append("maximum_peak_rss_mib")
            if cache_bytes > int(resource_gate["maximum_cache_bytes"]):
                exceeded.append("maximum_cache_bytes")
            if exceeded:
                stop = {
                    **progress,
                    "status": "resource_stop",
                    "triggered_thresholds": exceeded,
                    "threshold_semantics": (
                        "application-level soft threshold checked after "
                        "the current graph completed"
                    ),
                }
                atomic_json(dataset_root / "resource_stop.json", stop)
                raise TUStage1CacheError(
                    f"{dataset}: preregistered resource gate triggered: "
                    + ",".join(exceeded)
                )
        status = "complete"
    finally:
        if status != "complete":
            atomic_json(
                dataset_root / "failure_receipt.json",
                {
                    "schema": {
                        "name": "csgnn_tu_stage1_cache_failure",
                        "version": 1,
                    },
                    "status": "failed",
                    "dataset": dataset,
                    "completed_graphs": len(records),
                    "wall_seconds": time.perf_counter() - start,
                    "peak_rss_mib": peak_rss_mib(),
                    "automatic_resume_allowed": False,
                    "exact_all_preprocessing_resumed": False,
                },
            )
    graph_records = [
        {
            "graph_index": row["graph_index"],
            "file_sha256": row["file_sha256"],
            "cache_record_identity_sha256": row[
                "cache_record_identity_sha256"
            ],
            "topology_sha256": row["topology_sha256"],
        }
        for row in records
    ]
    elapsed = time.perf_counter() - start
    manifest = {
        "schema": CACHE_SCHEMA,
        "status": "complete",
        "dataset": dataset,
        "graph_count": len(graphs),
        "K": K,
        "R": R,
        "cycle_mode": "chordless",
        "semantic_spec_sha256": make_semantic_spec_v4(
            K, R
        ).semantic_spec_sha256(),
        "preprocessing_id": make_semantic_spec_v4(
            K, R
        ).preprocessing_id(),
        "compiler_budgets_per_graph": dict(compiler_budgets),
        "application_resource_gate": dict(resource_gate),
        "input_identity": dict(input_identity),
        "support_totals": {
            "cycle_occurrences": cycle_total,
            "node_cycle_incidences": incidence_total,
            "hop_directed_pairs": hop_total,
        },
        "graph_records_sha256": sha256_payload(graph_records),
        "compile_wall_seconds": elapsed,
        "preprocessing_peak_rss_mib": peak_rss_mib(),
        "logical_cache_bytes": directory_bytes(dataset_root),
        "exact_all_preprocessing_resumed": False,
    }
    manifest["manifest_identity_sha256"] = sha256_payload(manifest)
    write_once_or_identical(manifest_path, manifest)
    return audit_dataset_cache(
        cache_root,
        dataset=dataset,
        graphs=graphs,
        K=K,
        R=R,
    )


def load_cached_records(
    cache_root: str | Path,
    *,
    dataset: str,
    graphs: Sequence[TUGraphV1],
    K: int,
    R: int,
) -> list[dict[str, Any]]:
    audit_dataset_cache(
        cache_root,
        dataset=dataset,
        graphs=graphs,
        K=K,
        R=R,
    )
    root = repo_path(cache_root) / dataset
    records: list[dict[str, Any]] = []
    for graph in graphs:
        payload = json.loads(
            _graph_path(root, graph.graph_index).read_text(
                encoding="utf-8"
            )
        )
        records.append(
            validate_graph_cache_payload(
                payload, graph=graph, K=K, R=R
            )
        )
    return records
