from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import networkx as nx

from .structural_compiler_v4 import (
    ARTIFACT_SCHEMA_VERSION,
    COMPILER_ID,
    COMPILER_VERSION,
    CompilerTelemetry,
    StructuralArtifactV4,
    build_payload,
    exact_hop_strata_v4,
    make_semantic_spec_v4,
    metadata_sha256,
    normalize_topology_v4,
    payload_semantic_sha256,
    structural_statistics,
)
from .tu_cycle_pilot_v1 import canonical_cycle, sha256_file, sha256_payload
from .tu_stage1_cache_v1 import (
    TUGraphV1,
    TUStage1CacheError,
    atomic_json,
    audit_dataset_cache,
    directory_bytes,
    graph_cache_payload,
    peak_rss_mib,
    repo_path,
    write_once_or_identical,
)


PRODUCTION_BACKEND = "networkx_chordless_cycles_3_6_1_canonical_v1"
VERIFIER_BACKEND = "chord_pruned_dfs_canonical_v1"
V2_COMPILER_SCHEMA_VERSION = (
    "csgnn_structural_compiler_v4_1_nxverified_cache_harness_v2"
)


class TUStage1CacheV2Error(TUStage1CacheError):
    pass


def enumerate_networkx_chordless_v2(
    edge_index: Any,
    *,
    num_nodes: int,
    R: int,
) -> tuple[tuple[int, ...], ...]:
    topology = normalize_topology_v4(
        edge_index,
        num_nodes=int(num_nodes),
    )
    graph = nx.Graph()
    graph.add_nodes_from(range(topology.num_nodes))
    graph.add_edges_from(topology.undirected_edge_pairs)
    cycles = {
        canonical_cycle(raw)
        for raw in nx.chordless_cycles(
            graph,
            length_bound=int(R),
        )
        if len(raw) >= 3
    }
    return tuple(sorted(cycles, key=lambda value: (len(value), value)))


def enumerate_pruned_chordless_v2(
    edge_index: Any,
    *,
    num_nodes: int,
    R: int,
    maximum_states: int,
    maximum_seconds: float,
) -> tuple[tuple[tuple[int, ...], ...], int, float]:
    topology = normalize_topology_v4(
        edge_index,
        num_nodes=int(num_nodes),
    )
    adjacency = [
        set() for _ in range(topology.num_nodes)
    ]
    for left, right in topology.undirected_edge_pairs:
        adjacency[left].add(right)
        adjacency[right].add(left)
    seen: set[tuple[int, ...]] = set()
    states = 0
    started = time.perf_counter()

    def can_extend(path: list[int], nxt: int, start: int) -> bool:
        if nxt in path:
            return False
        for prior in path[:-1]:
            if prior != start and nxt in adjacency[prior]:
                return False
        return True

    for start in range(topology.num_nodes):
        stack: list[list[int]] = [[start]]
        while stack:
            path = stack.pop()
            states += 1
            if states > int(maximum_states):
                raise TUStage1CacheV2Error(
                    "verifier_max_dfs_states exceeded: "
                    f"observed={states} limit={maximum_states}"
                )
            elapsed = time.perf_counter() - started
            if elapsed > float(maximum_seconds):
                raise TUStage1CacheV2Error(
                    "verifier_maximum_seconds exceeded: "
                    f"observed={elapsed} limit={maximum_seconds}"
                )
            current = path[-1]
            if len(path) > int(R):
                continue
            for nxt in sorted(adjacency[current], reverse=True):
                if nxt == start and len(path) >= 3:
                    if all(
                        start not in adjacency[node]
                        for node in path[2:-1]
                    ):
                        seen.add(canonical_cycle(path))
                elif (
                    nxt > start
                    and len(path) < int(R)
                    and can_extend(path, nxt, start)
                ):
                    stack.append(path + [nxt])
    cycles = tuple(sorted(seen, key=lambda value: (len(value), value)))
    return cycles, states, time.perf_counter() - started


def compile_graph_structure_v2(
    graph: TUGraphV1,
    *,
    K: int,
    R: int,
    repair: Mapping[str, Any],
) -> StructuralArtifactV4:
    started = time.perf_counter()
    telemetry = CompilerTelemetry()
    spec = make_semantic_spec_v4(K, R)
    topology = normalize_topology_v4(
        graph.edge_index,
        num_nodes=graph.num_nodes,
    )
    hops = exact_hop_strata_v4(topology, K, telemetry)
    cycle_started = time.perf_counter()
    production_cycles = enumerate_networkx_chordless_v2(
        graph.edge_index,
        num_nodes=graph.num_nodes,
        R=R,
    )
    production_seconds = time.perf_counter() - cycle_started
    (
        verifier_cycles,
        verifier_states,
        verifier_seconds,
    ) = enumerate_pruned_chordless_v2(
        graph.edge_index,
        num_nodes=graph.num_nodes,
        R=R,
        maximum_states=repair["per_graph_verifier_max_dfs_states"],
        maximum_seconds=repair["per_graph_maximum_seconds"],
    )
    if production_cycles != verifier_cycles:
        raise TUStage1CacheV2Error(
            f"{graph.dataset} graph {graph.graph_index}: "
            "production/verifier cycle-set mismatch"
        )
    incidence_count = sum(len(cycle) for cycle in production_cycles)
    if len(production_cycles) > int(repair["per_graph_maximum_cycles"]):
        raise TUStage1CacheV2Error(
            f"{graph.dataset} graph {graph.graph_index}: "
            "per-graph cycle limit exceeded"
        )
    if incidence_count > int(repair["per_graph_maximum_incidences"]):
        raise TUStage1CacheV2Error(
            f"{graph.dataset} graph {graph.graph_index}: "
            "per-graph incidence limit exceeded"
        )
    payload = build_payload(topology, hops, production_cycles)
    statistics = structural_statistics(
        topology,
        hops,
        production_cycles,
        0,
    )
    telemetry.cycle_compilation_sec = production_seconds
    telemetry.num_dfs_states = verifier_states
    telemetry.estimated_payload_bytes = len(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    telemetry.total_compilation_sec = time.perf_counter() - started
    telemetry_payload = telemetry.to_dict()
    telemetry_payload.update(
        {
            "production_cycle_backend": PRODUCTION_BACKEND,
            "independent_verifier_backend": VERIFIER_BACKEND,
            "networkx_version": nx.__version__,
            "production_cycle_seconds": production_seconds,
            "verifier_cycle_seconds": verifier_seconds,
            "verifier_dfs_states": verifier_states,
            "cycle_set_equivalent": True,
            "cycle_set_sha256": sha256_payload(production_cycles),
        }
    )
    semantic = {
        "canonical_spec": spec.canonical_dict(),
        "canonical_semantic_spec_json": spec.canonical_json(),
        "semantic_spec_sha256": spec.semantic_spec_sha256(),
        "preprocessing_id": spec.preprocessing_id(),
    }
    source = {
        "graph_index": graph.graph_index,
        "num_nodes": topology.num_nodes,
        "original_directed_edge_count": (
            topology.original_directed_edge_count
        ),
        "simple_undirected_edge_count": (
            topology.simple_undirected_edge_count
        ),
        "original_edge_index_sha256": (
            topology.original_edge_index_sha256
        ),
        "original_edge_attr_sha256_or_null": (
            topology.original_edge_attr_sha256_or_null
        ),
        "simple_undirected_topology_sha256": (
            topology.simple_undirected_topology_sha256
        ),
    }
    schema = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "compiler_id": COMPILER_ID,
        "compiler_version": COMPILER_VERSION,
        "cache_harness_version": V2_COMPILER_SCHEMA_VERSION,
        "production_cycle_backend": PRODUCTION_BACKEND,
        "independent_verifier_backend": VERIFIER_BACKEND,
    }
    metadata = {
        "schema": schema,
        "source_graph": source,
        "semantic_spec": semantic,
        "statistics": statistics,
    }
    integrity = {
        "payload_semantic_sha256": payload_semantic_sha256(payload),
        "metadata_sha256": metadata_sha256(metadata),
        "artifact_complete": True,
    }
    return StructuralArtifactV4(
        schema=schema,
        source_graph=source,
        semantic_spec=semantic,
        payload=payload,
        statistics=statistics,
        telemetry=telemetry_payload,
        integrity=integrity,
    )


def _graph_path(root: Path, graph_index: int) -> Path:
    return root / "graphs" / f"{graph_index:06d}.json"


def build_dataset_cache_v2(
    cache_root: str | Path,
    *,
    dataset: str,
    graphs: Sequence[TUGraphV1],
    K: int,
    R: int,
    repair: Mapping[str, Any],
    resource_gate: Mapping[str, Any],
    input_identity: Mapping[str, Any],
) -> dict[str, Any]:
    dataset_root = repo_path(cache_root) / dataset
    manifest_path = dataset_root / "manifest.json"
    if manifest_path.is_file():
        return audit_dataset_cache_v2(
            cache_root,
            dataset=dataset,
            graphs=graphs,
            K=K,
            R=R,
            repair=repair,
        )
    if dataset_root.exists() and any(dataset_root.iterdir()):
        raise TUStage1CacheV2Error(
            f"{dataset}: incomplete v2 cache exists; resume forbidden"
        )
    dataset_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    graph_rows: list[dict[str, Any]] = []
    cycle_total = 0
    incidence_total = 0
    hop_total = 0
    verifier_states_total = 0
    maximum_verifier_states = 0
    maximum_verifier_states_graph = -1
    status = "building"
    try:
        for graph in graphs:
            graph_started = time.perf_counter()
            artifact = compile_graph_structure_v2(
                graph,
                K=K,
                R=R,
                repair=repair,
            ).to_dict()
            record = graph_cache_payload(graph, artifact)
            path = _graph_path(dataset_root, graph.graph_index)
            write_once_or_identical(path, record)
            statistics = artifact["statistics"]
            states = int(
                artifact["telemetry"]["verifier_dfs_states"]
            )
            cycle_total += int(statistics["num_cycles"])
            incidence_total += int(
                statistics["num_raw_cycle_node_incidences"]
            )
            hop_total += int(
                statistics["num_total_hop_support_pairs"]
            )
            verifier_states_total += states
            if states > maximum_verifier_states:
                maximum_verifier_states = states
                maximum_verifier_states_graph = graph.graph_index
            graph_rows.append(
                {
                    "graph_index": graph.graph_index,
                    "file_sha256": sha256_file(path),
                    "cache_record_identity_sha256": record[
                        "cache_record_identity_sha256"
                    ],
                    "topology_sha256": graph.topology_sha256,
                }
            )
            elapsed = time.perf_counter() - started
            cache_bytes = directory_bytes(dataset_root)
            rss = peak_rss_mib()
            progress = {
                "schema": {
                    "name": "csgnn_tu_stage1_cache_v2_progress",
                    "version": 2,
                },
                "status": "building",
                "dataset": dataset,
                "completed_graphs": len(graph_rows),
                "last_completed_graph_index": graph.graph_index,
                "wall_seconds": elapsed,
                "latest_graph_seconds": (
                    time.perf_counter() - graph_started
                ),
                "peak_rss_mib": rss,
                "cache_bytes": cache_bytes,
                "support_totals": {
                    "cycle_occurrences": cycle_total,
                    "node_cycle_incidences": incidence_total,
                    "hop_directed_pairs": hop_total,
                },
                "verifier": {
                    "states_total": verifier_states_total,
                    "maximum_states": maximum_verifier_states,
                    "maximum_states_graph": (
                        maximum_verifier_states_graph
                    ),
                    "mismatches": 0,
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
                raise TUStage1CacheV2Error(
                    f"{dataset}: v2 resource gate triggered: "
                    + ",".join(exceeded)
                )
        status = "complete"
    finally:
        if status != "complete":
            atomic_json(
                dataset_root / "failure_receipt.json",
                {
                    "schema": {
                        "name": "csgnn_tu_stage1_cache_v2_failure",
                        "version": 2,
                    },
                    "status": "failed",
                    "dataset": dataset,
                    "completed_graphs": len(graph_rows),
                    "wall_seconds": time.perf_counter() - started,
                    "peak_rss_mib": peak_rss_mib(),
                    "automatic_resume_allowed": False,
                    "exact_all_preprocessing_resumed": False,
                },
            )
    elapsed = time.perf_counter() - started
    manifest = {
        "schema": {
            "name": "csgnn_tu_stage1_chordless_cache",
            "version": 1,
        },
        "status": "complete",
        "dataset": dataset,
        "graph_count": len(graphs),
        "K": K,
        "R": R,
        "cycle_mode": "chordless",
        "production_cycle_backend": PRODUCTION_BACKEND,
        "independent_verifier_backend": VERIFIER_BACKEND,
        "networkx_version": nx.__version__,
        "semantic_spec_sha256": make_semantic_spec_v4(
            K, R
        ).semantic_spec_sha256(),
        "preprocessing_id": make_semantic_spec_v4(
            K, R
        ).preprocessing_id(),
        "repair_contract": dict(repair),
        "application_resource_gate": dict(resource_gate),
        "input_identity": dict(input_identity),
        "support_totals": {
            "cycle_occurrences": cycle_total,
            "node_cycle_incidences": incidence_total,
            "hop_directed_pairs": hop_total,
        },
        "verifier_statistics": {
            "states_total": verifier_states_total,
            "maximum_states": maximum_verifier_states,
            "maximum_states_graph": maximum_verifier_states_graph,
            "mismatches": 0,
        },
        "graph_records_sha256": sha256_payload(graph_rows),
        "compile_wall_seconds": elapsed,
        "preprocessing_peak_rss_mib": peak_rss_mib(),
        "logical_cache_bytes": directory_bytes(dataset_root),
        "exact_all_preprocessing_resumed": False,
        "superseded_v1_cache_resumed": False,
    }
    manifest["manifest_identity_sha256"] = sha256_payload(manifest)
    write_once_or_identical(manifest_path, manifest)
    return audit_dataset_cache_v2(
        cache_root,
        dataset=dataset,
        graphs=graphs,
        K=K,
        R=R,
        repair=repair,
    )


def audit_dataset_cache_v2(
    cache_root: str | Path,
    *,
    dataset: str,
    graphs: Sequence[TUGraphV1],
    K: int,
    R: int,
    repair: Mapping[str, Any],
) -> dict[str, Any]:
    base_audit = audit_dataset_cache(
        cache_root,
        dataset=dataset,
        graphs=graphs,
        K=K,
        R=R,
    )
    root = repo_path(cache_root) / dataset
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("production_cycle_backend") != PRODUCTION_BACKEND:
        raise TUStage1CacheV2Error(
            f"{dataset}: production backend mismatch"
        )
    if manifest.get("independent_verifier_backend") != VERIFIER_BACKEND:
        raise TUStage1CacheV2Error(
            f"{dataset}: verifier backend mismatch"
        )
    if manifest.get("networkx_version") != repair["networkx_version"]:
        raise TUStage1CacheV2Error(
            f"{dataset}: NetworkX version mismatch"
        )
    if manifest.get("verifier_statistics", {}).get("mismatches") != 0:
        raise TUStage1CacheV2Error(
            f"{dataset}: verifier mismatch recorded"
        )
    v2_audit = {
        "schema": {
            "name": "csgnn_tu_stage1_cache_v2_self_audit",
            "version": 2,
        },
        "status": "valid",
        "dataset": dataset,
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_identity_sha256": manifest[
            "manifest_identity_sha256"
        ],
        "base_v4_audit_identity_sha256": base_audit[
            "audit_identity_sha256"
        ],
        "graph_count": len(graphs),
        "support_totals": manifest["support_totals"],
        "verifier_statistics": manifest["verifier_statistics"],
        "production_cycle_backend": PRODUCTION_BACKEND,
        "independent_verifier_backend": VERIFIER_BACKEND,
        "networkx_version": manifest["networkx_version"],
        "semantic_spec_sha256": manifest["semantic_spec_sha256"],
        "verifier_mismatches": 0,
        "failed_v1_cache_resumed": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    v2_audit["audit_identity_sha256"] = sha256_payload(v2_audit)
    write_once_or_identical(root / "v2_self_audit.json", v2_audit)
    return v2_audit
