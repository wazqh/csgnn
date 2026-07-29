from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from .neural_batch_v4 import validate_csgnn_batch_v4
from .tu_cycle_pilot_v1 import canonical_cycle, canonical_json, sha256_file, sha256_payload
from .tu_stage1_cache_v1 import (
    REPO_ROOT,
    TUGraphV1,
    atomic_json,
    directory_bytes,
    load_cached_records,
    load_tu_graphs,
    peak_rss_mib,
    repo_path,
    write_once_or_identical,
)
from .tu_stage1_training_v1 import PreparedBatchV1, collate_indices, tracked_state
from .tu_stage1_training_v2 import (
    load_protocol_v2,
    verify_frozen_failure_evidence,
)


DEFAULT_PROTOCOL_PATH = (
    REPO_ROOT / "configs" / "csgnn_tu_budget_matched_all_cycle_v1.json"
)
CONTROL_NAME = "Budget-Matched All-Cycle"
CONTROL_VARIANT = "CSGNN-BudgetMatchedAll"
SELECTION_ALGORITHM = (
    "deterministic_hash_ranked_bounded_simple_cycle_stream_v1"
)
RECORD_SCHEMA = {
    "name": "csgnn_tu_budget_matched_all_cycle_record",
    "version": 1,
}
MANIFEST_SCHEMA = {
    "name": "csgnn_tu_budget_matched_all_cycle_manifest",
    "version": 1,
}
SOURCE_PATHS = (
    "configs/csgnn_tu_budget_matched_all_cycle_v1.json",
    "codes/csgnn/tu_budget_matched_all_cycle_cache_v1.py",
    "codes/csgnn/tu_budget_matched_all_cycle_training_v1.py",
    "codes/scripts/run_tu_budget_matched_all_cycle_v1.py",
    "codes/tests/test_tu_budget_matched_all_cycle_v1.py",
    "docs/csgnn_tu_budget_matched_all_cycle_v1.md",
)


class TUBudgetMatchedAllCycleError(RuntimeError):
    pass


def protocol_payload_sha256(payload: Mapping[str, Any]) -> str:
    candidate = dict(payload)
    candidate.pop("protocol_payload_sha256", None)
    return sha256_payload(candidate)


def load_protocol(
    path: str | Path = DEFAULT_PROTOCOL_PATH,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = repo_path(path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (
        protocol.get("protocol_payload_sha256")
        != protocol_payload_sha256(protocol)
    ):
        raise TUBudgetMatchedAllCycleError(
            "budget-matched protocol payload SHA mismatch"
        )
    validate_protocol(protocol)
    repair, effective = load_protocol_v2(
        repo_path(protocol["base_protocol"]["path"])
    )
    base = protocol["base_protocol"]
    if sha256_file(repo_path(base["path"])) != base["file_sha256"]:
        raise TUBudgetMatchedAllCycleError(
            "frozen Stage 1 v2 protocol file SHA mismatch"
        )
    if (
        repair["protocol_payload_sha256"]
        != base["protocol_payload_sha256"]
    ):
        raise TUBudgetMatchedAllCycleError(
            "frozen Stage 1 v2 protocol identity mismatch"
        )
    return protocol, repair, effective


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    failures: list[str] = []
    if protocol.get("schema") != {
        "name": "csgnn_tu_budget_matched_all_cycle",
        "version": 1,
    }:
        failures.append("schema")
    control = protocol.get("control", {})
    expected_control = {
        "name": CONTROL_NAME,
        "variant": CONTROL_VARIANT,
        "comparison_variant": "CSGNN-Full",
        "cycle_universe": "bounded_undirected_simple_cycles",
        "maximum_cycle_length": 6,
        "selection_algorithm": SELECTION_ALGORITHM,
        "sampling_seed": 271828,
        "match_cycle_count_per_graph": True,
        "match_cycle_count_by_length_per_graph": False,
        "match_node_cycle_incidences_per_graph": False,
        "candidate_pool_stratified_by_length": True,
        "candidate_pool_includes_all_chordless_cycles": True,
        "candidate_pool_multiplier": 4,
        "maximum_dfs_states_per_length_per_graph": 2000000,
        "labels_or_metrics_used_by_selection": False,
        "exact_all_cycle": False,
        "exact_all_cycle_preprocessing_resume_allowed": False,
    }
    if control != expected_control:
        failures.append("control")
    matrix = protocol.get("matrix", {})
    if matrix != {
        "datasets": ["IMDB-BINARY", "IMDB-MULTI"],
        "outer_folds": list(range(10)),
        "initialization_seeds": [0],
        "paired_completion_required": True,
    }:
        failures.append("matrix")
    lifecycle = protocol.get("lifecycle", {})
    expected_false = (
        "automatic_retry",
        "automatic_resume",
        "seed_replacement",
        "test_target_access_before_checkpoint_freeze",
        "test_metric_in_selection",
        "tracked_worktree_mutation_allowed",
    )
    if any(lifecycle.get(key) is not False for key in expected_false):
        failures.append("lifecycle false controls")
    if (
        lifecycle.get("stage_boundaries_are_audit_checkpoints") is not True
        or lifecycle.get("automatic_continuation_after_pass") is not True
    ):
        failures.append("lifecycle continuation")
    resource = protocol.get("resource_gate", {})
    if (
        resource.get("check_after_current_graph") is not True
        or float(resource.get("maximum_wall_seconds_per_dataset", 0)) <= 0
        or float(resource.get("maximum_peak_rss_mib", 0)) <= 0
        or int(resource.get("maximum_cache_bytes_per_dataset", 0)) <= 0
    ):
        failures.append("resource gate")
    if failures:
        raise TUBudgetMatchedAllCycleError(
            "invalid budget-matched protocol: " + ", ".join(failures)
        )


def source_hashes() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for relative in SOURCE_PATHS:
        path = REPO_ROOT / relative
        if not path.is_file():
            raise TUBudgetMatchedAllCycleError(
                f"required control source missing: {relative}"
            )
        rows.append({"path": relative, "sha256": sha256_file(path)})
    return rows


def _verify_frozen_json(
    spec: Mapping[str, Any],
    *,
    identity_key: str,
    required_status: str,
) -> dict[str, Any]:
    path = repo_path(spec["path"])
    if not path.is_file():
        raise TUBudgetMatchedAllCycleError(
            f"frozen input absent: {path}"
        )
    actual_file_sha = sha256_file(path)
    if actual_file_sha != spec["file_sha256"]:
        raise TUBudgetMatchedAllCycleError(
            f"frozen input SHA mismatch: {path}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != required_status:
        raise TUBudgetMatchedAllCycleError(
            f"frozen input status mismatch: {path}"
        )
    if payload.get(identity_key) != spec["identity_sha256"]:
        raise TUBudgetMatchedAllCycleError(
            f"frozen input identity mismatch: {path}"
        )
    return {
        "path": spec["path"],
        "file_sha256": actual_file_sha,
        identity_key: payload[identity_key],
        "status": payload["status"],
    }


def verify_frozen_inputs(
    protocol: Mapping[str, Any],
    repair: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    failure_evidence = verify_frozen_failure_evidence(repair)
    frozen = protocol["frozen_inputs"]
    training = _verify_frozen_json(
        frozen["stage1_training_completion"],
        identity_key="completion_identity_sha256",
        required_status="complete",
    )
    training_audit = _verify_frozen_json(
        frozen["stage1_training_self_audit"],
        identity_key="audit_identity_sha256",
        required_status="valid",
    )
    if (
        training_audit["path"]
        != "results/tu_stage1/v2/training/self_audit.json"
    ):
        raise TUBudgetMatchedAllCycleError(
            "unexpected Stage 1 training audit path"
        )
    split_spec = frozen["split_artifact"]
    split_path = repo_path(split_spec["path"])
    if (
        not split_path.is_file()
        or sha256_file(split_path) != split_spec["file_sha256"]
    ):
        raise TUBudgetMatchedAllCycleError(
            "frozen split artifact SHA mismatch"
        )
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if (
        split.get("split_artifact_identity_sha256")
        != split_spec["identity_sha256"]
    ):
        raise TUBudgetMatchedAllCycleError(
            "frozen split artifact identity mismatch"
        )
    manifests: dict[str, Any] = {}
    for dataset, spec in frozen["chordless_cache_manifests"].items():
        path = repo_path(spec["path"])
        if not path.is_file() or sha256_file(path) != spec["file_sha256"]:
            raise TUBudgetMatchedAllCycleError(
                f"{dataset}: frozen chordless manifest SHA mismatch"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise TUBudgetMatchedAllCycleError(
                f"{dataset}: frozen chordless cache incomplete"
            )
        if (
            payload.get("manifest_identity_sha256")
            != spec["identity_sha256"]
        ):
            raise TUBudgetMatchedAllCycleError(
                f"{dataset}: frozen chordless manifest identity mismatch"
            )
        manifests[dataset] = {
            "path": spec["path"],
            "file_sha256": spec["file_sha256"],
            "manifest_identity_sha256": spec["identity_sha256"],
            "support_totals": payload["support_totals"],
        }
    if effective["structure"]["exact_all_cycle_allowed"] is not False:
        raise TUBudgetMatchedAllCycleError(
            "base protocol unexpectedly permits exact All-Cycle"
        )
    return {
        "stage1_training_completion": training,
        "stage1_training_self_audit": training_audit,
        "split_artifact": {
            "path": split_spec["path"],
            "file_sha256": split_spec["file_sha256"],
            "split_artifact_identity_sha256": split_spec[
                "identity_sha256"
            ],
        },
        "chordless_cache_manifests": manifests,
        "frozen_exact_all_failure_evidence": failure_evidence,
        "exact_all_preprocessing_resumed": False,
    }


def cycles_from_chordless_artifact(
    artifact: Mapping[str, Any],
) -> tuple[tuple[int, ...], ...]:
    payload = artifact["payload"]
    flat = [int(value) for value in payload["cycle_nodes_flat"]]
    ptr = [int(value) for value in payload["cycle_node_ptr"]]
    lengths = [int(value) for value in payload["cycle_lengths"]]
    if len(ptr) != len(lengths) + 1:
        raise TUBudgetMatchedAllCycleError(
            "chordless cycle pointer/length mismatch"
        )
    cycles: list[tuple[int, ...]] = []
    for index, length in enumerate(lengths):
        cycle = tuple(flat[ptr[index] : ptr[index + 1]])
        if len(cycle) != length or canonical_cycle(cycle) != cycle:
            raise TUBudgetMatchedAllCycleError(
                "base chordless cache contains malformed cycle"
            )
        cycles.append(cycle)
    if len(set(cycles)) != len(cycles):
        raise TUBudgetMatchedAllCycleError(
            "base chordless cache contains duplicate cycles"
        )
    return tuple(cycles)


def graph_adjacency(graph: TUGraphV1) -> tuple[frozenset[int], ...]:
    adjacency = [set() for _ in range(graph.num_nodes)]
    for left, right in zip(graph.edge_index[0], graph.edge_index[1]):
        left = int(left)
        right = int(right)
        if left == right:
            continue
        adjacency[left].add(right)
        adjacency[right].add(left)
    return tuple(frozenset(values) for values in adjacency)


def is_chordless_cycle(
    cycle: Sequence[int],
    adjacency: Sequence[set[int] | frozenset[int]],
) -> bool:
    length = len(cycle)
    for left_index in range(length):
        for right_index in range(left_index + 1, length):
            distance = right_index - left_index
            if distance in (1, length - 1):
                continue
            if int(cycle[right_index]) in adjacency[int(cycle[left_index])]:
                return False
    return True


def _hash_order_key(
    *,
    dataset: str,
    graph_index: int,
    length: int,
    seed: int,
    scope: str,
    value: Any,
) -> str:
    return hashlib.sha256(
        canonical_json(
            {
                "algorithm": SELECTION_ALGORITHM,
                "dataset": dataset,
                "graph_index": int(graph_index),
                "length": int(length),
                "sampling_seed": int(seed),
                "scope": scope,
                "value": value,
            }
        ).encode("utf-8")
    ).hexdigest()


def stream_simple_cycles_exact_length(
    adjacency: Sequence[set[int] | frozenset[int]],
    *,
    dataset: str,
    graph_index: int,
    length: int,
    sampling_seed: int,
    seeded_cycles: Iterable[Sequence[int]],
    target_pool_size: int,
    maximum_dfs_states: int,
) -> tuple[tuple[tuple[int, ...], ...], dict[str, Any]]:
    pool = {canonical_cycle(cycle) for cycle in seeded_cycles}
    if target_pool_size < len(pool):
        target_pool_size = len(pool)
    start_order = sorted(
        range(len(adjacency)),
        key=lambda value: _hash_order_key(
            dataset=dataset,
            graph_index=graph_index,
            length=length,
            seed=sampling_seed,
            scope="start",
            value=value,
        ),
    )
    neighbor_order = {
        node: sorted(
            adjacency[node],
            key=lambda value: _hash_order_key(
                dataset=dataset,
                graph_index=graph_index,
                length=length,
                seed=sampling_seed,
                scope=f"neighbor_of_{node}",
                value=value,
            ),
        )
        for node in range(len(adjacency))
    }
    states = 0
    duplicate_candidates = 0
    termination = "exhaustive"
    if len(pool) >= target_pool_size:
        termination = "candidate_budget_satisfied"
    else:
        for start in start_order:
            stack: list[tuple[int, ...]] = [(start,)]
            while stack:
                path = stack.pop()
                states += 1
                if states > int(maximum_dfs_states):
                    termination = "deterministic_state_budget_reached"
                    stack.clear()
                    break
                current = path[-1]
                if len(path) == int(length):
                    if start in adjacency[current]:
                        canonical = canonical_cycle(path)
                        if canonical in pool:
                            duplicate_candidates += 1
                        else:
                            pool.add(canonical)
                            if len(pool) >= int(target_pool_size):
                                termination = "candidate_budget_satisfied"
                                stack.clear()
                                break
                    continue
                candidates = [
                    nxt
                    for nxt in neighbor_order[current]
                    if int(nxt) > int(start) and int(nxt) not in path
                ]
                if len(path) + 1 == int(length):
                    candidates = [
                        nxt for nxt in candidates if start in adjacency[nxt]
                    ]
                for nxt in reversed(candidates):
                    stack.append((*path, int(nxt)))
            if termination in (
                "candidate_budget_satisfied",
                "deterministic_state_budget_reached",
            ):
                break
    ordered = tuple(
        sorted(
            pool,
            key=lambda cycle: _hash_order_key(
                dataset=dataset,
                graph_index=graph_index,
                length=length,
                seed=sampling_seed,
                scope="candidate_rank",
                value=cycle,
            ),
        )
    )
    return ordered, {
        "length": int(length),
        "dfs_states": int(states),
        "unique_candidates": len(ordered),
        "duplicate_candidates": int(duplicate_candidates),
        "target_pool_size": int(target_pool_size),
        "termination": termination,
    }


def select_budget_matched_cycles(
    graph: TUGraphV1,
    chordless_cycles: Sequence[Sequence[int]],
    *,
    R: int,
    sampling_seed: int,
    candidate_pool_multiplier: int,
    maximum_dfs_states_per_length: int,
) -> tuple[tuple[tuple[int, ...], ...], dict[str, Any]]:
    adjacency = graph_adjacency(graph)
    base_set = {canonical_cycle(cycle) for cycle in chordless_cycles}
    by_length: dict[int, tuple[tuple[int, ...], ...]] = {
        length: tuple(
            cycle
            for cycle in base_set
            if len(cycle) == length
        )
        for length in range(3, int(R) + 1)
    }
    target_count = len(base_set)
    length_count = int(R) - 2
    pool_target_per_length = (
        int(
            math.ceil(
                target_count
                * int(candidate_pool_multiplier)
                / length_count
            )
        )
        if target_count
        else 0
    )
    candidates: set[tuple[int, ...]] = set()
    streams: list[dict[str, Any]] = []
    for length in range(3, int(R) + 1):
        base = by_length[length]
        if target_count == 0:
            streams.append(
                {
                    "length": length,
                    "dfs_states": 0,
                    "unique_candidates": 0,
                    "duplicate_candidates": 0,
                    "target_pool_size": 0,
                    "target_chordless_cycles_at_length": 0,
                    "selected_cycles_at_length": 0,
                    "candidate_chorded_cycles": 0,
                    "selected_chorded_cycles": 0,
                    "termination": "empty_target",
                }
            )
            continue
        pool_target = max(len(base), pool_target_per_length)
        pool, stream = stream_simple_cycles_exact_length(
            adjacency,
            dataset=graph.dataset,
            graph_index=graph.graph_index,
            length=length,
            sampling_seed=sampling_seed,
            seeded_cycles=base,
            target_pool_size=pool_target,
            maximum_dfs_states=maximum_dfs_states_per_length,
        )
        candidates.update(pool)
        stream["target_chordless_cycles_at_length"] = len(base)
        stream["candidate_chorded_cycles"] = sum(
            not is_chordless_cycle(cycle, adjacency) for cycle in pool
        )
        streams.append(stream)
    if len(candidates) < target_count:
        raise TUBudgetMatchedAllCycleError(
            f"{graph.dataset} graph {graph.graph_index}: "
            "stratified candidate pool is smaller than token budget"
        )
    selected = sorted(
        candidates,
        key=lambda cycle: _hash_order_key(
            dataset=graph.dataset,
            graph_index=graph.graph_index,
            length=len(cycle),
            seed=sampling_seed,
            scope="global_token_selection_rank",
            value=cycle,
        ),
    )[:target_count]
    ordered = tuple(sorted(selected, key=lambda cycle: (len(cycle), cycle)))
    selected_set = set(ordered)
    target_by_length = Counter(len(cycle) for cycle in base_set)
    selected_by_length = Counter(len(cycle) for cycle in selected_set)
    if len(selected_set) != len(base_set):
        raise TUBudgetMatchedAllCycleError(
            "per-graph cycle-token budget matching failed"
        )
    target_incidences = sum(len(cycle) for cycle in base_set)
    selected_incidences = sum(len(cycle) for cycle in selected_set)
    selected_chordless = sum(
        is_chordless_cycle(cycle, adjacency) for cycle in ordered
    )
    for stream in streams:
        length = int(stream["length"])
        stream["selected_cycles_at_length"] = int(
            selected_by_length.get(length, 0)
        )
        stream["selected_chorded_cycles"] = sum(
            len(cycle) == length
            and not is_chordless_cycle(cycle, adjacency)
            for cycle in ordered
        )
    return ordered, {
        "target_cycle_occurrences": len(base_set),
        "selected_cycle_occurrences": len(selected_set),
        "target_node_cycle_incidences": target_incidences,
        "selected_node_cycle_incidences": selected_incidences,
        "node_cycle_incidence_delta": (
            selected_incidences - target_incidences
        ),
        "target_cycles_by_length": {
            str(length): int(target_by_length.get(length, 0))
            for length in range(3, int(R) + 1)
        },
        "selected_cycles_by_length": {
            str(length): int(selected_by_length.get(length, 0))
            for length in range(3, int(R) + 1)
        },
        "selected_chordless_cycles": int(selected_chordless),
        "selected_chorded_cycles": int(len(ordered) - selected_chordless),
        "selected_overlap_with_chordless": len(
            selected_set.intersection(base_set)
        ),
        "selected_cycle_set_equal_to_chordless": selected_set == base_set,
        "candidate_unique_cycles": sum(
            int(row["unique_candidates"]) for row in streams
        ),
        "candidate_chorded_cycles": sum(
            int(row.get("candidate_chorded_cycles", 0))
            for row in streams
        ),
        "total_dfs_states": sum(int(row["dfs_states"]) for row in streams),
        "stream_by_length": streams,
    }


def compile_graph_record(
    graph: TUGraphV1,
    base_record: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    if base_record["graph_index"] != graph.graph_index:
        raise TUBudgetMatchedAllCycleError(
            "base cache graph alignment mismatch"
        )
    chordless = cycles_from_chordless_artifact(
        base_record["structural_artifact"]
    )
    control = protocol["control"]
    selected, stats = select_budget_matched_cycles(
        graph,
        chordless,
        R=control["maximum_cycle_length"],
        sampling_seed=control["sampling_seed"],
        candidate_pool_multiplier=control["candidate_pool_multiplier"],
        maximum_dfs_states_per_length=control[
            "maximum_dfs_states_per_length_per_graph"
        ],
    )
    record: dict[str, Any] = {
        "schema": RECORD_SCHEMA,
        "dataset": graph.dataset,
        "graph_index": graph.graph_index,
        "num_nodes": graph.num_nodes,
        "simple_undirected_topology_sha256": graph.topology_sha256,
        "base_chordless_cache_record_identity_sha256": base_record[
            "cache_record_identity_sha256"
        ],
        "control_name": CONTROL_NAME,
        "control_variant": CONTROL_VARIANT,
        "selection_algorithm": SELECTION_ALGORITHM,
        "sampling_seed": control["sampling_seed"],
        "R": control["maximum_cycle_length"],
        "budget_matching": {
            "per_graph": True,
            "by_cycle_length": False,
            "cycle_occurrences": True,
            "node_cycle_incidences": False,
            "candidate_pool_stratified_by_length": True,
        },
        "selected_cycles": [list(cycle) for cycle in selected],
        "selected_cycle_set_sha256": sha256_payload(selected),
        "statistics": {
            **stats,
            "compilation_wall_seconds": time.perf_counter() - started,
        },
        "selection_read_labels": False,
        "selection_read_validation_or_test_metrics": False,
        "exact_all_cycle": False,
        "exact_all_preprocessing_resumed": False,
    }
    record["record_identity_sha256"] = sha256_payload(record)
    return record


def validate_graph_record(
    record: Mapping[str, Any],
    *,
    graph: TUGraphV1,
    base_record: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    candidate = dict(record)
    identity = candidate.pop("record_identity_sha256", None)
    if identity != sha256_payload(candidate):
        raise TUBudgetMatchedAllCycleError(
            "budget-matched record identity mismatch"
        )
    if candidate.get("schema") != RECORD_SCHEMA:
        raise TUBudgetMatchedAllCycleError(
            "budget-matched record schema mismatch"
        )
    expected = {
        "dataset": graph.dataset,
        "graph_index": graph.graph_index,
        "num_nodes": graph.num_nodes,
        "simple_undirected_topology_sha256": graph.topology_sha256,
        "base_chordless_cache_record_identity_sha256": base_record[
            "cache_record_identity_sha256"
        ],
        "control_name": CONTROL_NAME,
        "control_variant": CONTROL_VARIANT,
        "selection_algorithm": SELECTION_ALGORITHM,
        "sampling_seed": protocol["control"]["sampling_seed"],
        "R": protocol["control"]["maximum_cycle_length"],
        "selection_read_labels": False,
        "selection_read_validation_or_test_metrics": False,
        "exact_all_cycle": False,
        "exact_all_preprocessing_resumed": False,
    }
    for key, value in expected.items():
        if candidate.get(key) != value:
            raise TUBudgetMatchedAllCycleError(
                f"budget-matched record {key} mismatch"
            )
    cycles = tuple(
        tuple(int(node) for node in cycle)
        for cycle in candidate["selected_cycles"]
    )
    if len(cycles) != len(set(cycles)):
        raise TUBudgetMatchedAllCycleError(
            "budget-matched record has duplicate cycles"
        )
    adjacency = graph_adjacency(graph)
    for cycle in cycles:
        if (
            len(cycle) < 3
            or len(cycle) > int(protocol["control"]["maximum_cycle_length"])
            or canonical_cycle(cycle) != cycle
        ):
            raise TUBudgetMatchedAllCycleError(
                "budget-matched record has malformed cycle"
            )
        for index, node in enumerate(cycle):
            nxt = cycle[(index + 1) % len(cycle)]
            if nxt not in adjacency[node]:
                raise TUBudgetMatchedAllCycleError(
                    "budget-matched cycle references a missing edge"
                )
    if candidate["selected_cycle_set_sha256"] != sha256_payload(cycles):
        raise TUBudgetMatchedAllCycleError(
            "budget-matched cycle-set SHA mismatch"
        )
    chordless = cycles_from_chordless_artifact(
        base_record["structural_artifact"]
    )
    if len(chordless) != len(cycles):
        raise TUBudgetMatchedAllCycleError(
            "budget-matched record violates per-graph token budget"
        )
    stats = candidate["statistics"]
    if (
        stats["target_cycle_occurrences"]
        != stats["selected_cycle_occurrences"]
        or stats["selected_cycle_occurrences"] != len(cycles)
        or stats["selected_node_cycle_incidences"] != sum(map(len, cycles))
        or stats["node_cycle_incidence_delta"]
        != (
            stats["selected_node_cycle_incidences"]
            - stats["target_node_cycle_incidences"]
        )
    ):
        raise TUBudgetMatchedAllCycleError(
            "budget-matched record statistics mismatch"
        )
    candidate["record_identity_sha256"] = identity
    return candidate


def _graph_record_path(
    root: Path, dataset: str, graph_index: int
) -> Path:
    return root / dataset / "graphs" / f"{graph_index:06d}.json"


def _check_application_resource_gate(
    protocol: Mapping[str, Any],
    *,
    dataset_root: Path,
    started: float,
) -> None:
    gate = protocol["resource_gate"]
    elapsed = time.perf_counter() - started
    if elapsed > float(gate["maximum_wall_seconds_per_dataset"]):
        raise TUBudgetMatchedAllCycleError(
            "maximum_wall_seconds_per_dataset exceeded: "
            f"observed={elapsed} "
            f"limit={gate['maximum_wall_seconds_per_dataset']}"
        )
    rss = peak_rss_mib()
    if rss > float(gate["maximum_peak_rss_mib"]):
        raise TUBudgetMatchedAllCycleError(
            "maximum_peak_rss_mib exceeded: "
            f"observed={rss} limit={gate['maximum_peak_rss_mib']}"
        )
    cache_bytes = directory_bytes(dataset_root)
    if cache_bytes > int(gate["maximum_cache_bytes_per_dataset"]):
        raise TUBudgetMatchedAllCycleError(
            "maximum_cache_bytes_per_dataset exceeded: "
            f"observed={cache_bytes} "
            f"limit={gate['maximum_cache_bytes_per_dataset']}"
        )


def build_cache_stage(
    protocol: Mapping[str, Any],
    repair: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    before = tracked_state()
    if not before["unstaged_diff_empty"] or not before["staged_diff_empty"]:
        raise TUBudgetMatchedAllCycleError(
            "tracked worktree dirty before control cache build"
        )
    frozen = verify_frozen_inputs(protocol, repair, effective)
    root = repo_path(protocol["outputs"]["cache_root"])
    if root.exists():
        return audit_cache_stage(protocol, repair, effective)
    root.mkdir(parents=True, exist_ok=False)
    dataset_audits: dict[str, Any] = {}
    try:
        for dataset in protocol["matrix"]["datasets"]:
            graphs = load_tu_graphs(
                effective["datasets"]["root"],
                dataset,
                effective["datasets"]["expected_graph_counts"][dataset],
            )
            base_records = load_cached_records(
                effective["outputs"]["cache_root"],
                dataset=dataset,
                graphs=graphs,
                K=effective["structure"]["K"],
                R=effective["structure"]["R"],
            )
            dataset_root = root / dataset
            (dataset_root / "graphs").mkdir(parents=True, exist_ok=False)
            started = time.perf_counter()
            rows: list[dict[str, Any]] = []
            totals: Counter[str] = Counter()
            termination: Counter[str] = Counter()
            for graph, base_record in zip(graphs, base_records):
                record = compile_graph_record(
                    graph, base_record, protocol=protocol
                )
                path = _graph_record_path(root, dataset, graph.graph_index)
                write_once_or_identical(path, record)
                stats = record["statistics"]
                for key in (
                    "target_cycle_occurrences",
                    "selected_cycle_occurrences",
                    "target_node_cycle_incidences",
                    "selected_node_cycle_incidences",
                    "node_cycle_incidence_delta",
                    "selected_chordless_cycles",
                    "selected_chorded_cycles",
                    "selected_overlap_with_chordless",
                    "candidate_unique_cycles",
                    "candidate_chorded_cycles",
                    "total_dfs_states",
                ):
                    totals[key] += int(stats[key])
                for stream in stats["stream_by_length"]:
                    termination[stream["termination"]] += 1
                rows.append(
                    {
                        "graph_index": graph.graph_index,
                        "topology_sha256": graph.topology_sha256,
                        "file_sha256": sha256_file(path),
                        "record_identity_sha256": record[
                            "record_identity_sha256"
                        ],
                        "selected_cycle_set_sha256": record[
                            "selected_cycle_set_sha256"
                        ],
                    }
                )
                atomic_json(
                    dataset_root / "progress.json",
                    {
                        "status": "running",
                        "dataset": dataset,
                        "completed_graphs": len(rows),
                        "last_completed_graph_index": graph.graph_index,
                        "automatic_resume_allowed": False,
                        "exact_all_preprocessing_resumed": False,
                    },
                )
                _check_application_resource_gate(
                    protocol,
                    dataset_root=dataset_root,
                    started=started,
                )
            manifest: dict[str, Any] = {
                "schema": MANIFEST_SCHEMA,
                "status": "complete",
                "dataset": dataset,
                "graph_count": len(graphs),
                "K": effective["structure"]["K"],
                "R": effective["structure"]["R"],
                "control_name": CONTROL_NAME,
                "control_variant": CONTROL_VARIANT,
                "selection_algorithm": SELECTION_ALGORITHM,
                "protocol_payload_sha256": protocol[
                    "protocol_payload_sha256"
                ],
                "base_chordless_manifest_file_sha256": frozen[
                    "chordless_cache_manifests"
                ][dataset]["file_sha256"],
                "graph_records_sha256": sha256_payload(rows),
                "support_totals": dict(totals),
                "stream_termination_counts": dict(termination),
                "compile_wall_seconds": time.perf_counter() - started,
                "peak_rss_mib": peak_rss_mib(),
                "logical_cache_bytes_before_manifest": directory_bytes(
                    dataset_root
                ),
                "selection_read_labels": False,
                "selection_read_validation_or_test_metrics": False,
                "exact_all_cycle": False,
                "exact_all_preprocessing_resumed": False,
                "automatic_resume_triggered": False,
                "automatic_retry_triggered": False,
            }
            manifest["manifest_identity_sha256"] = sha256_payload(
                manifest
            )
            write_once_or_identical(
                dataset_root / "manifest.json", manifest
            )
            atomic_json(
                dataset_root / "progress.json",
                {
                    "status": "complete",
                    "dataset": dataset,
                    "completed_graphs": len(graphs),
                    "last_completed_graph_index": len(graphs) - 1,
                    "manifest_identity_sha256": manifest[
                        "manifest_identity_sha256"
                    ],
                    "automatic_resume_allowed": False,
                    "exact_all_preprocessing_resumed": False,
                },
            )
            dataset_audits[dataset] = audit_dataset_cache(
                protocol,
                effective,
                dataset=dataset,
            )
    except Exception as error:
        atomic_json(
            root / "failure_receipt.json",
            {
                "schema": {
                    "name": "csgnn_tu_budget_matched_all_cycle_cache_failure",
                    "version": 1,
                },
                "status": "failed",
                "RC": 1,
                "error_type": type(error).__name__,
                "error": str(error),
                "automatic_retry_triggered": False,
                "automatic_resume_triggered": False,
                "exact_all_preprocessing_resumed": False,
            },
        )
        raise
    after = tracked_state()
    if after != before:
        raise TUBudgetMatchedAllCycleError(
            "unexpected tracked-worktree mutation during cache build"
        )
    receipt: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_cache_completion",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "dataset_audits": dataset_audits,
        "frozen_input_identities": frozen,
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "source_hashes": source_hashes(),
        "tracked_state_before": before,
        "tracked_state_after": after,
        "selection_read_labels": False,
        "selection_read_validation_or_test_metrics": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    write_once_or_identical(root / "completion_receipt.json", receipt)
    audit: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_cache_self_audit",
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(root / "completion_receipt.json"),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "dataset_audit_identities": {
            dataset: row["audit_identity_sha256"]
            for dataset, row in dataset_audits.items()
        },
        "cycle_token_budgets_exactly_matched": True,
        "incidence_budgets_matched": False,
        "tracked_worktree_mutated": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "self_audit.json", audit)
    return audit


def audit_dataset_cache(
    protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
    *,
    dataset: str,
) -> dict[str, Any]:
    root = repo_path(protocol["outputs"]["cache_root"])
    dataset_root = root / dataset
    manifest_path = dataset_root / "manifest.json"
    if not manifest_path.is_file():
        raise TUBudgetMatchedAllCycleError(
            f"{dataset}: control cache manifest absent"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema") != MANIFEST_SCHEMA
        or manifest.get("status") != "complete"
        or manifest.get("protocol_payload_sha256")
        != protocol["protocol_payload_sha256"]
    ):
        raise TUBudgetMatchedAllCycleError(
            f"{dataset}: control cache manifest mismatch"
        )
    identity = manifest.pop("manifest_identity_sha256", None)
    if identity != sha256_payload(manifest):
        raise TUBudgetMatchedAllCycleError(
            f"{dataset}: control manifest identity mismatch"
        )
    manifest["manifest_identity_sha256"] = identity
    graphs = load_tu_graphs(
        effective["datasets"]["root"],
        dataset,
        effective["datasets"]["expected_graph_counts"][dataset],
    )
    base_records = load_cached_records(
        effective["outputs"]["cache_root"],
        dataset=dataset,
        graphs=graphs,
        K=effective["structure"]["K"],
        R=effective["structure"]["R"],
    )
    rows: list[dict[str, Any]] = []
    totals: Counter[str] = Counter()
    for graph, base_record in zip(graphs, base_records):
        path = _graph_record_path(root, dataset, graph.graph_index)
        if not path.is_file():
            raise TUBudgetMatchedAllCycleError(
                f"{dataset}: control graph record absent: {graph.graph_index}"
            )
        record = validate_graph_record(
            json.loads(path.read_text(encoding="utf-8")),
            graph=graph,
            base_record=base_record,
            protocol=protocol,
        )
        stats = record["statistics"]
        for key in manifest["support_totals"]:
            if key in stats:
                totals[key] += int(stats[key])
        rows.append(
            {
                "graph_index": graph.graph_index,
                "topology_sha256": graph.topology_sha256,
                "file_sha256": sha256_file(path),
                "record_identity_sha256": record[
                    "record_identity_sha256"
                ],
                "selected_cycle_set_sha256": record[
                    "selected_cycle_set_sha256"
                ],
            }
        )
    if sha256_payload(rows) != manifest["graph_records_sha256"]:
        raise TUBudgetMatchedAllCycleError(
            f"{dataset}: graph-record collection digest mismatch"
        )
    for key, value in manifest["support_totals"].items():
        if int(totals[key]) != int(value):
            raise TUBudgetMatchedAllCycleError(
                f"{dataset}: support total mismatch: {key}"
            )
    if totals["target_cycle_occurrences"] != totals[
        "selected_cycle_occurrences"
    ]:
        raise TUBudgetMatchedAllCycleError(
            f"{dataset}: global budget matching failed"
        )
    audit: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_dataset_audit",
            "version": 1,
        },
        "status": "valid",
        "dataset": dataset,
        "graph_count": len(rows),
        "manifest_file_sha256": sha256_file(manifest_path),
        "manifest_identity_sha256": identity,
        "support_totals": dict(totals),
        "cycle_token_budgets_exactly_matched": True,
        "incidence_budgets_matched": False,
        "selection_read_labels": False,
        "selection_read_validation_or_test_metrics": False,
        "exact_all_preprocessing_resumed": False,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    return audit


def audit_cache_stage(
    protocol: Mapping[str, Any],
    repair: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    verify_frozen_inputs(protocol, repair, effective)
    datasets = {
        dataset: audit_dataset_cache(
            protocol, effective, dataset=dataset
        )
        for dataset in protocol["matrix"]["datasets"]
    }
    root = repo_path(protocol["outputs"]["cache_root"])
    completion_path = root / "completion_receipt.json"
    self_audit_path = root / "self_audit.json"
    if not completion_path.is_file() or not self_audit_path.is_file():
        raise TUBudgetMatchedAllCycleError(
            "control cache stage receipt absent"
        )
    completion = json.loads(
        completion_path.read_text(encoding="utf-8")
    )
    self_audit = json.loads(
        self_audit_path.read_text(encoding="utf-8")
    )
    if (
        completion.get("status") != "complete"
        or completion.get("RC") != 0
        or self_audit.get("status") != "valid"
        or self_audit.get("receipt_sha256")
        != sha256_file(completion_path)
    ):
        raise TUBudgetMatchedAllCycleError(
            "control cache completion audit invalid"
        )
    return {
        "status": "valid",
        "dataset_audits": datasets,
        "completion_identity_sha256": completion[
            "completion_identity_sha256"
        ],
        "audit_identity_sha256": self_audit[
            "audit_identity_sha256"
        ],
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }


def load_budget_records(
    protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
    *,
    dataset: str,
    graphs: Sequence[TUGraphV1],
    base_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if len(graphs) != len(base_records):
        raise TUBudgetMatchedAllCycleError(
            "graph/base-cache count mismatch"
        )
    root = repo_path(protocol["outputs"]["cache_root"])
    records: list[dict[str, Any]] = []
    for graph, base_record in zip(graphs, base_records):
        path = _graph_record_path(root, dataset, graph.graph_index)
        records.append(
            validate_graph_record(
                json.loads(path.read_text(encoding="utf-8")),
                graph=graph,
                base_record=base_record,
                protocol=protocol,
            )
        )
    return records


def replace_batch_cycles(
    batch: PreparedBatchV1,
    *,
    budget_records: Sequence[Mapping[str, Any]],
    hidden_dim: int,
    K: int,
    R: int,
) -> PreparedBatchV1:
    structural = batch.runtime_batch
    if len(budget_records) != len(batch.graph_indices):
        raise TUBudgetMatchedAllCycleError(
            "runtime control record count mismatch"
        )
    flat_nodes: list[int] = []
    cycle_ptr = [0]
    lengths: list[int] = []
    incidence_nodes: list[int] = []
    incidence_cycles: list[int] = []
    cycle_edge_ids: list[int] = []
    graph_cycle_ptr = [0]
    semantic_digests: list[str] = []
    preprocessing_ids: list[str] = []
    cycle_id = 0
    for graph_id, (graph_index, record) in enumerate(
        zip(batch.graph_indices, budget_records)
    ):
        if record["graph_index"] != int(graph_index):
            raise TUBudgetMatchedAllCycleError(
                "runtime control graph index mismatch"
            )
        node_offset = int(structural.node_ptr[graph_id])
        edge_left = int(structural.graph_undirected_edge_ptr[graph_id])
        edge_right = int(
            structural.graph_undirected_edge_ptr[graph_id + 1]
        )
        edge_ids: dict[tuple[int, int], int] = {}
        for edge_id in range(edge_left, edge_right):
            left = (
                int(structural.undirected_edge_pairs[0, edge_id])
                - node_offset
            )
            right = (
                int(structural.undirected_edge_pairs[1, edge_id])
                - node_offset
            )
            edge_ids[tuple(sorted((left, right)))] = edge_id
        for raw_cycle in record["selected_cycles"]:
            cycle = tuple(int(node) for node in raw_cycle)
            if canonical_cycle(cycle) != cycle:
                raise TUBudgetMatchedAllCycleError(
                    "runtime sidecar contains noncanonical cycle"
                )
            flat_nodes.extend(node + node_offset for node in cycle)
            lengths.append(len(cycle))
            for index, node in enumerate(cycle):
                nxt = cycle[(index + 1) % len(cycle)]
                edge_key = tuple(sorted((node, nxt)))
                if edge_key not in edge_ids:
                    raise TUBudgetMatchedAllCycleError(
                        "runtime sidecar references missing original edge"
                    )
                cycle_edge_ids.append(edge_ids[edge_key])
                incidence_nodes.append(node + node_offset)
                incidence_cycles.append(cycle_id)
            cycle_ptr.append(len(flat_nodes))
            cycle_id += 1
        graph_cycle_ptr.append(cycle_id)
        semantic_digests.append(
            sha256_payload(
                {
                    "selection_algorithm": SELECTION_ALGORITHM,
                    "record_identity_sha256": record[
                        "record_identity_sha256"
                    ],
                    "K": int(K),
                    "R": int(R),
                    "exact_all_cycle": False,
                }
            )
        )
        preprocessing_ids.append(
            f"{SELECTION_ALGORITHM}__{record['record_identity_sha256'][:16]}"
        )
    device = structural.node_hidden.device
    cycle_nodes_tensor = torch.tensor(
        flat_nodes, dtype=torch.long, device=device
    )
    cycle_ptr_tensor = torch.tensor(
        cycle_ptr, dtype=torch.long, device=device
    )
    lengths_tensor = torch.tensor(
        lengths, dtype=torch.long, device=device
    )
    incidence = torch.tensor(
        [incidence_nodes, incidence_cycles],
        dtype=torch.long,
        device=device,
    ).reshape(2, -1)
    cycle_edge_tensor = torch.tensor(
        cycle_edge_ids, dtype=torch.long, device=device
    )
    segments = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.long, device=device),
        torch.diff(cycle_ptr_tensor),
    )
    support = torch.zeros_like(structural.cycle_support_mask)
    if incidence_nodes:
        support[incidence[0]] = True
    replacement = replace(
        structural,
        cycle_nodes_flat=cycle_nodes_tensor,
        cycle_node_ptr=cycle_ptr_tensor,
        cycle_lengths=lengths_tensor,
        cycle_incidence_index=incidence,
        cycle_edge_undirected_ids=cycle_edge_tensor,
        cycle_node_segment_ids=segments,
        cycle_edge_segment_ids=segments.clone(),
        cycle_incidence_node_ids=incidence[0],
        cycle_incidence_cycle_ids=incidence[1],
        cycle_support_mask=support,
        graph_cycle_ptr=torch.tensor(
            graph_cycle_ptr, dtype=torch.long, device=device
        ),
        semantic_spec_sha256_by_graph=tuple(semantic_digests),
        preprocessing_id_by_graph=tuple(preprocessing_ids),
    )
    validate_csgnn_batch_v4(
        replacement, hidden_dim=hidden_dim, K=K, R=R
    )
    if not torch.equal(
        replacement.original_edge_index, structural.original_edge_index
    ):
        raise TUBudgetMatchedAllCycleError(
            "control replacement modified original edges"
        )
    for level in structural.hop_edge_index_by_level:
        if not torch.equal(
            replacement.hop_edge_index_by_level[level],
            structural.hop_edge_index_by_level[level],
        ):
            raise TUBudgetMatchedAllCycleError(
                "control replacement modified distance support"
            )
    return replace(batch, runtime_batch=replacement)


def collate_budget_indices(
    *,
    indices: Sequence[int],
    role: str,
    graphs: Sequence[TUGraphV1],
    base_records: Sequence[Mapping[str, Any]],
    budget_records: Sequence[Mapping[str, Any]],
    hidden_dim: int,
    K: int,
    R: int,
    probe: Any,
) -> PreparedBatchV1:
    prepared = collate_indices(
        indices=indices,
        role=role,
        graphs=graphs,
        cache_records=base_records,
        hidden_dim=hidden_dim,
        K=K,
        R=R,
        probe=probe,
    )
    selected = [budget_records[int(index)] for index in indices]
    return replace_batch_cycles(
        prepared,
        budget_records=selected,
        hidden_dim=hidden_dim,
        K=K,
        R=R,
    )
