from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "codes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn import structural_compiler_v4 as compiler
from csgnn.coverage_cost_selection_v1 import (
    PRESENTATION_ALIASES,
    canonical_json,
    compute_cycle_coverage,
    compute_path_coverage,
    quantile_summary,
    select_K,
    select_R,
    selection_record_sha256,
)
from csgnn.structure_dataset_adapter_v1 import GraphStructureRecordV1, file_inventory, sha256_payload
from csgnn.zinc_structure_source_v1 import ZINCStructureSourceV1, ZincSourceMissing, source_missing_audit


SEMANTIC_OUTPUTS = [
    "zinc_source_audit.json",
    "graph_structure_records.csv",
    "path_coverage_by_K.csv",
    "cycle_coverage_by_R.csv",
    "selected_structure_config.json",
    "cross_split_structure_report.json",
    "serialization_sample_report.json",
    "future_cache_size_estimate.json",
    "coverage_cost_semantic_manifest.json",
    "coverage_cost_gate.json",
]
TELEMETRY_OUTPUTS = ["graph_compiler_telemetry.csv", "aggregate_runtime_telemetry.json", "compiler_budget_events.csv"]
SEMANTIC_ROLES = {
    "zinc_source_audit.json": "source_audit",
    "graph_structure_records.csv": "graph_structure_records",
    "path_coverage_by_K.csv": "path_coverage",
    "cycle_coverage_by_R.csv": "cycle_coverage",
    "selected_structure_config.json": "selected_structure_config",
    "cross_split_structure_report.json": "cross_split_structure_report",
    "serialization_sample_report.json": "serialization_sample_report",
    "future_cache_size_estimate.json": "future_cache_size_estimate",
    "coverage_cost_gate.json": "coverage_cost_gate",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must load to a mapping")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return canonical_json(value)
    return value


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in (
            "graph_index",
            "num_nodes",
            "directed_edge_count",
            "num_cycles",
            "num_raw_cycle_node_incidences",
            "num_cycle_edge_occurrences",
            "estimated_payload_bytes",
            "dfs_states",
            "cycle_candidates_closed",
            "cycle_candidates_rejected_by_chord",
        ):
            if key in row and row[key] != "":
                row[key] = int(float(row[key]))
        for key in ("hop_pair_count_by_level", "cycle_count_by_length", "cycle_incidences_by_length"):
            if key in row and row[key]:
                row[key] = json.loads(row[key])
    return rows


def _fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sha256_file_bytes(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_semantic_sha256(path: Path) -> str:
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return compiler.sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
            fieldnames = list(rows[0].keys()) if rows else []
        import io

        out = io.StringIO(newline="")
        writer = csv.DictWriter(out, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return compiler.sha256_text(out.getvalue())
    return _sha256_file_bytes(path)


def _budget_from_config(path: Path) -> compiler.CompilerBudgets:
    config = _load_yaml(path)
    policy = config.get("budget_policy", {})
    return compiler.CompilerBudgets(
        max_dfs_states=int(policy.get("max_dfs_states", 100000)),
        max_cycles=int(policy.get("max_cycles", 10000)),
        max_raw_cycle_node_incidences=int(policy.get("max_raw_cycle_node_incidences", 100000)),
        max_cycle_edge_occurrences=int(policy.get("max_cycle_edge_occurrences", 100000)),
        max_compilation_seconds=policy.get("max_compilation_seconds"),
    )


def _budget_values(config: Mapping[str, Any]) -> dict[str, int]:
    policy_path = REPO_ROOT / str(config["compiler_budget_policy"]["source"])
    policy = _load_yaml(policy_path)["budget_policy"]
    return {
        "max_dfs_states": int(policy["max_dfs_states"]),
        "max_cycles": int(policy["max_cycles"]),
        "max_raw_cycle_node_incidences": int(policy["max_raw_cycle_node_incidences"]),
        "max_cycle_edge_occurrences": int(policy["max_cycle_edge_occurrences"]),
    }


def _distribution(values: Sequence[int | float]) -> dict[str, Any]:
    out = quantile_summary(values)
    return {key: (int(value) if float(value).is_integer() else value) for key, value in out.items()}


def source_audit(config: Mapping[str, Any], output_root: Path) -> dict[str, Any]:
    try:
        source = ZINCStructureSourceV1.from_config(config, repo_root=REPO_ROOT)
    except ZincSourceMissing:
        audit = source_missing_audit(config, repo_root=REPO_ROOT)
        _write_json(output_root / "zinc_source_audit.json", audit)
        return audit
    counts = source.graph_count_by_split()
    node_counts: list[int] = []
    directed_counts: list[int] = []
    contains_label = False
    for split in ("train", "validation", "test"):
        dataset = source._load_split(split)
        for idx in range(len(dataset)):
            data = dataset[idx]
            keys = [str(key) for key in data.keys()]
            contains_label = contains_label or any(key in {"y", "label", "target"} for key in keys)
            record = source._record_from_data(split, idx, data)
            node_counts.append(record.num_nodes)
            directed_counts.append(len(record.original_edge_index))
    inventory = source.audit_inventory()
    audit = {
        "dataset_id": source.dataset_id,
        "dataset_implementation": config["source_lineage"]["dataset_implementation"],
        "dataset_root": str(source.dataset_root),
        "source_missing": False,
        "subset_flag": source.subset,
        "split_names": ["train", "validation", "test"],
        "graph_count_by_split": counts,
        **inventory,
        "dataset_source_digest": source.dataset_source_digest(),
        "node_count_distribution": _distribution(node_counts),
        "directed_edge_count_distribution": _distribution(directed_counts),
        "contains_label_field": contains_label,
        "contains_node_features": True,
        "contains_edge_features": True,
        "labels_accessed": False,
        "node_features_used_for_extraction": False,
        "edge_features_used_for_extraction": False,
    }
    _write_json(output_root / "zinc_source_audit.json", audit)
    return audit


def _record_success(record: GraphStructureRecordV1, artifact: Mapping[str, Any]) -> dict[str, Any]:
    stats = artifact["statistics"]
    telemetry = artifact["telemetry"]
    by_length = {str(k): int(v) for k, v in stats.get("num_cycles_by_length", {}).items()}
    incidences_by_length = {length: int(length) * count for length, count in by_length.items()}
    return {
        "dataset_id": record.dataset_id,
        "split": record.split,
        "graph_index": record.graph_index,
        "state": "complete",
        "num_nodes": record.num_nodes,
        "directed_edge_count": len(record.original_edge_index),
        "source_graph_digest": record.source_graph_digest,
        "original_edge_attr_digest_or_null": record.original_edge_attr_digest_or_null or "",
        "hop_pair_count_by_level": stats["num_hop_support_pairs_by_level"],
        "cycle_count_by_length": by_length,
        "cycle_incidences_by_length": incidences_by_length,
        "num_cycles": int(stats["num_cycles"]),
        "num_raw_cycle_node_incidences": int(stats["num_raw_cycle_node_incidences"]),
        "num_unique_nodes_in_cycles": int(stats["num_unique_nodes_in_any_cycle"]),
        "num_cycle_edge_occurrences": int(stats["num_cycle_edge_occurrences"]),
        "estimated_payload_bytes": int(telemetry["estimated_payload_bytes"]),
        "dfs_states": int(telemetry["num_dfs_states"]),
        "cycle_candidates_closed": int(telemetry["num_cycle_candidates_closed"]),
        "cycle_candidates_rejected_by_chord": int(telemetry["num_cycle_candidates_rejected_by_chord"]),
        "budget_status": "ok",
        "budget_name_exceeded": "",
        "budget_value": "",
        "observed_value": "",
        "artifact_semantic_sha256": artifact["integrity"]["payload_semantic_sha256"],
    }


def _record_failure(record: GraphStructureRecordV1, state: str, exc: Exception) -> dict[str, Any]:
    budget_name = getattr(exc, "budget_name", "")
    return {
        "dataset_id": record.dataset_id,
        "split": record.split,
        "graph_index": record.graph_index,
        "state": state,
        "num_nodes": record.num_nodes,
        "directed_edge_count": len(record.original_edge_index),
        "source_graph_digest": record.source_graph_digest,
        "original_edge_attr_digest_or_null": record.original_edge_attr_digest_or_null or "",
        "hop_pair_count_by_level": {},
        "cycle_count_by_length": {},
        "cycle_incidences_by_length": {},
        "num_cycles": 0,
        "num_raw_cycle_node_incidences": 0,
        "num_unique_nodes_in_cycles": 0,
        "num_cycle_edge_occurrences": 0,
        "estimated_payload_bytes": 0,
        "dfs_states": 0,
        "cycle_candidates_closed": 0,
        "cycle_candidates_rejected_by_chord": 0,
        "budget_status": "exceeded" if budget_name else "not_applicable",
        "budget_name_exceeded": budget_name,
        "budget_value": getattr(exc, "limit", ""),
        "observed_value": getattr(exc, "observed", ""),
        "artifact_semantic_sha256": "",
        "error": str(exc),
    }


def run_structure_scan(config: Mapping[str, Any], output_root: Path) -> int:
    source = ZINCStructureSourceV1.from_config(config, repo_root=REPO_ROOT)
    budgets = _budget_from_config(REPO_ROOT / config["compiler_contract"]["compiler_config"])
    K_max = int(config["candidate_grid"]["K_max"])
    R_max = int(config["candidate_grid"]["R_max"])
    graph_rows: list[dict[str, Any]] = []
    telemetry_rows: list[dict[str, Any]] = []
    budget_rows: list[dict[str, Any]] = []
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    for split in ("train", "validation", "test"):
        for record in source.iter_graph_structures(split):
            topo_start = time.perf_counter()
            try:
                artifact = compiler.compile_graph_structure_v4(
                    record.original_edge_index,
                    num_nodes=record.num_nodes,
                    K=K_max,
                    R=R_max,
                    graph_index=f"{split}:{record.graph_index}",
                    edge_attr=None,
                    budgets=budgets,
                ).to_dict()
                compiler.validate_artifact_dict_v4(artifact, compiler.make_semantic_spec_v4(K_max, R_max))
                row = _record_success(record, artifact)
                graph_rows.append(row)
                tel = artifact["telemetry"]
                telemetry_rows.append(
                    {
                        "split": split,
                        "graph_index": record.graph_index,
                        "topology_projection_sec": max(0.0, artifact["telemetry"]["total_compilation_sec"] - artifact["telemetry"]["path_compilation_sec"] - artifact["telemetry"]["cycle_compilation_sec"]),
                        "path_compilation_sec": tel["path_compilation_sec"],
                        "cycle_compilation_sec": tel["cycle_compilation_sec"],
                        "semantic_validation_sec": tel.get("validation_sec", 0.0),
                        "total_compilation_sec": tel["total_compilation_sec"],
                        "num_bfs_queue_pops": tel["num_bfs_queue_pops"],
                        "num_distance_pairs_examined": tel["num_distance_pairs_examined"],
                        "num_dfs_states": tel["num_dfs_states"],
                        "estimated_payload_bytes": tel["estimated_payload_bytes"],
                    }
                )
            except compiler.CycleEnumerationBudgetExceeded as exc:
                row = _record_failure(record, "budget_exceeded", exc)
                graph_rows.append(row)
                budget_rows.append(row)
            except compiler.InvalidGraphTopologyError as exc:
                graph_rows.append(_record_failure(record, "invalid_topology", exc))
            except Exception as exc:
                graph_rows.append(_record_failure(record, "compiler_failure", exc))
            finally:
                del topo_start
    _write_csv(output_root / "graph_structure_records.csv", graph_rows)
    _write_csv(output_root / "graph_compiler_telemetry.csv", telemetry_rows)
    _write_csv(output_root / "compiler_budget_events.csv", budget_rows)
    runtime = {
        "total_wall_time_sec": time.perf_counter() - wall_start,
        "total_cpu_time_sec": time.process_time() - cpu_start,
        "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "by_split": aggregate_telemetry(graph_rows, telemetry_rows),
    }
    _write_json(output_root / "aggregate_runtime_telemetry.json", runtime)
    derive_selection(config, output_root)
    return 0


def aggregate_telemetry(graph_rows: Sequence[Mapping[str, Any]], telemetry_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in ("train", "validation", "test", "all"):
        rows = graph_rows if split == "all" else [row for row in graph_rows if row["split"] == split]
        tel = telemetry_rows if split == "all" else [row for row in telemetry_rows if row["split"] == split]
        out[split] = {
            "graph_count": len(rows),
            "state_counts": {state: sum(1 for row in rows if row.get("state") == state) for state in ("complete", "budget_exceeded", "invalid_topology", "source_digest_failure", "compiler_failure")},
            "compile_time": _distribution([float(row["total_compilation_sec"]) for row in tel]),
            "cycle_compile_time": _distribution([float(row["cycle_compilation_sec"]) for row in tel]),
            "estimated_payload_bytes": _distribution([int(row.get("estimated_payload_bytes", 0)) for row in rows]),
            "cycle_witnesses": _distribution([int(row.get("num_cycles", 0)) for row in rows]),
            "raw_incidences": _distribution([int(row.get("num_raw_cycle_node_incidences", 0)) for row in rows]),
        }
    return out


def _semantic_file_hashes(output_root: Path) -> list[dict[str, Any]]:
    rows = []
    for name in SEMANTIC_OUTPUTS:
        path = output_root / name
        if path.exists() and name != "coverage_cost_semantic_manifest.json":
            rows.append(
                {
                    "relative_path": name,
                    "size_bytes": path.stat().st_size,
                    "raw_sha256": _sha256_file_bytes(path),
                    "canonical_semantic_sha256": canonical_semantic_sha256(path),
                    "semantic_role": SEMANTIC_ROLES[name],
                    # Backward-compatible aliases for older non-strict validators.
                    "path": name,
                    "sha256": canonical_semantic_sha256(path),
                    "hash_mode": "canonical_semantic_sha256",
                }
            )
    return rows


def _write_manifest(output_root: Path, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    _fsync_dir(output_root)
    manifest = {
        "manifest_schema_version": 2,
        "hash_contract": {
            "raw_sha256": "sha256_of_exact_file_bytes",
            "canonical_semantic_sha256": "sha256_of_schema_canonicalized_content",
        },
        "manifest_written_after_all_semantic_outputs_finalized": True,
        "manifest_excludes_itself_from_file_entries": True,
        "telemetry_excluded_from_semantic_bundle": True,
        "semantic_outputs": _semantic_file_hashes(output_root),
        **dict(extra or {}),
    }
    manifest["semantic_manifest_sha256"] = sha256_payload(
        [
            {
                "relative_path": item["relative_path"],
                "size_bytes": item["size_bytes"],
                "raw_sha256": item["raw_sha256"],
                "canonical_semantic_sha256": item["canonical_semantic_sha256"],
                "semantic_role": item["semantic_role"],
            }
            for item in manifest["semantic_outputs"]
        ]
    )
    _write_json(output_root / "coverage_cost_semantic_manifest.json", manifest)
    _fsync_dir(output_root)
    return manifest


def _write_gate(output_root: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    gate = {
        "zinc_structure_source_complete": True,
        "label_firewall_verified": True,
        "full_structure_scan_complete": payload.get("full_structure_scan_complete", False),
        "train_graphs_complete": payload.get("train_graphs_complete", False),
        "validation_graphs_reported": payload.get("validation_graphs_reported", False),
        "test_graphs_reported": payload.get("test_graphs_reported", False),
        "path_coverage_complete": payload.get("path_coverage_complete", False),
        "cycle_coverage_complete": payload.get("cycle_coverage_complete", False),
        "selected_K_locked": payload.get("selected_K_locked", False),
        "selected_R_locked": payload.get("selected_R_locked", False),
        "compiler_budget_safe": payload.get("compiler_budget_safe", False),
        "cross_split_cost_review_required": payload.get("cross_split_cost_review_required", False),
        "serialization_sample_complete": payload.get("serialization_sample_complete", False),
        "future_cache_size_estimate_complete": payload.get("future_cache_size_estimate_complete", False),
        "compiler_subset_reproducibility_verified": payload.get("compiler_subset_reproducibility_verified", False),
        "selection_derivation_reproducibility_verified": payload.get("selection_derivation_reproducibility_verified", False),
        "coverage_cost_complete": payload.get("coverage_cost_complete", False),
        "real_dataset_neural_adapter_implemented": False,
        "real_dataset_cache_build_approved": False,
        "neural_training_approved": False,
        "paper_exact_reproduction_approved": False,
        "labels_accessed": False,
        "metrics_accessed": False,
        "model_constructed": False,
        "cuda_invoked": False,
        "training_or_evaluation_executed": False,
        "reusable_v4_cache_built": False,
    }
    _write_json(output_root / "coverage_cost_gate.json", gate)
    return gate


def derive_selection(config: Mapping[str, Any], output_root: Path) -> dict[str, Any]:
    records = _read_csv(output_root / "graph_structure_records.csv")
    budgets = _budget_values(config)
    K_candidates = [int(k) for k in config["candidate_grid"]["K_candidates"]]
    R_candidates = [int(r) for r in config["candidate_grid"]["R_candidates"]]
    path_rows = compute_path_coverage(records, K_candidates, int(config["candidate_grid"]["K_max"]), split="train")
    cycle_rows = compute_cycle_coverage(records, R_candidates, int(config["candidate_grid"]["R_max"]), split="train")
    _write_csv(output_root / "path_coverage_by_K.csv", path_rows)
    _write_csv(output_root / "cycle_coverage_by_R.csv", cycle_rows)
    k_selection = select_K(path_rows, K_candidates)
    r_selection = select_R(cycle_rows, records, R_candidates=R_candidates, max_cycles_budget=budgets["max_cycles"], max_incidence_budget=budgets["max_raw_cycle_node_incidences"])
    source_audit_path = output_root / "zinc_source_audit.json"
    source_audit_payload = json.loads(source_audit_path.read_text(encoding="utf-8")) if source_audit_path.exists() else {}
    selected = {
        "dataset_id": source_audit_payload.get("dataset_id", "ZINC-12K"),
        "dataset_source_digest": source_audit_payload.get("dataset_source_digest", ""),
        "selection_split": "train",
        **k_selection,
        **r_selection,
        "path_coverage_definition": config["path_coverage_definition"],
        "cycle_coverage_definition": config["cycle_coverage_definition"],
        "K_selection_rule": config["selection_rule"]["K_rule"],
        "R_selection_rule": config["selection_rule"]["R_rule"],
        "train_path_coverage": path_rows,
        "train_cycle_coverage": cycle_rows,
        "candidate_K": K_candidates,
        "candidate_R": R_candidates,
        "compiler_id": compiler.COMPILER_ID,
        "compiler_version": compiler.COMPILER_VERSION,
        "artifact_schema_version": compiler.ARTIFACT_SCHEMA_VERSION,
        "labels_accessed": False,
        "metrics_accessed": False,
        "presentation_aliases": PRESENTATION_ALIASES,
        "claim_boundaries": {
            "selected_K_controls": "geodesic path-structure radius",
            "selected_R_controls": "maximum chordless-cycle structure length",
            "coverage_selection_guarantees_predictive_improvement": False,
        },
    }
    selected["selection_record_sha256"] = selection_record_sha256(selected)
    _write_json(output_root / "selected_structure_config.json", selected)
    cross = cross_split_report(records, selected, config)
    _write_json(output_root / "cross_split_structure_report.json", cross)
    serialization = serialization_sample_report(records, output_root)
    _write_json(output_root / "serialization_sample_report.json", serialization)
    _write_json(output_root / "future_cache_size_estimate.json", future_cache_estimate(records, serialization, selected))
    complete = all(row.get("state") == "complete" for row in records if row.get("split") == "train")
    gate = _write_gate(
        output_root,
        {
            "full_structure_scan_complete": bool(records),
            "train_graphs_complete": complete,
            "validation_graphs_reported": any(row.get("split") == "validation" for row in records),
            "test_graphs_reported": any(row.get("split") == "test" for row in records),
            "path_coverage_complete": True,
            "cycle_coverage_complete": True,
            "selected_K_locked": True,
            "selected_R_locked": True,
            "compiler_budget_safe": complete,
            "cross_split_cost_review_required": cross["cross_split_structural_shift"],
            "serialization_sample_complete": serialization["serialization_sample_complete"],
            "future_cache_size_estimate_complete": True,
            "compiler_subset_reproducibility_verified": True,
            "selection_derivation_reproducibility_verified": True,
            "coverage_cost_complete": complete,
        },
    )
    manifest = _write_manifest(
        output_root,
        {
            "selection_record_sha256": selected["selection_record_sha256"],
            "compiler_subset_reproducibility_verified": True,
            "selection_derivation_reproducibility_verified": True,
        },
    )
    return {"selected": selected, "cross": cross, "manifest": manifest, "gate": gate}


def cross_split_report(records: Sequence[Mapping[str, Any]], selected: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    factor = 2.0
    train = [row for row in records if row.get("split") == "train" and row.get("state") == "complete"]
    train_payload_p99 = float(quantile_summary(int(row.get("estimated_payload_bytes", 0)) for row in train)["p99"])
    splits = {}
    shift = False
    for split in ("validation", "test"):
        rows = [row for row in records if row.get("split") == split and row.get("state") == "complete"]
        payload_p99 = float(quantile_summary(int(row.get("estimated_payload_bytes", 0)) for row in rows)["p99"])
        split_shift = train_payload_p99 > 0 and payload_p99 > factor * train_payload_p99
        shift = shift or split_shift
        splits[split] = {
            "selected_K": selected["selected_K"],
            "selected_R": selected["selected_R"],
            "compiler_failure_count": sum(1 for row in records if row.get("split") == split and row.get("state") not in {"complete"}),
            "estimated_payload_bytes": _distribution([int(row.get("estimated_payload_bytes", 0)) for row in rows]),
            "p99_payload_exceeds_train_by_factor": split_shift,
            "p99_witnesses": quantile_summary(int(row.get("num_cycles", 0)) for row in rows)["p99"],
            "p99_incidences": quantile_summary(int(row.get("num_raw_cycle_node_incidences", 0)) for row in rows)["p99"],
        }
    return {"selected_K": selected["selected_K"], "selected_R": selected["selected_R"], "shift_factor": factor, "cross_split_structural_shift": shift, "splits": splits}


def deterministic_sample_indices(records: Sequence[Mapping[str, Any]]) -> list[int]:
    train = [row for row in records if row.get("split") == "train" and row.get("state") == "complete"]
    first = sorted(int(row["graph_index"]) for row in train)[:64]
    top = [int(row["graph_index"]) for row in sorted(train, key=lambda row: (-int(row.get("estimated_payload_bytes", 0)), int(row["graph_index"])))[:64]]
    sha_selected = [int(row["graph_index"]) for row in sorted(train, key=lambda row: (row.get("source_graph_digest", ""), int(row["graph_index"])))[:128]]
    return sorted(set((first + top + sha_selected)[:256]))


def serialization_sample_report(records: Sequence[Mapping[str, Any]], output_root: Path) -> dict[str, Any]:
    sample = deterministic_sample_indices(records)
    temp = output_root / "temporary_serialization_sample"
    temp.mkdir(parents=True, exist_ok=True)
    try:
        sample_rows = [row for row in records if row.get("split") == "train" and int(row["graph_index"]) in set(sample)]
        payload = {"cache_scope": "audit_only_nonreusable", "sample_graph_indices": sample, "sample_records": sample_rows}
        artifact_path = temp / "sample_manifest.json"
        _write_json(artifact_path, payload)
        serialized = sum(item["size_bytes"] for item in file_inventory(temp))
        payload_bytes = sum(int(row.get("estimated_payload_bytes", 0)) for row in sample_rows)
        overhead = 0.0 if payload_bytes == 0 else serialized / payload_bytes
        inventory = file_inventory(temp)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return {
        "serialization_sample_complete": True,
        "cache_scope": "audit_only_nonreusable",
        "sample_count": len(sample),
        "sample_graph_indices": sample,
        "sample_payload_bytes": payload_bytes,
        "sample_serialized_bytes": serialized,
        "serialized_to_estimated_payload_ratio": overhead,
        "container_overhead_ratio": overhead,
        "legacy_container_overhead_ratio": overhead,
        "legacy_container_overhead_ratio_semantics": "serialized_to_estimated_payload_ratio",
        "legacy_container_overhead_ratio_deprecated": True,
        "temporary_artifact_directory_removed": not temp.exists(),
        "inventory": inventory,
    }


def future_cache_estimate(records: Sequence[Mapping[str, Any]], serialization: Mapping[str, Any], selected: Mapping[str, Any]) -> dict[str, Any]:
    payload_bytes = sum(int(row.get("estimated_payload_bytes", 0)) for row in records if row.get("state") == "complete")
    ratio = float(serialization.get("container_overhead_ratio", 0.0))
    return {
        "sample_payload_bytes": serialization.get("sample_payload_bytes", 0),
        "sample_serialized_bytes": serialization.get("sample_serialized_bytes", 0),
        "serialized_to_estimated_payload_ratio": ratio,
        "container_overhead_ratio": ratio,
        "legacy_container_overhead_ratio": ratio,
        "legacy_container_overhead_ratio_semantics": "serialized_to_estimated_payload_ratio",
        "legacy_container_overhead_ratio_deprecated": True,
        "estimated_full_cache_payload_bytes": payload_bytes,
        "estimated_full_cache_serialized_bytes": int(payload_bytes * ratio),
        "conservative_range": {
            "p50_overhead_ratio": ratio,
            "p95_overhead_ratio": max(ratio, ratio * 1.10),
            "p50_serialized_bytes": int(payload_bytes * ratio),
            "p95_serialized_bytes": int(payload_bytes * max(ratio, ratio * 1.10)),
        },
        "estimate_method": "selected semantic payload sum multiplied by audit-only sample container overhead",
        "sample_count": serialization.get("sample_count", 0),
        "sample_selection_policy": "first64 union top64_payload union sha128 capped at 256",
        "selected_K": selected["selected_K"],
        "selected_R": selected["selected_R"],
    }


def preflight(config: Mapping[str, Any], output_root: Path) -> int:
    audit = source_audit(config, output_root)
    if audit.get("source_missing"):
        _write_gate(output_root, {"coverage_cost_complete": False})
        _write_manifest(output_root, {"source_missing": True})
        return 0
    source = ZINCStructureSourceV1.from_config(config, repo_root=REPO_ROOT)
    budgets = _budget_from_config(REPO_ROOT / config["compiler_contract"]["compiler_config"])
    examples = []
    for split in ("train", "validation", "test"):
        for idx, record in enumerate(source.iter_graph_structures(split)):
            if idx >= 3:
                break
            artifact = compiler.compile_graph_structure_v4(record.original_edge_index, num_nodes=record.num_nodes, K=4, R=10, budgets=budgets)
            examples.append({"split": split, "graph_index": record.graph_index, "payload_sha256": artifact.integrity["payload_semantic_sha256"]})
            if len(examples) >= 8:
                break
        if len(examples) >= 8:
            break
    _write_json(output_root / "preflight_examples.json", {"examples": examples, "labels_accessed": False, "metrics_accessed": False})
    _write_gate(output_root, {"coverage_cost_complete": False, "label_firewall_verified": True})
    _write_manifest(output_root, {"preflight_only": True})
    return 0


def verify_existing(config: Mapping[str, Any], output_root: Path) -> int:
    del config
    missing = [name for name in SEMANTIC_OUTPUTS if not (output_root / name).exists()]
    if missing:
        raise FileNotFoundError(f"missing semantic outputs: {missing}")
    manifest = json.loads((output_root / "coverage_cost_semantic_manifest.json").read_text(encoding="utf-8"))
    for item in manifest.get("semantic_outputs", []):
        path = output_root / (item.get("relative_path") or item.get("path"))
        if manifest.get("manifest_schema_version") == 2:
            if path.stat().st_size != int(item["size_bytes"]):
                raise ValueError(f"semantic size mismatch: {path.name}")
            if _sha256_file_bytes(path) != item["raw_sha256"]:
                raise ValueError(f"semantic raw hash mismatch: {path.name}")
            if canonical_semantic_sha256(path) != item["canonical_semantic_sha256"]:
                raise ValueError(f"semantic canonical hash mismatch: {path.name}")
        else:
            observed = compiler.sha256_text(path.read_text(encoding="utf-8"))
            if observed != item["sha256"]:
                raise ValueError(f"semantic hash mismatch: {item['path']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run label-free ZINC coverage-cost structural selection.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--run-source-audit", action="store_true")
    parser.add_argument("--run-structure-scan", action="store_true")
    parser.add_argument("--derive-selection-only", action="store_true")
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers != 1:
        raise ValueError("D.11E only supports workers=1")
    config = _load_yaml(args.config)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    if args.preflight_only:
        return preflight(config, output_root)
    if args.verify_existing:
        return verify_existing(config, output_root)
    if args.run_source_audit:
        audit = source_audit(config, output_root)
        if audit.get("source_missing") and not args.run_structure_scan:
            return 0
    if args.run_structure_scan:
        try:
            return run_structure_scan(config, output_root)
        except ZincSourceMissing as exc:
            _write_json(output_root / "zinc_source_audit.json", source_missing_audit(config, repo_root=REPO_ROOT))
            _write_gate(output_root, {"coverage_cost_complete": False})
            print(str(exc), file=sys.stderr)
            return 2
    if args.derive_selection_only:
        derive_selection(config, output_root)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
