from __future__ import annotations

import json
import resource
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import yaml

from .neural_batch_v4 import CSGNNBatchV4, validate_csgnn_batch_v4
from .structural_compiler_v4 import sha256_payload
from .zinc_neural_adapter_v2 import DATASET_SOURCE_DIGEST, SPLIT_COUNTS, load_zinc_feature_graph_v2
from .zinc_regression_v1 import ZINCRegressionBatchV1
from .zinc_training_contracts_v3 import (
    EXPECTED_CACHE_ROOT_DIGEST,
    EXPECTED_COLLECTION_INTEGRITY,
    EXPANSION_RUNTIME_BACKEND,
    MODEL_PROFILE,
    STRUCTURAL_SEMANTIC_SHA256,
    TRAINING_PROFILE,
    atomic_json_write_v3,
    canonical_run_identity_v3,
    file_sha256_v3,
    git_value_v3,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
FOLLOWUP_PROTOCOL_RELATIVE_PATH = "configs/csgnn_scientific_followup_v1.yaml"
FOLLOWUP_PROTOCOL_PATH = REPO_ROOT / FOLLOWUP_PROTOCOL_RELATIVE_PATH
FOLLOWUP_PROTOCOL_NAME = "csgnn_scientific_followup_v1"
FOLLOWUP_MODE_SCOPE = "scientific_followup_validation_v1"
FOLLOWUP_RESULT_ROOT = "results/zinc/scientific_followup_v1_k4_r6"
FOLLOWUP_CHECKPOINT_ROOT = "checkpoints/zinc/scientific_followup_v1_k4_r6"
FOLLOWUP_LOG_ROOT = "logs/zinc/scientific_followup_v1_k4_r6"
FOLLOWUP_ALL_CYCLE_CACHE_ROOT = "cache/csgnn/zinc_all_cycle_control_v1_k4_r6"
FOLLOWUP_CONTROL_VARIANTS = (
    "base_gine",
    "cc_witness_gine",
    "full_shuffled_incidence",
    "full_all_bounded_cycles",
)
FOLLOWUP_CONTROL_RUN_MATRIX = (
    ("base_gine", 3),
    ("cc_witness_gine", 3),
    ("base_gine", 4),
    ("cc_witness_gine", 4),
    ("full_shuffled_incidence", 0),
    ("full_shuffled_incidence", 1),
    ("full_shuffled_incidence", 2),
    ("full_shuffled_incidence", 3),
    ("full_shuffled_incidence", 4),
    ("full_all_bounded_cycles", 0),
    ("full_all_bounded_cycles", 1),
    ("full_all_bounded_cycles", 2),
)
MOLHIV_P_FULL_RUN_MATRIX = tuple(
    (variant, seed)
    for seed in range(5)
    for variant in ("corrected_path_cem_K3", "corrected_full_cem_K3_R6")
)
MOLHIV_TRAINING_PROFILE = {
    "backbone": "GINE",
    "hidden_dim": 64,
    "num_layers": 3,
    "dropout": 0.0,
    "batch_size": 32,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "scheduler": "none",
    "loss": "BCEWithLogitsLoss",
    "maximum_epochs": 50,
    "early_stopping_patience": 10,
    "checkpoint_selection": "best_validation_rocauc",
    "test_policy": "exactly_once_after_validation_best_restore",
}
CONTROL_TO_MODEL_VARIANT = {
    "base_gine": "base_gine",
    "cc_witness_gine": "cc_witness_gine",
    "full_shuffled_incidence": "full_csgnn_geodesic_cc",
    "full_all_bounded_cycles": "full_csgnn_geodesic_cc",
}
ALL_CYCLE_ALGORITHM = "canonical_all_undirected_simple_cycles_length_3_to_R_v1"
SHUFFLE_ALGORITHM = "fixed_graphwise_node_permutation_preserving_incidence_degree_multiset_v1"
SHUFFLE_SEED = 20260718
ALL_BONDS_STATEMENT = (
    "All original molecular bonds are retained; witness selection changes only the auxiliary structural channel."
)
CONTROL_SPLIT_COUNTS = {
    "train": SPLIT_COUNTS["train"],
    "validation": SPLIT_COUNTS["validation"],
}


def load_followup_protocol_v1(path: str | Path = FOLLOWUP_PROTOCOL_PATH) -> dict[str, Any]:
    protocol_path = Path(path)
    if protocol_path.resolve() != FOLLOWUP_PROTOCOL_PATH.resolve():
        raise ValueError("scientific follow-up requires the exact follow-up protocol path")
    payload = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("follow-up protocol must be a mapping")
    validate_followup_protocol_v1(payload)
    return payload


def validate_followup_protocol_v1(protocol: Mapping[str, Any]) -> None:
    failures: list[str] = []
    if protocol.get("protocol_name") != FOLLOWUP_PROTOCOL_NAME:
        failures.append("protocol_name")
    if protocol.get("runtime_backend") != EXPANSION_RUNTIME_BACKEND:
        failures.append("runtime_backend")
    lineage = protocol.get("source_lineage", {})
    if lineage.get("preparation_parent_commit") != "2fda32484871c489c28fb4371d2c67dae6b78eb8":
        failures.append("lineage.preparation_parent_commit")
    if lineage.get("preparation_parent_tree") != "2a4c0d053d1433c71a9ea34e4028b9be4a070900":
        failures.append("lineage.preparation_parent_tree")
    lineage_files = {
        "recovery_protocol_sha256": lineage.get("recovery_protocol_path"),
        "expansion_protocol_sha256": lineage.get("expansion_protocol_path"),
        "frozen_validation_summary_sha256": lineage.get("frozen_validation_summary_path"),
        "neural_csgnn_v1_sha256": "codes/csgnn/neural_csgnn_v1.py",
        "neural_batch_v4_sha256": "codes/csgnn/neural_batch_v4.py",
    }
    for digest_key, relative_path in lineage_files.items():
        path = REPO_ROOT / str(relative_path)
        if not path.is_file() or lineage.get(digest_key) != file_sha256_v3(path):
            failures.append(f"lineage.{digest_key}")
    if lineage.get("frozen_validation_directional_pass") is not True:
        failures.append("lineage.frozen_validation_directional_pass")
    zinc = protocol.get("zinc", {})
    accepted = zinc.get("accepted_cache", {})
    accepted_checks = {
        "K": MODEL_PROFILE["K"],
        "R": MODEL_PROFILE["R"],
        "runtime_backend": EXPANSION_RUNTIME_BACKEND,
        "root_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "collection_integrity": EXPECTED_COLLECTION_INTEGRITY,
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
    }
    for key, expected in accepted_checks.items():
        if accepted.get(key) != expected:
            failures.append(f"zinc.accepted_cache.{key}")
    if zinc.get("model_contract") != MODEL_PROFILE:
        failures.append("zinc.model_contract")
    if zinc.get("training_contract") != TRAINING_PROFILE:
        failures.append("zinc.training_contract")
    test_once = zinc.get("test_once", {})
    if tuple(test_once.get("required_variants", ())) != (
        "hop_gine_geodesic",
        "full_csgnn_geodesic_cc",
    ):
        failures.append("zinc.test_once.required_variants")
    if tuple(test_once.get("required_seeds", ())) != tuple(range(10)):
        failures.append("zinc.test_once.required_seeds")
    if tuple(test_once.get("already_completed_seeds", ())) != (0, 1, 2):
        failures.append("zinc.test_once.already_completed_seeds")
    if tuple(test_once.get("execute_once_seeds", ())) != tuple(range(3, 10)):
        failures.append("zinc.test_once.execute_once_seeds")
    test_once_roots = {
        "result_root": "results/zinc/scientific_recovery_v1_k4_r6",
        "checkpoint_root": "checkpoints/zinc/scientific_recovery_v1_k4_r6",
        "log_root": "logs/zinc/scientific_recovery_v1_k4_r6",
    }
    for key, expected in test_once_roots.items():
        if test_once.get(key) != expected:
            failures.append(f"zinc.test_once.{key}")
    if test_once.get("validation_decision_frozen_before_test") is not True:
        failures.append("zinc.test_once.validation_freeze")
    if test_once.get("second_inference_forbidden") is not True:
        failures.append("zinc.test_once.second_inference")
    if test_once.get("automatic_retry") is not False or test_once.get("automatic_resume") is not False:
        failures.append("zinc.test_once.automatic_execution")
    controls = zinc.get("controls", {})
    matrix = tuple(
        (str(row[0]), int(row[1]))
        for row in controls.get("run_order", ())
        if isinstance(row, (list, tuple)) and len(row) == 2
    )
    if matrix != FOLLOWUP_CONTROL_RUN_MATRIX:
        failures.append("zinc.controls.run_order")
    control_checks = {
        "result_root": FOLLOWUP_RESULT_ROOT,
        "checkpoint_root": FOLLOWUP_CHECKPOINT_ROOT,
        "log_root": FOLLOWUP_LOG_ROOT,
        "all_cycle_cache_root": FOLLOWUP_ALL_CYCLE_CACHE_ROOT,
        "shuffled_policy": SHUFFLE_ALGORITHM,
        "shuffled_seed": SHUFFLE_SEED,
        "all_cycle_policy": ALL_CYCLE_ALGORITHM,
        "all_original_bonds_retained": True,
        "validation_only": True,
        "test_loader_forbidden": True,
        "automatic_retry": False,
        "automatic_resume": False,
    }
    for key, expected in control_checks.items():
        if controls.get(key) != expected:
            failures.append(f"zinc.controls.{key}")
    if tuple(controls.get("base_c_seeds", ())) != tuple(range(5)):
        failures.append("zinc.controls.base_c_seeds")
    if tuple(controls.get("full_shuffled_seeds", ())) != tuple(range(5)):
        failures.append("zinc.controls.full_shuffled_seeds")
    if tuple(controls.get("full_all_cycle_seeds", ())) != tuple(range(3)):
        failures.append("zinc.controls.full_all_cycle_seeds")
    molhiv = protocol.get("molhiv", {})
    if molhiv.get("variants") != {
        "P": "corrected_path_cem_K3",
        "Full": "corrected_full_cem_K3_R6",
    }:
        failures.append("molhiv.variants")
    if tuple(molhiv.get("seeds", ())) != tuple(range(5)):
        failures.append("molhiv.seeds")
    if molhiv.get("K") != 3 or molhiv.get("R") != 6:
        failures.append("molhiv.K_R")
    molhiv_matrix = tuple(
        (str(row[0]), int(row[1]))
        for row in molhiv.get("run_order", ())
        if isinstance(row, (list, tuple)) and len(row) == 2
    )
    if molhiv_matrix != MOLHIV_P_FULL_RUN_MATRIX:
        failures.append("molhiv.run_order")
    if molhiv.get("training_contract") != MOLHIV_TRAINING_PROFILE:
        failures.append("molhiv.training_contract")
    if molhiv.get("automatic_retry") is not False or molhiv.get("automatic_resume") is not False:
        failures.append("molhiv.automatic_execution")
    molpcba = protocol.get("molpcba", {})
    if molpcba.get("allow_download") is not False or molpcba.get("allow_training") is not False:
        failures.append("molpcba.fail_closed")
    if failures:
        raise ValueError("invalid scientific follow-up protocol: " + ",".join(failures))


def followup_protocol_sha256_v1(path: str | Path = FOLLOWUP_PROTOCOL_PATH) -> str:
    load_followup_protocol_v1(path)
    return file_sha256_v3(path)


def all_cycle_cache_root_v1(protocol: Mapping[str, Any] | None = None) -> Path:
    payload = dict(protocol or load_followup_protocol_v1())
    return REPO_ROOT / payload["zinc"]["controls"]["all_cycle_cache_root"]


def _all_cycle_manifest_path(root: Path) -> Path:
    return root / "manifest.json"


def _artifact_path(root: Path, split: str, global_graph_index: int) -> Path:
    return root / "artifacts" / split / f"graph_{int(global_graph_index):05d}.json"


def _canonical_cycle(cycle: Sequence[int]) -> tuple[int, ...]:
    values = tuple(int(node) for node in cycle)
    if len(values) < 3 or len(set(values)) != len(values):
        raise ValueError("simple cycle must contain at least three distinct nodes")
    candidates: list[tuple[int, ...]] = []
    for oriented in (values, tuple(reversed(values))):
        for offset in range(len(values)):
            candidates.append(oriented[offset:] + oriented[:offset])
    return min(candidates)


def enumerate_all_bounded_cycles_v1(
    edge_index: torch.Tensor,
    *,
    num_nodes: int,
    R: int = 6,
) -> list[tuple[int, ...]]:
    if R < 3:
        raise ValueError("R must be at least three")
    adjacency = {node: set() for node in range(int(num_nodes))}
    for src, dst in edge_index.detach().cpu().t().tolist():
        u, v = int(src), int(dst)
        if u == v:
            continue
        adjacency[u].add(v)
        adjacency[v].add(u)
    cycles: set[tuple[int, ...]] = set()
    for start in range(int(num_nodes)):
        path = [start]
        visited = {start}

        def visit(current: int) -> None:
            for nxt in sorted(adjacency[current]):
                if nxt == start:
                    if len(path) >= 3:
                        cycles.add(_canonical_cycle(path))
                    continue
                if nxt < start or nxt in visited or len(path) >= int(R):
                    continue
                visited.add(nxt)
                path.append(nxt)
                visit(nxt)
                path.pop()
                visited.remove(nxt)

        visit(start)
    return sorted(cycle for cycle in cycles if 3 <= len(cycle) <= int(R))


def _cache_collection_identity(entries: Sequence[Mapping[str, Any]], protocol_sha256: str) -> str:
    return sha256_payload(
        {
            "cache_schema_version": 1,
            "algorithm": ALL_CYCLE_ALGORITHM,
            "protocol_sha256": protocol_sha256,
            "dataset_source_digest": DATASET_SOURCE_DIGEST,
            "K": MODEL_PROFILE["K"],
            "R": MODEL_PROFILE["R"],
            "split_counts": dict(CONTROL_SPLIT_COUNTS),
            "entries": list(entries),
        }
    )


def build_all_cycle_cache_v1(
    protocol_path: str | Path = FOLLOWUP_PROTOCOL_PATH,
) -> dict[str, Any]:
    protocol = load_followup_protocol_v1(protocol_path)
    protocol_sha = file_sha256_v3(protocol_path)
    root = all_cycle_cache_root_v1(protocol)
    manifest_path = _all_cycle_manifest_path(root)
    if root.exists():
        if not manifest_path.is_file():
            raise RuntimeError(f"partial all-cycle cache exists and will not be overwritten: {root}")
        report = validate_all_cycle_cache_v1(protocol_path)
        return {**report, "status": "validated_read_only_reuse", "cache_built": False}
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    entries: list[dict[str, Any]] = []
    total_cycles = 0
    total_cycle_incidences = 0
    for split in ("train", "validation"):
        for local_index in range(CONTROL_SPLIT_COUNTS[split]):
            record = load_zinc_feature_graph_v2(split=split, split_local_index=local_index)
            cycles = enumerate_all_bounded_cycles_v1(
                record.original_edge_index,
                num_nodes=record.num_nodes,
                R=MODEL_PROFILE["R"],
            )
            artifact = {
                "all_cycle_artifact_schema_version": 1,
                "algorithm": ALL_CYCLE_ALGORITHM,
                "protocol_sha256": protocol_sha,
                "dataset_source_digest": DATASET_SOURCE_DIGEST,
                "split": split,
                "split_local_index": int(local_index),
                "global_graph_index": int(record.global_graph_index),
                "source_graph_digest": record.source_graph_digest,
                "original_edge_index_sha256": record.original_edge_index_sha256,
                "num_nodes": int(record.num_nodes),
                "R": MODEL_PROFILE["R"],
                "cycles": [list(cycle) for cycle in cycles],
                "cycle_count": len(cycles),
                "cycle_incidence_count": sum(len(cycle) for cycle in cycles),
                "all_original_bonds_retained": True,
            }
            artifact["artifact_identity_sha256"] = sha256_payload(artifact)
            path = _artifact_path(root, split, record.global_graph_index)
            atomic_json_write_v3(path, artifact)
            entry = {
                "split": split,
                "split_local_index": int(local_index),
                "global_graph_index": int(record.global_graph_index),
                "source_graph_digest": record.source_graph_digest,
                "artifact_identity_sha256": artifact["artifact_identity_sha256"],
                "artifact_file_sha256": file_sha256_v3(path),
            }
            entries.append(entry)
            total_cycles += len(cycles)
            total_cycle_incidences += sum(len(cycle) for cycle in cycles)
            if len(entries) % 250 == 0:
                print(
                    json.dumps(
                        {
                            "event": "all_cycle_cache_progress",
                            "artifacts_complete": len(entries),
                            "artifacts_total": sum(CONTROL_SPLIT_COUNTS.values()),
                            "cycles_complete": total_cycles,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    collection_identity = _cache_collection_identity(entries, protocol_sha)
    manifest = {
        "all_cycle_cache_schema_version": 1,
        "status": "complete",
        "algorithm": ALL_CYCLE_ALGORITHM,
        "protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": protocol_sha,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": dict(CONTROL_SPLIT_COUNTS),
        "artifact_count": len(entries),
        "K": MODEL_PROFILE["K"],
        "R": MODEL_PROFILE["R"],
        "total_cycles": total_cycles,
        "total_cycle_incidences": total_cycle_incidences,
        "all_original_bonds_retained": True,
        "collection_identity_sha256": collection_identity,
        "producer_commit": git_value_v3("rev-parse", "HEAD"),
        "producer_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
        "build_wall_time_sec": time.perf_counter() - started,
        "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "entries": entries,
    }
    atomic_json_write_v3(manifest_path, manifest)
    return {**validate_all_cycle_cache_v1(protocol_path), "cache_built": True}


def validate_all_cycle_cache_v1(
    protocol_path: str | Path = FOLLOWUP_PROTOCOL_PATH,
    *,
    verify_artifact_files: bool = True,
) -> dict[str, Any]:
    protocol = load_followup_protocol_v1(protocol_path)
    protocol_sha = file_sha256_v3(protocol_path)
    root = all_cycle_cache_root_v1(protocol)
    manifest_path = _all_cycle_manifest_path(root)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"all-cycle cache manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    expected_count = sum(CONTROL_SPLIT_COUNTS.values())
    checks = {
        "all_cycle_cache_schema_version": 1,
        "status": "complete",
        "algorithm": ALL_CYCLE_ALGORITHM,
        "protocol_path": FOLLOWUP_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": protocol_sha,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": dict(CONTROL_SPLIT_COUNTS),
        "artifact_count": expected_count,
        "K": MODEL_PROFILE["K"],
        "R": MODEL_PROFILE["R"],
        "all_original_bonds_retained": True,
        "producer_commit": git_value_v3("rev-parse", "HEAD"),
        "producer_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
    }
    for key, expected in checks.items():
        if manifest.get(key) != expected:
            failures.append(key)
    entries = manifest.get("entries", [])
    if not isinstance(entries, list) or len(entries) != expected_count:
        failures.append("entries")
        entries = []
    if entries and manifest.get("collection_identity_sha256") != _cache_collection_identity(entries, protocol_sha):
        failures.append("collection_identity_sha256")
    if verify_artifact_files:
        for entry in entries:
            path = _artifact_path(root, str(entry["split"]), int(entry["global_graph_index"]))
            if not path.is_file() or file_sha256_v3(path) != entry.get("artifact_file_sha256"):
                failures.append(f"artifact:{entry.get('global_graph_index')}")
                break
    if failures:
        raise ValueError("invalid all-cycle cache: " + ",".join(failures))
    return {
        "status": "valid",
        "cache_root": str(root),
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256_v3(manifest_path),
        "collection_identity_sha256": manifest["collection_identity_sha256"],
        "artifact_count": expected_count,
        "total_cycles": int(manifest.get("total_cycles", 0)),
        "total_cycle_incidences": int(manifest.get("total_cycle_incidences", 0)),
        "all_original_bonds_retained": True,
        "build_wall_time_sec": float(manifest.get("build_wall_time_sec", 0.0)),
        "peak_cpu_rss_kb": int(manifest.get("peak_cpu_rss_kb", 0)),
    }


def canonical_followup_control_identity_v1(
    protocol_path: str | Path,
    control_variant: str,
    seed: int,
    *,
    implementation_commit: str | None = None,
    implementation_tree: str | None = None,
    all_cycle_collection_identity: str | None = None,
) -> dict[str, Any]:
    protocol = load_followup_protocol_v1(protocol_path)
    if (control_variant, int(seed)) not in FOLLOWUP_CONTROL_RUN_MATRIX:
        raise ValueError("variant/seed outside scientific follow-up control matrix")
    model_variant = CONTROL_TO_MODEL_VARIANT[control_variant]
    if control_variant == "full_all_bounded_cycles" and all_cycle_collection_identity is None:
        all_cycle_collection_identity = validate_all_cycle_cache_v1(protocol_path)["collection_identity_sha256"]
    identity = canonical_run_identity_v3(
        model_variant,
        int(seed),
        FOLLOWUP_MODE_SCOPE,
        implementation_commit=implementation_commit,
        implementation_tree=implementation_tree,
        protocol_name=FOLLOWUP_PROTOCOL_NAME,
        protocol_path=FOLLOWUP_PROTOCOL_RELATIVE_PATH,
        protocol_sha256=file_sha256_v3(protocol_path),
        runtime_backend=EXPANSION_RUNTIME_BACKEND,
        allow_expansion_seed=True,
    )
    identity.update(
        {
            "variant": control_variant,
            "model_variant": model_variant,
            "control_semantics": (
                SHUFFLE_ALGORITHM
                if control_variant == "full_shuffled_incidence"
                else ALL_CYCLE_ALGORITHM
                if control_variant == "full_all_bounded_cycles"
                else "none"
            ),
            "shuffle_seed": SHUFFLE_SEED if control_variant == "full_shuffled_incidence" else None,
            "all_cycle_collection_identity_sha256": (
                all_cycle_collection_identity if control_variant == "full_all_bounded_cycles" else None
            ),
            "all_original_bonds_retained": True,
            "followup_result_root": protocol["zinc"]["controls"]["result_root"],
        }
    )
    identity["run_identity_sha256"] = sha256_payload(
        {key: value for key, value in identity.items() if key != "run_identity_sha256"}
    )
    return identity


def _load_all_cycle_artifact(root: Path, record: Any) -> list[tuple[int, ...]]:
    path = _artifact_path(root, record.split, record.global_graph_index)
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "all_cycle_artifact_schema_version": 1,
        "algorithm": ALL_CYCLE_ALGORITHM,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split": record.split,
        "split_local_index": int(record.split_local_index),
        "global_graph_index": int(record.global_graph_index),
        "source_graph_digest": record.source_graph_digest,
        "original_edge_index_sha256": record.original_edge_index_sha256,
        "num_nodes": int(record.num_nodes),
        "R": MODEL_PROFILE["R"],
        "all_original_bonds_retained": True,
    }
    mismatches = [key for key, value in expected.items() if payload.get(key) != value]
    observed_identity = payload.get("artifact_identity_sha256")
    identity_payload = {key: value for key, value in payload.items() if key != "artifact_identity_sha256"}
    if observed_identity != sha256_payload(identity_payload):
        mismatches.append("artifact_identity_sha256")
    cycles = [tuple(int(node) for node in cycle) for cycle in payload.get("cycles", [])]
    if cycles != sorted(set(cycles)) or any(_canonical_cycle(cycle) != cycle for cycle in cycles):
        mismatches.append("cycles_canonical")
    if any(not (3 <= len(cycle) <= MODEL_PROFILE["R"]) for cycle in cycles):
        mismatches.append("cycles_length")
    if mismatches:
        raise ValueError(f"invalid all-cycle artifact {path}: {','.join(mismatches)}")
    return cycles


def _replace_shuffled_incidence(
    batch: ZINCRegressionBatchV1,
    records: Sequence[Any],
) -> ZINCRegressionBatchV1:
    structural = batch.csgnn_batch
    shuffled = structural.cycle_incidence_index[0].clone()
    for graph_id, record in enumerate(records):
        node_left = int(structural.node_ptr[graph_id])
        node_right = int(structural.node_ptr[graph_id + 1])
        cycle_left = int(structural.graph_cycle_ptr[graph_id])
        cycle_right = int(structural.graph_cycle_ptr[graph_id + 1])
        mask = (structural.cycle_incidence_index[1] >= cycle_left) & (
            structural.cycle_incidence_index[1] < cycle_right
        )
        count = node_right - node_left
        if count <= 1 or not bool(mask.any()):
            continue
        seed = int(
            sha256_payload(
                {
                    "algorithm": SHUFFLE_ALGORITHM,
                    "shuffle_seed": SHUFFLE_SEED,
                    "source_graph_digest": record.source_graph_digest,
                }
            )[:16],
            16,
        ) % (2**63 - 1)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        permutation = torch.randperm(count, generator=generator)
        local = structural.cycle_incidence_index[0, mask] - node_left
        shuffled[mask] = permutation.index_select(0, local) + node_left
    incidence = torch.stack((shuffled, structural.cycle_incidence_index[1].clone()), dim=0)
    support = torch.zeros_like(structural.cycle_support_mask)
    if shuffled.numel():
        support[shuffled] = True
    replacement = replace(
        structural,
        cycle_incidence_index=incidence,
        cycle_incidence_node_ids=incidence[0],
        cycle_incidence_cycle_ids=incidence[1],
        cycle_support_mask=support,
        semantic_spec_sha256_by_graph=tuple(
            sha256_payload(
                {
                    "base_semantic_sha256": digest,
                    "control": SHUFFLE_ALGORITHM,
                    "shuffle_seed": SHUFFLE_SEED,
                }
            )
            for digest in structural.semantic_spec_sha256_by_graph
        ),
        preprocessing_id_by_graph=tuple(
            f"{value}__full_shuffled_incidence_v1" for value in structural.preprocessing_id_by_graph
        ),
    )
    validate_csgnn_batch_v4(replacement, hidden_dim=MODEL_PROFILE["hidden_dim"], K=4, R=6)
    if not torch.equal(replacement.original_edge_index, structural.original_edge_index):
        raise RuntimeError("shuffled control modified original bonds")
    return replace(batch, csgnn_batch=replacement)


def _replace_all_cycles(
    batch: ZINCRegressionBatchV1,
    records: Sequence[Any],
    cycles_by_graph: Mapping[int, Sequence[Sequence[int]]],
) -> ZINCRegressionBatchV1:
    structural = batch.csgnn_batch
    flat_nodes: list[int] = []
    cycle_ptr = [0]
    lengths: list[int] = []
    incidence_nodes: list[int] = []
    incidence_cycles: list[int] = []
    cycle_edge_ids: list[int] = []
    graph_cycle_ptr = [0]
    cycle_id = 0
    for graph_id, record in enumerate(records):
        node_offset = int(structural.node_ptr[graph_id])
        undirected_left = int(structural.graph_undirected_edge_ptr[graph_id])
        undirected_right = int(structural.graph_undirected_edge_ptr[graph_id + 1])
        edge_ids: dict[tuple[int, int], int] = {}
        for edge_id in range(undirected_left, undirected_right):
            u = int(structural.undirected_edge_pairs[0, edge_id]) - node_offset
            v = int(structural.undirected_edge_pairs[1, edge_id]) - node_offset
            edge_ids[tuple(sorted((u, v)))] = edge_id
        cycles = cycles_by_graph[int(record.global_graph_index)]
        for cycle in cycles:
            canonical = _canonical_cycle(cycle)
            if canonical != tuple(cycle):
                raise ValueError("all-cycle sidecar contains noncanonical cycle")
            global_nodes = [int(node) + node_offset for node in cycle]
            flat_nodes.extend(global_nodes)
            lengths.append(len(cycle))
            for index, node in enumerate(cycle):
                nxt = cycle[(index + 1) % len(cycle)]
                edge_key = tuple(sorted((int(node), int(nxt))))
                if edge_key not in edge_ids:
                    raise ValueError(f"all-cycle witness references missing original bond: {edge_key}")
                cycle_edge_ids.append(edge_ids[edge_key])
                incidence_nodes.append(int(node) + node_offset)
                incidence_cycles.append(cycle_id)
            cycle_ptr.append(len(flat_nodes))
            cycle_id += 1
        graph_cycle_ptr.append(cycle_id)
    device = structural.node_hidden.device
    cycle_nodes_tensor = torch.tensor(flat_nodes, dtype=torch.long, device=device)
    cycle_ptr_tensor = torch.tensor(cycle_ptr, dtype=torch.long, device=device)
    lengths_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
    incidence = torch.tensor(
        [incidence_nodes, incidence_cycles], dtype=torch.long, device=device
    ).reshape(2, -1)
    cycle_edge_tensor = torch.tensor(cycle_edge_ids, dtype=torch.long, device=device)
    segments = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.long, device=device),
        torch.diff(cycle_ptr_tensor),
    )
    support = torch.zeros_like(structural.cycle_support_mask)
    if incidence_nodes:
        support[incidence[0]] = True
    control_semantic = sha256_payload(
        {
            "algorithm": ALL_CYCLE_ALGORITHM,
            "K": MODEL_PROFILE["K"],
            "R": MODEL_PROFILE["R"],
            "all_original_bonds_retained": True,
        }
    )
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
        graph_cycle_ptr=torch.tensor(graph_cycle_ptr, dtype=torch.long, device=device),
        semantic_spec_sha256_by_graph=tuple(control_semantic for _ in records),
        preprocessing_id_by_graph=tuple(ALL_CYCLE_ALGORITHM for _ in records),
    )
    validate_csgnn_batch_v4(replacement, hidden_dim=MODEL_PROFILE["hidden_dim"], K=4, R=6)
    if not torch.equal(replacement.original_edge_index, structural.original_edge_index):
        raise RuntimeError("all-cycle control modified original bonds")
    return replace(batch, csgnn_batch=replacement)


def make_control_collate_v1(
    base_collate: Callable[[Sequence[Any]], ZINCRegressionBatchV1],
    control_variant: str,
    preload_rows: Sequence[Any],
    *,
    protocol_path: str | Path = FOLLOWUP_PROTOCOL_PATH,
) -> Callable[[Sequence[Any]], ZINCRegressionBatchV1]:
    if control_variant not in FOLLOWUP_CONTROL_VARIANTS:
        raise ValueError(f"unknown follow-up control variant: {control_variant}")
    cycles_by_graph: dict[int, list[tuple[int, ...]]] = {}
    if control_variant == "full_all_bounded_cycles":
        protocol = load_followup_protocol_v1(protocol_path)
        root = all_cycle_cache_root_v1(protocol)
        validate_all_cycle_cache_v1(protocol_path, verify_artifact_files=False)
        for row in preload_rows:
            record = row[0]
            cycles_by_graph[int(record.global_graph_index)] = _load_all_cycle_artifact(root, record)

    def collate(rows: Sequence[Any]) -> ZINCRegressionBatchV1:
        result = base_collate(rows)
        records = tuple(row[0] for row in rows)
        if control_variant == "full_shuffled_incidence":
            return _replace_shuffled_incidence(result, records)
        if control_variant == "full_all_bounded_cycles":
            return _replace_all_cycles(result, records, cycles_by_graph)
        return result

    return collate
