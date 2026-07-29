from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

from .tu_cycle_pilot_v1 import sha256_file, sha256_payload
from .tu_stage1_cache_v1 import (
    REPO_ROOT,
    load_tu_graphs,
    repo_path,
    write_once_or_identical,
)
from .tu_stage1_cache_v2 import (
    PRODUCTION_BACKEND,
    VERIFIER_BACKEND,
    audit_dataset_cache_v2,
    build_dataset_cache_v2,
)
from .tu_stage1_training_v1 import (
    aggregate_stage,
    full_training_stage,
    gpu_smoke_stage,
    load_protocol as load_base_protocol,
    load_split_artifact,
    one_fold_smoke_stage,
    split_dataset,
    tracked_state,
    verify_cpu_gate as verify_base_cpu_gate,
    verify_frozen_inputs,
)


DEFAULT_PROTOCOL_V2_PATH = (
    REPO_ROOT / "configs" / "csgnn_tu_stage1_training_v2.json"
)
V2_SOURCE_PATHS = (
    "configs/csgnn_tu_stage1_training_v1.json",
    "codes/csgnn/tu_stage1_cache_v1.py",
    "codes/csgnn/tu_stage1_training_v1.py",
    "codes/scripts/run_tu_stage1_v1.py",
    "codes/tests/test_tu_stage1_cache_v1.py",
    "codes/tests/test_tu_stage1_training_v1.py",
    "docs/csgnn_tu_stage1_training_v1.md",
    "configs/csgnn_tu_stage1_training_v2.json",
    "codes/csgnn/tu_stage1_cache_v2.py",
    "codes/csgnn/tu_stage1_training_v2.py",
    "codes/scripts/run_tu_stage1_v2.py",
    "codes/tests/test_tu_stage1_cache_v2.py",
    "codes/tests/test_tu_stage1_training_v2.py",
    "docs/csgnn_tu_stage1_training_v2.md",
)


class TUStage1TrainingV2Error(RuntimeError):
    pass


def protocol_payload_sha256(payload: Mapping[str, Any]) -> str:
    candidate = dict(payload)
    candidate.pop("protocol_payload_sha256", None)
    return sha256_payload(candidate)


def load_protocol_v2(
    path: str | Path = DEFAULT_PROTOCOL_V2_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = repo_path(path)
    repair_protocol = json.loads(
        protocol_path.read_text(encoding="utf-8")
    )
    actual = protocol_payload_sha256(repair_protocol)
    if repair_protocol.get("protocol_payload_sha256") != actual:
        raise TUStage1TrainingV2Error(
            "v2 repair protocol payload SHA mismatch"
        )
    validate_protocol_v2(repair_protocol)
    base_spec = repair_protocol["base_protocol"]
    base_path = repo_path(base_spec["path"])
    if sha256_file(base_path) != base_spec["file_sha256"]:
        raise TUStage1TrainingV2Error("v1 base protocol SHA mismatch")
    base = load_base_protocol(base_path)
    if (
        base["protocol_payload_sha256"]
        != base_spec["protocol_payload_sha256"]
    ):
        raise TUStage1TrainingV2Error(
            "v1 base protocol identity mismatch"
        )
    effective = copy.deepcopy(base)
    effective["schema"] = {
        "name": "csgnn_tu_stage1_training",
        "version": 2,
    }
    effective["protocol_payload_sha256"] = repair_protocol[
        "protocol_payload_sha256"
    ]
    effective["structure"].update(
        {
            "mode": "chordless_only",
            "cycle_enumeration_backend": PRODUCTION_BACKEND,
            "independent_cycle_verifier_backend": VERIFIER_BACKEND,
            "networkx_version": repair_protocol["repair"][
                "networkx_version"
            ],
            "verifier_max_dfs_states": repair_protocol["repair"][
                "per_graph_verifier_max_dfs_states"
            ],
            "exact_all_cycle_allowed": False,
        }
    )
    effective["outputs"].update(
        repair_protocol["output_overrides"]
    )
    effective["repair_identity"] = {
        "repair_protocol_path": str(
            protocol_path.relative_to(REPO_ROOT)
        ),
        "repair_protocol_file_sha256": sha256_file(protocol_path),
        "repair_protocol_payload_sha256": repair_protocol[
            "protocol_payload_sha256"
        ],
        "superseded_v1_cache_resumed": False,
    }
    return repair_protocol, effective


def validate_protocol_v2(protocol: Mapping[str, Any]) -> None:
    failures: list[str] = []
    if protocol.get("schema") != {
        "name": "csgnn_tu_stage1_training_repair",
        "version": 2,
    }:
        failures.append("schema")
    repair = protocol.get("repair", {})
    expected = {
        "scope": "cache_harness_only",
        "neural_core_modified": False,
        "semantic_spec_modified": False,
        "K": 4,
        "R": 6,
        "production_cycle_backend": PRODUCTION_BACKEND,
        "independent_verifier_backend": VERIFIER_BACKEND,
        "networkx_version": "3.6.1",
        "canonicalization": (
            "lexicographically_minimum_rotation_over_both_orientations"
        ),
        "per_graph_verifier_max_dfs_states": 5000000,
        "per_graph_maximum_seconds": 600.0,
        "per_graph_maximum_cycles": 1000000,
        "per_graph_maximum_incidences": 6000000,
        "verify_every_graph_before_publish": True,
        "exact_all_cycle_allowed": False,
    }
    if repair != expected:
        failures.append("repair contract")
    frozen = protocol.get("frozen_failure_evidence", {})
    if frozen.get("completed_graph_count") != 122:
        failures.append("failed graph count")
    if frozen.get("resume_allowed") is not False:
        failures.append("resume_allowed")
    if frozen.get("mutation_allowed") is not False:
        failures.append("mutation_allowed")
    continuation = protocol.get("automatic_continuation", {})
    if continuation != {
        "stage_boundaries_are_audit_checkpoints": True,
        "human_approval_required_after_pass": False,
        "continue_only_if_self_audit_passes": True,
    }:
        failures.append("automatic continuation")
    if failures:
        raise TUStage1TrainingV2Error(
            "invalid v2 repair protocol: " + ", ".join(failures)
        )


def source_hashes_v2() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for relative in V2_SOURCE_PATHS:
        path = REPO_ROOT / relative
        if not path.is_file():
            raise TUStage1TrainingV2Error(
                f"required v2 source missing: {relative}"
            )
        rows.append({"path": relative, "sha256": sha256_file(path)})
    return rows


def _graph_inventory(root: Path) -> tuple[int, str]:
    rows = [
        {
            "path": str(path.relative_to(REPO_ROOT)),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted((root / "graphs").glob("*.json"))
    ]
    return len(rows), sha256_payload(rows)


def verify_frozen_failure_evidence(
    repair_protocol: Mapping[str, Any],
) -> dict[str, Any]:
    frozen = repair_protocol["frozen_failure_evidence"]
    checks = (
        ("progress", frozen["progress"]),
        ("failure_receipt", frozen["failure_receipt"]),
        ("cli_failure_receipt", frozen["cli_failure_receipt"]),
    )
    verified: dict[str, Any] = {}
    for name, spec in checks:
        path = repo_path(spec["path"])
        if not path.is_file():
            raise TUStage1TrainingV2Error(
                f"frozen v1 failure evidence absent: {path}"
            )
        actual = sha256_file(path)
        if actual != spec["file_sha256"]:
            raise TUStage1TrainingV2Error(
                f"frozen v1 failure evidence mutated: {name}"
            )
        verified[name] = {
            "path": spec["path"],
            "file_sha256": actual,
        }
    root = repo_path(frozen["failed_cache_root"])
    count, inventory_sha = _graph_inventory(root)
    if count != frozen["completed_graph_count"]:
        raise TUStage1TrainingV2Error(
            "frozen v1 completed-graph count changed"
        )
    if inventory_sha != frozen["completed_graph_inventory_sha256"]:
        raise TUStage1TrainingV2Error(
            "frozen v1 graph inventory changed"
        )
    progress = json.loads(
        repo_path(frozen["progress"]["path"]).read_text(encoding="utf-8")
    )
    failure = json.loads(
        repo_path(frozen["failure_receipt"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    cli = json.loads(
        repo_path(frozen["cli_failure_receipt"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    trigger = frozen["trigger"]
    expected_error = (
        f"{trigger['resource_name']} exceeded: "
        f"observed={trigger['observed']} limit={trigger['limit']}"
    )
    if progress.get("completed_graphs") != 122:
        raise TUStage1TrainingV2Error(
            "v1 progress completed count mismatch"
        )
    if failure.get("status") != "failed":
        raise TUStage1TrainingV2Error("v1 failure status mismatch")
    if (
        cli.get("status") != "failed"
        or cli.get("RC") != 1
        or cli.get("error") != expected_error
    ):
        raise TUStage1TrainingV2Error(
            "v1 CLI failure semantics mismatch"
        )
    return {
        "failed_cache_root": frozen["failed_cache_root"],
        "completed_graph_count": count,
        "completed_graph_inventory_sha256": inventory_sha,
        "trigger": dict(trigger),
        "verified_files": verified,
        "mutation_detected": False,
        "resume_attempted": False,
    }


def _verify_superseded_cpu_gate(
    repair_protocol: Mapping[str, Any],
) -> dict[str, Any]:
    base = load_base_protocol(
        repair_protocol["base_protocol"]["path"]
    )
    base_audit = verify_base_cpu_gate(base)
    for name, identity_key in (
        ("completion_receipt", "completion_identity_sha256"),
        ("self_audit", "audit_identity_sha256"),
    ):
        spec = repair_protocol["superseded_cpu_gate"][name]
        path = repo_path(spec["path"])
        if sha256_file(path) != spec["file_sha256"]:
            raise TUStage1TrainingV2Error(
                f"superseded CPU gate SHA mismatch: {name}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get(identity_key) != spec["identity_sha256"]:
            raise TUStage1TrainingV2Error(
                f"superseded CPU gate identity mismatch: {name}"
            )
    return base_audit


def record_cpu_gate_v2(
    repair_protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
    *,
    targeted_test_count: int,
    full_test_count: int,
) -> dict[str, Any]:
    if int(targeted_test_count) < 24:
        raise TUStage1TrainingV2Error(
            "v2 targeted test count below gate"
        )
    if int(full_test_count) < 1286:
        raise TUStage1TrainingV2Error(
            "v2 full regression count below gate"
        )
    state = tracked_state()
    if not state["unstaged_diff_empty"] or not state["staged_diff_empty"]:
        raise TUStage1TrainingV2Error(
            "tracked worktree dirty at v2 CPU gate"
        )
    base_audit = _verify_superseded_cpu_gate(repair_protocol)
    failure_evidence = verify_frozen_failure_evidence(repair_protocol)
    frozen_inputs = verify_frozen_inputs(
        effective,
        deep_stage0=True,
    )
    sources = source_hashes_v2()
    receipt = {
        "schema": {
            "name": "csgnn_tu_stage1_cpu_gate",
            "version": 2,
        },
        "status": "complete",
        "RC": 0,
        "targeted_test_count": int(targeted_test_count),
        "targeted_tests_passed": int(targeted_test_count),
        "full_test_count": int(full_test_count),
        "full_tests_passed": int(full_test_count),
        "repair_protocol_payload_sha256": repair_protocol[
            "protocol_payload_sha256"
        ],
        "superseded_cpu_audit_identity_sha256": base_audit[
            "audit_identity_sha256"
        ],
        "frozen_failure_evidence": failure_evidence,
        "frozen_input_identities": frozen_inputs,
        "source_hashes": sources,
        "tracked_state": state,
        "cuda_invoked": False,
        "training_executed": False,
        "exact_all_preprocessing_resumed": False,
        "failed_v1_cache_resumed": False,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    root = repo_path(effective["outputs"]["cpu_gate_root"])
    write_once_or_identical(root / "completion_receipt.json", receipt)
    audit = {
        "schema": {
            "name": "csgnn_tu_stage1_cpu_gate_self_audit",
            "version": 2,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(root / "completion_receipt.json"),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "source_hashes": sources,
        "frozen_failure_evidence_mutated": False,
        "failed_v1_cache_resumed": False,
        "tracked_worktree_mutated": False,
        "cuda_invoked": False,
        "training_executed": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "self_audit.json", audit)
    return audit


def verify_cpu_gate_v2(
    repair_protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    root = repo_path(effective["outputs"]["cpu_gate_root"])
    receipt_path = root / "completion_receipt.json"
    audit_path = root / "self_audit.json"
    if not receipt_path.is_file() or not audit_path.is_file():
        raise TUStage1TrainingV2Error("v2 CPU gate artifacts absent")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if receipt.get("status") != "complete" or receipt.get("RC") != 0:
        raise TUStage1TrainingV2Error("v2 CPU gate incomplete")
    if audit.get("status") != "valid":
        raise TUStage1TrainingV2Error("v2 CPU gate audit invalid")
    if audit.get("receipt_sha256") != sha256_file(receipt_path):
        raise TUStage1TrainingV2Error(
            "v2 CPU gate receipt SHA mismatch"
        )
    if receipt.get("source_hashes") != source_hashes_v2():
        raise TUStage1TrainingV2Error(
            "v2 CPU gate source hashes stale"
        )
    if audit.get("source_hashes") != source_hashes_v2():
        raise TUStage1TrainingV2Error(
            "v2 CPU audit source hashes stale"
        )
    if receipt.get("tracked_state") != tracked_state():
        raise TUStage1TrainingV2Error(
            "tracked state changed after v2 CPU gate"
        )
    verify_frozen_failure_evidence(repair_protocol)
    return audit


def cache_stage_v2(
    repair_protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    before = tracked_state()
    verify_cpu_gate_v2(repair_protocol, effective)
    failure_before = verify_frozen_failure_evidence(repair_protocol)
    frozen_inputs = verify_frozen_inputs(
        effective,
        deep_stage0=True,
    )
    split = load_split_artifact(effective)
    audits: dict[str, Any] = {}
    for dataset in effective["datasets"]["order"]:
        graphs = load_tu_graphs(
            effective["datasets"]["root"],
            dataset,
            effective["datasets"]["expected_graph_counts"][dataset],
        )
        split_row = split_dataset(split, dataset)
        topology_sha = sha256_payload(
            [
                {
                    "graph_index": graph.graph_index,
                    "num_nodes": graph.num_nodes,
                    "original_directed_edge_count": len(
                        graph.edge_index[0]
                    ),
                    "simple_undirected_edge_count": (
                        sum(graph.simple_undirected_degrees) // 2
                    ),
                    "simple_undirected_topology_sha256": (
                        graph.topology_sha256
                    ),
                }
                for graph in graphs
            ]
        )
        expected_topology = split_row["topology_audit"][
            "full_topology_records_sha256"
        ]
        if topology_sha != expected_topology:
            raise TUStage1TrainingV2Error(
                f"{dataset}: v2 topology digest mismatch"
            )
        audits[dataset] = build_dataset_cache_v2(
            effective["outputs"]["cache_root"],
            dataset=dataset,
            graphs=graphs,
            K=effective["structure"]["K"],
            R=effective["structure"]["R"],
            repair=repair_protocol["repair"],
            resource_gate=effective["structure"][
                "application_resource_gate_per_dataset"
            ],
            input_identity={
                **frozen_inputs,
                "dataset_split_sha256": split_row[
                    "dataset_split_sha256"
                ],
                "full_topology_records_sha256": topology_sha,
                "repair_protocol_payload_sha256": repair_protocol[
                    "protocol_payload_sha256"
                ],
                "frozen_v1_failure_inventory_sha256": failure_before[
                    "completed_graph_inventory_sha256"
                ],
            },
        )
        expected_cycles = repair_protocol[
            "read_only_profiling_evidence"
        ][dataset]["cycle_occurrences"]
        if (
            audits[dataset]["support_totals"]["cycle_occurrences"]
            != expected_cycles
        ):
            raise TUStage1TrainingV2Error(
                f"{dataset}: v2 cycle total differs from profiling"
            )
    failure_after = verify_frozen_failure_evidence(repair_protocol)
    if failure_after != failure_before:
        raise TUStage1TrainingV2Error(
            "frozen v1 failure evidence changed during v2 cache build"
        )
    after = tracked_state()
    if after != before:
        raise TUStage1TrainingV2Error(
            "tracked worktree changed during v2 cache build"
        )
    root = repo_path(effective["outputs"]["cache_root"])
    receipt = {
        "schema": {
            "name": "csgnn_tu_stage1_cache_completion",
            "version": 2,
        },
        "status": "complete",
        "RC": 0,
        "dataset_audits": audits,
        "frozen_failure_evidence": failure_after,
        "frozen_input_identities": frozen_inputs,
        "repair_protocol_payload_sha256": repair_protocol[
            "protocol_payload_sha256"
        ],
        "source_hashes": source_hashes_v2(),
        "tracked_state_before": before,
        "tracked_state_after": after,
        "failed_v1_cache_resumed": False,
        "exact_all_preprocessing_resumed": False,
        "cuda_invoked": False,
        "training_executed": False,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    write_once_or_identical(root / "completion_receipt.json", receipt)
    audit = {
        "schema": {
            "name": "csgnn_tu_stage1_cache_stage_self_audit",
            "version": 2,
        },
        "status": "valid",
        "completion_receipt_sha256": sha256_file(
            root / "completion_receipt.json"
        ),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "dataset_audit_identities": {
            dataset: row["audit_identity_sha256"]
            for dataset, row in audits.items()
        },
        "frozen_v1_failure_evidence_mutated": False,
        "failed_v1_cache_resumed": False,
        "tracked_worktree_mutated": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "stage_self_audit.json", audit)
    return audit


def audit_cache_stage_v2(
    repair_protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    verify_cpu_gate_v2(repair_protocol, effective)
    verify_frozen_failure_evidence(repair_protocol)
    audits = {}
    for dataset in effective["datasets"]["order"]:
        graphs = load_tu_graphs(
            effective["datasets"]["root"],
            dataset,
            effective["datasets"]["expected_graph_counts"][dataset],
        )
        audits[dataset] = audit_dataset_cache_v2(
            effective["outputs"]["cache_root"],
            dataset=dataset,
            graphs=graphs,
            K=effective["structure"]["K"],
            R=effective["structure"]["R"],
            repair=repair_protocol["repair"],
        )
    return {"status": "valid", "dataset_audits": audits}


def gpu_smoke_stage_v2(
    repair_protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    verify_cpu_gate_v2(repair_protocol, effective)
    audit_cache_stage_v2(repair_protocol, effective)
    return gpu_smoke_stage(effective)


def one_fold_smoke_stage_v2(
    repair_protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    verify_cpu_gate_v2(repair_protocol, effective)
    audit_cache_stage_v2(repair_protocol, effective)
    return one_fold_smoke_stage(effective)


def full_training_stage_v2(
    repair_protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    verify_cpu_gate_v2(repair_protocol, effective)
    audit_cache_stage_v2(repair_protocol, effective)
    return full_training_stage(effective)


def aggregate_stage_v2(
    repair_protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    verify_cpu_gate_v2(repair_protocol, effective)
    audit_cache_stage_v2(repair_protocol, effective)
    return aggregate_stage(effective)
