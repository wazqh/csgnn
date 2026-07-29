from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn

from .neural_batch_v4 import (
    CSGNNGraphInputV4,
    collate_csgnn_graph_inputs_v4,
    move_csgnn_batch_v4,
)
from .neural_csgnn_v1 import (
    build_csgnn_core_v1,
    parameter_count_report,
)
from .tu_cycle_pilot_v1 import canonical_json, sha256_file, sha256_payload
from .tu_stage0_evidence_freeze_v1 import (
    load_freeze,
    validate_stage0_freeze,
)
from .tu_stage1_cache_v1 import (
    REPO_ROOT,
    TUStage1CacheError,
    TUGraphV1,
    atomic_json,
    audit_dataset_cache,
    build_dataset_cache,
    load_cached_records,
    load_tu_graphs,
    peak_rss_mib,
    repo_path,
    write_once_or_identical,
)


DEFAULT_PROTOCOL_PATH = (
    REPO_ROOT / "configs" / "csgnn_tu_stage1_training_v1.json"
)
SOURCE_PATHS = (
    "configs/csgnn_tu_stage1_training_v1.json",
    "codes/csgnn/tu_stage1_cache_v1.py",
    "codes/csgnn/tu_stage1_training_v1.py",
    "codes/scripts/run_tu_stage1_v1.py",
    "codes/tests/test_tu_stage1_cache_v1.py",
    "codes/tests/test_tu_stage1_training_v1.py",
    "docs/csgnn_tu_stage1_training_v1.md",
)
VARIANT_ORDER = ("CSGNN-E", "CSGNN-P", "CSGNN-C", "CSGNN-Full")
COMPARISONS = (
    ("Full-P", "CSGNN-Full", "CSGNN-P"),
    ("C-E", "CSGNN-C", "CSGNN-E"),
    ("Full-C", "CSGNN-Full", "CSGNN-C"),
    ("P-E", "CSGNN-P", "CSGNN-E"),
)


class TUStage1TrainingError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedBatchV1:
    runtime_batch: Any
    raw_node_features: torch.Tensor
    raw_edge_features: torch.Tensor
    targets: torch.Tensor
    graph_indices: tuple[int, ...]
    role: str


class TUTargetAccessProbeV1:
    def __init__(self) -> None:
        self.counts = {"train": 0, "validation": 0, "test": 0}
        self.test_access_before_checkpoint_freeze = False
        self.checkpoint_frozen = False
        self.test_inference_invocation_count = 0

    def access(self, role: str, count: int) -> None:
        if role not in self.counts:
            raise TUStage1TrainingError(f"unknown data role: {role}")
        if role == "test" and not self.checkpoint_frozen:
            self.test_access_before_checkpoint_freeze = True
            raise TUStage1TrainingError(
                "test target access before checkpoint freeze"
            )
        self.counts[role] += int(count)

    def freeze_checkpoint(self) -> None:
        self.checkpoint_frozen = True

    def start_test_inference(self) -> None:
        if not self.checkpoint_frozen:
            raise TUStage1TrainingError(
                "test inference before checkpoint freeze"
            )
        if self.test_inference_invocation_count != 0:
            raise TUStage1TrainingError(
                "test inference invocation count would exceed one"
            )
        self.test_inference_invocation_count = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_access_counts": dict(self.counts),
            "checkpoint_frozen": self.checkpoint_frozen,
            "test_access_before_checkpoint_freeze": (
                self.test_access_before_checkpoint_freeze
            ),
            "test_inference_invocation_count": (
                self.test_inference_invocation_count
            ),
        }


class TUGraphClassifierV1(nn.Module):
    def __init__(
        self,
        *,
        core_variant: str,
        hidden_dim: int,
        num_layers: int,
        K: int,
        R: int,
        dropout: float,
        readout: str,
        num_classes: int,
    ):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.edge_encoder = nn.Linear(1, hidden_dim)
        self.core = build_csgnn_core_v1(
            core_variant,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            K=K,
            R=R,
            dropout=dropout,
            readout=readout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        batch: PreparedBatchV1,
        *,
        diagnostic_level: str = "none",
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        runtime = batch.runtime_batch
        node_hidden = self.node_encoder(batch.raw_node_features)
        edge_hidden = self.edge_encoder(batch.raw_edge_features)
        runtime = replace(
            runtime,
            node_hidden=node_hidden,
            original_edge_hidden=edge_hidden,
        )
        output = self.core(
            runtime,
            return_diagnostics=None,
            diagnostic_level=diagnostic_level,
            debug_validate=False,
        )
        return self.classifier(output.graph_embeddings), output.diagnostics


def protocol_payload_sha256(payload: Mapping[str, Any]) -> str:
    candidate = dict(payload)
    candidate.pop("protocol_payload_sha256", None)
    return sha256_payload(candidate)


def load_protocol(path: str | Path = DEFAULT_PROTOCOL_PATH) -> dict[str, Any]:
    protocol_path = repo_path(path)
    payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    actual = protocol_payload_sha256(payload)
    if payload.get("protocol_payload_sha256") != actual:
        raise TUStage1TrainingError(
            "training protocol payload SHA mismatch"
        )
    validate_protocol(payload)
    return payload


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    failures: list[str] = []
    if protocol.get("schema") != {
        "name": "csgnn_tu_stage1_training",
        "version": 1,
    }:
        failures.append("schema")
    structure = protocol.get("structure", {})
    if structure.get("mode") != "chordless_only":
        failures.append("structure.mode")
    if structure.get("exact_all_cycle_allowed") is not False:
        failures.append("exact_all_cycle_allowed")
    if int(structure.get("K", 0)) < 2:
        failures.append("K")
    if int(structure.get("R", 0)) < 3:
        failures.append("R")
    variants = protocol.get("variants", {})
    if tuple(variants.get("order", ())) != VARIANT_ORDER:
        failures.append("variant order")
    expected_mapping = {
        "CSGNN-E": "base_gine",
        "CSGNN-P": "hop_gine_geodesic",
        "CSGNN-C": "cc_witness_gine",
        "CSGNN-Full": "full_csgnn_geodesic_cc",
    }
    if variants.get("core_mapping") != expected_mapping:
        failures.append("variant mapping")
    lifecycle = protocol.get("lifecycle", {})
    required_false = (
        "automatic_retry",
        "automatic_resume",
        "seed_replacement",
        "test_target_access_before_checkpoint_freeze",
        "test_metric_in_selection",
        "tracked_worktree_mutation_allowed",
    )
    if any(lifecycle.get(key) is not False for key in required_false):
        failures.append("lifecycle false controls")
    if (
        lifecycle.get("stage_boundaries_are_audit_checkpoints") is not True
        or lifecycle.get("automatic_continuation_after_pass") is not True
    ):
        failures.append("automatic continuation")
    hardware = protocol.get("hardware", {})
    if hardware.get("logical_device") != "cuda:0":
        failures.append("logical_device")
    if hardware.get("cpu_fallback_allowed") is not False:
        failures.append("cpu_fallback_allowed")
    matrix = protocol.get("matrix", {})
    if matrix.get("outer_folds") != list(range(10)):
        failures.append("outer_folds")
    if matrix.get("recommended_initialization_seeds") != [0, 1, 2]:
        failures.append("recommended seeds")
    if matrix.get("minimum_initialization_seeds") != [0]:
        failures.append("minimum seeds")
    if failures:
        raise TUStage1TrainingError(
            "invalid training protocol: " + ", ".join(failures)
        )


def _git_bytes(*args: str) -> bytes:
    completed = subprocess.run(
        ("git", *args),
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    return completed.stdout


def tracked_state() -> dict[str, Any]:
    unstaged = _git_bytes("diff", "--binary")
    staged = _git_bytes("diff", "--cached", "--binary")
    return {
        "head": _git_bytes("rev-parse", "HEAD").decode().strip(),
        "tree": _git_bytes("rev-parse", "HEAD^{tree}").decode().strip(),
        "unstaged_diff_sha256": hashlib.sha256(unstaged).hexdigest(),
        "unstaged_diff_empty": not unstaged,
        "staged_diff_sha256": hashlib.sha256(staged).hexdigest(),
        "staged_diff_empty": not staged,
    }


def source_hashes() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for relative in SOURCE_PATHS:
        path = REPO_ROOT / relative
        if not path.is_file():
            raise TUStage1TrainingError(
                f"required training source missing: {relative}"
            )
        rows.append({"path": relative, "sha256": sha256_file(path)})
    return rows


def _verify_json_identity(
    spec: Mapping[str, Any],
    *,
    identity_key: str,
    required_status: str | None = None,
) -> dict[str, Any]:
    path = repo_path(spec["path"])
    if not path.is_file():
        raise TUStage1TrainingError(f"frozen input absent: {path}")
    if sha256_file(path) != spec["file_sha256"]:
        raise TUStage1TrainingError(f"frozen input SHA mismatch: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get(identity_key) != spec["identity_sha256"]:
        raise TUStage1TrainingError(
            f"frozen input identity mismatch: {path}"
        )
    if required_status is not None and payload.get("status") != required_status:
        raise TUStage1TrainingError(
            f"frozen input status mismatch: {path}"
        )
    return payload


def verify_frozen_inputs(
    protocol: Mapping[str, Any],
    *,
    deep_stage0: bool,
) -> dict[str, Any]:
    frozen = protocol["frozen_inputs"]
    stage0_path = repo_path(frozen["stage0_freeze"]["path"])
    if sha256_file(stage0_path) != frozen["stage0_freeze"]["file_sha256"]:
        raise TUStage1TrainingError("Stage 0 freeze-file SHA mismatch")
    freeze = load_freeze(stage0_path)
    if (
        freeze.get("freeze_payload_sha256")
        != frozen["stage0_freeze"]["identity_sha256"]
    ):
        raise TUStage1TrainingError("Stage 0 freeze identity mismatch")
    if deep_stage0:
        audit = validate_stage0_freeze(
            stage0_path,
            deep_artifacts=True,
        )
        if audit.get("status") != "valid":
            raise TUStage1TrainingError("Stage 0 deep audit failed")
        if audit.get("stage0_evidence_mutated") is not False:
            raise TUStage1TrainingError("Stage 0 evidence mutation")
    first43 = _verify_json_identity(
        frozen["first43_self_audit"],
        identity_key="audit_identity_sha256",
        required_status="valid",
    )
    compact = _verify_json_identity(
        frozen["compact_storage_self_audit"],
        identity_key="audit_identity_sha256",
        required_status="valid",
    )
    split = _verify_json_identity(
        frozen["split_artifact"],
        identity_key="split_artifact_identity_sha256",
    )
    split_audit = _verify_json_identity(
        frozen["split_self_audit"],
        identity_key="audit_identity_sha256",
        required_status="valid",
    )
    if split_audit.get("automatic_continuation_allowed") is not True:
        raise TUStage1TrainingError(
            "split self-audit does not allow continuation"
        )
    if first43.get("automatic_continuation_allowed") is not True:
        raise TUStage1TrainingError(
            "first43 self-audit does not allow continuation"
        )
    if compact.get("automatic_continuation_allowed") is not True:
        raise TUStage1TrainingError(
            "compact self-audit does not allow continuation"
        )
    return {
        "stage0_freeze_identity_sha256": freeze[
            "freeze_payload_sha256"
        ],
        "first43_audit_identity_sha256": first43[
            "audit_identity_sha256"
        ],
        "compact_audit_identity_sha256": compact[
            "audit_identity_sha256"
        ],
        "split_artifact_identity_sha256": split[
            "split_artifact_identity_sha256"
        ],
        "split_audit_identity_sha256": split_audit[
            "audit_identity_sha256"
        ],
    }


def load_split_artifact(protocol: Mapping[str, Any]) -> dict[str, Any]:
    path = repo_path(
        protocol["frozen_inputs"]["split_artifact"]["path"]
    )
    return json.loads(path.read_text(encoding="utf-8"))


def split_dataset(
    split_artifact: Mapping[str, Any], dataset: str
) -> dict[str, Any]:
    matches = [
        row
        for row in split_artifact["datasets"]
        if row["dataset"] == dataset
    ]
    if len(matches) != 1:
        raise TUStage1TrainingError(
            f"split artifact dataset lookup failed: {dataset}"
        )
    return dict(matches[0])


def load_all_graphs(
    protocol: Mapping[str, Any],
) -> dict[str, list[TUGraphV1]]:
    datasets = protocol["datasets"]
    return {
        dataset: load_tu_graphs(
            datasets["root"],
            dataset,
            datasets["expected_graph_counts"][dataset],
        )
        for dataset in datasets["order"]
    }


def record_cpu_gate(
    protocol: Mapping[str, Any],
    *,
    targeted_test_count: int,
    full_test_count: int,
) -> dict[str, Any]:
    if int(targeted_test_count) < 16:
        raise TUStage1TrainingError(
            "targeted CPU test count is below the protocol gate"
        )
    if int(full_test_count) < 1278:
        raise TUStage1TrainingError(
            "full CPU regression count is below the protocol gate"
        )
    state = tracked_state()
    if not state["unstaged_diff_empty"] or not state["staged_diff_empty"]:
        raise TUStage1TrainingError(
            "tracked worktree is dirty at CPU gate"
        )
    inputs = verify_frozen_inputs(protocol, deep_stage0=True)
    sources = source_hashes()
    receipt = {
        "schema": {
            "name": "csgnn_tu_stage1_cpu_gate_completion",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "targeted_test_count": int(targeted_test_count),
        "targeted_tests_passed": int(targeted_test_count),
        "full_test_count": int(full_test_count),
        "full_tests_passed": int(full_test_count),
        "targeted_command": (
            "PYTHONPATH=/data3/qhu/CSGNN/codes "
            "/data3/qhu/csgnn-venv/bin/python targeted_test_functions"
        ),
        "full_command": (
            "MPLCONFIGDIR=/data3/qhu/CSGNN/tmp/tests/matplotlib "
            "PYTHONPATH=/data3/qhu/CSGNN/codes "
            "/data3/qhu/csgnn-venv/bin/python codes/tests/run_tests.py"
        ),
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "frozen_input_identities": inputs,
        "source_hashes": sources,
        "tracked_state": state,
        "cuda_invoked": False,
        "training_executed": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    root = repo_path(protocol["outputs"]["cpu_gate_root"])
    write_once_or_identical(root / "completion_receipt.json", receipt)
    audit = {
        "schema": {
            "name": "csgnn_tu_stage1_cpu_gate_self_audit",
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(root / "completion_receipt.json"),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "source_hashes": sources,
        "tracked_worktree_mutated": False,
        "cuda_invoked": False,
        "training_executed": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "self_audit.json", audit)
    return audit


def verify_cpu_gate(protocol: Mapping[str, Any]) -> dict[str, Any]:
    root = repo_path(protocol["outputs"]["cpu_gate_root"])
    receipt_path = root / "completion_receipt.json"
    audit_path = root / "self_audit.json"
    if not receipt_path.is_file() or not audit_path.is_file():
        raise TUStage1TrainingError("CPU gate artifacts are absent")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if receipt.get("status") != "complete" or receipt.get("RC") != 0:
        raise TUStage1TrainingError("CPU gate receipt is not complete")
    if audit.get("status") != "valid":
        raise TUStage1TrainingError("CPU gate self-audit is not valid")
    if audit.get("receipt_sha256") != sha256_file(receipt_path):
        raise TUStage1TrainingError("CPU gate receipt SHA mismatch")
    if (
        receipt.get("protocol_payload_sha256")
        != protocol["protocol_payload_sha256"]
    ):
        raise TUStage1TrainingError("CPU gate protocol identity mismatch")
    current_sources = source_hashes()
    if receipt.get("source_hashes") != current_sources:
        raise TUStage1TrainingError("CPU gate source hashes are stale")
    if audit.get("source_hashes") != current_sources:
        raise TUStage1TrainingError(
            "CPU gate audit source hashes are stale"
        )
    if receipt.get("tracked_state") != tracked_state():
        raise TUStage1TrainingError(
            "tracked state changed after CPU gate"
        )
    if receipt.get("targeted_tests_passed", 0) < 16:
        raise TUStage1TrainingError("targeted CPU gate count mismatch")
    if receipt.get("full_tests_passed", 0) < 1278:
        raise TUStage1TrainingError("full CPU gate count mismatch")
    if receipt.get("automatic_continuation_allowed") is not True:
        raise TUStage1TrainingError("CPU gate blocks continuation")
    return audit


def cache_stage(protocol: Mapping[str, Any]) -> dict[str, Any]:
    before = tracked_state()
    if not before["unstaged_diff_empty"] or not before["staged_diff_empty"]:
        raise TUStage1TrainingError(
            "tracked worktree is dirty before cache stage"
        )
    verify_cpu_gate(protocol)
    inputs = verify_frozen_inputs(protocol, deep_stage0=True)
    graphs_by_dataset = load_all_graphs(protocol)
    split = load_split_artifact(protocol)
    structure = protocol["structure"]
    audits: dict[str, Any] = {}
    for dataset in protocol["datasets"]["order"]:
        split_row = split_dataset(split, dataset)
        actual_topology_sha = sha256_payload(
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
                for graph in graphs_by_dataset[dataset]
            ]
        )
        expected_topology_sha = split_row["topology_audit"][
            "full_topology_records_sha256"
        ]
        if actual_topology_sha != expected_topology_sha:
            raise TUStage1TrainingError(
                f"{dataset}: full topology digest mismatch"
            )
        audits[dataset] = build_dataset_cache(
            protocol["outputs"]["cache_root"],
            dataset=dataset,
            graphs=graphs_by_dataset[dataset],
            K=structure["K"],
            R=structure["R"],
            compiler_budgets=structure[
                "compiler_budgets_per_graph"
            ],
            resource_gate=structure[
                "application_resource_gate_per_dataset"
            ],
            input_identity={
                **inputs,
                "dataset_split_sha256": split_row[
                    "dataset_split_sha256"
                ],
                "full_topology_records_sha256": actual_topology_sha,
                "protocol_payload_sha256": protocol[
                    "protocol_payload_sha256"
                ],
            },
        )
    after = tracked_state()
    if after != before:
        raise TUStage1TrainingError(
            "unexpected tracked-worktree mutation during cache stage"
        )
    root = repo_path(protocol["outputs"]["cache_root"])
    receipt = {
        "schema": {
            "name": "csgnn_tu_stage1_cache_completion",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "dataset_audits": audits,
        "frozen_input_identities": inputs,
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "source_hashes": source_hashes(),
        "tracked_state_before": before,
        "tracked_state_after": after,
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
            "version": 1,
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
        "tracked_worktree_mutated": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "stage_self_audit.json", audit)
    return audit


def audit_cache_stage(protocol: Mapping[str, Any]) -> dict[str, Any]:
    verify_frozen_inputs(protocol, deep_stage0=True)
    graphs = load_all_graphs(protocol)
    structure = protocol["structure"]
    audits = {
        dataset: audit_dataset_cache(
            protocol["outputs"]["cache_root"],
            dataset=dataset,
            graphs=graphs[dataset],
            K=structure["K"],
            R=structure["R"],
        )
        for dataset in protocol["datasets"]["order"]
    }
    return {"status": "valid", "dataset_audits": audits}


def _parameter_seed(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(
        f"{int(base_seed)}|{name}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def initialize_model_deterministically(
    model: nn.Module,
    seed: int,
) -> dict[str, Any]:
    tensor_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            local_seed = _parameter_seed(seed, name)
            if name.endswith("bias"):
                parameter.zero_()
            elif ".gates." in name or name.endswith(".gate"):
                parameter.fill_(0.1)
            elif parameter.dim() == 1:
                parameter.fill_(1.0)
            else:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(local_seed)
                nn.init.xavier_uniform_(parameter, generator=generator)
            raw = (
                parameter.detach()
                .cpu()
                .contiguous()
                .numpy()
                .tobytes(order="C")
            )
            tensor_rows.append(
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
    manifest = {
        "schema": {
            "name": "csgnn_tu_stage1_initialization",
            "version": 1,
        },
        "seed": int(seed),
        "algorithm": "sha256_parameter_name_seeded_v1",
        "tensors": tensor_rows,
    }
    manifest["initialization_identity_sha256"] = sha256_payload(manifest)
    return manifest


def common_initialization_digests(
    manifests: Mapping[str, Mapping[str, Any]],
) -> dict[str, str]:
    by_variant = {
        variant: {
            row["name"]: row["sha256"]
            for row in manifest["tensors"]
        }
        for variant, manifest in manifests.items()
    }
    common = set.intersection(
        *(set(rows) for rows in by_variant.values())
    )
    result: dict[str, str] = {}
    for name in sorted(common):
        digests = {rows[name] for rows in by_variant.values()}
        if len(digests) != 1:
            raise TUStage1TrainingError(
                f"paired common initialization mismatch: {name}"
            )
        result[name] = next(iter(digests))
    return result


def build_model(
    protocol: Mapping[str, Any],
    *,
    dataset: str,
    variant: str,
    seed: int,
) -> tuple[TUGraphClassifierV1, dict[str, Any]]:
    model_config = protocol["model"]
    structure = protocol["structure"]
    model = TUGraphClassifierV1(
        core_variant=protocol["variants"]["core_mapping"][variant],
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        K=structure["K"],
        R=structure["R"],
        dropout=model_config["dropout"],
        readout=model_config["readout"],
        num_classes=protocol["datasets"]["num_classes"][dataset],
    )
    initialization = initialize_model_deterministically(model, seed)
    return model, initialization


def collate_indices(
    *,
    indices: Sequence[int],
    role: str,
    graphs: Sequence[TUGraphV1],
    cache_records: Sequence[Mapping[str, Any]],
    hidden_dim: int,
    K: int,
    R: int,
    probe: TUTargetAccessProbeV1,
) -> PreparedBatchV1:
    if not indices:
        raise TUStage1TrainingError("cannot collate an empty graph batch")
    graph_inputs: list[CSGNNGraphInputV4] = []
    node_features: list[torch.Tensor] = []
    edge_features: list[torch.Tensor] = []
    targets: list[int] = []
    for index in indices:
        graph = graphs[int(index)]
        cached = cache_records[int(index)]
        if cached["graph_index"] != int(index):
            raise TUStage1TrainingError("cache graph index misalignment")
        node_features.append(
            torch.tensor(
                [
                    [1.0, math.log1p(float(degree))]
                    for degree in graph.simple_undirected_degrees
                ],
                dtype=torch.float32,
            )
        )
        edge_count = len(graph.edge_index[0])
        edge_features.append(
            torch.ones((edge_count, 1), dtype=torch.float32)
        )
        graph_inputs.append(
            CSGNNGraphInputV4(
                node_hidden=torch.zeros(
                    (graph.num_nodes, hidden_dim), dtype=torch.float32
                ),
                original_edge_index=torch.tensor(
                    graph.edge_index, dtype=torch.long
                ).reshape(2, edge_count),
                original_edge_hidden=torch.zeros(
                    (edge_count, hidden_dim), dtype=torch.float32
                ),
                structural_artifact=cached["structural_artifact"],
            )
        )
        targets.append(graph.label)
    probe.access(role, len(indices))
    runtime = collate_csgnn_graph_inputs_v4(
        graph_inputs,
        hidden_dim=hidden_dim,
        K=K,
        R=R,
        require_structural=True,
    )
    return PreparedBatchV1(
        runtime_batch=runtime,
        raw_node_features=torch.cat(node_features, dim=0),
        raw_edge_features=torch.cat(edge_features, dim=0),
        targets=torch.tensor(targets, dtype=torch.long),
        graph_indices=tuple(int(value) for value in indices),
        role=role,
    )


def move_prepared_batch(
    batch: PreparedBatchV1, device: torch.device | str
) -> PreparedBatchV1:
    return PreparedBatchV1(
        runtime_batch=move_csgnn_batch_v4(batch.runtime_batch, device),
        raw_node_features=batch.raw_node_features.to(device),
        raw_edge_features=batch.raw_edge_features.to(device),
        targets=batch.targets.to(device),
        graph_indices=batch.graph_indices,
        role=batch.role,
    )


def deterministic_epoch_order(
    indices: Sequence[int],
    *,
    dataset: str,
    fold: int,
    seed: int,
    epoch: int,
) -> list[int]:
    return sorted(
        (int(value) for value in indices),
        key=lambda graph_index: hashlib.sha256(
            canonical_json(
                {
                    "dataset": dataset,
                    "fold": int(fold),
                    "seed": int(seed),
                    "epoch": int(epoch),
                    "graph_index": graph_index,
                    "scope": "tu_stage1_train_order_v1",
                }
            ).encode("utf-8")
        ).hexdigest(),
    )


def batches(
    indices: Sequence[int], batch_size: int
) -> Iterable[list[int]]:
    for start in range(0, len(indices), int(batch_size)):
        yield [int(value) for value in indices[start : start + batch_size]]


def accuracy_counts(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[int, int]:
    predictions = logits.argmax(dim=-1)
    return (
        int((predictions == targets).sum().detach().cpu().item()),
        int(targets.numel()),
    )


def _atomic_torch_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def _evaluate(
    *,
    model: nn.Module,
    indices: Sequence[int],
    role: str,
    graphs: Sequence[TUGraphV1],
    cache_records: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    device: torch.device,
    probe: TUTargetAccessProbeV1,
) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    started = time.perf_counter()
    with torch.no_grad():
        for chunk in batches(
            indices, protocol["optimization"]["batch_size"]
        ):
            batch = collate_indices(
                indices=chunk,
                role=role,
                graphs=graphs,
                cache_records=cache_records,
                hidden_dim=protocol["model"]["hidden_dim"],
                K=protocol["structure"]["K"],
                R=protocol["structure"]["R"],
                probe=probe,
            )
            logits, _ = model(move_prepared_batch(batch, device))
            batch_correct, batch_total = accuracy_counts(
                logits,
                torch.tensor(
                    [graphs[index].label for index in chunk],
                    dtype=torch.long,
                    device=device,
                ),
            )
            correct += batch_correct
            total += batch_total
    if total == 0:
        raise TUStage1TrainingError(f"{role}: empty evaluation result")
    return correct / total, time.perf_counter() - started


def verify_cuda_environment(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    hardware = protocol["hardware"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != hardware["cuda_visible_devices"]:
        raise TUStage1TrainingError(
            "CUDA_VISIBLE_DEVICES does not match formal configuration"
        )
    if not torch.cuda.is_available():
        raise TUStage1TrainingError(
            "CUDA unavailable and CPU fallback is forbidden"
        )
    if torch.cuda.device_count() != 1:
        raise TUStage1TrainingError(
            "formal CUDA binding must expose exactly one logical device"
        )
    device = torch.device(hardware["logical_device"])
    properties = torch.cuda.get_device_properties(device)
    total_mib = int(properties.total_memory // (1024 * 1024))
    if hardware["required_name_contains"] not in properties.name:
        raise TUStage1TrainingError("GPU name does not satisfy protocol")
    if total_mib < int(hardware["minimum_total_memory_mib"]):
        raise TUStage1TrainingError(
            "GPU memory does not satisfy protocol minimum"
        )
    return {
        "physical_gpu": hardware["physical_gpu"],
        "cuda_visible_devices": visible,
        "logical_device": str(device),
        "device_name": properties.name,
        "total_memory_mib": total_mib,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
    }


def gpu_smoke_stage(protocol: Mapping[str, Any]) -> dict[str, Any]:
    before = tracked_state()
    verify_frozen_inputs(protocol, deep_stage0=True)
    cache_audit = audit_cache_stage(protocol)
    hardware = verify_cuda_environment(protocol)
    device = torch.device(protocol["hardware"]["logical_device"])
    split = load_split_artifact(protocol)
    dataset = protocol["smoke"]["dataset_order"][0]
    graphs = load_tu_graphs(
        protocol["datasets"]["root"],
        dataset,
        protocol["datasets"]["expected_graph_counts"][dataset],
    )
    records = load_cached_records(
        protocol["outputs"]["cache_root"],
        dataset=dataset,
        graphs=graphs,
        K=protocol["structure"]["K"],
        R=protocol["structure"]["R"],
    )
    fold = split_dataset(split, dataset)["folds"][
        protocol["smoke"]["fold"]
    ]
    smoke_indices = fold["train_indices"][
        : protocol["smoke"]["one_batch_graphs"]
    ]
    manifests: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    for variant in VARIANT_ORDER:
        model, initialization = build_model(
            protocol,
            dataset=dataset,
            variant=variant,
            seed=protocol["smoke"]["seed"],
        )
        manifests[variant] = initialization
        model.to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=protocol["optimization"]["learning_rate"],
            weight_decay=protocol["optimization"]["weight_decay"],
        )
        probe = TUTargetAccessProbeV1()
        batch = collate_indices(
            indices=smoke_indices,
            role="train",
            graphs=graphs,
            cache_records=records,
            hidden_dim=protocol["model"]["hidden_dim"],
            K=protocol["structure"]["K"],
            R=protocol["structure"]["R"],
            probe=probe,
        )
        batch = move_prepared_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits, diagnostics = model(
            batch, diagnostic_level="summary"
        )
        loss = nn.functional.cross_entropy(logits, batch.targets)
        if not bool(torch.isfinite(loss)):
            raise TUStage1TrainingError(
                f"{variant}: non-finite smoke loss"
            )
        loss.backward()
        gradient_count = 0
        for parameter in model.parameters():
            if parameter.grad is not None:
                if not bool(torch.isfinite(parameter.grad).all()):
                    raise TUStage1TrainingError(
                        f"{variant}: non-finite smoke gradient"
                    )
                gradient_count += int(parameter.numel())
        if gradient_count == 0:
            raise TUStage1TrainingError(
                f"{variant}: no smoke gradients"
            )
        optimizer.step()
        results.append(
            {
                "variant": variant,
                "loss": float(loss.detach().cpu().item()),
                "logits_shape": list(logits.shape),
                "parameter_count": sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ),
                "core_parameter_count": parameter_count_report(model.core),
                "gradient_parameter_elements": gradient_count,
                "finite_loss": True,
                "finite_gradients": True,
                "cycle_tokens": diagnostics.get(
                    "num_cycle_tokens", 0
                ),
                "cycle_incidences": diagnostics.get(
                    "num_cycle_incidences", 0
                ),
            }
        )
        del model, optimizer, batch, logits, loss
        torch.cuda.empty_cache()
    common = common_initialization_digests(manifests)
    after = tracked_state()
    if after != before:
        raise TUStage1TrainingError(
            "unexpected tracked-worktree mutation during GPU smoke"
        )
    receipt = {
        "schema": {
            "name": "csgnn_tu_stage1_gpu_smoke",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "dataset": dataset,
        "fold": protocol["smoke"]["fold"],
        "seed": protocol["smoke"]["seed"],
        "graph_indices": smoke_indices,
        "results": results,
        "common_initialization_tensor_count": len(common),
        "common_initialization_sha256": sha256_payload(common),
        "hardware": hardware,
        "cache_audit": cache_audit,
        "tracked_state_before": before,
        "tracked_state_after": after,
        "test_target_access_count": 0,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    root = repo_path(protocol["outputs"]["smoke_root"])
    write_once_or_identical(root / "gpu_smoke_receipt.json", receipt)
    audit = {
        "schema": {
            "name": "csgnn_tu_stage1_gpu_smoke_self_audit",
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(
            root / "gpu_smoke_receipt.json"
        ),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "all_variants_completed": len(results) == 4,
        "finite_losses_and_gradients": all(
            row["finite_loss"] and row["finite_gradients"]
            for row in results
        ),
        "tracked_worktree_mutated": False,
        "test_target_accessed": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "gpu_smoke_self_audit.json", audit)
    return audit


def _run_identity(
    protocol: Mapping[str, Any],
    *,
    scope: str,
    dataset: str,
    fold: int,
    seed: int,
    variant: str,
    fold_split_sha256: str,
    cache_manifest_sha256: str,
    maximum_epochs: int,
    patience: int,
) -> dict[str, Any]:
    payload = {
        "schema": {"name": "csgnn_tu_stage1_run", "version": 1},
        "scope": scope,
        "dataset": dataset,
        "fold": int(fold),
        "seed": int(seed),
        "variant": variant,
        "core_variant": protocol["variants"]["core_mapping"][variant],
        "fold_split_sha256": fold_split_sha256,
        "cache_manifest_sha256": cache_manifest_sha256,
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "model": dict(protocol["model"]),
        "optimization": {
            **dict(protocol["optimization"]),
            "maximum_epochs": int(maximum_epochs),
            "early_stopping_patience": int(patience),
        },
        "structure": {
            "mode": "chordless_only",
            "K": protocol["structure"]["K"],
            "R": protocol["structure"]["R"],
        },
        "automatic_retry": False,
        "automatic_resume": False,
        "seed_replacement": False,
    }
    payload["run_identity_sha256"] = sha256_payload(payload)
    return payload


def audit_completed_run(run_root: Path) -> dict[str, Any]:
    completion_path = run_root / "completion_receipt.json"
    metrics_path = run_root / "metrics.json"
    freeze_path = run_root / "checkpoint_freeze.json"
    test_path = run_root / "test_metrics.json"
    required = (completion_path, metrics_path, freeze_path, test_path)
    if not all(path.is_file() for path in required):
        raise TUStage1TrainingError(
            f"incomplete existing run cannot be reused: {run_root}"
        )
    completion = json.loads(
        completion_path.read_text(encoding="utf-8")
    )
    if completion.get("status") != "complete":
        raise TUStage1TrainingError(
            f"existing run status is not complete: {run_root}"
        )
    if completion.get("RC") != 0:
        raise TUStage1TrainingError(
            f"existing run RC is nonzero: {run_root}"
        )
    if completion.get("test_evaluation_count") != 1:
        raise TUStage1TrainingError(
            f"existing run test count mismatch: {run_root}"
        )
    for row in completion.get("artifacts", []):
        path = run_root / row["relative_path"]
        if not path.is_file() or sha256_file(path) != row["sha256"]:
            raise TUStage1TrainingError(
                f"existing run artifact mismatch: {path}"
            )
    return completion


def run_one(
    protocol: Mapping[str, Any],
    *,
    scope: str,
    dataset: str,
    fold_number: int,
    seed: int,
    variant: str,
    graphs: Sequence[TUGraphV1],
    cache_records: Sequence[Mapping[str, Any]],
    split_row: Mapping[str, Any],
    maximum_epochs: int,
    patience: int,
    device: torch.device,
) -> dict[str, Any]:
    output_key = "smoke_root" if scope == "one_fold_smoke" else "training_root"
    run_root = (
        repo_path(protocol["outputs"][output_key])
        / "runs"
        / dataset
        / f"fold_{fold_number:02d}"
        / f"seed_{seed:02d}"
        / variant
    )
    if run_root.exists():
        completion = audit_completed_run(run_root)
        expected = _run_identity(
            protocol,
            scope=scope,
            dataset=dataset,
            fold=fold_number,
            seed=seed,
            variant=variant,
            fold_split_sha256=split_row["fold_split_sha256"],
            cache_manifest_sha256=sha256_file(
                repo_path(protocol["outputs"]["cache_root"])
                / dataset
                / "manifest.json"
            ),
            maximum_epochs=maximum_epochs,
            patience=patience,
        )
        if (
            completion.get("run_identity_sha256")
            != expected["run_identity_sha256"]
        ):
            raise TUStage1TrainingError(
                f"existing run identity mismatch: {run_root}"
            )
        return completion
    run_root.mkdir(parents=True, exist_ok=False)
    before = tracked_state()
    if not before["unstaged_diff_empty"] or not before["staged_diff_empty"]:
        raise TUStage1TrainingError("tracked worktree dirty before run")
    cache_manifest_path = (
        repo_path(protocol["outputs"]["cache_root"])
        / dataset
        / "manifest.json"
    )
    identity = _run_identity(
        protocol,
        scope=scope,
        dataset=dataset,
        fold=fold_number,
        seed=seed,
        variant=variant,
        fold_split_sha256=split_row["fold_split_sha256"],
        cache_manifest_sha256=sha256_file(cache_manifest_path),
        maximum_epochs=maximum_epochs,
        patience=patience,
    )
    write_once_or_identical(run_root / "run_identity.json", identity)
    model, initialization = build_model(
        protocol,
        dataset=dataset,
        variant=variant,
        seed=seed,
    )
    write_once_or_identical(
        run_root / "initialization_manifest.json", initialization
    )
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=protocol["optimization"]["learning_rate"],
        weight_decay=protocol["optimization"]["weight_decay"],
    )
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    probe = TUTargetAccessProbeV1()
    checkpoint_path = run_root / "best_checkpoint.pt"
    history: list[dict[str, Any]] = []
    best_validation = -math.inf
    best_epoch = 0
    stale = 0
    train_start = time.perf_counter()
    epoch_times: list[float] = []
    validation_times: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, int(maximum_epochs) + 1):
        epoch_start = time.perf_counter()
        order = deterministic_epoch_order(
            split_row["train_indices"],
            dataset=dataset,
            fold=fold_number,
            seed=seed,
            epoch=epoch,
        )
        model.train()
        total_loss = 0.0
        total_graphs = 0
        for chunk in batches(
            order, protocol["optimization"]["batch_size"]
        ):
            prepared = collate_indices(
                indices=chunk,
                role="train",
                graphs=graphs,
                cache_records=cache_records,
                hidden_dim=protocol["model"]["hidden_dim"],
                K=protocol["structure"]["K"],
                R=protocol["structure"]["R"],
                probe=probe,
            )
            prepared = move_prepared_batch(prepared, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(prepared)
            loss = nn.functional.cross_entropy(
                logits, prepared.targets
            )
            if not bool(torch.isfinite(loss)):
                raise TUStage1TrainingError(
                    f"{identity['run_identity_sha256']}: NaN/Inf loss"
                )
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all()
                ):
                    raise TUStage1TrainingError(
                        f"{identity['run_identity_sha256']}: "
                        "NaN/Inf gradient"
                    )
            nn.utils.clip_grad_norm_(
                model.parameters(),
                protocol["optimization"]["gradient_clip_norm"],
            )
            optimizer.step()
            count = int(prepared.targets.numel())
            total_loss += float(loss.detach().cpu().item()) * count
            total_graphs += count
        validation_accuracy, validation_seconds = _evaluate(
            model=model,
            indices=split_row["validation_indices"],
            role="validation",
            graphs=graphs,
            cache_records=cache_records,
            protocol=protocol,
            device=device,
            probe=probe,
        )
        if not math.isfinite(validation_accuracy):
            raise TUStage1TrainingError("non-finite validation metric")
        epoch_seconds = time.perf_counter() - epoch_start
        epoch_times.append(epoch_seconds)
        validation_times.append(validation_seconds)
        improved = validation_accuracy > best_validation
        if improved:
            best_validation = validation_accuracy
            best_epoch = epoch
            stale = 0
            _atomic_torch_save(
                checkpoint_path,
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_accuracy": validation_accuracy,
                    "run_identity_sha256": identity[
                        "run_identity_sha256"
                    ],
                },
            )
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(total_graphs, 1),
                "validation_accuracy": validation_accuracy,
                "validation_seconds": validation_seconds,
                "epoch_seconds": epoch_seconds,
                "checkpoint_improved": improved,
                "test_metric_read": False,
            }
        )
        atomic_json(run_root / "epoch_history.json", history)
        if stale >= int(patience):
            break
    if not checkpoint_path.is_file() or best_epoch <= 0:
        raise TUStage1TrainingError("best checkpoint was not produced")
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    if (
        checkpoint.get("run_identity_sha256")
        != identity["run_identity_sha256"]
    ):
        raise TUStage1TrainingError("checkpoint identity mismatch")
    model.load_state_dict(checkpoint["model_state_dict"])
    freeze = {
        "schema": {
            "name": "csgnn_tu_stage1_checkpoint_freeze",
            "version": 1,
        },
        "run_identity_sha256": identity["run_identity_sha256"],
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "selection_inputs": ["validation_accuracy"],
        "test_metric_used_for_selection": False,
        "test_target_access_count_before_freeze": probe.counts["test"],
    }
    freeze["checkpoint_freeze_identity_sha256"] = sha256_payload(freeze)
    write_once_or_identical(run_root / "checkpoint_freeze.json", freeze)
    probe.freeze_checkpoint()
    test_start = {
        "schema": {
            "name": "csgnn_tu_stage1_test_inference_start",
            "version": 1,
        },
        "run_identity_sha256": identity["run_identity_sha256"],
        "checkpoint_freeze_identity_sha256": freeze[
            "checkpoint_freeze_identity_sha256"
        ],
        "automatic_resume_allowed": False,
    }
    write_once_or_identical(
        run_root / "test_inference_started.json", test_start
    )
    probe.start_test_inference()
    test_accuracy, test_seconds = _evaluate(
        model=model,
        indices=split_row["test_indices"],
        role="test",
        graphs=graphs,
        cache_records=cache_records,
        protocol=protocol,
        device=device,
        probe=probe,
    )
    test_metrics = {
        "schema": {
            "name": "csgnn_tu_stage1_test_metrics",
            "version": 1,
        },
        "run_identity_sha256": identity["run_identity_sha256"],
        "test_accuracy": test_accuracy,
        "test_inference_seconds": test_seconds,
        "test_graph_count": len(split_row["test_indices"]),
        "test_evaluation_count": 1,
    }
    test_metrics["test_metrics_identity_sha256"] = sha256_payload(
        test_metrics
    )
    write_once_or_identical(run_root / "test_metrics.json", test_metrics)
    training_seconds = time.perf_counter() - train_start
    metrics = {
        "schema": {
            "name": "csgnn_tu_stage1_run_metrics",
            "version": 1,
        },
        "run_identity_sha256": identity["run_identity_sha256"],
        "dataset": dataset,
        "fold": fold_number,
        "seed": seed,
        "variant": variant,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_accuracy": best_validation,
        "test_accuracy": test_accuracy,
        "parameter_count": parameter_count,
        "mean_epoch_seconds": statistics.fmean(epoch_times),
        "mean_warm_epoch_seconds": statistics.fmean(
            epoch_times[1:] if len(epoch_times) > 1 else epoch_times
        ),
        "total_training_seconds": training_seconds,
        "total_validation_seconds": sum(validation_times),
        "test_inference_seconds": test_seconds,
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            if device.type == "cuda"
            else 0.0
        ),
        "peak_host_rss_mib": peak_rss_mib(),
        "cache_reuse_count": 1,
        "target_access_audit": probe.to_dict(),
        "status": "complete",
    }
    if not all(
        math.isfinite(float(metrics[key]))
        for key in (
            "best_validation_accuracy",
            "test_accuracy",
            "mean_epoch_seconds",
            "total_training_seconds",
        )
    ):
        raise TUStage1TrainingError("run produced non-finite metrics")
    metrics["metrics_identity_sha256"] = sha256_payload(metrics)
    write_once_or_identical(run_root / "metrics.json", metrics)
    after = tracked_state()
    if after != before:
        raise TUStage1TrainingError(
            "unexpected tracked-worktree mutation during training run"
        )
    artifact_names = (
        "run_identity.json",
        "initialization_manifest.json",
        "epoch_history.json",
        "best_checkpoint.pt",
        "checkpoint_freeze.json",
        "test_inference_started.json",
        "test_metrics.json",
        "metrics.json",
    )
    completion = {
        "schema": {
            "name": "csgnn_tu_stage1_run_completion",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "run_identity_sha256": identity["run_identity_sha256"],
        "metrics_identity_sha256": metrics["metrics_identity_sha256"],
        "test_evaluation_count": (
            probe.test_inference_invocation_count
        ),
        "test_access_before_checkpoint_freeze": (
            probe.test_access_before_checkpoint_freeze
        ),
        "automatic_retry_triggered": False,
        "automatic_resume_triggered": False,
        "seed_replacement_triggered": False,
        "tracked_state_before": before,
        "tracked_state_after": after,
        "artifacts": [
            {
                "relative_path": name,
                "sha256": sha256_file(run_root / name),
            }
            for name in artifact_names
        ],
    }
    completion["completion_identity_sha256"] = sha256_payload(completion)
    write_once_or_identical(
        run_root / "completion_receipt.json", completion
    )
    return completion


def _prepare_dataset(
    protocol: Mapping[str, Any],
    dataset: str,
) -> tuple[list[TUGraphV1], list[dict[str, Any]], dict[str, Any]]:
    graphs = load_tu_graphs(
        protocol["datasets"]["root"],
        dataset,
        protocol["datasets"]["expected_graph_counts"][dataset],
    )
    records = load_cached_records(
        protocol["outputs"]["cache_root"],
        dataset=dataset,
        graphs=graphs,
        K=protocol["structure"]["K"],
        R=protocol["structure"]["R"],
    )
    split = split_dataset(load_split_artifact(protocol), dataset)
    return graphs, records, split


def one_fold_smoke_stage(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    before = tracked_state()
    verify_frozen_inputs(protocol, deep_stage0=True)
    audit_cache_stage(protocol)
    hardware = verify_cuda_environment(protocol)
    device = torch.device(protocol["hardware"]["logical_device"])
    results: list[dict[str, Any]] = []
    fold_number = protocol["smoke"]["fold"]
    seed = protocol["smoke"]["seed"]
    for dataset in protocol["smoke"]["dataset_order"]:
        graphs, records, split = _prepare_dataset(protocol, dataset)
        fold_row = split["folds"][fold_number]
        for variant in VARIANT_ORDER:
            completion = run_one(
                protocol,
                scope="one_fold_smoke",
                dataset=dataset,
                fold_number=fold_number,
                seed=seed,
                variant=variant,
                graphs=graphs,
                cache_records=records,
                split_row=fold_row,
                maximum_epochs=protocol["smoke"][
                    "one_fold_maximum_epochs"
                ],
                patience=protocol["smoke"]["one_fold_patience"],
                device=device,
            )
            metrics_path = (
                repo_path(protocol["outputs"]["smoke_root"])
                / "runs"
                / dataset
                / f"fold_{fold_number:02d}"
                / f"seed_{seed:02d}"
                / variant
                / "metrics.json"
            )
            metrics = json.loads(
                metrics_path.read_text(encoding="utf-8")
            )
            results.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "completion_identity_sha256": completion[
                        "completion_identity_sha256"
                    ],
                    "metrics": metrics,
                }
            )
    projected_recommended_seconds = 0.0
    full_epochs = protocol["optimization"]["maximum_epochs"]
    fold_count = len(protocol["matrix"]["outer_folds"])
    seed_count = len(
        protocol["matrix"]["recommended_initialization_seeds"]
    )
    for row in results:
        projected_recommended_seconds += (
            row["metrics"]["mean_warm_epoch_seconds"]
            * full_epochs
            * fold_count
            * seed_count
        )
    projected_hours = projected_recommended_seconds / 3600.0
    gate_hours = protocol["matrix"]["budget_tier_rule"][
        "maximum_projected_recommended_wall_hours"
    ]
    selected_tier = (
        "recommended_initialization_seeds"
        if projected_hours <= gate_hours
        else "minimum_initialization_seeds"
    )
    selected_seeds = protocol["matrix"][selected_tier]
    after = tracked_state()
    if after != before:
        raise TUStage1TrainingError(
            "unexpected tracked-worktree mutation during one-fold smoke"
        )
    receipt = {
        "schema": {
            "name": "csgnn_tu_stage1_one_fold_smoke",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "fold": fold_number,
        "seed": seed,
        "results": results,
        "hardware": hardware,
        "projected_recommended_wall_hours": projected_hours,
        "recommended_wall_gate_hours": gate_hours,
        "selected_seed_tier": selected_tier,
        "selected_seeds": selected_seeds,
        "test_leakage_detected": any(
            row["metrics"]["target_access_audit"][
                "test_access_before_checkpoint_freeze"
            ]
            for row in results
        ),
        "all_test_evaluation_counts_one": all(
            row["metrics"]["target_access_audit"][
                "test_inference_invocation_count"
            ]
            == 1
            for row in results
        ),
        "tracked_state_before": before,
        "tracked_state_after": after,
        "automatic_continuation_allowed": True,
    }
    if receipt["test_leakage_detected"]:
        raise TUStage1TrainingError("test leakage audit failed")
    if not receipt["all_test_evaluation_counts_one"]:
        raise TUStage1TrainingError("test-once audit failed")
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    root = repo_path(protocol["outputs"]["smoke_root"])
    write_once_or_identical(
        root / "one_fold_smoke_receipt.json", receipt
    )
    audit = {
        "schema": {
            "name": "csgnn_tu_stage1_one_fold_self_audit",
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(
            root / "one_fold_smoke_receipt.json"
        ),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "test_leakage_detected": False,
        "all_test_evaluation_counts_one": True,
        "selected_seed_tier": selected_tier,
        "selected_seeds": selected_seeds,
        "tracked_worktree_mutated": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(
        root / "one_fold_smoke_self_audit.json", audit
    )
    return audit


def _load_one_fold_receipt(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    root = repo_path(protocol["outputs"]["smoke_root"])
    audit_path = root / "one_fold_smoke_self_audit.json"
    receipt_path = root / "one_fold_smoke_receipt.json"
    if not audit_path.is_file() or not receipt_path.is_file():
        raise TUStage1TrainingError(
            "one-fold smoke artifacts are absent"
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "valid":
        raise TUStage1TrainingError("one-fold smoke audit invalid")
    if audit.get("receipt_sha256") != sha256_file(receipt_path):
        raise TUStage1TrainingError("one-fold smoke receipt SHA mismatch")
    return json.loads(receipt_path.read_text(encoding="utf-8"))


def full_training_stage(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    before = tracked_state()
    inputs = verify_frozen_inputs(protocol, deep_stage0=True)
    audit_cache_stage(protocol)
    hardware = verify_cuda_environment(protocol)
    smoke_receipt = _load_one_fold_receipt(protocol)
    if smoke_receipt.get("test_leakage_detected"):
        raise TUStage1TrainingError("smoke test leakage detected")
    seeds = [int(value) for value in smoke_receipt["selected_seeds"]]
    device = torch.device(protocol["hardware"]["logical_device"])
    completions: list[dict[str, Any]] = []
    for dataset in protocol["datasets"]["order"]:
        graphs, records, split = _prepare_dataset(protocol, dataset)
        for fold_number in protocol["matrix"]["outer_folds"]:
            fold_row = split["folds"][fold_number]
            for seed in seeds:
                paired: list[dict[str, Any]] = []
                for variant in VARIANT_ORDER:
                    completion = run_one(
                        protocol,
                        scope="full",
                        dataset=dataset,
                        fold_number=fold_number,
                        seed=seed,
                        variant=variant,
                        graphs=graphs,
                        cache_records=records,
                        split_row=fold_row,
                        maximum_epochs=protocol["optimization"][
                            "maximum_epochs"
                        ],
                        patience=protocol["optimization"][
                            "early_stopping_patience"
                        ],
                        device=device,
                    )
                    paired.append(completion)
                    completions.append(completion)
                if len(paired) != len(VARIANT_ORDER):
                    raise TUStage1TrainingError(
                        "paired variant completion invariant failed"
                    )
    after = tracked_state()
    if after != before:
        raise TUStage1TrainingError(
            "unexpected tracked-worktree mutation during full training"
        )
    expected_count = (
        len(protocol["datasets"]["order"])
        * len(protocol["matrix"]["outer_folds"])
        * len(seeds)
        * len(VARIANT_ORDER)
    )
    if len(completions) != expected_count:
        raise TUStage1TrainingError("full matrix completion count mismatch")
    root = repo_path(protocol["outputs"]["training_root"])
    receipt = {
        "schema": {
            "name": "csgnn_tu_stage1_full_training",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "selected_seed_tier": smoke_receipt["selected_seed_tier"],
        "seeds": seeds,
        "folds": protocol["matrix"]["outer_folds"],
        "variants": list(VARIANT_ORDER),
        "datasets": protocol["datasets"]["order"],
        "completed_runs": len(completions),
        "expected_runs": expected_count,
        "completion_identities_sha256": sha256_payload(
            sorted(
                row["completion_identity_sha256"]
                for row in completions
            )
        ),
        "frozen_input_identities": inputs,
        "hardware": hardware,
        "test_leakage_detected": any(
            row["test_access_before_checkpoint_freeze"]
            for row in completions
        ),
        "all_test_evaluation_counts_one": all(
            row["test_evaluation_count"] == 1 for row in completions
        ),
        "automatic_retry_triggered": False,
        "automatic_resume_triggered": False,
        "seed_replacement_triggered": False,
        "tracked_state_before": before,
        "tracked_state_after": after,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    if receipt["test_leakage_detected"]:
        raise TUStage1TrainingError("full training test leakage")
    if not receipt["all_test_evaluation_counts_one"]:
        raise TUStage1TrainingError("full training test-once failure")
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    write_once_or_identical(root / "completion_receipt.json", receipt)
    audit = {
        "schema": {
            "name": "csgnn_tu_stage1_full_training_self_audit",
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(
            root / "completion_receipt.json"
        ),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "completed_runs": expected_count,
        "paired_matrix_complete": True,
        "test_leakage_detected": False,
        "all_test_evaluation_counts_one": True,
        "tracked_worktree_mutated": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "self_audit.json", audit)
    return audit


def _collect_run_metrics(
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    root = repo_path(protocol["outputs"]["training_root"]) / "runs"
    rows: list[dict[str, Any]] = []
    if not root.is_dir():
        raise TUStage1TrainingError("full training run root absent")
    for metrics_path in sorted(root.rglob("metrics.json")):
        run_root = metrics_path.parent
        completion = audit_completed_run(run_root)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        identity = json.loads(
            (run_root / "run_identity.json").read_text(encoding="utf-8")
        )
        rows.append(
            {
                **metrics,
                "run_identity_sha256": identity[
                    "run_identity_sha256"
                ],
                "fold_split_sha256": identity[
                    "fold_split_sha256"
                ],
                "cache_manifest_sha256": identity[
                    "cache_manifest_sha256"
                ],
                "completion_identity_sha256": completion[
                    "completion_identity_sha256"
                ],
                "RC": completion["RC"],
                "completion_state": completion["status"],
                "test_evaluation_count": completion[
                    "test_evaluation_count"
                ],
            }
        )
    return rows


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        with open(temporary, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: (
                            canonical_json(row[key])
                            if isinstance(row.get(key), (dict, list))
                            else row.get(key, "")
                        )
                        for key in fieldnames
                    }
                )
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def _sample_std(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _fold_means(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str,
) -> dict[tuple[str, str, int], float]:
    groups: dict[tuple[str, str, int], list[float]] = {}
    for row in rows:
        key = (row["dataset"], row["variant"], int(row["fold"]))
        groups.setdefault(key, []).append(float(row[metric]))
    return {key: statistics.fmean(values) for key, values in groups.items()}


def _bootstrap_ci(
    values: Sequence[float],
    *,
    seed_text: str,
    replicates: int = 10000,
) -> list[float]:
    if not values:
        raise TUStage1TrainingError("cannot bootstrap empty values")
    rng = random.Random(
        int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16)
    )
    boot = []
    for _ in range(replicates):
        sample = [values[rng.randrange(len(values))] for _ in values]
        boot.append(statistics.fmean(sample))
    boot.sort()
    lower = boot[int(0.025 * (replicates - 1))]
    upper = boot[int(0.975 * (replicates - 1))]
    return [lower, upper]


def _exact_sign_flip_pvalue(values: Sequence[float]) -> float:
    observed = abs(statistics.fmean(values))
    count = 0
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(
            statistics.fmean(
                [value * sign for value, sign in zip(values, signs)]
            )
        )
        count += 1
        if statistic >= observed - 1e-15:
            extreme += 1
    return extreme / count


def aggregate_stage(protocol: Mapping[str, Any]) -> dict[str, Any]:
    before = tracked_state()
    verify_frozen_inputs(protocol, deep_stage0=True)
    full_root = repo_path(protocol["outputs"]["training_root"])
    full_audit_path = full_root / "self_audit.json"
    if not full_audit_path.is_file():
        raise TUStage1TrainingError("full-training self-audit absent")
    full_audit = json.loads(
        full_audit_path.read_text(encoding="utf-8")
    )
    if full_audit.get("status") != "valid":
        raise TUStage1TrainingError("full-training self-audit invalid")
    rows = _collect_run_metrics(protocol)
    if not rows:
        raise TUStage1TrainingError("no completed training rows")
    inventory_fields = (
        "dataset",
        "fold",
        "seed",
        "variant",
        "fold_split_sha256",
        "cache_manifest_sha256",
        "run_identity_sha256",
        "completion_identity_sha256",
        "RC",
        "completion_state",
        "best_epoch",
        "test_evaluation_count",
    )
    _write_csv(
        repo_path(protocol["outputs"]["run_inventory"]),
        inventory_fields,
        rows,
    )
    metric_fields = (
        "dataset",
        "fold",
        "seed",
        "variant",
        "best_validation_accuracy",
        "test_accuracy",
        "parameter_count",
        "best_epoch",
        "epochs_completed",
        "mean_epoch_seconds",
        "mean_warm_epoch_seconds",
        "total_training_seconds",
        "total_validation_seconds",
        "test_inference_seconds",
        "peak_gpu_memory_mib",
        "peak_host_rss_mib",
        "cache_reuse_count",
        "status",
    )
    _write_csv(
        repo_path(protocol["outputs"]["per_run_metrics"]),
        metric_fields,
        rows,
    )
    absolute_rows: list[dict[str, Any]] = []
    for dataset in protocol["datasets"]["order"]:
        for variant in VARIANT_ORDER:
            selected = [
                row
                for row in rows
                if row["dataset"] == dataset
                and row["variant"] == variant
            ]
            validation = [
                float(row["best_validation_accuracy"])
                for row in selected
            ]
            test = [float(row["test_accuracy"]) for row in selected]
            absolute_rows.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "validation_accuracy_mean": statistics.fmean(
                        validation
                    ),
                    "validation_accuracy_std": _sample_std(validation),
                    "test_accuracy_mean": statistics.fmean(test),
                    "test_accuracy_std": _sample_std(test),
                    "completed_runs": len(selected),
                    "parameter_count": int(
                        selected[0]["parameter_count"]
                    ),
                    "mean_best_epoch": statistics.fmean(
                        [float(row["best_epoch"]) for row in selected]
                    ),
                    "mean_epoch_seconds": statistics.fmean(
                        [
                            float(row["mean_warm_epoch_seconds"])
                            for row in selected
                        ]
                    ),
                    "peak_gpu_memory_mib": max(
                        float(row["peak_gpu_memory_mib"])
                        for row in selected
                    ),
                }
            )
    absolute_fields = tuple(absolute_rows[0].keys())
    _write_csv(
        repo_path(protocol["outputs"]["absolute_statistics"]),
        absolute_fields,
        absolute_rows,
    )
    fold_means = _fold_means(rows, metric="test_accuracy")
    paired: dict[str, Any] = {}
    for dataset in protocol["datasets"]["order"]:
        paired[dataset] = {}
        for name, richer, baseline in COMPARISONS:
            differences = [
                fold_means[(dataset, richer, fold)]
                - fold_means[(dataset, baseline, fold)]
                for fold in protocol["matrix"]["outer_folds"]
            ]
            paired[dataset][name] = {
                "definition": f"{richer} - {baseline}",
                "statistical_unit": "outer_fold_seed_mean",
                "fold_differences": differences,
                "mean_paired_difference": statistics.fmean(
                    differences
                ),
                "median_paired_difference": statistics.median(
                    differences
                ),
                "standard_deviation": _sample_std(differences),
                "winning_folds": sum(
                    value > 0 for value in differences
                ),
                "tied_folds": sum(value == 0 for value in differences),
                "cluster_bootstrap_95_ci": _bootstrap_ci(
                    differences,
                    seed_text=f"{dataset}|{name}|cluster_bootstrap_v1",
                ),
                "exact_sign_flip_pvalue": _exact_sign_flip_pvalue(
                    differences
                ),
            }
    paired_payload = {
        "schema": {
            "name": "csgnn_tu_stage1_paired_statistics",
            "version": 1,
        },
        "comparisons": paired,
        "bootstrap_replicates": 10000,
        "sign_flip_unit": "outer_fold",
    }
    paired_payload["identity_sha256"] = sha256_payload(paired_payload)
    atomic_json(
        repo_path(protocol["outputs"]["paired_statistics"]),
        paired_payload,
    )
    cache_costs: dict[str, Any] = {}
    for dataset in protocol["datasets"]["order"]:
        path = (
            repo_path(protocol["outputs"]["cache_root"])
            / dataset
            / "manifest.json"
        )
        cache_costs[dataset] = json.loads(
            path.read_text(encoding="utf-8")
        )
    cost_payload = {
        "schema": {
            "name": "csgnn_tu_stage1_cost_statistics",
            "version": 1,
        },
        "cache": cache_costs,
        "training": {
            dataset: {
                variant: {
                    "mean_epoch_seconds": statistics.fmean(
                        [
                            float(row["mean_warm_epoch_seconds"])
                            for row in rows
                            if row["dataset"] == dataset
                            and row["variant"] == variant
                        ]
                    ),
                    "total_training_seconds": sum(
                        float(row["total_training_seconds"])
                        for row in rows
                        if row["dataset"] == dataset
                        and row["variant"] == variant
                    ),
                    "peak_gpu_memory_mib": max(
                        float(row["peak_gpu_memory_mib"])
                        for row in rows
                        if row["dataset"] == dataset
                        and row["variant"] == variant
                    ),
                    "peak_host_rss_mib": max(
                        float(row["peak_host_rss_mib"])
                        for row in rows
                        if row["dataset"] == dataset
                        and row["variant"] == variant
                    ),
                }
                for variant in VARIANT_ORDER
            }
            for dataset in protocol["datasets"]["order"]
        },
    }
    cost_payload["identity_sha256"] = sha256_payload(cost_payload)
    atomic_json(
        repo_path(protocol["outputs"]["cost_statistics"]),
        cost_payload,
    )
    paper_payload = {
        "schema": {
            "name": "csgnn_tu_stage1_paper_results",
            "version": 1,
        },
        "absolute_statistics": absolute_rows,
        "paired_statistics": paired,
        "cost_statistics_identity_sha256": cost_payload[
            "identity_sha256"
        ],
        "exact_all_training_attempted": False,
        "claim_boundary": (
            "Exact All-Cycle remains a frozen preprocessing scalability "
            "baseline; predictive comparisons are E/P/C/Full with "
            "chordless support."
        ),
    }
    paper_payload["identity_sha256"] = sha256_payload(paper_payload)
    atomic_json(
        repo_path(protocol["outputs"]["paper_results"]),
        paper_payload,
    )
    macro_lines = [
        "% Auto-generated by csgnn_tu_stage1_training_v1.py",
        f"\\newcommand{{\\TUStageOneCompletedRuns}}{{{len(rows)}}}",
    ]
    aliases = {"IMDB-BINARY": "IMDBB", "IMDB-MULTI": "IMDBM"}
    variant_alias = {
        "CSGNN-E": "E",
        "CSGNN-P": "P",
        "CSGNN-C": "C",
        "CSGNN-Full": "Full",
    }
    for row in absolute_rows:
        prefix = (
            f"TU{aliases[row['dataset']]}{variant_alias[row['variant']]}"
        )
        macro_lines.append(
            f"\\newcommand{{\\{prefix}TestMean}}"
            f"{{{100.0 * row['test_accuracy_mean']:.2f}}}"
        )
        macro_lines.append(
            f"\\newcommand{{\\{prefix}TestStd}}"
            f"{{{100.0 * row['test_accuracy_std']:.2f}}}"
        )
    macro_path = repo_path(protocol["outputs"]["paper_macros"])
    macro_path.parent.mkdir(parents=True, exist_ok=True)
    macro_content = ("\n".join(macro_lines) + "\n").encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{macro_path.name}.",
        suffix=".tmp",
        dir=macro_path.parent,
    )
    os.close(descriptor)
    try:
        Path(temporary).write_bytes(macro_content)
        os.replace(temporary, macro_path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()
    after = tracked_state()
    if after != before:
        raise TUStage1TrainingError(
            "unexpected tracked-worktree mutation during aggregation"
        )
    artifacts = [
        protocol["outputs"][key]
        for key in (
            "run_inventory",
            "per_run_metrics",
            "absolute_statistics",
            "paired_statistics",
            "cost_statistics",
            "paper_results",
            "paper_macros",
        )
    ]
    receipt = {
        "schema": {
            "name": "csgnn_tu_stage1_aggregation_completion",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "completed_runs": len(rows),
        "artifacts": [
            {"path": path, "sha256": sha256_file(repo_path(path))}
            for path in artifacts
        ],
        "tracked_state_before": before,
        "tracked_state_after": after,
        "exact_all_training_attempted": False,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    write_once_or_identical(
        full_root / "aggregation_completion_receipt.json", receipt
    )
    audit = {
        "schema": {
            "name": "csgnn_tu_stage1_aggregation_self_audit",
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(
            full_root / "aggregation_completion_receipt.json"
        ),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "tracked_worktree_mutated": False,
        "exact_all_training_attempted": False,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(
        full_root / "aggregation_self_audit.json", audit
    )
    return audit
