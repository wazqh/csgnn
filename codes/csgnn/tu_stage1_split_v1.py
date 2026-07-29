from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from .structural_compiler_v4 import normalize_topology_v4
from .tu_cycle_pilot_v1 import canonical_json, sha256_file, sha256_payload
from .tu_stage0_evidence_freeze_v1 import (
    load_freeze,
    validate_stage0_freeze,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL_PATH = (
    REPO_ROOT / "configs" / "csgnn_tu_stage1_split_v1.json"
)
PROTOCOL_SCHEMA_NAME = "csgnn_tu_stage1_split"
PROTOCOL_SCHEMA_VERSION = 1
DATASETS = ("IMDB-BINARY", "IMDB-MULTI")
SOURCE_PATHS = (
    "codes/csgnn/tu_stage1_split_v1.py",
    "codes/scripts/build_tu_stage1_split_v1.py",
    "codes/tests/test_tu_stage1_split_v1.py",
    "configs/csgnn_tu_stage1_split_v1.json",
    "docs/csgnn_tu_stage1_split_v1.md",
    "codes/csgnn/structural_compiler_v4.py",
    "codes/csgnn/tu_cycle_pilot_v1.py",
    "codes/csgnn/tu_stage0_evidence_freeze_v1.py",
)


class TUStage1SplitError(RuntimeError):
    pass


def _repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def protocol_payload_sha256(payload: Mapping[str, Any]) -> str:
    semantic = copy.deepcopy(dict(payload))
    semantic.pop("protocol_payload_sha256", None)
    return sha256_payload(semantic)


def payload_identity(
    payload: Mapping[str, Any],
    *,
    identity_key: str,
) -> str:
    semantic = copy.deepcopy(dict(payload))
    semantic.pop(identity_key, None)
    return sha256_payload(semantic)


def load_protocol(
    path: str | Path = DEFAULT_PROTOCOL_PATH,
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TUStage1SplitError("split protocol must be a JSON object")
    validate_protocol(payload)
    return payload


def validate_protocol(payload: Mapping[str, Any]) -> None:
    failures: list[str] = []
    schema = payload.get("schema", {})
    if schema.get("name") != PROTOCOL_SCHEMA_NAME:
        failures.append("schema.name")
    if schema.get("version") != PROTOCOL_SCHEMA_VERSION:
        failures.append("schema.version")
    if payload.get("protocol_payload_sha256") != protocol_payload_sha256(payload):
        failures.append("protocol_payload_sha256")

    frozen = payload.get("frozen_stage0", {})
    expected_frozen = {
        "freeze_path": "configs/csgnn_tu_stage0_evidence_freeze_v1.json",
        "freeze_file_sha256": (
            "4add48fc0369ffa370fc12765e6157277df81e6500630e7f805cc7bb17c24d5e"
        ),
        "freeze_payload_sha256": (
            "3d0fbaaa469914c628aae98e435deefea5b11f04dc3be5b0d3d18e56858c9e03"
        ),
        "mutation_allowed": False,
    }
    if frozen != expected_frozen:
        failures.append("frozen_stage0")

    prior = payload.get("prior_stage", {})
    if tuple(prior) != (
        "first43_self_audit",
        "compact_storage_self_audit",
    ):
        failures.append("prior_stage.order")
    for name, row in prior.items():
        if row.get("required_status") != "valid":
            failures.append(f"prior_stage.{name}.required_status")
        if len(str(row.get("file_sha256", ""))) != 64:
            failures.append(f"prior_stage.{name}.file_sha256")
        if len(str(row.get("audit_identity_sha256", ""))) != 64:
            failures.append(f"prior_stage.{name}.audit_identity_sha256")

    datasets = payload.get("datasets", {})
    if datasets.get("root") != "datasets/TUDataset":
        failures.append("datasets.root")
    if tuple(datasets.get("order", ())) != DATASETS:
        failures.append("datasets.order")
    if datasets.get("expected_graph_counts") != {
        "IMDB-BINARY": 1000,
        "IMDB-MULTI": 1500,
    }:
        failures.append("datasets.expected_graph_counts")
    if datasets.get("expected_raw_label_distributions") != {
        "IMDB-BINARY": {"0": 500, "1": 500},
        "IMDB-MULTI": {"1": 500, "2": 500, "3": 500},
    }:
        failures.append("datasets.expected_raw_label_distributions")
    if datasets.get("class_mapping_rule") != (
        "sorted_raw_labels_to_zero_based_contiguous"
    ):
        failures.append("datasets.class_mapping_rule")

    split = payload.get("split_contract", {})
    expected_split = {
        "algorithm": "sha256_ranked_class_stratified_nested_10fold_v1",
        "outer_folds": 10,
        "split_seed": 20260728,
        "outer_assignment": (
            "within_each_class_sha256_rank_then_position_modulo_10"
        ),
        "inner_validation_fraction": {"numerator": 1, "denominator": 10},
        "inner_assignment": (
            "within_outer_train_class_sha256_rank_then_take_exact_fraction"
        ),
        "serialized_index_order": "ascending_graph_index",
        "folds_regenerated_per_variant": False,
        "folds_regenerated_per_initialization_seed": False,
        "failed_seed_replacement": False,
        "test_fold_access_before_checkpoint_freeze_allowed": False,
        "test_metric_in_checkpoint_selection_allowed": False,
    }
    if split != expected_split:
        failures.append("split_contract")

    topology = payload.get("topology_audit", {})
    expected_topology = {
        "input": "raw_TU_A_and_graph_indicator_files",
        "projection": "simple_undirected_without_self_loops",
        "canonical_payload": "num_nodes_and_sorted_undirected_edge_pairs",
        "required_stage0_selected100_digest_match": True,
        "required_stage0_exact_all_prefix43_digest_match": True,
        "full_dataset_topology_records_sha256_required": True,
    }
    if topology != expected_topology:
        failures.append("topology_audit")

    outputs = payload.get("outputs", {})
    if outputs != {
        "root": "results/tu_stage1/splits",
        "split_artifact": "tud_10fold_stratified_v1.json",
        "completion_receipt": "split_completion_receipt.json",
        "self_audit": "split_self_audit.json",
    }:
        failures.append("outputs")

    continuation = payload.get("automatic_continuation", {})
    if continuation != {
        "stage_boundaries_are_audit_checkpoints": True,
        "human_approval_required_after_pass": False,
        "continue_only_if_self_audit_passes": True,
    }:
        failures.append("automatic_continuation")
    boundary = payload.get("execution_boundary", {})
    if boundary != {
        "exact_all_preprocessing_resumed": False,
        "training_executed": False,
        "cuda_invoked": False,
        "dataset_download_allowed": False,
    }:
        failures.append("execution_boundary")

    if failures:
        raise TUStage1SplitError(
            "invalid split protocol: " + ", ".join(failures)
        )


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (canonical_json(payload) + "\n").encode("utf-8")


def _write_once_or_identical(path: Path, content: bytes) -> str:
    if path.is_file():
        if path.read_bytes() != content:
            raise TUStage1SplitError(
                f"refusing to overwrite non-identical split artifact: {path}"
            )
        return "reused_identical"
    if path.exists():
        raise TUStage1SplitError(
            f"split artifact target is not a file: {path}"
        )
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
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            if path.read_bytes() != content:
                raise TUStage1SplitError(
                    f"split artifact appeared with different bytes: {path}"
                )
            Path(temporary_name).unlink()
            temporary_name = None
            return "reused_identical"
        os.replace(temporary_name, path)
        temporary_name = None
        return "created"
    finally:
        if temporary_name is not None and Path(temporary_name).exists():
            Path(temporary_name).unlink()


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
            raise TUStage1SplitError(
                f"required split source is missing: {relative}"
            )
        rows.append({"path": relative, "sha256": sha256_file(path)})
    return rows


def verify_prior_stage(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    for name, expected in protocol["prior_stage"].items():
        path = _repo_path(expected["path"])
        if not path.is_file():
            raise TUStage1SplitError(f"prior-stage audit missing: {path}")
        actual_sha = sha256_file(path)
        if actual_sha != expected["file_sha256"]:
            raise TUStage1SplitError(
                f"prior-stage audit SHA mismatch: {name}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != expected["required_status"]:
            raise TUStage1SplitError(
                f"prior-stage audit status mismatch: {name}"
            )
        if (
            payload.get("audit_identity_sha256")
            != expected["audit_identity_sha256"]
        ):
            raise TUStage1SplitError(
                f"prior-stage audit identity mismatch: {name}"
            )
        if payload.get("automatic_continuation_allowed") is not True:
            raise TUStage1SplitError(
                f"prior-stage continuation is not allowed: {name}"
            )
        verified.append(
            {
                "name": name,
                "path": expected["path"],
                "file_sha256": actual_sha,
                "audit_identity_sha256": payload[
                    "audit_identity_sha256"
                ],
                "status": payload["status"],
            }
        )
    return verified


def assert_frozen_stage0(
    protocol: Mapping[str, Any],
    *,
    deep_artifacts: bool,
) -> dict[str, Any]:
    frozen = protocol["frozen_stage0"]
    freeze_path = _repo_path(frozen["freeze_path"])
    if sha256_file(freeze_path) != frozen["freeze_file_sha256"]:
        raise TUStage1SplitError("Stage 0 freeze-file SHA mismatch")
    freeze = load_freeze(freeze_path)
    if freeze.get("freeze_payload_sha256") != frozen[
        "freeze_payload_sha256"
    ]:
        raise TUStage1SplitError("Stage 0 freeze identity mismatch")
    audit = validate_stage0_freeze(
        freeze_path,
        deep_artifacts=deep_artifacts,
    )
    if audit.get("status") != "valid":
        raise TUStage1SplitError("Stage 0 deep audit failed")
    if audit.get("stage0_evidence_mutated") is not False:
        raise TUStage1SplitError("Stage 0 mutation detected")
    if audit.get("training_executed") is not False:
        raise TUStage1SplitError("Stage 0 unexpectedly reports training")
    if audit.get("cuda_invoked") is not False:
        raise TUStage1SplitError("Stage 0 unexpectedly reports CUDA")
    return audit


def _raw_path(dataset_root: Path, dataset: str, suffix: str) -> Path:
    return dataset_root / dataset / "raw" / f"{dataset}_{suffix}.txt"


def _read_int_lines(path: Path) -> list[int]:
    if not path.is_file():
        raise TUStage1SplitError(
            f"required raw TU file is absent; download is forbidden: {path}"
        )
    values: list[int] = []
    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        text = raw.strip()
        if not text:
            raise TUStage1SplitError(
                f"{path}: empty line at {line_number}"
            )
        try:
            values.append(int(text))
        except ValueError as error:
            raise TUStage1SplitError(
                f"{path}: invalid integer at line {line_number}"
            ) from error
    return values


def _read_edge_lines(path: Path) -> list[tuple[int, int]]:
    if not path.is_file():
        raise TUStage1SplitError(
            f"required raw TU file is absent; download is forbidden: {path}"
        )
    edges: list[tuple[int, int]] = []
    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        fields = [field.strip() for field in raw.split(",")]
        if len(fields) != 2:
            raise TUStage1SplitError(
                f"{path}: invalid edge at line {line_number}"
            )
        try:
            left, right = (int(field) for field in fields)
        except ValueError as error:
            raise TUStage1SplitError(
                f"{path}: non-integer edge at line {line_number}"
            ) from error
        edges.append((left, right))
    return edges


def load_raw_tud_dataset(
    dataset_root: str | Path,
    dataset: str,
    *,
    expected_graph_count: int,
) -> dict[str, Any]:
    root = _repo_path(dataset_root)
    indicator_path = _raw_path(root, dataset, "graph_indicator")
    labels_path = _raw_path(root, dataset, "graph_labels")
    edge_path = _raw_path(root, dataset, "A")
    indicators = _read_int_lines(indicator_path)
    raw_labels = _read_int_lines(labels_path)
    raw_edges = _read_edge_lines(edge_path)
    if len(raw_labels) != expected_graph_count:
        raise TUStage1SplitError(
            f"{dataset}: graph-label count mismatch"
        )
    if not indicators:
        raise TUStage1SplitError(f"{dataset}: graph indicator is empty")
    if min(indicators) != 1 or max(indicators) != expected_graph_count:
        raise TUStage1SplitError(
            f"{dataset}: graph indicators do not span the expected graphs"
        )
    if any(left > right for left, right in zip(indicators, indicators[1:])):
        raise TUStage1SplitError(
            f"{dataset}: graph indicators are not nondecreasing"
        )
    expected_ids = set(range(1, expected_graph_count + 1))
    if set(indicators) != expected_ids:
        raise TUStage1SplitError(
            f"{dataset}: graph indicator IDs are not contiguous"
        )

    graph_nodes: list[list[int]] = [
        [] for _ in range(expected_graph_count)
    ]
    local_index_by_global: list[int] = [0] * len(indicators)
    for global_zero, graph_one in enumerate(indicators):
        graph_zero = graph_one - 1
        local_index_by_global[global_zero] = len(graph_nodes[graph_zero])
        graph_nodes[graph_zero].append(global_zero)
    graph_edges: list[list[tuple[int, int]]] = [
        [] for _ in range(expected_graph_count)
    ]
    for left_one, right_one in raw_edges:
        left_zero = left_one - 1
        right_zero = right_one - 1
        if (
            left_zero < 0
            or right_zero < 0
            or left_zero >= len(indicators)
            or right_zero >= len(indicators)
        ):
            raise TUStage1SplitError(
                f"{dataset}: raw edge references an invalid global node"
            )
        left_graph = indicators[left_zero] - 1
        right_graph = indicators[right_zero] - 1
        if left_graph != right_graph:
            raise TUStage1SplitError(
                f"{dataset}: raw edge crosses graph boundaries"
            )
        graph_edges[left_graph].append(
            (
                local_index_by_global[left_zero],
                local_index_by_global[right_zero],
            )
        )

    topology_records: list[dict[str, Any]] = []
    for graph_index in range(expected_graph_count):
        topology = normalize_topology_v4(
            graph_edges[graph_index],
            num_nodes=len(graph_nodes[graph_index]),
        )
        topology_records.append(
            {
                "graph_index": graph_index,
                "num_nodes": topology.num_nodes,
                "original_directed_edge_count": (
                    topology.original_directed_edge_count
                ),
                "simple_undirected_edge_count": (
                    topology.simple_undirected_edge_count
                ),
                "simple_undirected_topology_sha256": (
                    topology.simple_undirected_topology_sha256
                ),
            }
        )

    unique_raw_labels = sorted(set(raw_labels))
    mapping = {
        raw_label: canonical
        for canonical, raw_label in enumerate(unique_raw_labels)
    }
    canonical_labels = [mapping[value] for value in raw_labels]
    raw_files = (edge_path, indicator_path, labels_path)
    return {
        "dataset": dataset,
        "graph_count": expected_graph_count,
        "node_count": len(indicators),
        "raw_directed_edge_count": len(raw_edges),
        "raw_labels": raw_labels,
        "canonical_labels": canonical_labels,
        "class_mapping": mapping,
        "topology_records": topology_records,
        "raw_files": [
            {
                "path": str(path.relative_to(REPO_ROOT)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in raw_files
        ],
    }


def _compact_topology_records(
    records: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
) -> list[dict[str, Any]]:
    return [
        {
            "graph_index": int(index),
            "simple_undirected_topology_sha256": records[index][
                "simple_undirected_topology_sha256"
            ],
        }
        for index in indices
    ]


def verify_topology_against_stage0(
    raw_dataset: Mapping[str, Any],
    freeze_dataset: Mapping[str, Any],
) -> dict[str, Any]:
    records = raw_dataset["topology_records"]
    selected = [int(value) for value in freeze_dataset["selected_graph_indices"]]
    prefix = [
        int(value)
        for value in freeze_dataset["exact_all_completed_graph_indices"]
    ]
    selected_digest = sha256_payload(
        _compact_topology_records(records, selected)
    )
    prefix_digest = sha256_payload(
        _compact_topology_records(records, prefix)
    )
    if selected_digest != freeze_dataset[
        "selected_topology_records_sha256"
    ]:
        raise TUStage1SplitError(
            f"{raw_dataset['dataset']}: Stage 0 selected-100 topology mismatch"
        )
    if prefix_digest != freeze_dataset[
        "exact_all_completed_topology_records_sha256"
    ]:
        raise TUStage1SplitError(
            f"{raw_dataset['dataset']}: Stage 0 first-43 topology mismatch"
        )
    return {
        "selected100_topology_records_sha256": selected_digest,
        "selected100_matches_frozen_stage0": True,
        "exact_all_prefix43_topology_records_sha256": prefix_digest,
        "exact_all_prefix43_matches_frozen_stage0": True,
        "full_topology_records_sha256": sha256_payload(records),
    }


def _rank_digest(
    *,
    split_seed: int,
    dataset: str,
    class_label: int,
    graph_index: int,
    scope: str,
) -> str:
    return hashlib.sha256(
        canonical_json(
            {
                "algorithm": (
                    "sha256_ranked_class_stratified_nested_10fold_v1"
                ),
                "split_seed": int(split_seed),
                "dataset": dataset,
                "class_label": int(class_label),
                "graph_index": int(graph_index),
                "scope": scope,
            }
        ).encode("utf-8")
    ).hexdigest()


def _ranked_class_indices(
    indices: Iterable[int],
    labels: Sequence[int],
    *,
    split_seed: int,
    dataset: str,
    class_label: int,
    scope: str,
) -> list[int]:
    selected = [
        int(index) for index in indices if int(labels[index]) == class_label
    ]
    return sorted(
        selected,
        key=lambda graph_index: (
            _rank_digest(
                split_seed=split_seed,
                dataset=dataset,
                class_label=class_label,
                graph_index=graph_index,
                scope=scope,
            ),
            graph_index,
        ),
    )


def _label_distribution(
    indices: Sequence[int],
    labels: Sequence[int],
) -> dict[str, int]:
    counts = Counter(int(labels[index]) for index in indices)
    return {str(label): counts[label] for label in sorted(counts)}


def validate_fold(
    *,
    fold: Mapping[str, Any],
    graph_count: int,
    labels: Sequence[int],
    expected_classes: Sequence[int],
) -> None:
    train = [int(value) for value in fold["train_indices"]]
    validation = [int(value) for value in fold["validation_indices"]]
    test = [int(value) for value in fold["test_indices"]]
    if train != sorted(train) or validation != sorted(validation) or test != sorted(
        test
    ):
        raise TUStage1SplitError(
            f"fold {fold['fold']}: indices are not ascending"
        )
    train_set, validation_set, test_set = set(train), set(validation), set(test)
    if len(train_set) != len(train):
        raise TUStage1SplitError(f"fold {fold['fold']}: duplicate train index")
    if len(validation_set) != len(validation):
        raise TUStage1SplitError(
            f"fold {fold['fold']}: duplicate validation index"
        )
    if len(test_set) != len(test):
        raise TUStage1SplitError(f"fold {fold['fold']}: duplicate test index")
    if train_set & validation_set or train_set & test_set or validation_set & test_set:
        raise TUStage1SplitError(f"fold {fold['fold']}: split overlap")
    if train_set | validation_set | test_set != set(range(graph_count)):
        raise TUStage1SplitError(f"fold {fold['fold']}: split union mismatch")
    if any(
        index < 0 or index >= graph_count
        for index in train + validation + test
    ):
        raise TUStage1SplitError(f"fold {fold['fold']}: index out of range")
    for split_name, indices in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        distribution = _label_distribution(indices, labels)
        if distribution != fold[f"{split_name}_label_distribution"]:
            raise TUStage1SplitError(
                f"fold {fold['fold']}: {split_name} distribution mismatch"
            )
        if sorted(int(key) for key in distribution) != list(expected_classes):
            raise TUStage1SplitError(
                f"fold {fold['fold']}: {split_name} misses a class"
            )
    expected_identity = sha256_payload(
        {
            "fold": int(fold["fold"]),
            "train_indices": train,
            "validation_indices": validation,
            "test_indices": test,
        }
    )
    if fold.get("fold_split_sha256") != expected_identity:
        raise TUStage1SplitError(
            f"fold {fold['fold']}: fold split identity mismatch"
        )


def make_nested_stratified_folds(
    *,
    dataset: str,
    labels: Sequence[int],
    outer_folds: int,
    split_seed: int,
    validation_numerator: int,
    validation_denominator: int,
) -> list[dict[str, Any]]:
    graph_count = len(labels)
    classes = sorted(set(int(label) for label in labels))
    if len(classes) < 2:
        raise TUStage1SplitError(f"{dataset}: at least two classes required")
    if outer_folds < 2:
        raise TUStage1SplitError("outer_folds must be at least two")
    if not 0 < validation_numerator < validation_denominator:
        raise TUStage1SplitError("invalid validation fraction")

    test_by_fold: list[set[int]] = [set() for _ in range(outer_folds)]
    all_indices = range(graph_count)
    for class_label in classes:
        ranked = _ranked_class_indices(
            all_indices,
            labels,
            split_seed=split_seed,
            dataset=dataset,
            class_label=class_label,
            scope="outer_test",
        )
        if len(ranked) % outer_folds:
            raise TUStage1SplitError(
                f"{dataset}: class {class_label} is not divisible by "
                f"{outer_folds} folds"
            )
        for position, graph_index in enumerate(ranked):
            test_by_fold[position % outer_folds].add(graph_index)

    folds: list[dict[str, Any]] = []
    all_set = set(range(graph_count))
    for fold_index in range(outer_folds):
        test_set = test_by_fold[fold_index]
        outer_train = all_set - test_set
        validation_set: set[int] = set()
        for class_label in classes:
            ranked = _ranked_class_indices(
                outer_train,
                labels,
                split_seed=split_seed,
                dataset=dataset,
                class_label=class_label,
                scope=f"inner_validation_fold_{fold_index}",
            )
            scaled = len(ranked) * validation_numerator
            if scaled % validation_denominator:
                raise TUStage1SplitError(
                    f"{dataset} fold {fold_index}: validation fraction is "
                    f"not exact for class {class_label}"
                )
            validation_count = scaled // validation_denominator
            validation_set.update(ranked[:validation_count])
        train = sorted(outer_train - validation_set)
        validation = sorted(validation_set)
        test = sorted(test_set)
        fold: dict[str, Any] = {
            "fold": fold_index,
            "train_indices": train,
            "validation_indices": validation,
            "test_indices": test,
            "train_graph_count": len(train),
            "validation_graph_count": len(validation),
            "test_graph_count": len(test),
            "train_label_distribution": _label_distribution(train, labels),
            "validation_label_distribution": _label_distribution(
                validation, labels
            ),
            "test_label_distribution": _label_distribution(test, labels),
        }
        fold["fold_split_sha256"] = sha256_payload(
            {
                "fold": fold_index,
                "train_indices": train,
                "validation_indices": validation,
                "test_indices": test,
            }
        )
        validate_fold(
            fold=fold,
            graph_count=graph_count,
            labels=labels,
            expected_classes=classes,
        )
        folds.append(fold)
    test_occurrences = Counter(
        index for fold in folds for index in fold["test_indices"]
    )
    if test_occurrences != Counter({index: 1 for index in range(graph_count)}):
        raise TUStage1SplitError(
            f"{dataset}: each graph must occur in exactly one test fold"
        )
    return folds


def _raw_feature_inventory(dataset_root: Path, dataset: str) -> dict[str, Any]:
    raw_root = dataset_root / dataset / "raw"
    optional_suffixes = (
        "node_attributes",
        "node_labels",
        "edge_attributes",
        "edge_labels",
    )
    presence = {
        suffix: _raw_path(dataset_root, dataset, suffix).is_file()
        for suffix in optional_suffixes
    }
    if any(presence.values()):
        raise TUStage1SplitError(
            f"{dataset}: unexpected raw feature file for frozen IMDB protocol"
        )
    return {
        "raw_root": str(raw_root.relative_to(REPO_ROOT)),
        "node_attributes_present": presence["node_attributes"],
        "node_labels_present": presence["node_labels"],
        "edge_attributes_present": presence["edge_attributes"],
        "edge_labels_present": presence["edge_labels"],
        "raw_node_feature_dimension": 0,
        "raw_edge_feature_dimension": 0,
    }


def build_split_artifact(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    freeze_path = _repo_path(protocol["frozen_stage0"]["freeze_path"])
    freeze = load_freeze(freeze_path)
    dataset_root = _repo_path(protocol["datasets"]["root"])
    split_contract = protocol["split_contract"]
    fraction = split_contract["inner_validation_fraction"]
    dataset_artifacts: list[dict[str, Any]] = []
    for dataset in DATASETS:
        expected_count = int(
            protocol["datasets"]["expected_graph_counts"][dataset]
        )
        raw = load_raw_tud_dataset(
            dataset_root,
            dataset,
            expected_graph_count=expected_count,
        )
        observed_raw_distribution = {
            str(label): count
            for label, count in sorted(Counter(raw["raw_labels"]).items())
        }
        if observed_raw_distribution != protocol["datasets"][
            "expected_raw_label_distributions"
        ][dataset]:
            raise TUStage1SplitError(
                f"{dataset}: raw label distribution mismatch"
            )
        expected_raw_files = freeze["datasets"][dataset]["raw_files"]
        if raw["raw_files"] != expected_raw_files:
            raise TUStage1SplitError(
                f"{dataset}: raw file identities differ from frozen Stage 0"
            )
        topology_audit = verify_topology_against_stage0(
            raw,
            freeze["datasets"][dataset],
        )
        folds = make_nested_stratified_folds(
            dataset=dataset,
            labels=raw["canonical_labels"],
            outer_folds=int(split_contract["outer_folds"]),
            split_seed=int(split_contract["split_seed"]),
            validation_numerator=int(fraction["numerator"]),
            validation_denominator=int(fraction["denominator"]),
        )
        dataset_payload: dict[str, Any] = {
            "dataset": dataset,
            "graph_count": raw["graph_count"],
            "node_count": raw["node_count"],
            "raw_directed_edge_count": raw["raw_directed_edge_count"],
            "raw_files": raw["raw_files"],
            "raw_files_collection_sha256": sha256_payload(raw["raw_files"]),
            "raw_label_distribution": observed_raw_distribution,
            "raw_labels_sha256": sha256_payload(raw["raw_labels"]),
            "class_mapping_raw_to_canonical": {
                str(raw_label): canonical
                for raw_label, canonical in sorted(
                    raw["class_mapping"].items()
                )
            },
            "canonical_label_distribution": _label_distribution(
                list(range(expected_count)),
                raw["canonical_labels"],
            ),
            "canonical_labels_sha256": sha256_payload(
                raw["canonical_labels"]
            ),
            "feature_inventory": _raw_feature_inventory(
                dataset_root, dataset
            ),
            "topology_audit": topology_audit,
            "folds": folds,
        }
        dataset_payload["dataset_split_sha256"] = sha256_payload(
            {
                "dataset": dataset,
                "graph_count": expected_count,
                "raw_labels_sha256": dataset_payload["raw_labels_sha256"],
                "canonical_labels_sha256": dataset_payload[
                    "canonical_labels_sha256"
                ],
                "full_topology_records_sha256": topology_audit[
                    "full_topology_records_sha256"
                ],
                "folds": [
                    {
                        "fold": fold["fold"],
                        "fold_split_sha256": fold["fold_split_sha256"],
                    }
                    for fold in folds
                ],
            }
        )
        dataset_artifacts.append(dataset_payload)

    payload: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_stage1_split_artifact",
            "version": 1,
        },
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "protocol_file_sha256": sha256_file(DEFAULT_PROTOCOL_PATH),
        "frozen_stage0": {
            "freeze_file_sha256": sha256_file(freeze_path),
            "freeze_payload_sha256": freeze["freeze_payload_sha256"],
            "evidence_mutated": False,
        },
        "prior_stage_audits": verify_prior_stage(protocol),
        "split_contract": copy.deepcopy(split_contract),
        "datasets": dataset_artifacts,
        "shared_across_variants": True,
        "shared_across_initialization_seeds": True,
        "test_access_policy": {
            "before_checkpoint_freeze": "forbidden",
            "checkpoint_selection_input": "validation_only",
            "test_evaluation_count_per_completed_run": 1,
        },
        "execution_observations": {
            "dataset_downloaded": False,
            "exact_all_preprocessing_resumed": False,
            "training_executed": False,
            "cuda_invoked": False,
        },
    }
    payload["split_artifact_identity_sha256"] = payload_identity(
        payload,
        identity_key="split_artifact_identity_sha256",
    )
    return payload


def validate_split_artifact(
    artifact: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    recomputed: Mapping[str, Any] | None = None,
) -> list[str]:
    failures: list[str] = []
    schema = artifact.get("schema", {})
    if schema != {
        "name": "csgnn_tu_stage1_split_artifact",
        "version": 1,
    }:
        failures.append("schema")
    if artifact.get("protocol_payload_sha256") != protocol[
        "protocol_payload_sha256"
    ]:
        failures.append("protocol_payload_sha256")
    if artifact.get("split_contract") != protocol["split_contract"]:
        failures.append("split_contract")
    if artifact.get("split_artifact_identity_sha256") != payload_identity(
        artifact,
        identity_key="split_artifact_identity_sha256",
    ):
        failures.append("split_artifact_identity_sha256")
    if artifact.get("shared_across_variants") is not True:
        failures.append("shared_across_variants")
    if artifact.get("shared_across_initialization_seeds") is not True:
        failures.append("shared_across_initialization_seeds")
    observations = artifact.get("execution_observations", {})
    for key in (
        "dataset_downloaded",
        "exact_all_preprocessing_resumed",
        "training_executed",
        "cuda_invoked",
    ):
        if observations.get(key) is not False:
            failures.append(f"execution_observations.{key}")
    datasets = artifact.get("datasets", ())
    if tuple(row.get("dataset") for row in datasets) != DATASETS:
        failures.append("datasets.order")
    for dataset_row in datasets:
        dataset = dataset_row.get("dataset")
        expected_count = protocol["datasets"]["expected_graph_counts"].get(
            dataset
        )
        if dataset_row.get("graph_count") != expected_count:
            failures.append(f"{dataset}.graph_count")
            continue
        folds = dataset_row.get("folds", ())
        if len(folds) != 10:
            failures.append(f"{dataset}.fold_count")
            continue
        canonical_distribution = dataset_row.get(
            "canonical_label_distribution", {}
        )
        labels: list[int] = []
        label_count = len(canonical_distribution)
        labels_digest_only = True
        if recomputed is not None:
            recomputed_row = next(
                row
                for row in recomputed["datasets"]
                if row["dataset"] == dataset
            )
            if dataset_row != recomputed_row:
                failures.append(f"{dataset}.recomputed_bytes")
            labels_digest_only = False
            raw = load_raw_tud_dataset(
                _repo_path(protocol["datasets"]["root"]),
                dataset,
                expected_graph_count=int(expected_count),
            )
            labels = raw["canonical_labels"]
        if not labels_digest_only:
            for fold in folds:
                try:
                    validate_fold(
                        fold=fold,
                        graph_count=int(expected_count),
                        labels=labels,
                        expected_classes=list(range(label_count)),
                    )
                except TUStage1SplitError:
                    failures.append(f"{dataset}.fold_{fold.get('fold')}")
    if recomputed is not None and dict(artifact) != dict(recomputed):
        failures.append("artifact_recomputed_mismatch")
    return failures


def _output_paths(
    protocol: Mapping[str, Any],
    output_root: str | Path | None,
) -> dict[str, Path]:
    outputs = protocol["outputs"]
    root = (
        _repo_path(outputs["root"])
        if output_root is None
        else Path(output_root)
    )
    return {
        key: root / value
        for key, value in outputs.items()
        if key != "root"
    }


def _test_gate(
    *,
    test_command: str,
    tests_run: int,
    tests_passed: int,
) -> dict[str, Any]:
    if tests_run <= 0 or tests_passed != tests_run:
        raise TUStage1SplitError(
            f"split test gate failed: {tests_passed}/{tests_run}"
        )
    return {
        "command": test_command,
        "tests_run": tests_run,
        "tests_passed": tests_passed,
        "tests_failed": tests_run - tests_passed,
        "status": "passed",
    }


def build_completion_receipt(
    *,
    protocol: Mapping[str, Any],
    artifact_path: Path,
    artifact: Mapping[str, Any],
    test_gate: Mapping[str, Any],
    stage0_before: Mapping[str, Any],
    stage0_after: Mapping[str, Any],
    tracked_before: Mapping[str, Any],
    tracked_after: Mapping[str, Any],
) -> dict[str, Any]:
    if tracked_before != tracked_after:
        raise TUStage1SplitError("unexpected tracked-worktree mutation")
    if not tracked_before["unstaged_diff_empty"]:
        raise TUStage1SplitError("tracked unstaged diff must be empty")
    if not tracked_before["staged_diff_empty"]:
        raise TUStage1SplitError("staged diff must be empty")
    if stage0_before["report_identity_sha256"] != stage0_after[
        "report_identity_sha256"
    ]:
        raise TUStage1SplitError("Stage 0 audit identity changed")
    payload: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_stage1_completion_receipt",
            "version": 1,
        },
        "stage": "deterministic_tud_split",
        "status": "complete",
        "return_code": 0,
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "protocol_file_sha256": sha256_file(DEFAULT_PROTOCOL_PATH),
        "source_hashes": source_hashes(),
        "prior_stage_audits": verify_prior_stage(protocol),
        "input_artifacts": [
            {
                "path": protocol["frozen_stage0"]["freeze_path"],
                "sha256": protocol["frozen_stage0"]["freeze_file_sha256"],
                "semantic_identity_sha256": protocol["frozen_stage0"][
                    "freeze_payload_sha256"
                ],
            }
        ],
        "output_manifest": [
            {
                "path": str(artifact_path.relative_to(REPO_ROOT)),
                "sha256": sha256_file(artifact_path),
                "semantic_identity_sha256": artifact[
                    "split_artifact_identity_sha256"
                ],
            }
        ],
        "test_gate": dict(test_gate),
        "mutation_audit": {
            "tracked_state_before": dict(tracked_before),
            "tracked_state_after": dict(tracked_after),
            "frozen_stage0_report_identity_before": stage0_before[
                "report_identity_sha256"
            ],
            "frozen_stage0_report_identity_after": stage0_after[
                "report_identity_sha256"
            ],
            "frozen_stage0_mutated": False,
        },
        "semantic_contract": {
            "split_shared_across_variants": True,
            "split_shared_across_initialization_seeds": True,
            "test_metric_used_for_selection": False,
            "dataset_downloaded": False,
            "exact_all_preprocessing_resumed": False,
            "training_executed": False,
            "cuda_invoked": False,
            "automatic_retry": False,
            "automatic_resume": False,
            "seed_replacement": False,
        },
        "automatic_continuation_allowed": True,
    }
    payload["receipt_identity_sha256"] = payload_identity(
        payload,
        identity_key="receipt_identity_sha256",
    )
    return payload


def build_self_audit(
    *,
    protocol: Mapping[str, Any],
    paths: Mapping[str, Path],
    artifact: Mapping[str, Any],
    receipt: Mapping[str, Any],
    stage0_after: Mapping[str, Any],
) -> dict[str, Any]:
    failures: list[str] = []
    recomputed = build_split_artifact(protocol)
    if artifact != recomputed:
        failures.append("split_artifact_recomputed_mismatch")
    failures.extend(
        validate_split_artifact(
            artifact,
            protocol=protocol,
            recomputed=recomputed,
        )
    )
    artifact_bytes = _json_bytes(recomputed)
    if not paths["split_artifact"].is_file():
        failures.append("split_artifact_missing")
    elif paths["split_artifact"].read_bytes() != artifact_bytes:
        failures.append("split_artifact_bytes")
    if receipt.get("receipt_identity_sha256") != payload_identity(
        receipt,
        identity_key="receipt_identity_sha256",
    ):
        failures.append("receipt_identity")
    expected_sources = {
        row["path"]: row["sha256"] for row in source_hashes()
    }
    receipt_sources = {
        row["path"]: row["sha256"]
        for row in receipt.get("source_hashes", ())
    }
    if expected_sources != receipt_sources:
        failures.append("source_hashes")
    if receipt.get("return_code") != 0:
        failures.append("return_code")
    if stage0_after.get("status") != "valid":
        failures.append("stage0_status")
    semantic = receipt.get("semantic_contract", {})
    false_keys = (
        "test_metric_used_for_selection",
        "dataset_downloaded",
        "exact_all_preprocessing_resumed",
        "training_executed",
        "cuda_invoked",
        "automatic_retry",
        "automatic_resume",
        "seed_replacement",
    )
    for key in false_keys:
        if semantic.get(key) is not False:
            failures.append(f"semantic_contract.{key}")
    payload: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_stage1_split_self_audit",
            "version": 1,
        },
        "status": "valid" if not failures else "invalid",
        "failures": failures,
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "recomputed_split_identity_sha256": recomputed[
            "split_artifact_identity_sha256"
        ],
        "split_artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "completion_receipt_sha256": hashlib.sha256(
            _json_bytes(receipt)
        ).hexdigest(),
        "completion_receipt_identity_sha256": receipt.get(
            "receipt_identity_sha256"
        ),
        "frozen_stage0_report_identity_sha256": stage0_after.get(
            "report_identity_sha256"
        ),
        "frozen_stage0_mutated": False,
        "tracked_worktree_mutated": False,
        "test_metric_used_for_selection": False,
        "training_executed": False,
        "cuda_invoked": False,
        "automatic_continuation_allowed": not failures,
    }
    payload["audit_identity_sha256"] = payload_identity(
        payload,
        identity_key="audit_identity_sha256",
    )
    return payload


def build_formal_split(
    *,
    protocol_path: str | Path = DEFAULT_PROTOCOL_PATH,
    output_root: str | Path | None = None,
    test_command: str,
    tests_run: int,
    tests_passed: int,
) -> dict[str, Any]:
    protocol_path = Path(protocol_path)
    protocol = load_protocol(protocol_path)
    if protocol_path.resolve() != DEFAULT_PROTOCOL_PATH.resolve():
        raise TUStage1SplitError(
            "formal split requires the frozen default protocol path"
        )
    test_gate = _test_gate(
        test_command=test_command,
        tests_run=tests_run,
        tests_passed=tests_passed,
    )
    verify_prior_stage(protocol)
    tracked_before = tracked_state()
    if not tracked_before["unstaged_diff_empty"]:
        raise TUStage1SplitError(
            "tracked worktree must be clean before split generation"
        )
    if not tracked_before["staged_diff_empty"]:
        raise TUStage1SplitError(
            "index must be clean before split generation"
        )
    stage0_before = assert_frozen_stage0(
        protocol,
        deep_artifacts=True,
    )
    artifact = build_split_artifact(protocol)
    paths = _output_paths(protocol, output_root)
    _write_once_or_identical(
        paths["split_artifact"],
        _json_bytes(artifact),
    )
    stage0_after = assert_frozen_stage0(
        protocol,
        deep_artifacts=True,
    )
    tracked_after = tracked_state()
    receipt = build_completion_receipt(
        protocol=protocol,
        artifact_path=paths["split_artifact"],
        artifact=artifact,
        test_gate=test_gate,
        stage0_before=stage0_before,
        stage0_after=stage0_after,
        tracked_before=tracked_before,
        tracked_after=tracked_after,
    )
    _write_once_or_identical(
        paths["completion_receipt"],
        _json_bytes(receipt),
    )
    audit = build_self_audit(
        protocol=protocol,
        paths=paths,
        artifact=artifact,
        receipt=receipt,
        stage0_after=stage0_after,
    )
    _write_once_or_identical(paths["self_audit"], _json_bytes(audit))
    if audit["status"] != "valid":
        raise TUStage1SplitError("split self-audit failed")
    return {
        "status": "complete",
        "split_artifact_identity_sha256": artifact[
            "split_artifact_identity_sha256"
        ],
        "completion_receipt_identity_sha256": receipt[
            "receipt_identity_sha256"
        ],
        "self_audit_identity_sha256": audit["audit_identity_sha256"],
        "self_audit_status": audit["status"],
        "automatic_continuation_allowed": True,
        "exact_all_preprocessing_resumed": False,
        "training_executed": False,
        "cuda_invoked": False,
    }
