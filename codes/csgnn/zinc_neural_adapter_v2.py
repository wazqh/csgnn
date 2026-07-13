from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn

from .structural_compiler_v4 import parse_edge_index, sha256_payload
from .structure_dataset_adapter_v1 import LabelAccessForbidden


DATASET_ID = "ZINC-12K"
DATASET_SOURCE_DIGEST = "0e82a286a8b30212a8e6ae76c762e041cc17e7c5cc4132d9132793f8145a300f"
ADAPTER_IMPLEMENTATION_ID = "csgnn_zinc_feature_adapter_v2"
ADAPTER_IMPLEMENTATION_VERSION = "zinc_feature_adapter_v2_1"
SPLIT_ALIASES = {"train": "train", "validation": "val", "val": "val", "test": "test"}
SPLIT_CANONICAL = {"train": "train", "val": "validation", "test": "test"}
SPLIT_OFFSETS = {"train": 0, "validation": 10000, "test": 11000}
SPLIT_COUNTS = {"train": 10000, "validation": 1000, "test": 1000}
FORBIDDEN_FIELDS = {"y", "target", "label", "mae", "prediction", "task_metric"}


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _canonical_split(split: str) -> str:
    if split not in SPLIT_ALIASES:
        raise ValueError(f"unsupported ZINC split: {split}")
    return SPLIT_CANONICAL[SPLIT_ALIASES[split]]


def _pyg_split(split: str) -> str:
    return SPLIT_ALIASES[_canonical_split(split)]


def _tensor_to_int64(value: Any, *, name: str, allow_vector: bool = False) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if tensor.dtype != torch.long:
        raise TypeError(f"{name} must be int64")
    if tensor.numel() and int(tensor.min().item()) < 0:
        raise ValueError(f"{name} contains negative categorical values")
    if tensor.dim() == 1 and not allow_vector:
        tensor = tensor.view(-1, 1)
    if tensor.dim() not in {1, 2}:
        raise ValueError(f"{name} must be rank 1 or rank 2")
    return tensor.detach().cpu().clone()


def _edge_attr_sha256(edge_attr: torch.Tensor | None) -> str | None:
    if edge_attr is None:
        return None
    return sha256_payload(edge_attr.detach().cpu().tolist())


def make_zinc_source_graph_digest_v2(
    *,
    dataset_id: str,
    dataset_source_digest: str,
    split: str,
    split_local_index: int,
    global_graph_index: int,
    num_nodes: int,
    original_edge_index_sha256: str,
    original_edge_attr_sha256: str | None,
) -> str:
    return _sha256(
        {
            "dataset_id": dataset_id,
            "dataset_source_digest": dataset_source_digest,
            "split": split,
            "split_local_index": int(split_local_index),
            "global_graph_index": int(global_graph_index),
            "num_nodes": int(num_nodes),
            "original_edge_index_sha256": original_edge_index_sha256,
            "original_edge_attr_sha256": original_edge_attr_sha256,
        }
    )


@dataclass(frozen=True)
class ZINCFeatureGraphRecordV2:
    dataset_id: str
    dataset_source_digest: str
    split: str
    split_local_index: int
    global_graph_index: int
    num_nodes: int
    num_directed_edges: int
    node_categorical: torch.Tensor
    original_edge_index: torch.Tensor
    edge_categorical: torch.Tensor
    original_edge_index_sha256: str
    original_edge_attr_sha256: str | None
    source_graph_digest: str

    def __post_init__(self) -> None:
        validate_zinc_feature_graph_v2(self)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_source_digest": self.dataset_source_digest,
            "split": self.split,
            "split_local_index": self.split_local_index,
            "global_graph_index": self.global_graph_index,
            "num_nodes": self.num_nodes,
            "num_directed_edges": self.num_directed_edges,
            "original_edge_index_sha256": self.original_edge_index_sha256,
            "original_edge_attr_sha256": self.original_edge_attr_sha256,
            "source_graph_digest": self.source_graph_digest,
        }

    def to_audit_dict(self) -> dict[str, Any]:
        payload = self.to_metadata_dict()
        payload.update(
            {
                "node_feature_shape": list(self.node_categorical.shape),
                "edge_feature_shape": list(self.edge_categorical.shape),
                "label_fields_serialized": [],
            }
        )
        return payload


def load_zinc_dataset_v2(root: str | Path, split: str):
    try:
        from torch_geometric.datasets import ZINC
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("torch_geometric.datasets.ZINC is required for D.11F") from exc
    return ZINC(root=str(root), subset=True, split=_pyg_split(split))


def _block_forbidden_field(name: str) -> None:
    if name in FORBIDDEN_FIELDS or any(token in name.lower() for token in ("label", "target", "mae")):
        raise LabelAccessForbidden(f"ZINC label/target field is forbidden in D.11F: {name}")


def _require_allowed_data_fields(data: Any) -> None:
    keys = data.keys() if callable(getattr(data, "keys", None)) else []
    for key in keys:
        if key in FORBIDDEN_FIELDS:
            continue
        if key not in {"x", "edge_index", "edge_attr", "num_nodes"}:
            raise ValueError(f"unexpected ZINC data field: {key}")


def load_zinc_feature_graph_v2(
    *,
    root: str | Path | None = None,
    split: str,
    split_local_index: int,
    dataset_id: str = DATASET_ID,
    dataset_source_digest: str = DATASET_SOURCE_DIGEST,
) -> ZINCFeatureGraphRecordV2:
    split = _canonical_split(split)
    root = _repo_root() / "datasets/ZINC" if root is None else Path(root)
    dataset = load_zinc_dataset_v2(root, split)
    expected_count = SPLIT_COUNTS[split]
    if len(dataset) != expected_count:
        raise ValueError(f"{split} count mismatch: expected {expected_count}, got {len(dataset)}")
    idx = int(split_local_index)
    if idx < 0 or idx >= len(dataset):
        raise IndexError(f"{split} local index out of range: {idx}")
    data = dataset[idx]
    _require_allowed_data_fields(data)
    node = _tensor_to_int64(data.x, name="x")
    edge_index = torch.as_tensor(data.edge_index, dtype=torch.long).detach().cpu().clone()
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2,E]")
    edge_attr = _tensor_to_int64(data.edge_attr, name="edge_attr", allow_vector=True)
    num_nodes = int(data.num_nodes)
    original_edges = parse_edge_index(edge_index)
    original_edge_index_sha256 = sha256_payload({"num_nodes": num_nodes, "edge_index": original_edges})
    original_edge_attr_sha256 = _edge_attr_sha256(edge_attr)
    global_graph_index = SPLIT_OFFSETS[split] + idx
    source_digest = make_zinc_source_graph_digest_v2(
        dataset_id=dataset_id,
        dataset_source_digest=dataset_source_digest,
        split=split,
        split_local_index=idx,
        global_graph_index=global_graph_index,
        num_nodes=num_nodes,
        original_edge_index_sha256=original_edge_index_sha256,
        original_edge_attr_sha256=original_edge_attr_sha256,
    )
    return ZINCFeatureGraphRecordV2(
        dataset_id=dataset_id,
        dataset_source_digest=dataset_source_digest,
        split=split,
        split_local_index=idx,
        global_graph_index=global_graph_index,
        num_nodes=num_nodes,
        num_directed_edges=int(edge_index.size(1)),
        node_categorical=node,
        original_edge_index=edge_index,
        edge_categorical=edge_attr,
        original_edge_index_sha256=original_edge_index_sha256,
        original_edge_attr_sha256=original_edge_attr_sha256,
        source_graph_digest=source_digest,
    )


def iter_zinc_feature_graphs_v2(
    *,
    root: str | Path | None = None,
    splits: Sequence[str] = ("train", "validation", "test"),
    limit_per_split: int | None = None,
) -> Iterable[ZINCFeatureGraphRecordV2]:
    for split in splits:
        canonical = _canonical_split(split)
        count = SPLIT_COUNTS[canonical] if limit_per_split is None else min(int(limit_per_split), SPLIT_COUNTS[canonical])
        for idx in range(count):
            yield load_zinc_feature_graph_v2(root=root, split=canonical, split_local_index=idx)


def validate_zinc_feature_graph_v2(record: ZINCFeatureGraphRecordV2) -> ZINCFeatureGraphRecordV2:
    if record.dataset_id != DATASET_ID:
        raise ValueError("dataset_id mismatch")
    if record.dataset_source_digest != DATASET_SOURCE_DIGEST:
        raise ValueError("dataset_source_digest mismatch")
    if record.split not in SPLIT_COUNTS:
        raise ValueError("split mismatch")
    if record.global_graph_index != SPLIT_OFFSETS[record.split] + int(record.split_local_index):
        raise ValueError("global graph index mismatch")
    if record.node_categorical.dtype != torch.long or record.edge_categorical.dtype != torch.long:
        raise TypeError("categorical tensors must be int64")
    if record.node_categorical.numel() and int(record.node_categorical.min().item()) < 0:
        raise ValueError("node categories must be nonnegative")
    if record.edge_categorical.numel() and int(record.edge_categorical.min().item()) < 0:
        raise ValueError("edge categories must be nonnegative")
    if record.original_edge_index.dtype != torch.long:
        raise TypeError("original_edge_index must be int64")
    if record.original_edge_index.dim() != 2 or record.original_edge_index.size(0) != 2:
        raise ValueError("original_edge_index must have shape [2,E]")
    if int(record.node_categorical.size(0)) != int(record.num_nodes):
        raise ValueError("node feature count mismatch")
    if int(record.original_edge_index.size(1)) != int(record.num_directed_edges):
        raise ValueError("directed edge count mismatch")
    if int(record.edge_categorical.size(0)) != int(record.num_directed_edges):
        raise ValueError("edge feature count mismatch")
    expected_edge_digest = sha256_payload({"num_nodes": record.num_nodes, "edge_index": parse_edge_index(record.original_edge_index)})
    if record.original_edge_index_sha256 != expected_edge_digest:
        raise ValueError("original_edge_index_sha256 mismatch")
    if record.original_edge_attr_sha256 != _edge_attr_sha256(record.edge_categorical):
        raise ValueError("original_edge_attr_sha256 mismatch")
    expected_source_digest = make_zinc_source_graph_digest_v2(
        dataset_id=record.dataset_id,
        dataset_source_digest=record.dataset_source_digest,
        split=record.split,
        split_local_index=record.split_local_index,
        global_graph_index=record.global_graph_index,
        num_nodes=record.num_nodes,
        original_edge_index_sha256=record.original_edge_index_sha256,
        original_edge_attr_sha256=record.original_edge_attr_sha256,
    )
    if record.source_graph_digest != expected_source_digest:
        raise ValueError("source_graph_digest mismatch")
    return record


def _column_schema(train_values: Sequence[int], other_values: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    unique = sorted({int(v) for v in train_values})
    if any(v < 0 for v in unique):
        raise ValueError("negative train category")
    payload = {
        "train_min": min(unique) if unique else None,
        "train_max": max(unique) if unique else None,
        "train_unique_values": unique,
        "train_vocab_size": len(unique),
        "unknown_token_index": len(unique),
        "unknown_token_reserved": True,
    }
    for split, values in other_values.items():
        unknown = sorted(set(int(v) for v in values) - set(unique))
        payload[f"{split}_unknown_values"] = unknown
        payload[f"{split}_unknown_count"] = len(unknown)
    return payload


def scan_zinc_feature_schema_v2(
    *,
    root: str | Path | None = None,
    output_audit: str | Path | None = None,
) -> dict[str, Any]:
    values: dict[str, dict[str, list[list[int]]]] = {"node": {}, "edge": {}}
    for split in ("train", "validation", "test"):
        values["node"][split] = []
        values["edge"][split] = []
        dataset_root = _repo_root() / "datasets/ZINC" if root is None else Path(root)
        dataset = load_zinc_dataset_v2(dataset_root, split)
        if len(dataset) != SPLIT_COUNTS[split]:
            raise ValueError(f"{split} count mismatch")
        for data in dataset:
            _require_allowed_data_fields(data)
            x = _tensor_to_int64(data.x, name="x")
            edge = _tensor_to_int64(data.edge_attr, name="edge_attr", allow_vector=True)
            if edge.dim() == 1:
                edge = edge.view(-1, 1)
            while len(values["node"][split]) < int(x.size(1)):
                values["node"][split].append([])
            while len(values["edge"][split]) < int(edge.size(1)):
                values["edge"][split].append([])
            for col in range(int(x.size(1))):
                values["node"][split][col].extend(int(v) for v in x[:, col].tolist())
            for col in range(int(edge.size(1))):
                values["edge"][split][col].extend(int(v) for v in edge[:, col].tolist())
    node_columns = [
        _column_schema(values["node"]["train"][idx], {"validation": values["node"]["validation"][idx], "test": values["node"]["test"][idx]})
        for idx in range(len(values["node"]["train"]))
    ]
    edge_columns = [
        _column_schema(values["edge"]["train"][idx], {"validation": values["edge"]["validation"][idx], "test": values["edge"]["test"][idx]})
        for idx in range(len(values["edge"]["train"]))
    ]
    schema = {
        "schema_version": 2,
        "dataset_id": DATASET_ID,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": dict(SPLIT_COUNTS),
        "node_feature_columns": node_columns,
        "edge_feature_columns": edge_columns,
        "policy": {
            "dtype": "int64",
            "negative_values_rejected": True,
            "float_to_int_conversion": False,
            "clipping": False,
            "validation_test_expand_train_vocab": False,
            "unknown_token_reserved_per_column": True,
            "labels_used": False,
        },
    }
    schema["feature_schema_sha256"] = _sha256(schema)
    if output_audit is not None:
        path = Path(output_audit)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return schema


def zinc_feature_source_identity_v2(schema: Mapping[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "identity_schema_version": 2,
        "dataset_id": DATASET_ID,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": dict(SPLIT_COUNTS),
        "graph_ordering_policy": "train_0_9999__validation_10000_10999__test_11000_11999",
    }
    if schema is not None:
        payload["feature_schema_sha256"] = schema.get("feature_schema_sha256")
    payload["dataset_source_identity_sha256"] = _sha256(payload)
    return payload


def _column_values_from_schema(columns: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    return [list(map(int, col["train_unique_values"])) for col in columns]


class _CategoricalSumEncoder(nn.Module):
    def __init__(self, columns: Sequence[Mapping[str, Any]], *, hidden_dim: int, seed: int, kind: str):
        super().__init__()
        self.kind = kind
        self.hidden_dim = int(hidden_dim)
        self.train_values = _column_values_from_schema(columns)
        self.unknown_indices = [len(values) for values in self.train_values]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        self.embeddings = nn.ModuleList()
        for values in self.train_values:
            table = nn.Embedding(len(values) + 1, self.hidden_dim)
            with torch.no_grad():
                table.weight.copy_(torch.randn(table.weight.shape, generator=generator) * 0.02)
            self.embeddings.append(table)

    def _indices_for_column(self, values: torch.Tensor, column: int) -> torch.Tensor:
        mapping = {value: idx for idx, value in enumerate(self.train_values[column])}
        flat = values.detach().cpu().tolist()
        indices = [mapping.get(int(value), self.unknown_indices[column]) for value in flat]
        return torch.tensor(indices, dtype=torch.long, device=values.device)

    def forward(self, categorical: torch.Tensor) -> torch.Tensor:
        if categorical.dtype != torch.long:
            raise TypeError(f"{self.kind} categorical input must be int64")
        if categorical.numel() and int(categorical.min().item()) < 0:
            raise ValueError(f"{self.kind} categorical input contains negative values")
        if categorical.dim() == 1:
            categorical = categorical.view(-1, 1)
        if categorical.dim() != 2 or categorical.size(1) != len(self.embeddings):
            raise ValueError(f"{self.kind} categorical input has wrong column count")
        out = torch.zeros((int(categorical.size(0)), self.hidden_dim), dtype=self.embeddings[0].weight.dtype, device=categorical.device)
        for col, table in enumerate(self.embeddings):
            out = out + table(self._indices_for_column(categorical[:, col], col).to(categorical.device))
        return out

    def identity_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "feature_column_count": len(self.train_values),
            "train_vocabulary_sizes": [len(values) for values in self.train_values],
            "unknown_token_policy": "one_explicit_unknown_token_per_column_after_train_vocab",
            "embedding_aggregation": "sum_column_embeddings",
            "hidden_dimension": self.hidden_dim,
        }


class ZINCNodeCategoricalEncoderV2(_CategoricalSumEncoder):
    def __init__(self, schema: Mapping[str, Any], *, hidden_dim: int, seed: int = 0):
        super().__init__(schema["node_feature_columns"], hidden_dim=hidden_dim, seed=seed, kind="node")


class ZINCEdgeCategoricalEncoderV2(_CategoricalSumEncoder):
    def __init__(self, schema: Mapping[str, Any], *, hidden_dim: int, seed: int = 0):
        super().__init__(schema["edge_feature_columns"], hidden_dim=hidden_dim, seed=seed, kind="edge")


class ZINCFeatureAdapterV2(nn.Module):
    def __init__(self, schema: Mapping[str, Any], *, hidden_dim: int, seed: int = 0):
        super().__init__()
        self.schema = dict(schema)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.node_encoder = ZINCNodeCategoricalEncoderV2(schema, hidden_dim=hidden_dim, seed=seed)
        self.edge_encoder = ZINCEdgeCategoricalEncoderV2(schema, hidden_dim=hidden_dim, seed=seed + 104729)

    def encode_node_categories(self, node_categorical: torch.Tensor) -> torch.Tensor:
        return self.node_encoder(node_categorical)

    def encode_edge_categories(self, edge_categorical: torch.Tensor) -> torch.Tensor:
        return self.edge_encoder(edge_categorical)

    def forward(self, *, node_categorical: torch.Tensor, edge_categorical: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        for key in kwargs:
            _block_forbidden_field(key)
        return self.encode_node_categories(node_categorical), self.encode_edge_categories(edge_categorical)

    def identity_payload(self) -> dict[str, Any]:
        payload = {
            "adapter_implementation_id": ADAPTER_IMPLEMENTATION_ID,
            "adapter_implementation_version": ADAPTER_IMPLEMENTATION_VERSION,
            "node_encoder": self.node_encoder.identity_payload(),
            "edge_encoder": self.edge_encoder.identity_payload(),
            "hidden_dimension": self.hidden_dim,
            "initialization_policy": f"torch_generator_cpu_normal_std_0.02_seed_{self.seed}",
            "labels_used": False,
            "structural_payload_used": False,
        }
        payload["adapter_identity_sha256"] = _sha256(payload)
        return payload

