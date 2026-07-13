from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol


FORBIDDEN_LABEL_FIELDS = frozenset({"y", "label", "target", "mae", "validation_metric", "test_metric"})


class LabelAccessForbidden(RuntimeError):
    pass


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def block_label_field(name: str) -> None:
    if name in FORBIDDEN_LABEL_FIELDS or "metric" in name:
        raise LabelAccessForbidden(f"label/metric field access is forbidden: {name}")


@dataclass(frozen=True)
class GraphStructureRecordV1:
    dataset_id: str
    split: str
    graph_index: int
    num_nodes: int
    original_edge_index: tuple[tuple[int, int], ...]
    original_edge_attr_digest_or_null: str | None
    source_graph_digest: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["original_edge_index"] = [list(edge) for edge in self.original_edge_index]
        return payload


class StructureDatasetSourceV1(Protocol):
    def iter_graph_structures(self, split: str | None = None) -> Iterable[GraphStructureRecordV1]:
        ...

    def get_graph_structure(self, split: str, graph_index: int) -> GraphStructureRecordV1:
        ...

    def validate_structure_record(self, record: GraphStructureRecordV1) -> bool:
        ...

    def dataset_source_digest(self) -> str:
        ...


class LabelFirewallGraph:
    def __init__(self, graph: Any):
        object.__setattr__(self, "_graph", graph)

    def __getattr__(self, name: str) -> Any:
        block_label_field(name)
        return getattr(object.__getattribute__(self, "_graph"), name)

    def __getitem__(self, key: str) -> Any:
        block_label_field(str(key))
        return object.__getattribute__(self, "_graph")[key]

    def keys(self) -> list[str]:
        graph = object.__getattribute__(self, "_graph")
        keys = graph.keys() if callable(getattr(graph, "keys", None)) else []
        return [str(key) for key in keys]


def normalize_edge_index(edge_index: Any) -> tuple[tuple[int, int], ...]:
    if hasattr(edge_index, "detach") and hasattr(edge_index, "cpu"):
        edge_index = edge_index.detach().cpu().tolist()
    if isinstance(edge_index, tuple):
        edge_index = list(edge_index)
    if isinstance(edge_index, list) and len(edge_index) == 2 and all(isinstance(row, (list, tuple)) for row in edge_index):
        if len(edge_index[0]) != len(edge_index[1]):
            raise ValueError("edge_index rows must have equal length")
        return tuple((int(u), int(v)) for u, v in zip(edge_index[0], edge_index[1]))
    if isinstance(edge_index, list) and all(isinstance(edge, (list, tuple)) and len(edge) == 2 for edge in edge_index):
        return tuple((int(u), int(v)) for u, v in edge_index)
    raise ValueError("edge_index must be a [2, E] array or list of pairs")


def digest_edge_attr_or_null(edge_attr: Any) -> str | None:
    if edge_attr is None:
        return None
    if hasattr(edge_attr, "detach") and hasattr(edge_attr, "cpu"):
        edge_attr = edge_attr.detach().cpu().tolist()
    return sha256_payload(edge_attr)


def make_source_graph_digest(dataset_id: str, split: str, graph_index: int, num_nodes: int, edge_index: Any) -> str:
    return sha256_payload(
        {
            "dataset_id": dataset_id,
            "split": split,
            "graph_index": int(graph_index),
            "num_nodes": int(num_nodes),
            "original_edge_index": [list(edge) for edge in normalize_edge_index(edge_index)],
        }
    )


def validate_structure_record(record: GraphStructureRecordV1) -> bool:
    if not isinstance(record.dataset_id, str) or not record.dataset_id:
        raise ValueError("dataset_id is required")
    if record.split not in {"train", "validation", "test"}:
        raise ValueError(f"unknown split: {record.split}")
    if int(record.num_nodes) < 0:
        raise ValueError("num_nodes must be nonnegative")
    for u, v in record.original_edge_index:
        if u < 0 or v < 0 or u >= record.num_nodes or v >= record.num_nodes:
            raise ValueError("edge endpoint outside num_nodes")
    expected = make_source_graph_digest(record.dataset_id, record.split, record.graph_index, record.num_nodes, record.original_edge_index)
    if expected != record.source_graph_digest:
        raise ValueError("source_graph_digest mismatch")
    return True


def dataset_source_digest_from_records(records: Iterable[GraphStructureRecordV1]) -> str:
    payload = [
        {
            "dataset_id": record.dataset_id,
            "split": record.split,
            "graph_index": int(record.graph_index),
            "source_graph_digest": record.source_graph_digest,
        }
        for record in records
    ]
    return sha256_payload(payload)


def file_inventory(root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    inventory = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        inventory.append({"path": str(path.relative_to(root)), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return inventory
