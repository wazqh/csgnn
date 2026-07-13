from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .structure_dataset_adapter_v1 import (
    FORBIDDEN_LABEL_FIELDS,
    GraphStructureRecordV1,
    LabelAccessForbidden,
    LabelFirewallGraph,
    dataset_source_digest_from_records,
    digest_edge_attr_or_null,
    file_inventory,
    make_source_graph_digest,
    normalize_edge_index,
    validate_structure_record,
)


SPLIT_TO_PYG = {"train": "train", "validation": "val", "test": "test"}


class ZincSourceMissing(FileNotFoundError):
    pass


def _has_local_zinc_files(root: Path) -> bool:
    return (root / "raw").exists() or (root / "processed").exists()


def find_local_zinc_root(candidates: Iterable[str | Path], repo_root: Path | None = None) -> Path | None:
    repo_root = repo_root or Path.cwd()
    for candidate in candidates:
        path = Path(candidate)
        if not path.is_absolute():
            path = repo_root / path
        if _has_local_zinc_files(path):
            return path
    return None


@dataclass
class ZINCStructureSourceV1:
    dataset_root: Path
    dataset_id: str = "ZINC-12K"
    subset: bool = True
    labels_accessed: bool = False
    node_features_used_for_extraction: bool = False
    edge_features_used_for_extraction: bool = False

    @classmethod
    def from_config(cls, config: Mapping[str, Any], repo_root: Path | None = None) -> "ZINCStructureSourceV1":
        lineage = config.get("source_lineage", {})
        root = find_local_zinc_root(lineage.get("dataset_root_candidates", []), repo_root=repo_root)
        if root is None:
            raise ZincSourceMissing("local ZINC source is absent; automatic download is prohibited")
        return cls(dataset_root=root, dataset_id=str(lineage.get("dataset_id", "ZINC-12K")), subset=bool(lineage.get("subset_flag", True)))

    def _load_split(self, split: str):
        if split not in SPLIT_TO_PYG:
            raise ValueError(f"unknown ZINC split: {split}")
        try:
            from torch_geometric.datasets import ZINC
        except Exception as exc:  # pragma: no cover - depends on environment
            raise ZincSourceMissing(f"torch_geometric ZINC API unavailable: {exc}") from exc
        if not _has_local_zinc_files(self.dataset_root):
            raise ZincSourceMissing("local ZINC source is absent; automatic download is prohibited")
        return ZINC(root=str(self.dataset_root), subset=self.subset, split=SPLIT_TO_PYG[split])

    def _record_from_data(self, split: str, graph_index: int, data: Any) -> GraphStructureRecordV1:
        guarded = LabelFirewallGraph(data)
        for key in guarded.keys():
            if key in FORBIDDEN_LABEL_FIELDS or "metric" in key:
                continue
        edge_index = normalize_edge_index(guarded.edge_index)
        num_nodes = int(guarded.num_nodes)
        edge_attr_digest = digest_edge_attr_or_null(getattr(data, "edge_attr", None))
        digest = make_source_graph_digest(self.dataset_id, split, graph_index, num_nodes, edge_index)
        return GraphStructureRecordV1(
            dataset_id=self.dataset_id,
            split=split,
            graph_index=int(graph_index),
            num_nodes=num_nodes,
            original_edge_index=edge_index,
            original_edge_attr_digest_or_null=edge_attr_digest,
            source_graph_digest=digest,
        )

    def iter_graph_structures(self, split: str | None = None) -> Iterable[GraphStructureRecordV1]:
        splits = [split] if split else ["train", "validation", "test"]
        for split_name in splits:
            dataset = self._load_split(str(split_name))
            for graph_index in range(len(dataset)):
                yield self._record_from_data(str(split_name), graph_index, dataset[graph_index])

    def get_graph_structure(self, split: str, graph_index: int) -> GraphStructureRecordV1:
        dataset = self._load_split(split)
        return self._record_from_data(split, int(graph_index), dataset[int(graph_index)])

    def validate_structure_record(self, record: GraphStructureRecordV1) -> bool:
        return validate_structure_record(record)

    def dataset_source_digest(self) -> str:
        return dataset_source_digest_from_records(self.iter_graph_structures())

    def graph_count_by_split(self) -> dict[str, int]:
        return {split: len(self._load_split(split)) for split in ("train", "validation", "test")}

    def audit_inventory(self) -> dict[str, Any]:
        raw = self.dataset_root / "raw"
        processed = self.dataset_root / "processed"
        return {
            "raw_file_inventory": file_inventory(raw),
            "processed_file_inventory": file_inventory(processed),
            "source_file_sha256": file_inventory(self.dataset_root),
        }


def source_missing_audit(config: Mapping[str, Any], repo_root: Path | None = None) -> dict[str, Any]:
    lineage = config.get("source_lineage", {})
    candidates = lineage.get("dataset_root_candidates", [])
    return {
        "dataset_id": lineage.get("dataset_id", "ZINC-12K"),
        "dataset_implementation": lineage.get("dataset_implementation", "torch_geometric.datasets.ZINC"),
        "dataset_root": None,
        "source_missing": True,
        "subset_flag": bool(lineage.get("subset_flag", True)),
        "split_names": ["train", "validation", "test"],
        "graph_count_by_split": {},
        "raw_file_inventory": [],
        "processed_file_inventory": [],
        "source_file_sha256": [],
        "node_count_distribution": {},
        "directed_edge_count_distribution": {},
        "contains_label_field": None,
        "contains_node_features": None,
        "contains_edge_features": None,
        "labels_accessed": False,
        "node_features_used_for_extraction": False,
        "edge_features_used_for_extraction": False,
        "candidate_roots_checked": [str((repo_root or Path.cwd()) / path) if not Path(path).is_absolute() else str(path) for path in candidates],
        "error": "local ZINC source is absent; automatic download is prohibited",
    }
