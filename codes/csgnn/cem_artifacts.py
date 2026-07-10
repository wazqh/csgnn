from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


PREPROCESSING_VERSION = "cem_v2_2026_07_10"


@dataclass
class CEMArtifacts:
    x_original: torch.Tensor | None
    edge_index_original: torch.Tensor
    edge_attr_original: torch.Tensor | None = None

    hop_edge_index: dict[int, torch.Tensor] = field(default_factory=dict)
    cp_min_edge_index: dict[int, torch.Tensor] = field(default_factory=dict)
    cp_all_witness_edge_index: dict[int, torch.Tensor] | None = None

    ccfeat_binary: torch.Tensor | None = None
    ccfeat_count: torch.Tensor | None = None
    cc_membership: torch.Tensor | None = None
    chordless_cycles: list[list[int]] | None = None

    graph_id: str = ""
    graph_hash: str = ""
    dataset: str = ""
    split: str = ""
    path_radius_K: int = 0
    cycle_radius_R: int = 0

    pathmask_backend: str = "bfs_hop_strata"
    path_enum_backend: str = "chordless_dfs_pruned"
    cycle_enum_backend: str = "networkx_chordless_cycles"
    path_length_bound: int = 0
    cycle_length_bound: int = 0

    num_chordless_cycles: int = 0
    num_cycles_all: int = 0
    num_cp_support_edges: int = 0
    num_cc_support_edges: int = 0
    num_chordless_path_instances: int = 0
    num_chordless_path_endpoint_hop_supports: int = 0

    path_compile_time_sec: float = 0.0
    cycle_enum_time_sec: float = 0.0
    feature_build_time_sec: float = 0.0
    preprocess_time_sec: float = 0.0

    cache_hit: int = 0
    cache_miss: int = 1
    preprocessing_version: str = PREPROCESSING_VERSION
    cache_path: str = ""
    cache_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CEMArtifacts":
        return cls(**payload)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_dict(), path)

    @classmethod
    def load(cls, path: str | Path) -> "CEMArtifacts":
        payload = torch.load(Path(path), map_location="cpu")
        return cls.from_dict(payload)

    def mark_cache_hit(self, path: str | Path) -> "CEMArtifacts":
        self.cache_hit = 1
        self.cache_miss = 0
        self.cache_path = str(path)
        return self

    def metadata(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "graph_hash": self.graph_hash,
            "dataset": self.dataset,
            "split": self.split,
            "path_radius_K": self.path_radius_K,
            "cycle_radius_R": self.cycle_radius_R,
            "pathmask_backend": self.pathmask_backend,
            "path_enum_backend": self.path_enum_backend,
            "cycle_enum_backend": self.cycle_enum_backend,
            "path_length_bound": self.path_length_bound,
            "cycle_length_bound": self.cycle_length_bound,
            "num_chordless_cycles": self.num_chordless_cycles,
            "num_cycles_all": self.num_cycles_all,
            "num_cp_support_edges": self.num_cp_support_edges,
            "num_cc_support_edges": self.num_cc_support_edges,
            "num_chordless_path_instances": self.num_chordless_path_instances,
            "num_chordless_path_endpoint_hop_supports": self.num_chordless_path_endpoint_hop_supports,
            "path_compile_time_sec": self.path_compile_time_sec,
            "cycle_enum_time_sec": self.cycle_enum_time_sec,
            "feature_build_time_sec": self.feature_build_time_sec,
            "preprocess_time_sec": self.preprocess_time_sec,
            "cache_hit": self.cache_hit,
            "cache_miss": self.cache_miss,
            "preprocessing_version": self.preprocessing_version,
            "cache_path": self.cache_path,
            "cache_key": self.cache_key,
        }
