from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch

from .zinc_neural_adapter_v2 import (
    DATASET_ID,
    DATASET_SOURCE_DIGEST,
    SPLIT_COUNTS,
    SPLIT_OFFSETS,
    ZINCFeatureGraphRecordV2,
    _canonical_split,
    load_zinc_dataset_v2,
    load_zinc_feature_graph_v2,
    validate_zinc_feature_graph_v2,
)


@dataclass(frozen=True)
class ZINCTaskTargetV1:
    dataset_id: str
    dataset_source_digest: str
    split: str
    split_local_index: int
    global_graph_index: int
    target: torch.Tensor

    def __post_init__(self) -> None:
        validate_zinc_task_target_v1(self)

    def scalar_float(self) -> float:
        return float(self.target.detach().cpu().item())


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _coerce_scalar_float32(value: object) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32).detach().cpu().clone()
    if tensor.numel() != 1:
        raise ValueError("ZINC target must contain exactly one scalar value")
    tensor = tensor.reshape(())
    scalar = float(tensor.item())
    if not math.isfinite(scalar):
        raise ValueError("ZINC target must be finite")
    return tensor


def load_zinc_task_target_v1(
    *,
    root: str | Path | None = None,
    split: str,
    split_local_index: int,
    dataset_id: str = DATASET_ID,
    dataset_source_digest: str = DATASET_SOURCE_DIGEST,
) -> ZINCTaskTargetV1:
    split = _canonical_split(split)
    dataset_root = _repo_root() / "datasets/ZINC" if root is None else Path(root)
    dataset = load_zinc_dataset_v2(dataset_root, split)
    if len(dataset) != SPLIT_COUNTS[split]:
        raise ValueError(f"{split} count mismatch: expected {SPLIT_COUNTS[split]}, got {len(dataset)}")
    idx = int(split_local_index)
    if idx < 0 or idx >= len(dataset):
        raise IndexError(f"{split} local index out of range: {idx}")
    data = dataset[idx]
    if not hasattr(data, "y"):
        raise ValueError("missing ZINC target y")
    target = _coerce_scalar_float32(data.y)
    return ZINCTaskTargetV1(
        dataset_id=dataset_id,
        dataset_source_digest=dataset_source_digest,
        split=split,
        split_local_index=idx,
        global_graph_index=SPLIT_OFFSETS[split] + idx,
        target=target,
    )


def iter_zinc_task_targets_v1(
    *,
    root: str | Path | None = None,
    splits: Sequence[str] = ("train", "validation", "test"),
    limit_per_split: int | None = None,
) -> Iterable[ZINCTaskTargetV1]:
    for split in splits:
        canonical = _canonical_split(split)
        count = SPLIT_COUNTS[canonical] if limit_per_split is None else min(int(limit_per_split), SPLIT_COUNTS[canonical])
        for idx in range(count):
            yield load_zinc_task_target_v1(root=root, split=canonical, split_local_index=idx)


def validate_zinc_task_target_v1(target: ZINCTaskTargetV1) -> ZINCTaskTargetV1:
    if target.dataset_id != DATASET_ID:
        raise ValueError("dataset_id mismatch")
    if target.dataset_source_digest != DATASET_SOURCE_DIGEST:
        raise ValueError("dataset_source_digest mismatch")
    if target.split not in SPLIT_COUNTS:
        raise ValueError("split mismatch")
    if target.global_graph_index != SPLIT_OFFSETS[target.split] + int(target.split_local_index):
        raise ValueError("global graph index mismatch")
    if not isinstance(target.target, torch.Tensor):
        raise TypeError("target must be a torch.Tensor")
    if target.target.dtype != torch.float32:
        raise TypeError("target must be float32")
    if target.target.numel() != 1:
        raise ValueError("target must be scalar")
    if not math.isfinite(float(target.target.detach().cpu().item())):
        raise ValueError("target must be finite")
    return target


def join_zinc_features_structure_and_target_v1(
    feature_record: ZINCFeatureGraphRecordV2,
    structural_artifact: dict,
    task_target: ZINCTaskTargetV1,
) -> dict:
    feature_record = validate_zinc_feature_graph_v2(feature_record)
    task_target = validate_zinc_task_target_v1(task_target)
    source = structural_artifact.get("source_graph", {})
    expected = {
        "dataset_id": feature_record.dataset_id,
        "dataset_source_digest": feature_record.dataset_source_digest,
        "split": feature_record.split,
        "split_local_index": feature_record.split_local_index,
        "global_graph_index": feature_record.global_graph_index,
        "source_graph_digest": feature_record.source_graph_digest,
    }
    for key, value in expected.items():
        if source.get(key) != value:
            raise ValueError(f"structural graph identity mismatch: {key}")
    for key in ("dataset_id", "dataset_source_digest", "split", "split_local_index", "global_graph_index"):
        if getattr(task_target, key) != getattr(feature_record, key):
            raise ValueError(f"task target identity mismatch: {key}")
    return {"features": feature_record, "structure": structural_artifact, "target": task_target}
