from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def mean_std(values: Iterable[float]) -> dict:
    arr = np.asarray([float(v) for v in values if v != "" and not math.isnan(float(v))], dtype=float)
    if arr.size == 0:
        return {"num_runs": 0, "mean": "", "std": "", "min": "", "max": "", "stderr": ""}
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "num_runs": int(arr.size),
        "mean": float(arr.mean()),
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "stderr": float(std / math.sqrt(arr.size)) if arr.size else "",
    }


def masked_binary_counts(targets) -> tuple[int, int, int]:
    import torch
    y = targets.float()
    valid = ~torch.isnan(y)
    missing = int((~valid).sum().item())
    positive = int((y[valid] > 0.5).sum().item()) if bool(valid.any()) else 0
    negative = int((y[valid] <= 0.5).sum().item()) if bool(valid.any()) else 0
    return missing, positive, negative


def roc_auc_masked(logits, targets) -> float:
    from sklearn.metrics import roc_auc_score
    scores = logits.detach().cpu()
    labels = targets.detach().cpu()
    task_scores = []
    for task in range(labels.size(1)):
        mask = ~labels[:, task].isnan()
        if int(mask.sum()) == 0:
            continue
        y = labels[mask, task].numpy()
        if len(np.unique(y)) < 2:
            continue
        task_scores.append(float(roc_auc_score(y, scores[mask, task].numpy())))
    return float(np.mean(task_scores)) if task_scores else float("nan")
