from __future__ import annotations

import csv
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

import torch

RUN_FIELDS = [
    "run_id",
    "dataset",
    "task_family",
    "protocol",
    "model",
    "backbone",
    "variant",
    "source",
    "seed",
    "split_seed",
    "fold",
    "split",
    "metric",
    "value",
    "best_epoch",
    "num_params",
    "epochs",
    "batch_size",
    "lr",
    "weight_decay",
    "hidden_dim",
    "num_layers",
    "dropout",
    "k",
    "radius",
    "path_radius_K",
    "cycle_radius_R",
    "use_chordless_encoding",
    "use_pathmask",
    "use_ccfeat",
    "use_cp",
    "use_cc",
    "use_lstm",
    "use_residual",
    "pathmask_backend",
    "path_enum_backend",
    "cycle_enum_backend",
    "cycle_length_bound",
    "path_length_bound",
    "num_chordless_cycles",
    "num_cycles_all",
    "num_cp_support_edges",
    "num_cc_support_edges",
    "num_retained_witnesses",
    "num_chordless_path_instances",
    "num_chordless_path_endpoint_hop_supports",
    "path_compile_time_sec",
    "cycle_enum_time_sec",
    "feature_build_time_sec",
    "preprocess_time_sec",
    "train_time_sec",
    "eval_time_sec",
    "inference_time_sec",
    "total_time_sec",
    "peak_gpu_mem_mb",
    "peak_cpu_mem_mb",
    "cache_hit",
    "cache_miss",
    "truncated",
    "cycle_budget",
    "run_status",
    "error",
]

SUMMARY_FIELDS = [
    "dataset",
    "task_family",
    "protocol",
    "model",
    "backbone",
    "variant",
    "split",
    "metric",
    "num_runs",
    "mean",
    "std",
    "stderr",
    "ci95_low",
    "ci95_high",
    "min",
    "max",
    "seeds",
    "folds",
    "mean_delta_vs_base",
    "delta_ci95_low",
    "delta_ci95_high",
    "paired_t_p",
    "wilcoxon_p",
    "holm_adjusted_p",
    "k",
    "radius",
    "path_radius_K",
    "cycle_radius_R",
    "use_pathmask",
    "use_ccfeat",
    "use_chordless_encoding",
    "use_cp",
    "use_cc",
    "use_lstm",
    "use_residual",
    "pathmask_backend",
    "path_enum_backend",
    "cycle_enum_backend",
    "source",
]


@contextmanager
def elapsed_timer():
    start = time.perf_counter()
    box = {"seconds": 0.0}
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - start


def peak_gpu_mem_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024 ** 2))


def write_csv(path: Path | str, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def append_csv(path: Path | str, fieldnames: list[str], row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def append_rows(path: Path | str, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_csv(path: Path | str) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path | str, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def bool_slug(value: bool) -> str:
    return "1" if bool(value) else "0"


def variant_slug(args) -> str:
    variant = getattr(args, "variant", None)
    if variant:
        return str(variant)
    if getattr(args, "use_chordless_encoding", False):
        return f"chordless_cp{bool_slug(getattr(args, 'use_cp', False))}_cc{bool_slug(getattr(args, 'use_cc', False))}"
    return "base"


def result_stem(
    dataset: str,
    model: str,
    split: str | None = None,
    variant: str | None = None,
    k: int | None = None,
    seed: int | None = None,
    fold: int | None = None,
) -> str:
    parts = [str(dataset), str(model)]
    if split:
        parts.append(str(split))
    if variant:
        parts.append(str(variant))
    if k is not None:
        parts.append(f"k{k}")
    if seed is not None:
        parts.append(f"seed{seed}")
    if fold is not None:
        parts.append(f"fold{fold}")
    return "_".join(parts)


def standard_run_row(**overrides) -> dict:
    row = {field: "" for field in RUN_FIELDS}
    row.update(overrides)
    return row
