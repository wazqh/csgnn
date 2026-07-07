from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_args import add_chordless_flags, apply_ablation

DATASETS = ["ogbg-molhiv", "ogbg-molpcba"]
MODELS = ["GCN", "GAT", "GIN", "GatedGCN", "GPS", "CSGNN"]
BACKBONES = ["GCN", "GAT", "GIN", "GatedGCN", "GPS"]
RESULT_FIELDS = [
    "dataset",
    "model",
    "backbone",
    "seed",
    "split",
    "metric",
    "value",
    "best_epoch",
    "num_params",
    "preprocess_time_sec",
    "train_time_sec",
    "peak_gpu_mem_mb",
]
PREPROCESS_FIELDS = [
    "dataset",
    "encoding",
    "preprocess_time_min",
    "train_time_hour",
    "total_time_hour",
    "peak_mem_mb",
]


def _require_runtime():
    try:
        from ogb.graphproppred import Evaluator, PygGraphPropPredDataset  # noqa: F401
        import torch_geometric  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "run_ogb_graph.py requires ogb and torch_geometric so it can use the official split and evaluator."
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, default="GIN")
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--save_dir", default="results/ogb")
    add_chordless_flags(parser)
    args = parser.parse_args()
    apply_ablation(args)

    _require_runtime()
    raise SystemExit(
        "The OGB runner interface is installed, but this checkout does not yet include the full training backend. "
        f"It must write per-seed results with {RESULT_FIELDS} and preprocessing comparisons with {PREPROCESS_FIELDS} "
        f"under {Path(args.save_dir)}."
    )


if __name__ == "__main__":
    main()
