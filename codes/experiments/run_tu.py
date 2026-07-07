from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_args import add_chordless_flags, apply_ablation

DATASETS = ["DD", "PROTEINS", "IMDB-BINARY", "IMDB-MULTI"]
MODELS = ["GIN", "GAT", "GraphSAGE", "PathNN", "CY2C-GCN", "GatedGCN", "CSGNN"]
FIELDS = [
    "dataset",
    "model",
    "seed",
    "fold",
    "metric",
    "value",
    "best_epoch",
    "num_params",
    "preprocess_time_sec",
    "train_time_sec",
    "peak_gpu_mem_mb",
]


def _require_runtime():
    try:
        import torch_geometric  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit("run_tu.py requires torch_geometric for TUDataset experiments.") from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--save_dir", default="results/tu")
    add_chordless_flags(parser)
    args = parser.parse_args()
    apply_ablation(args)

    _require_runtime()
    raise SystemExit(
        "The TU runner interface is installed, but this checkout does not yet include the full training backend. "
        f"It must write per-fold/per-seed rows to {Path(args.save_dir)} with fields {FIELDS}."
    )


if __name__ == "__main__":
    main()
