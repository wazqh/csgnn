from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_args import add_chordless_flags, apply_ablation

DATASETS = ["BACE", "BBBP", "TOX21"]
MODELS = ["GCN", "GAT", "GIN", "GatedGCN", "GPS", "CSGNN"]
BACKBONES = ["GCN", "GAT", "GIN", "GatedGCN", "GPS"]
FIELDS = [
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


def _require_runtime():
    try:
        import torch_geometric  # noqa: F401
        import sklearn  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "run_moleculenet.py requires torch_geometric and scikit-learn. "
            "No metrics were written because this environment is missing a required runtime dependency."
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, default="GIN")
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--split", choices=["scaffold", "random"], default="scaffold")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--save_dir", default="results/moleculenet")
    add_chordless_flags(parser)
    args = parser.parse_args()
    apply_ablation(args)

    _require_runtime()
    raise SystemExit(
        "The MoleculeNet runner interface is installed, but this lightweight checkout does not yet include "
        "the full PyG training backend. The output contract is "
        f"{Path(args.save_dir) / f'{args.dataset}_{args.model}_{args.backbone}_k{args.k}.csv'} with fields {FIELDS}."
    )


if __name__ == "__main__":
    main()
