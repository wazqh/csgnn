from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_args import add_chordless_flags, apply_ablation

DATASETS = ["ZINC", "MolHIV", "BACE", "BBBP", "DD", "IMDB-B"]
FIELDS = [
    "dataset",
    "k",
    "seed",
    "performance",
    "num_cp",
    "num_cc",
    "preprocess_time_sec",
    "train_time_sec",
    "peak_gpu_mem_mb",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", default="CSGNN")
    parser.add_argument("--k_list", nargs="+", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--save_dir", default="results/k_sensitivity")
    add_chordless_flags(parser)
    args = parser.parse_args()
    apply_ablation(args)

    raise SystemExit(
        "The k-sensitivity runner interface is installed, but the full dataset-specific training backend is not "
        f"present in this lightweight checkout. Expected output: {Path(args.save_dir) / f'{args.dataset}_k_sensitivity.csv'} "
        f"with fields {FIELDS}."
    )


if __name__ == "__main__":
    main()
