from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import add_chordless_args, add_common_train_args, ensure_dirs, not_implemented


DATASETS = ["DD", "PROTEINS", "IMDB-BINARY", "IMDB-MULTI"]
MODELS = ["GCN", "GAT", "GIN", "GraphSAGE", "CSGNN", "DGCNN", "DiffPool", "ECC", "PathNN", "CY2C-GCN", "KAGNN", "GatedGCN", "GPS", "CIN", "GSN", "CWN"]
VARIANTS = ["base", "simple_gnn", "no_chordless_structure", "csgnn_final", "cp_only", "cc_only", "cpcc", "no_cp", "no_cc", "no_lstm", "residual_only"]


def main() -> None:
    parser = argparse.ArgumentParser(description="TU graph classification runner.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="base")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--one_fold", action="store_true")
    add_chordless_args(parser)
    add_common_train_args(parser)
    args = parser.parse_args()
    ensure_dirs(args)
    not_implemented("TU 10-fold graph-classification backend")


if __name__ == "__main__":
    main()
