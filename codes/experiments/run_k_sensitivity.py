from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import add_common_train_args, ensure_dirs, not_implemented


DATASETS = ["ZINC", "ogbg-molhiv"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Original k-sensitivity runner for ZINC and ogbg-molhiv.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", default="CSGNN")
    parser.add_argument("--variant", default="csgnn_final")
    parser.add_argument("--k_values", nargs="+", type=int, default=[9, 10, 11, 12, 13])
    parser.add_argument("--use_chordless_encoding", action="store_true", default=True)
    parser.add_argument("--use_cp", action="store_true", default=True)
    parser.add_argument("--use_cc", action="store_true", default=True)
    parser.add_argument("--use_lstm", action="store_true", default=True)
    parser.add_argument("--use_residual", action="store_true", default=True)
    add_common_train_args(parser)
    args = parser.parse_args()
    ensure_dirs(args)
    not_implemented("ZINC/MolHIV k-sensitivity training backend")


if __name__ == "__main__":
    main()
