from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import add_chordless_args, add_common_train_args, ensure_dirs, not_implemented


def main() -> None:
    parser = argparse.ArgumentParser(description="ogbg-molhiv ROC-AUC runner with official OGB split.")
    parser.add_argument("--dataset", choices=["ogbg-molhiv"], default="ogbg-molhiv")
    parser.add_argument("--model", choices=["GCN", "GIN", "CSGNN", "GPS", "Graphormer", "PathNN", "PAIN"], required=True)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--reference_rows", default=None)
    add_chordless_args(parser)
    add_common_train_args(parser)
    args = parser.parse_args()
    ensure_dirs(args)
    not_implemented("ogbg-molhiv official-split training backend")


if __name__ == "__main__":
    main()
