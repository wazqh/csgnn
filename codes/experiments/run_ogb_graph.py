from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import add_chordless_args, add_common_train_args, ensure_dirs, not_implemented


DATASETS = ["ogbg-molpcba", "ogbg-ppa"]
MODELS = ["GCN", "GAT", "GIN", "CSGNN", "GatedGCN", "GPS"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Large-scale OGB graph runner.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--progress", action="store_true")
    add_chordless_args(parser)
    add_common_train_args(parser)
    args = parser.parse_args()
    ensure_dirs(args)
    if args.dataset == "ogbg-ppa":
        raise NotImplementedError("ogbg-ppa is optional and not implemented yet.")
    not_implemented("ogbg-molpcba AP backend with official OGB evaluator")


if __name__ == "__main__":
    main()
