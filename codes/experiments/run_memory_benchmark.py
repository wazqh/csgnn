from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import add_chordless_args, add_common_train_args, ensure_dirs, not_implemented


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory benchmark runner.")
    parser.add_argument("--dataset", choices=["PROTEINS", "DD", "IMDB-BINARY", "IMDB-MULTI"], required=True)
    parser.add_argument("--model", choices=["CSGNN", "PathNN"], default="CSGNN")
    parser.add_argument("--variant", default="csgnn_final")
    add_chordless_args(parser)
    add_common_train_args(parser)
    args = parser.parse_args()
    ensure_dirs(args)
    not_implemented("Memory benchmark backend")


if __name__ == "__main__":
    main()
