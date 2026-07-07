from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import add_chordless_args, add_common_train_args, ensure_dirs, not_implemented


VARIANTS = [
    "simple_gnn",
    "csgnn_final",
    "no_chordless_structure",
    "no_lstm",
    "residual_only",
    "lstm_only",
    "cp_only",
    "cc_only",
    "cpcc",
    "no_cp",
    "no_cc",
    "parameter_matched_base",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="ZINC MAE runner.")
    parser.add_argument("--dataset", choices=["ZINC"], default="ZINC")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    add_chordless_args(parser)
    add_common_train_args(parser)
    args = parser.parse_args()
    ensure_dirs(args)
    not_implemented("ZINC training backend")


if __name__ == "__main__":
    main()
