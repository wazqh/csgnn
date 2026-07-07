from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import ensure_dirs, not_implemented


DATASETS = ["ZINC", "PROTEINS", "DD", "IMDB-BINARY", "IMDB-MULTI", "ogbg-molhiv"]
VARIANTS = ["simple_gnn", "no_chordless_structure", "csgnn_final", "no_lstm", "residual_only", "cp_only", "cc_only", "cpcc", "no_cp", "no_cc", "parameter_matched_base"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation aggregator/dispatcher.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--input_dir", default=None)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    ensure_dirs(args)
    not_implemented("Original/reviewer ablation dispatcher")


if __name__ == "__main__":
    main()
