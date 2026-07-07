from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import ensure_dirs, not_implemented


DATASETS = ["GRAPH8C", "ZINC", "DD", "PROTEINS", "IMDB-BINARY", "IMDB-MULTI", "ogbg-molhiv", "BACE", "BBBP", "TOX21", "ogbg-molpcba"]
VARIANTS = ["full", "cp_only", "cc_only", "no_cp", "no_cc", "all_paths", "all_cycles", "shortest_paths", "cycle_basis", "random_pruned_paths_same_count", "random_pruned_cycles_same_count", "non_chordless_cycles_same_count", "same_budget_non_chordless", "no_lstm", "residual_only"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chordless preprocessing cost runner.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--k_values", nargs="+", type=int, default=[9, 10, 11, 12, 13])
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--cache_dir", required=True)
    args = parser.parse_args()
    ensure_dirs(args)
    if args.variant != "full":
        raise NotImplementedError(f"Preprocessing-cost variant {args.variant} is not implemented yet.")
    not_implemented("Preprocessing cost backend")


if __name__ == "__main__":
    main()
