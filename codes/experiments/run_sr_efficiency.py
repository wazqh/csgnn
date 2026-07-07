from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_harness import add_chordless_args, ensure_dirs, not_implemented


SR_NAMES = ["sr16622", "sr251256", "sr261034", "sr281264", "sr291467", "sr361446", "sr401224", "graph8c"]


def main() -> None:
    parser = argparse.ArgumentParser(description="SR efficiency/failure-rate runner.")
    parser.add_argument("--sr_name", choices=SR_NAMES, default="sr16622")
    parser.add_argument("--model", choices=["CSGNN", "PathNN", "PAIN", "3-WL"], default="CSGNN")
    parser.add_argument("--threshold", type=float, default=1e-5)
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--limit_pairs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--cache_dir", required=True)
    add_chordless_args(parser)
    args = parser.parse_args()
    ensure_dirs(args)
    not_implemented("SR efficiency backend")


if __name__ == "__main__":
    main()
