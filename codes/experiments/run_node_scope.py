from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_io import write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Node-level scope report or minimal node runner.")
    parser.add_argument("--dataset", choices=["Cora", "Citeseer", "PubMed", "ogbn-arxiv"], required=True)
    parser.add_argument("--mode", choices=["unsupported_report", "baseline"], default="unsupported_report")
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.mode != "unsupported_report":
        raise NotImplementedError("Node-level training backend is not implemented yet.")
    out = Path(args.save_dir) / f"{args.dataset}_node_scope.csv"
    write_csv(out, ["dataset", "status", "message"], [{
        "dataset": args.dataset,
        "status": "unsupported",
        "message": "Current implementation is graph-level only; node-level applicability is treated as a scoped limitation.",
    }])
    print(f"Wrote node-level scope report: {out}")


if __name__ == "__main__":
    main()
