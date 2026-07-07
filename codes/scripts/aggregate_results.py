from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_summary import aggregate_run_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate per-seed/per-fold run CSVs to summary CSV.")
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = aggregate_run_csv(args.input_csv, args.out)
    print(f"Wrote {len(rows)} summary rows to {args.out}")


if __name__ == "__main__":
    main()
