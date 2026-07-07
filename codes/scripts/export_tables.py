from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_tables import export_csv_table, export_latex_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Export paper table CSV/LaTeX from an aggregate CSV.")
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--out_csv", default=None)
    parser.add_argument("--out_tex", default=None)
    parser.add_argument("--table", choices=["synthetic", "zinc", "tu", "molhiv", "sr_efficiency", "memory", "ablation", "k_sensitivity", "moleculenet", "molpcba", "preprocess_cost", "significance"], required=True)
    args = parser.parse_args()
    if args.out_csv:
        export_csv_table(args.input_csv, args.out_csv)
        print(f"Wrote CSV table: {args.out_csv}")
    if args.out_tex:
        export_latex_table(args.input_csv, args.out_tex)
        print(f"Wrote LaTeX table: {args.out_tex}")
    if not args.out_csv and not args.out_tex:
        raise SystemExit("Provide --out_csv and/or --out_tex")


if __name__ == "__main__":
    main()
