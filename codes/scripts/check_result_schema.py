from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_io import RUN_FIELDS, SUMMARY_FIELDS


def main() -> None:
    parser = argparse.ArgumentParser(description="Check result CSV schema.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--schema", choices=["run", "summary"], default="run")
    args = parser.parse_args()
    expected = RUN_FIELDS if args.schema == "run" else SUMMARY_FIELDS
    with Path(args.csv).open("r", newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle), [])
    missing = [field for field in expected if field not in header]
    extra = [field for field in header if field not in expected]
    if missing:
        raise SystemExit(f"Missing fields: {missing}")
    print(f"Schema OK for {args.csv}; extra fields: {extra}")


if __name__ == "__main__":
    main()
