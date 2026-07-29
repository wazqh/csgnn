from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.tu_stage0_evidence_freeze_v1 import (  # noqa: E402
    DEFAULT_FREEZE_PATH,
    DEFAULT_REPORT_PATH,
    atomic_write_report,
    validate_stage0_freeze,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the frozen TU Stage 0 evidence without mutation."
    )
    parser.add_argument("--freeze", default=str(DEFAULT_FREEZE_PATH))
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip per-graph artifact byte hashing; semantic evidence is still checked.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Validate only and do not write the derived audit report.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate_stage0_freeze(
        args.freeze,
        deep_artifacts=not args.fast,
    )
    if not args.no_write:
        atomic_write_report(report, args.report)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
