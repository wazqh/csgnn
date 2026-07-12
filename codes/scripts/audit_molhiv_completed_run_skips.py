from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes"))

from csgnn.molhiv_recovery2_postprocessing import completion_skip_audit, write_json_if_same


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only MolHIV Recovery2 completed-run skip auditor.")
    parser.add_argument("--study-root", required=True, type=Path)
    parser.add_argument("--expected-study-id", required=True)
    parser.add_argument("--expected-source-commit", required=True)
    parser.add_argument("--json", action="store_true", help="Print JSON to stdout.")
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = completion_skip_audit(
        args.study_root,
        expected_study_id=args.expected_study_id,
        expected_source_commit=args.expected_source_commit,
    )
    write_json_if_same(args.output, payload)
    if args.json:
        print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
