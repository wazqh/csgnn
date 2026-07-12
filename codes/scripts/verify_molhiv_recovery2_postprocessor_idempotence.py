from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes"))

from csgnn import molhiv_recovery2_postprocessing as recovery2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify MolHIV Recovery2 postprocessed-v2 idempotence.")
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--expected-execution-bundle-digest", required=True)
    parser.add_argument("--expected-execution-commit", required=True)
    parser.add_argument("--expected-postprocessing-producer-commit", required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write-evidence", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evidence = recovery2.verify_postprocessor_idempotence(
        args.source_root,
        args.output_root,
        expected_execution_bundle_digest=args.expected_execution_bundle_digest,
        expected_execution_commit=args.expected_execution_commit,
        expected_postprocessing_producer_commit=args.expected_postprocessing_producer_commit,
    )
    if args.write_evidence:
        if args.output is None:
            raise SystemExit("--write-evidence requires --output")
        recovery2.write_evidence_manifest(args.output, evidence)
    elif args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json or not args.write_evidence:
        print(json.dumps(evidence, sort_keys=True))
    return 0 if evidence.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
