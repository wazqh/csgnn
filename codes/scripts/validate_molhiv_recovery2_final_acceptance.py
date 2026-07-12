from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes"))

from csgnn import molhiv_recovery2_postprocessing as recovery2


DEFAULT_SOURCE_ROOT = Path("results/molhiv/integration_v3_seed0_recovery2")
DEFAULT_OUTPUT_ROOT = Path("results/molhiv/integration_v3_seed0_recovery2_postprocessed_v2")
DEFAULT_DIGEST = "f4fa2be912b15c31d563da96c0bcf8da1476c05ec1ac6b70ca16317989a441be"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate MolHIV Recovery2 final acceptance.")
    parser.add_argument("--source-root", default=DEFAULT_SOURCE_ROOT, type=Path)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, type=Path)
    parser.add_argument("--expected-execution-bundle-digest", default=DEFAULT_DIGEST)
    parser.add_argument("--evidence-path", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audit = recovery2.validate_final_acceptance(
        args.source_root,
        args.output_root,
        expected_execution_bundle_digest=args.expected_execution_bundle_digest,
        evidence_path=args.evidence_path,
    )
    if args.output is not None:
        recovery2.atomic_write_json_if_same(args.output, audit)
    if args.json or args.output is None:
        print(json.dumps(audit, sort_keys=True))
    return 0 if audit.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
