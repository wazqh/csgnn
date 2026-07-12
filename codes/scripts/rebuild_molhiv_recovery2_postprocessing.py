from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes"))

from csgnn.molhiv_recovery2_postprocessing import rebuild_postprocessing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild MolHIV Recovery2 postprocessed-v2 outputs from immutable artifacts.")
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--verify-idempotence", action="store_true")
    parser.add_argument("--evidence-output", type=Path)
    parser.add_argument("--expected-execution-bundle-digest")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = rebuild_postprocessing(args.source_root, args.output_root)
    if args.verify_idempotence:
        from csgnn import molhiv_recovery2_postprocessing as recovery2

        expected_digest = args.expected_execution_bundle_digest or result["audit"]["immutable_bundle"]["immutable_execution_bundle_digest"]
        evidence = recovery2.verify_postprocessor_idempotence(
            args.source_root,
            args.output_root,
            expected_execution_bundle_digest=expected_digest,
            expected_execution_commit=recovery2.EXPECTED_EXECUTION_COMMIT,
            expected_postprocessing_producer_commit=result["audit"]["postprocessing_commit"],
        )
        if evidence.get("status") != "passed":
            print(json.dumps(evidence, sort_keys=True), file=sys.stderr)
            return 1
        if args.evidence_output is None:
            raise SystemExit("--verify-idempotence requires --evidence-output")
        recovery2.write_evidence_manifest(args.evidence_output, evidence)
    print(json.dumps(result["audit"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
