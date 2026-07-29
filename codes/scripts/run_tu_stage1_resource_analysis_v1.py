from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.tu_stage1_resource_analysis_v1 import (  # noqa: E402
    DEFAULT_PROTOCOL_PATH,
    TUStage1ResourceAnalysisError,
    run_resource_analysis,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create and self-audit the frozen first-43 resource analysis and "
            "compact-storage accounting."
        )
    )
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL_PATH))
    parser.add_argument(
        "--output-root",
        default=None,
        help="Test-only output override; formal execution uses the protocol root.",
    )
    parser.add_argument("--test-command", required=True)
    parser.add_argument("--tests-run", required=True, type=int)
    parser.add_argument("--tests-passed", required=True, type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = run_resource_analysis(
            protocol_path=args.protocol,
            output_root=args.output_root,
            test_command=args.test_command,
            tests_run=args.tests_run,
            tests_passed=args.tests_passed,
        )
    except (OSError, ValueError, TUStage1ResourceAnalysisError) as error:
        print(
            json.dumps(
                {
                    "schema": {
                        "name": "csgnn_tu_stage1_resource_analysis_failure",
                        "version": 1,
                    },
                    "status": "failed_closed",
                    "return_code": 1,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "exact_all_preprocessing_resumed": False,
                    "training_executed": False,
                    "cuda_invoked": False,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
