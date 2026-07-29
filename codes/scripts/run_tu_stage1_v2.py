#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from csgnn.tu_stage1_cache_v1 import REPO_ROOT, atomic_json
from csgnn.tu_stage1_training_v2 import (
    DEFAULT_PROTOCOL_V2_PATH,
    aggregate_stage_v2,
    audit_cache_stage_v2,
    cache_stage_v2,
    full_training_stage_v2,
    gpu_smoke_stage_v2,
    load_protocol_v2,
    one_fold_smoke_stage_v2,
    record_cpu_gate_v2,
    verify_cpu_gate_v2,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="CSGNN TUD Stage 1 v2 cache-harness repair pipeline"
    )
    result.add_argument(
        "command",
        choices=(
            "record-cpu-gate",
            "audit-cpu-gate",
            "build-cache",
            "audit-cache",
            "gpu-smoke",
            "one-fold-smoke",
            "full-training",
            "aggregate",
            "pipeline",
        ),
    )
    result.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL_V2_PATH,
    )
    result.add_argument("--targeted-test-count", type=int)
    result.add_argument("--full-test-count", type=int)
    return result


def execute(
    command: str,
    repair: dict,
    effective: dict,
    args: argparse.Namespace,
) -> dict:
    if command == "record-cpu-gate":
        if (
            args.targeted_test_count is None
            or args.full_test_count is None
        ):
            raise ValueError(
                "record-cpu-gate requires both explicit test counts"
            )
        return record_cpu_gate_v2(
            repair,
            effective,
            targeted_test_count=args.targeted_test_count,
            full_test_count=args.full_test_count,
        )
    if command == "audit-cpu-gate":
        return verify_cpu_gate_v2(repair, effective)
    if command == "build-cache":
        return cache_stage_v2(repair, effective)
    if command == "audit-cache":
        return audit_cache_stage_v2(repair, effective)
    if command == "gpu-smoke":
        return gpu_smoke_stage_v2(repair, effective)
    if command == "one-fold-smoke":
        return one_fold_smoke_stage_v2(repair, effective)
    if command == "full-training":
        return full_training_stage_v2(repair, effective)
    if command == "aggregate":
        return aggregate_stage_v2(repair, effective)
    if command == "pipeline":
        return {
            "status": "complete",
            "stages": {
                "cache": cache_stage_v2(repair, effective),
                "gpu_smoke": gpu_smoke_stage_v2(
                    repair, effective
                ),
                "one_fold_smoke": one_fold_smoke_stage_v2(
                    repair, effective
                ),
                "full_training": full_training_stage_v2(
                    repair, effective
                ),
                "aggregation": aggregate_stage_v2(
                    repair, effective
                ),
            },
        }
    raise AssertionError(command)


def main() -> int:
    args = parser().parse_args()
    try:
        repair, effective = load_protocol_v2(args.protocol)
        output = execute(args.command, repair, effective, args)
    except Exception as error:
        failure = {
            "schema": {
                "name": "csgnn_tu_stage1_v2_cli_failure",
                "version": 2,
            },
            "status": "failed",
            "RC": 1,
            "command": args.command,
            "protocol": str(args.protocol),
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "automatic_retry_triggered": False,
            "automatic_resume_triggered": False,
            "seed_replacement_triggered": False,
            "failed_v1_cache_resumed": False,
            "exact_all_preprocessing_resumed": False,
        }
        atomic_json(
            REPO_ROOT
            / "results"
            / "tu_stage1"
            / "v2"
            / f"{args.command}_failure_receipt.json",
            failure,
        )
        print(json.dumps(failure, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
