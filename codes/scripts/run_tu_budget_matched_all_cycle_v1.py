#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from csgnn.tu_budget_matched_all_cycle_cache_v1 import (
    DEFAULT_PROTOCOL_PATH,
    audit_cache_stage,
    build_cache_stage,
    load_protocol,
)
from csgnn.tu_budget_matched_all_cycle_training_v1 import (
    aggregate_stage,
    full_training_stage,
    gpu_smoke_stage,
    one_fold_smoke_stage,
    record_cpu_gate,
    verify_cpu_gate,
)
from csgnn.tu_stage1_cache_v1 import REPO_ROOT, atomic_json


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "CSGNN TUD Budget-Matched All-Cycle control pipeline"
        )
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
        "--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH
    )
    result.add_argument("--targeted-test-count", type=int)
    result.add_argument("--full-test-count", type=int)
    return result


def execute(
    command: str,
    protocol: dict,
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
                "record-cpu-gate requires explicit test counts"
            )
        return record_cpu_gate(
            protocol,
            repair,
            effective,
            targeted_test_count=args.targeted_test_count,
            full_test_count=args.full_test_count,
        )
    if command == "audit-cpu-gate":
        return verify_cpu_gate(protocol, repair, effective)
    if command == "build-cache":
        verify_cpu_gate(protocol, repair, effective)
        return build_cache_stage(protocol, repair, effective)
    if command == "audit-cache":
        verify_cpu_gate(protocol, repair, effective)
        return audit_cache_stage(protocol, repair, effective)
    if command == "gpu-smoke":
        return gpu_smoke_stage(protocol, repair, effective)
    if command == "one-fold-smoke":
        return one_fold_smoke_stage(protocol, repair, effective)
    if command == "full-training":
        return full_training_stage(protocol, repair, effective)
    if command == "aggregate":
        return aggregate_stage(protocol, repair, effective)
    if command == "pipeline":
        verify_cpu_gate(protocol, repair, effective)
        return {
            "status": "complete",
            "stages": {
                "cache": build_cache_stage(
                    protocol, repair, effective
                ),
                "gpu_smoke": gpu_smoke_stage(
                    protocol, repair, effective
                ),
                "one_fold_smoke": one_fold_smoke_stage(
                    protocol, repair, effective
                ),
                "full_training": full_training_stage(
                    protocol, repair, effective
                ),
                "aggregation": aggregate_stage(
                    protocol, repair, effective
                ),
            },
        }
    raise AssertionError(command)


def main() -> int:
    args = parser().parse_args()
    try:
        protocol, repair, effective = load_protocol(args.protocol)
        output = execute(
            args.command, protocol, repair, effective, args
        )
    except Exception as error:
        failure = {
            "schema": {
                "name": (
                    "csgnn_tu_budget_matched_all_cycle_cli_failure"
                ),
                "version": 1,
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
            "exact_all_preprocessing_resumed": False,
        }
        atomic_json(
            REPO_ROOT
            / "results"
            / "tu_budget_matched_all_cycle_v1"
            / f"{args.command}_failure_receipt.json",
            failure,
        )
        print(json.dumps(failure, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
