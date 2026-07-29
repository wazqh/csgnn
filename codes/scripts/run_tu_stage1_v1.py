#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from csgnn.tu_stage1_cache_v1 import REPO_ROOT, atomic_json
from csgnn.tu_stage1_training_v1 import (
    DEFAULT_PROTOCOL_PATH,
    aggregate_stage,
    audit_cache_stage,
    cache_stage,
    full_training_stage,
    gpu_smoke_stage,
    load_protocol,
    one_fold_smoke_stage,
    record_cpu_gate,
    verify_cpu_gate,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed CSGNN TUD Stage 1 chordless E/P/C/Full pipeline"
        )
    )
    parser.add_argument(
        "command",
        choices=(
            "build-cache",
            "record-cpu-gate",
            "audit-cpu-gate",
            "audit-cache",
            "gpu-smoke",
            "one-fold-smoke",
            "full-training",
            "aggregate",
            "pipeline",
        ),
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL_PATH,
    )
    parser.add_argument("--targeted-test-count", type=int)
    parser.add_argument("--full-test-count", type=int)
    return parser


def _run(command: str, protocol: dict) -> dict:
    if command == "record-cpu-gate":
        raise AssertionError("record-cpu-gate requires explicit counts")
    if command == "audit-cpu-gate":
        return verify_cpu_gate(protocol)
    if command == "build-cache":
        return cache_stage(protocol)
    if command == "audit-cache":
        return audit_cache_stage(protocol)
    if command == "gpu-smoke":
        return gpu_smoke_stage(protocol)
    if command == "one-fold-smoke":
        return one_fold_smoke_stage(protocol)
    if command == "full-training":
        return full_training_stage(protocol)
    if command == "aggregate":
        return aggregate_stage(protocol)
    if command == "pipeline":
        results = {}
        results["cache"] = cache_stage(protocol)
        results["gpu_smoke"] = gpu_smoke_stage(protocol)
        results["one_fold_smoke"] = one_fold_smoke_stage(protocol)
        results["full_training"] = full_training_stage(protocol)
        results["aggregation"] = aggregate_stage(protocol)
        return {"status": "complete", "stages": results}
    raise AssertionError(command)


def main() -> int:
    args = _parser().parse_args()
    try:
        protocol = load_protocol(args.protocol)
        if args.command == "record-cpu-gate":
            if (
                args.targeted_test_count is None
                or args.full_test_count is None
            ):
                raise ValueError(
                    "record-cpu-gate requires --targeted-test-count "
                    "and --full-test-count"
                )
            result = record_cpu_gate(
                protocol,
                targeted_test_count=args.targeted_test_count,
                full_test_count=args.full_test_count,
            )
        else:
            result = _run(args.command, protocol)
    except Exception as error:
        failure_root = REPO_ROOT / "results" / "tu_stage1"
        failure = {
            "schema": {
                "name": "csgnn_tu_stage1_cli_failure",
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
            failure_root / f"{args.command}_failure_receipt.json",
            failure,
        )
        print(json.dumps(failure, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
