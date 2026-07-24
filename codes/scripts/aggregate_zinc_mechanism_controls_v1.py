from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.structural_compiler_v4 import sha256_payload  # noqa: E402
from csgnn.zinc_mechanism_controls_v1 import (  # noqa: E402
    CHECKPOINT_ROOT,
    CONDITIONAL_EXPANSION_SEEDS,
    FULL_PARAMETER_COUNT,
    INITIAL_SEEDS,
    P_WIDE_PARAMETER_COUNT,
    P_WIDE_VARIANT,
    PROTOCOL_PATH,
    PROTOCOL_RELATIVE_PATH,
    RESULT_ROOT,
    STATIC_PARAMETER_COUNT,
    STATIC_VARIANT,
    canonical_mechanism_control_identity_v1,
    full_reference_validation_by_seed_v1,
    implementation_source_manifest_v1,
    load_mechanism_protocol_v1,
    p_wide_expansion_authorized_v1,
)
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    atomic_json_write_v3,
    file_sha256_v3,
    validate_validation_completion_v1,
)


BOOTSTRAP_RESAMPLES = 100000
BOOTSTRAP_SEED = 20260725


def _write_once_or_identical(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise RuntimeError(f"conflicting existing aggregate: {path}")
        return
    atomic_json_write_v3(path, payload)


def _exact_sign_flip_pvalue(values: Sequence[float]) -> float | None:
    array = np.asarray(tuple(values), dtype=np.float64)
    if array.size == 0:
        return None
    observed = abs(float(array.mean()))
    extreme = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=int(array.size)):
        statistic = abs(float((array * np.asarray(signs)).mean()))
        extreme += int(statistic >= observed - 1e-15)
        total += 1
    return extreme / total


def _bootstrap_interval(values: Sequence[float]) -> list[float] | None:
    array = np.asarray(tuple(values), dtype=np.float64)
    if array.size == 0:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, array.size, size=(BOOTSTRAP_RESAMPLES, array.size))
    means = array[indices].mean(axis=1)
    lower, upper = np.quantile(means, (0.025, 0.975))
    return [float(lower), float(upper)]


def _summary(values: Sequence[float]) -> dict[str, Any]:
    observed = tuple(float(value) for value in values)
    return {
        "count": len(observed),
        "mean": statistics.fmean(observed),
        "median": statistics.median(observed),
        "sample_std": statistics.stdev(observed) if len(observed) > 1 else None,
        "minimum": min(observed),
        "maximum": max(observed),
        "positive_count": sum(value > 0.0 for value in observed),
        "negative_count": sum(value < 0.0 for value in observed),
        "tie_count": sum(value == 0.0 for value in observed),
        "paired_bootstrap_95_percent_interval": _bootstrap_interval(observed),
        "exact_two_sided_sign_flip_pvalue": _exact_sign_flip_pvalue(observed),
        "significance_claim_allowed": len(observed) >= 5,
    }


def _load_control_row(
    variant: str,
    seed: int,
    *,
    protocol_path: Path,
) -> dict[str, Any]:
    identity = canonical_mechanism_control_identity_v1(protocol_path, variant, seed)
    run_dir = REPO_ROOT / RESULT_ROOT / variant / f"seed_{seed}"
    checkpoint_dir = REPO_ROOT / CHECKPOINT_ROOT / variant / f"seed_{seed}"
    report = validate_validation_completion_v1(
        run_dir,
        identity,
        checkpoint_dir=checkpoint_dir,
    )
    if not report["valid"]:
        raise RuntimeError(
            f"invalid control completion {variant} seed {seed}: "
            + ",".join(report["failure_types"])
        )
    completion = report["completion"]
    initialization_path = run_dir / "initialization_manifest.json"
    initialization = json.loads(initialization_path.read_text(encoding="utf-8"))
    observed_parameters = int(
        initialization["parameter_counts"]["control"]["total_trainable_parameters"]
    )
    expected_parameters = (
        P_WIDE_PARAMETER_COUNT if variant == P_WIDE_VARIANT else STATIC_PARAMETER_COUNT
    )
    if observed_parameters != expected_parameters:
        raise RuntimeError(f"parameter count drift for {variant} seed {seed}")
    return {
        "variant": variant,
        "seed": int(seed),
        "validation_mae": float(completion["validation_mae"]),
        "best_epoch": int(completion["best_epoch"]),
        "parameter_count": observed_parameters,
        "run_identity_sha256": identity["run_identity_sha256"],
        "checkpoint_identity_sha256": completion["checkpoint_identity_sha256"],
        "validation_completion_identity_sha256": completion[
            "validation_completion_identity_sha256"
        ],
        "initialization_manifest_sha256": file_sha256_v3(initialization_path),
    }


def _paired_rows(
    variant: str,
    seeds: Sequence[int],
    *,
    protocol_path: Path,
) -> list[dict[str, Any]]:
    full = full_reference_validation_by_seed_v1(protocol_path)
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        control = _load_control_row(variant, int(seed), protocol_path=protocol_path)
        full_mae = float(full[int(seed)])
        rows.append({
            **control,
            "full_validation_mae": full_mae,
            "delta_control_minus_full": control["validation_mae"] - full_mae,
            "full_wins": full_mae < control["validation_mae"],
        })
    return rows


def aggregate_p_wide_five_v1(
    protocol_path: Path = PROTOCOL_PATH,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    protocol = load_mechanism_protocol_v1(protocol_path)
    rows = _paired_rows(P_WIDE_VARIANT, INITIAL_SEEDS, protocol_path=protocol_path)
    deltas = [row["delta_control_minus_full"] for row in rows]
    stats = _summary(deltas)
    full_win_count = sum(bool(row["full_wins"]) for row in rows)
    payload = {
        "summary_schema_version": 1,
        "summary_type": "p_wide_five_seed_expansion_gate",
        "protocol_path": PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": file_sha256_v3(protocol_path),
        "reference_full_summary_path": protocol["source_lineage"][
            "frozen_full_validation_summary_path"
        ],
        "reference_full_summary_sha256": protocol["source_lineage"][
            "frozen_full_validation_summary_sha256"
        ],
        "delta_definition": "P_Wide_validation_MAE_minus_Full_validation_MAE",
        "p_wide_initial_seed_count": len(rows),
        "p_wide_full_win_count": full_win_count,
        "p_wide_expansion_authorized": p_wide_expansion_authorized_v1(deltas),
        "per_seed": rows,
        "paired_delta_summary": stats,
        "parameter_match": {
            "p_wide": P_WIDE_PARAMETER_COUNT,
            "full": FULL_PARAMETER_COUNT,
            "relative_gap": (P_WIDE_PARAMETER_COUNT - FULL_PARAMETER_COUNT)
            / FULL_PARAMETER_COUNT,
            "within_one_percent": abs(P_WIDE_PARAMETER_COUNT - FULL_PARAMETER_COUNT)
            / FULL_PARAMETER_COUNT
            <= 0.01,
        },
        "validation_only": True,
        "test_files_read": False,
        "test_metrics_used": False,
        "source_manifest": implementation_source_manifest_v1(),
    }
    payload["aggregation_identity_sha256"] = sha256_payload(payload)
    destination = output_path or (
        REPO_ROOT / protocol["decision_contract"]["p_wide_five_seed_gate_output"]
    )
    _write_once_or_identical(destination, payload)
    return payload


def aggregate_five_v1(
    protocol_path: Path = PROTOCOL_PATH,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    protocol = load_mechanism_protocol_v1(protocol_path)
    p_wide_rows = _paired_rows(P_WIDE_VARIANT, INITIAL_SEEDS, protocol_path=protocol_path)
    static_rows = _paired_rows(STATIC_VARIANT, INITIAL_SEEDS, protocol_path=protocol_path)
    payload = {
        "summary_schema_version": 1,
        "summary_type": "zinc_mechanism_controls_five_seed",
        "protocol_path": PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": file_sha256_v3(protocol_path),
        "reference_full_summary_path": protocol["source_lineage"][
            "frozen_full_validation_summary_path"
        ],
        "reference_full_summary_sha256": protocol["source_lineage"][
            "frozen_full_validation_summary_sha256"
        ],
        "delta_definition": "control_validation_MAE_minus_Full_validation_MAE",
        "p_wide": {
            "per_seed": p_wide_rows,
            "paired_delta_summary": _summary(
                [row["delta_control_minus_full"] for row in p_wide_rows]
            ),
        },
        "static_cycle_count": {
            "per_seed": static_rows,
            "paired_delta_summary": _summary(
                [row["delta_control_minus_full"] for row in static_rows]
            ),
        },
        "validation_only": True,
        "test_files_read": False,
        "test_metrics_used": False,
        "source_manifest": implementation_source_manifest_v1(),
    }
    payload["aggregation_identity_sha256"] = sha256_payload(payload)
    destination = output_path or (
        REPO_ROOT / protocol["decision_contract"]["five_seed_output"]
    )
    _write_once_or_identical(destination, payload)
    return payload


def aggregate_p_wide_ten_v1(
    protocol_path: Path = PROTOCOL_PATH,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    protocol = load_mechanism_protocol_v1(protocol_path)
    gate_path = REPO_ROOT / protocol["decision_contract"]["p_wide_five_seed_gate_output"]
    if not gate_path.is_file():
        raise RuntimeError("missing five-seed P-Wide gate")
    gate = aggregate_p_wide_five_v1(protocol_path, output_path=gate_path)
    if gate.get("p_wide_expansion_authorized") is not True:
        raise RuntimeError("P-Wide ten-seed aggregation is not authorized")
    seeds = INITIAL_SEEDS + CONDITIONAL_EXPANSION_SEEDS
    rows = _paired_rows(P_WIDE_VARIANT, seeds, protocol_path=protocol_path)
    payload = {
        "summary_schema_version": 1,
        "summary_type": "p_wide_ten_seed",
        "protocol_path": PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": file_sha256_v3(protocol_path),
        "five_seed_gate_path": str(gate_path.relative_to(REPO_ROOT)),
        "five_seed_gate_sha256": file_sha256_v3(gate_path),
        "delta_definition": "P_Wide_validation_MAE_minus_Full_validation_MAE",
        "per_seed": rows,
        "paired_delta_summary": _summary(
            [row["delta_control_minus_full"] for row in rows]
        ),
        "full_win_count": sum(bool(row["full_wins"]) for row in rows),
        "validation_only": True,
        "test_files_read": False,
        "test_metrics_used": False,
        "source_manifest": implementation_source_manifest_v1(),
    }
    payload["aggregation_identity_sha256"] = sha256_payload(payload)
    destination = output_path or (
        REPO_ROOT / protocol["decision_contract"]["ten_seed_output"]
    )
    _write_once_or_identical(destination, payload)
    return payload


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Aggregate ZINC mechanism controls")
    result.add_argument(
        "mode",
        choices=("p-wide-five", "five", "p-wide-ten"),
    )
    result.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    result.add_argument("--output", type=Path)
    return result


def main() -> int:
    args = parser().parse_args()
    if args.mode == "p-wide-five":
        payload = aggregate_p_wide_five_v1(args.protocol, output_path=args.output)
    elif args.mode == "five":
        payload = aggregate_five_v1(args.protocol, output_path=args.output)
    else:
        payload = aggregate_p_wide_ten_v1(args.protocol, output_path=args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
