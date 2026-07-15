from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.structural_compiler_v4 import sha256_payload  # noqa: E402
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    MODEL_PROFILE,
    RECOVERY_MODE_SCOPE,
    RECOVERY_PROTOCOL_NAME,
    RECOVERY_PROTOCOL_RELATIVE_PATH,
    RECOVERY_RESULT_ROOT,
    RECOVERY_RUNTIME_BACKEND,
    RECOVERY_SEEDS,
    RECOVERY_VARIANTS,
    atomic_json_write_v3,
    canonical_zinc_scientific_recovery_identity_v1,
    checkpoint_identity_sha256_v3,
    completion_identity_sha256_v3,
    file_sha256_v3,
    load_zinc_pilot_protocol_v3,
    validate_zinc_scientific_recovery_protocol_v1,
)

P_VARIANT = "hop_gine_geodesic"
FULL_VARIANT = "full_csgnn_geodesic_cc"
DECISION_FILENAME = "primary_validation_decision.json"
PROHIBITED_INPUT_NAMES = {"test_result.json", "test_once_receipt.json"}


class ValidationOnlyReader:
    def __init__(self) -> None:
        self.paths_read: list[Path] = []

    @staticmethod
    def reject_prohibited(path: Path) -> None:
        if path.name in PROHIBITED_INPUT_NAMES:
            raise ValueError(f"test artifact is not an aggregation input: {path}")

    def read_json(self, path: Path) -> dict[str, Any]:
        self.reject_prohibited(path)
        self.paths_read.append(path)
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict): raise ValueError(f"expected JSON object: {path}")
        return value

    def read_validation_history(self, path: Path) -> list[tuple[int, float]]:
        self.reject_prohibited(path)
        self.paths_read.append(path)
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "epoch" not in reader.fieldnames or "validation_mae" not in reader.fieldnames:
                raise ValueError(f"validation history columns missing: {path}")
            rows = [(int(row["epoch"]), float(row["validation_mae"])) for row in reader]
        if not rows: raise ValueError(f"empty validation history: {path}")
        if any(epoch <= 0 or not math.isfinite(value) for epoch, value in rows):
            raise ValueError(f"invalid validation history: {path}")
        return rows

    @property
    def test_files_read(self) -> bool:
        return any(path.name in PROHIBITED_INPUT_NAMES for path in self.paths_read)


def required_completion_paths(result_root: Path) -> tuple[Path, ...]:
    return tuple(result_root / variant / f"seed_{seed}" / "run_completion.json" for seed in RECOVERY_SEEDS for variant in RECOVERY_VARIANTS)


def _validate_explicit_inputs(result_root: Path, completion_paths: Sequence[Path] | None) -> tuple[Path, ...]:
    expected = required_completion_paths(result_root)
    if completion_paths is None: return expected
    supplied = tuple(Path(path) for path in completion_paths)
    for path in supplied: ValidationOnlyReader.reject_prohibited(path)
    if supplied != expected: raise ValueError("aggregation inputs must be exactly the six recovery completion records")
    return supplied


def directional_decision(deltas: Iterable[float]) -> dict[str, Any]:
    values = tuple(float(value) for value in deltas)
    if len(values) != 3 or any(not math.isfinite(value) for value in values):
        raise ValueError("exactly three finite paired deltas are required")
    mean_delta = sum(values) / len(values)
    negative_count = sum(value < 0.0 for value in values)
    return {
        "mean_delta": mean_delta,
        "median_delta": statistics.median(values),
        "negative_delta_count": negative_count,
        "directional_pass": mean_delta < 0.0 and negative_count >= 2,
    }


def _validate_run(
    *,
    protocol_path: Path,
    protocol_sha256: str,
    result_root: Path,
    variant: str,
    seed: int,
    reader: ValidationOnlyReader,
) -> dict[str, Any]:
    run_dir = result_root / variant / f"seed_{seed}"
    identity_manifest = reader.read_json(run_dir / "identity_manifest.json")
    completion = reader.read_json(run_dir / "run_completion.json")
    best_manifest = reader.read_json(run_dir / "best_checkpoint_manifest.json")
    history = reader.read_validation_history(run_dir / "epoch_history.csv")
    identity = identity_manifest.get("run_identity")
    if not isinstance(identity, dict): raise ValueError(f"missing run identity: {run_dir}")
    expected_identity = canonical_zinc_scientific_recovery_identity_v1(
        protocol_path,
        variant,
        seed,
        implementation_commit=identity.get("implementation_commit"),
        implementation_tree=identity.get("implementation_tree"),
    )
    if identity != expected_identity or identity_manifest.get("run_identity_sha256") != expected_identity["run_identity_sha256"]:
        raise ValueError(f"run identity mismatch: {variant} seed {seed}")
    if identity.get("protocol_sha256") != protocol_sha256:
        raise ValueError(f"protocol SHA mismatch: {variant} seed {seed}")
    required_completion = {
        "run_completion_schema_version": 3,
        "status": "ok",
        "scope": RECOVERY_MODE_SCOPE,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_path": RECOVERY_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": protocol_sha256,
        "runtime_backend": RECOVERY_RUNTIME_BACKEND,
        "implementation_commit": identity["implementation_commit"],
        "implementation_tree": identity["implementation_tree"],
        "variant": variant,
        "seed": seed,
        "cache_digest_unchanged": True,
        "activity_evidence_valid": True,
        "no_nonfinite_events": True,
    }
    mismatches = [key for key, value in required_completion.items() if completion.get(key) != value]
    if mismatches: raise ValueError(f"invalid completion {variant} seed {seed}: {','.join(mismatches)}")
    best_epoch = int(completion.get("best_epoch", 0))
    best_validation_mae = float(completion.get("best_validation_mae", math.nan))
    if best_epoch <= 0 or not math.isfinite(best_validation_mae):
        raise ValueError(f"invalid best validation value: {variant} seed {seed}")
    if completion.get("epoch_history_row_count") != len(history):
        raise ValueError(f"history count mismatch: {variant} seed {seed}")
    history_best_epoch, history_best_value = min(history, key=lambda row: (row[1], row[0]))
    if history_best_epoch != best_epoch or not math.isclose(history_best_value, best_validation_mae, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"best validation mismatch: {variant} seed {seed}")
    checkpoint_identity = checkpoint_identity_sha256_v3(identity, best_epoch, best_epoch + 1)
    manifest_checks = {
        "schema_version": 3,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_sha256": protocol_sha256,
        "checkpoint_identity_sha256": checkpoint_identity,
        "best_epoch": best_epoch,
        "best_validation_mae": best_validation_mae,
    }
    if any(best_manifest.get(key) != value for key, value in manifest_checks.items()):
        raise ValueError(f"best checkpoint manifest mismatch: {variant} seed {seed}")
    if completion.get("checkpoint_identity_sha256") != checkpoint_identity:
        raise ValueError(f"completion checkpoint identity mismatch: {variant} seed {seed}")
    completion_identity = completion_identity_sha256_v3(completion)
    if completion.get("completion_identity_sha256") != completion_identity:
        raise ValueError(f"completion identity mismatch: {variant} seed {seed}")
    return {
        "variant": variant,
        "seed": seed,
        "run_identity_sha256": identity["run_identity_sha256"],
        "checkpoint_identity_sha256": checkpoint_identity,
        "completion_identity_sha256": completion_identity,
        "source_commit": identity["implementation_commit"],
        "source_tree": identity["implementation_tree"],
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_mae": best_validation_mae,
    }


def aggregate_zinc_scientific_recovery_v1(
    protocol_path: Path,
    result_root: Path,
    *,
    output_path: Path | None = None,
    completion_paths: Sequence[Path] | None = None,
) -> dict[str, Any]:
    protocol_path = Path(protocol_path)
    result_root = Path(result_root)
    if protocol_path.resolve() != (REPO_ROOT / RECOVERY_PROTOCOL_RELATIVE_PATH).resolve():
        raise ValueError("aggregator requires the exact recovery protocol")
    if result_root.resolve() != (REPO_ROOT / RECOVERY_RESULT_ROOT).resolve() and output_path is None:
        raise ValueError("aggregator requires the exact recovery result root")
    validate_zinc_scientific_recovery_protocol_v1(load_zinc_pilot_protocol_v3(protocol_path))
    protocol_sha256 = file_sha256_v3(protocol_path)
    paths = _validate_explicit_inputs(result_root, completion_paths)
    if len(paths) != 6: raise ValueError("six completion records are required")
    reader = ValidationOnlyReader()
    runs = [
        _validate_run(protocol_path=protocol_path, protocol_sha256=protocol_sha256, result_root=result_root, variant=variant, seed=seed, reader=reader)
        for seed in RECOVERY_SEEDS
        for variant in RECOVERY_VARIANTS
    ]
    if reader.test_files_read: raise RuntimeError("test artifact read detected")
    source_commits = {run["source_commit"] for run in runs}
    source_trees = {run["source_tree"] for run in runs}
    if len(source_commits) != 1 or len(source_trees) != 1:
        raise ValueError("all runs must share one source commit and tree")
    by_pair = {(run["variant"], run["seed"]): run for run in runs}
    per_seed = []
    deltas = []
    for seed in RECOVERY_SEEDS:
        p_mae = by_pair[(P_VARIANT, seed)]["best_validation_mae"]
        full_mae = by_pair[(FULL_VARIANT, seed)]["best_validation_mae"]
        delta = full_mae - p_mae
        deltas.append(delta)
        per_seed.append({"seed": seed, "p_validation_mae": p_mae, "full_validation_mae": full_mae, "delta_full_minus_p": delta})
    decision = directional_decision(deltas)
    completion_identities = [
        {key: run[key] for key in ("variant", "seed", "run_identity_sha256", "checkpoint_identity_sha256", "completion_identity_sha256")}
        for run in runs
    ]
    aggregation_identity = {
        "aggregation_identity_schema_version": 1,
        "protocol_sha256": protocol_sha256,
        "source_commit": next(iter(source_commits)),
        "source_tree": next(iter(source_trees)),
        "required_variants": list(RECOVERY_VARIANTS),
        "required_seeds": list(RECOVERY_SEEDS),
        "completion_identities": completion_identities,
        "decision_rule": "mean(delta_full_minus_p) < 0 and negative_delta_count >= 2",
    }
    payload = {
        "decision_schema_version": 1,
        "protocol_path": RECOVERY_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": protocol_sha256,
        "source_commit": aggregation_identity["source_commit"],
        "source_tree": aggregation_identity["source_tree"],
        "runtime_backend": RECOVERY_RUNTIME_BACKEND,
        "K": MODEL_PROFILE["K"],
        "R": MODEL_PROFILE["R"],
        "required_variants": list(RECOVERY_VARIANTS),
        "required_seeds": list(RECOVERY_SEEDS),
        "all_completion_identities": completion_identities,
        "per_seed": per_seed,
        **decision,
        "decision_rule": aggregation_identity["decision_rule"],
        "aggregation_identity_sha256": sha256_payload(aggregation_identity),
        "test_files_read": False,
        "test_metrics_used": False,
    }
    destination = output_path or result_root / DECISION_FILENAME
    atomic_json_write_v3(destination, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate the six validation-only ZINC scientific recovery observations")
    parser.add_argument("--protocol", type=Path, default=REPO_ROOT / RECOVERY_PROTOCOL_RELATIVE_PATH)
    parser.add_argument("--result-root", type=Path, default=REPO_ROOT / RECOVERY_RESULT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        payload = aggregate_zinc_scientific_recovery_v1(args.protocol, args.result_root, output_path=args.output)
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
