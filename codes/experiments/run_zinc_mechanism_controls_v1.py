from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.zinc_mechanism_controls_v1 import (  # noqa: E402
    CHECKPOINT_ROOT,
    CONDITIONAL_RUN_MATRIX,
    CONTROL_VARIANTS,
    INITIAL_RUN_MATRIX,
    LOG_ROOT,
    MODE_SCOPE,
    P_WIDE_VARIANT,
    PROTOCOL_PATH,
    RESULT_ROOT,
    TRAINING_PROFILE,
    build_mechanism_control_model_v1,
    canonical_mechanism_control_identity_v1,
    implementation_source_manifest_v1,
    load_mechanism_protocol_v1,
)
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    EXPECTED_CACHE_ROOT_DIGEST,
    atomic_json_write_v3,
    classify_existing_run_v3,
    file_sha256_v3,
    tracked_worktree_clean_v3,
    validate_validation_completion_v1,
    verify_cache_digest_unchanged_v3,
)
from experiments.run_zinc_pilot_v3 import (  # noqa: E402
    _schema,
    prepare_real_data_v3,
    run_production_lifecycle_v3,
)


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    return (
        Path(args.result_root) / args.variant / f"seed_{args.seed}",
        Path(args.checkpoint_root) / args.variant / f"seed_{args.seed}",
        Path(args.log_root) / args.variant / f"seed_{args.seed}",
    )


def _validate_roots(args: argparse.Namespace) -> None:
    expected = (
        (REPO_ROOT / RESULT_ROOT).resolve(),
        (REPO_ROOT / CHECKPOINT_ROOT).resolve(),
        (REPO_ROOT / LOG_ROOT).resolve(),
    )
    observed = (
        Path(args.result_root).resolve(),
        Path(args.checkpoint_root).resolve(),
        Path(args.log_root).resolve(),
    )
    if observed != expected:
        raise RuntimeError("wrong ZINC mechanism control output roots")


def _five_seed_gate_path() -> Path:
    protocol = load_mechanism_protocol_v1(PROTOCOL_PATH)
    return REPO_ROOT / protocol["decision_contract"]["p_wide_five_seed_gate_output"]


def _validate_conditional_gate() -> dict[str, Any]:
    path = _five_seed_gate_path()
    if not path.is_file():
        raise RuntimeError("conditional P-Wide expansion requires the five-seed summary")
    from scripts.aggregate_zinc_mechanism_controls_v1 import (
        aggregate_p_wide_five_v1,
    )

    payload = aggregate_p_wide_five_v1(PROTOCOL_PATH, output_path=path)
    required = {
        "summary_schema_version": 1,
        "protocol_path": str(PROTOCOL_PATH.relative_to(REPO_ROOT)),
        "protocol_sha256": file_sha256_v3(PROTOCOL_PATH),
        "p_wide_initial_seed_count": 5,
        "p_wide_full_win_count": 5,
        "p_wide_expansion_authorized": True,
    }
    mismatches = [key for key, value in required.items() if payload.get(key) != value]
    if mismatches:
        raise RuntimeError("invalid P-Wide conditional expansion gate: " + ",".join(mismatches))
    return payload


def _validate_args(
    args: argparse.Namespace,
    *,
    require_cuda_mapping: bool,
    allow_conditional_expansion: bool,
) -> None:
    load_mechanism_protocol_v1(args.protocol)
    pair = (args.variant, int(args.seed))
    if pair in CONDITIONAL_RUN_MATRIX:
        if not allow_conditional_expansion:
            raise ValueError("conditional P-Wide seed requires --allow-conditional-expansion")
        _validate_conditional_gate()
    elif pair not in INITIAL_RUN_MATRIX:
        raise ValueError("variant/seed outside mechanism control matrix")
    _validate_roots(args)
    if require_cuda_mapping and (
        args.device != "cuda:0"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
    ):
        raise RuntimeError("mechanism controls require physical GPU0 mapped to logical cuda:0")


def describe() -> dict[str, Any]:
    return {
        "runner": "run_zinc_mechanism_controls_v1",
        "protocol_path": str(PROTOCOL_PATH.relative_to(REPO_ROOT)),
        "initial_run_matrix": [list(pair) for pair in INITIAL_RUN_MATRIX],
        "conditional_run_matrix": [list(pair) for pair in CONDITIONAL_RUN_MATRIX],
        "variants": list(CONTROL_VARIANTS),
        "result_root": RESULT_ROOT,
        "checkpoint_root": CHECKPOINT_ROOT,
        "log_root": LOG_ROOT,
        "validation_only": True,
        "test_loader_constructed": False,
        "automatic_resume": False,
        "automatic_retry": False,
    }


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    protocol = load_mechanism_protocol_v1(args.protocol)
    cache_digest = verify_cache_digest_unchanged_v3()
    schema = _schema()
    models: dict[str, Any] = {}
    identities: dict[str, str] = {}
    for variant in CONTROL_VARIANTS:
        model, initialization = build_mechanism_control_model_v1(schema, variant, 0)
        models[variant] = initialization["parameter_counts"]["control"]
        identities[variant] = canonical_mechanism_control_identity_v1(
            args.protocol,
            variant,
            0,
        )["run_identity_sha256"]
        del model
    return {
        "preflight_schema_version": 1,
        "protocol_name": protocol["protocol_name"],
        "protocol_sha256": file_sha256_v3(args.protocol),
        "cache_root_digest": cache_digest,
        "cache_digest_matches": cache_digest == EXPECTED_CACHE_ROOT_DIGEST,
        "parameter_counts": models,
        "run_identity_sha256_seed_0": identities,
        "source_manifest": implementation_source_manifest_v1(),
        "cuda_invoked": False,
        "training_executed": False,
    }


def train_validation_only(
    args: argparse.Namespace,
    *,
    allow_conditional_expansion: bool,
) -> dict[str, Any]:
    _validate_args(
        args,
        require_cuda_mapping=True,
        allow_conditional_expansion=allow_conditional_expansion,
    )
    if not tracked_worktree_clean_v3():
        raise RuntimeError("dirty production source")
    if verify_cache_digest_unchanged_v3() != EXPECTED_CACHE_ROOT_DIGEST:
        raise RuntimeError("accepted cache digest mismatch")
    identity = canonical_mechanism_control_identity_v1(
        args.protocol,
        args.variant,
        args.seed,
    )
    run_dir, checkpoint_dir, log_dir = _paths(args)
    state = classify_existing_run_v3(run_dir, checkpoint_dir, log_dir, identity)
    if state["state"] == "valid_validation_completed":
        return {
            "status": "validation_completed_read_only_reuse",
            "validation": state["validation"],
            "test_inference_rerun": False,
        }
    if state["state"] != "absent":
        raise RuntimeError(f"existing-run guard rejected {state['state']}")

    data = prepare_real_data_v3(
        train_indices=range(10000),
        validation_indices=range(1000),
        include_test_factory=False,
    )
    if data.test_factory is not None:
        raise RuntimeError("mechanism control training constructed a test loader")
    model, initialization = build_mechanism_control_model_v1(
        _schema(),
        args.variant,
        args.seed,
    )
    initialization = {
        **initialization,
        "source_manifest": implementation_source_manifest_v1(),
    }
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=TRAINING_PROFILE["learning_rate"],
        weight_decay=TRAINING_PROFILE["weight_decay"],
    )
    return run_production_lifecycle_v3(
        identity=identity,
        model=model,
        optimizer=optimizer,
        initialization_manifest=initialization,
        data=data,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        device=torch.device(args.device),
        max_epochs=TRAINING_PROFILE["max_epochs"],
        patience=TRAINING_PROFILE["patience"],
        batch_size=TRAINING_PROFILE["batch_size"],
        validation_only_completion=True,
    )


def verify_validation(
    args: argparse.Namespace,
    *,
    allow_conditional_expansion: bool,
) -> dict[str, Any]:
    _validate_args(
        args,
        require_cuda_mapping=False,
        allow_conditional_expansion=allow_conditional_expansion,
    )
    identity = canonical_mechanism_control_identity_v1(
        args.protocol,
        args.variant,
        args.seed,
    )
    run_dir, checkpoint_dir, _ = _paths(args)
    report = validate_validation_completion_v1(
        run_dir,
        identity,
        checkpoint_dir=checkpoint_dir,
    )
    if not report["valid"]:
        raise RuntimeError("invalid mechanism control completion: " + ",".join(report["failure_types"]))
    return report


def cpu_smoke(args: argparse.Namespace) -> dict[str, Any]:
    if args.device != "cpu":
        raise ValueError("CPU smoke requires --device cpu")
    load_mechanism_protocol_v1(args.protocol)
    before = verify_cache_digest_unchanged_v3()
    root = REPO_ROOT / "tmp/tests/zinc_mechanism_controls_v1/cpu_smoke"
    if root.exists():
        raise RuntimeError(f"CPU smoke root already exists: {root}")
    data = prepare_real_data_v3(
        train_indices=range(32),
        validation_indices=range(16),
        include_test_factory=False,
    )
    runs: list[dict[str, Any]] = []
    for variant in CONTROL_VARIANTS:
        identity = canonical_mechanism_control_identity_v1(
            args.protocol,
            variant,
            0,
            implementation_commit="cpu-smoke",
            implementation_tree="cpu-smoke",
        )
        model, initialization = build_mechanism_control_model_v1(_schema(), variant, 0)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=TRAINING_PROFILE["learning_rate"],
            weight_decay=TRAINING_PROFILE["weight_decay"],
        )
        run = run_production_lifecycle_v3(
            identity=identity,
            model=model,
            optimizer=optimizer,
            initialization_manifest=initialization,
            data=data,
            run_dir=root / "results" / variant,
            checkpoint_dir=root / "checkpoints" / variant,
            log_dir=root / "logs" / variant,
            device=torch.device("cpu"),
            max_epochs=1,
            patience=TRAINING_PROFILE["patience"],
            batch_size=16,
            validation_only_completion=False,
        )
        runs.append({
            "variant": variant,
            "status": run["status"],
            "best_validation_mae": run["best_validation_mae"],
            "activity_evidence_valid": run["parameter_activity_status"] == "active",
            "parameter_count": initialization["parameter_counts"]["control"]["total_trainable_parameters"],
        })
    after = verify_cache_digest_unchanged_v3()
    evidence = {
        "cpu_smoke_schema_version": 1,
        "scope": "bounded_real_zinc_nonpaper_cpu_smoke",
        "approved_as_paper_observation": False,
        "runs": runs,
        "all_controls_complete": all(row["status"] == "smoke_ok" for row in runs),
        "all_parameters_active": all(row["activity_evidence_valid"] is True for row in runs),
        "test_loader_constructed": False,
        "test_inference_count": 0,
        "cache_digest_before": before,
        "cache_digest_after": after,
        "cache_unchanged": before == after,
        "cuda_invoked": False,
    }
    atomic_json_write_v3(root / "cpu_smoke_evidence.json", evidence)
    return evidence


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run ZINC P-Wide and StaticCycleCount controls")
    modes = result.add_mutually_exclusive_group()
    modes.add_argument("--describe", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--cpu-smoke", action="store_true")
    modes.add_argument("--train-validation-only", action="store_true")
    modes.add_argument("--verify-validation", action="store_true")
    result.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    result.add_argument("--variant", default=P_WIDE_VARIANT)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--device", default="cpu")
    result.add_argument("--result-root", type=Path, default=REPO_ROOT / RESULT_ROOT)
    result.add_argument("--checkpoint-root", type=Path, default=REPO_ROOT / CHECKPOINT_ROOT)
    result.add_argument("--log-root", type=Path, default=REPO_ROOT / LOG_ROOT)
    result.add_argument("--allow-conditional-expansion", action="store_true")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.preflight:
        payload = preflight(args)
    elif args.cpu_smoke:
        payload = cpu_smoke(args)
    elif args.train_validation_only:
        payload = train_validation_only(
            args,
            allow_conditional_expansion=args.allow_conditional_expansion,
        )
    elif args.verify_validation:
        payload = verify_validation(
            args,
            allow_conditional_expansion=args.allow_conditional_expansion,
        )
    else:
        payload = describe()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
