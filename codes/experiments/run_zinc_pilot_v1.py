from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.neural_csgnn_v1 import parameter_activity_report, parameter_count_report  # noqa: E402
from csgnn.zinc_neural_adapter_v2 import scan_zinc_feature_schema_v2, load_zinc_feature_graph_v2  # noqa: E402
from csgnn.zinc_regression_v1 import ZINCCSGNNRegressorV1, build_zinc_regression_batch_v1  # noqa: E402
from csgnn.zinc_structural_cache_v4 import (  # noqa: E402
    SELECTED_K,
    SELECTED_R,
    compute_zinc_v4_root_digest,
    default_zinc_v4_cache_root,
    load_zinc_v4_artifact,
    validate_zinc_v4_cache,
)
from csgnn.zinc_task_adapter_v1 import load_zinc_task_target_v1  # noqa: E402
from csgnn.zinc_training_contracts_v1 import (  # noqa: E402
    EXPECTED_CACHE_ROOT_DIGEST,
    EXPECTED_COLLECTION_INTEGRITY,
    MODEL_PROFILE,
    PILOT_SEEDS,
    PILOT_VARIANTS,
    PRESENTATION_ALIASES,
    TRAINING_PROFILE,
    atomic_torch_save,
    atomic_write_csv,
    atomic_write_json,
    checkpoint_payload,
    comparison_invariant_hash,
    initialization_manifest_for_models,
    run_identity,
    set_determinism,
    tracked_worktree_clean,
    verify_cache_digest_unchanged,
)


SMOKE_TRAIN_INDICES = tuple(range(32))
SMOKE_VALIDATION_INDICES = tuple(range(16))


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a mapping")
    return payload


def _artifact_path(cache_root: Path, split: str, global_graph_index: int) -> Path:
    return cache_root / "artifacts" / split / f"graph_{int(global_graph_index):05d}.json"


def _schema() -> dict[str, Any]:
    cached = REPO_ROOT / "results/csgnn/zinc_adapter_cache_v2/zinc_feature_schema_audit.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    return scan_zinc_feature_schema_v2()


def _load_joined_batch(indices: tuple[int, ...], split: str, schema: Mapping[str, Any], *, cache_root: Path, batch_size: int) -> Any:
    records = []
    artifacts = []
    targets = []
    for idx in indices[:batch_size]:
        record = load_zinc_feature_graph_v2(split=split, split_local_index=idx)
        artifact = load_zinc_v4_artifact(_artifact_path(cache_root, split, record.global_graph_index))
        target = load_zinc_task_target_v1(split=split, split_local_index=idx)
        records.append(record)
        artifacts.append(artifact)
        targets.append(target)
    return build_zinc_regression_batch_v1(records, artifacts, targets, hidden_dim=MODEL_PROFILE["hidden_dim"], K=SELECTED_K, R=SELECTED_R)


def _build_paired_models(schema: Mapping[str, Any], seed: int) -> dict[str, ZINCCSGNNRegressorV1]:
    models: dict[str, ZINCCSGNNRegressorV1] = {}
    common_source = None
    for offset, variant in enumerate(PILOT_VARIANTS):
        set_determinism(int(seed) * 1009 + 17 + offset)
        model = ZINCCSGNNRegressorV1(
            schema=schema,
            variant=variant,
            hidden_dim=MODEL_PROFILE["hidden_dim"],
            num_layers=MODEL_PROFILE["num_layers"],
            K=MODEL_PROFILE["K"],
            R=MODEL_PROFILE["R"],
            dropout=MODEL_PROFILE["dropout"],
            readout=MODEL_PROFILE["readout"],
        )
        if common_source is None:
            common_source = {key: value.detach().cpu().clone() for key, value in model.state_dict().items() if key.startswith("node_encoder.") or key.startswith("edge_encoder.") or key.startswith("regression_head.") or ".base." in key}
        else:
            state = model.state_dict()
            for key, value in common_source.items():
                state[key].copy_(value)
            model.load_state_dict(state)
        models[variant] = model
    initialization_manifest_for_models(models, seed=seed)
    return models


def describe() -> dict[str, Any]:
    return {
        "modes": ["--describe", "--preflight", "--cpu-smoke", "--train", "--verify-run"],
        "pilot_variants": list(PILOT_VARIANTS),
        "presentation_aliases": PRESENTATION_ALIASES,
        "seeds": list(PILOT_SEEDS),
        "model_profile": MODEL_PROFILE,
        "training_profile": TRAINING_PROFILE,
        "train_requires_exact_approval": True,
        "cpu_smoke_scope": "bounded_cpu_smoke_nonpilot",
        "gpu_execution_in_d11g": False,
    }


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    protocol = _load_yaml(args.protocol)
    approval = _load_yaml(args.approval) if args.approval and args.approval.exists() else None
    if args.variant not in PILOT_VARIANTS:
        raise ValueError("variant is not in the exact pilot matrix")
    if int(args.seed) not in PILOT_SEEDS:
        raise ValueError("seed is not in the exact pilot matrix")
    cache = validate_zinc_v4_cache(default_zinc_v4_cache_root())
    digest = compute_zinc_v4_root_digest(default_zinc_v4_cache_root())
    if digest != EXPECTED_CACHE_ROOT_DIGEST:
        raise RuntimeError("cache root digest mismatch")
    identities = [run_identity(variant, seed, "pilot_train") for seed in PILOT_SEEDS for variant in PILOT_VARIANTS]
    return {
        "preflight_passed": True,
        "protocol": str(args.protocol),
        "approval": str(args.approval) if approval else None,
        "approval_loaded": approval is not None,
        "protocol_schema": protocol.get("protocol_schema", {}),
        "cache_collection_integrity_sha256": cache["collection_manifest"].get("collection_integrity_sha256"),
        "cache_root_content_digest": digest,
        "artifact_count": cache["artifact_count"],
        "split_counts": cache["split_counts"],
        "selected_K": SELECTED_K,
        "selected_R": SELECTED_R,
        "variant": args.variant,
        "seed": int(args.seed),
        "tracked_worktree_clean": tracked_worktree_clean(),
        "twelve_run_identities": identities,
        "unique_run_identity_count": len({row["run_identity_hash"] for row in identities}),
        "comparison_invariant_hashes": {str(seed): comparison_invariant_hash(seed) for seed in PILOT_SEEDS},
        "training_executed": False,
        "cuda_invoked": False,
    }


def _run_one_smoke_variant(args: argparse.Namespace, variant: str, schema: Mapping[str, Any], cache_root: Path, smoke_root: Path, checkpoint_root: Path) -> dict[str, Any]:
    seed = int(args.seed)
    models = _build_paired_models(schema, seed)
    init_manifest = initialization_manifest_for_models(models, seed=seed)
    model = models[variant].to(torch.device("cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING_PROFILE["learning_rate"], weight_decay=TRAINING_PROFILE["weight_decay"])
    rid = run_identity(variant, seed, "cpu_smoke")
    run_dir = smoke_root / variant / f"seed_{seed}"
    ckpt_dir = checkpoint_root / variant / f"seed_{seed}"
    log_dir = Path(args.log_root) / "cpu_smoke" / variant / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    cache_before = verify_cache_digest_unchanged()
    train_batches = [
        _load_joined_batch(SMOKE_TRAIN_INDICES[:16], "train", schema, cache_root=cache_root, batch_size=16),
        _load_joined_batch(SMOKE_TRAIN_INDICES[16:32], "train", schema, cache_root=cache_root, batch_size=16),
    ]
    valid_batch = _load_joined_batch(SMOKE_VALIDATION_INDICES, "validation", schema, cache_root=cache_root, batch_size=16)
    epoch_started = time.perf_counter()
    model.train()
    losses: list[float] = []
    for batch in train_batches:
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        loss = torch.nn.functional.l1_loss(out.prediction, batch.targets)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite smoke loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_PROFILE["gradient_clip_norm"])
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
    activity = parameter_activity_report(model)
    model.eval()
    with torch.no_grad():
        out = model(valid_batch)
        validation_mae = float(torch.nn.functional.l1_loss(out.prediction, valid_batch.targets, reduction="sum").item() / int(valid_batch.targets.numel()))
    epoch_row = {
        "epoch": 1,
        "train_graph_count": 32,
        "validation_graph_count": 16,
        "train_mae": sum(losses) / len(losses),
        "validation_mae": validation_mae,
        "learning_rate": TRAINING_PROFILE["learning_rate"],
        "epoch_wall_time_sec": time.perf_counter() - epoch_started,
        "peak_gpu_memory_bytes_or_null": None,
        "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "path_gate_values": "0.1",
        "cycle_gate_value": "0.1",
        "path_delta_norm": out.diagnostics.get("path_delta_norm_by_level", {}),
        "cycle_delta_norm": out.diagnostics.get("cycle_delta_norm", 0.0),
    }
    ckpt = checkpoint_payload(
        run_identity_payload=rid,
        model=model,
        optimizer=optimizer,
        epoch=1,
        best_validation_mae=validation_mae,
        best_epoch=1,
        epochs_without_improvement=0,
    )
    atomic_torch_save(ckpt_dir / "best.pt", ckpt)
    atomic_torch_save(ckpt_dir / "last.pt", ckpt)
    cache_after = verify_cache_digest_unchanged()
    completion = {
        "run_completion_schema_version": 1,
        "status": "ok",
        "scope": "bounded_cpu_smoke_nonpilot",
        "approved_as_pilot_observation": False,
        "variant": variant,
        "presentation_name": PRESENTATION_ALIASES[variant],
        "seed": seed,
        "validation_mae": validation_mae,
        "test_evaluated": False,
        "test_evaluation_count": 0,
        "cache_root_digest_before": cache_before,
        "cache_root_digest_after": cache_after,
        "parameter_activity": activity,
        "branch_activity": {
            "path_branch_active": variant in {"hop_gine_geodesic", "full_csgnn_geodesic_cc"} and bool(out.diagnostics.get("path_delta_norm_by_level")),
            "cycle_branch_active": variant in {"cc_witness_gine", "full_csgnn_geodesic_cc"} and float(out.diagnostics.get("cycle_delta_norm", 0.0)) > 0.0,
        },
    }
    atomic_write_json(run_dir / "run_config.json", {"model_profile": MODEL_PROFILE, "training_profile": TRAINING_PROFILE, "smoke_overrides": {"max_epochs": 1, "batch_size": 16, "max_train_batches": 2, "max_validation_batches": 1}})
    atomic_write_json(run_dir / "identity_manifest.json", rid)
    atomic_write_json(run_dir / "initialization_manifest.json", init_manifest)
    atomic_write_csv(run_dir / "epoch_history.csv", [epoch_row], list(epoch_row))
    atomic_write_json(run_dir / "best_checkpoint_manifest.json", {"best_checkpoint": str(ckpt_dir / "best.pt"), "best_validation_mae": validation_mae, "best_epoch": 1})
    atomic_write_json(run_dir / "test_result.json", {"descriptive_only": True, "test_evaluated": False, "test_evaluation_count": 0})
    atomic_write_json(run_dir / "cost_report.json", {"training_wall_time_sec": epoch_row["epoch_wall_time_sec"], "peak_cpu_rss_kb": epoch_row["peak_cpu_rss_kb"], "cache_build_cost_external": True})
    files = sorted(str(path.relative_to(run_dir)) for path in run_dir.glob("*") if path.is_file())
    atomic_write_json(run_dir / "run_file_inventory.json", {"files_before_completion": files})
    atomic_write_json(run_dir / "run_completion.json", completion)
    return completion


def cpu_smoke(args: argparse.Namespace) -> dict[str, Any]:
    if args.device != "cpu":
        raise ValueError("D.11G-A CPU smoke requires --device cpu")
    set_determinism(int(args.seed), cuda=False)
    cache_root = default_zinc_v4_cache_root()
    cache_before = verify_cache_digest_unchanged()
    schema = _schema()
    smoke_root = Path(args.result_root)
    checkpoint_root = Path(args.checkpoint_root)
    completions = [_run_one_smoke_variant(args, variant, schema, cache_root, smoke_root, checkpoint_root) for variant in PILOT_VARIANTS]
    cache_after = verify_cache_digest_unchanged()
    evidence = {
        "cpu_smoke_schema_version": 1,
        "scope": "bounded_cpu_smoke_nonpilot",
        "approved_as_pilot_observation": False,
        "variants": list(PILOT_VARIANTS),
        "seed": int(args.seed),
        "all_four_variants_complete": len(completions) == 4 and all(row["status"] == "ok" for row in completions),
        "cache_root_digest_before": cache_before,
        "cache_root_digest_after": cache_after,
        "cuda_invoked": False,
        "real_pilot_executed": False,
        "test_metric_recorded": False,
        "runs": completions,
    }
    atomic_write_json(smoke_root / "cpu_smoke_evidence.json", evidence)
    return evidence


def verify_run(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.result_root) / args.variant / f"seed_{int(args.seed)}"
    completion = json.loads((run_dir / "run_completion.json").read_text(encoding="utf-8"))
    if completion.get("status") != "ok":
        raise ValueError("run is not complete ok")
    return {"verify_run_passed": True, "run_dir": str(run_dir), "completion": completion, "training_executed": False}


def _validate_train_approval(args: argparse.Namespace) -> None:
    if not args.approval or not args.approval.exists():
        raise PermissionError("--train requires exact D.11G-B approval")
    approval = _load_yaml(args.approval)
    if approval.get("approval_status") != "approved_zinc_three_seed_pilot_only":
        raise PermissionError("approval status mismatch")
    if approval.get("gpu_pilot_execution_approved") is not True:
        raise PermissionError("GPU pilot execution is not approved")
    if args.device != approval.get("logical_device"):
        raise PermissionError("logical device mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or validate the locked D.11G ZINC pilot protocol.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--describe", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--cpu-smoke", action="store_true")
    modes.add_argument("--train", action="store_true")
    modes.add_argument("--verify-run", action="store_true")
    parser.add_argument("--protocol", type=Path, default=REPO_ROOT / "configs/csgnn_zinc_pilot_protocol_v1.yaml")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--variant", default="base_gine")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--result-root", type=Path, default=REPO_ROOT / "results/csgnn/zinc_pilot_v1/cpu_smoke")
    parser.add_argument("--checkpoint-root", type=Path, default=REPO_ROOT / "results/csgnn/zinc_pilot_v1/cpu_smoke_checkpoints")
    parser.add_argument("--log-root", type=Path, default=REPO_ROOT / "logs/zinc/pilot_v1_k4_r6")
    parser.add_argument("--json", action="store_true")
    args, unknown = parser.parse_known_args()
    if unknown:
        raise SystemExit(f"unknown or conflicting override arguments are forbidden: {' '.join(unknown)}")
    if args.describe:
        report = describe()
    elif args.preflight:
        report = preflight(args)
    elif args.cpu_smoke:
        report = cpu_smoke(args)
    elif args.verify_run:
        report = verify_run(args)
    else:
        _validate_train_approval(args)
        raise SystemExit("D.11G locks approval only; execute the real pilot in D.11H")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
