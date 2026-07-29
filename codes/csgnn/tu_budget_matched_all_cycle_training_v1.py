from __future__ import annotations

import csv
import itertools
import json
import math
import os
import random
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .tu_budget_matched_all_cycle_cache_v1 import (
    CONTROL_NAME,
    CONTROL_VARIANT,
    SELECTION_ALGORITHM,
    TUBudgetMatchedAllCycleError,
    audit_cache_stage,
    collate_budget_indices,
    load_budget_records,
    source_hashes,
    verify_frozen_inputs,
)
from .tu_cycle_pilot_v1 import canonical_json, sha256_file, sha256_payload
from .tu_stage1_cache_v1 import (
    REPO_ROOT,
    TUGraphV1,
    atomic_json,
    directory_bytes,
    load_cached_records,
    load_tu_graphs,
    peak_rss_mib,
    repo_path,
    write_once_or_identical,
)
from .tu_stage1_training_v1 import (
    PreparedBatchV1,
    TUTargetAccessProbeV1,
    _atomic_torch_save,
    accuracy_counts,
    audit_completed_run,
    batches,
    build_model,
    deterministic_epoch_order,
    load_split_artifact,
    move_prepared_batch,
    split_dataset,
    tracked_state,
    verify_cuda_environment,
)


class TUBudgetMatchedTrainingError(TUBudgetMatchedAllCycleError):
    pass


def record_cpu_gate(
    protocol: Mapping[str, Any],
    repair: Mapping[str, Any],
    effective: Mapping[str, Any],
    *,
    targeted_test_count: int,
    full_test_count: int,
) -> dict[str, Any]:
    if int(targeted_test_count) < 10:
        raise TUBudgetMatchedTrainingError(
            "targeted control test count is below gate"
        )
    if int(full_test_count) < 1289:
        raise TUBudgetMatchedTrainingError(
            "full regression test count is below inherited gate"
        )
    before = tracked_state()
    if not before["unstaged_diff_empty"] or not before["staged_diff_empty"]:
        raise TUBudgetMatchedTrainingError(
            "tracked worktree dirty at control CPU gate"
        )
    frozen = verify_frozen_inputs(protocol, repair, effective)
    receipt: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_cpu_gate",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "targeted_tests_passed": int(targeted_test_count),
        "full_tests_passed": int(full_test_count),
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "source_hashes": source_hashes(),
        "frozen_input_identities": frozen,
        "tracked_state": before,
        "cuda_invoked": False,
        "training_executed": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    root = repo_path(protocol["outputs"]["cpu_gate_root"])
    write_once_or_identical(root / "completion_receipt.json", receipt)
    audit: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_cpu_self_audit",
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(root / "completion_receipt.json"),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "source_hashes": source_hashes(),
        "tracked_worktree_mutated": False,
        "cuda_invoked": False,
        "training_executed": False,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "self_audit.json", audit)
    return audit


def verify_cpu_gate(
    protocol: Mapping[str, Any],
    repair: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    verify_frozen_inputs(protocol, repair, effective)
    root = repo_path(protocol["outputs"]["cpu_gate_root"])
    receipt_path = root / "completion_receipt.json"
    audit_path = root / "self_audit.json"
    if not receipt_path.is_file() or not audit_path.is_file():
        raise TUBudgetMatchedTrainingError(
            "control CPU gate artifacts absent"
        )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (
        receipt.get("status") != "complete"
        or receipt.get("RC") != 0
        or audit.get("status") != "valid"
        or audit.get("receipt_sha256") != sha256_file(receipt_path)
        or receipt.get("protocol_payload_sha256")
        != protocol["protocol_payload_sha256"]
        or receipt.get("source_hashes") != source_hashes()
        or audit.get("source_hashes") != source_hashes()
        or receipt.get("tracked_state") != tracked_state()
    ):
        raise TUBudgetMatchedTrainingError(
            "control CPU gate identity is stale or invalid"
        )
    return audit


def _prepare_dataset(
    protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
    dataset: str,
) -> tuple[
    list[TUGraphV1],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    graphs = load_tu_graphs(
        effective["datasets"]["root"],
        dataset,
        effective["datasets"]["expected_graph_counts"][dataset],
    )
    base_records = load_cached_records(
        effective["outputs"]["cache_root"],
        dataset=dataset,
        graphs=graphs,
        K=effective["structure"]["K"],
        R=effective["structure"]["R"],
    )
    budget_records = load_budget_records(
        protocol,
        effective,
        dataset=dataset,
        graphs=graphs,
        base_records=base_records,
    )
    split = split_dataset(load_split_artifact(effective), dataset)
    return graphs, base_records, budget_records, split


def _reference_run_root(
    effective: Mapping[str, Any],
    *,
    dataset: str,
    fold: int,
    seed: int,
) -> Path:
    return (
        repo_path(effective["outputs"]["training_root"])
        / "runs"
        / dataset
        / f"fold_{fold:02d}"
        / f"seed_{seed:02d}"
        / "CSGNN-Full"
    )


def _load_reference_full(
    effective: Mapping[str, Any],
    *,
    dataset: str,
    fold: int,
    seed: int,
) -> dict[str, Any]:
    root = _reference_run_root(
        effective, dataset=dataset, fold=fold, seed=seed
    )
    completion = audit_completed_run(root)
    metrics = json.loads(
        (root / "metrics.json").read_text(encoding="utf-8")
    )
    identity = json.loads(
        (root / "run_identity.json").read_text(encoding="utf-8")
    )
    initialization = json.loads(
        (root / "initialization_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    if (
        metrics["dataset"] != dataset
        or int(metrics["fold"]) != int(fold)
        or int(metrics["seed"]) != int(seed)
        or metrics["variant"] != "CSGNN-Full"
    ):
        raise TUBudgetMatchedTrainingError(
            "frozen Full-Chordless reference identity mismatch"
        )
    return {
        "root": str(root.relative_to(REPO_ROOT)),
        "completion": completion,
        "metrics": metrics,
        "identity": identity,
        "initialization": initialization,
        "completion_receipt_sha256": sha256_file(
            root / "completion_receipt.json"
        ),
    }


def _control_run_identity(
    protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
    *,
    scope: str,
    dataset: str,
    fold: int,
    seed: int,
    fold_split_sha256: str,
    base_cache_manifest_sha256: str,
    control_cache_manifest_sha256: str,
    reference_completion_identity_sha256: str,
    maximum_epochs: int,
    patience: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_run",
            "version": 1,
        },
        "scope": scope,
        "dataset": dataset,
        "fold": int(fold),
        "seed": int(seed),
        "variant": CONTROL_VARIANT,
        "comparison_variant": "CSGNN-Full",
        "core_variant": "full_csgnn_geodesic_cc",
        "fold_split_sha256": fold_split_sha256,
        "base_chordless_cache_manifest_sha256": (
            base_cache_manifest_sha256
        ),
        "control_cache_manifest_sha256": (
            control_cache_manifest_sha256
        ),
        "reference_full_completion_identity_sha256": (
            reference_completion_identity_sha256
        ),
        "protocol_payload_sha256": protocol[
            "protocol_payload_sha256"
        ],
        "base_protocol_payload_sha256": effective[
            "protocol_payload_sha256"
        ],
        "model": dict(effective["model"]),
        "optimization": {
            **dict(effective["optimization"]),
            "maximum_epochs": int(maximum_epochs),
            "early_stopping_patience": int(patience),
        },
        "structure": {
            "mode": "budget_matched_all_cycle",
            "selection_algorithm": SELECTION_ALGORITHM,
            "K": effective["structure"]["K"],
            "R": effective["structure"]["R"],
            "match_cycle_count_per_graph": True,
            "match_cycle_count_by_length_per_graph": False,
            "match_node_cycle_incidences_per_graph": False,
            "candidate_pool_stratified_by_length": True,
            "exact_all_cycle": False,
        },
        "automatic_retry": False,
        "automatic_resume": False,
        "seed_replacement": False,
    }
    payload["run_identity_sha256"] = sha256_payload(payload)
    return payload


def audit_control_run(run_root: Path) -> dict[str, Any]:
    required_names = (
        "run_identity.json",
        "initialization_manifest.json",
        "epoch_history.json",
        "best_checkpoint.pt",
        "checkpoint_freeze.json",
        "test_inference_started.json",
        "test_metrics.json",
        "metrics.json",
        "completion_receipt.json",
    )
    if not all((run_root / name).is_file() for name in required_names):
        raise TUBudgetMatchedTrainingError(
            f"incomplete control run cannot be reused: {run_root}"
        )
    completion = json.loads(
        (run_root / "completion_receipt.json").read_text(
            encoding="utf-8"
        )
    )
    if (
        completion.get("status") != "complete"
        or completion.get("RC") != 0
        or completion.get("test_evaluation_count") != 1
        or completion.get("test_access_before_checkpoint_freeze") is not False
        or completion.get("automatic_retry_triggered") is not False
        or completion.get("automatic_resume_triggered") is not False
        or completion.get("seed_replacement_triggered") is not False
    ):
        raise TUBudgetMatchedTrainingError(
            f"invalid control run completion: {run_root}"
        )
    for row in completion["artifacts"]:
        path = run_root / row["relative_path"]
        if not path.is_file() or sha256_file(path) != row["sha256"]:
            raise TUBudgetMatchedTrainingError(
                f"control run artifact mismatch: {path}"
            )
    return completion


def _evaluate(
    *,
    model: nn.Module,
    indices: Sequence[int],
    role: str,
    graphs: Sequence[TUGraphV1],
    base_records: Sequence[Mapping[str, Any]],
    budget_records: Sequence[Mapping[str, Any]],
    effective: Mapping[str, Any],
    device: torch.device,
    probe: TUTargetAccessProbeV1,
) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    started = time.perf_counter()
    with torch.no_grad():
        for chunk in batches(
            indices, effective["optimization"]["batch_size"]
        ):
            prepared = collate_budget_indices(
                indices=chunk,
                role=role,
                graphs=graphs,
                base_records=base_records,
                budget_records=budget_records,
                hidden_dim=effective["model"]["hidden_dim"],
                K=effective["structure"]["K"],
                R=effective["structure"]["R"],
                probe=probe,
            )
            prepared = move_prepared_batch(prepared, device)
            logits, _ = model(prepared)
            batch_correct, batch_total = accuracy_counts(
                logits, prepared.targets
            )
            correct += batch_correct
            total += batch_total
    if total == 0:
        raise TUBudgetMatchedTrainingError(
            f"{role}: empty evaluation result"
        )
    return correct / total, time.perf_counter() - started


def run_one(
    protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
    *,
    scope: str,
    dataset: str,
    fold_number: int,
    seed: int,
    graphs: Sequence[TUGraphV1],
    base_records: Sequence[Mapping[str, Any]],
    budget_records: Sequence[Mapping[str, Any]],
    split_row: Mapping[str, Any],
    maximum_epochs: int,
    patience: int,
    device: torch.device,
) -> dict[str, Any]:
    output_key = "smoke_root" if scope == "one_fold_smoke" else "training_root"
    run_root = (
        repo_path(protocol["outputs"][output_key])
        / "runs"
        / dataset
        / f"fold_{fold_number:02d}"
        / f"seed_{seed:02d}"
        / CONTROL_VARIANT
    )
    reference = _load_reference_full(
        effective,
        dataset=dataset,
        fold=fold_number,
        seed=seed,
    )
    base_manifest_path = (
        repo_path(effective["outputs"]["cache_root"])
        / dataset
        / "manifest.json"
    )
    control_manifest_path = (
        repo_path(protocol["outputs"]["cache_root"])
        / dataset
        / "manifest.json"
    )
    expected_identity = _control_run_identity(
        protocol,
        effective,
        scope=scope,
        dataset=dataset,
        fold=fold_number,
        seed=seed,
        fold_split_sha256=split_row["fold_split_sha256"],
        base_cache_manifest_sha256=sha256_file(base_manifest_path),
        control_cache_manifest_sha256=sha256_file(control_manifest_path),
        reference_completion_identity_sha256=reference["completion"][
            "completion_identity_sha256"
        ],
        maximum_epochs=maximum_epochs,
        patience=patience,
    )
    if run_root.exists():
        completion = audit_control_run(run_root)
        if (
            completion.get("run_identity_sha256")
            != expected_identity["run_identity_sha256"]
        ):
            raise TUBudgetMatchedTrainingError(
                f"existing control run identity mismatch: {run_root}"
            )
        return completion
    run_root.mkdir(parents=True, exist_ok=False)
    before = tracked_state()
    if not before["unstaged_diff_empty"] or not before["staged_diff_empty"]:
        raise TUBudgetMatchedTrainingError(
            "tracked worktree dirty before control run"
        )
    write_once_or_identical(
        run_root / "run_identity.json", expected_identity
    )
    model, initialization = build_model(
        effective,
        dataset=dataset,
        variant="CSGNN-Full",
        seed=seed,
    )
    if (
        initialization["initialization_identity_sha256"]
        != reference["initialization"][
            "initialization_identity_sha256"
        ]
    ):
        raise TUBudgetMatchedTrainingError(
            "control/reference initialization mismatch"
        )
    write_once_or_identical(
        run_root / "initialization_manifest.json", initialization
    )
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=effective["optimization"]["learning_rate"],
        weight_decay=effective["optimization"]["weight_decay"],
    )
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    if parameter_count != int(reference["metrics"]["parameter_count"]):
        raise TUBudgetMatchedTrainingError(
            "control/reference parameter count mismatch"
        )
    probe = TUTargetAccessProbeV1()
    checkpoint_path = run_root / "best_checkpoint.pt"
    history: list[dict[str, Any]] = []
    best_validation = -math.inf
    best_epoch = 0
    stale = 0
    epoch_times: list[float] = []
    validation_times: list[float] = []
    training_started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, int(maximum_epochs) + 1):
        epoch_started = time.perf_counter()
        order = deterministic_epoch_order(
            split_row["train_indices"],
            dataset=dataset,
            fold=fold_number,
            seed=seed,
            epoch=epoch,
        )
        model.train()
        total_loss = 0.0
        total_graphs = 0
        for chunk in batches(
            order, effective["optimization"]["batch_size"]
        ):
            prepared = collate_budget_indices(
                indices=chunk,
                role="train",
                graphs=graphs,
                base_records=base_records,
                budget_records=budget_records,
                hidden_dim=effective["model"]["hidden_dim"],
                K=effective["structure"]["K"],
                R=effective["structure"]["R"],
                probe=probe,
            )
            prepared = move_prepared_batch(prepared, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(prepared)
            loss = nn.functional.cross_entropy(
                logits, prepared.targets
            )
            if not bool(torch.isfinite(loss)):
                raise TUBudgetMatchedTrainingError(
                    f"{expected_identity['run_identity_sha256']}: "
                    "NaN/Inf loss"
                )
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all()
                ):
                    raise TUBudgetMatchedTrainingError(
                        f"{expected_identity['run_identity_sha256']}: "
                        "NaN/Inf gradient"
                    )
            nn.utils.clip_grad_norm_(
                model.parameters(),
                effective["optimization"]["gradient_clip_norm"],
            )
            optimizer.step()
            graph_count = int(prepared.targets.numel())
            total_loss += (
                float(loss.detach().cpu().item()) * graph_count
            )
            total_graphs += graph_count
        validation_accuracy, validation_seconds = _evaluate(
            model=model,
            indices=split_row["validation_indices"],
            role="validation",
            graphs=graphs,
            base_records=base_records,
            budget_records=budget_records,
            effective=effective,
            device=device,
            probe=probe,
        )
        if not math.isfinite(validation_accuracy):
            raise TUBudgetMatchedTrainingError(
                "non-finite validation metric"
            )
        epoch_seconds = time.perf_counter() - epoch_started
        epoch_times.append(epoch_seconds)
        validation_times.append(validation_seconds)
        improved = validation_accuracy > best_validation
        if improved:
            best_validation = validation_accuracy
            best_epoch = epoch
            stale = 0
            _atomic_torch_save(
                checkpoint_path,
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_accuracy": validation_accuracy,
                    "run_identity_sha256": expected_identity[
                        "run_identity_sha256"
                    ],
                },
            )
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(total_graphs, 1),
                "validation_accuracy": validation_accuracy,
                "validation_seconds": validation_seconds,
                "epoch_seconds": epoch_seconds,
                "checkpoint_improved": improved,
                "test_metric_read": False,
            }
        )
        atomic_json(run_root / "epoch_history.json", history)
        if stale >= int(patience):
            break
    if not checkpoint_path.is_file() or best_epoch <= 0:
        raise TUBudgetMatchedTrainingError(
            "control best checkpoint was not produced"
        )
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    if (
        checkpoint.get("run_identity_sha256")
        != expected_identity["run_identity_sha256"]
    ):
        raise TUBudgetMatchedTrainingError(
            "control checkpoint identity mismatch"
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    freeze: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_checkpoint_freeze",
            "version": 1,
        },
        "run_identity_sha256": expected_identity[
            "run_identity_sha256"
        ],
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "selection_inputs": ["validation_accuracy"],
        "test_metric_used_for_selection": False,
        "test_target_access_count_before_freeze": probe.counts["test"],
    }
    freeze["checkpoint_freeze_identity_sha256"] = sha256_payload(
        freeze
    )
    write_once_or_identical(run_root / "checkpoint_freeze.json", freeze)
    probe.freeze_checkpoint()
    write_once_or_identical(
        run_root / "test_inference_started.json",
        {
            "schema": {
                "name": (
                    "csgnn_tu_budget_matched_all_cycle_test_inference_start"
                ),
                "version": 1,
            },
            "run_identity_sha256": expected_identity[
                "run_identity_sha256"
            ],
            "checkpoint_freeze_identity_sha256": freeze[
                "checkpoint_freeze_identity_sha256"
            ],
            "automatic_resume_allowed": False,
        },
    )
    probe.start_test_inference()
    test_accuracy, test_seconds = _evaluate(
        model=model,
        indices=split_row["test_indices"],
        role="test",
        graphs=graphs,
        base_records=base_records,
        budget_records=budget_records,
        effective=effective,
        device=device,
        probe=probe,
    )
    test_metrics: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_test_metrics",
            "version": 1,
        },
        "run_identity_sha256": expected_identity[
            "run_identity_sha256"
        ],
        "test_accuracy": test_accuracy,
        "test_inference_seconds": test_seconds,
        "test_graph_count": len(split_row["test_indices"]),
        "test_evaluation_count": 1,
    }
    test_metrics["test_metrics_identity_sha256"] = sha256_payload(
        test_metrics
    )
    write_once_or_identical(
        run_root / "test_metrics.json", test_metrics
    )
    training_seconds = time.perf_counter() - training_started
    metrics: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_run_metrics",
            "version": 1,
        },
        "run_identity_sha256": expected_identity[
            "run_identity_sha256"
        ],
        "dataset": dataset,
        "fold": fold_number,
        "seed": seed,
        "variant": CONTROL_VARIANT,
        "comparison_variant": "CSGNN-Full",
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_accuracy": best_validation,
        "test_accuracy": test_accuracy,
        "parameter_count": parameter_count,
        "mean_epoch_seconds": statistics.fmean(epoch_times),
        "mean_warm_epoch_seconds": statistics.fmean(
            epoch_times[1:] if len(epoch_times) > 1 else epoch_times
        ),
        "total_training_seconds": training_seconds,
        "total_validation_seconds": sum(validation_times),
        "test_inference_seconds": test_seconds,
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            if device.type == "cuda"
            else 0.0
        ),
        "peak_host_rss_mib": peak_rss_mib(),
        "cache_reuse_count": 1,
        "target_access_audit": probe.to_dict(),
        "status": "complete",
    }
    for key in (
        "best_validation_accuracy",
        "test_accuracy",
        "mean_epoch_seconds",
        "total_training_seconds",
    ):
        if not math.isfinite(float(metrics[key])):
            raise TUBudgetMatchedTrainingError(
                f"control run produced non-finite metric: {key}"
            )
    metrics["metrics_identity_sha256"] = sha256_payload(metrics)
    write_once_or_identical(run_root / "metrics.json", metrics)
    after = tracked_state()
    if after != before:
        raise TUBudgetMatchedTrainingError(
            "unexpected tracked-worktree mutation during control training"
        )
    artifact_names = (
        "run_identity.json",
        "initialization_manifest.json",
        "epoch_history.json",
        "best_checkpoint.pt",
        "checkpoint_freeze.json",
        "test_inference_started.json",
        "test_metrics.json",
        "metrics.json",
    )
    completion: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_run_completion",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "run_identity_sha256": expected_identity[
            "run_identity_sha256"
        ],
        "metrics_identity_sha256": metrics[
            "metrics_identity_sha256"
        ],
        "test_evaluation_count": (
            probe.test_inference_invocation_count
        ),
        "test_access_before_checkpoint_freeze": (
            probe.test_access_before_checkpoint_freeze
        ),
        "automatic_retry_triggered": False,
        "automatic_resume_triggered": False,
        "seed_replacement_triggered": False,
        "tracked_state_before": before,
        "tracked_state_after": after,
        "exact_all_preprocessing_resumed": False,
        "artifacts": [
            {
                "relative_path": name,
                "sha256": sha256_file(run_root / name),
            }
            for name in artifact_names
        ],
    }
    completion["completion_identity_sha256"] = sha256_payload(
        completion
    )
    write_once_or_identical(
        run_root / "completion_receipt.json", completion
    )
    return completion


def gpu_smoke_stage(
    protocol: Mapping[str, Any],
    repair: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    before = tracked_state()
    verify_cpu_gate(protocol, repair, effective)
    cache_audit = audit_cache_stage(protocol, repair, effective)
    hardware = verify_cuda_environment(effective)
    device = torch.device(effective["hardware"]["logical_device"])
    dataset = protocol["smoke"]["dataset"]
    graphs, base_records, budget_records, split = _prepare_dataset(
        protocol, effective, dataset
    )
    fold_number = int(protocol["smoke"]["fold"])
    seed = int(protocol["smoke"]["seed"])
    indices = split["folds"][fold_number]["train_indices"][
        : int(protocol["smoke"]["one_batch_graphs"])
    ]
    reference = _load_reference_full(
        effective,
        dataset=dataset,
        fold=fold_number,
        seed=seed,
    )
    model, initialization = build_model(
        effective,
        dataset=dataset,
        variant="CSGNN-Full",
        seed=seed,
    )
    if (
        initialization["initialization_identity_sha256"]
        != reference["initialization"][
            "initialization_identity_sha256"
        ]
    ):
        raise TUBudgetMatchedTrainingError(
            "GPU smoke initialization mismatch"
        )
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=effective["optimization"]["learning_rate"],
        weight_decay=effective["optimization"]["weight_decay"],
    )
    probe = TUTargetAccessProbeV1()
    prepared = collate_budget_indices(
        indices=indices,
        role="train",
        graphs=graphs,
        base_records=base_records,
        budget_records=budget_records,
        hidden_dim=effective["model"]["hidden_dim"],
        K=effective["structure"]["K"],
        R=effective["structure"]["R"],
        probe=probe,
    )
    selected_chorded = sum(
        int(budget_records[index]["statistics"][
            "selected_chorded_cycles"
        ])
        for index in indices
    )
    prepared = move_prepared_batch(prepared, device)
    optimizer.zero_grad(set_to_none=True)
    logits, diagnostics = model(prepared, diagnostic_level="summary")
    loss = nn.functional.cross_entropy(logits, prepared.targets)
    if not bool(torch.isfinite(loss)):
        raise TUBudgetMatchedTrainingError(
            "GPU smoke produced non-finite loss"
        )
    loss.backward()
    gradient_elements = 0
    for parameter in model.parameters():
        if parameter.grad is not None:
            if not bool(torch.isfinite(parameter.grad).all()):
                raise TUBudgetMatchedTrainingError(
                    "GPU smoke produced non-finite gradient"
                )
            gradient_elements += int(parameter.numel())
    if gradient_elements == 0:
        raise TUBudgetMatchedTrainingError(
            "GPU smoke produced no gradients"
        )
    optimizer.step()
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    if parameter_count != int(reference["metrics"]["parameter_count"]):
        raise TUBudgetMatchedTrainingError(
            "GPU smoke parameter count mismatch"
        )
    after = tracked_state()
    if after != before:
        raise TUBudgetMatchedTrainingError(
            "unexpected tracked-worktree mutation during GPU smoke"
        )
    receipt: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_gpu_smoke",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "dataset": dataset,
        "fold": fold_number,
        "seed": seed,
        "graph_indices": indices,
        "loss": float(loss.detach().cpu().item()),
        "logits_shape": list(logits.shape),
        "parameter_count": parameter_count,
        "reference_parameter_count": reference["metrics"][
            "parameter_count"
        ],
        "gradient_parameter_elements": gradient_elements,
        "cycle_tokens": diagnostics.get("num_cycle_tokens", 0),
        "cycle_incidences": diagnostics.get(
            "num_cycle_incidences", 0
        ),
        "selected_chorded_cycles_in_batch": selected_chorded,
        "finite_loss": True,
        "finite_gradients": True,
        "initialization_matches_full_chordless": True,
        "hardware": hardware,
        "cache_audit": cache_audit,
        "test_target_access_count": 0,
        "tracked_state_before": before,
        "tracked_state_after": after,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    root = repo_path(protocol["outputs"]["smoke_root"])
    write_once_or_identical(root / "gpu_smoke_receipt.json", receipt)
    audit: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_gpu_smoke_audit",
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(root / "gpu_smoke_receipt.json"),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "finite_loss_and_gradients": True,
        "parameter_and_initialization_match": True,
        "contains_selected_chorded_cycle": selected_chorded > 0,
        "test_target_accessed": False,
        "tracked_worktree_mutated": False,
        "automatic_continuation_allowed": True,
    }
    if not audit["contains_selected_chorded_cycle"]:
        raise TUBudgetMatchedTrainingError(
            "GPU smoke batch contains no selected chorded cycle"
        )
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "gpu_smoke_self_audit.json", audit)
    return audit


def one_fold_smoke_stage(
    protocol: Mapping[str, Any],
    repair: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    before = tracked_state()
    root = repo_path(protocol["outputs"]["smoke_root"])
    gpu_audit_path = root / "gpu_smoke_self_audit.json"
    if not gpu_audit_path.is_file():
        raise TUBudgetMatchedTrainingError(
            "GPU smoke audit absent"
        )
    gpu_audit = json.loads(
        gpu_audit_path.read_text(encoding="utf-8")
    )
    if gpu_audit.get("status") != "valid":
        raise TUBudgetMatchedTrainingError(
            "GPU smoke audit invalid"
        )
    hardware = verify_cuda_environment(effective)
    device = torch.device(effective["hardware"]["logical_device"])
    fold_number = int(protocol["smoke"]["fold"])
    seed = int(protocol["smoke"]["seed"])
    results: list[dict[str, Any]] = []
    for dataset in protocol["matrix"]["datasets"]:
        graphs, base_records, budget_records, split = _prepare_dataset(
            protocol, effective, dataset
        )
        completion = run_one(
            protocol,
            effective,
            scope="one_fold_smoke",
            dataset=dataset,
            fold_number=fold_number,
            seed=seed,
            graphs=graphs,
            base_records=base_records,
            budget_records=budget_records,
            split_row=split["folds"][fold_number],
            maximum_epochs=protocol["smoke"][
                "one_fold_maximum_epochs"
            ],
            patience=protocol["smoke"]["one_fold_patience"],
            device=device,
        )
        run_root = (
            root
            / "runs"
            / dataset
            / f"fold_{fold_number:02d}"
            / f"seed_{seed:02d}"
            / CONTROL_VARIANT
        )
        metrics = json.loads(
            (run_root / "metrics.json").read_text(encoding="utf-8")
        )
        results.append(
            {
                "dataset": dataset,
                "completion_identity_sha256": completion[
                    "completion_identity_sha256"
                ],
                "metrics": metrics,
            }
        )
    after = tracked_state()
    if after != before:
        raise TUBudgetMatchedTrainingError(
            "unexpected tracked-worktree mutation during one-fold smoke"
        )
    test_leakage = any(
        row["metrics"]["target_access_audit"][
            "test_access_before_checkpoint_freeze"
        ]
        for row in results
    )
    test_once = all(
        row["metrics"]["target_access_audit"][
            "test_inference_invocation_count"
        ]
        == 1
        for row in results
    )
    if test_leakage or not test_once:
        raise TUBudgetMatchedTrainingError(
            "one-fold smoke test-leakage/test-once audit failed"
        )
    projected_seconds = sum(
        row["metrics"]["mean_warm_epoch_seconds"]
        * effective["optimization"]["maximum_epochs"]
        * len(protocol["matrix"]["outer_folds"])
        * len(protocol["matrix"]["initialization_seeds"])
        for row in results
    )
    receipt: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_one_fold_smoke",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "fold": fold_number,
        "seed": seed,
        "results": results,
        "hardware": hardware,
        "projected_full_training_wall_hours": (
            projected_seconds / 3600.0
        ),
        "test_leakage_detected": False,
        "all_test_evaluation_counts_one": True,
        "tracked_state_before": before,
        "tracked_state_after": after,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    write_once_or_identical(
        root / "one_fold_smoke_receipt.json", receipt
    )
    audit: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_one_fold_audit",
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(
            root / "one_fold_smoke_receipt.json"
        ),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "test_leakage_detected": False,
        "all_test_evaluation_counts_one": True,
        "tracked_worktree_mutated": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(
        root / "one_fold_smoke_self_audit.json", audit
    )
    return audit


def full_training_stage(
    protocol: Mapping[str, Any],
    repair: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    before = tracked_state()
    frozen = verify_frozen_inputs(protocol, repair, effective)
    audit_cache_stage(protocol, repair, effective)
    hardware = verify_cuda_environment(effective)
    smoke_root = repo_path(protocol["outputs"]["smoke_root"])
    smoke_path = smoke_root / "one_fold_smoke_self_audit.json"
    if not smoke_path.is_file():
        raise TUBudgetMatchedTrainingError(
            "one-fold smoke self-audit absent"
        )
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    if (
        smoke.get("status") != "valid"
        or smoke.get("test_leakage_detected") is not False
        or smoke.get("all_test_evaluation_counts_one") is not True
    ):
        raise TUBudgetMatchedTrainingError(
            "one-fold smoke self-audit blocks full training"
        )
    device = torch.device(effective["hardware"]["logical_device"])
    completions: list[dict[str, Any]] = []
    for dataset in protocol["matrix"]["datasets"]:
        graphs, base_records, budget_records, split = _prepare_dataset(
            protocol, effective, dataset
        )
        for fold_number in protocol["matrix"]["outer_folds"]:
            for seed in protocol["matrix"]["initialization_seeds"]:
                completion = run_one(
                    protocol,
                    effective,
                    scope="full",
                    dataset=dataset,
                    fold_number=int(fold_number),
                    seed=int(seed),
                    graphs=graphs,
                    base_records=base_records,
                    budget_records=budget_records,
                    split_row=split["folds"][int(fold_number)],
                    maximum_epochs=effective["optimization"][
                        "maximum_epochs"
                    ],
                    patience=effective["optimization"][
                        "early_stopping_patience"
                    ],
                    device=device,
                )
                completions.append(completion)
    expected = (
        len(protocol["matrix"]["datasets"])
        * len(protocol["matrix"]["outer_folds"])
        * len(protocol["matrix"]["initialization_seeds"])
    )
    if len(completions) != expected:
        raise TUBudgetMatchedTrainingError(
            "control full matrix completion count mismatch"
        )
    after = tracked_state()
    if after != before:
        raise TUBudgetMatchedTrainingError(
            "unexpected tracked-worktree mutation during full control matrix"
        )
    if any(
        row["test_access_before_checkpoint_freeze"] for row in completions
    ):
        raise TUBudgetMatchedTrainingError(
            "control full matrix test leakage"
        )
    if not all(
        row["test_evaluation_count"] == 1 for row in completions
    ):
        raise TUBudgetMatchedTrainingError(
            "control full matrix test-once failure"
        )
    root = repo_path(protocol["outputs"]["training_root"])
    receipt: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_full_training",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "datasets": protocol["matrix"]["datasets"],
        "folds": protocol["matrix"]["outer_folds"],
        "seeds": protocol["matrix"]["initialization_seeds"],
        "variants": [CONTROL_VARIANT],
        "completed_runs": len(completions),
        "expected_runs": expected,
        "completion_identities_sha256": sha256_payload(
            sorted(
                row["completion_identity_sha256"]
                for row in completions
            )
        ),
        "frozen_input_identities": frozen,
        "hardware": hardware,
        "test_leakage_detected": False,
        "all_test_evaluation_counts_one": True,
        "automatic_retry_triggered": False,
        "automatic_resume_triggered": False,
        "seed_replacement_triggered": False,
        "tracked_state_before": before,
        "tracked_state_after": after,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    write_once_or_identical(root / "completion_receipt.json", receipt)
    audit: dict[str, Any] = {
        "schema": {
            "name": (
                "csgnn_tu_budget_matched_all_cycle_full_training_audit"
            ),
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(
            root / "completion_receipt.json"
        ),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "completed_runs": expected,
        "paired_with_frozen_full_chordless": True,
        "test_leakage_detected": False,
        "all_test_evaluation_counts_one": True,
        "tracked_worktree_mutated": False,
        "automatic_continuation_allowed": True,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "self_audit.json", audit)
    return audit


def _collect_control_rows(
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    root = repo_path(protocol["outputs"]["training_root"]) / "runs"
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(root.rglob("metrics.json")):
        run_root = metrics_path.parent
        completion = audit_control_run(run_root)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        identity = json.loads(
            (run_root / "run_identity.json").read_text(encoding="utf-8")
        )
        rows.append(
            {
                **metrics,
                "fold_split_sha256": identity["fold_split_sha256"],
                "control_cache_manifest_sha256": identity[
                    "control_cache_manifest_sha256"
                ],
                "completion_identity_sha256": completion[
                    "completion_identity_sha256"
                ],
                "RC": completion["RC"],
                "completion_state": completion["status"],
                "test_evaluation_count": completion[
                    "test_evaluation_count"
                ],
            }
        )
    return rows


def _collect_reference_rows(
    protocol: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset in protocol["matrix"]["datasets"]:
        for fold in protocol["matrix"]["outer_folds"]:
            for seed in protocol["matrix"]["initialization_seeds"]:
                reference = _load_reference_full(
                    effective,
                    dataset=dataset,
                    fold=int(fold),
                    seed=int(seed),
                )
                rows.append(
                    {
                        **reference["metrics"],
                        "completion_identity_sha256": reference[
                            "completion"
                        ]["completion_identity_sha256"],
                        "RC": reference["completion"]["RC"],
                        "completion_state": reference["completion"][
                            "status"
                        ],
                        "test_evaluation_count": reference[
                            "completion"
                        ]["test_evaluation_count"],
                    }
                )
    return rows


def _sample_std(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _bootstrap_ci(
    values: Sequence[float],
    *,
    seed_text: str,
    replicates: int = 10000,
) -> list[float]:
    rng = random.Random(
        int.from_bytes(seed_text.encode("utf-8"), "little")
        % (2**63 - 1)
    )
    boot = []
    for _ in range(replicates):
        sample = [values[rng.randrange(len(values))] for _ in values]
        boot.append(statistics.fmean(sample))
    boot.sort()
    return [
        boot[int(0.025 * (replicates - 1))],
        boot[int(0.975 * (replicates - 1))],
    ]


def _exact_sign_flip(values: Sequence[float]) -> float:
    observed = abs(statistics.fmean(values))
    extreme = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(
            statistics.fmean(
                [
                    value * sign
                    for value, sign in zip(values, signs)
                ]
            )
        )
        total += 1
        if statistic >= observed - 1e-15:
            extreme += 1
    return extreme / total


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        with open(
            temporary, "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: (
                            canonical_json(row[key])
                            if isinstance(row.get(key), (dict, list))
                            else row.get(key, "")
                        )
                        for key in fieldnames
                    }
                )
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def aggregate_stage(
    protocol: Mapping[str, Any],
    repair: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> dict[str, Any]:
    before = tracked_state()
    verify_frozen_inputs(protocol, repair, effective)
    cache_audit = audit_cache_stage(protocol, repair, effective)
    training_root = repo_path(protocol["outputs"]["training_root"])
    completion_path = training_root / "completion_receipt.json"
    audit_path = training_root / "self_audit.json"
    if not completion_path.is_file() or not audit_path.is_file():
        raise TUBudgetMatchedTrainingError(
            "control full-training receipt absent"
        )
    training_completion = json.loads(
        completion_path.read_text(encoding="utf-8")
    )
    training_audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )
    if (
        training_completion.get("status") != "complete"
        or training_completion.get("RC") != 0
        or training_audit.get("status") != "valid"
        or training_audit.get("receipt_sha256")
        != sha256_file(completion_path)
    ):
        raise TUBudgetMatchedTrainingError(
            "control full-training receipt invalid"
        )
    control_rows = _collect_control_rows(protocol)
    reference_rows = _collect_reference_rows(protocol, effective)
    expected = (
        len(protocol["matrix"]["datasets"])
        * len(protocol["matrix"]["outer_folds"])
        * len(protocol["matrix"]["initialization_seeds"])
    )
    if len(control_rows) != expected or len(reference_rows) != expected:
        raise TUBudgetMatchedTrainingError(
            "aggregation run-count mismatch"
        )
    by_key_control = {
        (row["dataset"], int(row["fold"]), int(row["seed"])): row
        for row in control_rows
    }
    by_key_reference = {
        (row["dataset"], int(row["fold"]), int(row["seed"])): row
        for row in reference_rows
    }
    if set(by_key_control) != set(by_key_reference):
        raise TUBudgetMatchedTrainingError(
            "paired control/reference key mismatch"
        )
    inventory_rows = [
        {
            "dataset": row["dataset"],
            "fold": row["fold"],
            "seed": row["seed"],
            "variant": row["variant"],
            "fold_split_sha256": row["fold_split_sha256"],
            "control_cache_manifest_sha256": row[
                "control_cache_manifest_sha256"
            ],
            "completion_identity_sha256": row[
                "completion_identity_sha256"
            ],
            "RC": row["RC"],
            "completion_state": row["completion_state"],
            "best_epoch": row["best_epoch"],
            "test_evaluation_count": row["test_evaluation_count"],
        }
        for row in control_rows
    ]
    per_run_rows = [
        {
            key: row[key]
            for key in (
                "dataset",
                "fold",
                "seed",
                "variant",
                "best_validation_accuracy",
                "test_accuracy",
                "parameter_count",
                "best_epoch",
                "epochs_completed",
                "mean_epoch_seconds",
                "mean_warm_epoch_seconds",
                "total_training_seconds",
                "total_validation_seconds",
                "test_inference_seconds",
                "peak_gpu_memory_mib",
                "peak_host_rss_mib",
                "status",
            )
        }
        for row in control_rows
    ]
    absolute_rows: list[dict[str, Any]] = []
    for dataset in protocol["matrix"]["datasets"]:
        for variant, rows in (
            (
                "CSGNN-Full-Chordless",
                [
                    row
                    for row in reference_rows
                    if row["dataset"] == dataset
                ],
            ),
            (
                CONTROL_VARIANT,
                [
                    row
                    for row in control_rows
                    if row["dataset"] == dataset
                ],
            ),
        ):
            test_values = [float(row["test_accuracy"]) for row in rows]
            validation_values = [
                float(row["best_validation_accuracy"]) for row in rows
            ]
            absolute_rows.append(
                {
                    "dataset": dataset,
                    "variant": variant,
                    "completed_runs": len(rows),
                    "test_accuracy_mean": statistics.fmean(test_values),
                    "test_accuracy_std": _sample_std(test_values),
                    "validation_accuracy_mean": statistics.fmean(
                        validation_values
                    ),
                    "validation_accuracy_std": _sample_std(
                        validation_values
                    ),
                    "parameter_count": int(rows[0]["parameter_count"]),
                    "mean_best_epoch": statistics.fmean(
                        [float(row["best_epoch"]) for row in rows]
                    ),
                    "mean_warm_epoch_seconds": statistics.fmean(
                        [
                            float(row["mean_warm_epoch_seconds"])
                            for row in rows
                        ]
                    ),
                    "mean_peak_gpu_memory_mib": statistics.fmean(
                        [
                            float(row["peak_gpu_memory_mib"])
                            for row in rows
                        ]
                    ),
                }
            )
    paired: dict[str, Any] = {}
    for dataset in protocol["matrix"]["datasets"]:
        values: list[float] = []
        fold_rows: list[dict[str, Any]] = []
        for fold in protocol["matrix"]["outer_folds"]:
            seed_deltas = []
            for seed in protocol["matrix"]["initialization_seeds"]:
                key = (dataset, int(fold), int(seed))
                seed_deltas.append(
                    float(by_key_control[key]["test_accuracy"])
                    - float(by_key_reference[key]["test_accuracy"])
                )
            delta = statistics.fmean(seed_deltas)
            values.append(delta)
            fold_rows.append(
                {
                    "fold": int(fold),
                    "seed_mean_accuracy_budget_all_minus_chordless": (
                        delta
                    ),
                    "seed_deltas": seed_deltas,
                }
            )
        paired[dataset] = {
            "comparison": (
                "Budget-Matched All-Cycle minus Full-Chordless"
            ),
            "positive_gain_means": (
                "Budget-Matched All-Cycle has higher accuracy"
            ),
            "fold_level_differences": fold_rows,
            "mean_paired_difference": statistics.fmean(values),
            "median_paired_difference": statistics.median(values),
            "standard_deviation": _sample_std(values),
            "budget_all_winning_folds": sum(value > 0 for value in values),
            "chordless_winning_folds": sum(value < 0 for value in values),
            "tied_folds": sum(value == 0 for value in values),
            "cluster_bootstrap_95_ci": _bootstrap_ci(
                values,
                seed_text=f"{dataset}|budget_all_vs_chordless|v1",
            ),
            "fold_level_exact_sign_flip_pvalue": _exact_sign_flip(
                values
            ),
        }
    cost: dict[str, Any] = {}
    for dataset in protocol["matrix"]["datasets"]:
        manifest = json.loads(
            (
                repo_path(protocol["outputs"]["cache_root"])
                / dataset
                / "manifest.json"
            ).read_text(encoding="utf-8")
        )
        totals = manifest["support_totals"]
        control_dataset_rows = [
            row for row in control_rows if row["dataset"] == dataset
        ]
        reference_dataset_rows = [
            row for row in reference_rows if row["dataset"] == dataset
        ]
        cost[dataset] = {
            "cycle_occurrences_chordless": totals[
                "target_cycle_occurrences"
            ],
            "cycle_occurrences_budget_matched_all": totals[
                "selected_cycle_occurrences"
            ],
            "node_cycle_incidences_chordless": totals[
                "target_node_cycle_incidences"
            ],
            "node_cycle_incidences_budget_matched_all": totals[
                "selected_node_cycle_incidences"
            ],
            "selected_chorded_cycles": totals[
                "selected_chorded_cycles"
            ],
            "selected_chordless_cycles": totals[
                "selected_chordless_cycles"
            ],
            "selected_overlap_with_chordless": totals[
                "selected_overlap_with_chordless"
            ],
            "candidate_unique_cycles": totals[
                "candidate_unique_cycles"
            ],
            "candidate_chorded_cycles": totals[
                "candidate_chorded_cycles"
            ],
            "control_compile_wall_seconds": manifest[
                "compile_wall_seconds"
            ],
            "control_cache_bytes": directory_bytes(
                repo_path(protocol["outputs"]["cache_root"])
                / dataset
            ),
            "budget_all_mean_warm_epoch_seconds": statistics.fmean(
                [
                    float(row["mean_warm_epoch_seconds"])
                    for row in control_dataset_rows
                ]
            ),
            "chordless_mean_warm_epoch_seconds": statistics.fmean(
                [
                    float(row["mean_warm_epoch_seconds"])
                    for row in reference_dataset_rows
                ]
            ),
            "budget_all_mean_peak_gpu_memory_mib": statistics.fmean(
                [
                    float(row["peak_gpu_memory_mib"])
                    for row in control_dataset_rows
                ]
            ),
            "chordless_mean_peak_gpu_memory_mib": statistics.fmean(
                [
                    float(row["peak_gpu_memory_mib"])
                    for row in reference_dataset_rows
                ]
            ),
        }
    _write_csv(
        repo_path(protocol["outputs"]["run_inventory"]),
        tuple(inventory_rows[0]),
        inventory_rows,
    )
    _write_csv(
        repo_path(protocol["outputs"]["per_run_metrics"]),
        tuple(per_run_rows[0]),
        per_run_rows,
    )
    _write_csv(
        repo_path(protocol["outputs"]["absolute_statistics"]),
        tuple(absolute_rows[0]),
        absolute_rows,
    )
    write_once_or_identical(
        repo_path(protocol["outputs"]["paired_statistics"]), paired
    )
    write_once_or_identical(
        repo_path(protocol["outputs"]["cost_statistics"]), cost
    )
    paper: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_paper_results",
            "version": 1,
        },
        "control_name": CONTROL_NAME,
        "comparison": (
            "Full-Chordless versus Budget-Matched All-Cycle"
        ),
        "not_exact_all_cycle": True,
        "absolute_statistics": absolute_rows,
        "paired_statistics": paired,
        "cost_statistics": cost,
        "cache_audit_identities": {
            dataset: row["audit_identity_sha256"]
            for dataset, row in cache_audit["dataset_audits"].items()
        },
        "training_completion_identity_sha256": training_completion[
            "completion_identity_sha256"
        ],
        "exact_all_preprocessing_resumed": False,
    }
    paper["paper_results_identity_sha256"] = sha256_payload(paper)
    write_once_or_identical(
        repo_path(protocol["outputs"]["paper_results"]), paper
    )
    macros: list[str] = [
        "% Auto-generated Budget-Matched All-Cycle TUD results."
    ]
    for dataset, prefix in (
        ("IMDB-BINARY", "IMDBB"),
        ("IMDB-MULTI", "IMDBM"),
    ):
        row = paired[dataset]
        macros.append(
            "\\newcommand{\\TU"
            + prefix
            + "BudgetAllMinusChordless}{"
            + f"{100.0 * row['mean_paired_difference']:.2f}"
            + "}"
        )
        macros.append(
            "\\newcommand{\\TU"
            + prefix
            + "BudgetAllWins}{"
            + str(row["budget_all_winning_folds"])
            + "}"
        )
    macros_path = repo_path(protocol["outputs"]["paper_macros"])
    macros_path.parent.mkdir(parents=True, exist_ok=True)
    macro_text = "\n".join(macros) + "\n"
    if macros_path.exists():
        if macros_path.read_text(encoding="utf-8") != macro_text:
            raise TUBudgetMatchedTrainingError(
                "refusing to overwrite non-identical paper macros"
            )
    else:
        macros_path.write_text(macro_text, encoding="utf-8")
    after = tracked_state()
    if after != before:
        raise TUBudgetMatchedTrainingError(
            "unexpected tracked-worktree mutation during aggregation"
        )
    root = repo_path(protocol["outputs"]["aggregation_root"])
    receipt: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_budget_matched_all_cycle_aggregation",
            "version": 1,
        },
        "status": "complete",
        "RC": 0,
        "control_runs": len(control_rows),
        "reference_runs": len(reference_rows),
        "outputs": [
            {
                "path": path,
                "sha256": sha256_file(repo_path(path)),
            }
            for path in (
                protocol["outputs"]["run_inventory"],
                protocol["outputs"]["per_run_metrics"],
                protocol["outputs"]["absolute_statistics"],
                protocol["outputs"]["paired_statistics"],
                protocol["outputs"]["cost_statistics"],
                protocol["outputs"]["paper_results"],
                protocol["outputs"]["paper_macros"],
            )
        ],
        "tracked_state_before": before,
        "tracked_state_after": after,
        "exact_all_preprocessing_resumed": False,
        "automatic_continuation_allowed": True,
    }
    receipt["completion_identity_sha256"] = sha256_payload(receipt)
    write_once_or_identical(root / "completion_receipt.json", receipt)
    audit: dict[str, Any] = {
        "schema": {
            "name": (
                "csgnn_tu_budget_matched_all_cycle_aggregation_audit"
            ),
            "version": 1,
        },
        "status": "valid",
        "receipt_sha256": sha256_file(
            root / "completion_receipt.json"
        ),
        "completion_identity_sha256": receipt[
            "completion_identity_sha256"
        ],
        "paired_matrix_complete": True,
        "tracked_worktree_mutated": False,
        "exact_all_preprocessing_resumed": False,
    }
    audit["audit_identity_sha256"] = sha256_payload(audit)
    write_once_or_identical(root / "self_audit.json", audit)
    return {
        "status": "valid",
        "absolute_statistics": absolute_rows,
        "paired_statistics": paired,
        "cost_statistics": cost,
        "audit_identity_sha256": audit["audit_identity_sha256"],
    }
