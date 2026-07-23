from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.structural_compiler_v4 import sha256_payload  # noqa: E402
from csgnn.zinc_followup_controls_v1 import (  # noqa: E402
    ALL_CYCLE_ALGORITHM,
    FOLLOWUP_PROTOCOL_PATH,
    _load_all_cycle_artifact,
    _replace_all_cycles,
    canonical_followup_control_identity_v1,
    enumerate_all_bounded_cycles_v1,
)
from csgnn.zinc_neural_adapter_v2 import (  # noqa: E402
    DATASET_SOURCE_DIGEST,
    SPLIT_COUNTS,
    load_zinc_feature_graph_v2,
)
from csgnn.zinc_regression_v1 import (  # noqa: E402
    ZINCRegressionBatchV1,
    move_zinc_regression_batch_v1,
)
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    ADAPTER_IDENTITY_SHA256,
    EXPECTED_CACHE_ROOT_DIGEST,
    EXPECTED_COLLECTION_INTEGRITY,
    FEATURE_SCHEMA_SHA256,
    MODEL_PROFILE,
    RECOVERY_VARIANTS,
    STRUCTURAL_SEMANTIC_SHA256,
    TRAINING_PROFILE,
    atomic_json_write_v3,
    canonical_run_identity_v3,
    classify_existing_run_v3,
    expansion_test_completion_identity_sha256_v1,
    file_sha256_v3,
    git_value_v3,
    tracked_worktree_clean_v3,
    validate_checkpoint_v3,
    validate_expansion_test_completion_v1,
    validate_validation_completion_v1,
    verify_cache_digest_unchanged_v3,
)
from experiments.run_zinc_pilot_v3 import (  # noqa: E402
    _acquire_lock,
    _evaluate,
    _loader,
    _release_lock,
    _schema,
    build_paired_models_v3,
    prepare_real_data_v3,
    prepare_real_test_only_data_v1,
    run_production_lifecycle_v3,
)


PROTOCOL_RELATIVE_PATH = "configs/csgnn_zinc_all_cycle_extension_v1.yaml"
PROTOCOL_PATH = REPO_ROOT / PROTOCOL_RELATIVE_PATH
PROTOCOL_NAME = "csgnn_zinc_all_cycle_extension_v1"
MODE_SCOPE = "zinc_all_cycle_extension_validation_v1"
VARIANT = "full_all_bounded_cycles"
MODEL_VARIANT = "full_csgnn_geodesic_cc"
EXISTING_SEEDS = (0, 1, 2)
EXTENSION_SEEDS = (3, 4)
ALL_SEEDS = (*EXISTING_SEEDS, *EXTENSION_SEEDS)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def load_protocol(path: str | Path = PROTOCOL_PATH) -> dict[str, Any]:
    protocol_path = Path(path)
    if protocol_path.resolve() != PROTOCOL_PATH.resolve():
        raise ValueError("all-cycle extension requires its exact protocol path")
    payload = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("all-cycle extension protocol must be a mapping")
    validate_protocol(payload)
    return payload


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    failures: list[str] = []
    if protocol.get("protocol_name") != PROTOCOL_NAME:
        failures.append("protocol_name")
    if protocol.get("runtime_backend") != "vectorized_cycle_segment_v2":
        failures.append("runtime_backend")
    lineage = protocol.get("source_lineage", {})
    pinned_files = {
        "followup_protocol_sha256": lineage.get("followup_protocol_path"),
        "three_seed_control_summary_sha256": lineage.get("three_seed_control_summary_path"),
        "ten_seed_validation_summary_sha256": lineage.get("ten_seed_validation_summary_path"),
        "ten_seed_test_summary_sha256": lineage.get("ten_seed_test_summary_path"),
        "neural_csgnn_v1_sha256": "codes/csgnn/neural_csgnn_v1.py",
        "neural_batch_v4_sha256": "codes/csgnn/neural_batch_v4.py",
    }
    for digest_key, relative in pinned_files.items():
        candidate = REPO_ROOT / str(relative)
        if not candidate.is_file() or lineage.get(digest_key) != file_sha256_v3(candidate):
            failures.append(f"source_lineage.{digest_key}")
    zinc = protocol.get("zinc", {})
    if zinc.get("K") != 4 or zinc.get("R") != 6:
        failures.append("K_R")
    if zinc.get("model_contract") != MODEL_PROFILE:
        failures.append("model_contract")
    if zinc.get("training_contract") != TRAINING_PROFILE:
        failures.append("training_contract")
    accepted = zinc.get("accepted_cache", {})
    accepted_expected = {
        "root_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "collection_integrity": EXPECTED_COLLECTION_INTEGRITY,
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
    }
    if any(accepted.get(key) != value for key, value in accepted_expected.items()):
        failures.append("accepted_cache")
    exact = {
        "variant": VARIANT,
        "model_variant": MODEL_VARIANT,
        "all_cycle_policy": ALL_CYCLE_ALGORITHM,
        "all_original_bonds_retained": True,
        "existing_validation_seeds": list(EXISTING_SEEDS),
        "extension_validation_seeds": list(EXTENSION_SEEDS),
        "five_seed_test_once_seeds": list(ALL_SEEDS),
        "train_validation_cache_manifest_sha256": (
            "b6bf2fd1eba797c9a4d313b4e705a1a76442f132d457d0fe145c43e7914ee36b"
        ),
        "train_validation_cache_collection_identity": (
            "772ed731c5c3d45a9522b548f045f490aef13e5c9679634da53fc348b7397390"
        ),
        "validation_only_before_manual_test": True,
        "test_evaluation_count_per_run": 1,
        "automatic_retry": False,
        "automatic_resume": False,
    }
    for key, expected in exact.items():
        if zinc.get(key) != expected:
            failures.append(f"zinc.{key}")
    cache_manifest = REPO_ROOT / str(zinc.get("train_validation_cache_root")) / "manifest.json"
    if (
        not cache_manifest.is_file()
        or file_sha256_v3(cache_manifest) != zinc.get("train_validation_cache_manifest_sha256")
    ):
        failures.append("train_validation_cache_manifest")
    else:
        manifest = _read_json(cache_manifest)
        if manifest.get("collection_identity_sha256") != zinc.get(
            "train_validation_cache_collection_identity"
        ):
            failures.append("train_validation_cache_collection_identity")
        if manifest.get("all_original_bonds_retained") is not True:
            failures.append("train_validation_cache_bonds")
    if failures:
        raise ValueError("invalid all-cycle extension protocol: " + ",".join(failures))


def _protocol_sha() -> str:
    load_protocol()
    return file_sha256_v3(PROTOCOL_PATH)


def _roots(seed: int) -> tuple[Path, Path, Path]:
    protocol = load_protocol()
    zinc = protocol["zinc"]
    prefix = "existing" if int(seed) in EXISTING_SEEDS else "extension"
    return tuple(
        REPO_ROOT / zinc[f"{prefix}_{kind}_root"]
        for kind in ("result", "checkpoint", "log")
    )  # type: ignore[return-value]


def _run_dirs(seed: int) -> tuple[Path, Path, Path]:
    result_root, checkpoint_root, log_root = _roots(seed)
    suffix = Path(VARIANT) / f"seed_{int(seed)}"
    return result_root / suffix, checkpoint_root / suffix, log_root / suffix


def _new_validation_identity(seed: int) -> dict[str, Any]:
    if int(seed) not in EXTENSION_SEEDS:
        raise ValueError("new validation identity is limited to seeds 3 and 4")
    identity = canonical_run_identity_v3(
        MODEL_VARIANT,
        int(seed),
        MODE_SCOPE,
        protocol_name=PROTOCOL_NAME,
        protocol_path=PROTOCOL_RELATIVE_PATH,
        protocol_sha256=_protocol_sha(),
        runtime_backend="vectorized_cycle_segment_v2",
        allow_expansion_seed=True,
    )
    identity.update(
        {
            "variant": VARIANT,
            "model_variant": MODEL_VARIANT,
            "control_semantics": ALL_CYCLE_ALGORITHM,
            "all_cycle_collection_identity_sha256": load_protocol()["zinc"][
                "train_validation_cache_collection_identity"
            ],
            "all_original_bonds_retained": True,
            "extension_result_root": load_protocol()["zinc"]["extension_result_root"],
        }
    )
    identity["run_identity_sha256"] = sha256_payload(
        {key: value for key, value in identity.items() if key != "run_identity_sha256"}
    )
    return identity


def validation_identity(seed: int) -> dict[str, Any]:
    seed = int(seed)
    if seed in EXTENSION_SEEDS:
        return _new_validation_identity(seed)
    if seed not in EXISTING_SEEDS:
        raise ValueError("all-cycle identity is limited to seeds 0 through 4")
    run_dir, _, _ = _run_dirs(seed)
    manifest = _read_json(run_dir / "identity_manifest.json")
    observed = manifest.get("run_identity")
    if not isinstance(observed, dict):
        raise ValueError("existing identity manifest has no run_identity")
    expected = canonical_followup_control_identity_v1(
        FOLLOWUP_PROTOCOL_PATH,
        VARIANT,
        seed,
        implementation_commit=observed.get("implementation_commit"),
        implementation_tree=observed.get("implementation_tree"),
        all_cycle_collection_identity=load_protocol()["zinc"][
            "train_validation_cache_collection_identity"
        ],
    )
    if observed != expected or manifest.get("run_identity_sha256") != expected["run_identity_sha256"]:
        raise ValueError(f"existing all-cycle seed {seed} identity mismatch")
    return expected


def _validate_gpu_mapping(device: str) -> None:
    if device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("all-cycle extension requires physical GPU0 mapped to logical cuda:0")


def _pinned_cycles_for_rows(
    rows: Sequence[Any],
    *,
    cache_root: Path,
    expected_manifest_sha256: str | None,
) -> dict[int, list[tuple[int, ...]]]:
    manifest_path = cache_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"all-cycle cache manifest missing: {manifest_path}")
    if expected_manifest_sha256 and file_sha256_v3(manifest_path) != expected_manifest_sha256:
        raise ValueError("pinned all-cycle cache manifest SHA mismatch")
    cycles: dict[int, list[tuple[int, ...]]] = {}
    for row in rows:
        record = row[0]
        cycles[int(record.global_graph_index)] = _load_all_cycle_artifact(cache_root, record)
    if len(cycles) != len(rows):
        raise RuntimeError("all-cycle preload graph identity collision")
    return cycles


def _make_pinned_collate(
    base_collate: Callable[[Sequence[Any]], ZINCRegressionBatchV1],
    rows: Sequence[Any],
    *,
    cache_root: Path,
    expected_manifest_sha256: str | None,
) -> Callable[[Sequence[Any]], ZINCRegressionBatchV1]:
    cycles = _pinned_cycles_for_rows(
        rows,
        cache_root=cache_root,
        expected_manifest_sha256=expected_manifest_sha256,
    )

    def collate(items: Sequence[Any]) -> ZINCRegressionBatchV1:
        result = base_collate(items)
        records = tuple(item[0] for item in items)
        return _replace_all_cycles(result, records, cycles)

    return collate


def _test_cache_collection_identity(entries: Sequence[Mapping[str, Any]], protocol_sha: str) -> str:
    return sha256_payload(
        {
            "cache_schema_version": 1,
            "algorithm": ALL_CYCLE_ALGORITHM,
            "protocol_sha256": protocol_sha,
            "dataset_source_digest": DATASET_SOURCE_DIGEST,
            "K": 4,
            "R": 6,
            "split_counts": {"test": SPLIT_COUNTS["test"]},
            "entries": list(entries),
        }
    )


def build_test_cache() -> dict[str, Any]:
    protocol = load_protocol()
    protocol_sha = _protocol_sha()
    root = REPO_ROOT / protocol["zinc"]["test_cache_root"]
    manifest_path = root / "manifest.json"
    if root.exists():
        if not manifest_path.is_file():
            raise RuntimeError(f"partial test cache exists and will not be overwritten: {root}")
        return {**validate_test_cache(), "cache_built": False, "status": "validated_read_only_reuse"}
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    entries: list[dict[str, Any]] = []
    total_cycles = 0
    total_incidences = 0
    for local_index in range(SPLIT_COUNTS["test"]):
        record = load_zinc_feature_graph_v2(split="test", split_local_index=local_index)
        cycles = enumerate_all_bounded_cycles_v1(
            record.original_edge_index,
            num_nodes=record.num_nodes,
            R=6,
        )
        artifact = {
            "all_cycle_artifact_schema_version": 1,
            "algorithm": ALL_CYCLE_ALGORITHM,
            "protocol_sha256": protocol_sha,
            "dataset_source_digest": DATASET_SOURCE_DIGEST,
            "split": "test",
            "split_local_index": int(local_index),
            "global_graph_index": int(record.global_graph_index),
            "source_graph_digest": record.source_graph_digest,
            "original_edge_index_sha256": record.original_edge_index_sha256,
            "num_nodes": int(record.num_nodes),
            "R": 6,
            "cycles": [list(cycle) for cycle in cycles],
            "cycle_count": len(cycles),
            "cycle_incidence_count": sum(len(cycle) for cycle in cycles),
            "all_original_bonds_retained": True,
        }
        artifact["artifact_identity_sha256"] = sha256_payload(artifact)
        path = root / "artifacts" / "test" / f"graph_{record.global_graph_index:05d}.json"
        atomic_json_write_v3(path, artifact)
        entries.append(
            {
                "split": "test",
                "split_local_index": int(local_index),
                "global_graph_index": int(record.global_graph_index),
                "source_graph_digest": record.source_graph_digest,
                "artifact_identity_sha256": artifact["artifact_identity_sha256"],
                "artifact_file_sha256": file_sha256_v3(path),
            }
        )
        total_cycles += len(cycles)
        total_incidences += sum(len(cycle) for cycle in cycles)
        if len(entries) % 250 == 0:
            print(
                json.dumps(
                    {
                        "event": "all_cycle_test_cache_progress",
                        "complete": len(entries),
                        "total": SPLIT_COUNTS["test"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    manifest = {
        "all_cycle_test_cache_schema_version": 1,
        "status": "complete",
        "algorithm": ALL_CYCLE_ALGORITHM,
        "protocol_path": PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": protocol_sha,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": {"test": SPLIT_COUNTS["test"]},
        "artifact_count": len(entries),
        "K": 4,
        "R": 6,
        "total_cycles": total_cycles,
        "total_cycle_incidences": total_incidences,
        "all_original_bonds_retained": True,
        "collection_identity_sha256": _test_cache_collection_identity(entries, protocol_sha),
        "producer_commit": git_value_v3("rev-parse", "HEAD"),
        "producer_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
        "build_wall_time_sec": time.perf_counter() - started,
        "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "entries": entries,
    }
    atomic_json_write_v3(manifest_path, manifest)
    return {**validate_test_cache(), "cache_built": True}


def validate_test_cache(*, verify_files: bool = True) -> dict[str, Any]:
    protocol = load_protocol()
    protocol_sha = _protocol_sha()
    root = REPO_ROOT / protocol["zinc"]["test_cache_root"]
    manifest_path = root / "manifest.json"
    manifest = _read_json(manifest_path)
    failures: list[str] = []
    checks = {
        "all_cycle_test_cache_schema_version": 1,
        "status": "complete",
        "algorithm": ALL_CYCLE_ALGORITHM,
        "protocol_path": PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": protocol_sha,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": {"test": SPLIT_COUNTS["test"]},
        "artifact_count": SPLIT_COUNTS["test"],
        "K": 4,
        "R": 6,
        "all_original_bonds_retained": True,
    }
    for key, expected in checks.items():
        if manifest.get(key) != expected:
            failures.append(key)
    entries = manifest.get("entries")
    if not isinstance(entries, list) or len(entries) != SPLIT_COUNTS["test"]:
        failures.append("entries")
        entries = []
    if entries and manifest.get("collection_identity_sha256") != _test_cache_collection_identity(
        entries, protocol_sha
    ):
        failures.append("collection_identity_sha256")
    if verify_files:
        for entry in entries:
            path = root / "artifacts" / "test" / f"graph_{int(entry['global_graph_index']):05d}.json"
            if not path.is_file() or file_sha256_v3(path) != entry.get("artifact_file_sha256"):
                failures.append(f"artifact:{entry.get('global_graph_index')}")
                break
    if failures:
        raise ValueError("invalid all-cycle test cache: " + ",".join(failures))
    return {
        "status": "valid",
        "cache_root": str(root),
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256_v3(manifest_path),
        "collection_identity_sha256": manifest["collection_identity_sha256"],
        "artifact_count": len(entries),
        "total_cycles": int(manifest["total_cycles"]),
        "total_cycle_incidences": int(manifest["total_cycle_incidences"]),
        "build_wall_time_sec": float(manifest["build_wall_time_sec"]),
        "all_original_bonds_retained": True,
    }


def train_validation_only(seed: int, device: str) -> dict[str, Any]:
    seed = int(seed)
    if seed not in EXTENSION_SEEDS:
        raise ValueError("extension training is limited to seeds 3 and 4")
    _validate_gpu_mapping(device)
    if not tracked_worktree_clean_v3():
        raise RuntimeError("dirty production source")
    verify_cache_digest_unchanged_v3()
    identity = _new_validation_identity(seed)
    run_dir, checkpoint_dir, log_dir = _run_dirs(seed)
    state = classify_existing_run_v3(run_dir, checkpoint_dir, log_dir, identity)
    if state["state"] == "valid_validation_completed":
        validation = validate_validation_completion_v1(
            run_dir, identity, checkpoint_dir=checkpoint_dir
        )
        return {
            "status": "validation_completed_verified_skip",
            "seed": seed,
            "validation": validation,
        }
    if state["state"] != "absent":
        raise RuntimeError(f"partial or invalid run will not be overwritten: {state}")
    data = prepare_real_data_v3(
        train_indices=range(SPLIT_COUNTS["train"]),
        validation_indices=range(SPLIT_COUNTS["validation"]),
        include_test_factory=False,
    )
    rows = (*data.train_dataset.items, *data.validation_dataset.items)
    protocol = load_protocol()
    cache_root = REPO_ROOT / protocol["zinc"]["train_validation_cache_root"]
    data = replace(
        data,
        collate_fn=_make_pinned_collate(
            data.collate_fn,
            rows,
            cache_root=cache_root,
            expected_manifest_sha256=protocol["zinc"]["train_validation_cache_manifest_sha256"],
        ),
    )
    models, initialization = build_paired_models_v3(
        _schema(), seed, variants=RECOVERY_VARIANTS
    )
    model = models[MODEL_VARIANT]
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
        device=torch.device("cuda:0"),
        max_epochs=TRAINING_PROFILE["max_epochs"],
        patience=TRAINING_PROFILE["patience"],
        batch_size=TRAINING_PROFILE["batch_size"],
        resume=False,
        approved_as_pilot_observation=False,
        validation_only_completion=True,
    )


def verify_validation(seed: int) -> dict[str, Any]:
    identity = validation_identity(seed)
    run_dir, checkpoint_dir, _ = _run_dirs(seed)
    report = validate_validation_completion_v1(
        run_dir,
        identity,
        checkpoint_dir=checkpoint_dir,
        allow_test_artifacts=True,
    )
    if not report["valid"]:
        raise RuntimeError("validation verification failed: " + ",".join(report["failure_types"]))
    return {
        "status": "valid",
        "seed": int(seed),
        "test_files_read": False,
        "test_metrics_used": False,
        "validation": report,
    }


def _frozen_validation() -> tuple[Path, str, dict[str, Any]]:
    path = REPO_ROOT / load_protocol()["zinc"]["frozen_five_seed_validation_summary"]
    payload = _read_json(path)
    if payload.get("test_files_read") is not False or payload.get("test_metrics_used") is not False:
        raise RuntimeError("five-seed validation summary is not test-isolated")
    if tuple(payload.get("seeds", ())) != ALL_SEEDS:
        raise RuntimeError("five-seed validation summary has wrong seed matrix")
    return path, file_sha256_v3(path), payload


def test_once(seed: int, device: str) -> dict[str, Any]:
    seed = int(seed)
    if seed not in ALL_SEEDS:
        raise ValueError("test-once is limited to seeds 0 through 4")
    _validate_gpu_mapping(device)
    if not tracked_worktree_clean_v3():
        raise RuntimeError("dirty production source")
    verify_cache_digest_unchanged_v3()
    test_cache = validate_test_cache()
    frozen_path, frozen_sha, _ = _frozen_validation()
    identity = validation_identity(seed)
    run_dir, checkpoint_dir, _ = _run_dirs(seed)
    state = classify_existing_run_v3(run_dir, checkpoint_dir, _run_dirs(seed)[2], identity)
    if state["state"] == "valid_test_completed":
        return {
            "status": "test_completed_verified_skip",
            "seed": seed,
            "test_inference_rerun": False,
        }
    if state["state"] != "valid_validation_completed":
        raise RuntimeError(f"test-once existing-run guard rejected {state}")
    lock = _acquire_lock(run_dir)
    try:
        state = classify_existing_run_v3(run_dir, checkpoint_dir, _run_dirs(seed)[2], identity)
        if state["state"] != "valid_validation_completed":
            raise RuntimeError(f"test-once state changed after lock acquisition: {state}")
        validation = validate_validation_completion_v1(
            run_dir, identity, checkpoint_dir=checkpoint_dir
        )
        if not validation["valid"]:
            raise RuntimeError("validation invalid before test-once")
        best_payload = validate_checkpoint_v3(
            checkpoint_dir / "best.pt",
            identity,
            required_scope=identity["mode_scope"],
        )
        best_sha = file_sha256_v3(checkpoint_dir / "best.pt")
        execution = {
            "test_execution_commit": git_value_v3("rev-parse", "HEAD"),
            "test_execution_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
            "test_execution_worktree_clean": True,
            "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
            "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
            "cache_structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
            "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "all_cycle_train_validation_collection_identity_sha256": load_protocol()["zinc"][
                "train_validation_cache_collection_identity"
            ],
            "all_cycle_test_collection_identity_sha256": test_cache[
                "collection_identity_sha256"
            ],
            "all_original_bonds_retained": True,
        }
        candidate = {
            "test_once_candidate_schema_version": 1,
            "status": "validation_frozen_test_not_started",
            "run_identity_sha256": identity["run_identity_sha256"],
            "training_protocol_sha256": identity["protocol_sha256"],
            "test_protocol_path": PROTOCOL_RELATIVE_PATH,
            "test_protocol_sha256": _protocol_sha(),
            "frozen_validation_summary_path": str(frozen_path.relative_to(REPO_ROOT)),
            "frozen_validation_summary_sha256": frozen_sha,
            "validation_completion_identity_sha256": validation["completion"][
                "validation_completion_identity_sha256"
            ],
            "checkpoint_identity_sha256": best_payload["checkpoint_identity_sha256"],
            "best_checkpoint_sha256": best_sha,
            "best_epoch": int(validation["completion"]["best_epoch"]),
            "best_validation_mae": float(validation["completion"]["best_validation_mae"]),
            "validation_decision_frozen_before_test": True,
            "test_evaluation_count": 0,
            **execution,
        }
        atomic_json_write_v3(run_dir / "test_once_candidate.json", candidate)
        models, _ = build_paired_models_v3(_schema(), seed, variants=RECOVERY_VARIANTS)
        model = models[MODEL_VARIANT]
        model.load_state_dict(best_payload["model_state"])
        cuda = torch.device("cuda:0")
        model.to(cuda)
        torch.cuda.reset_peak_memory_stats(cuda)
        preload_started = time.perf_counter()
        test_data = prepare_real_test_only_data_v1()
        test_rows = tuple(test_data.dataset.items)
        test_root = REPO_ROOT / load_protocol()["zinc"]["test_cache_root"]
        test_data = replace(
            test_data,
            collate_fn=_make_pinned_collate(
                test_data.collate_fn,
                test_rows,
                cache_root=test_root,
                expected_manifest_sha256=test_cache["manifest_sha256"],
            ),
        )
        preload_wall = time.perf_counter() - preload_started
        started = {
            "test_inference_started_schema_version": 1,
            "run_identity_sha256": identity["run_identity_sha256"],
            "test_protocol_sha256": _protocol_sha(),
            "frozen_validation_summary_sha256": frozen_sha,
            "best_checkpoint_sha256": best_sha,
            "test_inference_invocation_count": 1,
            "second_inference_forbidden": True,
            **execution,
        }
        atomic_json_write_v3(run_dir / "test_inference_started.json", started)
        test_data.test_access_probe["test_inference_invocation_count"] = 1
        loader = _loader(
            test_data.dataset,
            batch_size=TRAINING_PROFILE["batch_size"],
            order=None,
            collate_fn=test_data.collate_fn,
        )
        inference_started = time.perf_counter()
        test_mae, absolute_sum, count = _evaluate(model, loader, cuda)
        torch.cuda.synchronize(cuda)
        inference_wall = time.perf_counter() - inference_started
        if count != SPLIT_COUNTS["test"] or not math.isfinite(test_mae):
            raise RuntimeError("test-once produced an invalid result")
        result = {
            "schema_version": 3,
            "run_identity": identity["run_identity_sha256"],
            "training_protocol_sha256": identity["protocol_sha256"],
            "test_protocol_sha256": _protocol_sha(),
            "frozen_validation_summary_sha256": frozen_sha,
            "best_checkpoint_sha256": best_sha,
            "best_epoch": int(validation["completion"]["best_epoch"]),
            "best_validation_mae": float(validation["completion"]["best_validation_mae"]),
            "test_graph_count": count,
            "test_absolute_error_sum": absolute_sum,
            "test_mae": test_mae,
            "descriptive_only": True,
            "used_for_checkpoint_selection": False,
            "used_for_early_stopping": False,
            "used_for_pilot_decision": False,
            "used_for_validation_decision": False,
            "test_evaluation_count": 1,
            **execution,
        }
        result_path = run_dir / "test_result.json"
        atomic_json_write_v3(result_path, result)
        receipt = {
            "receipt_schema_version": 3,
            "run_identity": identity["run_identity_sha256"],
            "test_protocol_sha256": _protocol_sha(),
            "frozen_validation_summary_sha256": frozen_sha,
            "test_result_sha256": file_sha256_v3(result_path),
            "best_checkpoint_sha256": best_sha,
            "test_access_started_after_validation_freeze": True,
            "test_inference_invocation_count": 1,
            "test_evaluation_count": 1,
            **execution,
        }
        receipt_path = run_dir / "test_once_receipt.json"
        atomic_json_write_v3(receipt_path, receipt)
        cost = {
            "test_cost_schema_version": 1,
            "run_identity_sha256": identity["run_identity_sha256"],
            "test_protocol_sha256": _protocol_sha(),
            "frozen_validation_summary_sha256": frozen_sha,
            "test_preload_wall_time_sec": preload_wall,
            "test_structure_preload_time_sec": test_data.structure_preload_time_sec,
            "test_inference_wall_time_sec": inference_wall,
            "test_graph_count": count,
            "test_graphs_per_second": count / inference_wall,
            "peak_cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "test_preload_peak_rss_kb": test_data.structure_preload_peak_rss_kb,
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(cuda),
            **execution,
        }
        cost_path = run_dir / "test_cost_report.json"
        atomic_json_write_v3(cost_path, cost)
        completion = {
            "test_completion_schema_version": 1,
            "status": "ok",
            "run_identity_sha256": identity["run_identity_sha256"],
            "training_protocol_sha256": identity["protocol_sha256"],
            "test_protocol_path": PROTOCOL_RELATIVE_PATH,
            "test_protocol_sha256": _protocol_sha(),
            "frozen_validation_summary_path": str(frozen_path.relative_to(REPO_ROOT)),
            "frozen_validation_summary_sha256": frozen_sha,
            "validation_completion_identity_sha256": validation["completion"][
                "validation_completion_identity_sha256"
            ],
            "checkpoint_identity_sha256": best_payload["checkpoint_identity_sha256"],
            "test_result_sha256": file_sha256_v3(result_path),
            "test_once_receipt_sha256": file_sha256_v3(receipt_path),
            "test_cost_report_sha256": file_sha256_v3(cost_path),
            "variant": VARIANT,
            "seed": seed,
            "test_graph_count": count,
            "test_evaluation_count": 1,
            "validation_decision_frozen_before_test": True,
            "used_for_checkpoint_selection": False,
            "used_for_early_stopping": False,
            "used_for_validation_decision": False,
            **execution,
        }
        completion["test_completion_identity_sha256"] = (
            expansion_test_completion_identity_sha256_v1(completion)
        )
        time.sleep(0.002)
        atomic_json_write_v3(run_dir / "test_completion.json", completion)
        report = validate_expansion_test_completion_v1(
            run_dir,
            identity,
            checkpoint_dir=checkpoint_dir,
            expected_test_protocol_sha256=_protocol_sha(),
            expected_frozen_validation_sha256=frozen_sha,
            expected_test_execution_commit=execution["test_execution_commit"],
            expected_test_execution_tree=execution["test_execution_tree"],
        )
        if not report["valid"]:
            raise RuntimeError(
                "test-once completion validation failed: " + ",".join(report["failure_types"])
            )
        return {
            "status": "ok",
            "seed": seed,
            "test_mae": test_mae,
            "test_inference_rerun": False,
            "completion_validation": report,
        }
    finally:
        _release_lock(lock)


def verify_test(seed: int) -> dict[str, Any]:
    identity = validation_identity(seed)
    run_dir, checkpoint_dir, _ = _run_dirs(seed)
    _, frozen_sha, _ = _frozen_validation()
    report = validate_expansion_test_completion_v1(
        run_dir,
        identity,
        checkpoint_dir=checkpoint_dir,
        expected_test_protocol_sha256=_protocol_sha(),
        expected_frozen_validation_sha256=frozen_sha,
    )
    if not report["valid"]:
        raise RuntimeError("test verification failed: " + ",".join(report["failure_types"]))
    return {
        "status": "valid",
        "seed": int(seed),
        "test_inference_rerun": False,
        "test_evaluation_count": 1,
        "verification": report,
    }


def gpu_smoke(device: str) -> dict[str, Any]:
    _validate_gpu_mapping(device)
    if not tracked_worktree_clean_v3():
        raise RuntimeError("dirty production source")
    data = prepare_real_data_v3(
        train_indices=range(128),
        validation_indices=range(1),
        include_test_factory=False,
    )
    rows = tuple(data.train_dataset.items)
    protocol = load_protocol()
    all_cycle_collate = _make_pinned_collate(
        data.collate_fn,
        rows,
        cache_root=REPO_ROOT / protocol["zinc"]["train_validation_cache_root"],
        expected_manifest_sha256=protocol["zinc"]["train_validation_cache_manifest_sha256"],
    )
    reports: list[dict[str, Any]] = []
    for label, collate in (("Full", data.collate_fn), ("All-Cycle", all_cycle_collate)):
        models, _ = build_paired_models_v3(_schema(), 3, variants=RECOVERY_VARIANTS)
        model = models[MODEL_VARIANT].to(torch.device("cuda:0"))
        raw = collate(rows)
        batch = move_zinc_regression_batch_v1(raw, torch.device("cuda:0"))
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))
        started = time.perf_counter()
        output = model(batch)
        prediction = output.prediction.reshape(-1)
        target = batch.targets.reshape(-1)
        loss = torch.abs(prediction - target).mean()
        if not torch.isfinite(prediction).all() or not torch.isfinite(loss):
            raise RuntimeError(f"{label} smoke produced nonfinite prediction/loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or any(not torch.isfinite(grad).all() for grad in gradients):
            raise RuntimeError(f"{label} smoke produced missing/nonfinite gradients")
        torch.cuda.synchronize()
        reports.append(
            {
                "variant": label,
                "batch_size": int(target.numel()),
                "wall_time_sec": time.perf_counter() - started,
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
                "prediction_finite": True,
                "loss_finite": True,
                "parameter_gradients_finite": True,
            }
        )
        del model, raw, batch, output, prediction, target, loss
        torch.cuda.empty_cache()
    return {
        "status": "gpu_smoke_passed",
        "device": "cuda:0",
        "variants": reports,
        "test_loader_constructed": False,
        "optimizer_constructed": False,
        "checkpoint_written": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Exact ZINC All-Cycle five-seed extension")
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in (
        "validate-protocol",
        "build-test-cache",
        "validate-test-cache",
        "gpu-smoke",
        "train-validation-only",
        "verify-validation",
        "test-once",
        "verify-test",
    ):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--variant", default=VARIANT)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    try:
        if args.protocol.resolve() != PROTOCOL_PATH.resolve():
            raise ValueError("wrong protocol path")
        if args.variant != VARIANT:
            raise ValueError("only full_all_bounded_cycles is allowed")
        if args.validate_protocol:
            report = {
                "status": "valid",
                "protocol_path": PROTOCOL_RELATIVE_PATH,
                "protocol_sha256": _protocol_sha(),
            }
        elif args.build_test_cache:
            if args.device != "cpu":
                raise ValueError("test-cache construction is CPU-only")
            report = build_test_cache()
        elif args.validate_test_cache:
            if args.device != "cpu":
                raise ValueError("test-cache validation is CPU-only")
            report = validate_test_cache()
        elif args.gpu_smoke:
            report = gpu_smoke(args.device)
        elif args.train_validation_only:
            report = train_validation_only(args.seed, args.device)
        elif args.verify_validation:
            report = verify_validation(args.seed)
        elif args.test_once:
            report = test_once(args.seed, args.device)
        elif args.verify_test:
            report = verify_test(args.seed)
        else:
            raise AssertionError("unreachable")
    except Exception as exc:
        traceback.print_exc()
        print(
            json.dumps(
                {"status": "failed", "error": str(exc)},
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        return 1
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
