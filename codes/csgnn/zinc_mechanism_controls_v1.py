from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

from .neural_csgnn_v1 import parameter_count_report
from .neural_identity_v1 import make_neural_architecture_spec_v1
from .structural_compiler_v4 import sha256_payload
from .zinc_neural_adapter_v2 import DATASET_ID, DATASET_SOURCE_DIGEST, SPLIT_COUNTS
from .zinc_regression_v1 import ZINCCSGNNRegressorV1
from .zinc_training_contracts_v3 import (
    ADAPTER_IDENTITY_SHA256,
    EXPECTED_CACHE_ROOT_DIGEST,
    EXPECTED_COLLECTION_INTEGRITY,
    FEATURE_SCHEMA_SHA256,
    MODEL_PROFILE,
    RECOVERY_VARIANTS,
    STRUCTURAL_SEMANTIC_SHA256,
    TRAINING_PROFILE,
    canonical_run_identity_v3,
    file_sha256_v3,
    git_value_v3,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_RELATIVE_PATH = "configs/csgnn_zinc_mechanism_controls_v1.yaml"
PROTOCOL_PATH = REPO_ROOT / PROTOCOL_RELATIVE_PATH
PROTOCOL_NAME = "csgnn_zinc_mechanism_controls_v1"
MODE_SCOPE = "zinc_mechanism_controls_validation_v1"
RUNTIME_BACKEND = "vectorized_cycle_segment_v2"

P_WIDE_VARIANT = "hop_gine_geodesic_wide"
STATIC_VARIANT = "hop_gine_geodesic_static_cycle_counts"
FULL_VARIANT = "full_csgnn_geodesic_cc"
P_VARIANT = "hop_gine_geodesic"
CONTROL_VARIANTS = (P_WIDE_VARIANT, STATIC_VARIANT)
INITIAL_SEEDS = (0, 1, 2, 3, 4)
CONDITIONAL_EXPANSION_SEEDS = (5, 6, 7, 8, 9)
INITIAL_RUN_MATRIX = tuple(
    (variant, seed)
    for seed in INITIAL_SEEDS
    for variant in CONTROL_VARIANTS
)
CONDITIONAL_RUN_MATRIX = tuple(
    (P_WIDE_VARIANT, seed)
    for seed in CONDITIONAL_EXPANSION_SEEDS
)

P_WIDE_PATH_MLP_HIDDEN_DIM = 278
FULL_PARAMETER_COUNT = 506129
P_WIDE_PARAMETER_COUNT = 505365
STATIC_PARAMETER_COUNT = 290573
MAXIMUM_RELATIVE_PARAMETER_GAP = 0.01
STATIC_CYCLE_LENGTHS = (3, 4, 5, 6)
STATIC_CYCLE_MLP_HIDDEN_DIM = 128

RESULT_ROOT = "results/zinc/mechanism_controls_v1_k4_r6"
CHECKPOINT_ROOT = "checkpoints/zinc/mechanism_controls_v1_k4_r6"
LOG_ROOT = "logs/zinc/mechanism_controls_v1_k4_r6"
FULL_REFERENCE_SUMMARY = "results/zinc/scientific_recovery_v1_k4_r6/ten_seed_validation_summary.json"
FULL_REFERENCE_SUMMARY_SHA256 = "a37f9f3fee56c1b9801309c31d8b43d4b4973d29d121573b21cc523546f841fe"


def _matrix(value: Any) -> tuple[tuple[str, int], ...]:
    if not isinstance(value, list):
        return ()
    try:
        return tuple((str(variant), int(seed)) for variant, seed in value)
    except Exception:
        return ()


def load_mechanism_protocol_v1(path: str | Path = PROTOCOL_PATH) -> dict[str, Any]:
    protocol_path = Path(path)
    if protocol_path.resolve() != PROTOCOL_PATH.resolve():
        raise ValueError("mechanism controls require the exact protocol path")
    payload = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("mechanism control protocol must be a mapping")
    validate_mechanism_protocol_v1(payload)
    return payload


def validate_mechanism_protocol_v1(protocol: Mapping[str, Any]) -> None:
    failures: list[str] = []
    if protocol.get("protocol_schema") != {
        "name": PROTOCOL_NAME,
        "version": 1,
        "phase": "AAAI-ZINC-MECHANISM-CONTROLS",
        "dataset": "ZINC-12K",
    }:
        failures.append("protocol_schema")
    if protocol.get("protocol_name") != PROTOCOL_NAME:
        failures.append("protocol_name")
    if protocol.get("runtime_backend") != RUNTIME_BACKEND:
        failures.append("runtime_backend")

    lineage = protocol.get("source_lineage", {})
    if lineage.get("preparation_parent_commit") != "651bf9a5dd9e78315f12a8d3c23bf9c0073a4bc0":
        failures.append("lineage.parent_commit")
    if lineage.get("preparation_parent_tree") != "71a04a330ef48cda50a62124a95448e593cabfb4":
        failures.append("lineage.parent_tree")
    reference = REPO_ROOT / str(lineage.get("frozen_full_validation_summary_path", ""))
    if (
        reference.resolve() != (REPO_ROOT / FULL_REFERENCE_SUMMARY).resolve()
        or not reference.is_file()
        or lineage.get("frozen_full_validation_summary_sha256") != FULL_REFERENCE_SUMMARY_SHA256
        or file_sha256_v3(reference) != FULL_REFERENCE_SUMMARY_SHA256
    ):
        failures.append("lineage.full_reference")
    frozen_checkpoint_root = REPO_ROOT / str(
        lineage.get("frozen_p_full_checkpoint_root", "")
    )
    expected_frozen_checkpoint_root = (
        REPO_ROOT / "checkpoints/zinc/scientific_recovery_v1_k4_r6"
    )
    if (
        frozen_checkpoint_root.resolve() != expected_frozen_checkpoint_root.resolve()
        or not frozen_checkpoint_root.is_dir()
    ):
        failures.append("lineage.frozen_checkpoint_root")

    dataset = protocol.get("accepted_dataset", {})
    expected_dataset = {
        "dataset_id": DATASET_ID,
        "dataset_source_digest": DATASET_SOURCE_DIGEST,
        "split_counts": dict(SPLIT_COUNTS),
    }
    for key, value in expected_dataset.items():
        if dataset.get(key) != value:
            failures.append(f"dataset.{key}")

    cache = protocol.get("accepted_structure_cache", {})
    expected_cache = {
        "selected_K": MODEL_PROFILE["K"],
        "selected_R": MODEL_PROFILE["R"],
        "structural_semantic_sha256": STRUCTURAL_SEMANTIC_SHA256,
        "cache_collection_integrity_sha256": EXPECTED_COLLECTION_INTEGRITY,
        "cache_root_content_digest": EXPECTED_CACHE_ROOT_DIGEST,
        "artifact_count": sum(SPLIT_COUNTS.values()),
        "cycle_source": "existing_bounded_induced_cycle_witness_incidence",
        "new_cycle_enumeration_allowed": False,
    }
    for key, value in expected_cache.items():
        if cache.get(key) != value:
            failures.append(f"cache.{key}")

    if protocol.get("model_contract") != MODEL_PROFILE:
        failures.append("model_contract")
    if protocol.get("training_contract") != TRAINING_PROFILE:
        failures.append("training_contract")

    controls = protocol.get("controls", {})
    variants = controls.get("variants", {})
    expected_variants = {
        "p_wide": P_WIDE_VARIANT,
        "static": STATIC_VARIANT,
        "reference_full": FULL_VARIANT,
        "reference_p": P_VARIANT,
    }
    if variants != expected_variants:
        failures.append("controls.variants")
    if _matrix(controls.get("initial_run_matrix")) != INITIAL_RUN_MATRIX:
        failures.append("controls.initial_run_matrix")
    if _matrix(controls.get("conditional_p_wide_expansion_matrix")) != CONDITIONAL_RUN_MATRIX:
        failures.append("controls.conditional_p_wide_expansion_matrix")

    p_wide = controls.get("p_wide", {})
    expected_p_wide = {
        "path_mlp_hidden_dim": P_WIDE_PATH_MLP_HIDDEN_DIM,
        "hidden_dim": MODEL_PROFILE["hidden_dim"],
        "num_layers": MODEL_PROFILE["num_layers"],
        "cycle_channel_enabled": False,
        "static_cycle_input_enabled": False,
        "target_full_parameter_count": FULL_PARAMETER_COUNT,
        "expected_parameter_count": P_WIDE_PARAMETER_COUNT,
        "maximum_relative_parameter_gap": MAXIMUM_RELATIVE_PARAMETER_GAP,
    }
    for key, value in expected_p_wide.items():
        if p_wide.get(key) != value:
            failures.append(f"controls.p_wide.{key}")

    static = controls.get("static", {})
    expected_static = {
        "cycle_lengths": list(STATIC_CYCLE_LENGTHS),
        "raw_feature_definition": "per_node_induced_cycle_incidence_count_by_length",
        "cycle_mlp_shape": [len(STATIC_CYCLE_LENGTHS), STATIC_CYCLE_MLP_HIDDEN_DIM, MODEL_PROFILE["hidden_dim"]],
        "input_fusion_shape": [2 * MODEL_PROFILE["hidden_dim"], MODEL_PROFILE["hidden_dim"]],
        "injection": "once_before_first_backbone_layer",
        "core_variant": P_VARIANT,
        "dynamic_cycle_channel_enabled": False,
        "independent_cycle_tokens_enabled": False,
    }
    for key, value in expected_static.items():
        if static.get(key) != value:
            failures.append(f"controls.static.{key}")

    execution = protocol.get("execution_contract", {})
    expected_execution = {
        "result_root": RESULT_ROOT,
        "checkpoint_root": CHECKPOINT_ROOT,
        "log_root": LOG_ROOT,
        "driver_log_root": LOG_ROOT + "/drivers",
        "physical_gpu_index": 0,
        "logical_device": "cuda:0",
        "validation_only": True,
        "test_loader_forbidden_during_training": True,
        "best_checkpoint_selection": "minimum_complete_validation_mae",
        "checkpoint_rule_identical_to_full": True,
        "automatic_retry": False,
        "automatic_resume": False,
        "sequential_runs_only": True,
    }
    for key, value in expected_execution.items():
        if execution.get(key) != value:
            failures.append(f"execution.{key}")

    decision = protocol.get("decision_contract", {})
    if decision.get("p_wide_initial_seeds") != list(INITIAL_SEEDS):
        failures.append("decision.p_wide_initial_seeds")
    if decision.get("static_initial_seeds") != list(INITIAL_SEEDS):
        failures.append("decision.static_initial_seeds")
    if decision.get("conditional_p_wide_expansion_seeds") != list(CONDITIONAL_EXPANSION_SEEDS):
        failures.append("decision.conditional_p_wide_expansion_seeds")
    if decision.get("p_wide_expansion_rule") != "full_wins_all_five_initial_seeds":
        failures.append("decision.p_wide_expansion_rule")
    if decision.get("p_wide_five_seed_gate_output") != (
        RESULT_ROOT + "/p_wide_five_seed_gate.json"
    ):
        failures.append("decision.p_wide_five_seed_gate_output")
    if decision.get("five_seed_output") != RESULT_ROOT + "/five_seed_summary.json":
        failures.append("decision.five_seed_output")
    if decision.get("ten_seed_output") != RESULT_ROOT + "/ten_seed_p_wide_summary.json":
        failures.append("decision.ten_seed_output")
    if decision.get("delta_definition") != "control_validation_mae_minus_full_validation_mae":
        failures.append("decision.delta_definition")
    if decision.get("favorable_to_full") != "delta_greater_than_zero":
        failures.append("decision.favorable_to_full")

    analysis = protocol.get("posthoc_cycle_analysis", {})
    if analysis.get("source_variants") != list(RECOVERY_VARIANTS):
        failures.append("analysis.source_variants")
    if analysis.get("seeds") != list(INITIAL_SEEDS):
        failures.append("analysis.seeds")
    if analysis.get("split") != "test":
        failures.append("analysis.split")
    if analysis.get("modifies_source_run_directories") is not False:
        failures.append("analysis.source_mutation")
    expected_analysis = {
        "checkpoint_rule": "existing_validation_best",
        "second_inference_status": "explicitly_authorized_posthoc_prediction_export",
        "output_root": RESULT_ROOT + "/cycle_bucket_analysis",
        "primary_buckets": {
            "acyclic": "zero_bounded_induced_cycle_witnesses",
            "single_cycle": "exactly_one_bounded_induced_cycle_witness",
            "multi_cycle": "multiple_witnesses_and_no_shared_node",
            "overlapping_cycle": "at_least_one_node_in_multiple_witnesses",
        },
        "delta_definition": "absolute_error_P_minus_absolute_error_Full",
        "required_features": [
            "induced_cycle_count",
            "maximum_induced_cycle_length",
            "mean_node_cycle_participation",
            "multi_cycle_node_count",
        ],
    }
    for key, value in expected_analysis.items():
        if analysis.get(key) != value:
            failures.append(f"analysis.{key}")

    if failures:
        raise ValueError("invalid ZINC mechanism control protocol: " + ",".join(failures))


def mechanism_model_identity_v1(variant: str) -> dict[str, Any]:
    if variant == P_WIDE_VARIANT:
        architecture = make_neural_architecture_spec_v1(
            variant=P_VARIANT,
            hidden_dim=MODEL_PROFILE["hidden_dim"],
            num_layers=MODEL_PROFILE["num_layers"],
            K=MODEL_PROFILE["K"],
            R=MODEL_PROFILE["R"],
            dropout=MODEL_PROFILE["dropout"],
            readout=MODEL_PROFILE["readout"],
        ).canonical_dict()
        architecture.update({
            "path_projection": "hop_specific_mlp_H_W_H",
            "path_mlp_hidden_dim": P_WIDE_PATH_MLP_HIDDEN_DIM,
            "width_override_implementation": "external_path_projection_width_override_v1",
        })
        treatment = {
            "path_mlp_hidden_dim": P_WIDE_PATH_MLP_HIDDEN_DIM,
            "cycle_information": "none",
            "static_cycle_input": False,
            "expected_parameter_count": P_WIDE_PARAMETER_COUNT,
        }
    elif variant == STATIC_VARIANT:
        architecture = make_neural_architecture_spec_v1(
            variant=P_VARIANT,
            hidden_dim=MODEL_PROFILE["hidden_dim"],
            num_layers=MODEL_PROFILE["num_layers"],
            K=MODEL_PROFILE["K"],
            R=MODEL_PROFILE["R"],
            dropout=MODEL_PROFILE["dropout"],
            readout=MODEL_PROFILE["readout"],
        ).canonical_dict()
        treatment = {
            "static_cycle_lengths": list(STATIC_CYCLE_LENGTHS),
            "static_cycle_feature": "per_node_induced_cycle_incidence_count_by_length",
            "static_cycle_mlp_shape": [
                len(STATIC_CYCLE_LENGTHS),
                STATIC_CYCLE_MLP_HIDDEN_DIM,
                MODEL_PROFILE["hidden_dim"],
            ],
            "input_fusion_shape": [2 * MODEL_PROFILE["hidden_dim"], MODEL_PROFILE["hidden_dim"]],
            "injection": "once_before_first_backbone_layer",
            "dynamic_cycle_channel": False,
            "independent_cycle_tokens": False,
        }
    else:
        raise ValueError(f"unknown mechanism control variant: {variant}")
    payload = {
        "identity_schema_version": 1,
        "protocol_name": PROTOCOL_NAME,
        "dataset_id": DATASET_ID,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "adapter_identity_sha256": ADAPTER_IDENTITY_SHA256,
        "variant": variant,
        "shared_model_profile": dict(MODEL_PROFILE),
        "core_architecture": architecture,
        "treatment": treatment,
    }
    payload["model_identity_sha256"] = sha256_payload(payload)
    return payload


def canonical_mechanism_control_identity_v1(
    protocol_path: str | Path,
    variant: str,
    seed: int,
    *,
    implementation_commit: str | None = None,
    implementation_tree: str | None = None,
) -> dict[str, Any]:
    path = Path(protocol_path)
    load_mechanism_protocol_v1(path)
    pair = (variant, int(seed))
    if pair not in INITIAL_RUN_MATRIX + CONDITIONAL_RUN_MATRIX:
        raise ValueError("variant/seed outside mechanism control matrix")
    identity = canonical_run_identity_v3(
        P_VARIANT,
        int(seed),
        MODE_SCOPE,
        implementation_commit=implementation_commit,
        implementation_tree=implementation_tree,
        protocol_name=PROTOCOL_NAME,
        protocol_path=PROTOCOL_RELATIVE_PATH,
        protocol_sha256=file_sha256_v3(path),
        runtime_backend=RUNTIME_BACKEND,
        allow_expansion_seed=True,
    )
    identity.update({
        "model_identity": mechanism_model_identity_v1(variant),
        "variant": variant,
        "model_variant": P_WIDE_VARIANT if variant == P_WIDE_VARIANT else P_VARIANT,
        "reference_full_variant": FULL_VARIANT,
        "validation_only": True,
        "test_data_accessed": False,
    })
    identity["run_identity_sha256"] = sha256_payload({
        key: value for key, value in identity.items() if key != "run_identity_sha256"
    })
    return identity


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _state_digest(state: Mapping[str, Any]) -> str:
    return sha256_payload({
        key: value.detach().cpu().numpy().tolist() if isinstance(value, torch.Tensor) else value
        for key, value in sorted(state.items())
    })


def _common_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if name.startswith(("node_encoder.", "edge_encoder.", "regression_head."))
        or ".base." in name
    }


def _copy_state_subset(model: torch.nn.Module, source: Mapping[str, torch.Tensor]) -> None:
    state = model.state_dict()
    for key, value in source.items():
        if key not in state or state[key].shape != value.shape:
            raise ValueError(f"incompatible shared parameter: {key}")
        state[key].copy_(value)
    model.load_state_dict(state)


def _reference_models(schema: Mapping[str, Any], seed: int) -> dict[str, ZINCCSGNNRegressorV1]:
    _set_seed(seed * 1000003 + 17)
    source = ZINCCSGNNRegressorV1(
        schema=schema,
        variant="base_gine",
        hidden_dim=64,
        num_layers=4,
        K=4,
        R=6,
        dropout=0.0,
        readout="sum",
    )
    common = _common_state(source)
    models: dict[str, ZINCCSGNNRegressorV1] = {}
    for variant in RECOVERY_VARIANTS:
        _set_seed(int(sha256_payload({"v3": variant, "seed": seed})[:12], 16) % (2**31 - 1))
        model = ZINCCSGNNRegressorV1(
            schema=schema,
            variant=variant,
            hidden_dim=64,
            num_layers=4,
            K=4,
            R=6,
            dropout=0.0,
            readout="sum",
        )
        _copy_state_subset(model, common)
        models[variant] = model
    return models


def widen_geodesic_path_mlps_v1(
    model: ZINCCSGNNRegressorV1,
    mlp_hidden_dim: int,
) -> None:
    width = int(mlp_hidden_dim)
    if width <= 0:
        raise ValueError("P-Wide path MLP width must be positive")
    if model.core.spec.variant != P_VARIANT or model.static_cycle_input is not None:
        raise ValueError("P-Wide override requires an unmodified geodesic-only core")
    hidden_dim = int(model.hidden_dim)
    for layer in model.core.layers:
        adapter = layer.path_adapter
        if adapter is None or layer.cycle_adapter is not None:
            raise ValueError("P-Wide override requires path-only layers")
        for level in adapter.hop_levels:
            adapter.projections[str(level)] = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim, width),
                torch.nn.GELU(),
                torch.nn.Linear(width, hidden_dim),
            )
        adapter.mlp_hidden_dim = width
    model.model_profile.update({
        "path_mlp_hidden_dim": width,
        "path_projection": "hop_specific_mlp_H_W_H",
        "width_override_implementation": "external_path_projection_width_override_v1",
    })


def build_mechanism_control_model_v1(
    schema: Mapping[str, Any],
    variant: str,
    seed: int,
) -> tuple[ZINCCSGNNRegressorV1, dict[str, Any]]:
    if (variant, int(seed)) not in INITIAL_RUN_MATRIX + CONDITIONAL_RUN_MATRIX:
        raise ValueError("variant/seed outside mechanism control matrix")
    references = _reference_models(schema, int(seed))
    reference_p = references[P_VARIANT]
    reference_full = references[FULL_VARIANT]
    _set_seed(int(sha256_payload({"mechanism_v1": variant, "seed": int(seed)})[:12], 16) % (2**31 - 1))
    if variant == P_WIDE_VARIANT:
        model = ZINCCSGNNRegressorV1(
            schema=schema,
            variant=variant,
            core_variant=P_VARIANT,
            hidden_dim=64,
            num_layers=4,
            K=4,
            R=6,
            dropout=0.0,
            readout="sum",
        )
        widen_geodesic_path_mlps_v1(model, P_WIDE_PATH_MLP_HIDDEN_DIM)
        _copy_state_subset(model, _common_state(reference_p))
    elif variant == STATIC_VARIANT:
        model = ZINCCSGNNRegressorV1(
            schema=schema,
            variant=variant,
            core_variant=P_VARIANT,
            static_cycle_lengths=STATIC_CYCLE_LENGTHS,
            static_cycle_mlp_hidden_dim=STATIC_CYCLE_MLP_HIDDEN_DIM,
            hidden_dim=64,
            num_layers=4,
            K=4,
            R=6,
            dropout=0.0,
            readout="sum",
        )
        compatible = {
            key: value.detach().cpu().clone()
            for key, value in reference_p.state_dict().items()
            if key in model.state_dict() and model.state_dict()[key].shape == value.shape
        }
        _copy_state_subset(model, compatible)
    else:
        raise ValueError(f"unknown mechanism control variant: {variant}")

    counts = {
        "control": parameter_count_report(model),
        "reference_p": parameter_count_report(reference_p),
        "reference_full": parameter_count_report(reference_full),
    }
    if counts["reference_full"]["total_trainable_parameters"] != FULL_PARAMETER_COUNT:
        raise RuntimeError("Full parameter count drift")
    if variant == P_WIDE_VARIANT:
        observed = counts["control"]["total_trainable_parameters"]
        relative_gap = abs(observed - FULL_PARAMETER_COUNT) / FULL_PARAMETER_COUNT
        if observed != P_WIDE_PARAMETER_COUNT or relative_gap > MAXIMUM_RELATIVE_PARAMETER_GAP:
            raise RuntimeError("P-Wide parameter matching failed")
    else:
        relative_gap = None
        if counts["control"]["total_trainable_parameters"] != STATIC_PARAMETER_COUNT:
            raise RuntimeError("StaticCycleCount parameter count drift")

    common_hashes = {
        name: _state_digest(_common_state(candidate))
        for name, candidate in {
            "control": model,
            "reference_p": reference_p,
            "reference_full": reference_full,
        }.items()
    }
    if len(set(common_hashes.values())) != 1:
        raise RuntimeError("common initialization mismatch")
    p_state = reference_p.state_dict()
    copied_p_keys = {
        key: value
        for key, value in model.state_dict().items()
        if key in p_state and p_state[key].shape == value.shape
    }
    initialization = {
        "initialization_schema_version": 1,
        "protocol_name": PROTOCOL_NAME,
        "seed": int(seed),
        "variant": variant,
        "common_initialization_sha256": common_hashes["control"],
        "common_initialization_sha256_by_variant": common_hashes,
        "p_compatible_state_sha256": _state_digest(copied_p_keys),
        "parameter_counts": counts,
        "p_wide_relative_parameter_gap_or_null": relative_gap,
        "control_model_identity": mechanism_model_identity_v1(variant),
    }
    return model, initialization


def full_reference_validation_by_seed_v1(
    protocol_path: str | Path = PROTOCOL_PATH,
) -> dict[int, float]:
    protocol = load_mechanism_protocol_v1(protocol_path)
    path = REPO_ROOT / protocol["source_lineage"]["frozen_full_validation_summary_path"]
    if file_sha256_v3(path) != protocol["source_lineage"]["frozen_full_validation_summary_sha256"]:
        raise ValueError("frozen Full summary digest mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("primary_per_seed", [])
    result = {int(row["seed"]): float(row["full_validation_mae"]) for row in rows}
    if tuple(sorted(result)) != tuple(range(10)):
        raise ValueError("frozen Full summary does not contain seeds 0 through 9")
    return result


def p_wide_expansion_authorized_v1(deltas: Sequence[float]) -> bool:
    observed = tuple(float(value) for value in deltas)
    return len(observed) == len(INITIAL_SEEDS) and all(value > 0.0 for value in observed)


def implementation_source_manifest_v1() -> dict[str, Any]:
    relative_paths = (
        PROTOCOL_RELATIVE_PATH,
        "codes/csgnn/neural_identity_v1.py",
        "codes/csgnn/neural_csgnn_v1.py",
        "codes/csgnn/zinc_regression_v1.py",
        "codes/csgnn/zinc_mechanism_controls_v1.py",
        "codes/experiments/run_zinc_mechanism_controls_v1.py",
        "codes/scripts/aggregate_zinc_mechanism_controls_v1.py",
        "codes/scripts/analyze_zinc_cycle_buckets_v1.py",
        "scripts/run_zinc_mechanism_controls_v1.sh",
    )
    files = [
        {
            "relative_path": relative,
            "sha256": file_sha256_v3(REPO_ROOT / relative),
        }
        for relative in relative_paths
    ]
    payload = {
        "source_manifest_schema_version": 1,
        "implementation_commit": git_value_v3("rev-parse", "HEAD"),
        "implementation_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
        "files": files,
    }
    payload["source_manifest_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload
