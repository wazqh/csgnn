from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .structural_compiler_v4 import StructuralCompilerV4Spec


NEURAL_SCHEMA_VERSION = 1
CORE_IMPLEMENTATION_ID = "csgnn_witness_incidence_neural_core"
CORE_IMPLEMENTATION_VERSION = "csgnn_neural_architecture_v1"


@dataclass(frozen=True)
class CSGNNNeuralArchitectureSpecV1:
    neural_schema_version: int
    core_implementation_id: str
    core_implementation_version: str
    variant: str
    hidden_dim: int
    num_layers: int
    base_gine_mlp_shape: tuple[int, ...]
    base_activation: str
    base_normalization: str
    base_residual: bool
    dropout: float
    path_enabled: bool
    path_hop_start: int
    path_hop_end: int
    path_aggregation: str
    path_projection: str
    path_normalization: str
    path_gate_type: str
    path_gate_init: float
    path_support_mask_position: str
    cycle_enabled: bool
    cycle_length_min: int
    cycle_length_max: int
    cycle_node_projection: str
    cycle_edge_projection: str
    cycle_edge_directed_aggregation: str
    cycle_token_mlp_shape: tuple[int, ...]
    cycle_incidence_aggregation: str
    cycle_incidence_mlp_shape: tuple[int, ...]
    cycle_normalization: str
    cycle_gate_type: str
    cycle_gate_init: float
    cycle_support_mask_position: str
    cycle_injection_frequency: str
    fusion_rule: str
    readout: str
    preencoded_node_input: bool
    preencoded_edge_input: bool

    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_neural_spec_json(spec: CSGNNNeuralArchitectureSpecV1 | Mapping[str, Any]) -> str:
    payload = spec.canonical_dict() if isinstance(spec, CSGNNNeuralArchitectureSpecV1) else dict(spec)
    ignored = {
        "alias",
        "aliases",
        "dataset",
        "dataset_name",
        "dataset_path",
        "filesystem_path",
        "optimizer",
        "learning_rate",
        "batch_size",
        "timestamp",
        "hostname",
        "runtime_telemetry",
    }
    canonical = {key: value for key, value in payload.items() if key not in ignored}
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def neural_architecture_sha256(spec: CSGNNNeuralArchitectureSpecV1 | Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_neural_spec_json(spec).encode("utf-8")).hexdigest()


def model_identity_hash(spec: CSGNNNeuralArchitectureSpecV1 | Mapping[str, Any]) -> str:
    return neural_architecture_sha256(spec)


def validate_neural_spec_against_v4_spec(
    neural_spec: CSGNNNeuralArchitectureSpecV1,
    v4_spec: StructuralCompilerV4Spec,
) -> bool:
    errors: list[str] = []
    if neural_spec.neural_schema_version != NEURAL_SCHEMA_VERSION:
        errors.append("neural_schema_version mismatch")
    if neural_spec.core_implementation_id != CORE_IMPLEMENTATION_ID:
        errors.append("core_implementation_id mismatch")
    if neural_spec.core_implementation_version != CORE_IMPLEMENTATION_VERSION:
        errors.append("core_implementation_version mismatch")
    if neural_spec.path_enabled:
        if neural_spec.path_hop_start != v4_spec.path_hop_start:
            errors.append("path_hop_start mismatch")
        if neural_spec.path_hop_end != v4_spec.path_hop_end:
            errors.append("path_hop_end mismatch")
    if neural_spec.cycle_enabled:
        if neural_spec.cycle_length_min != v4_spec.cycle_length_min:
            errors.append("cycle_length_min mismatch")
        if neural_spec.cycle_length_max != v4_spec.cycle_length_max:
            errors.append("cycle_length_max mismatch")
    if not neural_spec.preencoded_node_input or not neural_spec.preencoded_edge_input:
        errors.append("neural core requires preencoded node and edge inputs")
    if errors:
        raise ValueError("; ".join(errors))
    return True


def make_neural_architecture_spec_v1(
    *,
    variant: str,
    hidden_dim: int,
    num_layers: int,
    K: int,
    R: int,
    dropout: float = 0.0,
    readout: str = "sum",
    path_enabled: bool | None = None,
    cycle_enabled: bool | None = None,
    path_gate_init: float = 0.1,
    cycle_gate_init: float = 0.1,
) -> CSGNNNeuralArchitectureSpecV1:
    if variant == "base_gine":
        path_enabled = False if path_enabled is None else path_enabled
        cycle_enabled = False if cycle_enabled is None else cycle_enabled
    elif variant == "hop_gine_geodesic":
        path_enabled = True if path_enabled is None else path_enabled
        cycle_enabled = False if cycle_enabled is None else cycle_enabled
    elif variant == "cc_witness_gine":
        path_enabled = False if path_enabled is None else path_enabled
        cycle_enabled = True if cycle_enabled is None else cycle_enabled
    elif variant in {"full_csgnn_geodesic_cc", "parameter_matched_base_gine"}:
        path_enabled = True if path_enabled is None else path_enabled
        cycle_enabled = True if cycle_enabled is None else cycle_enabled
    else:
        raise ValueError(f"unknown neural architecture variant: {variant}")
    hidden_dim = int(hidden_dim)
    return CSGNNNeuralArchitectureSpecV1(
        neural_schema_version=NEURAL_SCHEMA_VERSION,
        core_implementation_id=CORE_IMPLEMENTATION_ID,
        core_implementation_version=CORE_IMPLEMENTATION_VERSION,
        variant=variant,
        hidden_dim=hidden_dim,
        num_layers=int(num_layers),
        base_gine_mlp_shape=(hidden_dim, 2 * hidden_dim, hidden_dim),
        base_activation="GELU",
        base_normalization="LayerNorm",
        base_residual=True,
        dropout=float(dropout),
        path_enabled=bool(path_enabled),
        path_hop_start=2,
        path_hop_end=int(K),
        path_aggregation="sum",
        path_projection="hop_specific_mlp_H_2H_H",
        path_normalization="LayerNorm",
        path_gate_type="direct_learnable_scalar",
        path_gate_init=float(path_gate_init),
        path_support_mask_position="after_projection_bias_norm_and_gate",
        cycle_enabled=bool(cycle_enabled),
        cycle_length_min=3,
        cycle_length_max=int(R),
        cycle_node_projection="Linear_H_H",
        cycle_edge_projection="Linear_H_H",
        cycle_edge_directed_aggregation="mean_all_mapped_original_directed_instances",
        cycle_token_mlp_shape=(3 * hidden_dim, 2 * hidden_dim, hidden_dim),
        cycle_incidence_aggregation="sum_by_node_cycle_incidence",
        cycle_incidence_mlp_shape=(hidden_dim, 2 * hidden_dim, hidden_dim),
        cycle_normalization="LayerNorm",
        cycle_gate_type="direct_learnable_scalar",
        cycle_gate_init=float(cycle_gate_init),
        cycle_support_mask_position="after_projection_bias_norm_and_gate",
        cycle_injection_frequency="per_layer_synchronous_from_h_t",
        fusion_rule="base_next_plus_enabled_path_delta_plus_enabled_cycle_delta",
        readout=readout,
        preencoded_node_input=True,
        preencoded_edge_input=True,
    )
