from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_PATH = REPO_ROOT / "configs" / "csgnn_paper_mainline_v1.yaml"


class ChannelState(Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"


class ClaimBoundary(Enum):
    PROHIBITED = "prohibited"
    CONDITIONAL = "conditional"
    ALLOWED = "allowed"


@dataclass(frozen=True)
class TheoryContract:
    global_determinacy_status: str
    global_determinacy_reason: str
    used_as_primary_expressiveness_claim: bool
    shortest_walk_status: str
    cp_distance_relation: str
    flat_cp_allowed: bool
    refinement_relation: str
    unconditional_strictness_allowed: bool


@dataclass(frozen=True)
class TopologyContract:
    original_edges_retained: bool
    original_edge_message_passing: bool
    default_backbone: str
    physical_edge_deletion_allowed: bool
    chemical_bond_removal_claim_allowed: bool
    pruned_object: str
    required_mainline_wording: str


@dataclass(frozen=True)
class PathContract:
    main_name: str
    implementation: str
    hop_start: int
    representation: str
    aggregation: str
    hop_projection_required: bool
    empty_support_update: str
    distance_flattening_allowed: bool
    path_sequence_lstm_allowed: bool


@dataclass(frozen=True)
class CycleWitnessContract:
    main_representation: str
    witness_definition: str
    duplicate_witnesses: str
    rotation_reversal_invariant: bool
    zero_incident_cycles_update: str
    main_injection: str
    main_normalization: str
    length_bin_main_allowed: bool
    lstm_allowed: bool


@dataclass(frozen=True)
class FusionContract:
    original_edge_channel_always_active: bool
    structural_channels_are_additions: bool
    zero_support_exact_base_behavior: bool
    no_post_backbone_only: bool
    parameter_matched_base_required: bool
    implemented_in_D11A: bool


@dataclass(frozen=True)
class MainlineVariantContract:
    name: str
    edge_channel: bool
    hop_channel: bool
    cycle_witness_channel: bool
    scientific_role: str | None = None
    training_approved: bool = False


@dataclass(frozen=True)
class DeterministicExperimentContract:
    stage: str
    methods: tuple[str, ...]
    cases: tuple[str, ...]
    strictness_claim_enabled: bool


@dataclass(frozen=True)
class CoverageCostContract:
    label_free: bool
    candidate_K: tuple[int, ...]
    candidate_R: tuple[int, ...]
    historical_k11_automatic_default_allowed: bool
    complete: bool


@dataclass(frozen=True)
class NeuralStageContract:
    name: str
    approved: bool
    variants: tuple[str, ...]
    seeds: tuple[int, ...]
    metric_direction: str | None = None
    validation_only: bool | None = None
    test_descriptive_only: bool | None = None


REQUIRED_TOP_LEVEL_SECTIONS = (
    "schema",
    "source_lineage",
    "theory_contract",
    "claim_boundaries",
    "topology_contract",
    "path_contract",
    "cycle_contract",
    "fusion_contract",
    "model_variants",
    "deprecated_variants",
    "deterministic_experiments",
    "coverage_cost_selection",
    "neural_experiment_stages",
    "statistical_policy",
    "efficiency_policy",
    "qualitative_case_studies",
    "review_response_map",
    "implementation_gates",
    "execution_approvals",
)

MAINLINE_VARIANT_NAMES = (
    "base_gine",
    "hop_gine_geodesic",
    "cc_witness_gine",
    "full_csgnn_geodesic_cc",
    "parameter_matched_base_gine",
)
DEPRECATED_VARIANT_NAMES = (
    "corrected_full_cem_K3_R6",
    "reconstruction_gine_cc_lenbin_R11",
    "full_cem_bfs_cc",
    "paperlike_gin_cc_R11",
    "legacy_csgnn_original",
)
PROHIBITED_CLAIMS = (
    "chordless paths alone strictly surpass k-hop GNNs",
    "universally stronger than 3-WL",
    "minimal sufficient topological basis",
    "every chord is uninformative",
    "universal benefit on all graph domains",
    "predictive SOTA validates a theorem",
)
DETERMINISTIC_METHODS = (
    "1-WL",
    "flat-CP refinement",
    "shortest-path k-hop refinement",
    "stratified-CP refinement",
    "CC-length refinement",
    "CC-witness-incidence refinement",
    "full stratified-CP + CC-witness refinement",
)
ZINC_STAGE_VARIANTS = (
    "base_gine",
    "hop_gine_geodesic",
    "cc_witness_gine",
    "full_csgnn_geodesic_cc",
)


def load_mainline_lock(path: str | Path = DEFAULT_LOCK_PATH) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("mainline lock must load to a mapping")
    return payload


def _require(errors: list[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def _as_bool(value: Any) -> bool:
    return value is True


def _variant_entries(lock: dict[str, Any]) -> dict[str, Any]:
    variants = copy.deepcopy(lock.get("model_variants", {}))
    variants.pop("future_ablations", None)
    variants.pop("ablations_are_not_mainline_variants", None)
    return variants


def _build_variant(name: str, payload: dict[str, Any]) -> MainlineVariantContract:
    return MainlineVariantContract(
        name=name,
        edge_channel=bool(payload.get("edge_channel")),
        hop_channel=bool(payload.get("hop_channel")),
        cycle_witness_channel=bool(payload.get("cycle_witness_channel")),
        scientific_role=payload.get("scientific_role") or payload.get("role"),
        training_approved=bool(payload.get("training_approved")),
    )


def get_mainline_variant(name: str, lock: dict[str, Any] | None = None) -> MainlineVariantContract:
    payload = _variant_entries(lock or load_mainline_lock())
    if name not in payload:
        raise KeyError(f"unknown mainline variant: {name}")
    return _build_variant(name, payload[name])


def validate_variant_against_mainline(variant: MainlineVariantContract | dict[str, Any]) -> MainlineVariantContract:
    if isinstance(variant, dict):
        if "name" not in variant:
            raise ValueError("variant mapping must include name")
        contract = _build_variant(str(variant["name"]), variant)
    else:
        contract = variant
    expected = get_mainline_variant(contract.name)
    if contract != expected:
        raise ValueError(f"variant {contract.name} does not match mainline registry")
    if contract.training_approved:
        raise ValueError(f"variant {contract.name} is not approved for training")
    return contract


def mainline_lock_digest(lock: dict[str, Any]) -> str:
    canonical = json.dumps(lock, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_mainline_lock(lock: dict[str, Any]) -> dict[str, bool]:
    errors: list[str] = []

    _require(errors, tuple(lock.keys()) == REQUIRED_TOP_LEVEL_SECTIONS, "top-level sections must match required order")
    _require(errors, lock.get("schema", {}).get("version") == 1, "schema.version must be 1")
    source = lock.get("source_lineage", {})
    _require(errors, bool(source.get("parent_commit")), "source lineage must include parent_commit")
    _require(errors, bool(source.get("parent_tree")), "source lineage must include parent_tree")

    theory = lock.get("theory_contract", {})
    global_cp = theory.get("chordless_path_global_determinacy", {})
    _require(errors, global_cp.get("status") == "true_but_trivial", "global CP determinacy must be true_but_trivial")
    _require(errors, global_cp.get("reason") == "every original edge is a length-1 chordless path", "global CP determinacy reason mismatch")
    _require(errors, global_cp.get("used_as_primary_expressiveness_claim") is False, "global CP determinacy cannot be primary claim")
    _require(errors, theory.get("shortest_walk_is_chordless", {}).get("status") == "accepted", "shortest-walk lemma must be accepted")
    _require(errors, theory.get("chordless_geodesic_distance", {}).get("relation_to_graph_distance") == "exactly_equal", "CP distance must equal graph distance")
    strata = theory.get("exact_hop_strata", {})
    _require(errors, strata.get("recoverable_from_chordless_paths") is True, "exact-hop strata must be recoverable")
    _require(errors, set(strata.get("implementation_allowed", [])) == {"truncated_bfs", "equivalent_exact_distance_algorithm"}, "exact-hop implementation options mismatch")
    _require(errors, theory.get("flat_cp_aggregation", {}).get("allowed_in_main_model") is False, "flat CP aggregation must be disallowed")
    refinement = theory.get("stratified_refinement", {})
    _require(errors, refinement.get("relation") == "non_strict_refinement", "stratified refinement must be non-strict")
    _require(errors, set(refinement.get("assumptions", [])) == {"injective multiset aggregation", "injective update", "exact per-hop strata"}, "refinement assumptions mismatch")
    strictness = theory.get("strictness", {})
    _require(errors, strictness.get("unconditional_general_claim_allowed") is False, "unconditional strictness must be disabled")
    _require(errors, strictness.get("empirical_claim_type") == "conditional_empirical_separation", "strictness empirical claim type mismatch")
    _require(errors, tuple(theory.get("prohibited_claims", [])) == PROHIBITED_CLAIMS, "prohibited claims mismatch")

    topo = lock.get("topology_contract", {})
    _require(errors, topo.get("original_edges_retained", {}).get("required") is True, "original edges must be retained")
    _require(errors, topo.get("original_edge_message_passing", {}).get("required") is True, "original edge message passing required")
    _require(errors, topo.get("original_edge_message_passing", {}).get("default_backbone") == "GINE", "default backbone must be GINE")
    _require(errors, topo.get("physical_edge_deletion", {}).get("allowed") is False, "physical edge deletion must be disallowed")
    _require(errors, topo.get("chemical_bond_removal_claim", {}).get("allowed") is False, "chemical bond removal claim must be disallowed")
    _require(errors, topo.get("pruned_object") == "structural_witnesses", "pruned object must be structural_witnesses")
    _require(
        errors,
        topo.get("required_mainline_wording") == "CSGNN retains all original graph edges and prunes only redundant higher-order structural witnesses.",
        "topology wording mismatch",
    )
    _require(errors, topo.get("future_model_without_original_edge_message_passing", {}).get("mainline_validator_must_fail") is True, "future no-edge model must fail")

    path = lock.get("path_contract", {})
    _require(errors, path.get("main_name") == "geodesic_hop_strata", "path main name mismatch")
    _require(errors, path.get("theoretical_interpretation") == "exact-hop strata witnessed by shortest chordless paths", "path interpretation mismatch")
    _require(errors, path.get("implementation") == "exact shortest-path layers", "path implementation mismatch")
    _require(errors, path.get("allowed_hops", {}).get("start") == 2, "path must start at hop 2")
    _require(errors, path.get("representation") == "per_hop_endpoint_multisets", "path representation mismatch")
    aggregation = path.get("aggregation", {})
    _require(errors, aggregation.get("main") == "GIN-style sum aggregation", "path aggregation mismatch")
    _require(errors, aggregation.get("requires_hop_specific_or_hop-conditioned_projection") is True, "path hop projection required")
    _require(errors, aggregation.get("empty_support_update") == "exact_zero", "path empty support must be exact_zero")
    _require(errors, path.get("distance_flattening", {}).get("allowed") is False, "path flattening must be disallowed")
    _require(errors, path.get("path_sequence_lstm", {}).get("allowed") is False, "path LSTM must be disallowed")
    _require(errors, path.get("exhaustive_induced_path_enumeration", {}).get("required_for_main_model") is False, "exhaustive path enumeration cannot be required")

    cycle = lock.get("cycle_contract", {})
    _require(errors, cycle.get("main_representation") == "chordless_cycle_witness_incidence", "cycle main representation mismatch")
    _require(errors, cycle.get("witness_definition") == "canonical induced cycle of length 3..R", "cycle witness definition mismatch")
    _require(errors, cycle.get("radius_R_selected") is False, "R must not be selected yet")
    _require(errors, set(cycle.get("canonicalization", {}).get("invariant_to", [])) == {"cyclic rotation", "orientation reversal"}, "cycle canonical invariance mismatch")
    _require(errors, cycle.get("canonicalization", {}).get("duplicate_witnesses") == "forbidden", "duplicate cycle witnesses must be forbidden")
    props = cycle.get("required_properties", {})
    for key in (
        "permutation_invariant_at_graph_level",
        "rotation_reversal_invariant_at_witness_level",
        "multiplicity_preserving",
        "cycle_identity_retained_until_node_incidence_aggregation",
        "no_constant_leakage_for_unsupported_nodes",
        "no_serialized_clique_style_cc_edge_payload_unless_future_contract_consumes_it",
    ):
        _require(errors, props.get(key) is True, f"cycle property {key} must be true")
    _require(errors, props.get("zero_incident_cycles_update") == "exact_zero", "zero incident cycles must give exact_zero")
    _require(errors, cycle.get("main_injection") == "per GNN layer", "cycle injection must be per GNN layer")
    _require(errors, cycle.get("main_normalization") == "LayerNorm after structural projection", "cycle normalization mismatch")
    _require(errors, cycle.get("main_gate", {}).get("function_class_must_permit_zero_contribution") is True, "cycle gate must permit zero")
    _require(errors, cycle.get("length_bin_encoding", {}).get("main_model_allowed") is False, "length-bin cannot be main model")
    _require(errors, cycle.get("LSTM", {}).get("allowed") is False, "cycle LSTM must be disallowed")

    fusion = lock.get("fusion_contract", {})
    requirements = fusion.get("requirements", {})
    for key in (
        "original_edge_channel_always_active",
        "structural_channels_are_additions_not_replacements",
        "path_cycle_treatment_independently_disableable",
        "zero_structural_support_produces_exact_base_behavior_at_node",
        "all_treatment_variants_share_same_base_gine_stack",
        "no_post_backbone_only_structural_injection_in_main_model",
        "parameter_matched_base_available_for_final_ablations",
        "active_inactive_parameter_accounting_mandatory",
    ):
        _require(errors, requirements.get(key) is True, f"fusion requirement {key} must be true")
    _require(errors, fusion.get("implemented_in_D11A") is False, "fusion implementation must remain false in D.11A")

    variants = _variant_entries(lock)
    _require(errors, tuple(variants.keys()) == MAINLINE_VARIANT_NAMES, "mainline variant names/order mismatch")
    expected_channels = {
        "base_gine": (True, False, False),
        "hop_gine_geodesic": (True, True, False),
        "cc_witness_gine": (True, False, True),
        "full_csgnn_geodesic_cc": (True, True, True),
        "parameter_matched_base_gine": (True, False, False),
    }
    for name, expected in expected_channels.items():
        payload = variants.get(name, {})
        observed = (payload.get("edge_channel"), payload.get("hop_channel"), payload.get("cycle_witness_channel"))
        _require(errors, observed == expected, f"{name} channel contract mismatch")
        _require(errors, payload.get("training_approved") is False, f"{name} training must not be approved")
    _require(errors, lock.get("model_variants", {}).get("ablations_are_not_mainline_variants") is True, "ablations must stay outside mainline registry")

    deprecated = lock.get("deprecated_variants", {})
    for name in ("implementation_deletion_approved", "historical_artifact_mutation_approved"):
        _require(errors, deprecated.get(name) is False, f"{name} must be false")
    deprecated_entries = {k: v for k, v in deprecated.items() if isinstance(v, dict)}
    _require(errors, tuple(deprecated_entries.keys()) == DEPRECATED_VARIANT_NAMES, "deprecated variants mismatch")
    for name, payload in deprecated_entries.items():
        _require(errors, payload.get("historical_or_negative_reference") is True, f"{name} must be historical/negative")
        _require(errors, payload.get("approved_for_new_training") is False, f"{name} cannot be approved for training")
        _require(errors, payload.get("approved_for_final_seeds") is False, f"{name} cannot be approved for final seeds")
        _require(errors, payload.get("paper_mainline_variant") is False, f"{name} cannot be paper mainline")

    deterministic = lock.get("deterministic_experiments", {})
    _require(errors, deterministic.get("stage") == "D.11C", "deterministic stage must be D.11C")
    _require(errors, deterministic.get("must_complete_before_neural_pilot") is True, "deterministic experiments must precede neural pilot")
    _require(errors, tuple(deterministic.get("required_methods", [])) == DETERMINISTIC_METHODS, "deterministic methods mismatch")
    cases = deterministic.get("required_cases", {})
    for key in ("P4_vs_K1_3", "Graph8c", "EXP_pairs", "strongly_regular_graph_families", "Shrikhande_vs_4x4_rook_graph"):
        _require(errors, key in cases, f"missing deterministic case {key}")
    _require(errors, cases.get("P4_vs_K1_3", {}).get("flat_CP") == "fails under the documented k condition", "P4/K1,3 flat CP expectation mismatch")
    _require(errors, cases.get("P4_vs_K1_3", {}).get("stratified_CP") == "preserves hop separation", "P4/K1,3 stratified expectation mismatch")
    _require(errors, cases.get("Graph8c", {}).get("all_non_isomorphic_graphs") is True, "Graph8c must include all non-isomorphic graphs")
    _require(errors, cases.get("Graph8c", {}).get("no_neural_embedding_threshold") is True, "Graph8c cannot use neural threshold")
    _require(errors, cases.get("Shrikhande_vs_4x4_rook_graph", {}).get("do_not_assume_length_bins_distinguish_it") is True, "SR audit must not assume length bins")
    _require(errors, deterministic.get("strictness_claim_enabled") is False, "strictness must remain disabled")

    coverage = lock.get("coverage_cost_selection", {})
    _require(errors, coverage.get("label_free") is True, "coverage selection must be label-free")
    _require(errors, coverage.get("candidate_K") == [2, 3, 4], "candidate K mismatch")
    _require(errors, coverage.get("candidate_R") == [4, 5, 6, 8, 10], "candidate R mismatch")
    _require(errors, coverage.get("historical_k11_automatic_default_allowed") is False, "historical k=11 default must be rejected")
    _require(errors, set(coverage.get("forbidden_inputs", [])) == {"labels", "validation metrics", "test metrics"}, "coverage forbidden inputs mismatch")
    _require(errors, coverage.get("selection_rule_predeclared") is True, "coverage selection rule must be predeclared")
    _require(errors, coverage.get("complete") is False, "coverage-cost must remain incomplete now")

    stages = lock.get("neural_experiment_stages", {})
    stage1 = stages.get("stage_1_zinc_12k_pilot", {})
    _require(errors, stage1.get("approved") is False, "ZINC pilot training must not be approved")
    _require(errors, tuple(stage1.get("variants", [])) == ZINC_STAGE_VARIANTS, "ZINC pilot variants mismatch")
    _require(errors, stage1.get("seeds") == [0, 1, 2], "ZINC pilot seeds mismatch")
    primary = stage1.get("primary_comparison", {})
    _require(errors, primary == {"treatment": "full_csgnn_geodesic_cc", "control": "hop_gine_geodesic"}, "ZINC primary comparison mismatch")
    _require(errors, stage1.get("metric", {}).get("direction") == "lower_is_better", "ZINC metric direction must be explicit")
    _require(errors, stage1.get("decision", {}).get("validation_only") is True, "ZINC decision must be validation-only")
    _require(errors, stage1.get("decision", {}).get("test_descriptive_only") is True, "ZINC test must be descriptive only")
    for name, stage in stages.items():
        _require(errors, stage.get("approved") is False, f"{name} must not be approved")

    stats = lock.get("statistical_policy", {})
    _require(errors, stats.get("pilot", {}).get("seed_count") == 3, "pilot seed count must be 3")
    _require(errors, stats.get("pilot", {}).get("significance_claim_allowed") is False, "pilot significance must be disallowed")
    _require(errors, stats.get("final", {}).get("minimum_predefined_seeds_or_paired_folds") == 10, "final minimum seeds/folds mismatch")
    _require(errors, stats.get("forbidden", {}).get("significance_from_n3") is True, "n=3 significance must be forbidden")
    _require(errors, stats.get("forbidden", {}).get("paired_test_against_external_mean_std_only") is True, "external mean/std paired test must be forbidden")

    efficiency = lock.get("efficiency_policy", {})
    for key in ("structural_preprocessing", "training", "inference", "amortized"):
        _require(errors, bool(efficiency.get(key)), f"efficiency policy missing {key}")
    _require(errors, efficiency.get("training_only_time_as_total_cost_allowed") is False, "training-only time cannot be total cost")

    qualitative = lock.get("qualitative_case_studies", {})
    _require(errors, "naphthalene" in qualitative.get("required_future_molecules", []), "naphthalene case study required")
    _require(errors, "decalin" in " ".join(qualitative.get("required_future_molecules", [])), "fused bicyclic example required")
    _require(
        errors,
        qualitative.get("required_caption_statement") == "No molecular bond is removed; only redundant higher-order witnesses are excluded.",
        "molecule caption statement mismatch",
    )

    review = lock.get("review_response_map", {})
    for key in (
        "chemically_meaningful_chord_edges_may_be_removed",
        "statistical_significance_and_small_gains",
        "modern_baselines_missing",
        "LSTM_confounds_ZINC",
        "preprocessing_cost_omitted",
        "large_scale_datasets_missing",
        "implementation_symbols_unclear",
    ):
        _require(errors, key in review and bool(review[key].get("resolution")), f"review response missing {key}")

    gates = lock.get("implementation_gates", {})
    expected_gates = {
        "semantic_lock_complete": True,
        "theory_alignment_complete": True,
        "topology_preservation_complete": True,
        "path_contract_complete": True,
        "cycle_witness_contract_complete": True,
        "experiment_design_complete": True,
        "structural_compiler_v4_complete": True,
        "cycle_witness_encoding_status": "adequate",
        "strictness_claim_status": "verified_on_finite_benchmark_only",
        "neural_model_implemented": True,
        "implementation_complete": False,
        "deterministic_experiments_complete": True,
        "coverage_cost_complete": True,
        "real_dataset_neural_adapter_implemented": True,
        "real_dataset_cache_build_approved": True,
        "full_v4_cache_complete": True,
        "full_v4_cache_strictly_validated": True,
        "tiny_cpu_integration_complete": True,
        "zinc_pilot_v1_approval_invalidated": True,
        "zinc_pilot_v1_approval_usable": False,
        "zinc_pilot_v2_production_path_complete": False,
        "zinc_pilot_v2_approval_invalidated": True,
        "zinc_pilot_v2_approval_usable": False,
        "zinc_pilot_v2_execution_approved": False,
        "zinc_pilot_v3_production_path_complete": True,
        "deterministic_dataloader_complete": True,
        "structure_preload_once_complete": True,
        "checkpoint_contract_complete": True,
        "rng_restore_complete": True,
        "strict_resume_complete": True,
        "completed_run_reuse_guard_complete": True,
        "test_data_firewall_complete": True,
        "test_once_complete": True,
        "run_finalization_complete": True,
        "completion_validation_complete": True,
        "blocked_decision_states_complete": True,
        "cpu_training_smoke_v3_complete": True,
        "production_contract_smoke_v3_complete": True,
        "zinc_pilot_v3_approved": False,
        "zinc_pilot_v3_approval_invalidated": True,
        "zinc_pilot_v3_approval_usable": False,
        "zinc_pilot_v3_execution_approved": False,
        "zinc_pilot_v3_complete": False,
        "zinc_cycle_runtime_vectorized": False,
        "zinc_cycle_runtime_cpu_equivalence_complete": False,
        "zinc_cycle_runtime_cuda_equivalence_complete": False,
        "zinc_cycle_runtime_performance_gate_complete": False,
        "zinc_pilot_v4_approved": False,
        "zinc_pilot_v4_complete": False,
        "prediction_head_implemented": True,
        "training_runner_implemented": True,
        "cpu_training_smoke_complete": True,
        "production_contract_smoke_complete": True,
        "zinc_three_seed_pilot_v2_approved": False,
        "zinc_three_seed_pilot_v2_complete": False,
        "gpu_execution_approved": False,
        "gpu_pilot_execution_approved": False,
        "final_seed_execution_approved": False,
        "pruning_specificity_execution_approved": False,
        "automatic_postprocessing_approved": False,
        "automatic_next_phase_approved": False,
        "neural_training_approved": False,
        "general_neural_training_approved": False,
        "paper_exact_reproduction_approved": False,
        "zinc_pilot_v2_protocol_path": "configs/csgnn_zinc_pilot_protocol_v2.yaml",
        "zinc_pilot_v2_approval_path": "configs/csgnn_zinc_pilot_approval_v2.yaml",
        "zinc_pilot_v2_implementation_commit": "ba76b5ba4ed066cb70d875e1470797c42f13284c",
        "zinc_pilot_v2_implementation_tree": "594abcea60588aa2aae29c31d18b8d74b9d4a8f9",
        "zinc_pilot_v2_cpu_smoke_evidence_sha256": "a63b5d569335d198121bafedea6dab4d2d7914020d2e138fbef19db17704ce07",
        "zinc_pilot_v2_contract_smoke_evidence_sha256": "28dc7a602a8664805c2a28a9141ec5fc274ff1b649002a296d17621b1c4b24a2",
        "zinc_pilot_v3_protocol_path": "configs/csgnn_zinc_pilot_protocol_v3.yaml",
        "zinc_pilot_v3_protocol_sha256": "8f3e30aec47da4d29f44bcea6c5f9be5c5a6662a6b642a66f1198bae74e5b234",
        "zinc_pilot_v3_approval_path": "configs/csgnn_zinc_pilot_approval_v3.yaml",
        "zinc_pilot_v3_approval_sha256": "1dbe798ad0a573c0afff3b9d74e99fa168cd7e69b0b06d5a222b2d0ffbea7f3e",
        "zinc_pilot_v3_implementation_commit": "6875cdb01c91a6a86ddb4d8fc2f25a0e3d068358",
        "zinc_pilot_v3_implementation_tree": "eff27c1e8ea7e1ffac39b8a40708a91d49df4b7c",
        "zinc_pilot_v3_cpu_smoke_evidence_path": "results/csgnn/zinc_pilot_v3/cpu_smoke/cpu_smoke_evidence.json",
        "zinc_pilot_v3_cpu_smoke_evidence_sha256": "f7f54ad2a37c2d1ad3c0865b4937c585dd3dbeeda28392a9ff635fd7e27f4159",
        "zinc_pilot_v3_contract_smoke_evidence_path": "results/csgnn/zinc_pilot_v3/contract_smoke/contract_smoke_evidence.json",
        "zinc_pilot_v3_contract_smoke_evidence_sha256": "cc2d67817f86a35398ae9e2b09ae8d456f7aaab50adcecf7df63dc508778ba65",
        "selected_zinc_K": 4,
        "selected_zinc_R": 6,
        "accepted_zinc_cache_root_digest": "d0147d285a458653dbd1c044096c8c168d8383357655cc8e63f07b1f8c4b0f47",
        "accepted_zinc_cache_collection_integrity_sha256": "f4621e37ac119e22c65ec31f22ee5a09b58c55d905a2a1ce78f55f55b01b859f",
        "accepted_zinc_cache_acceptance_path": "configs/csgnn_zinc_v4_cache_acceptance_v2.yaml",
    }
    _require(errors, gates == expected_gates, "implementation gates mismatch")
    approvals = lock.get("execution_approvals", {})
    _require(errors, approvals and all(value is False for value in approvals.values()), "all execution approvals must be false")

    if errors:
        raise ValueError("; ".join(errors))
    return expected_gates.copy()


def build_contracts(lock: dict[str, Any]) -> dict[str, Any]:
    validate_mainline_lock(lock)
    theory = lock["theory_contract"]
    topology = lock["topology_contract"]
    path = lock["path_contract"]
    cycle = lock["cycle_contract"]
    fusion = lock["fusion_contract"]
    deterministic = lock["deterministic_experiments"]
    coverage = lock["coverage_cost_selection"]
    stage1 = lock["neural_experiment_stages"]["stage_1_zinc_12k_pilot"]
    return {
        "theory": TheoryContract(
            global_determinacy_status=theory["chordless_path_global_determinacy"]["status"],
            global_determinacy_reason=theory["chordless_path_global_determinacy"]["reason"],
            used_as_primary_expressiveness_claim=theory["chordless_path_global_determinacy"]["used_as_primary_expressiveness_claim"],
            shortest_walk_status=theory["shortest_walk_is_chordless"]["status"],
            cp_distance_relation=theory["chordless_geodesic_distance"]["relation_to_graph_distance"],
            flat_cp_allowed=theory["flat_cp_aggregation"]["allowed_in_main_model"],
            refinement_relation=theory["stratified_refinement"]["relation"],
            unconditional_strictness_allowed=theory["strictness"]["unconditional_general_claim_allowed"],
        ),
        "topology": TopologyContract(
            original_edges_retained=topology["original_edges_retained"]["required"],
            original_edge_message_passing=topology["original_edge_message_passing"]["required"],
            default_backbone=topology["original_edge_message_passing"]["default_backbone"],
            physical_edge_deletion_allowed=topology["physical_edge_deletion"]["allowed"],
            chemical_bond_removal_claim_allowed=topology["chemical_bond_removal_claim"]["allowed"],
            pruned_object=topology["pruned_object"],
            required_mainline_wording=topology["required_mainline_wording"],
        ),
        "path": PathContract(
            main_name=path["main_name"],
            implementation=path["implementation"],
            hop_start=path["allowed_hops"]["start"],
            representation=path["representation"],
            aggregation=path["aggregation"]["main"],
            hop_projection_required=path["aggregation"]["requires_hop_specific_or_hop-conditioned_projection"],
            empty_support_update=path["aggregation"]["empty_support_update"],
            distance_flattening_allowed=path["distance_flattening"]["allowed"],
            path_sequence_lstm_allowed=path["path_sequence_lstm"]["allowed"],
        ),
        "cycle": CycleWitnessContract(
            main_representation=cycle["main_representation"],
            witness_definition=cycle["witness_definition"],
            duplicate_witnesses=cycle["canonicalization"]["duplicate_witnesses"],
            rotation_reversal_invariant=cycle["required_properties"]["rotation_reversal_invariant_at_witness_level"],
            zero_incident_cycles_update=cycle["required_properties"]["zero_incident_cycles_update"],
            main_injection=cycle["main_injection"],
            main_normalization=cycle["main_normalization"],
            length_bin_main_allowed=cycle["length_bin_encoding"]["main_model_allowed"],
            lstm_allowed=cycle["LSTM"]["allowed"],
        ),
        "fusion": FusionContract(
            original_edge_channel_always_active=fusion["requirements"]["original_edge_channel_always_active"],
            structural_channels_are_additions=fusion["requirements"]["structural_channels_are_additions_not_replacements"],
            zero_support_exact_base_behavior=fusion["requirements"]["zero_structural_support_produces_exact_base_behavior_at_node"],
            no_post_backbone_only=fusion["requirements"]["no_post_backbone_only_structural_injection_in_main_model"],
            parameter_matched_base_required=fusion["requirements"]["parameter_matched_base_available_for_final_ablations"],
            implemented_in_D11A=fusion["implemented_in_D11A"],
        ),
        "variants": tuple(get_mainline_variant(name, lock) for name in MAINLINE_VARIANT_NAMES),
        "deterministic": DeterministicExperimentContract(
            stage=deterministic["stage"],
            methods=tuple(deterministic["required_methods"]),
            cases=tuple(deterministic["required_cases"].keys()),
            strictness_claim_enabled=deterministic["strictness_claim_enabled"],
        ),
        "coverage_cost": CoverageCostContract(
            label_free=coverage["label_free"],
            candidate_K=tuple(coverage["candidate_K"]),
            candidate_R=tuple(coverage["candidate_R"]),
            historical_k11_automatic_default_allowed=coverage["historical_k11_automatic_default_allowed"],
            complete=coverage["complete"],
        ),
        "zinc_stage": NeuralStageContract(
            name="stage_1_zinc_12k_pilot",
            approved=stage1["approved"],
            variants=tuple(stage1["variants"]),
            seeds=tuple(stage1["seeds"]),
            metric_direction=stage1["metric"]["direction"],
            validation_only=stage1["decision"]["validation_only"],
            test_descriptive_only=stage1["decision"]["test_descriptive_only"],
        ),
    }
