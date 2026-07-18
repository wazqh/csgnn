from __future__ import annotations

from dataclasses import dataclass
from typing import Any


MOLHIV_IMPLEMENTATION_VERSION = "molhiv_contracts_v1"
CORRECTED_ZERO_SUPPORT_IMPLEMENTATION_VERSION = "molhiv_contracts_v2_zero_support_exact"

MODEL_FAMILIES = frozenset({
    "current_gine",
    "corrected_gine",
    "generic_csgnn_reconstruction",
})
PATH_SUPPORT_SEMANTICS = frozenset({
    "none",
    "bfs_exact_hops_1_to_K",
    "bfs_exact_hops_2_to_K",
})
CC_SEMANTICS = frozenset({
    "none",
    "cycle_length_3_to_R_binary_logcount",
    "cycle_length_4_to_11_binary",
})
STRUCTURAL_PLACEMENTS = frozenset({
    "none",
    "post_backbone_once",
    "inside_generic_csgnn_layers",
})


@dataclass(frozen=True)
class MolHIVVariantContract:
    name: str
    canonical_name: str
    model_family: str
    backbone_implementation: str
    use_pathmask: bool
    path_support_semantics: str
    path_hop_start: int
    path_hop_end_source: str
    path_aggregation: str
    path_channel_norm: str
    use_ccfeat: bool
    cc_encoding: str
    cc_length_bins_source: str
    cc_channels: str
    structural_placement: str
    historical_reference: bool
    reconstruction: bool
    not_exact_reproduction: bool
    training_enabled: bool
    reason_if_disabled: str
    implementation_id: str
    implementation_version: str = MOLHIV_IMPLEMENTATION_VERSION
    double_count_1hop: bool = False
    zero_support_update: str = "not_applicable"

    def __post_init__(self) -> None:
        if self.model_family not in MODEL_FAMILIES:
            raise ValueError(f"Unknown MolHIV model family: {self.model_family}")
        if self.path_support_semantics not in PATH_SUPPORT_SEMANTICS:
            raise ValueError(f"Unknown MolHIV path semantics: {self.path_support_semantics}")
        if self.cc_encoding not in CC_SEMANTICS:
            raise ValueError(f"Unknown MolHIV CC semantics: {self.cc_encoding}")
        if self.structural_placement not in STRUCTURAL_PLACEMENTS:
            raise ValueError(f"Unknown MolHIV structural placement: {self.structural_placement}")


def _contract(
    name: str,
    *,
    canonical_name: str | None = None,
    model_family: str = "current_gine",
    backbone_implementation: str = "OGB AtomEncoder/BondEncoder + GINEConv",
    use_pathmask: bool = False,
    path_support_semantics: str = "none",
    path_hop_start: int = 0,
    path_hop_end_source: str = "none",
    path_aggregation: str = "none",
    path_channel_norm: str = "none",
    use_ccfeat: bool = False,
    cc_encoding: str = "none",
    cc_length_bins_source: str = "none",
    cc_channels: str = "none",
    structural_placement: str = "none",
    historical_reference: bool = False,
    reconstruction: bool = False,
    not_exact_reproduction: bool = False,
    training_enabled: bool = True,
    reason_if_disabled: str = "",
    implementation_id: str,
    implementation_version: str = MOLHIV_IMPLEMENTATION_VERSION,
    double_count_1hop: bool = False,
    zero_support_update: str = "not_applicable",
) -> MolHIVVariantContract:
    return MolHIVVariantContract(
        name=name,
        canonical_name=canonical_name or name,
        model_family=model_family,
        backbone_implementation=backbone_implementation,
        use_pathmask=use_pathmask,
        path_support_semantics=path_support_semantics,
        path_hop_start=path_hop_start,
        path_hop_end_source=path_hop_end_source,
        path_aggregation=path_aggregation,
        path_channel_norm=path_channel_norm,
        use_ccfeat=use_ccfeat,
        cc_encoding=cc_encoding,
        cc_length_bins_source=cc_length_bins_source,
        cc_channels=cc_channels,
        structural_placement=structural_placement,
        historical_reference=historical_reference,
        reconstruction=reconstruction,
        not_exact_reproduction=not_exact_reproduction,
        training_enabled=training_enabled,
        reason_if_disabled=reason_if_disabled,
        implementation_id=implementation_id,
        implementation_version=implementation_version,
        double_count_1hop=double_count_1hop,
        zero_support_update=zero_support_update,
    )


_CURRENT_BASE_ID = "molhiv_current_gine_base_v1"
_CORRECTED_PATH_CEM_ID = "molhiv_corrected_gine_bfs_2_to_K_mean_layernorm_v1"
_CORRECTED_FULL_CEM_ID = "molhiv_corrected_gine_bfs_2_to_K_cc_3_to_R_mean_layernorm_v1"


MOLHIV_CONTRACTS: dict[str, MolHIVVariantContract] = {
    "base": _contract(
        "base",
        implementation_id=_CURRENT_BASE_ID,
    ),
    "current_gine_base": _contract(
        "current_gine_base",
        canonical_name="base",
        implementation_id=_CURRENT_BASE_ID,
    ),
    "parameter_matched_base": _contract(
        "parameter_matched_base",
        implementation_id="molhiv_current_gine_parameter_matched_neutral_adapter_v1",
    ),
    "pathmask_bfs": _contract(
        "pathmask_bfs",
        use_pathmask=True,
        path_support_semantics="bfs_exact_hops_1_to_K",
        path_hop_start=1,
        path_hop_end_source="path_radius_K",
        path_aggregation="sum",
        structural_placement="post_backbone_once",
        historical_reference=True,
        implementation_id="molhiv_current_gine_bfs_pathmask_1_to_K_legacy_double1hop_v1",
        double_count_1hop=True,
    ),
    "ccfeat_binary_count": _contract(
        "ccfeat_binary_count",
        use_ccfeat=True,
        cc_encoding="cycle_length_3_to_R_binary_logcount",
        cc_length_bins_source="cycle_radius_R",
        cc_channels="binary_and_log1p_count_per_length",
        structural_placement="post_backbone_once",
        implementation_id="molhiv_current_gine_cc_3_to_R_binary_logcount_v1",
    ),
    "ccfeat_binary_count_R6": _contract(
        "ccfeat_binary_count_R6",
        canonical_name="ccfeat_binary_count",
        use_ccfeat=True,
        cc_encoding="cycle_length_3_to_R_binary_logcount",
        cc_length_bins_source="cycle_radius_R",
        cc_channels="binary_and_log1p_count_per_length",
        structural_placement="post_backbone_once",
        implementation_id="molhiv_current_gine_cc_3_to_R_binary_logcount_v1",
    ),
    "full_cem_bfs_cc": _contract(
        "full_cem_bfs_cc",
        use_pathmask=True,
        path_support_semantics="bfs_exact_hops_1_to_K",
        path_hop_start=1,
        path_hop_end_source="path_radius_K",
        path_aggregation="sum",
        use_ccfeat=True,
        cc_encoding="cycle_length_3_to_R_binary_logcount",
        cc_length_bins_source="cycle_radius_R",
        cc_channels="binary_and_log1p_count_per_length",
        structural_placement="post_backbone_once",
        historical_reference=True,
        implementation_id="molhiv_current_gine_full_cem_bfs_1_to_K_cc_3_to_R_legacy_double1hop_v1",
        double_count_1hop=True,
    ),
    "full_cem_no_dup1hop": _contract(
        "full_cem_no_dup1hop",
        canonical_name="corrected_full_cem",
        model_family="corrected_gine",
        use_pathmask=True,
        path_support_semantics="bfs_exact_hops_2_to_K",
        path_hop_start=2,
        path_hop_end_source="path_radius_K",
        path_aggregation="mean",
        path_channel_norm="layernorm",
        use_ccfeat=True,
        cc_encoding="cycle_length_3_to_R_binary_logcount",
        cc_length_bins_source="cycle_radius_R",
        cc_channels="binary_and_log1p_count_per_length",
        structural_placement="post_backbone_once",
        implementation_id=_CORRECTED_FULL_CEM_ID,
        implementation_version=CORRECTED_ZERO_SUPPORT_IMPLEMENTATION_VERSION,
        zero_support_update="exact_zero",
    ),
    "corrected_full_cem": _contract(
        "corrected_full_cem",
        model_family="corrected_gine",
        use_pathmask=True,
        path_support_semantics="bfs_exact_hops_2_to_K",
        path_hop_start=2,
        path_hop_end_source="path_radius_K",
        path_aggregation="mean",
        path_channel_norm="layernorm",
        use_ccfeat=True,
        cc_encoding="cycle_length_3_to_R_binary_logcount",
        cc_length_bins_source="cycle_radius_R",
        cc_channels="binary_and_log1p_count_per_length",
        structural_placement="post_backbone_once",
        implementation_id=_CORRECTED_FULL_CEM_ID,
        implementation_version=CORRECTED_ZERO_SUPPORT_IMPLEMENTATION_VERSION,
        zero_support_update="exact_zero",
    ),
    "corrected_full_cem_K3_R6": _contract(
        "corrected_full_cem_K3_R6",
        canonical_name="corrected_full_cem",
        model_family="corrected_gine",
        use_pathmask=True,
        path_support_semantics="bfs_exact_hops_2_to_K",
        path_hop_start=2,
        path_hop_end_source="path_radius_K",
        path_aggregation="mean",
        path_channel_norm="layernorm",
        use_ccfeat=True,
        cc_encoding="cycle_length_3_to_R_binary_logcount",
        cc_length_bins_source="cycle_radius_R",
        cc_channels="binary_and_log1p_count_per_length",
        structural_placement="post_backbone_once",
        implementation_id=_CORRECTED_FULL_CEM_ID,
        implementation_version=CORRECTED_ZERO_SUPPORT_IMPLEMENTATION_VERSION,
        zero_support_update="exact_zero",
    ),
    "reconstruction_gine_cc_lenbin_R11": _contract(
        "reconstruction_gine_cc_lenbin_R11",
        model_family="generic_csgnn_reconstruction",
        use_ccfeat=True,
        cc_encoding="cycle_length_4_to_11_binary",
        cc_length_bins_source="fixed_4_to_11",
        cc_channels="binary_per_length",
        structural_placement="post_backbone_once",
        reconstruction=True,
        not_exact_reproduction=True,
        implementation_id="molhiv_nonexact_reconstruction_gine_cc_lenbin_R11_v1",
    ),
}


SCIENTIFIC_FOLLOWUP_CONTRACTS: dict[str, MolHIVVariantContract] = {
    "corrected_path_cem": _contract(
        "corrected_path_cem",
        model_family="corrected_gine",
        use_pathmask=True,
        path_support_semantics="bfs_exact_hops_2_to_K",
        path_hop_start=2,
        path_hop_end_source="path_radius_K",
        path_aggregation="mean",
        path_channel_norm="layernorm",
        structural_placement="post_backbone_once",
        implementation_id=_CORRECTED_PATH_CEM_ID,
        implementation_version=CORRECTED_ZERO_SUPPORT_IMPLEMENTATION_VERSION,
        zero_support_update="exact_zero",
    ),
    "corrected_path_cem_K3": _contract(
        "corrected_path_cem_K3",
        canonical_name="corrected_path_cem",
        model_family="corrected_gine",
        use_pathmask=True,
        path_support_semantics="bfs_exact_hops_2_to_K",
        path_hop_start=2,
        path_hop_end_source="path_radius_K",
        path_aggregation="mean",
        path_channel_norm="layernorm",
        structural_placement="post_backbone_once",
        implementation_id=_CORRECTED_PATH_CEM_ID,
        implementation_version=CORRECTED_ZERO_SUPPORT_IMPLEMENTATION_VERSION,
        zero_support_update="exact_zero",
    ),
}


_UNSUPPORTED: dict[str, tuple[str, str]] = {
    "legacy_csgnn_original": (
        "legacy CSGNN MolHIV semantics are not recovered as an executable contract",
        "",
    ),
    "pathmask_cp_min": ("CP-min PathMask support is not implemented by the MolHIV runner", ""),
    "pathmask_cp_all_witness": ("CP all-witness PathMask support is not implemented by the MolHIV runner", ""),
    "pathmask_cp_flat": ("CP-flat PathMask support is not implemented by the MolHIV runner", ""),
    "full_cem_cp_min_cc": ("Full CEM with CP-min PathMask support is not implemented by the MolHIV runner", ""),
    "full_cem_cp_flat_cc": ("Full CEM with CP-flat PathMask support is not implemented by the MolHIV runner", ""),
    "ccfeat_binary": ("binary-only cycle features over 3..R are not an enabled MolHIV execution contract", "ccfeat_binary_count"),
    "ccfeat_count": ("count-only cycle features over 3..R are not an enabled MolHIV execution contract", "ccfeat_binary_count"),
    "random_feature_same_dim": ("random same-dimension structural control semantics are not enabled for MolHIV execution", ""),
    "shuffled_ccfeat": ("shuffled cycle-feature control semantics are not enabled for MolHIV execution", ""),
    "random_cycle_same_budget": ("random cycle-budget control semantics are not enabled for MolHIV execution", ""),
    "cycle_basis_feat": ("cycle-basis feature semantics are not implemented by the MolHIV runner", ""),
    "minimum_cycle_basis_feat": ("minimum-cycle-basis feature semantics are not implemented by the MolHIV runner", ""),
    "bounded_all_cycle_feat": ("bounded all-cycle feature semantics are not implemented by the MolHIV runner", ""),
    "base_plus_lstm": ("LSTM-augmented MolHIV architecture semantics are not implemented", "base"),
    "no_lstm": ("no-LSTM ablation semantics are underdetermined for this MolHIV runner", ""),
    "residual_only": ("residual-only ablation semantics are not an enabled MolHIV execution contract", "base"),
    "no_ccfeat": ("no-CC ablation semantics are not an enabled MolHIV execution contract", "pathmask_bfs"),
    "no_pathmask": ("no-PathMask ablation semantics are not an enabled MolHIV execution contract", "ccfeat_binary_count"),
    "paperlike_simple_gnn": ("literal paper GIN/simple-GNN semantics are not implemented by this GINE runner", "base"),
    "paperlike_csgnn_without_cs": (
        "the old architecture is underdetermined and the current generic reconstruction is disabled pending a separately specified experiment",
        "",
    ),
    "paperlike_gin_cc_R11": (
        "the old name claims paperlike GIN semantics, but the available implementation is a non-exact GINE reconstruction",
        "reconstruction_gine_cc_lenbin_R11",
    ),
    "ccfeat_binary_R11_paperlike": (
        "the old paperlike R11 label is not an executable MolHIV contract",
        "reconstruction_gine_cc_lenbin_R11",
    ),
    "corrected_full_cem_K3_R11": (
        "corrected Full CEM with R11 binary reconstruction features is not an enabled MolHIV contract",
        "",
    ),
    "legacy_current_full_cem_k3r6_double1hop": (
        "legacy audit terminology is not an executable MolHIV contract name",
        "full_cem_bfs_cc",
    ),
    "rdkit_ring_feat": ("RDKit ring feature semantics are not implemented by the MolHIV runner", ""),
}


def available_molhiv_variants() -> tuple[str, ...]:
    return tuple(MOLHIV_CONTRACTS)


def rejected_molhiv_variants() -> dict[str, dict[str, str]]:
    return {
        name: {"claimed_semantics": claimed_semantics, "replacement": replacement}
        for name, (claimed_semantics, replacement) in sorted(_UNSUPPORTED.items())
    }


def _unsupported_message(name: str, claimed_semantics: str, replacement: str = "") -> str:
    replacement_text = f" Available replacement: {replacement}." if replacement else ""
    return (
        f"MolHIV variant {name!r} is not executable. "
        f"Unsupported claimed semantics: {claimed_semantics}. "
        "The MolHIV runner refuses silent fallback to a currently implemented backend."
        f"{replacement_text}"
    )


def require_molhiv_contract(name: str) -> MolHIVVariantContract:
    contract = MOLHIV_CONTRACTS.get(name) or SCIENTIFIC_FOLLOWUP_CONTRACTS.get(name)
    if contract is not None:
        if not contract.training_enabled:
            raise NotImplementedError(
                _unsupported_message(name, contract.reason_if_disabled or "training is disabled for this contract")
            )
        return contract
    if name in _UNSUPPORTED:
        claimed_semantics, replacement = _UNSUPPORTED[name]
        raise NotImplementedError(_unsupported_message(name, claimed_semantics, replacement))
    raise NotImplementedError(
        _unsupported_message(
            name,
            "no MolHIV execution contract exists for this variant name",
            "base",
        )
    )


def cc_length_bins(contract: MolHIVVariantContract, cycle_radius: int) -> list[int]:
    if not contract.use_ccfeat:
        return []
    if contract.cc_encoding == "cycle_length_4_to_11_binary":
        return list(range(4, 12))
    if contract.cc_encoding == "cycle_length_3_to_R_binary_logcount":
        return list(range(3, int(cycle_radius) + 1))
    raise NotImplementedError(
        _unsupported_message(contract.name, f"unsupported CC encoding {contract.cc_encoding!r}")
    )


def cc_feature_channels(contract: MolHIVVariantContract, cycle_radius: int) -> list[str]:
    bins = cc_length_bins(contract, cycle_radius)
    if not bins:
        return []
    if contract.cc_encoding == "cycle_length_4_to_11_binary":
        return [f"binary_len_{length}" for length in bins]
    if contract.cc_encoding == "cycle_length_3_to_R_binary_logcount":
        return [f"binary_len_{length}" for length in bins] + [f"log1p_count_len_{length}" for length in bins]
    raise NotImplementedError(
        _unsupported_message(contract.name, f"unsupported CC encoding {contract.cc_encoding!r}")
    )


def contract_metadata(contract: MolHIVVariantContract, *, cycle_radius: int) -> dict[str, Any]:
    bins = cc_length_bins(contract, cycle_radius)
    return {
        "requested_variant": contract.name,
        "canonical_variant": contract.canonical_name,
        "molhiv_implementation_id": contract.implementation_id,
        "molhiv_implementation_version": contract.implementation_version,
        "model_family": contract.model_family,
        "backbone_implementation": contract.backbone_implementation,
        "path_support_semantics": contract.path_support_semantics,
        "path_hop_start": contract.path_hop_start,
        "cc_encoding": contract.cc_encoding,
        "cc_length_bins": "|".join(str(item) for item in bins),
        "structural_placement": contract.structural_placement,
        "historical_reference": contract.historical_reference,
        "reconstruction": contract.reconstruction,
        "not_exact_reproduction": contract.not_exact_reproduction,
        "double_count_1hop": contract.double_count_1hop,
        "zero_support_update": contract.zero_support_update,
    }
