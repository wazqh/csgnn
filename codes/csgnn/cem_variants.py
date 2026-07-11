from __future__ import annotations

from dataclasses import dataclass


PATHMASK_BACKEND_BFS = "bfs_hop_strata"
PATH_ENUM_BACKEND_CP = "chordless_dfs_pruned"
CYCLE_ENUM_BACKEND = "networkx_chordless_cycles"


@dataclass(frozen=True)
class CEMVariantSpec:
    name: str
    use_pathmask: bool
    use_ccfeat: bool
    pathmask_backend: str = PATHMASK_BACKEND_BFS
    ccfeat_variant: str = "none"
    use_cp: bool = False
    use_lstm: bool = False
    use_residual: bool = True
    corrected_pathmask: bool = False
    paperlike_reconstruction: bool = False
    implemented: bool = True
    note: str = ""


VARIANT_REGISTRY: dict[str, CEMVariantSpec] = {
    "base": CEMVariantSpec("base", False, False, ccfeat_variant="none"),
    "current_gine_base": CEMVariantSpec(
        "current_gine_base",
        False,
        False,
        ccfeat_variant="none",
        note="Script-facing alias for the current unified GINE Base anchor.",
    ),
    "parameter_matched_base": CEMVariantSpec("parameter_matched_base", False, False, ccfeat_variant="none"),
    "legacy_csgnn_original": CEMVariantSpec(
        "legacy_csgnn_original",
        True,
        True,
        pathmask_backend="legacy_chordless_path",
        ccfeat_variant="legacy",
        use_cp=True,
        note="Original-paper reproduction path, not unified CEM causal evidence.",
    ),
    "pathmask_bfs": CEMVariantSpec("pathmask_bfs", True, False),
    "pathmask_cp_min": CEMVariantSpec("pathmask_cp_min", True, False, pathmask_backend="cp_min_distance", use_cp=True),
    "pathmask_cp_all_witness": CEMVariantSpec(
        "pathmask_cp_all_witness",
        True,
        False,
        pathmask_backend="cp_all_witness",
        use_cp=True,
        note="Ablation/cost variant only; not the Full CEM default PathMask.",
    ),
    "pathmask_cp_flat": CEMVariantSpec("pathmask_cp_flat", True, False, pathmask_backend="cp_flat", use_cp=True),
    "ccfeat_binary": CEMVariantSpec("ccfeat_binary", False, True, ccfeat_variant="binary"),
    "ccfeat_count": CEMVariantSpec("ccfeat_count", False, True, ccfeat_variant="count"),
    "ccfeat_binary_count": CEMVariantSpec("ccfeat_binary_count", False, True, ccfeat_variant="binary_count"),
    "ccfeat_binary_count_R6": CEMVariantSpec(
        "ccfeat_binary_count_R6",
        False,
        True,
        ccfeat_variant="binary_count_R6",
        note="Canonical label for current binary + log1p count CC features over lengths 3..R.",
    ),
    "ccfeat_binary_R11_paperlike": CEMVariantSpec(
        "ccfeat_binary_R11_paperlike",
        False,
        True,
        ccfeat_variant="binary_R11_paperlike",
        paperlike_reconstruction=True,
        note="Paper-faithful reconstruction: binary chordless-cycle participation bins for lengths 4..11.",
    ),
    "full_cem_bfs_cc": CEMVariantSpec("full_cem_bfs_cc", True, True, ccfeat_variant="binary_count"),
    "legacy_current_full_cem_k3r6_double1hop": CEMVariantSpec(
        "legacy_current_full_cem_k3r6_double1hop",
        True,
        True,
        ccfeat_variant="binary_count",
        note="Audit label for the historical K3/R6 Full CEM that aggregates hop 1 twice.",
    ),
    "full_cem_no_dup1hop": CEMVariantSpec(
        "full_cem_no_dup1hop",
        True,
        True,
        ccfeat_variant="binary_count",
        corrected_pathmask=True,
        note="Corrected Full CEM: original GINE is the unique hop-1 channel; PathMask starts at hop 2.",
    ),
    "corrected_full_cem": CEMVariantSpec(
        "corrected_full_cem",
        True,
        True,
        ccfeat_variant="binary_count",
        corrected_pathmask=True,
        note="Canonical corrected unified Full CEM with normalized extra-hop and CC channels.",
    ),
    "corrected_full_cem_K3_R6": CEMVariantSpec(
        "corrected_full_cem_K3_R6",
        True,
        True,
        ccfeat_variant="binary_count_R6",
        corrected_pathmask=True,
        note="Script-facing corrected Full CEM label for K=3,R=6.",
    ),
    "corrected_full_cem_K3_R11": CEMVariantSpec(
        "corrected_full_cem_K3_R11",
        True,
        True,
        ccfeat_variant="binary_R11_paperlike",
        corrected_pathmask=True,
        paperlike_reconstruction=True,
        note="Optional later corrected Full CEM using paper-like R11 binary CC bins.",
    ),
    "paperlike_simple_gnn": CEMVariantSpec(
        "paperlike_simple_gnn",
        False,
        False,
        ccfeat_variant="none",
        paperlike_reconstruction=True,
        note="Closest recoverable plain GIN/GINE baseline; not an exact paper reproduction.",
    ),
    "paperlike_csgnn_without_cs": CEMVariantSpec(
        "paperlike_csgnn_without_cs",
        False,
        False,
        ccfeat_variant="none",
        paperlike_reconstruction=True,
        note="Generic recovered CSGNN neural skeleton with CP/CC structural signals disabled; not exact.",
    ),
    "paperlike_gin_cc_R11": CEMVariantSpec(
        "paperlike_gin_cc_R11",
        False,
        True,
        ccfeat_variant="binary_R11_paperlike",
        paperlike_reconstruction=True,
        note="GIN/GINE-compatible backbone with binary cycle bins for lengths 4..11 and no PathMask.",
    ),
    "full_cem_cp_min_cc": CEMVariantSpec(
        "full_cem_cp_min_cc", True, True, pathmask_backend="cp_min_distance", ccfeat_variant="binary_count", use_cp=True
    ),
    "full_cem_cp_flat_cc": CEMVariantSpec(
        "full_cem_cp_flat_cc", True, True, pathmask_backend="cp_flat", ccfeat_variant="binary_count", use_cp=True
    ),
    "random_feature_same_dim": CEMVariantSpec("random_feature_same_dim", False, True, ccfeat_variant="random_same_dim"),
    "shuffled_ccfeat": CEMVariantSpec("shuffled_ccfeat", False, True, ccfeat_variant="shuffled"),
    "random_cycle_same_budget": CEMVariantSpec("random_cycle_same_budget", False, True, ccfeat_variant="random_cycle_same_budget"),
    "cycle_basis_feat": CEMVariantSpec("cycle_basis_feat", False, True, ccfeat_variant="cycle_basis"),
    "minimum_cycle_basis_feat": CEMVariantSpec("minimum_cycle_basis_feat", False, True, ccfeat_variant="minimum_cycle_basis"),
    "bounded_all_cycle_feat": CEMVariantSpec("bounded_all_cycle_feat", False, True, ccfeat_variant="bounded_all_cycle"),
    "rdkit_ring_feat": CEMVariantSpec(
        "rdkit_ring_feat",
        False,
        True,
        ccfeat_variant="rdkit_ring",
        implemented=False,
        note="Requires molecular RDKit adapter; fail explicitly until implemented in a runner.",
    ),
    "base_plus_lstm": CEMVariantSpec("base_plus_lstm", False, False, use_lstm=True),
    "no_lstm": CEMVariantSpec("no_lstm", True, True, ccfeat_variant="binary_count", use_lstm=False),
    "residual_only": CEMVariantSpec("residual_only", False, False, use_residual=True),
    "no_ccfeat": CEMVariantSpec("no_ccfeat", True, False),
    "no_pathmask": CEMVariantSpec("no_pathmask", False, True, ccfeat_variant="binary_count"),
}


def require_variant(name: str) -> CEMVariantSpec:
    if name not in VARIANT_REGISTRY:
        raise NotImplementedError(f"Variant {name!r} is not registered in the unified CEM variant registry.")
    spec = VARIANT_REGISTRY[name]
    if not spec.implemented:
        raise NotImplementedError(f"Variant {name!r} is registered but not implemented: {spec.note}")
    return spec


def variant_metadata(name: str) -> dict[str, object]:
    spec = require_variant(name)
    return {
        "variant": spec.name,
        "use_pathmask": spec.use_pathmask,
        "use_ccfeat": spec.use_ccfeat,
        "use_cp": spec.use_cp,
        "use_lstm": spec.use_lstm,
        "use_residual": spec.use_residual,
        "corrected_pathmask": spec.corrected_pathmask,
        "paperlike_reconstruction": spec.paperlike_reconstruction,
        "pathmask_backend": spec.pathmask_backend,
        "path_enum_backend": PATH_ENUM_BACKEND_CP,
        "cycle_enum_backend": CYCLE_ENUM_BACKEND,
        "ccfeat_variant": spec.ccfeat_variant,
    }
