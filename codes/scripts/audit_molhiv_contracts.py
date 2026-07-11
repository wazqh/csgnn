from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = REPO_ROOT / "codes"
sys.path.insert(0, str(REPO_CODES))

from csgnn.molhiv_contracts import (  # noqa: E402
    available_molhiv_variants,
    cc_feature_channels,
    cc_length_bins,
    rejected_molhiv_variants,
    require_molhiv_contract,
)
from experiments.run_molhiv import (  # noqa: E402
    git_commit,
    git_tree_hash,
    git_worktree_dirty,
    v3_structural_preprocessing_spec,
)


DISABLED_MODES: tuple[dict[str, Any], ...] = (
    {"mode": "legacy-smoke", "mode_class": "DISABLED_UNDERDETERMINED", "reason_kind": "underdetermined reconstruction"},
    {"mode": "smoke-base", "mode_class": "FUTURE_GATED", "reason_kind": "missing settings lock"},
    {"mode": "smoke-full-cem", "mode_class": "HISTORICAL_AUDIT_ONLY", "reason_kind": "historical double-hop implementation"},
    {"mode": "integration-base", "mode_class": "FUTURE_GATED", "reason_kind": "missing settings lock"},
    {"mode": "integration-full-cem", "mode_class": "HISTORICAL_AUDIT_ONLY", "reason_kind": "historical double-hop implementation"},
    {"mode": "precompute-pilot-caches", "mode_class": "HISTORICAL_AUDIT_ONLY", "reason_kind": "historical double-hop implementation"},
    {"mode": "rebuild-pilot-caches-v2", "mode_class": "HISTORICAL_AUDIT_ONLY", "reason_kind": "historical double-hop implementation"},
    {"mode": "convergence-core-seeds012", "mode_class": "HISTORICAL_AUDIT_ONLY", "reason_kind": "historical double-hop implementation"},
    {"mode": "convergence-core-v2-seeds012", "mode_class": "HISTORICAL_AUDIT_ONLY", "reason_kind": "historical double-hop implementation"},
    {"mode": "convergence-components-seeds012", "mode_class": "HISTORICAL_AUDIT_ONLY", "reason_kind": "historical double-hop implementation"},
    {"mode": "molhiv-parity-integration-seed0", "mode_class": "DISABLED_UNDERDETERMINED", "reason_kind": "underdetermined reconstruction"},
    {"mode": "molhiv-parity-pilot-seeds012", "mode_class": "DISABLED_UNDERDETERMINED", "reason_kind": "underdetermined reconstruction"},
    {"mode": "pilot-seeds012", "mode_class": "HISTORICAL_AUDIT_ONLY", "reason_kind": "historical double-hop implementation"},
)

FUTURE_GATED_MODES: tuple[dict[str, Any], ...] = (
    {"mode": "precompute-corrected-k3r6-v3", "contract": "corrected_full_cem_K3_R6", "preprocessing_id": "bfs_exact_hops_2_3__cc_len3_6_binary_logcount"},
    {"mode": "precompute-reconstruction-r11-v3", "contract": "reconstruction_gine_cc_lenbin_R11", "preprocessing_id": "path_none__cc_len4_11_binary"},
    {"mode": "integration-corrected-k3r6-seed0-v3", "contract": "corrected_full_cem_K3_R6", "preprocessing_id": "bfs_exact_hops_2_3__cc_len3_6_binary_logcount"},
    {"mode": "integration-reconstruction-r11-seed0-v3", "contract": "reconstruction_gine_cc_lenbin_R11", "preprocessing_id": "path_none__cc_len4_11_binary"},
    {"mode": "pilot-corrected-seeds012-v3", "contract": "corrected_full_cem_K3_R6", "preprocessing_id": "bfs_exact_hops_2_3__cc_len3_6_binary_logcount"},
    {"mode": "pilot-reconstruction-seeds012-v3", "contract": "reconstruction_gine_cc_lenbin_R11", "preprocessing_id": "path_none__cc_len4_11_binary"},
    {"mode": "final-corrected-seeds", "contract": "corrected_full_cem_K3_R6", "preprocessing_id": "bfs_exact_hops_2_3__cc_len3_6_binary_logcount"},
    {"mode": "final-reconstruction-seeds", "contract": "reconstruction_gine_cc_lenbin_R11", "preprocessing_id": "path_none__cc_len4_11_binary"},
)


def _git_status_short() -> str:
    try:
        return subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _radius_for_contract(name: str) -> int:
    return 11 if name == "reconstruction_gine_cc_lenbin_R11" else 6


def _channel_labels(channels: list[str]) -> list[str]:
    labels: list[str] = []
    if any(item.startswith("binary") for item in channels):
        labels.append("binary")
    if any(item.startswith("log1p_count") for item in channels):
        labels.append("log1p_count")
    return labels


def _contract_record(name: str) -> dict[str, Any]:
    contract = require_molhiv_contract(name)
    cycle_radius = _radius_for_contract(name)
    spec = v3_structural_preprocessing_spec(
        variant=name,
        path_radius_K=3,
        cycle_radius_R=cycle_radius,
    )
    bins = cc_length_bins(contract, cycle_radius)
    channels = cc_feature_channels(contract, cycle_radius)
    return {
        "requested_name": contract.name,
        "canonical_name": contract.canonical_name,
        "model_family": contract.model_family,
        "backbone_implementation": contract.backbone_implementation,
        "path_semantics": contract.path_support_semantics,
        "hop_start": contract.path_hop_start,
        "cc_encoding": contract.cc_encoding,
        "cc_bins": bins,
        "cc_channels": _channel_labels(channels),
        "structural_placement": contract.structural_placement,
        "implementation_id": contract.implementation_id,
        "implementation_version": contract.implementation_version,
        "historical_reference": contract.historical_reference,
        "reconstruction": contract.reconstruction,
        "not_exact_reproduction": contract.not_exact_reproduction,
        "double_count_1hop": contract.double_count_1hop,
        "zero_support_update": contract.zero_support_update,
        "cache_schema_requirement": spec.cache_schema_version if spec is not None else (2 if contract.use_pathmask or contract.use_ccfeat else "none"),
        "preprocessing_id": spec.preprocessing_id if spec is not None else "",
    }


def build_audit() -> dict[str, Any]:
    enabled = [_contract_record(name) for name in sorted(available_molhiv_variants())]
    rejected = rejected_molhiv_variants()
    return {
        "schema_version": 1,
        "git_commit": git_commit(),
        "git_tree_hash": git_tree_hash(),
        "worktree_dirty": git_worktree_dirty(),
        "worktree_status_short": _git_status_short(),
        "enabled_contract_count": len(enabled),
        "rejected_contract_count": len(rejected),
        "enabled_contracts": enabled,
        "rejected_contracts": rejected,
        "disabled_modes": list(DISABLED_MODES),
        "future_gated_modes": list(FUTURE_GATED_MODES),
        "repair_status": {
            "variant_contracts_enforced": True,
            "generic_registry_contracts_executable_for_molhiv": False,
            "gpu_training_ready": False,
            "full_cache_build_ready": False,
            "paper_parity_claim_allowed": False,
            "settings_lock_required": True,
        },
    }


def main() -> int:
    print(json.dumps(build_audit(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
