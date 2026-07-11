from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.molhiv_contracts import require_molhiv_contract
from experiments.run_molhiv import v3_structural_preprocessing_spec


CONFIG_PATH = REPO_ROOT / "configs" / "molhiv_settings_lock.yaml"
REQUIRED_PROFILES = {
    "current_historical_doublehop_verified",
    "current_corrected_k3r6_verified",
    "paper_text_literal",
    "reconstruction_gine_cc_lenbin_r11_v1",
}
REQUIRED_FIELD_KEYS = {
    "value",
    "status",
    "evidence_class",
    "source",
    "confidence",
    "directly_recovered",
    "inferred",
}
ALLOWED_CONFIDENCE = {"high", "medium", "low", "none"}
FORBIDDEN_TEST_RATIONALE_TERMS = (
    "desired test",
    "better test",
    "test-tuned",
    "test tuned",
    "test-derived",
    "test derived",
    "score proximity",
    "auc proximity",
)
PAPER_UNKNOWN_FIELDS = {
    "split_protocol",
    "dataset_release",
    "dataset_checksum_or_provenance",
    "split_sizes",
    "hidden_dim",
    "dropout",
    "batch_size",
    "epochs",
    "early_stopping_patience",
    "optimizer",
    "learning_rate",
    "weight_decay",
    "scheduler",
    "warmup",
    "lstm",
    "path_channel_used",
    "path_cycle_order",
    "k11_semantics",
    "feature_i_semantics",
    "selection_policy",
    "test_policy",
    "seed_protocol",
    "result_82_22_provenance",
}


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _field(profile: dict[str, Any], name: str) -> dict[str, Any]:
    return profile["fields"][name]


def _walk(value: Any):
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)
    else:
        yield value


def _git_value(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def _worktree_dirty() -> bool:
    return bool(subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True).strip())


def validate_payload(config: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    evidence_classes = set(config.get("evidence_classes", []))
    statuses = set(config.get("allowed_statuses", []))
    profiles = config.get("profiles", {})

    missing = REQUIRED_PROFILES - set(profiles)
    if missing:
        errors.append(f"missing required profiles: {sorted(missing)}")

    approvals = config.get("global_approvals", {})
    for key in ("full_cache_build_approved", "seed0_integration_approved", "gpu_training_approved"):
        if approvals.get(key) is not False:
            errors.append(f"{key} must be false at settings-lock stage")

    for profile_name, profile in profiles.items():
        if profile.get("performance_run_approved") is True or profile.get("performance_rerun_allowed") is True:
            errors.append(f"{profile_name} approves performance execution")
        if profile.get("paper_reproduction") is True:
            errors.append(f"{profile_name} claims paper reproduction")
        if profile.get("full_cache_build_approved") is True:
            errors.append(f"{profile_name} approves full cache build")
        fields = profile.get("fields", {})
        if not isinstance(fields, dict) or not fields:
            errors.append(f"{profile_name} has no fields")
            continue
        for field_name, field in fields.items():
            missing_keys = REQUIRED_FIELD_KEYS - set(field)
            if missing_keys:
                errors.append(f"{profile_name}.{field_name} missing metadata keys {sorted(missing_keys)}")
                continue
            if field["evidence_class"] not in evidence_classes:
                errors.append(f"{profile_name}.{field_name} invalid evidence_class={field['evidence_class']!r}")
            if field["status"] not in statuses:
                errors.append(f"{profile_name}.{field_name} invalid status={field['status']!r}")
            if field["confidence"] not in ALLOWED_CONFIDENCE:
                errors.append(f"{profile_name}.{field_name} invalid confidence={field['confidence']!r}")
            if field.get("inferred") is True and not field.get("rationale"):
                errors.append(f"{profile_name}.{field_name} inferred field lacks rationale")

    paper = profiles.get("paper_text_literal", {})
    for field_name, field in paper.get("fields", {}).items():
        if field.get("evidence_class") != "paper_text":
            errors.append(f"paper_text_literal.{field_name} must use paper_text evidence")
    for field_name in PAPER_UNKNOWN_FIELDS:
        field = paper.get("fields", {}).get(field_name)
        if field is None:
            errors.append(f"paper_text_literal missing critical unknown field {field_name}")
        elif field.get("value") is not None or field.get("status") != "unknown":
            errors.append(f"paper_text_literal.{field_name} must remain explicit null/unknown")

    historical = profiles.get("current_historical_doublehop_verified", {})
    if historical:
        contract = require_molhiv_contract("full_cem_bfs_cc")
        if _field(historical, "variant")["value"] != "full_cem_bfs_cc":
            errors.append("historical double-hop profile must lock full_cem_bfs_cc")
        if not contract.double_count_1hop or not contract.historical_reference:
            errors.append("full_cem_bfs_cc contract no longer marks historical double-hop semantics")
        if _field(historical, "path_support_semantics")["value"] != contract.path_support_semantics:
            errors.append("historical double-hop path semantics mismatch contract")
        if _field(historical, "path_hops")["value"] != [1, 2, 3]:
            errors.append("historical double-hop path hops must be [1, 2, 3]")

    corrected = profiles.get("current_corrected_k3r6_verified", {})
    if corrected:
        contract = require_molhiv_contract("corrected_full_cem_K3_R6")
        spec = v3_structural_preprocessing_spec(variant="corrected_full_cem_K3_R6", path_radius_K=3, cycle_radius_R=6)
        if contract.path_hop_start != 2 or contract.path_aggregation != "mean":
            errors.append("corrected contract no longer starts at hop 2 with mean aggregation")
        if _field(corrected, "path_hops")["value"] != [2, 3]:
            errors.append("corrected profile path_hops must be [2, 3]")
        if _field(corrected, "cc_bins")["value"] != [3, 4, 5, 6]:
            errors.append("corrected profile cc_bins must be [3, 4, 5, 6]")
        if spec is None or spec.cache_schema_version != 3:
            errors.append("corrected V3 preprocessing spec missing or wrong schema")
        elif _field(corrected, "preprocessing_id")["value"] != spec.preprocessing_id:
            errors.append("corrected preprocessing_id mismatch V3 spec")

    reconstruction = profiles.get("reconstruction_gine_cc_lenbin_r11_v1", {})
    if reconstruction:
        if _field(reconstruction, "backbone")["value"] != "GINE":
            errors.append("R11 reconstruction must be labeled GINE")
        if reconstruction.get("reproduction_fidelity") == "exact_match":
            errors.append("R11 reconstruction cannot be exact_match")
        if reconstruction.get("not_exact_reproduction") is not True:
            errors.append("R11 reconstruction must mark not_exact_reproduction")
        contract = require_molhiv_contract("reconstruction_gine_cc_lenbin_R11")
        spec = v3_structural_preprocessing_spec(variant="reconstruction_gine_cc_lenbin_R11", path_radius_K=3, cycle_radius_R=11)
        if contract.use_pathmask:
            errors.append("R11 reconstruction contract unexpectedly uses PathMask")
        if _field(reconstruction, "path_hops")["value"] != []:
            errors.append("R11 reconstruction path_hops must be empty")
        if _field(reconstruction, "cc_bins")["value"] != list(range(4, 12)):
            errors.append("R11 reconstruction bins must be exactly 4..11")
        if spec is None or spec.preprocessing_id != "path_none__cc_len4_11_binary":
            errors.append("R11 reconstruction V3 preprocessing identity mismatch")

    haystack = "\n".join(str(item).lower() for item in _walk(config))
    for term in FORBIDDEN_TEST_RATIONALE_TERMS:
        if term in haystack:
            errors.append(f"forbidden test-derived rationale term found: {term}")

    if errors:
        raise ValueError("; ".join(errors))
    return build_gate(config)


def build_gate(config: dict[str, Any]) -> dict[str, Any]:
    paper_fields = config["profiles"]["paper_text_literal"]["fields"]
    critical = config.get("critical_historical_settings", [])
    critical_statuses = [paper_fields[name]["status"] for name in critical if name in paper_fields]
    critical_unknown = sum(1 for status in critical_statuses if status == "unknown")
    critical_contradiction = sum(1 for status in critical_statuses if status == "contradictory")
    critical_mismatch = sum(1 for status in critical_statuses if status == "material_mismatch")
    critical_confirmed = sum(1 for status in critical_statuses if status in {"confirmed", "paper_only"})

    all_fields = [
        field
        for profile in config["profiles"].values()
        for field in profile.get("fields", {}).values()
    ]
    major_unknown = sum(1 for field in all_fields if field.get("status") == "unknown")
    major_mismatch = sum(1 for field in all_fields if field.get("status") == "material_mismatch")
    major_confirmed = sum(1 for field in all_fields if field.get("status") in {"confirmed", "paper_only"})

    corrected_verified = True
    reconstruction_verified = True
    exact_possible = critical_unknown == 0 and critical_contradiction == 0
    nonexact_possible = reconstruction_verified
    corrected_possible = corrected_verified
    if exact_possible:
        classification = "settings_locked"
    elif corrected_verified or reconstruction_verified:
        classification = "settings_partially_locked"
    else:
        classification = "settings_not_locked"

    return {
        "settings_lock_schema_version": config["settings_lock_schema_version"],
        "git_commit": _git_value("rev-parse", "HEAD"),
        "git_tree_hash": _git_value("rev-parse", "HEAD^{tree}"),
        "worktree_dirty": _worktree_dirty(),
        "critical_confirmed_count": critical_confirmed,
        "critical_unknown_count": critical_unknown,
        "critical_mismatch_count": critical_mismatch,
        "critical_contradiction_count": critical_contradiction,
        "major_confirmed_count": major_confirmed,
        "major_unknown_count": major_unknown,
        "major_mismatch_count": major_mismatch,
        "historical_split_resolved": False,
        "historical_backbone_resolved": True,
        "historical_feature_semantics_resolved": False,
        "historical_path_use_resolved": False,
        "historical_k11_semantics_resolved": False,
        "historical_training_recipe_resolved": False,
        "historical_selection_policy_resolved": False,
        "historical_82_22_provenance_resolved": False,
        "current_corrected_settings_verified": corrected_verified,
        "current_reconstruction_settings_verified": reconstruction_verified,
        "settings_lock_classification": classification,
        "paper_exact_reproduction_possible": exact_possible,
        "paper_nonexact_reconstruction_possible": nonexact_possible,
        "corrected_current_evaluation_possible": corrected_possible,
        "full_cache_build_approved": False,
        "seed0_integration_approved": False,
        "gpu_training_approved": False,
        "blocking_reasons": [
            "exact historical MolHIV 82.22 execution provenance unrecovered",
            "historical split, k=11 semantics, feature semantics, training recipe, and selection policy remain unknown",
            "full V3 cache build and GPU training require separate explicit approval",
        ],
        "approved_next_operations": [
            "bounded cache smoke only",
            "documentation and provenance review",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate MolHIV settings-lock profiles without data/model/cache side effects.")
    parser.add_argument("--json", action="store_true", help="Print settings-lock gate JSON to stdout.")
    parser.add_argument("--output", type=Path, help="Write settings-lock gate JSON to this path.")
    args = parser.parse_args(argv)

    gate = validate_payload(load_config())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json or not args.output:
        print(json.dumps(gate, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
