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

from csgnn.zinc_training_contracts_v1 import (  # noqa: E402
    EXPECTED_CACHE_ROOT_DIGEST,
    EXPECTED_COLLECTION_INTEGRITY,
    FEATURE_SCHEMA_SHA256,
    MODEL_PROFILE,
    PILOT_SEEDS,
    PILOT_VARIANTS,
    TRAINING_PROFILE,
    comparison_invariant_hash,
    file_sha256,
    git_value,
    run_identity,
    tracked_worktree_clean,
)
from csgnn.zinc_structural_cache_v4 import SELECTED_K, SELECTED_R, compute_zinc_v4_root_digest, default_zinc_v4_cache_root, validate_zinc_v4_cache  # noqa: E402


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a mapping")
    return payload


def _script_text() -> str:
    path = REPO_ROOT / "scripts/run_phase_d11h_zinc_gpu1.sh"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _validate_protocol(protocol: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    required = {
        "protocol_schema", "source_lineage", "accepted_dataset", "accepted_structure_cache", "task_contract",
        "model_contract", "variant_contract", "initialization_contract", "training_contract", "validation_contract",
        "test_contract", "checkpoint_contract", "result_contract", "comparison_contract", "decision_contract",
        "cost_contract", "determinism_contract", "execution_approvals", "claim_boundaries",
    }
    missing = sorted(required - set(protocol))
    if missing:
        errors.append(f"missing protocol sections: {missing}")
    approvals = protocol.get("execution_approvals", {})
    expected_false = ["gpu_preflight", "gpu_pilot_execution", "final_seed_execution", "pruning_specificity_execution", "neural_training_approved"]
    if approvals.get("cpu_training_smoke") is not True:
        errors.append("cpu_training_smoke must be true")
    for key in expected_false:
        if approvals.get(key) is not False:
            errors.append(f"{key} must be false in protocol")
    variants = protocol.get("variant_contract", {}).get("variants", [])
    if tuple(variants) != PILOT_VARIANTS:
        errors.append("pilot variants mismatch")
    if protocol.get("comparison_contract", {}).get("seeds") != list(PILOT_SEEDS):
        errors.append("pilot seeds mismatch")
    return errors


def _validate_approval(approval: dict[str, Any], protocol_path: Path, smoke_path: Path | None) -> list[str]:
    errors: list[str] = []
    checks = {
        "approval_status": approval.get("approval_status") == "approved_zinc_three_seed_pilot_only",
        "approval_scope": approval.get("approval_scope") == "exact_12_run_k4_r6_matrix",
        "implementation_commit": bool(approval.get("implementation_commit")),
        "implementation_tree": bool(approval.get("implementation_tree")) and git_value("rev-parse", f"{approval.get('implementation_commit')}^{{tree}}") == approval.get("implementation_tree"),
        "implementation_worktree_clean": approval.get("implementation_worktree_clean") is True,
        "dataset_source_digest": approval.get("dataset_source_digest") == "0e82a286a8b30212a8e6ae76c762e041cc17e7c5cc4132d9132793f8145a300f",
        "feature_schema_sha256": approval.get("feature_schema_sha256") == FEATURE_SCHEMA_SHA256,
        "selected_K": approval.get("selected_K") == SELECTED_K,
        "selected_R": approval.get("selected_R") == SELECTED_R,
        "cache_collection_integrity_sha256": approval.get("cache_collection_integrity_sha256") == EXPECTED_COLLECTION_INTEGRITY,
        "cache_root_content_digest": approval.get("cache_root_content_digest") == EXPECTED_CACHE_ROOT_DIGEST,
        "protocol_sha256": approval.get("protocol_sha256") == file_sha256(protocol_path),
        "variants": tuple(approval.get("variants", [])) == PILOT_VARIANTS,
        "seeds": tuple(approval.get("seeds", [])) == PILOT_SEEDS,
        "run_count": approval.get("run_count") == 12,
        "model_profile": approval.get("model_profile") == MODEL_PROFILE,
        "training_profile": approval.get("training_profile") == TRAINING_PROFILE,
        "physical_gpu": approval.get("physical_gpu") == 1,
        "cuda_visible_devices": str(approval.get("cuda_visible_devices")) == "1",
        "logical_device": approval.get("logical_device") == "cuda:0",
        "gpu_pilot_execution_approved": approval.get("gpu_pilot_execution_approved") is True,
        "final_seed_execution_approved": approval.get("final_seed_execution_approved") is False,
        "pruning_specificity_execution_approved": approval.get("pruning_specificity_execution_approved") is False,
        "automatic_next_phase_approved": approval.get("automatic_next_phase_approved") is False,
        "paper_exact_reproduction_approved": approval.get("paper_exact_reproduction_approved") is False,
    }
    for key, ok in checks.items():
        if not ok:
            errors.append(f"approval check failed: {key}")
    if smoke_path is not None:
        if not smoke_path.exists():
            errors.append("missing CPU smoke evidence")
        elif approval.get("cpu_smoke_evidence_sha256") != file_sha256(smoke_path):
            errors.append("CPU smoke evidence digest mismatch")
    script = _script_text()
    for needle in ("CUDA_VISIBLE_DEVICES=1", "cuda:0", "CUBLAS_WORKSPACE_CONFIG=:4096:8", "--train"):
        if needle not in script:
            errors.append(f"launch script missing {needle}")
    for forbidden in ("CUDA_VISIBLE_DEVICES=0", "cuda:1", "--build", "automatic_next_phase", "parallel"):
        if forbidden in script:
            errors.append(f"launch script contains forbidden text {forbidden}")
    return errors


def _validate_cpu_smoke(root: Path) -> list[str]:
    errors: list[str] = []
    evidence_path = root / "cpu_smoke_evidence.json"
    if not evidence_path.exists():
        return ["missing CPU smoke evidence"]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if evidence.get("scope") != "bounded_cpu_smoke_nonpilot" or evidence.get("approved_as_pilot_observation") is not False:
        errors.append("CPU smoke scope/provenance mismatch")
    if evidence.get("all_four_variants_complete") is not True:
        errors.append("not all four smoke variants completed")
    if evidence.get("cache_root_digest_before") != EXPECTED_CACHE_ROOT_DIGEST or evidence.get("cache_root_digest_after") != EXPECTED_CACHE_ROOT_DIGEST:
        errors.append("cache digest changed during smoke")
    if evidence.get("cuda_invoked") is not False or evidence.get("real_pilot_executed") is not False:
        errors.append("smoke invoked CUDA or pilot execution")
    for run in evidence.get("runs", []):
        if run.get("status") != "ok":
            errors.append("smoke run status not ok")
        if run.get("test_evaluated") is not False:
            errors.append("smoke evaluated test")
        branch = run.get("branch_activity", {})
        variant = run.get("variant")
        if variant in {"hop_gine_geodesic", "full_csgnn_geodesic_cc"} and branch.get("path_branch_active") is not True:
            errors.append(f"path branch inactive for {variant}")
        if variant in {"cc_witness_gine", "full_csgnn_geodesic_cc"} and branch.get("cycle_branch_active") is not True:
            errors.append(f"cycle branch inactive for {variant}")
    return errors


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    protocol = _load_yaml(args.protocol)
    errors = _validate_protocol(protocol)
    cache = validate_zinc_v4_cache(default_zinc_v4_cache_root()) if args.strict_cache_provenance else {}
    digest = compute_zinc_v4_root_digest(default_zinc_v4_cache_root())
    if digest != EXPECTED_CACHE_ROOT_DIGEST:
        errors.append("cache root digest mismatch")
    identities = [run_identity(variant, seed, "pilot_train") for seed in PILOT_SEEDS for variant in PILOT_VARIANTS]
    comparison_hashes = {seed: comparison_invariant_hash(seed) for seed in PILOT_SEEDS}
    report = {
        "validator_schema_version": 1,
        "preflight": bool(args.preflight),
        "protocol": str(args.protocol),
        "cache_root_content_digest": digest,
        "cache_collection_integrity_sha256": cache.get("collection_manifest", {}).get("collection_integrity_sha256"),
        "artifact_count": cache.get("artifact_count"),
        "selected_K": SELECTED_K,
        "selected_R": SELECTED_R,
        "run_identities": identities,
        "unique_run_identity_count": len({row["run_identity_hash"] for row in identities}),
        "comparison_invariant_hashes": comparison_hashes,
        "unique_comparison_invariant_hash_count": len(set(comparison_hashes.values())),
        "pilot_result_validation_complete": False,
        "cuda_invoked": False,
        "real_pilot_executed": False,
    }
    if args.verify_cpu_smoke:
        errors.extend(_validate_cpu_smoke(Path("results/csgnn/zinc_pilot_v1/cpu_smoke")))
    if args.approval:
        smoke_path = Path("results/csgnn/zinc_pilot_v1/cpu_smoke/cpu_smoke_evidence.json")
        errors.extend(_validate_approval(_load_yaml(args.approval), args.protocol, smoke_path))
    if args.verify_pilot_results:
        errors.append("pilot result validation is implemented but D.11H results are not present")
    report["validation_passed"] = not errors
    report["errors"] = errors
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate D.11G ZINC pilot protocol and approval.")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-cpu-smoke", action="store_true")
    parser.add_argument("--verify-pilot-results", action="store_true")
    parser.add_argument("--strict-cache-provenance", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report(args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else f"validation_passed={report['validation_passed']}")
    return 0 if report["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
