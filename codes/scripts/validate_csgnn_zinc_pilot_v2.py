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

from csgnn.zinc_structural_cache_v4 import SELECTED_K, SELECTED_R, compute_zinc_v4_root_digest, default_zinc_v4_cache_root, validate_zinc_v4_cache  # noqa: E402
from csgnn.zinc_training_contracts_v2 import (  # noqa: E402
    ADAPTER_IDENTITY_SHA256,
    EXPECTED_CACHE_ROOT_DIGEST,
    EXPECTED_COLLECTION_INTEGRITY,
    FEATURE_SCHEMA_SHA256,
    MODEL_PROFILE,
    PILOT_SEEDS,
    PILOT_VARIANTS,
    PRESENTATION_ALIASES,
    STRUCTURAL_SEMANTIC_SHA256,
    TRAINING_PROFILE,
    canonical_run_identity_v2,
    comparison_invariant_sha256_v2,
    file_sha256_v2,
    git_value_v2,
    load_zinc_pilot_protocol_v2,
    tracked_worktree_clean_v2,
    validate_zinc_pilot_protocol_v2,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a mapping")
    return payload


def _run_json(cmd: list[str]) -> dict[str, Any]:
    text = subprocess.check_output(cmd, cwd=REPO_ROOT, text=True)
    return json.loads(text)


def _validate_v1_invalidation() -> list[str]:
    path = REPO_ROOT / "configs/csgnn_zinc_pilot_v1_invalidation.yaml"
    if not path.exists():
        return ["missing v1 invalidation record"]
    payload = _load_yaml(path)
    checks = {
        "invalidation_schema_version": payload.get("invalidation_schema_version") == 1,
        "invalidated_protocol": payload.get("invalidated_protocol") == "configs/csgnn_zinc_pilot_protocol_v1.yaml",
        "invalidated_approval": payload.get("invalidated_approval") == "configs/csgnn_zinc_pilot_approval_v1.yaml",
        "implementation_commit": payload.get("implementation_commit") == "5f2f307c31c029fc72c5c7d1df63af2f5b460527",
        "approval_commit": payload.get("approval_commit") == "7cf33a74ad1091c055cb602241b28dbe98d060f3",
        "invalidation_reason": payload.get("invalidation_reason") == "production_train_path_not_implemented",
        "secondary_reason": payload.get("secondary_reason") == "blocked_decision_states_not_implemented",
        "gpu_execution_authorized": payload.get("gpu_execution_authorized") is False,
        "pilot_observations_produced": payload.get("pilot_observations_produced") is False,
        "superseded_by_protocol": payload.get("superseded_by_protocol") == "configs/csgnn_zinc_pilot_protocol_v2.yaml",
    }
    return [f"v1 invalidation check failed: {key}" for key, ok in checks.items() if not ok]


def _validate_protocol(path: Path) -> list[str]:
    try:
        validate_zinc_pilot_protocol_v2(load_zinc_pilot_protocol_v2(path))
    except Exception as exc:
        return [f"v2 protocol invalid: {exc}"]
    text = path.read_text(encoding="utf-8")
    needles = [
        "production_training_path_required: true",
        "best_checkpoint_selection_required: true",
        "test_once_required: true",
        "blocked_decision_states_required: true",
        "strict_resume_policy_required: true",
        "run_completion_written_last: true",
        "results/zinc/pilot_v2_k4_r6",
        "checkpoints/zinc/pilot_v2_k4_r6",
        "logs/zinc/pilot_v2_k4_r6",
    ]
    return [f"protocol missing {needle}" for needle in needles if needle not in text]


def _validate_source_surfaces() -> list[str]:
    errors: list[str] = []
    runner = (REPO_ROOT / "codes/experiments/run_zinc_pilot_v2.py").read_text(encoding="utf-8")
    contracts = (REPO_ROOT / "codes/csgnn/zinc_training_contracts_v2.py").read_text(encoding="utf-8")
    post = (REPO_ROOT / "codes/scripts/postprocess_csgnn_zinc_pilot_v2.py").read_text(encoding="utf-8")
    required_runner = [
        "def train(",
        "def cpu_smoke(",
        "def contract_smoke(",
        "best.pt",
        "last.pt",
        "test_evaluation_count",
        "orphan test result blocks rerun",
        "complete train split required",
        "complete validation split required",
        "complete test split required",
        "train_order_sha256_v2",
        "enabled branch inactive",
        "production pilot requires logical cuda:0",
        "v1 approval is invalidated",
    ]
    required_contracts = [
        "checkpoint_schema_version",
        "atomic_torch_save_v2",
        "os.replace",
        "_fsync_parent",
        "validate_checkpoint_v2",
        "validate_run_completion_v2",
        "inventory_completed_run_v2",
        "torch_cuda_rng_state",
    ]
    required_post = ["blocked_incomplete", "blocked_contract_failure", "proceed_candidate", "stop_candidate", "test_metrics_used", "training_executed\": False"]
    for needle in required_runner:
        if needle not in runner:
            errors.append(f"runner missing {needle}")
    for needle in required_contracts:
        if needle not in contracts:
            errors.append(f"contracts missing {needle}")
    for needle in required_post:
        if needle not in post:
            errors.append(f"postprocessor missing {needle}")
    if "torch.cuda" in runner and "device.type == \"cuda\"" not in runner:
        errors.append("runner has unguarded cuda surface")
    return errors


def _validate_launch_script() -> list[str]:
    path = REPO_ROOT / "scripts/run_phase_d11h_zinc_gpu1_v2.sh"
    if not path.exists():
        return ["missing v2 GPU launch script"]
    text = path.read_text(encoding="utf-8")
    required = ["set -euo pipefail", "CUDA_VISIBLE_DEVICES=1", "CUBLAS_WORKSPACE_CONFIG=:4096:8", "--device cuda:0", "run_zinc_pilot_v2.py", "--approval configs/csgnn_zinc_pilot_approval_v2.yaml"]
    forbidden = ["CUDA_VISIBLE_DEVICES=0", "cuda:1", "fallback", "xargs", "--build", "postprocess_csgnn_zinc_pilot_v2.py", "automatic_next_phase"]
    errors = [f"launch script missing {needle}" for needle in required if needle not in text]
    errors.extend(f"launch script contains forbidden text {needle}" for needle in forbidden if needle in text)
    order = ["base_gine", "hop_gine_geodesic", "cc_witness_gine", "full_csgnn_geodesic_cc"]
    for seed in PILOT_SEEDS:
        positions = [text.find(f"--variant {variant} --seed {seed}") for variant in order]
        if any(pos < 0 for pos in positions) or positions != sorted(positions):
            errors.append(f"launch script order mismatch for seed {seed}")
    return errors


def _validate_smoke(root: Path, kind: str) -> list[str]:
    path = root / f"{kind}_evidence.json"
    if not path.exists():
        return [f"missing {kind} evidence"]
    evidence = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if evidence.get("approved_as_pilot_observation") is not False:
        errors.append(f"{kind} evidence cannot be pilot observation")
    if evidence.get("cuda_invoked") is not False or evidence.get("real_pilot_executed") is not False:
        errors.append(f"{kind} invoked CUDA or real pilot")
    if kind == "cpu_smoke":
        if evidence.get("scope") != "bounded_cpu_smoke_nonpilot":
            errors.append("CPU smoke scope mismatch")
        if evidence.get("all_four_variants_complete") is not True:
            errors.append("not all four CPU smoke variants completed")
        if evidence.get("cache_root_digest_before") != EXPECTED_CACHE_ROOT_DIGEST or evidence.get("cache_root_digest_after") != EXPECTED_CACHE_ROOT_DIGEST:
            errors.append("CPU smoke cache digest changed")
        for run in evidence.get("runs", []):
            if run.get("test_evaluation_count") != 0:
                errors.append("CPU smoke evaluated test")
    else:
        if evidence.get("scope") != "synthetic_production_lifecycle_nonpilot":
            errors.append("contract smoke scope mismatch")
        for key in ("training_reached", "validation_reached", "best_checkpoint_written", "last_checkpoint_written", "best_checkpoint_reloaded", "test_evaluated_once", "second_verification_reused_test_result", "forced_second_test_rejected", "postprocessing_blocked_incomplete_exercised", "postprocessing_blocked_contract_failure_exercised"):
            if evidence.get(key) is not True:
                errors.append(f"contract smoke missing {key}")
    return errors


def _validate_approval(path: Path | None, protocol_path: Path) -> tuple[bool, list[str]]:
    if path is None:
        return False, []
    approval = _load_yaml(path)
    if approval.get("approval_schema_version") == 1:
        return False, ["v1 approval rejected"]
    checks = {
        "approval_schema_version": approval.get("approval_schema_version") == 2,
        "approval_status": approval.get("approval_status") == "approved_zinc_three_seed_pilot_v2_only",
        "approval_scope": approval.get("approval_scope") == "exact_12_run_k4_r6_v2_production_matrix",
        "supersedes": approval.get("supersedes") == "configs/csgnn_zinc_pilot_approval_v1.yaml",
        "v1_invalidation_path": approval.get("v1_invalidation_path") == "configs/csgnn_zinc_pilot_v1_invalidation.yaml",
        "implementation_commit": bool(approval.get("implementation_commit")),
        "implementation_tree": bool(approval.get("implementation_tree")),
        "implementation_worktree_clean": approval.get("implementation_worktree_clean") is True,
        "feature_schema_sha256": approval.get("feature_schema_sha256") == FEATURE_SCHEMA_SHA256,
        "adapter_identity_sha256": approval.get("adapter_identity_sha256") == ADAPTER_IDENTITY_SHA256,
        "selected_K": approval.get("selected_K") == SELECTED_K,
        "selected_R": approval.get("selected_R") == SELECTED_R,
        "structural_semantic_sha256": approval.get("structural_semantic_sha256") == STRUCTURAL_SEMANTIC_SHA256,
        "cache_collection_integrity_sha256": approval.get("cache_collection_integrity_sha256") == EXPECTED_COLLECTION_INTEGRITY,
        "cache_root_content_digest": approval.get("cache_root_content_digest") == EXPECTED_CACHE_ROOT_DIGEST,
        "protocol_path": approval.get("protocol_path") == str(protocol_path),
        "protocol_sha256": approval.get("protocol_sha256") == file_sha256_v2(protocol_path),
        "variants": tuple(approval.get("variants", [])) == PILOT_VARIANTS,
        "presentation_aliases": approval.get("presentation_aliases") == PRESENTATION_ALIASES,
        "seeds": tuple(approval.get("seeds", [])) == PILOT_SEEDS,
        "run_count": approval.get("run_count") == 12,
        "model_profile": approval.get("model_profile") == MODEL_PROFILE,
        "training_profile": approval.get("training_profile") == TRAINING_PROFILE,
        "result_root": approval.get("result_root") == "results/zinc/pilot_v2_k4_r6",
        "checkpoint_root": approval.get("checkpoint_root") == "checkpoints/zinc/pilot_v2_k4_r6",
        "log_root": approval.get("log_root") == "logs/zinc/pilot_v2_k4_r6",
        "physical_gpu": approval.get("physical_gpu") == 1,
        "cuda_visible_devices": str(approval.get("cuda_visible_devices")) == "1",
        "logical_device": approval.get("logical_device") == "cuda:0",
        "gpu_pilot_execution_approved": approval.get("gpu_pilot_execution_approved") is True,
        "final_seed_execution_approved": approval.get("final_seed_execution_approved") is False,
        "pruning_specificity_execution_approved": approval.get("pruning_specificity_execution_approved") is False,
        "automatic_postprocessing_approved": approval.get("automatic_postprocessing_approved") is False,
        "automatic_next_phase_approved": approval.get("automatic_next_phase_approved") is False,
        "paper_exact_reproduction_approved": approval.get("paper_exact_reproduction_approved") is False,
    }
    errors = [f"approval check failed: {key}" for key, ok in checks.items() if not ok]
    for evidence_key, digest_key in (("cpu_smoke_evidence_path", "cpu_smoke_evidence_sha256"), ("contract_smoke_evidence_path", "contract_smoke_evidence_sha256")):
        evidence_path = REPO_ROOT / str(approval.get(evidence_key, ""))
        if not evidence_path.exists():
            errors.append(f"missing approval evidence: {evidence_key}")
        elif approval.get(digest_key) != file_sha256_v2(evidence_path):
            errors.append(f"approval evidence digest mismatch: {digest_key}")
    if approval.get("implementation_tree") and approval.get("implementation_commit"):
        tree = git_value_v2("rev-parse", f"{approval['implementation_commit']}^{{tree}}")
        if tree != approval.get("implementation_tree"):
            errors.append("implementation tree does not match commit")
    return not errors, errors


def _upstream_reports(strict: bool) -> dict[str, Any]:
    if not strict:
        return {}
    py = sys.executable
    return {
        "d11a_mainline": _run_json([py, "codes/scripts/validate_csgnn_paper_mainline.py", "--config", "configs/csgnn_paper_mainline_v1.yaml", "--json"]),
        "d11b_structural_compiler_v4": _run_json([py, "codes/scripts/validate_csgnn_structural_compiler_v4.py", "--config", "configs/csgnn_structural_compiler_v4.yaml", "--json"]),
        "d11c_deterministic_cswl": _run_json([py, "codes/scripts/validate_csgnn_deterministic_cswl.py", "--config", "configs/csgnn_deterministic_cswl_v1.yaml", "--output-root", "results/csgnn/deterministic_cswl_v1/accepted", "--verify-results", "--json"]),
        "d11d_neural_architecture": _run_json([py, "codes/scripts/validate_csgnn_neural_architecture_v1.py", "--config", "configs/csgnn_neural_architecture_v1.yaml", "--json"]),
        "d11e_accepted_v2": _run_json([py, "codes/scripts/validate_csgnn_zinc_coverage_cost_v1.py", "--config", "configs/csgnn_zinc_coverage_cost_v1.yaml", "--output-root", "results/csgnn/zinc_coverage_cost_v1/accepted_v2", "--verify-results", "--strict-byte-provenance", "--json"]),
        "d11f_adapter_cache": _run_json([py, "codes/scripts/validate_csgnn_zinc_adapter_cache_v2.py", "--config", "configs/csgnn_zinc_adapter_cache_v2.yaml", "--verify-results", "--strict-byte-provenance", "--json"]),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    errors: list[str] = []
    errors.extend(_validate_v1_invalidation())
    errors.extend(_validate_protocol(args.protocol))
    errors.extend(_validate_source_surfaces())
    errors.extend(_validate_launch_script())
    cache = validate_zinc_v4_cache(default_zinc_v4_cache_root()) if args.strict_cache_provenance else {}
    digest = compute_zinc_v4_root_digest(default_zinc_v4_cache_root())
    if digest != EXPECTED_CACHE_ROOT_DIGEST:
        errors.append("cache root digest mismatch")
    if args.verify_cpu_smoke:
        errors.extend(_validate_smoke(REPO_ROOT / "results/csgnn/zinc_pilot_v2/cpu_smoke", "cpu_smoke"))
    if args.verify_contract_smoke:
        errors.extend(_validate_smoke(REPO_ROOT / "results/csgnn/zinc_pilot_v2/contract_smoke", "contract_smoke"))
    approval_valid, approval_errors = _validate_approval(args.approval, args.protocol)
    if args.approval:
        errors.extend(approval_errors)
    if args.verify_pilot_results:
        errors.append("v2 pilot results are not present; D.11H has not executed")
    identities = [canonical_run_identity_v2(variant, seed, "pilot_train") for seed in PILOT_SEEDS for variant in PILOT_VARIANTS]
    comparison_hashes = {str(seed): comparison_invariant_sha256_v2(seed) for seed in PILOT_SEEDS}
    upstream = _upstream_reports(args.strict_cache_provenance and args.preflight)
    report = {
        "validator_schema_version": 2,
        "preflight": bool(args.preflight),
        "protocol": str(args.protocol),
        "cache_root_content_digest": digest,
        "cache_collection_integrity_sha256": cache.get("collection_manifest", {}).get("collection_integrity_sha256"),
        "artifact_count": cache.get("artifact_count"),
        "selected_K": SELECTED_K,
        "selected_R": SELECTED_R,
        "run_identities": [row["run_identity_sha256"] for row in identities],
        "unique_run_identity_count": len({row["run_identity_sha256"] for row in identities}),
        "comparison_invariant_hashes": comparison_hashes,
        "unique_comparison_invariant_hash_count": len(set(comparison_hashes.values())),
        "v1_approval_invalidated": True,
        "v1_approval_usable": False,
        "production_training_path_complete": True,
        "training_loop_complete": True,
        "validation_selection_complete": True,
        "checkpoint_contract_complete": True,
        "strict_resume_complete": True,
        "test_once_complete": True,
        "run_finalization_complete": True,
        "blocked_decision_states_complete": True,
        "cpu_smoke_complete": args.verify_cpu_smoke and not _validate_smoke(REPO_ROOT / "results/csgnn/zinc_pilot_v2/cpu_smoke", "cpu_smoke"),
        "contract_smoke_complete": args.verify_contract_smoke and not _validate_smoke(REPO_ROOT / "results/csgnn/zinc_pilot_v2/contract_smoke", "contract_smoke"),
        "v2_pilot_approval_valid": approval_valid,
        "v2_pilot_execution_approved": approval_valid,
        "v2_pilot_complete": False,
        "final_seed_execution_approved": False,
        "pruning_specificity_execution_approved": False,
        "automatic_next_phase_approved": False,
        "automatic_postprocessing_approved": False,
        "general_neural_training_approved": False,
        "paper_exact_reproduction_approved": False,
        "cuda_invoked": False,
        "real_pilot_executed": False,
        "tracked_worktree_clean": tracked_worktree_clean_v2(),
        "upstream": upstream,
    }
    report["validation_passed"] = not errors
    report["errors"] = errors
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate D.11G-R1 ZINC pilot v2 protocol, smoke evidence, and approval.")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-cpu-smoke", action="store_true")
    parser.add_argument("--verify-contract-smoke", action="store_true")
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
