from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.zinc_structural_cache_v4 import default_zinc_v4_cache_root, validate_zinc_v4_cache  # noqa: E402
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    ADAPTER_IDENTITY_SHA256, EXPECTED_CACHE_ROOT_DIGEST, EXPECTED_COLLECTION_INTEGRITY,
    FEATURE_SCHEMA_SHA256, MODEL_PROFILE, PILOT_SEEDS, PILOT_VARIANTS, PROTOCOL_VERSION,
    STRUCTURAL_SEMANTIC_SHA256, TRAINING_PROFILE, canonical_run_identity_v3,
    comparison_invariant_sha256_v3, file_sha256_v3, git_value_v3,
    load_zinc_pilot_protocol_v3, tracked_worktree_clean_v3, validate_zinc_pilot_protocol_v3,
    verify_cache_digest_unchanged_v3,
)


def _yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict): raise ValueError(f"{path} must be mapping")
    return payload


def _invalidation(path: Path, version: int) -> tuple[bool, list[str]]:
    if not path.exists(): return False, [f"missing v{version} invalidation"]
    payload = _yaml(path); errors = []
    if payload.get("invalidation_schema_version") != 1: errors.append("invalidation_schema")
    if payload.get("gpu_execution_authorized") is not False: errors.append("gpu_execution_authorized")
    if payload.get("pilot_observations_produced") is not False: errors.append("pilot_observations_produced")
    if version == 2:
        exact = {"implementation_commit": "ba76b5ba4ed066cb70d875e1470797c42f13284c", "approval_commit": "a896021ccefc70ecd2098d7d2bb4632280701df3", "audit_sha256": "acca9eabcee74b4194891db5b02c41f30a7479ac14cdc1e49953fc06d3c0ff02", "primary_status": "unsafe_incomplete_production_lifecycle"}
        errors += [key for key, value in exact.items() if payload.get(key) != value]
        audit = REPO_ROOT / str(payload.get("audit_path", ""))
        if not audit.exists() or file_sha256_v3(audit) != payload.get("audit_sha256"): errors.append("audit_identity")
    return not errors, errors


def _source_gates() -> tuple[dict[str, bool], list[str]]:
    runner = (REPO_ROOT / "codes/experiments/run_zinc_pilot_v3.py").read_text(); contracts = (REPO_ROOT / "codes/csgnn/zinc_training_contracts_v3.py").read_text(); post = (REPO_ROOT / "codes/scripts/postprocess_csgnn_zinc_pilot_v3.py").read_text(); errors = []
    requirements = {
        "production_training_path_complete": (runner, ["def run_production_lifecycle_v3", "def train(", "model.train()", "optimizer.step()"]),
        "deterministic_dataloader_complete": (runner, ["DataLoader", "ExplicitOrderSampler", "train_order_for_epoch_v3", "num_workers=0"]),
        "structure_preload_once_complete": (runner, ["prepare_real_data_v3", "train_structure_preload_count", "validation_structure_preload_count"]),
        "training_loop_complete": (runner, ["loss.backward()", "clip_grad_norm_", "nonfinite_loss", "full train count required"]),
        "validation_selection_complete": (runner, ["validation_mae < best", "best.pt", "completion_candidate.json"]),
        "checkpoint_contract_complete": (contracts, ["checkpoint_schema_version\": 3", "next_epoch", "optimizer_state", "test_evaluation_count\": 0"]),
        "rng_restore_complete": (contracts, ["random.setstate", "np.random.set_state", "torch.set_rng_state", "torch.cuda.set_rng_state_all"]),
        "strict_resume_complete": (runner, ["optimizer.load_state_dict", "start_epoch = int(last[\"next_epoch\"])", "restore_rng_state_v3"]),
        "completed_run_reuse_guard_complete": (runner, ["completed_read_only_reuse", "classify_existing_run_v3"]),
        "test_data_firewall_complete": (runner, ["test_data_firewall_violation_before_freeze", "data.test_factory()", "completion_candidate.json"]),
        "test_once_complete": (runner, ["test_once_receipt.json", "test_inference_invocation_count"]),
        "test_result_identity_complete": (contracts, ["validate_test_receipt_v3", "test_result_sha256"]),
        "run_finalization_complete": (runner, ["run_file_inventory.json", "run_completion.json"]),
        "completion_validation_complete": (contracts, ["def validate_run_completion_v3", "failure_types", "completion_not_written_last"]),
        "blocked_decision_states_complete": (post, ["blocked_incomplete", "blocked_contract_failure", "proceed_candidate", "stop_candidate"]),
    }
    gates = {}
    for key, (text, needles) in requirements.items():
        gates[key] = all(needle in text for needle in needles)
        if not gates[key]: errors.append("source_contract:" + key)
    return gates, errors


def _smoke(path: Path, kind: str, *, require_clean: bool = False) -> tuple[bool, list[str]]:
    if not path.exists(): return False, ["missing_" + kind]
    try: evidence = json.loads(path.read_text())
    except Exception: return False, ["malformed_" + kind]
    errors = []
    if evidence.get("approved_as_pilot_observation") is not False or evidence.get("cuda_invoked") is not False or evidence.get("real_pilot_executed") is not False: errors.append(kind + "_scope")
    commit = evidence.get("implementation_commit"); tree = evidence.get("implementation_tree")
    if not commit or git_value_v3("rev-parse", f"{commit}^{{tree}}") != tree: errors.append(kind + "_implementation_identity")
    if require_clean and evidence.get("implementation_worktree_clean") is not True: errors.append(kind + "_implementation_not_clean")
    if kind == "cpu_smoke":
        checks = {"four": evidence.get("all_four_variants_complete"), "loader": evidence.get("real_dataloader_observed"), "no_test": evidence.get("test_adapter_access_count") == 0, "cache_before": evidence.get("cache_root_digest_before") == EXPECTED_CACHE_ROOT_DIGEST, "cache_after": evidence.get("cache_root_digest_after") == EXPECTED_CACHE_ROOT_DIGEST, "activity": evidence.get("enabled_branches_active")}
    else:
        checks = {"shared": evidence.get("production_lifecycle_function") == "run_production_lifecycle_v3", "loader": evidence.get("dataloader_batches_observed"), "updates": evidence.get("optimizer_updates_observed"), "firewall": evidence.get("test_access_count_before_freeze") == 0, "once": evidence.get("test_inference_invocation_count") == 1, "reuse": evidence.get("completed_read_only_reuse_status") == "completed_read_only_reuse" and evidence.get("completed_reuse_files_unchanged"), "second": evidence.get("forced_second_test_guard_result") == "rejected", "orphan": evidence.get("orphan_test_guard_state") == "orphan_test_result", "resume": evidence.get("resume_started_at_next_epoch") and evidence.get("interrupted_resumed_semantic_equivalence"), "rng": evidence.get("rng_roundtrip_equal"), "malformed": evidence.get("malformed_completion_validation_status") == "contract_violation", "decisions": evidence.get("postprocess_decisions_observed") == {"incomplete": "blocked_incomplete", "malformed": "blocked_contract_failure", "proceed": "proceed_candidate", "stop": "stop_candidate"}}
    errors += [f"{kind}_behavior:{key}" for key, value in checks.items() if value is not True]
    return not errors, errors


def _approval(path: Path | None, protocol: Path, cpu_path: Path, contract_path: Path) -> tuple[bool, list[str], dict[str, Any] | None]:
    if path is None: return False, [], None
    try: payload = _yaml(path)
    except Exception as exc: return False, ["approval_load:" + str(exc)], None
    checks = {"schema": payload.get("approval_schema_version") == 3, "status": payload.get("approval_status") == "approved_zinc_three_seed_pilot_v3_only", "scope": payload.get("approval_scope") == "exact_12_run_k4_r6_v3_production_matrix", "supersedes": payload.get("supersedes") == "configs/csgnn_zinc_pilot_approval_v2.yaml", "invalidation": payload.get("v2_invalidation_path") == "configs/csgnn_zinc_pilot_v2_invalidation.yaml", "clean": payload.get("implementation_worktree_clean") is True, "dataset": payload.get("dataset_source_digest") == "0e82a286a8b30212a8e6ae76c762e041cc17e7c5cc4132d9132793f8145a300f", "feature": payload.get("feature_schema_sha256") == FEATURE_SCHEMA_SHA256, "adapter": payload.get("adapter_identity_sha256") == ADAPTER_IDENTITY_SHA256, "K": payload.get("selected_K") == 4, "R": payload.get("selected_R") == 6, "semantic": payload.get("structural_semantic_sha256") == STRUCTURAL_SEMANTIC_SHA256, "collection": payload.get("cache_collection_integrity_sha256") == EXPECTED_COLLECTION_INTEGRITY, "cache": payload.get("cache_root_content_digest") == EXPECTED_CACHE_ROOT_DIGEST, "protocol_path": payload.get("protocol_path") == str(protocol), "protocol_sha": payload.get("protocol_sha256") == file_sha256_v3(protocol), "variants": tuple(payload.get("variants", ())) == PILOT_VARIANTS, "seeds": tuple(payload.get("seeds", ())) == PILOT_SEEDS, "runs": payload.get("run_count") == 12, "model": payload.get("model_profile") == MODEL_PROFILE, "training": payload.get("training_profile") == TRAINING_PROFILE, "result_root": payload.get("result_root") == "results/zinc/pilot_v3_k4_r6", "checkpoint_root": payload.get("checkpoint_root") == "checkpoints/zinc/pilot_v3_k4_r6", "log_root": payload.get("log_root") == "logs/zinc/pilot_v3_k4_r6", "gpu": payload.get("physical_gpu") == 1 and str(payload.get("cuda_visible_devices")) == "1" and payload.get("logical_device") == "cuda:0", "execute": payload.get("gpu_pilot_execution_approved") is True, "final_false": payload.get("final_seed_execution_approved") is False, "pruning_false": payload.get("pruning_specificity_execution_approved") is False, "auto_post_false": payload.get("automatic_postprocessing_approved") is False, "auto_next_false": payload.get("automatic_next_phase_approved") is False, "exact_false": payload.get("paper_exact_reproduction_approved") is False, "cpu_evidence": payload.get("cpu_smoke_evidence_path") == str(cpu_path.relative_to(REPO_ROOT)) and payload.get("cpu_smoke_evidence_sha256") == file_sha256_v3(cpu_path), "contract_evidence": payload.get("contract_smoke_evidence_path") == str(contract_path.relative_to(REPO_ROOT)) and payload.get("contract_smoke_evidence_sha256") == file_sha256_v3(contract_path)}
    commit = payload.get("implementation_commit"); tree = payload.get("implementation_tree"); checks["implementation"] = bool(commit and tree and git_value_v3("rev-parse", f"{commit}^{{tree}}") == tree)
    errors = ["approval:" + key for key, value in checks.items() if not value]; return not errors, errors, payload


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    errors = []
    try: validate_zinc_pilot_protocol_v3(load_zinc_pilot_protocol_v3(args.protocol)); protocol_valid = True
    except Exception as exc: protocol_valid = False; errors.append("protocol:" + str(exc))
    v1, e1 = _invalidation(REPO_ROOT / "configs/csgnn_zinc_pilot_v1_invalidation.yaml", 1); v2, e2 = _invalidation(REPO_ROOT / "configs/csgnn_zinc_pilot_v2_invalidation.yaml", 2); errors += e1 + e2
    source, source_errors = _source_gates(); errors += source_errors
    cpu_path = REPO_ROOT / "results/csgnn/zinc_pilot_v3/cpu_smoke/cpu_smoke_evidence.json"; contract_path = REPO_ROOT / "results/csgnn/zinc_pilot_v3/contract_smoke/contract_smoke_evidence.json"
    cpu_ok, cpu_errors = _smoke(cpu_path, "cpu_smoke", require_clean=args.approval is not None) if args.verify_cpu_smoke else (False, []); contract_ok, contract_errors = _smoke(contract_path, "contract_smoke", require_clean=args.approval is not None) if args.verify_contract_smoke else (False, []); errors += cpu_errors + contract_errors
    approval_ok, approval_errors, approval = _approval(args.approval, args.protocol, cpu_path, contract_path); errors += approval_errors
    cache = validate_zinc_v4_cache(default_zinc_v4_cache_root()); digest = verify_cache_digest_unchanged_v3()
    identities = [canonical_run_identity_v3(v, s, "production", implementation_commit=approval.get("implementation_commit") if approval else None, implementation_tree=approval.get("implementation_tree") if approval else None) for s in PILOT_SEEDS for v in PILOT_VARIANTS]
    pilot_complete = False
    if args.verify_pilot_results:
        from scripts.postprocess_csgnn_zinc_pilot_v3 import build_postprocess_v3
        identity_factory = (lambda variant, seed: canonical_run_identity_v3(variant, seed, "production", implementation_commit=approval["implementation_commit"], implementation_tree=approval["implementation_tree"])) if approval else None
        decision = build_postprocess_v3(REPO_ROOT / "results/zinc/pilot_v3_k4_r6", identity_factory=identity_factory); pilot_complete = decision.get("observed_complete_count") == 12 and decision.get("decision") in {"proceed_candidate", "stop_candidate"}
        if not pilot_complete: errors.append("pilot_results_incomplete_or_invalid")
    report = {"validator_schema_version": 3, "protocol_valid": protocol_valid, "v1_approval_invalidated": v1, "v2_approval_invalidated": v2, **source, "cpu_smoke_complete": cpu_ok, "contract_smoke_complete": contract_ok, "v3_approval_valid": approval_ok, "v3_pilot_execution_approved": approval_ok and cpu_ok and contract_ok and all(source.values()), "v3_pilot_complete": pilot_complete, "final_seed_execution_approved": False, "pruning_specificity_execution_approved": False, "automatic_next_phase_approved": False, "automatic_postprocessing_approved": False, "cache_root_content_digest": digest, "cache_collection_integrity_sha256": cache["collection_manifest"]["collection_integrity_sha256"], "run_identities": [x["run_identity_sha256"] for x in identities], "unique_run_identity_count": len({x["run_identity_sha256"] for x in identities}), "comparison_invariant_hashes": {str(s): comparison_invariant_sha256_v3(s) for s in PILOT_SEEDS}, "unique_comparison_invariant_hash_count": len({comparison_invariant_sha256_v3(s) for s in PILOT_SEEDS}), "cuda_invoked": False, "real_pilot_executed": False, "tracked_worktree_clean": tracked_worktree_clean_v3(), "errors": errors}; report["validation_passed"] = not errors; return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Behavioral validator for ZINC pilot v3")
    parser.add_argument("--protocol", type=Path, required=True); parser.add_argument("--approval", type=Path); parser.add_argument("--preflight", action="store_true"); parser.add_argument("--verify-cpu-smoke", action="store_true"); parser.add_argument("--verify-contract-smoke", action="store_true"); parser.add_argument("--verify-pilot-results", action="store_true"); parser.add_argument("--json", action="store_true"); parser.add_argument("--output", type=Path); args = parser.parse_args(); report = build_report(args)
    if args.output: args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else f"validation_passed={report['validation_passed']}"); return 0 if report["validation_passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
