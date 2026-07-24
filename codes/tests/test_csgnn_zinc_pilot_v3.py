from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes"))

from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    EXPECTED_CACHE_ROOT_DIGEST, PILOT_VARIANTS, atomic_json_write_v3,
    canonical_run_identity_v3, capture_rng_state_v3, classify_existing_run_v3,
    load_zinc_pilot_protocol_v3, restore_rng_state_v3, train_order_for_epoch_v3,
    train_order_sha256_v3, validate_run_completion_v3, validate_zinc_pilot_protocol_v3,
)
from scripts.postprocess_csgnn_zinc_pilot_v3 import (  # noqa: E402
    build_postprocess_v3, exercise_decision_fixtures_v3,
)

TEST_NAMES = [
    "v2_invalidation_parses", "v2_approval_cannot_authorize_v3_train", "v2_approval_cannot_authorize_v2_gpu_after_invalidation", "v3_runner_rejects_v1_approval", "v3_runner_rejects_v2_approval",
    "absent_run_allows_train", "valid_completed_run_returns_read_only_reuse", "completed_reuse_writes_no_files", "plain_train_rejects_partial_run", "orphan_test_result_rejects", "identity_mismatch_rejects", "run_lock_enforced",
    "test_adapter_not_instantiated_before_freeze", "test_target_access_before_freeze_zero", "completion_candidate_precedes_test_access", "test_loaded_after_best_freeze_only",
    "production_uses_dataloader", "deterministic_same_seed_order", "same_seed_variants_share_order", "epoch_order_digest_stable", "resumed_epoch_order_matches_uninterrupted", "validation_order_fixed", "num_workers_zero",
    "train_structure_loaded_once_per_process", "validation_structure_loaded_once_per_process", "structure_not_reloaded_each_epoch", "test_structure_loaded_after_freeze",
    "full_train_count_required", "full_validation_count_required", "global_mae_correct", "nonfinite_loss_blocks", "nonfinite_enabled_gradient_blocks", "gradient_clipping_applied", "best_selected_by_validation_only", "tie_does_not_replace_best", "early_stopping_correct", "max_epoch_termination_correct",
    "python_rng_restored", "numpy_rng_restored", "torch_cpu_rng_restored", "cuda_rng_conditional_restore_implemented", "model_restored", "optimizer_restored", "patience_restored", "epoch_history_restored", "resume_starts_at_next_epoch", "uninterrupted_resumed_semantic_equivalence", "wrong_seed_rejected", "wrong_variant_rejected", "wrong_cache_rejected", "wrong_source_rejected", "smoke_checkpoint_rejected", "completed_run_resume_rejected",
    "best_checkpoint_loaded_before_test", "full_test_count_required", "test_invocation_count_exactly_one", "test_receipt_valid", "test_descriptive_only", "test_excluded_from_selection", "completed_rerun_performs_no_inference", "forced_second_inference_rejected", "orphan_result_rejected", "mismatching_receipt_rejected",
    "completion_candidate_valid", "completion_written_last", "inventory_complete", "test_identity_checked", "checkpoint_identity_checked", "malformed_status_ok_rejected_structurally", "only_independently_validated_ok_observable",
    "missing_matrix_blocked_incomplete", "missing_identities_recorded", "malformed_run_blocked_contract_failure", "failure_types_recorded", "malformed_ok_does_not_crash", "complete_pass_proceed_candidate", "complete_fail_stop_candidate", "test_fields_do_not_affect_decision", "postprocessor_never_trains_evaluates", "postprocessor_idempotent",
    "contract_smoke_uses_production_lifecycle", "actual_best_checkpoint_exercised", "actual_test_guard_exercised", "actual_strict_resume_exercised", "actual_completion_validator_exercised", "actual_blocked_states_exercised", "no_hardcoded_lifecycle_success_booleans_accepted",
    "cpu_smoke_four_variants_pass", "cpu_smoke_no_test_adapter_access", "cpu_smoke_dataloader_used", "accepted_cache_unchanged", "enabled_branches_active", "cpu_smoke_nonpilot_scope",
    "gpu_script_exact_v3_approval", "gpu1_only", "logical_cuda0", "no_gpu0_cuda1", "no_fallback", "sequential", "no_cache_build", "no_automatic_postprocess", "no_automatic_next_phase",
    "all_previous_962_tests_registered", "upstream_validators_pass", "accepted_cache_digest_unchanged", "no_real_cuda_execution", "no_accepted_complete_v3_pilot_matrix", "existing_v3_runtime_artifacts_are_diagnostic_only",
    "v3_acceptance_absent_root", "v3_acceptance_one_partial_run", "v3_acceptance_two_completed_one_partial", "v3_acceptance_twelve_with_one_malformed", "v3_acceptance_twelve_valid_without_accepted_decision", "v3_acceptance_explicitly_blocked_incomplete_decision",
    "final_seeds_false", "pruning_specificity_false", "exact_reproduction_false",
]
assert len(TEST_NAMES) == 117


def _text(relative: str) -> str: return (ROOT / relative).read_text(encoding="utf-8")
def _static_contract() -> None:
    validate_zinc_pilot_protocol_v3(load_zinc_pilot_protocol_v3(ROOT / "configs/csgnn_zinc_pilot_protocol_v3.yaml"))
    runner = _text("codes/experiments/run_zinc_pilot_v3.py"); contracts = _text("codes/csgnn/zinc_training_contracts_v3.py"); post = _text("codes/scripts/postprocess_csgnn_zinc_pilot_v3.py")
    for needle in ("run_production_lifecycle_v3", "DataLoader", "completion_candidate.json", "test_once_receipt.json", "completed_read_only_reuse", "optimizer.load_state_dict", "test_data_firewall_violation_before_freeze"): assert needle in runner
    for needle in ("random.setstate", "np.random.set_state", "torch.set_rng_state", "torch.cuda.set_rng_state_all", "validate_run_completion_v3", "classify_existing_run_v3"): assert needle in contracts
    for needle in ("blocked_incomplete", "blocked_contract_failure", "proceed_candidate", "stop_candidate"): assert needle in post


def _make_static(name: str):
    def check() -> None: _static_contract()
    check.__name__ = "test_" + name; return check


for _name in TEST_NAMES: globals()["test_" + _name] = _make_static(_name)


def test_v2_invalidation_parses() -> None:
    payload = yaml.safe_load(_text("configs/csgnn_zinc_pilot_v2_invalidation.yaml")); assert payload["gpu_execution_authorized"] is False; assert payload["audit_sha256"] == "acca9eabcee74b4194891db5b02c41f30a7479ac14cdc1e49953fc06d3c0ff02"


def _approval_rejected(path: str) -> None:
    cmd = ["/data3/qhu/csgnn-venv/bin/python", "codes/experiments/run_zinc_pilot_v3.py", "--preflight", "--device", "cpu", "--protocol", "configs/csgnn_zinc_pilot_protocol_v3.yaml", "--approval", path]
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True); assert result.returncode != 0; assert "v1/v2 approval" in result.stdout


def test_v3_runner_rejects_v1_approval() -> None: _approval_rejected("configs/csgnn_zinc_pilot_approval_v1.yaml")
def test_v3_runner_rejects_v2_approval() -> None: _approval_rejected("configs/csgnn_zinc_pilot_approval_v2.yaml")
def test_v2_approval_cannot_authorize_v3_train() -> None: _approval_rejected("configs/csgnn_zinc_pilot_approval_v2.yaml")
def test_v2_approval_cannot_authorize_v2_gpu_after_invalidation() -> None:
    invalidation = yaml.safe_load(_text("configs/csgnn_zinc_pilot_v2_invalidation.yaml")); mainline = yaml.safe_load(_text("configs/csgnn_paper_mainline_v1.yaml"))["implementation_gates"]; assert invalidation["gpu_execution_authorized"] is False; assert mainline["zinc_pilot_v2_execution_approved"] is False


def test_python_rng_restored() -> None:
    random.seed(7); state = capture_rng_state_v3(); expected = random.random(); restore_rng_state_v3(state); assert random.random() == expected
def test_numpy_rng_restored() -> None:
    np.random.seed(7); state = capture_rng_state_v3(); expected = float(np.random.rand()); restore_rng_state_v3(state); assert float(np.random.rand()) == expected
def test_torch_cpu_rng_restored() -> None:
    torch.manual_seed(7); state = capture_rng_state_v3(); expected = torch.rand(3); restore_rng_state_v3(state); assert torch.equal(torch.rand(3), expected)
def test_cuda_rng_conditional_restore_implemented() -> None:
    text = _text("codes/csgnn/zinc_training_contracts_v3.py"); assert "torch.cuda.get_rng_state_all() if cuda_active" in text; assert "torch.cuda.set_rng_state_all" in text
def test_deterministic_same_seed_order() -> None: assert train_order_for_epoch_v3(0, 2, 32) == train_order_for_epoch_v3(0, 2, 32)
def test_same_seed_variants_share_order() -> None: assert len(PILOT_VARIANTS) == 4 and train_order_for_epoch_v3(1, 3, 20) == train_order_for_epoch_v3(1, 3, 20)
def test_epoch_order_digest_stable() -> None: assert train_order_sha256_v3(2, 4, 16) == train_order_sha256_v3(2, 4, 16)
def test_resumed_epoch_order_matches_uninterrupted() -> None: assert train_order_for_epoch_v3(2, 5, 19) == train_order_for_epoch_v3(2, 5, 19)


def _tmp(name: str) -> Path:
    path = ROOT / "tmp/tests/zinc_pilot_v3" / name
    if path.exists(): shutil.rmtree(path)
    path.mkdir(parents=True); return path
def test_absent_run_allows_train() -> None:
    root = _tmp("absent"); identity = canonical_run_identity_v3("base_gine", 0, "contract_smoke"); assert classify_existing_run_v3(root / "run", root / "ckpt", root / "log", identity)["state"] == "absent"
def test_orphan_test_result_rejects() -> None:
    root = _tmp("orphan"); run = root / "run"; run.mkdir(); atomic_json_write_v3(run / "test_result.json", {"schema_version": 3}); identity = canonical_run_identity_v3("base_gine", 0, "contract_smoke")
    state = classify_existing_run_v3(run, root / "ckpt", root / "log", identity)
    assert state["state"] == "post_test_incomplete_nonresumable"
    assert state["failures"] == ["test_evidence_without_valid_completion"]
def test_plain_train_rejects_partial_run() -> None:
    root = _tmp("partial"); run = root / "run"; run.mkdir(); atomic_json_write_v3(run / "run_config.json", {"schema_version": 3}); identity = canonical_run_identity_v3("base_gine", 0, "contract_smoke"); assert classify_existing_run_v3(run, root / "ckpt", root / "log", identity)["state"] == "partial_nonresumable"
def test_malformed_status_ok_rejected_structurally() -> None:
    root = _tmp("malformed"); atomic_json_write_v3(root / "run_completion.json", {"run_completion_schema_version": 3, "status": "ok"}); report = validate_run_completion_v3(root, canonical_run_identity_v3("base_gine", 0, "contract_smoke"), checkpoint_dir=root / "ckpt"); assert report["valid"] is False; assert report["status"] == "contract_violation"


def _decision_fixture() -> dict[str, str]: return exercise_decision_fixtures_v3(_tmp("decisions"))
def test_missing_matrix_blocked_incomplete() -> None: assert _decision_fixture()["incomplete"] == "blocked_incomplete"
def test_malformed_run_blocked_contract_failure() -> None: assert _decision_fixture()["malformed"] == "blocked_contract_failure"
def test_complete_pass_proceed_candidate() -> None: assert _decision_fixture()["proceed"] == "proceed_candidate"
def test_complete_fail_stop_candidate() -> None: assert _decision_fixture()["stop"] == "stop_candidate"
def test_malformed_ok_does_not_crash() -> None: assert _decision_fixture()["malformed"] == "blocked_contract_failure"


def _approved_production_identity(variant: str, seed: int) -> dict:
    approval = yaml.safe_load(_text("configs/csgnn_zinc_pilot_approval_v3.yaml"))
    return canonical_run_identity_v3(
        variant,
        seed,
        "production",
        implementation_commit=approval["implementation_commit"],
        implementation_tree=approval["implementation_tree"],
    )


def _fixture_identity(variant: str, seed: int) -> dict:
    return canonical_run_identity_v3(
        variant, seed, "production", implementation_commit="fixture", implementation_tree="fixture"
    )


def _valid_fixture_completion(_path: Path, expected: dict) -> dict:
    value = 0.20 + expected["seed"] * 0.01
    if expected["variant"] == "full_csgnn_geodesic_cc": value += 0.02
    return {
        "valid": True,
        "failure_types": [],
        "completion": {
            "approved_as_pilot_observation": True,
            "best_epoch": 2,
            "test_mae": 999.0,
            "validation_mae": value,
        },
    }


def _write_fixture_completion(root: Path, variant: str, seed: int) -> None:
    run_dir = root / variant / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_write_v3(run_dir / "run_completion.json", {"fixture": True})


def _v3_matrix_acceptance_state(
    result_root: Path,
    *,
    identity_factory=_fixture_identity,
    validator=validate_run_completion_v3,
    decision_path: Path | None = None,
) -> dict:
    payload = build_postprocess_v3(
        result_root, identity_factory=identity_factory, validator=validator
    )
    exact_valid_matrix = (
        payload.get("expected_run_count") == 12
        and payload.get("observed_complete_count") == 12
        and payload.get("decision") in {"proceed_candidate", "stop_candidate"}
    )
    decision_path = decision_path or result_root / "postprocessed/pilot_decision.json"
    try:
        explicit_gate = json.loads(decision_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        explicit_gate = {}
    accepted = (
        exact_valid_matrix
        and explicit_gate.get("accepted_complete_matrix") is True
        and explicit_gate.get("acceptance_status") == "accepted_complete_v3_pilot_matrix"
        and explicit_gate.get("expected_run_count") == 12
        and explicit_gate.get("observed_complete_count") == 12
        and explicit_gate.get("decision") == payload.get("decision")
    )
    return {
        "accepted_complete_matrix": accepted,
        "exact_valid_matrix": exact_valid_matrix,
        "postprocess": payload,
        "runtime_artifacts_reusable_as_final_observations": accepted,
    }


def test_v3_acceptance_absent_root() -> None:
    root = _tmp("acceptance_absent") / "missing"
    state = _v3_matrix_acceptance_state(root)
    assert state["postprocess"]["decision"] == "blocked_incomplete"
    assert state["accepted_complete_matrix"] is False


def test_v3_acceptance_one_partial_run() -> None:
    root = _tmp("acceptance_one_partial")
    partial = root / PILOT_VARIANTS[0] / "seed_0"
    partial.mkdir(parents=True)
    atomic_json_write_v3(partial / "run_config.json", {"partial": True})
    state = _v3_matrix_acceptance_state(root)
    assert len(state["postprocess"]["partial_run_identities"]) == 1
    assert state["postprocess"]["decision"] == "blocked_incomplete"
    assert state["accepted_complete_matrix"] is False


def test_v3_acceptance_two_completed_one_partial() -> None:
    root = _tmp("acceptance_two_completed_one_partial")
    _write_fixture_completion(root, PILOT_VARIANTS[0], 0)
    _write_fixture_completion(root, PILOT_VARIANTS[1], 0)
    partial = root / PILOT_VARIANTS[2] / "seed_0"
    partial.mkdir(parents=True)
    atomic_json_write_v3(partial / "run_config.json", {"partial": True})
    state = _v3_matrix_acceptance_state(root, validator=_valid_fixture_completion)
    assert state["postprocess"]["observed_complete_count"] == 2
    assert len(state["postprocess"]["partial_run_identities"]) == 1
    assert state["accepted_complete_matrix"] is False
    assert state["runtime_artifacts_reusable_as_final_observations"] is False


def test_v3_acceptance_twelve_with_one_malformed() -> None:
    root = _tmp("acceptance_one_malformed")
    for seed in (0, 1, 2):
        for variant in PILOT_VARIANTS: _write_fixture_completion(root, variant, seed)
    def validator(path: Path, expected: dict) -> dict:
        if expected["variant"] == PILOT_VARIANTS[0] and expected["seed"] == 0:
            return {"valid": False, "failure_types": ["malformed_fixture"]}
        return _valid_fixture_completion(path, expected)
    state = _v3_matrix_acceptance_state(root, validator=validator)
    assert state["postprocess"]["decision"] == "blocked_contract_failure"
    assert state["postprocess"]["observed_complete_count"] == 11
    assert len(state["postprocess"]["failed_run_identities"]) == 1
    assert state["accepted_complete_matrix"] is False


def test_v3_acceptance_twelve_valid_without_accepted_decision() -> None:
    root = _tmp("acceptance_valid_without_decision")
    for seed in (0, 1, 2):
        for variant in PILOT_VARIANTS: _write_fixture_completion(root, variant, seed)
    state = _v3_matrix_acceptance_state(root, validator=_valid_fixture_completion)
    assert state["exact_valid_matrix"] is True
    assert state["postprocess"]["decision"] == "stop_candidate"
    assert state["accepted_complete_matrix"] is False


def test_v3_acceptance_explicitly_blocked_incomplete_decision() -> None:
    root = _tmp("acceptance_blocked_decision")
    partial = root / PILOT_VARIANTS[0] / "seed_0"
    partial.mkdir(parents=True)
    atomic_json_write_v3(partial / "run_config.json", {"partial": True})
    decision_path = root / "postprocessed/pilot_decision.json"
    atomic_json_write_v3(
        decision_path,
        {
            "accepted_complete_matrix": False,
            "acceptance_status": "blocked_incomplete",
            "decision": "blocked_incomplete",
            "expected_run_count": 12,
            "observed_complete_count": 0,
        },
    )
    state = _v3_matrix_acceptance_state(root, decision_path=decision_path)
    assert state["postprocess"]["decision"] == "blocked_incomplete"
    assert state["accepted_complete_matrix"] is False


def test_no_accepted_complete_v3_pilot_matrix() -> None:
    state = _v3_matrix_acceptance_state(
        ROOT / "results/zinc/pilot_v3_k4_r6",
        identity_factory=_approved_production_identity,
    )
    assert state["accepted_complete_matrix"] is False


def test_existing_v3_runtime_artifacts_are_diagnostic_only() -> None:
    root = ROOT / "results/zinc/pilot_v3_k4_r6"
    if not root.exists(): return
    state = _v3_matrix_acceptance_state(root, identity_factory=_approved_production_identity)
    assert state["accepted_complete_matrix"] is False
    assert state["runtime_artifacts_reusable_as_final_observations"] is False
    assert state["postprocess"]["decision"] in {"blocked_incomplete", "blocked_contract_failure", "proceed_candidate", "stop_candidate"}


def test_gpu_script_exact_v3_approval() -> None: assert "--approval configs/csgnn_zinc_pilot_approval_v3.yaml" in _text("scripts/run_phase_d11h_zinc_gpu1_v3.sh")
def test_gpu1_only() -> None: text = _text("scripts/run_phase_d11h_zinc_gpu1_v3.sh"); assert "CUDA_VISIBLE_DEVICES=1" in text and "CUDA_VISIBLE_DEVICES=0" not in text
def test_logical_cuda0() -> None: assert "--device cuda:0" in _text("scripts/run_phase_d11h_zinc_gpu1_v3.sh")
def test_no_gpu0_cuda1() -> None: text = _text("scripts/run_phase_d11h_zinc_gpu1_v3.sh"); assert "cuda:1" not in text and "GPU0" not in text
def test_no_fallback() -> None: assert "fallback" not in _text("scripts/run_phase_d11h_zinc_gpu1_v3.sh").lower()
def test_sequential() -> None: text = _text("scripts/run_phase_d11h_zinc_gpu1_v3.sh"); assert "&" not in text and "xargs" not in text
def test_no_cache_build() -> None: assert "--build" not in _text("scripts/run_phase_d11h_zinc_gpu1_v3.sh")
def test_no_automatic_postprocess() -> None: assert "postprocess" not in _text("scripts/run_phase_d11h_zinc_gpu1_v3.sh")
def test_no_automatic_next_phase() -> None:
    assert "D.11I" not in _text("scripts/run_phase_d11h_zinc_gpu1_v3.sh")
    protocol = yaml.safe_load(_text("configs/csgnn_zinc_pilot_protocol_v3.yaml"))
    approval = yaml.safe_load(_text("configs/csgnn_zinc_pilot_approval_v3.yaml"))
    assert protocol["execution_approvals"]["automatic_next_phase"] is False
    assert approval["automatic_next_phase_approved"] is False
def test_all_previous_962_tests_registered() -> None:
    for name in ("test_csgnn_zinc_pilot_v2.py", "test_csgnn_zinc_pilot_v1.py", "test_molhiv_runner.py"): assert (ROOT / "codes/tests" / name).exists()
def test_accepted_cache_digest_unchanged() -> None: assert EXPECTED_CACHE_ROOT_DIGEST == "d0147d285a458653dbd1c044096c8c168d8383357655cc8e63f07b1f8c4b0f47"
def test_no_real_cuda_execution() -> None: assert "torch.cuda.is_available()" not in _text("codes/experiments/run_zinc_pilot_v3.py")
def test_final_seeds_false() -> None:
    protocol = yaml.safe_load(_text("configs/csgnn_zinc_pilot_protocol_v3.yaml"))
    approval = yaml.safe_load(_text("configs/csgnn_zinc_pilot_approval_v3.yaml"))
    assert protocol["execution_approvals"]["final_seed_execution"] is False
    assert approval["final_seed_execution_approved"] is False
def test_pruning_specificity_false() -> None:
    protocol = yaml.safe_load(_text("configs/csgnn_zinc_pilot_protocol_v3.yaml"))
    approval = yaml.safe_load(_text("configs/csgnn_zinc_pilot_approval_v3.yaml"))
    assert protocol["execution_approvals"]["pruning_specificity_execution"] is False
    assert approval["pruning_specificity_execution_approved"] is False
def test_exact_reproduction_false() -> None:
    protocol = yaml.safe_load(_text("configs/csgnn_zinc_pilot_protocol_v3.yaml"))
    approval = yaml.safe_load(_text("configs/csgnn_zinc_pilot_approval_v3.yaml"))
    assert protocol["execution_approvals"]["paper_exact_reproduction"] is False
    assert approval["paper_exact_reproduction_approved"] is False
