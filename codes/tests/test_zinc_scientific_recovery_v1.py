from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml

from csgnn.neural_csgnn_v1 import VECTORIZED_CYCLE_RUNTIME_BACKEND
from csgnn.structural_compiler_v4 import sha256_payload
from csgnn.zinc_training_contracts_v3 import (
    MODEL_PROFILE,
    RECOVERY_CHECKPOINT_ROOT,
    RECOVERY_LOG_ROOT,
    RECOVERY_MODE_SCOPE,
    RECOVERY_PROTOCOL_RELATIVE_PATH,
    RECOVERY_RESULT_ROOT,
    RECOVERY_RUNTIME_BACKEND,
    RECOVERY_SEEDS,
    RECOVERY_VARIANTS,
    TRAINING_PROFILE,
    atomic_json_write_v3,
    atomic_torch_save_v3,
    canonical_run_identity_v3,
    canonical_zinc_scientific_recovery_identity_v1,
    checkpoint_identity_sha256_v3,
    checkpoint_payload_v3,
    classify_existing_run_v3,
    completion_identity_sha256_v3,
    file_sha256_v3,
    load_zinc_pilot_protocol_v3,
    validate_checkpoint_v3,
    validate_zinc_scientific_recovery_protocol_v1,
)
from experiments import run_zinc_pilot_v3 as runner
from scripts.aggregate_zinc_scientific_recovery_v1 import (
    FULL_VARIANT,
    P_VARIANT,
    aggregate_zinc_scientific_recovery_v1,
    directional_decision,
    required_completion_paths,
)

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / RECOVERY_PROTOCOL_RELATIVE_PATH
PILOT_PROTOCOL = ROOT / "configs/csgnn_zinc_pilot_protocol_v3.yaml"
TMP_ROOT = ROOT / "tmp/tests/zinc_scientific_recovery_v1"


def _raises(fn, text: str = "") -> Exception:
    try:
        fn()
    except Exception as exc:
        assert not text or text in str(exc)
        return exc
    raise AssertionError("expected failure")


def _tmp(name: str) -> Path:
    path = TMP_ROOT / name
    if path.exists(): shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def _args(**overrides: Any) -> argparse.Namespace:
    values = {
        "protocol": PROTOCOL,
        "approval": None,
        "variant": P_VARIANT,
        "seed": 0,
        "device": "cuda:0",
        "result_root": ROOT / RECOVERY_RESULT_ROOT,
        "checkpoint_root": ROOT / RECOVERY_CHECKPOINT_ROOT,
        "log_root": ROOT / RECOVERY_LOG_ROOT,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _checkpoint_fixture(root: Path, identity: dict[str, Any]) -> tuple[Path, Path, Path]:
    run_dir, checkpoint_dir, log_dir = root / "run", root / "checkpoint", root / "log"
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    payload = checkpoint_payload_v3(
        run_identity=identity,
        model=model,
        optimizer=optimizer,
        epoch=1,
        next_epoch=2,
        best_validation_mae=1.0,
        best_epoch=1,
        epochs_without_improvement=0,
        epoch_history=[],
        train_order_sha256_by_epoch={},
        mode_scope=identity["mode_scope"],
    )
    atomic_torch_save_v3(checkpoint_dir / "last.pt", payload)
    return run_dir, checkpoint_dir, log_dir


_COMPLETED_FIXTURE: tuple[Path, Path, Path, dict[str, Any]] | None = None


def _completed_fixture() -> tuple[Path, Path, Path, dict[str, Any]]:
    global _COMPLETED_FIXTURE
    if _COMPLETED_FIXTURE is not None: return _COMPLETED_FIXTURE
    root = _tmp("completed")
    run_dir, checkpoint_dir, log_dir = root / "run", root / "checkpoint", root / "log"
    identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0)
    model = runner.FixtureRegressorV3()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    runner.run_production_lifecycle_v3(
        identity=identity,
        model=model,
        optimizer=optimizer,
        initialization_manifest={"initialization_schema_version": 3, "scope": "focused_test"},
        data=runner.prepare_fixture_data_v3(),
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        device=torch.device("cpu"),
        max_epochs=1,
        patience=50,
        batch_size=2,
    )
    _COMPLETED_FIXTURE = run_dir, checkpoint_dir, log_dir, identity
    return _COMPLETED_FIXTURE


def _write_aggregation_fixture(root: Path, p_values=(0.30, 0.31, 0.32), full_values=(0.28, 0.30, 0.31)) -> None:
    for seed in RECOVERY_SEEDS:
        for variant, value in ((P_VARIANT, p_values[seed]), (FULL_VARIANT, full_values[seed])):
            run_dir = root / variant / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            identity = canonical_zinc_scientific_recovery_identity_v1(
                PROTOCOL,
                variant,
                seed,
                implementation_commit="fixture-source-commit",
                implementation_tree="fixture-source-tree",
            )
            checkpoint_identity = checkpoint_identity_sha256_v3(identity, 2, 3)
            atomic_json_write_v3(run_dir / "identity_manifest.json", {"identity_schema_version": 3, "run_identity_sha256": identity["run_identity_sha256"], "run_identity": identity})
            with (run_dir / "epoch_history.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["epoch", "validation_mae"])
                writer.writeheader(); writer.writerow({"epoch": 1, "validation_mae": value + 0.1}); writer.writerow({"epoch": 2, "validation_mae": value})
            atomic_json_write_v3(run_dir / "best_checkpoint_manifest.json", {"schema_version": 3, "run_identity_sha256": identity["run_identity_sha256"], "protocol_sha256": identity["protocol_sha256"], "checkpoint_identity_sha256": checkpoint_identity, "best_epoch": 2, "best_validation_mae": value})
            completion = {"run_completion_schema_version": 3, "status": "ok", "scope": RECOVERY_MODE_SCOPE, "run_identity_sha256": identity["run_identity_sha256"], "protocol_path": RECOVERY_PROTOCOL_RELATIVE_PATH, "protocol_sha256": identity["protocol_sha256"], "runtime_backend": RECOVERY_RUNTIME_BACKEND, "implementation_commit": identity["implementation_commit"], "implementation_tree": identity["implementation_tree"], "checkpoint_identity_sha256": checkpoint_identity, "variant": variant, "seed": seed, "best_epoch": 2, "best_validation_mae": value, "validation_mae": value, "epoch_history_row_count": 2, "cache_digest_unchanged": True, "activity_evidence_valid": True, "no_nonfinite_events": True}
            completion["completion_identity_sha256"] = completion_identity_sha256_v3(completion)
            atomic_json_write_v3(run_dir / "run_completion.json", completion)


def _active_launcher_text() -> str:
    source = (ROOT / "scripts/run_zinc_scientific_recovery_v1.sh").read_text(encoding="utf-8")
    return "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))


def test_01_recovery_protocol_parses() -> None:
    parsed = validate_zinc_scientific_recovery_protocol_v1(load_zinc_pilot_protocol_v3(PROTOCOL))
    assert parsed.run_count == 6


def test_02_scientific_hyperparameters_equal_pilot_v3() -> None:
    recovery = yaml.safe_load(PROTOCOL.read_text()); pilot = yaml.safe_load(PILOT_PROTOCOL.read_text())
    for key in ("accepted_dataset", "accepted_structure_cache", "model_contract", "training_contract"):
        assert recovery[key] == pilot[key]
    assert recovery["model_contract"] == MODEL_PROFILE and recovery["training_contract"] == TRAINING_PROFILE


def test_03_k_is_four() -> None: assert yaml.safe_load(PROTOCOL.read_text())["model_contract"]["K"] == 4
def test_04_r_is_six() -> None: assert yaml.safe_load(PROTOCOL.read_text())["model_contract"]["R"] == 6
def test_05_only_p_and_full_allowed() -> None: assert RECOVERY_VARIANTS == (P_VARIANT, FULL_VARIANT)
def test_06_only_seeds_zero_one_two_allowed() -> None: assert RECOVERY_SEEDS == (0, 1, 2)


def test_07_protocol_sha_enters_run_identity() -> None:
    identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0)
    assert identity["protocol_sha256"] == hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    changed = dict(identity); changed["protocol_sha256"] = "0" * 64; changed.pop("run_identity_sha256")
    assert sha256_payload(changed) != identity["run_identity_sha256"]


def test_08_protocol_sha_enters_checkpoint_identity() -> None:
    identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0)
    _, checkpoint_dir, _ = _checkpoint_fixture(_tmp("checkpoint_identity"), identity)
    payload = torch.load(checkpoint_dir / "last.pt", map_location="cpu", weights_only=False)
    assert payload["protocol_sha256"] == identity["protocol_sha256"]
    assert payload["checkpoint_identity_sha256"] == checkpoint_identity_sha256_v3(identity, 1, 2)


def test_09_protocol_sha_mismatch_rejects_resume() -> None:
    identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0)
    _, checkpoint_dir, _ = _checkpoint_fixture(_tmp("protocol_mismatch"), identity)
    wrong = dict(identity); wrong["protocol_sha256"] = "0" * 64; wrong.pop("run_identity_sha256"); wrong["run_identity_sha256"] = sha256_payload(wrong)
    _raises(lambda: validate_checkpoint_v3(checkpoint_dir / "last.pt", wrong, required_scope=RECOVERY_MODE_SCOPE), "protocol")


def test_10_old_pilot_checkpoint_rejects_recovery_resume() -> None:
    old_identity = canonical_run_identity_v3(P_VARIANT, 0, "production", implementation_commit="old", implementation_tree="old")
    _, checkpoint_dir, _ = _checkpoint_fixture(_tmp("old_checkpoint"), old_identity)
    recovery_identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0, implementation_commit="old", implementation_tree="old")
    _raises(lambda: validate_checkpoint_v3(checkpoint_dir / "last.pt", recovery_identity, required_scope=RECOVERY_MODE_SCOPE), "identity")


def test_11_approval_not_required_in_recovery_mode() -> None:
    old = os.environ.get("CUDA_VISIBLE_DEVICES"); os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    try: runner._validate_recovery_args(_args(), require_gpu_mapping=True)
    finally:
        if old is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else: os.environ["CUDA_VISIBLE_DEVICES"] = old


def test_12_gpu0_logical_cuda0_accepted() -> None:
    old = os.environ.get("CUDA_VISIBLE_DEVICES"); os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    try: runner._validate_recovery_args(_args(device="cuda:0"), require_gpu_mapping=True)
    finally:
        if old is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else: os.environ["CUDA_VISIBLE_DEVICES"] = old


def test_13_base_rejected() -> None: _raises(lambda: runner._validate_recovery_args(_args(variant="base_gine"), require_gpu_mapping=False), "variant")
def test_14_c_rejected() -> None: _raises(lambda: runner._validate_recovery_args(_args(variant="cc_witness_gine"), require_gpu_mapping=False), "variant")
def test_15_seed_three_rejected() -> None: _raises(lambda: runner._validate_recovery_args(_args(seed=3), require_gpu_mapping=False), "seed")


def test_16_fresh_roots_required() -> None:
    _raises(lambda: runner._validate_recovery_args(_args(result_root=_tmp("wrong_root")), require_gpu_mapping=False), "roots")
    launcher = (ROOT / "scripts/run_zinc_scientific_recovery_v1.sh").read_text()
    assert 'if test -e "$root"' in launcher and "recovery root must be absent" in launcher


def test_17_train_mode_reaches_actual_lifecycle() -> None:
    names = (
        "SCIENTIFIC_RECOVERY_RESULT_ROOT",
        "SCIENTIFIC_RECOVERY_CHECKPOINT_ROOT",
        "SCIENTIFIC_RECOVERY_LOG_ROOT",
        "tracked_worktree_clean_v3",
        "verify_cache_digest_unchanged_v3",
        "prepare_real_data_v3",
        "_schema",
        "build_paired_models_v3",
        "run_production_lifecycle_v3",
    )
    saved = {name: getattr(runner, name) for name in names}; called: dict[str, Any] = {}
    old_env = os.environ.get("CUDA_VISIBLE_DEVICES"); os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    model = torch.nn.Linear(1, 1)
    root = _tmp("train_lifecycle")
    result_root, checkpoint_root, log_root = root / "results", root / "checkpoints", root / "logs"
    try:
        runner.SCIENTIFIC_RECOVERY_RESULT_ROOT = result_root
        runner.SCIENTIFIC_RECOVERY_CHECKPOINT_ROOT = checkpoint_root
        runner.SCIENTIFIC_RECOVERY_LOG_ROOT = log_root
        runner.tracked_worktree_clean_v3 = lambda: True
        runner.verify_cache_digest_unchanged_v3 = lambda: "digest"
        runner.prepare_real_data_v3 = lambda **kwargs: object()
        runner._schema = lambda: {}
        runner.build_paired_models_v3 = lambda schema, seed, variants: ({P_VARIANT: model, FULL_VARIANT: torch.nn.Linear(1, 1)}, {"seed": seed})
        def lifecycle(**kwargs): called.update(kwargs); return {"status": "reached"}
        runner.run_production_lifecycle_v3 = lifecycle
        report = runner.train(
            _args(result_root=result_root, checkpoint_root=checkpoint_root, log_root=log_root),
            resume=False,
        )
        assert report["status"] == "reached" and called["identity"]["protocol_sha256"] == file_sha256_v3(PROTOCOL)
    finally:
        for name, value in saved.items(): setattr(runner, name, value)
        if old_env is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else: os.environ["CUDA_VISIBLE_DEVICES"] = old_env


def test_18_valid_incomplete_run_resumable() -> None:
    identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0)
    paths = _checkpoint_fixture(_tmp("resumable"), identity)
    assert classify_existing_run_v3(*paths, identity)["state"] == "resumable_incomplete"


def test_19_test_result_without_completion_nonresumable() -> None:
    identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0); paths = _checkpoint_fixture(_tmp("result_only"), identity)
    paths[0].mkdir(); atomic_json_write_v3(paths[0] / "test_result.json", {"schema_version": 3})
    assert classify_existing_run_v3(*paths, identity)["state"] == "post_test_incomplete_nonresumable"


def test_20_receipt_without_completion_nonresumable() -> None:
    identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0); paths = _checkpoint_fixture(_tmp("receipt_only"), identity)
    paths[0].mkdir(); atomic_json_write_v3(paths[0] / "test_once_receipt.json", {"receipt_schema_version": 3})
    assert classify_existing_run_v3(*paths, identity)["state"] == "post_test_incomplete_nonresumable"


def test_21_both_test_artifacts_without_completion_nonresumable() -> None:
    identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0); paths = _checkpoint_fixture(_tmp("both_test"), identity)
    paths[0].mkdir(); atomic_json_write_v3(paths[0] / "test_result.json", {}); atomic_json_write_v3(paths[0] / "test_once_receipt.json", {})
    assert classify_existing_run_v3(*paths, identity)["state"] == "post_test_incomplete_nonresumable"


def test_22_malformed_or_mismatched_completion_nonresumable() -> None:
    identity = canonical_zinc_scientific_recovery_identity_v1(PROTOCOL, P_VARIANT, 0); paths = _checkpoint_fixture(_tmp("bad_completion"), identity)
    paths[0].mkdir(); atomic_json_write_v3(paths[0] / "test_result.json", {}); atomic_json_write_v3(paths[0] / "run_completion.json", {"status": "ok", "run_identity_sha256": "wrong"})
    state = classify_existing_run_v3(*paths, identity)
    assert state["state"] == "post_test_incomplete_nonresumable" and "completion_identity" in state["failures"]


def test_23_second_test_inference_prohibited() -> None:
    run_dir, checkpoint_dir, log_dir, identity = _completed_fixture(); before = file_sha256_v3(run_dir / "test_result.json")
    data = runner.prepare_fixture_data_v3(); model = runner.FixtureRegressorV3(); optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    report = runner.run_production_lifecycle_v3(identity=identity, model=model, optimizer=optimizer, initialization_manifest={}, data=data, run_dir=run_dir, checkpoint_dir=checkpoint_dir, log_dir=log_dir, device=torch.device("cpu"), max_epochs=1, patience=50, batch_size=2)
    assert report["status"] == "completed_read_only_reuse" and data.test_access_probe["test_inference_invocation_count"] == 0
    assert file_sha256_v3(run_dir / "test_result.json") == before


def test_24_valid_completion_not_resumable() -> None:
    run_dir, checkpoint_dir, log_dir, identity = _completed_fixture()
    assert classify_existing_run_v3(run_dir, checkpoint_dir, log_dir, identity)["state"] == "valid_completed"


def test_25_aggregator_requires_six_completions() -> None:
    root = _tmp("aggregate_missing")
    _raises(lambda: aggregate_zinc_scientific_recovery_v1(PROTOCOL, root, output_path=root / "decision.json"))


def test_26_aggregator_reads_validation_only() -> None:
    root = _tmp("aggregate_validation_only"); _write_aggregation_fixture(root)
    for variant in RECOVERY_VARIANTS:
        for seed in RECOVERY_SEEDS:
            run = root / variant / f"seed_{seed}"; (run / "test_result.json").write_text("not-json"); (run / "test_once_receipt.json").write_text("not-json")
    report = aggregate_zinc_scientific_recovery_v1(PROTOCOL, root, output_path=root / "decision.json")
    assert report["test_files_read"] is False and report["test_metrics_used"] is False


def test_27_aggregator_ignores_test_values() -> None:
    root = _tmp("aggregate_ignores_test"); _write_aggregation_fixture(root)
    for variant in RECOVERY_VARIANTS:
        for seed in RECOVERY_SEEDS: atomic_json_write_v3(root / variant / f"seed_{seed}" / "test_result.json", {"value": -999999.0})
    first = aggregate_zinc_scientific_recovery_v1(PROTOCOL, root, output_path=root / "first.json")
    for variant in RECOVERY_VARIANTS:
        for seed in RECOVERY_SEEDS: atomic_json_write_v3(root / variant / f"seed_{seed}" / "test_result.json", {"value": 999999.0})
    second = aggregate_zinc_scientific_recovery_v1(PROTOCOL, root, output_path=root / "second.json")
    assert first == second


def test_28_aggregator_rejects_explicit_test_input() -> None:
    root = _tmp("aggregate_test_input"); _write_aggregation_fixture(root)
    bad = root / P_VARIANT / "seed_0/test_result.json"
    _raises(lambda: aggregate_zinc_scientific_recovery_v1(PROTOCOL, root, output_path=root / "decision.json", completion_paths=[bad]), "test artifact")


def test_29_delta_is_full_minus_p() -> None:
    root = _tmp("aggregate_delta"); _write_aggregation_fixture(root, p_values=(0.4, 0.5, 0.6), full_values=(0.3, 0.7, 0.55))
    report = aggregate_zinc_scientific_recovery_v1(PROTOCOL, root, output_path=root / "decision.json")
    assert [round(row["delta_full_minus_p"], 12) for row in report["per_seed"]] == [-0.1, 0.2, -0.05]


def test_30_mean_negative_and_two_of_three_negative_passes() -> None: assert directional_decision((-0.2, -0.1, 0.05))["directional_pass"] is True
def test_31_mean_positive_fails() -> None: assert directional_decision((-0.1, -0.1, 0.3))["directional_pass"] is False
def test_32_only_one_of_three_negative_fails() -> None: assert directional_decision((-0.3, 0.1, 0.1))["directional_pass"] is False


def test_33_no_significance_test() -> None:
    source = (ROOT / "codes/scripts/aggregate_zinc_scientific_recovery_v1.py").read_text().lower()
    assert all(token not in source for token in ("scipy", "ttest", "wilcoxon", "p_value", "p-value"))


def test_34_launcher_order_exact() -> None:
    active = _active_launcher_text(); calls = re.findall(r"^run_one (\S+) (\d+)$", active, flags=re.MULTILINE)
    assert calls == [(P_VARIANT, "0"), (FULL_VARIANT, "0"), (P_VARIANT, "1"), (FULL_VARIANT, "1"), (P_VARIANT, "2"), (FULL_VARIANT, "2")]


def test_35_launcher_has_no_tmux_background_or_nohup() -> None:
    active = _active_launcher_text().lower(); assert "tmux" not in active and "nohup" not in active
    assert re.search(r"(^|[;\s])&([;\s]|$)", active) is None


def test_36_launcher_has_no_automatic_resume() -> None: assert "--resume" not in _active_launcher_text()
def test_37_launcher_has_no_expansion() -> None: assert "for seed" not in _active_launcher_text() and "xargs" not in _active_launcher_text()
def test_38_launcher_executes_no_base_or_c() -> None: assert "base_gine" not in _active_launcher_text() and "cc_witness_gine" not in _active_launcher_text()
def test_39_launcher_executes_no_seeds_three_through_nine() -> None: assert re.search(r"^run_one \S+ [3-9]$", _active_launcher_text(), flags=re.MULTILINE) is None


def test_40_vectorized_backend_preserved() -> None:
    protocol = yaml.safe_load(PROTOCOL.read_text())
    assert protocol["runtime_backend"] == RECOVERY_RUNTIME_BACKEND == VECTORIZED_CYCLE_RUNTIME_BACKEND


assert len([name for name, value in globals().items() if name.startswith("test_") and callable(value)]) == 40
