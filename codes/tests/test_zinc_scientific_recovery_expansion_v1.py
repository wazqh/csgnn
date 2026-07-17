from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import yaml

from csgnn.neural_csgnn_v1 import VECTORIZED_CYCLE_RUNTIME_BACKEND
from csgnn.zinc_training_contracts_v3 import (
    EXPANSION_ABLATION_SEEDS,
    EXPANSION_ABLATION_VARIANTS,
    EXPANSION_BOOTSTRAP_RESAMPLES,
    EXPANSION_BOOTSTRAP_SEED,
    EXPANSION_CHECKPOINT_ROOT,
    EXPANSION_LOG_ROOT,
    EXPANSION_MODE_SCOPE,
    EXPANSION_PRIMARY_SEEDS,
    EXPANSION_PROTOCOL_RELATIVE_PATH,
    EXPANSION_RESULT_ROOT,
    EXPANSION_RUN_MATRIX,
    EXPANSION_RUNTIME_BACKEND,
    MODEL_PROFILE,
    RECOVERY_MODE_SCOPE,
    RECOVERY_PROTOCOL_RELATIVE_PATH,
    RECOVERY_SEEDS,
    RECOVERY_VARIANTS,
    TRAINING_PROFILE,
    atomic_json_write_v3,
    canonical_run_identity_v3,
    canonical_zinc_scientific_recovery_expansion_identity_v1,
    canonical_zinc_scientific_recovery_identity_v1,
    checkpoint_identity_sha256_v3,
    classify_existing_run_v3,
    completion_identity_sha256_v3,
    file_sha256_v3,
    load_zinc_pilot_protocol_v3,
    validate_validation_completion_v1,
    validate_zinc_scientific_recovery_expansion_protocol_v1,
    validation_completion_identity_sha256_v1,
)
from experiments import run_zinc_pilot_v3 as runner
from scripts.aggregate_zinc_scientific_recovery_expansion_v1 import (
    BASE_VARIANT,
    C_VARIANT,
    FULL_VARIANT,
    P_VARIANT,
    aggregate_zinc_scientific_recovery_expansion_v1,
    paired_statistics,
    required_completion_paths,
)

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / EXPANSION_PROTOCOL_RELATIVE_PATH
RECOVERY_PROTOCOL = ROOT / RECOVERY_PROTOCOL_RELATIVE_PATH
PILOT_PROTOCOL = ROOT / "configs/csgnn_zinc_pilot_protocol_v3.yaml"
TMP_ROOT = ROOT / "tmp/tests/zinc_scientific_recovery_expansion_v1"


def _raises(fn, text: str = "") -> Exception:
    try:
        fn()
    except Exception as exc:
        assert not text or text in str(exc)
        return exc
    raise AssertionError("expected failure")


def _tmp(name: str) -> Path:
    path = TMP_ROOT / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def _args(**overrides: Any) -> argparse.Namespace:
    values = {
        "protocol": PROTOCOL,
        "approval": None,
        "variant": P_VARIANT,
        "seed": 3,
        "device": "cuda:0",
        "result_root": ROOT / EXPANSION_RESULT_ROOT,
        "checkpoint_root": ROOT / EXPANSION_CHECKPOINT_ROOT,
        "log_root": ROOT / EXPANSION_LOG_ROOT,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _write_history(path: Path, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "validation_mae"])
        writer.writeheader()
        writer.writerow({"epoch": 1, "validation_mae": value + 0.05})
        writer.writerow({"epoch": 2, "validation_mae": value})


def _write_original_fixture(result_root: Path, variant: str, seed: int, value: float) -> None:
    run_dir = result_root / variant / f"seed_{seed}"
    identity = canonical_zinc_scientific_recovery_identity_v1(
        RECOVERY_PROTOCOL,
        variant,
        seed,
        implementation_commit="original-fixture-commit",
        implementation_tree="original-fixture-tree",
    )
    checkpoint_identity = checkpoint_identity_sha256_v3(identity, 2, 3)
    atomic_json_write_v3(run_dir / "identity_manifest.json", {
        "identity_schema_version": 3,
        "run_identity_sha256": identity["run_identity_sha256"],
        "run_identity": identity,
    })
    _write_history(run_dir / "epoch_history.csv", value)
    atomic_json_write_v3(run_dir / "best_checkpoint_manifest.json", {
        "schema_version": 3,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_sha256": identity["protocol_sha256"],
        "checkpoint_identity_sha256": checkpoint_identity,
        "best_epoch": 2,
        "best_validation_mae": value,
    })
    completion = {
        "run_completion_schema_version": 3,
        "status": "ok",
        "scope": RECOVERY_MODE_SCOPE,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_path": RECOVERY_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": identity["protocol_sha256"],
        "runtime_backend": EXPANSION_RUNTIME_BACKEND,
        "implementation_commit": identity["implementation_commit"],
        "implementation_tree": identity["implementation_tree"],
        "checkpoint_identity_sha256": checkpoint_identity,
        "variant": variant,
        "seed": seed,
        "best_epoch": 2,
        "best_validation_mae": value,
        "validation_mae": value,
        "epoch_history_row_count": 2,
        "cache_digest_unchanged": True,
        "activity_evidence_valid": True,
        "no_nonfinite_events": True,
    }
    completion["completion_identity_sha256"] = completion_identity_sha256_v3(completion)
    atomic_json_write_v3(run_dir / "run_completion.json", completion)


def _write_expansion_fixture(result_root: Path, variant: str, seed: int, value: float) -> None:
    run_dir = result_root / variant / f"seed_{seed}"
    identity = canonical_zinc_scientific_recovery_expansion_identity_v1(
        PROTOCOL,
        variant,
        seed,
        implementation_commit="expansion-fixture-commit",
        implementation_tree="expansion-fixture-tree",
    )
    checkpoint_identity = checkpoint_identity_sha256_v3(identity, 2, 3)
    atomic_json_write_v3(run_dir / "identity_manifest.json", {
        "identity_schema_version": 3,
        "run_identity_sha256": identity["run_identity_sha256"],
        "run_identity": identity,
    })
    _write_history(run_dir / "epoch_history.csv", value)
    atomic_json_write_v3(run_dir / "best_checkpoint_manifest.json", {
        "schema_version": 3,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_sha256": identity["protocol_sha256"],
        "checkpoint_identity_sha256": checkpoint_identity,
        "best_epoch": 2,
        "best_validation_mae": value,
    })
    completion = {
        "validation_completion_schema_version": 1,
        "status": "ok",
        "scope": EXPANSION_MODE_SCOPE,
        "validation_only": True,
        "test_data_accessed": False,
        "test_evaluation_count": 0,
        "test_once_deferred_until_manual_confirmation": True,
        "run_identity_sha256": identity["run_identity_sha256"],
        "protocol_path": EXPANSION_PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": identity["protocol_sha256"],
        "runtime_backend": EXPANSION_RUNTIME_BACKEND,
        "implementation_commit": identity["implementation_commit"],
        "implementation_tree": identity["implementation_tree"],
        "checkpoint_identity_sha256": checkpoint_identity,
        "variant": variant,
        "seed": seed,
        "best_epoch": 2,
        "best_validation_mae": value,
        "validation_mae": value,
        "epoch_history_row_count": 2,
        "cache_digest_unchanged": True,
        "activity_evidence_valid": True,
        "no_nonfinite_events": True,
    }
    completion["validation_completion_identity_sha256"] = validation_completion_identity_sha256_v1(completion)
    atomic_json_write_v3(run_dir / "validation_completion.json", completion)


def _write_aggregation_fixture(root: Path) -> list[float]:
    deltas = [-(0.010 + seed * 0.001) for seed in range(10)]
    for seed in RECOVERY_SEEDS:
        p_value = 0.30 + seed * 0.002
        _write_original_fixture(root, P_VARIANT, seed, p_value)
        _write_original_fixture(root, FULL_VARIANT, seed, p_value + deltas[seed])
    for seed in EXPANSION_PRIMARY_SEEDS:
        p_value = 0.30 + seed * 0.002
        _write_expansion_fixture(root, P_VARIANT, seed, p_value)
        _write_expansion_fixture(root, FULL_VARIANT, seed, p_value + deltas[seed])
    for seed in EXPANSION_ABLATION_SEEDS:
        _write_expansion_fixture(root, BASE_VARIANT, seed, 0.25 + seed * 0.01)
        _write_expansion_fixture(root, C_VARIANT, seed, 0.23 + seed * 0.01)
    return deltas


def _active_launcher_text() -> str:
    source = (ROOT / "scripts/run_zinc_scientific_recovery_expansion_v1.sh").read_text(encoding="utf-8")
    return "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))


def test_01_expansion_protocol_parses() -> None:
    parsed = validate_zinc_scientific_recovery_expansion_protocol_v1(load_zinc_pilot_protocol_v3(PROTOCOL))
    assert parsed.run_count == 20 and parsed.run_matrix == EXPANSION_RUN_MATRIX


def test_02_scientific_fields_equal_recovery_and_pilot() -> None:
    expansion = yaml.safe_load(PROTOCOL.read_text())
    recovery = yaml.safe_load(RECOVERY_PROTOCOL.read_text())
    pilot = yaml.safe_load(PILOT_PROTOCOL.read_text())
    for key in ("accepted_dataset", "accepted_structure_cache", "model_contract", "training_contract"):
        assert expansion[key] == recovery[key] == pilot[key]
    assert expansion["model_contract"] == MODEL_PROFILE
    assert expansion["training_contract"] == TRAINING_PROFILE


def test_03_exact_run_matrix_and_order() -> None:
    assert EXPANSION_PRIMARY_SEEDS == tuple(range(3, 10))
    assert EXPANSION_ABLATION_SEEDS == (0, 1, 2)
    assert EXPANSION_RUN_MATRIX[:2] == ((P_VARIANT, 3), (FULL_VARIANT, 3))
    assert EXPANSION_RUN_MATRIX[-2:] == ((BASE_VARIANT, 2), (C_VARIANT, 2))


def test_04_variant_seed_scope_rejects_outside_pairs() -> None:
    runner._validate_recovery_args(_args(), require_gpu_mapping=False, expansion=True)
    runner._validate_recovery_args(_args(variant=BASE_VARIANT, seed=0), require_gpu_mapping=False, expansion=True)
    _raises(lambda: runner._validate_recovery_args(_args(variant=BASE_VARIANT, seed=3), require_gpu_mapping=False, expansion=True), "matrix")
    _raises(lambda: runner._validate_recovery_args(_args(variant=P_VARIANT, seed=2), require_gpu_mapping=False, expansion=True), "matrix")


def test_05_protocol_source_variant_seed_and_cache_enter_identity() -> None:
    identity = canonical_zinc_scientific_recovery_expansion_identity_v1(PROTOCOL, P_VARIANT, 3)
    assert identity["protocol_sha256"] == hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    assert identity["implementation_commit"] and identity["implementation_tree"]
    assert identity["variant"] == P_VARIANT and identity["seed"] == 3
    assert len(identity["cache_root_content_digest"]) == 64


def test_06_old_recovery_identity_cannot_match_expansion() -> None:
    old = canonical_zinc_scientific_recovery_identity_v1(RECOVERY_PROTOCOL, P_VARIANT, 0)
    new = canonical_zinc_scientific_recovery_expansion_identity_v1(PROTOCOL, P_VARIANT, 3)
    assert old["run_identity_sha256"] != new["run_identity_sha256"]
    assert old["protocol_sha256"] != new["protocol_sha256"]
    _raises(lambda: canonical_run_identity_v3(P_VARIANT, 3, "production"), "seed")


def test_07_gpu0_mapping_and_no_approval() -> None:
    old = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    try:
        runner._validate_recovery_args(_args(), require_gpu_mapping=True, expansion=True)
        _raises(lambda: runner._validate_recovery_args(_args(approval=Path("approval.yaml")), require_gpu_mapping=True, expansion=True), "approval")
    finally:
        if old is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old


def test_08_normal_train_and_resume_forbidden_for_expansion() -> None:
    _raises(lambda: runner.train(_args(), resume=False, validation_only=False), "train-validation-only")
    _raises(lambda: runner.train(_args(), resume=True, validation_only=True), "resume")


def test_09_validation_train_reaches_actual_lifecycle_without_test_factory() -> None:
    names = (
        "tracked_worktree_clean_v3",
        "classify_existing_run_v3",
        "verify_cache_digest_unchanged_v3",
        "prepare_real_data_v3",
        "_schema",
        "build_paired_models_v3",
        "run_production_lifecycle_v3",
    )
    saved = {name: getattr(runner, name) for name in names}
    old_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    called: dict[str, Any] = {}
    model = torch.nn.Linear(1, 1)
    try:
        runner.tracked_worktree_clean_v3 = lambda: True
        runner.classify_existing_run_v3 = lambda *args, **kwargs: {"state": "absent"}
        runner.verify_cache_digest_unchanged_v3 = lambda: "digest"
        def prepare(**kwargs):
            called["include_test_factory"] = kwargs["include_test_factory"]
            return object()
        runner.prepare_real_data_v3 = prepare
        runner._schema = lambda: {}
        runner.build_paired_models_v3 = lambda schema, seed, variants: ({P_VARIANT: model, FULL_VARIANT: torch.nn.Linear(1, 1)}, {"seed": seed})
        def lifecycle(**kwargs):
            called.update(kwargs)
            return {"status": "reached"}
        runner.run_production_lifecycle_v3 = lifecycle
        report = runner.train(_args(), resume=False, validation_only=True)
        assert report["status"] == "reached"
        assert called["include_test_factory"] is False
        assert called["validation_only_completion"] is True
        assert called["resume"] is False
    finally:
        for name, value in saved.items():
            setattr(runner, name, value)
        if old_env is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_env


def test_10_validation_only_lifecycle_writes_no_test_artifact() -> None:
    root = _tmp("validation_lifecycle")
    run_dir, checkpoint_dir, log_dir = root / "run", root / "checkpoint", root / "log"
    identity = canonical_zinc_scientific_recovery_expansion_identity_v1(PROTOCOL, BASE_VARIANT, 0)
    data = replace(runner.prepare_fixture_data_v3(), test_factory=None, test_count=None)
    model = runner.FixtureRegressorV3()
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING_PROFILE["learning_rate"])
    report = runner.run_production_lifecycle_v3(
        identity=identity,
        model=model,
        optimizer=optimizer,
        initialization_manifest={"initialization_schema_version": 3, "scope": "expansion_focused_test"},
        data=data,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        device=torch.device("cpu"),
        max_epochs=TRAINING_PROFILE["max_epochs"],
        patience=TRAINING_PROFILE["patience"],
        batch_size=TRAINING_PROFILE["batch_size"],
        validation_only_completion=True,
    )
    assert report["status"] == "ok"
    assert (run_dir / "validation_completion.json").exists()
    assert not (run_dir / "test_result.json").exists()
    assert not (run_dir / "test_once_receipt.json").exists()
    validation = validate_validation_completion_v1(run_dir, identity, checkpoint_dir=checkpoint_dir)
    assert validation["valid"] is True
    assert classify_existing_run_v3(run_dir, checkpoint_dir, log_dir, identity)["state"] == "valid_validation_completed"


def test_11_validation_completion_reused_without_second_training() -> None:
    root = _tmp("completed_reuse")
    run_dir, checkpoint_dir, log_dir = root / "run", root / "checkpoint", root / "log"
    identity = canonical_zinc_scientific_recovery_expansion_identity_v1(PROTOCOL, BASE_VARIANT, 0)
    data = replace(runner.prepare_fixture_data_v3(), test_factory=None, test_count=None)
    model = runner.FixtureRegressorV3()
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING_PROFILE["learning_rate"])
    runner.run_production_lifecycle_v3(
        identity=identity,
        model=model,
        optimizer=optimizer,
        initialization_manifest={"initialization_schema_version": 3, "scope": "expansion_focused_test"},
        data=data,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        device=torch.device("cpu"),
        max_epochs=TRAINING_PROFILE["max_epochs"],
        patience=TRAINING_PROFILE["patience"],
        batch_size=TRAINING_PROFILE["batch_size"],
        validation_only_completion=True,
    )
    before = file_sha256_v3(run_dir / "validation_completion.json")
    second_data = replace(runner.prepare_fixture_data_v3(), test_factory=None, test_count=None)
    reused = runner.run_production_lifecycle_v3(
        identity=identity,
        model=runner.FixtureRegressorV3(),
        optimizer=torch.optim.Adam(runner.FixtureRegressorV3().parameters(), lr=TRAINING_PROFILE["learning_rate"]),
        initialization_manifest={},
        data=second_data,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        device=torch.device("cpu"),
        max_epochs=TRAINING_PROFILE["max_epochs"],
        patience=TRAINING_PROFILE["patience"],
        batch_size=TRAINING_PROFILE["batch_size"],
        validation_only_completion=True,
    )
    assert reused["status"] == "validation_completed_read_only_reuse"
    assert file_sha256_v3(run_dir / "validation_completion.json") == before
    assert second_data.test_access_probe["test_inference_invocation_count"] == 0


def test_12_statistical_contract_preselected() -> None:
    stats = yaml.safe_load(PROTOCOL.read_text())["statistical_contract"]
    assert stats["confidence_interval_method"] == "paired_bootstrap_percentile"
    assert stats["bootstrap_resamples"] == EXPANSION_BOOTSTRAP_RESAMPLES == 100000
    assert stats["bootstrap_seed"] == EXPANSION_BOOTSTRAP_SEED
    assert stats["paired_test"] == "exact_two_sided_sign_flip_permutation"


def test_13_paired_statistics_are_full_minus_p_and_exact() -> None:
    values = tuple(-(0.01 + index * 0.001) for index in range(10))
    report = paired_statistics(values)
    assert report["mean_delta"] < 0.0
    assert report["full_win_count"] == 10
    assert report["paired_confidence_interval"]["upper"] < 0.0
    assert report["paired_test"]["permutations"] == 1024
    assert report["paired_test"]["p_value"] == 2 / 1024


def test_14_aggregator_requires_all_26_completions() -> None:
    root = _tmp("aggregate_missing")
    assert len(required_completion_paths(root)) == 26
    _raises(lambda: aggregate_zinc_scientific_recovery_expansion_v1(PROTOCOL, root, output_path=root / "summary.json"))


def test_15_aggregator_builds_ten_seed_and_ablation_summary() -> None:
    root = _tmp("aggregate_complete")
    deltas = _write_aggregation_fixture(root)
    report = aggregate_zinc_scientific_recovery_expansion_v1(PROTOCOL, root, output_path=root / "summary.json")
    assert [row["seed"] for row in report["primary_per_seed"]] == list(range(10))
    assert [round(row["delta_full_minus_p"], 12) for row in report["primary_per_seed"]] == [round(value, 12) for value in deltas]
    assert report["primary_paired_summary"]["full_win_count"] == 10
    assert report["ablation_summary"]["base_gine"]["count"] == 3
    assert report["ablation_summary"]["cc_witness_gine"]["count"] == 3
    assert report["ablation_summary"]["significance_test_performed"] is False


def test_16_aggregator_never_reads_or_uses_test_files() -> None:
    root = _tmp("aggregate_test_firewall")
    _write_aggregation_fixture(root)
    for variant in (P_VARIANT, FULL_VARIANT, BASE_VARIANT, C_VARIANT):
        seeds = range(10) if variant in RECOVERY_VARIANTS else EXPANSION_ABLATION_SEEDS
        for seed in seeds:
            run_dir = root / variant / f"seed_{seed}"
            if run_dir.exists():
                (run_dir / "test_result.json").write_text("not-json", encoding="utf-8")
                (run_dir / "test_once_receipt.json").write_text("not-json", encoding="utf-8")
    report = aggregate_zinc_scientific_recovery_expansion_v1(PROTOCOL, root, output_path=root / "summary.json")
    assert report["test_files_read"] is False
    assert report["test_metrics_used"] is False


def test_17_aggregator_rejects_explicit_test_input() -> None:
    root = _tmp("aggregate_explicit_test")
    _write_aggregation_fixture(root)
    bad = root / P_VARIANT / "seed_0" / "test_result.json"
    _raises(
        lambda: aggregate_zinc_scientific_recovery_expansion_v1(
            PROTOCOL,
            root,
            output_path=root / "summary.json",
            completion_paths=[bad],
        ),
        "test artifact",
    )


def test_18_aggregator_is_independent_of_test_values() -> None:
    root = _tmp("aggregate_test_values")
    _write_aggregation_fixture(root)
    test_path = root / P_VARIANT / "seed_0" / "test_result.json"
    test_path.write_text('{"test_mae": -999999}', encoding="utf-8")
    first = aggregate_zinc_scientific_recovery_expansion_v1(PROTOCOL, root, output_path=root / "first.json")
    test_path.write_text('{"test_mae": 999999}', encoding="utf-8")
    second = aggregate_zinc_scientific_recovery_expansion_v1(PROTOCOL, root, output_path=root / "second.json")
    assert first == second


def test_19_launcher_run_order_is_exact() -> None:
    calls = re.findall(r"^run_one (\S+) (\d+)$", _active_launcher_text(), flags=re.MULTILINE)
    assert calls == [(variant, str(seed)) for variant, seed in EXPANSION_RUN_MATRIX]


def test_20_launcher_is_sequential_gpu0_and_fail_closed() -> None:
    active = _active_launcher_text()
    assert "export CUDA_VISIBLE_DEVICES=0" in active
    assert "--device cuda:0" in active
    assert "set -euo pipefail" in active
    assert "GPU0_ACTIVE_COMPUTE_PROCESS" in active
    assert re.search(r"(^|[;\s])&([;\s]|$)", active) is None
    assert "nohup" not in active.lower()


def test_21_launcher_has_no_retry_resume_or_overwrite() -> None:
    active = _active_launcher_text()
    assert "--resume" not in active
    assert "retry" not in active.lower()
    assert "PARTIAL_RUN_REQUIRES_MANUAL_AUDIT" in active
    assert "SKIP_VALID_COMPLETED" in active
    assert 'test ! -e "$SUMMARY"' in active
    assert 'test ! -e "$stdout_log"' in active


def test_22_launcher_has_exact_postrun_verification_matrix() -> None:
    calls = re.findall(r"^verify_one (\S+) (\d+)$", _active_launcher_text(), flags=re.MULTILINE)
    assert calls == [(variant, str(seed)) for variant, seed in EXPANSION_RUN_MATRIX]


def test_23_tmux_wrapper_runs_one_foreground_inner_launcher() -> None:
    source = (ROOT / "scripts/run_zinc_scientific_recovery_expansion_v1_tmux.sh").read_text(encoding="utf-8")
    assert "tmux new-session -d" in source
    assert source.count("run_zinc_scientific_recovery_expansion_v1.sh") == 1
    assert "nohup" not in source.lower()
    assert "--resume" not in source


def test_24_vectorized_k4_r6_and_test_deferred() -> None:
    protocol = yaml.safe_load(PROTOCOL.read_text())
    assert protocol["runtime_backend"] == EXPANSION_RUNTIME_BACKEND == VECTORIZED_CYCLE_RUNTIME_BACKEND
    assert protocol["model_contract"]["K"] == 4 and protocol["model_contract"]["R"] == 6
    assert protocol["validation_stage_contract"]["test_loader_forbidden"] is True
    assert protocol["validation_stage_contract"]["test_once_deferred_until_manual_confirmation"] is True


assert len([name for name, value in globals().items() if name.startswith("test_") and callable(value)]) == 24
