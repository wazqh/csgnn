from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

import torch

from csgnn import molhiv_study_results as study_results
from csgnn.molhiv_run_identity import canonical_json_hash
from csgnn import molhiv_recovery2_postprocessing as recovery2


ROOT = Path(__file__).resolve().parents[2]


def _base_row(variant: str, canonical_variant: str, run_id: str, training_hash: str, structural_hash: str, valid: float, test: float) -> dict:
    row = {field: "" for field in [
        *study_results.SUMMARY_GROUP_FIELDS,
        "variant", "requested_variant", "seed", "valid_value", "test_value", "best_epoch",
        "run_status", "completion_status", "test_completed", "test_evaluations", "model_identity_hash",
        "checkpoint_dir", "best_checkpoint_sha256", "last_checkpoint_sha256",
        "num_raw_cycle_node_incidences", "num_unique_node_length_memberships",
        "num_directed_cycle_co_membership_pair_occurrences", "num_serialized_cc_support_edges",
        "cc_feature_payload_consumed", "cc_edge_payload_consumed",
        "total_wall_time_sec", "train_time_sec", "eval_time_sec", "inference_time_sec",
        "peak_gpu_mem_mb", "cache_state", "cache_scope", "source_git_commit", "source_git_tree",
        "source_worktree_dirty", "postprocessing_schema_version",
    ]}
    row.update({
        "study_id": recovery2.EXPECTED_STUDY_ID,
        "comparison_group_id": recovery2.EXPECTED_STUDY_ID,
        "track": "unified_cem",
        "protocol": recovery2.EXPECTED_PROTOCOL,
        "dataset": "ogbg-molhiv",
        "dataset_release": "ogb-1.3.6-ogbg-molhiv",
        "split_protocol": "official",
        "train_size": 32901,
        "valid_size": 4113,
        "test_size": 4113,
        "evaluator": "ogb_rocauc",
        "runner_schema_version": 2,
        "model_schema_version": 2,
        "contract_implementation_id": "contract",
        "contract_implementation_version": "v1",
        "code_identity_hash": "code",
        "canonical_variant": canonical_variant,
        "variant": variant,
        "requested_variant": variant,
        "model_family": "current_gine" if variant == "base" else "corrected_gine",
        "backbone": "GINE",
        "backbone_implementation": "GINEConv",
        "hidden_dim": 64,
        "num_layers": 3,
        "dropout": 0.0,
        "readout": "global_mean_pool",
        "cache_schema_version": "" if variant == "base" else 3,
        "preprocessing_version": "" if variant == "base" else "v3",
        "preprocessing_id": "" if variant == "base" else "prep",
        "structural_config_hash": structural_hash,
        "path_support_semantics": "" if variant != "corrected_full_cem_K3_R6" else "bfs_exact_hops_2_to_K",
        "path_hop_start": "" if variant != "corrected_full_cem_K3_R6" else 2,
        "path_hop_end": "" if variant != "corrected_full_cem_K3_R6" else 3,
        "cc_encoding": "" if variant == "base" else "cc",
        "cc_length_bins": "" if variant == "base" else "3|4",
        "cc_channels": "" if variant == "base" else "binary",
        "max_epochs": 1,
        "early_stopping_patience": 10,
        "batch_size": 128,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "scheduler": "",
        "gradient_clipping": "",
        "loss": "BCEWithLogitsLoss",
        "class_weighting": "",
        "selection_metric": "valid_rocauc",
        "checkpoint_selection_split": "valid",
        "test_evaluation_policy": "exactly_once_after_validation_best_restore",
        "test_used_for_configuration_selection": False,
        "deterministic_flags": "set_seed",
        "cublas_workspace_config": ":4096:8",
        "cuda_determinism_policy": "torch_deterministic_algorithms_cublas_workspace_config",
        "cuda_determinism_environment_validated": True,
        "precision": "float32",
        "amp_mode": "disabled",
        "comparison_invariant_hash": recovery2.EXPECTED_COMPARISON_HASH,
        "training_config_hash": training_hash,
        "run_identity_hash": run_id,
        "seed": 0,
        "valid_value": valid,
        "test_value": test,
        "best_epoch": 1,
        "run_status": "ok",
        "completion_status": "completed",
        "test_completed": True,
        "test_evaluations": 1,
        "integration_only": True,
        "exclude_from_final_summary": True,
        "exclude_from_performance_claims": True,
        "decision_allowed": False,
        "decision_status": "not_applicable",
        "smoke_only": False,
        "integration_smoke": False,
        "dry_run": False,
        "cache_only": False,
        "total_wall_time_sec": 1.0,
        "cache_state": "not_applicable" if variant == "base" else "hit",
        "cache_scope": "not_applicable" if variant == "base" else "full_dataset",
    })
    return row


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fixture(root: Path, *, missing_model_identity: bool = False) -> Path:
    source = root / "results/molhiv/integration_v3_seed0_recovery2"
    source.mkdir(parents=True)
    variants = [
        ("base", "base", recovery2.EXPECTED_RUN_IDENTITIES["base"], "train-base", "", 0.628398736037625, 0.6248334266787694, "fbabb75fa60ad48ebd12f1b05272e4cd6b29a2094984859188637cd6ad55303c"),
        ("corrected_full_cem_K3_R6", "corrected_full_cem", recovery2.EXPECTED_RUN_IDENTITIES["corrected_full_cem_K3_R6"], "train-corrected", "bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c", 0.6873928326474623, 0.6801068000540761, "f022315c7ace425e02988baead43cf554c6eb1c61f9afc70a9f7c22b8a9e6c10"),
        ("reconstruction_gine_cc_lenbin_R11", "reconstruction_gine_cc_lenbin_R11", recovery2.EXPECTED_RUN_IDENTITIES["reconstruction_gine_cc_lenbin_R11"], "train-r11", "e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17", 0.6413506760728982, 0.6364858340253772, "e603e1ea720fa93f8caa6b07ee98b0f79d3985f59b228f797422e0feb3e5b57e"),
    ]
    rows = []
    for variant, canonical, run_id, training_hash, structural_hash, valid, test, model_hash in variants:
        row = _base_row(variant, canonical, run_id, training_hash, structural_hash, valid, test)
        rows.append(row)
        ckpt_dir = source / "checkpoints/checkpoint_schema_v2" / canonical / training_hash / "seed_0"
        ckpt_dir.mkdir(parents=True)
        model = {"requested_variant": variant, "canonical_variant": canonical, "hidden_dim": 64}
        ckpt = {
            "run_identity_hash": run_id,
            "training_config_hash": training_hash,
            "git_commit": recovery2.EXPECTED_EXECUTION_COMMIT,
            "git_tree_hash": recovery2.EXPECTED_EXECUTION_TREE,
            "canonical_variant": canonical,
            "variant": variant,
            "canonical_training_config": {} if missing_model_identity and variant == "base" else {"model": model},
        }
        if not (missing_model_identity and variant == "base"):
            ckpt["model_identity_hash"] = model_hash
        torch.save(ckpt, ckpt_dir / "best.pt")
        torch.save(ckpt, ckpt_dir / "last.pt")
        completion = {
            "completion_schema_version": 1,
            "status": "completed",
            "run_identity_hash": run_id,
            "training_config_hash": training_hash,
            "git_commit": recovery2.EXPECTED_EXECUTION_COMMIT,
            "git_tree_hash": recovery2.EXPECTED_EXECUTION_TREE,
            "canonical_variant": canonical,
            "requested_variant": variant,
            "seed": 0,
            "protocol": recovery2.EXPECTED_PROTOCOL,
            "test_evaluations": 1,
            "test_completed": True,
            "final_run_row": row,
            "final_run_row_sha256": canonical_json_hash(row),
            "best_checkpoint_sha256": recovery2.file_sha256(ckpt_dir / "best.pt"),
            "last_checkpoint_sha256": recovery2.file_sha256(ckpt_dir / "last.pt"),
        }
        (ckpt_dir / "completion.json").write_text(json.dumps(completion, sort_keys=True), encoding="utf-8")
        (ckpt_dir / "finalization.json").write_text(json.dumps({"run_identity_hash": run_id, "test_status": "completed", "final_run_row_sha256": completion["final_run_row_sha256"]}, sort_keys=True), encoding="utf-8")
        (ckpt_dir / "run_state.json").write_text(json.dumps({"run_identity_hash": run_id, "training_config_hash": training_hash, "state": "completed"}, sort_keys=True), encoding="utf-8")
    _write_csv(source / recovery2.RESULT_FILENAMES["runs"], rows)
    _write_csv(source / recovery2.RESULT_FILENAMES["summary"], study_results.summarize_rows(rows))
    _write_csv(source / recovery2.RESULT_FILENAMES["paired"], study_results.paired_effect_rows(rows, study_results.MolHIVComparisonSpec("variant")))
    cost_rows = []
    for row in rows:
        cost_rows.append({
            "record_type": "run_actual",
            "status": "completed",
            "run_identity_hash": row["run_identity_hash"],
            "variant": row["variant"],
            "canonical_variant": row["canonical_variant"],
            "mode": "integration_v3_seed0_recovery2",
            "wall_time_sec": row["total_wall_time_sec"],
            "train_time_sec": row["train_time_sec"],
            "eval_time_sec": row["eval_time_sec"],
            "inference_time_sec": row["inference_time_sec"],
        })
    cost_rows.extend([
        {"record_type": "study_actual", "status": "completed", "completed_run_count": "3", "skipped_completed_count": ""},
        {"record_type": "study_actual", "status": "completed", "completed_run_count": "0", "skipped_completed_count": "1"},
    ])
    _write_csv(source / recovery2.RESULT_FILENAMES["cost"], cost_rows)
    return source


def test_completion_skip_auditor_distinguishes_posthoc_from_historical_skip_count():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source = _fixture(Path(tmp))
        audit = recovery2.completion_skip_audit(
            source,
            expected_study_id=recovery2.EXPECTED_STUDY_ID,
            expected_source_commit=recovery2.EXPECTED_EXECUTION_COMMIT,
        )
        assert audit["expected_run_count"] == 3
        assert audit["valid_completed_run_count"] == 3
        assert audit["posthoc_verified_skippable_run_count"] == 3
        assert audit["historical_second_execution_skipped_run_count"] is None
        assert audit["historical_event_reconstruction"] is False


def test_recovery2_postprocessor_outputs_v2_contract_and_is_idempotent():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        root = Path(tmp)
        source = _fixture(root)
        output = root / "v2"
        recovery2.write_json_if_same(output / "completion_skip_audit_v2.json", recovery2.completion_skip_audit(
            source,
            expected_study_id=recovery2.EXPECTED_STUDY_ID,
            expected_source_commit=recovery2.EXPECTED_EXECUTION_COMMIT,
        ))
        result = recovery2.rebuild_postprocessing(source, output, postprocessing_commit="post")
        before = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
        recovery2.rebuild_postprocessing(source, output, postprocessing_commit="post")
        after = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
        assert before == after
        assert result["audit"]["runs_row_count"] == 3
        assert result["audit"]["summary_row_count"] == 3
        assert result["audit"]["paired_effect_row_count"] == 2
        runs = recovery2.read_csv(output / f"{recovery2.EXPECTED_STUDY_ID}_runs_v2.csv")
        assert sum(1 for row in runs if row["model_identity_hash"]) == 3
        corrected = next(row for row in runs if row["variant"] == "corrected_full_cem_K3_R6")
        assert corrected["num_raw_cycle_node_incidences"] == "706685"
        assert corrected["num_unique_node_length_memberships"] == "650730"
        assert corrected["num_directed_cycle_co_membership_pair_occurrences"] == "3369960"
        pairs = recovery2.read_csv(output / f"{recovery2.EXPECTED_STUDY_ID}_paired_effects_v2.csv")
        assert len(pairs) == 2
        assert {row["row_type"] for row in pairs} == {"aggregate"}
        diagnostics = recovery2.read_csv(output / f"{recovery2.EXPECTED_STUDY_ID}_paired_effect_seed_diagnostics_v2.csv")
        assert len(diagnostics) == 2


def test_recovery2_postprocessor_conflicting_existing_output_fails_closed():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        root = Path(tmp)
        source = _fixture(root)
        output = root / "v2"
        recovery2.rebuild_postprocessing(source, output, postprocessing_commit="post")
        target = output / f"{recovery2.EXPECTED_STUDY_ID}_runs_v2.csv"
        target.write_text("conflict\n", encoding="utf-8")
        try:
            recovery2.rebuild_postprocessing(source, output, postprocessing_commit="post")
        except FileExistsError as exc:
            assert "Conflicting existing output" in str(exc)
        else:
            raise AssertionError("conflicting v2 output must fail closed")


def test_recovery2_model_identity_missing_fails_closed():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source = _fixture(Path(tmp), missing_model_identity=True)
        try:
            recovery2.recover_runs(source)
        except ValueError as exc:
            assert "model identity not recoverable" in str(exc)
        else:
            raise AssertionError("missing checkpoint model identity must fail closed")


def _v2_fixture(root: Path) -> tuple[Path, Path, dict]:
    source = _fixture(root)
    inventory_rows = []
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        inventory_rows.append({
            "relative_path": path.relative_to(ROOT).as_posix(),
            "size": path.stat().st_size,
            "sha256": recovery2.file_sha256(path),
        })
    for path in sorted((ROOT / "logs/molhiv/integration_v3_seed0_recovery2").rglob("*")):
        if path.is_file():
            inventory_rows.append({
                "relative_path": path.relative_to(ROOT).as_posix(),
                "size": path.stat().st_size,
                "sha256": recovery2.file_sha256(path),
            })
    curve = ROOT / "results/molhiv/learning_curves/integration_v3_seed0_recovery2_learning_curves.csv"
    if curve.is_file():
        inventory_rows.append({
            "relative_path": curve.relative_to(ROOT).as_posix(),
            "size": curve.stat().st_size,
            "sha256": recovery2.file_sha256(curve),
        })
    _write_csv(source / "pre_postprocessing_repair_inventory.csv", inventory_rows)
    output = root / "v2"
    recovery2.write_json_if_same(output / "completion_skip_audit_v2.json", recovery2.completion_skip_audit(
        source,
        expected_study_id=recovery2.EXPECTED_STUDY_ID,
        expected_source_commit=recovery2.EXPECTED_EXECUTION_COMMIT,
    ))
    result = recovery2.rebuild_postprocessing(source, output, postprocessing_commit="post")
    return source, output, result


def _expected_digest(source: Path) -> str:
    bundle, failures = recovery2.validate_immutable_execution_bundle(
        source,
        recovery2.immutable_bundle_summary(
            source,
            learning_curve=ROOT / "results/molhiv/learning_curves/integration_v3_seed0_recovery2_learning_curves.csv",
            log_root=ROOT / "logs/molhiv/integration_v3_seed0_recovery2",
        )["immutable_execution_bundle_digest"],
    )
    assert failures == []
    return bundle["immutable_execution_bundle_digest"]


def _evidence(source: Path, output: Path) -> dict:
    return recovery2.verify_postprocessor_idempotence(
        source,
        output,
        expected_execution_bundle_digest=_expected_digest(source),
        expected_execution_commit=recovery2.EXPECTED_EXECUTION_COMMIT,
        expected_postprocessing_producer_commit="post",
    )


def test_recovery2_hash_index_lists_all_nine_sorted_and_excludes_itself():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source, output, _ = _v2_fixture(Path(tmp))
        evidence = _evidence(source, output)
        listed = [row["relative_path"] for row in evidence["semantic_output_files"]]
        assert evidence["semantic_output_file_count"] == 9
        assert listed == sorted(listed)
        assert listed == list(recovery2.SEMANTIC_OUTPUT_FILENAMES)
        assert "postprocessor_generation_evidence_v2.json" not in listed
        assert recovery2.validate_semantic_hash_evidence(output, evidence) == []


def test_recovery2_hash_index_rejects_duplicate_unordered_missing_size_sha_and_bundle():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source, output, _ = _v2_fixture(Path(tmp))
        evidence = _evidence(source, output)
        duplicate = dict(evidence)
        duplicate["semantic_output_files"] = [*evidence["semantic_output_files"], evidence["semantic_output_files"][0]]
        assert any("duplicate" in msg for msg in recovery2.validate_semantic_hash_evidence(output, duplicate))
        unordered = dict(evidence)
        unordered["semantic_output_files"] = list(reversed(evidence["semantic_output_files"]))
        assert any("not sorted" in msg for msg in recovery2.validate_semantic_hash_evidence(output, unordered))
        missing = dict(evidence)
        missing["semantic_output_files"] = evidence["semantic_output_files"][:-1]
        assert any("path set mismatch" in msg for msg in recovery2.validate_semantic_hash_evidence(output, missing))
        bad_size = json.loads(json.dumps(evidence))
        bad_size["semantic_output_files"][0]["size_bytes"] += 1
        assert any("size_bytes mismatch" in msg for msg in recovery2.validate_semantic_hash_evidence(output, bad_size))
        bad_sha = json.loads(json.dumps(evidence))
        bad_sha["semantic_output_files"][0]["sha256"] = "0" * 64
        assert any("sha256 mismatch" in msg for msg in recovery2.validate_semantic_hash_evidence(output, bad_sha))
        bad_digest = dict(evidence)
        bad_digest["semantic_output_bundle_digest"] = "0" * 64
        assert any("bundle digest mismatch" in msg for msg in recovery2.validate_semantic_hash_evidence(output, bad_digest))


def test_recovery2_hash_index_rejects_manifest_listed_as_semantic_output():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source, output, _ = _v2_fixture(Path(tmp))
        evidence = _evidence(source, output)
        bad = json.loads(json.dumps(evidence))
        bad["semantic_output_files"][0]["relative_path"] = "postprocessor_generation_evidence_v2.json"
        assert any("evidence manifest" in msg or "path set mismatch" in msg for msg in recovery2.validate_semantic_hash_evidence(output, bad))


def test_recovery2_idempotence_identical_regeneration_passes_and_removes_temp_root():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source, output, _ = _v2_fixture(Path(tmp))
        before = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
        evidence = _evidence(source, output)
        after = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
        assert evidence["status"] == "passed"
        assert evidence["idempotence_check_passed"] is True
        assert evidence["byte_identical_file_count"] == 9
        assert evidence["byte_different_file_count"] == 0
        assert evidence["temporary_output_root_removed"] is True
        assert before == after


def test_recovery2_idempotence_byte_row_column_json_and_duplicate_differences_fail():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        root = Path(tmp)
        source, output, _ = _v2_fixture(root)
        runs_path = output / f"{recovery2.EXPECTED_STUDY_ID}_runs_v2.csv"
        original_runs = runs_path.read_text(encoding="utf-8")
        runs_path.write_text(original_runs + "\n", encoding="utf-8")
        evidence = _evidence(source, output)
        assert evidence["status"] == "failed"
        assert runs_path.name in evidence["different_files"]
        runs_path.write_text(original_runs, encoding="utf-8")

        rows = recovery2.read_csv(runs_path)
        _write_csv(runs_path, rows[:-1])
        evidence = _evidence(source, output)
        assert evidence["status"] == "failed"
        assert evidence["duplicate_rows_added"] > 0
        runs_path.write_text(original_runs, encoding="utf-8")

        header, body = original_runs.split("\n", 1)
        fields = header.split(",")
        reordered = ",".join(reversed(fields)) + "\n" + body
        runs_path.write_text(reordered, encoding="utf-8")
        assert _evidence(source, output)["status"] == "failed"
        runs_path.write_text(original_runs, encoding="utf-8")

        audit_path = output / "molhiv_seed0_recovery2_postprocessing_audit_v2.json"
        data = json.loads(audit_path.read_text(encoding="utf-8"))
        audit_path.write_text(json.dumps(data, sort_keys=False) + "\n", encoding="utf-8")
        assert _evidence(source, output)["status"] == "failed"


def test_recovery2_atomic_write_succeeds_conflicts_and_preserves_on_replace_failure():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        path = Path(tmp) / "atomic.txt"
        recovery2.atomic_write_text_if_same(path, "new\n")
        assert path.read_text(encoding="utf-8") == "new\n"
        recovery2.atomic_write_text_if_same(path, "new\n")
        try:
            recovery2.atomic_write_text_if_same(path, "conflict\n")
        except FileExistsError:
            pass
        else:
            raise AssertionError("conflicting existing output must fail")

        failing = Path(tmp) / "failure.txt"
        original_replace = os.replace
        def fail_replace(src, dst):
            raise OSError("simulated pre-replace failure")
        os.replace = fail_replace
        try:
            try:
                recovery2.atomic_write_text_if_same(failing, "content\n")
            except OSError:
                pass
            else:
                raise AssertionError("simulated replace failure must raise")
        finally:
            os.replace = original_replace
        assert not failing.exists()


def test_recovery2_evidence_manifest_is_atomic_and_conflict_fails_closed():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source, output, _ = _v2_fixture(Path(tmp))
        evidence = _evidence(source, output)
        path = Path(tmp) / "postprocessor_generation_evidence_v2.json"
        recovery2.write_evidence_manifest(path, evidence)
        first = path.read_bytes()
        recovery2.write_evidence_manifest(path, evidence)
        assert path.read_bytes() == first
        conflicting = dict(evidence)
        conflicting["status"] = "failed"
        try:
            recovery2.write_evidence_manifest(path, conflicting)
        except FileExistsError:
            pass
        else:
            raise AssertionError("conflicting evidence manifest must fail closed")


def test_recovery2_final_acceptance_valid_evidence_sets_flags_and_keeps_pilot_unapproved():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source, output, _ = _v2_fixture(Path(tmp))
        evidence = _evidence(source, output)
        evidence_path = output / "postprocessor_generation_evidence_v2.json"
        recovery2.write_evidence_manifest(evidence_path, evidence)
        audit = recovery2.validate_final_acceptance(
            source,
            output,
            expected_execution_bundle_digest=_expected_digest(source),
            evidence_path=evidence_path,
        )
        assert audit["status"] == "passed"
        assert audit["seed0_recovery2_execution_complete"] is True
        assert audit["seed0_recovery2_postprocessing_v2_complete"] is True
        assert audit["seed0_recovery2_final_acceptance"] is True
        assert audit["pilot_semantically_possible"] is True
        assert audit["pilot_approved"] is False
        assert audit["final_seed_approved"] is False
        assert audit["general_gpu_training_approved"] is False


def test_recovery2_final_acceptance_rejects_bad_evidence_flags_and_missing_hashes():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source, output, _ = _v2_fixture(Path(tmp))
        evidence = _evidence(source, output)
        evidence_path = output / "postprocessor_generation_evidence_v2.json"
        for key in ("deterministic_ordering", "atomic_writes", "idempotence_check_passed"):
            bad = json.loads(json.dumps(evidence))
            bad[key] = False
            recovery2.write_json_if_same(evidence_path, bad)
            audit = recovery2.validate_final_acceptance(source, output, expected_execution_bundle_digest=_expected_digest(source), evidence_path=evidence_path)
            assert audit["status"] == "failed"
            evidence_path.unlink()
        bad = json.loads(json.dumps(evidence))
        bad["duplicate_rows_added"] = 1
        recovery2.write_json_if_same(evidence_path, bad)
        assert recovery2.validate_final_acceptance(source, output, expected_execution_bundle_digest=_expected_digest(source), evidence_path=evidence_path)["status"] == "failed"
        evidence_path.unlink()
        bad = json.loads(json.dumps(evidence))
        del bad["semantic_output_files"][0]["sha256"]
        recovery2.write_json_if_same(evidence_path, bad)
        assert recovery2.validate_final_acceptance(source, output, expected_execution_bundle_digest=_expected_digest(source), evidence_path=evidence_path)["status"] == "failed"


def test_recovery2_final_acceptance_rejects_original_bundle_modification():
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        source, output, _ = _v2_fixture(Path(tmp))
        evidence = _evidence(source, output)
        evidence_path = output / "postprocessor_generation_evidence_v2.json"
        recovery2.write_evidence_manifest(evidence_path, evidence)
        audit = recovery2.validate_final_acceptance(source, output, expected_execution_bundle_digest="0" * 64, evidence_path=evidence_path)
        assert audit["status"] == "failed"
        assert audit["seed0_recovery2_final_acceptance"] is False
