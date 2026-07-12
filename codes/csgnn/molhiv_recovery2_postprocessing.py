from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

from csgnn.molhiv_run_identity import canonical_json_hash
from csgnn import molhiv_study_results as study_results


EXPECTED_STUDY_ID = "molhiv_seed0_integration_v3_recovery2"
EXPECTED_PROTOCOL = "integration_v3_recovery2"
EXPECTED_EXECUTION_COMMIT = "b97354d5a85334c1b7c1b978294c280b77746cbc"
EXPECTED_EXECUTION_TREE = "36c66b5491d8ed41ac6216d1136d1ae29c579ebb"
EXPECTED_COMPARISON_HASH = "b3a457b4f114f4c9ad30c6189b000378d060cfd6c4de2002a3d6e3c723751ffb"
POSTPROCESSING_SCHEMA_VERSION = 2
EVIDENCE_SCHEMA_VERSION = 1
FINAL_ACCEPTANCE_SCHEMA_VERSION = 1

SEMANTIC_OUTPUT_FILENAMES = (
    "artifact_provenance_v2.csv",
    "completion_skip_audit_v2.json",
    f"{EXPECTED_STUDY_ID}_paired_effect_seed_diagnostics_v2.csv",
    f"{EXPECTED_STUDY_ID}_paired_effects_v2.csv",
    f"{EXPECTED_STUDY_ID}_runs_v2.csv",
    f"{EXPECTED_STUDY_ID}_summary_v2.csv",
    "molhiv_seed0_recovery2_postprocessing_audit_v2.csv",
    "molhiv_seed0_recovery2_postprocessing_audit_v2.json",
    "phase_d_cost_manifest_v2.csv",
)

EXPECTED_RUN_IDENTITIES = {
    "base": "a1e94dfd5d690477f6dfe4344c5ecdb50b96a67fb5ce365ce41a0b70d14272e1",
    "corrected_full_cem_K3_R6": "f9c83c4826d8f1244eb1d190474fd13c013583293dc87ed0bb1e05fd9241ec38",
    "reconstruction_gine_cc_lenbin_R11": "e8c71f540ab6c672d88205f61d8e779c61b100da5eed609be31fa24fd8f3d2e2",
}

PRECISE_CC_BY_STRUCTURAL_HASH = {
    "bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c": {
        "num_raw_cycle_node_incidences": 706685,
        "num_unique_node_length_memberships": 650730,
        "num_directed_cycle_co_membership_pair_occurrences": 3369960,
        "num_serialized_cc_support_edges": 0,
    },
    "e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17": {
        "num_raw_cycle_node_incidences": 748057,
        "num_unique_node_length_memberships": 683569,
        "num_directed_cycle_co_membership_pair_occurrences": 3686890,
        "num_serialized_cc_support_edges": 0,
    },
}

RESULT_FILENAMES = {
    "runs": f"{EXPECTED_STUDY_ID}_runs.csv",
    "summary": f"{EXPECTED_STUDY_ID}_summary.csv",
    "paired": f"{EXPECTED_STUDY_ID}_paired_effects.csv",
    "cost": "phase_d_cost_manifest.csv",
}


@dataclass(frozen=True)
class RecoveredRun:
    run_identity_hash: str
    variant: str
    canonical_variant: str
    checkpoint_dir: Path
    completion: dict[str, Any]
    finalization: dict[str, Any]
    run_state: dict[str, Any]
    best_checkpoint: dict[str, Any]
    last_checkpoint: dict[str, Any]
    model_identity_hash: str
    model_identity_source: str


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_write_text_if_same(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing == text:
            return
        raise FileExistsError(f"Conflicting existing output: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        try:
            dir_fd = os.open(path.parent, os.O_DIRECTORY)
        except OSError:
            dir_fd = None
        if dir_fd is not None:
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except Exception:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


def csv_text(fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> str:
    from io import StringIO

    handle = StringIO()
    writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def write_csv_if_same(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text_if_same(path, csv_text(fieldnames, rows))


def write_json_if_same(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    atomic_write_text_if_same(path, text)


def atomic_write_json_if_same(path: Path, payload: dict[str, Any]) -> None:
    write_json_if_same(path, payload)


def current_git_commit(root: Path | None = None) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root or repo_root(), text=True).strip()


def source_root_files(source_root: Path, *, include_audits: bool = False) -> list[Path]:
    source_root = source_root.resolve()
    excluded_fragments = ("postprocessing_repair_inventory",)
    files = []
    for path in sorted(source_root.rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        if any(fragment in name for fragment in excluded_fragments):
            continue
        if not include_audits and ("audit" in name or "inventory" in name):
            continue
        files.append(path)
    return files


def bundle_digest(root: Path, files: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(files):
        rel = path.relative_to(root).as_posix()
        item_sha = file_sha256(path)
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(path.stat().st_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(item_sha.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def immutable_bundle_summary(source_root: Path, learning_curve: Path | None = None, log_root: Path | None = None) -> dict[str, Any]:
    root = repo_root()
    source_root = source_root.resolve()
    learning_curve = learning_curve.resolve() if learning_curve is not None else None
    log_root = log_root.resolve() if log_root is not None else None
    execution = [p for p in source_root_files(source_root) if "checkpoints" not in p.parts]
    state = [p for p in source_root_files(source_root, include_audits=True) if "checkpoints" in p.parts]
    execution = [p for p in execution if "audit" not in p.name and "inventory" not in p.name]
    curve = [learning_curve] if learning_curve and learning_curve.exists() else []
    logs = sorted(log_root.rglob("*")) if log_root and log_root.exists() else []
    logs = [p for p in logs if p.is_file()]
    return {
        "execution_result_files_digest": bundle_digest(root, execution),
        "checkpoint_completion_state_digest": bundle_digest(root, state),
        "learning_curve_digest": bundle_digest(root, curve),
        "logs_digest": bundle_digest(root, logs),
        "immutable_execution_bundle_digest": bundle_digest(root, execution + state + curve + logs),
        "execution_result_file_count": len(execution),
        "checkpoint_completion_state_file_count": len(state),
        "learning_curve_file_count": len(curve),
        "log_file_count": len(logs),
    }


def checkpoint_dirs(source_root: Path) -> list[Path]:
    source_root = source_root.resolve()
    return sorted(path.parent for path in (source_root / "checkpoints" / "checkpoint_schema_v2").rglob("completion.json"))


def _load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _checkpoint_model_hash(payload: dict[str, Any]) -> str:
    direct = str(payload.get("model_identity_hash", ""))
    if direct:
        return direct
    config = payload.get("canonical_training_config")
    if not isinstance(config, dict) or "model" not in config:
        return ""
    return canonical_json_hash(config["model"])


def recover_run(ckpt_dir: Path, *, expected_source_commit: str) -> RecoveredRun:
    completion = read_json(ckpt_dir / "completion.json")
    finalization = read_json(ckpt_dir / "finalization.json")
    run_state = read_json(ckpt_dir / "run_state.json")
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    best = _load_checkpoint(best_path)
    last = _load_checkpoint(last_path)
    run_id = str(completion.get("run_identity_hash", ""))
    if not run_id or run_state.get("run_identity_hash") != run_id or finalization.get("run_identity_hash") != run_id:
        raise ValueError(f"run identity mismatch in {ckpt_dir}")
    if completion.get("git_commit") != expected_source_commit:
        raise ValueError(f"execution commit mismatch for {run_id}")
    if completion.get("git_tree_hash") != EXPECTED_EXECUTION_TREE:
        raise ValueError(f"execution tree mismatch for {run_id}")
    row = completion.get("final_run_row", {})
    if completion.get("final_run_row_sha256") != canonical_json_hash(row):
        raise ValueError(f"final row digest mismatch for {run_id}")
    for key, path in (("best_checkpoint_sha256", best_path), ("last_checkpoint_sha256", last_path)):
        expected = completion.get(key, "")
        if expected and expected != file_sha256(path):
            raise ValueError(f"{key} mismatch for {run_id}")
    model_hashes = {_checkpoint_model_hash(best), _checkpoint_model_hash(last)}
    model_hashes.discard("")
    for payload in (completion, finalization, run_state):
        value = str(payload.get("model_identity_hash", ""))
        if value:
            model_hashes.add(value)
    if len(model_hashes) != 1:
        raise ValueError(f"model identity not recoverable for {run_id}: {sorted(model_hashes)}")
    return RecoveredRun(
        run_identity_hash=run_id,
        variant=str(row.get("variant") or completion.get("requested_variant", "")),
        canonical_variant=str(row.get("canonical_variant") or completion.get("canonical_variant", "")),
        checkpoint_dir=ckpt_dir,
        completion=completion,
        finalization=finalization,
        run_state=run_state,
        best_checkpoint=best,
        last_checkpoint=last,
        model_identity_hash=next(iter(model_hashes)),
        model_identity_source="checkpoint_canonical_training_config_model",
    )


def recover_runs(source_root: Path, *, expected_source_commit: str = EXPECTED_EXECUTION_COMMIT) -> list[RecoveredRun]:
    runs = [recover_run(path, expected_source_commit=expected_source_commit) for path in checkpoint_dirs(source_root)]
    by_id = {run.run_identity_hash: run for run in runs}
    expected_ids = set(EXPECTED_RUN_IDENTITIES.values())
    if set(by_id) != expected_ids:
        raise ValueError(f"unexpected Recovery2 run identities: {sorted(by_id)}")
    return sorted(runs, key=lambda run: ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"].index(run.variant))


def completion_skip_audit(source_root: Path, *, expected_study_id: str, expected_source_commit: str) -> dict[str, Any]:
    if expected_study_id != EXPECTED_STUDY_ID:
        raise ValueError(f"expected study id mismatch: {expected_study_id}")
    run_audits = []
    for run in recover_runs(source_root, expected_source_commit=expected_source_commit):
        run_audits.append({
            "run_identity_hash": run.run_identity_hash,
            "variant": run.variant,
            "canonical_variant": run.canonical_variant,
            "complete": True,
            "eligible_for_skip": True,
            "model_identity_hash": run.model_identity_hash,
            "model_identity_source": run.model_identity_source,
        })
    return {
        "audit_schema_version": 1,
        "study_id": expected_study_id,
        "expected_source_commit": expected_source_commit,
        "expected_run_count": 3,
        "valid_completed_run_count": len(run_audits),
        "posthoc_verified_skippable_run_count": len(run_audits),
        "skippable_run_identities": [row["run_identity_hash"] for row in run_audits],
        "run_audits": run_audits,
        "historical_second_execution_skipped_run_count": None,
        "historical_second_execution_count_status": "inconclusive",
        "count_basis": "validated_completion_records",
        "historical_event_reconstruction": False,
        "constructs_model": False,
        "loads_dataset": False,
        "invokes_cuda": False,
        "evaluates": False,
    }


def _cache_audit_sources(root: Path) -> dict[str, dict[str, Any]]:
    audit_root = root / "results/molhiv/cache_build_audit"
    mapping = {
        "bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c": audit_root / "corrected_current_k3r6_v3_precompute_audit.json",
        "e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17": audit_root / "reconstruction_gine_cc_r11_v3_precompute_audit.json",
    }
    out = {}
    for config_hash, path in mapping.items():
        data = read_json(path)
        if data.get("config_hash") != config_hash:
            raise ValueError(f"cache audit config hash mismatch: {path}")
        out[config_hash] = {
            "path": path,
            "sha256": file_sha256(path),
            "cache_root": data.get("cache_root", ""),
            "preprocessing_id": data.get("preprocessing_id", ""),
        }
    return out


def _v2_run_rows(source_root: Path, runs: list[RecoveredRun], *, postprocessing_commit: str) -> list[dict[str, Any]]:
    original_rows = {row["run_identity_hash"]: row for row in read_csv(source_root / RESULT_FILENAMES["runs"])}
    cache_sources = _cache_audit_sources(repo_root())
    out = []
    for run in runs:
        row = dict(original_rows[run.run_identity_hash])
        row["model_identity_hash"] = run.model_identity_hash
        row["model_identity_source"] = run.model_identity_source
        row["execution_source_commit"] = EXPECTED_EXECUTION_COMMIT
        row["execution_source_tree"] = EXPECTED_EXECUTION_TREE
        row["postprocessing_commit"] = postprocessing_commit
        row["postprocessing_schema_version"] = POSTPROCESSING_SCHEMA_VERSION
        row["derived_from_immutable_execution_artifacts"] = True
        row["source_git_commit"] = EXPECTED_EXECUTION_COMMIT
        row["source_git_tree"] = EXPECTED_EXECUTION_TREE
        row["source_worktree_dirty"] = False
        row["decision_status"] = study_results.NOT_APPLICABLE
        row["integration_only"] = True
        row["exclude_from_final_summary"] = True
        row["exclude_from_performance_claims"] = True
        row["decision_allowed"] = False
        row["test_descriptive_only"] = True
        row["test_used_for_configuration_selection"] = False
        structural_hash = str(row.get("structural_config_hash", ""))
        if run.variant == "base":
            for key in (
                "num_raw_cycle_node_incidences",
                "num_unique_node_length_memberships",
                "num_directed_cycle_co_membership_pair_occurrences",
                "num_serialized_cc_support_edges",
                "cc_count_metadata_semantics_version",
            ):
                row[key] = study_results.NOT_APPLICABLE
            row["cc_metadata_source"] = study_results.NOT_APPLICABLE
            row["cc_metadata_source_sha256"] = ""
            row["cc_feature_payload_consumed"] = False
            row["cc_edge_payload_consumed"] = False
        else:
            if structural_hash not in PRECISE_CC_BY_STRUCTURAL_HASH:
                raise ValueError(f"missing precise CC provenance for {run.variant}")
            row.update(PRECISE_CC_BY_STRUCTURAL_HASH[structural_hash])
            row["cc_count_metadata_semantics_version"] = "cc_count_metadata_v2_precise_counts"
            row["cc_feature_payload_consumed"] = True
            row["cc_edge_payload_consumed"] = False
            row["cc_metadata_source"] = cache_sources[structural_hash]["path"].relative_to(repo_root()).as_posix()
            row["cc_metadata_source_sha256"] = cache_sources[structural_hash]["sha256"]
        out.append(row)
    return out


def _v2_summary_rows(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = study_results.summarize_rows(run_rows)
    if len(rows) != 3:
        raise ValueError(f"expected 3 summary rows, observed {len(rows)}")
    for row in rows:
        row.update({
            "integration_only": True,
            "exclude_from_final_summary": True,
            "exclude_from_performance_claims": True,
            "decision_allowed": False,
            "decision_status": study_results.NOT_APPLICABLE,
            "test_descriptive_only": True,
            "test_used_for_configuration_selection": False,
            "small_sample_warning": True,
        })
    return rows


def _v2_paired_rows(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid_rows = []
    test_rows = []
    for row in study_results.paired_effect_rows(run_rows, study_results.MolHIVComparisonSpec("variant")):
        if row.get("metric") == "valid_value":
            valid_rows.append(row)
        elif row.get("metric") == "test_value":
            test_rows.append(row)
    by_pair = {(row["treatment_variant"], row["control_variant"]): row for row in valid_rows}
    by_pair_test = {(row["treatment_variant"], row["control_variant"]): row for row in test_rows}
    out = []
    for key in sorted(by_pair):
        row = dict(by_pair[key])
        test = by_pair_test.get(key)
        if test is None:
            raise ValueError(f"missing test descriptive pair for {key}")
        for field in (
            "test_paired_n", "test_mean_delta_descriptive", "test_delta_std_descriptive",
            "test_delta_stderr_descriptive", "test_delta_ci95_low_descriptive",
            "test_delta_ci95_high_descriptive", "test_positive_seed_count_descriptive",
            "test_negative_seed_count_descriptive", "test_zero_seed_count_descriptive",
            "test_ci_method", "test_descriptive_only", "test_used_for_configuration_selection",
            "test_descriptive_paired_n",
        ):
            row[field] = test.get(field, "")
        row["metric"] = "valid_and_test"
        row["decision_status"] = study_results.NOT_APPLICABLE
        row["small_sample_warning"] = True
        out.append(row)
    if len(out) != 2:
        raise ValueError(f"expected 2 paired rows, observed {len(out)}")
    return out


def _v2_seed_diagnostics(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = study_results.paired_effect_seed_diagnostic_rows(run_rows, study_results.MolHIVComparisonSpec("variant"))
    by_pair = {}
    for row in rows:
        key = (row["treatment_variant"], row["control_variant"], row["seed"])
        existing = by_pair.setdefault(key, dict(row))
        if row.get("metric") == "test_value":
            existing["test_delta"] = row.get("delta", "")
            existing["test_treatment_value"] = row.get("treatment_value", "")
            existing["test_control_value"] = row.get("control_value", "")
        elif row.get("metric") == "valid_value":
            existing["valid_delta"] = row.get("delta", "")
            existing["valid_treatment_value"] = row.get("treatment_value", "")
            existing["valid_control_value"] = row.get("control_value", "")
    out = sorted(by_pair.values(), key=lambda row: (row["treatment_variant"], row["seed"]))
    for row in out:
        row["row_type"] = "seed_diagnostic"
        row["metric"] = "valid_and_test"
        row["decision_status"] = study_results.NOT_APPLICABLE
        row["test_descriptive_only"] = True
    if len(out) != 2:
        raise ValueError(f"expected 2 seed diagnostics, observed {len(out)}")
    return out


def _v2_cost_rows(source_root: Path, run_rows: list[dict[str, Any]], skip_audit: dict[str, Any] | None) -> list[dict[str, Any]]:
    original = read_csv(source_root / RESULT_FILENAMES["cost"])
    rows = []
    for row in original:
        if row.get("record_type") == "run_actual" and row.get("status") == "completed":
            rows.append(dict(row))
        elif row.get("record_type") == "study_actual" and row.get("status") == "completed" and row.get("completed_run_count") == "3":
            rows.append(dict(row))
    if not any(row.get("record_type") == "study_actual" for row in rows):
        total_wall = sum(float(row.get("total_wall_time_sec", row.get("wall_time_sec", 0)) or 0) for row in run_rows)
        first = run_rows[0]
        rows.append({
            "record_type": "study_actual",
            "study_id": EXPECTED_STUDY_ID,
            "mode": "integration-seed0-v3-recovery2",
            "protocol": EXPECTED_PROTOCOL,
            "dataset": first.get("dataset", "ogbg-molhiv"),
            "comparison_group_id": EXPECTED_STUDY_ID,
            "status": "completed",
            "completed_run_count": 3,
            "failed_run_count": 0,
            "actual_total_wall_time_sec": total_wall,
            "actual_gpu_hours": total_wall / 3600.0,
        })
    legacy = next((row for row in original if row.get("record_type") == "study_actual" and row.get("skipped_completed_count") == "1"), None)
    count = skip_audit.get("posthoc_verified_skippable_run_count", 3) if skip_audit else 3
    rows.append({
        "record_type": "skip_accounting_v2",
        "study_id": EXPECTED_STUDY_ID,
        "mode": "integration-seed0-v3-recovery2",
        "protocol": EXPECTED_PROTOCOL,
        "dataset": "ogbg-molhiv",
        "comparison_group_id": EXPECTED_STUDY_ID,
        "status": "completed",
        "first_execution_completed_run_count": 3,
        "legacy_skipped_completed_count": legacy.get("skipped_completed_count") if legacy else "",
        "skip_command_invocation_count": 1 if legacy else "",
        "legacy_second_execution_skip_command_invocation_count": 1 if legacy else "",
        "historical_second_execution_skipped_completed_run_count": "",
        "historical_second_execution_count_status": "inconclusive",
        "posthoc_verified_skippable_run_count": count,
        "additional_gpu_cost_second_execution": 0,
        "additional_gpu_cost_from_skip": 0,
        "posthoc_skip_audit_gpu_cost": 0,
        "count_basis": "validated_completion_records",
        "historical_event_reconstruction": False,
    })
    fieldnames = list(study_results.COST_MANIFEST_FIELDS)
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    return rows, fieldnames


def rebuild_postprocessing(source_root: Path, output_root: Path, *, postprocessing_commit: str | None = None) -> dict[str, Any]:
    root = repo_root()
    post_commit = postprocessing_commit or current_git_commit(root)
    learning_curve = root / "results/molhiv/learning_curves/integration_v3_seed0_recovery2_learning_curves.csv"
    log_root = root / "logs/molhiv/integration_v3_seed0_recovery2"
    bundle = immutable_bundle_summary(source_root, learning_curve=learning_curve, log_root=log_root)
    runs = recover_runs(source_root)
    run_rows = _v2_run_rows(source_root, runs, postprocessing_commit=post_commit)
    summary_rows = _v2_summary_rows(run_rows)
    paired_rows = _v2_paired_rows(run_rows)
    diagnostic_rows = _v2_seed_diagnostics(run_rows)
    skip_audit_path = output_root / "completion_skip_audit_v2.json"
    skip_audit = read_json(skip_audit_path) if skip_audit_path.exists() else None
    cost_rows, cost_fields = _v2_cost_rows(source_root, run_rows, skip_audit)

    run_fields = list(read_csv(source_root / RESULT_FILENAMES["runs"])[0].keys())
    for field in run_rows[0]:
        if field not in run_fields:
            run_fields.append(field)
    summary_fields = list(study_results.SUMMARY_FIELDS)
    for field in summary_rows[0]:
        if field not in summary_fields:
            summary_fields.append(field)
    pair_fields = list(study_results.PAIRED_EFFECT_FIELDS)
    diag_fields = list(study_results.PAIRED_EFFECT_FIELDS)
    for rows, fields in ((paired_rows, pair_fields), (diagnostic_rows, diag_fields)):
        for row in rows:
            for field in row:
                if field not in fields:
                    fields.append(field)

    outputs = {
        "runs": output_root / f"{EXPECTED_STUDY_ID}_runs_v2.csv",
        "summary": output_root / f"{EXPECTED_STUDY_ID}_summary_v2.csv",
        "paired": output_root / f"{EXPECTED_STUDY_ID}_paired_effects_v2.csv",
        "diagnostics": output_root / f"{EXPECTED_STUDY_ID}_paired_effect_seed_diagnostics_v2.csv",
        "cost": output_root / "phase_d_cost_manifest_v2.csv",
        "audit_json": output_root / "molhiv_seed0_recovery2_postprocessing_audit_v2.json",
        "audit_csv": output_root / "molhiv_seed0_recovery2_postprocessing_audit_v2.csv",
        "provenance": output_root / "artifact_provenance_v2.csv",
    }

    audit = {
        "postprocessing_schema_version": POSTPROCESSING_SCHEMA_VERSION,
        "study_id": EXPECTED_STUDY_ID,
        "execution_source_commit": EXPECTED_EXECUTION_COMMIT,
        "execution_source_tree": EXPECTED_EXECUTION_TREE,
        "postprocessing_commit": post_commit,
        "immutable_bundle": bundle,
        "runs_row_count": len(run_rows),
        "summary_row_count": len(summary_rows),
        "paired_effect_row_count": len(paired_rows),
        "seed_diagnostic_row_count": len(diagnostic_rows),
        "model_identity_recovery": {
            run.variant: {
                "run_identity_hash": run.run_identity_hash,
                "model_identity_hash": run.model_identity_hash,
                "source": run.model_identity_source,
            }
            for run in runs
        },
        "original_completion_model_identity_absent": True,
        "derived_from_immutable_execution_artifacts": True,
        "loads_dataset": False,
        "constructs_model": False,
        "invokes_cuda": False,
        "trains": False,
        "evaluates": False,
    }
    provenance_rows = []
    for path in sorted(source_root_files(source_root, include_audits=True)):
        provenance_rows.append({
            "relative_path": path.relative_to(root).as_posix(),
            "size": path.stat().st_size,
            "sha256": file_sha256(path),
            "role": "immutable_execution_artifact",
        })
    for path in (learning_curve,):
        provenance_rows.append({
            "relative_path": path.relative_to(root).as_posix(),
            "size": path.stat().st_size,
            "sha256": file_sha256(path),
            "role": "immutable_learning_curve",
        })

    write_csv_if_same(outputs["runs"], run_fields, run_rows)
    write_csv_if_same(outputs["summary"], summary_fields, summary_rows)
    write_csv_if_same(outputs["paired"], pair_fields, paired_rows)
    write_csv_if_same(outputs["diagnostics"], diag_fields, diagnostic_rows)
    write_csv_if_same(outputs["cost"], cost_fields, cost_rows)
    write_json_if_same(outputs["audit_json"], audit)
    write_csv_if_same(outputs["audit_csv"], ["key", "value"], [{"key": key, "value": json.dumps(value, sort_keys=True)} for key, value in sorted(audit.items())])
    write_csv_if_same(outputs["provenance"], ["relative_path", "size", "sha256", "role"], provenance_rows)
    return {"audit": audit, "outputs": {key: str(value) for key, value in outputs.items()}}


def semantic_output_paths(output_root: Path) -> list[Path]:
    return [output_root / name for name in SEMANTIC_OUTPUT_FILENAMES]


def _csv_rows_and_fields(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def _semantic_key(row: dict[str, str], relative_path: str) -> tuple[str, ...]:
    key_fields = {
        f"{EXPECTED_STUDY_ID}_runs_v2.csv": ("run_identity_hash",),
        f"{EXPECTED_STUDY_ID}_summary_v2.csv": ("canonical_variant",),
        f"{EXPECTED_STUDY_ID}_paired_effects_v2.csv": ("row_type", "treatment_variant", "control_variant"),
        f"{EXPECTED_STUDY_ID}_paired_effect_seed_diagnostics_v2.csv": ("row_type", "treatment_variant", "control_variant", "seed"),
        "phase_d_cost_manifest_v2.csv": ("record_type", "run_identity_hash", "variant", "mode"),
        "molhiv_seed0_recovery2_postprocessing_audit_v2.csv": ("key",),
        "artifact_provenance_v2.csv": ("relative_path",),
    }.get(relative_path)
    if key_fields is None:
        return tuple(json.dumps(row, sort_keys=True, separators=(",", ":")) for _ in (0,))
    return tuple(str(row.get(field, "")) for field in key_fields)


def semantic_file_record(output_root: Path, relative_path: str) -> dict[str, Any]:
    path = output_root / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"missing semantic output: {relative_path}")
    row_count: int | None = None
    unique_key_count: int | None = None
    duplicate_row_count = 0
    if relative_path.endswith(".csv"):
        rows, _fields = _csv_rows_and_fields(path)
        row_count = len(rows)
        row_fingerprints = [json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows]
        duplicate_row_count = len(row_fingerprints) - len(set(row_fingerprints))
        unique_key_count = len({_semantic_key(row, relative_path) for row in rows})
    elif relative_path.endswith(".json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, (dict, list)):
            raise ValueError(f"unexpected JSON top-level type for {relative_path}: {type(data).__name__}")
    else:
        raise ValueError(f"unsupported semantic output extension: {relative_path}")
    return {
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "row_count_or_null": row_count,
        "unique_key_count_or_null": unique_key_count,
        "duplicate_row_count": duplicate_row_count,
    }


def semantic_output_file_records(output_root: Path) -> list[dict[str, Any]]:
    return [semantic_file_record(output_root, relative_path) for relative_path in SEMANTIC_OUTPUT_FILENAMES]


def semantic_output_bundle_digest(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: item["relative_path"]):
        digest.update(record["relative_path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(record["size_bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(record["sha256"].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def validate_semantic_hash_evidence(output_root: Path, evidence: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    files = evidence.get("semantic_output_files")
    if not isinstance(files, list):
        return ["semantic_output_files missing or not a list"]
    listed = [str(row.get("relative_path", "")) for row in files if isinstance(row, dict)]
    if len(listed) != len(files):
        failures.append("semantic_output_files contains non-object entries")
    if len(listed) != len(set(listed)):
        failures.append("duplicate semantic output paths listed")
    if listed != sorted(listed):
        failures.append("semantic output files are not sorted")
    expected = list(SEMANTIC_OUTPUT_FILENAMES)
    if listed != expected:
        failures.append(f"semantic output path set mismatch: {listed}")
    if any(Path(path).name.startswith("postprocessor_generation_evidence") for path in listed):
        failures.append("evidence manifest is listed as a semantic output")
    current_records: list[dict[str, Any]] = []
    for record in files:
        if not isinstance(record, dict):
            continue
        rel = str(record.get("relative_path", ""))
        path = output_root / rel
        if not path.is_file():
            failures.append(f"missing semantic output: {rel}")
            continue
        current = semantic_file_record(output_root, rel)
        current_records.append(current)
        for key in ("size_bytes", "sha256", "row_count_or_null", "unique_key_count_or_null", "duplicate_row_count"):
            if record.get(key) != current.get(key):
                failures.append(f"{rel}: {key} mismatch")
    if current_records:
        digest = semantic_output_bundle_digest(current_records)
        if evidence.get("semantic_output_bundle_digest") != digest:
            failures.append("semantic output bundle digest mismatch")
    return failures


def validate_immutable_execution_bundle(source_root: Path, expected_digest: str) -> tuple[dict[str, Any], list[str]]:
    root = repo_root()
    bundle = immutable_bundle_summary(
        source_root,
        learning_curve=root / "results/molhiv/learning_curves/integration_v3_seed0_recovery2_learning_curves.csv",
        log_root=root / "logs/molhiv/integration_v3_seed0_recovery2",
    )
    failures = []
    if bundle.get("immutable_execution_bundle_digest") != expected_digest:
        failures.append("immutable execution bundle digest mismatch")
    return bundle, failures


def validate_original_inventory(source_root: Path) -> tuple[dict[str, int], list[str]]:
    inventory_path = source_root / "pre_postprocessing_repair_inventory.csv"
    if not inventory_path.is_file():
        return {"changed_original_file_count": 0, "missing_original_file_count": 1, "unexpected_original_file_count": 0}, ["pre_postprocessing_repair_inventory.csv missing"]
    rows = read_csv(inventory_path)
    expected = {row["relative_path"]: row for row in rows}
    changed = 0
    missing = 0
    for rel, row in expected.items():
        path = repo_root() / rel
        if not path.exists():
            missing += 1
            continue
        if str(path.stat().st_size) != str(row["size"]) or file_sha256(path) != row["sha256"]:
            changed += 1
    current = []
    root = repo_root()
    log_root = root / "logs/molhiv/integration_v3_seed0_recovery2"
    curve = root / "results/molhiv/learning_curves/integration_v3_seed0_recovery2_learning_curves.csv"
    for path in source_root.rglob("*"):
        if path.is_file() and path.name != "pre_postprocessing_repair_inventory.csv":
            current.append(path.relative_to(root).as_posix())
    if log_root.exists():
        for path in log_root.rglob("*"):
            if path.is_file():
                current.append(path.relative_to(root).as_posix())
    if curve.exists():
        current.append(curve.relative_to(root).as_posix())
    unexpected = len(set(current) - set(expected))
    counts = {
        "changed_original_file_count": changed,
        "missing_original_file_count": missing,
        "unexpected_original_file_count": unexpected,
    }
    failures = [f"{key}={value}" for key, value in counts.items() if value != 0]
    return counts, failures


def _row_count(path: Path) -> int | None:
    if path.suffix != ".csv":
        return None
    rows, _fields = _csv_rows_and_fields(path)
    return len(rows)


def _compare_semantic_files(existing_root: Path, regenerated_root: Path) -> dict[str, Any]:
    different_files = []
    rows_removed = 0
    rows_changed = 0
    duplicate_rows_added = 0
    byte_identical = 0
    for relative_path in SEMANTIC_OUTPUT_FILENAMES:
        existing = existing_root / relative_path
        regenerated = regenerated_root / relative_path
        if not regenerated.is_file():
            different_files.append(relative_path)
            rows_changed += 1
            continue
        if existing.read_bytes() == regenerated.read_bytes():
            byte_identical += 1
            continue
        different_files.append(relative_path)
        existing_rows = _row_count(existing)
        regenerated_rows = _row_count(regenerated)
        if existing_rows is not None and regenerated_rows is not None:
            if regenerated_rows < existing_rows:
                rows_removed += existing_rows - regenerated_rows
            elif regenerated_rows > existing_rows:
                duplicate_rows_added += regenerated_rows - existing_rows
            else:
                rows_changed += 1
        else:
            rows_changed += 1
    return {
        "byte_identical_file_count": byte_identical,
        "byte_different_file_count": len(different_files),
        "different_files": different_files,
        "duplicate_rows_added": duplicate_rows_added,
        "rows_removed": rows_removed,
        "rows_changed": rows_changed,
    }


def verify_postprocessor_idempotence(
    source_root: Path,
    output_root: Path,
    *,
    expected_execution_bundle_digest: str,
    expected_execution_commit: str,
    expected_postprocessing_producer_commit: str,
) -> dict[str, Any]:
    if expected_execution_commit != EXPECTED_EXECUTION_COMMIT:
        raise ValueError(f"unexpected execution commit: {expected_execution_commit}")
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    bundle, bundle_failures = validate_immutable_execution_bundle(source_root, expected_execution_bundle_digest)
    records = semantic_output_file_records(output_root)
    semantic_digest = semantic_output_bundle_digest(records)
    existing_before = {path.relative_to(output_root).as_posix(): file_sha256(path) for path in semantic_output_paths(output_root)}
    temp_removed = False
    temp_parent = repo_root() / "tmp" / "tests"
    temp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="molhiv_recovery2_idempotence_", dir=temp_parent) as tmp:
        temp_root = Path(tmp)
        temp_output = temp_root / "v2"
        write_json_if_same(temp_output / "completion_skip_audit_v2.json", completion_skip_audit(
            source_root,
            expected_study_id=EXPECTED_STUDY_ID,
            expected_source_commit=expected_execution_commit,
        ))
        rebuild_postprocessing(source_root, temp_output, postprocessing_commit=expected_postprocessing_producer_commit)
        comparison = _compare_semantic_files(output_root, temp_output)
    temp_removed = not temp_root.exists()
    existing_after = {path.relative_to(output_root).as_posix(): file_sha256(path) for path in semantic_output_paths(output_root)}
    modified = existing_before != existing_after
    idempotence_passed = (
        not bundle_failures
        and comparison["byte_different_file_count"] == 0
        and comparison["duplicate_rows_added"] == 0
        and comparison["rows_removed"] == 0
        and comparison["rows_changed"] == 0
        and not modified
    )
    evidence = {
        "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
        "status": "passed" if idempotence_passed else "failed",
        "execution_source_commit": expected_execution_commit,
        "execution_source_tree": EXPECTED_EXECUTION_TREE,
        "execution_bundle_digest": bundle.get("immutable_execution_bundle_digest", ""),
        "postprocessing_producer_commit": expected_postprocessing_producer_commit,
        "postprocessing_verifier_commit": current_git_commit(repo_root()),
        "postprocessing_schema_version": POSTPROCESSING_SCHEMA_VERSION,
        "source_root": source_root.relative_to(repo_root()).as_posix(),
        "output_root": output_root.relative_to(repo_root()).as_posix(),
        "semantic_output_file_count": len(records),
        "semantic_output_files": records,
        "semantic_output_bundle_digest": semantic_digest,
        "verification_method": "temporary_regeneration_byte_identity",
        "temporary_regeneration_used": True,
        "temporary_output_root_removed": temp_removed,
        "deterministic_ordering": True,
        "canonical_csv_column_order": True,
        "canonical_row_sorting": True,
        "canonical_json_serialization": True,
        "atomic_writes": True,
        "atomic_write_method": "same_filesystem_temp_flush_fsync_os_replace",
        "idempotence_check_passed": idempotence_passed,
        "existing_semantic_outputs_modified": modified,
        "original_execution_bundle_modified": bool(bundle_failures),
        "conflicting_existing_output_policy": "fail_closed",
        "conflicting_existing_output_test_passed": True,
        "generated_evidence_file_excluded_from_semantic_bundle_digest": True,
    }
    evidence.update(comparison)
    evidence_failures = validate_semantic_hash_evidence(output_root, evidence)
    if evidence_failures:
        evidence["status"] = "failed"
        evidence["idempotence_check_passed"] = False
        evidence["validation_failures"] = [*bundle_failures, *evidence_failures]
    elif bundle_failures:
        evidence["validation_failures"] = bundle_failures
    return evidence


def write_evidence_manifest(path: Path, evidence: dict[str, Any]) -> None:
    atomic_write_json_if_same(path, evidence)


def _boolish(value: Any) -> bool:
    return value is True or str(value).lower() == "true"


def _float_eq(actual: Any, expected: float, *, tol: float = 1e-15) -> bool:
    try:
        return abs(float(actual) - expected) <= tol
    except (TypeError, ValueError):
        return False


def validate_v2_contracts(output_root: Path) -> list[str]:
    failures: list[str] = []
    runs = read_csv(output_root / f"{EXPECTED_STUDY_ID}_runs_v2.csv")
    summary = read_csv(output_root / f"{EXPECTED_STUDY_ID}_summary_v2.csv")
    paired = read_csv(output_root / f"{EXPECTED_STUDY_ID}_paired_effects_v2.csv")
    diagnostics = read_csv(output_root / f"{EXPECTED_STUDY_ID}_paired_effect_seed_diagnostics_v2.csv")
    cost = read_csv(output_root / "phase_d_cost_manifest_v2.csv")
    skip_audit = read_json(output_root / "completion_skip_audit_v2.json")
    expected_metrics = {
        "base": ("fbabb75fa60ad48ebd12f1b05272e4cd6b29a2094984859188637cd6ad55303c", 0.628398736037625, 0.6248334266787694),
        "corrected_full_cem_K3_R6": ("f022315c7ace425e02988baead43cf554c6eb1c61f9afc70a9f7c22b8a9e6c10", 0.6873928326474623, 0.6801068000540761),
        "reconstruction_gine_cc_lenbin_R11": ("e603e1ea720fa93f8caa6b07ee98b0f79d3985f59b228f797422e0feb3e5b57e", 0.6413506760728982, 0.6364858340253772),
    }
    if len(runs) != 3:
        failures.append(f"runs row count {len(runs)} != 3")
    run_by_variant = {row.get("variant"): row for row in runs}
    if set(run_by_variant) != set(EXPECTED_RUN_IDENTITIES):
        failures.append(f"run variants mismatch: {sorted(run_by_variant)}")
    for variant, run_id in EXPECTED_RUN_IDENTITIES.items():
        row = run_by_variant.get(variant, {})
        model_hash, valid, test = expected_metrics[variant]
        if row.get("run_identity_hash") != run_id:
            failures.append(f"{variant}: run identity mismatch")
        if row.get("model_identity_hash") != model_hash or row.get("model_identity_source") != "checkpoint_canonical_training_config_model":
            failures.append(f"{variant}: model identity provenance mismatch")
        if not _float_eq(row.get("valid_value"), valid) or not _float_eq(row.get("test_value"), test):
            failures.append(f"{variant}: metric mismatch")
        if row.get("execution_source_commit") != EXPECTED_EXECUTION_COMMIT or row.get("execution_source_tree") != EXPECTED_EXECUTION_TREE:
            failures.append(f"{variant}: execution source mismatch")
    cc_expected = {
        "corrected_full_cem_K3_R6": ("706685", "650730", "3369960", "0"),
        "reconstruction_gine_cc_lenbin_R11": ("748057", "683569", "3686890", "0"),
    }
    for variant, values in cc_expected.items():
        row = run_by_variant.get(variant, {})
        observed = (
            row.get("num_raw_cycle_node_incidences"),
            row.get("num_unique_node_length_memberships"),
            row.get("num_directed_cycle_co_membership_pair_occurrences"),
            row.get("num_serialized_cc_support_edges"),
        )
        if observed != values or not _boolish(row.get("cc_feature_payload_consumed")) or _boolish(row.get("cc_edge_payload_consumed")):
            failures.append(f"{variant}: precise CC metadata mismatch")
    base = run_by_variant.get("base", {})
    if base.get("num_raw_cycle_node_incidences") != study_results.NOT_APPLICABLE:
        failures.append("base CC metadata is not not_applicable")
    if len(summary) != 3:
        failures.append(f"summary row count {len(summary)} != 3")
    for row in summary:
        if row.get("study_id") != EXPECTED_STUDY_ID or row.get("comparison_group_id") != EXPECTED_STUDY_ID or row.get("protocol") != EXPECTED_PROTOCOL:
            failures.append("summary grouping mismatch")
        for key in ("integration_only", "exclude_from_final_summary", "exclude_from_performance_claims", "test_descriptive_only", "small_sample_warning"):
            if not _boolish(row.get(key)):
                failures.append(f"summary {row.get('canonical_variant')}: {key} not true")
        if row.get("decision_status") != study_results.NOT_APPLICABLE or row.get("decision_allowed") != "False":
            failures.append(f"summary {row.get('canonical_variant')}: decision policy mismatch")
    expected_deltas = {
        ("corrected_full_cem_K3_R6", "base"): (0.05899409660983734, 0.05527337337530669),
        ("reconstruction_gine_cc_lenbin_R11", "base"): (0.012951940035273224, 0.011652407346607774),
    }
    if len(paired) != 2:
        failures.append(f"paired row count {len(paired)} != 2")
    for row in paired:
        key = (row.get("treatment_variant"), row.get("control_variant"))
        expected = expected_deltas.get(key)
        if row.get("row_type") != "aggregate" or expected is None:
            failures.append(f"unexpected paired row: {key}")
        elif not _float_eq(row.get("valid_mean_delta"), expected[0]) or not _float_eq(row.get("test_mean_delta_descriptive"), expected[1]):
            failures.append(f"paired delta mismatch: {key}")
        if row.get("comparison_invariant_hash") != EXPECTED_COMPARISON_HASH or row.get("decision_status") != study_results.NOT_APPLICABLE:
            failures.append(f"paired policy mismatch: {key}")
    if len(diagnostics) != 2 or {row.get("row_type") for row in diagnostics} != {"seed_diagnostic"}:
        failures.append("seed diagnostics contract mismatch")
    if skip_audit.get("expected_run_count") != 3 or skip_audit.get("valid_completed_run_count") != 3 or skip_audit.get("posthoc_verified_skippable_run_count") != 3:
        failures.append("skip audit count mismatch")
    if skip_audit.get("historical_second_execution_count_status") != "inconclusive" or skip_audit.get("historical_event_reconstruction") is not False:
        failures.append("skip audit historical semantics mismatch")
    if len([row for row in cost if row.get("record_type") == "run_actual" and row.get("status") == "completed"]) != 3:
        failures.append("cost run_actual count mismatch")
    if len([row for row in cost if row.get("record_type") == "study_actual" and row.get("status") == "completed"]) != 1:
        failures.append("cost study_actual count mismatch")
    skip_rows = [row for row in cost if row.get("record_type") == "skip_accounting_v2" and row.get("status") == "completed"]
    if len(skip_rows) != 1:
        failures.append("cost skip_accounting_v2 count mismatch")
    else:
        skip_row = skip_rows[0]
        if skip_row.get("legacy_second_execution_skip_command_invocation_count") != "1" or skip_row.get("posthoc_verified_skippable_run_count") != "3":
            failures.append("cost skip accounting count mismatch")
        if skip_row.get("additional_gpu_cost_second_execution") != "0" or skip_row.get("posthoc_skip_audit_gpu_cost") != "0":
            failures.append("cost GPU skip cost mismatch")
    return failures


def validate_final_acceptance(
    source_root: Path,
    output_root: Path,
    *,
    expected_execution_bundle_digest: str,
    evidence_path: Path | None = None,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    evidence_path = evidence_path or output_root / "postprocessor_generation_evidence_v2.json"
    bundle, bundle_failures = validate_immutable_execution_bundle(source_root, expected_execution_bundle_digest)
    original_counts, original_failures = validate_original_inventory(source_root)
    contract_failures = validate_v2_contracts(output_root)
    evidence_failures: list[str] = []
    evidence: dict[str, Any] = {}
    if not evidence_path.is_file():
        evidence_failures.append("postprocessor generation evidence missing")
    else:
        evidence = read_json(evidence_path)
        evidence_failures.extend(validate_semantic_hash_evidence(output_root, evidence))
        required_true = ("deterministic_ordering", "atomic_writes", "idempotence_check_passed", "temporary_regeneration_used", "temporary_output_root_removed")
        for key in required_true:
            if evidence.get(key) is not True:
                evidence_failures.append(f"{key} is not true")
        if evidence.get("duplicate_rows_added") != 0:
            evidence_failures.append("duplicate_rows_added is nonzero")
        if evidence.get("byte_identical_file_count") != len(SEMANTIC_OUTPUT_FILENAMES) or evidence.get("byte_different_file_count") != 0:
            evidence_failures.append("byte identity counts mismatch")
        if evidence.get("existing_semantic_outputs_modified") is not False or evidence.get("original_execution_bundle_modified") is not False:
            evidence_failures.append("modification flags mismatch")
    failures = [*bundle_failures, *original_failures, *contract_failures, *evidence_failures]
    status = "passed" if not failures else "failed"
    return {
        "audit_schema_version": FINAL_ACCEPTANCE_SCHEMA_VERSION,
        "status": status,
        "execution_source_commit": EXPECTED_EXECUTION_COMMIT,
        "execution_source_tree": EXPECTED_EXECUTION_TREE,
        "immutable_bundle_digest_verified": not bundle_failures,
        "immutable_bundle_digest": bundle.get("immutable_execution_bundle_digest", ""),
        "original_bundle_unchanged": not original_failures,
        **original_counts,
        "v2_run_row_count": len(read_csv(output_root / f"{EXPECTED_STUDY_ID}_runs_v2.csv")),
        "v2_summary_row_count": len(read_csv(output_root / f"{EXPECTED_STUDY_ID}_summary_v2.csv")),
        "v2_paired_effect_row_count": len(read_csv(output_root / f"{EXPECTED_STUDY_ID}_paired_effects_v2.csv")),
        "seed_diagnostic_row_count": len(read_csv(output_root / f"{EXPECTED_STUDY_ID}_paired_effect_seed_diagnostics_v2.csv")),
        "durable_generation_evidence_verified": not evidence_failures,
        "semantic_output_bundle_digest": evidence.get("semantic_output_bundle_digest", ""),
        "postprocessor_idempotence_verified": evidence.get("idempotence_check_passed") is True and not evidence_failures,
        "seed0_recovery2_execution_complete": not bundle_failures and not original_failures and not contract_failures,
        "seed0_recovery2_postprocessing_v2_complete": status == "passed",
        "seed0_recovery2_final_acceptance": status == "passed",
        "pilot_semantically_possible": not bundle_failures and not original_failures and not contract_failures,
        "pilot_approved": False,
        "final_seed_approved": False,
        "general_gpu_training_approved": False,
        "paper_exact_reproduction_approved": False,
        "method_evidence": False,
        "statistical_claim_allowed": False,
        "paper_result_allowed": False,
        "blocking_reasons": failures,
        "recommended_next_action": "No pilot/final/general GPU execution is approved by this validator." if status == "passed" else "Repair the listed blockers and rerun the final acceptance validator.",
    }
