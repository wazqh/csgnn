#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_ROOT = (
    REPO_ROOT
    / "supplementary"
    / "aaai"
    / "chordless_cycle_evidence_v1"
)
ARCHIVE_NAME = "csgnn_chordless_cycle_evidence_v1.tar.gz"
EVIDENCE_CUTOFF = "2026-07-29T13:29:34+08:00"
SOURCE_BASE_HEAD = "ad69fb7a01e9d33bb854f801b255761614896e88"


SOURCE_PATHS = (
    "codes/csgnn/tu_budget_matched_all_cycle_cache_v1.py",
    "codes/csgnn/tu_budget_matched_all_cycle_training_v1.py",
    "codes/csgnn/tu_cycle_pilot_v1.py",
    "codes/csgnn/tu_stage0_evidence_freeze_v1.py",
    "codes/csgnn/tu_stage1_cache_v1.py",
    "codes/csgnn/tu_stage1_cache_v2.py",
    "codes/csgnn/tu_stage1_resource_analysis_v1.py",
    "codes/csgnn/tu_stage1_split_v1.py",
    "codes/csgnn/tu_stage1_training_v1.py",
    "codes/csgnn/tu_stage1_training_v2.py",
    "codes/experiments/run_tu_cycle_pilot_v1.py",
    "codes/scripts/build_tu_stage1_split_v1.py",
    "codes/scripts/export_csgnn_chordless_cycle_evidence_v1.py",
    "codes/scripts/run_tu_budget_matched_all_cycle_v1.py",
    "codes/scripts/run_tu_stage1_resource_analysis_v1.py",
    "codes/scripts/run_tu_stage1_v1.py",
    "codes/scripts/run_tu_stage1_v2.py",
    "codes/scripts/validate_tu_stage0_evidence_freeze_v1.py",
    "codes/tests/test_tu_budget_matched_all_cycle_v1.py",
    "codes/tests/test_csgnn_chordless_cycle_evidence_archive_v1.py",
    "codes/tests/test_tu_cycle_pilot_v1.py",
    "codes/tests/test_tu_stage0_evidence_freeze_v1.py",
    "codes/tests/test_tu_stage1_cache_v1.py",
    "codes/tests/test_tu_stage1_cache_v2.py",
    "codes/tests/test_tu_stage1_resource_analysis_v1.py",
    "codes/tests/test_tu_stage1_split_v1.py",
    "codes/tests/test_tu_stage1_training_v1.py",
    "codes/tests/test_tu_stage1_training_v2.py",
    "configs/csgnn_tu_budget_matched_all_cycle_v1.json",
    "configs/csgnn_tu_cycle_pilot_v1.yaml",
    "configs/csgnn_tu_stage0_evidence_freeze_v1.json",
    "configs/csgnn_tu_stage1_resource_analysis_v1.json",
    "configs/csgnn_tu_stage1_split_v1.json",
    "configs/csgnn_tu_stage1_training_v1.json",
    "configs/csgnn_tu_stage1_training_v2.json",
    "docs/csgnn_tu_budget_matched_all_cycle_v1.md",
    "docs/csgnn_tu_cycle_pilot_v1.md",
    "docs/csgnn_tu_stage0_evidence_freeze_v1.md",
    "docs/csgnn_tu_stage1_resource_analysis_v1.md",
    "docs/csgnn_tu_stage1_split_v1.md",
    "docs/csgnn_tu_stage1_training_v1.md",
    "docs/csgnn_tu_stage1_training_v2.md",
)


DATA_SOURCE_PATHS = (
    # ZINC incremental-value, exact-all, and mechanism-control summaries.
    "results/zinc/scientific_recovery_v1_k4_r6/ten_seed_validation_summary.json",
    "results/zinc/scientific_recovery_v1_k4_r6/ten_seed_test_summary.json",
    "results/zinc/scientific_followup_v1_k4_r6/control_validation_summary.json",
    "results/zinc/all_cycle_extension_v1_k4_r6/five_seed_validation_test_cost_summary.json",
    "results/zinc/mechanism_controls_v1_k4_r6/ten_seed_p_wide_summary.json",
    "results/zinc/mechanism_controls_v1_k4_r6/five_seed_summary.json",
    "results/zinc/mechanism_controls_v1_k4_r6/cycle_bucket_analysis/bucket_summary.json",
    "results/zinc/mechanism_controls_v1_k4_r6/cycle_bucket_analysis/per_seed_bucket_summary.csv",
    # Frozen TUD Stage 0 evidence and paired resource analysis.
    "results/tu_stage1/stage0_freeze_audit.json",
    "results/tu_stage1/stage0_resource_analysis/first43_paired_resource_summary.json",
    "results/tu_stage1/stage0_resource_analysis/first43_paired_resource_metrics.csv",
    "results/tu_stage1/stage0_resource_analysis/first43_completion_receipt.json",
    "results/tu_stage1/stage0_resource_analysis/first43_self_audit.json",
    "results/tu_stage1/stage0_resource_analysis/compact_storage_lower_bound.json",
    "results/tu_stage1/stage0_resource_analysis/compact_storage_lower_bound.csv",
    "results/tu_stage1/stage0_resource_analysis/compact_storage_completion_receipt.json",
    "results/tu_stage1/stage0_resource_analysis/compact_storage_self_audit.json",
    # Deterministic TUD split.
    "results/tu_stage1/splits/tud_10fold_stratified_v1.json",
    "results/tu_stage1/splits/split_completion_receipt.json",
    "results/tu_stage1/splits/split_self_audit.json",
    # E/P/C/Full TUD Stage 1 aggregate evidence and gates.
    "results/tu_stage1/v2/absolute_statistics.csv",
    "results/tu_stage1/v2/paired_statistics.json",
    "results/tu_stage1/v2/cost_statistics.json",
    "results/tu_stage1/v2/per_run_metrics.csv",
    "results/tu_stage1/v2/run_inventory.csv",
    "results/tu_stage1/v2/cpu_gate/completion_receipt.json",
    "results/tu_stage1/v2/cpu_gate/self_audit.json",
    "results/tu_stage1/v2/smoke/gpu_smoke_receipt.json",
    "results/tu_stage1/v2/smoke/gpu_smoke_self_audit.json",
    "results/tu_stage1/v2/smoke/one_fold_smoke_receipt.json",
    "results/tu_stage1/v2/smoke/one_fold_smoke_self_audit.json",
    "results/tu_stage1/v2/training/completion_receipt.json",
    "results/tu_stage1/v2/training/self_audit.json",
    "results/tu_stage1/v2/training/aggregation_completion_receipt.json",
    "results/tu_stage1/v2/training/aggregation_self_audit.json",
    "results/paper/tu_stage1_results.json",
    "results/paper/tu_stage1_macros.tex",
    # Budget-Matched All-Cycle aggregate evidence and gates.
    "results/tu_budget_matched_all_cycle_v1/absolute_statistics.csv",
    "results/tu_budget_matched_all_cycle_v1/paired_statistics.json",
    "results/tu_budget_matched_all_cycle_v1/cost_statistics.json",
    "results/tu_budget_matched_all_cycle_v1/per_run_metrics.csv",
    "results/tu_budget_matched_all_cycle_v1/run_inventory.csv",
    "results/tu_budget_matched_all_cycle_v1/cpu_gate_token_matched/completion_receipt.json",
    "results/tu_budget_matched_all_cycle_v1/cpu_gate_token_matched/self_audit.json",
    "results/tu_budget_matched_all_cycle_v1/smoke/gpu_smoke_receipt.json",
    "results/tu_budget_matched_all_cycle_v1/smoke/gpu_smoke_self_audit.json",
    "results/tu_budget_matched_all_cycle_v1/smoke/one_fold_smoke_receipt.json",
    "results/tu_budget_matched_all_cycle_v1/smoke/one_fold_smoke_self_audit.json",
    "results/tu_budget_matched_all_cycle_v1/training/completion_receipt.json",
    "results/tu_budget_matched_all_cycle_v1/training/self_audit.json",
    "results/tu_budget_matched_all_cycle_v1/aggregation/completion_receipt.json",
    "results/tu_budget_matched_all_cycle_v1/aggregation/self_audit.json",
    "results/paper/tu_budget_matched_all_cycle_v1_results.json",
    "results/paper/tu_budget_matched_all_cycle_v1_macros.tex",
)


README_PATH = (
    "supplementary/aaai/chordless_cycle_evidence_v1/README.md"
)
MANIFEST_PATH = (
    "supplementary/aaai/chordless_cycle_evidence_v1/archive_manifest.json"
)
SOURCE_MANIFEST_PATH = (
    "supplementary/aaai/chordless_cycle_evidence_v1/source_manifest.sha256"
)
PACKAGE_SHA_PATH = (
    "supplementary/aaai/chordless_cycle_evidence_v1/package.sha256"
)
PACKAGE_PATH = (
    f"supplementary/aaai/chordless_cycle_evidence_v1/{ARCHIVE_NAME}"
)


class ArchiveError(RuntimeError):
    pass


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        + "\n"
    ).encode("utf-8")


def repo_path(relative: str) -> Path:
    path = REPO_ROOT / relative
    if not path.is_file():
        raise ArchiveError(f"required file missing: {relative}")
    return path


def data_archive_path(source_relative: str) -> str:
    return (
        "supplementary/aaai/chordless_cycle_evidence_v1/data/"
        + source_relative
    )


def json_payload(relative: str) -> dict[str, Any]:
    return json.loads(repo_path(relative).read_text(encoding="utf-8"))


def validate_evidence() -> dict[str, Any]:
    stage1_training = json_payload(
        "results/tu_stage1/v2/training/self_audit.json"
    )
    stage1_aggregation = json_payload(
        "results/tu_stage1/v2/training/aggregation_self_audit.json"
    )
    budget_training = json_payload(
        "results/tu_budget_matched_all_cycle_v1/training/self_audit.json"
    )
    budget_aggregation = json_payload(
        "results/tu_budget_matched_all_cycle_v1/aggregation/self_audit.json"
    )
    budget_completion = json_payload(
        "results/tu_budget_matched_all_cycle_v1/training/completion_receipt.json"
    )
    stage0_freeze = json_payload(
        "results/tu_stage1/stage0_freeze_audit.json"
    )
    required_valid = (
        ("Stage 1 training", stage1_training),
        ("Stage 1 aggregation", stage1_aggregation),
        ("Budget training", budget_training),
        ("Budget aggregation", budget_aggregation),
    )
    for label, payload in required_valid:
        if payload.get("status") != "valid":
            raise ArchiveError(f"{label} self-audit is not valid")
    if (
        budget_training.get("completed_runs") != 20
        or budget_completion.get("completed_runs") != 20
        or budget_completion.get("expected_runs") != 20
    ):
        raise ArchiveError("Budget-Matched 20-run matrix is incomplete")
    if (
        budget_training.get("all_test_evaluation_counts_one") is not True
        or budget_training.get("test_leakage_detected") is not False
        or budget_aggregation.get("paired_matrix_complete") is not True
        or budget_aggregation.get("exact_all_preprocessing_resumed")
        is not False
    ):
        raise ArchiveError("Budget-Matched lifecycle audit failed")
    if (
        stage0_freeze.get("status") not in {"valid", "complete"}
        or stage0_freeze.get("exact_all_preprocessing_resumed") is True
    ):
        raise ArchiveError("Stage 0 freeze audit failed")
    for relative in SOURCE_PATHS + DATA_SOURCE_PATHS:
        if relative.endswith((".pt", ".pth", ".ckpt")):
            raise ArchiveError(f"checkpoint forbidden in archive: {relative}")
        repo_path(relative)
    return {
        "stage0_freeze_identity_sha256": stage0_freeze.get(
            "freeze_payload_sha256",
            stage0_freeze.get("semantic_identity_sha256"),
        ),
        "stage1_training_audit_identity_sha256": stage1_training[
            "audit_identity_sha256"
        ],
        "stage1_aggregation_audit_identity_sha256": stage1_aggregation[
            "audit_identity_sha256"
        ],
        "budget_training_audit_identity_sha256": budget_training[
            "audit_identity_sha256"
        ],
        "budget_aggregation_audit_identity_sha256": budget_aggregation[
            "audit_identity_sha256"
        ],
        "budget_completed_runs": 20,
        "budget_test_once": True,
        "exact_all_preprocessing_resumed": False,
    }


def record(relative: str) -> dict[str, Any]:
    path = repo_path(relative)
    return {
        "path": relative,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def copy_data_sources() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    expected_archive_paths: set[Path] = set()
    for source_relative in DATA_SOURCE_PATHS:
        source = repo_path(source_relative)
        archive_relative = data_archive_path(source_relative)
        destination = REPO_ROOT / archive_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = source.read_bytes()
        destination.write_bytes(payload)
        expected_archive_paths.add(destination)
        records.append(
            {
                "source_path": source_relative,
                "archive_path": archive_relative,
                "bytes": len(payload),
                "sha256": sha256_bytes(payload),
            }
        )
    data_root = ARCHIVE_ROOT / "data"
    actual = {path for path in data_root.rglob("*") if path.is_file()}
    extras = sorted(
        str(path.relative_to(REPO_ROOT))
        for path in actual - expected_archive_paths
    )
    if extras:
        raise ArchiveError(
            "unexpected stale files in archive data root: "
            + ", ".join(extras)
        )
    return records


def build_manifest(
    evidence: dict[str, Any],
    data_records: list[dict[str, Any]],
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema": {
            "name": "csgnn_chordless_cycle_evidence_archive",
            "version": 1,
        },
        "status": "complete",
        "evidence_cutoff": EVIDENCE_CUTOFF,
        "source_base_head": SOURCE_BASE_HEAD,
        "source_branch": "submission/aaai-csgnn-supplement-v1",
        "scope": {
            "zinc_incremental_and_exact_all_cycle": True,
            "tud_stage0_exact_all_resource_evidence": True,
            "tud_stage1_e_p_c_full": True,
            "tud_budget_matched_all_cycle": True,
            "checkpoints_included": False,
            "caches_included": False,
            "raw_datasets_included": False,
        },
        "audit_identities": evidence,
        "source_files": [record(path) for path in SOURCE_PATHS],
        "data_files": data_records,
        "claim_boundaries": {
            "imdb_exact_all_predictive_equivalence_claimed": False,
            "formal_expressivity_superiority_claimed": False,
            "universal_scalability_claimed": False,
            "budget_matched_control_named_exact_all": False,
            "shared_machine_wall_time_isolated_benchmark": False,
        },
    }
    manifest["manifest_identity_sha256"] = sha256_bytes(
        canonical_json(manifest)
    )
    return manifest


def write_source_manifest(
    data_records: Iterable[dict[str, Any]],
) -> None:
    paths = list(SOURCE_PATHS)
    paths.extend(
        (
            README_PATH,
            MANIFEST_PATH,
        )
    )
    paths.extend(row["archive_path"] for row in data_records)
    lines = [
        f"{sha256_file(repo_path(relative))}  {relative}"
        for relative in sorted(paths)
    ]
    (REPO_ROOT / SOURCE_MANIFEST_PATH).write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def normalized_tar_info(
    tar: tarfile.TarFile,
    path: Path,
    arcname: str,
) -> tarfile.TarInfo:
    info = tar.gettarinfo(str(path), arcname=arcname)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    info.mode = 0o755 if path.suffix == ".py" else 0o644
    return info


def build_package(data_records: Iterable[dict[str, Any]]) -> None:
    package = REPO_ROOT / PACKAGE_PATH
    members = list(SOURCE_PATHS)
    members.extend((README_PATH, MANIFEST_PATH, SOURCE_MANIFEST_PATH))
    members.extend(row["archive_path"] for row in data_records)
    members = sorted(set(members))
    with package.open("wb") as raw:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw,
            mtime=0,
        ) as compressed:
            with tarfile.open(
                fileobj=compressed,
                mode="w",
                format=tarfile.PAX_FORMAT,
            ) as tar:
                for relative in members:
                    path = repo_path(relative)
                    info = normalized_tar_info(tar, path, relative)
                    with path.open("rb") as handle:
                        tar.addfile(info, handle)
    package_sha = sha256_file(package)
    (REPO_ROOT / PACKAGE_SHA_PATH).write_text(
        f"{package_sha}  {ARCHIVE_NAME}\n",
        encoding="utf-8",
    )


def export_archive() -> dict[str, Any]:
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    repo_path(README_PATH)
    evidence = validate_evidence()
    data_records = copy_data_sources()
    manifest = build_manifest(evidence, data_records)
    (REPO_ROOT / MANIFEST_PATH).write_bytes(canonical_json(manifest))
    write_source_manifest(data_records)
    build_package(data_records)
    return verify_archive()


def verify_archive() -> dict[str, Any]:
    evidence = validate_evidence()
    manifest = json_payload(MANIFEST_PATH)
    identity = manifest.pop("manifest_identity_sha256", None)
    if identity != sha256_bytes(canonical_json(manifest)):
        raise ArchiveError("archive manifest identity mismatch")
    manifest["manifest_identity_sha256"] = identity
    if manifest.get("audit_identities") != evidence:
        raise ArchiveError("archive evidence identity mismatch")
    for row in manifest["source_files"]:
        if record(row["path"]) != row:
            raise ArchiveError(
                f"source file changed after export: {row['path']}"
            )
    for row in manifest["data_files"]:
        source = repo_path(row["source_path"])
        archived = repo_path(row["archive_path"])
        if (
            source.read_bytes() != archived.read_bytes()
            or sha256_file(source) != row["sha256"]
            or sha256_file(archived) != row["sha256"]
            or archived.stat().st_size != row["bytes"]
        ):
            raise ArchiveError(
                f"archived data mismatch: {row['archive_path']}"
            )
    source_manifest = repo_path(SOURCE_MANIFEST_PATH)
    for line in source_manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        if sha256_file(repo_path(relative)) != digest:
            raise ArchiveError(
                f"source manifest mismatch: {relative}"
            )
    package_line = repo_path(PACKAGE_SHA_PATH).read_text(
        encoding="utf-8"
    ).strip()
    package_digest, package_name = package_line.split("  ", 1)
    if package_name != ARCHIVE_NAME:
        raise ArchiveError("package filename mismatch")
    package = repo_path(PACKAGE_PATH)
    if sha256_file(package) != package_digest:
        raise ArchiveError("package SHA mismatch")
    expected_members = set(SOURCE_PATHS)
    expected_members.update(
        (README_PATH, MANIFEST_PATH, SOURCE_MANIFEST_PATH)
    )
    expected_members.update(
        row["archive_path"] for row in manifest["data_files"]
    )
    with tarfile.open(package, mode="r:gz") as tar:
        actual_members = {
            member.name for member in tar.getmembers() if member.isfile()
        }
        if actual_members != expected_members:
            raise ArchiveError("package member inventory mismatch")
        for member in tar.getmembers():
            if not member.isfile():
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                raise ArchiveError(
                    f"package member unreadable: {member.name}"
                )
            if extracted.read() != repo_path(member.name).read_bytes():
                raise ArchiveError(
                    f"package member bytes mismatch: {member.name}"
                )
    return {
        "status": "valid",
        "manifest_identity_sha256": identity,
        "package_sha256": package_digest,
        "source_file_count": len(manifest["source_files"]),
        "data_file_count": len(manifest["data_files"]),
        "package_member_count": len(expected_members),
        "checkpoints_included": False,
        "caches_included": False,
        "raw_datasets_included": False,
        "exact_all_preprocessing_resumed": False,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Export or verify the CSGNN chordless-cycle evidence archive"
    )
    result.add_argument(
        "--verify",
        action="store_true",
        help="verify the existing archive without rewriting it",
    )
    return result


def main() -> int:
    args = parser().parse_args()
    output = verify_archive() if args.verify else export_archive()
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
