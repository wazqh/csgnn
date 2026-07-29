from __future__ import annotations

import json

from scripts.export_csgnn_chordless_cycle_evidence_v1 import (
    ARCHIVE_NAME,
    ARCHIVE_ROOT,
    MANIFEST_PATH,
    PACKAGE_SHA_PATH,
    REPO_ROOT,
    SOURCE_MANIFEST_PATH,
    canonical_json,
    sha256_bytes,
    sha256_file,
    verify_archive,
)


def test_chordless_cycle_archive_verifies_without_rewrite() -> None:
    result = verify_archive()
    assert result["status"] == "valid"
    assert result["data_file_count"] == 54
    assert result["source_file_count"] == 42
    assert result["checkpoints_included"] is False
    assert result["caches_included"] is False
    assert result["raw_datasets_included"] is False
    assert result["exact_all_preprocessing_resumed"] is False


def test_chordless_cycle_archive_manifest_identity_is_exact() -> None:
    path = REPO_ROOT / MANIFEST_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    identity = payload.pop("manifest_identity_sha256")
    assert identity == sha256_bytes(canonical_json(payload))


def test_chordless_cycle_archive_excludes_large_runtime_payloads() -> None:
    path = REPO_ROOT / MANIFEST_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    declared = [
        row["path"] for row in payload["source_files"]
    ] + [
        row["archive_path"] for row in payload["data_files"]
    ]
    assert not any(
        item.endswith((".pt", ".pth", ".ckpt", ".pkl", ".npy", ".npz"))
        for item in declared
    )
    assert not any("/cache/" in f"/{item}" for item in declared)
    assert not any("/checkpoints/" in f"/{item}" for item in declared)


def test_chordless_cycle_archive_data_are_byte_exact_copies() -> None:
    path = REPO_ROOT / MANIFEST_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload["data_files"]:
        source = REPO_ROOT / row["source_path"]
        archived = REPO_ROOT / row["archive_path"]
        assert source.read_bytes() == archived.read_bytes()
        assert sha256_file(source) == row["sha256"]
        assert sha256_file(archived) == row["sha256"]


def test_chordless_cycle_package_and_manifests_are_bound() -> None:
    package_line = (REPO_ROOT / PACKAGE_SHA_PATH).read_text(
        encoding="utf-8"
    ).strip()
    digest, name = package_line.split("  ", 1)
    assert name == ARCHIVE_NAME
    assert digest == sha256_file(ARCHIVE_ROOT / ARCHIVE_NAME)
    source_lines = (REPO_ROOT / SOURCE_MANIFEST_PATH).read_text(
        encoding="utf-8"
    ).splitlines()
    assert source_lines
    for line in source_lines:
        expected, relative = line.split("  ", 1)
        assert sha256_file(REPO_ROOT / relative) == expected
