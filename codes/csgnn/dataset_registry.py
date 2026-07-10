from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_EXP_PATH = REPO_ROOT / "codes" / "synthetic" / "data" / "EXP" / "EXP.txt"
VALIDATED_EXP_PATH = REPO_ROOT / "datasets" / "validated" / "EXP" / "GRAPHSAT.txt"
EXP_SOURCE_MANIFEST = REPO_ROOT / "docs" / "data_sources" / "exp_gnn_rni.json"


@dataclass(frozen=True)
class DatasetResolution:
    path: Path
    data_source: str
    data_status: str
    data_sha256: str
    data_upstream_commit: str
    data_validation_status: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_exp_manifest(path: Path = EXP_SOURCE_MANIFEST) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_exp_data_path(
    *,
    data_path: str | Path | None = None,
    full_run: bool = True,
    allow_truncated_smoke: bool = False,
) -> DatasetResolution:
    manifest = read_exp_manifest()
    if data_path:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(path)
        sha = sha256_file(path)
        return DatasetResolution(
            path=path,
            data_source=manifest.get("source_name", "explicit_exp_data_path"),
            data_status="explicit",
            data_sha256=sha,
            data_upstream_commit=manifest.get("upstream_commit", ""),
            data_validation_status=manifest.get("validation_status", "explicit_unvalidated"),
        )

    if full_run and VALIDATED_EXP_PATH.exists():
        sha = sha256_file(VALIDATED_EXP_PATH)
        return DatasetResolution(
            path=VALIDATED_EXP_PATH,
            data_source=manifest.get("source_name", "validated_project_local_exp"),
            data_status="validated_official",
            data_sha256=sha,
            data_upstream_commit=manifest.get("upstream_commit", ""),
            data_validation_status=manifest.get("validation_status", "validated"),
        )

    if allow_truncated_smoke and LOCAL_EXP_PATH.exists():
        sha = sha256_file(LOCAL_EXP_PATH)
        return DatasetResolution(
            path=LOCAL_EXP_PATH,
            data_source="checked_in_truncated_exp",
            data_status="truncated_smoke_only",
            data_sha256=sha,
            data_upstream_commit="",
            data_validation_status="truncated_invalid_for_full_run",
        )

    if LOCAL_EXP_PATH.exists():
        raise RuntimeError(
            "Only the checked-in truncated EXP file is available. "
            "Full EXP runs require --data_path pointing to validated official data, "
            "or datasets/validated/EXP/GRAPHSAT.txt after validation. "
            "Use --allow_truncated_smoke only for bounded smoke runs before the malformed graph."
        )
    raise FileNotFoundError("No EXP data source is available")
