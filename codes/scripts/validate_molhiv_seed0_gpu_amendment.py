from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = ROOT / "codes"
sys.path.insert(0, str(REPO_CODES))

from scripts import validate_molhiv_seed0_integration_approval as base_validator  # noqa: E402


AMENDMENT_PATH = ROOT / "configs" / "molhiv_seed0_gpu_execution_amendment.yaml"
BASE_APPROVAL_PATH = ROOT / "configs" / "molhiv_seed0_integration_approval.yaml"
EXPECTED_BASE_COMMIT = "4f8f9f91e2a126ea1c4ebfb4fc4277c607fa017b"
EXPECTED_BASE_SHA256 = "62f6725fd5f6a5de8dcd2b3e78f1e7e91523227ea0fab188d4f314fbda94fb9d"
EXPECTED_STUDY_ID = "molhiv_seed0_integration_v3"
EXPECTED_PROTOCOL = "integration_v3"
EXPECTED_GPU_NAME = "NVIDIA A100-PCIE-40GB"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: Path = AMENDMENT_PATH) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return payload


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _relpath(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _expect(payload: dict[str, Any], key: str, expected: Any) -> None:
    if payload.get(key) != expected:
        raise ValueError(f"{key} mismatch: expected {expected!r}, observed {payload.get(key)!r}")


def validate_payload(payload: dict[str, Any], *, preflight_only: bool = False) -> dict[str, Any]:
    del preflight_only
    expected = {
        "amendment_schema_version": 1,
        "amendment_status": "approved_physical_gpu_only",
        "amendment_scope": "seed0_integration_execution_device_only",
        "base_approval_file": "configs/molhiv_seed0_integration_approval.yaml",
        "base_approval_sha256": EXPECTED_BASE_SHA256,
        "base_approval_commit": EXPECTED_BASE_COMMIT,
        "approved_study_id": EXPECTED_STUDY_ID,
        "approved_protocol": EXPECTED_PROTOCOL,
        "approved_physical_gpu_index": 1,
        "expected_gpu_name": EXPECTED_GPU_NAME,
        "logical_cuda_device": "cuda:0",
        "automatic_gpu_selection_allowed": False,
        "gpu_fallback_allowed": False,
        "cpu_fallback_allowed": False,
        "pilot_approved": False,
        "final_seed_approved": False,
        "general_gpu_training_approved": False,
    }
    for key, value in expected.items():
        _expect(payload, key, value)

    base_path = _relpath(payload["base_approval_file"])
    observed_base_sha = sha256_file(base_path)
    if observed_base_sha != EXPECTED_BASE_SHA256:
        raise ValueError(
            f"base_approval_sha256 mismatch: expected {EXPECTED_BASE_SHA256}, observed {observed_base_sha}"
        )
    committed_bytes = subprocess.check_output(
        ["git", "show", f"{EXPECTED_BASE_COMMIT}:configs/molhiv_seed0_integration_approval.yaml"],
        cwd=ROOT,
    )
    committed_sha = sha256_bytes(committed_bytes)
    if committed_sha != EXPECTED_BASE_SHA256:
        raise ValueError(
            f"base_approval_commit content mismatch: expected {EXPECTED_BASE_SHA256}, observed {committed_sha}"
        )

    base_payload = base_validator.load_yaml(base_path)
    base_result = base_validator.validate_payload(base_payload, preflight_only=True)
    if base_result["study_id"] != EXPECTED_STUDY_ID or base_result["protocol"] != EXPECTED_PROTOCOL:
        raise ValueError("base approval study/protocol mismatch")
    if base_result["variants"] != ["base", "corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"]:
        raise ValueError("scientific matrix changed")
    if base_result["seed_values"] != [0] or base_result["max_epochs"] != 1:
        raise ValueError("seed or epoch budget changed")

    preserved = payload.get("preserved_approval_fields", {})
    for key in (
        "variants",
        "seed_values",
        "max_epochs",
        "optimizer",
        "batch_size",
        "caches",
        "result_roots",
        "study_and_comparison_ids",
        "test_policy",
    ):
        if preserved.get(key) != "unchanged":
            raise ValueError(f"preserved_approval_fields.{key} must be unchanged")

    amendment_path = AMENDMENT_PATH
    amendment_sha = sha256_file(amendment_path) if amendment_path.exists() else ""
    return {
        "amendment_validation_status": "passed",
        "amendment_status": payload["amendment_status"],
        "amendment_scope": payload["amendment_scope"],
        "amendment_sha256": amendment_sha,
        "base_approval_file": payload["base_approval_file"],
        "base_approval_sha256": observed_base_sha,
        "base_approval_commit": payload["base_approval_commit"],
        "approved_study_id": payload["approved_study_id"],
        "approved_protocol": payload["approved_protocol"],
        "approved_physical_gpu_index": payload["approved_physical_gpu_index"],
        "expected_gpu_name": payload["expected_gpu_name"],
        "logical_cuda_device": payload["logical_cuda_device"],
        "automatic_gpu_selection_allowed": payload["automatic_gpu_selection_allowed"],
        "gpu_fallback_allowed": payload["gpu_fallback_allowed"],
        "cpu_fallback_allowed": payload["cpu_fallback_allowed"],
        "pilot_approved": payload["pilot_approved"],
        "final_seed_approved": payload["final_seed_approved"],
        "general_gpu_training_approved": payload["general_gpu_training_approved"],
        "matrix_preserved": True,
        "preflight_only_side_effects": {
            "invokes_cuda": False,
            "invokes_nvidia_smi": False,
            "loads_full_dataset": False,
            "constructs_model": False,
            "executes_training": False,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate MolHIV seed-0 GPU-1 execution amendment.")
    parser.add_argument("--amendment", default=str(AMENDMENT_PATH))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--output", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path = Path(args.amendment)
    if not path.is_absolute():
        path = ROOT / path
    payload = load_yaml(path)
    result = validate_payload(payload, preflight_only=args.preflight_only)
    if args.output:
        out = Path(args.output)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json or args.preflight_only:
        print(json.dumps(result, sort_keys=True))
    else:
        print("amendment_validation_status=passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
