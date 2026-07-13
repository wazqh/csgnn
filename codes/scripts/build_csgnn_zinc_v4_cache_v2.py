from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.zinc_neural_adapter_v2 import scan_zinc_feature_schema_v2  # noqa: E402
from csgnn.zinc_structural_cache_v4 import (  # noqa: E402
    ACCEPTED_V2_ROOT,
    build_zinc_v4_cache,
    compute_zinc_v4_root_digest,
    default_zinc_v4_cache_root,
    inventory_zinc_v4_cache,
    run_tiny_cpu_integration,
    validate_zinc_v4_cache,
    zinc_v4_cache_identity,
)
from scripts.validate_csgnn_zinc_coverage_cost_v1 import build_report as build_d11e_report  # noqa: E402


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a mapping")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _strict_d11e(config: Path) -> dict[str, Any]:
    report = build_d11e_report(
        config,
        REPO_ROOT / ACCEPTED_V2_ROOT,
        verify_results=True,
        strict_byte_provenance=True,
    )
    required = [
        "coverage_cost_complete",
        "train_graphs_complete",
        "selected_K_locked",
        "selected_R_locked",
        "compiler_budget_safe",
        "compiler_subset_reproducibility_verified",
        "selection_derivation_reproducibility_verified",
        "validation_write_free",
    ]
    failed = [key for key in required if report.get(key) is not True]
    if failed:
        raise RuntimeError(f"D.11E accepted_v2 strict provenance gate failed: {failed}")
    return report


def _target_root(config: dict[str, Any]) -> Path:
    raw = config.get("cache_build_contract", {}).get("target_cache_root")
    return Path(raw) if raw else default_zinc_v4_cache_root()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or validate the D.11F ZINC K4/R6 V4 structural cache.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-audit", type=Path)
    args = parser.parse_args()

    modes = [args.preflight_only, args.build, args.validate_only, args.inventory_only]
    if sum(bool(mode) for mode in modes) != 1:
        raise SystemExit("select exactly one mode")
    config = _load_yaml(args.config)
    approval = _load_yaml(args.approval) if args.approval else None
    root = _target_root(config)
    report: dict[str, Any] = {
        "config": str(args.config),
        "approval": str(args.approval) if args.approval else None,
        "target_cache_root": str(root),
        "identity": zinc_v4_cache_identity(target_cache_root=root),
        "cuda_invoked": False,
        "labels_accessed": False,
        "prediction_head": False,
        "optimizer": False,
        "backward": False,
        "training_or_evaluation_executed": False,
    }
    report["accepted_v2_strict_provenance"] = _strict_d11e(REPO_ROOT / "configs/csgnn_zinc_coverage_cost_v1.yaml")

    if args.preflight_only:
        schema_audit = REPO_ROOT / config["feature_schema_contract"]["feature_schema_audit"]
        report["feature_schema"] = scan_zinc_feature_schema_v2(output_audit=schema_audit)
        report["build_preflight"] = build_zinc_v4_cache(root=root, approval=approval, workers=args.workers, preflight_only=True)
    elif args.build:
        report["build"] = build_zinc_v4_cache(root=root, approval=approval, workers=args.workers, preflight_only=False)
    elif args.validate_only:
        before = inventory_zinc_v4_cache(root)
        before_digest = compute_zinc_v4_root_digest(root)
        validation = validate_zinc_v4_cache(root)
        after = inventory_zinc_v4_cache(root)
        after_digest = compute_zinc_v4_root_digest(root)
        report["validation"] = validation
        report["root_content_digest_before_validation"] = before_digest
        report["root_content_digest_after_validation"] = after_digest
        report["full_v4_cache_validation_write_free"] = before == after and before_digest == after_digest
        if not report["full_v4_cache_validation_write_free"]:
            raise RuntimeError("strict validation was not write-free")
    elif args.inventory_only:
        report["inventory"] = inventory_zinc_v4_cache(root)
        report["root_content_digest"] = compute_zinc_v4_root_digest(root)

    if args.output_audit:
        _write_json(args.output_audit, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
