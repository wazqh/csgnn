from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "codes"))

from csgnn.molhiv_cc_metrics import (  # noqa: E402
    CC_COUNT_METADATA_SEMANTICS_VERSION,
    normalize_cc_count_metadata,
)

APPROVAL_PATH = ROOT / "configs" / "molhiv_full_cache_build_approval.yaml"
EXPECTED_SETTINGS_LOCK_COMMIT = "1dfe5d4"
EXPECTED_SETTINGS_LOCK_TREE = "530b3d01b4873f7b7dcec9a4e770d32210d1a282"
EXPECTED_AUDIT_SHA256 = "00579fc9e2252d41ce7bdb32f897c0e1e68560dbbb3d2f75ac3f3cb660d29323"
EXPECTED_GRAPH_COUNT = 41127
GI_B = 1024 ** 3
D8C1_AUDIT_DERIVED_CC_COUNTS = {
    "corrected_current_k3r6_v3": {
        "num_raw_cycle_node_incidences": 706685,
        "num_unique_node_length_memberships": 650730,
        "num_directed_cycle_co_membership_pair_occurrences": 3369960,
        "num_serialized_cc_support_edges": 0,
    },
    "reconstruction_gine_cc_r11_v3": {
        "num_raw_cycle_node_incidences": 748057,
        "num_unique_node_length_memberships": 683569,
        "num_directed_cycle_co_membership_pair_occurrences": 3686890,
        "num_serialized_cc_support_edges": 0,
    },
}

EXPECTED_ROUTES: dict[str, dict[str, Any]] = {
    "corrected_current_k3r6_v3": {
        "route_id": "corrected_current_k3r6_v3",
        "variant": "corrected_full_cem_K3_R6",
        "scientific_label": "corrected_current_evaluation",
        "preprocessing_id": "bfs_exact_hops_2_3__cc_len3_6_binary_logcount",
        "cache_schema_version": 3,
        "preprocessing_version": "molhiv_cem_v3_semantic_cache",
        "cache_scope": "full_dataset",
        "dataset": "ogbg-molhiv",
        "expected_graph_count": EXPECTED_GRAPH_COUNT,
        "path_hop_start": 2,
        "path_hop_end": 3,
        "hop_levels_present": [2, 3],
        "cc_bins": [3, 4, 5, 6],
        "cc_channels": ["binary", "log1p_count"],
        "device": "cpu",
        "training_allowed": False,
    },
    "reconstruction_gine_cc_r11_v3": {
        "route_id": "reconstruction_gine_cc_r11_v3",
        "variant": "reconstruction_gine_cc_lenbin_R11",
        "scientific_label": "explicit_nonexact_reconstruction",
        "preprocessing_id": "path_none__cc_len4_11_binary",
        "cache_schema_version": 3,
        "preprocessing_version": "molhiv_cem_v3_semantic_cache",
        "cache_scope": "full_dataset",
        "dataset": "ogbg-molhiv",
        "expected_graph_count": EXPECTED_GRAPH_COUNT,
        "path_enabled": False,
        "hop_levels_present": [],
        "cc_bins": [4, 5, 6, 7, 8, 9, 10, 11],
        "cc_channels": ["binary"],
        "not_exact_reproduction": True,
        "device": "cpu",
        "training_allowed": False,
    },
}

REQUIRED_PROHIBITIONS = {
    "GPU training",
    "seed-0 integration",
    "multi-seed pilot",
    "final seeds",
    "checkpoint creation",
    "validation/test evaluator execution",
    "using the reconstruction as an exact paper result",
    "rewriting V2 caches",
    "accepting bounded-smoke caches as full caches",
}


def _import_runner():
    codes = ROOT / "codes"
    if str(codes) not in sys.path:
        sys.path.insert(0, str(codes))
    from csgnn.molhiv_contracts import require_molhiv_contract
    from experiments import run_molhiv

    return run_molhiv, require_molhiv_contract


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: Path = APPROVAL_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("approval file must contain a mapping")
    return payload


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _expect(payload: dict[str, Any], key: str, expected: Any) -> None:
    if payload.get(key) != expected:
        raise ValueError(f"{key} mismatch: expected {expected!r}, observed {payload.get(key)!r}")


def _route_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    routes = payload.get("approved_routes")
    if not isinstance(routes, list):
        raise ValueError("approved_routes must be a list")
    out: dict[str, dict[str, Any]] = {}
    for route in routes:
        if not isinstance(route, dict):
            raise ValueError("approved_routes entries must be mappings")
        route_id = route.get("route_id")
        if route_id in {"*", "all", "any"}:
            raise ValueError("wildcard route approval is forbidden")
        if route_id in out:
            raise ValueError(f"duplicate route approval: {route_id}")
        out[str(route_id)] = route
    return out


def _canonical_spec_for_route(route: dict[str, Any]) -> tuple[Any, str]:
    run_molhiv, require_molhiv_contract = _import_runner()
    contract = require_molhiv_contract(route["variant"])
    spec = run_molhiv.v3_structural_preprocessing_spec(
        variant=route["variant"],
        path_radius_K=route.get("path_hop_end", 3) or 3,
        cycle_radius_R=(route.get("cc_bins") or [0])[-1],
    )
    if spec is None:
        raise ValueError(f"route {route['route_id']} does not resolve to a V3 preprocessing spec")
    config_hash = run_molhiv.v3_config_hash(spec)
    if route["route_id"] == "reconstruction_gine_cc_r11_v3" and not contract.not_exact_reproduction:
        raise ValueError("R11 reconstruction contract must remain non-exact")
    return spec, config_hash


def _validate_route(route: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    if "config_hash" in route or "canonical_config_sha256" in route:
        raise ValueError("config hashes in approval routes are rejected; canonical semantic specs must be validated")
    if set(route) != set(expected):
        extras = sorted(set(route) - set(expected))
        missing = sorted(set(expected) - set(route))
        raise ValueError(f"route {route.get('route_id')} fields mismatch extras={extras} missing={missing}")
    for key, value in expected.items():
        if route.get(key) != value:
            raise ValueError(f"route {route.get('route_id')}.{key} mismatch")
    spec, config_hash = _canonical_spec_for_route(route)
    if spec.preprocessing_id != route["preprocessing_id"]:
        raise ValueError("route/preprocessing-contract mismatch")
    if spec.cache_schema_version != route["cache_schema_version"]:
        raise ValueError("route cache schema mismatch")
    if spec.preprocessing_version != route["preprocessing_version"]:
        raise ValueError("route preprocessing version mismatch")
    if spec.dataset != route["dataset"]:
        raise ValueError("route dataset mismatch")
    if spec.dataset_num_graphs != route["expected_graph_count"]:
        raise ValueError("route expected full-dataset graph count mismatch")
    if list(spec.cc_length_bins) != route["cc_bins"]:
        raise ValueError("route CC bin mismatch")
    if list(spec.cc_channels) != route["cc_channels"]:
        raise ValueError("route CC channel mismatch")
    expected_hops = list(range(int(spec.path_hop_start), int(spec.path_hop_end) + 1)) if spec.path_enabled else []
    if expected_hops != route["hop_levels_present"]:
        raise ValueError("route hop-level mismatch")
    canonical_config_sha256 = hashlib.sha256(spec.canonical_json().encode("utf-8")).hexdigest()
    return {
        "route_id": route["route_id"],
        "variant": route["variant"],
        "preprocessing_id": spec.preprocessing_id,
        "config_hash": config_hash,
        "canonical_config_sha256": canonical_config_sha256,
        "canonical_config_json": spec.canonical_json(),
    }


def _validate_manifest(audit_section: dict[str, Any], route_id: str) -> dict[str, Any]:
    root = Path(audit_section["cache_root"])
    manifest_path = root / "manifest.json"
    manifest = load_json(manifest_path)
    expected_route = EXPECTED_ROUTES[route_id]
    checks = {
        "cache_schema_version": 3,
        "preprocessing_version": expected_route["preprocessing_version"],
        "preprocessing_id": expected_route["preprocessing_id"],
        "config_hash": audit_section["config_hash"],
        "dataset": "ogbg-molhiv",
        "dataset_num_graphs": EXPECTED_GRAPH_COUNT,
        "cache_scope": "bounded_smoke",
        "requested_graph_count": 32,
        "artifact_count": 32,
        "build_status": "complete",
        "cache_complete": True,
        "validation_status": "valid",
        "source_graph_digest_validation": "ok",
        "missing_graph_count": 0,
        "extra_graph_count": 0,
        "duplicate_graph_count": 0,
        "zero_byte_count": 0,
        "corrupt_count": 0,
        "metadata_mismatch_count": 0,
        "created_git_tree": EXPECTED_SETTINGS_LOCK_TREE,
        "created_worktree_dirty": False,
    }
    for key, value in checks.items():
        if manifest.get(key) != value:
            raise ValueError(f"{route_id} bounded manifest {key} mismatch")
    created_commit = str(manifest.get("created_git_commit", ""))
    if not created_commit.startswith(EXPECTED_SETTINGS_LOCK_COMMIT):
        raise ValueError(f"{route_id} bounded manifest commit mismatch")
    if manifest.get("hop_levels_present") != expected_route["hop_levels_present"]:
        raise ValueError(f"{route_id} bounded manifest hop mismatch")
    if manifest.get("cc_length_bins") != expected_route["cc_bins"]:
        raise ValueError(f"{route_id} bounded manifest CC bins mismatch")
    if manifest.get("cc_channels") != expected_route["cc_channels"]:
        raise ValueError(f"{route_id} bounded manifest CC channels mismatch")
    if manifest.get("canonical_config_json") is None:
        raise ValueError(f"{route_id} bounded manifest missing canonical config")
    return manifest


def _validate_artifact_csv(route_id: str, preprocessing_id: str, config_hash: str) -> int:
    path = ROOT / "results" / "molhiv" / "settings_lock" / "molhiv_bounded_cache_smoke_artifacts.csv"
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["preprocessing_id"] == preprocessing_id and row["config_hash"] == config_hash:
                rows.append(row)
    if len(rows) != 32:
        raise ValueError(f"{route_id} artifact CSV count mismatch")
    seen = set()
    total_size = 0
    for row in rows:
        graph_index = int(row["graph_index"])
        if graph_index in seen:
            raise ValueError(f"{route_id} duplicate artifact CSV graph index")
        seen.add(graph_index)
        size = int(row["size"])
        if size <= 0:
            raise ValueError(f"{route_id} zero-byte artifact in CSV")
        total_size += size
        artifact_path = ROOT / "cache" / "molhiv" / "smoke_prepared_v3" / preprocessing_id / config_hash / row["relative_path"]
        if not artifact_path.exists():
            raise ValueError(f"{route_id} missing bounded artifact {artifact_path}")
        if artifact_path.stat().st_size != size:
            raise ValueError(f"{route_id} bounded artifact size mismatch")
        if sha256_file(artifact_path) != row["sha256"]:
            raise ValueError(f"{route_id} bounded artifact sha256 mismatch")
    if seen != set(range(32)):
        raise ValueError(f"{route_id} bounded artifact graph indices mismatch")
    return total_size


def validate_bounded_audit(payload: dict[str, Any]) -> dict[str, Any]:
    audit_path = ROOT / payload["bounded_smoke_audit_path"]
    if sha256_file(audit_path) != payload["bounded_smoke_audit_sha256"]:
        raise ValueError("bounded-smoke audit digest mismatch")
    audit = load_json(audit_path)
    if audit.get("status") != "passed":
        raise ValueError("bounded-smoke audit did not pass")
    if not str(audit.get("git_commit", "")).startswith(EXPECTED_SETTINGS_LOCK_COMMIT):
        raise ValueError("bounded-smoke audit git_commit mismatch")
    if audit.get("git_tree_hash") != EXPECTED_SETTINGS_LOCK_TREE:
        raise ValueError("bounded-smoke audit git_tree mismatch")
    checks = audit.get("checks", {})
    for key, value in checks.items():
        if value is not True:
            raise ValueError(f"bounded-smoke audit check failed: {key}")
    global_expected = {
        "cpu_only": True,
        "cuda_invoked": False,
        "training_invoked": False,
        "evaluator_invoked": False,
        "checkpoint_created": False,
        "full_cache_created": False,
        "v2_cache_modified": False,
        "smoke_scope_rejected_for_full_training": True,
    }
    for key, value in global_expected.items():
        if audit["global"].get(key) != value:
            raise ValueError(f"bounded-smoke audit global {key} mismatch")
    sections = {
        "corrected_current_k3r6_v3": audit["corrected"],
        "reconstruction_gine_cc_r11_v3": audit["reconstruction"],
    }
    bounded_sizes: dict[str, int] = {}
    for route_id, section in sections.items():
        expected = EXPECTED_ROUTES[route_id]
        _expect(section, "graph_count", 32)
        _expect(section, "artifact_count", 32)
        _expect(section, "preprocessing_id", expected["preprocessing_id"])
        _expect(section, "cache_scope", "bounded_smoke")
        _expect(section, "hop_levels_present", expected["hop_levels_present"])
        _expect(section, "cc_bins", expected["cc_bins"])
        _expect(section, "cc_channels", expected["cc_channels"])
        _expect(section, "validation_write_free", True)
        if section.get("root_digest_before") != section.get("root_digest_after"):
            raise ValueError(f"{route_id} bounded validation was not write-free")
        manifest = _validate_manifest(section, route_id)
        bounded_sizes[route_id] = _validate_artifact_csv(route_id, expected["preprocessing_id"], section["config_hash"])
        if route_id == "corrected_current_k3r6_v3" and section.get("path_edges_built") != section.get("path_edges_consumed"):
            raise ValueError("corrected path edges built/consumed mismatch")
        if route_id == "reconstruction_gine_cc_r11_v3" and section.get("not_exact_reproduction") is not True:
            raise ValueError("reconstruction bounded audit must remain non-exact")
        if manifest.get("config_hash") != section["config_hash"]:
            raise ValueError(f"{route_id} bounded manifest/config hash mismatch")
    return {
        "audit_path": str(audit_path.relative_to(ROOT)),
        "audit_sha256": sha256_file(audit_path),
        "bounded_cache_content_bytes": bounded_sizes,
    }


def validate_payload(payload: dict[str, Any], *, route: str | None = None) -> dict[str, Any]:
    _expect(payload, "approval_schema_version", 1)
    _expect(payload, "approval_status", "approved_cache_build_only")
    _expect(payload, "approval_scope", "exact_preprocessing_specs_only")
    _expect(payload, "settings_lock_commit", EXPECTED_SETTINGS_LOCK_COMMIT)
    _expect(payload, "settings_lock_tree", EXPECTED_SETTINGS_LOCK_TREE)
    _expect(payload, "bounded_smoke_audit_sha256", EXPECTED_AUDIT_SHA256)
    _expect(payload, "historical_82_22_reproduced", False)
    _expect(payload, "paper_exact_reproduction_approved", False)
    _expect(payload, "full_cache_build_approved", True)
    _expect(payload, "seed0_integration_approved", False)
    _expect(payload, "gpu_training_approved", False)
    _expect(payload, "full_cache_build_complete", False)
    _expect(payload, "gpu_training_ready", False)
    tree = git("rev-parse", f"{EXPECTED_SETTINGS_LOCK_COMMIT}^{{tree}}")
    if tree != EXPECTED_SETTINGS_LOCK_TREE:
        raise ValueError("settings-lock commit/tree validation failed")
    if set(payload.get("prohibited_operations", [])) != REQUIRED_PROHIBITIONS:
        raise ValueError("prohibited_operations mismatch")
    routes = _route_map(payload)
    if set(routes) != set(EXPECTED_ROUTES):
        raise ValueError("approval must contain exactly the two approved routes")
    selected = [route] if route else sorted(EXPECTED_ROUTES)
    route_results = {}
    for route_id in selected:
        if route_id not in EXPECTED_ROUTES:
            raise ValueError(f"unknown approved route: {route_id}")
        route_results[route_id] = _validate_route(routes[route_id], EXPECTED_ROUTES[route_id])
    bounded = validate_bounded_audit(payload)
    return {
        "approval_validation_status": "passed",
        "settings_lock_commit": EXPECTED_SETTINGS_LOCK_COMMIT,
        "settings_lock_tree": EXPECTED_SETTINGS_LOCK_TREE,
        "routes": route_results,
        **bounded,
    }


def _git_status_short() -> str:
    return git("status", "--short")


def _active_lock(lock_path: Path) -> bool:
    if not lock_path.exists():
        return False
    import fcntl

    with lock_path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


def route_preflight(route_id: str, validation: dict[str, Any]) -> dict[str, Any]:
    if route_id not in EXPECTED_ROUTES:
        raise ValueError(f"unknown approved route: {route_id}")
    route = validation["routes"][route_id]
    target_root = ROOT / "cache" / "molhiv" / "prepared_v3" / route["preprocessing_id"] / route["config_hash"]
    bounded_bytes = int(validation["bounded_cache_content_bytes"][route_id])
    estimated_cache_bytes = int((bounded_bytes / 32.0) * EXPECTED_GRAPH_COUNT)
    required_free_bytes = max(3 * estimated_cache_bytes, estimated_cache_bytes + 2 * GI_B)
    stat = os.statvfs(target_root.parent if target_root.parent.exists() else ROOT)
    free_bytes = int(stat.f_bavail * stat.f_frsize)
    active_lock = _active_lock(target_root / "build.lock")
    canonical_config_sha256 = route["canonical_config_sha256"]
    return {
        "audit_schema_version": 1,
        "route_id": route_id,
        "approval_file": str(APPROVAL_PATH.relative_to(ROOT)),
        "approval_file_sha256": sha256_file(APPROVAL_PATH),
        "approval_validation_status": validation["approval_validation_status"],
        "git_commit": git("rev-parse", "HEAD"),
        "git_tree_hash": git("rev-parse", "HEAD^{tree}"),
        "worktree_dirty": bool(_git_status_short()),
        "worktree_status": _git_status_short(),
        "preprocessing_id": route["preprocessing_id"],
        "config_hash": route["config_hash"],
        "canonical_config_sha256": canonical_config_sha256,
        "cache_root": str(target_root),
        "cache_scope": "full_dataset",
        "expected_graph_count": EXPECTED_GRAPH_COUNT,
        "device": "cpu",
        "disk_filesystem": target_root.anchor or "/",
        "free_bytes_before": free_bytes,
        "bounded_cache_content_bytes": bounded_bytes,
        "estimated_cache_bytes": estimated_cache_bytes,
        "required_free_bytes": required_free_bytes,
        "free_bytes_sufficient": free_bytes >= required_free_bytes,
        "required_free_bytes_formula": "max(3 * estimated_cache_bytes, estimated_cache_bytes + 2 GiB)",
        "active_builder_lock": active_lock,
        "started_at": "",
        "finished_at": "",
        "duration_sec": 0.0,
        "build_status": "preflight_passed" if free_bytes >= required_free_bytes and not active_lock else "preflight_rejected",
        "strict_validation_status": "not_run",
        "artifact_count": 0,
        "missing_count": 0,
        "extra_count": 0,
        "duplicate_count": 0,
        "zero_byte_count": 0,
        "corrupt_count": 0,
        "metadata_mismatch_count": 0,
        "source_graph_digest_validation": "not_run",
        "hop_levels_present": EXPECTED_ROUTES[route_id]["hop_levels_present"],
        "cc_bins": EXPECTED_ROUTES[route_id]["cc_bins"],
        "cc_channels": EXPECTED_ROUTES[route_id]["cc_channels"],
        "num_original_directed_edges": 0,
        "num_path_support_edges_built": 0,
        "num_path_support_edges_consumed": 0,
        "num_cycles": 0,
        "num_raw_cycle_node_incidences": 0,
        "num_unique_node_length_memberships": 0,
        "num_directed_cycle_co_membership_pair_occurrences": 0,
        "num_serialized_cc_support_edges": 0,
        "cc_edge_payload_present": False,
        "cc_edge_payload_consumed": False,
        "cc_feature_payload_consumed": bool(EXPECTED_ROUTES[route_id]["cc_channels"]),
        "cc_count_metadata_semantics_version": CC_COUNT_METADATA_SEMANTICS_VERSION,
        "legacy_num_cc_memberships": "",
        "actual_cache_bytes": 0,
        "free_bytes_after": free_bytes,
        "training_invoked": False,
        "evaluator_invoked": False,
        "checkpoint_created": False,
        "cuda_invoked": False,
    }


def inspect_full_cache(route_id: str, preflight: dict[str, Any]) -> dict[str, Any]:
    root = Path(preflight["cache_root"])
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return {
            **preflight,
            "build_status": "not_built",
            "strict_validation_status": "missing_manifest",
            "actual_cache_bytes": sum(path.stat().st_size for path in root.rglob("*") if path.is_file()) if root.exists() else 0,
            "free_bytes_after": preflight["free_bytes_before"],
        }
    manifest = load_json(manifest_path)
    artifact_dir = root / "artifacts"
    files = list(artifact_dir.glob("graph_*.pt")) if artifact_dir.exists() else []
    zero = sum(1 for path in files if path.stat().st_size == 0)
    actual_bytes = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    stat = os.statvfs(root)
    normalized_cc_counts = normalize_cc_count_metadata(manifest)
    audit_counts = D8C1_AUDIT_DERIVED_CC_COUNTS.get(route_id, {})
    raw_incidences = int(manifest.get("num_raw_cycle_node_incidences", 0) or 0)
    unique_memberships = int(manifest.get("num_unique_node_length_memberships", 0) or 0)
    serialized_edges = int(manifest.get("num_serialized_cc_support_edges", 0) or 0)
    if raw_incidences == 0 and audit_counts:
        raw_incidences = audit_counts["num_raw_cycle_node_incidences"]
    if unique_memberships == 0 and audit_counts:
        unique_memberships = audit_counts["num_unique_node_length_memberships"]
    if "num_serialized_cc_support_edges" not in manifest and audit_counts:
        serialized_edges = audit_counts["num_serialized_cc_support_edges"]
    return {
        **preflight,
        "build_status": manifest.get("build_status", "unknown"),
        "strict_validation_status": manifest.get("validation_status", "unknown"),
        "artifact_count": len(files),
        "missing_count": int(manifest.get("missing_graph_count", EXPECTED_GRAPH_COUNT - len(files))),
        "extra_count": int(manifest.get("extra_graph_count", 0)),
        "duplicate_count": int(manifest.get("duplicate_graph_count", 0)),
        "zero_byte_count": int(manifest.get("zero_byte_count", zero)),
        "corrupt_count": int(manifest.get("corrupt_count", 0)),
        "metadata_mismatch_count": int(manifest.get("metadata_mismatch_count", 0)),
        "source_graph_digest_validation": manifest.get("source_graph_digest_validation", ""),
        "hop_levels_present": manifest.get("hop_levels_present", preflight["hop_levels_present"]),
        "cc_bins": manifest.get("cc_length_bins", preflight["cc_bins"]),
        "cc_channels": manifest.get("cc_channels", preflight["cc_channels"]),
        "num_original_directed_edges": int(manifest.get("num_original_directed_edges", 0)),
        "num_path_support_edges_built": int(manifest.get("num_path_support_edges_built", 0)),
        "num_path_support_edges_consumed": int(manifest.get("num_path_support_edges_consumed", 0)),
        "num_cycles": int(manifest.get("num_cycles", 0)),
        "num_raw_cycle_node_incidences": raw_incidences,
        "num_unique_node_length_memberships": unique_memberships,
        "num_directed_cycle_co_membership_pair_occurrences": normalized_cc_counts[
            "num_directed_cycle_co_membership_pair_occurrences"
        ],
        "num_serialized_cc_support_edges": serialized_edges,
        "cc_edge_payload_present": False,
        "cc_edge_payload_consumed": False,
        "cc_feature_payload_consumed": bool(manifest.get("cc_enabled", EXPECTED_ROUTES[route_id]["cc_channels"])),
        "cc_count_metadata_semantics_version": normalized_cc_counts["cc_count_metadata_semantics_version"],
        "legacy_num_cc_memberships": normalized_cc_counts.get("legacy_num_cc_memberships", ""),
        "actual_cache_bytes": actual_bytes,
        "free_bytes_after": int(stat.f_bavail * stat.f_frsize),
    }


def _write_output(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate MolHIV full V3 cache-build-only approval.")
    parser.add_argument("--approval", default=str(APPROVAL_PATH))
    parser.add_argument("--route", default="")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    approval_path = Path(args.approval)
    payload = load_yaml(approval_path)
    validation = validate_payload(payload, route=args.route or None)
    result: dict[str, Any] = validation
    if args.route:
        result = route_preflight(args.route, validation)
        if not args.preflight_only:
            result = inspect_full_cache(args.route, result)
        if result.get("build_status") == "preflight_rejected":
            if args.output:
                _write_output(Path(args.output), result)
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            raise SystemExit("preflight rejected: insufficient free bytes or active builder lock")
    if args.output:
        _write_output(Path(args.output), result)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"approval_validation_status={result.get('approval_validation_status', 'passed')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
