from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import yaml

import experiments.run_molhiv as molhiv
from scripts import validate_molhiv_full_cache_approval as approval


ROOT = Path(__file__).resolve().parents[2]


def _payload():
    return approval.load_yaml(ROOT / "configs" / "molhiv_full_cache_build_approval.yaml")


def _expect_invalid(payload, text: str) -> None:
    try:
        approval.validate_payload(payload)
    except ValueError as exc:
        assert text in str(exc)
    else:
        raise AssertionError(f"expected approval validation failure containing {text!r}")


def _tmp_audit(payload, mutate):
    root = ROOT / "tmp" / "tests"
    root.mkdir(parents=True, exist_ok=True)
    tmpdir = tempfile.TemporaryDirectory(dir=root)
    path = Path(tmpdir.name) / "audit.json"
    audit = approval.load_json(ROOT / payload["bounded_smoke_audit_path"])
    mutate(audit)
    path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    payload["bounded_smoke_audit_path"] = str(path.relative_to(ROOT))
    payload["bounded_smoke_audit_sha256"] = approval.sha256_file(path)
    return tmpdir


def test_valid_approval_yaml_passes():
    result = approval.validate_payload(_payload())
    assert result["approval_validation_status"] == "passed"
    assert set(result["routes"]) == {"corrected_current_k3r6_v3", "reconstruction_gine_cc_r11_v3"}


def test_only_two_exact_routes_are_approved():
    payload = _payload()
    routes = {route["route_id"]: route for route in payload["approved_routes"]}
    assert set(routes) == set(approval.EXPECTED_ROUTES)
    assert len(routes) == 2


def test_wildcard_and_unknown_route_rejected():
    payload = _payload()
    payload["approved_routes"].append({"route_id": "*"})
    _expect_invalid(payload, "wildcard route approval")
    payload = _payload()
    payload["approved_routes"].append(copy.deepcopy(payload["approved_routes"][0]))
    payload["approved_routes"][-1]["route_id"] = "extra_route"
    _expect_invalid(payload, "exactly the two approved routes")


def test_reconstruction_exact_reproduction_claim_rejected():
    payload = _payload()
    route = next(route for route in payload["approved_routes"] if route["route_id"] == "reconstruction_gine_cc_r11_v3")
    route["not_exact_reproduction"] = False
    _expect_invalid(payload, "not_exact_reproduction")


def test_gpu_seed0_and_training_approval_true_rejected():
    payload = _payload()
    payload["gpu_training_approved"] = True
    _expect_invalid(payload, "gpu_training_approved")
    payload = _payload()
    payload["seed0_integration_approved"] = True
    _expect_invalid(payload, "seed0_integration_approved")
    payload = _payload()
    payload["approved_routes"][0]["training_allowed"] = True
    _expect_invalid(payload, "training_allowed")


def test_wrong_settings_lock_commit_and_tree_rejected():
    payload = _payload()
    payload["settings_lock_commit"] = "deadbee"
    _expect_invalid(payload, "settings_lock_commit")
    payload = _payload()
    payload["settings_lock_tree"] = "0" * 40
    _expect_invalid(payload, "settings_lock_tree")


def test_wrong_bounded_smoke_audit_digest_rejected():
    payload = _payload()
    payload["bounded_smoke_audit_sha256"] = "0" * 64
    _expect_invalid(payload, "bounded_smoke_audit_sha256")


def test_bounded_smoke_failure_rejects_approval():
    payload = _payload()
    tmpdir = _tmp_audit(payload, lambda audit: audit.__setitem__("status", "failed"))
    original = approval.EXPECTED_AUDIT_SHA256
    try:
        approval.EXPECTED_AUDIT_SHA256 = payload["bounded_smoke_audit_sha256"]
        _expect_invalid(payload, "bounded-smoke audit did not pass")
    finally:
        approval.EXPECTED_AUDIT_SHA256 = original
        tmpdir.cleanup()


def test_route_preprocessing_contract_mismatch_rejected():
    payload = _payload()
    payload["approved_routes"][0]["preprocessing_id"] = "path_none__cc_none"
    _expect_invalid(payload, "preprocessing_id")


def test_config_hash_in_route_rejected_without_semantic_validation():
    payload = _payload()
    payload["approved_routes"][0]["config_hash"] = "bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c"
    _expect_invalid(payload, "config hashes in approval routes are rejected")


def test_preflight_estimate_derives_from_bounded_smoke_and_formula_is_conservative():
    validation = approval.validate_payload(_payload(), route="corrected_current_k3r6_v3")
    preflight = approval.route_preflight("corrected_current_k3r6_v3", validation)
    expected = int((validation["bounded_cache_content_bytes"]["corrected_current_k3r6_v3"] / 32.0) * 41127)
    assert preflight["expected_graph_count"] == 41127
    assert preflight["cache_scope"] == "full_dataset"
    assert preflight["estimated_cache_bytes"] == expected
    assert preflight["required_free_bytes"] == max(3 * expected, expected + 2 * approval.GI_B)
    assert "smoke_prepared_v3" not in preflight["cache_root"]
    assert "/prepared_v3/" in preflight["cache_root"]


def test_full_cache_approval_audit_uses_precise_cc_count_fields():
    validation = approval.validate_payload(_payload(), route="corrected_current_k3r6_v3")
    preflight = approval.route_preflight("corrected_current_k3r6_v3", validation)
    assert "num_cc_memberships" not in preflight
    for field in (
        "num_raw_cycle_node_incidences",
        "num_unique_node_length_memberships",
        "num_directed_cycle_co_membership_pair_occurrences",
        "num_serialized_cc_support_edges",
        "cc_count_metadata_semantics_version",
        "legacy_num_cc_memberships",
    ):
        assert field in preflight


def test_preflight_insufficient_disk_and_active_lock_reject_before_build():
    validation = approval.validate_payload(_payload(), route="corrected_current_k3r6_v3")
    original_statvfs = approval.os.statvfs
    original_lock = approval._active_lock

    class TinyStat:
        f_bavail = 1
        f_frsize = 1

    try:
        approval.os.statvfs = lambda _path: TinyStat()
        low_disk = approval.route_preflight("corrected_current_k3r6_v3", validation)
        assert low_disk["build_status"] == "preflight_rejected"
        approval.os.statvfs = original_statvfs
        approval._active_lock = lambda _path: True
        locked = approval.route_preflight("corrected_current_k3r6_v3", validation)
        assert locked["active_builder_lock"] is True
        assert locked["build_status"] == "preflight_rejected"
    finally:
        approval.os.statvfs = original_statvfs
        approval._active_lock = original_lock


def test_full_cache_gate_values_remain_cache_build_only():
    payload = _payload()
    assert payload["full_cache_build_approved"] is True
    assert payload["full_cache_build_complete"] is False
    assert payload["seed0_integration_approved"] is False
    assert payload["gpu_training_approved"] is False
    assert payload["gpu_training_ready"] is False
    assert payload["paper_exact_reproduction_approved"] is False


def test_full_precompute_requires_approval_flag_and_constructs_no_model_optimizer_or_evaluator():
    indices = list(range(molhiv.MOLHIV_NUM_GRAPHS))
    (ROOT / "tmp" / "tests").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        try:
            molhiv.prepare_dataset(
                object(),
                indices,
                variant="corrected_full_cem_K3_R6",
                path_radius=3,
                cycle_radius=6,
                cache_dir=tmp,
                precompute_cache_only=True,
                cache_scope="full_dataset",
            )
        except RuntimeError as exc:
            assert "explicit full-cache approval" in str(exc)
        else:
            raise AssertionError("full V3 precompute should require explicit approval")

        calls = {"build": 0}
        original_build = molhiv.build_v3_cache

        def fake_build_v3_cache(**kwargs):
            calls["build"] += 1
            assert kwargs["cache_scope"] == "full_dataset"
            assert len(kwargs["indices"]) == molhiv.MOLHIV_NUM_GRAPHS
            return {
                "cache_complete": True,
                "artifact_count": molhiv.MOLHIV_NUM_GRAPHS,
                "cache_state": "built",
                "source_graph_digest_validation": "ok",
            }

        try:
            molhiv.build_v3_cache = fake_build_v3_cache
            _, meta = molhiv.prepare_dataset(
                object(),
                indices,
                variant="corrected_full_cem_K3_R6",
                path_radius=3,
                cycle_radius=6,
                cache_dir=tmp,
                precompute_cache_only=True,
                allow_full_v3_cache_build=True,
                cache_scope="full_dataset",
            )
        finally:
            molhiv.build_v3_cache = original_build
        assert calls["build"] == 1
        assert meta["cache_complete"] is True


def test_full_validation_never_builds_or_repairs():
    indices = list(range(molhiv.MOLHIV_NUM_GRAPHS))
    (ROOT / "tmp" / "tests").mkdir(parents=True, exist_ok=True)
    calls = {"validate": 0}
    original_validate = molhiv.validate_v3_cache
    original_build = molhiv.build_v3_cache

    def fake_validate_v3_cache(**kwargs):
        calls["validate"] += 1
        assert kwargs["cache_scope"] == "full_dataset"
        assert kwargs["write_validation"] is False
        return {
            "cache_complete": True,
            "cache_validation_status": "valid",
            "artifact_count": molhiv.MOLHIV_NUM_GRAPHS,
            "source_graph_digest_validation": "ok",
        }

    def fail_build(**_kwargs):
        raise AssertionError("full validation must not build or repair")

    try:
        molhiv.validate_v3_cache = fake_validate_v3_cache
        molhiv.build_v3_cache = fail_build
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
            rows, meta = molhiv.prepare_dataset(
                object(),
                indices,
                variant="reconstruction_gine_cc_lenbin_R11",
                path_radius=3,
                cycle_radius=11,
                cache_dir=tmp,
                validate_cache_only=True,
                cache_scope="full_dataset",
            )
    finally:
        molhiv.validate_v3_cache = original_validate
        molhiv.build_v3_cache = original_build
    assert rows == []
    assert calls["validate"] == 1
    assert meta["cache_validation_status"] == "valid"


def test_approval_yaml_has_no_timestamps_in_semantic_identity():
    text = (ROOT / "configs" / "molhiv_full_cache_build_approval.yaml").read_text(encoding="utf-8")
    payload = yaml.safe_load(text)
    assert payload["approved_at_policy"] == "no_timestamp_in_semantic_cache_identity"
    for route in payload["approved_routes"]:
        assert "timestamp" not in json.dumps(route).lower()
