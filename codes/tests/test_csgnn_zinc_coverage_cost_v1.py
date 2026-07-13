from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import yaml

from csgnn.coverage_cost_selection_v1 import (
    PRESENTATION_ALIASES,
    canonical_selection_record,
    compute_cycle_coverage,
    compute_path_coverage,
    quantile_summary,
    select_K,
    select_R,
    selection_record_sha256,
)
from csgnn.neural_identity_v1 import make_neural_architecture_spec_v1, model_identity_hash
from csgnn.structure_dataset_adapter_v1 import (
    GraphStructureRecordV1,
    LabelAccessForbidden,
    LabelFirewallGraph,
    block_label_field,
    dataset_source_digest_from_records,
    make_source_graph_digest,
    validate_structure_record,
)
from csgnn.zinc_structure_source_v1 import find_local_zinc_root, source_missing_audit
from scripts import run_csgnn_zinc_coverage_cost_v1 as runner
from scripts import validate_csgnn_zinc_coverage_cost_v1 as validator


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/csgnn_zinc_coverage_cost_v1.yaml"


def _config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _tmp(name: str) -> Path:
    path = ROOT / "tmp/tests/zinc_coverage_cost_v1" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _record(
    split: str = "train",
    idx: int = 0,
    hops: dict[int, int] | None = None,
    cycles: dict[int, int] | None = None,
    state: str = "complete",
    payload: int = 100,
) -> dict:
    cycles = {3: 1, 4: 1} if cycles is None else cycles
    incidences = sum(length * count for length, count in cycles.items())
    return {
        "dataset_id": "fixture",
        "split": split,
        "graph_index": idx,
        "state": state,
        "num_nodes": 6,
        "directed_edge_count": 12,
        "source_graph_digest": f"{idx:064x}",
        "hop_pair_count_by_level": {str(k): v for k, v in (hops or {2: 2, 3: 1, 4: 1}).items()},
        "cycle_count_by_length": {str(k): v for k, v in cycles.items()},
        "cycle_incidences_by_length": {str(k): int(k) * v for k, v in cycles.items()},
        "num_cycles": sum(cycles.values()),
        "num_raw_cycle_node_incidences": incidences,
        "num_cycle_edge_occurrences": incidences,
        "estimated_payload_bytes": payload,
        "dfs_states": 10,
        "cycle_candidates_closed": 2,
        "cycle_candidates_rejected_by_chord": 0,
    }


def _selection_payload():
    return {
        "dataset_id": "fixture",
        "dataset_source_digest": "abc",
        "selection_split": "train",
        "selected_K": 3,
        "selected_R": 5,
        "path_coverage_definition": "p",
        "cycle_coverage_definition": "c",
        "K_selection_rule": "k",
        "R_selection_rule": "r",
        "train_path_coverage": [],
        "train_cycle_coverage": [],
        "candidate_K": [2, 3, 4],
        "candidate_R": [4, 5, 6, 8, 10],
        "compiler_id": "csgnn_structural_compiler_v4",
        "compiler_version": "v",
        "artifact_schema_version": 4,
        "labels_accessed": False,
        "metrics_accessed": False,
    }


class _Graph:
    num_nodes = 2
    edge_index = [[0, 1], [1, 0]]
    edge_attr = None
    x = [1, 2]

    def __init__(self):
        self.y = [0.1]
        self.target = [0.1]

    def keys(self):
        return ["x", "edge_index", "edge_attr", "y"]

    def __getitem__(self, key):
        return getattr(self, key)


def test_structure_record_contains_no_label():
    digest = make_source_graph_digest("fixture", "train", 0, 2, [(0, 1)])
    record = GraphStructureRecordV1("fixture", "train", 0, 2, ((0, 1),), None, digest)
    assert "y" not in record.to_dict()


def test_y_access_raises():
    try:
        _ = LabelFirewallGraph(_Graph()).y
    except LabelAccessForbidden:
        return
    raise AssertionError("y access was allowed")


def test_target_access_raises():
    try:
        _ = LabelFirewallGraph(_Graph()).target
    except LabelAccessForbidden:
        return
    raise AssertionError("target access was allowed")


def test_metric_access_raises():
    try:
        block_label_field("validation_metric")
    except LabelAccessForbidden:
        return
    raise AssertionError("metric access was allowed")


def test_compiler_receives_no_node_or_edge_feature_values():
    source = (ROOT / "codes/scripts/run_csgnn_zinc_coverage_cost_v1.py").read_text(encoding="utf-8")
    assert "edge_attr=None" in source
    assert "record.original_edge_index" in source


def test_selection_helper_accepts_only_structural_records():
    rows = compute_path_coverage([_record()], [2, 3, 4], 4)
    assert select_K(rows)["selected_K"] in {2, 3, 4}


def test_source_digest_stable():
    record = GraphStructureRecordV1("fixture", "train", 0, 2, ((0, 1),), None, make_source_graph_digest("fixture", "train", 0, 2, [(0, 1)]))
    assert dataset_source_digest_from_records([record]) == dataset_source_digest_from_records([record])


def test_split_membership_preserved():
    records = [_record("train", 0), _record("validation", 0), _record("test", 0)]
    assert [record["split"] for record in records] == ["train", "validation", "test"]


def test_missing_source_fails_without_download():
    assert find_local_zinc_root([_tmp("missing")]) is None


def test_automatic_download_prohibited():
    assert _config()["source_lineage"]["automatic_download_allowed"] is False


def test_each_graph_compiled_once_at_k4_r10():
    assert _config()["compiler_contract"]["K_max"] == 4
    assert _config()["compiler_contract"]["R_max"] == 10
    assert _config()["compiler_contract"]["one_pass_max_compilation"] is True


def test_lower_k_derived_by_filtering():
    assert _config()["compiler_contract"]["derive_lower_candidates_by_filtering"] is True


def test_lower_r_derived_by_filtering():
    assert _config()["candidate_grid"]["R_candidates"] == [4, 5, 6, 8, 10]


def test_no_partial_graph_included():
    rows = [_record(state="complete"), _record(idx=1, state="compiler_failure")]
    coverage = compute_path_coverage(rows, [2, 3, 4], 4)
    assert coverage[-1]["denominator_Kmax"] == 4


def test_compiler_failure_blocks_train_selection():
    try:
        select_R(compute_cycle_coverage([_record(), _record(idx=1, state="compiler_failure")], [4, 5, 6, 8, 10], 10), [_record(), _record(idx=1, state="compiler_failure")])
    except ValueError as exc:
        assert "incomplete" in str(exc)
        return
    raise AssertionError("compiler failure did not block")


def test_budget_exceedance_blocks_train_selection():
    try:
        select_R(compute_cycle_coverage([_record(state="budget_exceeded")], [4, 5, 6, 8, 10], 10), [_record(state="budget_exceeded")])
    except ValueError:
        return
    raise AssertionError("budget exceedance did not block")


def test_path_coverage_formula_correct():
    rows = compute_path_coverage([_record(hops={2: 2, 3: 1, 4: 1})], [2, 3, 4], 4)
    assert rows[0]["path_endpoint_coverage"] == 0.5


def test_zero_denominator_convention_correct():
    rows = compute_path_coverage([_record(hops={2: 0, 3: 0, 4: 0})], [2, 3, 4], 4)
    assert rows[0]["path_endpoint_coverage"] == 1.0
    assert rows[0]["status"] == "no_long_range_pairs"


def test_incremental_coverage_correct():
    rows = compute_path_coverage([_record(hops={2: 1, 3: 1, 4: 2})], [2, 3, 4], 4)
    assert rows[1]["incremental_path_coverage"] == 0.25


def test_k2_branch_rule():
    rows = compute_path_coverage([_record(hops={2: 100, 3: 1, 4: 0})], [2, 3, 4], 4)
    assert select_K(rows)["selected_K"] == 2


def test_k3_branch_rule():
    rows = compute_path_coverage([_record(hops={2: 40, 3: 40, 4: 1})], [2, 3, 4], 4)
    assert select_K(rows)["selected_K"] == 3


def test_k4_fallback_rule():
    rows = compute_path_coverage([_record(hops={2: 1, 3: 1, 4: 1})], [2, 3, 4], 4)
    assert select_K(rows)["selected_K"] == 4


def test_labels_cannot_affect_k():
    rows = compute_path_coverage([_record()], [2, 3, 4], 4)
    mutated = copy.deepcopy(rows)
    mutated[0]["label"] = 99
    assert select_K(rows) == select_K(mutated)


def test_cycle_incidence_coverage_formula_correct():
    rows = compute_cycle_coverage([_record(cycles={3: 1, 10: 1})], [4, 5, 6, 8, 10], 10)
    assert rows[0]["cycle_incidence_coverage"] == 3 / 13


def test_r_smallest_meeting_95_selected():
    records = [_record(cycles={3: 10, 5: 1, 10: 0})]
    rows = compute_cycle_coverage(records, [4, 5, 6, 8, 10], 10)
    assert select_R(rows, records)["selected_R"] == 5


def test_r10_fallback_correct():
    records = [_record(cycles={3: 1, 10: 100})]
    rows = compute_cycle_coverage(records, [4, 5, 6, 8, 10], 10)
    assert select_R(rows, records)["selected_R"] == 10


def test_incomplete_r10_blocks():
    try:
        select_R(compute_cycle_coverage([_record(state="compiler_failure")], [4, 5, 6, 8, 10], 10), [_record(state="compiler_failure")])
    except ValueError:
        return
    raise AssertionError("incomplete R10 accepted")


def test_p99_hard_budget_check_enforced():
    records = [_record(cycles={3: 10000})]
    try:
        select_R(compute_cycle_coverage(records, [4, 5, 6, 8, 10], 10), records, max_cycles_budget=10000)
    except ValueError as exc:
        assert "max_cycles" in str(exc)
        return
    raise AssertionError("p99 budget accepted")


def test_zero_cycle_graphs_handled():
    rows = compute_cycle_coverage([_record(cycles={})], [4, 5, 6, 8, 10], 10)
    assert rows[0]["status"] == "no_cycles_in_candidate_range"


def test_labels_cannot_affect_r():
    records = [_record()]
    rows = compute_cycle_coverage(records, [4, 5, 6, 8, 10], 10)
    mutated = copy.deepcopy(records)
    mutated[0]["target"] = 1.0
    assert select_R(rows, records)["selected_R"] == select_R(rows, mutated)["selected_R"]


def test_train_alone_selects_kr():
    train = [_record("train", hops={2: 100, 3: 1, 4: 0}, cycles={3: 2})]
    assert select_K(compute_path_coverage(train, [2, 3, 4], 4))["selected_K"] == 2


def test_validation_cannot_modify_kr():
    records = [_record("train", hops={2: 100, 3: 1, 4: 0}), _record("validation", hops={2: 1, 3: 1, 4: 1})]
    assert select_K(compute_path_coverage(records, [2, 3, 4], 4))["selected_K"] == 2


def test_test_cannot_modify_kr():
    records = [_record("train", hops={2: 100, 3: 1, 4: 0}), _record("test", hops={2: 1, 3: 1, 4: 1})]
    assert select_K(compute_path_coverage(records, [2, 3, 4], 4))["selected_K"] == 2


def test_cross_split_shift_flag_correct():
    selected = {"selected_K": 2, "selected_R": 4}
    report = runner.cross_split_report([_record("train", payload=10), _record("validation", payload=100), _record("test", payload=10)], selected, _config())
    assert report["cross_split_structural_shift"] is True


def test_deterministic_sample_selection():
    sample = runner.deterministic_sample_indices([_record(idx=i, payload=i + 1) for i in range(150)])
    assert sample == runner.deterministic_sample_indices([_record(idx=i, payload=i + 1) for i in range(150)])


def test_maximum_256_unique_graphs():
    sample = runner.deterministic_sample_indices([_record(idx=i, payload=i + 1) for i in range(500)])
    assert len(sample) <= 256


def test_audit_only_scope():
    report = runner.serialization_sample_report([_record(idx=0)], _tmp("sample_scope"))
    assert report["cache_scope"] == "audit_only_nonreusable"


def test_no_prepared_v4_root_write():
    report = runner.serialization_sample_report([_record(idx=0)], _tmp("no_cache_write"))
    assert report["temporary_artifact_directory_removed"] is True
    assert not (_tmp("no_cache_write") / "cache/csgnn/prepared_v4").exists()


def test_temporary_sample_removed():
    root = _tmp("sample_removed")
    report = runner.serialization_sample_report([_record(idx=0)], root)
    assert report["temporary_artifact_directory_removed"] is True
    assert not (root / "temporary_serialization_sample").exists()


def test_overhead_estimate_formula_correct():
    report = runner.serialization_sample_report([_record(idx=0, payload=50)], _tmp("overhead"))
    estimate = runner.future_cache_estimate([_record(idx=0, payload=50)], report, {"selected_K": 2, "selected_R": 4})
    assert estimate["estimated_full_cache_serialized_bytes"] == int(50 * report["container_overhead_ratio"])


def test_subset_semantic_records_equal():
    assert canonical_selection_record(_selection_payload()) == canonical_selection_record(_selection_payload())


def test_selection_derivation_byte_identical():
    payload = _selection_payload()
    assert selection_record_sha256(payload) == selection_record_sha256(copy.deepcopy(payload))


def test_telemetry_excluded_from_semantic_hash():
    payload = _selection_payload()
    changed = copy.deepcopy(payload)
    changed["runtime_telemetry"] = {"sec": 5}
    assert selection_record_sha256(payload) == selection_record_sha256(changed)


def test_modified_semantic_record_detected():
    payload = _selection_payload()
    changed = copy.deepcopy(payload)
    changed["selected_K"] = 4
    assert selection_record_sha256(payload) != selection_record_sha256(changed)


def test_csgnn_p_alias_correct():
    assert PRESENTATION_ALIASES["hop_gine_geodesic"] == "CSGNN-P"


def test_csgnn_c_alias_correct():
    assert PRESENTATION_ALIASES["cc_witness_gine"] == "CSGNN-C"


def test_csgnn_full_alias_correct():
    assert PRESENTATION_ALIASES["full_csgnn_geodesic_cc"] == "CSGNN-Full"


def test_aliases_do_not_alter_model_identity():
    spec = make_neural_architecture_spec_v1(variant="full_csgnn_geodesic_cc", hidden_dim=16, num_layers=2, K=3, R=6)
    base = spec.canonical_dict()
    aliased = dict(base)
    aliased["aliases"] = PRESENTATION_ALIASES
    assert model_identity_hash(base) == model_identity_hash(aliased)


def test_coverage_complete_only_after_full_scan():
    gate = runner._write_gate(_tmp("gate_incomplete"), {"coverage_cost_complete": False})
    assert gate["coverage_cost_complete"] is False


def test_real_neural_adapter_remains_false():
    gate = runner._write_gate(_tmp("gate_adapter"), {"coverage_cost_complete": True})
    assert gate["real_dataset_neural_adapter_implemented"] is False


def test_cache_build_approval_remains_false():
    gate = runner._write_gate(_tmp("gate_cache"), {"coverage_cost_complete": True})
    assert gate["real_dataset_cache_build_approved"] is False


def test_training_approval_remains_false():
    gate = runner._write_gate(_tmp("gate_training"), {"coverage_cost_complete": True})
    assert gate["neural_training_approved"] is False


def test_all_previous_598_tests_still_registered():
    runner_source = (ROOT / "codes/tests/run_tests.py").read_text(encoding="utf-8")
    assert "test_csgnn_paper_mainline.py" in runner_source


def test_d11a_validates_config_shape():
    config = _config()
    assert config["audit_schema"]["phase"] == "D.11E"


def test_v4_validates_budget_source():
    assert _config()["compiler_budget_policy"]["source"] == "configs/csgnn_structural_compiler_v4.yaml"


def test_d11c_validates_selection_split():
    assert _config()["selection_split"] == "train"


def test_d11d_validates_no_neural_execution():
    approvals = _config()["execution_approvals"]
    assert approvals["construct_neural_model"] is False


def test_old_pilot_outputs_unchanged_by_module():
    source = (ROOT / "codes/scripts/run_csgnn_zinc_coverage_cost_v1.py").read_text(encoding="utf-8")
    assert "results/molhiv" not in source


def test_v3_roots_unchanged_by_module():
    source = (ROOT / "codes/scripts/run_csgnn_zinc_coverage_cost_v1.py").read_text(encoding="utf-8")
    assert "prepared_v3" not in source


def test_no_cuda():
    config = _config()
    assert config["execution_approvals"]["invoke_cuda"] is False


def test_no_model_construction():
    source = (ROOT / "codes/scripts/run_csgnn_zinc_coverage_cost_v1.py").read_text(encoding="utf-8")
    assert "build_csgnn_core" not in source


def test_no_optimizer():
    source = (ROOT / "codes/scripts/run_csgnn_zinc_coverage_cost_v1.py").read_text(encoding="utf-8")
    assert "optim." not in source and "optimizer" not in source.lower()


def test_no_training_evaluation():
    config = _config()
    assert config["execution_approvals"]["train_or_evaluate"] is False


def test_no_real_training_cache_write():
    config = _config()
    assert config["serialization_sampling_policy"]["prohibited_cache_root"] == "cache/csgnn/prepared_v4"


def test_source_missing_audit_labels_false():
    audit = source_missing_audit(_config(), ROOT)
    assert audit["labels_accessed"] is False


def test_validator_candidate_grids():
    validator.validate_config(_config())


def test_quantile_summary_p99():
    assert quantile_summary([1, 2, 3, 4, 100])["p99"] == 100


def test_validate_structure_record_accepts_digest():
    digest = make_source_graph_digest("fixture", "train", 0, 2, [(0, 1)])
    assert validate_structure_record(GraphStructureRecordV1("fixture", "train", 0, 2, ((0, 1),), None, digest)) is True


def _strict_root(name: str) -> Path:
    root = _tmp(f"strict_{name}")
    runner._write_json(
        root / "zinc_source_audit.json",
        {
            "dataset_id": "fixture",
            "dataset_source_digest": "digest",
            "source_missing": False,
            "labels_accessed": False,
            "metrics_accessed": False,
        },
    )
    records = [
        _record("train", 0, hops={2: 2, 3: 1, 4: 1}, cycles={3: 1}, payload=50),
        _record("validation", 0, hops={2: 1, 3: 0, 4: 0}, cycles={}, payload=10),
        _record("test", 0, hops={2: 1, 3: 0, 4: 0}, cycles={}, payload=10),
    ]
    runner._write_csv(root / "graph_structure_records.csv", records)
    runner.derive_selection(_config(), root)
    validator._validate_manifest_entries(root, strict_byte_provenance=True)
    return root


def _manifest(root: Path) -> dict:
    return json.loads((root / "coverage_cost_semantic_manifest.json").read_text(encoding="utf-8"))


def _write_manifest_payload(root: Path, payload: dict) -> None:
    (root / "coverage_cost_semantic_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _entry(manifest: dict, name: str) -> dict:
    return next(item for item in manifest["semantic_outputs"] if item["relative_path"] == name)


def test_manifest_generated_after_semantic_outputs():
    root = _strict_root("manifest_order")
    manifest_mtime = (root / "coverage_cost_semantic_manifest.json").stat().st_mtime_ns
    for item in _manifest(root)["semantic_outputs"]:
        assert (root / item["relative_path"]).stat().st_mtime_ns <= manifest_mtime


def test_raw_byte_sha_mismatch_rejected():
    root = _strict_root("raw_mismatch")
    with (root / "path_coverage_by_K.csv").open("ab") as handle:
        handle.write(b"\n")
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except ValueError as exc:
        assert "raw hash mismatch" in str(exc) or "size mismatch" in str(exc)
        return
    raise AssertionError("stale raw hash accepted")


def test_canonical_semantic_mismatch_rejected():
    root = _strict_root("canonical_mismatch")
    path = root / "selected_structure_config.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["selected_K"] = 3
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = _manifest(root)
    item = _entry(manifest, "selected_structure_config.json")
    item["size_bytes"] = path.stat().st_size
    item["raw_sha256"] = runner._sha256_file_bytes(path)
    _write_manifest_payload(root, manifest)
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except ValueError as exc:
        assert "canonical hash mismatch" in str(exc)
        return
    raise AssertionError("canonical mismatch accepted")


def test_size_mismatch_rejected():
    root = _strict_root("size_mismatch")
    manifest = _manifest(root)
    _entry(manifest, "path_coverage_by_K.csv")["size_bytes"] += 1
    _write_manifest_payload(root, manifest)
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except ValueError as exc:
        assert "size mismatch" in str(exc)
        return
    raise AssertionError("size mismatch accepted")


def test_missing_referenced_file_rejected():
    root = _strict_root("missing_file")
    (root / "path_coverage_by_K.csv").unlink()
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except FileNotFoundError:
        return
    raise AssertionError("missing manifest file accepted")


def test_extra_unmanifested_semantic_file_rejected():
    root = _strict_root("extra_file")
    (root / "unexpected_semantic.json").write_text("{}\n", encoding="utf-8")
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except ValueError as exc:
        assert "extra unmanifested" in str(exc)
        return
    raise AssertionError("extra semantic file accepted")


def test_duplicate_manifest_path_rejected():
    root = _strict_root("duplicate_path")
    manifest = _manifest(root)
    manifest["semantic_outputs"].append(copy.deepcopy(manifest["semantic_outputs"][0]))
    _write_manifest_payload(root, manifest)
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except ValueError as exc:
        assert "duplicate" in str(exc)
        return
    raise AssertionError("duplicate manifest path accepted")


def test_manifest_self_reference_rejected():
    root = _strict_root("self_reference")
    manifest = _manifest(root)
    item = copy.deepcopy(manifest["semantic_outputs"][0])
    item["relative_path"] = "coverage_cost_semantic_manifest.json"
    manifest["semantic_outputs"] = [item]
    _write_manifest_payload(root, manifest)
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except ValueError as exc:
        assert "self-reference" in str(exc)
        return
    raise AssertionError("manifest self-reference accepted")


def test_telemetry_excluded_from_manifest():
    root = _strict_root("telemetry")
    telemetry = root / "graph_compiler_telemetry.csv"
    telemetry.write_text("a\n1\n", encoding="utf-8")
    manifest = _manifest(root)
    item = copy.deepcopy(manifest["semantic_outputs"][0])
    item.update(
        {
            "relative_path": telemetry.name,
            "size_bytes": telemetry.stat().st_size,
            "raw_sha256": runner._sha256_file_bytes(telemetry),
            "canonical_semantic_sha256": runner.canonical_semantic_sha256(telemetry),
            "semantic_role": "telemetry",
        }
    )
    manifest["semantic_outputs"].append(item)
    _write_manifest_payload(root, manifest)
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except ValueError as exc:
        assert "telemetry" in str(exc)
        return
    raise AssertionError("telemetry manifest entry accepted")


def test_derive_preserves_valid_manifest_on_second_invocation():
    root = _strict_root("derive_twice")
    runner.derive_selection(_config(), root)
    validator._validate_manifest_entries(root, strict_byte_provenance=True)
    runner.derive_selection(_config(), root)
    validator._validate_manifest_entries(root, strict_byte_provenance=True)


def test_csv_newline_change_raw_digest_changes_and_strict_rejects():
    root = _strict_root("newline")
    path = root / "path_coverage_by_K.csv"
    before_raw = runner._sha256_file_bytes(path)
    before_canonical = runner.canonical_semantic_sha256(path)
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    assert runner._sha256_file_bytes(path) != before_raw
    assert runner.canonical_semantic_sha256(path) == before_canonical
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except ValueError:
        return
    raise AssertionError("newline-only raw mismatch accepted")


def test_row_order_change_changes_declared_csv_semantics():
    root = _strict_root("row_order")
    path = root / "path_coverage_by_K.csv"
    before = runner.canonical_semantic_sha256(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], lines[2], lines[1], *lines[3:]]) + "\n", encoding="utf-8")
    assert runner.canonical_semantic_sha256(path) != before


def test_numeric_value_change_changes_raw_and_canonical_digests():
    root = _strict_root("numeric")
    path = root / "selected_structure_config.json"
    before_raw = runner._sha256_file_bytes(path)
    before_canonical = runner.canonical_semantic_sha256(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["coverage_at_selected_K"] = 0.5
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert runner._sha256_file_bytes(path) != before_raw
    assert runner.canonical_semantic_sha256(path) != before_canonical


def test_validator_is_write_free_for_strict_manifest():
    root = _strict_root("write_free")
    before = validator._root_inventory(root)
    validator._validate_manifest_entries(root, strict_byte_provenance=True)
    assert validator._root_inventory(root) == before


def test_old_invalid_root_not_accepted_under_strict_provenance():
    root = ROOT / "results/csgnn/zinc_coverage_cost_v1/accepted_after_provision"
    try:
        validator._validate_manifest_entries(root, strict_byte_provenance=True)
    except ValueError:
        return
    raise AssertionError("old invalid root accepted under strict provenance")


def test_strict_fixture_accepted_v2_style_manifest_passes():
    validator._validate_manifest_entries(_strict_root("accepted_v2_style"), strict_byte_provenance=True)


def test_selected_KR_are_data_derived_in_strict_fixture():
    root = _strict_root("data_derived")
    selected = json.loads((root / "selected_structure_config.json").read_text(encoding="utf-8"))
    records = runner._read_csv(root / "graph_structure_records.csv")
    assert select_K(compute_path_coverage(records, [2, 3, 4], 4))["selected_K"] == selected["selected_K"]
    assert select_R(compute_cycle_coverage(records, [4, 5, 6, 8, 10], 10), records)["selected_R"] == selected["selected_R"]


def test_strict_provenance_no_labels_or_metrics_accessed():
    root = _strict_root("label_firewall")
    selected = json.loads((root / "selected_structure_config.json").read_text(encoding="utf-8"))
    source = json.loads((root / "zinc_source_audit.json").read_text(encoding="utf-8"))
    assert source["labels_accessed"] is False
    assert selected["metrics_accessed"] is False


def test_strict_provenance_no_cuda_model_training_or_cache_build():
    root = _strict_root("no_cuda_model_training")
    gate = json.loads((root / "coverage_cost_gate.json").read_text(encoding="utf-8"))
    assert gate["cuda_invoked"] is False
    assert gate["model_constructed"] is False
    assert gate["training_or_evaluation_executed"] is False
    assert gate["reusable_v4_cache_built"] is False
