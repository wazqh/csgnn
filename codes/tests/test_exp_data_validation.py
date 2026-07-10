from __future__ import annotations

from pathlib import Path

from csgnn import dataset_registry
from csgnn.synthetic_protocol import candidate_pair_count
from scripts.validate_exp_dataset import (
    canonical_digest,
    parse_exp_file,
    validate_manifest_schema,
)


ROOT = Path(__file__).resolve().parents[2]
TEST_ROOT = ROOT / "tmp" / "tests" / "exp_data_validation"


def _write_exp(path: Path, graph_count: int = 4, malformed_final: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks = [str(graph_count)]
    for idx in range(graph_count):
        chunks.append("2 0")
        chunks.append("0 1 1")
        if malformed_final and idx == graph_count - 1:
            break
        chunks.append("1 1 0")
    path.write_text("\n".join(chunks) + "\n", encoding="utf-8")


def test_truncated_fixture_is_rejected_in_strict_full_mode():
    path = TEST_ROOT / "truncated_exp.txt"
    _write_exp(path, graph_count=4, malformed_final=True)
    try:
        parse_exp_file(path, strict=True)
    except RuntimeError as exc:
        assert "Malformed EXP file" in str(exc)
    else:
        raise AssertionError("strict parser accepted malformed EXP fixture")


def test_complete_4_graph_fixture_is_accepted_as_2_pairs():
    path = TEST_ROOT / "complete4_exp.txt"
    _write_exp(path, graph_count=4)
    parsed = parse_exp_file(path, strict=True)
    assert parsed["complete_graph_count"] == 4
    assert parsed["complete_graph_count"] // 2 == 2


def test_malformed_final_graph_is_detected():
    path = TEST_ROOT / "malformed_final_exp.txt"
    _write_exp(path, graph_count=3, malformed_final=True)
    parsed = parse_exp_file(path, strict=False)
    assert parsed["complete_graph_count"] == 2
    assert parsed["first_malformed_graph"]["graph_index"] == 2


def test_canonical_digest_ignores_edge_ordering():
    a = canonical_digest(3, "0", ["1", "1", "0"], {(0, 1), (2, 1)})
    b = canonical_digest(3, "0", ["1", "1", "0"], {(1, 2), (1, 0)})
    assert a == b


def test_canonical_digest_detects_graph_content_changes():
    a = canonical_digest(3, "0", ["1", "1", "0"], {(0, 1), (1, 2)})
    b = canonical_digest(3, "0", ["1", "1", "0"], {(0, 1)})
    assert a != b


def test_prefix_comparison_catches_mismatch():
    old_digest = canonical_digest(2, "0", ["0", "1"], {(0, 1)})
    new_digest = canonical_digest(2, "0", ["0", "1"], set())
    assert old_digest != new_digest


def test_resolver_rejects_truncated_file_for_full_run():
    old_local = dataset_registry.LOCAL_EXP_PATH
    old_validated = dataset_registry.VALIDATED_EXP_PATH
    try:
        dataset_registry.LOCAL_EXP_PATH = TEST_ROOT / "local_truncated.txt"
        dataset_registry.VALIDATED_EXP_PATH = TEST_ROOT / "missing" / "GRAPHSAT.txt"
        _write_exp(dataset_registry.LOCAL_EXP_PATH, graph_count=4, malformed_final=True)
        try:
            dataset_registry.resolve_exp_data_path(full_run=True)
        except RuntimeError as exc:
            assert "truncated" in str(exc)
        else:
            raise AssertionError("resolver accepted truncated file for full run")
    finally:
        dataset_registry.LOCAL_EXP_PATH = old_local
        dataset_registry.VALIDATED_EXP_PATH = old_validated


def test_resolver_allows_truncated_only_with_allow_truncated_smoke():
    old_local = dataset_registry.LOCAL_EXP_PATH
    old_validated = dataset_registry.VALIDATED_EXP_PATH
    try:
        dataset_registry.LOCAL_EXP_PATH = TEST_ROOT / "local_smoke.txt"
        dataset_registry.VALIDATED_EXP_PATH = TEST_ROOT / "missing2" / "GRAPHSAT.txt"
        _write_exp(dataset_registry.LOCAL_EXP_PATH, graph_count=4, malformed_final=True)
        resolution = dataset_registry.resolve_exp_data_path(full_run=False, allow_truncated_smoke=True)
        assert resolution.data_status == "truncated_smoke_only"
    finally:
        dataset_registry.LOCAL_EXP_PATH = old_local
        dataset_registry.VALIDATED_EXP_PATH = old_validated


def test_official_manifest_schema_is_validated():
    manifest = {
        "dataset": "EXP",
        "source_name": "GNN-RNI official repository",
        "repository": "ralphabb/GNN-RNI",
        "upstream_commit": "abc",
        "relative_source_path": "datasets/sources/GNN-RNI/Data/EXP/GRAPHSAT.txt",
        "downloaded_file_size_bytes": 1,
        "sha256": "hash",
        "expected_num_graphs": 1200,
        "expected_num_designated_pairs": 600,
        "pair_protocol": "consecutive_designated_pairs",
        "validation_status": "ok",
        "validation_timestamp": "now",
        "notes": "",
    }
    assert validate_manifest_schema(manifest)


def test_exp_full_denominator_is_exactly_600_after_validation():
    assert candidate_pair_count("EXP", 1200) == 600
