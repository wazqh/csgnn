from __future__ import annotations

from csgnn.tu_stage1_cache_v2 import (
    PRODUCTION_BACKEND,
    VERIFIER_BACKEND,
)
from csgnn.tu_stage1_training_v2 import (
    V2_SOURCE_PATHS,
    load_protocol_v2,
    protocol_payload_sha256,
    source_hashes_v2,
    verify_frozen_failure_evidence,
)


def test_v2_protocol_is_self_identifying() -> None:
    repair, _ = load_protocol_v2()
    assert (
        repair["protocol_payload_sha256"]
        == protocol_payload_sha256(repair)
    )


def test_v2_effective_protocol_preserves_model_and_optimization() -> None:
    repair, effective = load_protocol_v2()
    assert effective["model"]["hidden_dim"] == 64
    assert effective["model"]["num_layers"] == 4
    assert effective["optimization"]["learning_rate"] == 0.001
    assert effective["optimization"]["batch_size"] == 32
    assert effective["structure"]["K"] == repair["repair"]["K"] == 4
    assert effective["structure"]["R"] == repair["repair"]["R"] == 6


def test_v2_effective_protocol_uses_isolated_cache_root() -> None:
    repair, effective = load_protocol_v2()
    assert effective["outputs"]["cache_root"] == (
        "cache/csgnn/tu_stage1_v4_k4_r6_nxverified_v2"
    )
    assert (
        effective["outputs"]["cache_root"]
        != repair["frozen_failure_evidence"]["failed_cache_root"]
    )


def test_v2_failure_evidence_is_exact_and_nonresumable() -> None:
    repair, _ = load_protocol_v2()
    audit = verify_frozen_failure_evidence(repair)
    assert audit["completed_graph_count"] == 122
    assert audit["mutation_detected"] is False
    assert audit["resume_attempted"] is False
    assert audit["trigger"]["observed"] == 50_000_001
    assert audit["trigger"]["limit"] == 50_000_000


def test_v2_backend_and_exact_all_boundary_are_explicit() -> None:
    repair, effective = load_protocol_v2()
    assert repair["repair"]["production_cycle_backend"] == (
        PRODUCTION_BACKEND
    )
    assert repair["repair"]["independent_verifier_backend"] == (
        VERIFIER_BACKEND
    )
    assert repair["repair"]["exact_all_cycle_allowed"] is False
    assert effective["structure"]["exact_all_cycle_allowed"] is False
    assert repair["repair"]["neural_core_modified"] is False
    assert repair["repair"]["semantic_spec_modified"] is False


def test_v2_source_manifest_covers_every_declared_source() -> None:
    rows = source_hashes_v2()
    assert tuple(row["path"] for row in rows) == V2_SOURCE_PATHS
    assert len({row["sha256"] for row in rows}) == len(rows)
