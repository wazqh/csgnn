from __future__ import annotations

import json
import tempfile
from pathlib import Path

from csgnn.structural_compiler_v4 import compile_graph_structure_v4
from csgnn.tu_stage1_cache_v1 import (
    REPO_ROOT,
    TUStage1CacheError,
    TUGraphV1,
    graph_cache_payload,
    validate_graph_cache_payload,
    write_once_or_identical,
)


def _triangle() -> TUGraphV1:
    return TUGraphV1(
        dataset="FIXTURE",
        graph_index=0,
        num_nodes=3,
        edge_index=((0, 1, 1, 2, 2, 0), (1, 0, 2, 1, 0, 2)),
        label=1,
        simple_undirected_degrees=(2, 2, 2),
        topology_sha256=compile_graph_structure_v4(
            ((0, 1, 1, 2, 2, 0), (1, 0, 2, 1, 0, 2)),
            num_nodes=3,
            K=4,
            R=6,
        ).source_graph["simple_undirected_topology_sha256"],
    )


def test_graph_cache_round_trip() -> None:
    graph = _triangle()
    artifact = compile_graph_structure_v4(
        graph.edge_index,
        num_nodes=graph.num_nodes,
        K=4,
        R=6,
        graph_index=0,
    ).to_dict()
    payload = graph_cache_payload(graph, artifact)
    validated = validate_graph_cache_payload(
        payload, graph=graph, K=4, R=6
    )
    assert validated["graph_index"] == 0
    assert validated["structural_artifact"]["statistics"]["num_cycles"] == 1


def test_cache_payload_excludes_label() -> None:
    graph = _triangle()
    artifact = compile_graph_structure_v4(
        graph.edge_index,
        num_nodes=3,
        K=4,
        R=6,
        graph_index=0,
    ).to_dict()
    payload = graph_cache_payload(graph, artifact)
    assert "label" not in payload
    assert '"label"' not in json.dumps(payload)


def test_cache_identity_detects_mutation() -> None:
    graph = _triangle()
    artifact = compile_graph_structure_v4(
        graph.edge_index,
        num_nodes=3,
        K=4,
        R=6,
        graph_index=0,
    ).to_dict()
    payload = graph_cache_payload(graph, artifact)
    payload["simple_undirected_degrees"][0] = 99
    try:
        validate_graph_cache_payload(
            payload, graph=graph, K=4, R=6
        )
    except TUStage1CacheError as error:
        assert "identity" in str(error)
    else:
        raise AssertionError("mutated cache identity was accepted")


def test_cache_rejects_wrong_semantic_spec() -> None:
    graph = _triangle()
    artifact = compile_graph_structure_v4(
        graph.edge_index,
        num_nodes=3,
        K=3,
        R=5,
        graph_index=0,
    ).to_dict()
    payload = graph_cache_payload(graph, artifact)
    try:
        validate_graph_cache_payload(
            payload, graph=graph, K=4, R=6
        )
    except Exception:
        pass
    else:
        raise AssertionError("wrong semantic spec was accepted")


def test_write_once_reuses_identical() -> None:
    temporary_root = REPO_ROOT / "tmp" / "tests"
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
        path = Path(directory) / "value.json"
        assert write_once_or_identical(path, {"a": 1}) == "created"
        assert (
            write_once_or_identical(path, {"a": 1})
            == "reused_identical"
        )


def test_write_once_rejects_nonidentical() -> None:
    temporary_root = REPO_ROOT / "tmp" / "tests"
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
        path = Path(directory) / "value.json"
        write_once_or_identical(path, {"a": 1})
        try:
            write_once_or_identical(path, {"a": 2})
        except TUStage1CacheError as error:
            assert "overwrite" in str(error)
        else:
            raise AssertionError("non-identical overwrite was accepted")
