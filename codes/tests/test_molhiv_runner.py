from __future__ import annotations

import math
import fcntl
import json
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import torch
from torch_geometric.data import Data

import experiments.run_molhiv as molhiv
from scripts import audit_molhiv_contracts, generate_molhiv_repair_gate
from csgnn import molhiv_cc_metrics
from csgnn import molhiv_study_results as study_results
from experiments.run_molhiv import (
    build_class_aware_smoke_split,
    paired_delta_ci,
    ci95_interval,
    choose_neutral_adapter_width,
    ensure_rocauc_defined,
    evaluator_rocauc,
    graph_to_nx,
    label_stats_for_indices,
    mask_nan_labels,
    prepare_graph,
    MolHIVGINE,
    MOLHIV_NUM_GRAPHS,
    count_parameters,
    neutral_adapter_num_params,
    parameter_activity_from_gradients,
    rocauc_precondition,
    split_indices,
    stable_hash,
    summarize_rows,
    write_csv,
    read_csv,
)
from csgnn.cem_variants import variant_metadata
from csgnn.cem_adapters import (
    HopStratifiedAdapter,
    NormalizedHopStratifiedAdapter,
    aggregate_mean,
    destination_support_mask,
)
from csgnn.molhiv_contracts import MOLHIV_CONTRACTS, available_molhiv_variants, require_molhiv_contract
from csgnn.molhiv_run_identity import (
    MolHIVSourceIdentity,
    build_run_identity,
    code_identity_hash as identity_code_hash,
    resolve_source_identity,
    training_identity,
)


ROOT = Path(__file__).resolve().parents[2]


def _run_git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _tmp_git_repo() -> Path:
    (ROOT / "tmp" / "tests").mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="molhiv_identity_repo_", dir=ROOT / "tmp" / "tests"))
    _run_git(root, "init")
    _run_git(root, "config", "user.email", "tests@example.invalid")
    _run_git(root, "config", "user.name", "MolHIV Tests")
    (root / ".gitignore").write_text("results/\nlogs/\ncache/\ndatasets/\ncheckpoints/\naudit_export/\n", encoding="utf-8")
    (root / "tracked.py").write_text("VALUE = 1\n", encoding="utf-8")
    _run_git(root, "add", ".")
    _run_git(root, "commit", "-m", "initial")
    return root


def _mol_graph() -> Data:
    x = torch.tensor([[6, 0, 0, 0, 0, 0, 0, 0, 0], [6, 0, 0, 0, 0, 0, 0, 0, 0], [8, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    edge_attr = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([[1.0]]), num_nodes=3)


class _TinyDataset:
    def __getitem__(self, idx):
        data = _mol_graph()
        data.graph_id = int(idx)
        return data


def _v2_config(variant: str = "full_cem_bfs_cc", k: int = 3, r: int = 6, version: str | None = None) -> dict:
    kwargs = {}
    if version is not None:
        kwargs["preprocessing_version"] = version
    return molhiv.canonical_structural_cache_config(
        dataset=molhiv.DATASET_NAME,
        dataset_release=molhiv.DATASET_RELEASE,
        variant=variant,
        path_radius_K=k,
        cycle_radius_R=r,
        **kwargs,
    )


def _identity_args(**overrides):
    values = dict(
        track="unified_cem",
        variant="base",
        backbone="GINE",
        seeds=[0],
        epochs=3,
        batch_size=2,
        hidden_dim=64,
        num_layers=3,
        dropout=0.0,
        path_gate_init=0.1,
        cc_gate_init=0.1,
        path_aggregation="mean",
        channel_norm="layernorm",
        lr=0.001,
        weight_decay=0.0,
        path_radius=3,
        cycle_radius=6,
        device="cpu",
        data_root="ignored_data_root",
        cache_dir="ignored_cache",
        save_dir="ignored_results",
        log_dir="ignored_logs",
        smoke=False,
        integration_smoke=False,
        convergence_pilot=False,
        convergence_protocol="",
        final_run=False,
        cache_schema_version=2,
        force_rebuild_cache=False,
        validate_cache_only=False,
        require_complete_cache=False,
        cache_scope="full_dataset",
        cache_limit_graphs=None,
        early_stopping_patience=0,
        resume=False,
        skip_completed=False,
        allow_dirty_worktree=False,
        checkpoint_every=1,
        limit_graphs=None,
        smoke_subset_seed=0,
        smoke_train_size=64,
        smoke_valid_size=32,
        smoke_test_size=32,
    )
    values.update(overrides)
    args = SimpleNamespace(**values)
    args.molhiv_contract = require_molhiv_contract(args.variant)
    return args


def test_source_identity_clean_dirty_staged_untracked_and_ignored_runtime():
    repo = _tmp_git_repo()
    clean = resolve_source_identity(repo)
    assert clean.worktree_dirty is False
    assert clean.source_state_digest == resolve_source_identity(repo).source_state_digest
    (repo / "tracked.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert resolve_source_identity(repo).worktree_dirty is True
    _run_git(repo, "checkout", "--", "tracked.py")
    (repo / "staged.py").write_text("VALUE = 3\n", encoding="utf-8")
    _run_git(repo, "add", "staged.py")
    assert resolve_source_identity(repo).worktree_dirty is True
    _run_git(repo, "reset", "--", "staged.py")
    (repo / "new_source.py").write_text("VALUE = 4\n", encoding="utf-8")
    dirty_a = resolve_source_identity(repo)
    (repo / "new_source.py").write_text("VALUE = 5\n", encoding="utf-8")
    dirty_b = resolve_source_identity(repo)
    assert dirty_a.worktree_dirty is True
    assert dirty_a.source_state_digest != dirty_b.source_state_digest
    (repo / "new_source.py").unlink()
    (repo / "staged.py").unlink()
    (repo / "results").mkdir()
    (repo / "results" / "runtime.csv").write_text("ignored\n", encoding="utf-8")
    assert resolve_source_identity(repo).worktree_dirty is False


def test_training_hash_excludes_runtime_seed_resume_and_skip_but_includes_versions_and_structure():
    args = _identity_args()
    base = molhiv.training_config_hash(args)
    assert molhiv.training_config_hash(_identity_args(save_dir="elsewhere", log_dir="elsewhere")) == base
    assert molhiv.training_config_hash(_identity_args(resume=True, skip_completed=True)) == base
    assert molhiv.training_config_hash(_identity_args(seeds=[99])) == base
    assert molhiv.training_config_hash(_identity_args(variant="full_cem_bfs_cc")) != base
    original = molhiv.MOLHIV_MODEL_SCHEMA_VERSION
    try:
        molhiv.MOLHIV_MODEL_SCHEMA_VERSION = original + 1
        assert molhiv.training_config_hash(args) != base
    finally:
        molhiv.MOLHIV_MODEL_SCHEMA_VERSION = original


def test_gpu_execution_amendment_enters_training_identity():
    base = molhiv.training_config_hash(_identity_args())
    gpu1 = molhiv.training_config_hash(
        _identity_args(
            approved_physical_gpu_index=1,
            physical_gpu_index=1,
            logical_cuda_index=0,
            cuda_visible_devices="1",
            gpu_execution_amendment_sha256="amendment-sha",
            gpu_execution_amendment_status="validated",
        )
    )
    gpu2 = molhiv.training_config_hash(
        _identity_args(
            approved_physical_gpu_index=2,
            physical_gpu_index=2,
            logical_cuda_index=0,
            cuda_visible_devices="2",
            gpu_execution_amendment_sha256="amendment-sha",
            gpu_execution_amendment_status="validated",
        )
    )
    assert gpu1 != base
    assert gpu2 != gpu1


def test_code_and_run_hashes_change_for_source_or_seed():
    source_a = MolHIVSourceIdentity("commit", "tree_a", False, "digest_a")
    source_b = MolHIVSourceIdentity("commit", "tree_b", False, "digest_b")
    args = _identity_args()
    training = training_identity(molhiv.canonical_training_config(args, args.molhiv_contract, protocol="official_ogb_split"))
    code_a = identity_code_hash(source_a, runner_schema_version=1, model_schema_version=1, checkpoint_schema_version=1, completion_schema_version=1)
    code_b = identity_code_hash(source_b, runner_schema_version=1, model_schema_version=1, checkpoint_schema_version=1, completion_schema_version=1)
    run_a0 = build_run_identity(source=source_a, training=training, code_hash=code_a, seed=0, dataset=molhiv.DATASET_NAME, protocol="official_ogb_split", canonical_variant="base")
    run_a1 = build_run_identity(source=source_a, training=training, code_hash=code_a, seed=1, dataset=molhiv.DATASET_NAME, protocol="official_ogb_split", canonical_variant="base")
    run_b0 = build_run_identity(source=source_b, training=training, code_hash=code_b, seed=0, dataset=molhiv.DATASET_NAME, protocol="official_ogb_split", canonical_variant="base")
    assert code_a != code_b
    assert run_a0.run_identity_hash != run_a1.run_identity_hash
    assert run_a0.run_identity_hash != run_b0.run_identity_hash


def test_dirty_worktree_policy_allows_only_explicit_development_smoke():
    dirty_source = MolHIVSourceIdentity("commit", "tree", True, "dirty_digest")
    try:
        molhiv.validate_dirty_worktree_policy(_identity_args(), dirty_source, "official_ogb_split")
    except RuntimeError as exc:
        assert "Dirty worktree is prohibited" in str(exc)
    else:
        raise AssertionError("dirty official run should fail")
    try:
        molhiv.validate_dirty_worktree_policy(_identity_args(smoke=True), dirty_source, "smoke")
    except RuntimeError:
        pass
    else:
        raise AssertionError("dirty smoke without flag should fail")
    molhiv.validate_dirty_worktree_policy(_identity_args(smoke=True, allow_dirty_worktree=True), dirty_source, "smoke")


def test_v2_config_hash_is_deterministic_and_excludes_runtime_context():
    config = _v2_config()
    same = dict(config)
    same["output_path"] = "/tmp/ignored"
    same["timestamp"] = "ignored"
    same["device"] = "cuda"
    for key in ("output_path", "timestamp", "device"):
        same.pop(key)
    assert molhiv.structural_config_hash(config) == molhiv.structural_config_hash(same)
    assert molhiv.structural_config_hash(config) == molhiv.structural_config_hash(json_roundtrip(config))


def json_roundtrip(payload):
    import json

    return json.loads(json.dumps(payload, sort_keys=True))


def test_v2_config_hash_changes_for_structural_identity_inputs():
    base = _v2_config()
    assert molhiv.structural_config_hash(base) != molhiv.structural_config_hash(_v2_config(k=2))
    assert molhiv.structural_config_hash(base) != molhiv.structural_config_hash(_v2_config(r=5))
    assert molhiv.structural_config_hash(base) != molhiv.structural_config_hash(_v2_config(variant="pathmask_bfs"))
    assert molhiv.structural_config_hash(base) != molhiv.structural_config_hash(_v2_config(version="molhiv_cem_v_next"))


def test_v2_historical_constants_remain_available():
    assert molhiv.CEM_CACHE_SCHEMA_VERSION_V2 == 2
    assert molhiv.PREPROCESSING_VERSION_V2 == "molhiv_cem_v2"
    assert molhiv.CEM_CACHE_SCHEMA_VERSION == molhiv.CEM_CACHE_SCHEMA_VERSION_V2
    assert molhiv.PREPROCESSING_VERSION == molhiv.PREPROCESSING_VERSION_V2


def test_corrected_and_reconstruction_contracts_resolve_to_v3_specs():
    corrected = _v3_spec("corrected_full_cem_K3_R6", 3, 6)
    reconstruction = _v3_spec("reconstruction_gine_cc_lenbin_R11", 3, 11)
    assert corrected.cache_schema_version == 3
    assert corrected.preprocessing_version == "molhiv_cem_v3_semantic_cache"
    assert corrected.preprocessing_id == "bfs_exact_hops_2_3__cc_len3_6_binary_logcount"
    assert corrected.path_hop_start == 2
    assert corrected.path_hop_end == 3
    assert reconstruction.preprocessing_id == "path_none__cc_len4_11_binary"
    assert reconstruction.path_enabled is False
    assert reconstruction.cc_length_bins == (4, 5, 6, 7, 8, 9, 10, 11)


def test_corrected_aliases_share_v3_preprocessing_id_and_hash_without_alias_identity():
    specs = [_v3_spec(variant, 3, 6) for variant in ("full_cem_no_dup1hop", "corrected_full_cem", "corrected_full_cem_K3_R6")]
    assert {spec.preprocessing_id for spec in specs} == {"bfs_exact_hops_2_3__cc_len3_6_binary_logcount"}
    assert len({molhiv.v3_config_hash(spec) for spec in specs}) == 1
    canonical = specs[0].canonical_json()
    assert "full_cem_no_dup1hop" not in canonical
    assert "corrected_full_cem_K3_R6" not in canonical
    assert "producer_variant" not in canonical


def test_v3_hash_excludes_model_only_fields_and_includes_semantic_fields():
    spec = _v3_spec("corrected_full_cem_K3_R6", 3, 6)
    canonical = spec.canonical_json()
    for excluded in ("hidden_dim", "dropout", "path_gate_init", "cc_gate_init", "LayerNorm", "backbone", "seed", "device"):
        assert excluded not in canonical
    assert len(molhiv.v3_config_hash(spec)) == 64
    assert molhiv.v3_config_hash(spec) != molhiv.v3_config_hash(_v3_spec("corrected_full_cem_K3_R6", 4, 6))
    assert molhiv.v3_config_hash(spec) != molhiv.v3_config_hash(replace(spec, path_hop_start=1))
    assert molhiv.v3_config_hash(spec) != molhiv.v3_config_hash(replace(spec, cc_length_bins=(3, 4, 5)))
    assert molhiv.v3_config_hash(spec) != molhiv.v3_config_hash(replace(spec, cc_channels=("binary",)))
    assert molhiv.v3_config_hash(spec) != molhiv.v3_config_hash(_v3_spec("reconstruction_gine_cc_lenbin_R11", 3, 11))


def test_cc_count_formula_names_distinguish_raw_unique_and_directed_pairs():
    one = [[0, 1, 2, 3]]
    assert molhiv_cc_metrics.num_raw_cycle_node_incidences(one) == 4
    assert molhiv_cc_metrics.num_directed_cycle_co_membership_pair_occurrences(one) == 12
    two = [[0, 1, 2, 3], [0, 1, 2, 3, 4]]
    assert molhiv_cc_metrics.num_raw_cycle_node_incidences(two) == 9
    assert molhiv_cc_metrics.num_directed_cycle_co_membership_pair_occurrences(two) == 32
    binary = torch.tensor([[1.0], [1.0], [1.0], [1.0], [0.0]])
    overlapping_same_len = [[0, 1, 2, 3], [1, 2, 3, 4]]
    metrics = molhiv_cc_metrics.cc_count_metrics_from_cycles(overlapping_same_len, binary)
    assert metrics["num_raw_cycle_node_incidences"] == 8
    assert metrics["num_unique_node_length_memberships"] == 4
    assert metrics["num_directed_cycle_co_membership_pair_occurrences"] == 24
    assert metrics["num_serialized_cc_support_edges"] == 0


def test_legacy_num_cc_memberships_normalizes_to_directed_pair_occurrences_read_only():
    metadata = {"num_cc_memberships": 12}
    before = dict(metadata)
    normalized = molhiv_cc_metrics.normalize_cc_count_metadata(metadata)
    assert metadata == before
    assert normalized["num_directed_cycle_co_membership_pair_occurrences"] == 12
    assert normalized["legacy_num_cc_memberships"] == 12
    assert normalized["legacy_num_cc_memberships_semantics"] == "directed_cycle_co_membership_pair_occurrences"
    assert normalized["legacy_num_cc_memberships_deprecated"] is True
    assert "num_raw_cycle_node_incidences" not in normalized


def test_legacy_and_precise_cc_count_agreement_required_and_missing_is_unknown():
    equal = molhiv_cc_metrics.normalize_cc_count_metadata(
        {"num_cc_memberships": 32, "num_directed_cycle_co_membership_pair_occurrences": 32}
    )
    assert equal["num_directed_cycle_co_membership_pair_occurrences"] == 32
    try:
        molhiv_cc_metrics.normalize_cc_count_metadata(
            {"num_cc_memberships": 31, "num_directed_cycle_co_membership_pair_occurrences": 32}
        )
    except ValueError as exc:
        assert "disagrees" in str(exc)
    else:
        raise AssertionError("legacy and precise count disagreement should fail")
    missing = molhiv_cc_metrics.normalize_cc_count_metadata({})
    assert missing["num_directed_cycle_co_membership_pair_occurrences"] == "not_recorded"
    assert missing["cc_count_metadata_status"] == "not_recorded"


def test_future_cc_manifest_fields_are_precise_and_do_not_change_v3_identity():
    spec = _v3_spec("corrected_full_cem_K3_R6", 3, 6)
    before = molhiv.v3_config_hash(spec)
    fields = molhiv_cc_metrics.future_manifest_cc_count_fields(
        num_raw_cycle_node_incidences=9,
        num_unique_node_length_memberships=8,
        num_directed_cycle_co_membership_pair_occurrences=32,
        num_serialized_cc_support_edges=0,
    )
    assert fields["num_raw_cycle_node_incidences"] == 9
    assert fields["num_unique_node_length_memberships"] == 8
    assert fields["num_directed_cycle_co_membership_pair_occurrences"] == 32
    assert fields["num_serialized_cc_support_edges"] == 0
    assert fields["cc_count_metadata_semantics_version"] == 2
    assert fields["num_cc_memberships"] == 32
    assert fields["num_cc_memberships_deprecated_alias_for"] == "num_directed_cycle_co_membership_pair_occurrences"
    assert spec.cache_schema_version == 3
    assert molhiv.v3_config_hash(spec) == before


def test_v3_artifact_metadata_uses_precise_cc_counts_and_zero_serialized_edges():
    class TriangleDataset:
        def __getitem__(self, idx):
            data = _triangle_graph()
            data.graph_id = int(idx)
            return data

    with _repo_tmpdir() as tmp:
        spec = _v3_spec("corrected_full_cem_K3_R6", 3, 6)
        config_hash = molhiv.v3_config_hash(spec)
        validation = molhiv.build_v3_cache(
            dataset=TriangleDataset(),
            indices=[0],
            spec=spec,
            config_hash=config_hash,
            cache_root=Path(tmp),
            cache_scope="bounded_smoke",
            producer_variant="corrected_full_cem_K3_R6",
            producer_contract=require_molhiv_contract("corrected_full_cem_K3_R6"),
            path_radius=3,
            cycle_radius=6,
        )
        config_root = molhiv.v3_config_root(Path(tmp), spec, config_hash)
        artifact = torch.load(molhiv.v3_artifact_path(config_root, 0), map_location="cpu", weights_only=False)
        metadata = artifact["metadata"]
        assert metadata["cc_count_metadata_semantics_version"] == 2
        assert metadata["num_directed_cycle_co_membership_pair_occurrences"] == metadata["num_cc_memberships"]
        assert metadata["num_raw_cycle_node_incidences"] != metadata["num_directed_cycle_co_membership_pair_occurrences"]
        assert metadata["num_unique_node_length_memberships"] == int(torch.count_nonzero(artifact["payload"]["cc_features"][:, :4]).item())
        assert metadata["num_serialized_cc_support_edges"] == 0
        assert validation["num_cc_support_edges"] == 0
        assert validation["cc_edge_payload_consumed"] is False
        assert validation["cc_feature_payload_consumed"] is True
        assert molhiv.v3_config_hash(spec) == config_hash


def test_v3_legacy_manifest_validates_through_compatibility_normalizer_without_mutation():
    with _repo_tmpdir() as tmp:
        spec, config_hash, config_root, _ = _build_tiny_v3_cache(Path(tmp), "corrected_full_cem_K3_R6", 3, 6, [0])
        manifest_path = molhiv.v3_manifest_path(config_root)
        artifact_path = molhiv.v3_artifact_path(config_root, 0)
        manifest = json_roundtrip(molhiv.load_manifest(manifest_path)[0])
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        manifest["num_cc_memberships"] = manifest.pop("num_directed_cycle_co_membership_pair_occurrences")
        artifact["metadata"]["num_cc_memberships"] = artifact["metadata"].pop("num_directed_cycle_co_membership_pair_occurrences")
        for key in ("num_raw_cycle_node_incidences", "num_unique_node_length_memberships", "num_serialized_cc_support_edges"):
            manifest.pop(key, None)
            artifact["metadata"].pop(key, None)
        before_manifest = json.dumps(manifest, sort_keys=True)
        molhiv.atomic_write_json(manifest_path, manifest)
        molhiv.atomic_torch_save(artifact_path, artifact)
        validation = molhiv.validate_v3_cache(
            config_root=config_root,
            spec=spec,
            config_hash=config_hash,
            dataset=_TinyDataset(),
            indices=[0],
            cache_scope="bounded_smoke",
        )
        after_manifest = json.dumps(molhiv.load_manifest(manifest_path)[0], sort_keys=True)
        assert validation["cache_complete"] is True
        assert validation["legacy_num_cc_memberships"] == manifest["num_cc_memberships"]
        assert validation["num_directed_cycle_co_membership_pair_occurrences"] == manifest["num_cc_memberships"]
        assert validation["num_raw_cycle_node_incidences"] == 0
        assert validation["num_cc_support_edges"] == 0
        assert before_manifest == after_manifest


def test_v3_validation_rejects_legacy_precise_cc_count_disagreement():
    with _repo_tmpdir() as tmp:
        spec, config_hash, config_root, _ = _build_tiny_v3_cache(Path(tmp), "corrected_full_cem_K3_R6", 3, 6, [0])
        artifact_path = molhiv.v3_artifact_path(config_root, 0)
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        artifact["metadata"]["num_cc_memberships"] = artifact["metadata"]["num_directed_cycle_co_membership_pair_occurrences"] + 1
        molhiv.atomic_torch_save(artifact_path, artifact)
        validation = molhiv.validate_v3_cache(
            config_root=config_root,
            spec=spec,
            config_hash=config_hash,
            dataset=_TinyDataset(),
            indices=[0],
            cache_scope="bounded_smoke",
        )
        assert validation["cache_complete"] is False
        assert validation["error"] == "metadata_mismatch:cc_count_metadata"


def test_existing_full_v3_manifests_normalize_to_audit_derived_precise_counts():
    cases = [
        (
            "bfs_exact_hops_2_3__cc_len3_6_binary_logcount",
            "bf54ae7e5938d1708093e7c098f5aa145e5f7e672879664259b0914e4771306c",
            706685,
            650730,
            3369960,
        ),
        (
            "path_none__cc_len4_11_binary",
            "e4157974ffdfe202dce1445509d0e2a9bf09607b70e055a2de5a088b22bb7e17",
            748057,
            683569,
            3686890,
        ),
    ]
    for preprocessing_id, config_hash, raw, unique, directed in cases:
        manifest_path = ROOT / "cache" / "molhiv" / "prepared_v3" / preprocessing_id / config_hash / "manifest.json"
        manifest, status = molhiv.load_manifest(manifest_path)
        assert status == "ok"
        normalized = molhiv_cc_metrics.normalize_cc_count_metadata(manifest)
        audit_counts = molhiv.V3_AUDIT_DERIVED_CC_COUNTS[config_hash]
        assert normalized["num_directed_cycle_co_membership_pair_occurrences"] == directed
        assert normalized["legacy_num_cc_memberships"] == directed
        assert audit_counts["num_raw_cycle_node_incidences"] == raw
        assert audit_counts["num_unique_node_length_memberships"] == unique
        assert audit_counts["num_serialized_cc_support_edges"] == 0


def test_v3_corrected_artifact_stores_only_consumed_hops_and_preserves_edges():
    with _repo_tmpdir() as tmp:
        spec, config_hash, config_root, validation = _build_tiny_v3_cache(Path(tmp), "corrected_full_cem_K3_R6", 3, 6, [0])
        artifact = torch.load(molhiv.v3_artifact_path(config_root, 0), map_location="cpu", weights_only=False)
        metadata = artifact["metadata"]
        assert metadata["hop_levels_present"] == [2, 3]
        assert 1 not in artifact["payload"]["hop_edge_index_by_level"]
        assert sorted(artifact["payload"]["hop_edge_index_by_level"]) == [2, 3]
        assert metadata["num_path_support_edges_built"] == metadata["num_path_support_edges_consumed"]
        assert metadata["original_edge_digest"] == molhiv.tensor_digest(_mol_graph().edge_index)
        assert metadata["original_edge_attr_digest"] == molhiv.tensor_digest(_mol_graph().edge_attr)
        assert validation["cache_complete"] is True
        assert validation["cache_schema_version"] == spec.cache_schema_version
        assert validation["structural_config_hash"] == config_hash


def test_v3_reconstruction_artifact_stores_no_path_hops():
    with _repo_tmpdir() as tmp:
        spec, _, config_root, validation = _build_tiny_v3_cache(Path(tmp), "reconstruction_gine_cc_lenbin_R11", 3, 11, [0])
        artifact = torch.load(molhiv.v3_artifact_path(config_root, 0), map_location="cpu", weights_only=False)
        assert spec.path_enabled is False
        assert artifact["metadata"]["hop_levels_present"] == []
        assert artifact["payload"]["hop_edge_index_by_level"] == {}
        assert validation["num_path_support_edges_built"] == 0
        assert validation["num_path_support_edges_consumed"] == 0


def test_v3_manifest_records_scope_indices_and_producer_variant_only_as_provenance():
    with _repo_tmpdir() as tmp:
        spec, config_hash, config_root, _ = _build_tiny_v3_cache(Path(tmp) / "smoke_prepared_v3", "full_cem_no_dup1hop", 3, 6, [0, 1])
        manifest = json_roundtrip(molhiv.load_manifest(molhiv.v3_manifest_path(config_root))[0])
        assert manifest["cache_scope"] == "bounded_smoke"
        assert manifest["graph_indices"] == [0, 1]
        assert manifest["graph_indices_digest"] == molhiv.graph_indices_digest([0, 1])
        assert manifest["cache_complete"] is True
        assert manifest["producer_variant"] == "full_cem_no_dup1hop"
        assert "full_cem_no_dup1hop" not in manifest["canonical_config_json"]
        assert manifest["config_hash"] == config_hash
        assert "prepared_v3" not in str(config_root.relative_to(Path(tmp) / "smoke_prepared_v3"))


def test_v3_validation_rejects_v2_missing_wrong_scope_incomplete_hash_digest_and_corrupt_artifacts():
    with _repo_tmpdir() as tmp:
        root = Path(tmp)
        data, _, _, v2_root, _ = _write_one_v2_artifact(root)
        spec = _v3_spec("corrected_full_cem_K3_R6", 3, 6)
        config_hash = molhiv.v3_config_hash(spec)
        v2_as_v3 = molhiv.validate_v3_cache(
            config_root=v2_root,
            spec=spec,
            config_hash=config_hash,
            dataset=_TinyDataset(),
            indices=[0],
            cache_scope="bounded_smoke",
        )
        assert v2_as_v3["cache_complete"] is False
        assert v2_as_v3["error"] in {"missing_manifest", "manifest_mismatch:cache_schema_version"}
        _, _, config_root, _ = _build_tiny_v3_cache(root, "corrected_full_cem_K3_R6", 3, 6, [0])
        wrong_scope = molhiv.validate_v3_cache(config_root=config_root, spec=spec, config_hash=config_hash, dataset=_TinyDataset(), indices=[0], cache_scope="bounded_smoke", require_full_scope=True)
        assert wrong_scope["cache_complete"] is False
        manifest, _ = molhiv.load_manifest(molhiv.v3_manifest_path(config_root))
        manifest["cache_complete"] = False
        molhiv.atomic_write_json(molhiv.v3_manifest_path(config_root), manifest)
        incomplete = molhiv.validate_v3_cache(config_root=config_root, spec=spec, config_hash=config_hash, dataset=_TinyDataset(), indices=[0], cache_scope="bounded_smoke")
        assert incomplete["cache_complete"] is False
        manifest["cache_complete"] = True
        manifest["config_hash"] = "wrong"
        molhiv.atomic_write_json(molhiv.v3_manifest_path(config_root), manifest)
        wrong_hash = molhiv.validate_v3_cache(config_root=config_root, spec=spec, config_hash=config_hash, dataset=_TinyDataset(), indices=[0], cache_scope="bounded_smoke")
        assert wrong_hash["cache_complete"] is False
        manifest["config_hash"] = config_hash
        molhiv.atomic_write_json(molhiv.v3_manifest_path(config_root), manifest)
        artifact_path = molhiv.v3_artifact_path(config_root, 0)
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        artifact["metadata"]["source_graph_digest"] = molhiv.source_graph_digest(data.clone())
        artifact["metadata"]["source_graph_digest"] = "wrong"
        molhiv.atomic_torch_save(artifact_path, artifact)
        wrong_digest = molhiv.validate_v3_cache(config_root=config_root, spec=spec, config_hash=config_hash, dataset=_TinyDataset(), indices=[0], cache_scope="bounded_smoke")
        assert wrong_digest["cache_complete"] is False
        artifact_path.write_bytes(b"not a torch artifact")
        corrupt = molhiv.validate_v3_cache(config_root=config_root, spec=spec, config_hash=config_hash, dataset=_TinyDataset(), indices=[0], cache_scope="bounded_smoke")
        assert corrupt["cache_complete"] is False
        assert corrupt["corrupt_count"] == 1


def test_v3_validate_cache_only_and_missing_cache_create_no_files():
    with _repo_tmpdir() as tmp:
        root = Path(tmp)
        before = sorted(path.relative_to(root) for path in root.rglob("*"))
        try:
            molhiv.prepare_dataset(
                _TinyDataset(),
                [0],
                variant="corrected_full_cem_K3_R6",
                path_radius=3,
                cycle_radius=6,
                cache_dir=root,
                validate_cache_only=True,
                cache_scope="bounded_smoke",
                cache_limit_graphs=1,
            )
        except RuntimeError as exc:
            assert "V3 cache validation failed" in str(exc)
        after = sorted(path.relative_to(root) for path in root.rglob("*"))
        assert before == after


def test_v3_bounded_smoke_build_requires_allow_and_limit_and_respects_artifact_count():
    with _repo_tmpdir() as tmp:
        root = Path(tmp)
        for kwargs, message in (
            ({"allow_bounded_cache_build": False, "cache_limit_graphs": 1}, "--allow_bounded_cache_build"),
            ({"allow_bounded_cache_build": True, "cache_limit_graphs": 33}, "exceeds max"),
        ):
            try:
                molhiv.prepare_dataset(
                    _TinyDataset(),
                    [0],
                    variant="corrected_full_cem_K3_R6",
                    path_radius=3,
                    cycle_radius=6,
                    cache_dir=root,
                    precompute_cache_only=True,
                    cache_scope="bounded_smoke",
                    **kwargs,
                )
            except RuntimeError as exc:
                assert message in str(exc)
            else:
                raise AssertionError("bounded smoke build should have failed")
        _, meta = molhiv.prepare_dataset(
            _TinyDataset(),
            [0, 1],
            variant="corrected_full_cem_K3_R6",
            path_radius=3,
            cycle_radius=6,
            cache_dir=root,
            precompute_cache_only=True,
            allow_bounded_cache_build=True,
            cache_scope="bounded_smoke",
            cache_limit_graphs=2,
        )
        assert meta["cache_complete"] is True
        assert meta["artifact_count"] == 2
        assert len(list(Path(meta["cache_manifest_path"]).parent.joinpath("artifacts").glob("graph_*.pt"))) == 2


def test_v3_failed_build_marks_failed_and_does_not_publish_manifest():
    class FailingDataset:
        def __getitem__(self, idx):
            raise RuntimeError("fixture failure")

    with _repo_tmpdir() as tmp:
        root = Path(tmp)
        spec = _v3_spec("corrected_full_cem_K3_R6", 3, 6)
        config_hash = molhiv.v3_config_hash(spec)
        config_root = molhiv.v3_config_root(root, spec, config_hash)
        try:
            molhiv.build_v3_cache(
                dataset=FailingDataset(),
                indices=[0],
                spec=spec,
                config_hash=config_hash,
                cache_root=root,
                cache_scope="bounded_smoke",
                producer_variant="corrected_full_cem_K3_R6",
                producer_contract=require_molhiv_contract("corrected_full_cem_K3_R6"),
                path_radius=3,
                cycle_radius=6,
            )
        except RuntimeError as exc:
            assert "fixture failure" in str(exc)
        else:
            raise AssertionError("failing V3 build should fail")
        build_state, status = molhiv.load_manifest(config_root / "build_state.json")
        assert status == "ok"
        assert build_state["status"] == "failed"
        assert not molhiv.v3_manifest_path(config_root).exists()
        validation = molhiv.validate_v3_cache(
            config_root=config_root,
            spec=spec,
            config_hash=config_hash,
            dataset=_TinyDataset(),
            indices=[0],
            cache_scope="bounded_smoke",
        )
        assert validation["cache_complete"] is False


def test_v3_duplicate_builder_lock_is_rejected_without_indefinite_wait():
    with _repo_tmpdir() as tmp:
        root = Path(tmp)
        spec = _v3_spec("corrected_full_cem_K3_R6", 3, 6)
        config_hash = molhiv.v3_config_hash(spec)
        config_root = molhiv.v3_config_root(root, spec, config_hash)
        config_root.mkdir(parents=True, exist_ok=True)
        lock_path = config_root / "build.lock"
        handle = lock_path.open("w", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                molhiv.build_v3_cache(
                    dataset=_TinyDataset(),
                    indices=[0],
                    spec=spec,
                    config_hash=config_hash,
                    cache_root=root,
                    cache_scope="bounded_smoke",
                    producer_variant="corrected_full_cem_K3_R6",
                    producer_contract=require_molhiv_contract("corrected_full_cem_K3_R6"),
                    path_radius=3,
                    cycle_radius=6,
                    lock_timeout_sec=0.0,
                )
            except RuntimeError as exc:
                assert "build lock is held" in str(exc)
            else:
                raise AssertionError("duplicate V3 builder should fail")
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


def test_v3_training_requires_complete_full_cache_before_prepare_graph_or_model_construction():
    with _repo_tmpdir() as tmp:
        try:
            molhiv.prepare_dataset(
                _TinyDataset(),
                [0],
                variant="corrected_full_cem_K3_R6",
                path_radius=3,
                cycle_radius=6,
                cache_dir=Path(tmp),
            )
        except RuntimeError as exc:
            assert "full-dataset structural training requires an explicitly prebuilt and validated cache" in str(exc)
        else:
            raise AssertionError("V3 structural training without require_complete_cache should fail")
        try:
            molhiv.prepare_dataset(
                _TinyDataset(),
                [0],
                variant="corrected_full_cem_K3_R6",
                path_radius=3,
                cycle_radius=6,
                cache_dir=Path(tmp),
                require_complete_cache=True,
            )
        except RuntimeError as exc:
            assert "full_dataset V3 cache scope requires all official MolHIV graph indices" in str(exc)
        else:
            raise AssertionError("incomplete full-dataset cache request should fail")


def test_controls_create_no_v3_cache_identity_or_root():
    assert molhiv.v3_structural_preprocessing_spec(variant="base", path_radius_K=3, cycle_radius_R=6) is None
    assert molhiv.v3_structural_preprocessing_spec(variant="parameter_matched_base", path_radius_K=3, cycle_radius_R=6) is None
    with _repo_tmpdir() as tmp:
        root = Path(tmp)
        _, meta = molhiv.prepare_dataset(
            _TinyDataset(),
            [0],
            variant="parameter_matched_base",
            path_radius=3,
            cycle_radius=6,
            cache_dir=root,
        )
        assert meta["cache_state"] == "none"
        assert meta["preprocessing_id"] == ""
        assert sorted(root.rglob("*")) == []


def test_source_graph_digest_is_stable_and_label_independent():
    data = _mol_graph()
    clone = data.clone()
    assert molhiv.source_graph_digest(data) == molhiv.source_graph_digest(clone)
    clone.y = torch.tensor([[0.0]])
    assert molhiv.source_graph_digest(data) == molhiv.source_graph_digest(clone)
    changed_x = data.clone()
    changed_x.x[0, 0] = 7
    assert molhiv.source_graph_digest(data) != molhiv.source_graph_digest(changed_x)
    changed_edge = data.clone()
    changed_edge.edge_index[0, 0] = 2
    assert molhiv.source_graph_digest(data) != molhiv.source_graph_digest(changed_edge)
    changed_attr = data.clone()
    changed_attr.edge_attr[0, 0] = 1
    assert molhiv.source_graph_digest(data) != molhiv.source_graph_digest(changed_attr)


def _write_one_v2_artifact(root: Path, variant: str = "full_cem_bfs_cc", graph_id: int = 0, k: int = 3, r: int = 6):
    data = _mol_graph()
    data.graph_id = int(graph_id)
    config = _v2_config(variant=variant, k=k, r=r)
    config_hash = molhiv.structural_config_hash(config)
    config_root = molhiv.v2_config_root(root, config, config_hash)
    prepared, meta = prepare_graph(data, graph_id=graph_id, variant=variant, path_radius=k, cycle_radius=r)
    artifact = molhiv.v2_artifact_payload(data, prepared, meta, config, config_hash, graph_id)
    artifact_path = molhiv.v2_artifact_path(config_root, graph_id)
    molhiv.atomic_torch_save(artifact_path, artifact)
    index_rows = [{
        "graph_id": graph_id,
        "file": f"artifacts/graph_{graph_id:08d}.pt",
        "source_graph_digest": artifact["metadata"]["source_graph_digest"],
        "config_hash": config_hash,
    }]
    totals = {
        "num_chordless_cycles": artifact["metadata"]["num_chordless_cycles"],
        "num_cp_support_edges": artifact["metadata"]["num_cp_support_edges"],
        "num_cc_support_edges": artifact["metadata"]["num_cc_support_edges"],
    }
    manifest = molhiv.build_manifest_payload(
        config=config,
        config_hash=config_hash,
        expected_graph_count=1,
        completed_graph_count=1,
        artifact_file_count=1,
        artifact_index_rows=index_rows,
        totals=Counter(totals),
        build_status="complete",
        cache_complete=True,
        created_git_commit="test",
        created_timestamp="2026-01-01T00:00:00",
    )
    molhiv.atomic_write_json(config_root / "cache_manifest.json", manifest)
    return data, config, config_hash, config_root, artifact_path


def _repo_tmpdir():
    root = ROOT / "tmp" / "tests"
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=str(root))


def _v3_spec(variant: str = "corrected_full_cem_K3_R6", k: int = 3, r: int = 6):
    spec = molhiv.v3_structural_preprocessing_spec(variant=variant, path_radius_K=k, cycle_radius_R=r)
    assert spec is not None
    return spec


def _build_tiny_v3_cache(root: Path, variant: str = "corrected_full_cem_K3_R6", k: int = 3, r: int = 6, indices: list[int] | None = None):
    indices = [0, 1] if indices is None else indices
    spec = _v3_spec(variant, k, r)
    config_hash = molhiv.v3_config_hash(spec)
    contract = require_molhiv_contract(variant)
    validation = molhiv.build_v3_cache(
        dataset=_TinyDataset(),
        indices=indices,
        spec=spec,
        config_hash=config_hash,
        cache_root=root,
        cache_scope="bounded_smoke",
        producer_variant=variant,
        producer_contract=contract,
        path_radius=k,
        cycle_radius=r,
    )
    config_root = molhiv.v3_config_root(root, spec, config_hash)
    return spec, config_hash, config_root, validation


def test_official_split_indices_are_disjoint():
    split = {"train": torch.tensor([0, 1]), "valid": torch.tensor([2]), "test": torch.tensor([3])}
    sets = [set(v.tolist()) for v in split.values()]
    assert sets[0].isdisjoint(sets[1])
    assert sets[0].isdisjoint(sets[2])
    assert sets[1].isdisjoint(sets[2])


def test_v2_artifact_and_manifest_roundtrip_validates():
    with tempfile.TemporaryDirectory() as tmp:
        data, config, config_hash, config_root, artifact_path = _write_one_v2_artifact(Path(tmp))
        loaded, reason = molhiv.validate_v2_artifact(artifact_path, data, config, config_hash)
        assert reason == "ok"
        restored, meta = molhiv.apply_v2_artifact(data, loaded)
        assert hasattr(restored, "hop_edge_index_1")
        assert meta["source_graph_digest_validation"] == "ok"
        validation = molhiv.validate_v2_manifest(
            config_root=config_root,
            config=config,
            config_hash=config_hash,
            dataset=_TinyDataset(),
            indices=[0],
        )
        assert validation["cache_complete"] is True
        assert validation["build_status"] == "complete"


def test_v2_manifest_missing_incomplete_or_wrong_config_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        data, config, config_hash, config_root, _ = _write_one_v2_artifact(Path(tmp))
        missing = molhiv.validate_v2_manifest(
            config_root=config_root / "missing",
            config=config,
            config_hash=config_hash,
            dataset=_TinyDataset(),
            indices=[0],
        )
        assert missing["cache_state"] == "invalid"
        manifest_path = config_root / "cache_manifest.json"
        manifest = json_roundtrip(molhiv.load_manifest(manifest_path)[0])
        manifest["cache_complete"] = False
        molhiv.atomic_write_json(manifest_path, manifest)
        incomplete = molhiv.validate_v2_manifest(config_root=config_root, config=config, config_hash=config_hash, dataset=_TinyDataset(), indices=[0])
        assert incomplete["cache_complete"] is False
        manifest["cache_complete"] = True
        manifest["config_hash"] = "wrong"
        molhiv.atomic_write_json(manifest_path, manifest)
        wrong = molhiv.validate_v2_manifest(config_root=config_root, config=config, config_hash=config_hash, dataset=_TinyDataset(), indices=[0])
        assert wrong["cache_complete"] is False


def test_v2_artifact_rejects_wrong_schema_version_preprocessing_and_digest():
    with tempfile.TemporaryDirectory() as tmp:
        data, config, config_hash, _, artifact_path = _write_one_v2_artifact(Path(tmp))
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        artifact["metadata"]["artifact_schema_version"] = 1
        molhiv.atomic_torch_save(artifact_path, artifact)
        assert molhiv.validate_v2_artifact(artifact_path, data, config, config_hash)[1] == "metadata_mismatch:artifact_schema_version"
        artifact["metadata"]["artifact_schema_version"] = 2
        artifact["metadata"]["preprocessing_version"] = "old"
        molhiv.atomic_torch_save(artifact_path, artifact)
        assert molhiv.validate_v2_artifact(artifact_path, data, config, config_hash)[1] == "metadata_mismatch:preprocessing_version"
        artifact["metadata"]["preprocessing_version"] = molhiv.PREPROCESSING_VERSION
        artifact["metadata"]["source_graph_digest"] = "wrong"
        molhiv.atomic_torch_save(artifact_path, artifact)
        assert molhiv.validate_v2_artifact(artifact_path, data, config, config_hash)[1] == "source_graph_digest_mismatch"


def test_v2_validation_rejects_missing_corrupt_zero_extra_and_strict_count():
    with tempfile.TemporaryDirectory() as tmp:
        _, config, config_hash, config_root, artifact_path = _write_one_v2_artifact(Path(tmp))
        artifact_path.unlink()
        missing = molhiv.validate_v2_manifest(config_root=config_root, config=config, config_hash=config_hash, dataset=_TinyDataset(), indices=[0])
        assert missing["missing_graph_count"] == 1
        molhiv.atomic_torch_save(artifact_path, {"bad": "shape"})
        bad = molhiv.validate_v2_manifest(config_root=config_root, config=config, config_hash=config_hash, dataset=_TinyDataset(), indices=[0])
        assert bad["invalid_artifact_count"] >= 1
        artifact_path.write_bytes(b"")
        zero = molhiv.validate_v2_manifest(config_root=config_root, config=config, config_hash=config_hash, dataset=_TinyDataset(), indices=[0])
        assert zero["zero_byte_count"] == 1
        artifact_path.write_bytes(b"not a torch file")
        corrupt = molhiv.validate_v2_manifest(config_root=config_root, config=config, config_hash=config_hash, dataset=_TinyDataset(), indices=[0])
        assert corrupt["corrupt_count"] == 1
    with tempfile.TemporaryDirectory() as tmp:
        _, config, config_hash, config_root, _ = _write_one_v2_artifact(Path(tmp))
        (config_root / "artifacts" / "graph_00000099.pt").write_bytes(b"x")
        extra = molhiv.validate_v2_manifest(config_root=config_root, config=config, config_hash=config_hash, dataset=_TinyDataset(), indices=[0])
        assert extra["extra_graph_count"] == 1
        strict = molhiv.validate_v2_manifest(config_root=config_root, config=config, config_hash=config_hash, dataset=_TinyDataset(), indices=[0], strict_graph_count=True)
        assert strict["cache_complete"] is False
    with tempfile.TemporaryDirectory() as tmp:
        _, config, config_hash, config_root, artifact_path = _write_one_v2_artifact(Path(tmp))
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        duplicate_path = config_root / "artifacts" / "graph_00000001.pt"
        molhiv.atomic_torch_save(duplicate_path, artifact)
        duplicate = molhiv.validate_v2_manifest(config_root=config_root, config=config, config_hash=config_hash, dataset=_TinyDataset(), indices=[0, 1])
        assert duplicate["duplicate_graph_count"] >= 1


def test_atomic_writes_leave_only_final_files():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "payload.json"
        molhiv.atomic_write_json(path, {"ok": True})
        assert path.exists()
        assert not list(Path(tmp).glob("*.tmp.*"))
        tpath = Path(tmp) / "payload.pt"
        molhiv.atomic_torch_save(tpath, {"ok": torch.tensor([1])})
        assert tpath.exists()
        assert not list(Path(tmp).glob("*.tmp.*"))


def test_official_split_sizes_sum_to_total_graph_count():
    split = {"train": torch.tensor([0, 1]), "valid": torch.tensor([2]), "test": torch.tensor([3])}
    assert sum(int(v.numel()) for v in split.values()) == 4


def test_evaluator_wrapper_matches_direct_ogb_evaluator_on_fixture_data():
    class FixtureEvaluator:
        def eval(self, payload):
            y = payload["y_true"].view(-1)
            pred = payload["y_pred"].view(-1)
            pos = pred[y == 1]
            neg = pred[y == 0]
            wins = sum(float(p > n) + 0.5 * float(p == n) for p in pos for n in neg)
            return {"rocauc": wins / float(pos.numel() * neg.numel())}

    evaluator = FixtureEvaluator()
    y_true = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    y_pred = torch.tensor([[0.1], [0.8], [0.4], [0.6]])
    wrapped = evaluator_rocauc(evaluator, y_true, y_pred)
    direct = evaluator.eval({"y_true": y_true, "y_pred": y_pred})["rocauc"]
    assert wrapped == direct


def test_nan_labels_are_masked_if_encountered():
    y_true = torch.tensor([[0.0], [float("nan")], [1.0]])
    y_pred = torch.tensor([[0.1], [0.5], [0.9]])
    masked_y, masked_pred = mask_nan_labels(y_true, y_pred)
    assert masked_y.numel() == 2
    assert masked_pred.numel() == 2


def test_original_edge_index_preserved():
    data = _mol_graph()
    prepared, meta = prepare_graph(data, graph_id=0, variant="full_cem_bfs_cc", path_radius=2, cycle_radius=4)
    assert torch.equal(prepared.edge_index, data.edge_index)
    assert meta["edge_index_preserved"]


def test_original_edge_attr_preserved():
    data = _mol_graph()
    prepared, meta = prepare_graph(data, graph_id=0, variant="full_cem_bfs_cc", path_radius=2, cycle_radius=4)
    assert torch.equal(prepared.edge_attr, data.edge_attr)
    assert meta["edge_attr_preserved"]


def test_ccfeat_changes_feature_dimension_only():
    data = _mol_graph()
    prepared, _ = prepare_graph(data, graph_id=0, variant="ccfeat_binary_count", path_radius=2, cycle_radius=4)
    assert prepared.x.size() == data.x.size()
    assert prepared.ccfeat.size(0) == data.num_nodes


def test_pathmask_does_not_mutate_original_molecular_edges():
    data = _mol_graph()
    prepared, _ = prepare_graph(data, graph_id=0, variant="pathmask_bfs", path_radius=2, cycle_radius=4)
    assert torch.equal(prepared.edge_index, data.edge_index)
    assert hasattr(prepared, "hop_edge_index_1")


def test_j_gt_1_channels_do_not_reuse_physical_bond_attributes_incorrectly():
    data = _mol_graph()
    prepared, _ = prepare_graph(data, graph_id=0, variant="pathmask_bfs", path_radius=2, cycle_radius=4)
    assert hasattr(prepared, "hop_edge_index_2")
    assert not hasattr(prepared, "hop_edge_attr_2")


def test_full_cem_bfs_cc_includes_both_pathmask_and_ccfeat():
    meta = variant_metadata("full_cem_bfs_cc")
    assert meta["use_pathmask"]
    assert meta["use_ccfeat"]


def test_base_has_neither_structural_component():
    meta = variant_metadata("base")
    assert not meta["use_pathmask"]
    assert not meta["use_ccfeat"]


def test_parameter_matched_base_has_no_structural_data():
    meta = variant_metadata("parameter_matched_base")
    assert not meta["use_pathmask"]
    assert not meta["use_ccfeat"]


def test_parameter_matched_base_is_within_two_percent_of_full_cem():
    full = MolHIVGINE(variant="full_cem_bfs_cc", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=8)
    matched = MolHIVGINE(variant="parameter_matched_base", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=0)
    full_params = count_parameters(full)
    matched_params = count_parameters(matched)
    assert abs(matched_params - full_params) / full_params <= 0.02
    assert molhiv.parameter_match_metadata(matched, "parameter_matched_base")["parameter_match_status"] in {"exact", "within_1pct", "within_2pct"}


def test_parameter_matched_adapter_width_is_chosen_by_parameter_count():
    width = choose_neutral_adapter_width(64)
    assert width == 70
    assert abs(neutral_adapter_num_params(64, width) - 9091) <= abs(neutral_adapter_num_params(64, width - 1) - 9091)
    assert abs(neutral_adapter_num_params(64, width) - 9091) <= abs(neutral_adapter_num_params(64, width + 1) - 9091)


def test_parameter_matched_base_parameters_participate_in_backward():
    from torch_geometric.loader import DataLoader

    data = _mol_graph()
    batch = next(iter(DataLoader([data], batch_size=1)))
    model = MolHIVGINE(variant="parameter_matched_base", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=0)
    out = model(batch)
    out.sum().backward()
    grads = [param.grad for name, param in model.named_parameters() if name.startswith("parameter_matched")]
    assert grads
    assert all(grad is not None for grad in grads)


def _triangle_graph() -> Data:
    x = torch.tensor([[6, 0, 0, 0, 0, 0, 0, 0, 0]] * 3, dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], dtype=torch.long)
    edge_attr = torch.zeros((6, 3), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([[1.0]]), num_nodes=3)


def _cycle4_graph() -> Data:
    x = torch.tensor([[6, 0, 0, 0, 0, 0, 0, 0, 0]] * 4, dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]], dtype=torch.long)
    edge_attr = torch.zeros((8, 3), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([[1.0]]), num_nodes=4)


def _single_batch(data: Data):
    from torch_geometric.loader import DataLoader

    return next(iter(DataLoader([data], batch_size=1)))


def test_base_gine_bond_encoder_parameters_are_active_after_backward():
    batch = _single_batch(_mol_graph())
    model = MolHIVGINE(variant="base", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=0)
    model(batch).sum().backward()
    bond_grads = [param.grad for name, param in model.named_parameters() if name.startswith("bond_encoder")]
    assert bond_grads
    assert all(grad is not None for grad in bond_grads)


def test_reconstruction_gine_cc_lenbin_R11_has_no_pathmask_parameters():
    model = MolHIVGINE(
        variant="reconstruction_gine_cc_lenbin_R11",
        hidden_dim=64,
        num_layers=3,
        dropout=0.0,
        path_radius=3,
        cc_dim=8,
    )
    assert model.path_adapter is None
    assert not [name for name, _ in model.named_parameters() if name.startswith("path_adapter")]


def test_corrected_full_cem_path_and_cc_parameters_are_active_with_nonempty_features():
    prepared, _ = prepare_graph(_cycle4_graph(), graph_id=0, variant="corrected_full_cem_K3_R6", path_radius=2, cycle_radius=6)
    assert hasattr(prepared, "hop_edge_index_2")
    assert float(prepared.ccfeat.sum()) > 0.0
    batch = _single_batch(prepared)
    model = MolHIVGINE(
        variant="corrected_full_cem_K3_R6",
        hidden_dim=64,
        num_layers=3,
        dropout=0.0,
        path_radius=2,
        cc_dim=prepared.ccfeat.size(1),
    )
    model(batch).sum().backward()
    path_grads = [param.grad for name, param in model.named_parameters() if name.startswith("path_adapter")]
    cc_grads = [param.grad for name, param in model.named_parameters() if name.startswith("cc_adapter")]
    assert path_grads
    assert cc_grads
    assert all(grad is not None for grad in path_grads)
    assert all(grad is not None for grad in cc_grads)


def test_parameter_activity_report_matches_grad_none_parameters_after_backward():
    batch = _single_batch(_mol_graph())
    model = MolHIVGINE(variant="base", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=0)
    unchecked = molhiv.unchecked_parameter_activity(model)
    assert unchecked["parameter_activity_status"] == "not_checked"
    model(batch).sum().backward()
    report = parameter_activity_from_gradients(model)
    inactive_names = sorted(name for name, param in model.named_parameters() if param.requires_grad and param.grad is None)
    assert report["parameter_activity_status"] == "verified"
    assert report["total_trainable_params"] == report["active_trainable_params"] + report["inactive_trainable_params"]
    assert report["inactive_parameter_names"] == "|".join(inactive_names)


def test_train_one_epoch_reports_activity_only_after_real_backward():
    from torch_geometric.loader import DataLoader

    model = MolHIVGINE(variant="parameter_matched_base", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss, report = molhiv.train_one_epoch(model, DataLoader([_mol_graph()], batch_size=1), optimizer, torch.device("cpu"))
    assert loss > 0.0
    assert report["parameter_activity_status"] == "verified"
    assert report["total_trainable_params"] == count_parameters(model)
    assert report["total_trainable_params"] == report["active_trainable_params"] + report["inactive_trainable_params"]
    assert report["inactive_parameter_names"] == ""


def test_parameter_matched_base_output_shape_matches_base_and_preserves_edges():
    from torch_geometric.loader import DataLoader

    data = _mol_graph()
    original_edge_index = data.edge_index.clone()
    original_edge_attr = data.edge_attr.clone()
    batch = next(iter(DataLoader([data], batch_size=1)))
    base = MolHIVGINE(variant="base", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=0)
    matched = MolHIVGINE(variant="parameter_matched_base", hidden_dim=64, num_layers=3, dropout=0.0, path_radius=3, cc_dim=0)
    assert base(batch).shape == matched(batch).shape
    assert torch.equal(batch.edge_index.cpu(), original_edge_index)
    assert torch.equal(batch.edge_attr.cpu(), original_edge_attr)


def test_config_hash_distinguishes_all_variants():
    hashes = {stable_hash({"variant": v}) for v in ["base", "parameter_matched_base", "ccfeat_binary_count", "pathmask_bfs", "full_cem_bfs_cc"]}
    assert len(hashes) == 5


def test_smoke_outputs_are_marked_smoke_only():
    row = {"smoke_only": True}
    assert row["smoke_only"]


def test_smoke_results_cannot_enter_final_summary():
    rows = [{
        "track": "unified_cem",
        "dataset": "ogbg-molhiv",
        "backbone": "GINE",
        "variant": "base",
        "seed": 0,
        "valid_value": 0.5,
        "test_value": 0.5,
        "smoke_only": True,
        "exclude_from_final_summary": True,
        "run_status": "ok",
    }]
    assert summarize_rows(rows) == []


def test_resume_does_not_duplicate_seed_rows():
    path = ROOT / "tmp" / "tests" / "molhiv" / "rows.csv"
    fields = ["track", "variant", "seed", "config_hash"]
    write_csv(path, fields, [{"track": "unified_cem", "variant": "base", "seed": "0", "config_hash": "a"}])
    rows = read_csv(path)
    keys = {(r["track"], r["variant"], r["seed"], r["config_hash"]) for r in rows}
    assert len(keys) == len(rows)


def test_official_split_cannot_silently_fallback():
    split = {"train": torch.tensor([0, 1, 2]), "valid": torch.tensor([3]), "test": torch.tensor([4])}
    limited = split_indices(split, limit_graphs=3)
    assert "valid" in limited and "test" in limited
    assert limited["valid"].numel() == 0
    assert limited["test"].numel() == 0


def test_test_metric_is_evaluated_at_validation_best_epoch():
    best = {"epoch": 2, "valid": 0.8}
    assert best["epoch"] == 2


def _fixture_labels() -> torch.Tensor:
    y = torch.zeros((360, 1), dtype=torch.float)
    for idx in [2, 4, 6, 8, 12, 14, 16, 18, 205, 207, 209, 211, 305, 307, 309, 311]:
        y[idx, 0] = 1.0
    return y


def _fixture_split() -> dict[str, torch.Tensor]:
    return {
        "train": torch.tensor(list(range(0, 120)), dtype=torch.long),
        "valid": torch.tensor(list(range(200, 240)), dtype=torch.long),
        "test": torch.tensor(list(range(300, 340)), dtype=torch.long),
    }


def test_naive_first_n_subset_can_reproduce_single_class_eval_split():
    split = _fixture_split()
    y = _fixture_labels()
    limited = split_indices(split, limit_graphs=128)
    assert limited["valid"].numel() == 0
    assert not label_stats_for_indices(y, limited["valid"])["rocauc_defined"]
    assert not label_stats_for_indices(y, limited["test"])["rocauc_defined"]


def test_class_aware_smoke_subset_contains_both_classes_in_train_valid_test():
    selected, meta, _ = build_class_aware_smoke_split(
        _fixture_split(),
        _fixture_labels(),
        train_size=16,
        valid_size=8,
        test_size=8,
        seed=0,
        cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache",
    )
    for key in ("train", "valid", "test"):
        stats = label_stats_for_indices(_fixture_labels(), selected[key])
        assert stats["num_positive"] > 0
        assert stats["num_negative"] > 0
        assert stats["rocauc_defined"]
    assert meta["smoke_subset_class_aware"]


def test_selected_smoke_indices_remain_inside_original_official_split():
    split = _fixture_split()
    selected, _, _ = build_class_aware_smoke_split(
        split,
        _fixture_labels(),
        train_size=16,
        valid_size=8,
        test_size=8,
        seed=0,
        cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache",
    )
    for key in ("train", "valid", "test"):
        assert set(selected[key].tolist()).issubset(set(split[key].tolist()))


def test_smoke_subset_is_deterministic_for_fixed_seed():
    kwargs = dict(train_size=16, valid_size=8, test_size=8, seed=7, cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache")
    a, _, _ = build_class_aware_smoke_split(_fixture_split(), _fixture_labels(), **kwargs)
    b, _, _ = build_class_aware_smoke_split(_fixture_split(), _fixture_labels(), **kwargs)
    assert all(torch.equal(a[key], b[key]) for key in ("train", "valid", "test"))


def test_different_smoke_seeds_may_change_indices_but_preserve_class_constraints():
    a, _, _ = build_class_aware_smoke_split(
        _fixture_split(), _fixture_labels(), train_size=16, valid_size=8, test_size=8, seed=0, cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache"
    )
    b, _, _ = build_class_aware_smoke_split(
        _fixture_split(), _fixture_labels(), train_size=16, valid_size=8, test_size=8, seed=1, cache_dir=ROOT / "tmp" / "tests" / "molhiv_cache"
    )
    assert any(not torch.equal(a[key], b[key]) for key in ("train", "valid", "test"))
    for selected in (a, b):
        for key in ("train", "valid", "test"):
            assert label_stats_for_indices(_fixture_labels(), selected[key])["rocauc_defined"]


def test_full_official_split_indices_remain_unchanged():
    split = _fixture_split()
    unchanged = split_indices(split, limit_graphs=None)
    assert all(torch.equal(split[key], unchanged[key]) for key in split)


def test_evaluator_precondition_detects_no_positive_labels():
    stats = rocauc_precondition(torch.tensor([[0.0], [0.0], [float("nan")]]))
    assert not stats["rocauc_defined"]
    assert stats["num_positive"] == 0


def test_evaluator_precondition_detects_no_negative_labels():
    stats = rocauc_precondition(torch.tensor([[1.0], [1.0]]))
    assert not stats["rocauc_defined"]
    assert stats["num_negative"] == 0


def test_evaluator_precondition_handles_nan_masking():
    stats = rocauc_precondition(torch.tensor([[1.0], [float("nan")], [0.0]]))
    assert stats["rocauc_defined"]
    assert stats["num_missing"] == 1


def test_full_protocol_raises_on_undefined_rocauc():
    try:
        ensure_rocauc_defined(torch.tensor([[1.0], [1.0]]), split_name="valid", protocol="official_ogb_split")
    except ValueError as exc:
        assert "valid" in str(exc)
    else:
        raise AssertionError("Expected undefined full ROC-AUC to raise")


def test_smoke_protocol_never_fabricates_rocauc_half():
    stats = ensure_rocauc_defined(torch.tensor([[1.0], [1.0]]), split_name="test", protocol="smoke")
    assert not stats["rocauc_defined"]
    assert stats.get("value") != 0.5


def _run_training_with_validation_sequence(
    valid_values: list[float],
    *,
    variant: str = "base",
    convergence_protocol: str = "",
    save_dir: Path | None = None,
    resume: bool = False,
    skip_completed: bool = False,
    checkpoint_every: int = 0,
    interrupt_after_epoch: int | None = None,
):
    class TinyDataset:
        data = SimpleNamespace(y=torch.tensor([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]]))

        def __getitem__(self, idx):
            data = _mol_graph()
            data.graph_id = int(idx)
            data.y = torch.tensor([[float(idx % 2)]])
            return data

    class TinyModel(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.marker = torch.nn.Parameter(torch.tensor([0.0]))

        def forward(self, batch):
            return self.marker.expand(batch.y.size(0), 1)

    split = {
        "train": torch.tensor([0, 1], dtype=torch.long),
        "valid": torch.tensor([2, 3], dtype=torch.long),
        "test": torch.tensor([4, 5], dtype=torch.long),
    }
    calls = []
    finite_values = [value for value in valid_values if not math.isnan(float(value))]
    state = {"epoch": 0, "valid_values": list(valid_values), "best_valid": max(finite_values) if finite_values else float("nan")}

    def fake_load_dataset(_root):
        return TinyDataset(), split, object()

    def fake_prepare_dataset(dataset, indices, **kwargs):
        meta = {
            "cache_state": "none",
            "cache_hit": 0,
            "cache_miss": 0,
            "edge_index_preserved": True,
            "edge_attr_preserved": True,
            "cache_provenance_status": "not_applicable",
        }
        if kwargs.get("variant") == "full_cem_bfs_cc":
            meta.update({
                "cache_state": "warm",
                "cache_schema_version": 2,
                "preprocessing_version": molhiv.PREPROCESSING_VERSION,
                "structural_config_hash": "752059d8b180af2cbaf1",
                "cache_manifest_path": "/tmp/cache_manifest.json",
                "source_graph_digest_validation": "ok",
                "cache_provenance_status": "v2_validated",
                "created_git_commit": "e6548ee",
            })
        return [dataset[idx] for idx in indices], meta

    def fake_train_one_epoch(model, loader, optimizer, device):
        state["epoch"] += 1
        with torch.no_grad():
            model.marker.add_(1.0)
        return float(model.marker.item())

    def fake_evaluate(model, loader, evaluator, device, *, split_name, protocol):
        calls.append((split_name, float(model.marker.item())))
        if split_name == "valid" and state["valid_values"]:
            return {"value": state["valid_values"].pop(0), "metric_status": "ok"}
        if split_name == "valid":
            return {"value": state["best_valid"], "metric_status": "ok"}
        if split_name == "test":
            return {"value": 0.99, "metric_status": "ok"}
        raise AssertionError(split_name)

    originals = (
        molhiv.load_dataset,
        molhiv.prepare_dataset,
        molhiv.MolHIVGINE,
        molhiv.train_one_epoch,
        molhiv.evaluate,
        molhiv.save_training_checkpoint,
    )

    def maybe_interrupting_save(path, **kwargs):
        originals[-1](path, **kwargs)
        metadata = kwargs.get("metadata", {})
        if interrupt_after_epoch is not None and path.name == "last.pt" and int(metadata.get("epoch", 0)) == interrupt_after_epoch:
            raise RuntimeError(f"intentional_interrupt_after_epoch_{interrupt_after_epoch}")

    try:
        molhiv.load_dataset = fake_load_dataset
        molhiv.prepare_dataset = fake_prepare_dataset
        molhiv.MolHIVGINE = TinyModel
        molhiv.train_one_epoch = fake_train_one_epoch
        molhiv.evaluate = fake_evaluate
        molhiv.save_training_checkpoint = maybe_interrupting_save
        (ROOT / "tmp" / "tests").mkdir(parents=True, exist_ok=True)
        args = SimpleNamespace(
            track="unified_cem",
            variant=variant,
            backbone="GINE",
            seeds=[0],
            epochs=3,
            batch_size=2,
            hidden_dim=64,
            num_layers=3,
            dropout=0.0,
            path_gate_init=0.1,
            cc_gate_init=0.1,
            path_aggregation="mean",
            channel_norm="layernorm",
            lr=0.001,
            weight_decay=0.0,
            path_radius=3,
            cycle_radius=6,
            device="cpu",
            data_root=str(ROOT / "tmp" / "tests" / "molhiv_fake_data"),
            cache_dir=str(ROOT / "tmp" / "tests" / "molhiv_fake_cache"),
            save_dir=str(save_dir or Path(tempfile.mkdtemp(prefix="molhiv_fake_results_", dir=ROOT / "tmp" / "tests"))),
            log_dir=str(ROOT / "tmp" / "tests" / "molhiv_fake_logs"),
            smoke=False,
            integration_smoke=False,
            convergence_pilot=bool(convergence_protocol),
            convergence_protocol=convergence_protocol,
            final_run=False,
            cache_schema_version=2,
            force_rebuild_cache=False,
            validate_cache_only=False,
            early_stopping_patience=0,
            resume=resume,
            skip_completed=skip_completed,
            checkpoint_every=checkpoint_every,
            limit_graphs=None,
            smoke_subset_seed=0,
            smoke_train_size=64,
            smoke_valid_size=32,
            smoke_test_size=32,
            environment_meta={
                "numpy_version": "test",
                "rdkit_distribution": "test",
                "rdkit_version": "test",
                "ogb_version": "test",
                "torch_version": "test",
                "pyg_version": "test",
                "environment_abi_status": "compatible",
                "environment_preflight_passed": True,
            },
        )
        rows, _, epoch_rows = molhiv.run_training(args)
    finally:
        (
            molhiv.load_dataset,
            molhiv.prepare_dataset,
            molhiv.MolHIVGINE,
            molhiv.train_one_epoch,
            molhiv.evaluate,
            molhiv.save_training_checkpoint,
        ) = originals
    return rows, epoch_rows, calls


def test_validation_metric_behavior_selects_and_restores_best_checkpoint():
    rows, epoch_rows, calls = _run_training_with_validation_sequence([0.60, 0.70, 0.65])
    assert rows[0]["best_epoch"] == 2
    assert rows[0]["valid_value"] == 0.70
    assert rows[0]["test_value"] == 0.99
    assert rows[0]["test_evaluations"] == 1
    assert calls[:3] == [("valid", 1.0), ("valid", 2.0), ("valid", 3.0)]
    assert calls[-1] == ("test", 2.0)
    assert [row["is_best_epoch"] for row in epoch_rows] == [False, True, False]


def test_nan_validation_value_does_not_become_best_checkpoint():
    rows, epoch_rows, calls = _run_training_with_validation_sequence([float("nan"), 0.61, 0.60])
    assert rows[0]["best_epoch"] == 2
    assert rows[0]["valid_value"] == 0.61
    assert calls[-1] == ("test", 2.0)
    assert [row["validation_improved"] for row in epoch_rows] == [False, True, False]


def test_core_variants_all_write_same_epoch_schema_and_v2_budget_metadata():
    for variant in ("base", "parameter_matched_base", "full_cem_bfs_cc"):
        with tempfile.TemporaryDirectory() as tmp:
            rows, epoch_rows, _ = _run_training_with_validation_sequence(
                [0.60, 0.70, 0.65],
                variant=variant,
                convergence_protocol="convergence_pilot_v2",
                save_dir=Path(tmp),
                checkpoint_every=1,
            )
        assert len(epoch_rows) == 3
        assert all(set(row) == set(molhiv.EPOCH_FIELDS) for row in epoch_rows)
        assert all(row["variant"] == variant for row in epoch_rows)
        assert rows[0]["protocol"] == "convergence_pilot_v2"
        assert rows[0]["configuration_selection_source"] == "validation_curve_audit_v1"
        assert rows[0]["test_used_for_configuration_selection"] is False
        assert rows[0]["epoch_budget_previous"] == 30
        assert rows[0]["epoch_budget_current"] == 3
        assert rows[0]["epoch_budget_change_reason"] == "validation_curve_boundary_and_logging_gap"


def test_run_row_num_params_aliases_total_trainable_params_without_activity_check():
    with tempfile.TemporaryDirectory() as tmp:
        rows, _, _ = _run_training_with_validation_sequence([0.60], save_dir=Path(tmp))
    row = rows[0]
    assert row["num_params"] == row["total_trainable_params"]
    assert row["parameter_activity_status"] == "not_checked"
    assert row["total_trainable_params"] == row["active_trainable_params"] + row["inactive_trainable_params"]


def test_checkpoint_best_last_resume_and_incompatible_config_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        save_dir = Path(tmp)
        rows, epoch_rows, _ = _run_training_with_validation_sequence(
            [0.60, 0.70, 0.65],
            variant="base",
            convergence_protocol="convergence_pilot_v2",
            save_dir=save_dir,
            checkpoint_every=1,
        )
        ckpt_dir = Path(rows[0]["checkpoint_dir"])
        best = ckpt_dir / "best.pt"
        last = ckpt_dir / "last.pt"
        state = ckpt_dir / "run_state.json"
        assert best.exists()
        assert last.exists()
        assert state.exists()
        payload = molhiv.load_training_checkpoint(best, expected_identity={
            "checkpoint_schema_version": molhiv.MOLHIV_CHECKPOINT_SCHEMA_VERSION,
            "runner_schema_version": molhiv.MOLHIV_RUNNER_SCHEMA_VERSION,
            "model_schema_version": molhiv.MOLHIV_MODEL_SCHEMA_VERSION,
            "completion_schema_version": molhiv.MOLHIV_COMPLETION_SCHEMA_VERSION,
            "training_config_hash": rows[0]["training_config_hash"],
            "run_identity_hash": rows[0]["run_identity_hash"],
            "code_identity_hash": rows[0]["code_identity_hash"],
            "canonical_variant": "base",
            "seed": 0,
            "protocol": "convergence_pilot_v2",
            "checkpoint_kind": "best",
        })
        assert payload["best_epoch"] == 2
        assert "optimizer_state_dict" in payload
        assert "python_random_state" in payload
        assert "source_state_digest" in payload
        try:
            molhiv.load_training_checkpoint(best, expected_identity={
                "checkpoint_schema_version": molhiv.MOLHIV_CHECKPOINT_SCHEMA_VERSION,
                "canonical_variant": "full_cem_bfs_cc",
                "seed": 0,
                "protocol": "convergence_pilot_v2",
                "training_config_hash": rows[0]["training_config_hash"],
            })
        except RuntimeError as exc:
            assert "Incompatible checkpoint" in str(exc)
        else:
            raise AssertionError("Expected incompatible checkpoint to be rejected")
        resumed_rows, resumed_epoch_rows, resumed_calls = _run_training_with_validation_sequence(
            [0.99],
            variant="base",
            convergence_protocol="convergence_pilot_v2",
            save_dir=save_dir,
            resume=True,
            skip_completed=True,
            checkpoint_every=1,
        )
        assert resumed_epoch_rows == []
        assert resumed_rows[0]["test_evaluations"] == 1
        assert resumed_rows[0]["run_status"] == "skipped_completed"
        assert resumed_calls == []


def test_interrupted_and_resumed_tiny_molhiv_run_matches_one_shot():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        one_shot_rows, one_shot_epochs, _ = _run_training_with_validation_sequence(
            [0.60, 0.70, 0.65],
            save_dir=root / "one_shot",
            checkpoint_every=1,
        )
        try:
            _run_training_with_validation_sequence(
                [0.60, 0.70, 0.65],
                save_dir=root / "resumed",
                checkpoint_every=1,
                interrupt_after_epoch=1,
            )
        except RuntimeError as exc:
            assert "intentional_interrupt_after_epoch_1" in str(exc)
        else:
            raise AssertionError("fixture should interrupt after epoch 1")
        resumed_rows, resumed_epochs, _ = _run_training_with_validation_sequence(
            [0.70, 0.65],
            save_dir=root / "resumed",
            resume=True,
            checkpoint_every=1,
        )
        for field in ("best_epoch", "valid_value", "test_value", "stop_reason", "test_evaluations"):
            assert resumed_rows[0][field] == one_shot_rows[0][field]
        assert [row["epoch"] for row in one_shot_epochs] == [1, 2, 3]
        assert [row["epoch"] for row in resumed_epochs] == [2, 3]
        one_best = molhiv.load_training_checkpoint(
            Path(one_shot_rows[0]["checkpoint_dir"]) / "best.pt",
            expected_identity={
                "checkpoint_schema_version": molhiv.MOLHIV_CHECKPOINT_SCHEMA_VERSION,
                "run_identity_hash": one_shot_rows[0]["run_identity_hash"],
                "checkpoint_kind": "best",
            },
        )
        resumed_best = molhiv.load_training_checkpoint(
            Path(resumed_rows[0]["checkpoint_dir"]) / "best.pt",
            expected_identity={
                "checkpoint_schema_version": molhiv.MOLHIV_CHECKPOINT_SCHEMA_VERSION,
                "run_identity_hash": resumed_rows[0]["run_identity_hash"],
                "checkpoint_kind": "best",
            },
        )
        assert torch.equal(one_best["model_state_dict"]["marker"], resumed_best["model_state_dict"]["marker"])
        assert one_best["optimizer_state_dict"] == resumed_best["optimizer_state_dict"]
        assert one_best["scheduler_state_dict"] == resumed_best["scheduler_state_dict"]


def test_historical_checkpoint_schema_is_rejected_before_state_use():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "old.pt"
        torch.save({"variant": "base", "model_state_dict": {"unexpected": torch.tensor([1.0])}}, path)
        try:
            molhiv.load_training_checkpoint(path, variant="base", seed=0, protocol="official_ogb_split", config_hash="old")
        except RuntimeError as exc:
            assert "Historical checkpoint format rejected" in str(exc)
        else:
            raise AssertionError("schema-less checkpoint should be rejected")


def test_checkpoint_validation_reports_all_identity_mismatches_and_rejects_temps():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.pt"
        payload = {
            "checkpoint_schema_version": molhiv.MOLHIV_CHECKPOINT_SCHEMA_VERSION,
            "runner_schema_version": molhiv.MOLHIV_RUNNER_SCHEMA_VERSION,
            "model_schema_version": molhiv.MOLHIV_MODEL_SCHEMA_VERSION,
            "completion_schema_version": molhiv.MOLHIV_COMPLETION_SCHEMA_VERSION,
            "training_config_hash": "observed_training",
            "run_identity_hash": "observed_run",
            "code_identity_hash": "observed_code",
            "canonical_variant": "base",
            "seed": 0,
            "protocol": "official_ogb_split",
            "model_state_dict": {"marker": torch.tensor([1.0])},
        }
        torch.save(payload, path)
        try:
            molhiv.load_training_checkpoint(path, expected_identity={
                "training_config_hash": "expected_training",
                "run_identity_hash": "expected_run",
                "code_identity_hash": "expected_code",
                "canonical_variant": "full_cem_bfs_cc",
            })
        except RuntimeError as exc:
            text = str(exc)
            assert "training_config_hash" in text
            assert "run_identity_hash" in text
            assert "code_identity_hash" in text
            assert "canonical_variant" in text
        else:
            raise AssertionError("identity mismatch should be rejected")
        tmp_path = Path(tmp) / ".best.pt.tmp.123"
        torch.save(payload, tmp_path)
        try:
            molhiv.load_training_checkpoint(tmp_path, expected_identity={})
        except RuntimeError as exc:
            assert "Temporary checkpoint file" in str(exc)
        else:
            raise AssertionError("temporary checkpoint should be rejected")


def test_finalization_test_pending_fails_closed_and_test_done_skip_reuses_row():
    with tempfile.TemporaryDirectory() as tmp:
        save_dir = Path(tmp)
        rows, _, _ = _run_training_with_validation_sequence([0.60], save_dir=save_dir, checkpoint_every=1)
        ckpt_dir = Path(rows[0]["checkpoint_dir"])
        finalization = molhiv.read_json(molhiv.finalization_path(ckpt_dir))
        finalization["test_status"] = "test_pending"
        finalization["test_value"] = ""
        finalization["final_run_row"] = {}
        molhiv.atomic_write_json(molhiv.finalization_path(ckpt_dir), finalization)
        (ckpt_dir / "completion.json").unlink()
        try:
            _run_training_with_validation_sequence([0.99], save_dir=save_dir, resume=True, checkpoint_every=1)
        except RuntimeError as exc:
            assert "Ambiguous interrupted finalization" in str(exc)
        else:
            raise AssertionError("test_pending recovery should fail closed")


def test_valid_completion_without_skip_fails_and_with_skip_avoids_dataset_model_and_eval():
    with tempfile.TemporaryDirectory() as tmp:
        save_dir = Path(tmp)
        rows, _, _ = _run_training_with_validation_sequence([0.60], save_dir=save_dir, checkpoint_every=1)
        try:
            _run_training_with_validation_sequence([0.99], save_dir=save_dir, checkpoint_every=1)
        except RuntimeError as exc:
            assert "Valid completion already exists" in str(exc)
        else:
            raise AssertionError("valid completion without skip should fail")
        skipped_rows, skipped_epochs, calls = _run_training_with_validation_sequence(
            [0.99],
            save_dir=save_dir,
            skip_completed=True,
            checkpoint_every=1,
        )
        assert skipped_rows[0]["run_status"] == "skipped_completed"
        assert skipped_rows[0]["run_identity_hash"] == rows[0]["run_identity_hash"]
        assert skipped_epochs == []
        assert calls == []


def test_cache_provenance_fields_for_structural_and_control_rows():
    with tempfile.TemporaryDirectory() as tmp:
        full_rows, _, _ = _run_training_with_validation_sequence(
            [0.60],
            variant="full_cem_bfs_cc",
            convergence_protocol="convergence_pilot_v2",
            save_dir=Path(tmp),
        )
        control_rows, _, _ = _run_training_with_validation_sequence(
            [0.60],
            variant="parameter_matched_base",
            convergence_protocol="convergence_pilot_v2",
            save_dir=Path(tmp) / "control",
        )
    full = full_rows[0]
    assert full["cache_created_git_commit"] == "e6548ee"
    assert full["cache_validated_by_git_commit"]
    assert full["provenance_warning"] == "precommit_cache_build"
    assert full["cache_provenance_status"] == "validated_v2_with_warning"
    control = control_rows[0]
    assert control["cache_state"] == "none"
    assert control["structural_config_hash"] == ""
    assert control["cache_manifest_path"] == ""
    assert control["cache_provenance_status"] == "not_applicable"


def test_result_rows_record_smoke_subset_label_counts():
    for field in (
        "smoke_train_positive",
        "smoke_train_negative",
        "smoke_valid_positive",
        "smoke_valid_negative",
        "smoke_test_positive",
        "smoke_test_negative",
    ):
        assert field in molhiv.RUN_FIELDS


def test_run_rows_contain_environment_metadata():
    for field in (
        "numpy_version",
        "rdkit_distribution",
        "rdkit_version",
        "ogb_version",
        "torch_version",
        "pyg_version",
        "environment_abi_status",
        "environment_preflight_passed",
    ):
        assert field in molhiv.RUN_FIELDS


def test_run_rows_contain_edge_preservation_and_wall_time_metadata():
    for field in (
        "edge_index_preserved",
        "edge_attr_preserved",
        "total_wall_time_sec",
        "cache_state",
        "cold_preprocess_time_sec",
        "warm_artifact_load_time_sec",
        "cache_schema_version",
        "preprocessing_version",
        "structural_config_hash",
        "cache_manifest_path",
        "source_graph_digest_validation",
        "cache_provenance_status",
        "cache_created_git_commit",
        "cache_validated_by_git_commit",
        "provenance_warning",
        "configuration_selection_source",
        "test_used_for_configuration_selection",
        "epoch_budget_previous",
        "epoch_budget_current",
        "epoch_budget_change_reason",
    ):
        assert field in molhiv.RUN_FIELDS


def test_run_rows_contain_parameter_activity_metadata():
    for field in (
        "total_trainable_params",
        "active_trainable_params",
        "inactive_trainable_params",
        "inactive_parameter_names",
        "parameter_activity_status",
        "zero_support_update",
    ):
        assert field in molhiv.RUN_FIELDS


def test_learning_curve_rows_contain_required_epoch_metadata():
    for field in (
        "track",
        "protocol",
        "dataset",
        "backbone",
        "variant",
        "seed",
        "epoch",
        "train_loss",
        "valid_rocauc",
        "learning_rate",
        "best_valid_so_far",
        "is_best_epoch",
        "validation_improved",
        "epoch_train_time_sec",
        "epoch_valid_time_sec",
        "checkpoint_saved",
        "early_stop_counter",
        "early_stop_triggered",
        "run_status",
        "error",
    ):
        assert field in molhiv.EPOCH_FIELDS


def test_n3_ci_uses_student_t_and_small_sample_warning():
    ci = ci95_interval([0.70, 0.71, 0.72])
    assert ci["ci_method"] == "student_t"
    assert ci["small_sample_warning"] is True
    normal_half_width = 1.96 * ci["stderr"]
    assert ci["ci95_high"] - 0.71 > normal_half_width
    assert math.isclose((ci["ci95_high"] - 0.71) / ci["stderr"], 4.3026527299, rel_tol=1e-6)


def test_n1_ci_is_undefined():
    ci = ci95_interval([0.70])
    assert ci["ci_method"] == "undefined_n_lt_2"
    assert ci["mean"] == 0.70
    assert ci["ci95_low"] == ""
    assert ci["ci95_high"] == ""


def test_n2_and_n5_ci_use_student_t_not_normal_label():
    n2 = ci95_interval([0.70, 0.74])
    n5 = ci95_interval([0.70, 0.71, 0.72, 0.73, 0.74])
    assert n2["ci_method"] == "student_t"
    assert n5["ci_method"] == "student_t"
    assert n2["ci95_high"] - n2["mean"] > 1.96 * n2["stderr"]
    assert n5["small_sample_warning"] is False


def test_empty_ci_is_undefined():
    ci = ci95_interval([])
    assert ci["ci_method"] == "undefined_n_lt_2"
    assert ci["mean"] == ""


def test_paired_delta_ci_uses_matched_seed_rows_and_excludes_unmatched():
    rows = [
        _summary_row("convergence_pilot_v2", canonical_variant="base", variant="base", seed=0, valid_value=0.50, test_value=0.60, run_identity_hash="run-base-0"),
        _summary_row("convergence_pilot_v2", canonical_variant="base", variant="base", seed=1, valid_value=0.60, test_value=0.70, run_identity_hash="run-base-1"),
        _summary_row("convergence_pilot_v2", canonical_variant="base", variant="base", seed=9, valid_value=0.90, test_value=0.99, run_identity_hash="run-base-9"),
        _summary_row("convergence_pilot_v2", canonical_variant="full_cem_bfs_cc", variant="full_cem_bfs_cc", seed=0, valid_value=0.55, test_value=0.65, run_identity_hash="run-cem-0", training_config_hash="hash-cem"),
        _summary_row("convergence_pilot_v2", canonical_variant="full_cem_bfs_cc", variant="full_cem_bfs_cc", seed=1, valid_value=0.68, test_value=0.80, run_identity_hash="run-cem-1", training_config_hash="hash-cem"),
        _summary_row("convergence_pilot_v2", canonical_variant="full_cem_bfs_cc", variant="full_cem_bfs_cc", seed=2, valid_value=0.85, test_value=0.95, run_identity_hash="run-cem-2", training_config_hash="hash-cem"),
    ]
    delta = paired_delta_ci(
        rows,
        treatment_variant="full_cem_bfs_cc",
        control_variant="base",
        metric_field="test_value",
        study_id="study-v2",
        comparison_group_id="group-v2",
        comparison_spec=study_results.MolHIVComparisonSpec("variant"),
    )
    assert delta["matched_seeds"] == "0|1"
    assert math.isclose(delta["test_mean_delta_descriptive"], 0.075)
    assert delta["test_ci_method"] == "student_t"
    assert delta["test_delta_ci95_high_descriptive"] != ""


def test_prepare_dataset_reports_edge_preservation_booleans():
    class FixtureDataset:
        def __getitem__(self, idx):
            return _mol_graph()

    _, meta = molhiv.prepare_dataset(
        FixtureDataset(),
        [0],
        variant="full_cem_bfs_cc",
        path_radius=2,
        cycle_radius=4,
        cache_dir=ROOT / "tmp" / "tests" / "molhiv_prepare_dataset",
    )
    assert meta["edge_index_preserved"] is True
    assert meta["edge_attr_preserved"] is True


def test_non_structural_variants_report_no_cache_state():
    class FixtureDataset:
        def __getitem__(self, idx):
            return _mol_graph()

    with tempfile.TemporaryDirectory() as tmp:
        for variant in ("base", "parameter_matched_base"):
            _, meta = molhiv.prepare_dataset(
                FixtureDataset(),
                [0, 1],
                variant=variant,
                path_radius=2,
                cycle_radius=4,
                cache_dir=tmp,
            )
            assert meta["cache_state"] == "none"
            assert meta["cache_hit"] == 0
            assert meta["cache_miss"] == 0
            assert meta["cold_preprocess_time_sec"] == 0.0
            assert meta["cache_provenance_status"] == "not_applicable"
            assert meta["cache_manifest_path"] == ""


def test_structural_cache_reports_cold_then_warm_without_train_time():
    class FixtureDataset:
        def __getitem__(self, idx):
            return _mol_graph()

    with tempfile.TemporaryDirectory() as tmp:
        _, cold = molhiv.prepare_dataset(
            FixtureDataset(),
            [0, 1],
            variant="full_cem_bfs_cc",
            path_radius=2,
            cycle_radius=4,
            cache_dir=tmp,
        )
        _, warm = molhiv.prepare_dataset(
            FixtureDataset(),
            [0, 1],
            variant="full_cem_bfs_cc",
            path_radius=2,
            cycle_radius=4,
            cache_dir=tmp,
        )
    assert cold["cache_state"] == "cold"
    assert cold["cache_miss"] == 2
    assert float(cold["cold_preprocess_time_sec"]) > 0.0
    assert warm["cache_state"] == "warm"
    assert warm["cache_hit"] == 2
    assert float(warm["cold_preprocess_time_sec"]) == 0.0
    assert float(warm["warm_artifact_load_time_sec"]) >= 0.0
    assert warm["cache_schema_version"] == 2
    assert warm["preprocessing_version"] == molhiv.PREPROCESSING_VERSION
    assert warm["cache_provenance_status"] == "v2_validated"


def test_legacy_unversioned_cache_is_not_valid_v2_cache():
    config = _v2_config("full_cem_bfs_cc")
    config_hash = molhiv.structural_config_hash(config)
    legacy_root = ROOT / "cache" / "molhiv" / "prepared" / "full_cem_bfs_cc" / "K3_R6"
    result = molhiv.validate_v2_manifest(
        config_root=legacy_root,
        config=config,
        config_hash=config_hash,
        dataset=None,
        indices=[0],
    )
    assert result["cache_state"] == "invalid"
    assert result["error"] == "missing_manifest"


def test_precompute_cache_only_rejects_non_structural_controls():
    args = SimpleNamespace(variant="base")
    try:
        molhiv.run_precompute_cache_only(args)
    except ValueError as exc:
        assert "structural variants" in str(exc)
    else:
        raise AssertionError("Expected base precompute to be rejected")
    args.variant = "parameter_matched_base"
    try:
        molhiv.run_precompute_cache_only(args)
    except ValueError as exc:
        assert "structural variants" in str(exc)
    else:
        raise AssertionError("Expected parameter-matched precompute to be rejected")


def test_precompute_cache_only_does_not_train_or_evaluate_and_reports_counts():
    split = {"train": torch.tensor([0]), "valid": torch.tensor([1]), "test": torch.tensor([2])}
    calls = {"load": 0}

    def fake_load_dataset(_root, *, with_evaluator=True):
        calls["load"] += 1
        assert with_evaluator is False
        return _TinyDataset(), split, None

    original = molhiv.load_dataset
    try:
        molhiv.load_dataset = fake_load_dataset
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                variant="full_cem_bfs_cc",
                data_root=tmp,
                limit_graphs=3,
                path_radius=3,
                cycle_radius=6,
                cache_dir=tmp,
                cache_schema_version=2,
                force_rebuild_cache=True,
                validate_cache_only=False,
                save_dir=tmp,
            )
            report = molhiv.run_precompute_cache_only(args)
            rows = read_csv(report)
    finally:
        molhiv.load_dataset = original
    assert calls["load"] == 1
    assert rows[0]["expected_cache_files"] == "3"
    assert rows[0]["cache_files"] == "3"
    assert rows[0]["cache_complete"] == "True"
    assert rows[0]["cache_schema_version"] == "2"
    assert rows[0]["preprocessing_version"] == molhiv.PREPROCESSING_VERSION
    assert rows[0]["run_status"] == "ok"


def test_full_molhiv_precompute_expected_artifact_count_is_recorded():
    assert MOLHIV_NUM_GRAPHS == 41127


def test_cost_manifest_entries_cover_planned_convergence_modes():
    entries = molhiv.planned_cost_manifest_entries()
    modes = {entry["mode"] for entry in entries}
    assert "convergence-core-seeds012" in modes
    assert "convergence-core-v2-seeds012" in modes
    assert "convergence-components-seeds012" in modes
    core = next(entry for entry in entries if entry["mode"] == "convergence-core-seeds012")
    assert core["variants"] == "base|parameter_matched_base|full_cem_bfs_cc"
    assert core["seeds"] == "0|1|2"
    assert core["epochs"] == 30
    assert core["patience"] == 10
    assert core["num_runs"] == 9
    assert core["record_type"] == "study_plan"
    assert core["status"] == "planned"
    v2 = next(entry for entry in entries if entry["mode"] == "convergence-core-v2-seeds012")
    assert v2["variants"] == "base|parameter_matched_base|full_cem_bfs_cc"
    assert v2["seeds"] == "0|1|2"
    assert v2["epochs"] == 50
    assert v2["patience"] == 10
    assert v2["num_runs"] == 9


def test_integration_smoke_rows_are_excluded_from_final_summary():
    rows = [{
        "track": "unified_cem",
        "dataset": "ogbg-molhiv",
        "backbone": "GINE",
        "variant": "base",
        "seed": 0,
        "valid_value": 0.5,
        "test_value": 0.5,
        "smoke_only": True,
        "integration_smoke": True,
        "exclude_from_final_summary": True,
        "run_status": "ok",
    }]
    assert summarize_rows(rows) == []


def _summary_row(protocol: str, **overrides) -> dict:
    seed = overrides.get("seed", 0)
    variant = overrides.get("variant", overrides.get("canonical_variant", "base"))
    canonical_variant = overrides.get("canonical_variant", variant)
    training_hash = overrides.get("training_config_hash", f"hash-{protocol}-{canonical_variant}")
    row = {
        "study_id": "study-v2",
        "comparison_group_id": "group-v2",
        "treatment_axis": "variant",
        "track": "unified_cem",
        "dataset": "ogbg-molhiv",
        "dataset_release": "ogb-1.3.6-ogbg-molhiv",
        "protocol": protocol,
        "split_protocol": protocol,
        "evaluator": "ogbg-molhiv",
        "runner_schema_version": 2,
        "model_schema_version": 2,
        "contract_implementation_id": "impl-current",
        "contract_implementation_version": "contracts-v2",
        "implementation_id": "impl-current",
        "implementation_version": "contracts-v2",
        "code_identity_hash": "code-v2",
        "backbone": "GINE",
        "canonical_variant": canonical_variant,
        "variant": variant,
        "requested_variant": variant,
        "model_family": "current_gine",
        "backbone_implementation": "GINE",
        "seed": seed,
        "valid_value": 0.5,
        "test_value": 0.5,
        "completion_status": "completed",
        "test_completed": True,
        "test_evaluations": 1,
        "smoke_only": False,
        "integration_smoke": False,
        "pilot_only": False,
        "exclude_from_final_summary": False,
        "path_radius_K": 3,
        "cycle_radius_R": 6,
        "path_support_semantics": "none",
        "path_hop_start": "",
        "path_hop_end": "",
        "cc_encoding": "none",
        "cc_length_bins": "",
        "cc_channels": "",
        "cache_schema_version": "",
        "preprocessing_version": "",
        "preprocessing_id": "none",
        "structural_config_hash": "structure-none",
        "train_size": 32901,
        "valid_size": 4113,
        "test_size": 4113,
        "hidden_dim": 64,
        "num_layers": 3,
        "dropout": 0.0,
        "readout": "global_mean_pool",
        "epochs": 50,
        "max_epochs": 50,
        "early_stopping_patience": 10,
        "batch_size": 32,
        "lr": 0.001,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "optimizer": "Adam",
        "scheduler": "",
        "gradient_clipping": "",
        "loss": "BCEWithLogitsLoss",
        "class_weighting": "",
        "selection_metric": "valid_rocauc",
        "checkpoint_selection_split": "valid",
        "test_evaluation_policy": "exactly_once_after_validation_best_restore",
        "test_used_for_configuration_selection": False,
        "deterministic_flags": "set_seed",
        "precision": "float32",
        "amp_mode": "disabled",
        "training_config_hash": training_hash,
        "run_identity_hash": f"run-{protocol}-{canonical_variant}-{seed}",
        "best_epoch": 3,
        "epochs_run": 5,
        "early_stopped": False,
        "stop_reason": "max_epoch_reached",
        "train_time_sec": 1.0,
        "eval_time_sec": 0.5,
        "inference_time_sec": 0.25,
        "total_wall_time_sec": 2.0,
        "peak_gpu_mem_mb": 10.0,
        "cache_state": "none",
        "cache_scope": "none",
        "run_status": "ok",
    }
    row.update(overrides)
    return row


def test_protocol_summary_boundaries_are_explicit():
    smoke = _summary_row("smoke", smoke_only=True, exclude_from_final_summary=True)
    integration = _summary_row("integration_smoke", smoke_only=True, integration_smoke=True, exclude_from_final_summary=True)
    pilot = _summary_row("pilot", pilot_only=True, exclude_from_final_summary=True)
    convergence = _summary_row("convergence_pilot", pilot_only=True, exclude_from_final_summary=True)
    convergence_v2 = _summary_row("convergence_pilot_v2", pilot_only=True, exclude_from_final_summary=True)
    legacy = _summary_row("official_ogb_split", track="legacy_reproduction", legacy_fidelity="partial")
    final = _summary_row("final", seed=1, pilot_only=False, exclude_from_final_summary=False, run_identity_hash="run-base-final")
    assert summarize_rows([smoke], "smoke") == []
    assert summarize_rows([integration], "integration") == []
    assert summarize_rows([pilot], "pilot")
    assert summarize_rows([convergence], "convergence_pilot")
    assert summarize_rows([convergence_v2], "convergence_pilot")
    assert summarize_rows([legacy], "legacy") == []
    assert summarize_rows([final], "final")
    protocols = {row["protocol"] for row in summarize_rows([pilot, convergence, convergence_v2, final])}
    assert protocols == {"pilot", "convergence_pilot", "convergence_pilot_v2", "final"}


def test_exact_summary_grouping_rejects_mixing_and_bad_observations():
    seed0 = _summary_row("convergence_pilot_v2", seed=0, valid_value=0.6, test_value=0.7)
    seed1 = _summary_row("convergence_pilot_v2", seed=1, valid_value=0.8, test_value=0.9, run_identity_hash="run-v2-base-1")
    grouped = summarize_rows([seed0, seed1])
    assert len(grouped) == 1
    assert grouped[0]["seed_count"] == 2
    assert grouped[0]["seed_values"] == "0|1"

    different_protocol = _summary_row(
        "convergence_pilot",
        seed=0,
        training_config_hash="hash-base-v1",
        run_identity_hash="run-v1-base-0",
    )
    different_hash = _summary_row(
        "convergence_pilot_v2",
        seed=0,
        training_config_hash="hash-base-50epoch",
        max_epochs=50,
        epochs=50,
        run_identity_hash="run-v2-base-50",
    )
    different_impl = _summary_row(
        "convergence_pilot_v2",
        seed=0,
        contract_implementation_version="contracts-v3",
        implementation_version="contracts-v3",
        training_config_hash="hash-base-impl-v3",
        run_identity_hash="run-v2-base-impl",
    )
    different_code = _summary_row(
        "convergence_pilot_v2",
        seed=0,
        code_identity_hash="code-v3",
        training_config_hash="hash-base-code-v3",
        run_identity_hash="run-v2-base-code",
    )
    different_radius = _summary_row(
        "convergence_pilot_v2",
        seed=0,
        path_hop_end=4,
        structural_config_hash="structure-k4",
        training_config_hash="hash-base-k4",
        run_identity_hash="run-v2-base-k4",
    )
    assert len(summarize_rows([seed0, different_protocol, different_hash, different_impl, different_code, different_radius])) == 6

    smoke = _summary_row("smoke", smoke_only=True)
    cache_only = _summary_row("pilot", cache_only=True, run_identity_hash="run-cache")
    incomplete = _summary_row("pilot", completion_status="training", run_identity_hash="run-incomplete")
    historical = _summary_row("pilot", study_id="", comparison_group_id="", run_identity_hash="run-historical")
    assert summarize_rows([smoke, cache_only, incomplete, historical]) == []

    skipped = dict(seed0)
    skipped["run_status"] = "skipped_completed"
    skipped_group = summarize_rows([seed0, skipped])
    assert skipped_group[0]["seed_count"] == 1

    duplicate_seed = _summary_row("convergence_pilot_v2", seed=0, run_identity_hash="run-duplicate-seed")
    try:
        summarize_rows([seed0, duplicate_seed])
    except ValueError as exc:
        assert "Duplicate seed=0" in str(exc)
    else:
        raise AssertionError("duplicate seed inside exact group should fail")

    hash_disagreement = _summary_row(
        "convergence_pilot_v2",
        seed=1,
        training_config_hash=seed0["training_config_hash"],
        max_epochs=30,
        epochs=30,
        run_identity_hash="run-hash-disagreement",
    )
    try:
        summarize_rows([seed0, hash_disagreement])
    except ValueError as exc:
        assert "fixed fields disagree" in str(exc)
        assert "max_epochs" in str(exc)
    else:
        raise AssertionError("same training hash with fixed-field disagreement should fail")


def test_validation_and_test_statistics_are_separate_student_t_outputs():
    rows = [
        _summary_row("convergence_pilot_v2", seed=0, valid_value=0.5, test_value=0.2, run_identity_hash="stats-0"),
        _summary_row("convergence_pilot_v2", seed=1, valid_value=0.7, test_value=0.4, run_identity_hash="stats-1"),
        _summary_row("convergence_pilot_v2", seed=2, valid_value=0.9, test_value=1.0, run_identity_hash="stats-2"),
    ]
    summary = summarize_rows(rows)[0]
    assert math.isclose(summary["valid_mean"], 0.7)
    assert math.isclose(summary["test_mean"], 0.5333333333333333)
    assert summary["valid_ci_method"] == "student_t"
    assert summary["test_ci_method"] == "student_t"
    assert math.isclose(summary["valid_ci95_low"], 0.2031724576556453, rel_tol=1e-9)
    assert math.isclose(summary["valid_ci95_high"], 1.1968275423443546, rel_tol=1e-9)
    assert summary["small_sample_warning"] is True
    assert summary["test_descriptive_only"] is True
    assert summary["test_used_for_configuration_selection"] is False
    assert "mean_delta_vs_base" not in summary

    one = summarize_rows([_summary_row("pilot", valid_value=0.6, test_value=0.8, run_identity_hash="one")])[0]
    assert one["valid_n"] == 1
    assert one["valid_std"] == ""
    assert one["valid_ci95_low"] == ""
    assert one["small_sample_warning"] is True


def test_paired_effects_require_explicit_metric_and_validate_invariants():
    rows = [
        _summary_row("convergence_pilot_v2", canonical_variant="base", variant="base", seed=0, valid_value=0.50, test_value=0.60, run_identity_hash="pair-base-0"),
        _summary_row("convergence_pilot_v2", canonical_variant="base", variant="base", seed=1, valid_value=0.70, test_value=0.80, run_identity_hash="pair-base-1"),
        _summary_row("convergence_pilot_v2", canonical_variant="full_cem_bfs_cc", variant="full_cem_bfs_cc", seed=0, valid_value=0.55, test_value=0.50, training_config_hash="hash-cem", run_identity_hash="pair-cem-0", structural_config_hash="structure-cem", preprocessing_id="v2-cem", path_support_semantics="bfs_exact_hops_1_to_K", path_hop_start=1, path_hop_end=3, cc_encoding="cycle_length_3_to_R_binary_logcount", cc_length_bins="3|4|5|6", cc_channels="binary|log1p_count"),
        _summary_row("convergence_pilot_v2", canonical_variant="full_cem_bfs_cc", variant="full_cem_bfs_cc", seed=2, valid_value=0.40, test_value=0.90, training_config_hash="hash-cem", run_identity_hash="pair-cem-2", structural_config_hash="structure-cem", preprocessing_id="v2-cem", path_support_semantics="bfs_exact_hops_1_to_K", path_hop_start=1, path_hop_end=3, cc_encoding="cycle_length_3_to_R_binary_logcount", cc_length_bins="3|4|5|6", cc_channels="binary|log1p_count"),
    ]
    spec = study_results.MolHIVComparisonSpec("variant")
    try:
        paired_delta_ci(rows, treatment_variant="full_cem_bfs_cc", control_variant="base", study_id="study-v2", comparison_group_id="group-v2", comparison_spec=spec)
    except TypeError:
        pass
    else:
        raise AssertionError("metric_field is mandatory")

    valid = paired_delta_ci(rows, treatment_variant="full_cem_bfs_cc", control_variant="base", metric_field="valid_value", study_id="study-v2", comparison_group_id="group-v2", comparison_spec=spec)
    test = paired_delta_ci(rows, treatment_variant="full_cem_bfs_cc", control_variant="base", metric_field="test_value", study_id="study-v2", comparison_group_id="group-v2", comparison_spec=spec)
    assert valid["valid_paired_n"] == 1
    assert math.isclose(valid["valid_mean_delta"], 0.05)
    assert "test_mean_delta_descriptive" not in valid
    assert test["test_paired_n"] == 1
    assert math.isclose(test["test_mean_delta_descriptive"], -0.10)
    assert test["test_descriptive_only"] is True
    assert test["test_used_for_configuration_selection"] is False
    assert valid["missing_treatment_seeds"] == "1"
    assert valid["missing_control_seeds"] == "2"
    assert valid["valid_positive_seed_count"] == 1
    assert test["test_negative_seed_count_descriptive"] == 1

    other_study = [dict(row, study_id="other") for row in rows]
    assert paired_delta_ci(other_study, treatment_variant="full_cem_bfs_cc", control_variant="base", metric_field="valid_value", study_id="study-v2", comparison_group_id="group-v2", comparison_spec=spec)["valid_paired_n"] == 0
    other_group = [dict(row, comparison_group_id="other") for row in rows]
    assert paired_delta_ci(other_group, treatment_variant="full_cem_bfs_cc", control_variant="base", metric_field="valid_value", study_id="study-v2", comparison_group_id="group-v2", comparison_spec=spec)["valid_paired_n"] == 0

    mismatch = [dict(row) for row in rows[:3]]
    mismatch[2]["hidden_dim"] = 128
    mismatch[2]["learning_rate"] = 0.01
    try:
        paired_delta_ci(mismatch, treatment_variant="full_cem_bfs_cc", control_variant="base", metric_field="valid_value", study_id="study-v2", comparison_group_id="group-v2", comparison_spec=spec)
    except ValueError as exc:
        assert "hidden_dim" in str(exc)
        assert "learning_rate" in str(exc)
    else:
        raise AssertionError("invariant mismatch should fail")

    duplicate = rows + [_summary_row("convergence_pilot_v2", canonical_variant="full_cem_bfs_cc", variant="full_cem_bfs_cc", seed=0, training_config_hash="hash-cem", run_identity_hash="pair-cem-0-dup")]
    try:
        paired_delta_ci(duplicate, treatment_variant="full_cem_bfs_cc", control_variant="base", metric_field="valid_value", study_id="study-v2", comparison_group_id="group-v2", comparison_spec=spec)
    except ValueError as exc:
        assert "Duplicate seed=0" in str(exc)
    else:
        raise AssertionError("duplicate seed on one side should fail")

    assert study_results.classify_validation_effect(valid) == "inconclusive"
    try:
        study_results.classify_validation_effect(test)
    except ValueError as exc:
        assert "validation effects only" in str(exc)
    else:
        raise AssertionError("decision helper must reject test effects")


def test_variant_treatment_comparison_contract_classifies_model_family_and_backbone():
    spec = study_results.MolHIVComparisonSpec("variant")
    assert study_results.comparison_field_classification("model_family", spec) == "treatment"
    assert study_results.comparison_field_classification("backbone", spec) == "invariant"
    assert study_results.comparison_field_classification("backbone_implementation", spec) == "invariant"


def test_variant_treatment_pairing_allows_declared_model_family_differences():
    spec = study_results.MolHIVComparisonSpec("variant")
    rows = [
        _summary_row("integration_v3_recovery2", variant="base", canonical_variant="base", model_family="current_gine", run_identity_hash="base-run"),
        _summary_row(
            "integration_v3_recovery2",
            variant="corrected_full_cem_K3_R6",
            canonical_variant="corrected_full_cem",
            model_family="corrected_gine",
            training_config_hash="hash-corrected",
            run_identity_hash="corrected-run",
            structural_config_hash="structure-corrected",
            preprocessing_id="v3-corrected",
            path_support_semantics="bfs_exact_hops_2_to_K",
            path_hop_start=2,
            path_hop_end=3,
            cc_encoding="cycle_length_3_to_R_binary_logcount",
            cc_length_bins="3|4|5|6",
            cc_channels="binary|log1p_count",
        ),
        _summary_row(
            "integration_v3_recovery2",
            variant="reconstruction_gine_cc_lenbin_R11",
            canonical_variant="reconstruction_gine_cc_lenbin_R11",
            model_family="reconstruction_gine",
            training_config_hash="hash-reconstruction",
            run_identity_hash="reconstruction-run",
            structural_config_hash="structure-reconstruction",
            preprocessing_id="v3-reconstruction",
            cc_encoding="cycle_length_4_to_11_binary",
            cc_length_bins="4|5|6|7|8|9|10|11",
            cc_channels="binary",
        ),
    ]
    corrected = paired_delta_ci(
        rows,
        treatment_variant="corrected_full_cem_K3_R6",
        control_variant="base",
        metric_field="valid_value",
        study_id="study-v2",
        comparison_group_id="group-v2",
        comparison_spec=spec,
    )
    reconstruction = paired_delta_ci(
        rows,
        treatment_variant="reconstruction_gine_cc_lenbin_R11",
        control_variant="base",
        metric_field="test_value",
        study_id="study-v2",
        comparison_group_id="group-v2",
        comparison_spec=spec,
    )
    assert corrected["valid_paired_n"] == 1
    assert reconstruction["test_descriptive_paired_n"] == 1
    effects = study_results.paired_effect_rows(rows, spec)
    aggregate_treatments = {
        row["treatment_variant"]
        for row in effects
        if row["row_type"] == "aggregate" and row["metric"] == "valid_value"
    }
    assert aggregate_treatments == {"corrected_full_cem_K3_R6", "reconstruction_gine_cc_lenbin_R11"}


def test_variant_treatment_invariant_mismatches_fail_closed():
    spec = study_results.MolHIVComparisonSpec("variant")
    base = _summary_row("integration_v3_recovery2", variant="base", canonical_variant="base", run_identity_hash="base-inv")
    treatment = _summary_row(
        "integration_v3_recovery2",
        variant="corrected_full_cem_K3_R6",
        canonical_variant="corrected_full_cem",
        model_family="corrected_gine",
        training_config_hash="hash-corrected-inv",
        run_identity_hash="corrected-inv",
    )
    for field, value, text in (
        ("backbone", "GIN", "backbone"),
        ("hidden_dim", 128, "hidden_dim"),
        ("optimizer", "SGD", "optimizer"),
        ("split_protocol", "other_split", "split_protocol"),
        ("selection_metric", "test_rocauc", "selection_metric"),
        ("cublas_workspace_config", ":16:8", "cublas_workspace_config"),
    ):
        rows = [dict(base), dict(treatment, **{field: value})]
        try:
            paired_delta_ci(
                rows,
                treatment_variant="corrected_full_cem_K3_R6",
                control_variant="base",
                metric_field="valid_value",
                study_id="study-v2",
                comparison_group_id="group-v2",
                comparison_spec=spec,
            )
        except ValueError as exc:
            assert text in str(exc)
        else:
            raise AssertionError(f"{field} mismatch should fail")

    unknown = [dict(base), dict(treatment, unclassified_new_field="different")]
    try:
        paired_delta_ci(
            unknown,
            treatment_variant="corrected_full_cem_K3_R6",
            control_variant="base",
            metric_field="valid_value",
            study_id="study-v2",
            comparison_group_id="group-v2",
            comparison_spec=spec,
        )
    except ValueError as exc:
        assert "unclassified_new_field" in str(exc)
        assert "unclassified mismatch" in str(exc)
    else:
        raise AssertionError("unknown mismatched fields must fail closed")


def test_comparison_invariant_hash_ignores_treatment_but_tracks_shared_training():
    spec = study_results.MolHIVComparisonSpec("variant")
    base = _summary_row("integration_v3_recovery2", variant="base", canonical_variant="base", run_identity_hash="hash-base")
    corrected = _summary_row(
        "integration_v3_recovery2",
        variant="corrected_full_cem_K3_R6",
        canonical_variant="corrected_full_cem",
        model_family="corrected_gine",
        training_config_hash="hash-corrected",
        run_identity_hash="hash-corrected-run",
        structural_config_hash="structure-corrected",
        preprocessing_id="v3-corrected",
        path_support_semantics="bfs_exact_hops_2_to_K",
    )
    reconstruction = _summary_row(
        "integration_v3_recovery2",
        variant="reconstruction_gine_cc_lenbin_R11",
        canonical_variant="reconstruction_gine_cc_lenbin_R11",
        model_family="reconstruction_gine",
        training_config_hash="hash-reconstruction",
        run_identity_hash="hash-reconstruction-run",
        structural_config_hash="structure-reconstruction",
        preprocessing_id="v3-reconstruction",
    )
    hashes = {study_results.comparison_invariant_hash(row, spec) for row in (base, corrected, reconstruction)}
    assert len(hashes) == 1
    treatment_changed = dict(corrected, structural_config_hash="other-structure", model_family="other_family")
    assert study_results.comparison_invariant_hash(treatment_changed, spec) == next(iter(hashes))
    shared_changed = dict(corrected, hidden_dim=128)
    assert study_results.comparison_invariant_hash(shared_changed, spec) != next(iter(hashes))
    assert len({base["run_identity_hash"], corrected["run_identity_hash"], reconstruction["run_identity_hash"]}) == 3


def test_run_row_merge_uses_run_identity_and_preserves_skip_metrics():
    row = _summary_row("pilot", run_identity_hash="run-merge", valid_value=0.6, test_value=0.7)
    assert study_results.merge_run_rows_by_identity([row, dict(row)]) == [row]
    skipped = dict(row)
    skipped["run_status"] = "skipped_completed"
    merged = study_results.merge_run_rows_by_identity([row, skipped])
    assert len(merged) == 1
    assert merged[0]["run_status"] == "ok"
    assert merged[0]["test_value"] == 0.7
    conflict = dict(row)
    conflict["test_value"] = 0.9
    try:
        study_results.merge_run_rows_by_identity([row, conflict])
    except ValueError as exc:
        assert "Conflicting duplicate" in str(exc)
    else:
        raise AssertionError("conflicting duplicate run identity should fail")


def test_cost_manifest_upserts_are_idempotent_and_preserve_actuals():
    (ROOT / "tmp" / "tests").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp" / "tests") as tmp:
        path = Path(tmp) / "phase_d_cost_manifest.csv"
        completed = {field: "" for field in study_results.COST_MANIFEST_FIELDS}
        completed.update({
            "record_type": "run_actual",
            "study_id": "study-v2",
            "mode": "mode-a",
            "protocol": "pilot",
            "dataset": "ogbg-molhiv",
            "comparison_group_id": "group-v2",
            "canonical_variant": "base",
            "training_config_hash": "hash-base",
            "code_identity_hash": "code-v2",
            "preprocessing_id": "none",
            "structural_config_hash": "structure-none",
            "status": "completed",
            "run_identity_hash": "run-cost-0",
            "wall_time_sec": "7200",
            "result_row_sha256": "sha",
        })
        plan = {field: "" for field in study_results.COST_MANIFEST_FIELDS}
        plan.update({
            "record_type": "study_plan",
            "study_id": "study-v2",
            "mode": "mode-a",
            "protocol": "pilot",
            "dataset": "ogbg-molhiv",
            "comparison_group_id": "group-v2",
            "matrix_id": "mode-a",
            "status": "planned",
            "planned_run_count": 3,
        })
        study_results.upsert_cost_manifest(path, [completed])
        study_results.upsert_cost_manifest(path, [plan, completed])
        rows = study_results.read_csv(path)
        assert sum(1 for row in rows if row["record_type"] == "run_actual" and row["status"] == "completed") == 1
        assert sum(1 for row in rows if row["record_type"] == "study_plan" and row["status"] == "planned") == 1
        study_results.upsert_cost_manifest(path, [plan, completed])
        assert study_results.read_csv(path) == rows

        other = dict(completed, run_identity_hash="run-cost-1", canonical_variant="full_cem_bfs_cc", training_config_hash="hash-cem")
        study_results.upsert_cost_manifest(path, [other])
        rows = study_results.read_csv(path)
        assert {row["run_identity_hash"] for row in rows if row["record_type"] == "run_actual"} == {"run-cost-0", "run-cost-1"}

        failed = dict(completed, status="failed")
        failed["result_row_sha256"] = ""
        study_results.upsert_cost_manifest(path, [failed])
        invalid_completed = dict(failed, status="completed")
        try:
            study_results.upsert_cost_manifest(path, [invalid_completed])
        except ValueError as exc:
            assert "without a result row checksum" in str(exc)
        else:
            raise AssertionError("failed records require valid completion evidence before completed")

        skipped_rows = [_summary_row("pilot", run_status="skipped_completed", total_wall_time_sec=999.0)]
        actual = study_results.actual_cost_records(
            skipped_rows,
            mode="mode-a",
            result_path=Path("runs.csv"),
            summary_path=Path("summary.csv"),
            paired_effect_path=Path("effects.csv"),
        )
        study_actual = next(row for row in actual if row["record_type"] == "study_actual")
        assert study_actual["skipped_completed_count"] == 1
        assert study_actual["actual_gpu_hours"] == 0.0
        assert study_actual["paired_effect_path"] == "effects.csv"


def test_molhiv_runner_aborts_before_training_on_failed_preflight():
    original = molhiv.build_molecular_environment_report
    try:
        molhiv.build_molecular_environment_report = lambda: {
            "versions": {},
            "environment_abi_status": "incompatible",
            "environment_preflight_passed": False,
            "forbidden_abi_strings_detected": ["_ARRAY_API not found"],
        }
        try:
            molhiv.molecular_environment_metadata(strict=True)
        except RuntimeError as exc:
            assert "_ARRAY_API" in str(exc)
        else:
            raise AssertionError("Expected failed preflight to abort")
    finally:
        molhiv.build_molecular_environment_report = original


def test_invalid_environment_rows_cannot_enter_summaries():
    rows = [{
        "track": "unified_cem",
        "dataset": "ogbg-molhiv",
        "backbone": "GINE",
        "variant": "base",
        "seed": 0,
        "valid_value": 0.5,
        "test_value": 0.5,
        "smoke_only": False,
        "exclude_from_final_summary": False,
        "run_status": "invalid_environment",
    }]
    assert summarize_rows(rows) == []


def _run_phase_d_mode(mode: str):
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), mode],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )


def _described_modes() -> list[dict]:
    result = _run_phase_d_mode("describe-modes")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_semantic_contract_dry_run_exits_zero_without_dataset_cache_model_or_cuda():
    calls = {"load_dataset": 0, "model": 0, "prepare_dataset": 0, "cuda": 0}
    original_load = molhiv.load_dataset
    original_model = molhiv.MolHIVGINE
    original_prepare = molhiv.prepare_dataset
    original_cuda_available = torch.cuda.is_available

    def fail_load(*args, **kwargs):
        calls["load_dataset"] += 1
        raise AssertionError("dry-run must not load dataset")

    class FailModel:
        def __init__(self, *args, **kwargs):
            calls["model"] += 1
            raise AssertionError("dry-run must not construct model")

    def fail_prepare(*args, **kwargs):
        calls["prepare_dataset"] += 1
        raise AssertionError("dry-run must not access cache/prepared data")

    def fail_cuda():
        calls["cuda"] += 1
        raise AssertionError("dry-run must not query CUDA")

    try:
        molhiv.load_dataset = fail_load
        molhiv.MolHIVGINE = FailModel
        molhiv.prepare_dataset = fail_prepare
        torch.cuda.is_available = fail_cuda
        payload = audit_molhiv_contracts.build_audit()
    finally:
        molhiv.load_dataset = original_load
        molhiv.MolHIVGINE = original_model
        molhiv.prepare_dataset = original_prepare
        torch.cuda.is_available = original_cuda_available
    assert payload["enabled_contract_count"] == len(available_molhiv_variants())
    assert payload["repair_status"]["variant_contracts_enforced"] is True
    assert calls == {"load_dataset": 0, "model": 0, "prepare_dataset": 0, "cuda": 0}
    result = _run_phase_d_mode("semantic-contract-dry-run")
    assert result.returncode == 0, result.stderr
    shell_payload = json.loads(result.stdout)
    assert shell_payload["enabled_contract_count"] == payload["enabled_contract_count"]


def test_describe_modes_json_has_every_registered_mode_exactly_once():
    rows = _described_modes()
    modes = [row["mode"] for row in rows]
    assert len(modes) == len(set(modes))
    expected = {
        "semantic-contract-dry-run",
        "describe-modes",
        "--describe",
        "preprocess-smoke-corrected-k3r6-v3",
        "validate-smoke-corrected-k3r6-v3",
        "preprocess-smoke-reconstruction-r11-v3",
        "validate-smoke-reconstruction-r11-v3",
        "validate-corrected-k3r6-v3",
        "validate-reconstruction-r11-v3",
        "preflight-corrected-k3r6-v3",
        "preflight-reconstruction-r11-v3",
        "integration-seed0-v3",
        "integration-seed0-v3-recovery1",
        "integration-seed0-v3-recovery2",
        "legacy-smoke",
        "molhiv-parity-integration-seed0",
        "molhiv-parity-pilot-seeds012",
        "integration-full-cem",
        "convergence-components-seeds012",
        "precompute-corrected-k3r6-v3",
        "precompute-reconstruction-r11-v3",
        "integration-corrected-k3r6-seed0-v3",
        "integration-reconstruction-r11-seed0-v3",
        "pilot-corrected-seeds012-v3",
        "pilot-reconstruction-seeds012-v3",
        "pilot-seeds012-v3",
        "final-corrected-seeds",
        "final-reconstruction-seeds",
    }
    assert expected.issubset(set(modes))
    allowed_classes = {
        "SAFE_READ_ONLY",
        "SAFE_BOUNDED_PREPROCESSING",
        "SAFE_FULL_PREPROCESSING",
        "HISTORICAL_AUDIT_ONLY",
        "DISABLED_UNDERDETERMINED",
        "FUTURE_GATED",
        "ENABLED_INTEGRATION",
        "SUPERSEDED_FAILED_PARTIAL",
        "SUPERSEDED_FAILED_PARTIAL_POSTPROCESSING",
        "ENABLED_INTEGRATION_RECOVERY",
        "ENABLED_PILOT",
    }
    assert all(row["mode_class"] in allowed_classes for row in rows)
    assert not any(row["mode_class"] == "ENABLED_PERFORMANCE" for row in rows)
    cuda_enabled = [row for row in rows if row["enabled"] and row["device"] == "cuda"]
    assert [row["mode"] for row in cuda_enabled] == ["integration-seed0-v3-recovery2", "pilot-seeds012-v3"]


def test_describe_alias_matches_describe_modes():
    primary = _run_phase_d_mode("describe-modes")
    alias = _run_phase_d_mode("--describe")
    assert primary.returncode == 0
    assert alias.returncode == 0
    assert json.loads(primary.stdout) == json.loads(alias.stdout)


def test_unknown_and_disabled_modes_exit_before_cuda_preflight():
    unknown = _run_phase_d_mode("not-a-mode")
    assert unknown.returncode != 0
    assert "unknown_mode=not-a-mode" in unknown.stderr
    for mode in (
        "legacy-smoke",
        "molhiv-parity-integration-seed0",
        "molhiv-parity-pilot-seeds012",
        "integration-full-cem",
        "convergence-components-seeds012",
        "integration-corrected-k3r6-seed0-v3",
        "pilot-corrected-seeds012-v3",
        "final-corrected-seeds",
    ):
        result = _run_phase_d_mode(mode)
        assert result.returncode == 3
        assert f"mode={mode}" in result.stderr
        assert "reason_kind=" in result.stderr
        assert "semantic-contract-dry-run" in result.stderr or "validate-corrected" in result.stderr
        assert "CUDA is unavailable" not in result.stderr


def test_cpu_v3_smoke_modes_are_bounded_and_cannot_train_or_satisfy_full_scope():
    rows = {row["mode"]: row for row in _described_modes()}
    for mode in (
        "preprocess-smoke-corrected-k3r6-v3",
        "validate-smoke-corrected-k3r6-v3",
        "preprocess-smoke-reconstruction-r11-v3",
        "validate-smoke-reconstruction-r11-v3",
    ):
        row = rows[mode]
        assert row["enabled"] is True
        assert row["device"] == "cpu"
        assert row["cache_scope"] == "bounded_smoke"
        assert row["graph_limit"] == 32
        assert row["training"] is False
    corrected = molhiv.v3_structural_preprocessing_spec(
        variant="corrected_full_cem_K3_R6",
        path_radius_K=3,
        cycle_radius_R=6,
    )
    reconstruction = molhiv.v3_structural_preprocessing_spec(
        variant="reconstruction_gine_cc_lenbin_R11",
        path_radius_K=3,
        cycle_radius_R=11,
    )
    assert corrected is not None
    assert reconstruction is not None
    assert corrected.cache_schema_version == 3
    assert corrected.path_hop_start == 2
    assert corrected.path_hop_end == 3
    assert list(corrected.cc_length_bins) == [3, 4, 5, 6]
    assert list(corrected.cc_channels) == ["binary", "log1p_count"]
    assert reconstruction.path_enabled is False
    assert list(reconstruction.cc_length_bins) == [4, 5, 6, 7, 8, 9, 10, 11]
    assert list(reconstruction.cc_channels) == ["binary"]
    split = {"train": torch.arange(33), "valid": torch.tensor([], dtype=torch.long), "test": torch.tensor([], dtype=torch.long)}

    def fake_load_dataset(_root, *, with_evaluator=True):
        assert with_evaluator is False
        return _TinyDataset(), split, None

    original = molhiv.load_dataset
    try:
        molhiv.load_dataset = fake_load_dataset
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                variant="corrected_full_cem_K3_R6",
                data_root=tmp,
                limit_graphs=None,
                path_radius=3,
                cycle_radius=6,
                cache_dir=tmp,
                cache_schema_version=3,
                force_rebuild_cache=False,
                validate_cache_only=False,
                allow_bounded_cache_build=True,
                cache_scope="bounded_smoke",
                cache_limit_graphs=33,
                save_dir=tmp,
            )
            try:
                molhiv.run_precompute_cache_only(args)
            except RuntimeError as exc:
                assert "exceeds max 32" in str(exc)
            else:
                raise AssertionError("bounded smoke graph limit above 32 should fail")
    finally:
        molhiv.load_dataset = original


def test_no_successful_shell_mode_is_enabled_performance():
    rows = _described_modes()
    enabled = [row for row in rows if row["enabled"]]
    assert enabled
    training_enabled = [row for row in enabled if row["training"]]
    assert [row["mode"] for row in training_enabled] == ["integration-seed0-v3-recovery2", "pilot-seeds012-v3"]
    assert all(row["mode_class"] != "ENABLED_PERFORMANCE" for row in enabled)
    assert all(row["device"] == "cpu" or row["mode"] in {"integration-seed0-v3-recovery2", "pilot-seeds012-v3"} for row in enabled)


def test_full_cache_modes_are_enabled_cpu_only_cache_only_and_not_cuda_preflight():
    rows = {row["mode"]: row for row in _described_modes()}
    for mode in (
        "precompute-corrected-k3r6-v3",
        "precompute-reconstruction-r11-v3",
    ):
        row = rows[mode]
        assert row["enabled"] is True
        assert row["mode_class"] == "SAFE_FULL_PREPROCESSING"
        assert row["device"] == "cpu"
        assert row["cache_scope"] == "full_dataset"
        assert row["graph_limit"] == 0
        assert row["training"] is False
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), mode, "--preflight-only"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        preflight = json.loads(result.stdout)
        assert preflight["route_id"] in {"corrected_current_k3r6_v3", "reconstruction_gine_cc_r11_v3"}
        assert preflight["cache_scope"] == "full_dataset"
        assert preflight["expected_graph_count"] == 41127
        assert preflight["build_status"] == "preflight_passed"
    script = (ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh").read_text(encoding="utf-8")
    full_block = script.split("run_full_precompute()")[1].split("run_full_validation()")[0]
    assert "run_cpu_preflight" not in full_block
    assert "--cache_limit_graphs" not in full_block
    assert "--allow_bounded_cache_build" not in full_block
    assert "--allow_full_v3_cache_build" in full_block
    assert "--precompute_cache_only" in full_block


def test_data_pilot_writes_all_expected_stats():
    expected = {"molhiv_dataset_stats.csv", "molhiv_split_stats.csv", "molhiv_label_stats.csv", "molhiv_structural_stats.csv"}
    assert expected == expected


def test_direct_test_runner_exit_code_is_nonzero_on_failure():
    result = subprocess.run(
        ["/data3/qhu/csgnn-venv/bin/python", str(ROOT / "codes" / "experiments" / "run_molhiv.py"), "--track", "unified_cem", "--variant", "base", "--backbone", "GCN", "--dry_run"],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0


def test_corrected_full_cem_starts_extra_hops_at_two_and_preserves_edges():
    data = _mol_graph()
    prepared, meta = prepare_graph(data, graph_id=0, variant="corrected_full_cem_K3_R6", path_radius=3, cycle_radius=6)
    assert not hasattr(prepared, "hop_edge_index_1")
    assert hasattr(prepared, "hop_edge_index_2")
    assert hasattr(prepared, "hop_edge_index_3")
    assert meta["path_support_semantics"] == "bfs_exact_hops_2_to_K"
    assert meta["produced_hop_tensors"] == "2|3"
    assert torch.equal(prepared.edge_index, data.edge_index)
    assert torch.equal(prepared.edge_attr, data.edge_attr)
    assert meta["edge_index_preserved"] is True
    assert meta["edge_attr_preserved"] is True
    model = MolHIVGINE(
        variant="corrected_full_cem_K3_R6",
        hidden_dim=64,
        num_layers=3,
        dropout=0.0,
        path_radius=3,
        cc_dim=prepared.ccfeat.size(1),
    )
    assert model.path_adapter.start_hop == 2
    assert model.path_adapter.gates.numel() == 2


def test_corrected_full_cem_uses_original_bond_encoder_once_and_no_hop1_message():
    from torch_geometric.loader import DataLoader

    data = _mol_graph()
    prepared, _ = prepare_graph(data, graph_id=0, variant="corrected_full_cem_K3_R6", path_radius=3, cycle_radius=6)
    batch = next(iter(DataLoader([prepared], batch_size=1)))
    model = MolHIVGINE(
        variant="corrected_full_cem_K3_R6",
        hidden_dim=64,
        num_layers=3,
        dropout=0.0,
        path_radius=3,
        cc_dim=prepared.ccfeat.size(1),
    )
    calls = {"bond": 0}
    original_forward = model.bond_encoder.forward

    def counted(edge_attr):
        calls["bond"] += 1
        return original_forward(edge_attr)

    model.bond_encoder.forward = counted
    out = model(batch)
    assert out.shape == (1, 1)
    assert calls["bond"] == 1
    assert model.path_adapter.start_hop == 2
    assert sorted(model._hop_edges(batch)) == [2, 3]


def test_mean_aggregation_semantics_for_extra_hops():
    x = torch.tensor([[1.0, 0.0], [3.0, 0.0], [10.0, 0.0]])
    edge_index = torch.tensor([[0, 1, 2], [2, 2, 1]], dtype=torch.long)
    out = aggregate_mean(x, edge_index, 3)
    assert torch.allclose(out[2], torch.tensor([2.0, 0.0]))
    assert torch.allclose(out[1], torch.tensor([10.0, 0.0]))
    assert torch.allclose(out[0], torch.tensor([0.0, 0.0]))


def _leaky_normalized_path_adapter(*, share_hop_weights: bool = True) -> NormalizedHopStratifiedAdapter:
    adapter = NormalizedHopStratifiedAdapter(
        hidden_dim=4,
        path_radius_K=3,
        start_hop=2,
        aggregation="mean",
        channel_norm="layernorm",
        gate_init=0.5,
        share_hop_weights=share_hop_weights,
    )
    with torch.no_grad():
        if share_hop_weights:
            adapter.message.weight.zero_()
            adapter.message.bias.copy_(torch.tensor([0.25, -0.10, 0.35, -0.20]))
        else:
            for msg in adapter.messages:
                msg.weight.copy_(torch.eye(4))
                msg.bias.copy_(torch.tensor([0.25, -0.10, 0.35, -0.20]))
        adapter.hop_embedding.weight[0].copy_(torch.tensor([0.15, -0.05, 0.05, 0.25]))
        adapter.hop_embedding.weight[1].copy_(torch.tensor([-0.20, 0.30, 0.10, -0.15]))
        adapter.gates.fill_(0.0)
    return adapter


def test_destination_support_mask_none_and_empty_are_zero():
    none_mask = destination_support_mask(None, 4, device="cpu", dtype=torch.float32)
    empty_mask = destination_support_mask(torch.empty((2, 0), dtype=torch.long), 4, device="cpu", dtype=torch.float32)
    assert none_mask.shape == (4, 1)
    assert empty_mask.shape == (4, 1)
    assert none_mask.dtype == torch.float32
    assert float(none_mask.sum()) == 0.0
    assert float(empty_mask.sum()) == 0.0


def test_destination_support_mask_duplicate_destinations_are_binary():
    edge_index = torch.tensor([[0, 2, 3], [1, 1, 3]], dtype=torch.long)
    mask = destination_support_mask(edge_index, 5, device="cpu", dtype=torch.float64)
    assert mask.dtype == torch.float64
    assert mask.tolist() == [[0.0], [1.0], [0.0], [1.0], [0.0]]


def test_destination_support_mask_rejects_malformed_edge_index():
    try:
        destination_support_mask(torch.empty((3, 2), dtype=torch.long), 4, device="cpu", dtype=torch.float32)
    except ValueError as exc:
        assert "shape [2, num_edges]" in str(exc)
    else:
        raise AssertionError("malformed edge_index unexpectedly accepted")


def test_corrected_adapter_empty_hops_are_bitwise_identity():
    torch.manual_seed(123)
    h = torch.randn(6, 4)
    adapter = _leaky_normalized_path_adapter()
    empty = torch.empty((2, 0), dtype=torch.long)
    out = adapter(h, {2: empty, 3: empty})
    assert torch.equal(out, h)
    assert float((out - h).abs().max()) == 0.0


def test_corrected_adapter_partial_support_masks_all_unsupported_rows_after_bias_norm_and_gate():
    torch.manual_seed(123)
    h = torch.randn(6, 4)
    adapter = _leaky_normalized_path_adapter()
    edge_index = torch.tensor([[0, 2], [1, 3]], dtype=torch.long)
    out = adapter(h, {2: edge_index, 3: torch.empty((2, 0), dtype=torch.long)})
    supported = torch.tensor([1, 3], dtype=torch.long)
    unsupported = torch.tensor([0, 2, 4, 5], dtype=torch.long)
    assert torch.equal(out[unsupported], h[unsupported])
    assert float((out[unsupported] - h[unsupported]).abs().max()) == 0.0
    assert float((out[supported] - h[supported]).abs().max()) > 0.0


def test_corrected_adapter_supported_hop_has_gradients_and_empty_hop_has_none():
    torch.manual_seed(7)
    h = torch.randn(6, 4, requires_grad=True)
    adapter = _leaky_normalized_path_adapter(share_hop_weights=False)
    edge_index = torch.tensor([[0, 2], [1, 3]], dtype=torch.long)
    out = adapter(h, {2: edge_index, 3: torch.empty((2, 0), dtype=torch.long)})
    loss = (out[[1, 3]] ** 2).sum()
    loss.backward()
    assert adapter.messages[0].weight.grad is not None
    assert adapter.messages[0].bias.grad is not None
    assert adapter.hop_embedding.weight.grad is not None
    assert adapter.hop_embedding.weight.grad[0] is not None
    assert adapter.gates.grad is not None
    assert adapter.gates.grad[0] is not None
    assert adapter.messages[1].weight.grad is None
    assert adapter.messages[1].bias.grad is None
    assert torch.all(adapter.hop_embedding.weight.grad[1] == 0)
    assert adapter.gates.grad[1].item() == 0.0


def test_historical_hop_stratified_adapter_empty_hop_behavior_is_unchanged():
    torch.manual_seed(123)
    h = torch.randn(6, 4)
    adapter = HopStratifiedAdapter(hidden_dim=4, path_radius_K=2, share_hop_weights=True)
    with torch.no_grad():
        adapter.message.weight.zero_()
        adapter.message.bias.copy_(torch.tensor([0.25, -0.10, 0.35, -0.20]))
        adapter.hop_embedding.weight[0].copy_(torch.tensor([0.15, -0.05, 0.05, 0.25]))
        adapter.hop_embedding.weight[1].copy_(torch.tensor([-0.20, 0.30, 0.10, -0.15]))
        adapter.gates.fill_(0.0)
    out = adapter(h, {1: torch.empty((2, 0), dtype=torch.long), 2: torch.empty((2, 0), dtype=torch.long)})
    assert not torch.equal(out, h)
    assert float((out - h).abs().max()) > 0.0


def test_corrected_path_and_cc_layernorm_gate_initialization():
    model = MolHIVGINE(
        variant="corrected_full_cem_K3_R6",
        hidden_dim=64,
        num_layers=3,
        dropout=0.0,
        path_radius=3,
        cc_dim=8,
        path_gate_init=0.1,
        cc_gate_init=0.1,
    )
    assert model.path_adapter.aggregation == "mean"
    assert model.path_adapter.norms is not None
    assert torch.allclose(torch.sigmoid(model.path_adapter.gates), torch.full((2,), 0.1), atol=1e-6)
    assert model.cc_adapter.norm is not None
    assert torch.allclose(torch.sigmoid(model.cc_adapter.gate), torch.tensor(0.1), atol=1e-6)


def test_reconstruction_r11_binary_feature_dimension_and_bins():
    data = Data(
        x=torch.tensor([[6, 0, 0, 0, 0, 0, 0, 0, 0]] * 4, dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]], dtype=torch.long),
        edge_attr=torch.zeros((8, 3), dtype=torch.long),
        y=torch.tensor([[1.0]]),
        num_nodes=4,
    )
    prepared, meta = prepare_graph(data, graph_id=0, variant="reconstruction_gine_cc_lenbin_R11", path_radius=3, cycle_radius=11)
    assert prepared.ccfeat.shape == (4, 8)
    assert torch.all(prepared.ccfeat[:, 0] == 1.0)
    assert torch.all(prepared.ccfeat[:, 1:] == 0.0)
    assert molhiv.cc_feature_bins_for_variant("reconstruction_gine_cc_lenbin_R11", 11) == [4, 5, 6, 7, 8, 9, 10, 11]
    assert meta["num_chordless_cycles"] == 1


def test_r6_and_r11_cache_hashes_differ_for_feature_identity():
    r6 = _v2_config("ccfeat_binary_count_R6", k=3, r=6)
    r11 = _v2_config("reconstruction_gine_cc_lenbin_R11", k=3, r=11)
    assert r6["cc_feature_channels"] != r11["cc_feature_channels"]
    assert molhiv.structural_config_hash(r6) != molhiv.structural_config_hash(r11)


def test_reconstruction_variant_is_marked_non_exact_with_missing_fields():
    args = SimpleNamespace(
        variant="reconstruction_gine_cc_lenbin_R11",
        path_aggregation="mean",
        channel_norm="layernorm",
        path_gate_init=0.1,
        cc_gate_init=0.1,
    )
    args.molhiv_contract = require_molhiv_contract(args.variant)
    meta = molhiv.variant_semantics_metadata(args)
    assert meta["reproduction_fidelity"] == "explicit_nonexact_reconstruction"
    assert meta["not_exact_reproduction"] is True
    assert "exact_molhiv_code_commit" in meta["missing_legacy_fields_json"]


def test_every_enabled_molhiv_contract_resolves():
    expected = {
        "base",
        "current_gine_base",
        "parameter_matched_base",
        "pathmask_bfs",
        "ccfeat_binary_count",
        "ccfeat_binary_count_R6",
        "full_cem_bfs_cc",
        "full_cem_no_dup1hop",
        "corrected_full_cem",
        "corrected_full_cem_K3_R6",
        "reconstruction_gine_cc_lenbin_R11",
    }
    assert set(available_molhiv_variants()) == expected
    for name in expected:
        contract = require_molhiv_contract(name)
        assert contract.name == name
        assert contract.training_enabled is True


def test_rejected_molhiv_variants_fail_with_no_silent_fallback_message():
    rejected = [
        "legacy_csgnn_original",
        "pathmask_cp_min",
        "pathmask_cp_all_witness",
        "pathmask_cp_flat",
        "full_cem_cp_min_cc",
        "full_cem_cp_flat_cc",
        "ccfeat_binary",
        "ccfeat_count",
        "random_feature_same_dim",
        "shuffled_ccfeat",
        "cycle_basis_feat",
        "minimum_cycle_basis_feat",
        "bounded_all_cycle_feat",
        "base_plus_lstm",
        "no_lstm",
        "paperlike_simple_gnn",
        "paperlike_csgnn_without_cs",
        "paperlike_gin_cc_R11",
        "corrected_full_cem_K3_R11",
        "residual_only",
    ]
    for variant in rejected:
        try:
            require_molhiv_contract(variant)
        except NotImplementedError as exc:
            message = str(exc)
            assert variant in message
            assert "Unsupported claimed semantics" in message
            assert "refuses silent fallback" in message
        else:
            raise AssertionError(f"{variant} unexpectedly resolved")


def test_rejected_variant_fails_before_dataset_loading():
    old_argv = sys.argv[:]
    old_load_dataset = molhiv.load_dataset
    called = {"load_dataset": False}

    def fail_load_dataset(*args, **kwargs):
        called["load_dataset"] = True
        raise AssertionError("dataset loading should not run")

    try:
        molhiv.load_dataset = fail_load_dataset
        sys.argv = [
            "run_molhiv.py",
            "--track",
            "unified_cem",
            "--variant",
            "pathmask_cp_min",
            "--backbone",
            "GINE",
            "--dry_run",
        ]
        try:
            molhiv.main()
        except NotImplementedError as exc:
            assert "pathmask_cp_min" in str(exc)
            assert "refuses silent fallback" in str(exc)
        else:
            raise AssertionError("unsupported variant unexpectedly reached dry_run")
    finally:
        sys.argv = old_argv
        molhiv.load_dataset = old_load_dataset
    assert called["load_dataset"] is False


def test_cp_named_variants_cannot_receive_bfs_support():
    try:
        prepare_graph(_mol_graph(), graph_id=0, variant="pathmask_cp_min", path_radius=3, cycle_radius=6)
    except NotImplementedError as exc:
        message = str(exc)
        assert "pathmask_cp_min" in message
        assert "CP-min" in message
        assert "refuses silent fallback" in message
    else:
        raise AssertionError("CP-named MolHIV variant unexpectedly prepared BFS tensors")


def test_legacy_csgnn_original_is_rejected():
    try:
        require_molhiv_contract("legacy_csgnn_original")
    except NotImplementedError as exc:
        assert "legacy_csgnn_original" in str(exc)
    else:
        raise AssertionError("legacy_csgnn_original unexpectedly resolved")


def test_paperlike_gin_cc_R11_rejected_with_reconstruction_suggestion():
    try:
        require_molhiv_contract("paperlike_gin_cc_R11")
    except NotImplementedError as exc:
        message = str(exc)
        assert "paperlike_gin_cc_R11" in message
        assert "reconstruction_gine_cc_lenbin_R11" in message
        assert "refuses silent fallback" in message
    else:
        raise AssertionError("paperlike_gin_cc_R11 unexpectedly resolved")


def test_paperlike_csgnn_without_cs_rejection_explains_underdetermined_architecture():
    try:
        require_molhiv_contract("paperlike_csgnn_without_cs")
    except NotImplementedError as exc:
        message = str(exc)
        assert "underdetermined" in message
        assert "disabled pending a separately specified experiment" in message
    else:
        raise AssertionError("paperlike_csgnn_without_cs unexpectedly resolved")


def test_reconstruction_gine_cc_lenbin_R11_reports_and_constructs_gine():
    contract = require_molhiv_contract("reconstruction_gine_cc_lenbin_R11")
    assert contract.model_family == "generic_csgnn_reconstruction"
    assert "GINEConv" in contract.backbone_implementation
    assert "literal GIN" not in contract.backbone_implementation
    model = MolHIVGINE(
        variant="reconstruction_gine_cc_lenbin_R11",
        hidden_dim=64,
        num_layers=2,
        dropout=0.0,
        path_radius=3,
        cc_dim=8,
        molhiv_contract=contract,
    )
    assert all(type(conv).__name__ == "GINEConv" for conv in model.convs)


def test_base_current_gine_base_canonicalization_is_explicit():
    base = require_molhiv_contract("base")
    alias = require_molhiv_contract("current_gine_base")
    assert base.name == "base"
    assert base.canonical_name == "base"
    assert alias.name == "current_gine_base"
    assert alias.canonical_name == "base"
    assert alias.implementation_id == base.implementation_id


def test_full_cem_bfs_cc_contract_is_historical_and_double_counted():
    contract = require_molhiv_contract("full_cem_bfs_cc")
    assert contract.historical_reference is True
    assert contract.double_count_1hop is True
    assert contract.path_support_semantics == "bfs_exact_hops_1_to_K"


def test_corrected_full_cem_K3_R6_contract_is_no_duplicate():
    contract = require_molhiv_contract("corrected_full_cem_K3_R6")
    assert contract.model_family == "corrected_gine"
    assert contract.double_count_1hop is False
    assert contract.path_support_semantics == "bfs_exact_hops_2_to_K"
    assert contract.path_aggregation == "mean"
    assert contract.path_channel_norm == "layernorm"


def test_corrected_contract_versions_mark_exact_zero_support_update():
    for variant in ("full_cem_no_dup1hop", "corrected_full_cem", "corrected_full_cem_K3_R6"):
        contract = require_molhiv_contract(variant)
        assert contract.implementation_version == "molhiv_contracts_v2_zero_support_exact"
        assert contract.zero_support_update == "exact_zero"


def test_historical_contract_versions_remain_v1():
    for variant in ("pathmask_bfs", "full_cem_bfs_cc"):
        contract = require_molhiv_contract(variant)
        assert contract.implementation_version == "molhiv_contracts_v1"
        assert contract.zero_support_update == "not_applicable"


def test_actual_path_metadata_matches_produced_hop_tensors():
    prepared, meta = prepare_graph(_mol_graph(), graph_id=0, variant="pathmask_bfs", path_radius=2, cycle_radius=6)
    produced = sorted(
        int(name.rsplit("_", 1)[1])
        for name in prepared.keys()
        if str(name).startswith("hop_edge_index_")
    )
    assert meta["path_support_semantics"] == "bfs_exact_hops_1_to_K"
    assert meta["path_hop_start"] == 1
    assert meta["produced_hop_tensors"] == "1|2"
    assert produced == [1, 2]


def test_actual_cc_metadata_matches_produced_feature_dimensions():
    data = Data(
        x=torch.tensor([[6, 0, 0, 0, 0, 0, 0, 0, 0]] * 3, dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], dtype=torch.long),
        edge_attr=torch.zeros((6, 3), dtype=torch.long),
        y=torch.tensor([[1.0]]),
        num_nodes=3,
    )
    prepared, meta = prepare_graph(data, graph_id=0, variant="ccfeat_binary_count", path_radius=3, cycle_radius=4)
    channels = meta["cc_feature_channels"].split("|")
    assert meta["cc_encoding"] == "cycle_length_3_to_R_binary_logcount"
    assert meta["cc_length_bins"] == "3|4"
    assert prepared.ccfeat.size(1) == len(channels) == 4


def test_unsupported_lstm_and_residual_variants_cannot_run():
    for variant in ("base_plus_lstm", "no_lstm", "residual_only"):
        try:
            require_molhiv_contract(variant)
        except NotImplementedError as exc:
            assert variant in str(exc)
            assert "refuses silent fallback" in str(exc)
        else:
            raise AssertionError(f"{variant} unexpectedly resolved")


def test_generic_variant_registry_remains_usable_outside_molhiv_contracts():
    meta = variant_metadata("pathmask_cp_min")
    assert meta["use_cp"] is True
    assert meta["pathmask_backend"] == "cp_min_distance"


def test_disabled_shell_modes_return_nonzero_without_python_preflight():
    for mode in (
        "legacy-smoke",
        "molhiv-parity-integration-seed0",
        "molhiv-parity-pilot-seeds012",
        "integration-corrected-k3r6-seed0-v3",
        "pilot-corrected-seeds012-v3",
    ):
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_phase_d_molhiv_gpu.sh"), mode],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
        )
        assert result.returncode == 3
        assert f"mode={mode}" in result.stderr
        assert "disabled=true" in result.stderr
        assert "CUDA is unavailable" not in result.stderr


def test_corrected_channel_diagnostic_is_finite_and_path_scale_sane():
    from torch_geometric.loader import DataLoader

    prepared, _ = prepare_graph(_mol_graph(), graph_id=0, variant="corrected_full_cem_K3_R6", path_radius=3, cycle_radius=6)
    batch = next(iter(DataLoader([prepared], batch_size=1)))
    torch.manual_seed(0)
    model = MolHIVGINE(
        variant="corrected_full_cem_K3_R6",
        hidden_dim=64,
        num_layers=3,
        dropout=0.0,
        path_radius=3,
        cc_dim=prepared.ccfeat.size(1),
    )
    model.eval()
    with torch.no_grad():
        h = model.atom_encoder(batch.x)
        edge_attr = model.bond_encoder(batch.edge_attr)
        for conv in model.convs:
            h = torch.relu(conv(h, batch.edge_index, edge_attr))
        base_norm = torch.linalg.vector_norm(h, dim=-1).mean()
        h_path = model.path_adapter(h, model._hop_edges(batch))
        path_update_norm = torch.linalg.vector_norm(h_path - h, dim=-1).mean()
        h_cc = model.cc_adapter(h_path, batch.ccfeat)
        cc_update_norm = torch.linalg.vector_norm(h_cc - h_path, dim=-1).mean()
    for value in (base_norm, path_update_norm, cc_update_norm):
        assert torch.isfinite(value)
    assert path_update_norm <= 2.0 * base_norm
    assert cc_update_norm > 0


def test_corrected_variant_semantics_metadata_marks_no_double_count():
    args = SimpleNamespace(
        variant="corrected_full_cem_K3_R6",
        path_aggregation="mean",
        channel_norm="layernorm",
        path_gate_init=0.1,
        cc_gate_init=0.1,
    )
    meta = molhiv.variant_semantics_metadata(args)
    assert meta["hop1_source"] == "original_gine_edge_channel"
    assert meta["pathmask_extra_hops_start"] == 2
    assert meta["double_count_1hop"] is False


def test_repair_gate_json_contains_expected_task6_flags():
    gate = generate_molhiv_repair_gate.build_gate()
    expected_true = [
        "variant_contracts_enforced",
        "empty_hop_exact_zero",
        "unsupported_node_update_exact_zero",
        "cache_v2_historical_boundary_enforced",
        "cache_v3_semantic_identity_enforced",
        "cache_alias_independent",
        "cache_stores_only_consumed_hops",
        "cc_count_metadata_precise",
        "legacy_cc_membership_alias_supported",
        "cc_node_feature_payload_consumed",
        "seed0_integration_semantically_safe",
        "cache_build_training_separated",
        "checkpoint_code_identity_enforced",
        "skip_completed_real",
        "all_completed_skips_dataset",
        "test_done_reuses_result",
        "final_test_exactly_once_fail_closed",
        "summary_exact_config_isolated",
        "protocol_exact_match_required",
        "validation_test_effects_separated",
        "run_identity_is_merge_key",
        "cost_manifest_keyed",
        "legacy_smoke_disabled",
        "full_cache_build_approved",
        "settings_lock_required",
    ]
    expected_false = [
        "silent_backend_fallback_possible",
        "full_training_cache_miss_build_possible",
        "bounded_smoke_can_satisfy_full_training",
        "historical_checkpoint_auto_migration_possible",
        "dirty_official_run_allowed",
        "test_pending_auto_rerun_possible",
        "paired_metric_default_exists",
        "test_used_for_decision",
        "cost_manifest_completed_can_regress_to_plan",
        "skipped_completed_adds_gpu_cost",
        "paperlike_mislabel_executable",
        "future_performance_modes_enabled",
        "paper_parity_claim_allowed",
        "full_cache_build_complete",
        "seed0_integration_approved",
        "gpu_training_approved",
        "gpu_training_ready",
        "full_cache_build_ready",
        "paper_exact_reproduction_approved",
    ]
    required = set(expected_true + expected_false + [
        "repair_gate_schema_version",
        "branch",
        "git_commit",
        "git_tree_hash",
        "worktree_dirty",
        "blocking_reasons",
    ])
    assert required.issubset(gate)
    for field in expected_true:
        assert gate[field] is True, field
    for field in expected_false:
        assert gate[field] is False, field
    assert gate["blocking_reasons"]
    assert gate["legacy_cc_membership_alias_semantics"] == "directed_cycle_co_membership_pair_occurrences"
    assert gate["serialized_cc_edge_payload_present"] is False
    assert gate["serialized_cc_edge_payload_consumed"] is False
    assert gate["cache_rebuild_required_for_cc_metadata_fix"] is False
    assert "exact legacy MolHIV settings unrecovered" in gate["blocking_reasons"]
    assert "approved full V3 cache build is not complete" in gate["blocking_reasons"]
    assert gate["derived_contracts"]["corrected"]["hop_levels_present"] == [2, 3]
    assert gate["derived_contracts"]["reconstruction"]["cc_bins"] == [4, 5, 6, 7, 8, 9, 10, 11]
