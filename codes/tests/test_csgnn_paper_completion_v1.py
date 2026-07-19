from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from csgnn import molpcba_current_v1 as molpcba
from csgnn.structural_compiler_v4 import compile_graph_structure_v4
from csgnn.zinc_training_contracts_v3 import file_sha256_v3
from scripts import export_csgnn_paper_results_v1 as paper_export
from scripts.render_naphthalene_fused_ring_v1 import FIGURE_CAPTION


ROOT = Path(__file__).resolve().parents[2]


def _molecular_fixture(index: int) -> tuple[int, SimpleNamespace]:
    undirected = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
    directed = [(u, v) for u, v in undirected for u, v in ((u, v), (v, u))]
    edge_index = torch.tensor(directed, dtype=torch.long).t().contiguous()
    target = torch.tensor([[float(task % 2) for task in range(molpcba.NUM_TASKS)]], dtype=torch.float32)
    target[0, ::11] = float("nan")
    data = SimpleNamespace(
        x=torch.zeros((6, 9), dtype=torch.long),
        edge_index=edge_index,
        edge_attr=torch.zeros((len(directed), 3), dtype=torch.long),
        y=target,
        num_nodes=6,
    )
    return index, data


def test_molpcba_protocol_is_exact_current_realization() -> None:
    protocol = molpcba.load_protocol()
    assert protocol["protocol_name"] == "csgnn_molpcba_current_v1"
    assert protocol["dataset"]["name"] == "ogbg-molpcba"
    assert protocol["dataset"]["split_counts"] == molpcba.SPLIT_COUNTS
    assert protocol["dataset"]["num_tasks"] == 128
    assert protocol["dataset"]["metric"] == "ap"
    assert protocol["model"]["variants"] == list(molpcba.VARIANTS)
    assert protocol["model"]["K"] == 4
    assert protocol["model"]["R"] == 6
    assert protocol["model"]["runtime_backend"] == "vectorized_cycle_segment_v2"
    assert protocol["training"]["seeds"] == [0, 1, 2]


def test_molpcba_reuses_frozen_zinc_model_and_common_training_fields() -> None:
    protocol = molpcba.load_protocol()
    zinc = __import__("yaml").safe_load((ROOT / "configs/csgnn_zinc_scientific_recovery_v1.yaml").read_text())
    for key in ("hidden_dim", "num_layers", "K", "R", "dropout", "readout"):
        assert protocol["model"][key] == zinc["model_contract"][key]
    pairs = {
        "optimizer": "optimizer", "learning_rate": "learning_rate", "weight_decay": "weight_decay",
        "scheduler": "scheduler", "batch_size": "batch_size", "max_epochs": "max_epochs",
        "patience": "patience", "min_delta": "min_delta", "gradient_clip_norm": "gradient_clip_norm",
        "num_workers": "num_workers", "pin_memory": "pin_memory",
    }
    for current, frozen in pairs.items():
        assert protocol["training"][current] == zinc["training_contract"][frozen]


def test_molpcba_missing_labels_are_masked_for_multitask_bce() -> None:
    logits = torch.zeros((2, 128), requires_grad=True)
    targets = torch.zeros((2, 128))
    targets[0, 0] = float("nan")
    targets[1, 7] = 1.0
    loss, observed = molpcba.masked_bce_loss(logits, targets)
    assert observed == 255
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert logits.grad[0, 0] == 0
    assert torch.isfinite(logits.grad).all()


def test_molpcba_cpu_forward_loss_backward_uses_real_core_for_p_and_full() -> None:
    rows = [_molecular_fixture(0), _molecular_fixture(1)]
    artifacts = [
        compile_graph_structure_v4(
            data.edge_index, num_nodes=data.num_nodes, K=4, R=6, graph_index=index, edge_attr=data.edge_attr
        ).to_dict()
        for index, data in rows
    ]
    batch = molpcba.build_batch(rows, artifacts)
    for variant in molpcba.VARIANTS:
        model = molpcba.MolPCBACSGNNV1(variant)
        output = model(batch)
        loss, observed = molpcba.masked_bce_loss(output.logits, batch.targets)
        loss.backward()
        assert output.logits.shape == (2, 128)
        assert observed > 0
        assert torch.isfinite(output.logits).all()
        assert torch.isfinite(loss)
        assert all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters() if parameter.requires_grad
        )


def test_official_molpcba_cpu_parsing_and_evaluator() -> None:
    report = molpcba.cpu_parsing_check()
    assert report["num_graphs"] == 437929
    assert report["num_tasks"] == 128
    assert report["split_counts"] == {"train": 350343, "valid": 43793, "test": 43793}
    assert report["metric"] == "ap"
    assert report["evaluator_class"] == "Evaluator"
    assert report["missing_label_count"] > 0
    assert report["finite_and_valid"] is True


def test_molpcba_identity_binds_source_protocol_variant_seed_and_cache() -> None:
    protocol = molpcba.load_protocol()
    cache = {
        "cache_identity_sha256": "a" * 64,
        "cache_file_sha256": "b" * 64,
        "structural_semantic_sha256": "c" * 64,
    }
    p = molpcba.run_identity(protocol, cache, "hop_gine_geodesic", 0)
    full = molpcba.run_identity(protocol, cache, "full_csgnn_geodesic_cc", 0)
    assert p["protocol_sha256"] == file_sha256_v3(ROOT / "configs/csgnn_molpcba_current_v1.yaml")
    assert p["source_commit"]
    assert p["source_tree"]
    assert p["cache_identity_sha256"] == "a" * 64
    assert p["seed"] == 0
    assert p["run_identity_sha256"] != full["run_identity_sha256"]


def test_molpcba_runner_is_narrow_fail_closed_and_test_once() -> None:
    source = inspect.getsource(molpcba)
    entry = (ROOT / "codes/experiments/run_ogb_graph.py").read_text(encoding="utf-8")
    launcher = (ROOT / "scripts/run_molpcba_current_v1.sh").read_text(encoding="utf-8")
    assert "ogbg-molpcba" in source
    assert "ogbg-ppa" not in source
    assert "approval" not in source.lower()
    assert "source_guard" not in source.lower()
    assert "execution_seal" not in source.lower()
    assert "not_implemented" not in entry
    assert "test_once_receipt.json" in source
    assert "best_validation_ap" in source
    assert "used_for_checkpoint_selection\": False" in source
    assert "--resume" not in launcher
    assert "nohup" not in launcher
    assert "tmux" not in launcher
    assert "run_one hop_gine_geodesic 0" in launcher
    assert launcher.index("run_one hop_gine_geodesic 0") < launcher.index("run_one full_csgnn_geodesic_cc 0")


def test_frozen_inputs_and_controls_12_of_12_resolve_exactly() -> None:
    inputs = paper_export.load_frozen_inputs()
    rows, resolution = paper_export.zinc_inventory(inputs)
    assert len({row["run_key"] for row in rows}) == 38
    assert resolution["completed"] == resolution["scheduled"] == 12
    assert resolution["unit"] == "individual validation-only runs, not pairs"
    assert resolution["breakdown"] == {
        "base_gine": 2,
        "cc_witness_gine": 2,
        "full_shuffled_incidence": 5,
        "full_all_bounded_cycles": 3,
    }
    control_rows = [row for row in rows if row["comparison"] != "P_vs_Full"]
    assert len(control_rows) == 18
    assert all(row["split"] == "validation" for row in control_rows)
    assert all(row["test_evaluated_once"] is False for row in control_rows)


def test_naphthalene_caption_states_witness_not_bond_pruning() -> None:
    assert "two chordless six-membered rings" in FIGURE_CAPTION
    assert "ten-member perimeter" in FIGURE_CAPTION
    assert "not added as an extra structural token" in FIGURE_CAPTION
    assert "CSGNN prunes auxiliary witnesses, not chemical bonds" in FIGURE_CAPTION


def test_paper_macros_are_numeric_only_by_construction() -> None:
    source = inspect.getsource(paper_export.write_macros)
    assert "isinstance(value, (int, float))" in source
    assert "math.isfinite" in source
    assert "\\\\newcommand" in source
