from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.deterministic_cswl import (  # noqa: E402
    compile_collection,
    graph_from_edges,
    refine_collection,
)
from csgnn.zinc_followup_controls_v1 import (  # noqa: E402
    enumerate_all_bounded_cycles_v1,
)
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    MODEL_PROFILE,
    TRAINING_PROFILE,
    file_sha256_v3,
)
from experiments.run_zinc_all_cycle_extension_v1 import (  # noqa: E402
    ALL_SEEDS,
    EXTENSION_SEEDS,
    PROTOCOL_PATH,
    VARIANT,
    _new_validation_identity,
    load_protocol,
    validation_identity,
)


class TestCSGNNExperimentCompletionV1(unittest.TestCase):
    def test_protocol_parses_and_preserves_science(self) -> None:
        protocol = load_protocol()
        self.assertEqual(protocol["zinc"]["model_contract"], MODEL_PROFILE)
        self.assertEqual(protocol["zinc"]["training_contract"], TRAINING_PROFILE)
        self.assertEqual(protocol["zinc"]["K"], 4)
        self.assertEqual(protocol["zinc"]["R"], 6)
        self.assertEqual(protocol["runtime_backend"], "vectorized_cycle_segment_v2")
        self.assertEqual(tuple(protocol["zinc"]["extension_validation_seeds"]), EXTENSION_SEEDS)
        self.assertEqual(tuple(protocol["zinc"]["five_seed_test_once_seeds"]), ALL_SEEDS)
        self.assertTrue(protocol["zinc"]["all_original_bonds_retained"])
        self.assertFalse(protocol["zinc"]["automatic_retry"])
        self.assertFalse(protocol["zinc"]["automatic_resume"])

    def test_protocol_sha_enters_new_identity(self) -> None:
        identity = _new_validation_identity(3)
        self.assertEqual(identity["protocol_sha256"], file_sha256_v3(PROTOCOL_PATH))
        self.assertEqual(identity["protocol_path"], str(PROTOCOL_PATH.relative_to(REPO_ROOT)))
        self.assertEqual(identity["variant"], VARIANT)
        self.assertEqual(identity["model_variant"], "full_csgnn_geodesic_cc")
        self.assertEqual(identity["all_cycle_collection_identity_sha256"], (
            "772ed731c5c3d45a9522b548f045f490aef13e5c9679634da53fc348b7397390"
        ))

    def test_only_seeds_three_four_get_new_training_identity(self) -> None:
        for seed in EXTENSION_SEEDS:
            self.assertEqual(_new_validation_identity(seed)["seed"], seed)
        for seed in (0, 1, 2, 5, 9):
            with self.assertRaises(ValueError):
                _new_validation_identity(seed)

    def test_existing_three_seed_identities_are_preserved(self) -> None:
        for seed in (0, 1, 2):
            expected = validation_identity(seed)
            manifest = json.loads(
                (
                    REPO_ROOT
                    / f"results/zinc/scientific_followup_v1_k4_r6/{VARIANT}/seed_{seed}/identity_manifest.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(expected, manifest["run_identity"])

    def test_all_cycle_enumerator_retains_graph_and_adds_witnesses_only(self) -> None:
        edge_index = torch.tensor(
            [[0, 1, 2, 0, 2, 3], [1, 2, 0, 2, 3, 0]], dtype=torch.long
        )
        before = edge_index.clone()
        cycles = enumerate_all_bounded_cycles_v1(edge_index, num_nodes=4, R=6)
        self.assertGreaterEqual(len(cycles), 2)
        self.assertTrue(torch.equal(edge_index, before))

    def test_prism_k33_alignment_is_expected(self) -> None:
        prism = graph_from_edges(
            "prism",
            6,
            (
                (0, 1), (1, 2), (2, 0),
                (3, 4), (4, 5), (5, 3),
                (0, 3), (1, 4), (2, 5),
            ),
        )
        k33 = graph_from_edges(
            "k33", 6, ((u, v) for u in range(3) for v in range(3, 6))
        )
        compiled, events = compile_collection((prism, k33), K=4, R=6)
        self.assertFalse(events)
        p = refine_collection(compiled, "shortest_path_khop", K=4, R=6)
        full = refine_collection(compiled, "full_stratified_cp_cc_witness", K=4, R=6)
        self.assertEqual(p.graph_signatures["prism"], p.graph_signatures["k33"])
        self.assertNotEqual(full.graph_signatures["prism"], full.graph_signatures["k33"])

    def test_launcher_is_exact_sequential_tmux_execution(self) -> None:
        launcher = (
            REPO_ROOT / "scripts/run_csgnn_experiment_completion_v1.sh"
        ).read_text(encoding="utf-8")
        tmux = (
            REPO_ROOT / "scripts/run_csgnn_experiment_completion_v1_tmux.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("CUDA_VISIBLE_DEVICES=0", launcher)
        self.assertNotIn("--resume", launcher)
        self.assertNotIn("nohup", launcher)
        self.assertNotIn("automatic retry", launcher.lower())
        self.assertIn("tmux new-session -d", tmux)
        seed3 = launcher.index('"${VARIANT}_seed_${seed}.train_validation"')
        freeze = launcher.index("freeze_five_seed_validation")
        test_once = launcher.index('"${VARIANT}_seed_${seed}.test_once"')
        final = launcher.index("final_experiment_data_aggregation")
        self.assertLess(seed3, freeze)
        self.assertLess(freeze, test_once)
        self.assertLess(test_once, final)

    def test_aggregator_freezes_validation_before_reading_test(self) -> None:
        source = (
            REPO_ROOT / "codes/scripts/aggregate_csgnn_experiment_data_v1.py"
        ).read_text(encoding="utf-8")
        freeze_start = source.index("def freeze_validation")
        next_def = source.index("\ndef _epoch_cost", freeze_start)
        freeze_source = source[freeze_start:next_def]
        self.assertIn("test artifact exists before five-seed validation freeze", freeze_source)
        self.assertIn('"test_files_read": False', freeze_source)
        self.assertIn('"test_metrics_used": False', freeze_source)
        self.assertNotIn('_read_json(run_dir / "test_result.json")', freeze_source)

    def test_new_roots_are_distinct_from_existing_roots(self) -> None:
        zinc = load_protocol()["zinc"]
        self.assertNotEqual(zinc["extension_result_root"], zinc["existing_result_root"])
        self.assertNotEqual(
            zinc["extension_checkpoint_root"], zinc["existing_checkpoint_root"]
        )
        self.assertNotEqual(zinc["extension_log_root"], zinc["existing_log_root"])
        self.assertNotEqual(
            zinc["test_cache_root"], zinc["train_validation_cache_root"]
        )


if __name__ == "__main__":
    unittest.main()
