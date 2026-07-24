from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.structural_compiler_v4 import sha256_payload  # noqa: E402
from csgnn.zinc_mechanism_controls_v1 import (  # noqa: E402
    FULL_VARIANT,
    INITIAL_SEEDS,
    P_VARIANT,
    PROTOCOL_PATH,
    PROTOCOL_RELATIVE_PATH,
    implementation_source_manifest_v1,
    load_mechanism_protocol_v1,
)
from csgnn.zinc_regression_v1 import (  # noqa: E402
    ZINCRegressionBatchV1,
    move_zinc_regression_batch_v1,
)
from csgnn.zinc_training_contracts_v3 import (  # noqa: E402
    RECOVERY_MODE_SCOPE,
    RECOVERY_VARIANTS,
    atomic_csv_write_v3,
    atomic_json_write_v3,
    file_sha256_v3,
    validate_checkpoint_v3,
)
from experiments.run_zinc_pilot_v3 import (  # noqa: E402
    _schema,
    build_paired_models_v3,
    prepare_real_test_only_data_v1,
)


SOURCE_RESULT_ROOT = REPO_ROOT / "results/zinc/scientific_recovery_v1_k4_r6"
SOURCE_CHECKPOINT_ROOT = REPO_ROOT / "checkpoints/zinc/scientific_recovery_v1_k4_r6"
BUCKET_ORDER = ("Acyclic", "Single-cycle", "Multi-cycle", "Overlapping-cycle")
BOOTSTRAP_RESAMPLES = 100000
BOOTSTRAP_SEED = 20260725


def classify_cycle_bucket_v1(
    induced_cycle_count: int,
    multi_cycle_node_count: int,
) -> str:
    if induced_cycle_count < 0 or multi_cycle_node_count < 0:
        raise ValueError("cycle counts must be nonnegative")
    if induced_cycle_count == 0:
        if multi_cycle_node_count != 0:
            raise ValueError("acyclic graph cannot contain overlapping cycle nodes")
        return "Acyclic"
    if induced_cycle_count == 1:
        if multi_cycle_node_count != 0:
            raise ValueError("single cycle cannot overlap another cycle")
        return "Single-cycle"
    if multi_cycle_node_count == 0:
        return "Multi-cycle"
    return "Overlapping-cycle"


def graph_cycle_features_v1(batch: ZINCRegressionBatchV1) -> list[dict[str, Any]]:
    structural = batch.csgnn_batch
    node_ptr = structural.node_ptr.detach().cpu().tolist()
    graph_cycle_ptr = structural.graph_cycle_ptr.detach().cpu().tolist()
    cycle_node_ptr = structural.cycle_node_ptr.detach().cpu().tolist()
    cycle_nodes = structural.cycle_nodes_flat.detach().cpu()
    cycle_lengths = structural.cycle_lengths.detach().cpu()
    rows: list[dict[str, Any]] = []
    for graph_index in range(structural.num_graphs):
        node_start, node_end = int(node_ptr[graph_index]), int(node_ptr[graph_index + 1])
        cycle_start = int(graph_cycle_ptr[graph_index])
        cycle_end = int(graph_cycle_ptr[graph_index + 1])
        membership = torch.zeros((node_end - node_start,), dtype=torch.long)
        for cycle_id in range(cycle_start, cycle_end):
            left, right = int(cycle_node_ptr[cycle_id]), int(cycle_node_ptr[cycle_id + 1])
            local_nodes = cycle_nodes[left:right] - node_start
            if local_nodes.numel():
                membership.index_add_(
                    0,
                    local_nodes,
                    torch.ones_like(local_nodes),
                )
        count = cycle_end - cycle_start
        multi_node_count = int((membership > 1).sum().item())
        lengths = cycle_lengths[cycle_start:cycle_end]
        rows.append({
            "induced_cycle_count": count,
            "maximum_induced_cycle_length": int(lengths.max().item()) if count else 0,
            "mean_node_cycle_participation": (
                float(membership.sum().item()) / max(node_end - node_start, 1)
            ),
            "multi_cycle_node_count": multi_node_count,
            "total_cycle_incidences": int(membership.sum().item()),
            "cycle_bucket": classify_cycle_bucket_v1(count, multi_node_count),
        })
    return rows


def _source_inventory() -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for variant in RECOVERY_VARIANTS:
        for seed in INITIAL_SEEDS:
            roots = (
                SOURCE_RESULT_ROOT / variant / f"seed_{seed}",
                SOURCE_CHECKPOINT_ROOT / variant / f"seed_{seed}",
            )
            for root in roots:
                if not root.is_dir():
                    raise FileNotFoundError(f"missing source root: {root}")
                for path in sorted(item for item in root.rglob("*") if item.is_file()):
                    files.append({
                        "relative_path": str(path.relative_to(REPO_ROOT)),
                        "size_bytes": path.stat().st_size,
                        "sha256": file_sha256_v3(path),
                    })
    payload = {"files": files, "file_count": len(files)}
    payload["inventory_sha256"] = sha256_payload(payload)
    return payload


def _checkpoint_payload(
    variant: str,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint = SOURCE_CHECKPOINT_ROOT / variant / f"seed_{seed}" / "best.pt"
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = raw.get("run_identity")
    if not isinstance(identity, dict):
        raise ValueError(f"checkpoint missing run identity: {checkpoint}")
    validated = validate_checkpoint_v3(
        checkpoint,
        identity,
        required_scope=identity.get("mode_scope", RECOVERY_MODE_SCOPE),
    )
    if identity.get("variant") != variant or identity.get("seed") != seed:
        raise ValueError("checkpoint variant/seed mismatch")
    run_dir = SOURCE_RESULT_ROOT / variant / f"seed_{seed}"
    best_manifest = json.loads((run_dir / "best_checkpoint_manifest.json").read_text())
    checkpoint_sha = file_sha256_v3(checkpoint)
    if best_manifest.get("best_checkpoint_sha256") != checkpoint_sha:
        raise ValueError("best checkpoint manifest digest mismatch")
    return validated, {
        "variant": variant,
        "seed": seed,
        "checkpoint_path": str(checkpoint.relative_to(REPO_ROOT)),
        "checkpoint_sha256": checkpoint_sha,
        "run_identity_sha256": identity["run_identity_sha256"],
        "checkpoint_identity_sha256": validated["checkpoint_identity_sha256"],
        "best_epoch": int(validated["best_epoch"]),
        "best_validation_mae": float(validated["best_validation_mae"]),
    }


def _predict_variant_seed(
    variant: str,
    seed: int,
    *,
    device: torch.device,
    data: Any,
    expected_features: Mapping[int, Mapping[str, Any]] | None,
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any]]:
    models, _ = build_paired_models_v3(_schema(), seed, variants=RECOVERY_VARIANTS)
    model = models[variant]
    checkpoint, checkpoint_manifest = _checkpoint_payload(variant, seed)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    loader = DataLoader(
        data.dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=data.collate_fn,
    )
    predictions: dict[int, dict[str, Any]] = {}
    observed_features: dict[int, dict[str, Any]] = {}
    with torch.no_grad():
        for raw in loader:
            feature_rows = graph_cycle_features_v1(raw)
            moved = move_zinc_regression_batch_v1(raw, device)
            output = model(moved)
            values = output.prediction.detach().cpu()
            targets = raw.targets.detach().cpu()
            for index, metadata in enumerate(raw.graph_identities):
                split_index = int(metadata["split_local_index"])
                global_index = int(metadata["global_graph_index"])
                feature = feature_rows[index]
                if expected_features is not None and dict(expected_features[split_index]) != feature:
                    raise RuntimeError("cycle features changed across model prediction passes")
                observed_features[split_index] = feature
                predictions[split_index] = {
                    "split_local_index": split_index,
                    "global_graph_index": global_index,
                    "source_graph_digest": metadata["source_graph_digest"],
                    "target": float(targets[index].item()),
                    "prediction": float(values[index].item()),
                    "absolute_error": abs(float(values[index].item()) - float(targets[index].item())),
                }
    if tuple(sorted(predictions)) != tuple(range(1000)):
        raise RuntimeError("posthoc prediction export requires all 1000 test molecules")
    test_result = json.loads(
        (SOURCE_RESULT_ROOT / variant / f"seed_{seed}" / "test_result.json").read_text()
    )
    reproduced_mae = statistics.fmean(
        row["absolute_error"] for row in predictions.values()
    )
    if not math.isclose(
        reproduced_mae,
        float(test_result["test_mae"]),
        rel_tol=0.0,
        abs_tol=2e-7,
    ):
        raise RuntimeError(
            f"reproduced test MAE mismatch for {variant} seed {seed}: "
            f"{reproduced_mae} != {test_result['test_mae']}"
        )
    checkpoint_manifest.update({
        "reproduced_test_mae": reproduced_mae,
        "existing_test_mae": float(test_result["test_mae"]),
        "existing_test_result_sha256": file_sha256_v3(
            SOURCE_RESULT_ROOT / variant / f"seed_{seed}" / "test_result.json"
        ),
    })
    return predictions, observed_features, checkpoint_manifest


def _bootstrap_seed_interval(values: Sequence[float]) -> list[float] | None:
    array = np.asarray(tuple(values), dtype=np.float64)
    if array.size == 0:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, array.size, size=(BOOTSTRAP_RESAMPLES, array.size))
    means = array[indices].mean(axis=1)
    lower, upper = np.quantile(means, (0.025, 0.975))
    return [float(lower), float(upper)]


def build_bucket_summaries_v1(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    per_seed: list[dict[str, Any]] = []
    seeds = sorted({int(row["seed"]) for row in rows})
    for seed in seeds:
        seed_rows = [row for row in rows if int(row["seed"]) == seed]
        for bucket in BUCKET_ORDER:
            selected = [row for row in seed_rows if row["cycle_bucket"] == bucket]
            if not selected:
                continue
            per_seed.append({
                "seed": seed,
                "cycle_bucket": bucket,
                "molecule_count": len(selected),
                "p_mae": statistics.fmean(float(row["p_absolute_error"]) for row in selected),
                "full_mae": statistics.fmean(float(row["full_absolute_error"]) for row in selected),
                "delta_p_minus_full": statistics.fmean(
                    float(row["delta_p_minus_full"]) for row in selected
                ),
            })

    aggregate: dict[str, Any] = {}
    for bucket in BUCKET_ORDER:
        selected = [row for row in rows if row["cycle_bucket"] == bucket]
        seed_rows = [row for row in per_seed if row["cycle_bucket"] == bucket]
        if not selected:
            aggregate[bucket] = {"molecule_seed_observation_count": 0}
            continue
        per_seed_deltas = [float(row["delta_p_minus_full"]) for row in seed_rows]
        aggregate[bucket] = {
            "unique_molecule_count": len({
                int(row["split_local_index"]) for row in selected
            }),
            "seed_count": len(per_seed_deltas),
            "molecule_seed_observation_count": len(selected),
            "p_mae": statistics.fmean(float(row["p_absolute_error"]) for row in selected),
            "full_mae": statistics.fmean(float(row["full_absolute_error"]) for row in selected),
            "delta_p_minus_full": statistics.fmean(
                float(row["delta_p_minus_full"]) for row in selected
            ),
            "mean_of_per_seed_delta_p_minus_full": statistics.fmean(per_seed_deltas),
            "per_seed_delta_sample_std": (
                statistics.stdev(per_seed_deltas) if len(per_seed_deltas) > 1 else None
            ),
            "paired_seed_bootstrap_95_percent_interval": _bootstrap_seed_interval(
                per_seed_deltas
            ),
        }

    available = [
        bucket
        for bucket in BUCKET_ORDER
        if aggregate[bucket].get("molecule_seed_observation_count", 0) > 0
    ]
    observed_order = sorted(
        available,
        key=lambda bucket: aggregate[bucket]["delta_p_minus_full"],
        reverse=True,
    )
    expected_descending = [
        "Overlapping-cycle",
        "Multi-cycle",
        "Single-cycle",
        "Acyclic",
    ]
    aggregate["trend_check"] = {
        "expected_descending_order": expected_descending,
        "observed_descending_order": observed_order,
        "strict_expected_order_observed": observed_order == [
            bucket for bucket in expected_descending if bucket in available
        ],
        "positive_delta_means_Full_lower_MAE": True,
    }
    return per_seed, aggregate


def analyze_v1(
    protocol_path: Path = PROTOCOL_PATH,
    *,
    output_root: Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    protocol = load_mechanism_protocol_v1(protocol_path)
    destination = output_root or (
        REPO_ROOT / protocol["posthoc_cycle_analysis"]["output_root"]
    )
    if destination.exists():
        raise RuntimeError(f"posthoc analysis output root already exists: {destination}")
    torch_device = torch.device(device)
    if torch_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if torch_device.index not in (None, 0):
            raise RuntimeError("posthoc analysis requires logical cuda:0")

    source_before = _source_inventory()
    data = prepare_real_test_only_data_v1()
    predictions: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}
    checkpoint_manifests: list[dict[str, Any]] = []
    cycle_features: dict[int, dict[str, Any]] | None = None
    for seed in INITIAL_SEEDS:
        for variant in RECOVERY_VARIANTS:
            values, features, checkpoint_manifest = _predict_variant_seed(
                variant,
                seed,
                device=torch_device,
                data=data,
                expected_features=cycle_features,
            )
            predictions[(variant, seed)] = values
            if cycle_features is None:
                cycle_features = features
            checkpoint_manifests.append(checkpoint_manifest)
    if cycle_features is None:
        raise RuntimeError("no cycle features were exported")
    source_after = _source_inventory()
    if source_before != source_after:
        raise RuntimeError("posthoc prediction export modified source runs or checkpoints")

    rows: list[dict[str, Any]] = []
    for seed in INITIAL_SEEDS:
        p_rows = predictions[(P_VARIANT, seed)]
        full_rows = predictions[(FULL_VARIANT, seed)]
        for split_index in range(1000):
            p_row = p_rows[split_index]
            full_row = full_rows[split_index]
            if (
                p_row["global_graph_index"] != full_row["global_graph_index"]
                or p_row["source_graph_digest"] != full_row["source_graph_digest"]
                or not math.isclose(
                    p_row["target"],
                    full_row["target"],
                    rel_tol=0.0,
                    abs_tol=0.0,
                )
            ):
                raise RuntimeError("P/Full per-molecule identity mismatch")
            feature = cycle_features[split_index]
            rows.append({
                "seed": seed,
                "split": "test",
                "split_local_index": split_index,
                "global_graph_index": p_row["global_graph_index"],
                "source_graph_digest": p_row["source_graph_digest"],
                **feature,
                "target": p_row["target"],
                "p_prediction": p_row["prediction"],
                "full_prediction": full_row["prediction"],
                "p_absolute_error": p_row["absolute_error"],
                "full_absolute_error": full_row["absolute_error"],
                "delta_p_minus_full": (
                    p_row["absolute_error"] - full_row["absolute_error"]
                ),
            })

    per_seed_bucket, aggregate = build_bucket_summaries_v1(rows)
    destination.mkdir(parents=True)
    prediction_path = destination / "per_sample_predictions.csv"
    per_seed_path = destination / "per_seed_bucket_summary.csv"
    summary_path = destination / "bucket_summary.json"
    manifest_path = destination / "analysis_manifest.json"
    atomic_csv_write_v3(prediction_path, rows, tuple(rows[0].keys()))
    atomic_csv_write_v3(
        per_seed_path,
        per_seed_bucket,
        (
            "seed",
            "cycle_bucket",
            "molecule_count",
            "p_mae",
            "full_mae",
            "delta_p_minus_full",
        ),
    )
    summary = {
        "bucket_summary_schema_version": 1,
        "protocol_path": PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": file_sha256_v3(protocol_path),
        "split": "test",
        "seeds": list(INITIAL_SEEDS),
        "delta_definition": "absolute_error_P_minus_absolute_error_Full",
        "positive_delta_means": "Full_has_lower_MAE",
        "bucket_order": list(BUCKET_ORDER),
        "aggregate": aggregate,
        "descriptive_posthoc_analysis": True,
        "used_for_checkpoint_selection": False,
        "used_for_early_stopping": False,
    }
    atomic_json_write_v3(summary_path, summary)
    manifest = {
        "analysis_manifest_schema_version": 1,
        "protocol_path": PROTOCOL_RELATIVE_PATH,
        "protocol_sha256": file_sha256_v3(protocol_path),
        "analysis_scope": "explicitly_authorized_posthoc_test_prediction_export",
        "source_run_directories_modified": False,
        "source_inventory_before": source_before,
        "source_inventory_after": source_after,
        "checkpoint_manifests": checkpoint_manifests,
        "test_molecule_count": 1000,
        "seed_count": len(INITIAL_SEEDS),
        "paired_prediction_row_count": len(rows),
        "outputs": [
            {
                "relative_path": path.name,
                "sha256": file_sha256_v3(path),
                "size_bytes": path.stat().st_size,
            }
            for path in (prediction_path, per_seed_path, summary_path)
        ],
        "implementation_source_manifest": implementation_source_manifest_v1(),
        "cuda_device": str(torch_device),
    }
    manifest["analysis_identity_sha256"] = sha256_payload(manifest)
    atomic_json_write_v3(manifest_path, manifest)
    return {
        "status": "complete",
        "output_root": str(destination),
        "analysis_manifest": str(manifest_path),
        "analysis_manifest_sha256": file_sha256_v3(manifest_path),
        "bucket_summary": aggregate,
        "source_run_directories_modified": False,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Export P/Full predictions and analyze ZINC cycle buckets")
    result.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    result.add_argument("--output-root", type=Path)
    result.add_argument("--device", default="cpu")
    return result


def main() -> int:
    args = parser().parse_args()
    payload = analyze_v1(
        args.protocol,
        output_root=args.output_root,
        device=args.device,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
