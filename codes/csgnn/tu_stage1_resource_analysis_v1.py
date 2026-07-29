from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from .tu_cycle_pilot_v1 import canonical_json, sha256_file, sha256_payload
from .tu_stage0_evidence_freeze_v1 import (
    DEFAULT_FREEZE_PATH,
    load_freeze,
    validate_stage0_freeze,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL_PATH = (
    REPO_ROOT / "configs" / "csgnn_tu_stage1_resource_analysis_v1.json"
)
PROTOCOL_SCHEMA_NAME = "csgnn_tu_stage1_resource_analysis"
PROTOCOL_SCHEMA_VERSION = 1
DATASETS = ("IMDB-BINARY", "IMDB-MULTI")
METRICS = (
    "cycle_occurrences",
    "node_cycle_incidences",
    "serialized_artifact_bytes",
    "enumeration_wall_time_seconds",
)
SOURCE_PATHS = (
    "codes/csgnn/tu_stage1_resource_analysis_v1.py",
    "codes/scripts/run_tu_stage1_resource_analysis_v1.py",
    "codes/tests/test_tu_stage1_resource_analysis_v1.py",
    "configs/csgnn_tu_stage1_resource_analysis_v1.json",
    "docs/csgnn_tu_stage1_resource_analysis_v1.md",
)
UINT32_MAX = 2**32 - 1


class TUStage1ResourceAnalysisError(RuntimeError):
    pass


def _repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def protocol_payload_sha256(payload: Mapping[str, Any]) -> str:
    semantic = copy.deepcopy(dict(payload))
    semantic.pop("protocol_payload_sha256", None)
    return sha256_payload(semantic)


def payload_identity(
    payload: Mapping[str, Any],
    *,
    identity_key: str = "semantic_identity_sha256",
) -> str:
    semantic = copy.deepcopy(dict(payload))
    semantic.pop(identity_key, None)
    return sha256_payload(semantic)


def load_protocol(
    path: str | Path = DEFAULT_PROTOCOL_PATH,
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TUStage1ResourceAnalysisError("protocol must be a JSON object")
    validate_protocol(payload)
    return payload


def validate_protocol(payload: Mapping[str, Any]) -> None:
    failures: list[str] = []
    schema = payload.get("schema", {})
    if schema.get("name") != PROTOCOL_SCHEMA_NAME:
        failures.append("schema.name")
    if schema.get("version") != PROTOCOL_SCHEMA_VERSION:
        failures.append("schema.version")
    if payload.get("protocol_payload_sha256") != protocol_payload_sha256(payload):
        failures.append("protocol_payload_sha256")

    frozen = payload.get("frozen_stage0", {})
    if frozen.get("freeze_path") != str(
        DEFAULT_FREEZE_PATH.relative_to(REPO_ROOT)
    ):
        failures.append("frozen_stage0.freeze_path")
    if frozen.get("mutation_allowed") is not False:
        failures.append("frozen_stage0.mutation_allowed")
    for key in ("freeze_file_sha256", "freeze_payload_sha256"):
        if len(str(frozen.get(key, ""))) != 64:
            failures.append(f"frozen_stage0.{key}")

    analysis = payload.get("analysis", {})
    if tuple(analysis.get("datasets", ())) != DATASETS:
        failures.append("analysis.datasets")
    if analysis.get("paired_graph_rule") != (
        "exact_all_completed_graph_indices_in_frozen_order"
    ):
        failures.append("analysis.paired_graph_rule")
    if analysis.get("required_paired_graph_count") != 43:
        failures.append("analysis.required_paired_graph_count")
    if analysis.get("numerator") != "exact_all":
        failures.append("analysis.numerator")
    if analysis.get("denominator") != "chordless":
        failures.append("analysis.denominator")
    if tuple(analysis.get("paired_metrics", ())) != METRICS:
        failures.append("analysis.paired_metrics")
    if analysis.get("wall_time_scope") != (
        "per_graph_cycle_enumeration_only"
    ):
        failures.append("analysis.wall_time_scope")
    if analysis.get("strictly_positive_denominators_required") is not True:
        failures.append("analysis.strictly_positive_denominators_required")
    bootstrap = analysis.get("bootstrap", {})
    if bootstrap.get("cluster_unit") != "graph":
        failures.append("analysis.bootstrap.cluster_unit")
    if bootstrap.get("resamples") != 20000:
        failures.append("analysis.bootstrap.resamples")
    if bootstrap.get("seed") != 20260728:
        failures.append("analysis.bootstrap.seed")
    if bootstrap.get("confidence_level") != 0.95:
        failures.append("analysis.bootstrap.confidence_level")
    if tuple(bootstrap.get("statistics", ())) != (
        "mean_log_ratio",
        "median_log_ratio",
    ):
        failures.append("analysis.bootstrap.statistics")
    if bootstrap.get("interval") != "percentile":
        failures.append("analysis.bootstrap.interval")
    if analysis.get("extreme_graph_count") != 5:
        failures.append("analysis.extreme_graph_count")

    compact = payload.get("compact_storage_contract", {})
    if compact.get("scope") != "same_first_43_completed_graphs":
        failures.append("compact_storage_contract.scope")
    if compact.get("maximum_cycle_length") != 6:
        failures.append("compact_storage_contract.maximum_cycle_length")
    pair = compact.get("incidence_pair_layout", {})
    if pair != {"cycle_index_bytes": 4, "node_index_bytes": 4}:
        failures.append("compact_storage_contract.incidence_pair_layout")
    csr = compact.get("ordered_cycle_csr_layout", {})
    expected_csr = {
        "node_index_bytes": 4,
        "cycle_offset_width_rule": (
            "uint32_if_total_incidences_fit_else_uint64"
        ),
        "cycle_length_bytes": 1,
        "graph_cycle_pointer_width_rule": (
            "uint32_if_total_cycles_fit_else_uint64"
        ),
    }
    if csr != expected_csr:
        failures.append("compact_storage_contract.ordered_cycle_csr_layout")
    bitpacked = compact.get("bitpacked_direct_payload", {})
    expected_bitpacked = {
        "node_bits_rule": "ceil_log2_num_nodes_per_graph",
        "cycle_length_bits": 2,
        "rounding": "ceil_total_bits_to_bytes",
    }
    if bitpacked != expected_bitpacked:
        failures.append("compact_storage_contract.bitpacked_direct_payload")
    if compact.get("interpretation") != (
        "representation_specific_direct_storage_accounting_not_"
        "information_theoretic"
    ):
        failures.append("compact_storage_contract.interpretation")

    continuation = payload.get("automatic_continuation", {})
    if continuation.get("stage_boundaries_are_audit_checkpoints") is not True:
        failures.append(
            "automatic_continuation.stage_boundaries_are_audit_checkpoints"
        )
    if continuation.get("human_approval_required_after_pass") is not False:
        failures.append(
            "automatic_continuation.human_approval_required_after_pass"
        )
    if continuation.get("continue_only_if_self_audit_passes") is not True:
        failures.append(
            "automatic_continuation.continue_only_if_self_audit_passes"
        )
    if len(continuation.get("fail_closed_conditions", ())) != 10:
        failures.append("automatic_continuation.fail_closed_conditions")

    boundary = payload.get("exact_all_boundary", {})
    if boundary != {
        "resume_preprocessing": False,
        "training_allowed": False,
        "role": "frozen_preprocessing_scalability_evidence_only",
    }:
        failures.append("exact_all_boundary")

    outputs = payload.get("outputs", {})
    required_outputs = {
        "root",
        "paired_csv",
        "paired_summary",
        "paired_receipt",
        "paired_self_audit",
        "compact_csv",
        "compact_summary",
        "compact_receipt",
        "compact_self_audit",
    }
    if set(outputs) != required_outputs:
        failures.append("outputs")

    if failures:
        raise TUStage1ResourceAnalysisError(
            "invalid resource-analysis protocol: " + ", ".join(failures)
        )


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (canonical_json(payload) + "\n").encode("utf-8")


def _write_once_or_identical(path: Path, content: bytes) -> str:
    if path.is_file():
        if path.read_bytes() != content:
            raise TUStage1ResourceAnalysisError(
                f"refusing to overwrite non-identical artifact: {path}"
            )
        return "reused_identical"
    if path.exists():
        raise TUStage1ResourceAnalysisError(
            f"artifact target exists but is not a file: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            if path.read_bytes() != content:
                raise TUStage1ResourceAnalysisError(
                    f"artifact appeared with different bytes: {path}"
                )
            Path(temporary_name).unlink()
            temporary_name = None
            return "reused_identical"
        os.replace(temporary_name, path)
        temporary_name = None
        return "created"
    finally:
        if temporary_name is not None and Path(temporary_name).exists():
            Path(temporary_name).unlink()


def _git_bytes(*args: str) -> bytes:
    completed = subprocess.run(
        ("git", *args),
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    return completed.stdout


def tracked_state() -> dict[str, Any]:
    unstaged = _git_bytes("diff", "--binary")
    staged = _git_bytes("diff", "--cached", "--binary")
    return {
        "head": _git_bytes("rev-parse", "HEAD").decode().strip(),
        "tree": _git_bytes("rev-parse", "HEAD^{tree}").decode().strip(),
        "unstaged_diff_sha256": hashlib.sha256(unstaged).hexdigest(),
        "unstaged_diff_empty": not unstaged,
        "staged_diff_sha256": hashlib.sha256(staged).hexdigest(),
        "staged_diff_empty": not staged,
    }


def source_hashes() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for relative in SOURCE_PATHS:
        path = REPO_ROOT / relative
        if not path.is_file():
            raise TUStage1ResourceAnalysisError(
                f"required source file is missing: {relative}"
            )
        rows.append({"path": relative, "sha256": sha256_file(path)})
    return rows


def _assert_frozen_stage0(
    protocol: Mapping[str, Any],
    *,
    deep_artifacts: bool,
) -> dict[str, Any]:
    frozen = protocol["frozen_stage0"]
    freeze_path = _repo_path(frozen["freeze_path"])
    actual_file_sha = sha256_file(freeze_path)
    if actual_file_sha != frozen["freeze_file_sha256"]:
        raise TUStage1ResourceAnalysisError(
            "frozen Stage 0 freeze-file SHA changed"
        )
    freeze = load_freeze(freeze_path)
    if freeze.get("freeze_payload_sha256") != frozen["freeze_payload_sha256"]:
        raise TUStage1ResourceAnalysisError(
            "frozen Stage 0 semantic identity changed"
        )
    report = validate_stage0_freeze(
        freeze_path,
        deep_artifacts=deep_artifacts,
    )
    if report.get("status") != "valid":
        raise TUStage1ResourceAnalysisError(
            "frozen Stage 0 self-audit is not valid"
        )
    if report.get("stage0_evidence_mutated") is not False:
        raise TUStage1ResourceAnalysisError(
            "frozen Stage 0 evidence mutation detected"
        )
    if report.get("training_executed") is not False:
        raise TUStage1ResourceAnalysisError(
            "Stage 0 audit unexpectedly reports training"
        )
    if report.get("cuda_invoked") is not False:
        raise TUStage1ResourceAnalysisError(
            "Stage 0 audit unexpectedly reports CUDA"
        )
    return report


def _load_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TUStage1ResourceAnalysisError(
            f"expected JSON object: {path}"
        )
    return payload


def _entry_by_index(
    entries: Iterable[Mapping[str, Any]],
) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for raw in entries:
        row = dict(raw)
        index = int(row["graph_index"])
        if index in rows:
            raise TUStage1ResourceAnalysisError(
                f"duplicate graph index in evidence: {index}"
            )
        rows[index] = row
    return rows


def load_paired_entries(
    protocol: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    freeze = load_freeze(_repo_path(protocol["frozen_stage0"]["freeze_path"]))
    paired: dict[str, list[dict[str, Any]]] = {}
    required_count = int(protocol["analysis"]["required_paired_graph_count"])
    for dataset in DATASETS:
        spec = freeze["datasets"][dataset]
        indices = [int(value) for value in spec["exact_all_completed_graph_indices"]]
        if len(indices) != required_count:
            raise TUStage1ResourceAnalysisError(
                f"{dataset}: expected {required_count} completed Exact-All graphs"
            )
        chordless_evidence = _load_json(
            _repo_path(spec["evidence"]["chordless"]["evidence_file"])
        )
        exact_evidence = _load_json(
            _repo_path(spec["evidence"]["exact_all"]["evidence_file"])
        )
        chordless = _entry_by_index(chordless_evidence.get("entries", ()))
        exact_all = _entry_by_index(exact_evidence.get("entries", ()))
        if list(exact_all) != indices:
            raise TUStage1ResourceAnalysisError(
                f"{dataset}: Exact-All entry order differs from frozen prefix"
            )
        dataset_rows: list[dict[str, Any]] = []
        for paired_position, graph_index in enumerate(indices):
            if graph_index not in chordless or graph_index not in exact_all:
                raise TUStage1ResourceAnalysisError(
                    f"{dataset}: missing paired graph {graph_index}"
                )
            cc = chordless[graph_index]
            all_row = exact_all[graph_index]
            topology = cc["simple_undirected_topology_sha256"]
            if topology != all_row["simple_undirected_topology_sha256"]:
                raise TUStage1ResourceAnalysisError(
                    f"{dataset} graph {graph_index}: topology SHA mismatch"
                )
            if cc["num_nodes"] != all_row["num_nodes"]:
                raise TUStage1ResourceAnalysisError(
                    f"{dataset} graph {graph_index}: node-count mismatch"
                )
            if (
                cc["simple_undirected_edge_count"]
                != all_row["simple_undirected_edge_count"]
            ):
                raise TUStage1ResourceAnalysisError(
                    f"{dataset} graph {graph_index}: edge-count mismatch"
                )
            row: dict[str, Any] = {
                "dataset": dataset,
                "paired_position": paired_position,
                "graph_index": graph_index,
                "simple_undirected_topology_sha256": topology,
                "num_nodes": int(cc["num_nodes"]),
                "simple_undirected_edge_count": int(
                    cc["simple_undirected_edge_count"]
                ),
            }
            for metric in METRICS:
                cc_value = float(cc[metric])
                all_value = float(all_row[metric])
                if metric != "enumeration_wall_time_seconds":
                    cc_value = int(cc[metric])
                    all_value = int(all_row[metric])
                if cc_value <= 0:
                    raise TUStage1ResourceAnalysisError(
                        f"{dataset} graph {graph_index}: nonpositive "
                        f"Chordless denominator for {metric}"
                    )
                if all_value <= 0:
                    raise TUStage1ResourceAnalysisError(
                        f"{dataset} graph {graph_index}: nonpositive "
                        f"Exact-All numerator for {metric}"
                    )
                ratio = all_value / cc_value
                row[f"chordless_{metric}"] = cc_value
                row[f"exact_all_{metric}"] = all_value
                row[f"{metric}_ratio_all_over_chordless"] = ratio
                row[f"{metric}_log_ratio"] = math.log(ratio)
                row[f"{metric}_reduction_fraction"] = 1.0 - 1.0 / ratio
            dataset_rows.append(row)
        paired[dataset] = dataset_rows
    return paired


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise TUStage1ResourceAnalysisError("percentile of empty sequence")
    if not 0.0 <= probability <= 1.0:
        raise TUStage1ResourceAnalysisError("percentile probability invalid")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bootstrap_log_ratio(
    values: Sequence[float],
    *,
    resamples: int,
    seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    logs = [float(value) for value in values]
    if not logs or not all(math.isfinite(value) for value in logs):
        raise TUStage1ResourceAnalysisError(
            "bootstrap requires finite nonempty log ratios"
        )
    rng = random.Random(seed)
    sample_size = len(logs)
    mean_samples: list[float] = []
    median_samples: list[float] = []
    for _ in range(resamples):
        sample = [logs[rng.randrange(sample_size)] for _ in range(sample_size)]
        mean_samples.append(statistics.fmean(sample))
        median_samples.append(statistics.median(sample))
    alpha = 1.0 - confidence_level
    lower_probability = alpha / 2.0
    upper_probability = 1.0 - alpha / 2.0
    mean_ci = [
        _percentile(mean_samples, lower_probability),
        _percentile(mean_samples, upper_probability),
    ]
    median_ci = [
        _percentile(median_samples, lower_probability),
        _percentile(median_samples, upper_probability),
    ]
    return {
        "cluster_unit": "graph",
        "resamples": resamples,
        "seed": seed,
        "confidence_level": confidence_level,
        "interval": "percentile",
        "mean_log_ratio_ci": mean_ci,
        "median_log_ratio_ci": median_ci,
        "geometric_mean_ratio_ci": [math.exp(value) for value in mean_ci],
        "geometric_median_ratio_ci": [
            math.exp(value) for value in median_ci
        ],
    }


def _metric_seed(
    base_seed: int,
    dataset: str,
    metric: str,
) -> int:
    label = f"{base_seed}:{dataset}:{metric}:graph_cluster_bootstrap_v1"
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:16], 16)


def _extreme_rows(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    count: int,
) -> dict[str, Any]:
    ratio_key = f"{metric}_ratio_all_over_chordless"
    all_key = f"exact_all_{metric}"
    cc_key = f"chordless_{metric}"
    all_total = sum(float(row[all_key]) for row in rows)

    def compact(row: Mapping[str, Any]) -> dict[str, Any]:
        exact_value = row[all_key]
        return {
            "graph_index": row["graph_index"],
            "paired_position": row["paired_position"],
            "num_nodes": row["num_nodes"],
            "simple_undirected_edge_count": row[
                "simple_undirected_edge_count"
            ],
            "chordless_value": row[cc_key],
            "exact_all_value": exact_value,
            "ratio_all_over_chordless": row[ratio_key],
            "share_of_exact_all_total": float(exact_value) / all_total,
        }

    by_ratio = sorted(
        rows,
        key=lambda row: (float(row[ratio_key]), int(row["graph_index"])),
        reverse=True,
    )[:count]
    by_exact_value = sorted(
        rows,
        key=lambda row: (float(row[all_key]), int(row["graph_index"])),
        reverse=True,
    )[:count]
    by_excess = sorted(
        rows,
        key=lambda row: (
            float(row[all_key]) - float(row[cc_key]),
            int(row["graph_index"]),
        ),
        reverse=True,
    )[:count]
    return {
        "top_ratio": [compact(row) for row in by_ratio],
        "top_exact_all_value": [compact(row) for row in by_exact_value],
        "top_absolute_excess": [compact(row) for row in by_excess],
    }


def summarize_paired_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    dataset: str,
    analysis_contract: Mapping[str, Any],
) -> dict[str, Any]:
    if not rows:
        raise TUStage1ResourceAnalysisError(
            f"{dataset}: empty paired analysis"
        )
    bootstrap = analysis_contract["bootstrap"]
    result: dict[str, Any] = {
        "dataset": dataset,
        "paired_graph_count": len(rows),
        "paired_graph_indices": [int(row["graph_index"]) for row in rows],
        "paired_topology_records_sha256": sha256_payload(
            [
                {
                    "graph_index": int(row["graph_index"]),
                    "simple_undirected_topology_sha256": row[
                        "simple_undirected_topology_sha256"
                    ],
                }
                for row in rows
            ]
        ),
        "metrics": {},
    }
    for metric in METRICS:
        ratios = [
            float(row[f"{metric}_ratio_all_over_chordless"])
            for row in rows
        ]
        logs = [float(row[f"{metric}_log_ratio"]) for row in rows]
        cc_total = sum(float(row[f"chordless_{metric}"]) for row in rows)
        all_total = sum(float(row[f"exact_all_{metric}"]) for row in rows)
        if metric != "enumeration_wall_time_seconds":
            cc_total = int(cc_total)
            all_total = int(all_total)
        mean_log = statistics.fmean(logs)
        median_log = statistics.median(logs)
        metric_bootstrap = bootstrap_log_ratio(
            logs,
            resamples=int(bootstrap["resamples"]),
            seed=_metric_seed(int(bootstrap["seed"]), dataset, metric),
            confidence_level=float(bootstrap["confidence_level"]),
        )
        result["metrics"][metric] = {
            "chordless_total": cc_total,
            "exact_all_total": all_total,
            "ratio_of_totals_all_over_chordless": all_total / cc_total,
            "reduction_from_exact_all_fraction": 1.0 - cc_total / all_total,
            "per_graph_ratio_mean": statistics.fmean(ratios),
            "per_graph_ratio_median": statistics.median(ratios),
            "per_graph_ratio_max": max(ratios),
            "per_graph_log_ratio_mean": mean_log,
            "per_graph_log_ratio_median": median_log,
            "geometric_mean_ratio": math.exp(mean_log),
            "geometric_median_ratio": math.exp(median_log),
            "bootstrap_95ci": metric_bootstrap,
            "extreme_graph_attribution": _extreme_rows(
                rows,
                metric,
                count=int(analysis_contract["extreme_graph_count"]),
            ),
        }
    return result


PAIRED_CSV_FIELDS = (
    "dataset",
    "paired_position",
    "graph_index",
    "simple_undirected_topology_sha256",
    "num_nodes",
    "simple_undirected_edge_count",
    *tuple(
        field
        for metric in METRICS
        for field in (
            f"chordless_{metric}",
            f"exact_all_{metric}",
            f"{metric}_ratio_all_over_chordless",
            f"{metric}_log_ratio",
            f"{metric}_reduction_fraction",
        )
    ),
)


def _csv_cell(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TUStage1ResourceAnalysisError("non-finite CSV value")
        return format(value, ".17g")
    return value


def paired_csv_bytes(
    paired: Mapping[str, Sequence[Mapping[str, Any]]],
) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(PAIRED_CSV_FIELDS),
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    row_count = 0
    for dataset in DATASETS:
        for row in paired[dataset]:
            writer.writerow(
                {key: _csv_cell(row[key]) for key in PAIRED_CSV_FIELDS}
            )
            row_count += 1
    if row_count != 86:
        raise TUStage1ResourceAnalysisError(
            f"paired CSV expected 86 rows, observed {row_count}"
        )
    return buffer.getvalue().encode("utf-8")


def build_paired_summary(
    protocol: Mapping[str, Any],
    paired: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    paired_csv_sha256: str,
) -> dict[str, Any]:
    freeze_path = _repo_path(protocol["frozen_stage0"]["freeze_path"])
    freeze = load_freeze(freeze_path)
    payload: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_stage1_first43_paired_resource_analysis",
            "version": 1,
        },
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "protocol_file_sha256": sha256_file(DEFAULT_PROTOCOL_PATH),
        "frozen_stage0": {
            "freeze_file_sha256": sha256_file(freeze_path),
            "freeze_payload_sha256": freeze["freeze_payload_sha256"],
            "evidence_mutated": False,
        },
        "comparison": {
            "numerator": "exact_all",
            "denominator": "chordless",
            "ratio_definition": "exact_all_value/chordless_value",
            "paired_graph_rule": protocol["analysis"]["paired_graph_rule"],
            "wall_time_scope": protocol["analysis"]["wall_time_scope"],
            "exact_all_preprocessing_resumed": False,
            "predictive_comparison": False,
        },
        "paired_csv_sha256": paired_csv_sha256,
        "datasets": [
            summarize_paired_rows(
                paired[dataset],
                dataset=dataset,
                analysis_contract=protocol["analysis"],
            )
            for dataset in DATASETS
        ],
    }
    payload["semantic_identity_sha256"] = payload_identity(payload)
    return payload


def _width_for_count(count: int) -> int:
    return 4 if count <= UINT32_MAX else 8


def compact_layout_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    dataset: str,
    support: str,
) -> dict[str, Any]:
    if support not in ("chordless", "exact_all"):
        raise TUStage1ResourceAnalysisError(
            f"unknown compact-layout support: {support}"
        )
    cycle_key = f"{support}_cycle_occurrences"
    incidence_key = f"{support}_node_cycle_incidences"
    cycles = sum(int(row[cycle_key]) for row in rows)
    incidences = sum(int(row[incidence_key]) for row in rows)
    graphs = len(rows)
    offset_width = _width_for_count(incidences)
    graph_pointer_width = _width_for_count(cycles)

    incidence_cycle_index_bytes = incidences * 4
    incidence_node_index_bytes = incidences * 4
    incidence_pair_bytes = (
        incidence_cycle_index_bytes + incidence_node_index_bytes
    )
    csr_node_index_bytes = incidences * 4
    cycle_offset_bytes = (cycles + 1) * offset_width
    cycle_length_bytes = cycles
    graph_cycle_pointer_bytes = (graphs + 1) * graph_pointer_width
    ordered_cycle_csr_total_bytes = (
        csr_node_index_bytes
        + cycle_offset_bytes
        + cycle_length_bytes
        + graph_cycle_pointer_bytes
    )
    incidence_pair_plus_metadata_total_bytes = (
        incidence_pair_bytes
        + cycle_length_bytes
        + graph_cycle_pointer_bytes
    )

    bitpacked_node_index_bits = 0
    for row in rows:
        num_nodes = int(row["num_nodes"])
        if num_nodes < 3:
            raise TUStage1ResourceAnalysisError(
                f"{dataset} graph {row['graph_index']}: cycles require >=3 nodes"
            )
        bits_per_node = max(1, math.ceil(math.log2(num_nodes)))
        bitpacked_node_index_bits += int(row[incidence_key]) * bits_per_node
    bitpacked_cycle_length_bits = cycles * 2
    pointer_value_bits = max(1, math.ceil(math.log2(cycles + 1)))
    bitpacked_graph_pointer_bits = (graphs + 1) * pointer_value_bits
    bitpacked_total_bits = (
        bitpacked_node_index_bits
        + bitpacked_cycle_length_bits
        + bitpacked_graph_pointer_bits
    )
    bitpacked_direct_payload_bytes = math.ceil(bitpacked_total_bits / 8)

    return {
        "dataset": dataset,
        "support": support,
        "graphs": graphs,
        "cycle_occurrences": cycles,
        "node_cycle_incidences": incidences,
        "incidence_cycle_index_bytes": incidence_cycle_index_bytes,
        "incidence_node_index_bytes": incidence_node_index_bytes,
        "incidence_pair_bytes": incidence_pair_bytes,
        "csr_node_index_bytes": csr_node_index_bytes,
        "cycle_offset_width_bytes": offset_width,
        "cycle_offset_bytes": cycle_offset_bytes,
        "cycle_length_bytes": cycle_length_bytes,
        "graph_cycle_pointer_width_bytes": graph_pointer_width,
        "graph_cycle_pointer_bytes": graph_cycle_pointer_bytes,
        "ordered_cycle_csr_total_bytes": ordered_cycle_csr_total_bytes,
        "incidence_pair_plus_metadata_total_bytes": (
            incidence_pair_plus_metadata_total_bytes
        ),
        "bitpacked_node_index_bits": bitpacked_node_index_bits,
        "bitpacked_cycle_length_bits": bitpacked_cycle_length_bits,
        "bitpacked_graph_pointer_bits": bitpacked_graph_pointer_bits,
        "bitpacked_direct_payload_bytes": bitpacked_direct_payload_bytes,
    }


COMPACT_CSV_FIELDS = (
    "dataset",
    "support",
    "graphs",
    "cycle_occurrences",
    "node_cycle_incidences",
    "incidence_cycle_index_bytes",
    "incidence_node_index_bytes",
    "incidence_pair_bytes",
    "csr_node_index_bytes",
    "cycle_offset_width_bytes",
    "cycle_offset_bytes",
    "cycle_length_bytes",
    "graph_cycle_pointer_width_bytes",
    "graph_cycle_pointer_bytes",
    "ordered_cycle_csr_total_bytes",
    "incidence_pair_plus_metadata_total_bytes",
    "bitpacked_node_index_bits",
    "bitpacked_cycle_length_bits",
    "bitpacked_graph_pointer_bits",
    "bitpacked_direct_payload_bytes",
)


def compact_csv_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(COMPACT_CSV_FIELDS),
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_cell(row[key]) for key in COMPACT_CSV_FIELDS})
    if len(rows) != 4:
        raise TUStage1ResourceAnalysisError(
            f"compact CSV expected 4 rows, observed {len(rows)}"
        )
    return buffer.getvalue().encode("utf-8")


def build_compact_rows(
    paired: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    return [
        compact_layout_row(
            paired[dataset],
            dataset=dataset,
            support=support,
        )
        for dataset in DATASETS
        for support in ("chordless", "exact_all")
    ]


def _storage_ratios(
    chordless: Mapping[str, Any],
    exact_all: Mapping[str, Any],
) -> dict[str, float]:
    fields = (
        "cycle_occurrences",
        "node_cycle_incidences",
        "incidence_pair_bytes",
        "ordered_cycle_csr_total_bytes",
        "incidence_pair_plus_metadata_total_bytes",
        "bitpacked_direct_payload_bytes",
    )
    return {
        f"{field}_ratio_all_over_chordless": (
            float(exact_all[field]) / float(chordless[field])
        )
        for field in fields
    }


def build_compact_summary(
    protocol: Mapping[str, Any],
    compact_rows: Sequence[Mapping[str, Any]],
    *,
    compact_csv_sha256: str,
    paired_summary_sha256: str,
    paired_self_audit_sha256: str,
) -> dict[str, Any]:
    by_key = {
        (str(row["dataset"]), str(row["support"])): dict(row)
        for row in compact_rows
    }
    datasets = []
    for dataset in DATASETS:
        cc = by_key[(dataset, "chordless")]
        exact = by_key[(dataset, "exact_all")]
        datasets.append(
            {
                "dataset": dataset,
                "paired_graph_count": cc["graphs"],
                "layouts": [cc, exact],
                "exact_all_over_chordless": _storage_ratios(cc, exact),
            }
        )
    payload: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_stage1_compact_storage_lower_bound",
            "version": 1,
        },
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "protocol_file_sha256": sha256_file(DEFAULT_PROTOCOL_PATH),
        "input_stage": {
            "paired_summary_sha256": paired_summary_sha256,
            "paired_self_audit_sha256": paired_self_audit_sha256,
        },
        "frozen_stage0": {
            "freeze_file_sha256": protocol["frozen_stage0"][
                "freeze_file_sha256"
            ],
            "freeze_payload_sha256": protocol["frozen_stage0"][
                "freeze_payload_sha256"
            ],
            "evidence_mutated": False,
        },
        "contract": protocol["compact_storage_contract"],
        "interpretation_limits": {
            "python_object_overhead_included": False,
            "allocator_overhead_included": False,
            "checksums_and_container_metadata_included": False,
            "information_theoretic_lower_bound_claimed": False,
            "representation_specific_direct_storage_accounting": True,
            "exact_all_preprocessing_resumed": False,
        },
        "compact_csv_sha256": compact_csv_sha256,
        "datasets": datasets,
    }
    payload["semantic_identity_sha256"] = payload_identity(payload)
    return payload


def _output_paths(
    protocol: Mapping[str, Any],
    output_root: str | Path | None,
) -> dict[str, Path]:
    outputs = protocol["outputs"]
    root = (
        _repo_path(outputs["root"])
        if output_root is None
        else Path(output_root)
    )
    return {
        key: root / outputs[key]
        for key in outputs
        if key != "root"
    }


def _test_gate(
    *,
    command: str,
    tests_run: int,
    tests_passed: int,
) -> dict[str, Any]:
    if tests_run <= 0:
        raise TUStage1ResourceAnalysisError("tests_run must be positive")
    if tests_passed != tests_run:
        raise TUStage1ResourceAnalysisError(
            f"test gate failed: {tests_passed}/{tests_run}"
        )
    return {
        "command": command,
        "tests_run": tests_run,
        "tests_passed": tests_passed,
        "tests_failed": tests_run - tests_passed,
        "status": "passed",
    }


def _receipt(
    *,
    stage: str,
    protocol: Mapping[str, Any],
    test_gate: Mapping[str, Any],
    tracked_before: Mapping[str, Any],
    tracked_after: Mapping[str, Any],
    stage0_before: Mapping[str, Any],
    stage0_after: Mapping[str, Any],
    inputs: Sequence[Mapping[str, Any]],
    outputs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if tracked_before != tracked_after:
        raise TUStage1ResourceAnalysisError(
            f"{stage}: unexpected tracked-worktree mutation"
        )
    if not tracked_before.get("unstaged_diff_empty"):
        raise TUStage1ResourceAnalysisError(
            f"{stage}: tracked unstaged diff was nonempty"
        )
    if not tracked_before.get("staged_diff_empty"):
        raise TUStage1ResourceAnalysisError(
            f"{stage}: staged diff was nonempty"
        )
    if stage0_before["report_identity_sha256"] != stage0_after[
        "report_identity_sha256"
    ]:
        raise TUStage1ResourceAnalysisError(
            f"{stage}: frozen Stage 0 audit identity changed"
        )
    payload: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_stage1_completion_receipt",
            "version": 1,
        },
        "stage": stage,
        "status": "complete",
        "return_code": 0,
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "protocol_file_sha256": sha256_file(DEFAULT_PROTOCOL_PATH),
        "source_hashes": source_hashes(),
        "input_artifacts": list(inputs),
        "output_manifest": list(outputs),
        "test_gate": dict(test_gate),
        "mutation_audit": {
            "tracked_state_before": dict(tracked_before),
            "tracked_state_after": dict(tracked_after),
            "frozen_stage0_report_identity_before": stage0_before[
                "report_identity_sha256"
            ],
            "frozen_stage0_report_identity_after": stage0_after[
                "report_identity_sha256"
            ],
            "frozen_stage0_mutated": False,
        },
        "semantic_contract": {
            "exact_all_preprocessing_resumed": False,
            "exact_all_training_executed": False,
            "training_executed": False,
            "cuda_invoked": False,
            "automatic_retry": False,
            "automatic_resume": False,
            "seed_replacement": False,
        },
        "automatic_continuation_allowed": True,
    }
    payload["receipt_identity_sha256"] = payload_identity(
        payload,
        identity_key="receipt_identity_sha256",
    )
    return payload


def _validate_source_hashes(
    expected: Sequence[Mapping[str, Any]],
    failures: list[str],
) -> None:
    current = {row["path"]: row["sha256"] for row in source_hashes()}
    frozen = {str(row["path"]): str(row["sha256"]) for row in expected}
    if current != frozen:
        failures.append("source_hashes")


def audit_paired_stage(
    *,
    protocol: Mapping[str, Any],
    paired: Mapping[str, Sequence[Mapping[str, Any]]],
    paths: Mapping[str, Path],
    receipt: Mapping[str, Any],
    stage0_after: Mapping[str, Any],
) -> dict[str, Any]:
    failures: list[str] = []
    expected_csv = paired_csv_bytes(paired)
    expected_summary = build_paired_summary(
        protocol,
        paired,
        paired_csv_sha256=hashlib.sha256(expected_csv).hexdigest(),
    )
    expected_summary_bytes = _json_bytes(expected_summary)
    if not paths["paired_csv"].is_file():
        failures.append("paired_csv_missing")
    elif paths["paired_csv"].read_bytes() != expected_csv:
        failures.append("paired_csv_bytes")
    if not paths["paired_summary"].is_file():
        failures.append("paired_summary_missing")
    elif paths["paired_summary"].read_bytes() != expected_summary_bytes:
        failures.append("paired_summary_bytes")
    if receipt.get("receipt_identity_sha256") != payload_identity(
        receipt,
        identity_key="receipt_identity_sha256",
    ):
        failures.append("receipt_identity")
    _validate_source_hashes(receipt.get("source_hashes", ()), failures)
    if receipt.get("return_code") != 0:
        failures.append("return_code")
    if receipt.get("status") != "complete":
        failures.append("completion_status")
    semantic = receipt.get("semantic_contract", {})
    for key in (
        "exact_all_preprocessing_resumed",
        "exact_all_training_executed",
        "training_executed",
        "cuda_invoked",
        "automatic_retry",
        "automatic_resume",
        "seed_replacement",
    ):
        if semantic.get(key) is not False:
            failures.append(f"semantic_contract.{key}")
    if stage0_after.get("status") != "valid":
        failures.append("stage0_status")
    payload: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_stage1_first43_self_audit",
            "version": 1,
        },
        "status": "valid" if not failures else "invalid",
        "failures": failures,
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "recomputed_summary_identity_sha256": expected_summary[
            "semantic_identity_sha256"
        ],
        "paired_csv_sha256": hashlib.sha256(expected_csv).hexdigest(),
        "paired_summary_sha256": hashlib.sha256(
            expected_summary_bytes
        ).hexdigest(),
        "completion_receipt_sha256": hashlib.sha256(
            _json_bytes(receipt)
        ).hexdigest(),
        "completion_receipt_identity_sha256": receipt.get(
            "receipt_identity_sha256"
        ),
        "frozen_stage0_report_identity_sha256": stage0_after.get(
            "report_identity_sha256"
        ),
        "frozen_stage0_mutated": False,
        "tracked_worktree_mutated": False,
        "training_executed": False,
        "cuda_invoked": False,
        "automatic_continuation_allowed": not failures,
    }
    payload["audit_identity_sha256"] = payload_identity(
        payload,
        identity_key="audit_identity_sha256",
    )
    return payload


def audit_compact_stage(
    *,
    protocol: Mapping[str, Any],
    paired: Mapping[str, Sequence[Mapping[str, Any]]],
    paths: Mapping[str, Path],
    receipt: Mapping[str, Any],
    paired_self_audit: Mapping[str, Any],
    stage0_after: Mapping[str, Any],
) -> dict[str, Any]:
    failures: list[str] = []
    if paired_self_audit.get("status") != "valid":
        failures.append("paired_self_audit_status")
    compact_rows = build_compact_rows(paired)
    expected_csv = compact_csv_bytes(compact_rows)
    expected_summary = build_compact_summary(
        protocol,
        compact_rows,
        compact_csv_sha256=hashlib.sha256(expected_csv).hexdigest(),
        paired_summary_sha256=sha256_file(paths["paired_summary"]),
        paired_self_audit_sha256=sha256_file(paths["paired_self_audit"]),
    )
    expected_summary_bytes = _json_bytes(expected_summary)
    if not paths["compact_csv"].is_file():
        failures.append("compact_csv_missing")
    elif paths["compact_csv"].read_bytes() != expected_csv:
        failures.append("compact_csv_bytes")
    if not paths["compact_summary"].is_file():
        failures.append("compact_summary_missing")
    elif paths["compact_summary"].read_bytes() != expected_summary_bytes:
        failures.append("compact_summary_bytes")
    if receipt.get("receipt_identity_sha256") != payload_identity(
        receipt,
        identity_key="receipt_identity_sha256",
    ):
        failures.append("receipt_identity")
    _validate_source_hashes(receipt.get("source_hashes", ()), failures)
    if receipt.get("return_code") != 0:
        failures.append("return_code")
    if receipt.get("status") != "complete":
        failures.append("completion_status")
    if stage0_after.get("status") != "valid":
        failures.append("stage0_status")
    payload: dict[str, Any] = {
        "schema": {
            "name": "csgnn_tu_stage1_compact_storage_self_audit",
            "version": 1,
        },
        "status": "valid" if not failures else "invalid",
        "failures": failures,
        "protocol_payload_sha256": protocol["protocol_payload_sha256"],
        "paired_self_audit_sha256": sha256_file(paths["paired_self_audit"]),
        "recomputed_summary_identity_sha256": expected_summary[
            "semantic_identity_sha256"
        ],
        "compact_csv_sha256": hashlib.sha256(expected_csv).hexdigest(),
        "compact_summary_sha256": hashlib.sha256(
            expected_summary_bytes
        ).hexdigest(),
        "completion_receipt_sha256": hashlib.sha256(
            _json_bytes(receipt)
        ).hexdigest(),
        "completion_receipt_identity_sha256": receipt.get(
            "receipt_identity_sha256"
        ),
        "frozen_stage0_report_identity_sha256": stage0_after.get(
            "report_identity_sha256"
        ),
        "frozen_stage0_mutated": False,
        "tracked_worktree_mutated": False,
        "training_executed": False,
        "cuda_invoked": False,
        "automatic_continuation_allowed": not failures,
    }
    payload["audit_identity_sha256"] = payload_identity(
        payload,
        identity_key="audit_identity_sha256",
    )
    return payload


def run_resource_analysis(
    *,
    protocol_path: str | Path = DEFAULT_PROTOCOL_PATH,
    output_root: str | Path | None = None,
    test_command: str,
    tests_run: int,
    tests_passed: int,
) -> dict[str, Any]:
    protocol_path = Path(protocol_path)
    protocol = load_protocol(protocol_path)
    if protocol_path.resolve() != DEFAULT_PROTOCOL_PATH.resolve():
        raise TUStage1ResourceAnalysisError(
            "formal execution requires the frozen default protocol path"
        )
    test_gate = _test_gate(
        command=test_command,
        tests_run=tests_run,
        tests_passed=tests_passed,
    )
    paths = _output_paths(protocol, output_root)
    tracked_before = tracked_state()
    if not tracked_before["unstaged_diff_empty"]:
        raise TUStage1ResourceAnalysisError(
            "tracked worktree must be clean before resource analysis"
        )
    if not tracked_before["staged_diff_empty"]:
        raise TUStage1ResourceAnalysisError(
            "index must be clean before resource analysis"
        )
    paired = load_paired_entries(protocol)

    stage0_before = _assert_frozen_stage0(protocol, deep_artifacts=True)
    paired_csv = paired_csv_bytes(paired)
    paired_summary = build_paired_summary(
        protocol,
        paired,
        paired_csv_sha256=hashlib.sha256(paired_csv).hexdigest(),
    )
    _write_once_or_identical(paths["paired_csv"], paired_csv)
    _write_once_or_identical(
        paths["paired_summary"],
        _json_bytes(paired_summary),
    )
    stage0_after_paired = _assert_frozen_stage0(
        protocol,
        deep_artifacts=True,
    )
    tracked_after_paired = tracked_state()
    paired_receipt = _receipt(
        stage="first43_paired_resource_analysis",
        protocol=protocol,
        test_gate=test_gate,
        tracked_before=tracked_before,
        tracked_after=tracked_after_paired,
        stage0_before=stage0_before,
        stage0_after=stage0_after_paired,
        inputs=[
            {
                "path": protocol["frozen_stage0"]["freeze_path"],
                "sha256": protocol["frozen_stage0"]["freeze_file_sha256"],
                "semantic_identity_sha256": protocol["frozen_stage0"][
                    "freeze_payload_sha256"
                ],
            }
        ],
        outputs=[
            {
                "path": str(paths["paired_csv"].relative_to(REPO_ROOT)),
                "sha256": sha256_file(paths["paired_csv"]),
            },
            {
                "path": str(paths["paired_summary"].relative_to(REPO_ROOT)),
                "sha256": sha256_file(paths["paired_summary"]),
                "semantic_identity_sha256": paired_summary[
                    "semantic_identity_sha256"
                ],
            },
        ],
    )
    _write_once_or_identical(
        paths["paired_receipt"],
        _json_bytes(paired_receipt),
    )
    paired_audit = audit_paired_stage(
        protocol=protocol,
        paired=paired,
        paths=paths,
        receipt=paired_receipt,
        stage0_after=stage0_after_paired,
    )
    _write_once_or_identical(
        paths["paired_self_audit"],
        _json_bytes(paired_audit),
    )
    if paired_audit["status"] != "valid":
        raise TUStage1ResourceAnalysisError(
            "first-43 paired resource self-audit failed"
        )

    stage0_before_compact = _assert_frozen_stage0(
        protocol,
        deep_artifacts=True,
    )
    compact_rows = build_compact_rows(paired)
    compact_csv = compact_csv_bytes(compact_rows)
    compact_summary = build_compact_summary(
        protocol,
        compact_rows,
        compact_csv_sha256=hashlib.sha256(compact_csv).hexdigest(),
        paired_summary_sha256=sha256_file(paths["paired_summary"]),
        paired_self_audit_sha256=sha256_file(paths["paired_self_audit"]),
    )
    _write_once_or_identical(paths["compact_csv"], compact_csv)
    _write_once_or_identical(
        paths["compact_summary"],
        _json_bytes(compact_summary),
    )
    stage0_after_compact = _assert_frozen_stage0(
        protocol,
        deep_artifacts=True,
    )
    tracked_after_compact = tracked_state()
    compact_receipt = _receipt(
        stage="compact_storage_lower_bound",
        protocol=protocol,
        test_gate=test_gate,
        tracked_before=tracked_after_paired,
        tracked_after=tracked_after_compact,
        stage0_before=stage0_before_compact,
        stage0_after=stage0_after_compact,
        inputs=[
            {
                "path": str(paths["paired_summary"].relative_to(REPO_ROOT)),
                "sha256": sha256_file(paths["paired_summary"]),
                "semantic_identity_sha256": paired_summary[
                    "semantic_identity_sha256"
                ],
            },
            {
                "path": str(
                    paths["paired_self_audit"].relative_to(REPO_ROOT)
                ),
                "sha256": sha256_file(paths["paired_self_audit"]),
                "status": paired_audit["status"],
            },
        ],
        outputs=[
            {
                "path": str(paths["compact_csv"].relative_to(REPO_ROOT)),
                "sha256": sha256_file(paths["compact_csv"]),
            },
            {
                "path": str(paths["compact_summary"].relative_to(REPO_ROOT)),
                "sha256": sha256_file(paths["compact_summary"]),
                "semantic_identity_sha256": compact_summary[
                    "semantic_identity_sha256"
                ],
            },
        ],
    )
    _write_once_or_identical(
        paths["compact_receipt"],
        _json_bytes(compact_receipt),
    )
    compact_audit = audit_compact_stage(
        protocol=protocol,
        paired=paired,
        paths=paths,
        receipt=compact_receipt,
        paired_self_audit=paired_audit,
        stage0_after=stage0_after_compact,
    )
    _write_once_or_identical(
        paths["compact_self_audit"],
        _json_bytes(compact_audit),
    )
    if compact_audit["status"] != "valid":
        raise TUStage1ResourceAnalysisError(
            "compact-storage self-audit failed"
        )

    return {
        "status": "complete",
        "first43": {
            "summary_identity_sha256": paired_summary[
                "semantic_identity_sha256"
            ],
            "receipt_identity_sha256": paired_receipt[
                "receipt_identity_sha256"
            ],
            "audit_identity_sha256": paired_audit["audit_identity_sha256"],
            "audit_status": paired_audit["status"],
        },
        "compact_storage": {
            "summary_identity_sha256": compact_summary[
                "semantic_identity_sha256"
            ],
            "receipt_identity_sha256": compact_receipt[
                "receipt_identity_sha256"
            ],
            "audit_identity_sha256": compact_audit["audit_identity_sha256"],
            "audit_status": compact_audit["status"],
        },
        "automatic_continuation_allowed": True,
        "exact_all_preprocessing_resumed": False,
        "training_executed": False,
        "cuda_invoked": False,
    }
