from __future__ import annotations

import hashlib
import json
import math
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence


PRESENTATION_ALIASES = {
    "base_gine": "Base GINE",
    "hop_gine_geodesic": "CSGNN-P",
    "cc_witness_gine": "CSGNN-C",
    "full_csgnn_geodesic_cc": "CSGNN-Full",
    "parameter_matched_base_gine": "Parameter-Matched Base",
}


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def quantile_summary(values: Iterable[int | float]) -> dict[str, int | float]:
    data = sorted(float(value) for value in values)
    if not data:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}

    def q(prob: float) -> float:
        if len(data) == 1:
            return data[0]
        index = min(len(data) - 1, max(0, math.ceil(prob * len(data)) - 1))
        return data[index]

    return {"mean": mean(data), "median": median(data), "p90": q(0.90), "p95": q(0.95), "p99": q(0.99), "max": data[-1]}


def validate_complete_graph_records(records: Sequence[Mapping[str, Any]], split: str = "train") -> bool:
    incomplete = [record for record in records if record.get("split") == split and record.get("state") != "complete"]
    if incomplete:
        raise ValueError(f"{split} selection blocked by incomplete graph records: {len(incomplete)}")
    return True


def _hop_counts(record: Mapping[str, Any]) -> dict[int, int]:
    raw = record.get("hop_pair_count_by_level", {})
    if isinstance(raw, str):
        raw = json.loads(raw)
    return {int(k): int(v) for k, v in dict(raw).items()}


def compute_path_coverage(records: Sequence[Mapping[str, Any]], K_candidates: Sequence[int], K_max: int, split: str = "train") -> list[dict[str, Any]]:
    selected = [record for record in records if record.get("split") == split and record.get("state") == "complete"]
    denominator = sum(sum(_hop_counts(record).get(level, 0) for level in range(2, int(K_max) + 1)) for record in selected)
    rows: list[dict[str, Any]] = []
    previous = 0.0
    for K in K_candidates:
        numerator = sum(sum(_hop_counts(record).get(level, 0) for level in range(2, int(K) + 1)) for record in selected)
        coverage = 1.0 if denominator == 0 else numerator / denominator
        rows.append(
            {
                "split": split,
                "K": int(K),
                "cumulative_hop_pair_count_K": int(numerator),
                "denominator_Kmax": int(denominator),
                "path_endpoint_coverage": coverage,
                "incremental_path_coverage": coverage if int(K) == int(K_candidates[0]) else coverage - previous,
                "status": "no_long_range_pairs" if denominator == 0 else "ok",
            }
        )
        previous = coverage
    return rows


def select_K(path_rows: Sequence[Mapping[str, Any]], K_candidates: Sequence[int] = (2, 3, 4), threshold: float = 0.05) -> dict[str, Any]:
    by_k = {int(row["K"]): row for row in path_rows}
    if float(by_k[3]["incremental_path_coverage"]) < threshold:
        selected = 2
        reason = "incremental coverage from K=2 to K=3 is below 0.05"
        next_inc = float(by_k[3]["incremental_path_coverage"])
    elif float(by_k[4]["incremental_path_coverage"]) < threshold:
        selected = 3
        reason = "incremental coverage from K=3 to K=4 is below 0.05"
        next_inc = float(by_k[4]["incremental_path_coverage"])
    else:
        selected = 4
        reason = "both incremental path coverages meet the 0.05 threshold"
        next_inc = 0.0
    if selected not in set(int(k) for k in K_candidates):
        raise ValueError("selected K is outside the candidate list")
    return {
        "selected_K": selected,
        "selection_reason": reason,
        "coverage_at_selected_K": float(by_k[selected]["path_endpoint_coverage"]),
        "next_incremental_coverage": next_inc,
        "selection_split": "train",
    }


def _cycle_counts(record: Mapping[str, Any]) -> dict[int, int]:
    raw = record.get("cycle_count_by_length", {})
    if isinstance(raw, str):
        raw = json.loads(raw)
    return {int(k): int(v) for k, v in dict(raw).items()}


def compute_cycle_coverage(records: Sequence[Mapping[str, Any]], R_candidates: Sequence[int], R_max: int, split: str = "train") -> list[dict[str, Any]]:
    selected = [record for record in records if record.get("split") == split and record.get("state") == "complete"]
    denominator = sum(sum(length * count for length, count in _cycle_counts(record).items() if 3 <= length <= int(R_max)) for record in selected)
    rows: list[dict[str, Any]] = []
    for R in R_candidates:
        numerator = sum(sum(length * count for length, count in _cycle_counts(record).items() if 3 <= length <= int(R)) for record in selected)
        coverage = 1.0 if denominator == 0 else numerator / denominator
        zero_cycle_graphs = sum(1 for record in selected if sum(count for length, count in _cycle_counts(record).items() if 3 <= length <= int(R)) == 0)
        rows.append(
            {
                "split": split,
                "R": int(R),
                "cumulative_cycle_incidences_R": int(numerator),
                "denominator_Rmax": int(denominator),
                "cycle_incidence_coverage": coverage,
                "zero_cycle_graph_count": zero_cycle_graphs,
                "zero_cycle_graph_fraction": 0.0 if not selected else zero_cycle_graphs / len(selected),
                "status": "no_cycles_in_candidate_range" if denominator == 0 else "ok",
            }
        )
    return rows


def select_R(
    cycle_rows: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    *,
    R_candidates: Sequence[int] = (4, 5, 6, 8, 10),
    coverage_threshold: float = 0.95,
    max_cycles_budget: int = 10000,
    max_incidence_budget: int = 100000,
) -> dict[str, Any]:
    complete_train = [record for record in records if record.get("split") == "train" and record.get("state") == "complete"]
    validate_complete_graph_records(records, "train")
    cycle_p99 = quantile_summary(record.get("num_cycles", 0) for record in complete_train)["p99"]
    incidence_p99 = quantile_summary(record.get("num_raw_cycle_node_incidences", 0) for record in complete_train)["p99"]
    if cycle_p99 >= max_cycles_budget:
        raise ValueError("p99 cycle count violates V4 hard max_cycles budget")
    if incidence_p99 >= max_incidence_budget:
        raise ValueError("p99 raw incidence count violates V4 hard incidence budget")
    rows = {int(row["R"]): row for row in cycle_rows}
    selected = None
    for R in R_candidates:
        if float(rows[int(R)]["cycle_incidence_coverage"]) >= coverage_threshold:
            selected = int(R)
            status = "coverage_threshold_met"
            reason = "smallest R meeting 0.95 train cycle-incidence coverage"
            break
    if selected is None:
        selected = int(max(R_candidates))
        status = "max_candidate_required"
        reason = "no smaller R met 0.95 train cycle-incidence coverage"
    coverage = float(rows[selected]["cycle_incidence_coverage"])
    return {
        "selected_R": selected,
        "selection_reason": reason,
        "selection_status": status,
        "coverage_at_selected_R": coverage,
        "uncovered_incidence_fraction": max(0.0, 1.0 - coverage),
        "zero_cycle_graph_fraction": float(rows[selected]["zero_cycle_graph_fraction"]),
        "budget_headroom": {
            "max_cycles_p99_headroom": max_cycles_budget - cycle_p99,
            "max_raw_cycle_node_incidences_p99_headroom": max_incidence_budget - incidence_p99,
        },
        "selection_split": "train",
    }


def canonical_selection_record(payload: Mapping[str, Any]) -> dict[str, Any]:
    keep = {
        "dataset_id",
        "dataset_source_digest",
        "selection_split",
        "selected_K",
        "selected_R",
        "path_coverage_definition",
        "cycle_coverage_definition",
        "K_selection_rule",
        "R_selection_rule",
        "train_path_coverage",
        "train_cycle_coverage",
        "candidate_K",
        "candidate_R",
        "compiler_id",
        "compiler_version",
        "artifact_schema_version",
        "labels_accessed",
        "metrics_accessed",
    }
    return {key: payload[key] for key in sorted(keep) if key in payload}


def selection_record_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(canonical_selection_record(payload)).encode("utf-8")).hexdigest()
