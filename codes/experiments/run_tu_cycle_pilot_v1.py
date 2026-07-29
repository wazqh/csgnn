from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.tu_cycle_pilot_v1 import (  # noqa: E402
    DEFAULT_PROTOCOL_PATH,
    REPO_ROOT,
    GraphInput,
    build_cycle_cache,
    deterministic_profile_indices,
    file_manifest,
    load_protocol,
    resolve_resource_limits,
    sha256_file,
    sha256_payload,
    summarize_complete_caches,
)


def _repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _load_dataset(protocol: dict[str, Any], dataset_name: str):
    from torch_geometric.datasets import TUDataset

    dataset_root = _repo_path(protocol["paths"]["dataset_root"])
    dataset = TUDataset(root=str(dataset_root), name=dataset_name)
    return dataset


def _structural_inventory(dataset) -> dict[str, Any]:
    rows: list[dict[str, int]] = []
    for graph_index in range(len(dataset)):
        data = dataset[graph_index]
        num_nodes = int(data.num_nodes)
        undirected_edges = {
            (min(int(u), int(v)), max(int(u), int(v)))
            for u, v in data.edge_index.t().tolist()
            if int(u) != int(v)
        }
        degrees = [0] * num_nodes
        for u, v in undirected_edges:
            degrees[u] += 1
            degrees[v] += 1
        denominator = num_nodes * (num_nodes - 1)
        density_parts_per_billion = (
            0
            if denominator == 0
            else (2 * len(undirected_edges) * 10**9) // denominator
        )
        rows.append(
            {
                "graph_index": graph_index,
                "num_nodes": num_nodes,
                "simple_undirected_edges": len(undirected_edges),
                "maximum_degree": max(degrees, default=0),
                "wedge_count": sum(
                    degree * (degree - 1) // 2 for degree in degrees
                ),
                "density_parts_per_billion": density_parts_per_billion,
            }
        )
    metric_names = (
        "num_nodes",
        "simple_undirected_edges",
        "maximum_degree",
        "wedge_count",
        "density_parts_per_billion",
    )
    extrema = {}
    for metric in metric_names:
        row = max(
            rows,
            key=lambda item: (int(item[metric]), -int(item["graph_index"])),
        )
        extrema[metric] = {
            "graph_index": int(row["graph_index"]),
            "value": int(row[metric]),
        }
    required = sorted(
        {int(item["graph_index"]) for item in extrema.values()}
    )
    return {
        "labels_read": False,
        "graph_count": len(rows),
        "per_graph_statistics_sha256": sha256_payload(rows),
        "extrema": extrema,
        "required_profile_indices": required,
    }


def _dataset_source_manifest(dataset) -> dict[str, Any]:
    import networkx as nx
    import torch
    import torch_geometric

    payload = file_manifest(dataset.root)
    payload["raw_file_collection_sha256"] = payload["collection_sha256"]
    payload.update(
        {
            "dataset_class": "torch_geometric.datasets.TUDataset",
            "dataset_name": dataset.name,
            "dataset_length": len(dataset),
            "torch_version": torch.__version__,
            "torch_geometric_version": torch_geometric.__version__,
            "networkx_version": nx.__version__,
            "python_version": sys.version,
            "structural_inventory": _structural_inventory(dataset),
        }
    )
    payload["collection_sha256"] = sha256_payload(
        {
            key: value
            for key, value in payload.items()
            if key not in {"root", "collection_sha256"}
        }
    )
    return payload


def _cache_root(
    protocol: dict[str, Any],
    *,
    scope: str,
    dataset: str,
    cycle_mode: str,
) -> Path:
    return (
        _repo_path(protocol["paths"]["cache_root"])
        / scope
        / dataset
        / cycle_mode
    )


def run_build(args: argparse.Namespace) -> int:
    protocol_path = Path(args.protocol)
    protocol = load_protocol(protocol_path)
    stage0 = protocol["stage0"]
    if args.dataset not in stage0["datasets"]:
        raise ValueError(f"dataset is outside protocol: {args.dataset}")
    if args.cycle_mode not in stage0["cycle_modes"]:
        raise ValueError(f"cycle mode is outside Stage 0 protocol: {args.cycle_mode}")
    dataset = _load_dataset(protocol, args.dataset)
    dataset_size = len(dataset)
    source_manifest = _dataset_source_manifest(dataset)
    if args.scope == "profile":
        selected = deterministic_profile_indices(
            dataset_size,
            min(int(stage0["profile_graph_count"]), dataset_size),
            int(stage0["profile_sample_seed"]),
            required_indices=source_manifest["structural_inventory"][
                "required_profile_indices"
            ],
        )
    else:
        selected = tuple(range(dataset_size))
    root = _cache_root(
        protocol,
        scope=args.scope,
        dataset=args.dataset,
        cycle_mode=args.cycle_mode,
    )
    limits = resolve_resource_limits(protocol, cache_parent=root.parent)

    def graph_loader(index: int) -> GraphInput:
        data = dataset[int(index)]
        return GraphInput(
            graph_index=int(index),
            num_nodes=int(data.num_nodes),
            edge_index=data.edge_index,
        )

    report = build_cycle_cache(
        dataset=args.dataset,
        dataset_size=dataset_size,
        selected_graph_indices=selected,
        graph_loader=graph_loader,
        dataset_source_manifest=source_manifest,
        cycle_mode=args.cycle_mode,
        max_cycle_length=int(stage0["max_cycle_length"]),
        scope=args.scope,
        cache_root=root,
        protocol_sha256=sha256_file(protocol_path),
        limits=limits,
        resume=bool(args.resume),
    )
    compact = {
        "status": report["status"],
        "dataset": args.dataset,
        "cycle_mode": args.cycle_mode,
        "scope": args.scope,
        "cache_root": root.relative_to(REPO_ROOT).as_posix(),
        "graphs_processed": report["graphs_processed"],
        "number_of_cycle_occurrences": report.get(
            "number_of_cycle_occurrences"
        ),
        "number_of_node_cycle_incidences": report.get(
            "number_of_node_cycle_incidences"
        ),
        "preprocessing_wall_time_seconds": report.get(
            "preprocessing_wall_time_seconds"
        ),
        "preprocessing_peak_rss_mb": report.get(
            "preprocessing_peak_rss_mb"
        ),
        "serialized_cache_size_mb": report.get("serialized_cache_size_mb"),
        "maximum_cycles_in_one_graph": report.get(
            "maximum_cycles_in_one_graph"
        ),
        "maximum_incidences_in_one_graph": report.get(
            "maximum_incidences_in_one_graph"
        ),
        "estimated_full": report.get("estimated_full"),
        "stop": report.get("stop"),
    }
    print(json.dumps(compact, sort_keys=True))
    return 0 if report["status"] == "complete" else 2


def run_summarize(args: argparse.Namespace) -> int:
    protocol = load_protocol(args.protocol)
    datasets = tuple(protocol["stage0"]["datasets"])
    cycle_modes = tuple(protocol["stage0"]["cycle_modes"])
    cache_roots = {
        (dataset, cycle_mode): _cache_root(
            protocol,
            scope=args.scope,
            dataset=dataset,
            cycle_mode=cycle_mode,
        )
        for dataset in datasets
        for cycle_mode in cycle_modes
    }
    result_root = _repo_path(protocol["paths"]["result_root"]) / args.scope
    summary = summarize_complete_caches(
        cache_roots=cache_roots,
        datasets=datasets,
        cycle_modes=cycle_modes,
        scope=args.scope,
        output_json=result_root / "cycle_profile_summary.json",
        output_csv=result_root / "cycle_profile_summary.csv",
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CPU-only IMDB chordless-vs-all cycle Stage 0 pilot"
    )
    parser.add_argument(
        "--protocol",
        default=str(DEFAULT_PROTOCOL_PATH),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--scope", choices=("profile", "full"), required=True)
    build.add_argument(
        "--dataset",
        choices=("IMDB-BINARY", "IMDB-MULTI"),
        required=True,
    )
    build.add_argument(
        "--cycle-mode",
        choices=("chordless", "all"),
        required=True,
    )
    build.add_argument("--resume", action="store_true")
    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--scope", choices=("profile", "full"), required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "build":
        return run_build(args)
    if args.command == "summarize":
        return run_summarize(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
