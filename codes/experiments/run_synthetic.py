from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch_geometric.loader import DataLoader

REPO_CODES = Path(__file__).resolve().parents[1]
SYNTHETIC_ROOT = REPO_CODES / "synthetic"
sys.path.insert(0, str(REPO_CODES))
sys.path.insert(0, str(SYNTHETIC_ROOT))

from csgnn.experiment_harness import ensure_dirs, select_device, set_seed
from csgnn.experiment_io import RUN_FIELDS, standard_run_row, write_csv
from csgnn.experiment_timing import peak_gpu_mem_mb
from dataset.EXP import EXP
from dataset.SR25 import SR25
from networks.model import CSGNN
from utils.dataset import CSDataset


SYNTHETIC_FIELDS = [
    "dataset",
    "dataset_name",
    "model",
    "seed",
    "k",
    "radius",
    "threshold",
    "num_graphs",
    "num_pairs",
    "num_indistinguishable_pairs",
    "failure_rate",
    "runtime_sec",
    "run_status",
    "error",
]

SYNTHETIC_SUMMARY_FIELDS = [
    "dataset",
    "dataset_name",
    "model",
    "k",
    "radius",
    "threshold",
    "num_runs",
    "mean_failure_rate",
    "std_failure_rate",
    "mean_indistinguishable_pairs",
    "std_indistinguishable_pairs",
    "mean_runtime_sec",
    "std_runtime_sec",
]

SR_NAMES = {
    "GRAPH8C": "graph8c.g6",
    "SR25": "sr251256.g6",
    "SR": "sr251256.g6",
}


def _slug(value: str | int | float | None) -> str:
    text = "none" if value is None else str(value)
    return text.replace("/", "-").replace(" ", "_").replace(".", "p")


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    for idx in range(1, 1000):
        candidate = path.with_name(f"{stem}_run{idx}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate non-overwriting result path for {path}")


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _dataset_key(args: argparse.Namespace) -> str:
    if args.dataset in {"GRAPH8C", "SR"}:
        return "SR25"
    return args.dataset


def _dataset_name(args: argparse.Namespace) -> str:
    if args.sr_name:
        return args.sr_name
    if args.dataset_name:
        return args.dataset_name
    if args.dataset in SR_NAMES:
        return SR_NAMES[args.dataset]
    return "EXP"


def _graph_limit(args: argparse.Namespace) -> int | None:
    if args.limit_graphs is not None:
        return args.limit_graphs
    if args.limit_pairs is not None:
        return max(2, args.limit_pairs * 2)
    return None


def _build_dataset(args: argparse.Namespace, device: torch.device):
    dataset_key = _dataset_key(args)
    config_path = SYNTHETIC_ROOT / "configs" / f"{dataset_key}_config.json"
    config = _load_json(config_path)
    dataset_config = dict(config["cycles"]["dataset_config"])

    dataset_config["cutoff"] = args.radius
    dataset_config["limit_graphs"] = _graph_limit(args)

    if dataset_key == "EXP":
        return _build_exp_dataset(args, dataset_config)

    dataset_config["root"] = str(SYNTHETIC_ROOT / "data" / "SR25") + "/"
    dataset_config["dataset_name"] = _dataset_name(args)
    dataset_config["device"] = str(device)
    dataset_config["task"] = "iso"
    return SR25(**dataset_config)


class _EXPWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset: CSDataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        return self.dataset[idx]


def _build_exp_dataset(args: argparse.Namespace, dataset_config: dict) -> _EXPWrapper:
    raw_path = SYNTHETIC_ROOT / "data" / "EXP" / "EXP.txt"
    graph_limit = _graph_limit(args)
    graphs = []
    labels = []
    features = []
    with raw_path.open("r", encoding="utf-8") as handle:
        num_graphs = int(handle.readline().strip().split(" ")[0])
        if graph_limit is not None:
            num_graphs = min(num_graphs, int(graph_limit))
        for _ in range(num_graphs):
            graph_meta = handle.readline().strip().split(" ")
            if not graph_meta or not graph_meta[0]:
                continue
            num_vertex = int(graph_meta[0])
            adjacency = np.zeros(shape=(num_vertex, num_vertex))
            features.append(np.ones((num_vertex, 1)))
            labels.append(float(graph_meta[1]))
            for row_idx in range(num_vertex):
                vertex = handle.readline().strip().split(" ")
                for col in range(2, len(vertex)):
                    adjacency[row_idx, int(vertex[col])] = 1.0
            graphs.append(nx.from_numpy_array(adjacency))
    dataset = CSDataset(
        graphs,
        features,
        labels,
        cutoff=dataset_config["cutoff"],
        task="iso",
    )
    return _EXPWrapper(dataset)


def _build_model(args: argparse.Namespace, device: torch.device) -> CSGNN:
    return CSGNN(
        input_dim=1,
        hidden_dim=16,
        cutoff=args.k,
        n_classes=1,
        dropout=0.0,
        residuals=not args.identity_aggregation,
        l2_norm=True,
        predict=False,
        device=device,
    ).to(device)


def _count_pairs(embeddings: torch.Tensor, threshold: float) -> tuple[int, int, float]:
    if embeddings.shape[0] < 2:
        return 0, 0, 0.0
    distances = torch.pdist(embeddings.to(torch.float64), p=2)
    num_pairs = int(distances.numel())
    num_bad = int((distances < threshold).sum().item())
    failure_rate = num_bad / num_pairs if num_pairs else 0.0
    return num_pairs, num_bad, failure_rate


def _evaluate_seed(args: argparse.Namespace, dataset, device: torch.device, seed: int) -> dict:
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_default_dtype(torch.float64)
    start = time.perf_counter()
    model = _build_model(args, device)
    model.reset_parameters()
    model.eval()

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    embeddings = []
    with torch.no_grad():
        for data in loader:
            output = model(data.to(device))
            embeddings.append(output.detach().cpu())
    if not embeddings:
        raise RuntimeError("Synthetic dataset is empty after applying smoke/debug limits")
    embedding_matrix = torch.cat(embeddings, dim=0)
    num_pairs, num_bad, failure_rate = _count_pairs(embedding_matrix, args.threshold)
    runtime_sec = time.perf_counter() - start
    return {
        "num_graphs": len(dataset),
        "num_pairs": num_pairs,
        "num_indistinguishable_pairs": num_bad,
        "failure_rate": failure_rate,
        "runtime_sec": runtime_sec,
        "peak_gpu_mem_mb": peak_gpu_mem_mb(device),
    }


def _mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else math.nan


def _std(values: list[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) > 1 else 0.0


def _write_outputs(args: argparse.Namespace, rows: list[dict], shared_rows: list[dict]) -> list[Path]:
    tag = "smoke" if args.smoke else "full"
    dataset_name = _dataset_name(args)
    stem = "_".join(
        [
            _slug(args.dataset),
            _slug(dataset_name),
            _slug(args.model),
            f"k{args.k}",
            f"radius{args.radius}",
            "seeds" + "-".join(str(seed) for seed in args.seeds),
            tag,
        ]
    )
    save_dir = Path(args.save_dir)
    shared_path = _unique_path(save_dir / f"{stem}_shared.csv")
    specific_path = _unique_path(save_dir / f"{stem}_synthetic.csv")
    summary_path = _unique_path(save_dir / f"{stem}_summary.csv")

    summary = {
        "dataset": args.dataset,
        "dataset_name": dataset_name,
        "model": args.model,
        "k": args.k,
        "radius": args.radius,
        "threshold": args.threshold,
        "num_runs": len(rows),
        "mean_failure_rate": _mean([float(row["failure_rate"]) for row in rows if row["run_status"] == "ok"]),
        "std_failure_rate": _std([float(row["failure_rate"]) for row in rows if row["run_status"] == "ok"]),
        "mean_indistinguishable_pairs": _mean([float(row["num_indistinguishable_pairs"]) for row in rows if row["run_status"] == "ok"]),
        "std_indistinguishable_pairs": _std([float(row["num_indistinguishable_pairs"]) for row in rows if row["run_status"] == "ok"]),
        "mean_runtime_sec": _mean([float(row["runtime_sec"]) for row in rows if row["run_status"] == "ok"]),
        "std_runtime_sec": _std([float(row["runtime_sec"]) for row in rows if row["run_status"] == "ok"]),
    }

    print(f"Writing shared CSV: {shared_path}")
    print(f"Writing synthetic CSV: {specific_path}")
    print(f"Writing summary CSV: {summary_path}")
    write_csv(shared_path, RUN_FIELDS, shared_rows)
    write_csv(specific_path, SYNTHETIC_FIELDS, rows)
    write_csv(summary_path, SYNTHETIC_SUMMARY_FIELDS, [summary])
    return [shared_path, specific_path, summary_path]


def _log(log_lines: list[str], message: str) -> None:
    print(message)
    log_lines.append(message)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic isomorphism runner for GRAPH8C/EXP/SR families.")
    parser.add_argument("--dataset", choices=["GRAPH8C", "EXP", "SR", "SR25"], required=True)
    parser.add_argument("--dataset_name", default=None)
    parser.add_argument("--sr_name", default=None)
    parser.add_argument("--model", choices=["CSGNN"], default="CSGNN")
    parser.add_argument("--threshold", type=float, default=1e-5)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--radius", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--limit_pairs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--untrained", action="store_true", default=True)
    parser.add_argument("--identity_aggregation", action="store_true")
    args = parser.parse_args()

    ensure_dirs(args)
    device = select_device(args.device)
    log_lines: list[str] = []
    dataset_name = _dataset_name(args)
    _log(log_lines, f"dataset={args.dataset} dataset_name={dataset_name} model={args.model}")
    _log(log_lines, f"k={args.k} radius={args.radius} threshold={args.threshold} seeds={args.seeds}")
    _log(log_lines, "mode=smoke" if args.smoke else "mode=full")
    _log(log_lines, f"untrained_model={args.untrained} identity_aggregation={args.identity_aggregation}")

    load_start = time.perf_counter()
    dataset = _build_dataset(args, device)
    preprocess_time_sec = sum(float(getattr(data, "preprocess_time", 0.0)) for data in getattr(dataset.dataset, "datalist", []))
    load_time_sec = time.perf_counter() - load_start
    _log(log_lines, f"loaded_graphs={len(dataset)} load_time_sec={load_time_sec:.6f} preprocess_time_sec={preprocess_time_sec:.6f}")

    rows: list[dict] = []
    shared_rows: list[dict] = []
    for seed in args.seeds:
        error = ""
        status = "ok"
        try:
            result = _evaluate_seed(args, dataset, device, seed)
        except Exception as exc:  # noqa: BLE001 - failures are reported in CSV.
            status = "failed"
            error = str(exc)
            result = {
                "num_graphs": len(dataset),
                "num_pairs": 0,
                "num_indistinguishable_pairs": 0,
                "failure_rate": math.nan,
                "runtime_sec": 0.0,
                "peak_gpu_mem_mb": peak_gpu_mem_mb(device),
            }
        _log(
            log_lines,
            "seed={seed} status={status} graphs={num_graphs} pairs={num_pairs} "
            "indistinguishable={bad} failure_rate={rate} runtime_sec={runtime:.6f} peak_gpu_mem_mb={mem:.3f}".format(
                seed=seed,
                status=status,
                num_graphs=result["num_graphs"],
                num_pairs=result["num_pairs"],
                bad=result["num_indistinguishable_pairs"],
                rate=result["failure_rate"],
                runtime=result["runtime_sec"],
                mem=result["peak_gpu_mem_mb"],
            ),
        )
        rows.append(
            {
                "dataset": args.dataset,
                "dataset_name": dataset_name,
                "model": args.model,
                "seed": seed,
                "k": args.k,
                "radius": args.radius,
                "threshold": args.threshold,
                "num_graphs": result["num_graphs"],
                "num_pairs": result["num_pairs"],
                "num_indistinguishable_pairs": result["num_indistinguishable_pairs"],
                "failure_rate": result["failure_rate"],
                "runtime_sec": result["runtime_sec"],
                "run_status": status,
                "error": error,
            }
        )
        for metric, value in (
            ("failure_rate", result["failure_rate"]),
            ("num_indistinguishable_pairs", result["num_indistinguishable_pairs"]),
            ("runtime_sec", result["runtime_sec"]),
        ):
            shared_rows.append(
                standard_run_row(
                    dataset=args.dataset,
                    task_family="synthetic_isomorphism",
                    model=args.model,
                    backbone=args.model,
                    variant="untrained_identity" if args.identity_aggregation else "untrained",
                    seed=seed,
                    fold="",
                    split=dataset_name,
                    metric=metric,
                    value=value,
                    best_epoch="",
                    num_params="",
                    epochs=0,
                    batch_size=1,
                    lr="",
                    k=args.k,
                    use_chordless_encoding=True,
                    use_cp=True,
                    use_cc=True,
                    use_lstm=True,
                    use_residual=not args.identity_aggregation,
                    preprocess_time_sec=preprocess_time_sec,
                    train_time_sec=0.0,
                    eval_time_sec=result["runtime_sec"],
                    total_time_sec=load_time_sec + result["runtime_sec"],
                    peak_gpu_mem_mb=result["peak_gpu_mem_mb"],
                    cache_hit=0,
                    cache_miss=result["num_graphs"],
                    run_status=status,
                    error=error,
                )
            )

    output_paths = _write_outputs(args, rows, shared_rows)
    log_path = _unique_path(Path(args.log_dir) / (Path(output_paths[1]).stem + ".log"))
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"Writing log: {log_path}")


if __name__ == "__main__":
    main()
