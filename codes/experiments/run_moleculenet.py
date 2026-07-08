from __future__ import annotations

import argparse
import csv
import contextlib
import io
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, GINConv, global_mean_pool

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.preprocessing import DEFAULT_PATH_ENUM_BACKEND, load_or_preprocess_graph


DATASETS = ["BACE", "BBBP", "TOX21"]
MODELS = ["GCN", "GAT", "GIN"]
FIELDS = [
    "dataset",
    "model",
    "use_chordless_encoding",
    "use_cp",
    "use_cc",
    "k",
    "seed",
    "split",
    "metric",
    "value",
    "best_epoch",
    "num_params",
    "train_time_sec",
    "total_time_sec",
    "peak_gpu_mem_mb",
]
SUMMARY_FIELDS = [
    "dataset",
    "model",
    "use_chordless_encoding",
    "use_cp",
    "use_cc",
    "k",
    "split",
    "metric",
    "mean",
    "std",
    "num_seeds",
]
PILOT_FIELDS = [
    "dataset",
    "split_type",
    "seed",
    "num_graphs",
    "num_tasks",
    "num_train",
    "num_valid",
    "num_test",
    "node_feat_dim",
    "edge_feat_dim",
    "node_feat_dim_after",
    "avg_nodes",
    "min_nodes",
    "max_nodes",
    "avg_edges",
    "min_edges",
    "max_edges",
    "num_invalid_or_skipped_molecules",
    "smiles_available",
    "num_missing_labels",
    "num_positive_labels",
    "num_negative_labels",
    "undefined_roc_auc_tasks",
    "original_edge_index_preserved",
    "avg_cp_feature",
    "avg_cc_feature",
    "chordless_preprocess_failed_graphs",
    "use_chordless_encoding",
    "use_cp",
    "use_cc",
    "k",
]
PILOT_LABEL_FIELDS = PILOT_FIELDS + ["task_idx"]
_MURCKO_SCAFFOLD = None
_MURCKO_CHECKED = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def peak_gpu_mem_mb(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))


def num_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    mode = "a"
    if exists:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            existing_header = next(reader, [])
        if existing_header != fieldnames:
            mode = "w"
            exists = False
    with path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def graph_from_data(data) -> "nx.Graph":
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(int(data.num_nodes)))
    graph.add_edges_from((int(src), int(dst)) for src, dst in data.edge_index.t().tolist())
    return graph


def chordless_node_features(data, payload: dict, use_cp: bool, use_cc: bool, k: int) -> tuple[torch.Tensor, float, float]:
    features = []
    num_nodes = int(data.num_nodes)
    cp_mean = 0.0
    cc_mean = 0.0
    if use_cp:
        cp_counts = torch.zeros((num_nodes, k), dtype=torch.float)
        for hop in range(1, k + 1):
            edge_index = payload["cp_edges_by_hop"].get(hop)
            if edge_index is None or edge_index.numel() == 0:
                continue
            dst = edge_index[1].long()
            cp_counts[:, hop - 1].index_add_(0, dst, torch.ones(dst.numel(), dtype=torch.float))
        cp_features = torch.log1p(cp_counts)
        cp_mean = float(cp_features.mean().item()) if cp_features.numel() else 0.0
        features.append(cp_features)

    if use_cc:
        cc_counts = torch.zeros((num_nodes, 1), dtype=torch.float)
        cc_membership = payload["cc_membership"]
        if cc_membership.numel() > 0:
            dst = cc_membership[1].long()
            cc_counts[:, 0].index_add_(0, dst, torch.ones(dst.numel(), dtype=torch.float))
        cc_features = torch.log1p(cc_counts)
        cc_mean = float(cc_features.mean().item()) if cc_features.numel() else 0.0
        features.append(cc_features)

    if not features:
        return torch.empty((num_nodes, 0), dtype=torch.float), cp_mean, cc_mean
    return torch.cat(features, dim=-1), cp_mean, cc_mean


def maybe_add_chordless_features(dataset, args: argparse.Namespace):
    if not args.use_chordless_encoding:
        return dataset
    if not args.use_cp and not args.use_cc:
        print("Warning: --use_chordless_encoding set but both --use_cp and --use_cc are false; features unchanged.")
        return dataset

    cache_root = Path(args.cache_dir) / "chordless"
    stats_root = Path(args.save_dir) / "preprocess_stats"
    augmented = []
    preserved = True
    for idx, data in enumerate(dataset):
        original_edge_index = data.edge_index.clone()
        failed = False
        try:
            payload = load_or_preprocess_graph(
                graph_from_data(data),
                dataset=args.dataset,
                graph_id=str(idx),
                k=args.k,
                cache_root=cache_root,
                stats_root=stats_root,
                use_cp=args.use_cp,
                use_cc=args.use_cc,
                path_enum_backend=args.path_enum_backend,
            )
            structural_x, cp_mean, cc_mean = chordless_node_features(data, payload, args.use_cp, args.use_cc, args.k)
        except Exception as exc:
            failed = True
            print(f"Warning: chordless preprocessing failed for {args.dataset} graph {idx}: {exc}")
            extra_dim = (args.k if args.use_cp else 0) + (1 if args.use_cc else 0)
            structural_x = torch.zeros((int(data.num_nodes), extra_dim), dtype=torch.float)
            cp_mean = 0.0
            cc_mean = 0.0
        data = data.clone()
        if structural_x.numel() > 0:
            data.x = torch.cat([data.x.float(), structural_x], dim=-1)
        else:
            data.x = data.x.float()
        data.csgnn_cp_feature_mean = cp_mean
        data.csgnn_cc_feature_mean = cc_mean
        data.chordless_preprocess_failed = failed
        preserved = preserved and torch.equal(data.edge_index.cpu(), original_edge_index.cpu())
        augmented.append(data)
    print(f"Original edge_index preserved after chordless feature augmentation: {preserved}")
    return augmented


def get_targets(data) -> torch.Tensor:
    y = data.y.float()
    if y.dim() == 1:
        y = y.view(1, -1)
    valid = ~torch.isnan(y)
    if bool(valid.any()) and float(y[valid].min()) < 0:
        y = torch.where(valid, (y + 1.0) / 2.0, y)
    return y


def masked_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    mask = ~torch.isnan(targets)
    if not mask.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[mask], targets[mask])


def roc_auc(logits: torch.Tensor, targets: torch.Tensor) -> float:
    targets = targets.detach().cpu()
    scores = logits.detach().cpu()
    task_scores: list[float] = []
    for task in range(targets.size(1)):
        mask = ~torch.isnan(targets[:, task])
        if int(mask.sum()) == 0:
            continue
        labels = targets[mask, task].numpy()
        if len(np.unique(labels)) < 2:
            continue
        task_scores.append(float(roc_auc_score(labels, scores[mask, task].numpy())))
    return float(np.mean(task_scores)) if task_scores else float("nan")


def labels_have_auc_support(dataset: MoleculeNet, indices: list[int]) -> bool:
    if not indices:
        return False
    targets = torch.cat([get_targets(dataset[idx]) for idx in indices], dim=0)
    for task in range(targets.size(1)):
        mask = ~torch.isnan(targets[:, task])
        if int(mask.sum()) == 0:
            continue
        labels = targets[mask, task]
        if labels.unique().numel() >= 2:
            return True
    return False


def undefined_roc_auc_tasks(dataset, indices: list[int]) -> list[int]:
    if not indices:
        return list(range(get_targets(dataset[0]).size(1)))
    targets = torch.cat([get_targets(dataset[idx]) for idx in indices], dim=0)
    undefined = []
    for task in range(targets.size(1)):
        mask = ~torch.isnan(targets[:, task])
        if int(mask.sum()) == 0 or targets[mask, task].unique().numel() < 2:
            undefined.append(task)
    return undefined


def murcko_scaffold_func():
    global _MURCKO_CHECKED, _MURCKO_SCAFFOLD
    if _MURCKO_CHECKED:
        return _MURCKO_SCAFFOLD
    _MURCKO_CHECKED = True
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            from rdkit import Chem
            from rdkit.Chem.Scaffolds import MurckoScaffold
    except (AttributeError, ImportError, ModuleNotFoundError) as exc:
        print(f"Warning: RDKit Murcko scaffold unavailable ({exc}); falling back to deterministic random split.")
        return None

    def _scaffold(smiles: str) -> str:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)

    _MURCKO_SCAFFOLD = _scaffold
    return _MURCKO_SCAFFOLD


def dataset_smiles(dataset: MoleculeNet) -> list[str]:
    if hasattr(dataset, "smiles"):
        smiles = list(getattr(dataset, "smiles"))
        if len(smiles) == len(dataset):
            return smiles
    smiles = []
    for data in dataset:
        value = getattr(data, "smiles", None)
        if value is None:
            raise SystemExit("Scaffold split needs SMILES strings, but this MoleculeNet object does not expose them.")
        smiles.append(value)
    return smiles


def random_split_indices(n: int, seed: int, offset: int = 0) -> tuple[list[int], list[int], list[int]]:
    rng = random.Random(seed)
    for _ in range(offset):
        rng.random()
    indices = list(range(n))
    rng.shuffle(indices)
    train_cut = int(0.8 * n)
    val_cut = int(0.9 * n)
    return indices[:train_cut], indices[train_cut:val_cut], indices[val_cut:]


def scaffold_split_indices(dataset) -> tuple[list[int], list[int], list[int]]:
    scaffold_func = murcko_scaffold_func()
    if scaffold_func is None:
        raise SystemExit("Scaffold split is unavailable because RDKit Murcko scaffold generation failed.")
    scaffold_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, smiles in enumerate(dataset_smiles(dataset)):
        scaffold_to_indices[scaffold_func(smiles)].append(idx)
    scaffold_sets = sorted(scaffold_to_indices.values(), key=lambda item: (len(item), item[0]), reverse=True)
    indices = [idx for group in scaffold_sets for idx in group]
    train_cut = int(0.8 * len(dataset))
    val_cut = int(0.9 * len(dataset))
    return indices[:train_cut], indices[train_cut:val_cut], indices[val_cut:]


def split_indices(
    dataset: MoleculeNet,
    split: str,
    seed: int,
    allow_smoke_fallback: bool,
) -> tuple[list[int], list[int], list[int]]:
    n = len(dataset)

    def has_valid_eval(split_tuple: tuple[list[int], list[int], list[int]]) -> bool:
        return labels_have_auc_support(dataset, split_tuple[1]) and labels_have_auc_support(dataset, split_tuple[2])

    if split == "random":
        split_tuple = random_split_indices(n, seed)
        if has_valid_eval(split_tuple) or allow_smoke_fallback:
            return split_tuple
        raise SystemExit("ROC-AUC is undefined for the random split. Use --smoke/--limit_graphs only for tiny fallback runs.")

    try:
        split_tuple = scaffold_split_indices(dataset)
    except SystemExit:
        if allow_smoke_fallback:
            print("Warning: scaffold split unavailable; using deterministic random smoke split.")
            return random_split_indices(n, seed)
        raise

    if split == "scaffold":
        if has_valid_eval(split_tuple):
            return split_tuple
        if not allow_smoke_fallback:
            raise SystemExit("ROC-AUC is undefined for this scaffold split. Use --smoke/--limit_graphs only for tiny fallback runs.")

    for offset in range(20):
        split_tuple = random_split_indices(n, seed, offset)
        if has_valid_eval(split_tuple):
            print("Warning: tiny split had undefined ROC-AUC; using deterministic random smoke split.")
            return split_tuple
    return random_split_indices(n, seed)


def select_examples(dataset, indices: list[int]):
    return [dataset[idx] for idx in indices]


def raw_csv_row_count(dataset: MoleculeNet) -> int | None:
    for raw_path in getattr(dataset, "raw_paths", []):
        path = Path(raw_path)
        if path.suffix.lower() != ".csv" or not path.exists():
            continue
        with path.open("r", newline="", encoding="utf-8") as handle:
            return sum(1 for _ in csv.DictReader(handle))
    return None


def label_counts(dataset, indices: list[int] | None = None, task_idx: int | None = None) -> tuple[int, int, int]:
    if indices is None:
        indices = list(range(len(dataset)))
    targets = torch.cat([get_targets(dataset[idx]) for idx in indices], dim=0)
    if task_idx is not None:
        targets = targets[:, task_idx:task_idx + 1]
    valid = ~torch.isnan(targets)
    missing = int((~valid).sum().item())
    positive = int((targets[valid] > 0.5).sum().item()) if bool(valid.any()) else 0
    negative = int((targets[valid] <= 0.5).sum().item()) if bool(valid.any()) else 0
    return missing, positive, negative


def format_undefined_by_split(dataset, split_tuple: tuple[list[int], list[int], list[int]]) -> str:
    parts = []
    for name, indices in zip(("train", "valid", "test"), split_tuple):
        undefined = undefined_roc_auc_tasks(dataset, indices)
        if undefined:
            parts.append(f"{name}:{'|'.join(str(task) for task in undefined)}")
    return ";".join(parts)


def pilot_common_row(
    args: argparse.Namespace,
    dataset,
    split_type: str,
    seed: int,
    split_tuple: tuple[list[int], list[int], list[int]],
    raw_count: int | None,
    original_edge_index_preserved: bool,
    node_feat_dim_before: int,
    task_idx: int | None = None,
) -> dict:
    num_nodes = [int(data.num_nodes) for data in dataset]
    num_edges = [int(data.edge_index.size(1)) for data in dataset]
    missing, positive, negative = label_counts(dataset, task_idx=task_idx)
    edge_feat_dim = 0
    if len(dataset) and hasattr(dataset[0], "edge_attr") and dataset[0].edge_attr is not None:
        edge_feat_dim = int(dataset[0].edge_attr.size(-1))
    train_idx, valid_idx, test_idx = split_tuple
    cp_feature_means = [float(getattr(data, "csgnn_cp_feature_mean", 0.0)) for data in dataset]
    cc_feature_means = [float(getattr(data, "csgnn_cc_feature_mean", 0.0)) for data in dataset]
    failed_graphs = sum(int(bool(getattr(data, "chordless_preprocess_failed", False))) for data in dataset)
    return {
        "dataset": args.dataset,
        "split_type": split_type,
        "seed": seed,
        "num_graphs": len(dataset),
        "num_tasks": get_targets(dataset[0]).size(1),
        "num_train": len(train_idx),
        "num_valid": len(valid_idx),
        "num_test": len(test_idx),
        "node_feat_dim": node_feat_dim_before,
        "edge_feat_dim": edge_feat_dim,
        "node_feat_dim_after": int(dataset[0].x.size(-1)),
        "avg_nodes": f"{float(np.mean(num_nodes)):.6f}",
        "min_nodes": min(num_nodes),
        "max_nodes": max(num_nodes),
        "avg_edges": f"{float(np.mean(num_edges)):.6f}",
        "min_edges": min(num_edges),
        "max_edges": max(num_edges),
        "num_invalid_or_skipped_molecules": "" if raw_count is None else max(0, raw_count - len(dataset)),
        "smiles_available": all(hasattr(data, "smiles") for data in dataset),
        "num_missing_labels": missing,
        "num_positive_labels": positive,
        "num_negative_labels": negative,
        "undefined_roc_auc_tasks": format_undefined_by_split(dataset, split_tuple),
        "original_edge_index_preserved": original_edge_index_preserved,
        "avg_cp_feature": f"{float(np.mean(cp_feature_means)):.6f}",
        "avg_cc_feature": f"{float(np.mean(cc_feature_means)):.6f}",
        "chordless_preprocess_failed_graphs": failed_graphs,
        "use_chordless_encoding": args.use_chordless_encoding,
        "use_cp": args.use_cp,
        "use_cc": args.use_cc,
        "k": args.k,
    }


def pilot_split_tuple(dataset, split_type: str, seed: int) -> tuple[list[int], list[int], list[int]]:
    if split_type == "random":
        return random_split_indices(len(dataset), seed)
    return scaffold_split_indices(dataset)


def run_pilot_data_only(args: argparse.Namespace, dataset, raw_count: int | None, node_feat_dim_before: int) -> None:
    original_edges = [data.edge_index.clone() for data in dataset]
    dataset = maybe_add_chordless_features(dataset, args)
    original_edge_index_preserved = all(
        torch.equal(data.edge_index.cpu(), original_edges[idx].cpu())
        for idx, data in enumerate(dataset)
    )

    dataset_rows = []
    split_rows = []
    label_rows = []
    for seed in args.seeds:
        split_tuple = pilot_split_tuple(dataset, args.split, seed)
        dataset_rows.append(
            pilot_common_row(args, dataset, args.split, seed, split_tuple, raw_count, original_edge_index_preserved, node_feat_dim_before)
        )
        for split_name, split_indices_for_name in zip(("train", "valid", "test"), split_tuple):
            row = pilot_common_row(args, dataset, split_name, seed, split_tuple, raw_count, original_edge_index_preserved, node_feat_dim_before)
            row["undefined_roc_auc_tasks"] = "|".join(str(task) for task in undefined_roc_auc_tasks(dataset, split_indices_for_name))
            missing, positive, negative = label_counts(dataset, split_indices_for_name)
            row["num_missing_labels"] = missing
            row["num_positive_labels"] = positive
            row["num_negative_labels"] = negative
            split_rows.append(row)
        for task_idx in range(get_targets(dataset[0]).size(1)):
            row = pilot_common_row(args, dataset, args.split, seed, split_tuple, raw_count, original_edge_index_preserved, node_feat_dim_before, task_idx)
            row["task_idx"] = task_idx
            label_rows.append(row)

    save_dir = Path(args.save_dir)
    dataset_path = save_dir / "moleculenet_dataset_stats.csv"
    split_path = save_dir / "moleculenet_split_stats.csv"
    label_path = save_dir / "moleculenet_label_stats.csv"
    print(f"Dataset stats CSV: {dataset_path}")
    print(f"Split stats CSV: {split_path}")
    print(f"Label stats CSV: {label_path}")
    append_csv(dataset_path, PILOT_FIELDS, dataset_rows)
    append_csv(split_path, PILOT_FIELDS, split_rows)
    append_csv(label_path, PILOT_LABEL_FIELDS, label_rows)
    print(f"Original edge_index preserved in pilot: {original_edge_index_preserved}")


class GraphClassifier(nn.Module):
    def __init__(self, model_name: str, in_dim: int, out_dim: int, hidden_dim: int = 128, layers: int = 3):
        super().__init__()
        self.model_name = model_name
        self.input = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(layers):
            if model_name == "GCN":
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
            elif model_name == "GAT":
                self.convs.append(GATConv(hidden_dim, hidden_dim, heads=1, dropout=0.0))
            elif model_name == "GIN":
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.convs.append(GINConv(mlp))
            else:
                raise ValueError(f"Unsupported model: {model_name}")
        self.dropout = nn.Dropout(0.2)
        self.out = nn.Linear(hidden_dim, out_dim)

    def forward(self, data) -> torch.Tensor:
        x = self.input(data.x.float())
        for conv in self.convs:
            x = F.relu(conv(x, data.edge_index))
            x = self.dropout(x)
        x = global_mean_pool(x, data.batch)
        return self.out(x)


def run_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_graphs = 0
    for data in loader:
        data = data.to(device)
        targets = get_targets(data).to(device)
        optimizer.zero_grad()
        logits = model(data)
        loss = masked_bce_loss(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * data.num_graphs
        total_graphs += int(data.num_graphs)
    return total_loss / max(total_graphs, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    logits, targets = [], []
    for data in loader:
        data = data.to(device)
        logits.append(model(data).detach().cpu())
        targets.append(get_targets(data).detach().cpu())
    return roc_auc(torch.cat(logits, dim=0), torch.cat(targets, dim=0))


def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def run_seed(args: argparse.Namespace, seed: int, dataset: MoleculeNet, device: torch.device) -> dict:
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_start = time.perf_counter()
    train_idx, val_idx, test_idx = split_indices(
        dataset,
        args.split,
        seed,
        allow_smoke_fallback=args.smoke or args.limit_graphs is not None,
    )
    train_loader = DataLoader(select_examples(dataset, train_idx), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(select_examples(dataset, val_idx), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(select_examples(dataset, test_idx), batch_size=args.batch_size, shuffle=False)

    sample = dataset[0]
    out_dim = get_targets(sample).size(1)
    model = GraphClassifier(args.model, int(sample.x.size(-1)), out_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = -float("inf")
    best_test = float("nan")
    best_epoch = 0
    train_time = 0.0
    for epoch in range(1, args.epochs + 1):
        train_start = time.perf_counter()
        run_epoch(model, train_loader, optimizer, device)
        train_time += time.perf_counter() - train_start
        val_score = evaluate(model, val_loader, device)
        test_score = evaluate(model, test_loader, device)
        if np.isnan(val_score) or val_score >= best_val:
            best_val = val_score
            best_test = test_score
            best_epoch = epoch
        print(
            f"seed={seed} epoch={epoch} "
            f"val_roc_auc={val_score:.6f} test_roc_auc={test_score:.6f}"
        )

    return {
        "dataset": args.dataset,
        "model": args.model,
        "use_chordless_encoding": args.use_chordless_encoding,
        "use_cp": args.use_cp,
        "use_cc": args.use_cc,
        "k": args.k,
        "seed": seed,
        "split": args.split,
        "metric": "roc_auc",
        "value": best_test,
        "best_epoch": best_epoch,
        "num_params": num_parameters(model),
        "train_time_sec": f"{train_time:.6f}",
        "total_time_sec": f"{time.perf_counter() - total_start:.6f}",
        "peak_gpu_mem_mb": f"{peak_gpu_mem_mb(device):.3f}",
    }


def summary_row(args: argparse.Namespace, rows: list[dict]) -> dict:
    values = np.asarray([float(row["value"]) for row in rows], dtype=float)
    return {
        "dataset": args.dataset,
        "model": args.model,
        "use_chordless_encoding": args.use_chordless_encoding,
        "use_cp": args.use_cp,
        "use_cc": args.use_cc,
        "k": args.k,
        "split": args.split,
        "metric": "roc_auc",
        "mean": f"{float(np.nanmean(values)):.6f}",
        "std": f"{float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0:.6f}",
        "num_seeds": len(rows),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--split", choices=["scaffold", "random"], default="scaffold")
    parser.add_argument("--limit_graphs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pilot_data_only", action="store_true")
    parser.add_argument("--save_dir", default="results/moleculenet")
    parser.add_argument("--cache_dir", default="cache/moleculenet")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--use_chordless_encoding", action="store_true")
    parser.add_argument("--use_cp", action="store_true")
    parser.add_argument("--use_cc", action="store_true")
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument(
        "--path_enum_backend",
        choices=["all_simple_paths_filter", "chordless_dfs_pruned"],
        default=DEFAULT_PATH_ENUM_BACKEND,
        help=(
            "Default path backend: chordless_dfs_pruned. Legacy path backend: "
            "all_simple_paths_filter. The default is bounded-k DFS with chordlessness "
            "pruning; it is not Uno-Satoh and does not claim output-sensitive per-path complexity."
        ),
    )
    return parser.parse_args()


def config_slug(args: argparse.Namespace) -> str:
    if not args.use_chordless_encoding:
        return "base"
    return f"chordless_cp{int(args.use_cp)}_cc{int(args.use_cc)}_k{args.k}"


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be positive")
    if args.limit_graphs is not None and args.limit_graphs < 3:
        raise SystemExit("--limit_graphs must be at least 3 so train/val/test splits are non-empty")
    if args.k < 1:
        raise SystemExit("--k must be positive")

    device = select_device(args.device)
    print(f"Using device: {device}")
    cache_dir = Path(args.cache_dir)
    dataset = MoleculeNet(root=str(cache_dir / args.dataset), name=args.dataset)
    raw_count = raw_csv_row_count(dataset)
    if args.limit_graphs is not None:
        dataset = dataset[: args.limit_graphs]
    node_feat_dim_before = int(dataset[0].x.size(-1))
    if args.pilot_data_only:
        run_pilot_data_only(args, dataset, raw_count, node_feat_dim_before)
        return
    dataset = maybe_add_chordless_features(dataset, args)

    rows = [run_seed(args, seed, dataset, device) for seed in args.seeds]
    save_dir = Path(args.save_dir)
    slug = config_slug(args)
    per_seed_path = save_dir / f"{args.dataset}_{args.model}_{args.split}_{slug}_per_seed.csv"
    summary_path = save_dir / f"{args.dataset}_{args.model}_{args.split}_{slug}_summary.csv"
    print(f"Per-seed CSV: {per_seed_path}")
    print(f"Summary CSV: {summary_path}")
    write_csv(per_seed_path, FIELDS, rows)
    write_csv(summary_path, SUMMARY_FIELDS, [summary_row(args, rows)])
    print(f"Wrote per-seed CSV: {per_seed_path}")
    print(f"Wrote summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
