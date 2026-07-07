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

from csgnn.preprocessing import load_or_preprocess_graph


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


def graph_from_data(data) -> "nx.Graph":
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(int(data.num_nodes)))
    graph.add_edges_from((int(src), int(dst)) for src, dst in data.edge_index.t().tolist())
    return graph


def chordless_node_features(data, payload: dict, use_cp: bool, use_cc: bool, k: int) -> torch.Tensor:
    features = []
    num_nodes = int(data.num_nodes)
    if use_cp:
        cp_counts = torch.zeros((num_nodes, k), dtype=torch.float)
        for hop in range(1, k + 1):
            edge_index = payload["cp_edges_by_hop"].get(hop)
            if edge_index is None or edge_index.numel() == 0:
                continue
            dst = edge_index[1].long()
            cp_counts[:, hop - 1].index_add_(0, dst, torch.ones(dst.numel(), dtype=torch.float))
        features.append(torch.log1p(cp_counts))

    if use_cc:
        cc_counts = torch.zeros((num_nodes, 1), dtype=torch.float)
        cc_membership = payload["cc_membership"]
        if cc_membership.numel() > 0:
            dst = cc_membership[1].long()
            cc_counts[:, 0].index_add_(0, dst, torch.ones(dst.numel(), dtype=torch.float))
        features.append(torch.log1p(cc_counts))

    if not features:
        return torch.empty((num_nodes, 0), dtype=torch.float)
    return torch.cat(features, dim=-1)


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
        payload = load_or_preprocess_graph(
            graph_from_data(data),
            dataset=args.dataset,
            graph_id=str(idx),
            k=args.k,
            cache_root=cache_root,
            stats_root=stats_root,
        )
        structural_x = chordless_node_features(data, payload, args.use_cp, args.use_cc, args.k)
        data = data.clone()
        if structural_x.numel() > 0:
            data.x = torch.cat([data.x.float(), structural_x], dim=-1)
        else:
            data.x = data.x.float()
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


def split_indices(dataset: MoleculeNet, split: str, seed: int) -> tuple[list[int], list[int], list[int]]:
    n = len(dataset)
    def random_split(offset: int = 0) -> tuple[list[int], list[int], list[int]]:
        rng = random.Random(seed)
        for _ in range(offset):
            rng.random()
        indices = list(range(n))
        rng.shuffle(indices)
        train_cut = int(0.8 * n)
        val_cut = int(0.9 * n)
        return indices[:train_cut], indices[train_cut:val_cut], indices[val_cut:]

    if split == "random":
        return random_split()

    scaffold_func = murcko_scaffold_func()
    if scaffold_func is None:
        return random_split()

    if split == "scaffold":
        scaffold_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, smiles in enumerate(dataset_smiles(dataset)):
            scaffold_to_indices[scaffold_func(smiles)].append(idx)
        scaffold_sets = sorted(scaffold_to_indices.values(), key=lambda item: (len(item), item[0]), reverse=True)
        indices = [idx for group in scaffold_sets for idx in group]
        train_cut = int(0.8 * n)
        val_cut = int(0.9 * n)
        split_tuple = indices[:train_cut], indices[train_cut:val_cut], indices[val_cut:]
        if labels_have_auc_support(dataset, split_tuple[2]):
            return split_tuple

    for offset in range(20):
        split_tuple = random_split(offset)
        if labels_have_auc_support(dataset, split_tuple[1]) and labels_have_auc_support(dataset, split_tuple[2]):
            print("Warning: tiny split had undefined ROC-AUC; using deterministic random smoke split.")
            return split_tuple
    return random_split()


def select_examples(dataset, indices: list[int]):
    return [dataset[idx] for idx in indices]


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
    train_idx, val_idx, test_idx = split_indices(dataset, args.split, seed)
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
    parser.add_argument("--save_dir", default="results/moleculenet")
    parser.add_argument("--cache_dir", default="cache/moleculenet")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--use_chordless_encoding", action="store_true")
    parser.add_argument("--use_cp", action="store_true")
    parser.add_argument("--use_cc", action="store_true")
    parser.add_argument("--k", type=int, default=9)
    return parser.parse_args()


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
    if args.limit_graphs is not None:
        dataset = dataset[: args.limit_graphs]
    dataset = maybe_add_chordless_features(dataset, args)

    rows = [run_seed(args, seed, dataset, device) for seed in args.seeds]
    save_dir = Path(args.save_dir)
    per_seed_path = save_dir / f"{args.dataset}_{args.model}_{args.split}_per_seed.csv"
    summary_path = save_dir / f"{args.dataset}_{args.model}_{args.split}_summary.csv"
    write_csv(per_seed_path, FIELDS, rows)
    write_csv(summary_path, SUMMARY_FIELDS, [summary_row(args, rows)])
    print(f"Wrote per-seed CSV: {per_seed_path}")
    print(f"Wrote summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
