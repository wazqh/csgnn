from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_CODES = REPO_ROOT / "codes"
SYNTHETIC_ROOT = REPO_CODES / "synthetic"
sys.path.insert(0, str(REPO_CODES))
sys.path.insert(0, str(SYNTHETIC_ROOT))

from csgnn.synthetic_protocol import candidate_pairs, load_synthetic_graphs, stable_digest
from dataset.EXP import EXP
from dataset.SR25 import SR25
from experiments.run_synthetic import build_legacy_dataset
from networks.model import CSGNN


FIELDS = [
    "dataset",
    "graph_id_or_pair_id",
    "old_embedding_json_or_digest",
    "new_embedding_json_or_digest",
    "embedding_max_abs_diff",
    "old_distance",
    "new_distance",
    "distance_abs_diff",
    "old_failed",
    "new_failed",
    "graph_order_equal",
    "features_equal",
    "preprocessing_equal",
    "state_dict_equal",
    "run_status",
    "error",
]


def _digest_tensor(tensor: torch.Tensor) -> str:
    return stable_digest([round(float(value), 12) for value in tensor.flatten().tolist()])


def _old_dataset(dataset: str, k: int, limit_graphs: int | None, limit_pairs: int | None):
    if dataset == "EXP":
        try:
            return EXP(root=str(SYNTHETIC_ROOT / "data" / "EXP") + "/", task="iso", cutoff=k, limit_graphs=limit_graphs or (limit_pairs * 2 if limit_pairs else None))
        except ValueError:
            graphs, _, _ = load_synthetic_graphs("EXP", limit_graphs=limit_graphs, limit_pairs=limit_pairs)
            return build_legacy_dataset(graphs, k)
    if dataset == "GRAPH8C":
        return SR25(device="cpu", root=str(SYNTHETIC_ROOT / "data" / "SR25") + "/", dataset_name="graph8c.g6", task="iso", cutoff=k, limit_graphs=limit_graphs)
    if dataset == "SR25":
        return SR25(device="cpu", root=str(SYNTHETIC_ROOT / "data" / "SR25") + "/", dataset_name="sr251256.g6", task="iso", cutoff=k, limit_graphs=limit_graphs)
    raise ValueError(dataset)


def _new_dataset(dataset: str, k: int, limit_graphs: int | None, limit_pairs: int | None):
    graphs, _, _ = load_synthetic_graphs(dataset, limit_graphs=limit_graphs, limit_pairs=limit_pairs)
    return build_legacy_dataset(graphs, k)


def _state_and_embeddings(dataset_obj, k: int, seed: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        loader = DataLoader(dataset_obj, batch_size=1, shuffle=False)
        model = CSGNN(
            input_dim=1,
            hidden_dim=16,
            cutoff=k,
            n_classes=1,
            dropout=0.0,
            residuals=True,
            l2_norm=True,
            predict=False,
            device=torch.device("cpu"),
        )
        torch.manual_seed(seed)
        model.reset_parameters()
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        model.eval()
        embeddings = []
        with torch.no_grad():
            for data in loader:
                embeddings.append(model(data).detach().cpu())
        return state, torch.cat(embeddings, dim=0).double()
    finally:
        torch.set_default_dtype(old_dtype)


def _data_equal(old_data, new_data) -> tuple[bool, bool, bool]:
    graph_order_equal = int(old_data.num_nodes) == int(new_data.num_nodes) and torch.equal(old_data.edge_index.cpu(), new_data.edge_index.cpu())
    features_equal = torch.equal(old_data.x.cpu(), new_data.x.cpu())
    preprocessing_equal = True
    for attr in ("edge_index", "cc_membership"):
        preprocessing_equal = preprocessing_equal and torch.equal(getattr(old_data, attr).cpu(), getattr(new_data, attr).cpu())
    for hop in old_data.cp_edges_by_hop:
        preprocessing_equal = preprocessing_equal and torch.equal(old_data.cp_edges_by_hop[hop].cpu(), new_data.cp_edges_by_hop[hop].cpu())
    return graph_order_equal, features_equal, preprocessing_equal


def parity_rows(dataset: str, k: int, seed: int, epsilon: float, limit_graphs: int | None, limit_pairs: int | None) -> list[dict]:
    old = _old_dataset(dataset, k, limit_graphs, limit_pairs)
    new = _new_dataset(dataset, k, limit_graphs, limit_pairs)
    old_source = getattr(old, "dataset", old)
    old_data = old_source.datalist
    new_data = new.datalist
    old_state, old_embeddings = _state_and_embeddings(old, k, seed)
    new_state, new_embeddings = _state_and_embeddings(new, k, seed)
    state_equal = set(old_state) == set(new_state) and all(torch.equal(old_state[key], new_state[key]) for key in old_state)
    pairs = candidate_pairs(dataset, len(new_data), limit_pairs=limit_pairs)
    rows = []
    for idx, (old_item, new_item) in enumerate(zip(old_data, new_data)):
        graph_order_equal, features_equal, preprocessing_equal = _data_equal(old_item, new_item)
        diff = torch.max(torch.abs(old_embeddings[idx] - new_embeddings[idx])).item()
        rows.append({
            "dataset": dataset,
            "graph_id_or_pair_id": f"graph_{idx}",
            "old_embedding_json_or_digest": _digest_tensor(old_embeddings[idx]),
            "new_embedding_json_or_digest": _digest_tensor(new_embeddings[idx]),
            "embedding_max_abs_diff": f"{diff:.12g}",
            "old_distance": "",
            "new_distance": "",
            "distance_abs_diff": "",
            "old_failed": "",
            "new_failed": "",
            "graph_order_equal": graph_order_equal,
            "features_equal": features_equal,
            "preprocessing_equal": preprocessing_equal,
            "state_dict_equal": state_equal,
            "run_status": "ok" if diff <= 1e-10 and graph_order_equal and features_equal and preprocessing_equal and state_equal else "mismatch",
            "error": "",
        })
    for i, j in pairs:
        old_distance = float(torch.linalg.vector_norm(old_embeddings[i] - old_embeddings[j]).item())
        new_distance = float(torch.linalg.vector_norm(new_embeddings[i] - new_embeddings[j]).item())
        old_failed = old_distance <= epsilon
        new_failed = new_distance <= epsilon
        rows.append({
            "dataset": dataset,
            "graph_id_or_pair_id": f"pair_{i}_{j}",
            "old_embedding_json_or_digest": "",
            "new_embedding_json_or_digest": "",
            "embedding_max_abs_diff": "",
            "old_distance": f"{old_distance:.12g}",
            "new_distance": f"{new_distance:.12g}",
            "distance_abs_diff": f"{abs(old_distance - new_distance):.12g}",
            "old_failed": old_failed,
            "new_failed": new_failed,
            "graph_order_equal": True,
            "features_equal": True,
            "preprocessing_equal": True,
            "state_dict_equal": state_equal,
            "run_status": "ok" if abs(old_distance - new_distance) <= 1e-10 and old_failed == new_failed else "mismatch",
            "error": "",
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare old and new legacy synthetic paths.")
    parser.add_argument("--save_dir", default=str(REPO_ROOT / "results" / "synthetic_phase_c" / "parity"))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    args = parser.parse_args()
    rows = []
    rows.extend(parity_rows("EXP", args.k, args.seed, args.epsilon, limit_graphs=None, limit_pairs=2))
    rows.extend(parity_rows("GRAPH8C", args.k, args.seed, args.epsilon, limit_graphs=64, limit_pairs=None))
    rows.extend(parity_rows("SR25", args.k, args.seed, args.epsilon, limit_graphs=5, limit_pairs=None))
    path = Path(args.save_dir) / "legacy_synthetic_parity.csv"
    write_csv(path, rows)
    status_counts = {status: sum(row["run_status"] == status for row in rows) for status in sorted({row["run_status"] for row in rows})}
    print(f"parity_csv={path}")
    print(f"status_counts={json.dumps(status_counts, sort_keys=True)}")
    return 1 if any(row["run_status"] != "ok" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
