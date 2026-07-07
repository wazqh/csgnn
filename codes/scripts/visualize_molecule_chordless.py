from __future__ import annotations

import argparse
from pathlib import Path
import sys
import csv
import json

import matplotlib.pyplot as plt
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.preprocessing import load_or_preprocess_graph

CAPTION = (
    "Original chemical bonds are retained. Chordless encoding adds structural "
    "witnesses and avoids repeatedly promoting chorded cycles; it does not "
    "delete molecular bonds."
)


def _require_pyg():
    try:
        from torch_geometric.datasets import MoleculeNet
        from torch_geometric.utils import to_networkx
    except ModuleNotFoundError as exc:
        raise SystemExit("visualize_molecule_chordless.py requires torch_geometric for MoleculeNet input") from exc
    return MoleculeNet, to_networkx


def _load_dataset(dataset_name: str, cache_root: Path):
    MoleculeNet, to_networkx = _require_pyg()
    pyg_name = "TOX21" if dataset_name.upper() == "TOX21" else dataset_name.upper()
    if dataset_name.lower() in {"ogbg-molhiv", "molhiv"}:
        try:
            from ogb.graphproppred import PygGraphPropPredDataset
        except ModuleNotFoundError as exc:
            raise SystemExit("ogbg-molhiv visualization requires ogb") from exc
        return PygGraphPropPredDataset(name="ogbg-molhiv", root=str(cache_root / "ogb")), to_networkx
    return MoleculeNet(root=str(cache_root / "moleculenet" / pyg_name), name=pyg_name), to_networkx


def _select_indices(dataset, num_examples: int, molecule_index: int | None) -> list[int]:
    if molecule_index is not None:
        return [molecule_index]
    return list(range(min(num_examples, len(dataset))))


def _draw_graph(ax, graph: nx.Graph, title: str, highlight_edges=None, highlight_nodes=None) -> None:
    highlight_edges = {tuple(sorted(edge)) for edge in (highlight_edges or [])}
    highlight_nodes = set(highlight_nodes or [])
    pos = nx.spring_layout(graph, seed=7)
    node_colors = ["#f4a261" if node in highlight_nodes else "#d9e2ec" for node in graph.nodes()]
    edge_colors = [
        "#d62828" if tuple(sorted(edge)) in highlight_edges else "#6c757d"
        for edge in graph.edges()
    ]
    nx.draw_networkx(
        graph,
        pos=pos,
        ax=ax,
        with_labels=True,
        node_color=node_colors,
        edge_color=edge_colors,
        node_size=360,
        font_size=7,
        width=1.8,
    )
    ax.set_title(title)
    ax.axis("off")


def _draw_rdkit_original(ax, smiles: str, title: str) -> bool:
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw
    except ModuleNotFoundError:
        return False

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    image = Draw.MolToImage(mol, size=(420, 320))
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")
    return True


def _cycle_edges(cycles):
    edges = set()
    for cycle in cycles:
        for i, u in enumerate(cycle):
            v = cycle[(i + 1) % len(cycle)]
            edges.add(tuple(sorted((u, v))))
    return edges


def _graph_from_smiles(smiles: str) -> nx.Graph:
    try:
        from rdkit import Chem
    except ModuleNotFoundError as exc:
        raise SystemExit("--smiles requires rdkit") from exc
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise SystemExit(f"Invalid SMILES: {smiles}")
    graph = nx.Graph()
    for atom in mol.GetAtoms():
        graph.add_node(atom.GetIdx())
    for bond in mol.GetBonds():
        graph.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    return graph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["BACE", "BBBP", "TOX21", "ogbg-molhiv", "MolHIV"], default="BACE")
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--num_examples", type=int, default=8)
    parser.add_argument("--molecule_index", type=int)
    parser.add_argument("--smiles")
    parser.add_argument("--out_dir", default="figures/molecule_cases/bace")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    parser.add_argument("--limit_graphs", type=int)
    parser.add_argument("--cache_dir", default="data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows = []

    if args.smiles:
        examples = [(args.molecule_index or 0, _graph_from_smiles(args.smiles), args.smiles)]
    else:
        dataset, to_networkx = _load_dataset(args.dataset, Path(args.cache_dir))
        graph_limit = min(args.limit_graphs or len(dataset), len(dataset))
        indices = [idx for idx in _select_indices(dataset[:graph_limit], args.num_examples, args.molecule_index) if idx < graph_limit]
        examples = []
        for idx in indices:
            data = dataset[idx]
            examples.append((idx, to_networkx(data, to_undirected=True), getattr(data, "smiles", None)))

    for idx, graph, smiles in examples:
        payload = load_or_preprocess_graph(graph, args.dataset, str(idx), args.k)

        all_cycle_edges = _cycle_edges(payload["all_cycles"])
        chordless_cycle_edges = _cycle_edges(payload["chordless_cycles"])
        chord_edges = payload["chord_edges"]

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        if not smiles or not _draw_rdkit_original(axes[0, 0], smiles, "Original molecular graph"):
            _draw_graph(axes[0, 0], graph, "Original molecular graph")
        _draw_graph(axes[0, 1], graph, "All cycle witnesses", highlight_edges=all_cycle_edges)
        _draw_graph(axes[1, 0], graph, "Chordless cycle witnesses", highlight_edges=chordless_cycle_edges)
        _draw_graph(axes[1, 1], graph, "Chord edges retained in original graph", highlight_edges=chord_edges)
        fig.suptitle(f"{args.dataset} molecule {idx}\n{CAPTION}", fontsize=10)
        fig.tight_layout()
        figure_path = out_dir / f"{args.dataset.lower()}_{idx:03d}_panel.{args.format}"
        fig.savefig(figure_path, dpi=200)
        plt.close(fig)

        row = {
            "dataset": args.dataset,
            "graph_id": idx,
            "k": args.k,
            "figure": str(figure_path),
            "smiles": smiles or "",
            "num_cp": payload["num_cp"],
            "num_cc": payload["num_cc"],
            "num_cycles_all": payload["num_cycles_all"],
            "num_chord_edges": payload["num_chord_edges"],
            "caption": CAPTION,
        }
        metadata_rows.append(row)
        (out_dir / f"{args.dataset.lower()}_{idx:03d}_metadata.json").write_text(
            json.dumps(row, indent=2),
            encoding="utf-8",
        )

    if metadata_rows:
        csv_path = out_dir / f"{args.dataset.lower()}_metadata.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metadata_rows[0]))
            writer.writeheader()
            writer.writerows(metadata_rows)
        print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
