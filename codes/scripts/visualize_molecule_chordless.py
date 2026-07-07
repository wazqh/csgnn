from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.preprocessing import load_or_preprocess_graph

CAPTION = (
    "Original chemical bonds are not removed. CSGNN only avoids repeatedly "
    "promoting chorded cycles as high-order structural witnesses."
)


def _require_pyg():
    try:
        from torch_geometric.datasets import MoleculeNet
        from torch_geometric.utils import to_networkx
    except ModuleNotFoundError as exc:
        raise SystemExit("visualize_molecule_chordless.py requires torch_geometric for MoleculeNet input") from exc
    return MoleculeNet, to_networkx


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["BACE", "BBBP", "TOX21"], default="BACE")
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--num_examples", type=int, default=8)
    parser.add_argument("--out_dir", default="figures/molecule_cases/bace")
    args = parser.parse_args()

    MoleculeNet, to_networkx = _require_pyg()
    dataset = MoleculeNet(root=f"data/moleculenet/{args.dataset}", name=args.dataset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, data in enumerate(dataset[: args.num_examples]):
        graph = to_networkx(data, to_undirected=True)
        smiles = getattr(data, "smiles", None)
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
        fig.savefig(out_dir / f"{args.dataset.lower()}_{idx:03d}_panel.png", dpi=200)
        plt.close(fig)

        metadata = out_dir / f"{args.dataset.lower()}_{idx:03d}_metadata.txt"
        metadata.write_text(
            "\n".join([
                f"dataset={args.dataset}",
                f"graph_id={idx}",
                f"k={args.k}",
                f"num_cp={payload['num_cp']}",
                f"num_cc={payload['num_cc']}",
                f"num_cycles_all={payload['num_cycles_all']}",
                f"num_chord_edges={payload['num_chord_edges']}",
                CAPTION,
            ]),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
