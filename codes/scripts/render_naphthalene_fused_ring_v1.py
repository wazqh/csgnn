from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import torch
from matplotlib.lines import Line2D


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "codes"))

from csgnn.structural_compiler_v4 import (  # noqa: E402
    bidirected_edges,
    named_graph_fixture,
    naphthalene_audit,
)
from csgnn.zinc_followup_controls_v1 import (  # noqa: E402
    ALL_BONDS_STATEMENT,
    enumerate_all_bounded_cycles_v1,
    load_followup_protocol_v1,
)
from csgnn.zinc_training_contracts_v3 import file_sha256_v3, git_value_v3  # noqa: E402


POSITIONS = {
    0: (-1.73, 0.00),
    1: (-0.87, 1.50),
    2: (0.87, 1.50),
    3: (1.73, 0.00),
    4: (0.87, -1.50),
    5: (-0.87, -1.50),
    6: (-1.73, -3.00),
    7: (-0.87, -4.50),
    8: (0.87, -4.50),
    9: (1.73, -3.00),
}


def cycle_edges(cycle: Sequence[int]) -> tuple[tuple[int, int], ...]:
    return tuple(
        tuple(sorted((int(node), int(cycle[(index + 1) % len(cycle)]))))
        for index, node in enumerate(cycle)
    )


def draw_base(ax: plt.Axes, graph: nx.Graph, title: str) -> None:
    nx.draw_networkx_nodes(
        graph,
        POSITIONS,
        ax=ax,
        node_color="#ffffff",
        edgecolors="#1f2933",
        linewidths=1.2,
        node_size=260,
    )
    nx.draw_networkx_labels(graph, POSITIONS, ax=ax, font_size=8, font_color="#1f2933")
    nx.draw_networkx_edges(graph, POSITIONS, ax=ax, edge_color="#4b5563", width=2.2)
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.axis("off")


def overlay_cycle(
    ax: plt.Axes,
    cycle: Sequence[int],
    *,
    color: str,
    style: str,
    width: float,
    alpha: float = 0.9,
) -> None:
    nx.draw_networkx_edges(
        nx.Graph(cycle_edges(cycle)),
        POSITIONS,
        ax=ax,
        edgelist=list(cycle_edges(cycle)),
        edge_color=color,
        style=style,
        width=width,
        alpha=alpha,
    )


FIGURE_CAPTION = (
    "Every original molecular bond is retained. The two chordless six-membered rings are selected "
    "as witnesses; the chorded ten-member perimeter is not added as an extra structural token.\n"
    "CSGNN prunes auxiliary witnesses, not chemical bonds."
)


def render(
    output_dir: Path,
    *,
    basename: str = "naphthalene_fused_ring_v1",
    formats: Sequence[str] = ("svg", "pdf", "png"),
    write_metadata: bool = True,
) -> dict[str, object]:
    protocol = load_followup_protocol_v1()
    num_nodes, undirected_edges = named_graph_fixture("naphthalene")
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(undirected_edges)
    directed = torch.tensor(bidirected_edges(undirected_edges), dtype=torch.long).t().contiguous()
    all_cycles = enumerate_all_bounded_cycles_v1(directed, num_nodes=num_nodes, R=10)
    audit = naphthalene_audit()
    chordless_cycles = [tuple(int(node) for node in cycle) for cycle in audit["chordless_cycles"]]
    outer_cycles = [cycle for cycle in all_cycles if len(cycle) == 10]
    if len(undirected_edges) != 11 or len(chordless_cycles) != 2 or len(outer_cycles) != 1:
        raise RuntimeError("unexpected naphthalene fused-ring fixture semantics")
    shared_bond = tuple(sorted(audit["shared_bond"]))

    figure, axes = plt.subplots(1, 3, figsize=(12.2, 6.8), constrained_layout=False)
    figure.subplots_adjust(left=0.035, right=0.965, top=0.79, bottom=0.24, wspace=0.22)
    draw_base(axes[0], graph, "(a) Original molecular graph\n11/11 bonds retained")
    nx.draw_networkx_edges(
        graph,
        POSITIONS,
        ax=axes[0],
        edgelist=[shared_bond],
        edge_color="#111827",
        width=4.2,
    )

    draw_base(axes[1], graph, "(b) All-cycle control (R=10)\nincludes chorded perimeter witness")
    overlay_cycle(axes[1], outer_cycles[0], color="#c026d3", style="solid", width=4.0, alpha=0.82)
    for color, cycle in zip(("#0284c7", "#ea580c"), chordless_cycles):
        overlay_cycle(axes[1], cycle, color=color, style="dashed", width=2.5, alpha=0.9)

    draw_base(axes[2], graph, "(c) Chordless witnesses\ntwo local six-rings; perimeter excluded")
    for color, cycle in zip(("#0284c7", "#ea580c"), chordless_cycles):
        overlay_cycle(axes[2], cycle, color=color, style="solid", width=3.4, alpha=0.85)
    nx.draw_networkx_edges(
        graph,
        POSITIONS,
        ax=axes[2],
        edgelist=[shared_bond],
        edge_color="#7c3aed",
        width=4.5,
    )

    legend = [
        Line2D([0], [0], color="#4b5563", lw=2.2, label="retained molecular bond"),
        Line2D([0], [0], color="#0284c7", lw=3.0, label="left six-cycle witness"),
        Line2D([0], [0], color="#ea580c", lw=3.0, label="right six-cycle witness"),
        Line2D([0], [0], color="#c026d3", lw=3.5, label="chorded outer perimeter (all-cycle only)"),
        Line2D([0], [0], color="#7c3aed", lw=4.0, label="shared bond retained and used"),
    ]
    figure.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.105),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    figure.suptitle(
        "Naphthalene / fused-ring witness semantics (illustrative R=10; ZINC training remains R=6)\n"
        + ALL_BONDS_STATEMENT,
        fontsize=12,
    )
    figure.text(0.5, 0.018, FIGURE_CAPTION, ha="center", va="bottom", fontsize=8.5)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    allowed_formats = {"svg", "pdf", "png"}
    requested_formats = tuple(str(suffix) for suffix in formats)
    if not basename or Path(basename).name != basename:
        raise ValueError("basename must be a nonempty filename stem")
    if not requested_formats or any(suffix not in allowed_formats for suffix in requested_formats):
        raise ValueError("formats must be selected from svg, pdf, png")
    for suffix in requested_formats:
        path = output_dir / f"{basename}.{suffix}"
        figure.savefig(path, dpi=300, bbox_inches="tight")
        if suffix == "svg":
            normalized = "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n"
            path.write_text(normalized, encoding="utf-8")
        outputs[suffix] = str(path)
    plt.close(figure)
    metadata = {
        "figure_schema_version": 1,
        "protocol_name": protocol["protocol_name"],
        "protocol_sha256": file_sha256_v3(REPO_ROOT / "configs/csgnn_scientific_followup_v1.yaml"),
        "source_commit": git_value_v3("rev-parse", "HEAD"),
        "source_tree": git_value_v3("rev-parse", "HEAD^{tree}"),
        "figure_witness_radius": 10,
        "zinc_experiment_witness_radius": int(protocol["zinc"]["accepted_cache"]["R"]),
        "radius_disclosure": (
            "The fused-ring perimeter requires R=10 and is illustrative; all ZINC training and controls retain R=6."
        ),
        "fixture": "naphthalene",
        "num_nodes": num_nodes,
        "num_original_undirected_bonds": len(undirected_edges),
        "num_retained_original_bonds": len(undirected_edges),
        "num_removed_original_bonds": 0,
        "all_cycles_R10": [list(cycle) for cycle in all_cycles],
        "chordless_cycles": [list(cycle) for cycle in chordless_cycles],
        "excluded_chorded_perimeter": list(outer_cycles[0]),
        "shared_bond": list(shared_bond),
        "shared_bond_retained": True,
        "all_original_bonds_retained": True,
        "statement": ALL_BONDS_STATEMENT,
        "caption": FIGURE_CAPTION,
        "outputs": outputs,
    }
    if write_metadata:
        metadata_path = output_dir / f"{basename}.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Render the fixed naphthalene fused-ring witness figure")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results/scientific_followup_v1/naphthalene_fused_ring",
    )
    parser.add_argument("--basename", default="naphthalene_fused_ring_v1")
    parser.add_argument("--formats", nargs="+", choices=("svg", "pdf", "png"), default=("svg", "pdf", "png"))
    parser.add_argument("--no-metadata", action="store_true")
    args = parser.parse_args()
    print(json.dumps(render(
        args.output_dir,
        basename=args.basename,
        formats=args.formats,
        write_metadata=not args.no_metadata,
    ), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
