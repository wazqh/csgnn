from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATED_EXP_PATH = REPO_ROOT / "datasets" / "validated" / "EXP" / "GRAPHSAT.txt"
MANIFEST_PATH = REPO_ROOT / "docs" / "data_sources" / "exp_gnn_rni.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_digest(num_nodes: int, graph_label: str, node_labels: list[str], edges: set[tuple[int, int]]) -> str:
    payload = {
        "num_nodes": int(num_nodes),
        "graph_label": str(graph_label),
        "node_labels": [[idx, str(label)] for idx, label in enumerate(node_labels)],
        "edges": [[int(u), int(v)] for u, v in sorted((min(u, v), max(u, v)) for u, v in edges if u != v)],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_exp_file(path: Path, *, strict: bool = False) -> dict[str, Any]:
    rows = []
    malformed = None
    with path.open("r", encoding="utf-8") as handle:
        first = handle.readline()
        if not first:
            raise RuntimeError(f"{path} is empty")
        declared = int(first.strip().split()[0])
        for graph_idx in range(declared):
            meta_line = handle.readline()
            if not meta_line:
                malformed = {"graph_index": graph_idx, "reason": "missing graph header"}
                break
            meta = meta_line.strip().split()
            if len(meta) < 1:
                malformed = {"graph_index": graph_idx, "reason": "empty graph header"}
                break
            num_nodes = int(meta[0])
            graph_label = meta[1] if len(meta) > 1 else ""
            node_labels: list[str] = []
            edges: set[tuple[int, int]] = set()
            got_rows = 0
            for row_idx in range(num_nodes):
                line = handle.readline()
                if not line:
                    malformed = {
                        "graph_index": graph_idx,
                        "reason": f"missing node rows: expected {num_nodes}, got {row_idx}",
                    }
                    break
                parts = line.strip().split()
                if len(parts) < 2:
                    malformed = {
                        "graph_index": graph_idx,
                        "reason": f"malformed node row {row_idx}: fewer than 2 columns",
                    }
                    break
                node_labels.append(parts[0])
                degree = int(parts[1])
                neighbors = [int(item) for item in parts[2:]]
                if degree != len(neighbors):
                    malformed = {
                        "graph_index": graph_idx,
                        "reason": f"node row {row_idx} degree {degree} != neighbor count {len(neighbors)}",
                    }
                    break
                for dst in neighbors:
                    if dst < 0 or dst >= num_nodes:
                        malformed = {
                            "graph_index": graph_idx,
                            "reason": f"node row {row_idx} neighbor {dst} outside 0..{num_nodes - 1}",
                        }
                        break
                    if row_idx != dst:
                        edges.add((min(row_idx, dst), max(row_idx, dst)))
                if malformed:
                    break
                got_rows += 1
            if malformed:
                break
            rows.append({
                "graph_index": graph_idx,
                "num_nodes": num_nodes,
                "graph_label": graph_label,
                "num_edges": len(edges),
                "digest": canonical_digest(num_nodes, graph_label, node_labels, edges),
            })
    if strict and malformed:
        raise RuntimeError(f"Malformed EXP file {path}: {malformed}")
    return {
        "path": str(path),
        "declared_graph_count": declared,
        "complete_graph_count": len(rows),
        "first_malformed_graph": malformed,
        "graphs": rows,
        "sha256": sha256_file(path),
    }


def upstream_commit_for(path: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(path.parents[2]), "rev-parse", "HEAD"],
            text=True,
            capture_output=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return ""


def relative_to_repo(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_manifest_schema(manifest: dict) -> bool:
    required = {
        "dataset",
        "source_name",
        "repository",
        "upstream_commit",
        "relative_source_path",
        "downloaded_file_size_bytes",
        "sha256",
        "expected_num_graphs",
        "expected_num_designated_pairs",
        "pair_protocol",
        "validation_status",
        "validation_timestamp",
        "notes",
    }
    return required.issubset(manifest)


def run_validation(args: argparse.Namespace) -> dict:
    official_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    official = parse_exp_file(official_path, strict=args.strict)
    reference = parse_exp_file(Path(args.reference_truncated), strict=False) if args.reference_truncated else None

    pair_count = official["complete_graph_count"] // 2
    duplicate_digest_count = sum(count - 1 for count in _digest_counts(official["graphs"]).values() if count > 1)
    prefix_rows = []
    prefix_match = True
    if args.compare_prefix and reference is not None:
        n = min(reference["complete_graph_count"], official["complete_graph_count"])
        for idx in range(n):
            old = reference["graphs"][idx]
            new = official["graphs"][idx]
            match = old["digest"] == new["digest"]
            prefix_match = prefix_match and match
            prefix_rows.append({
                "graph_index": idx,
                "old_digest": old["digest"],
                "official_digest": new["digest"],
                "match": match,
            })

    graph_rows = []
    for graph in official["graphs"]:
        pair_idx = int(graph["graph_index"]) // 2
        graph_rows.append({
            "graph_index": graph["graph_index"],
            "num_nodes": graph["num_nodes"],
            "num_edges": graph["num_edges"],
            "graph_digest": graph["digest"],
            "pair_index": pair_idx,
            "pair_contains_two_graphs": (2 * pair_idx + 1) < official["complete_graph_count"],
        })

    checks = {
        "official_graph_count_ok": official["complete_graph_count"] == args.expected_graphs,
        "official_pair_count_ok": pair_count == args.expected_pairs,
        "official_no_malformed_graph": official["first_malformed_graph"] is None,
        "prefix_match_ok": (not args.compare_prefix) or prefix_match,
        "pair_order_stable": all((2 * idx + 1) < official["complete_graph_count"] for idx in range(pair_count)),
        "checksum_recorded": bool(official["sha256"]),
    }
    validation_status = "ok" if all(checks.values()) else "failed"
    summary = {
        "input": str(official_path),
        "declared_graph_count": official["declared_graph_count"],
        "parsed_graph_count": official["complete_graph_count"],
        "complete_graph_count": official["complete_graph_count"],
        "first_malformed_graph": official["first_malformed_graph"],
        "designated_pair_count": pair_count,
        "duplicate_graph_digest_count": duplicate_digest_count,
        "source_sha256": official["sha256"],
        "reference_truncated_complete_graph_count": reference["complete_graph_count"] if reference else None,
        "old_prefix_matches_official": prefix_match if args.compare_prefix else None,
        "checks": checks,
        "validation_status": validation_status,
    }

    write_csv(
        output_dir / "exp_official_validation.csv",
        ["graph_index", "num_nodes", "num_edges", "graph_digest", "pair_index", "pair_contains_two_graphs"],
        graph_rows,
    )
    write_csv(
        output_dir / "exp_prefix_comparison.csv",
        ["graph_index", "old_digest", "official_digest", "match"],
        prefix_rows,
    )
    (output_dir / "exp_validation_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    upstream_commit = upstream_commit_for(official_path)
    manifest = {
        "dataset": "EXP",
        "source_name": "GNN-RNI official repository",
        "repository": "ralphabb/GNN-RNI",
        "upstream_commit": upstream_commit,
        "relative_source_path": relative_to_repo(official_path),
        "downloaded_file_size_bytes": official_path.stat().st_size,
        "sha256": official["sha256"],
        "expected_num_graphs": args.expected_graphs,
        "expected_num_designated_pairs": args.expected_pairs,
        "pair_protocol": "consecutive_designated_pairs",
        "validation_status": validation_status,
        "validation_timestamp": datetime.now().isoformat(timespec="seconds"),
        "notes": "Checked-in codes/synthetic/data/EXP/EXP.txt is truncated; full EXP uses this validated project-local official source.",
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if validation_status == "ok":
        VALIDATED_EXP_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not VALIDATED_EXP_PATH.exists() or sha256_file(VALIDATED_EXP_PATH) != official["sha256"]:
            shutil.copy2(official_path, VALIDATED_EXP_PATH)
    return summary | {"manifest_schema_ok": validate_manifest_schema(manifest), "validated_copy": str(VALIDATED_EXP_PATH)}


def _digest_counts(graphs: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for graph in graphs:
        counts[graph["digest"]] = counts.get(graph["digest"], 0) + 1
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate official EXP dataset and compare local truncated prefix.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--reference_truncated", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--expected_graphs", type=int, default=1200)
    parser.add_argument("--expected_pairs", type=int, default=600)
    parser.add_argument("--compare_prefix", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_validation(args)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["validation_status"] == "ok" and summary["manifest_schema_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
