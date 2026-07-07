from __future__ import annotations

from collections import defaultdict

from .experiment_io import SUMMARY_FIELDS, read_csv, write_csv
from .experiment_metrics import mean_std


def aggregate_run_csv(input_csv: str, output_csv: str) -> list[dict]:
    rows = [row for row in read_csv(input_csv) if row.get("run_status", "ok") in {"", "ok", "success"}]
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row.get("dataset", ""),
            row.get("task_family", ""),
            row.get("model", ""),
            row.get("backbone", ""),
            row.get("variant", ""),
            row.get("split", ""),
            row.get("metric", ""),
            row.get("k", ""),
            row.get("use_chordless_encoding", ""),
            row.get("use_cp", ""),
            row.get("use_cc", ""),
            row.get("use_lstm", ""),
            row.get("use_residual", ""),
        )
        grouped[key].append(row)
    out = []
    for key, values in grouped.items():
        stats = mean_std(row.get("value", "") for row in values)
        seeds = sorted({row.get("seed", "") for row in values if row.get("seed", "") != ""})
        out.append({
            "dataset": key[0],
            "task_family": key[1],
            "model": key[2],
            "backbone": key[3],
            "variant": key[4],
            "split": key[5],
            "metric": key[6],
            "num_runs": stats["num_runs"],
            "mean": stats["mean"],
            "std": stats["std"],
            "min": stats["min"],
            "max": stats["max"],
            "stderr": stats["stderr"],
            "seeds": "|".join(seeds),
            "k": key[7],
            "use_chordless_encoding": key[8],
            "use_cp": key[9],
            "use_cc": key[10],
            "use_lstm": key[11],
            "use_residual": key[12],
        })
    write_csv(output_csv, SUMMARY_FIELDS, out)
    return out
