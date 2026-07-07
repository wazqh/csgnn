from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csgnn.experiment_io import write_csv


def _load_method(input_dir: Path, dataset: str, method: str) -> pd.DataFrame:
    candidates = sorted(input_dir.glob(f"{dataset}_{method}_*.csv")) + sorted(input_dir.glob(f"{dataset}_{method}.csv"))
    if not candidates:
        raise FileNotFoundError(f"No rerun CSV found for {dataset}/{method} under {input_dir}")
    frames = [pd.read_csv(path) for path in candidates]
    df = pd.concat(frames, ignore_index=True)
    required = {"seed", "fold", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{candidates[0]} is missing per-seed/per-fold fields: {sorted(missing)}")
    return df[["seed", "fold", "value"]].copy()


def paired_stats(method_df: pd.DataFrame, baseline_df: pd.DataFrame) -> tuple[float, float, float]:
    merged = method_df.merge(baseline_df, on=["seed", "fold"], suffixes=("_method", "_baseline"))
    if merged.empty:
        raise ValueError("No matching seed/fold rows; literature-only summaries cannot be tested")
    diff = merged["value_method"] - merged["value_baseline"]
    t_p = float(ttest_rel(merged["value_method"], merged["value_baseline"]).pvalue)
    try:
        w_p = float(wilcoxon(diff).pvalue)
    except ValueError:
        w_p = 1.0
    return t_p, w_p, float(diff.mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--baselines", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    method_df = _load_method(input_dir, args.dataset, args.method)

    rows = []
    for baseline in args.baselines:
        baseline_df = _load_method(input_dir, args.dataset, baseline)
        paired_t_p, wilcoxon_p, mean_diff = paired_stats(method_df, baseline_df)
        rows.append({
            "baseline": baseline,
            "method": args.method,
            "paired_t_p": paired_t_p,
            "wilcoxon_p": wilcoxon_p,
            "mean_diff": mean_diff,
            "significant_0.05": paired_t_p < 0.05 and wilcoxon_p < 0.05,
        })

    write_csv(args.out, ["baseline", "method", "paired_t_p", "wilcoxon_p", "mean_diff", "significant_0.05"], rows)


if __name__ == "__main__":
    main()
