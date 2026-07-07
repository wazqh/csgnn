from __future__ import annotations

import argparse


ABLATIONS = [
    "full",
    "cp_only",
    "cc_only",
    "no_cp",
    "no_cc",
    "all_paths",
    "all_cycles",
    "shortest_paths",
    "cycle_basis",
    "random_pruned_paths_same_count",
    "random_pruned_cycles_same_count",
    "non_chordless_cycles_same_count",
    "residual_only",
    "no_lstm",
]


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def add_chordless_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--use_chordless_encoding", type=str2bool, default=True)
    parser.add_argument("--use_cp", type=str2bool, default=True)
    parser.add_argument("--use_cc", type=str2bool, default=True)
    parser.add_argument("--stratified_cp", type=str2bool, default=True)
    parser.add_argument("--ablation", choices=ABLATIONS, default="full")


def apply_ablation(args) -> None:
    if args.ablation == "cp_only":
        args.use_cp = True
        args.use_cc = False
    elif args.ablation == "cc_only":
        args.use_cp = False
        args.use_cc = True
    elif args.ablation == "no_cp":
        args.use_cp = False
    elif args.ablation == "no_cc":
        args.use_cc = False
    elif args.ablation == "residual_only":
        args.use_cp = False
        args.use_cc = False
        args.use_chordless_encoding = False
    elif args.ablation == "all_paths":
        args.use_cp = True
        args.stratified_cp = False
    elif args.ablation in {
        "all_cycles",
        "shortest_paths",
        "cycle_basis",
        "random_pruned_paths_same_count",
        "random_pruned_cycles_same_count",
        "non_chordless_cycles_same_count",
        "no_lstm",
        "full",
    }:
        return
