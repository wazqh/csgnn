from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ModuleNotFoundError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def select_device(requested: str):
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyTorch is required for device selection") from exc
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(requested)
    print(f"Using device: {device}")
    return device


def add_common_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--log_dir", default=None)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit_graphs", type=int, default=None)


def add_chordless_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--use_chordless_encoding", action="store_true")
    parser.add_argument("--use_cp", action="store_true")
    parser.add_argument("--use_cc", action="store_true")
    parser.add_argument("--use_lstm", action="store_true", default=True)
    parser.add_argument("--no_lstm", dest="use_lstm", action="store_false")
    parser.add_argument("--use_residual", action="store_true", default=True)
    parser.add_argument("--no_residual", dest="use_residual", action="store_false")


def ensure_dirs(args: argparse.Namespace) -> None:
    for attr in ("save_dir", "cache_dir", "log_dir"):
        value = getattr(args, attr, None)
        if value:
            Path(value).mkdir(parents=True, exist_ok=True)


def not_implemented(feature: str) -> None:
    raise NotImplementedError(f"{feature} is not implemented in this runner yet.")
