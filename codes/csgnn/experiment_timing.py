from __future__ import annotations

import time
from contextlib import contextmanager


@contextmanager
def timer():
    start = time.perf_counter()
    box = {"seconds": 0.0}
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - start


def peak_gpu_mem_mb(device=None) -> float:
    try:
        import torch
    except ModuleNotFoundError:
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    if device is None:
        return float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    return float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
