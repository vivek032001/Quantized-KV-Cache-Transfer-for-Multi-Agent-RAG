"""Latency and peak-VRAM probes."""
import time
from contextlib import contextmanager
from typing import Optional

import torch


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def gpu_mem_peak() -> float:
    """Peak VRAM in MB since last reset_peak()."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


def gpu_mem_current() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024 * 1024)


@contextmanager
def timed(label: str, store: Optional[dict] = None):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if store is not None:
        store[label] = store.get(label, 0.0) + dt
