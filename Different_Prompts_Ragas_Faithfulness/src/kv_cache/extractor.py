"""Extract a contiguous token-span slice out of a DynamicCache, per layer."""
from dataclasses import dataclass
from typing import List

import torch
from transformers import DynamicCache


@dataclass
class KVSlice:
    """Per-layer K/V tensors for a contiguous token span.

    Each entry is shaped (batch, n_kv_heads, span_len, head_dim).
    """
    keys: List[torch.Tensor]
    values: List[torch.Tensor]
    span_len: int
    dtype: torch.dtype
    device: torch.device


def extract_span(cache: DynamicCache, start: int, end: int) -> KVSlice:
    """Slice the [start, end) token range out of every layer of `cache`."""
    if start >= end:
        raise ValueError(f"empty span: start={start}, end={end}")
    keys, values = [], []
    for k, v in zip(cache.key_cache, cache.value_cache):
        keys.append(k[:, :, start:end, :].detach().contiguous())
        values.append(v[:, :, start:end, :].detach().contiguous())
    return KVSlice(
        keys=keys,
        values=values,
        span_len=end - start,
        dtype=keys[0].dtype,
        device=keys[0].device,
    )
