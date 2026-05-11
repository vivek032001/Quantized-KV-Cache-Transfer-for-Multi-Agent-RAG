"""Shape and sanity helpers — most useful when debugging the canary test."""
from typing import List

import torch
from transformers import DynamicCache

from .extractor import KVSlice


def describe_cache(cache: DynamicCache) -> List[dict]:
    out = []
    for i, (k, v) in enumerate(zip(cache.key_cache, cache.value_cache)):
        out.append({
            "layer": i,
            "k_shape": tuple(k.shape),
            "v_shape": tuple(v.shape),
            "dtype": str(k.dtype),
            "device": str(k.device),
        })
    return out


def assert_compatible(slice_: KVSlice, model) -> None:
    """Verify a KVSlice matches the model's KV head/dim configuration."""
    cfg = model.config
    expected_heads = cfg.num_key_value_heads
    expected_dim = cfg.hidden_size // cfg.num_attention_heads
    expected_layers = cfg.num_hidden_layers
    if len(slice_.keys) != expected_layers:
        raise AssertionError(
            f"layer count mismatch: slice={len(slice_.keys)} model={expected_layers}"
        )
    k0 = slice_.keys[0]
    if k0.shape[1] != expected_heads:
        raise AssertionError(
            f"n_kv_heads mismatch: slice={k0.shape[1]} model={expected_heads} "
            "(remember Llama-3 uses GQA: num_key_value_heads != num_attention_heads)"
        )
    if k0.shape[3] != expected_dim:
        raise AssertionError(
            f"head_dim mismatch: slice={k0.shape[3]} model={expected_dim}"
        )


def cache_total_len(cache: DynamicCache) -> int:
    if not cache.key_cache:
        return 0
    return cache.key_cache[0].shape[2]
