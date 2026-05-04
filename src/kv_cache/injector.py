"""Splice a doc-portion KVSlice onto an Evaluator-prefix DynamicCache.

This is where 70% of bugs in this project will live — get position_ids right.
The cache occupies positions [0, prefix_len + doc_len); the next-prefilled
tokens (EVAL_TAIL) must use position_ids continuing from prefix_len + doc_len.
"""
import torch
from transformers import DynamicCache

from .extractor import KVSlice


def build_spliced_cache(prefix_cache: DynamicCache, doc: KVSlice) -> DynamicCache:
    """Concatenate doc.keys/values onto the right of every layer of prefix_cache.

    Returns a new DynamicCache. We do NOT mutate prefix_cache in place because
    DynamicCache holds Python list refs and an in-place append would couple the
    two caches.
    """
    n_prefix = len(prefix_cache.key_cache)
    n_doc = len(doc.keys)
    if n_prefix != n_doc:
        raise AssertionError(f"layer count mismatch: prefix={n_prefix} doc={n_doc}")

    spliced = DynamicCache()
    for i in range(n_prefix):
        pk = prefix_cache.key_cache[i]
        pv = prefix_cache.value_cache[i]
        dk = doc.keys[i].to(pk.dtype).to(pk.device)
        dv = doc.values[i].to(pv.dtype).to(pv.device)
        # Sanity: heads (dim=1) and head_dim (dim=3) must match
        if pk.shape[1] != dk.shape[1] or pk.shape[3] != dk.shape[3]:
            raise AssertionError(
                f"layer {i} shape mismatch: prefix={tuple(pk.shape)} doc={tuple(dk.shape)}"
            )
        merged_k = torch.cat([pk, dk], dim=2)  # (B, H, P+D, head_dim)
        merged_v = torch.cat([pv, dv], dim=2)
        spliced.update(merged_k, merged_v, i)
    return spliced


def make_position_ids(
    prefix_len: int, doc_len: int, tail_len: int, device: torch.device
) -> torch.Tensor:
    """Position ids for the eval-tail tokens following a spliced cache.

    The cache spans positions [0, prefix_len + doc_len), so the new tail starts
    at prefix_len + doc_len.
    """
    start = prefix_len + doc_len
    return torch.arange(start, start + tail_len, device=device).unsqueeze(0)


def make_decode_position_ids(current_total_len: int, device: torch.device) -> torch.Tensor:
    """Position id for a single new token appended to a cache of length total_len."""
    return torch.tensor([[current_total_len]], device=device, dtype=torch.long)
