"""Splice a doc-portion KVSlice onto an Evaluator-prefix DynamicCache.

This is where 70% of bugs in this project will live — get position_ids right.
The cache occupies positions [0, prefix_len + doc_len); the next-prefilled
tokens (EVAL_TAIL) must use position_ids continuing from prefix_len + doc_len.
"""
import torch
from transformers import DynamicCache

from .extractor import KVSlice


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(k, cos, sin):
    """Applies RoPE to a key/value tensor."""
    # k: [batch, heads, seq_len, head_dim]
    # cos, sin: [1, 1, seq_len, head_dim]
    return (k * cos) + (rotate_half(k) * sin)

def rerotate_slice(doc: KVSlice, old_offset: int, new_offset: int, model) -> KVSlice:
    """Corrects the RoPE rotation of a KV slice when moved to a new prefix length.
    
    Llama-3 encodes absolute position in the KV cache. If a doc was prefilled
    starting at 'old_offset' but is now being used starting at 'new_offset',
    we must shift the rotation by (new_offset - old_offset).
    """
    shift = new_offset - old_offset
    if shift == 0:
        return doc
        
    device = doc.keys[0].device
    dtype = doc.keys[0].dtype
    seq_len = doc.span_len

    # Build the constant shift rotation directly from the rotary embedding's
    # inv_freq buffer. We deliberately do NOT call rope.forward(): its signature
    # differs across architectures in transformers 4.44 (Llama-3 expects
    # position_ids and returns [1, seq, dim]; Qwen2's legacy path treats the
    # second arg as seq_len and returns [seq, dim], which corrupted the batch
    # dimension). inv_freq is a stable buffer on every RoPE module.
    rope = model.model.layers[0].self_attn.rotary_emb
    inv_freq = getattr(rope, "inv_freq", None)
    if inv_freq is None:  # some versions hold rotary_emb at the model level
        inv_freq = model.model.rotary_emb.inv_freq

    with torch.no_grad():
        inv_freq = inv_freq.to(device=device, dtype=torch.float32)   # [head_dim/2]
        # Signed shift so negative offsets rotate the correct direction.
        pos = torch.tensor([float(shift)], device=device)            # [1]
        freqs = torch.outer(pos, inv_freq)                           # [1, head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)                      # [1, head_dim]
        # [1, 1, 1, head_dim] -> broadcasts over [batch, heads, seq, head_dim]
        shift_cos = emb.cos()[None, None].to(dtype)
        shift_sin = emb.sin()[None, None].to(dtype)

    new_keys = []
    for i in range(len(doc.keys)):
        k = doc.keys[i]
        # Apply the CONSTANT shift rotation to every token in the slice
        k = apply_rotary_pos_emb(k, shift_cos, shift_sin)
        new_keys.append(k)
        
    return KVSlice(keys=new_keys, values=doc.values, span_len=seq_len, dtype=doc.dtype, device=doc.device)

def build_spliced_cache(prefix_cache: DynamicCache, doc: KVSlice) -> tuple:
    """Concatenate doc.keys/values onto the right of every layer."""
    n_prefix = len(prefix_cache.key_cache)
    
    layers = []
    for i in range(n_prefix):
        pk = prefix_cache.key_cache[i]
        pv = prefix_cache.value_cache[i]
        dk = doc.keys[i].to(pk.dtype).to(pk.device)
        dv = doc.values[i].to(pv.dtype).to(pv.device)
        
        merged_k = torch.cat([pk, dk], dim=2)
        merged_v = torch.cat([pv, dv], dim=2)
        layers.append((merged_k, merged_v))
        
    return tuple(layers)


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
