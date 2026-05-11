"""NF4 quantize/dequantize round-trip for a KVSlice via bitsandbytes.

This is the project's core experimental knob. Block size 64 is the QLoRA sweet
spot; ablate {32, 64, 128} in week 5.

Note: bitsandbytes requires CUDA. There is no CPU fallback for quantize_nf4.
"""
from dataclasses import dataclass
from typing import List, Tuple

import torch

try:
    import bitsandbytes.functional as bnbF
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "bitsandbytes is required. Install with `pip install bitsandbytes==0.44.1`. "
        "Note: CUDA-only; no CPU fallback exists for NF4 quantization."
    ) from e

from .extractor import KVSlice


@dataclass
class QuantizedKVSlice:
    q_keys: List[torch.Tensor]   # uint8 packed (two 4-bit values per byte)
    q_values: List[torch.Tensor]
    k_states: list                # bnb QuantState objects per layer
    v_states: list
    shapes: List[Tuple[int, int, int, int]]  # original (B, H, S, D) per layer
    dtype: torch.dtype
    device: torch.device
    span_len: int
    blocksize: int


def quantize_slice(s: KVSlice, blocksize: int = 64) -> QuantizedKVSlice:
    """Block-wise NF4 quantize every layer of a KVSlice.

    Tensors are flattened to 1D before quantizing — avoids stride bugs and
    makes blocksize behavior unambiguous. We persist the original shape to
    restore on dequantize.
    """
    qk, qv, sk, sv, shapes = [], [], [], [], []
    for k, v in zip(s.keys, s.values):
        shapes.append(tuple(k.shape))
        qk_l, sk_l = bnbF.quantize_nf4(k.detach().contiguous().view(-1), blocksize=blocksize)
        qv_l, sv_l = bnbF.quantize_nf4(v.detach().contiguous().view(-1), blocksize=blocksize)
        qk.append(qk_l)
        qv.append(qv_l)
        sk.append(sk_l)
        sv.append(sv_l)
    return QuantizedKVSlice(
        q_keys=qk, q_values=qv,
        k_states=sk, v_states=sv,
        shapes=shapes,
        dtype=s.dtype, device=s.device,
        span_len=s.span_len,
        blocksize=blocksize,
    )


def dequantize_slice(q: QuantizedKVSlice) -> KVSlice:
    """NF4 → bf16/fp16 round trip; restores original (B, H, S, D) shape."""
    keys, values = [], []
    for qk_l, sk_l, qv_l, sv_l, shape in zip(
        q.q_keys, q.k_states, q.q_values, q.v_states, q.shapes
    ):
        k = bnbF.dequantize_nf4(qk_l, sk_l).view(shape).to(q.dtype)
        v = bnbF.dequantize_nf4(qv_l, sv_l).view(shape).to(q.dtype)
        keys.append(k)
        values.append(v)
    return KVSlice(
        keys=keys, values=values,
        span_len=q.span_len,
        dtype=q.dtype, device=q.device,
    )


def slice_bytes(s: KVSlice) -> int:
    """fp16/bf16 byte cost of a KVSlice (for VRAM accounting)."""
    bpe = 2
    total = 0
    for k, v in zip(s.keys, s.values):
        total += k.numel() * bpe + v.numel() * bpe
    return total


def quantized_bytes(q: QuantizedKVSlice) -> int:
    """Approximate NF4 byte cost: packed nibbles + absmax scales."""
    total = 0
    for qk_l, qv_l, sk_l, sv_l in zip(q.q_keys, q.q_values, q.k_states, q.v_states):
        # uint8 packed (numel = ceil(orig/2))
        total += qk_l.numel() + qv_l.numel()
        # fp32 absmax scales: orig_numel / blocksize per K and per V
        total += sk_l.absmax.numel() * 4 + sv_l.absmax.numel() * 4
    return total
