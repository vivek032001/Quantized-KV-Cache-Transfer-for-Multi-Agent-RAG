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
    from bitsandbytes.functional import quantize_4bit, dequantize_4bit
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

def apply_quantization_rescue(kv_cache: tuple, mode='int4') -> tuple:
    """Rescue mechanism: Introduce stochastic noise via 4-bit quantization.

    This breaks the Retriever's attention bias by 'blurring' the inherited weights.
    Input kv_cache is a tuple of (k, v) tuples per layer.

    Kept for backward compatibility; delegates to apply_cache_perturbation.
    """
    return apply_cache_perturbation(kv_cache, mode=mode)


# ---------------------------------------------------------------------------
# Matched-magnitude perturbation controls.
#
# The central scientific question is whether the INT4 "rescue" is specific to
# quantization or is just generic noise of a given magnitude destabilizing
# fragile (low-margin) decisions. To answer it, we perturb the transferred
# cache with NON-quantization noise calibrated to the SAME mean-squared error
# as the INT4 dequantization round-trip, per tensor. If matched Gaussian noise
# reproduces the rescue, the effect is generic (H2); if INT4 specifically beats
# matched Gaussian, quantization structure matters (H1).
# ---------------------------------------------------------------------------

PERTURB_MODES = ("int4", "gauss_matched", "dropout_matched", "int8")


def _int4_roundtrip(t: torch.Tensor) -> torch.Tensor:
    q, state = quantize_4bit(t.detach().contiguous())
    return dequantize_4bit(q, state).view_as(t).to(t.dtype)


def _int4_mse(t: torch.Tensor) -> torch.Tensor:
    """Per-tensor MSE introduced by the INT4 round-trip (the noise magnitude)."""
    dq = _int4_roundtrip(t).float()
    return torch.mean((dq - t.float()) ** 2)


def _gauss_matched(t: torch.Tensor) -> torch.Tensor:
    """Additive Gaussian noise with variance == INT4 round-trip MSE."""
    mse = _int4_mse(t)
    noise = torch.randn_like(t.float()) * torch.sqrt(mse.clamp_min(0))
    return (t.float() + noise).to(t.dtype)


def _dropout_matched(t: torch.Tensor) -> torch.Tensor:
    """Randomly zero a fraction p of entries, with p chosen so the induced MSE
    (= p * E[t^2]) matches the INT4 round-trip MSE."""
    mse = _int4_mse(t)
    msq = torch.mean(t.float() ** 2) + 1e-12
    p = float((mse / msq).clamp(0.0, 1.0))
    mask = (torch.rand_like(t.float()) > p).to(t.float())
    return (t.float() * mask).to(t.dtype)


def _int8_roundtrip(t: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 round-trip (a milder-quantization dose point)."""
    tf = t.float()
    scale = tf.abs().max().clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(tf / scale), -127, 127)
    return (q * scale).to(t.dtype)


def apply_cache_perturbation(kv_cache: tuple, mode: str = "int4") -> tuple:
    """Perturb a transferred KV cache, per layer.

    Modes:
      'fp16'            : pass-through (no perturbation).
      'int4'            : NF4 quantize/dequantize round-trip (the rescue).
      'int8'            : milder INT8 round-trip (dose-response point).
      'gauss_matched'   : additive Gaussian noise matched to the INT4 MSE.
      'dropout_matched' : random zeroing matched to the INT4 MSE.

    Input kv_cache is a tuple of (k, v) tensor pairs per layer, each
    [batch, heads, seq, dim]. Returns a tuple of the same structure.
    """
    fns = {
        "int4": _int4_roundtrip,
        "int8": _int8_roundtrip,
        "gauss_matched": _gauss_matched,
        "dropout_matched": _dropout_matched,
    }
    if mode == "fp16":
        return tuple(kv_cache)
    if mode not in fns:
        raise ValueError(f"unknown perturbation mode {mode!r}; "
                         f"expected one of {('fp16',) + tuple(fns)}")
    fn = fns[mode]
    with torch.inference_mode():
        return tuple((fn(k), fn(v)) for k, v in kv_cache)
