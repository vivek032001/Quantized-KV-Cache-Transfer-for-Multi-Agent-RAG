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


def apply_quantization_rescue(kv_cache: tuple, mode='int4', blocksize: int = 64,
                              quant_type: str = 'nf4') -> tuple:
    """Rescue mechanism: introduce structured noise via 4-bit quantization.

    Input kv_cache is a tuple of (k, v) tuples per layer.
    quant_type='nf4' keeps this path consistent with quantize_slice()/the unit
    tests; bitsandbytes' quantize_4bit defaults to 'fp4', which is a different
    codebook and must not be mixed silently into results labeled INT4/NF4.
    """
    with torch.inference_mode():
        new_cache = []
        for layer in kv_cache:
            k, v = layer # Tensors are [batch, heads, seq, dim]

            if mode == 'int4':
                # Apply 4-bit quantization to the K and V tensors
                q_k, state_k = quantize_4bit(k.detach().contiguous(), blocksize=blocksize, quant_type=quant_type)
                q_v, state_v = quantize_4bit(v.detach().contiguous(), blocksize=blocksize, quant_type=quant_type)

                # Dequantize back to the model's hidden_dim for the forward pass
                k_final = dequantize_4bit(q_k, state_k).to(k.dtype)
                v_final = dequantize_4bit(q_v, state_v).to(v.dtype)
            else:
                k_final, v_final = k, v

            new_cache.append((k_final, v_final))
        return tuple(new_cache)


def _nf4_roundtrip_tensor(t: torch.Tensor, blocksize: int) -> torch.Tensor:
    """Quantize+dequantize a single tensor through NF4, preserving shape/dtype."""
    t = t.detach().contiguous()
    q_t, st = bnbF.quantize_nf4(t.view(-1), blocksize=blocksize)
    return bnbF.dequantize_nf4(q_t, st).view(t.shape).to(t.dtype)


def selective_quantize_slice(
    s: KVSlice,
    blocksize: int = 64,
    target: str = "kv",
    layers=None,
) -> KVSlice:
    """NF4 round-trip restricted to a subset of tensors — the mechanism probe.

    target: 'kv' (both), 'k' (keys only: perturbs where attention goes),
            'v' (values only: perturbs what gets read out).
    layers: list of layer indices to rescue, or None for all layers.

    With target='kv' and layers=None this is equivalent to
    dequantize_slice(quantize_slice(s)).
    """
    if target not in {"kv", "k", "v"}:
        raise ValueError(f"target must be 'kv', 'k' or 'v', got {target!r}")
    layer_set = set(range(len(s.keys))) if layers is None else set(layers)

    with torch.inference_mode():
        new_keys, new_values = [], []
        for i, (k, v) in enumerate(zip(s.keys, s.values)):
            do_layer = i in layer_set
            nk = _nf4_roundtrip_tensor(k, blocksize) if (do_layer and "k" in target) else k
            nv = _nf4_roundtrip_tensor(v, blocksize) if (do_layer and "v" in target) else v
            new_keys.append(nk)
            new_values.append(nv)
    return KVSlice(
        keys=new_keys, values=new_values,
        span_len=s.span_len, dtype=s.dtype, device=s.device,
    )


def gaussian_noise_slice(
    s: KVSlice,
    blocksize: int = 64,
    sigma_scale: float = 1.0,
    target: str = "kv",
    layers=None,
) -> KVSlice:
    """Control condition for the rescue mechanism: additive Gaussian noise with
    per-tensor std matched to the NF4 round-trip error of that same tensor.

    If matched Gaussian noise rescues judge consistency as well as NF4 does,
    the mechanism is generic noise regularization; if it doesn't, the
    structure of quantization error matters. Either way the comparison is the
    evidence, so the noise magnitude must be calibrated, not hand-picked.

    sigma_scale multiplies the matched std (1.0 = matched; ablate {0.5, 2.0}).
    target/layers restrict the perturbation the same way selective_quantize_slice
    does, so K/V and layer ablations have a matched-noise control too.
    """
    if target not in {"kv", "k", "v"}:
        raise ValueError(f"target must be 'kv', 'k' or 'v', got {target!r}")
    layer_set = set(range(len(s.keys))) if layers is None else set(layers)

    def _noise(t: torch.Tensor) -> torch.Tensor:
        t = t.detach().contiguous()
        q_t, st = bnbF.quantize_nf4(t.view(-1), blocksize=blocksize)
        err = bnbF.dequantize_nf4(q_t, st).view(t.shape).to(torch.float32) - t.to(torch.float32)
        sigma = err.std() * sigma_scale
        return (t.to(torch.float32) + torch.randn_like(err) * sigma).to(t.dtype)

    with torch.inference_mode():
        new_keys, new_values = [], []
        for i, (k, v) in enumerate(zip(s.keys, s.values)):
            do_layer = i in layer_set
            new_keys.append(_noise(k) if (do_layer and "k" in target) else k)
            new_values.append(_noise(v) if (do_layer and "v" in target) else v)
    return KVSlice(
        keys=new_keys, values=new_values,
        span_len=s.span_len, dtype=s.dtype, device=s.device,
    )
