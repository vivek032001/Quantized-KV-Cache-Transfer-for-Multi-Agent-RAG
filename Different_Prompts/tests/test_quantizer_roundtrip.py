"""NF4 round-trip on synthetic KV-shaped tensors.

Verifies the quantizer preserves shape and stays within expected error bands.
"""
import pytest
import torch

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="CUDA required for bnb")


def test_roundtrip_preserves_shape_bf16():
    from src.kv_cache.extractor import KVSlice
    from src.kv_cache.quantizer import dequantize_slice, quantize_slice

    n_layers, B, H, S, D = 4, 1, 8, 256, 128
    keys = [torch.randn(B, H, S, D, dtype=torch.bfloat16, device="cuda") for _ in range(n_layers)]
    values = [torch.randn(B, H, S, D, dtype=torch.bfloat16, device="cuda") for _ in range(n_layers)]
    slice_ = KVSlice(keys=keys, values=values, span_len=S, dtype=torch.bfloat16, device=torch.device("cuda"))

    q = quantize_slice(slice_, blocksize=64)
    d = dequantize_slice(q)

    assert len(d.keys) == n_layers
    assert d.keys[0].shape == (B, H, S, D)
    assert d.keys[0].dtype == torch.bfloat16


def test_roundtrip_error_in_band():
    from src.kv_cache.extractor import KVSlice
    from src.kv_cache.quantizer import dequantize_slice, quantize_slice

    torch.manual_seed(0)
    keys = [torch.randn(1, 8, 512, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    values = [torch.randn(1, 8, 512, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    slice_ = KVSlice(keys=keys, values=values, span_len=512, dtype=torch.bfloat16, device=torch.device("cuda"))

    q = quantize_slice(slice_, blocksize=64)
    d = dequantize_slice(q)

    for orig, restored in zip(slice_.keys, d.keys):
        rel = (orig - restored).norm() / orig.norm()
        # NF4 on KV tensors should land in ~1-15% relative L2 error
        assert rel.item() < 0.20, f"L2 rel error too high: {rel.item():.4f}"


@pytest.mark.parametrize("blocksize", [64, 128])
def test_blocksize_variants(blocksize):
    from src.kv_cache.extractor import KVSlice
    from src.kv_cache.quantizer import dequantize_slice, quantize_slice

    keys = [torch.randn(1, 8, 256, 128, dtype=torch.bfloat16, device="cuda")]
    values = [torch.randn(1, 8, 256, 128, dtype=torch.bfloat16, device="cuda")]
    s = KVSlice(keys=keys, values=values, span_len=256, dtype=torch.bfloat16, device=torch.device("cuda"))
    q = quantize_slice(s, blocksize=blocksize)
    d = dequantize_slice(q)
    assert d.keys[0].shape == s.keys[0].shape


def test_gaussian_noise_matches_nf4_error_magnitude():
    """The 'noise' control must inject noise whose std matches the NF4
    round-trip error std within a factor of ~1.5 — otherwise the control
    doesn't control for anything."""
    from src.kv_cache.extractor import KVSlice
    from src.kv_cache.quantizer import (
        dequantize_slice,
        gaussian_noise_slice,
        quantize_slice,
    )

    torch.manual_seed(0)
    keys = [torch.randn(1, 8, 512, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    values = [torch.randn(1, 8, 512, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    s = KVSlice(keys=keys, values=values, span_len=512, dtype=torch.bfloat16, device=torch.device("cuda"))

    noisy = gaussian_noise_slice(s, blocksize=64)
    dq = dequantize_slice(quantize_slice(s, blocksize=64))

    assert noisy.keys[0].shape == s.keys[0].shape
    assert noisy.keys[0].dtype == s.keys[0].dtype
    assert noisy.span_len == s.span_len

    for orig, gauss, quant in zip(s.keys, noisy.keys, dq.keys):
        gauss_err = (gauss.float() - orig.float()).std()
        quant_err = (quant.float() - orig.float()).std()
        ratio = (gauss_err / quant_err).item()
        assert 0.66 < ratio < 1.5, f"noise magnitude mismatched: ratio={ratio:.3f}"


def test_selective_rescue_targets_and_layers():
    """selective_quantize_slice must perturb ONLY the requested tensors."""
    from src.kv_cache.extractor import KVSlice
    from src.kv_cache.quantizer import selective_quantize_slice

    torch.manual_seed(0)
    n_layers = 4
    keys = [torch.randn(1, 8, 64, 128, dtype=torch.bfloat16, device="cuda") for _ in range(n_layers)]
    values = [torch.randn(1, 8, 64, 128, dtype=torch.bfloat16, device="cuda") for _ in range(n_layers)]
    s = KVSlice(keys=keys, values=values, span_len=64, dtype=torch.bfloat16, device=torch.device("cuda"))

    # keys-only on layers {1, 2}
    out = selective_quantize_slice(s, blocksize=64, target="k", layers=[1, 2])
    for i in range(n_layers):
        k_changed = not torch.equal(out.keys[i], s.keys[i])
        v_changed = not torch.equal(out.values[i], s.values[i])
        assert v_changed is False, f"layer {i}: values must never change with target='k'"
        assert k_changed is (i in {1, 2}), f"layer {i}: key perturbation mismatch"

    # values-only, all layers
    out_v = selective_quantize_slice(s, blocksize=64, target="v", layers=None)
    for i in range(n_layers):
        assert torch.equal(out_v.keys[i], s.keys[i])
        assert not torch.equal(out_v.values[i], s.values[i])

    # kv + all layers must match the plain round-trip
    from src.kv_cache.quantizer import dequantize_slice, quantize_slice
    full = selective_quantize_slice(s, blocksize=64, target="kv", layers=None)
    ref = dequantize_slice(quantize_slice(s, blocksize=64))
    for i in range(n_layers):
        assert torch.allclose(full.keys[i].float(), ref.keys[i].float(), atol=1e-3)
