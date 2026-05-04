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


@pytest.mark.parametrize("blocksize", [32, 64, 128])
def test_blocksize_variants(blocksize):
    from src.kv_cache.extractor import KVSlice
    from src.kv_cache.quantizer import dequantize_slice, quantize_slice

    keys = [torch.randn(1, 8, 256, 128, dtype=torch.bfloat16, device="cuda")]
    values = [torch.randn(1, 8, 256, 128, dtype=torch.bfloat16, device="cuda")]
    s = KVSlice(keys=keys, values=values, span_len=256, dtype=torch.bfloat16, device=torch.device("cuda"))
    q = quantize_slice(s, blocksize=blocksize)
    d = dequantize_slice(q)
    assert d.keys[0].shape == s.keys[0].shape
