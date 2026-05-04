"""Cache extraction returns correct shapes and respects GQA."""
import pytest
import torch

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="CUDA required")


def test_extract_span_basic():
    from transformers import DynamicCache
    from src.kv_cache.extractor import extract_span

    cache = DynamicCache()
    B, H, S, D = 1, 8, 64, 128
    for layer in range(4):
        k = torch.randn(B, H, S, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H, S, D, dtype=torch.bfloat16, device="cuda")
        cache.update(k, v, layer)

    s = extract_span(cache, 10, 30)
    assert s.span_len == 20
    assert s.keys[0].shape == (B, H, 20, D)
    assert len(s.keys) == 4


def test_extract_invalid_span():
    from transformers import DynamicCache
    from src.kv_cache.extractor import extract_span
    cache = DynamicCache()
    cache.update(
        torch.randn(1, 8, 16, 128, dtype=torch.bfloat16, device="cuda"),
        torch.randn(1, 8, 16, 128, dtype=torch.bfloat16, device="cuda"),
        0,
    )
    with pytest.raises(ValueError):
        extract_span(cache, 5, 5)


def test_splice_then_dequantize_roundtrip():
    from transformers import DynamicCache
    from src.kv_cache.extractor import extract_span
    from src.kv_cache.injector import build_spliced_cache
    from src.kv_cache.quantizer import dequantize_slice, quantize_slice

    prefix_cache = DynamicCache()
    doc_cache = DynamicCache()
    for layer in range(2):
        prefix_cache.update(
            torch.randn(1, 8, 5, 128, dtype=torch.bfloat16, device="cuda"),
            torch.randn(1, 8, 5, 128, dtype=torch.bfloat16, device="cuda"),
            layer,
        )
        doc_cache.update(
            torch.randn(1, 8, 12, 128, dtype=torch.bfloat16, device="cuda"),
            torch.randn(1, 8, 12, 128, dtype=torch.bfloat16, device="cuda"),
            layer,
        )

    doc_slice = extract_span(doc_cache, 0, 12)
    q = quantize_slice(doc_slice, blocksize=64)
    d = dequantize_slice(q)
    spliced = build_spliced_cache(prefix_cache, d)
    assert spliced.key_cache[0].shape == (1, 8, 5 + 12, 128)
