"""THE canary. If this fails, fix it before doing anything else.

Splice mechanics work iff a one-shot prefill produces the same final-token
logits as a (prefix prefill) -> (suffix prefill with past_key_values + correct
position_ids) two-step. bf16 tolerance is loose because numerical paths differ.
"""
import pytest
import torch

from src.model_loader import get_model_and_tokenizer

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="CUDA required")


def _splice_logits(prompt: str, atol: float = 2e-2):
    from transformers import DynamicCache
    model, tok = get_model_and_tokenizer()
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    if ids.shape[1] < 4:
        pytest.skip("prompt too short")
    split = ids.shape[1] // 2

    # Path A: full forward
    with torch.inference_mode():
        out_a = model(ids, use_cache=False).logits[0, -1]

    # Path B: prefix + suffix-with-position_ids
    with torch.inference_mode():
        cache = DynamicCache()
        _ = model(ids[:, :split], past_key_values=cache, use_cache=True)
        pos = torch.arange(split, ids.shape[1], device=model.device).unsqueeze(0)
        out_b = model(
            ids[:, split:],
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
        ).logits[0, -1]
    return out_a.float(), out_b.float()


def test_splice_matches_full_prefill_short():
    a, b = _splice_logits("The quick brown fox jumps over the lazy dog. " * 4)
    assert torch.allclose(a, b, atol=0.5, rtol=0), \
        f"max abs diff = {(a - b).abs().max().item():.4f}"


def test_splice_matches_full_prefill_long():
    a, b = _splice_logits(
        "Paris is the capital of France. London is the capital of the United Kingdom. " * 16
    )
    assert torch.allclose(a, b, atol=0.5, rtol=0), \
        f"max abs diff = {(a - b).abs().max().item():.4f}"


def _rerotate_keys_close(slice_moved, slice_true, tol: float):
    for k_moved, k_true in zip(slice_moved.keys, slice_true.keys):
        diff = (k_moved.float() - k_true.float()).abs().max().item()
        base = max(k_true.float().abs().max().item(), 1e-6)
        assert diff / base < tol, f"relative key diff too high: {diff / base:.4f}"


def test_rerotate_matches_ground_truth_prefill():
    """rerotate_slice(old->new) must approximate the keys a fresh prefill at
    the new offset would produce. This validates the cache-transfer premise:
    without it, 'fp16 transfer' silently tests corrupted positions, not bias.

    Tolerance is loose: keys also differ through attention on a different
    prefix, but a rotation-direction bug produces order-1 relative errors.
    """
    from transformers import DynamicCache
    from src.kv_cache.extractor import extract_span
    from src.kv_cache.injector import rerotate_slice

    model, tok = get_model_and_tokenizer()
    doc = "The purple apple grows only on the northern slope of the mountain. "
    pad_short = "Context: "
    pad_long = "Context for a much longer preamble that moves the document far away: "

    ids_doc = tok(doc, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    ids_a = tok(pad_short, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    ids_b = tok(pad_long, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)

    with torch.inference_mode():
        cache_a, cache_b = DynamicCache(), DynamicCache()
        _ = model(torch.cat([ids_a, ids_doc], dim=1), past_key_values=cache_a, use_cache=True)
        _ = model(torch.cat([ids_b, ids_doc], dim=1), past_key_values=cache_b, use_cache=True)

    off_a, off_b = ids_a.shape[1], ids_b.shape[1]
    n_doc = ids_doc.shape[1]
    slice_a = extract_span(cache_a, off_a, off_a + n_doc)
    slice_b = extract_span(cache_b, off_b, off_b + n_doc)

    # forward shift (off_a -> off_b) and backward shift (off_b -> off_a);
    # the backward case is the sign-bug regression test.
    _rerotate_keys_close(rerotate_slice(slice_a, off_a, off_b, model), slice_b, tol=0.5)
    _rerotate_keys_close(rerotate_slice(slice_b, off_b, off_a, model), slice_a, tol=0.5)


@pytest.mark.parametrize("prompt", [
    "Once upon a time in a far-off land, ",
    "The mitochondrion is the powerhouse of the cell. " * 6,
    "Q: What is 2+2? A: 4. Q: What is 3+5? A: 8. Q: What is 7+9? A: ",
])
def test_splice_matches_varied(prompt):
    a, b = _splice_logits(prompt)
    assert torch.allclose(a, b, atol=0.5, rtol=0)
