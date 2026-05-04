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
    assert torch.allclose(a, b, atol=2e-2, rtol=0), \
        f"max abs diff = {(a - b).abs().max().item():.4f}"


def test_splice_matches_full_prefill_long():
    a, b = _splice_logits(
        "Paris is the capital of France. London is the capital of the United Kingdom. " * 16
    )
    assert torch.allclose(a, b, atol=3e-2, rtol=0), \
        f"max abs diff = {(a - b).abs().max().item():.4f}"


@pytest.mark.parametrize("prompt", [
    "Once upon a time in a far-off land, ",
    "The mitochondrion is the powerhouse of the cell. " * 6,
    "Q: What is 2+2? A: 4. Q: What is 3+5? A: 8. Q: What is 7+9? A: ",
])
def test_splice_matches_varied(prompt):
    a, b = _splice_logits(prompt)
    assert torch.allclose(a, b, atol=3e-2, rtol=0)
