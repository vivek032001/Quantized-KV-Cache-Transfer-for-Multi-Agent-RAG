import torch
from src.model_loader import get_model_and_tokenizer
from transformers import DynamicCache

model, tok = get_model_and_tokenizer()
ids = tok("The quick brown fox jumps over the lazy dog. " * 4, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
split = ids.shape[1] // 2

with torch.inference_mode():
    out_a = model(ids, use_cache=False).logits[0, -1]
    
    cache = DynamicCache()
    _ = model(ids[:, :split], past_key_values=cache, use_cache=True)
    out_b_no_pos = model(ids[:, split:], past_key_values=cache, use_cache=True).logits[0, -1]

    pos = torch.arange(split, ids.shape[1], device=model.device).unsqueeze(0)
    out_b_with_pos = model(ids[:, split:], position_ids=pos, past_key_values=cache, use_cache=True).logits[0, -1]

print("Max abs diff (no pos):", (out_a - out_b_no_pos).abs().max().item())
print("Max abs diff (with pos):", (out_a - out_b_with_pos).abs().max().item())
