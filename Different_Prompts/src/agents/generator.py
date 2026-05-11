"""Generator agent: synthesizes the final answer from approved docs."""
from typing import List

import torch

from src.agents.prompts import SYSTEM_GENERATOR, llama3_chat
from src.model_loader import get_model_and_tokenizer


def run_generator(
    question: str,
    docs: List[str],
    max_new_tokens: int = 128,
    temperature: float = 0.0,
) -> str:
    model, tok = get_model_and_tokenizer()
    docs_block = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(docs))
    user = f"Question: {question}\n\nPassages:\n{docs_block}\n\nAnswer:"
    from src.agents.prompts import generic_chat
    prompt = generic_chat(tok, SYSTEM_GENERATOR, user)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=temperature if temperature > 0.0 else 1.0,
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = out[0, enc.input_ids.shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()
