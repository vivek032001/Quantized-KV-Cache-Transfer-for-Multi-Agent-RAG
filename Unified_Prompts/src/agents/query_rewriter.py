"""Query rewriter agent.

For week 3 keep this as a pass-through (return the original query). Activate
the actual rewriting + reject-rewrite-retry loop in week 4 once core cache
transfer works.
"""
from typing import Optional

import torch

from src.agents.prompts import SYSTEM_REWRITER, llama3_chat
from src.model_loader import get_model_and_tokenizer

PASSTHROUGH = False   # flip to False in week 4


def run_rewriter(question: str, prior_eval_feedback: Optional[str] = None) -> str:
    if PASSTHROUGH:
        return question

    model, tok = get_model_and_tokenizer()
    user = f"Question: {question}"
    if prior_eval_feedback:
        user += f"\n\nPrior evaluator feedback (the previous retrieval was insufficient): {prior_eval_feedback}\n\nRewrite the query to fix this."
    from src.agents.prompts import generic_chat
    prompt = generic_chat(tok, SYSTEM_REWRITER, user)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = out[0, enc.input_ids.shape[1]:]
    text = tok.decode(new_tokens, skip_special_tokens=True).strip()
    return text or question
