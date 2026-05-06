"""Evaluator agent — the place where the bias hypothesis is tested.

Three modes:
  - 'text': re-prefill the entire context (slow, baseline)
  - 'fp16': consume Retriever's KV slice directly (fast, biased)
  - 'int4': NF4-quantize+dequantize the slice before splicing (fast + regularized)
"""
from typing import List

import torch
from transformers import DynamicCache

from src.agents._decode import greedy_continue_from_logits
from src.agents.prompts import EVAL_TAIL, SYSTEM_EVALUATOR, llama3_chat
from src.kv_cache.extractor import KVSlice
from src.kv_cache.injector import build_spliced_cache, make_position_ids
from src.kv_cache.quantizer import dequantize_slice, quantize_slice
from src.model_loader import get_model_and_tokenizer


from src.agents.common import format_agent_prefix

def _eval_prefix(query: str) -> str:
    return format_agent_prefix(SYSTEM_EVALUATOR, query)


def _eval_tail() -> str:
    return EVAL_TAIL + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def _parse_decision(text: str) -> str:
    return "YES" if text.strip().upper().startswith("YES") else "NO"


def run_evaluator(
    query: str,
    doc_slice: KVSlice,
    mode: str,
    blocksize: int = 64,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> dict:
    """Evaluator with KV cache transfer. mode in {'fp16', 'int4'}."""
    if mode not in {"fp16", "int4"}:
        raise ValueError(f"run_evaluator does not handle mode={mode!r}; use run_evaluator_text")

    model, tok = get_model_and_tokenizer()

    if mode == "int4":
        q = quantize_slice(doc_slice, blocksize=blocksize)
        doc_slice = dequantize_slice(q)

    # 1) prefill prefix
    prefix_str = _eval_prefix(query)
    enc_prefix = tok(prefix_str, return_tensors="pt", add_special_tokens=False).to(model.device)
    prefix_cache = DynamicCache()
    with torch.inference_mode():
        _ = model(**enc_prefix, past_key_values=prefix_cache, use_cache=True)
    prefix_len = enc_prefix.input_ids.shape[1]

    # 2) splice doc cache onto prefix
    spliced = build_spliced_cache(prefix_cache, doc_slice)

    # 3) prefill EVAL_TAIL with explicit position ids and attention mask
    tail_str = _eval_tail()
    tail_ids = tok(tail_str, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    
    total_len = prefix_len + doc_slice.span_len + tail_ids.shape[1]
    attn_mask = torch.ones((1, total_len), device=model.device, dtype=torch.long)
    pos_ids = make_position_ids(prefix_len, doc_slice.span_len, tail_ids.shape[1], model.device)
    
    with torch.inference_mode():
        out = model(
            input_ids=tail_ids,
            position_ids=pos_ids,
            attention_mask=attn_mask,
            past_key_values=spliced,
            use_cache=True,
        )
    bootstrap_logits = out.logits[0, -1]

    # 4) decode from cache + bootstrap logits
    text = greedy_continue_from_logits(
        model, tok, out.past_key_values, bootstrap_logits,
        max_new_tokens=max_new_tokens, temperature=temperature,
    )
    return {"decision": _parse_decision(text), "raw": text}


def run_evaluator_text(
    query: str,
    docs: List[str],
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> dict:
    """Text-passing baseline: re-prefill the full context with model.generate."""
    model, tok = get_model_and_tokenizer()
    docs_block = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(docs))
    user = f"Query: {query}\n\nPassages:\n{docs_block}\n\nAre the above passages sufficient to answer the query? Answer:"
    prompt = llama3_chat(SYSTEM_EVALUATOR, user)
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
    text = tok.decode(new_tokens, skip_special_tokens=True)
    return {"decision": _parse_decision(text), "raw": text}
