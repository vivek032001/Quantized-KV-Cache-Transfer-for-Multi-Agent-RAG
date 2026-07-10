"""Evaluator agent — the place where the bias hypothesis is tested.

Four modes:
  - 'text': re-prefill the entire context (slow, baseline)
  - 'fp16': consume Retriever's KV slice directly (fast, biased)
  - 'int4': NF4-quantize+dequantize the slice before splicing (fast + regularized)
  - 'noise': additive Gaussian noise matched to the NF4 error (control for int4)
"""
from typing import List

import torch
from transformers import DynamicCache

from src.agents._decode import greedy_continue_from_logits
from src.agents.prompts import EVAL_TAIL, SYSTEM_EVALUATOR, SYSTEM_CRITICAL_JUDGE, llama3_chat
from src.kv_cache.extractor import KVSlice
from src.kv_cache.injector import build_spliced_cache, make_position_ids, rerotate_slice
from src.kv_cache.quantizer import (
    dequantize_slice,
    gaussian_noise_slice,
    quantize_slice,
    selective_quantize_slice,
)
from src.model_loader import get_model_and_tokenizer
from src.utils.spec import parse_layer_spec

CACHE_MODES = {"fp16", "int4", "noise"}


def _apply_condition(
    doc_slice: KVSlice,
    mode: str,
    blocksize: int = 64,
    rescue_target: str = "kv",
    rescue_layers=None,
) -> KVSlice:
    """Transform the transferred slice per experimental condition.

    rescue_target/rescue_layers restrict WHICH tensors get perturbed (mechanism
    ablations): 'k'/'v'/'kv' and a layer spec ("0-7", [0,1], None=all).
    """
    if mode == "fp16":
        return doc_slice
    layers = parse_layer_spec(rescue_layers, n_layers=len(doc_slice.keys))
    if mode == "int4":
        if rescue_target == "kv" and layers is None:
            return dequantize_slice(quantize_slice(doc_slice, blocksize=blocksize))
        return selective_quantize_slice(
            doc_slice, blocksize=blocksize, target=rescue_target, layers=layers
        )
    if mode == "noise":
        return gaussian_noise_slice(
            doc_slice, blocksize=blocksize, target=rescue_target, layers=layers
        )
    raise ValueError(f"unknown cache mode: {mode!r}")


def _decision_distribution(logits: torch.Tensor, tok, top_k: int = 20) -> dict:
    """Summarize the judge's next-token distribution at the decision position.

    Returns P(YES) and P(NO) (summed over common tokenizations) plus the top-k
    (id, logprob) pairs so downstream analysis can compute divergences without
    storing the full vocab. This turns the binary decision into a continuous
    signal — far more statistical power per question than YES/NO alone.
    """
    logprobs = torch.log_softmax(logits.float(), dim=-1)

    def _first_ids(variants) -> list:
        ids = set()
        for v in variants:
            enc = tok(v, add_special_tokens=False).input_ids
            if enc:
                ids.add(enc[0])
        return sorted(ids)

    yes_ids = _first_ids(["YES", " YES", "Yes", " Yes", "yes", " yes"])
    no_ids = _first_ids(["NO", " NO", "No", " No", "no", " no"])

    def _prob(ids: list) -> float:
        if not ids:
            return 0.0
        return float(torch.logsumexp(logprobs[ids], dim=0).exp())

    top = torch.topk(logprobs, min(top_k, logprobs.shape[-1]))
    return {
        "p_yes": _prob(yes_ids),
        "p_no": _prob(no_ids),
        "top_ids": top.indices.tolist(),
        "top_logprobs": [round(float(x), 4) for x in top.values],
    }

def format_agent_prefix(tokenizer, system_prompt: str, query: str) -> str:
    """Format a consistent prefix using the model's own chat template."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Query: {query}\n\nPassages:\n"},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def _eval_prefix(tok, query: str) -> str:
    sys_prompt = SYSTEM_CRITICAL_JUDGE.format(query=query)
    return format_agent_prefix(tok, sys_prompt, query)


def _eval_tail(tok) -> str:
    return EVAL_TAIL


def _parse_decision(text: str) -> str:
    return "YES" if text.strip().upper().startswith("YES") else "NO"


def run_evaluator(
    query: str,
    doc_slice: KVSlice,
    mode: str,
    old_offset: int = 0,
    blocksize: int = 64,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    rescue_target: str = "kv",
    rescue_layers=None,
) -> dict:
    """Evaluator with KV cache transfer. mode in {'fp16', 'int4', 'noise'}."""
    if mode not in CACHE_MODES:
        raise ValueError(f"run_evaluator does not handle mode={mode!r}; use run_evaluator_text")

    model, tok = get_model_and_tokenizer()
    doc_slice = _apply_condition(doc_slice, mode, blocksize=blocksize,
                                 rescue_target=rescue_target, rescue_layers=rescue_layers)

    # 1) prefill prefix
    prefix_str = _eval_prefix(tok, query)
    enc_prefix = tok(prefix_str, return_tensors="pt", add_special_tokens=False).to(model.device)
    prefix_cache = DynamicCache()
    with torch.inference_mode():
        _ = model(**enc_prefix, past_key_values=prefix_cache, use_cache=True)
    prefix_len = enc_prefix.input_ids.shape[1]
    
    # 2) Re-rotate the doc slice if needed
    doc_slice = rerotate_slice(doc_slice, old_offset, prefix_len, model)

    # 3) splice doc cache onto prefix
    spliced = build_spliced_cache(prefix_cache, doc_slice)

    # 4) prefill EVAL_TAIL
    tail_str = _eval_tail(tok)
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
    decision_probs = _decision_distribution(bootstrap_logits, tok)

    # 5) decode
    text = greedy_continue_from_logits(
        model, tok, out.past_key_values, bootstrap_logits,
        max_new_tokens=max_new_tokens, temperature=temperature,
    )
    return {"decision": _parse_decision(text), "raw": text, "decision_probs": decision_probs}


def run_evaluator_text(
    query: str,
    docs: List[str],
    max_new_tokens: int = 32,
    temperature: float = 0.0,
) -> dict:
    """Text-passing baseline."""
    model, tok = get_model_and_tokenizer()
    prefix_str = _eval_prefix(tok, query)
    docs_block = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(docs))
    tail_str = _eval_tail(tok)

    full_prompt = prefix_str + docs_block + tail_str

    enc = tok(full_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=temperature if temperature > 0.0 else 1.0,
            pad_token_id=tok.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    new_tokens = out.sequences[0, enc.input_ids.shape[1]:]
    text = tok.decode(new_tokens, skip_special_tokens=True)
    # scores[0] = logits for the first generated token — the decision position
    decision_probs = _decision_distribution(out.scores[0][0], tok) if out.scores else None
    return {"decision": _parse_decision(text), "raw": text, "decision_probs": decision_probs}


def run_evaluator_cross(
    query: str,
    doc_slice_a: KVSlice,
    doc_b_text: str,
    mode: str,
    old_offset: int = 0,
    blocksize: int = 64,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    rescue_target: str = "kv",
    rescue_layers=None,
) -> dict:
    """Evaluator with Cross-Candidate Interaction: Cache(A) + Text(B)."""
    if mode not in CACHE_MODES:
        raise ValueError(f"run_evaluator_cross does not handle mode={mode!r}; use run_evaluator_text")

    model, tok = get_model_and_tokenizer()
    doc_slice_a = _apply_condition(doc_slice_a, mode, blocksize=blocksize,
                                   rescue_target=rescue_target, rescue_layers=rescue_layers)

    # 1) prefill prefix
    prefix_str = _eval_prefix(tok, query)
    enc_prefix = tok(prefix_str, return_tensors="pt", add_special_tokens=False).to(model.device)
    prefix_cache = DynamicCache()
    with torch.inference_mode():
        _ = model(**enc_prefix, past_key_values=prefix_cache, use_cache=True)
    prefix_len = enc_prefix.input_ids.shape[1]
    
    # 2) Re-rotate doc_a slice
    doc_slice_a = rerotate_slice(doc_slice_a, old_offset, prefix_len, model)

    # 3) splice doc_a cache onto prefix
    spliced = build_spliced_cache(prefix_cache, doc_slice_a)

    # 4) Feed Document B as text + EVAL_TAIL
    doc_b_block = f"\n\n[2] {doc_b_text}"
    tail_str = doc_b_block + _eval_tail(tok)
    tail_ids = tok(tail_str, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    
    total_len = prefix_len + doc_slice_a.span_len + tail_ids.shape[1]
    attn_mask = torch.ones((1, total_len), device=model.device, dtype=torch.long)
    pos_ids = make_position_ids(prefix_len, doc_slice_a.span_len, tail_ids.shape[1], model.device)
    
    with torch.inference_mode():
        out = model(
            input_ids=tail_ids,
            position_ids=pos_ids,
            attention_mask=attn_mask,
            past_key_values=spliced,
            use_cache=True,
        )
    bootstrap_logits = out.logits[0, -1]
    decision_probs = _decision_distribution(bootstrap_logits, tok)

    text = greedy_continue_from_logits(
        model, tok, out.past_key_values, bootstrap_logits,
        max_new_tokens=max_new_tokens, temperature=temperature,
    )
    return {"decision": _parse_decision(text), "raw": text, "decision_probs": decision_probs}
