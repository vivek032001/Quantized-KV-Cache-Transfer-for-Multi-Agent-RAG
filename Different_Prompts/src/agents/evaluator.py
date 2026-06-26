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
from src.agents.prompts import EVAL_TAIL, SYSTEM_EVALUATOR, SYSTEM_CRITICAL_JUDGE, llama3_chat
from src.kv_cache.extractor import KVSlice
from src.kv_cache.injector import build_spliced_cache, make_position_ids, rerotate_slice
from src.kv_cache.quantizer import (
    dequantize_slice, quantize_slice, apply_quantization_rescue,
    apply_cache_perturbation, PERTURB_MODES,
)
from src.model_loader import get_model_and_tokenizer

# Modes that trigger a perturbation of the transferred cache. 'fp16' is the
# unperturbed pass-through baseline; everything in PERTURB_MODES gets noised.
_PERTURB = set(PERTURB_MODES)


def _perturb_slice(doc_slice: KVSlice, mode: str) -> KVSlice:
    """Apply the named cache perturbation to every layer of a KVSlice."""
    layers = list(zip(doc_slice.keys, doc_slice.values))
    perturbed = apply_cache_perturbation(tuple(layers), mode=mode)
    new_keys = [k for k, _ in perturbed]
    new_values = [v for _, v in perturbed]
    return KVSlice(
        keys=new_keys, values=new_values,
        span_len=doc_slice.span_len, dtype=doc_slice.dtype, device=doc_slice.device,
    )


# Cache the YES/NO first-token id sets per tokenizer (id() keyed) to avoid
# re-tokenizing on every call.
_YESNO_CACHE: dict = {}


def _yes_no_ids(tok):
    key = id(tok)
    if key not in _YESNO_CACHE:
        def first_ids(words):
            ids = set()
            for w in words:
                enc = tok(w, add_special_tokens=False).input_ids
                if enc:
                    ids.add(enc[0])
            return ids
        yes = first_ids(["YES", " YES", "Yes", " Yes", "yes", " yes"])
        no = first_ids(["NO", " NO", "No", " No", "no", " no"])
        _YESNO_CACHE[key] = (yes, no)
    return _YESNO_CACHE[key]


def _decision_margin(logits, tok) -> dict:
    """Continuous decision DV from the first-generated-token logits.

    Returns P(YES), P(NO) (summed over casing/space variants) and their
    difference. |margin| ~ 0 means a fragile, near-coin-flip decision.
    """
    yes_ids, no_ids = _yes_no_ids(tok)
    probs = torch.softmax(logits.float(), dim=-1)
    p_yes = float(sum(probs[i] for i in yes_ids)) if yes_ids else float("nan")
    p_no = float(sum(probs[i] for i in no_ids)) if no_ids else float("nan")
    return {"p_yes": p_yes, "p_no": p_no, "margin": p_yes - p_no}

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
) -> dict:
    """Evaluator with KV cache transfer. mode in {'fp16'} | PERTURB_MODES."""
    if mode != "fp16" and mode not in _PERTURB:
        raise ValueError(f"run_evaluator does not handle mode={mode!r}; use run_evaluator_text")

    model, tok = get_model_and_tokenizer()

    if mode in _PERTURB:
        doc_slice = _perturb_slice(doc_slice, mode)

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
    margin = _decision_margin(bootstrap_logits, tok)

    # 5) decode
    text = greedy_continue_from_logits(
        model, tok, out.past_key_values, bootstrap_logits,
        max_new_tokens=max_new_tokens, temperature=temperature,
    )
    return {"decision": _parse_decision(text), "raw": text, **margin}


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
    seq = out.sequences
    new_tokens = seq[0, enc.input_ids.shape[1]:]
    text = tok.decode(new_tokens, skip_special_tokens=True)
    # scores[0] is the first-generated-token logits (the decision token).
    margin = _decision_margin(out.scores[0][0], tok)
    return {"decision": _parse_decision(text), "raw": text, **margin}


def run_evaluator_cross(
    query: str,
    doc_slice_a: KVSlice,
    doc_b_text: str,
    mode: str,
    old_offset: int = 0,
    blocksize: int = 64,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
) -> dict:
    """Evaluator with Cross-Candidate Interaction: Cache(A) + Text(B).

    mode == 'fp16' passes the cache through unperturbed; any mode in
    PERTURB_MODES ('int4', 'gauss_matched', 'dropout_matched', 'int8') noises
    Candidate A's cache before splicing.
    """
    model, tok = get_model_and_tokenizer()

    if mode in _PERTURB:
        doc_slice_a = _perturb_slice(doc_slice_a, mode)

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
    margin = _decision_margin(bootstrap_logits, tok)

    text = greedy_continue_from_logits(
        model, tok, out.past_key_values, bootstrap_logits,
        max_new_tokens=max_new_tokens, temperature=temperature,
    )
    return {"decision": _parse_decision(text), "raw": text, **margin}
