"""Retriever agent: prefills [sys_R, query, <DOC_START>docs<DOC_END>] and
extracts the doc-token K/V slice for downstream agents.
"""
from typing import List, Tuple

import torch
from transformers import DynamicCache

from src.agents.prompts import SYSTEM_RETRIEVER
from src.kv_cache.extractor import KVSlice, extract_span
from src.model_loader import get_model_and_tokenizer

# Use ASCII sentinels to avoid surprise tokenization on non-special markers.
DOC_OPEN = "\n###DOC_START###\n"
DOC_CLOSE = "\n###DOC_END###\n"


def _find_subseq(haystack: List[int], needle: List[int]) -> int:
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if haystack[i:i + n] == needle:
            return i
    raise ValueError(f"subsequence {needle[:5]}... not found")


def run_retriever(query: str, docs: List[str]) -> Tuple[KVSlice, dict]:
    model, tok = get_model_and_tokenizer()
    docs_block = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(docs))
    
    from src.agents.common import format_agent_prefix
    prefix = format_agent_prefix(tok, SYSTEM_RETRIEVER, query)
    
    prefix_ids = tok(prefix, add_special_tokens=False).input_ids
    docs_ids = tok(docs_block, add_special_tokens=False).input_ids
    # Suffix can just be a newline or EOT if the model needs it to close the 'user' block
    # For many models, the assistant header is already in the prefix if add_generation_prompt=True
    suffix_ids = tok("\n", add_special_tokens=False).input_ids

    ids = prefix_ids + docs_ids + suffix_ids
    enc = {"input_ids": torch.tensor([ids], device=model.device)}

    doc_start = len(prefix_ids)
    doc_end = len(prefix_ids) + len(docs_ids)


    cache = DynamicCache()
    with torch.inference_mode():
        _ = model(**enc, past_key_values=cache, use_cache=True)

    doc_slice = extract_span(cache, doc_start, doc_end)
    meta = {"doc_start": doc_start, "doc_end": doc_end, "total_len": len(ids)}
    return doc_slice, meta
