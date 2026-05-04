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
    full = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{SYSTEM_RETRIEVER}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Query: {query}\n{DOC_OPEN}{docs_block}{DOC_CLOSE}<|eot_id|>"
    )
    enc = tok(full, return_tensors="pt", add_special_tokens=False).to(model.device)
    ids = enc.input_ids[0].tolist()

    open_ids = tok(DOC_OPEN, add_special_tokens=False).input_ids
    close_ids = tok(DOC_CLOSE, add_special_tokens=False).input_ids
    doc_start = _find_subseq(ids, open_ids) + len(open_ids)
    doc_end = _find_subseq(ids, close_ids)

    cache = DynamicCache()
    with torch.inference_mode():
        _ = model(**enc, past_key_values=cache, use_cache=True)

    doc_slice = extract_span(cache, doc_start, doc_end)
    meta = {"doc_start": doc_start, "doc_end": doc_end, "total_len": len(ids)}
    return doc_slice, meta
