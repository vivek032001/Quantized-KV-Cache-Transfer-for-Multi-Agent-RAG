"""LangGraph state schema."""
from typing import Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    rewritten_query: str
    docs: list[str]
    candidates: list[str]   # the 10 distractors from HotpotQA, before rerank
    doc_slice: Any           # KVSlice or None (text mode)
    eval_decision: Literal["YES", "NO"]
    eval_raw: str
    answer: str
    iteration: int
    mode: Literal["text", "fp16", "int4"]
    max_iters: int           # configurable iteration limit (default: 2)
    k: int                   # number of documents to retrieve
    metrics: dict
