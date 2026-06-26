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
    eval_p_yes: float        # P(YES) at the decision token
    eval_p_no: float         # P(NO) at the decision token
    eval_margin: float       # P(YES) - P(NO); |margin|~0 => fragile decision
    answer: str
    iteration: int
    mode: Literal["text", "fp16", "int4", "gauss_matched", "dropout_matched", "int8"]
    max_iters: int           # configurable iteration limit (default: 2)
    k: int                   # number of documents to retrieve
    candidate_a: str
    candidate_b: str
    sc_consistency: float    # Selection Consistency
    jcr_rate: float          # Judge Consistency Rate
    latency_ttft: float      # Context Switching Latency
    metrics: dict
