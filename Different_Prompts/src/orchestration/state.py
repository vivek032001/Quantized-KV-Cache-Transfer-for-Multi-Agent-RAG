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
    mode: Literal["text", "fp16", "int4", "noise"]
    max_iters: int           # configurable iteration limit (default: 2)
    k: int                   # number of documents to retrieve
    cache_candidate: Literal["a", "b"]  # which candidate is transferred as cache ('b' = swap control)
    blocksize: int           # NF4 blocksize for int4/noise conditions
    rescue_target: Literal["kv", "k", "v"]  # which tensors the rescue perturbs (mechanism ablation)
    rescue_layers: str       # layer spec for selective rescue, e.g. "0-7" ("all" = every layer)
    decision_probs: dict     # P(YES)/P(NO) + top-k logprobs at the decision token
    candidate_a: str
    candidate_b: str
    sc_consistency: float    # Selection Consistency
    jcr_rate: float          # Judge Consistency Rate
    latency_ttft: float      # Context Switching Latency
    metrics: dict
