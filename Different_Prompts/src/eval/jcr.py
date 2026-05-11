"""Judge Consistency Rate.

Sample the Evaluator multiple times under temperature > 0; report the fraction
of runs where the modal decision matches the most common one (i.e., 1.0 means
perfect consistency, 0.5 means coin-flip).

Greedy decoding makes JCR trivially 1.0 — must use temperature > 0.
"""
from collections import Counter
from typing import List

from src.agents.evaluator import run_evaluator, run_evaluator_text
from src.kv_cache.extractor import KVSlice


def jcr_for_example(
    query: str,
    docs_or_slice,
    mode: str,
    n_reps: int = 5,
    temperature: float = 0.7,
) -> dict:
    decisions: List[str] = []
    for _ in range(n_reps):
        if mode == "text":
            r = run_evaluator_text(query, docs_or_slice, temperature=temperature)
        else:
            assert isinstance(docs_or_slice, KVSlice)
            r = run_evaluator(query, docs_or_slice, mode=mode, temperature=temperature)
        decisions.append(r["decision"])
    counter = Counter(decisions)
    modal, modal_count = counter.most_common(1)[0]
    return {
        "decisions": decisions,
        "modal": modal,
        "consistency": modal_count / n_reps,
    }


def jcr_aggregate(per_example_consistencies: List[float]) -> float:
    if not per_example_consistencies:
        return 0.0
    return sum(per_example_consistencies) / len(per_example_consistencies)
