"""Thin wrapper over RAGAS so a future API bump is one file.

RAGAS 0.2.6 changed the public surface from prior 0.1.x. Pin and adapt here.
Requires OPENAI_API_KEY for the default judge LLM (or swap providers).
"""
from typing import List

from datasets import Dataset


def evaluate_faithfulness_relevance(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
) -> dict:
    """Run RAGAS Faithfulness + AnswerRelevance.

    Lazy-imports ragas so the rest of the project can run without an OpenAI key.
    """
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    ds = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
    })
    result = evaluate(ds, metrics=[faithfulness, answer_relevancy])
    # result is a Result object; .scores is list of per-row dicts; aggregated via dict()
    agg = {k: float(v) for k, v in result._repr_dict.items()} if hasattr(result, "_repr_dict") else dict(result)
    return agg
