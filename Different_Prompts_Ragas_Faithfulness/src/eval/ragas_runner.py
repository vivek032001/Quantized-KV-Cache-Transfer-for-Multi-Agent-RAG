"""Thin wrapper over RAGAS so a future API bump is one file.

RAGAS 0.2.6 changed the public surface from prior 0.1.x. Pin and adapt here.
Requires OPENAI_API_KEY for the default judge LLM (or swap providers).
"""
# from typing import List

# from datasets import Dataset


# def evaluate_faithfulness_relevance(
#     questions: List[str],
#     answers: List[str],
#     contexts: List[List[str]],
# ) -> dict:
#     """Run RAGAS Faithfulness + AnswerRelevance.

#     Lazy-imports ragas so the rest of the project can run without an OpenAI key.
#     """
#     from ragas import evaluate
#     from ragas.metrics import answer_relevancy, faithfulness

#     ds = Dataset.from_dict({
#         "question": questions,
#         "answer": answers,
#         "contexts": contexts,
#     })
#     result = evaluate(ds, metrics=[faithfulness, answer_relevancy])
#     # result is a Result object; .scores is list of per-row dicts; aggregated via dict()
#     agg = {k: float(v) for k, v in result._repr_dict.items()} if hasattr(result, "_repr_dict") else dict(result)
#     return agg
import os
from typing import List

from datasets import Dataset

DEFAULT_JUDGE_MODEL = "gpt-4o-mini"
DEFAULT_EMBED_MODEL = "text-embedding-3-small"


def _build_judge():
    """Wrap an OpenAI chat model in RAGAS's LangchainLLMWrapper."""
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")
    llm = ChatOpenAI(model=DEFAULT_JUDGE_MODEL, temperature=0.0, api_key=api_key)
    return LangchainLLMWrapper(llm)


def _build_embeddings():
    from langchain_openai import OpenAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    return LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=DEFAULT_EMBED_MODEL))


def evaluate_faithfulness_relevance(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
) -> dict:
    """Run RAGAS Faithfulness + AnswerRelevance.

    Returns a flat dict {faithfulness: float, answer_relevancy: float}.
    Lazy-imports ragas so the rest of the project can run without an OpenAI key.
    """
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    ds = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
    })
    judge = _build_judge()
    embeds = _build_embeddings()
    result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy],
        llm=judge,
        embeddings=embeds,
        raise_exceptions=False,
        show_progress=True,
    )

    # 0.2.x: result.scores is a list of per-row dicts. Aggregate by mean.
    if hasattr(result, "scores") and result.scores:
        keys = result.scores[0].keys()
        agg = {}
        for k in keys:
            vals = [float(row[k]) for row in result.scores if row.get(k) is not None]
            agg[k] = sum(vals) / len(vals) if vals else float("nan")
        return agg

    # Fallback: try dict-like behavior on Result
    try:
        return {k: float(v) for k, v in dict(result).items()}
    except Exception:
        return {"faithfulness": float("nan"), "answer_relevancy": float("nan")}
