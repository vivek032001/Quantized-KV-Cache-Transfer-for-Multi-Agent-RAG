"""Top-k dense retrieval.

Two modes:
  - rerank_passages(query, candidates, k): no FAISS, just embed and rank candidates.
    Use this for HotpotQA `distractor` (10 candidates per question already provided).
  - dense_topk(query, k): retrieve from a prebuilt FAISS index (week 5 extension).
"""
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .indexer import EMBED_MODEL, load_index


@lru_cache(maxsize=1)
def _encoder() -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(EMBED_MODEL, device=device)


def rerank_passages(query: str, candidates: List[str], k: int = 5) -> List[str]:
    enc = _encoder()
    qv = enc.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    cv = enc.encode(candidates, normalize_embeddings=True, convert_to_numpy=True)
    scores = (cv @ qv.T).squeeze(-1)
    order = np.argsort(-scores)[:k]
    return [candidates[i] for i in order]


_INDEX_CACHE = {}


def dense_topk(query: str, k: int = 5, index_dir: Optional[Path] = None) -> List[str]:
    if index_dir is None:
        index_dir = Path("data/faiss_index")
    key = str(index_dir)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = load_index(index_dir)
    index, passages = _INDEX_CACHE[key]
    enc = _encoder()
    qv = enc.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    _, idxs = index.search(qv, k)
    return [passages[i] for i in idxs[0]]
