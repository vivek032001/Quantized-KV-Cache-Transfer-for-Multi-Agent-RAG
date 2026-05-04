"""Build a FAISS index over a corpus of passages with BGE-small embeddings.

For HotpotQA `distractor` config you do NOT need a wiki-scale index — each
example provides 10 paragraphs and we re-rank those (see retriever_fn.py).
This module is for the optional NQ / fullwiki extension in week 5.
"""
from pathlib import Path
from typing import List

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def build_index(
    passages: List[str],
    out_dir: Path,
    embed_model: str = EMBED_MODEL,
    batch_size: int = 256,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = SentenceTransformer(embed_model, device="cuda" if torch.cuda.is_available() else "cpu")
    embs = enc.encode(
        passages,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    faiss.write_index(index, str(out_dir / "passages.faiss"))
    (out_dir / "passages.txt").write_text("\n".join(p.replace("\n", " ") for p in passages))


def load_index(out_dir: Path):
    out_dir = Path(out_dir)
    index = faiss.read_index(str(out_dir / "passages.faiss"))
    passages = (out_dir / "passages.txt").read_text().splitlines()
    return index, passages
