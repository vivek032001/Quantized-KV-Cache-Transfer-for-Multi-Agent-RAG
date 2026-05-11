"""SQuAD-style Exact Match and F1, normalized."""
import re
import string
from collections import Counter
from typing import List


def _normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s


def exact_match(pred: str, gold: str) -> float:
    return float(_normalize(pred) == _normalize(gold))


def soft_match(pred: str, gold: str) -> float:
    """Returns 1.0 if normalized gold is a substring of normalized pred."""
    n_pred = _normalize(pred)
    n_gold = _normalize(gold)
    if not n_gold:
        return 0.0
    return float(n_gold in n_pred)


def f1_score(pred: str, gold: str) -> float:
    p_toks = _normalize(pred).split()
    g_toks = _normalize(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = Counter(p_toks) & Counter(g_toks)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0
    prec = n_common / len(p_toks)
    rec = n_common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def aggregate(preds: List[str], golds: List[str]) -> dict:
    em = sum(exact_match(p, g) for p, g in zip(preds, golds)) / max(len(golds), 1)
    f1 = sum(f1_score(p, g) for p, g in zip(preds, golds)) / max(len(golds), 1)
    return {"em": em, "f1": f1, "n": len(golds)}
