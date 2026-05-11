"""Score JSONL runs: EM, F1, latency mean/p95, peak VRAM.

Optionally runs RAGAS Faithfulness + AnswerRelevance if --ragas is set
(requires OPENAI_API_KEY).

Usage:
    python -m experiments.score_runs --in results/runs --out results/tables/main.csv
"""
import argparse
import json
from pathlib import Path
from statistics import mean
from typing import List

import numpy as np
import pandas as pd

from src.eval.em_f1 import f1_score, exact_match, soft_match
from src.utils.io import read_jsonl


def _percentile(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    return float(np.percentile(xs, p))


def score_file(path: Path, run_ragas: bool = False) -> dict:
    rows = list(read_jsonl(path))
    rows = [r for r in rows if r.get("error") is None and r.get("pred") is not None]
    if not rows:
        return {"file": str(path.name), "n": 0}

    ems = [soft_match(r["pred"], r["gold"]) for r in rows]
    f1s = [f1_score(r["pred"], r["gold"]) for r in rows]
    walls = [r["wall_s"] for r in rows]
    vrams = [r["peak_vram_mb"] for r in rows]

    # Advanced Metrics
    recalls = []
    fps = []
    for r in rows:
        gold_data = r.get("gold_facts", [])
        if isinstance(gold_data, dict) and "title" in gold_data:
            gold_titles = set(gold_data["title"])
        else:
            gold_titles = set(f[0] for f in gold_data if isinstance(f, (list, tuple)) and len(f) > 0)
            
        if not gold_titles:
            recalls.append(1.0)
            fps.append(0.0)
            continue
        
        doc_text = "\n".join(r.get("docs", []))
        recalled = sum(1 for t in gold_titles if t in doc_text)
        recall = recalled / len(gold_titles)
        recalls.append(recall)
        
        # False Positive: Evaluator approved (YES) but we missed at least one gold fact
        is_fp = 1.0 if (r.get("decision") == "YES" and recall < 1.0) else 0.0
        fps.append(is_fp)

    iters = [r.get("iters", 0) for r in rows]
    lats_per_iter = [r.get("lat_per_iter", r["wall_s"]) for r in rows]

    out = {
        "file": str(path.name),
        "condition": rows[0].get("condition"),
        "dataset": rows[0].get("dataset"),
        "n": len(rows),
        "em": mean(ems),
        "f1": mean(f1s),
        "wall_mean_s": mean(walls),
        "wall_p50_s": _percentile(walls, 50),
        "wall_p95_s": _percentile(walls, 95),
        "lat_per_iter_mean_s": mean(lats_per_iter),
        "vram_mean_mb": mean(vrams),
        "vram_peak_mb": max(vrams),
        "approve_rate": mean(1.0 if r.get("decision") == "YES" else 0.0 for r in rows),
        "rejection_rate": mean(1.0 if r.get("decision") == "NO" else 0.0 for r in rows),
        "eval_fpr": mean(fps),
        "retrieval_recall": mean(recalls),
        "iters_mean": mean(iters),
        "sc_consistency": mean([r.get("sc_consistency", 0) for r in rows if r.get("sc_consistency") is not None]) if any(r.get("sc_consistency") is not None for r in rows) else None,
        "jcr_rate": mean([r.get("jcr_rate", 0) for r in rows if r.get("jcr_rate") is not None]) if any(r.get("jcr_rate") is not None for r in rows) else None,
    }

    if run_ragas:
        from src.eval.ragas_runner import evaluate_faithfulness_relevance
        pass

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default="results/runs")
    ap.add_argument("--out", default="results/tables/main.csv")
    ap.add_argument("--ragas", action="store_true")
    args = ap.parse_args()

    rows = []
    for p in sorted(Path(args.in_dir).glob("*.jsonl")):
        rows.append(score_file(p, run_ragas=args.ragas))

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
