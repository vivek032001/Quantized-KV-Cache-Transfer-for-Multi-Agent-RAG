"""Score JSONL runs: EM, F1, latency mean/p95, peak VRAM.

Optionally runs RAGAS Faithfulness + AnswerRelevance if --ragas is set
(requires OPENAI_API_KEY).

Usage:
    python -m experiments.score_runs --in results/runs --out results/tables/main.csv
"""
# import argparse
# import json
# from pathlib import Path
# from statistics import mean
# from typing import List

# import numpy as np
# import pandas as pd

# from src.eval.em_f1 import f1_score, exact_match
# from src.utils.io import read_jsonl


# def _percentile(xs: List[float], p: float) -> float:
#     if not xs:
#         return 0.0
#     return float(np.percentile(xs, p))


# def score_file(path: Path, run_ragas: bool = False) -> dict:
#     rows = list(read_jsonl(path))
#     rows = [r for r in rows if r.get("error") is None and r.get("pred") is not None]
#     if not rows:
#         return {"file": str(path.name), "n": 0}

#     ems = [exact_match(r["pred"], r["gold"]) for r in rows]
#     f1s = [f1_score(r["pred"], r["gold"]) for r in rows]
#     walls = [r["wall_s"] for r in rows]
#     vrams = [r["peak_vram_mb"] for r in rows]

#     out = {
#         "file": str(path.name),
#         "condition": rows[0].get("condition"),
#         "dataset": rows[0].get("dataset"),
#         "n": len(rows),
#         "em": mean(ems),
#         "f1": mean(f1s),
#         "wall_mean_s": mean(walls),
#         "wall_p50_s": _percentile(walls, 50),
#         "wall_p95_s": _percentile(walls, 95),
#         "vram_mean_mb": mean(vrams),
#         "vram_peak_mb": max(vrams),
#         "approve_rate": mean(1.0 if r.get("decision") == "YES" else 0.0 for r in rows),
#         "iters_mean": mean(r.get("iters", 0) for r in rows),
#     }

#     if run_ragas:
#         from src.eval.ragas_runner import evaluate_faithfulness_relevance
#         # Note: RAGAS needs `contexts` which we don't store per row; skip unless
#         # you re-run with full context logging. Stub left here on purpose.
#         pass

#     return out


# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--in", dest="in_dir", default="results/runs")
#     ap.add_argument("--out", default="results/tables/main.csv")
#     ap.add_argument("--ragas", action="store_true")
#     args = ap.parse_args()

#     rows = []
#     for p in sorted(Path(args.in_dir).glob("*.jsonl")):
#         rows.append(score_file(p, run_ragas=args.ragas))

#     df = pd.DataFrame(rows)
#     Path(args.out).parent.mkdir(parents=True, exist_ok=True)
#     df.to_csv(args.out, index=False)
#     print(df.to_string(index=False))


# if __name__ == "__main__":
#     main()

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import List

import numpy as np
import pandas as pd

from src.eval.em_f1 import f1_score, exact_match
from src.utils.io import read_jsonl


def _percentile(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    return float(np.percentile(xs, p))


def score_file(path: Path, run_ragas: bool = False, ragas_subset: int = 0) -> dict:
    rows = list(read_jsonl(path))
    rows = [r for r in rows if r.get("error") is None and r.get("pred") is not None]
    if not rows:
        return {"file": str(path.name), "n": 0}

    ems = [exact_match(r["pred"], r["gold"]) for r in rows]
    f1s = [f1_score(r["pred"], r["gold"]) for r in rows]
    walls = [r["wall_s"] for r in rows]
    vrams = [r["peak_vram_mb"] for r in rows]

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
        "vram_mean_mb": mean(vrams),
        "vram_peak_mb": max(vrams),
        "approve_rate": mean(1.0 if r.get("decision") == "YES" else 0.0 for r in rows),
        "iters_mean": mean(r.get("iters", 0) for r in rows),
    }

    if run_ragas:
        from src.eval.ragas_runner import evaluate_faithfulness_relevance

        scoreable = [r for r in rows if r.get("contexts")]
        if ragas_subset > 0 and len(scoreable) > ragas_subset:
            scoreable = scoreable[:ragas_subset]

        if not scoreable:
            out["faithfulness"] = float("nan")
            out["answer_relevancy"] = float("nan")
            out["ragas_n"] = 0
        else:
            ragas_scores = evaluate_faithfulness_relevance(
                questions=[r["q"] for r in scoreable],
                answers=[r["pred"] for r in scoreable],
                contexts=[r["contexts"] for r in scoreable],
            )
            out["faithfulness"] = ragas_scores.get("faithfulness", float("nan"))
            out["answer_relevancy"] = ragas_scores.get("answer_relevancy", float("nan"))
            out["ragas_n"] = len(scoreable)

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default="results/runs")
    ap.add_argument("--out", default="results/tables/main.csv")
    ap.add_argument("--ragas", action="store_true",
                    help="Run RAGAS Faithfulness + AnswerRelevance (needs OPENAI_API_KEY)")
    ap.add_argument("--ragas-subset", type=int, default=100,
                    help="Cap RAGAS scoring to this many rows per file (cost control). 0 = all rows.")
    args = ap.parse_args()

    rows = []
    for p in sorted(Path(args.in_dir).glob("*.jsonl")):
        if p.name.startswith("jcr_"):
            continue
        rows.append(score_file(p, run_ragas=args.ragas, ragas_subset=args.ragas_subset))

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()