"""Sampling-based Judge Consistency Rate for the cross-candidate setup.

The published tables call text-vs-cache *agreement* "JCR". This script measures
the other, complementary quantity: per-question decision *stability* under
temperature>0 resampling — does cache transfer make the judge flip-floppy, and
does INT4/noise restore stability? Report both metrics under distinct names:

    JAR (Judge Agreement Rate)   = agreement with text baseline (calc_jcr.py /
                                   analyze_significance.py)
    JCR (Judge Consistency Rate) = modal-decision consistency across n_reps
                                   samples at temperature>0 (this script)

Reads a prior run_condition.py output JSONL (needs candidate_a/candidate_b
fields) so the exact same candidate pairs are re-judged.

Usage:
    python -m experiments.run_jcr_sampling --condition fp16 \
        --source results/rescue_runs/fp16_hotpot_qa_Meta-Llama-3-8B-Instruct_k10_n500_seed42.jsonl \
        --n 200 --reps 5 --temperature 0.7 --model meta-llama/Meta-Llama-3-8B-Instruct
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from src.utils.io import read_jsonl
from src.utils.seeding import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["text", "fp16", "int4", "noise"])
    ap.add_argument("--source", required=True,
                    help="run_condition.py output JSONL with candidate_a/candidate_b fields")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cache-candidate", default="a", choices=["a", "b"])
    ap.add_argument("--blocksize", type=int, default=64)
    ap.add_argument("--out", default="results/jcr_runs")
    args = ap.parse_args()

    if args.temperature <= 0.0:
        raise ValueError("temperature must be > 0; greedy decoding gives JCR=1.0 trivially")

    from src.model_loader import set_model_id, set_device
    set_model_id(args.model)
    set_device(f"cuda:{args.gpu}")
    set_seed(args.seed)

    # Import after model config so the singleton loads on the right device.
    from src.agents.evaluator import run_evaluator_cross, run_evaluator_text
    from src.agents.retriever import run_retriever

    rows = [r for r in read_jsonl(Path(args.source))
            if r.get("error") is None and r.get("candidate_a") and r.get("candidate_b")
            and r["candidate_b"] != "N/A"]
    if len(rows) < args.n:
        print(f"WARNING: source has only {len(rows)} scoreable rows; using all")
    rows = rows[: args.n]
    if not rows:
        raise RuntimeError(f"no scoreable rows in {args.source} "
                           "(need candidate_a/candidate_b — rerun run_condition.py first)")

    model_safe = args.model.split("/")[-1]
    swap_tag = "" if args.cache_candidate == "a" else "_swapB"
    out_path = Path(args.out) / (
        f"jcr_{args.condition}{swap_tag}_{model_safe}_n{len(rows)}"
        f"_r{args.reps}_t{args.temperature}_seed{args.seed}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    consistencies = []
    with out_path.open("w") as f:
        for r in tqdm(rows, desc=f"JCR/{args.condition}"):
            q = r["q"]
            cand_a, cand_b = r["candidate_a"], r["candidate_b"]
            cached_text = cand_a if args.cache_candidate == "a" else cand_b
            other_text = cand_b if args.cache_candidate == "a" else cand_a
            t0 = time.perf_counter()

            doc_slice, doc_start = None, 0
            if args.condition != "text":
                try:
                    doc_slice, meta = run_retriever(q, [cached_text])
                    doc_start = meta.get("doc_start", 0)
                except Exception as e:
                    f.write(json.dumps({
                        "q": q, "decisions": [], "modal": None, "consistency": None,
                        "condition": args.condition, "error": repr(e),
                    }) + "\n")
                    f.flush()
                    continue

            decisions = []
            for _ in range(args.reps):
                try:
                    if args.condition == "text":
                        out = run_evaluator_text(q, [cand_a, cand_b],
                                                 temperature=args.temperature)
                    else:
                        out = run_evaluator_cross(
                            q, doc_slice, other_text,
                            mode=args.condition, old_offset=doc_start,
                            blocksize=args.blocksize,
                            temperature=args.temperature,
                        )
                    decisions.append(out["decision"])
                except Exception as e:
                    decisions.append(f"ERR:{type(e).__name__}")

            valid = [d for d in decisions if not d.startswith("ERR:")]
            if valid:
                modal, modal_count = Counter(valid).most_common(1)[0]
                consistency = modal_count / len(valid)
                consistencies.append(consistency)
            else:
                modal, consistency = None, None

            f.write(json.dumps({
                "q": q,
                "gold": r.get("gold"),
                "decisions": decisions,
                "modal": modal,
                "consistency": consistency,
                "wall_s": time.perf_counter() - t0,
                "condition": args.condition,
                "cache_candidate": args.cache_candidate,
                "reps": args.reps,
                "temperature": args.temperature,
                "error": None,
            }) + "\n")
            f.flush()

    if consistencies:
        mean_jcr = sum(consistencies) / len(consistencies)
        perfect = sum(1 for c in consistencies if c == 1.0)
        print(f"\nSampling JCR({args.condition}, n={len(consistencies)}, "
              f"reps={args.reps}, T={args.temperature}) = {mean_jcr:.4f}")
        print(f"  Perfect-consistency questions: {perfect}/{len(consistencies)} "
              f"({100 * perfect / len(consistencies):.1f}%)")
    else:
        print("\nNo successful evaluations.")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
