"""Judge Consistency Rate runner.

For each (condition, dataset), pick a stratified subset of questions from a
prior run JSONL and re-run the Evaluator at temperature>0 × n_reps. Modal-
decision agreement rate is JCR; high JCR = stable judge, low JCR = bias-driven
flip-flopping.

Usage:
    python -m experiments.run_jcr --condition int4 --dataset hotpot_qa \
        --source results/runs/int4_hotpot_qa_500_seed42.jsonl \
        --n 500 --reps 5 --temperature 0.7

Output:
    results/runs/jcr_<condition>_<dataset>_n<N>_r<REPS>_seed<SEED>.jsonl
        one record per question with decisions, modal, consistency
    Plus prints aggregate JCR for the condition at end.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from src.agents.evaluator import run_evaluator, run_evaluator_text
from src.agents.retriever import run_retriever
from src.eval.latency import gpu_mem_peak, reset_peak
from src.utils.io import read_jsonl
from src.utils.seeding import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["text", "fp16", "int4"])
    ap.add_argument("--dataset", default="hotpot_qa")
    ap.add_argument("--source", required=True,
                    help="Source JSONL from a prior run_condition.py run "
                         "(must have `contexts` field for fp16/int4)")
    ap.add_argument("--n", type=int, default=500,
                    help="number of questions to JCR-score (default 500)")
    ap.add_argument("--reps", type=int, default=5,
                    help="evaluator reps per question (default 5)")
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="sampling temperature; must be > 0 for JCR to be meaningful")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/runs")
    args = ap.parse_args()

    if args.temperature <= 0.0:
        raise ValueError("temperature must be > 0; greedy decoding gives JCR=1.0 trivially")

    set_seed(args.seed)

    rows = list(read_jsonl(Path(args.source)))
    rows = [r for r in rows if r.get("error") is None and r.get("contexts")]
    if len(rows) < args.n:
        print(f"WARNING: source has only {len(rows)} scoreable rows; using all")
    rows = rows[: args.n]
    if not rows:
        raise RuntimeError(f"no scoreable rows in {args.source}")

    out_path = Path(args.out) / (
        f"jcr_{args.condition}_{args.dataset}_n{len(rows)}_r{args.reps}_seed{args.seed}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    consistencies = []
    with out_path.open("w") as f:
        for r in tqdm(rows, desc=f"JCR/{args.condition}"):
            decisions = []
            t0 = time.perf_counter()
            reset_peak()

            # Build doc_slice once per question for fp16/int4 (KV cache invariant
            # across reps; only Evaluator sampling varies).
            doc_slice = None
            if args.condition in {"fp16", "int4"}:
                try:
                    doc_slice, _ = run_retriever(r["q"], r["contexts"])
                except Exception as e:
                    err = repr(e)
                    f.write(json.dumps({
                        "q": r["q"], "gold": r.get("gold"),
                        "decisions": [], "modal": None, "consistency": None,
                        "wall_s": time.perf_counter() - t0,
                        "peak_vram_mb": gpu_mem_peak(),
                        "condition": args.condition, "dataset": args.dataset,
                        "reps": args.reps, "temperature": args.temperature,
                        "error": err,
                    }) + "\n")
                    f.flush()
                    continue

            for _ in range(args.reps):
                try:
                    if args.condition == "text":
                        out = run_evaluator_text(
                            r["q"], r["contexts"], temperature=args.temperature,
                        )
                    else:
                        out = run_evaluator(
                            r["q"], doc_slice, mode=args.condition,
                            temperature=args.temperature,
                        )
                    decisions.append(out["decision"])
                except Exception as e:
                    decisions.append(f"ERR:{type(e).__name__}")

            valid = [d for d in decisions if not d.startswith("ERR:")]
            if valid:
                counter = Counter(valid)
                modal, modal_count = counter.most_common(1)[0]
                consistency = modal_count / len(valid)
                consistencies.append(consistency)
            else:
                modal, consistency = None, None

            t1 = time.perf_counter()
            f.write(json.dumps({
                "q": r["q"],
                "gold": r.get("gold"),
                "decisions": decisions,
                "modal": modal,
                "consistency": consistency,
                "wall_s": t1 - t0,
                "peak_vram_mb": gpu_mem_peak(),
                "condition": args.condition,
                "dataset": args.dataset,
                "reps": args.reps,
                "temperature": args.temperature,
                "error": None,
            }) + "\n")
            f.flush()

    if consistencies:
        mean_jcr = sum(consistencies) / len(consistencies)
        # Per-question modal counts: how many had perfect 1.0 vs lower
        perfect = sum(1 for c in consistencies if c == 1.0)
        print(f"\nJCR({args.condition}/{args.dataset}, "
              f"n={len(consistencies)}, reps={args.reps}, T={args.temperature}) = {mean_jcr:.4f}")
        print(f"  Perfect-consistency questions: {perfect}/{len(consistencies)} "
              f"({100*perfect/len(consistencies):.1f}%)")
    else:
        print("\nNo successful evaluations.")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()