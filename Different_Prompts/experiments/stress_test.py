"""Stress test: Scale document count (k) to 50 and 100 using synthetic noise.
Compare Text vs. FP16 vs. INT4 for Llama-3 and Mistral.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from src.eval.latency import gpu_mem_peak, reset_peak
from src.orchestration.graph import build_graph
from src.utils.seeding import set_seed
from experiments.run_condition import _hotpot_distractor_candidates

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 50, 100])
    ap.add_argument("--conditions", nargs="+", default=["text", "fp16", "int4"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/stress_test")
    args = ap.parse_args()
    set_seed(args.seed)

    from src.model_loader import set_model_id
    set_model_id(args.model)

    # Load dataset
    ds = load_dataset("hotpot_qa", "distractor", split=f"validation[:1000]", trust_remote_code=True)
    all_paras = []
    for ex in ds:
        all_paras.extend(_hotpot_distractor_candidates(ex))
    
    # Target items
    items = [{
        "question": ex["question"],
        "answer": ex["answer"],
        "candidates": _hotpot_distractor_candidates(ex),
        "gold_facts": ex["supporting_facts"]
    } for ex in ds.select(range(args.n))]

    graph = build_graph()
    conditions = args.conditions

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for k in args.ks:
        for cond in conditions:
            out_file = out_dir / f"{cond}_k{k}_{args.model.split('/')[-1]}.jsonl"
            with out_file.open("w") as f:
                for ex in tqdm(items, desc=f"{cond}@k={k}"):
                    # Synthesize noise
                    noise_count = k - len(ex["candidates"])
                    if noise_count > 0:
                        # Ensure we don't pick the gold ones by accident (though unlikely to matter for noise)
                        noise = random.sample(all_paras, noise_count)
                        candidates = ex["candidates"] + noise
                    else:
                        candidates = ex["candidates"][:k]
                    
                    random.shuffle(candidates)

                    reset_peak()
                    t0 = time.perf_counter()
                    try:
                        state = graph.invoke({
                            "question": ex["question"],
                            "candidates": candidates,
                            "mode": cond,
                            "k": k,
                            "max_iters": 5  # Increased iterations
                        })
                        err = None
                    except torch.cuda.OutOfMemoryError:
                        err = "CUDA OOM"
                        state = {}
                        torch.cuda.empty_cache()
                    except Exception as e:
                        err = f"ERROR: {type(e).__name__}: {str(e)}"
                        state = {}
                    finally:
                        torch.cuda.empty_cache()

                    t1 = time.perf_counter()
                    wall_s = t1 - t0
                    iters = state.get("iteration", 0)
                    # Latency per iteration
                    lat_per_iter = wall_s / iters if iters > 0 else wall_s

                    f.write(json.dumps({
                        "q": ex["question"],
                        "gold": ex["answer"],
                        "pred": state.get("answer"),
                        "iters": iters,
                        "decision": state.get("eval_decision"),
                        "wall_s": wall_s,
                        "lat_per_iter": lat_per_iter,
                        "peak_vram_mb": gpu_mem_peak(),
                        "condition": cond,
                        "k": k,
                        "model": args.model,
                        "error": err,
                        "docs": state.get("docs", []),
                        "gold_facts": ex.get("gold_facts", []),
                    }) + "\n")
                    f.flush()

if __name__ == "__main__":
    main()
