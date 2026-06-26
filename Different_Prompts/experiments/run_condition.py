"""Entry point: run one condition over N HotpotQA examples.

Usage:
    python -m experiments.run_condition --condition text --n 5
"""
import argparse
import json
import time
import os
import yaml
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from src.eval.latency import gpu_mem_peak, reset_peak
from src.orchestration.graph import build_graph
from src.utils.seeding import set_seed


def _hotpot_distractor_candidates(ex: dict) -> list[str]:
    """HotpotQA distractor: 10 paragraphs as (title, [sents]); flatten to passages."""
    titles = ex["context"]["title"]
    sentss = ex["context"]["sentences"]
    return [f"{t}. {' '.join(sents)}".strip() for t, sents in zip(titles, sentss)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True,
                    choices=["text", "fp16", "int4", "gauss_matched", "dropout_matched", "int8"])
    ap.add_argument("--dataset", default="hotpot_qa", choices=["hotpot_qa", "natural_questions", "2wiki"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    from src.model_loader import set_model_id, set_device, set_load_in_4bit
    set_model_id(args.model)
    set_device(f"cuda:{args.gpu}")
    
    # Load base config
    config_path = Path("configs/base.yaml")
    if config_path.exists():
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        set_load_in_4bit(config.get("model", {}).get("load_in_4bit", True))
    else:
        set_load_in_4bit(True)

    set_seed(args.seed)

    if args.dataset == "hotpot_qa":
        ds = load_dataset("hotpot_qa", "distractor", split=f"validation[:{args.n}]", trust_remote_code=True)
        items = [{
            "question": ex["question"],
            "answer": ex["answer"],
            "candidates": _hotpot_distractor_candidates(ex),
            "gold_facts": ex["supporting_facts"],
        } for ex in ds]
    elif args.dataset == "natural_questions":
        ds = load_dataset("nq_open", split=f"validation[:{args.n}]", trust_remote_code=True)
        items = [{
            "question": ex["question"],
            "answer": ex["answer"][0] if ex["answer"] else "",
            "candidates": None,
        } for ex in ds]
    else:
        ds = []
        items = []

    graph = build_graph()
    model_name_safe = args.model.split("/")[-1]
    # We include K in the filename to avoid collisions
    out_path = Path(args.out) / f"{args.condition}_{args.dataset}_{model_name_safe}_k{args.k}_n{args.n}_seed{args.seed}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Running {args.condition} on {args.dataset} (k={args.k}) -> {out_path}")

    with out_path.open("w") as f:
        for ex in tqdm(items, desc=f"{args.condition}/{args.dataset}/k{args.k}"):
            reset_peak()
            t0 = time.perf_counter()
            try:
                init_state = {
                    "question": ex["question"],
                    "mode": args.condition,
                    "candidates": ex.get("candidates"),
                    "k": args.k,
                }
                state = graph.invoke(init_state)
                err = None
                pred = state.get("answer")
            except Exception as e:
                state = {}
                err = repr(e)
                pred = None
            t1 = time.perf_counter()
            f.write(json.dumps({
                "q": ex["question"],
                "gold": ex["answer"],
                "pred": pred,
                "iters": state.get("iteration", 0),
                "decision": state.get("eval_decision"),
                "p_yes": state.get("eval_p_yes"),
                "p_no": state.get("eval_p_no"),
                "margin": state.get("eval_margin"),
                "wall_s": t1 - t0,
                "peak_vram_mb": gpu_mem_peak(),
                "condition": args.condition,
                "dataset": args.dataset,
                "sc_consistency": state.get("sc_consistency"),
                "jcr_rate": state.get("jcr_rate"),
                "latency_ttft": state.get("latency_ttft"),
                "candidate_a": state.get("candidate_a"),
                "candidate_b": state.get("candidate_b"),
                "error": err,
                "docs": state.get("docs", []),
                "gold_facts": ex.get("gold_facts", []),
            }) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
