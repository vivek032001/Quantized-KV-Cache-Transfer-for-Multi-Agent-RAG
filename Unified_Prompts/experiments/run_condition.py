"""Entry point: run one condition over N HotpotQA examples.

Usage:
    python -m experiments.run_condition --condition text --n 5
    python -m experiments.run_condition --condition fp16 --n 100
    python -m experiments.run_condition --condition int4 --n 500 --seed 42
"""
import argparse
import json
import time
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


def _2wiki_candidates(ex: dict) -> list[str]:
    """2wiki-multihop-qa: context is a list of [title, sentences]."""
    return [f"{t}. {' '.join(sents)}".strip() for t, sents in ex["context"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=["text", "fp16", "int4"])
    ap.add_argument("--dataset", default="hotpot_qa", choices=["hotpot_qa", "natural_questions", "2wiki"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    from src.model_loader import set_model_id, set_device
    set_model_id(args.model)
    set_device(f"cuda:{args.gpu}")
    set_seed(args.seed)

    if args.dataset == "hotpot_qa":
        ds = load_dataset("hotpot_qa", "distractor", split=f"validation[:{args.n}]", trust_remote_code=True)
        items = [{
            "question": ex["question"],
            "answer": ex["answer"],
            "candidates": _hotpot_distractor_candidates(ex),
            "gold_facts": ex["supporting_facts"],
        } for ex in ds]
    elif args.dataset == "2wiki":
        ds = load_dataset("xanhho/2WikiMultihopQA", split=f"validation[:{args.n}]", trust_remote_code=True)
        items = [{
            "question": ex["question"],
            "answer": ex["answer"],
            "candidates": _2wiki_candidates(ex),
            "gold_facts": ex["supporting_facts"],
        } for ex in ds]
    else:
        # NQ: open-domain, single-hop.
        ds = load_dataset("nq_open", split=f"validation[:{args.n}]", trust_remote_code=True)
        items = [{
            "question": ex["question"],
            "answer": ex["answer"][0] if ex["answer"] else "",
            "candidates": None,
        } for ex in ds]

    graph = build_graph()
    model_name = args.model.split("/")[-1]
    out_path = Path(args.out) / f"{args.condition}_{args.dataset}_{model_name}_k{args.k}_n{args.n}_seed{args.seed}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w") as f:
        for ex in tqdm(items, desc=f"{args.condition}/{args.dataset}"):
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
                "wall_s": t1 - t0,
                "peak_vram_mb": gpu_mem_peak(),
                "condition": args.condition,
                "dataset": args.dataset,
                "error": err,
                "docs": state.get("docs", []),
                "gold_facts": ex.get("gold_facts", []),
            }) + "\n")
            f.flush()


def _nq_short_answer(ex: dict) -> str:
    anns = ex.get("annotations", {})
    sa = anns.get("short_answers", [])
    if not sa:
        return ""
    first = sa[0]
    if not first.get("text"):
        return ""
    return first["text"][0]


if __name__ == "__main__":
    main()
