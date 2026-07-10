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
    ap.add_argument("--condition", required=True, choices=["text", "fp16", "int4", "noise"])
    ap.add_argument("--dataset", default="hotpot_qa", choices=["hotpot_qa", "natural_questions", "2wiki"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--k", type=int, default=5,
                    help="NOTE: in cross-candidate mode the judge only ever sees "
                         "candidates A and B, so k changes the rerank pool / generator "
                         "context but NOT the judge input. Do not report a k-sweep of "
                         "judge metrics from this script.")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cache-candidate", default="a", choices=["a", "b"],
                    help="Which candidate is transferred as KV cache. 'a' (default) = "
                         "top-ranked doc cached, runner-up as text. 'b' = swap control: "
                         "runner-up cached, top doc as text. If cache transfer biases "
                         "the judge toward cached content, 'b' must shift decisions "
                         "the opposite way.")
    ap.add_argument("--blocksize", type=int, default=64,
                    help="NF4 blocksize for int4/noise conditions")
    ap.add_argument("--rescue-target", default="kv", choices=["kv", "k", "v"],
                    help="Mechanism ablation: perturb keys only ('k', moves WHERE "
                         "attention goes), values only ('v', moves WHAT is read out), "
                         "or both ('kv', default = original behavior).")
    ap.add_argument("--rescue-layers", default="all",
                    help="Mechanism ablation: layer spec for selective rescue, e.g. "
                         "'0-7' or '0-7,16,24-31'. Default 'all' = original behavior.")
    args = ap.parse_args()

    from src.model_loader import set_model_id, set_device, set_load_in_4bit
    set_model_id(args.model)
    set_device(f"cuda:{args.gpu}")
    
    # Load base config
    config_path = Path("configs/base.yaml")
    if config_path.exists():
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        set_load_in_4bit(config.get("model", {}).get("load_in_4bit", False))
    else:
        # bf16 weights by default: 4-bit weights confound the cache-precision manipulation
        set_load_in_4bit(False)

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
    from src.utils.spec import layer_spec_tag
    swap_tag = "" if args.cache_candidate == "a" else "_swapB"
    target_tag = "" if args.rescue_target == "kv" else f"_rt-{args.rescue_target}"
    layers_tag = layer_spec_tag(args.rescue_layers)
    tags = f"{swap_tag}{target_tag}{layers_tag}"
    out_path = Path(args.out) / f"{args.condition}{tags}_{args.dataset}_{model_name_safe}_k{args.k}_n{args.n}_seed{args.seed}.jsonl"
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
                    "cache_candidate": args.cache_candidate,
                    "blocksize": args.blocksize,
                    "rescue_target": args.rescue_target,
                    "rescue_layers": args.rescue_layers,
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
                "cache_candidate": args.cache_candidate,
                "blocksize": args.blocksize,
                "rescue_target": args.rescue_target,
                "rescue_layers": args.rescue_layers,
                "decision_probs": state.get("decision_probs"),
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
