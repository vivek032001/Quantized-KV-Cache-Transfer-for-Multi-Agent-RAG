"""NF4 blocksize ablation: rerun int4 with blocksize in {32, 64, 128}.

Records output to separate JSONL files; pipe through score_runs.py to compare.
"""
import argparse
import json
import time
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from src.agents.evaluator import run_evaluator
from src.agents.generator import run_generator
from src.agents.retriever import run_retriever
from src.eval.latency import gpu_mem_peak, reset_peak
from src.retrieval.retriever_fn import rerank_passages
from src.utils.seeding import set_seed
from experiments.run_condition import _hotpot_distractor_candidates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--blocksizes", nargs="+", type=int, default=[32, 64, 128])
    ap.add_argument("--out", default="results/runs")
    args = ap.parse_args()
    set_seed(args.seed)

    ds = load_dataset("hotpot_qa", "distractor", split=f"validation[:{args.n}]", trust_remote_code=True)
    items = [{
        "question": ex["question"], "answer": ex["answer"],
        "candidates": _hotpot_distractor_candidates(ex),
    } for ex in ds]

    for bs in args.blocksizes:
        out_path = Path(args.out) / f"int4_bs{bs}_hotpot_{args.n}_seed{args.seed}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            for ex in tqdm(items, desc=f"int4@bs={bs}"):
                reset_peak()
                t0 = time.perf_counter()
                try:
                    docs = rerank_passages(ex["question"], ex["candidates"], k=5)
                    doc_slice, _ = run_retriever(ex["question"], docs)
                    eval_out = run_evaluator(ex["question"], doc_slice, mode="int4", blocksize=bs)
                    answer = run_generator(ex["question"], docs)
                    err, pred, decision = None, answer, eval_out["decision"]
                except Exception as e:
                    err, pred, decision = repr(e), None, None
                t1 = time.perf_counter()
                f.write(json.dumps({
                    "q": ex["question"], "gold": ex["answer"], "pred": pred,
                    "decision": decision, "wall_s": t1 - t0,
                    "peak_vram_mb": gpu_mem_peak(),
                    "condition": f"int4_bs{bs}", "dataset": "hotpot_qa",
                    "blocksize": bs, "error": err,
                }) + "\n")


if __name__ == "__main__":
    main()
