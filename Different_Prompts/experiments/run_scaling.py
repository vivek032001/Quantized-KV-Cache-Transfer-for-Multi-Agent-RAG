"""Comprehensive scaling experiment: vary k, model, and dataset.

Usage:
    python -m experiments.run_scaling \
        --models meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen2.5-7B-Instruct \
        --datasets hotpot_qa triviaqa \
        --ks 10 20 50 100 \
        --conditions text fp16 int4 \
        --n 500 --max-iters 5 --seed 42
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


# ── Dataset helpers ──────────────────────────────────────────────────────────

def _hotpot_distractor_candidates(ex: dict) -> list[str]:
    """HotpotQA distractor: 10 paragraphs as (title, [sents]); flatten to passages."""
    titles = ex["context"]["title"]
    sentss = ex["context"]["sentences"]
    return [f"{t}. {' '.join(sents)}".strip() for t, sents in zip(titles, sentss)]


def _triviaqa_candidates(ex: dict) -> list[str]:
    """TriviaQA (rc): extract search_results contexts as candidate passages."""
    passages = []
    # search_results contain search_context snippets
    sr = ex.get("search_results", {})
    contexts = sr.get("search_context", [])
    filenames = sr.get("filename", [])
    for i, ctx in enumerate(contexts):
        if ctx and ctx.strip():
            passages.append(ctx.strip()[:2000])  # Cap at 2000 chars per passage
    # entity_pages contain wiki_context
    ep = ex.get("entity_pages", {})
    wiki_contexts = ep.get("wiki_context", [])
    titles = ep.get("title", [])
    for i, ctx in enumerate(wiki_contexts):
        if ctx and ctx.strip():
            title = titles[i] if i < len(titles) else ""
            passages.append(f"{title}. {ctx.strip()[:2000]}")
    return passages if passages else ["No passages available."]


def _triviaqa_answer(ex: dict) -> str:
    """Extract the canonical answer from TriviaQA."""
    answer = ex.get("answer", {})
    return answer.get("value", "") if isinstance(answer, dict) else str(answer)


def load_items(dataset_name: str, n: int):
    """Load dataset items with question, answer, candidates, and gold_facts."""
    if dataset_name == "hotpot_qa":
        ds = load_dataset("hotpot_qa", "distractor",
                          split=f"validation[:{max(n, 1000)}]",
                          trust_remote_code=True)
        # Collect all paragraphs for noise padding
        all_paras = []
        for ex in ds:
            all_paras.extend(_hotpot_distractor_candidates(ex))
        items = [{
            "question": ex["question"],
            "answer": ex["answer"],
            "candidates": _hotpot_distractor_candidates(ex),
            "gold_facts": ex["supporting_facts"],
        } for ex in ds.select(range(min(n, len(ds))))]
        return items, all_paras

    elif dataset_name == "triviaqa":
        ds = load_dataset("trivia_qa", "rc",
                          split=f"validation[:{max(n, 1000)}]",
                          trust_remote_code=True)
        all_paras = []
        for ex in ds:
            all_paras.extend(_triviaqa_candidates(ex))
        items = [{
            "question": ex["question"],
            "answer": _triviaqa_answer(ex),
            "candidates": _triviaqa_candidates(ex),
            "gold_facts": [],  # TriviaQA doesn't have structured supporting facts
        } for ex in ds.select(range(min(n, len(ds))))]
        return items, all_paras

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def pad_candidates(candidates: list[str], k: int, noise_pool: list[str]) -> list[str]:
    """Pad candidate list to exactly k passages using noise from the pool."""
    if len(candidates) >= k:
        return candidates[:k]
    noise_count = k - len(candidates)
    noise = random.sample(noise_pool, min(noise_count, len(noise_pool)))
    padded = candidates + noise
    random.shuffle(padded)
    return padded


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="HF model IDs to test")
    ap.add_argument("--datasets", nargs="+", default=["hotpot_qa"],
                    choices=["hotpot_qa", "triviaqa"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 20, 50, 100])
    ap.add_argument("--conditions", nargs="+", default=["text", "fp16", "int4"])
    ap.add_argument("--max-iters", type=int, default=5,
                    help="Max rewrite-retrieve-evaluate iterations")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/scaling_comprehensive")
    args = ap.parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for model_id in args.models:
        model_short = model_id.split("/")[-1]
        print(f"\n{'='*60}")
        print(f"MODEL: {model_id}")
        print(f"{'='*60}")

        # Reset model singleton for new model
        from src.model_loader import set_model_id, get_model_and_tokenizer
        get_model_and_tokenizer.cache_clear()
        set_model_id(model_id)
        torch.cuda.empty_cache()

        for ds_name in args.datasets:
            print(f"\n  DATASET: {ds_name}")
            items, noise_pool = load_items(ds_name, args.n)
            graph = build_graph()

            for k in args.ks:
                for cond in args.conditions:
                    tag = f"{cond}_{ds_name}_k{k}_{model_short}"
                    out_file = out_dir / f"{tag}.jsonl"

                    # Skip if already completed
                    if out_file.exists():
                        existing = sum(1 for _ in out_file.open())
                        if existing >= len(items):
                            print(f"    SKIP {tag} ({existing} samples already done)")
                            continue
                        print(f"    RESUME {tag} from sample {existing}")
                        start_idx = existing
                    else:
                        start_idx = 0

                    mode = "a" if start_idx > 0 else "w"
                    with out_file.open(mode) as f:
                        for i, ex in enumerate(
                            tqdm(items[start_idx:], desc=f"    {tag}",
                                 initial=start_idx, total=len(items))
                        ):
                            candidates = pad_candidates(
                                ex["candidates"], k, noise_pool
                            )

                            reset_peak()
                            t0 = time.perf_counter()
                            try:
                                state = graph.invoke({
                                    "question": ex["question"],
                                    "candidates": candidates,
                                    "mode": cond,
                                    "k": k,
                                    "max_iters": args.max_iters,
                                }, config={"recursion_limit": 100})
                                err = None
                            except torch.cuda.OutOfMemoryError:
                                err = "CUDA OOM"
                                state = {}
                                torch.cuda.empty_cache()
                            except Exception as e:
                                err = f"{type(e).__name__}: {str(e)[:200]}"
                                state = {}
                            finally:
                                torch.cuda.empty_cache()

                            t1 = time.perf_counter()
                            wall_s = t1 - t0
                            iters = state.get("iteration", 0)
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
                                "dataset": ds_name,
                                "k": k,
                                "model": model_id,
                                "max_iters": args.max_iters,
                                "error": err,
                                "docs": state.get("docs", []),
                                "gold_facts": ex.get("gold_facts", []),
                            }) + "\n")
                            f.flush()

        # Free GPU memory before loading next model
        get_model_and_tokenizer.cache_clear()
        torch.cuda.empty_cache()
        import gc
        gc.collect()


if __name__ == "__main__":
    main()
