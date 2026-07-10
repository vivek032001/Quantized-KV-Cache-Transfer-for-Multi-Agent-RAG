"""Attention-mass probe: WHERE does the judge look, per layer, under each condition?

For each question this rebuilds the cross-candidate judge input (cached
candidate as KV slice + other candidate as text) and, in a single
output_attentions forward over the tail, measures how much attention the
decision token (and the tail on average) pays to:

    - the cached-doc span      (inherited KV states)
    - the text-doc span        (states the judge computed itself)
    - the prefix / everything else

The attention-blindness hypothesis predicts an asymmetry between the cached
and text spans that the text baseline (both docs as text) does not show, and
that the rescue conditions (int4/noise) shrink. Per-token normalized mass
makes spans of different lengths comparable.

Output: one JSONL row per question with per-layer stats, plus an aggregated
per-layer CSV. Plot with your tool of choice; the CSV is figure-ready.

Usage (GPU box):
    python -m experiments.probe_attention \
        --source results/rescue_runs/fp16_hotpot_qa_Meta-Llama-3-8B-Instruct_k10_n500_seed42.jsonl \
        --condition fp16 --n 100 --model meta-llama/Meta-Llama-3-8B-Instruct --gpu 0

Run once per condition in a FRESH process (the model singleton loads with
eager attention here; sdpa elsewhere).

Memory note: output_attentions materializes [heads, tail_len, total_len] for
all layers at once (~1-3 GB extra for 8B models at these lengths). Stats are
extracted and everything freed per question. If you OOM, lower --n has no
effect on peak — shorten the inputs or run on a bigger GPU.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from src.utils.io import read_jsonl
from src.utils.seeding import set_seed


def span_masses(attn: torch.Tensor, spans: dict) -> dict:
    """attn: [heads, q_len, k_len] for one layer.

    Returns per-span attention mass for (a) the decision position (last query
    row) and (b) the tail average, both raw and per-token normalized.
    """
    # mean over heads -> [q_len, k_len]
    a = attn.mean(dim=0).float()
    last = a[-1]          # decision token row
    avg = a.mean(dim=0)   # tail-average row
    out = {}
    for name, (lo, hi) in spans.items():
        n_tok = max(hi - lo, 1)
        out[f"{name}_mass_last"] = float(last[lo:hi].sum())
        out[f"{name}_mass_avg"] = float(avg[lo:hi].sum())
        out[f"{name}_pertok_last"] = float(last[lo:hi].sum() / n_tok)
        out[f"{name}_pertok_avg"] = float(avg[lo:hi].sum() / n_tok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True,
                    help="run_condition.py JSONL with candidate_a/candidate_b fields")
    ap.add_argument("--condition", required=True, choices=["text", "fp16", "int4", "noise"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-candidate", default="a", choices=["a", "b"])
    ap.add_argument("--blocksize", type=int, default=64)
    ap.add_argument("--rescue-target", default="kv", choices=["kv", "k", "v"])
    ap.add_argument("--rescue-layers", default="all")
    ap.add_argument("--out", default="results/attention_probe")
    args = ap.parse_args()

    from src.model_loader import set_model_id, set_device, set_attn_implementation
    set_model_id(args.model)
    set_device(f"cuda:{args.gpu}")
    set_attn_implementation("eager")   # sdpa cannot return attention weights
    set_seed(args.seed)

    from src.model_loader import get_model_and_tokenizer
    from src.agents.evaluator import _eval_prefix, _eval_tail, _apply_condition
    from src.agents.prompts import EVAL_TAIL
    from src.agents.retriever import run_retriever
    from src.kv_cache.injector import build_spliced_cache, make_position_ids, rerotate_slice
    from transformers import DynamicCache

    model, tok = get_model_and_tokenizer()
    impl = getattr(model.config, "_attn_implementation", None)
    assert impl == "eager", (
        f"model loaded with attn_implementation={impl!r}; output_attentions "
        "needs 'eager'. Run this script in a fresh process."
    )

    rows = [r for r in read_jsonl(Path(args.source))
            if r.get("error") is None and r.get("candidate_a") and r.get("candidate_b")
            and r["candidate_b"] != "N/A"][: args.n]
    if not rows:
        raise RuntimeError(f"no scoreable rows in {args.source}")

    model_safe = args.model.split("/")[-1]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"attn_{args.condition}_{model_safe}_n{len(rows)}_seed{args.seed}.jsonl"
    out_csv = out_dir / f"attn_{args.condition}_{model_safe}_n{len(rows)}_seed{args.seed}_bylayer.csv"

    per_layer_acc = {}   # layer -> list of per-question stat dicts

    with out_jsonl.open("w") as f:
        for r in tqdm(rows, desc=f"attn/{args.condition}"):
            q = r["q"]
            cand_a, cand_b = r["candidate_a"], r["candidate_b"]
            cached_text = cand_a if args.cache_candidate == "a" else cand_b
            other_text = cand_b if args.cache_candidate == "a" else cand_a
            try:
                prefix_ids = tok(_eval_prefix(tok, q), add_special_tokens=False).input_ids
                prefix_len = len(prefix_ids)

                if args.condition == "text":
                    # Both docs as text in one prefill; spans built by token-id
                    # concatenation so boundaries are exact (no string re-merge).
                    doc1_ids = tok(f"[1] {cached_text}", add_special_tokens=False).input_ids
                    doc2_ids = tok(f"\n\n[2] {other_text}", add_special_tokens=False).input_ids
                    tail_ids = tok(EVAL_TAIL, add_special_tokens=False).input_ids
                    ids = prefix_ids + doc1_ids + doc2_ids + tail_ids
                    spans = {
                        "cached": (prefix_len, prefix_len + len(doc1_ids)),  # "cached" = doc1 slot
                        "text": (prefix_len + len(doc1_ids),
                                 prefix_len + len(doc1_ids) + len(doc2_ids)),
                        "prefix": (0, prefix_len),
                    }
                    input_ids = torch.tensor([ids], device=model.device)
                    with torch.inference_mode():
                        out = model(input_ids, output_attentions=True, use_cache=False)
                    # queries = whole sequence; restrict to the tail rows
                    q_lo = len(ids) - len(tail_ids)
                    attns = [a[0, :, q_lo:, :] for a in out.attentions]
                else:
                    doc_slice, meta = run_retriever(q, [cached_text])
                    doc_slice = _apply_condition(
                        doc_slice, args.condition, blocksize=args.blocksize,
                        rescue_target=args.rescue_target, rescue_layers=args.rescue_layers,
                    )
                    enc_prefix = torch.tensor([prefix_ids], device=model.device)
                    prefix_cache = DynamicCache()
                    with torch.inference_mode():
                        _ = model(input_ids=enc_prefix, past_key_values=prefix_cache, use_cache=True)
                    doc_slice = rerotate_slice(doc_slice, meta.get("doc_start", 0), prefix_len, model)
                    spliced = build_spliced_cache(prefix_cache, doc_slice)

                    # token-id concatenation (mirrors run_evaluator_cross's
                    # string concat closely; boundary drift is <=1 token and
                    # only affects span EDGES, not the mass comparison)
                    doc_b_ids = tok(f"\n\n[2] {other_text}", add_special_tokens=False).input_ids
                    eval_tail_ids = tok(_eval_tail(tok), add_special_tokens=False).input_ids
                    tail_ids_l = doc_b_ids + eval_tail_ids
                    tail_ids = torch.tensor([tail_ids_l], device=model.device)

                    span = doc_slice.span_len
                    total_len = prefix_len + span + len(tail_ids_l)
                    attn_mask = torch.ones((1, total_len), device=model.device, dtype=torch.long)
                    pos_ids = make_position_ids(prefix_len, span, len(tail_ids_l), model.device)
                    with torch.inference_mode():
                        out = model(
                            input_ids=tail_ids,
                            position_ids=pos_ids,
                            attention_mask=attn_mask,
                            past_key_values=spliced,
                            use_cache=True,
                            output_attentions=True,
                        )
                    spans = {
                        "cached": (prefix_len, prefix_len + span),
                        "text": (prefix_len + span, prefix_len + span + len(doc_b_ids)),
                        "prefix": (0, prefix_len),
                    }
                    attns = [a[0] for a in out.attentions]  # [heads, tail_len, total_len]

                layer_stats = []
                for li, a in enumerate(attns):
                    st = span_masses(a, spans)
                    layer_stats.append(st)
                    per_layer_acc.setdefault(li, []).append(st)
                del attns, out
                torch.cuda.empty_cache()

                f.write(json.dumps({
                    "q": q,
                    "condition": args.condition,
                    "cache_candidate": args.cache_candidate,
                    "spans": {k: list(v) for k, v in spans.items()},
                    "layers": layer_stats,
                    "error": None,
                }) + "\n")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                f.write(json.dumps({"q": q, "condition": args.condition,
                                    "error": "CUDA OOM"}) + "\n")
            except Exception as e:
                f.write(json.dumps({"q": q, "condition": args.condition,
                                    "error": f"{type(e).__name__}: {str(e)[:200]}"}) + "\n")
            f.flush()

    # Aggregate: per-layer means across questions
    agg_rows = []
    for li in sorted(per_layer_acc):
        stats = per_layer_acc[li]
        keys = stats[0].keys()
        row = {"layer": li, "n": len(stats)}
        for k in keys:
            row[k] = sum(s[k] for s in stats) / len(stats)
        # headline asymmetry: per-token mass ratio cached/text at decision token
        denom = row.get("text_pertok_last", 0.0)
        row["cached_over_text_pertok_last"] = (
            row["cached_pertok_last"] / denom if denom > 0 else float("nan")
        )
        agg_rows.append(row)

    df = pd.DataFrame(agg_rows)
    df.to_csv(out_csv, index=False)
    print(df[["layer", "n", "cached_pertok_last", "text_pertok_last",
              "cached_over_text_pertok_last"]].to_string(index=False))
    print(f"\nWrote {out_jsonl}\nWrote {out_csv}")
    print("\nInterpretation: cached_over_text_pertok_last ≈ 1.0 means the judge "
          "treats inherited and self-computed doc states symmetrically; a "
          "systematic deviation vs the text-condition baseline is the "
          "attention-blindness signature.")


if __name__ == "__main__":
    main()
